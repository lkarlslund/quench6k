// Mistral 5 Nano vision tower (Pixtral: 30 layers, width 2048, 16 heads of 128, patch 14, 2D RoPE, RMSNorm,
// SwiGLU 6144), its 2x2 patch merger and adapter, and the splice of the image embeddings into the text
// model's residual streams. Activations are FP32; the projections run on the dense BF16 GEMM with the FP32
// activation split into BF16 parts (split_kernel), FP32 accumulation.
//
// Every row's result depends only on its own image, and every sum runs in a fixed order: the embeddings are
// deterministic and do not depend on the other images of a request.

#include "common.cuh"

namespace {

constexpr int VD = 2048;    // width
constexpr int VH = 16;      // heads
constexpr int HD = 128;     // head dim
constexpr int PS = 14;      // patch size
constexpr int PK = 3 * PS * PS;  // 588 values per patch

// patches [gh * gw, ldo] FP32 (row = py * gw + px, column = c * 196 + ky * 14 + kx, zero past 588) from the
// normalized image CHW FP32 [3, gh * 14, gw * 14].
__global__ void patchify_kernel(const float* __restrict__ img, int gh, int gw, float* __restrict__ out, int ldo) {
    const int r = blockIdx.x;
    const int py = r / gw, px = r % gw;
    const int H = gh * PS, W = gw * PS;
    for (int c = threadIdx.x; c < ldo; c += blockDim.x) {
        float v = 0.0f;
        if (c < PK) {
            const int ch = c / (PS * PS), ky = (c / PS) % PS, kx = c % PS;
            v = img[((size_t)ch * H + py * PS + ky) * W + px * PS + kx];
        }
        out[(size_t)r * ldo + c] = v;
    }
}

// x = hi + mid + lo as BF16 parts (mid, lo optional): hi = BF16(x), mid = BF16(x - hi), lo = BF16(x - hi - mid),
// each difference exact in FP32. hi + mid carries about 16 significant bits, all three about 24 (FP32).
__global__ void split_kernel(const float* __restrict__ x, int ldx, int n, __nv_bfloat16* hi, __nv_bfloat16* mid, __nv_bfloat16* lo,
                             int ldo) {
    const int r = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const float v = x[(size_t)r * ldx + c];
        const __nv_bfloat16 h = f2bf(v);
        hi[(size_t)r * ldo + c] = h;
        const float r1 = v - bf2f(h);
        const __nv_bfloat16 m = f2bf(r1);
        if (mid) mid[(size_t)r * ldo + c] = m;
        if (lo) lo[(size_t)r * ldo + c] = f2bf(r1 - bf2f(m));
    }
}

// Sum over the block in a fixed order (per-thread strided sums, then a fixed tree).
template <int THREADS>
SQ_DEVICE float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    if (warp == 0) {
        t = lane < THREADS / 32 ? red[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) red[0] = t;
    }
    __syncthreads();
    t = red[0];
    __syncthreads();
    return t;
}

// out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w (FP32).
__global__ void __launch_bounds__(256) rmsnorm_kernel(const float* __restrict__ x, int ldx, int n, const float* __restrict__ w,
                                                      float eps, float* __restrict__ out, int ldo) {
    __shared__ float red[32];
    const float* row = x + (size_t)blockIdx.x * ldx;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < n; c += 256) ss += row[c] * row[c];
    ss = block_sum<256>(ss, red);
    const float r = 1.0f / sqrtf(ss / (float)n + eps);
    for (int c = threadIdx.x; c < n; c += 256) out[(size_t)blockIdx.x * ldo + c] = row[c] * r * w[c];
}

// q and k of qkv [N, 3 * VD] (q | k | v) rotated in place by the patch's 2D RoPE: pair i of each head is
// (2i, 2i + 1), rotated by angle ang[t, i] (cos / sin [N, 64]).
__global__ void rope_kernel(float* qkv, const float* __restrict__ cosv, const float* __restrict__ sinv) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 2 * VD / 2; j += blockDim.x) {
        const int part = j / (VD / 2);       // 0: q, 1: k
        const int pj = j % (VD / 2);         // pair within the part
        const int i = pj % (HD / 2);         // pair within the head
        float* p = qkv + (size_t)t * 3 * VD + part * VD + 2 * pj;
        const float re = p[0], im = p[1];
        const float c = cosv[(size_t)t * (HD / 2) + i], s = sinv[(size_t)t * (HD / 2) + i];
        p[0] = re * c - im * s;
        p[1] = re * s + im * c;
    }
}

// Bidirectional attention over the N patches of one image, all FP32. Block: 8 warps x 4 queries = 32 queries
// of one head; key / value tiles of 32 are staged in shared memory. Lane l scores key l of the tile for the
// warp's 4 queries; online softmax per query; lane l accumulates output dims l, l + 32, l + 64, l + 96.
constexpr int AW = 8, AQ = 4, AK = 32, KPAD = HD + 4;
__global__ void __launch_bounds__(AW * 32) attention_kernel(const float* __restrict__ qkv, int N, float* __restrict__ out) {
    __shared__ __align__(16) float qs[AW * AQ][HD];
    __shared__ __align__(16) float ks[AK][KPAD];
    __shared__ __align__(16) float vs[AK][HD];
    const int head = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int q0 = blockIdx.x * AW * AQ;
    const float scale = 0.08838834764831845f;  // 128^-0.5
    for (int i = threadIdx.x; i < AW * AQ * HD; i += blockDim.x) {
        const int r = i / HD, d = i % HD;
        qs[r][d] = q0 + r < N ? qkv[(size_t)(q0 + r) * 3 * VD + head * HD + d] * scale : 0.0f;
    }
    float m[AQ], l[AQ], acc[AQ][4];
#pragma unroll
    for (int a = 0; a < AQ; ++a) {
        m[a] = -INFINITY;
        l[a] = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[a][e] = 0.0f;
    }
    for (int k0 = 0; k0 < N; k0 += AK) {
        __syncthreads();
        for (int i = threadIdx.x; i < AK * HD; i += blockDim.x) {
            const int r = i / HD, d = i % HD;
            const bool in = k0 + r < N;
            const size_t base = (size_t)(k0 + r) * 3 * VD + head * HD + d;
            ks[r][d] = in ? qkv[base + VD] : 0.0f;
            vs[r][d] = in ? qkv[base + 2 * VD] : 0.0f;
        }
        __syncthreads();
        float s[AQ];
#pragma unroll
        for (int a = 0; a < AQ; ++a) s[a] = 0.0f;
        const float* qw = qs[warp * AQ];
#pragma unroll 4
        for (int d = 0; d < HD; d += 4) {
            const float4 kv = *reinterpret_cast<const float4*>(&ks[lane][d]);
#pragma unroll
            for (int a = 0; a < AQ; ++a) {
                const float4 qv = *reinterpret_cast<const float4*>(&qw[a * HD + d]);
                s[a] = fmaf(qv.x, kv.x, s[a]);
                s[a] = fmaf(qv.y, kv.y, s[a]);
                s[a] = fmaf(qv.z, kv.z, s[a]);
                s[a] = fmaf(qv.w, kv.w, s[a]);
            }
        }
        const bool valid = k0 + lane < N;
        float p[AQ], corr[AQ];
#pragma unroll
        for (int a = 0; a < AQ; ++a) {
            float mx = valid ? s[a] : -INFINITY;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mn = fmaxf(m[a], mx);
            corr[a] = expf(m[a] - mn);  // 0 on the first tile (m = -inf)
            p[a] = valid ? expf(s[a] - mn) : 0.0f;
            float sum = p[a];
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[a] = l[a] * corr[a] + sum;
            m[a] = mn;
        }
        // The tile's weighted values are summed on their own, then added to the running sum: two short sums
        // instead of one over all N keys.
        float t[AQ][4];
#pragma unroll
        for (int a = 0; a < AQ; ++a)
#pragma unroll
            for (int e = 0; e < 4; ++e) t[a][e] = 0.0f;
        const int kn = min(AK, N - k0);
        for (int j = 0; j < kn; ++j) {
            const float v0 = vs[j][lane], v1 = vs[j][lane + 32], v2 = vs[j][lane + 64], v3 = vs[j][lane + 96];
#pragma unroll
            for (int a = 0; a < AQ; ++a) {
                const float pj = __shfl_sync(0xffffffffu, p[a], j);
                t[a][0] = fmaf(pj, v0, t[a][0]);
                t[a][1] = fmaf(pj, v1, t[a][1]);
                t[a][2] = fmaf(pj, v2, t[a][2]);
                t[a][3] = fmaf(pj, v3, t[a][3]);
            }
        }
#pragma unroll
        for (int a = 0; a < AQ; ++a)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][e] = fmaf(acc[a][e], corr[a], t[a][e]);
    }
#pragma unroll
    for (int a = 0; a < AQ; ++a) {
        const int q = q0 + warp * AQ + a;
        if (q >= N) continue;
        const float inv = 1.0f / l[a];
#pragma unroll
        for (int e = 0; e < 4; ++e) out[(size_t)q * VD + head * HD + lane + 32 * e] = acc[a][e] * inv;
    }
}

// out[t, j] = silu(g[t, j]) * g[t, n + j] for the fused gate / up output g [T, 2n].
__global__ void swiglu_kernel(const float* __restrict__ g, int n, float* __restrict__ out) {
    const int t = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        const float a = g[(size_t)t * 2 * n + j], b = g[(size_t)t * 2 * n + n + j];
        out[(size_t)t * n + j] = a / (1.0f + expf(-a)) * b;
    }
}

// GELU (tanh approximation) in place over [rows, n].
__global__ void gelu_tanh_kernel(float* x, size_t total) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

// 2x2 merge: out[a * (gw / 2) + b, d * 4 + 2 i + j] = x[(2a + i) * gw + 2b + j, d].
__global__ void merge_kernel(const float* __restrict__ x, int gw, float* __restrict__ out) {
    const int r = blockIdx.x;
    const int a = r / (gw / 2), b = r % (gw / 2);
    for (int c = threadIdx.x; c < 4 * VD; c += blockDim.x) {
        const int d = c >> 2, i = (c >> 1) & 1, j = c & 1;
        out[(size_t)r * 4 * VD + c] = x[((size_t)(2 * a + i) * gw + 2 * b + j) * VD + d];
    }
}

// x += y over `total` values.
__global__ void add_kernel(float* x, const float* __restrict__ y, size_t total) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) x[i] += y[i];
}

// Residual streams S [t, 3, D] (FP32): for token i with rows[i] >= 0, all three copies = emb[rows[i]].
__global__ void splice_kernel(float* S, int D, const int* __restrict__ rows, const float* __restrict__ emb) {
    const int t = blockIdx.x;
    const int r = rows[t];
    if (r < 0) return;
    const float* e = emb + (size_t)r * D;
    float* out = S + (size_t)t * 3 * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float v = e[c];
        out[c] = v;
        out[D + c] = v;
        out[2 * D + c] = v;
    }
}

}  // namespace

#define M5V_LAUNCH(...)              \
    do {                             \
        __VA_ARGS__;                 \
        return cudaGetLastError();   \
    } while (0)

extern "C" {

cudaError_t quench6k_m5v_patchify(const float* img, int gh, int gw, float* out, int ldo, cudaStream_t st) {
    if (ldo < PK) return cudaErrorInvalidValue;
    M5V_LAUNCH(patchify_kernel<<<gh * gw, 256, 0, st>>>(img, gh, gw, out, ldo));
}

cudaError_t quench6k_m5v_split(const float* x, int ldx, int rows, int n, void* hi, void* mid, void* lo, int ldo, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    dim3 grid((n + 255) / 256, rows);
    M5V_LAUNCH(split_kernel<<<grid, 256, 0, st>>>(x, ldx, n, (__nv_bfloat16*)hi, (__nv_bfloat16*)mid, (__nv_bfloat16*)lo, ldo));
}

cudaError_t quench6k_m5v_rmsnorm(const float* x, int ldx, int rows, int n, const float* w, float eps, float* out, int ldo,
                                 cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    M5V_LAUNCH(rmsnorm_kernel<<<rows, 256, 0, st>>>(x, ldx, n, w, eps, out, ldo));
}

cudaError_t quench6k_m5v_rope(float* qkv, int n, const float* cosv, const float* sinv, cudaStream_t st) {
    if (n == 0) return cudaSuccess;
    M5V_LAUNCH(rope_kernel<<<n, 256, 0, st>>>(qkv, cosv, sinv));
}

cudaError_t quench6k_m5v_attention(const float* qkv, int n, float* out, cudaStream_t st) {
    if (n == 0) return cudaSuccess;
    dim3 grid((n + AW * AQ - 1) / (AW * AQ), VH);
    M5V_LAUNCH(attention_kernel<<<grid, AW * 32, 0, st>>>(qkv, n, out));
}

cudaError_t quench6k_m5v_swiglu(const float* g, int rows, int n, float* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    dim3 grid((n + 255) / 256, rows);
    M5V_LAUNCH(swiglu_kernel<<<grid, 256, 0, st>>>(g, n, out));
}

cudaError_t quench6k_m5v_gelu_tanh(float* x, size_t total, cudaStream_t st) {
    if (total == 0) return cudaSuccess;
    const size_t want = (total + 255) / 256;
    const unsigned blocks = (unsigned)(want < 65535 ? want : 65535);
    M5V_LAUNCH(gelu_tanh_kernel<<<blocks, 256, 0, st>>>(x, total));
}

cudaError_t quench6k_m5v_add(float* x, const float* y, size_t total, cudaStream_t st) {
    if (total == 0) return cudaSuccess;
    const size_t want = (total + 255) / 256;
    const unsigned blocks = (unsigned)(want < 65535 ? want : 65535);
    M5V_LAUNCH(add_kernel<<<blocks, 256, 0, st>>>(x, y, total));
}

cudaError_t quench6k_m5v_merge(const float* x, int gh, int gw, float* out, cudaStream_t st) {
    if (gh % 2 || gw % 2) return cudaErrorInvalidValue;
    if (gh == 0 || gw == 0) return cudaSuccess;
    M5V_LAUNCH(merge_kernel<<<(gh / 2) * (gw / 2), 256, 0, st>>>(x, gw, out));
}

cudaError_t quench6k_m5v_splice(float* S, int t, int d, const int* rows, const float* emb, cudaStream_t st) {
    if (t == 0) return cudaSuccess;
    M5V_LAUNCH(splice_kernel<<<t, 256, 0, st>>>(S, d, rows, emb));
}

}  // extern "C"
