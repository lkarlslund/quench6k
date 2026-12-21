// Muse Glimmer 1.5 vision tower kernels (crates/cuda/src/muse_vision.rs has the launchers; the projections run
// on the shared GEMMs: BF16, MXFP8 weights with BF16 or MXFP8 activations, NVFP4 W4A16).
//
// Width 1536 = 16 heads x 96. The residual stream is FP32 and kept in the window order (patches of each 32 x 32
// patch tile of an image contiguous); GEMM inputs are BF16, GEMM outputs FP32. Attention runs on BF16 Q, K, V
// with FP32 softmax and accumulation within segments of consecutive rows (a window tile, or a whole image).

#include "mma.cuh"

namespace {

using bf16 = __nv_bfloat16;

constexpr int VD = 1536, VH = 16, VHD = 96, QKV = 3 * VD, ROT = VHD / 2;

// ---- patch embedding plus positions ---------------------------------------------------------------------------

// Grid n rows (window order), 256 threads: out[w] = y[perm[w]] + sum_k pw[i][k] table[pi[i][k]], i = perm[w].
__global__ void __launch_bounds__(256) embed_pos_kernel(const float* __restrict__ y, const int* __restrict__ perm, const int4* __restrict__ pi,
                                                        const float4* __restrict__ pw, const bf16* __restrict__ table, float* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const int w = blockIdx.x, i = perm[w];
    const int4 ix = pi[i];
    const float4 wt = pw[i];
    const float* yr = y + (size_t)i * VD;
    float* o = out + (size_t)w * VD;
    for (int c = threadIdx.x; c < VD; c += blockDim.x) {
        float p = __fmul_rn(wt.x, bf2f(table[(size_t)ix.x * VD + c]));
        p = __fmaf_rn(wt.y, bf2f(table[(size_t)ix.y * VD + c]), p);
        p = __fmaf_rn(wt.z, bf2f(table[(size_t)ix.z * VD + c]), p);
        p = __fmaf_rn(wt.w, bf2f(table[(size_t)ix.w * VD + c]), p);
        o[c] = __fadd_rn(yr[c], p);
    }
}

// ---- LayerNorm ------------------------------------------------------------------------------------------------

// Grid rows, 512 threads, n <= 3 x 512: y = (x - mean) / sqrt(var + eps) * w + b (two passes, FP32) -> FP32
// out_f (ldf) and / or BF16 out_b (ldb); 0 skips an output.
constexpr int LN_T = 512, LN_V = 3;
__global__ void __launch_bounds__(LN_T) layernorm_kernel(const float* __restrict__ x, int ldx, int n, const float* __restrict__ w,
                                                         const float* __restrict__ b, float eps, float* out_f, int ldf, bf16* out_b, int ldb) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float scratch[32];
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float v[LN_V];
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < LN_V; ++j) {
        const int i = threadIdx.x + j * LN_T;
        v[j] = i < n ? xr[i] : 0.0f;
        s += v[j];
    }
    const float mean = block_sum(s, scratch) / n;
    float q = 0.0f;
#pragma unroll
    for (int j = 0; j < LN_V; ++j) {
        const int i = threadIdx.x + j * LN_T;
        const float c = i < n ? v[j] - mean : 0.0f;
        q = fmaf(c, c, q);
    }
    const float r = 1.0f / sqrtf(block_sum(q, scratch) / n + eps);
#pragma unroll
    for (int j = 0; j < LN_V; ++j) {
        const int i = threadIdx.x + j * LN_T;
        if (i >= n) continue;
        const float y = fmaf((v[j] - mean) * r, w[i], b[i]);
        if (out_f) out_f[(size_t)blockIdx.x * ldf + i] = y;
        if (out_b) out_b[(size_t)blockIdx.x * ldb + i] = f2bf(y);
    }
}

// ---- q, k, v: bias and 2D RoPE --------------------------------------------------------------------------------

// Grid (rows, 3 x heads), 48 threads: qkv = y + bias; q and k rotated by pairs (j, j + 48) with the row's angle j
// (cs[row][j] = (cos, sin)): (a, b) -> (a cos - b sin, b cos + a sin), FP32; BF16 out [rows, 3 x 1536].
__global__ void __launch_bounds__(ROT) qkv_rope_kernel(const float* __restrict__ y, const float* __restrict__ bias, const float2* __restrict__ cs,
                                                       bf16* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = blockIdx.x, part = blockIdx.y / VH, h = blockIdx.y % VH, j = threadIdx.x;
    const int c0 = part * VD + h * VHD + j;
    const float* yr = y + (size_t)r * QKV;
    float a = __fadd_rn(yr[c0], bias[c0]);
    float b = __fadd_rn(yr[c0 + ROT], bias[c0 + ROT]);
    if (part < 2) {
        const float2 t = cs[(size_t)r * ROT + j];
        const float a2 = __fsub_rn(__fmul_rn(a, t.x), __fmul_rn(b, t.y));
        const float b2 = __fadd_rn(__fmul_rn(b, t.x), __fmul_rn(a, t.y));
        a = a2, b = b2;
    }
    out[(size_t)r * QKV + c0] = f2bf(a);
    out[(size_t)r * QKV + c0 + ROT] = f2bf(b);
}

// ---- attention ------------------------------------------------------------------------------------------------

// FlashAttention-2 style, non-causal, within segments: a CTA takes up to 64 query rows of one segment (work item
// (q0, segment)) and one head; 4 warps of 16 rows; key tiles of 64 over the whole segment, double-buffered.
// Scores = q . k / sqrt(96) on BF16 MMAs (FP32 accumulation), online softmax in base 2 in FP32, P rounded to BF16
// for P . V (and summed as rounded); out = o / l in BF16.
constexpr int AR = 64, AK = 64, ALD = VHD + 8;
struct __align__(16) AttnSmem {
    bf16 q[AR * ALD];
    bf16 k[2][AK * ALD];
    bf16 v[2][AK * ALD];
};

__global__ void __launch_bounds__(128) attention_kernel(const bf16* __restrict__ qkv, const int2* __restrict__ work, const int2* __restrict__ segs,
                                                        bf16* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ __align__(16) uint8_t mv_smem[];
    AttnSmem& sm = *reinterpret_cast<AttnSmem*>(mv_smem);
    const int2 wk = work[blockIdx.x];
    const int2 sg = segs[wk.y];
    const int head = blockIdx.y;
    const int q0 = wk.x, nq = min(AR, sg.y - q0);
    const int kb = sg.x, ke = sg.y;
    const int tiles = (ke - kb + AK - 1) / AK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int CH = VHD / 8;  // 16-byte chunks per head row

    for (int i = tid; i < AR * CH; i += 128) {
        const int r = i / CH, c = (i % CH) * 8;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < nq) val = *reinterpret_cast<const uint4*>(qkv + (size_t)(q0 + r) * QKV + head * VHD + c);
        *reinterpret_cast<uint4*>(&sm.q[r * ALD + c]) = val;
    }
    auto load_kv = [&](int buf, int tile) {
        const int j0 = kb + tile * AK;
        for (int i = tid; i < AK * CH; i += 128) {
            const int r = i / CH, c = (i % CH) * 8;
            const int j = j0 + r;
            const bool ok = j < ke;
            const bf16* src = qkv + (size_t)(ok ? j : kb) * QKV + head * VHD + c;
            cp_async16(&sm.k[buf][r * ALD + c], src + VD, ok);
            cp_async16(&sm.v[buf][r * ALD + c], src + 2 * VD, ok);
        }
    };
    const int g8 = lane >> 2, t4 = lane & 3;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[VHD / 8][4] = {};
    const float scale = 0.10206207261596575f * 1.4426950408889634f;  // 96^-0.5 * log2(e)

    load_kv(0, 0);
    cp_async_commit();
    __syncthreads();
    uint32_t qa[VHD / 16][4];
#pragma unroll
    for (int ks = 0; ks < VHD / 16; ++ks) ldmatrix_x4(qa[ks], &sm.q[(warp * 16 + (lane & 15)) * ALD + ks * 16 + (lane >> 4) * 8]);

    for (int tile = 0; tile < tiles; ++tile) {
        const int buf = tile & 1;
        if (tile + 1 < tiles) load_kv(buf ^ 1, tile + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const int j0 = kb + tile * AK;
        float s[AK / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < VHD / 16; ++ks) {
#pragma unroll
            for (int nj = 0; nj < AK / 16; ++nj) {
                uint32_t r4[4];
                const int kr = nj * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldmatrix_x4(r4, &sm.k[buf][kr * ALD + ks * 16 + ((lane >> 3) & 1) * 8]);
                const uint32_t b0[2] = {r4[0], r4[1]}, b1[2] = {r4[2], r4[3]};
                mma_bf16(s[2 * nj], qa[ks], b0);
                mma_bf16(s[2 * nj + 1], qa[ks], b1);
            }
        }
        float mx[2] = {m[0], m[1]};
#pragma unroll
        for (int n = 0; n < AK / 8; ++n)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int j = j0 + n * 8 + 2 * t4 + (x & 1);
                s[n][x] = j < ke ? s[n][x] * scale : -INFINITY;
                mx[x >> 1] = fmaxf(mx[x >> 1], s[n][x]);
            }
        float corr[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffff, mx[hr], 1));
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffff, mx[hr], 2));
            corr[hr] = m[hr] == -INFINITY ? 1.0f : exp2f(m[hr] - mx[hr]);
            m[hr] = mx[hr];
            l[hr] *= corr[hr];
        }
#pragma unroll
        for (int n = 0; n < VHD / 8; ++n) o[n][0] *= corr[0], o[n][1] *= corr[0], o[n][2] *= corr[1], o[n][3] *= corr[1];
        uint32_t pa[AK / 16][4];
#pragma unroll
        for (int n = 0; n < AK / 8; ++n) {
            float p[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) p[x] = s[n][x] == -INFINITY ? 0.0f : exp2f(s[n][x] - m[x >> 1]);
            const __nv_bfloat162 lo = __floats2bfloat162_rn(p[0], p[1]), hi = __floats2bfloat162_rn(p[2], p[3]);
            const float2 flo = __bfloat1622float2(lo), fhi = __bfloat1622float2(hi);
            l[0] += flo.x + flo.y;
            l[1] += fhi.x + fhi.y;
            pa[n / 2][(n % 2) * 2 + 0] = *reinterpret_cast<const uint32_t*>(&lo);
            pa[n / 2][(n % 2) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&hi);
        }
#pragma unroll
        for (int ks = 0; ks < AK / 16; ++ks) {
#pragma unroll
            for (int nd = 0; nd < VHD / 16; ++nd) {
                uint32_t r4[4];
                const int vr = ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                ldmatrix_x4_trans(r4, &sm.v[buf][vr * ALD + nd * 16 + (lane >> 4) * 8]);
                const uint32_t b0[2] = {r4[0], r4[1]}, b1[2] = {r4[2], r4[3]};
                mma_bf16(o[2 * nd], pa[ks], b0);
                mma_bf16(o[2 * nd + 1], pa[ks], b1);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        l[hr] += __shfl_xor_sync(0xffffffff, l[hr], 1);
        l[hr] += __shfl_xor_sync(0xffffffff, l[hr], 2);
        const int r = warp * 16 + g8 + hr * 8;
        if (r >= nq) continue;
        const float inv = 1.0f / l[hr];
        bf16* po = out + (size_t)(q0 + r) * VD + head * VHD;
#pragma unroll
        for (int n = 0; n < VHD / 8; ++n)
            *reinterpret_cast<__nv_bfloat162*>(po + n * 8 + 2 * t4) = __floats2bfloat162_rn(o[n][2 * hr] * inv, o[n][2 * hr + 1] * inv);
    }
}

// ---- epilogues ------------------------------------------------------------------------------------------------

// x[r, c] += y[r, c] + bias[c] (FP32; y row stride ldy).
__global__ void bias_residual_kernel(float* __restrict__ x, const float* __restrict__ y, int ldy, const float* __restrict__ bias, int rows) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * VD) return;
    const int r = i / VD, c = i % VD;
    x[i] = __fadd_rn(x[i], __fadd_rn(y[(size_t)r * ldy + c], bias[c]));
}

SQ_DEVICE float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

// out[r, c] = bf16(gelu_erf(y[r, c] + bias[c])) (bias optional), [rows, n], y row stride ldy, out row stride ldo.
__global__ void bias_gelu_kernel(const float* __restrict__ y, int ldy, const float* __restrict__ bias, int rows, int n, bf16* __restrict__ out,
                                 int ldo) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n) return;
    const int r = i / n, c = i % n;
    float v = y[(size_t)r * ldy + c];
    if (bias) v = __fadd_rn(v, bias[c]);
    out[(size_t)r * ldo + c] = f2bf(gelu_erf(v));
}

// The 2 x 2 merge: out[t, c * 4 + q] = bf16(h[src[t * 4 + q], c]), [tokens, 4 x 1536].
__global__ void shuffle_kernel(const float* __restrict__ h, const int* __restrict__ src, int tokens, bf16* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)tokens * 4 * VD) return;
    const int t = i / (4 * VD), j = i % (4 * VD), c = j >> 2, q = j & 3;
    out[i] = f2bf(h[(size_t)src[t * 4 + q] * VD + c]);
}

// Grid rows, 512 threads: out = x / sqrt(mean(x^2) + eps) (no gain), FP32 [rows, n].
__global__ void __launch_bounds__(512) rms_rows_kernel(const float* __restrict__ x, int n, float eps, float* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float scratch[32];
    const float* xr = x + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    const float r = 1.0f / sqrtf(block_sum(ss, scratch) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t)blockIdx.x * n + i] = xr[i] * r;
}

// Grid rows, 256 threads: rows r with tokens[r] < 0 take image row -1 - tokens[r]: h[r] = rows[-1 - tokens[r]].
__global__ void splice_kernel(float* __restrict__ h, int d, const int* __restrict__ tokens, const float* __restrict__ rows) {
    pdl_launch_dependents();
    pdl_wait();
    const int t = tokens[blockIdx.x];
    if (t >= 0) return;
    const float* src = rows + (size_t)(-1 - t) * d;
    float* dst = h + (size_t)blockIdx.x * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) dst[i] = src[i];
}

unsigned blocks(size_t n, unsigned t) { return (unsigned)((n + t - 1) / t); }

}  // namespace

extern "C" {

cudaError_t quench6k_mv_embed_pos(const float* y, const int* perm, const void* pi, const void* pw, const void* table, int rows, float* out,
                                  cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(embed_pos_kernel, dim3(rows), 256, 0, st, y, perm, (const int4*)pi, (const float4*)pw, (const bf16*)table, out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_layernorm(const float* x, int ldx, int rows, int n, const float* w, const float* b, float eps, float* out_f, int ldf,
                                  void* out_b, int ldb, cudaStream_t st) {
    if (n > LN_T * LN_V) return cudaErrorInvalidValue;
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(layernorm_kernel, dim3(rows), LN_T, 0, st, x, ldx, n, w, b, eps, out_f, ldf, (bf16*)out_b, ldb));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_qkv_rope(const float* y, const float* bias, const void* cs, int rows, void* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(qkv_rope_kernel, dim3(rows, 3 * VH), ROT, 0, st, y, bias, (const float2*)cs, (bf16*)out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_attention(const void* qkv, const void* work, int items, const void* segs, void* out, cudaStream_t st) {
    if (items == 0) return cudaSuccess;
    static bool once = false;
    if (!once) {
        SQ_CHECK_LAUNCH(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttnSmem)));
        once = true;
    }
    SQ_CHECK_LAUNCH(sq_launch(attention_kernel, dim3(items, VH), 128, sizeof(AttnSmem), st, (const bf16*)qkv, (const int2*)work,
                              (const int2*)segs, (bf16*)out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_bias_residual(float* x, const float* y, int ldy, const float* bias, int rows, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(bias_residual_kernel, dim3(blocks((size_t)rows * VD, 256)), 256, 0, st, x, y, ldy, bias, rows));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_bias_gelu(const float* y, int ldy, const float* bias, int rows, int n, void* out, int ldo, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(bias_gelu_kernel, dim3(blocks((size_t)rows * n, 256)), 256, 0, st, y, ldy, bias, rows, n, (bf16*)out, ldo));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_shuffle(const float* h, const int* src, int tokens, void* out, cudaStream_t st) {
    if (tokens == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(shuffle_kernel, dim3(blocks((size_t)tokens * 4 * VD, 256)), 256, 0, st, h, src, tokens, (bf16*)out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_rms_rows(const float* x, int rows, int n, float eps, float* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(rms_rows_kernel, dim3(rows), 512, 0, st, x, n, eps, out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_mv_splice(float* h, int rows, int d, const int* tokens, const float* img, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(splice_kernel, dim3(rows), 256, 0, st, h, d, tokens, img));
    SQ_RETURN_LAUNCH();
}

}  // extern "C"
