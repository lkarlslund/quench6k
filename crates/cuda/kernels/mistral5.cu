// Mistral 5 Nano (NemoChonk) kernels: the wide residual (three FP32 streams), the gated DeltaProduct mixer
// (GDP, exact sequential recurrence), the sparse-MQA attention with its lightning indexer and exact top-k
// selection, the latent MoE (FP32 sigmoid router, MXFP4 experts with MXFP8 activations, W4A8) and small
// helpers. Correct-first kernels: every sum runs in a fixed order, so results are deterministic and each
// row depends only on its own sequence's inputs and state.
//
// Conventions: projection outputs are FP32 rows (the GEMM output), activations into GEMMs are BF16;
// norm weights and other small parameters are FP32 on the device.

#include <cooperative_groups.h>
#include <cuda_fp8.h>

#include "b12.cuh"
#include "common.cuh"
#include "mma.cuh"

namespace {

constexpr int D = 3072;
// GDP: heads, q/k head dim, v head dim, Householder steps, conv taps.
constexpr int GH = 24, GK = 128, GV = 64, GNH = 3, GTAPS = 4;
constexpr int GQ = GH * GK, GKW = GH * GNH * GK, GVW = GH * GNH * GV;
constexpr int GCONV = GQ + GKW + GVW;  // 16896 convolved channels [q | k | v]
// Sparse MQA: query heads, head dim; indexer heads and head dim.
constexpr int AH = 16, AD = 256, IH = 4, ID = 128;
// MoE: experts, experts per token, latent width, expert hidden width.
constexpr int NE = 512, KE = 10, LAT = 768, EH = 4096;

SQ_DEVICE float silu_p(float x) { return x / (1.0f + expf(-x)); }
SQ_DEVICE float sigmoid_p(float x) { return 1.0f / (1.0f + expf(-x)); }

// E4M3 round-to-nearest-even with saturation to +-448, as a float.
SQ_DEVICE float e4m3(float x) {
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    return __half2float(__half(h));
}
SQ_DEVICE uint8_t e4m3_code(float x) { return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
SQ_DEVICE float e4m3_value(uint8_t c) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)c, __NV_E4M3);
    return __half2float(__half(h));
}

// The smallest power of two >= x for x > 0 (0 for x <= 0), from the FP32 bit pattern.
SQ_DEVICE float pow2_ceil(float x) {
    if (!(x > 0.0f)) return 0.0f;
    const unsigned b = (__float_as_uint(x) + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(b);
}

SQ_DEVICE float warp_sum_p(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
SQ_DEVICE float warp_max_p(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// Block sum in a fixed order: warp tree sums, then warp 0 sums the warp results. scratch >= 32 floats.
SQ_DEVICE float block_sum_p(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = (blockDim.x + 31) >> 5;
    v = warp_sum_p(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = lane < warps ? scratch[lane] : 0.0f;
    v = warp_sum_p(v);
    __syncthreads();
    return v;
}

// ---- embedding and the wide residual -----------------------------------------------------------------

// S[t, i, :] = E[tokens[t]] for the three streams (FP32).
__global__ void embed_kernel(const int* __restrict__ tokens, const __nv_bfloat16* __restrict__ table, float* S) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x;
    const __nv_bfloat16* row = table + (size_t)tokens[t] * D;
    float* out = S + (size_t)t * 3 * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float v = bf2f(row[c]);
        out[c] = v;
        out[D + c] = v;
        out[2 * D + c] = v;
    }
}

// ---- the MTP layer's small ops ------------------------------------------------------------------------

// out[t] (FP32 [T, D]) = E[tokens[t]], or image embedding row img_rows[t] (FP32 emb [*, D]) where img_rows[t] >= 0.
__global__ void embed_rows_kernel(const int* __restrict__ tokens, const __nv_bfloat16* __restrict__ table,
                                  const int* __restrict__ img_rows, const float* __restrict__ emb, float* out) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x;
    const int ir = img_rows ? img_rows[t] : -1;
    float* o = out + (size_t)t * D;
    if (ir >= 0) {
        for (int c = threadIdx.x; c < D; c += blockDim.x) o[c] = emb[(size_t)ir * D + c];
        return;
    }
    const __nv_bfloat16* row = table + (size_t)tokens[t] * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) o[c] = bf2f(row[c]);
}

// BF16 (round to nearest even) rows: out [rows, n] at row *rowoff + r (rowoff: device i32, or none).
__global__ void bf16_rows_kernel(const float* __restrict__ x, int ldx, int n, __nv_bfloat16* out, int ldo, const int* rowoff) {
    pdl_wait();
    pdl_launch_dependents();
    const int r = blockIdx.x;
    const size_t dst = (size_t)(r + (rowoff ? __ldcg(rowoff) : 0)) * ldo;
    for (int c = threadIdx.x; c < n; c += blockDim.x) out[dst + c] = f2bf(x[(size_t)r * ldx + c]);
}

// out = (a + b) + c (c optional), FP32, n values.
// Through L2: an input can come from a side stream joined into a PDL launch (the routed experts' output).
__global__ void add3_kernel(const float* a, const float* b, const float* c, float* out, long n) {
    pdl_wait();
    pdl_launch_dependents();
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __ldcg(a + i) + __ldcg(b + i);
    if (c) v += __ldcg(c + i);
    out[i] = v;
}

struct Factors3 {
    float f[3];
};

// The wide-residual arithmetic shared by write_kernel, read_kernel and write_read_kernel (one expression form,
// so the fused kernel rounds as the separate ones do).
SQ_DEVICE float wr_update(float s, float ret, float wr, float u) { return s * ret + wr * u; }
SQ_DEVICE float rd_mix(const Factors3& f, float s0, float s1, float s2) { return f.f[0] * s0 + f.f[1] * s1 + f.f[2] * s2; }


// mix = sum_i f_i S_i (FP32), then RMSNorm(mix) * w: BF16 out (and FP32 out_f when set).
__global__ void read_kernel(const float* __restrict__ S, Factors3 fac, const float* __restrict__ w, float eps,
                            __nv_bfloat16* out, float* out_f) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float scratch[32];
    __shared__ float mix[D];
    const int t = blockIdx.x;
    const float* s = S + (size_t)t * 3 * D;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float m = rd_mix(fac, s[c], s[D + c], s[2 * D + c]);
        mix[c] = m;
        ss += m * m;
    }
    ss = block_sum_p(ss, scratch);
    const float inv = 1.0f / sqrtf(ss / D + eps);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float y = mix[c] * inv * w[c];
        if (out) out[(size_t)t * D + c] = f2bf(y);
        if (out_f) out_f[(size_t)t * D + c] = y;
    }
}

// S_i = S_i * ret_i + w_i * (u1 + u2) (u2 optional), FP32.
__global__ void write_kernel(float* S, Factors3 ret, Factors3 wr, const float* __restrict__ u1, const float* __restrict__ u2,
                             int ldu) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x;
    float* s = S + (size_t)t * 3 * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        // u through L2, as in write_read_kernel (an input can come from a side stream joined into a PDL launch).
        float u = __ldcg(u1 + (size_t)t * ldu + c);
        if (u2) u += __ldcg(u2 + (size_t)t * ldu + c);
#pragma unroll
        for (int i = 0; i < 3; ++i) s[i * D + c] = wr_update(s[i * D + c], ret.f[i], wr.f[i], u);
    }
}

// y = RMSNorm(x) * w over n columns: BF16 out (and FP32 out_f when set). One block per row.
__global__ void rmsnorm_kernel(const float* __restrict__ x, int ldx, int n, const float* __restrict__ w, float eps,
                               __nv_bfloat16* out, int ldo, float* out_f) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const float* xr = x + (size_t)r * ldx;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) ss += xr[c] * xr[c];
    ss = block_sum_p(ss, scratch);
    const float inv = 1.0f / sqrtf(ss / n + eps);
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float y = xr[c] * inv * w[c];
        if (out) out[(size_t)r * ldo + c] = f2bf(y);
        if (out_f) out_f[(size_t)r * ldo + c] = y;
    }
}

// block_sum_p of two values at once (each with block_sum_p's order, so the same bits), one barrier round.
SQ_DEVICE float2 block_sum2_p(float a, float b, float2* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = (blockDim.x + 31) >> 5;
    a = warp_sum_p(a);
    b = warp_sum_p(b);
    __syncthreads();
    if (lane == 0) scratch[warp] = make_float2(a, b);
    __syncthreads();
    const float2 v = lane < warps ? scratch[lane] : make_float2(0.0f, 0.0f);
    a = warp_sum_p(v.x);
    b = warp_sum_p(v.y);
    __syncthreads();
    return make_float2(a, b);
}

// write_kernel then up to two read_kernels (FP32 outputs) in one block per row (512 threads: the column order
// of both, so the same bits). The norm weights (constants) and S load before the PDL wait: S is written only by
// the write kernels, never by the launch just before one (each kernel waits for its predecessor before it lets
// its dependents start, so everything two launches back has finished); through L2 (in place). Both norms' sums
// take one reduction.
constexpr int WR_T = 512, WR_PER = D / WR_T;
__global__ void __launch_bounds__(WR_T) write_read_kernel(float* S, Factors3 ret, Factors3 wr, const float* __restrict__ u1,
                                                          const float* __restrict__ u2, int ldu, int reads, Factors3 fa,
                                                          const float* __restrict__ wa, float* outa, Factors3 fb,
                                                          const float* __restrict__ wb, float* outb, float eps) {
    float wav[WR_PER], wbv[WR_PER];
#pragma unroll
    for (int j = 0; j < WR_PER; ++j) {
        const int c = threadIdx.x + j * WR_T;
        wav[j] = reads > 0 ? wa[c] : 0.0f;
        wbv[j] = reads > 1 ? wb[c] : 0.0f;
    }
    const int t = blockIdx.x;
    float* s = S + (size_t)t * 3 * D;
    float sv[WR_PER][3];
#pragma unroll
    for (int j = 0; j < WR_PER; ++j)
#pragma unroll
        for (int i = 0; i < 3; ++i) sv[j][i] = __ldcg(s + i * D + threadIdx.x + j * WR_T);
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float2 scratch[32];
    float ma[WR_PER], mb[WR_PER];
    float ssa = 0.0f, ssb = 0.0f;
#pragma unroll
    for (int j = 0; j < WR_PER; ++j) {
        const int c = threadIdx.x + j * WR_T;
        float u = __ldcg(u1 + (size_t)t * ldu + c);
        if (u2) u += __ldcg(u2 + (size_t)t * ldu + c);
        float v[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            v[i] = wr_update(sv[j][i], ret.f[i], wr.f[i], u);
            s[i * D + c] = v[i];
        }
        ma[j] = rd_mix(fa, v[0], v[1], v[2]);
        ssa += ma[j] * ma[j];
        if (reads > 1) {
            mb[j] = rd_mix(fb, v[0], v[1], v[2]);
            ssb += mb[j] * mb[j];
        }
    }
    if (reads == 0) return;
    const float2 ss = block_sum2_p(ssa, ssb, scratch);
    const float ia = 1.0f / sqrtf(ss.x / D + eps);
#pragma unroll
    for (int j = 0; j < WR_PER; ++j) {
        const int c = threadIdx.x + j * WR_T;
        outa[(size_t)t * D + c] = ma[j] * ia * wav[j];
    }
    if (reads < 2) return;
    const float ib = 1.0f / sqrtf(ss.y / D + eps);
#pragma unroll
    for (int j = 0; j < WR_PER; ++j) {
        const int c = threadIdx.x + j * WR_T;
        outb[(size_t)t * D + c] = mb[j] * ib * wbv[j];
    }
}

// LayerNorm with weight and bias over n columns: BF16 out or FP32 out_f. One block per row.
__global__ void layernorm_kernel(const float* __restrict__ x, int ldx, int n, const float* __restrict__ w,
                                 const float* __restrict__ b, float eps, __nv_bfloat16* out, int ldo, float* out_f) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const float* xr = x + (size_t)r * ldx;
    float s = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) s += xr[c];
    const float mu = block_sum_p(s, scratch) / n;
    float v = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float d = xr[c] - mu;
        v += d * d;
    }
    const float inv = 1.0f / sqrtf(block_sum_p(v, scratch) / n + eps);
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float y = (xr[c] - mu) * inv * w[c] + b[c];
        if (out) out[(size_t)r * ldo + c] = f2bf(y);
        if (out_f) out_f[(size_t)r * ldo + c] = y;
    }
}

// relu(c tanh(x / c))^2 in FP32.
SQ_DEVICE float act_sq(float x, float c) {
    const float y = fmaxf(c * tanhf(x / c), 0.0f);
    return y * y;
}

// relu(c tanh(x / c))^2 in FP32 (the dense / shared FFN activation) -> BF16 out and / or FP32 out_f (may be x).
__global__ void act_kernel(const float* x, int ldx, int n, float c, __nv_bfloat16* out, int ldo, float* out_f) {
    pdl_wait();
    pdl_launch_dependents();
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float y2 = act_sq(x[(size_t)r * ldx + i], c);
        if (out) out[(size_t)r * ldo + i] = f2bf(y2);
        if (out_f) out_f[(size_t)r * ldo + i] = y2;
    }
}

// ---- MXFP8 / FP8 group quantizers ---------------------------------------------------------------------

// MXFP8 value of v in a group of 32 with the largest magnitude amax: scale pow2_ceil(amax / 448), E4M3 RTNE.
SQ_DEVICE float mx8(float v, float amax) {
    const float s = pow2_ceil(amax / 448.0f);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    return e4m3(v * inv) * s;
}

// Dynamic MXFP8 of FP32 rows: per 32 consecutive values scale = pow2_ceil(amax / 448), E4M3 RTNE;
// out = the dequantized values (FP32). One warp per group of 32.
__global__ void mxfp8_rows_kernel(const float* __restrict__ x, int ldx, int rows, int n, float* out, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    const int groups = n / 32;
    const long g = (long)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (g >= (long)rows * groups) return;
    const int r = (int)(g / groups), c = (int)(g % groups) * 32 + (threadIdx.x & 31);
    const float v = x[(size_t)r * ldx + c];
    out[(size_t)r * ldo + c] = mx8(v, warp_max_p(fabsf(v)));
}

// FP8 with one power-of-two scale (rounded up) per `group` (128) values: codes [rows, n] E4M3,
// scales [rows, n / group] FP32. One warp per group (4 values per lane).
__global__ void fp8_group_kernel(const float* __restrict__ x, int ldx, int rows, int n, uint8_t* codes, int ldc,
                                 float* scales, int lds, const int* __restrict__ rowoff) {
    pdl_wait();
    pdl_launch_dependents();
    const int groups = n / 128;
    if (rowoff) {
        codes += (size_t)*rowoff * ldc;
        scales += (size_t)*rowoff * lds;
    }
    const long g = (long)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (g >= (long)rows * groups) return;
    const int r = (int)(g / groups), gi = (int)(g % groups), lane = threadIdx.x & 31;
    float v[4];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = x[(size_t)r * ldx + gi * 128 + lane * 4 + j];
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = warp_max_p(amax);
    const float s = pow2_ceil(amax / 448.0f);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) codes[(size_t)r * ldc + gi * 128 + lane * 4 + j] = e4m3_code(v[j] * inv);
    if (lane == 0) scales[(size_t)r * lds + gi] = s;
}

// ---- GDP ------------------------------------------------------------------------------------------------

// Causal depthwise conv (taps: state[0..2] = the three previous raw inputs, then the current one) + SiLU
// over the GCONV channels at column 0 of proj; updates the conv state to the last three raw inputs.
// With `rec` (a verification step): the state after each row t < T - 1 also to rec + t * rec_ld (the same layout).
__global__ void gdp_conv_kernel(const float* __restrict__ proj, int ld, int T, const float* __restrict__ w,
                                float* state, float* out, float* rec, long rec_ld) {
    pdl_wait();
    pdl_launch_dependents();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GCONV) return;
    float x0 = state[c], x1 = state[GCONV + c], x2 = state[2 * GCONV + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float x3 = proj[(size_t)t * ld + c];
        float y = w0 * x0;
        y = fmaf(w1, x1, y);
        y = fmaf(w2, x2, y);
        y = fmaf(w3, x3, y);
        out[(size_t)t * GCONV + c] = silu_p(y);
        x0 = x1;
        x1 = x2;
        x2 = x3;
        if (rec && t < T - 1) {
            float* r = rec + t * rec_ld;
            r[c] = x0;
            r[GCONV + c] = x1;
            r[2 * GCONV + c] = x2;
        }
    }
    state[c] = x0;
    state[GCONV + c] = x1;
    state[2 * GCONV + c] = x2;
}

// gdp_conv_kernel for long chunks without records: grid (channel blocks, token segments of CV_SEG), each output
// with the same taps and FMA order (the same bits). A segment's first inputs are the proj rows before it (or the
// state before row 0); segment 0's threads, which alone read the state, write the new state (the last three raw
// inputs) after reading it.
constexpr int CV_SEG = 64;
__global__ void __launch_bounds__(256) gdp_conv_seg_kernel(const float* __restrict__ proj, int ld, int T, const float* __restrict__ w,
                                                           float* state, float* out) {
    pdl_wait();
    pdl_launch_dependents();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GCONV) return;
    const int t0 = blockIdx.y * CV_SEG, t1 = min(T, t0 + CV_SEG);
    auto raw = [&](int t) { return t >= 0 ? __ldcg(proj + (size_t)t * ld + c) : __ldcg(state + (size_t)(3 + t) * GCONV + c); };
    float x0 = raw(t0 - 3), x1 = raw(t0 - 2), x2 = raw(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
    if (blockIdx.y == 0) n0 = raw(T - 3), n1 = raw(T - 2), n2 = raw(T - 1);
    for (int t = t0; t < t1; ++t) {
        const float x3 = __ldcg(proj + (size_t)t * ld + c);
        float y = w0 * x0;
        y = fmaf(w1, x1, y);
        y = fmaf(w2, x2, y);
        y = fmaf(w3, x3, y);
        out[(size_t)t * GCONV + c] = silu_p(y);
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    if (blockIdx.y == 0) {
        state[c] = n0;
        state[GCONV + c] = n1;
        state[2 * GCONV + c] = n2;
    }
}

// The exact sequential gated DeltaProduct recurrence, one block (256 threads) per head. State [GV x GK]
// FP32 per head: thread (v = tid / 4, quarter = tid % 4) holds S[v][quarter * 32 .. + 32].
// Per token: S *= exp(g); for j < 3: S += beta_j (v_j - S k_j) k_j^T (k_j l2-normalized); o = S q / sqrt(GK).
// conv: [T, GCONV] (q at 0, k at GQ, v at GQ + GKW); gates: decay at proj[:, dcol], beta logits at proj[:, bcol].
// ROWS value rows per block (grid (GH, GV / ROWS)): rows are independent, and each block repeats the per-token
// q / k normalization and gates with the same code, so the bits do not depend on ROWS.
template <int ROWS>
__global__ void __launch_bounds__(ROWS * 4) gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ proj, int ld,
                                                            int dcol, int bcol, const float* __restrict__ a_log,
                                                            const float* __restrict__ dt_bias, float* state, int T, float* out,
                                                            int ldo, float* rec, long rec_ld) {
    constexpr int NW = ROWS * 4 / 32, RPW = 8 / NW;  // warps, roles per warp
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp0 = tid >> 5;
    const int v = blockIdx.y * ROWS + (tid >> 2), qr = tid & 3;
    __shared__ float sq[GK];
    __shared__ float sk[GNH][GK];
    __shared__ float sv[GNH][GV];
    __shared__ float sb[GNH];
    __shared__ float seg;
    // The state (written by this kernel in an earlier step, at least two launches back) and the constants load
    // before the PDL wait; through L2 (an in-place buffer).
    float* st = state + (size_t)h * GV * GK + v * GK + qr * 32;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
        const float4 q4 = __ldcg(reinterpret_cast<const float4*>(st + i));
        S[i] = q4.x, S[i + 1] = q4.y, S[i + 2] = q4.z, S[i + 3] = q4.w;
    }
    const float A = -expf(a_log[h]);
    const float dtb = dt_bias[h];
    const float scale = 1.0f / sqrtf((float)GK);
    // The gates of token 0 too: proj is at least two launches back (the convolution runs between).
    const bool gater = warp0 == 7 % NW && lane == 0;
    auto gates = [&](float gx, const float* gbx) {
        const float x = gx + dtb;
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        seg = expf(A * sp);
#pragma unroll
        for (int j = 0; j < GNH; ++j) sb[j] = sigmoid_p(gbx[j]);
    };
    if (gater && T > 0) {
        float gbx[GNH];
#pragma unroll
        for (int j = 0; j < GNH; ++j) gbx[j] = __ldcg(proj + bcol + h * GNH + j);
        gates(__ldcg(proj + dcol + h), gbx);
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int t = 0; t < T; ++t) {
        const float* row = conv + (size_t)t * GCONV;
        // Roles 0..3 load and l2-normalize q and k_0..k_2 (128 values each, 4 per lane); 4..6 load v_j; 7 gates.
        // A warp's roles (warp0, warp0 + NW, ...) issue all their loads first.
        float xr[RPW][4];
        float gx = 0.0f, gbx[GNH] = {};
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int warp = warp0 + NW * i;
            if (warp < 4) {
                const float* src = warp == 0 ? row + h * GK : row + GQ + (h * GNH + (warp - 1)) * GK;
                const float4 q4 = *reinterpret_cast<const float4*>(src + lane * 4);
                xr[i][0] = q4.x, xr[i][1] = q4.y, xr[i][2] = q4.z, xr[i][3] = q4.w;
            } else if (warp < 7) {
                const float* src = row + GQ + GKW + (h * GNH + (warp - 4)) * GV;
                xr[i][0] = src[lane];
                xr[i][1] = src[lane + 32];
            } else if (lane == 0 && t > 0) {
                const float* pr = proj + (size_t)t * ld;
                gx = pr[dcol + h];
#pragma unroll
                for (int j = 0; j < GNH; ++j) gbx[j] = pr[bcol + h * GNH + j];
            }
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int warp = warp0 + NW * i;
            if (warp < 4) {
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) ss = fmaf(xr[i][j], xr[i][j], ss);
                ss = warp_sum_p(ss);
                const float inv = 1.0f / sqrtf(ss + 1e-6f);
                float* dst = warp == 0 ? sq : sk[warp - 1];
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = xr[i][j] * inv;
            } else if (warp < 7) {
                const int j = warp - 4;
                sv[j][lane] = xr[i][0];
                sv[j][lane + 32] = xr[i][1];
            } else if (lane == 0 && t > 0) {
                gates(gx, gbx);
            }
        }
        __syncthreads();
        const float eg = seg;
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] *= eg;
#pragma unroll
        for (int j = 0; j < GNH; ++j) {
            const float* kj = sk[j] + qr * 32;
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) d = fmaf(S[i], kj[i], d);
            d += __shfl_xor_sync(0xffffffff, d, 1);
            d += __shfl_xor_sync(0xffffffff, d, 2);
            const float delta = sb[j] * (sv[j][v] - d);
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] = fmaf(delta, kj[i], S[i]);
        }
        const float* q = sq + qr * 32;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) o = fmaf(S[i], q[i], o);
        o += __shfl_xor_sync(0xffffffff, o, 1);
        o += __shfl_xor_sync(0xffffffff, o, 2);
        if (qr == 0) out[(size_t)t * ldo + h * GV + v] = o * scale;
        // A verification step keeps every row's state but the last (which goes to `state`).
        if (rec && t < T - 1) {
            float* r = rec + t * rec_ld + (st - state);
#pragma unroll
            for (int i = 0; i < 32; ++i) r[i] = S[i];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = S[i];
}

SQ_DEVICE void cp_async4(void* smem, const void* gmem, bool valid) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(a), "l"(gmem), "r"(valid ? 4 : 0));
}

// Long chunks: gdp_scan_kernel's per-token prologue for all tokens at once, in place: q and k_j l2-normalized
// in conv (the same code, so the same values), and proj[:, dcol + h] = exp(g), proj[:, bcol + 3 h + j] =
// beta_j (nothing else reads those columns or conv); `lg` (optional) [T, GH] = log exp(g). Grid (T, GH), 256
// threads (the scan's 8 roles).
__global__ void __launch_bounds__(256) gdp_prep_kernel(float* conv, float* proj, int ld, int dcol, int bcol,
                                                       const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* lg) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* row = conv + (size_t)t * GCONV;
    if (warp < 4) {
        float* src = warp == 0 ? row + h * GK : row + GQ + (h * GNH + (warp - 1)) * GK;
        float x[4];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = src[lane * 4 + j];
            ss = fmaf(x[j], x[j], ss);
        }
        ss = warp_sum_p(ss);
        const float inv = 1.0f / sqrtf(ss + 1e-6f);
#pragma unroll
        for (int j = 0; j < 4; ++j) src[lane * 4 + j] = x[j] * inv;
    } else if (warp == 7 && lane == 0) {
        float* pr = proj + (size_t)t * ld;
        const float A = -expf(a_log[h]);
        const float x = pr[dcol + h] + dt_bias[h];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        float b[GNH];
#pragma unroll
        for (int j = 0; j < GNH; ++j) b[j] = sigmoid_p(pr[bcol + h * GNH + j]);
        const float lv = A * sp;
        pr[dcol + h] = expf(lv);
        if (lg) lg[(size_t)t * GH + h] = lv;  // the log decay (chunked scan)
#pragma unroll
        for (int j = 0; j < GNH; ++j) pr[bcol + h * GNH + j] = b[j];
    }
}

// The recurrence of gdp_scan_kernel (the same per-row arithmetic, so the same bits) on gdp_prep_kernel's
// output: one warp per (head, 8 value rows), lane (v = lane / 4, quarter = lane % 4). Each token's normalized
// q, k_j (quarters padded to 36 floats against bank conflicts), the 8 rows' v_j and the gates are staged
// GS_D tokens ahead with cp.async.
constexpr int GS_QK = 4 * 36, GS_SLOT = 4 * GS_QK + 3 * 8 + 4 + 4;  // floats per slot (16 B multiple)

constexpr int GC_C = 16, GC_L = 3 * GC_C;  // chunked scan: tokens per chunk, Householder steps per chunk

// Chunk c of a step of T tokens whose first chunk has f tokens (f = 0: all chunks full): tokens [c0, c1).
SQ_DEVICE void gc_range(int c, int T, int f, int& c0, int& c1) {
    c0 = f > 0 ? (c == 0 ? 0 : f + (c - 1) * GC_C) : c * GC_C;
    c1 = min(T, f > 0 && c == 0 ? f : c0 + GC_C);
}

// bnd (chunked scan): block z runs chunk z (gc_range with f) from its boundary state bnd [chunk, GH, GV, GK];
// the state is left to the chain.
// D: tokens staged ahead (the chunked scan's many short blocks: a small ring, so more blocks fit an SM).
template <int GS_D>
__global__ void __launch_bounds__(32) gdp_scan_seq_kernel(const float* __restrict__ conv, const float* __restrict__ proj, int ld,
                                                          int dcol, int bcol, float* state, int T, float* out, int ldo,
                                                          const float* bnd, int f, int nch) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ __align__(16) float ring[GS_D][GS_SLOT];
    const int h = blockIdx.x, lane = threadIdx.x, v8 = lane >> 2, qr = lane & 3, v = blockIdx.y * 8 + v8;
    float* st = state + (size_t)h * GV * GK + v * GK + qr * 32;
    int t0 = 0, t1 = T;
    if (bnd) gc_range(blockIdx.z, T, f, t0, t1);
    const float* s0 = bnd ? bnd + (((size_t)blockIdx.z * GH + h) * GV + v) * GK + qr * 32 : st;
    auto issue = [&](int t) {
        float* slot = ring[t % GS_D];
        const bool ok = t < t1;
        const int tt = ok ? t : 0;
        const float* row = conv + (size_t)tt * GCONV;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int quarter = lane >> 3, piece = lane & 7;
            const float* src = (r == 0 ? row + h * GK : row + GQ + (h * GNH + r - 1) * GK) + quarter * 32 + piece * 4;
            cp_async16(slot + r * GS_QK + quarter * 36 + piece * 4, src, ok);
        }
        if (lane < 6) {
            const int j = lane >> 1, half = lane & 1;
            cp_async16(slot + 4 * GS_QK + j * 8 + half * 4, row + GQ + GKW + (h * GNH + j) * GV + blockIdx.y * 8 + half * 4, ok);
        }
    };
    // Gates (4 B each, written in place by gdp_prep_kernel): __ldcg into a register at issue, stored into the
    // slot one token later (L2 reads: no stale L1 lines across the PDL boundary).
    float gpend = 0.0f;
    int gslot = -1;
    auto gate_load = [&](int t) {
        if (gslot >= 0 && lane >= 6 && lane < 10) ring[gslot][4 * GS_QK + 24 + lane - 6] = gpend;
        gslot = t < t1 ? t % GS_D : -1;
        if (t < t1 && lane >= 6 && lane < 10) {
            const float* pr = proj + (size_t)t * ld;
            gpend = __ldcg(lane == 6 ? pr + dcol + h : pr + bcol + h * GNH + lane - 7);
        }
    };
#pragma unroll 1
    for (int t = t0; t < t0 + GS_D - 1; ++t) {
        issue(t);
        gate_load(t);
        cp_async_commit();
    }
    gate_load(t1);  // stores token t0 + GS_D - 2's gates
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = bnd ? __ldcg(s0 + i) : s0[i];
    const float scale = 1.0f / sqrtf((float)GK);
#pragma unroll 1
    for (int t = t0; t < t1; ++t) {
        cp_async_wait<GS_D - 2>();
        __syncwarp();
        issue(t + GS_D - 1);
        cp_async_commit();
        gate_load(t + GS_D - 1);
        __syncwarp();
        const float* slot = ring[t % GS_D];
        const float* g = slot + 4 * GS_QK + 24;
        const float eg = g[0];
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] *= eg;
#pragma unroll
        for (int j = 0; j < GNH; ++j) {
            const float* kj = slot + (j + 1) * GS_QK + qr * 36;
            float kv[32];
#pragma unroll
            for (int i = 0; i < 32; i += 4) *reinterpret_cast<float4*>(kv + i) = *reinterpret_cast<const float4*>(kj + i);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) d = fmaf(S[i], kv[i], d);
            d += __shfl_xor_sync(0xffffffff, d, 1);
            d += __shfl_xor_sync(0xffffffff, d, 2);
            const float delta = g[1 + j] * (slot[4 * GS_QK + j * 8 + v8] - d);
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] = fmaf(delta, kv[i], S[i]);
        }
        const float* q = slot + qr * 36;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) o = fmaf(S[i], q[i], o);
        o += __shfl_xor_sync(0xffffffff, o, 1);
        o += __shfl_xor_sync(0xffffffff, o, 2);
        if (qr == 0) out[(size_t)t * ldo + h * GV + v] = o * scale;
        __syncwarp();
    }
    cp_async_wait<0>();
    if (bnd) return;  // chunked: the chain writes the state
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = S[i];
}

// ---- Chunked GDP scan (long steps) -----------------------------------------------------------------------------
//
// The recurrence as the gated delta rule over the 3 T Householder steps (step i = 3 t + j: key k_j, value v_j,
// beta_j, log decay lg_t on j = 0): in a chunk of L steps from state S0, with G_i the cumulative log decay,
// gamma_i = exp(G_i) and A_ij = beta_i exp(G_i - G_j) (k_i . k_j) for j < i,
//   (I + A) U = R,  R_i = beta_i (v_i - gamma_i S0 k_i),  S_L = gamma_L S0 + sum_i exp(G_L - G_i) u_i k_i^T.
// Chunks of GC_C tokens at absolute positions that are multiples of GC_C. Only the states at chunk boundaries
// come from this form (the chain, sequential over chunks); each chunk's outputs and its last state come from
// gdp_scan_seq_kernel's sequential steps from its boundary state, all chunks at once. The boundary states carry
// far less rounding over long ranges than token-by-token updates, and outputs keep the sequential steps'
// self-correcting rounding. G in FP64 (no cancellation in G_i - G_j for fast decays), the rest FP32; U by
// forward substitution (stable; an explicit inverse of I + A is not).

// Per (chunk, head): A^T [GC_L, GC_L] (AT[j GC_L + i] = A_ij, j < i), gamma [GC_L], exp(G_L - G_i) [GC_L].
__global__ void __launch_bounds__(256) gdp_chunk_a_kernel(const float* conv, const float* proj, int ld, int bcol, const float* lg, int T,
                                                          int f, float* abuf, float* gbuf) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ __align__(16) float K[GC_L][GK + 4];
    __shared__ double G[GC_L];
    __shared__ float b[GC_L];
    const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    int c0, c1;
    gc_range(c, T, f, c0, c1);
    const int l = 3 * (c1 - c0);
    for (int i = tid; i < l * (GK / 4); i += 256) {
        const int r = i / (GK / 4), q4 = i % (GK / 4), tt = r / 3, j = r % 3;
        *reinterpret_cast<float4*>(&K[r][q4 * 4]) = __ldcg(reinterpret_cast<const float4*>(conv + (size_t)(c0 + tt) * GCONV + GQ + (h * GNH + j) * GK) + q4);
    }
    if (tid < l) b[tid] = __ldcg(proj + (size_t)(c0 + tid / 3) * ld + bcol + h * GNH + tid % 3);
    if (tid == 0) {
        double g = 0.0;
        for (int i = 0; i < l; ++i) {
            if (i % 3 == 0) g += (double)__ldcg(lg + (size_t)(c0 + i / 3) * GH + h);
            G[i] = g;
        }
    }
    __syncthreads();
    float* gb = gbuf + ((size_t)c * GH + h) * 2 * GC_L;
    if (tid < l) {
        gb[tid] = expf((float)G[tid]);
        gb[GC_L + tid] = expf((float)(G[l - 1] - G[tid]));
    }
    float* at = abuf + ((size_t)c * GH + h) * GC_L * GC_L;
    for (int p = tid; p < l * l; p += 256) {
        const int i = p / l, j = p % l;
        if (j >= i) continue;
        float kk = 0.0f;
#pragma unroll 8
        for (int q4 = 0; q4 < GK / 4; ++q4) {
            const float4 x = *reinterpret_cast<const float4*>(&K[i][q4 * 4]), y = *reinterpret_cast<const float4*>(&K[j][q4 * 4]);
            kk = fmaf(x.x, y.x, kk);
            kk = fmaf(x.y, y.y, kk);
            kk = fmaf(x.z, y.z, kk);
            kk = fmaf(x.w, y.w, kk);
        }
        at[j * GC_L + i] = (b[i] * expf((float)(G[i] - G[j]))) * kk;
    }
}

// Sums over the 32 lanes of x[0 .. N) (N a power of two <= 32), scattered: lane l returns the sum of index l % N.
template <int N>
SQ_DEVICE float gc_reduce_scatter(float (&x)[N], int lane) {
    if constexpr (N < 32) {
#pragma unroll
        for (int i = 0; i < N; ++i) x[i] += __shfl_xor_sync(0xffffffffu, x[i], N);
#pragma unroll
        for (int s2 = 2 * N; s2 < 32; s2 <<= 1)
#pragma unroll
            for (int i = 0; i < N; ++i) x[i] += __shfl_xor_sync(0xffffffffu, x[i], s2);
    }
#pragma unroll
    for (int s = N / 2; s >= 1; s >>= 1) {
        const bool up = lane & s;
#pragma unroll
        for (int i = 0; i < s; ++i) {
            const float send = up ? x[i] : x[i + s], keep = up ? x[i + s] : x[i];
            x[i] = keep + __shfl_xor_sync(0xffffffffu, send, s);
        }
    }
    return x[0];
}

// The chain: per (head, GCH_R state rows), one warp per row, chunk after chunk (and the step's last state into
// `state`): stores the boundary state, then
// R_i = beta_i (v_i - gamma_i k_i . S) (lane i % 32), U by forward substitution, S = gamma_L S + sum_i exp(G_L -
// G_i) u_i k_i (lane: 4 columns). The next chunk's keys, A^T and gammas load into the other buffer meanwhile.
constexpr int GCH_R = 16;
struct GcBuf {
    float K[GC_L][GK + 4];
    float AT[GC_L * GC_L];
    float g[2 * GC_L];
};
constexpr size_t GCH_SMEM = 2 * sizeof(GcBuf) + GCH_R * GC_L * sizeof(float);

__global__ void __launch_bounds__(GCH_R * 32) gdp_chunk_chain_kernel(const float* conv, const float* proj, int ld, int bcol, const float* abuf,
                                                                     const float* gbuf, float* state, int T, int f, int nch, float* bnd) {
    pdl_wait();
    pdl_launch_dependents();
    extern __shared__ __align__(16) uint8_t gc_smem[];
    GcBuf* buf = reinterpret_cast<GcBuf*>(gc_smem);
    float* wsm = reinterpret_cast<float*>(gc_smem + 2 * sizeof(GcBuf)) + (threadIdx.x >> 5) * GC_L;
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int v = blockIdx.y * GCH_R + warp;
    float4 S = __ldcg(reinterpret_cast<const float4*>(state + ((size_t)h * GV + v) * GK) + lane);
    auto load = [&](int c, int bi) {
        int c0, c1;
        gc_range(c, T, f, c0, c1);
        const int l = 3 * (c1 - c0);
        GcBuf& B = buf[bi];
        for (int i = tid; i < l * (GK / 4); i += GCH_R * 32) {
            const int r = i / (GK / 4), q4 = i % (GK / 4), tt = r / 3, j = r % 3;
            cp_async16(&B.K[r][q4 * 4], conv + (size_t)(c0 + tt) * GCONV + GQ + (h * GNH + j) * GK + q4 * 4, true);
        }
        const float* at = abuf + ((size_t)c * GH + h) * GC_L * GC_L;
        for (int i = tid; i < GC_L * GC_L / 4; i += GCH_R * 32) cp_async16(B.AT + 4 * i, at + 4 * i, true);
        const float* g = gbuf + ((size_t)c * GH + h) * 2 * GC_L;
        for (int i = tid; i < 2 * GC_L / 4; i += GCH_R * 32) cp_async16(B.g + 4 * i, g + 4 * i, true);
    };
    load(0, 0);
    cp_async_commit();
#pragma unroll 1
    for (int c = 0; c < nch; ++c) {
        int c0, c1;
        gc_range(c, T, f, c0, c1);
        const int l = 3 * (c1 - c0);
        *reinterpret_cast<float4*>(bnd + (((size_t)c * GH + h) * GV + v) * GK + lane * 4) = S;
        // This lane's steps i = lane and 32 + lane (lane < 16): value and beta.
        float vv[2] = {0.0f, 0.0f}, bb[2] = {0.0f, 0.0f};
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int i = lane + 32 * s2;
            if (i < l) {
                const int tt = i / 3, j = i % 3;
                vv[s2] = __ldcg(conv + (size_t)(c0 + tt) * GCONV + GQ + GKW + (h * GNH + j) * GV + v);
                bb[s2] = __ldcg(proj + (size_t)(c0 + tt) * ld + bcol + h * GNH + j);
            }
        }
        if (c + 1 < nch) load(c + 1, (c + 1) & 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const GcBuf& B = buf[c & 1];
        // k_i . S for all i: lane partials over its 4 columns, reduced and scattered (lane i % 32).
        float x[32], y[16];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float4 k = *reinterpret_cast<const float4*>(&B.K[i][lane * 4]);
            x[i] = i < l ? fmaf(k.w, S.w, fmaf(k.z, S.z, fmaf(k.y, S.y, k.x * S.x))) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 k = *reinterpret_cast<const float4*>(&B.K[32 + i][lane * 4]);
            y[i] = 32 + i < l ? fmaf(k.w, S.w, fmaf(k.z, S.z, fmaf(k.y, S.y, k.x * S.x))) : 0.0f;
        }
        const float p0 = gc_reduce_scatter<32>(x, lane), p1 = gc_reduce_scatter<16>(y, lane);
        float r0 = lane < l ? bb[0] * (vv[0] - B.g[lane] * p0) : 0.0f;
        float r1 = lane < 16 && 32 + lane < l ? bb[1] * (vv[1] - B.g[32 + lane] * p1) : 0.0f;
        // Forward substitution: u_j final once reached; later steps subtract A_ij u_j.
#pragma unroll 1
        for (int j = 0; j < l; ++j) {
            const float uj = __shfl_sync(0xffffffffu, j < 32 ? r0 : r1, j & 31);
            const float* a = B.AT + j * GC_L;
            if (lane > j && lane < l) r0 = fmaf(-a[lane], uj, r0);
            if (lane < 16 && 32 + lane > j && 32 + lane < l) r1 = fmaf(-a[32 + lane], uj, r1);
        }
        if (lane < l) wsm[lane] = B.g[GC_L + lane] * r0;
        if (lane < 16 && 32 + lane < l) wsm[32 + lane] = B.g[GC_L + 32 + lane] * r1;
        __syncwarp();
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 4
        for (int i = 0; i < l; ++i) {
            const float w = wsm[i];
            const float4 k = *reinterpret_cast<const float4*>(&B.K[i][lane * 4]);
            acc.x = fmaf(w, k.x, acc.x);
            acc.y = fmaf(w, k.y, acc.y);
            acc.z = fmaf(w, k.z, acc.z);
            acc.w = fmaf(w, k.w, acc.w);
        }
        const float gl = B.g[l - 1];
        S = make_float4(fmaf(gl, S.x, acc.x), fmaf(gl, S.y, acc.y), fmaf(gl, S.z, acc.z), fmaf(gl, S.w, acc.w));
        __syncthreads();
    }
    cp_async_wait<0>();
    // The step's last state (the next step starts from it, so a split at a chunk boundary keeps the bits).
    *reinterpret_cast<float4*>(state + ((size_t)h * GV + v) * GK + lane * 4) = S;
}

// ---- Fused-update GDP scan (long chunks) ---------------------------------------------------------------------
//
// The three Householder updates of a token need the state only through dot products: with S0 = exp(g) S,
//   d1 = S0 k1, d2 = S0 k2 + delta1 (k1 . k2), d3 = S0 k3 + delta1 (k1 . k3) + delta2 (k2 . k3),
//   delta_j = beta_j (v_j - d_j), S' = S0 + sum_j delta_j k_j^T, o = S0 q + sum_j delta_j (k_j . q),
// the same function as gdp_scan_kernel's sequential steps (FP32 throughout; different rounding). The four dot
// products on S0 are independent, which shortens the per-token dependency chain about threefold.
//
// gdp_prep2_kernel: per (token, head) q and k_j l2-normalized in place in conv (as gdp_prep_kernel), and
// gk[t][h] = {exp(g), beta_1..3, k1.k2, k1.k3, k2.k3, q.k1, q.k2, q.k3, 0, 0} (FP32, GK_ROW floats).
constexpr int GK_ROW = 12;
__global__ void __launch_bounds__(128) gdp_prep2_kernel(float* conv, const float* __restrict__ proj, int ld, int dcol, int bcol,
                                                        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* gk) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float nv[4][GK];
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* row = conv + (size_t)t * GCONV;
    float* src = warp == 0 ? row + h * GK : row + GQ + (h * GNH + (warp - 1)) * GK;
    float x[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __ldcg(src + lane * 4 + j);
        ss = fmaf(x[j], x[j], ss);
    }
    ss = warp_sum_p(ss);
    const float inv = 1.0f / sqrtf(ss + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        src[lane * 4 + j] = x[j] * inv;
        nv[warp][lane * 4 + j] = x[j] * inv;
    }
    __syncthreads();
    float* out = gk + ((size_t)t * GH + h) * GK_ROW;
    // Warps 0, 1: three dot products each ({k1.k2, k1.k3, k2.k3}, {q.k1, q.k2, q.k3}).
    if (warp < 2) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int a = warp == 0 ? (p < 2 ? 1 : 2) : 0, b = warp == 0 ? (p == 0 ? 2 : 3) : p + 1;
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) d = fmaf(nv[a][lane * 4 + j], nv[b][lane * 4 + j], d);
            d = warp_sum_p(d);
            if (lane == 0) out[4 + 3 * warp + p] = d;
        }
    } else if (warp == 3 && lane == 0) {
        const float* pr = proj + (size_t)t * ld;
        const float A = -expf(a_log[h]);
        const float xg = __ldcg(pr + dcol + h) + dt_bias[h];
        const float sp = xg > 20.0f ? xg : log1pf(expf(xg));
        out[0] = expf(A * sp);
#pragma unroll
        for (int j = 0; j < GNH; ++j) out[1 + j] = sigmoid_p(__ldcg(pr + bcol + h * GNH + j));
        out[10] = 0.0f;
        out[11] = 0.0f;
    }
}

// The recurrence: block = (head, GF_R value rows), one warp per row, lane l holding the row's k elements 4 l .. 4 l + 3.
// Each token's q, k_1..3, the block's v_j and its gk row are staged GF_D tokens ahead with cp.async; the block syncs
// once per GF_G tokens. (One row per warp keeps every scheduler of the 188 SMs busy with short per-token chains.)
constexpr int GF_R = 8, GF_D = 16, GF_G = 4, GF_SLOT = 4 * GK + 3 * GF_R + GK_ROW + 4;  // 552 floats per token
static_assert(GF_SLOT % 4 == 0, "16-byte slots");
__global__ void __launch_bounds__(GF_R * 32) gdp_scan_fused_kernel(const float* conv, const float* gk, float* state, int T, float* out, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ __align__(16) float ring[GF_D][GF_SLOT];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int v = blockIdx.y * GF_R + warp;
    float* st = state + ((size_t)h * GV + v) * GK;
    auto issue = [&](int t) {
        float* slot = ring[t % GF_D];
        const bool ok = t < T;
        const float* row = conv + (size_t)(ok ? t : 0) * GCONV;
        if (tid < 128) {  // q, k1..3: 128 chunks of 16 B
            const int vec = tid >> 5, piece = tid & 31;
            cp_async16(slot + vec * GK + piece * 4, (vec == 0 ? row + h * GK : row + GQ + (h * GNH + vec - 1) * GK) + piece * 4, ok);
        } else if (tid < 128 + 3 * GF_R / 4) {  // v_j of the block's rows
            const int c = tid - 128, j = c / (GF_R / 4), q = c % (GF_R / 4);
            cp_async16(slot + 4 * GK + j * GF_R + q * 4, row + GQ + GKW + (h * GNH + j) * GV + blockIdx.y * GF_R + q * 4, ok);
        } else if (tid < 128 + 3 * GF_R / 4 + 3) {
            const int c = tid - 128 - 3 * GF_R / 4;
            cp_async16(slot + 4 * GK + 3 * GF_R + c * 4, gk + ((size_t)(ok ? t : 0) * GH + h) * GK_ROW + c * 4, ok);
        }
    };
#pragma unroll 1
    for (int t = 0; t < GF_D - GF_G; ++t) {
        issue(t);
        cp_async_commit();
    }
    float4 S = *reinterpret_cast<const float4*>(st + 4 * lane);
    const float scale = 1.0f / sqrtf((float)GK);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        if (t % GF_G == 0) {
            cp_async_wait<GF_D - 2 * GF_G>();
            __syncthreads();
#pragma unroll 1
            for (int u = 0; u < GF_G; ++u) {
                issue(t + GF_D - GF_G + u);
                cp_async_commit();
            }
        }
        const float* slot = ring[t % GF_D];
        const float4 g0 = *reinterpret_cast<const float4*>(slot + 4 * GK + 3 * GF_R);
        const float4 g1 = *reinterpret_cast<const float4*>(slot + 4 * GK + 3 * GF_R + 4);
        const float4 g2 = *reinterpret_cast<const float4*>(slot + 4 * GK + 3 * GF_R + 8);
        const float4 kq = *reinterpret_cast<const float4*>(slot + 4 * lane);
        const float4 k1 = *reinterpret_cast<const float4*>(slot + GK + 4 * lane);
        const float4 k2 = *reinterpret_cast<const float4*>(slot + 2 * GK + 4 * lane);
        const float4 k3 = *reinterpret_cast<const float4*>(slot + 3 * GK + 4 * lane);
        const float v1 = slot[4 * GK + warp], v2 = slot[4 * GK + GF_R + warp], v3 = slot[4 * GK + 2 * GF_R + warp];
        S.x *= g0.x;
        S.y *= g0.x;
        S.z *= g0.x;
        S.w *= g0.x;
        float dq = fmaf(S.w, kq.w, fmaf(S.z, kq.z, fmaf(S.y, kq.y, S.x * kq.x)));
        float d1 = fmaf(S.w, k1.w, fmaf(S.z, k1.z, fmaf(S.y, k1.y, S.x * k1.x)));
        float e2 = fmaf(S.w, k2.w, fmaf(S.z, k2.z, fmaf(S.y, k2.y, S.x * k2.x)));
        float e3 = fmaf(S.w, k3.w, fmaf(S.z, k3.z, fmaf(S.y, k3.y, S.x * k3.x)));
        {
            // The four warp sums with 9 shuffles: the first two rounds halve the values each lane carries (lanes
            // 8 j .. 8 j + 7 end with sum j), then the three that every lane needs are broadcast; dq stays in lane 0.
            const bool hi = lane & 16, b3 = lane & 8;
            const float r0 = __shfl_xor_sync(0xffffffffu, hi ? dq : e2, 16);
            const float r1 = __shfl_xor_sync(0xffffffffu, hi ? d1 : e3, 16);
            const float p0 = (hi ? e2 : dq) + r0, p1 = (hi ? e3 : d1) + r1;
            float c = (b3 ? p1 : p0) + __shfl_xor_sync(0xffffffffu, b3 ? p0 : p1, 8);
            c += __shfl_xor_sync(0xffffffffu, c, 4);
            c += __shfl_xor_sync(0xffffffffu, c, 2);
            c += __shfl_xor_sync(0xffffffffu, c, 1);
            dq = c;
            d1 = __shfl_sync(0xffffffffu, c, 8);
            e2 = __shfl_sync(0xffffffffu, c, 16);
            e3 = __shfl_sync(0xffffffffu, c, 24);
        }
        // g0 = {exp(g), beta_1..3}, g1 = {k1.k2, k1.k3, k2.k3, q.k1}, g2 = {q.k2, q.k3, 0, 0}
        const float dl1 = g0.y * (v1 - d1);
        const float d2 = fmaf(dl1, g1.x, e2);
        const float dl2 = g0.z * (v2 - d2);
        const float d3 = fmaf(dl2, g1.z, fmaf(dl1, g1.y, e3));
        const float dl3 = g0.w * (v3 - d3);
        const float o = fmaf(dl3, g2.y, fmaf(dl2, g2.x, fmaf(dl1, g1.w, dq)));
        S.x = fmaf(dl3, k3.x, fmaf(dl2, k2.x, fmaf(dl1, k1.x, S.x)));
        S.y = fmaf(dl3, k3.y, fmaf(dl2, k2.y, fmaf(dl1, k1.y, S.y)));
        S.z = fmaf(dl3, k3.z, fmaf(dl2, k2.z, fmaf(dl1, k1.z, S.z)));
        S.w = fmaf(dl3, k3.w, fmaf(dl2, k2.w, fmaf(dl1, k1.w, S.w)));
        if (lane == 0) out[(size_t)t * ldo + h * GV + v] = o * scale;
    }
    cp_async_wait<0>();
    *reinterpret_cast<float4*>(st + 4 * lane) = S;
}

// y = RMSNorm_64(o * silu(z)) * w per (token, head): BF16 [T, GH * GV]. One warp per (token, head).
__global__ void gdp_gated_norm_kernel(const float* __restrict__ o, int ldo, const float* __restrict__ z, int ldz,
                                      const float* __restrict__ w, float eps, int T, __nv_bfloat16* out, float* out_f) {
    const long g = (long)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const bool live = g < (long)T * GH;
    const int t = live ? (int)(g / GH) : 0, h = live ? (int)(g % GH) : 0, lane = threadIdx.x & 31;
    // The weights and silu(z) before the PDL wait: z comes from the projections, at least two launches back
    // (through L2: the workspace is reused).
    float zs[2], wv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = h * GV + lane + 32 * j;
        zs[j] = silu_p(__ldcg(z + (size_t)t * ldz + c));
        wv[j] = w[c];
    }
    pdl_wait();
    pdl_launch_dependents();
    if (!live) return;
    float x[2];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = h * GV + lane + 32 * j;
        x[j] = o[(size_t)t * ldo + c] * zs[j];
        ss = fmaf(x[j], x[j], ss);
    }
    ss = warp_sum_p(ss);
    const float inv = 1.0f / sqrtf(ss / GV + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = h * GV + lane + 32 * j;
        const float y = x[j] * inv * wv[j];
        if (out) out[(size_t)t * GH * GV + c] = f2bf(y);
        if (out_f) out_f[(size_t)t * GH * GV + c] = y;
    }
}

// ---- sparse MQA: indexer scores, exact top-k, attention ---------------------------------------------------

// score[r, s] = sum_h w_h relu(ks_s * (q8_h . k8_s)) for keys s <= pos0 + r (nothing written beyond), w_h = wts_h qs_h c.
// q codes [T, IH * ID] E4M3 with scales qs [T, IH]; wts FP32 at proj[:, wcol]; key codes [*, ID] with scale ks.
// Grid (key tiles of 128, rows); rows whose query sees <= k keys are skipped (all keys selected).
__global__ void index_scores_kernel(const uint8_t* __restrict__ qc, const float* __restrict__ qs, const float* __restrict__ proj,
                                    int ld, int wcol, const uint8_t* __restrict__ kc, const float* __restrict__ ks, int pos0, const int* __restrict__ dpos,
                                    int topk, float* scores, long lds) {
    pdl_wait();
    pdl_launch_dependents();
    if (dpos) pos0 += *dpos;
    const int r = blockIdx.y;
    const int nkeys = pos0 + r + 1;
    if (nkeys <= topk) return;
    __shared__ float q[IH * ID];
    __shared__ float wh[IH];
    for (int i = threadIdx.x; i < IH * ID; i += blockDim.x) q[i] = e4m3_value(qc[(size_t)r * IH * ID + i]);
    if (threadIdx.x < IH)
        wh[threadIdx.x] = proj[(size_t)r * ld + wcol + threadIdx.x] * qs[(size_t)r * IH + threadIdx.x] *
                          (1.0f / sqrtf((float)ID)) * 0.5f;
    __syncthreads();
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int ntiles = (nkeys + blockDim.x - 1) / blockDim.x;
    if ((int)blockIdx.x >= ntiles) return;
    // Only the row's own keys are written: the row stride may be shorter than the last tile.
    if (s < nkeys) {
        const uint8_t* kr = kc + (size_t)s * ID;
        float k[ID];
#pragma unroll
        for (int i = 0; i < ID; i += 16) {
            const uint4 v = *reinterpret_cast<const uint4*>(kr + i);
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
#pragma unroll
            for (int j = 0; j < 16; ++j) k[i + j] = e4m3_value(b[j]);
        }
        const float sc = ks[s];
        float out = 0.0f;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < ID; ++i) d = fmaf(q[h * ID + i], k[i], d);
            out = fmaf(wh[h], fmaxf(d * sc, 0.0f), out);
        }
        scores[(size_t)r * lds + s] = out;
    }
}

// index_scores_kernel for IS_R rows per block (the same per-score arithmetic, so the same bits): each thread's
// key is loaded once for all the block's rows, whose queries sit in shared memory.
constexpr int IS_R = 8;

__global__ void __launch_bounds__(128) index_scores_rows_kernel(const uint8_t* __restrict__ qc, const float* __restrict__ qs,
                                                                const float* __restrict__ proj, int ld, int wcol,
                                                                const uint8_t* __restrict__ kc, const float* __restrict__ ks, int pos0,
                                                                const int* __restrict__ dpos, int T, int topk, float* scores, long lds) {
    pdl_wait();
    pdl_launch_dependents();
    if (dpos) pos0 += *dpos;
    const int r0 = blockIdx.y * IS_R, rows = min(IS_R, T - r0);
    const int last = pos0 + r0 + rows;  // the last row's key count
    if (last <= topk) return;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if ((int)blockIdx.x * (int)blockDim.x >= last) return;
    __shared__ float q[IS_R][IH * ID];
    __shared__ float wh[IS_R][IH];
    for (int i = threadIdx.x; i < rows * IH * ID; i += blockDim.x) q[i / (IH * ID)][i % (IH * ID)] = e4m3_value(qc[(size_t)r0 * IH * ID + i]);
    if (threadIdx.x < rows * IH) {
        const int rr = threadIdx.x / IH, h = threadIdx.x % IH, r = r0 + rr;
        wh[rr][h] = proj[(size_t)r * ld + wcol + h] * qs[(size_t)r * IH + h] * (1.0f / sqrtf((float)ID)) * 0.5f;
    }
    __syncthreads();
    if (s >= last) return;
    const uint8_t* kr = kc + (size_t)s * ID;
    float k[ID];
#pragma unroll
    for (int i = 0; i < ID; i += 16) {
        const uint4 v = *reinterpret_cast<const uint4*>(kr + i);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
#pragma unroll
        for (int j = 0; j < 16; ++j) k[i + j] = e4m3_value(b[j]);
    }
    const float sc = ks[s];
#pragma unroll 1
    for (int rr = 0; rr < rows; ++rr) {
        const int nkeys = pos0 + r0 + rr + 1;
        if (nkeys <= topk || s >= nkeys) continue;
        float out = 0.0f;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < ID; ++i) d = fmaf(q[rr][h * ID + i], k[i], d);
            out = fmaf(wh[rr][h], fmaxf(d * sc, 0.0f), out);
        }
        scores[(size_t)(r0 + rr) * lds + s] = out;
    }
}

SQ_DEVICE unsigned order_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Block-wide exclusive scan of two counters (1024 threads); returns the block totals.
SQ_DEVICE void scan2(int a, int b, int& ea, int& eb, int& ta, int& tb, int* sm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int ia = a, ib = b;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int xa = __shfl_up_sync(0xffffffff, ia, o), xb = __shfl_up_sync(0xffffffff, ib, o);
        if (lane >= o) {
            ia += xa;
            ib += xb;
        }
    }
    if (lane == 31) {
        sm[warp] = ia;
        sm[32 + warp] = ib;
    }
    __syncthreads();
    if (warp == 0) {
        int va = sm[lane], vb = sm[32 + lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int xa = __shfl_up_sync(0xffffffff, va, o), xb = __shfl_up_sync(0xffffffff, vb, o);
            if (lane >= o) {
                va += xa;
                vb += xb;
            }
        }
        sm[64 + lane] = va;
        sm[96 + lane] = vb;
    }
    __syncthreads();
    const int pa = warp ? sm[64 + warp - 1] : 0, pb = warp ? sm[96 + warp - 1] : 0;
    ea = pa + ia - a;
    eb = pb + ib - b;
    ta = sm[64 + 31];
    tb = sm[96 + 31];
    __syncthreads();
}

// Per row r (query at position pos0 + r, n = pos0 + r + 1 keys): the indices of the top k scores (ties: the
// lower index), in ascending index order; all n indices when n <= k. sel [rows, k], count [rows].
__global__ void __launch_bounds__(1024) select_kernel(const float* __restrict__ scores, long lds, int pos0, const int* __restrict__ dpos, int k, int* sel,
                                                       int* count) {
    pdl_wait();
    pdl_launch_dependents();
    if (dpos) pos0 += *dpos;
    const int r = blockIdx.x, tid = threadIdx.x;
    const int n = pos0 + r + 1;
    int* out = sel + (size_t)r * k;
    if (n <= k) {
        for (int i = tid; i < n; i += blockDim.x) out[i] = i;
        if (tid == 0) count[r] = n;
        return;
    }
    const float* x = scores + (size_t)r * lds;
    __shared__ int hist[256];
    __shared__ int sm[128];
    __shared__ unsigned s_prefix;
    __shared__ int s_need;
    unsigned prefix = 0, mask = 0;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += blockDim.x) {
            const unsigned key = order_key(x[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, d = 255;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            s_prefix = prefix | ((unsigned)d << shift);
            s_need = need - acc;
        }
        __syncthreads();
        prefix = s_prefix;
        need = s_need;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix is the k-th largest key; take every larger key and the first `need` equal ones, in index order.
    const unsigned thr = prefix;
    int gt_base = 0, eq_base = 0;
    for (int base = 0; base < n; base += blockDim.x) {
        const int i = base + tid;
        unsigned key = 0;
        if (i < n) key = order_key(x[i]);
        const int gt = i < n && key > thr, eq = i < n && key == thr;
        int egt, eeq, tgt, teq;
        scan2(gt, eq, egt, eeq, tgt, teq, sm);
        const int before_gt = gt_base + egt, before_eq = eq_base + eeq;
        if (gt || (eq && before_eq < need)) out[before_gt + min(before_eq, need)] = i;
        gt_base += tgt;
        eq_base += teq;
    }
    if (tid == 0) count[r] = k;
}

// select_kernel for few rows (decode): a cluster of SC_CL blocks per row, block q owning the contiguous slice
// [q per, (q + 1) per) of the row's keys. Radix passes of 11, 11 and 10 bits: each block histograms its slice,
// the histograms are summed over the cluster through distributed shared memory (block q sums bins
// [q SC_SLICE, (q + 1) SC_SLICE)), and every block makes the same decision. A pass that takes its whole bin
// ends the search (no ties left to break: the set is the same as with all 32 bits resolved). The compaction
// counts the lower blocks' keys above / at the threshold, so the output is select_kernel's exactly. Scores are
// read from L2 on every pass (__ldcg; the indexer has just written them), so any row length works.
namespace cg = cooperative_groups;
constexpr int SC_CL = 8, SC_T = 512, SC_BINS = 2048, SC_SLICE = SC_BINS / SC_CL;

// Inclusive scan of one int over the SC_T threads of the block; `sm` holds >= 32 ints.
SQ_DEVICE int sc_scan(int v, int* sm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sm[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < SC_T / 32 ? sm[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, w, o);
            if (lane >= o) w += y;
        }
        sm[lane] = w;
    }
    __syncthreads();
    const int res = x + (warp ? sm[warp - 1] : 0);
    __syncthreads();
    return res;
}

__global__ void __launch_bounds__(SC_T) select_cluster_kernel(const float* __restrict__ scores, long lds, int pos0,
                                                               const int* __restrict__ dpos, int k, int* sel, int* count) {
    pdl_wait();
    pdl_launch_dependents();
    cg::cluster_group cluster = cg::this_cluster();
    if (dpos) pos0 += __ldcg(dpos);
    const int rank = (int)cluster.block_rank(), r = blockIdx.x / SC_CL, tid = threadIdx.x;
    const int n = pos0 + r + 1;
    int* out = sel + (size_t)r * k;
    if (n <= k) {  // the whole cluster returns: every key
        for (int i = rank * SC_T + tid; i < n; i += SC_CL * SC_T) out[i] = i;
        if (rank == 0 && tid == 0) count[r] = n;
        return;
    }
    const float* x = scores + (size_t)r * lds;
    const int per = (n + SC_CL - 1) / SC_CL, b0 = min(n, rank * per), m = min(n, b0 + per) - b0;
    __shared__ int hist[SC_BINS];
    __shared__ int gsum[SC_SLICE];
    __shared__ int scratch[32];
    __shared__ int s_counts[2];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_rem;
    __shared__ bool s_done;
    const int lane = tid & 31, warp = tid >> 5;
    constexpr int warps = SC_T / 32;
    if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_rem = k;
        s_done = false;
    }
    const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass], bins = 1 << widths[pass];
        for (int b = tid; b < SC_BINS; b += SC_T) hist[b] = 0;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int i = tid; i < m; i += SC_T) {
            const unsigned u = order_key(__ldcg(x + b0 + i));
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & (bins - 1)], 1);
        }
        cluster.sync();
        for (int b = tid; b < SC_SLICE; b += SC_T) {
            int sum = 0;
#pragma unroll
            for (int q = 0; q < SC_CL; ++q) sum += cluster.map_shared_rank(hist, q)[rank * SC_SLICE + b];
            gsum[b] = sum;
        }
        cluster.sync();
        for (int b = tid; b < SC_BINS; b += SC_T) hist[b] = cluster.map_shared_rank(gsum, b / SC_SLICE)[b % SC_SLICE];
        __syncthreads();
        // The bin holding the remaining-th largest key: warp sums, then the chosen warp's bins (BPL per lane)
        // as suffix sums and ballots.
        constexpr int per_warp = SC_BINS / warps, BPL = per_warp / 32;
        int wsum = 0;
#pragma unroll
        for (int j = 0; j < BPL; ++j) wsum += hist[warp * per_warp + lane * BPL + j];
        wsum = __reduce_add_sync(0xffffffff, wsum);
        if (lane == 0) scratch[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            const int rem = s_rem;
            const int ws = lane < warps ? scratch[lane] : 0;
            int sw = ws;  // sum over warps >= lane
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_down_sync(0xffffffff, sw, o);
                if (lane + o < 32) sw += v;
            }
            const int w = 31 - __clz(__ballot_sync(0xffffffff, lane < warps && sw >= rem) | 1u);
            const int above_w = __shfl_sync(0xffffffff, sw - ws, w);
            const int base = w * per_warp + lane * BPL;
            int hb[BPL], lt = 0;
#pragma unroll
            for (int j = 0; j < BPL; ++j) lt += hb[j] = hist[base + j];
            int sl = lt;  // sum over this warp's lanes >= lane
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_down_sync(0xffffffff, sl, o);
                if (lane + o < 32) sl += v;
            }
            const int L = 31 - __clz(__ballot_sync(0xffffffff, above_w + sl >= rem) | 1u);
            if (lane == L) {
                int above = above_w + sl - lt, j = BPL - 1;
                for (; j > 0; --j) {
                    if (above + hb[j] >= rem) break;
                    above += hb[j];
                }
                s_rem = rem - above;
                s_done = hb[j] == rem - above;
                s_prefix |= (unsigned)(base + j) << shift;
                s_mask |= (unsigned)(bins - 1) << shift;
            }
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned thr = s_prefix, rmask = s_mask;
    const int take_eq = s_rem;
    // Per-thread contiguous ranges of the slice, so the output order is the index order.
    const int tper = (m + SC_T - 1) / SC_T, t0 = min(m, tid * tper), t1 = min(m, t0 + tper);
    int gt = 0, eq = 0;
    for (int i = t0; i < t1; ++i) {
        const unsigned u = order_key(__ldcg(x + b0 + i)) & rmask;
        gt += u > thr;
        eq += u == thr;
    }
    const int eq_in = sc_scan(eq, scratch);
    const int gt_in = sc_scan(gt, scratch);
    if (tid == SC_T - 1) {
        s_counts[0] = gt_in;
        s_counts[1] = eq_in;
    }
    cluster.sync();
    int gt_below = 0, eq_below = 0;
    for (int q = 0; q < rank; ++q) {
        const int* c = cluster.map_shared_rank(s_counts, q);
        gt_below += c[0];
        eq_below += c[1];
    }
    cluster.sync();  // no block leaves while the others read its counts
    const int eq_taken_below = min(eq_below, take_eq);
    const int eq_before = eq_below + eq_in - eq;
    const int eq_take = max(0, min(eq, take_eq - eq_before));
    const int mine = gt + eq_take;
    int pos = gt_below + eq_taken_below + sc_scan(mine, scratch) - mine;
    int eq_seen = 0;
    for (int i = t0; i < t1; ++i) {
        const unsigned u = order_key(__ldcg(x + b0 + i)) & rmask;
        if (u > thr || (u == thr && eq_seen++ < eq_take)) out[pos++] = b0 + i;
    }
    if (rank == 0 && tid == 0) count[r] = k;
}

// BF16 KV rows (the MTP layer's cache, `B16`): [K BF16 256 | V BF16 256], no scales.
SQ_DEVICE float bf_bits(unsigned short b) { return __uint_as_float((unsigned)b << 16); }
SQ_DEVICE void bf8_to_f(const uint4& u, float* o) {
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i] = __uint_as_float(w[i] << 16);
        o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// Sparse MQA over the selected keys: one block per query row, one warp per head (16 warps). KV rows: codes
// [*, 2 * AD] (K then V, E4M3) with scales [*, 4] (k0, k1, v0, v1; one per 128 values). q FP32 at
// proj[:, qcol] (16 x 256). out FP32 [T, AH * AD]. Online softmax per warp, keys in ascending index order.
template <bool B16>
__global__ void __launch_bounds__(512) attention_kernel(const float* __restrict__ proj, int ld, int qcol,
                                                         const uint8_t* __restrict__ kv, const float* __restrict__ kvs,
                                                         const int* __restrict__ sel, const int* __restrict__ count, int k,
                                                         float* out, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    const int r = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* qr = proj + (size_t)r * ld + qcol + h * AD;
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = qr[lane * 8 + j] * (1.0f / 16.0f);
    const int n = count[r];
    const int* idx = sel + (size_t)r * k;
    float m = -INFINITY, l = 0.0f, acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    // Lane holds dims lane * 8 .. + 8, all in the same 128-group (group lane / 16).
    const int grp = lane >> 4;
    for (int i = 0; i < n; ++i) {
        const int s = idx[i];
        if constexpr (B16) {
            const uint8_t* row = kv + (size_t)s * 4 * AD;
            float kx[8], vx[8];
            bf8_to_f(*reinterpret_cast<const uint4*>(row + lane * 16), kx);
            bf8_to_f(*reinterpret_cast<const uint4*>(row + 2 * AD + lane * 16), vx);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(q[j], kx[j], d);
            d = warp_sum_p(d);
            const float mn = fmaxf(m, d);
            const float corr = expf(m - mn), p = expf(d - mn);
            l = l * corr + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(p, vx[j], acc[j] * corr);
            m = mn;
            continue;
        }
        const uint8_t* row = kv + (size_t)s * 2 * AD;
        const float ksc = kvs[(size_t)s * 4 + grp], vsc = kvs[(size_t)s * 4 + 2 + grp];
        const uint2 kb = *reinterpret_cast<const uint2*>(row + lane * 8);
        const uint2 vb = *reinterpret_cast<const uint2*>(row + AD + lane * 8);
        const uint8_t* kk = reinterpret_cast<const uint8_t*>(&kb);
        const uint8_t* vv = reinterpret_cast<const uint8_t*>(&vb);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d = fmaf(q[j], e4m3_value(kk[j]) * ksc, d);
        d = warp_sum_p(d);
        const float mn = fmaxf(m, d);
        const float corr = expf(m - mn), p = expf(d - mn);
        l = l * corr + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(p, e4m3_value(vv[j]) * vsc, acc[j] * corr);
        m = mn;
    }
    const float inv = 1.0f / l;
    float* o = out + (size_t)r * ldo + h * AD + lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = acc[j] * inv;
}

// Prefill form of attention_kernel with the same bits: block per row, warp per AT_H heads (a lane: the same 8
// dims of each). Keys go in tiles of AT_K: the tile's K and V are converted once for all heads (attention_kernel's
// k * scale, v * scale) into shared memory, the next tile's bytes already in registers. A lane's partial dot
// products of the tile's keys (its 8 dims, attention_kernel's chain, per head) are summed by a transpose-reduce
// whose additions pair lanes as the butterfly of warp_sum_p (xor 16, 8, 4, 2, 1), leaving key i's score in
// lane i (mod AT_K). The running max is a prefix max over the tile (exact), corr and p are attention_kernel's
// expressions, one per lane, and the l and acc chains then run over the tile's keys in order.
// Keys per tile and heads per warp (8 x 4: the fastest of 8-32 keys and 2-8 heads).
constexpr int AT_K = 8, AT_H = 4, AT_THREADS = AH / AT_H * 32;

template <bool B16>
__global__ void __launch_bounds__(AT_THREADS) attention_tile_kernel(const float* __restrict__ proj, int ld, int qcol,
                                                                     const uint8_t* __restrict__ kv, const float* __restrict__ kvs,
                                                                     const int* __restrict__ sel, const int* __restrict__ count, int k,
                                                                     float* out, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ __align__(16) float kf[AT_K][AD];
    __shared__ __align__(16) float vf[AT_K][AD];
    __shared__ __align__(16) float2 cps[AH / AT_H][AT_H][AT_K];  // (corr, p) per warp, head, key
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float q[AT_H][8];
#pragma unroll
    for (int hh = 0; hh < AT_H; ++hh) {
        const float* qr = proj + (size_t)r * ld + qcol + (warp * AT_H + hh) * AD;
#pragma unroll
        for (int j = 0; j < 8; ++j) q[hh][j] = qr[lane * 8 + j] * (1.0f / 16.0f);
    }
    const int n = count[r];
    const int* idx = sel + (size_t)r * k;
    // Loader: thread (key, 16 bytes of K and of V).
    constexpr int PER = AT_THREADS / AT_K, NB = AD / PER;
    const int lk = tid / PER, lc = (tid % PER) * NB, lg = lc >> 7;
    constexpr int NU = NB / 16;
    uint4 kb[NU], vb[NU];
    uint4 kb16[NB / 8], vb16[NB / 8];
    float ks, vs;
    auto fetch = [&](int i0) {
        const int s = idx[min(i0 + lk, n - 1)];
        if constexpr (B16) {
#pragma unroll
            for (int u = 0; u < NB / 8; ++u) {
                kb16[u] = *reinterpret_cast<const uint4*>(kv + (size_t)s * 4 * AD + 2 * lc + 16 * u);
                vb16[u] = *reinterpret_cast<const uint4*>(kv + (size_t)s * 4 * AD + 2 * AD + 2 * lc + 16 * u);
            }
            return;
        }
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            kb[u] = *reinterpret_cast<const uint4*>(kv + (size_t)s * 2 * AD + lc + 16 * u);
            vb[u] = *reinterpret_cast<const uint4*>(kv + (size_t)s * 2 * AD + AD + lc + 16 * u);
        }
        ks = kvs[(size_t)s * 4 + lg];
        vs = kvs[(size_t)s * 4 + 2 + lg];
    };
    auto convert = [&]() {
        if constexpr (B16) {
#pragma unroll
            for (int u = 0; u < NB / 8; ++u) {
                float a[8], b[8];
                bf8_to_f(kb16[u], a);
                bf8_to_f(vb16[u], b);
                *reinterpret_cast<float4*>(&kf[lk][lc + 8 * u]) = make_float4(a[0], a[1], a[2], a[3]);
                *reinterpret_cast<float4*>(&kf[lk][lc + 8 * u + 4]) = make_float4(a[4], a[5], a[6], a[7]);
                *reinterpret_cast<float4*>(&vf[lk][lc + 8 * u]) = make_float4(b[0], b[1], b[2], b[3]);
                *reinterpret_cast<float4*>(&vf[lk][lc + 8 * u + 4]) = make_float4(b[4], b[5], b[6], b[7]);
            }
            return;
        }
        const uint8_t* kk = reinterpret_cast<const uint8_t*>(&kb);
        const uint8_t* vv = reinterpret_cast<const uint8_t*>(&vb);
#pragma unroll
        for (int c = 0; c < NB; c += 4) {
            *reinterpret_cast<float4*>(&kf[lk][lc + c]) =
                make_float4(e4m3_value(kk[c]) * ks, e4m3_value(kk[c + 1]) * ks, e4m3_value(kk[c + 2]) * ks, e4m3_value(kk[c + 3]) * ks);
            *reinterpret_cast<float4*>(&vf[lk][lc + c]) =
                make_float4(e4m3_value(vv[c]) * vs, e4m3_value(vv[c + 1]) * vs, e4m3_value(vv[c + 2]) * vs, e4m3_value(vv[c + 3]) * vs);
        }
    };
    static_assert(NB % 16 == 0 && NB <= 128, "loader");
    float m[AT_H], l[AT_H], acc[AT_H][8];
#pragma unroll
    for (int hh = 0; hh < AT_H; ++hh) {
        m[hh] = -INFINITY;
        l[hh] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[hh][j] = 0.0f;
    }
    const int key = lane & (AT_K - 1);
    fetch(0);
    for (int i0 = 0; i0 < n; i0 += AT_K) {
        __syncthreads();  // the previous tile's reads are done
        convert();
        if (i0 + AT_K < n) fetch(i0 + AT_K);
        __syncthreads();
        const int cnt = min(AT_K, n - i0);
        float p[AT_H][AT_K];
#pragma unroll
        for (int i = 0; i < AT_K; ++i) {
            const float4 k0 = *reinterpret_cast<const float4*>(&kf[i][lane * 8]);
            const float4 k1 = *reinterpret_cast<const float4*>(&kf[i][lane * 8 + 4]);
            const float kx[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
            for (int hh = 0; hh < AT_H; ++hh) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) d = fmaf(q[hh][j], kx[j], d);
                p[hh][i] = d;
            }
        }
#pragma unroll
        for (int hh = 0; hh < AT_H; ++hh) {
            // Transpose-reduce: xor 16 adds all AT_K values; then each step keeps half (by the lane bit) and adds
            // the partner's copy of that half. Lane l ends with key l % AT_K.
#pragma unroll
            for (int o = 16; o >= AT_K; o >>= 1)
#pragma unroll
                for (int i = 0; i < AT_K; ++i) p[hh][i] += __shfl_xor_sync(0xffffffff, p[hh][i], o);
#pragma unroll
            for (int o = min(AT_K / 2, 16); o > 0; o >>= 1) {
                const bool hi = lane & o;
#pragma unroll
                for (int i = 0; i < o; ++i) {
                    const float keep = hi ? p[hh][i + o] : p[hh][i], send = hi ? p[hh][i] : p[hh][i + o];
                    p[hh][i] = keep + __shfl_xor_sync(0xffffffff, send, o);
                }
            }
            const float d = key < cnt ? p[hh][0] : -INFINITY;
            float pm = d;
#pragma unroll
            for (int o = 1; o < AT_K; o <<= 1) {
                const float x = __shfl_up_sync(0xffffffff, pm, o, AT_K);
                if (key >= o) pm = fmaxf(pm, x);
            }
            float before = __shfl_up_sync(0xffffffff, pm, 1, AT_K);
            before = key == 0 ? m[hh] : fmaxf(m[hh], before);
            const float mn = fmaxf(before, d);
            if (lane < AT_K) cps[warp][hh][lane] = make_float2(expf(before - mn), expf(d - mn));
            m[hh] = fmaxf(m[hh], __shfl_sync(0xffffffff, pm, AT_K - 1));
        }
        __syncwarp();
        for (int i = 0; i < cnt; ++i) {
            const float4 v0 = *reinterpret_cast<const float4*>(&vf[i][lane * 8]);
            const float4 v1 = *reinterpret_cast<const float4*>(&vf[i][lane * 8 + 4]);
            const float vx[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int hh = 0; hh < AT_H; ++hh) {
                const float2 cp = cps[warp][hh][i];
                l[hh] = l[hh] * cp.x + cp.y;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[hh][j] = fmaf(cp.y, vx[j], acc[hh][j] * cp.x);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int hh = 0; hh < AT_H; ++hh) {
        const float inv = 1.0f / l[hh];
        float* o = out + (size_t)r * ldo + (warp * AT_H + hh) * AD + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = acc[hh][j] * inv;
    }
}

// Decode form of attention_kernel with the same bits: the online softmax's running max is the prefix max of
// the scores (exact), so every step's correction and probability can be computed in parallel; only the l and
// acc recurrences (one multiply and one FMA per key) stay sequential, one thread per output dim.
// Part 1: the scores, block (row, 32 keys), one warp per head, lane mapping and butterfly as attention_kernel;
// to sc [T, AH, k].
// Long steps on the tensor cores (FP8 cache): one block per query row, warp w owns dims 64 w .. 64 w + 63 for both
// products. Per tile of AM_K selected keys (ascending): each warp widens its K slice (E4M3 x the power-of-two scale:
// exact in BF16) into shared memory, computes its partial scores Q . K^T with q split exactly into three BF16 terms
// (m16n8k16 MMAs from zero per 16 dims, added to FP32), then widens its V slice (transposed). The four partials are
// summed in warp order, the online softmax runs per head over the tile (running max, corr = exp(m - m'), p = exp(s -
// m'), l = l corr + the tile's sum), and P, split into three BF16 terms, multiplies the V slices (FP32 partials per 16
// keys). FP32 throughout (exact products); the order of the sums differs from attention_kernel's.
constexpr int AM_K = 32, AM_KS = 72, AM_VS = 36, AM_SS = 36, AM_PS = 40;
struct AmSmem {
    __nv_bfloat16 buf[4][64 * AM_VS];  // per warp: K [AM_K keys][AM_KS] or V^T [64 dims][AM_VS]
    float sp[4][AH][AM_SS];             // score partials per warp
    __nv_bfloat16 ps[3][AH][AM_PS];     // P in three BF16 terms
    float corr[AH], linv[AH];
};
static_assert(AM_K * AM_KS <= 64 * AM_VS, "K tile fits the buffer");

SQ_DEVICE void split3_bf(float a, float b, uint32_t& h, uint32_t& m, uint32_t& l) {
    const __nv_bfloat162 hv = __floats2bfloat162_rn(a, b);
    const float2 hf = __bfloat1622float2(hv);
    const float ra = a - hf.x, rb = b - hf.y;
    const __nv_bfloat162 mv = __floats2bfloat162_rn(ra, rb);
    const float2 mf = __bfloat1622float2(mv);
    const __nv_bfloat162 lv = __floats2bfloat162_rn(ra - mf.x, rb - mf.y);
    h = *reinterpret_cast<const uint32_t*>(&hv);
    m = *reinterpret_cast<const uint32_t*>(&mv);
    l = *reinterpret_cast<const uint32_t*>(&lv);
}

// Two E4M3 codes (low byte first) times a power-of-two scale, as a BF16 pair (exact).
SQ_DEVICE uint32_t e4m3x2_bf(uint16_t c, float sc) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)c, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ void __launch_bounds__(128, 3) attention_mma_kernel(const float* proj, int ld, int qcol, const uint8_t* kv, const float* kvs,
                                                               const int* sel, const int* count, int k, float* out, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ __align__(16) AmSmem sm;
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q = lane & 3;
    const int n = __ldcg(count + r);
    const int* idx = sel + (size_t)r * k;
    // q (x 1/16, exact) for the warp's dims as A fragments, three terms: qa[k step][term][reg].
    uint32_t qa[4][3][4];
    {
        const float* qb = proj + (size_t)r * ld + qcol;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d = warp * 64 + ks * 16 + 2 * q;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int h = g8 + (f & 1) * 8, dd = d + (f >> 1) * 8;
                const float2 x = __ldcg(reinterpret_cast<const float2*>(qb + h * AD + dd));
                split3_bf(x.x * 0.0625f, x.y * 0.0625f, qa[ks][0][f], qa[ks][1][f], qa[ks][2][f]);
            }
        }
    }
    // The lane fetches keys kp, kp + 1 of a tile, 32 dims (half hd) of the warp's 64, K and V.
    const int kp = 2 * (lane & 15), hd = lane >> 4, grp = warp >> 1;
    uint4 kraw[2][2], vraw[2][2];
    float ksc[2], vsc[2];
    auto fetch = [&](int t) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = t * AM_K + kp + e;
            const bool ok = i < n;
            const int sidx = ok ? __ldcg(idx + i) : 0;
            const uint8_t* row = kv + (size_t)sidx * 2 * AD + warp * 64 + hd * 32;
            const uint4 z = make_uint4(0, 0, 0, 0);
            kraw[e][0] = ok ? *reinterpret_cast<const uint4*>(row) : z;
            kraw[e][1] = ok ? *reinterpret_cast<const uint4*>(row + 16) : z;
            vraw[e][0] = ok ? *reinterpret_cast<const uint4*>(row + AD) : z;
            vraw[e][1] = ok ? *reinterpret_cast<const uint4*>(row + AD + 16) : z;
            ksc[e] = ok ? kvs[(size_t)sidx * 4 + grp] : 0.0f;
            vsc[e] = ok ? kvs[(size_t)sidx * 4 + 2 + grp] : 0.0f;
        }
    };
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) o[j][v] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;  // threads: head tid >> 3
    __nv_bfloat16* buf = sm.buf[warp];
    const int ntiles = (n + AM_K - 1) / AM_K;
    fetch(0);
    for (int t = 0; t < ntiles; ++t) {
        // K slice -> buf [key][AM_KS].
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            uint32_t w[16];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t u[4] = {kraw[e][c].x, kraw[e][c].y, kraw[e][c].z, kraw[e][c].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[c * 8 + 2 * i] = e4m3x2_bf((uint16_t)(u[i] & 0xffff), ksc[e]);
                    w[c * 8 + 2 * i + 1] = e4m3x2_bf((uint16_t)(u[i] >> 16), ksc[e]);
                }
            }
            uint4* dst = reinterpret_cast<uint4*>(buf + (kp + e) * AM_KS + hd * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
        }
        __syncwarp();
        // Partial scores: 16 heads x 32 keys over the warp's 64 dims.
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) sc[j][v] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat16* br = buf + (j * 8 + g8) * AM_KS + ks * 16 + 2 * q;
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(br), *reinterpret_cast<const uint32_t*>(br + 8)};
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_bf16(d, qa[ks][2], b);
                mma_bf16(d, qa[ks][1], b);
                mma_bf16(d, qa[ks][0], b);
#pragma unroll
                for (int v = 0; v < 4; ++v) sc[j][v] = __fadd_rn(sc[j][v], d[v]);
            }
        __syncwarp();
        // V slice -> buf as V^T [dim][AM_VS] (key pairs packed).
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint32_t u0[4] = {vraw[0][c].x, vraw[0][c].y, vraw[0][c].z, vraw[0][c].w};
            const uint32_t u1[4] = {vraw[1][c].x, vraw[1][c].y, vraw[1][c].z, vraw[1][c].w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const int dim = hd * 32 + c * 16 + i * 4 + bb;
                    const uint16_t pair = (uint16_t)(((u0[i] >> (8 * bb)) & 0xff) | (((u1[i] >> (8 * bb)) & 0xff) << 8));
                    // (key kp, key kp + 1) of one dim: both codes share no scale, so widen each with its own.
                    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3);
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                    const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * vsc[0], f.y * vsc[1]);
                    *reinterpret_cast<__nv_bfloat162*>(buf + dim * AM_VS + kp) = v;
                }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<float2*>(&sm.sp[warp][g8][j * 8 + 2 * q]) = make_float2(sc[j][0], sc[j][1]);
            *reinterpret_cast<float2*>(&sm.sp[warp][g8 + 8][j * 8 + 2 * q]) = make_float2(sc[j][2], sc[j][3]);
        }
        if (t + 1 < ntiles) fetch(t + 1);
        __syncthreads();
        // Softmax over the tile: thread = (head tid >> 3, keys 4 (tid & 7) .. + 3).
        {
            const int h = tid >> 3, k0 = (tid & 7) * 4;
            float sv[4], mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = k0 + i;
                const float v = ((sm.sp[0][h][key] + sm.sp[1][h][key]) + sm.sp[2][h][key]) + sm.sp[3][h][key];
                sv[i] = t * AM_K + key < n ? v : -INFINITY;
                mx = fmaxf(mx, sv[i]);
            }
#pragma unroll
            for (int o2 = 1; o2 < 8; o2 <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mn = fmaxf(m_run, mx);
            const float corr = expf(m_run - mn);
            float pv[4], ps = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pv[i] = expf(sv[i] - mn);
                ps += pv[i];
            }
#pragma unroll
            for (int o2 = 1; o2 < 8; o2 <<= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            l_run = fmaf(l_run, corr, ps);
            m_run = mn;
            uint32_t th[2], tm[2], tl[2];
            split3_bf(pv[0], pv[1], th[0], tm[0], tl[0]);
            split3_bf(pv[2], pv[3], th[1], tm[1], tl[1]);
            *reinterpret_cast<uint2*>(&sm.ps[0][h][k0]) = make_uint2(th[0], th[1]);
            *reinterpret_cast<uint2*>(&sm.ps[1][h][k0]) = make_uint2(tm[0], tm[1]);
            *reinterpret_cast<uint2*>(&sm.ps[2][h][k0]) = make_uint2(tl[0], tl[1]);
            if ((tid & 7) == 0) sm.corr[h] = corr;
        }
        __syncthreads();
        // O = O corr + P . V over the warp's 64 dims.
        {
            const float c0 = sm.corr[g8], c1 = sm.corr[g8 + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o[j][0] *= c0;
                o[j][1] *= c0;
                o[j][2] *= c1;
                o[j][3] *= c1;
            }
#pragma unroll
            for (int ks = 0; ks < AM_K / 16; ++ks) {
                uint32_t pa[3][4];
#pragma unroll
                for (int tm = 0; tm < 3; ++tm) {
                    const __nv_bfloat16* pr = &sm.ps[tm][0][0];
                    pa[tm][0] = *reinterpret_cast<const uint32_t*>(pr + g8 * AM_PS + ks * 16 + 2 * q);
                    pa[tm][1] = *reinterpret_cast<const uint32_t*>(pr + (g8 + 8) * AM_PS + ks * 16 + 2 * q);
                    pa[tm][2] = *reinterpret_cast<const uint32_t*>(pr + g8 * AM_PS + ks * 16 + 2 * q + 8);
                    pa[tm][3] = *reinterpret_cast<const uint32_t*>(pr + (g8 + 8) * AM_PS + ks * 16 + 2 * q + 8);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat16* br = buf + (j * 8 + g8) * AM_VS + ks * 16 + 2 * q;
                    const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(br), *reinterpret_cast<const uint32_t*>(br + 8)};
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_bf16(d, pa[2], b);
                    mma_bf16(d, pa[1], b);
                    mma_bf16(d, pa[0], b);
#pragma unroll
                    for (int v = 0; v < 4; ++v) o[j][v] = __fadd_rn(o[j][v], d[v]);
                }
            }
        }
        __syncwarp();
    }
    if ((tid & 7) == 0) sm.linv[tid >> 3] = 1.0f / l_run;
    __syncthreads();
    const float i0 = sm.linv[g8], i1 = sm.linv[g8 + 8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * q;
        *reinterpret_cast<float2*>(out + (size_t)r * ldo + g8 * AD + d) = make_float2(o[j][0] * i0, o[j][1] * i0);
        *reinterpret_cast<float2*>(out + (size_t)r * ldo + (g8 + 8) * AD + d) = make_float2(o[j][2] * i1, o[j][3] * i1);
    }
}

template <bool B16>
__global__ void __launch_bounds__(512) attention_scores_kernel(const float* __restrict__ proj, int ld, int qcol,
                                                                const uint8_t* __restrict__ kv, const float* __restrict__ kvs,
                                                                const int* __restrict__ sel, const int* __restrict__ count, int k,
                                                                float* sc) {
    pdl_wait();
    pdl_launch_dependents();
    const int r = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = count[r], i0 = blockIdx.y * 32;
    if (i0 >= n) return;
    const float* qr = proj + (size_t)r * ld + qcol + h * AD;
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = qr[lane * 8 + j] * (1.0f / 16.0f);
    const int grp = lane >> 4;
    const int cnt = min(32, n - i0);
    // Lane i fetches key i's index; then every key's 8 bytes of this lane and its scale are loaded at once.
    const int myid = lane < cnt ? sel[(size_t)r * k + i0 + lane] : 0;
    if constexpr (B16) {
        uint4 kb16[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int s = __shfl_sync(0xffffffff, myid, i);
            if (i < cnt) kb16[i] = *reinterpret_cast<const uint4*>(kv + (size_t)s * 4 * AD + lane * 16);
        }
        float mine = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if (i < cnt) {
                float kx[8];
                bf8_to_f(kb16[i], kx);
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) d = fmaf(q[j], kx[j], d);
                d = warp_sum_p(d);
                if (lane == i) mine = d;
            }
        }
        if (lane < cnt) sc[((size_t)r * AH + h) * k + i0 + lane] = mine;
        return;
    }
    uint2 kb[32];
    float ksc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int s = __shfl_sync(0xffffffff, myid, i);
        if (i < cnt) {
            kb[i] = *reinterpret_cast<const uint2*>(kv + (size_t)s * 2 * AD + lane * 8);
            ksc[i] = kvs[(size_t)s * 4 + grp];
        }
    }
    float mine = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (i < cnt) {
            const uint8_t* kk = reinterpret_cast<const uint8_t*>(&kb[i]);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(q[j], e4m3_value(kk[j]) * ksc[i], d);
            d = warp_sum_p(d);
            if (lane == i) mine = d;
        }
    }
    if (lane < cnt) sc[((size_t)r * AH + h) * k + i0 + lane] = mine;
}

// Ring depth (tiles of 32 keys), threads (dims) per block, most keys of the decode path.
constexpr int REC_S = 8, REC_T = 64, REC_KMAX = 2048;
static_assert(REC_T == 64 && REC_KMAX == REC_T * 32);

// Pad each score array to an even word count so the ring after both arrays and the indices stays 16-byte aligned.
__host__ __device__ constexpr int rec_pitch(int k) { return (k + k / 32 + 1) & ~1; }
constexpr int rec_words(int k) { return 2 * rec_pitch(k) + k; }

// Part 2: block (row, head, quarter of the dims) of REC_T threads: prefix max, corrections and probabilities
// into shared memory, then thread d runs acc[d] = fmaf(p, v[d], acc[d] * corr) over the keys in order; l as in
// attention_kernel. Every block repeats the per-key part of its head (the same values in any split).
template <bool B16>
__global__ void __launch_bounds__(REC_T) attention_rec_kernel(const uint8_t* __restrict__ kv, const float* __restrict__ kvs,
                                                               const int* __restrict__ sel, const int* __restrict__ count, int k,
                                                               const float* __restrict__ sc, float* out, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    extern __shared__ __align__(16) float rec_smem[];  // corr [k/32][33], p [k/32][33], idx [k], V ring, scale ring
    // One segment per thread. Stage the scores in coalesced order, padding each
    // 32-key segment so each thread's j-th score resides in a separate bank.
    constexpr int STRIDE = 33;
    const int r = blockIdx.x, h = blockIdx.y, dq = blockIdx.z, tid = threadIdx.x;
    const int n = count[r];
    const int tiles = (n + 31) / 32;
    const float* d = sc + ((size_t)r * AH + h) * k;
    const int padded = rec_pitch(k);
    float* cs = rec_smem;
    float* ps = rec_smem + padded;
    int* ids = reinterpret_cast<int*>(rec_smem + 2 * padded);
    const int lane = tid & 31;
#pragma unroll
    for (int j = 0; j < REC_KMAX; j += REC_T) {
        const int i = j + tid;
        if (i < n) {
            cs[i + i / 32] = d[i];
            ids[i] = sel[(size_t)r * k + i];
        }
    }
    __syncthreads();
    float dv[32], m = -INFINITY;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        dv[j] = tid * 32 + j < n ? cs[tid * STRIDE + j] : -INFINITY;
        m = fmaxf(m, dv[j]);
    }
    // Exclusive maximum of the earlier segments, first within each warp,
    // then bring the first warp's maximum into the second.
    __shared__ float first;
    const float segmax = m;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) m = fmaxf(m, __shfl_up_sync(0xffffffff, m, offset));
    if (tid == 31) first = m;
    __syncthreads();
    m = __shfl_up_sync(0xffffffff, m, 1);
    if (!lane) m = -INFINITY;
    if (tid >= 32) m = fmaxf(m, first);
    __shared__ int changed[REC_T];
    changed[tid] = segmax > m || !isfinite(m);
    if (tid < tiles) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float mn = fmaxf(m, dv[j]);
            cs[tid * STRIDE + j] = expf(m - mn);
            ps[tid * STRIDE + j] = expf(dv[j] - mn);
            m = mn;
        }
    }
    __syncthreads();
    // This block's REC_T bytes of the V rows and their scale, 32 keys per tile, through an REC_S-deep cp.async
    // ring: 32 x (REC_T / 16) pieces of 16 B and one scale per key.
    constexpr int EB = B16 ? 2 : 1;                                   // bytes per V value
    constexpr int PIECES = 32 * REC_T * EB / 16;
    uint8_t* vring = reinterpret_cast<uint8_t*>(rec_smem + 2 * padded + k);  // [REC_S][32][REC_T * EB]
    float* sring = rec_smem + 2 * padded + k + REC_S * 32 * REC_T * EB / 4;    // [REC_S][32]
    const int d0 = dq * REC_T;
    auto issue = [&](int tl) {
        const int slot = tl % REC_S;
        const bool ok = tl < tiles;
#pragma unroll
        for (int j = 0; j < PIECES / REC_T; ++j) {
            const int piece = tid + REC_T * j, key = piece / (REC_T * EB / 16), part = piece % (REC_T * EB / 16);
            const int i = min(tl * 32 + key, n - 1);
            const int sidx = ok ? ids[i] : 0;
            cp_async16(vring + ((size_t)slot * 32 + key) * REC_T * EB + part * 16, kv + ((size_t)sidx * 2 * AD + AD + d0) * EB + part * 16, ok);
        }
        if (!B16 && tid < 32) {
            const int i = min(tl * 32 + tid, n - 1);
            const int sidx = ok ? ids[i] : 0;
            cp_async4(sring + (size_t)slot * 32 + tid, kvs + (size_t)sidx * 4 + 2 + d0 / 128, ok);
        }
        cp_async_commit();
    };
    for (int tl = 0; tl < REC_S - 1; ++tl) issue(tl);
    float l = 0.0f, acc = 0.0f;
    for (int tl = 0; tl < tiles; ++tl) {
        cp_async_wait<REC_S - 2>();
        __syncthreads();
        issue(tl + REC_S - 1);
        const int slot = tl % REC_S, base = tl * 32, cnt = min(32, n - base);
        const uint8_t* vt = vring + (size_t)slot * 32 * REC_T + tid;
        const unsigned short* vt16 = reinterpret_cast<const unsigned short*>(vring) + (size_t)slot * 32 * REC_T + tid;
        const float* st = sring + (size_t)slot * 32;
        // All loads of the tile first (latency once per tile), then the dependent chain.
        float cr[32], pp[32], vv[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            cr[j] = cs[tl * STRIDE + j];
            pp[j] = ps[tl * STRIDE + j];
            if constexpr (B16)
                vv[j] = bf_bits(vt16[j * REC_T]);
            else
                vv[j] = e4m3_value(vt[j * REC_T]) * st[j];
        }
        // With no new maximum every correction is exactly 1. Keep the same FMA order.
        if (cnt == 32 && !changed[tl]) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                l = l + pp[j];
                acc = fmaf(pp[j], vv[j], acc);
            }
        } else if (cnt == 32) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                l = l * cr[j] + pp[j];
                acc = fmaf(pp[j], vv[j], acc * cr[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j)
                if (j < cnt) {
                    l = l * cr[j] + pp[j];
                    acc = fmaf(pp[j], vv[j], acc * cr[j]);
                }
        }
    }
    cp_async_wait<0>();
    const float inv = 1.0f / l;
    out[(size_t)r * ldo + h * AD + d0 + tid] = acc * inv;
}

// ---- MoE ----------------------------------------------------------------------------------------------------

// FP32 router: logits = u . gate^T (gate BF16 [NE, D]); s = sigmoid; top KE by s + bias (ties: lower index);
// weights s / sum(s) * scale. router_logits_kernel: block (8 experts, token), one warp per expert (lane-strided
// FMA chain, then the butterfly sum); s and s + bias to sk [T, 2, NE]. router_topk_kernel: one warp per token.
__global__ void __launch_bounds__(256) router_logits_kernel(const float* __restrict__ u, int ldu, const __nv_bfloat16* __restrict__ gate,
                                                            const float* __restrict__ bias, float* sk) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, e = blockIdx.x * 8 + (threadIdx.x >> 5);
    // PDL: the lane's gate values (weights) are loaded before the wait, u after it (through L2).
    const __nv_bfloat16* g = gate + (size_t)e * D;
    __nv_bfloat16 gv[D / 32];
#pragma unroll
    for (int i = 0; i < D / 32; ++i) gv[i] = g[lane + 32 * i];
    pdl_wait();
    pdl_launch_dependents();
    const float* x = u + (size_t)t * ldu;
    float d = 0.0f;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) d = fmaf(__ldcg(x + lane + 32 * i), bf2f(gv[i]), d);
    d = warp_sum_p(d);
    if (lane == 0) {
        const float s = sigmoid_p(d);
        sk[(size_t)t * 2 * NE + e] = s;
        sk[(size_t)t * 2 * NE + NE + e] = s + bias[e];
    }
}

// Many tokens: router_logits_kernel's arithmetic (the same bits) with a block of RT_E experts (one warp each)
// over RT_T tokens, the gate values loaded once and each token's u row staged in shared memory (cp.async,
// double-buffered) for all warps.
constexpr int RT_E = 16, RT_T = 32;

__global__ void __launch_bounds__(RT_E * 32) router_logits_tiled_kernel(const float* __restrict__ u, int ldu,
                                                                        const __nv_bfloat16* __restrict__ gate,
                                                                        const float* __restrict__ bias, int T, float* sk) {
    const int lane = threadIdx.x & 31, e = blockIdx.x * RT_E + (threadIdx.x >> 5);
    const __nv_bfloat16* g = gate + (size_t)e * D;
    __nv_bfloat16 gv[D / 32];
#pragma unroll
    for (int i = 0; i < D / 32; ++i) gv[i] = g[lane + 32 * i];
    pdl_wait();
    pdl_launch_dependents();
    __shared__ __align__(16) float xs[2][D];
    const int t0 = blockIdx.y * RT_T, nt = min(RT_T, T - t0);
    auto issue = [&](int tt) {
        const float* src = u + (size_t)(t0 + tt) * ldu;
        for (int i = threadIdx.x; i < D / 4; i += RT_E * 32) cp_async16(&xs[tt & 1][i * 4], src + i * 4, true);
    };
    issue(0);
    cp_async_commit();
    const float be = bias[e];
    for (int tt = 0; tt < nt; ++tt) {
        if (tt + 1 < nt) issue(tt + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const float* x = xs[tt & 1];
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < D / 32; ++i) d = fmaf(x[lane + 32 * i], bf2f(gv[i]), d);
        d = warp_sum_p(d);
        if (lane == 0) {
            const float sg = sigmoid_p(d);
            sk[(size_t)(t0 + tt) * 2 * NE + e] = sg;
            sk[(size_t)(t0 + tt) * 2 * NE + NE + e] = sg + be;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(32) router_topk_kernel(const float* __restrict__ sk, float rscale, int* ids, float* wts) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x, lane = threadIdx.x;
    __shared__ float sc[NE];
    __shared__ float key[NE];
    __shared__ int pick[KE];
    for (int e = lane; e < NE; e += 32) {
        sc[e] = sk[(size_t)t * 2 * NE + e];
        key[e] = sk[(size_t)t * 2 * NE + NE + e];
    }
    __syncwarp();
    float sum = 0.0f;
    for (int kk = 0; kk < KE; ++kk) {
        float best = -INFINITY;
        int bi = NE;
        for (int e = lane; e < NE; e += 32) {
            const float v = key[e];
            if (v > best || (v == best && e < bi)) {
                best = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ob > best || (ob == best && oi < bi)) {
                best = ob;
                bi = oi;
            }
        }
        if (lane == 0) {
            pick[kk] = bi;
            key[bi] = -INFINITY;
        }
        __syncwarp();
    }
    if (lane == 0) {
        for (int kk = 0; kk < KE; ++kk) sum += sc[pick[kk]];
        for (int kk = 0; kk < KE; ++kk) {
            ids[t * KE + kk] = pick[kk];
            wts[t * KE + kk] = sc[pick[kk]] / sum * rscale;
        }
    }
}

// Groups the (token, slot) pairs by expert, tokens ascending within an expert. Plan (i32): offsets [NE + 1],
// the number of active experts at [NE + 1], their list at [NE + 2, + count), their (first pair, pairs) at
// [2 NE + 2 + 2 j], their first pair tile (XG_P pairs) at [4 NE + 2 + j] (the total at [4 NE + 2 + count]);
// from [PLAN_HEAD], the per-chunk counts (scratch). pair_tok [T * KE] (the pair's token), pair_of [T * KE]
// (pair index of (t, slot)). Three kernels: per chunk of PLAN_CH ids, each id's rank among the chunk's ids of
// its expert and the chunk's counts; the scans (one block, integers: exact); the placement.
constexpr int PLAN_CH = 256, PLAN_HEAD = 5 * NE + 3, XG_P = 32;

__global__ void __launch_bounds__(PLAN_CH) moe_plan_count_kernel(const int* __restrict__ ids, int n, int* plan, int* pair_of) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ int wc[PLAN_CH / 32][NE];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x;
    for (int i = tid; i < PLAN_CH / 32 * NE; i += PLAN_CH) (&wc[0][0])[i] = 0;
    __syncthreads();
    const int i = c * PLAN_CH + tid;
    const int e = i < n ? ids[i] : NE + lane;  // out of range: a key of its own, never counted
    const unsigned same = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(same & ((1u << lane) - 1u));
    if (e < NE && rank == 0) wc[warp][e] = __popc(same);
    __syncthreads();
    if (i < n) {
        int r = rank;
        for (int w = 0; w < warp; ++w) r += wc[w][e];
        pair_of[i] = r;
    }
    int* cnt = plan + PLAN_HEAD + (size_t)c * NE;
    for (int ee = tid; ee < NE; ee += PLAN_CH) {
        int t = 0;
#pragma unroll
        for (int w = 0; w < PLAN_CH / 32; ++w) t += wc[w][ee];
        cnt[ee] = t;
    }
}

__global__ void __launch_bounds__(NE) moe_plan_scan_kernel(int chunks, int* plan) {
    pdl_wait();
    pdl_launch_dependents();
    // Exclusive scans of the per-expert counts, the active flags and the pair tiles: 16 warps of 32.
    __shared__ int wsum[3][NE / 32];
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    int c = 0;
    for (int ch = 0; ch < chunks; ++ch) {
        int* p = plan + PLAN_HEAD + (size_t)ch * NE + e;
        const int v = *p;
        *p = c;
        c += v;
    }
    const int act = c > 0, tiles = (c + XG_P - 1) / XG_P;
    int ic = c, ia = act, it = tiles;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int uc = __shfl_up_sync(0xffffffff, ic, o), ua = __shfl_up_sync(0xffffffff, ia, o), ut = __shfl_up_sync(0xffffffff, it, o);
        if (lane >= o) {
            ic += uc;
            ia += ua;
            it += ut;
        }
    }
    if (lane == 31) {
        wsum[0][warp] = ic;
        wsum[1][warp] = ia;
        wsum[2][warp] = it;
    }
    __syncthreads();
    int bc = 0, ba = 0, bt = 0;
    for (int w = 0; w < warp; ++w) {
        bc += wsum[0][w];
        ba += wsum[1][w];
        bt += wsum[2][w];
    }
    const int at0 = bc + ic - c, slot = ba + ia - act, t0 = bt + it - tiles;
    plan[e] = at0;
    if (e == NE - 1) {
        plan[NE] = at0 + c;
        plan[NE + 1] = slot + act;
        plan[4 * NE + 2 + slot + act] = t0 + tiles;
    }
    if (act) {
        plan[NE + 2 + slot] = e;
        plan[2 * NE + 2 + 2 * slot] = at0;
        plan[2 * NE + 2 + 2 * slot + 1] = c;
        plan[4 * NE + 2 + slot] = t0;
    }
}

__global__ void __launch_bounds__(256) moe_plan_place_kernel(const int* __restrict__ ids, int n, const int* __restrict__ plan,
                                                             int* pair_tok, int* pair_of) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    const int at = plan[e] + plan[PLAN_HEAD + (size_t)(i / PLAN_CH) * NE + e] + pair_of[i];
    pair_tok[at] = i / KE;
    pair_of[i] = at;
}

// Router top-k and the MoE plan in one block for few tokens (T <= RP_T, so T * KE <= PLAN_CH: one chunk):
// warp t picks token t's experts as router_topk_kernel does (keys in registers, the same comparisons, so the
// same picks), then the plan as moe_plan_count / scan / place compute it for one chunk (the same integers,
// the per-chunk scratch written as the scan leaves it: zeros).
constexpr int RP_T = 16;

__global__ void __launch_bounds__(NE) router_plan_small_kernel(const float* __restrict__ sk, float rscale, int T, int* ids,
                                                                float* wts, int* plan, int* pair_tok, int* pair_of) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ int s_ids[RP_T * KE];
    __shared__ int wc[PLAN_CH / 32][NE];
    __shared__ int wsum[3][NE / 32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < PLAN_CH / 32 * NE; i += NE) (&wc[0][0])[i] = 0;
    if (warp < T) {
        const int t = warp;
        const float* row = sk + (size_t)t * 2 * NE;
        float key[NE / 32];
#pragma unroll
        for (int i = 0; i < NE / 32; ++i) key[i] = __ldcg(row + NE + lane + 32 * i);
        int pick = 0;  // lane kk holds pick kk
        for (int kk = 0; kk < KE; ++kk) {
            float best = -INFINITY;
            int bi = NE;
#pragma unroll
            for (int i = 0; i < NE / 32; ++i) {
                const int e = lane + 32 * i;
                const float v = key[i];
                if (v > best || (v == best && e < bi)) {
                    best = v;
                    bi = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffff, best, o);
                const int oi = __shfl_xor_sync(0xffffffff, bi, o);
                if (ob > best || (ob == best && oi < bi)) {
                    best = ob;
                    bi = oi;
                }
            }
#pragma unroll
            for (int i = 0; i < NE / 32; ++i)
                if (lane + 32 * i == bi) key[i] = -INFINITY;
            if (lane == kk) pick = bi;
        }
        // Lane 0 sums the picked scores in slot order, as router_topk_kernel does.
        const float sc = lane < KE ? __ldcg(row + pick) : 0.0f;
        float sum = 0.0f;
        for (int kk = 0; kk < KE; ++kk) sum += __shfl_sync(0xffffffff, sc, kk);
        if (lane < KE) {
            ids[t * KE + lane] = pick;
            wts[t * KE + lane] = sc / sum * rscale;
            s_ids[t * KE + lane] = pick;
        }
    }
    __syncthreads();
    // moe_plan_count_kernel, chunk 0 (threads 0 .. PLAN_CH - 1).
    const int n = T * KE;
    int e = NE, rank = 0;
    if (tid < PLAN_CH) {
        e = tid < n ? s_ids[tid] : NE + lane;
        const unsigned same = __match_any_sync(0xffffffffu, e);
        rank = __popc(same & ((1u << lane) - 1u));
        if (e < NE && rank == 0) wc[warp][e] = __popc(same);
    }
    __syncthreads();
    int r = rank;
    if (tid < n)
        for (int w = 0; w < warp; ++w) r += wc[w][e];
    // moe_plan_scan_kernel with one chunk: expert tid's count c, the chunk offset 0.
    {
        const int ee = tid;
        int c = 0;
#pragma unroll
        for (int w = 0; w < PLAN_CH / 32; ++w) c += wc[w][ee];
        plan[PLAN_HEAD + ee] = 0;
        const int act = c > 0, tiles = (c + XG_P - 1) / XG_P;
        int ic = c, ia = act, it = tiles;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int uc = __shfl_up_sync(0xffffffff, ic, o), ua = __shfl_up_sync(0xffffffff, ia, o), ut = __shfl_up_sync(0xffffffff, it, o);
            if (lane >= o) {
                ic += uc;
                ia += ua;
                it += ut;
            }
        }
        if (lane == 31) {
            wsum[0][warp] = ic;
            wsum[1][warp] = ia;
            wsum[2][warp] = it;
        }
        __syncthreads();
        int bc = 0, ba = 0, bt = 0;
        for (int w = 0; w < warp; ++w) {
            bc += wsum[0][w];
            ba += wsum[1][w];
            bt += wsum[2][w];
        }
        const int at0 = bc + ic - c, slot = ba + ia - act, t0 = bt + it - tiles;
        plan[ee] = at0;
        if (ee == NE - 1) {
            plan[NE] = at0 + c;
            plan[NE + 1] = slot + act;
            plan[4 * NE + 2 + slot + act] = t0 + tiles;
        }
        if (act) {
            plan[NE + 2 + slot] = ee;
            plan[2 * NE + 2 + 2 * slot] = at0;
            plan[2 * NE + 2 + 2 * slot + 1] = c;
            plan[4 * NE + 2 + slot] = t0;
        }
        // The expert offsets for the placement, from shared memory (this block wrote them).
        __syncthreads();
        wc[0][ee] = at0;
        __syncthreads();
    }
    // moe_plan_place_kernel.
    if (tid < n) {
        const int at = wc[0][e] + r;
        pair_tok[at] = tid / KE;
        pair_of[tid] = at;
    }
}

// E2M1: exponent e (2 bits, bias 1), mantissa m (1 bit); e == 0 is the subnormal 0 / 0.5.
SQ_DEVICE float e2m1(unsigned code) {
    const unsigned e = (code >> 1) & 3, m = code & 1;
    const float a = e ? __uint_as_float(((e + 126u) << 23) | (m << 22)) : 0.5f * (float)m;
    return (code & 8) ? -a : a;
}

// Two E2M1 codes (one byte, even element in the low nibble) to FP32 (exact: E2M1 is a subset of FP16).
SQ_DEVICE float2 e2m1x2(uint32_t byte) {
    uint32_t h;
    asm("{\n.reg .b8 b;\ncvt.u8.u32 b, %1;\ncvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(h) : "r"(byte));
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// Grouped MXFP4 expert GEMM: y[p, n] = sum_k x[row(p), k] * W_e[n, k] for every pair p of expert e, each output
// one FP32 chain acc = fmaf(e2m1 * scale, x[k], acc) over k ascending from 0 (the bits of expert_gemv). W codes
// [NE, N, K / 2] (even element in the low nibble), scales [NE, N, K / 32] E8M0. x rows: indexed by pair_tok
// when set, else by pair. MODE 0 (fc1): y rounded to BF16, then relu(c tanh(y / c))^2 in FP32; MODE 1 (fc2):
// plain FP32. Block = 128 rows of N x one tile of up to XG_P pairs of one expert (blockIdx.y: the plan's tile
// list, so long and short experts spread evenly); 128 threads, each 8 rows x 4 pairs.
// Per 32-k step the W tile (decoded to FP32) and the X tile go to shared memory transposed ([k][n], [k][p]),
// double-buffered, the next step's global loads in registers during the current step's FMAs.
constexpr int XG_PP = XG_P + 4;

// PPT pairs per thread (4: 128 rows of N per block, 8: 256), 8 rows per thread, 128 threads; k steps of XG_K.
template <int MODE, int XG_K, int PPT>
__global__ void __launch_bounds__(128) expert_tiled_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ pair_tok,
                                                           const int* __restrict__ plan, const uint8_t* __restrict__ wc,
                                                           const uint8_t* __restrict__ ws, int N, int K, float clamp_c, float* y,
                                                           int ldy) {
    pdl_wait();
    pdl_launch_dependents();
    static_assert(XG_K == 16 || XG_K == 32, "k step");
    static_assert(PPT == 4 || PPT == 8, "pairs per thread");
    constexpr int PG = XG_P / PPT, RG = 128 / PG, NT = RG * 8, WR = NT / 128;
    constexpr int XF = XG_K / 4;  // X floats per loader thread
    __shared__ __align__(16) float Ws[2][XG_K][NT];
    __shared__ __align__(16) float Xs[2][XG_K][XG_PP];
    // blockIdx.y: a pair tile of the plan's list; its active expert j by binary search of the tile starts.
    const int count = plan[NE + 1], g = blockIdx.y;
    if (g >= plan[4 * NE + 2 + count]) return;
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (plan[4 * NE + 2 + mid] <= g) lo = mid;
        else hi = mid - 1;
    }
    const int j = lo, e = plan[NE + 2 + j];
    const int p0 = plan[2 * NE + 2 + 2 * j] + (g - plan[4 * NE + 2 + j]) * XG_P;
    const int npt = min(XG_P, plan[2 * NE + 2 + 2 * j + 1] - (g - plan[4 * NE + 2 + j]) * XG_P);
    const int tid = threadIdx.x, n0 = blockIdx.x * NT;
    const int rg = tid % RG, pg = tid / RG;  // rows rg * 8 .. + 8, pairs pg * PPT .. + PPT
    // Loaders: W rows tid + 128 r (XG_K / 2 bytes of codes and their scale); X pair tid / 4, XF k at (tid % 4) * XF.
    const uint8_t* wrow = wc + ((size_t)e * N + n0 + tid) * (K / 2);
    const uint8_t* srow = ws + ((size_t)e * N + n0 + tid) * (K / 32);
    const int xp = tid >> 2, xk = (tid & 3) * XF;
    const int steps = K / XG_K;
    const bool xv = xp < npt;
    const float* xrow = x + (xv ? (size_t)(pair_tok ? pair_tok[p0 + xp] : p0 + xp) * ldx : 0) + xk;
    uint32_t wd[WR][XG_K / 8];
    uint32_t wsc[WR];
    float4 xq[XF / 4];
    auto load = [&](int st) {
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            const uint8_t* wr = wrow + (size_t)r * 128 * (K / 2);
            if constexpr (XG_K == 32) {
                const uint4 q = *reinterpret_cast<const uint4*>(wr + st * 16);
                wd[r][0] = q.x, wd[r][1] = q.y, wd[r][2] = q.z, wd[r][3] = q.w;
            } else {
                const uint2 q = *reinterpret_cast<const uint2*>(wr + st * 8);
                wd[r][0] = q.x, wd[r][1] = q.y;
            }
            wsc[r] = srow[(size_t)r * 128 * (K / 32) + st * XG_K / 32];
        }
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < XF / 4; ++i) xq[i] = xv ? *reinterpret_cast<const float4*>(xrow + st * XG_K + 4 * i) : z;
    };
    auto store = [&](int b) {
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            const float sc = __uint_as_float(wsc[r] << 23);
#pragma unroll
            for (int q = 0; q < XG_K / 8; ++q)
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const float2 w = e2m1x2((wd[r][q] >> (8 * bi)) & 0xffu);
                    Ws[b][q * 8 + 2 * bi][tid + 128 * r] = w.x * sc;
                    Ws[b][q * 8 + 2 * bi + 1][tid + 128 * r] = w.y * sc;
                }
        }
#pragma unroll
        for (int i = 0; i < XF / 4; ++i) {
            Xs[b][xk + 4 * i][xp] = xq[i].x;
            Xs[b][xk + 4 * i + 1][xp] = xq[i].y;
            Xs[b][xk + 4 * i + 2][xp] = xq[i].z;
            Xs[b][xk + 4 * i + 3][xp] = xq[i].w;
        }
    };
    float acc[8][PPT];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < PPT; ++c) acc[r][c] = 0.0f;
    load(0);
    store(0);
    __syncthreads();
    for (int st = 0; st < steps; ++st) {
        const int b = st & 1;
        if (st + 1 < steps) load(st + 1);
#pragma unroll 4
        for (int k = 0; k < XG_K; ++k) {
            const float4 w0 = *reinterpret_cast<const float4*>(&Ws[b][k][rg * 8]);
            const float4 w1 = *reinterpret_cast<const float4*>(&Ws[b][k][rg * 8 + 4]);
            float xv8[PPT];
#pragma unroll
            for (int c = 0; c < PPT; c += 4) *reinterpret_cast<float4*>(xv8 + c) = *reinterpret_cast<const float4*>(&Xs[b][k][pg * PPT + c]);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < PPT; ++c) acc[r][c] = fmaf(wv[r], xv8[c], acc[r][c]);
        }
        if (st + 1 < steps) store(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < PPT; ++c) {
        const int pp = pg * PPT + c;
        if (pp >= npt) continue;
        float* yr = y + (size_t)(p0 + pp) * ldy + n0 + rg * 8;
        float o[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v = acc[r][c];
            if (MODE == 0) {
                v = __bfloat162float(__float2bfloat16_rn(v));
                const float a = fmaxf(clamp_c * tanhf(v / clamp_c), 0.0f);
                v = a * a;
            }
            o[r] = v;
        }
        *reinterpret_cast<float4*>(yr) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(yr + 4) = make_float4(o[4], o[5], o[6], o[7]);
    }
}

// Decode form of expert_tiled_kernel for few pairs: block (EG_ROWS rows of N, active expert blockIdx.y), one row per
// thread and up to two pairs at a time; per output the same FP32 chain acc = fmaf(e2m1 * scale, x[k], acc) over k
// ascending from 0, so the same bits. The pairs' x rows are staged in shared memory; the block streams its
// EG_ROWS weight rows EG_U scale groups (128 B of codes per row) at a time through an EG_S-deep cp.async ring.
// Ring rows: EG_U x 16 B of codes, then the chunk's EG_U scale bytes (in the padding that keeps LDS.128 free of
// bank conflicts).
constexpr int EG_U = 8, EG_DEFAULT_ROWS = 64, EG_ROW = EG_U * 16 + 16;

SQ_DEVICE void cp_async8(void* smem, const void* gmem, bool valid) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(a), "l"(gmem), "r"(valid ? 8 : 0));
}

// TWO false: one pair (acc1 untouched).
template <bool TWO>
SQ_DEVICE void eg_math(const uint4 (&c)[EG_U], const uint32_t (&sc)[EG_U], const float* xa, const float* xb, int k0, float& acc0,
                       float& acc1) {
#pragma unroll
    for (int u = 0; u < EG_U; ++u) {
        const float s = __uint_as_float(sc[u] << 23);
        const uint32_t wd[4] = {c[u].x, c[u].y, c[u].z, c[u].w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int k = k0 + u * 32 + 8 * q;
            const float4 a0 = *reinterpret_cast<const float4*>(xa + k);
            const float4 a1 = *reinterpret_cast<const float4*>(xa + k + 4);
            const float xa8[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float xb8[8];
            if (TWO) {
                const float4 b0 = *reinterpret_cast<const float4*>(xb + k);
                const float4 b1 = *reinterpret_cast<const float4*>(xb + k + 4);
                xb8[0] = b0.x, xb8[1] = b0.y, xb8[2] = b0.z, xb8[3] = b0.w;
                xb8[4] = b1.x, xb8[5] = b1.y, xb8[6] = b1.z, xb8[7] = b1.w;
            }
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const float2 w = e2m1x2((wd[q] >> (8 * bi)) & 0xffu);
                const float w0 = w.x * s, w1 = w.y * s;
                acc0 = fmaf(w0, xa8[2 * bi], acc0);
                if (TWO) acc1 = fmaf(w0, xb8[2 * bi], acc1);
                acc0 = fmaf(w1, xa8[2 * bi + 1], acc0);
                if (TWO) acc1 = fmaf(w1, xb8[2 * bi + 1], acc1);
            }
        }
    }
}

template <int MODE, bool MX, int EG_ROWS, int EG_S, int GROUP>
__global__ void __launch_bounds__(EG_ROWS) expert_gemv_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ pair_tok,
                                                              const int* __restrict__ plan, const uint8_t* __restrict__ wc,
                                                              const uint8_t* __restrict__ ws, int N, int K, float clamp_c, float* y,
                                                              int ldy) {
    static_assert(GROUP == 1 || GROUP == 2);
    extern __shared__ __align__(16) uint8_t eg_smem[];
    float* xs = reinterpret_cast<float*>(eg_smem);  // [GROUP][K]
    uint8_t* ring = eg_smem + GROUP * K * sizeof(float);  // [EG_S][EG_ROWS][EG_ROW]
    const int j = blockIdx.y;
    // PDL: the plan is at least two kernels back (complete before the predecessor passed its own wait), so it
    // and the weights are read before the wait (through L2); x after it.
    const int na = __ldcg(plan + NE + 1), e = __ldcg(plan + NE + 2 + j);
    const int p0 = __ldcg(plan + 2 * NE + 2 + 2 * j), np = __ldcg(plan + 2 * NE + 2 + 2 * j + 1);
    if (j >= na) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }
    const int tid = threadIdx.x, n0 = blockIdx.x * EG_ROWS, n = n0 + tid;
    const uint8_t* wbase = wc + ((size_t)e * N + n0) * (K / 2);
    const uint8_t* scales = ws + ((size_t)e * N + n) * (K / 32);
    const int chunks = K / (32 * EG_U);
    // Chunk c: rows n0 .. + EG_ROWS, bytes [c * 128, + 128) of each; 8 x 16 B per thread.
    // Chunks past the end commit empty groups (the ring has min(EG_S, chunks) slots).
    auto issue = [&](int c) {
        if (c < chunks) {
            uint8_t* slot = ring + (c % EG_S) * (EG_ROWS * EG_ROW);
#pragma unroll
            for (int i = 0; i < EG_U; ++i) {
                const int piece = tid + EG_ROWS * i, r = piece / EG_U, b = piece % EG_U;
                cp_async16(slot + r * EG_ROW + b * 16, wbase + (size_t)r * (K / 2) + c * (EG_U * 16) + b * 16, true);
            }
            cp_async8(slot + tid * EG_ROW + EG_U * 16, scales + c * EG_U, true);
        }
        cp_async_commit();
    };
    for (int c = 0; c < EG_S - 1; ++c) issue(c);
    pdl_wait();
    pdl_launch_dependents();
    for (int pt = 0; pt < np; pt += GROUP) {
        const bool two = GROUP == 2 && pt + 1 < np;
        const int pa = p0 + pt, pb = two ? pa + 1 : pa;
        if (pt) {
            __syncthreads();
            for (int c = 0; c < EG_S - 1; ++c) issue(c);
        }
        {
            const float4* xa = reinterpret_cast<const float4*>(x + (size_t)(pair_tok ? __ldcg(pair_tok + pa) : pa) * ldx);
            const float4* xb = reinterpret_cast<const float4*>(x + (size_t)(pair_tok ? __ldcg(pair_tok + pb) : pb) * ldx);
            float4* x4 = reinterpret_cast<float4*>(xs);
            for (int i = tid; i < K / 4; i += EG_ROWS) {
                x4[i] = __ldcg(xa + i);
                if (two) x4[K / 4 + i] = __ldcg(xb + i);
            }
        }
        if (MX) {
            // mxfp8_rows of the x rows: a warp per group of 32 (rows are contiguous in xs).
            __syncthreads();
            const int lane = tid & 31;
            for (int gi = tid >> 5; gi < (two ? 2 : 1) * (K / 32); gi += EG_ROWS / 32) {
                const float v = xs[gi * 32 + lane];
                xs[gi * 32 + lane] = mx8(v, warp_max_p(fabsf(v)));
            }
        }
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            cp_async_wait<EG_S - 2>();
            __syncthreads();
            issue(c + EG_S - 1);
            const uint8_t* row = ring + (c % EG_S) * (EG_ROWS * EG_ROW) + tid * EG_ROW;
            uint4 cw[EG_U];
            uint32_t sc[EG_U];
            const uint2 sb = *reinterpret_cast<const uint2*>(row + EG_U * 16);
#pragma unroll
            for (int u = 0; u < EG_U; ++u) {
                cw[u] = *reinterpret_cast<const uint4*>(row + u * 16);
                sc[u] = ((u < 4 ? sb.x : sb.y) >> (8 * (u & 3))) & 0xffu;
            }
            if (two)
                eg_math<true>(cw, sc, xs, xs + K, c * EG_U * 32, acc0, acc1);
            else
                eg_math<false>(cw, sc, xs, xs + K, c * EG_U * 32, acc0, acc1);
        }
        cp_async_wait<0>();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && !two) break;
            float v = h ? acc1 : acc0;
            if (MODE == 0) {
                v = __bfloat162float(__float2bfloat16_rn(v));
                const float a = fmaxf(clamp_c * tanhf(v / clamp_c), 0.0f);
                v = a * a;
                // mxfp8_rows of the output: the 32 rows n of a warp are one group.
                if (MX) v = mx8(v, warp_max_p(fabsf(v)));
            }
            y[(size_t)(pa + h) * ldy + n] = v;
        }
    }
}

template <int MODE, bool MX = false, int EG_ROWS = EG_DEFAULT_ROWS, int EG_S = 4, int GROUP = 2>
cudaError_t expert_gemv_launch(const float* x, int ldx, const int* pair_tok, const int* plan, int pairs, const uint8_t* wc,
                               const uint8_t* ws, int N, int K, float clamp_c, float* y, int ldy, cudaStream_t st) {
    constexpr int KMAX = 4096;
    const size_t smem = GROUP * (size_t)K * sizeof(float) + min(EG_S, K / (32 * EG_U)) * EG_ROWS * EG_ROW;
    static bool attr = false;
    if (!attr) {
        const cudaError_t e = cudaFuncSetAttribute(expert_gemv_kernel<MODE, MX, EG_ROWS, EG_S, GROUP>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   GROUP * KMAX * sizeof(float) + EG_S * EG_ROWS * EG_ROW);
        if (e != cudaSuccess) return e;
        attr = true;
    }
    if (K > KMAX) return cudaErrorInvalidValue;
    dim3 grid(N / EG_ROWS, min(pairs, NE));
    return sq_launch(expert_gemv_kernel<MODE, MX, EG_ROWS, EG_S, GROUP>, grid, EG_ROWS, smem, st, x, ldx, pair_tok, plan, wc, ws, N, K, clamp_c, y, ldy);
}

// acc[t, :] = sum over slots (in slot order) of w[t, slot] * y[pair_of[t, slot], :]. One block per token.
__global__ void moe_combine_kernel(const float* __restrict__ y, int ldy, const int* __restrict__ pair_of,
                                   const float* __restrict__ wts, float* acc, int lda) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < LAT; c += blockDim.x) {
        float s = 0.0f;
#pragma unroll
        for (int kk = 0; kk < KE; ++kk) s = fmaf(wts[t * KE + kk], y[(size_t)pair_of[t * KE + kk] * ldy + c], s);
        acc[(size_t)t * lda + c] = s;
    }
}

// moe_combine_kernel then rmsnorm_kernel (n = LAT) in one block per token: the same per-element combine
// chains and the same RMS sum (each thread its columns tid, tid + 256, .. in order, then block_sum_p), so the
// same bits. acc is not written (nothing else reads it).
constexpr int CB_T = 256, CB_PER = LAT / CB_T;
__global__ void __launch_bounds__(CB_T) combine_norm_kernel(const float* __restrict__ y, int ldy, const int* __restrict__ pair_of,
                                                            const float* __restrict__ wts, const float* __restrict__ w, float eps,
                                                            float* out_f, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float scratch[32];
    const int t = blockIdx.x;
    float v[CB_PER];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < CB_PER; ++j) {
        const int c = threadIdx.x + j * CB_T;
        float s = 0.0f;
#pragma unroll
        for (int kk = 0; kk < KE; ++kk) s = fmaf(__ldcg(wts + t * KE + kk), __ldcg(y + (size_t)__ldcg(pair_of + t * KE + kk) * ldy + c), s);
        v[j] = s;
        ss += s * s;
    }
    ss = block_sum_p(ss, scratch);
    const float inv = 1.0f / sqrtf(ss / LAT + eps);
#pragma unroll
    for (int j = 0; j < CB_PER; ++j) {
        const int c = threadIdx.x + j * CB_T;
        out_f[(size_t)t * ldo + c] = v[j] * inv * w[c];
    }
}


// x (FP32) = hi + lo with hi = BF16(x), lo = BF16(x - hi): two BF16 GEMMs summed give ~16 mantissa bits.
__global__ void split_kernel(const float* __restrict__ x, int ldx, int rows, int n, __nv_bfloat16* hi, __nv_bfloat16* lo, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    const int r = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const float v = x[(size_t)r * ldx + c];
        const __nv_bfloat16 h = f2bf(v);
        hi[(size_t)r * ldo + c] = h;
        if (lo) lo[(size_t)r * ldo + c] = f2bf(v - bf2f(h));
    }
}

// ---- skinny GEMM (decode) -----------------------------------------------------------------------------------

// Packs two floats into a BF16 pair (lower k in the low half), round to nearest even.
SQ_DEVICE uint32_t pack_bf2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// hi = BF16(x), lo = BF16(x - hi) for a pair (as split_kernel).
SQ_DEVICE void split_pair(float2 x, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat16 h0 = f2bf(x.x), h1 = f2bf(x.y);
    const __nv_bfloat162 hv{h0, h1};
    hi = *reinterpret_cast<const uint32_t*>(&hv);
    lo = pack_bf2(x.x - bf2f(h0), x.y - bf2f(h1));
}

// Y [M, N] FP32 = X [M, K] (FP32, as BF16 hi + lo) . W [N, K]^T (BF16), M <= 16: per output element the MMA
// sequence of quench6k_gemm_bf16_f32 (m16n8k16 steps over k in order from 0, accumulator from 0), for the hi
// and the lo part, summed as the two-GEMM path does (Y = acc_hi, then Y += acc_lo): the same bits, with W read
// once. One warp per 8 output columns streams its 8 W rows SK_KS k at a time through its own cp.async ring
// (rows padded by 16 B: conflict-free ldmatrix.x4, which gives the standard B fragments). X: XFULL, all M rows
// loaded into shared memory once per block (rows padded by 8 floats); otherwise staged with W in the ring
// (rows padded by 32 B). Per-step X copies in every warp's ring cost ~40% on narrow N, hence XFULL.
//
// F8: W as MXFP8 (E4M3 codes [N, K] and E8M0 exponents [N, K / 32], the shared GEMM's MXFP8 layout) whose
// values are BF16 numbers (code x 2^(e-127) is exact in BF16), so the B fragments, and the bits, are those of
// the BF16 matrix at half the bytes. A step stages 8 rows x 128 codes (rows padded by 16 B) and their 4
// exponents each; lane (g, t4) takes the bytes k = 16 c + {2 t4, 2 t4 + 1} and {8 + 2 t4, 9 + 2 t4} of row g.
//
// B12: W as B12 records (b12.cuh; WE: the side area of exception records), decoded exactly to the BF16 matrix's
// B fragments: the bits of the BF16 matrix at about 0.78 of its bytes. A step stages half a record of each of the
// 8 rows; lane (g, t4) takes its 32 positions of row g (b12.cuh's fragment order). XFULL X is stored in fragment
// order too: per 16 values of a row, lane t4's hi words (k 2 t4, 2 t4 + 1 and 8 + 2 t4, 9 + 2 t4) then its lo
// words, 16 bytes a lane (one 16-byte load per row and sub-step instead of four 4-byte ones).
constexpr int SK_KS = 64, SK_WROW = 2 * SK_KS + 16, SK_W = 8 * SK_WROW, SK_XROW = 4 * SK_KS + 32, SK_XFULL_BYTES = 52 * 1024;
constexpr int SK_KS8 = 128, SK_R8 = SK_KS8 + 16, SK_W8 = 8 * SK_R8 + 32;  // F8: 128 k per step
// Without XFULL, F8 stages X rows of 128 k (padded by 32 B) with W; XFULL for F8 up to SK_XFULL_BYTES8 of X (its
// ring is smaller than BF16's, so the block still fits).
constexpr int SK_XROW8 = 4 * SK_KS8 + 32, SK_XFULL_BYTES8 = 70 * 1024;
// B12 (b12.cuh): 128 k per step, half a record per row: 128 low bytes, 64 code bytes and the 16-byte table, 208 B
// (conflict-free for the lanes' 4-byte and 2-byte reads); X as for F8.
constexpr int SK_R12 = 208, SK_W12 = 8 * SK_R12, SK_XFULL_BYTES12 = 52 * 1024, SK_S12 = 5;

// Weight formats of the skinny kernel: BF16, MXFP8, B12.
constexpr int SKW_BF16 = 0, SKW_MX8 = 1, SKW_B12 = 2;

// XFULL X bytes per row: hi and lo rows of K + 8 BF16 (B12: fragment order, K + 16 words: conflict-free 16-byte
// loads of up to 2 rows per quarter warp).
__host__ __device__ constexpr int skinny_xrow(int k, int wf) { return (wf == SKW_B12 ? k + 16 : k + 8) * 4; }

__host__ __device__ constexpr int skinny_stage(bool xfull, int m, int wf = SKW_BF16) {
    return (wf == SKW_MX8 ? SK_W8 : wf == SKW_B12 ? SK_W12 : SK_W) + (xfull ? 0 : m * (wf != SKW_BF16 ? SK_XROW8 : SK_XROW));
}

// Two E4M3 codes (low byte first) times 2^(e - 127) as BF16x2: exact for MXFP8 values that are BF16 numbers.
SQ_DEVICE uint32_t e4m3x2_bf16x2(uint32_t two, float scale) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xffffu), __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    return *reinterpret_cast<const uint32_t*>(&b);
}

template <bool SPLIT, bool XFULL, int STAGES, int SK_WARPS, int WF = SKW_BF16>
__global__ void __launch_bounds__(SK_WARPS * 32) skinny_kernel(const float* __restrict__ X, int ldx, const void* __restrict__ Wv,
                                                              const uint8_t* __restrict__ WE, int N, int K, float* __restrict__ Y,
                                                              int ldy, int M, float act_c) {
    extern __shared__ __align__(128) uint8_t sk_smem[];
    constexpr bool F8 = WF == SKW_MX8, B12 = WF == SKW_B12, K128 = WF != SKW_BF16;
    constexpr int SKW = F8 ? SK_W8 : B12 ? SK_W12 : SK_W;
    constexpr int KS = K128 ? SK_KS8 : SK_KS, SUBS = KS / 16;
    constexpr int XROW = K128 ? SK_XROW8 : SK_XROW;
    const __nv_bfloat16* W = reinterpret_cast<const __nv_bfloat16*>(Wv);
    const uint8_t* W8 = reinterpret_cast<const uint8_t*>(Wv);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int xld = K + 8;  // XFULL row stride (BF16 elements of the hi and of the lo rows)
    const int xw12 = K + 16;  // B12 XFULL row stride (words)
    const int xbytes = XFULL ? M * skinny_xrow(K, WF) : 0;
    // Persistent: warp gw takes column groups gw, gw + TW, ... as one stream of (group, k step) jobs.
    const int gw = blockIdx.x * SK_WARPS + warp, tw = gridDim.x * SK_WARPS;
    const int groups = (N + 7) / 8;
    const bool active = gw < groups;
    const int steps = K / KS;
    const int jobs = (groups - gw + tw - 1) / tw * steps;
    const int stage = skinny_stage(XFULL, M, WF);
    uint8_t* ring = sk_smem + xbytes + (size_t)warp * STAGES * stage;
    const int g = lane >> 2, t4 = lane & 3;
    const int wdst = g * SK_WROW + t4 * 16;
    const int xpieces = XFULL ? 0 : M * (KS / 4);
    // ldmatrix row address: matrix c = lane / 8 (k offset 8 c), row lane % 8.
    const int lds = (lane & 7) * SK_WROW + (lane >> 3) * 16;
    const bool va = g < M, vb = g + 8 < M;
    // XFULL: lane's words of rows g (and g + 8) of the split X (hi, lo).
    const uint32_t* xfh = reinterpret_cast<const uint32_t*>(sk_smem) + g * (xld / 2) + t4;
    const uint32_t* xfl = xfh + M * xld / 2;
    const uint4* xf12 = reinterpret_cast<const uint4*>(sk_smem) + (g * xw12) / 4 + t4;
    const int xa = SKW + g * XROW + 8 * t4, xb = xa + 8 * XROW;
    float ch[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Producer position: job j = (group gi, step si); lane copies 16 B of W row n0 + g at k offset 8 t4 (rows
    // past N repeat the last row) and, unless XFULL, its share of the M X rows (8 x 16 B per row).
    int pj = 0, pg = gw, ps = 0;
    // B12: a step copies 12 pieces of 16 B per row (the half's low bytes and codes, contiguous in the record), and
    // at even steps (first halves) the 8 rows' tables; lane's pieces lane + 32 i: row, shared-memory offset (rows of
    // [table | low bytes | codes]), record offset of the first half.
    const size_t rec_row = (size_t)(K / B12_BLOCK) * B12_REC;
    int b12_r[4], b12_dst[4], b12_off[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = lane + 32 * i, idx = p % 12;
        b12_r[i] = i < 3 ? p / 12 : lane & 7;
        b12_dst[i] = b12_r[i] * SK_R12 + (i < 3 ? 16 + 16 * idx : 0);
        b12_off[i] = i < 3 ? b12_half(0) + 16 * idx : B12_TABLE;
    }
    auto issue = [&]() {
        uint8_t* slot = ring + (pj % STAGES) * stage;
        const bool ok = pj < jobs;
        const int sc = ok ? ps : 0, gc = ok ? pg : gw;
        if (F8) {
#pragma unroll
            for (int bl = 0; bl < 2; ++bl) {
                const int piece = lane + 32 * bl, r = piece >> 3, ch = piece & 7;
                cp_async16(slot + r * SK_R8 + ch * 16, W8 + (size_t)min(gc * 8 + r, N - 1) * K + sc * SK_KS8 + ch * 16, ok);
            }
            if (lane < 8) cp_async4(slot + 8 * SK_R8 + lane * 4, WE + (size_t)min(gc * 8 + lane, N - 1) * (K / 32) + sc * 4, ok);
        } else if (B12) {
            const size_t at = (size_t)(sc >> 1) * B12_REC;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (i < 3 || (lane < 8 && (sc & 1) == 0))
                    cp_async16(slot + b12_dst[i], W8 + (size_t)min(gc * 8 + b12_r[i], N - 1) * rec_row + at + b12_off[i] + (i < 3 ? (sc & 1) * B12_HALF : 0), ok);
        } else {
            const __nv_bfloat16* wsrc = W + (size_t)min(gc * 8 + g, N - 1) * K + t4 * 8 + sc * SK_KS;
            cp_async16(slot + wdst, wsrc, ok);
            cp_async16(slot + wdst + 64, wsrc + 32, ok);
        }
        if (!XFULL)
            for (int p = lane; p < xpieces; p += 32)
                cp_async16(slot + SKW + (p / (KS / 4)) * XROW + (p % (KS / 4)) * 16,
                           X + (size_t)(p / (KS / 4)) * ldx + sc * KS + (p % (KS / 4)) * 4, ok);
        cp_async_commit();
        ++pj;
        if (++ps == steps) {
            ps = 0;
            pg += tw;
        }
    };
    // PDL: the weights (never written by a predecessor) start streaming before the wait; X only after it,
    // read through L2 (no stale L1 lines from before the predecessor's writes).
    if (XFULL) {
        if (active)
#pragma unroll 1
            for (int i = 0; i < STAGES - 1; ++i) issue();
        pdl_wait();
        pdl_launch_dependents();
        // X split once per block: BF16 hi rows, then lo rows (stride xld BF16), i.e. the A fragments' words.
        uint32_t* xh = reinterpret_cast<uint32_t*>(sk_smem);
        uint32_t* xl = xh + M * xld / 2;
        // float4 loads, SK_XU in flight per thread before any is split (the loads are the latency here).
        constexpr int SK_XU = 8, TH = SK_WARPS * 32;
        const int q4 = M * (K / 4);
        for (int i0 = threadIdx.x; i0 < q4; i0 += TH * SK_XU) {
            float4 v[SK_XU];
#pragma unroll
            for (int u = 0; u < SK_XU; ++u) {
                const int i = i0 + u * TH;
                if (i < q4) v[u] = __ldcg(reinterpret_cast<const float4*>(X + (size_t)(i / (K / 4)) * ldx) + i % (K / 4));
            }
#pragma unroll
            for (int u = 0; u < SK_XU; ++u) {
                const int i = i0 + u * TH;
                if (i < q4) {
                    const int r = i / (K / 4), c = 2 * (i % (K / 4));
                    if (B12) {
                        // Pair c (k 2 c, 2 c + 1): aligned 16 c / 8, lane (c % 8) % 4, hi word (c % 8) / 4, lo word + 2.
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int cp = c + e, o = r * xw12 + (cp >> 3) * 16 + (cp & 3) * 4 + ((cp >> 2) & 1);
                            split_pair(e ? make_float2(v[u].z, v[u].w) : make_float2(v[u].x, v[u].y), xh[o], xh[o + 2]);
                        }
                        continue;
                    }
                    split_pair(make_float2(v[u].x, v[u].y), xh[r * (xld / 2) + c], xl[r * (xld / 2) + c]);
                    split_pair(make_float2(v[u].z, v[u].w), xh[r * (xld / 2) + c + 1], xl[r * (xld / 2) + c + 1]);
                }
            }
        }
        __syncthreads();
        if (!active) return;
    } else {
        pdl_wait();
        pdl_launch_dependents();
        if (!active) return;
#pragma unroll 1
        for (int i = 0; i < STAGES - 1; ++i) issue();
    }
    int cg = gw, cs = 0;
    uint4 b12t = make_uint4(0, 0, 0, 0);
    for (int j = 0; j < jobs; ++j) {
        cp_async_wait<STAGES - 2>();
        __syncwarp();
        const uint8_t* slot = ring + (j % STAGES) * stage;
        uint32_t b[2 * SUBS];
        if (F8) {
            const uint8_t* rw = slot + g * SK_R8 + 4 * (t4 >> 1);
            const int sh = 16 * (t4 & 1);
            const uint32_t ee = *reinterpret_cast<const uint32_t*>(slot + 8 * SK_R8 + 4 * g);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float sc = __uint_as_float(((ee >> (8 * (c >> 1))) & 0xffu) << 23);
                b[2 * c] = e4m3x2_bf16x2(*reinterpret_cast<const uint32_t*>(rw + 16 * c) >> sh, sc);
                b[2 * c + 1] = e4m3x2_bf16x2(*reinterpret_cast<const uint32_t*>(rw + 16 * c + 8) >> sh, sc);
            }
        } else if (B12) {
            const uint8_t* rb = slot + g * SK_R12;
            // The table comes with the record's first half (the warp takes a group's steps in order).
            if ((cs & 1) == 0) b12t = *reinterpret_cast<const uint4*>(rb);
            const uint4 t = b12t;
            if (!b12_exception(t.w)) {
                // The lane's 32 low bytes and 16 code bytes of the half record.
                const uint4 l0 = *reinterpret_cast<const uint4*>(rb + 16 + 32 * t4), l1 = *reinterpret_cast<const uint4*>(rb + 32 + 32 * t4);
                const uint4 cq = *reinterpret_cast<const uint4*>(rb + 16 + B12_CODES + 16 * t4);
                const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w}, cw[4] = {cq.x, cq.y, cq.z, cq.w};
#pragma unroll
                for (int c = 0; c < 8; ++c) b12_decode4(lw[c], cw[c >> 1] >> (16 * (c & 1)), t, b[2 * c], b[2 * c + 1]);
            } else {
                // An exception record: its BF16 values from the side area.
                const uint16_t* sv = reinterpret_cast<const uint16_t*>(WE) + (size_t)t.x * B12_BLOCK + (cs & 1) * 128 + 2 * t4;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    b[2 * c] = __ldg(reinterpret_cast<const unsigned int*>(sv + 16 * c));
                    b[2 * c + 1] = __ldg(reinterpret_cast<const unsigned int*>(sv + 16 * c + 8));
                }
            }
        } else {
            ldmatrix_x4(b, slot + lds);
            ldmatrix_x4(b + 4, slot + lds + 64);
        }
        uint32_t ah[SUBS][4], al[SUBS][4];
        const float2 z = make_float2(0.0f, 0.0f);
        const int k = cs * KS;
#pragma unroll
        for (int sub = 0; sub < SUBS; ++sub) {
            float2 x0, x1, x2, x3;
            if (XFULL && B12) {
                const uint4 q0 = va ? xf12[(k / 16 + sub) * 4] : make_uint4(0, 0, 0, 0);
                const uint4 q1 = vb ? xf12[2 * xw12 + (k / 16 + sub) * 4] : make_uint4(0, 0, 0, 0);
                ah[sub][0] = q0.x, ah[sub][2] = q0.y, al[sub][0] = q0.z, al[sub][2] = q0.w;
                ah[sub][1] = q1.x, ah[sub][3] = q1.y, al[sub][1] = q1.z, al[sub][3] = q1.w;
                continue;
            }
            if (XFULL) {
                const int kk = (k + 16 * sub) / 2;
                ah[sub][0] = va ? xfh[kk] : 0u;
                ah[sub][1] = vb ? xfh[8 * xld / 2 + kk] : 0u;
                ah[sub][2] = va ? xfh[kk + 4] : 0u;
                ah[sub][3] = vb ? xfh[8 * xld / 2 + kk + 4] : 0u;
                if (SPLIT) {
                    al[sub][0] = va ? xfl[kk] : 0u;
                    al[sub][1] = vb ? xfl[8 * xld / 2 + kk] : 0u;
                    al[sub][2] = va ? xfl[kk + 4] : 0u;
                    al[sub][3] = vb ? xfl[8 * xld / 2 + kk + 4] : 0u;
                }
                continue;
            } else {
                x0 = va ? *reinterpret_cast<const float2*>(slot + xa + 64 * sub) : z;
                x1 = vb ? *reinterpret_cast<const float2*>(slot + xb + 64 * sub) : z;
                x2 = va ? *reinterpret_cast<const float2*>(slot + xa + 64 * sub + 32) : z;
                x3 = vb ? *reinterpret_cast<const float2*>(slot + xb + 64 * sub + 32) : z;
            }
            split_pair(x0, ah[sub][0], al[sub][0]);
            split_pair(x1, ah[sub][1], al[sub][1]);
            split_pair(x2, ah[sub][2], al[sub][2]);
            split_pair(x3, ah[sub][3], al[sub][3]);
        }
        __syncwarp();
        issue();
#pragma unroll
        for (int sub = 0; sub < SUBS; ++sub) {
            const uint32_t bb[2] = {b[2 * sub], b[2 * sub + 1]};
            mma_bf16(ch, ah[sub], bb);
            if (SPLIT) mma_bf16(cl, al[sub], bb);
        }
        if (++cs == steps) {
            const int n0 = cg * 8;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = g + (e >> 1) * 8, n = n0 + 2 * t4 + (e & 1);
                if (row < M && n < N) {
                    const float v = SPLIT ? ch[e] + cl[e] : ch[e];
                    Y[(size_t)row * ldy + n] = act_c != 0.0f ? act_sq(v, act_c) : v;
                }
                ch[e] = 0.0f;
                cl[e] = 0.0f;
            }
            cs = 0;
            cg += tw;
        }
    }
    cp_async_wait<0>();
}

template <bool SPLIT, bool XFULL, int STAGES, int SK_WARPS, int WF>
cudaError_t skinny_launch(const float* x, int ldx, const void* w, const uint8_t* we, int N, int K, float* y, int ldy, int M,
                          float act_c, cudaStream_t st) {
    const size_t xbytes = XFULL ? (size_t)M * skinny_xrow(K, WF) : 0;
    const size_t smem = xbytes + (size_t)SK_WARPS * STAGES * skinny_stage(XFULL, M, WF);
    static bool attr = false;
    if (!attr) {
        const size_t xmost = WF == SKW_MX8 ? SK_XFULL_BYTES8 : WF == SKW_B12 ? SK_XFULL_BYTES12 : SK_XFULL_BYTES;
        const size_t most = XFULL ? xmost + (size_t)SK_WARPS * STAGES * skinny_stage(true, 0, WF)
                                  : (size_t)SK_WARPS * STAGES * skinny_stage(false, WF != SKW_BF16 ? (STAGES >= 6 ? 4 : STAGES >= 3 ? 8 : 16) : (STAGES >= 8 ? 4 : 16), WF);
        const cudaError_t e = cudaFuncSetAttribute(skinny_kernel<SPLIT, XFULL, STAGES, SK_WARPS, WF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)most);
        if (e != cudaSuccess) return e;
        attr = true;
    }
    // Persistent grid (XFULL: X is loaded once per block): at most the resident blocks.
    static int resident = 0;
    if (resident == 0) {
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, skinny_kernel<SPLIT, XFULL, STAGES, SK_WARPS, WF>, SK_WARPS * 32, smem);
        resident = sms * max(per, 1);
    }
    const unsigned blocks = (unsigned)min((N + 8 * SK_WARPS - 1) / (8 * SK_WARPS), resident);
    return sq_launch(skinny_kernel<SPLIT, XFULL, STAGES, SK_WARPS, WF>, dim3(blocks), dim3(SK_WARPS * 32), smem, st, x, ldx, w, we,
                     N, K, y, ldy, M, act_c);
}

template <bool SPLIT, int WF>
cudaError_t skinny_pick(const float* x, int ldx, const void* w, const uint8_t* we, int N, int K, float* y, int ldy, int M,
                        float act_c, cudaStream_t st) {
    // 8 stages of 64 k: 7 KB of BF16 W in flight per warp (F8: 6 stages of 128 k, 5 KB; B12: 5 of 128 k, 8 KB).
    // More rows than 4 without XFULL: 3 (shared memory).
    constexpr int S = WF == SKW_MX8 ? 6 : WF == SKW_B12 ? SK_S12 : 8;
    const size_t xb = (size_t)M * skinny_xrow(K, WF);
    if (xb <= (WF == SKW_MX8 ? SK_XFULL_BYTES8 : WF == SKW_B12 ? SK_XFULL_BYTES12 : SK_XFULL_BYTES)) {
        return skinny_launch<SPLIT, true, S, 4, WF>(x, ldx, w, we, N, K, y, ldy, M, act_c, st);
    }
    if constexpr (WF != SKW_BF16) {
        // X staged with W per step: rows of 128 k (544 B) per stage.
        if (M > 8) return skinny_launch<SPLIT, false, 2, 4, WF>(x, ldx, w, we, N, K, y, ldy, M, act_c, st);
        if (M > 4) return skinny_launch<SPLIT, false, 3, 4, WF>(x, ldx, w, we, N, K, y, ldy, M, act_c, st);
        return skinny_launch<SPLIT, false, 6, 4, WF>(x, ldx, w, we, N, K, y, ldy, M, act_c, st);
    } else {
        if (M > 4) return skinny_launch<SPLIT, false, 3, 4, WF>(x, ldx, w, we, N, K, y, ldy, M, act_c, st);
        return skinny_launch<SPLIT, false, S, 4, WF>(x, ldx, w, we, N, K, y, ldy, M, act_c, st);
    }
}

// ---- narrow GEMV (decode): FP32 FMAs, several matrices of one input per launch -------------------------------

// Y [M, n] = X [M, K] (FP32) . W [n, K]^T for M <= NV_MT rows and up to NV_PARTS matrices (parts) that share X.
// One warp takes NV_ROWS consecutive rows of a part over a K slice: K in chunks of 256, lane l the 8 values
// 8 l .. 8 l + 7 of each chunk (B12: its 8 positions of the record, b12_nv_k), chunks ks, ks + KS, ... for slice ks
// of KS. Per output, the lane's sum is an FMA chain over its values in chunk order, k ascending within a chunk;
// then the butterfly sum over the lanes (every lane the same bits), then the KS slices' sums added in slice order
// (shared memory). KS is a function of the matrix's shape only, and a row's sums never depend on the other rows,
// so the bits do not depend on M. The input is each value's BF16 hi + lo parts (split_pair; SPLIT false: hi), as
// the skinny GEMM's, as an FP32 sum (exact); a `raw` part (the router) takes X as it is (FP32). The weights' values are exact in FP32 (BF16, MXFP8, B12); the first
// chunk's weights load before the PDL wait. Epilogues: store, relu(c tanh(y / c))^2 (act_sq), and the router's
// (s = sigmoid(y) to y [t, row], s + bias[row] to y [t, NE + row]).
constexpr int NV_WARPS = 8, NV_ROWS = 8, NV_PARTS = 4, NV_MT = 8;
constexpr int NV_BF16 = 0, NV_MX8 = 1, NV_B12 = 2;
constexpr int NV_STORE = 0, NV_ACT = 1, NV_ROUTER = 2;

struct NvPart {
    const uint8_t* w;
    const uint8_t* we;  // MXFP8: E8M0 exponents [n, K / 32]; B12: the side area
    const float* bias;  // router: [n]
    float* y;
    int n, ldy, fmt, epi, raw, ks, blocks;
    float c;
};
struct NvArgs {
    NvPart p[NV_PARTS];
    int count;
};

// The k (within its record) of B12 position j (0-7) of lane l: half l >> 4, positions 8 (l & 15) + j.
SQ_DEVICE int b12_nv_k(int lane, int j) {
    const int qi = lane & 15;
    return 128 * (lane >> 4) + 32 * (qi & 3) + 2 * (qi >> 2) + (j & 1) + 8 * (j >> 1);
}

template <int F>
struct NvRaw;

template <>
struct NvRaw<NV_BF16> {
    uint4 w[NV_ROWS];
    SQ_DEVICE void load(const NvPart& P, int row0, int K, int c, int lane) {
#pragma unroll
        for (int r = 0; r < NV_ROWS; ++r) {
            const int row = min(row0 + r, P.n - 1);
            w[r] = __ldg(reinterpret_cast<const uint4*>(P.w + ((size_t)row * K + 256 * c) * 2) + lane);
        }
    }
    SQ_DEVICE void values(const NvPart&, int, int, int, int r, float (&v)[8]) const {
        const uint32_t u[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __uint_as_float(u[i] << 16);
            v[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
        }
    }
};

template <>
struct NvRaw<NV_MX8> {
    uint2 w[NV_ROWS];
    uint32_t e[NV_ROWS];
    SQ_DEVICE void load(const NvPart& P, int row0, int K, int c, int lane) {
#pragma unroll
        for (int r = 0; r < NV_ROWS; ++r) {
            const int row = min(row0 + r, P.n - 1);
            w[r] = __ldg(reinterpret_cast<const uint2*>(P.w + (size_t)row * K + 256 * c) + lane);
            e[r] = __ldg(P.we + (size_t)row * (K / 32) + 8 * c + (lane >> 2));
        }
    }
    SQ_DEVICE void values(const NvPart&, int, int, int, int r, float (&v)[8]) const {
        const float sc = __uint_as_float(e[r] << 23);
        const uint32_t u[2] = {w[r].x, w[r].y};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((u[i >> 1] >> (16 * (i & 1))) & 0xffffu), __NV_E4M3);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
            v[2 * i] = f.x * sc;
            v[2 * i + 1] = f.y * sc;
        }
    }
};

template <>
struct NvRaw<NV_B12> {
    uint4 t[NV_ROWS];
    uint2 lo[NV_ROWS];
    uint32_t cc[NV_ROWS];
    SQ_DEVICE void load(const NvPart& P, int row0, int K, int c, int lane) {
        const int h = lane >> 4, qi = lane & 15;
#pragma unroll
        for (int r = 0; r < NV_ROWS; ++r) {
            const int row = min(row0 + r, P.n - 1);
            const uint8_t* rp = P.w + ((size_t)row * (K / B12_BLOCK) + c) * B12_REC;
            t[r] = __ldg(reinterpret_cast<const uint4*>(rp + B12_TABLE));
            lo[r] = __ldg(reinterpret_cast<const uint2*>(rp + b12_half(h) + 8 * qi));
            cc[r] = __ldg(reinterpret_cast<const unsigned int*>(rp + b12_half(h) + B12_CODES + 4 * qi));
        }
    }
    SQ_DEVICE void values(const NvPart& P, int row0, int K, int c, int r, float (&v)[8], int lane) const {
        uint32_t p[4];
        if (b12_exception(t[r].w)) {
            const uint16_t* sd = reinterpret_cast<const uint16_t*>(P.we) + (size_t)t[r].x * B12_BLOCK;
#pragma unroll
            for (int i = 0; i < 4; ++i) p[i] = *reinterpret_cast<const uint32_t*>(sd + b12_nv_k(lane, 2 * i));
        } else {
            b12_decode4(lo[r].x, cc[r], t[r], p[0], p[1]);
            b12_decode4(lo[r].y, cc[r] >> 16, t[r], p[2], p[3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __uint_as_float(p[i] << 16);
            v[2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
        }
    }
};

// x as the BF16 hi + lo parts summed in FP32 (SPLIT false: hi).
template <bool SPLIT>
SQ_DEVICE float nv_x(float x) {
    const float h = bf2f(f2bf(x));
    return SPLIT ? h + bf2f(f2bf(x - h)) : h;
}

template <int MT, bool SPLIT, bool XS, int F>
SQ_DEVICE void nv_part(const NvPart& P, int bl, const float* __restrict__ X, int ldx, int K, int M, float* red, float* xs) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, KS = P.ks;
    const int ks = warp % KS, row0 = (bl * (NV_WARPS / KS) + warp / KS) * NV_ROWS;
    const int chunks = K / 256;
    float acc[NV_ROWS][MT];
#pragma unroll
    for (int r = 0; r < NV_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
    NvRaw<F> cur, nxt;
    const bool any = row0 < P.n;
    if (any && ks < chunks) cur.load(P, row0, K, ks, lane);
    pdl_wait();
    pdl_launch_dependents();
    // When multiple rows share a staged X, form hi + lo once per block instead of once
    // per consuming warp. The router always uses the unrounded FP32 input.
    constexpr bool stage_split = XS && (MT == 2 || MT == 4);
    if constexpr (XS) {
        // The block's copy of X [M, K], read from L2.
        for (int i = 4 * threadIdx.x; i < M * K; i += 4 * NV_WARPS * 32) {
            const int t = i / K, k = i - t * K;
            float4 q = __ldcg(reinterpret_cast<const float4*>(X + (size_t)t * ldx + k));
            if (stage_split && !P.raw) {
                q = make_float4(nv_x<SPLIT>(q.x), nv_x<SPLIT>(q.y), nv_x<SPLIT>(q.z), nv_x<SPLIT>(q.w));
            }
            *reinterpret_cast<float4*>(xs + i) = q;
        }
        __syncthreads();
    }
    for (int c = ks; any && c < chunks; c += KS) {
        if (c + KS < chunks) nxt.load(P, row0, K, c + KS, lane);
        float x[MT][8];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= M) break;
            const float* xr = (XS ? xs + (size_t)t * K : X + (size_t)t * ldx) + 256 * c;
            if constexpr (F == NV_B12) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 q = XS ? *reinterpret_cast<const float2*>(xr + b12_nv_k(lane, 2 * i))
                                        : __ldcg(reinterpret_cast<const float2*>(xr + b12_nv_k(lane, 2 * i)));
                    x[t][2 * i] = q.x, x[t][2 * i + 1] = q.y;
                }
            } else {
                const float4 q0 = XS ? *reinterpret_cast<const float4*>(xr + 8 * lane) : __ldcg(reinterpret_cast<const float4*>(xr + 8 * lane));
                const float4 q1 = XS ? *reinterpret_cast<const float4*>(xr + 8 * lane + 4) : __ldcg(reinterpret_cast<const float4*>(xr + 8 * lane + 4));
                x[t][0] = q0.x, x[t][1] = q0.y, x[t][2] = q0.z, x[t][3] = q0.w;
                x[t][4] = q1.x, x[t][5] = q1.y, x[t][6] = q1.z, x[t][7] = q1.w;
            }
            if (!stage_split && !P.raw) {
#pragma unroll
                for (int j = 0; j < 8; ++j) x[t][j] = nv_x<SPLIT>(x[t][j]);
            }
        }
#pragma unroll
        for (int r = 0; r < NV_ROWS; ++r) {
            float v[8];
            if constexpr (F == NV_B12)
                cur.values(P, row0, K, c, r, v, lane);
            else
                cur.values(P, row0, K, c, r, v);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= M) break;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[r][t] = fmaf(v[j], x[t][j], acc[r][t]);
            }
        }
        cur = nxt;
    }
    // Butterfly sums (every lane the same bits), then the slices in order.
#pragma unroll
    for (int r = 0; r < NV_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = warp_sum_p(acc[r][t]);
    constexpr int NS = NV_ROWS * MT;
    if (KS > 1) {
#pragma unroll
        for (int i = 0; i < NS; ++i)
            if (i % 32 == lane) red[warp * NS + i] = acc[i / MT][i % MT];
        __syncthreads();
        if (ks != 0) return;
    }
#pragma unroll
    for (int i0 = 0; i0 < NS; i0 += 32) {
        const int i = i0 + lane;
        if (i >= NS) break;
        const int r = i / MT, t = i % MT, row = row0 + r;
        float y = 0.0f;
        if (KS > 1) {
            y = red[warp * NS + i];
            for (int s2 = 1; s2 < KS; ++s2) y += red[(warp + s2) * NS + i];
        } else {
#pragma unroll
            for (int q = 0; q < NS; ++q)
                if (q == i) y = acc[q / MT][q % MT];
        }
        if (t >= M || row >= P.n) continue;
        if (P.epi == NV_ROUTER) {
            const float sg = sigmoid_p(y);
            P.y[(size_t)t * P.ldy + row] = sg;
            P.y[(size_t)t * P.ldy + NE + row] = sg + P.bias[row];
        } else {
            P.y[(size_t)t * P.ldy + row] = P.epi == NV_ACT ? act_sq(y, P.c) : y;
        }
    }
}

// XS: X [M, K] staged in shared memory (dynamic, M K floats) once per block. FM: the formats the launch's parts
// have (bit 1 << fmt), so that a launch carries only its formats' code (registers).
template <int MT, bool SPLIT, bool XS, int FM>
__global__ void __launch_bounds__(NV_WARPS * 32, MT <= 2 && FM != 4 ? 2 : 1) nv_kernel(NvArgs a, const float* __restrict__ X, int ldx, int K, int M) {
    __shared__ float red[NV_WARPS * NV_ROWS * MT];
    extern __shared__ __align__(16) float nv_xs[];
    int bl = blockIdx.x, pi = 0;
    while (pi + 1 < a.count && bl >= a.p[pi].blocks) bl -= a.p[pi++].blocks;
    const NvPart& P = a.p[pi];
    if constexpr (FM & (1 << NV_MX8))
        if (P.fmt == NV_MX8) return nv_part<MT, SPLIT, XS, NV_MX8>(P, bl, X, ldx, K, M, red, nv_xs);
    if constexpr (FM & (1 << NV_B12))
        if (P.fmt == NV_B12) return nv_part<MT, SPLIT, XS, NV_B12>(P, bl, X, ldx, K, M, red, nv_xs);
    if constexpr (FM & (1 << NV_BF16)) nv_part<MT, SPLIT, XS, NV_BF16>(P, bl, X, ldx, K, M, red, nv_xs);
}

// Most bytes of a staged X (shared memory).
constexpr int NV_XS_BYTES = 96 * 1024;

template <int MT, bool SPLIT, bool XS, int FM>
static cudaError_t nv_go(const NvArgs& a, unsigned blocks, const float* x, int ldx, int K, int m, cudaStream_t st) {
    static bool attr = false;
    if (XS && !attr) {
        if (const cudaError_t e = cudaFuncSetAttribute(nv_kernel<MT, SPLIT, XS, FM>, cudaFuncAttributeMaxDynamicSharedMemorySize, NV_XS_BYTES);
            e != cudaSuccess)
            return e;
        attr = true;
    }
    return sq_launch(nv_kernel<MT, SPLIT, XS, FM>, dim3(blocks), NV_WARPS * 32, XS ? (size_t)m * K * 4 : 0, st, a, x, ldx, K, m);
}

// X staged when it fits and each warp has at least 3 chunks (fewer: the staging's latency is not hidden).
template <int MT, bool SPLIT, int FM>
static cudaError_t nv_go(const NvArgs& a, unsigned blocks, const float* x, int ldx, int K, int m, cudaStream_t st) {
    int most_ks = 1;
    for (int i = 0; i < a.count; ++i) most_ks = max(most_ks, a.p[i].ks);
    return (size_t)m * K * 4 <= (size_t)NV_XS_BYTES && K / 256 >= 3 * most_ks ? nv_go<MT, SPLIT, true, FM>(a, blocks, x, ldx, K, m, st)
                                                                              : nv_go<MT, SPLIT, false, FM>(a, blocks, x, ldx, K, m, st);
}

template <int MT, bool SPLIT>
static cudaError_t nv_go(const NvArgs& a, int fm, unsigned blocks, const float* x, int ldx, int K, int m, cudaStream_t st) {
    switch (fm) {
        case 1 << NV_BF16: return nv_go<MT, SPLIT, 1 << NV_BF16>(a, blocks, x, ldx, K, m, st);
        case 1 << NV_MX8: return nv_go<MT, SPLIT, 1 << NV_MX8>(a, blocks, x, ldx, K, m, st);
        case 1 << NV_B12: return nv_go<MT, SPLIT, 1 << NV_B12>(a, blocks, x, ldx, K, m, st);
        case (1 << NV_BF16) | (1 << NV_MX8): return nv_go<MT, SPLIT, (1 << NV_BF16) | (1 << NV_MX8)>(a, blocks, x, ldx, K, m, st);
        default: return cudaErrorInvalidValue;
    }
}

// ---- B12 storage (b12.cuh): encoding at load and its check ---------------------------------------------------

// One warp per record of W BF16 [rows, K] into rec [rows, K / 256] records. An exception record takes the next
// index of *count; its values go to side[index] when index < cap.
__global__ void __launch_bounds__(256) b12_encode_kernel(const uint16_t* __restrict__ w, int rows, int K, uint8_t* rec, uint16_t* side,
                                                         int cap, int* count) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ uint32_t seen_all[8][8];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nb = K / B12_BLOCK;
    const long r = (long)blockIdx.x * 8 + wi;
    if (r >= (long)rows * nb) return;
    const int row = (int)(r / nb), blk = (int)(r % nb);
    const uint16_t* src = w + (size_t)row * K + (size_t)blk * B12_BLOCK;
    uint32_t* seen = seen_all[wi];
    if (lane < 8) seen[lane] = 0;
    __syncwarp();
    // Lane: positions 8 (lane % 16) .. + 7 of half lane / 16.
    const int h = lane >> 4, q0 = 8 * (lane & 15);
    uint16_t v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = src[b12_k(h, q0 + i)];
        atomicOr(&seen[v[i] >> 13], 1u << ((v[i] >> 8) & 31));
    }
    __syncwarp();
    uint32_t sw[8];
    int n = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sw[j] = seen[j];
        n += __popc(sw[j]);
    }
    uint8_t* out = rec + (size_t)r * B12_REC;
    if (n > 16 || (sw[7] >> 31)) {
        int idx = 0;
        if (lane == 0) idx = atomicAdd(count, 1);
        idx = __shfl_sync(0xffffffffu, idx, 0);
        if (idx < cap)
#pragma unroll
            for (int i = 0; i < 8; ++i) side[(size_t)idx * B12_BLOCK + 8 * lane + i] = src[8 * lane + i];
        *reinterpret_cast<uint2*>(out + b12_half(h) + q0) = make_uint2(0, 0);
        *reinterpret_cast<uint32_t*>(out + b12_half(h) + B12_CODES + q0 / 2) = 0;
        if (lane == 0) *reinterpret_cast<uint4*>(out + B12_TABLE) = make_uint4((uint32_t)idx, 0, 0, 0xff000000u);
        return;
    }
    uint32_t codes = 0, lo0 = 0, lo1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = v[i] >> 8, hw = h >> 5;
        int rank = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) rank += j < hw ? __popc(sw[j]) : j == hw ? __popc(sw[j] & ((1u << (h & 31)) - 1u)) : 0;
        codes |= (uint32_t)rank << (4 * i);
        if (i < 4) lo0 |= (uint32_t)(v[i] & 0xff) << (8 * i);
        else lo1 |= (uint32_t)(v[i] & 0xff) << (8 * (i - 4));
    }
    *reinterpret_cast<uint2*>(out + b12_half(h) + q0) = make_uint2(lo0, lo1);
    *reinterpret_cast<uint32_t*>(out + b12_half(h) + B12_CODES + q0 / 2) = codes;
    // Table entry `lane` (< 16): the lane-th distinct high byte, else the first.
    if (lane < 16) {
        int want = lane < n ? lane : 0, hb = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = __popc(sw[j]);
            if (want >= 0 && want < c) {
                uint32_t m = sw[j];
                for (int q = 0; q < want; ++q) m &= m - 1;
                hb = 32 * j + __ffs(m) - 1;
            }
            want -= c;
        }
        out[B12_TABLE + lane] = (uint8_t)hb;
    }
}

// Decodes every aligned 16 of the records as the GEMMs do and counts the values that differ from W (BF16 [rows, K])
// into *bad (exception records: from side, an index past cap counts as wrong).
__global__ void b12_check_kernel(const uint8_t* __restrict__ rec, const uint16_t* __restrict__ side, int cap, const uint16_t* __restrict__ w,
                                 int rows, int K, int* bad) {
    pdl_wait();
    pdl_launch_dependents();
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * (K / 16)) return;
    const int row = (int)(i / (K / 16)), g16 = (int)(i % (K / 16)), blk = g16 / 16, g = g16 % 16;
    const uint8_t* rp = rec + ((size_t)row * (K / B12_BLOCK) + blk) * B12_REC;
    const uint4 t = __ldg(reinterpret_cast<const uint4*>(rp + B12_TABLE));
    uint32_t got[8];
    int nbad = 0;
    if (b12_exception(t.w)) {
        if (t.x >= (uint32_t)cap) {
            atomicAdd(bad, 16);
            return;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) got[j] = *reinterpret_cast<const uint32_t*>(side + (size_t)t.x * B12_BLOCK + 16 * g + 2 * j);
    } else {
        uint4 lo;
        uint2 cc;
        b12_fetch16(rp, g >> 3, g & 7, lo, cc);
        b12_decode16(lo, cc, t, got);
    }
    const uint32_t* want = reinterpret_cast<const uint32_t*>(w + (size_t)row * K + (size_t)blk * B12_BLOCK + 16 * g);
#pragma unroll
    for (int j = 0; j < 8; ++j) nbad += got[j] != want[j];
    if (nbad) atomicAdd(bad, nbad);
}

// B12 records [rows, K / 256] -> BF16 [rows, ldo] (the many-row GEMMs read the decoded matrix): one warp per record,
// lane L the 8 positions 8 (L & 15) .. of half L >> 4 (sub-steps c, c + 1 of one t4), an exception record's
// values 8 L .. 8 L + 7 from the side area.
__global__ void __launch_bounds__(256) b12_decode_kernel(const uint8_t* __restrict__ rec, const uint16_t* __restrict__ side, long nrec,
                                                         int K, uint16_t* __restrict__ out, int ldo) {
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, h = lane >> 4, qi = lane & 15;
    const int nb = K / B12_BLOCK;
    for (long r = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5; r < nrec; r += ((long)gridDim.x * blockDim.x) >> 5) {
        const uint8_t* rp = rec + (size_t)r * B12_REC;
        uint16_t* o = out + (size_t)(r / nb) * ldo + (size_t)(r % nb) * B12_BLOCK;
        const uint4 t = __ldg(reinterpret_cast<const uint4*>(rp + B12_TABLE));
        if (b12_exception(t.w)) {
            *reinterpret_cast<uint4*>(o + 8 * lane) = __ldg(reinterpret_cast<const uint4*>(side + (size_t)t.x * B12_BLOCK + 8 * lane));
            continue;
        }
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(rp + b12_half(h) + 8 * qi));
        const uint32_t cc = __ldg(reinterpret_cast<const unsigned int*>(rp + b12_half(h) + B12_CODES + 4 * qi));
        // Positions 8 qi .. 8 qi + 7: t4 = qi >> 2, sub-steps c = 2 (qi & 3) and c + 1.
        const int k0 = 128 * h + 32 * (qi & 3) + 2 * (qi >> 2);
        uint32_t p0, p1, p2, p3;
        b12_decode4(lo.x, cc, t, p0, p1);
        b12_decode4(lo.y, cc >> 16, t, p2, p3);
        uint32_t* w = reinterpret_cast<uint32_t*>(o + k0);
        w[0] = p0, w[4] = p1, w[8] = p2, w[12] = p3;
    }
}

// Decodes MXFP4 rows of one matrix [N, K] to FP32 (checks).
__global__ void mxfp4_decode_kernel(const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, int N, int K, float* out) {
    pdl_wait();
    pdl_launch_dependents();
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * K) return;
    const int n = (int)(i / K), k = (int)(i % K);
    const uint8_t b = wc[(size_t)n * (K / 2) + k / 2];
    const float sc = __uint_as_float((unsigned)ws[(size_t)n * (K / 32) + k / 32] << 23);
    out[i] = e2m1((k & 1) ? (b >> 4) : (b & 15)) * sc;
}

// Warm a prefix of the next GDP input projection in L2. Each thread writes a
// private word so the compiler keeps the loads. Nothing consumes these words.
__global__ void prefetch_kernel(const uint4* weights, int count, unsigned* sink) {
    unsigned acc = 0;
    const int stride = gridDim.x * blockDim.x;
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    // Issue eight independent loads before checking the loop bound again.
    int i = tid;
    for (; i + 7 * stride < count; i += 8 * stride) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4 v = __ldcg(weights + i + j * stride);
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    for (; i < count; i += stride) {
        const uint4 v = __ldcg(weights + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[tid] = acc;
}

}  // namespace

#define M5_LAUNCH(...) return (__VA_ARGS__)

template <bool B16>
static cudaError_t attention_launch(const float* proj, int ld, int qcol, const uint8_t* kv, const float* kvs, const int* sel,
                                    const int* count, int k, int T, float* out, int ldo, float* part, int part_rows, bool tc, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    // Long steps (tc): the FP8 cache on the tensor cores.
    if constexpr (!B16) {
        if (tc)
            M5_LAUNCH(sq_launch(attention_mma_kernel, T, 128, 0, st, proj, ld, qcol, kv, kvs, sel, count, k, out, ldo));
    }
    // Prefill (engine calls pass part): the tiled per-row kernel (the same bits as attention_kernel).
    if (part && T > part_rows) M5_LAUNCH(sq_launch(attention_tile_kernel<B16>, T, AT_THREADS, 0, st, proj, ld, qcol, kv, kvs, sel, count, k, out, ldo));
    // The recurrence reads whole 32-key tiles and places a 16-byte aligned copy ring after
    // the padded scores and indices. For unpadded strides use the per-row kernel below.
    if (part && T <= part_rows && k <= REC_KMAX && k % 32 == 0) {
        static bool attr = false;
        const size_t ring = REC_S * 32 * (REC_T * (B16 ? 2 : 1) + sizeof(float));
        const size_t smem = rec_words(k) * sizeof(float) + ring;
        if (!attr) {
            const cudaError_t e = cudaFuncSetAttribute(attention_rec_kernel<B16>, cudaFuncAttributeMaxDynamicSharedMemorySize, rec_words(REC_KMAX) * sizeof(float) + ring);
            if (e != cudaSuccess) return e;
            attr = true;
        }
        if (const cudaError_t e = sq_launch(attention_scores_kernel<B16>, dim3(T, (k + 31) / 32), 512, 0, st, proj, ld, qcol, kv, kvs, sel, count, k, part); e != cudaSuccess) return e;
        M5_LAUNCH(sq_launch(attention_rec_kernel<B16>, dim3(T, AH, AD / REC_T), REC_T, smem, st, kv, kvs, sel, count, k, part, out, ldo));
    }
    M5_LAUNCH(sq_launch(attention_kernel<B16>, T, 512, 0, st, proj, ld, qcol, kv, kvs, sel, count, k, out, ldo));
}

extern "C" {

cudaError_t quench6k_m5_prefetch(const uint8_t* weights, int count, int blocks, unsigned* sink, cudaStream_t st) {
    // Regular stream order on a dedicated stream. The weights are immutable.
    prefetch_kernel<<<blocks, 128, 0, st>>>(reinterpret_cast<const uint4*>(weights), count, sink);
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_m5_embed(const int* tokens, int T, const void* table, float* S, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(embed_kernel, T, 256, 0, st, tokens, (const __nv_bfloat16*)table, S));
}

cudaError_t quench6k_m5_embed_rows(const int* tokens, int T, const void* table, const int* img_rows, const float* emb, float* out,
                                   cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(embed_rows_kernel, T, 256, 0, st, tokens, (const __nv_bfloat16*)table, img_rows, emb, out));
}

cudaError_t quench6k_m5_bf16_rows(const float* x, int ldx, int rows, int n, void* out, int ldo, const int* rowoff, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(bf16_rows_kernel, rows, 256, 0, st, x, ldx, n, (__nv_bfloat16*)out, ldo, rowoff));
}

cudaError_t quench6k_m5_add3(const float* a, const float* b, const float* c, float* out, long n, cudaStream_t st) {
    if (n == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(add3_kernel, (unsigned)((n + 255) / 256), 256, 0, st, a, b, c, out, n));
}

cudaError_t quench6k_m5_read(const float* S, int T, const float* fac, const float* w, float eps, void* out, float* out_f,
                             cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    Factors3 f{{fac[0], fac[1], fac[2]}};
    M5_LAUNCH(sq_launch(read_kernel, T, 512, 0, st, S, f, w, eps, (__nv_bfloat16*)out, out_f));
}

cudaError_t quench6k_m5_write(float* S, int T, const float* ret, const float* wr, const float* u1, const float* u2, int ldu,
                              cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    Factors3 r{{ret[0], ret[1], ret[2]}}, w{{wr[0], wr[1], wr[2]}};
    M5_LAUNCH(sq_launch(write_kernel, T, 512, 0, st, S, r, w, u1, u2, ldu));
}

cudaError_t quench6k_m5_rmsnorm(const float* x, int ldx, int rows, int n, const float* w, float eps, void* out, int ldo,
                                float* out_f, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(rmsnorm_kernel, rows, 256, 0, st, x, ldx, n, w, eps, (__nv_bfloat16*)out, ldo, out_f));
}

cudaError_t quench6k_m5_layernorm(const float* x, int ldx, int rows, int n, const float* w, const float* b, float eps, void* out,
                                  int ldo, float* out_f, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(layernorm_kernel, rows, n >= 512 ? 512 : 128, 0, st, x, ldx, n, w, b, eps, (__nv_bfloat16*)out, ldo, out_f));
}

cudaError_t quench6k_m5_act(const float* x, int ldx, int rows, int n, float c, void* out, int ldo, float* out_f, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    dim3 grid((n + 255) / 256, rows);
    M5_LAUNCH(sq_launch(act_kernel, grid, 256, 0, st, x, ldx, n, c, (__nv_bfloat16*)out, ldo, out_f));
}

cudaError_t quench6k_m5_mxfp8_rows(const float* x, int ldx, int rows, int n, float* out, int ldo, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    if (n % 32) return cudaErrorInvalidValue;
    const long groups = (long)rows * (n / 32);
    M5_LAUNCH(sq_launch(mxfp8_rows_kernel, (unsigned)((groups + 7) / 8), 256, 0, st, x, ldx, rows, n, out, ldo));
}

cudaError_t quench6k_m5_fp8_group(const float* x, int ldx, int rows, int n, uint8_t* codes, int ldc, float* scales, int lds,
                                  const int* rowoff, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    if (n % 128) return cudaErrorInvalidValue;
    const long groups = (long)rows * (n / 128);
    M5_LAUNCH(sq_launch(fp8_group_kernel, (unsigned)((groups + 7) / 8), 256, 0, st, x, ldx, rows, n, codes, ldc, scales, lds, rowoff));
}

cudaError_t quench6k_m5_gdp_conv(const float* proj, int ld, int T, const float* w, float* state, float* out, float* rec, long rec_ld,
                                 cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    // Long chunks: token segments in parallel (the same bits).
    if (!rec && T > CV_SEG)
        M5_LAUNCH(sq_launch(gdp_conv_seg_kernel, dim3((GCONV + 255) / 256, (T + CV_SEG - 1) / CV_SEG), 256, 0, st, proj, ld, T, w, state, out));
    M5_LAUNCH(sq_launch(gdp_conv_kernel, (GCONV + 255) / 256, 256, 0, st, proj, ld, T, w, state, out, rec, rec_ld));
}

constexpr int GDP_SPLIT_T = 64;

// The fused-update scan for long chunks (T > GDP_SPLIT_T): gk scratch FP32 [T, GH, GK_ROW].
extern "C" cudaError_t quench6k_m5_gdp_scan_fused(float* conv, const float* proj, int ld, int dcol, int bcol, const float* a_log,
                                                  const float* dt_bias, float* gk, float* state, int T, float* out, int ldo, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(gdp_prep2_kernel, dim3(T, GH), 128, 0, st, conv, proj, ld, dcol, bcol, a_log, dt_bias, gk));
    M5_LAUNCH(sq_launch(gdp_scan_fused_kernel, dim3(GH, GV / GF_R), GF_R * 32, 0, st, (const float*)conv, (const float*)gk, state, T, out, ldo));
}

// QUENCH6K_M5_GDP_SEQ=0: long chunks use gdp_scan_kernel<64> (the same bits; for A/B timing).
static bool gdp_seq_on() {
    static const bool on = [] {
        const char* e = getenv("QUENCH6K_M5_GDP_SEQ");
        return !(e && e[0] == '0');
    }();
    return on;
}

cudaError_t quench6k_m5_gdp_scan(const float* conv, const float* proj, int ld, int dcol, int bcol, const float* a_log,
                                 const float* dt_bias, float* state, int T, float* out, int ldo, float* rec, long rec_ld,
                                 cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    // Few tokens: 16 rows per block (96 blocks); long chunks: 64 (the per-token prologue once per head).
    if (T <= GDP_SPLIT_T)
        M5_LAUNCH(sq_launch(gdp_scan_kernel<16>, dim3(GH, GV / 16), 64, 0, st, conv, proj, ld, dcol, bcol, a_log, dt_bias, state, T, out, ldo, rec, rec_ld));
    if (rec) return cudaErrorInvalidValue;  // records only for verification steps (few rows)
    // Long chunks: the prologue for all tokens in parallel (in place), then the recurrence alone (192 warps).
    if (!gdp_seq_on())
        M5_LAUNCH(sq_launch(gdp_scan_kernel<64>, dim3(GH, 1), 256, 0, st, conv, proj, ld, dcol, bcol, a_log, dt_bias, state, T, out, ldo,
                            (float*)nullptr, 0L));
    SQ_CHECK_LAUNCH(sq_launch(gdp_prep_kernel, dim3(T, GH), 256, 0, st, const_cast<float*>(conv), const_cast<float*>(proj), ld, dcol, bcol, a_log, dt_bias,
                              (float*)nullptr));
    M5_LAUNCH(sq_launch(gdp_scan_seq_kernel<16>, dim3(GH, GV / 8), 32, 0, st, conv, proj, ld, dcol, bcol, state, T, out, ldo, (const float*)nullptr, 0, 1));
}

// The chunked scan's chunks for a step of T tokens whose first row is at an absolute position = off (mod GC_C).
int quench6k_m5_gdp_chunks(int T, int off) {
    const int f = min((GC_C - off % GC_C) % GC_C, T);
    return (f > 0 ? 1 : 0) + (T - f + GC_C - 1) / GC_C;
}

// Workspace floats of the chunked scan for steps of at most T tokens: lg, A^T, gammas, boundary states.
long quench6k_m5_gdp_chunk_floats(int T) {
    const long nch = T / GC_C + 1;
    return (long)T * GH + nch * GH * (GC_L * GC_L + 2 * GC_L + (long)GV * GK);
}

// Long steps (no records): the chunked scan (see gdp_chunk_a_kernel); `ws` of quench6k_m5_gdp_chunk_floats(T).
cudaError_t quench6k_m5_gdp_scan_chunked(float* conv, float* proj, int ld, int dcol, int bcol, const float* a_log, const float* dt_bias,
                                         float* state, int T, float* out, int ldo, int off, float* ws, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    static bool attr = false;
    if (!attr) {
        const cudaError_t err = cudaFuncSetAttribute(gdp_chunk_chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GCH_SMEM);
        if (err != cudaSuccess) return err;
        attr = true;
    }
    const int f = min((GC_C - off % GC_C) % GC_C, T), nch = quench6k_m5_gdp_chunks(T, off);
    float* lg = ws;
    float* abuf = lg + (size_t)T * GH;
    float* gbuf = abuf + (size_t)nch * GH * GC_L * GC_L;
    float* bnd = gbuf + (size_t)nch * GH * 2 * GC_L;
    SQ_CHECK_LAUNCH(sq_launch(gdp_prep_kernel, dim3(T, GH), 256, 0, st, conv, proj, ld, dcol, bcol, a_log, dt_bias, lg));
    SQ_CHECK_LAUNCH(sq_launch(gdp_chunk_a_kernel, dim3(nch, GH), 256, 0, st, (const float*)conv, (const float*)proj, ld, bcol, (const float*)lg, T, f,
                              abuf, gbuf));
    SQ_CHECK_LAUNCH(sq_launch(gdp_chunk_chain_kernel, dim3(GH, GV / GCH_R), GCH_R * 32, GCH_SMEM, st, (const float*)conv, (const float*)proj, ld, bcol,
                              (const float*)abuf, (const float*)gbuf, state, T, f, nch, bnd));
    M5_LAUNCH(sq_launch(gdp_scan_seq_kernel<4>, dim3(GH, GV / 8, nch), 32, 0, st, (const float*)conv, (const float*)proj, ld, dcol, bcol, state, T, out,
                        ldo, (const float*)bnd, f, nch));
}

cudaError_t quench6k_m5_gdp_gated_norm(const float* o, int ldo, const float* z, int ldz, const float* w, float eps, int T,
                                       void* out, float* out_f, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    const long n = (long)T * GH;
    M5_LAUNCH(sq_launch(gdp_gated_norm_kernel, (unsigned)((n + 7) / 8), 256, 0, st, o, ldo, z, ldz, w, eps, T, (__nv_bfloat16*)out, out_f));
}

// QUENCH6K_M5_IS_ROWS=0: one row per block (A/B timing; the same bits).
static bool rows_off() {
    static const bool off = [] {
        const char* e = getenv("QUENCH6K_M5_IS_ROWS");
        return e && e[0] == '0';
    }();
    return off;
}

cudaError_t quench6k_m5_index_scores(const uint8_t* qc, const float* qs, const float* proj, int ld, int wcol, const uint8_t* kc,
                                     const float* ks, int pos0, const int* dpos, int nmax, int T, int topk, float* scores, long lds,
                                     cudaStream_t st) {
    // pos0 (+ *dpos): the first row's position; nmax >= the last row's key count sizes the grid.
    if (T == 0) return cudaSuccess;
    if (nmax <= topk) return cudaSuccess;
    if (T >= IS_R && !rows_off())
        M5_LAUNCH(sq_launch(index_scores_rows_kernel, dim3((nmax + 127) / 128, (T + IS_R - 1) / IS_R), 128, 0, st, qc, qs, proj, ld, wcol, kc, ks,
                            pos0, dpos, T, topk, scores, lds));
    dim3 grid((nmax + 127) / 128, T);
    M5_LAUNCH(sq_launch(index_scores_kernel, grid, 128, 0, st, qc, qs, proj, ld, wcol, kc, ks, pos0, dpos, topk, scores, lds));
}

// Rows up to which the select runs as a cluster per row; QUENCH6K_M5_SEL_CLUSTER=0 keeps one block per row.
constexpr int SC_ROWS = 32;
static bool sel_cluster_off() {
    static const bool off = [] {
        const char* e = getenv("QUENCH6K_M5_SEL_CLUSTER");
        return e && e[0] == '0';
    }();
    return off;
}

cudaError_t quench6k_m5_select(const float* scores, long lds, int pos0, const int* dpos, int T, int k, int* sel, int* count,
                              cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    // Few rows (decode, verify): a cluster per row; many rows (prefill) fill the GPU with a block per row.
    if (T <= SC_ROWS && !sel_cluster_off()) {
        cudaLaunchAttribute attr[2];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = sq_pdl_allowed();
        attr[1].id = cudaLaunchAttributeClusterDimension;
        attr[1].val.clusterDim.x = SC_CL;
        attr[1].val.clusterDim.y = 1;
        attr[1].val.clusterDim.z = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(T * SC_CL);
        cfg.blockDim = dim3(SC_T);
        cfg.stream = st;
        cfg.attrs = attr;
        cfg.numAttrs = 2;
        M5_LAUNCH(cudaLaunchKernelEx(&cfg, select_cluster_kernel, scores, lds, pos0, dpos, k, sel, count));
    }
    M5_LAUNCH(sq_launch(select_kernel, T, 1024, 0, st, scores, lds, pos0, dpos, k, sel, count));
}

// b16: BF16 KV rows without scales (the MTP layer's cache), else E4M3 rows with scales.
cudaError_t quench6k_m5_attention(const float* proj, int ld, int qcol, const uint8_t* kv, const float* kvs, const int* sel,
                                  const int* count, int k, int T, float* out, int ldo, float* part, int part_rows, int b16, cudaStream_t st) {
    // b16 bit 0: the BF16 cache (MTP layer); bit 1: tensor cores (FP8 cache, long steps).
    return (b16 & 1) ? attention_launch<true>(proj, ld, qcol, kv, kvs, sel, count, k, T, out, ldo, part, part_rows, false, st)
                     : attention_launch<false>(proj, ld, qcol, kv, kvs, sel, count, k, T, out, ldo, part, part_rows, (b16 & 2) != 0, st);
}

cudaError_t quench6k_m5_write_read(float* S, int T, const float* ret, const float* wr, const float* u1, const float* u2, int ldu,
                                   int reads, const float* fa, const float* wa, float* outa, const float* fb, const float* wb, float* outb,
                                   float eps, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    Factors3 r{{ret[0], ret[1], ret[2]}}, w{{wr[0], wr[1], wr[2]}}, a{{fa[0], fa[1], fa[2]}}, b{{fb[0], fb[1], fb[2]}};
    M5_LAUNCH(sq_launch(write_read_kernel, T, WR_T, 0, st, S, r, w, u1, u2, ldu, reads, a, wa, outa, b, wb, outb, eps));
}

cudaError_t quench6k_m5_combine_norm(const float* y, int ldy, const int* pair_of, const float* wts, int T, const float* w, float eps,
                                     float* out_f, int ldo, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(combine_norm_kernel, T, CB_T, 0, st, y, ldy, pair_of, wts, w, eps, out_f, ldo));
}

cudaError_t quench6k_m5_router_logits_tc(const float* u, int ldu, const void* gate, const float* bias, int T, float* sk, cudaStream_t st);

// The router logits of long steps on the tensor cores unless QUENCH6K_M5_ROUTER_TC=0 or QUENCH6K_M5_MMA=0.
static bool router_tc_on() {
    static const bool on = [] {
        const char* r = getenv("QUENCH6K_M5_ROUTER_TC");
        const char* m = getenv("QUENCH6K_M5_MMA");
        return !(r && r[0] == '0') && !(m && m[0] == '0');
    }();
    return on;
}

cudaError_t quench6k_m5_router(const float* u, int ldu, const void* gate, const float* bias, float rscale, int T, int* ids,
                               float* wts, float* sk, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    // Long steps (more than 64 tokens): the logits on the tensor cores (exact three-term split of u, FP32 sums).
    if (T > 64 && router_tc_on() && ldu % 4 == 0 && (uintptr_t)u % 16 == 0)
        SQ_CHECK_LAUNCH(quench6k_m5_router_logits_tc(u, ldu, gate, bias, T, sk, st));
    else if (T >= RT_T && ldu % 4 == 0 && (uintptr_t)u % 16 == 0)
        SQ_CHECK_LAUNCH(sq_launch(router_logits_tiled_kernel, dim3(NE / RT_E, (T + RT_T - 1) / RT_T), RT_E * 32, 0, st, u, ldu,
                                  (const __nv_bfloat16*)gate, bias, T, sk));
    else if (const cudaError_t e = sq_launch(router_logits_kernel, dim3(NE / 8, T), 256, 0, st, u, ldu, (const __nv_bfloat16*)gate, bias, sk); e != cudaSuccess) return e;
    M5_LAUNCH(sq_launch(router_topk_kernel, T, 32, 0, st, sk, rscale, ids, wts));
}

cudaError_t quench6k_m5_moe_plan(const int* ids, int T, int* plan, int* pair_tok, int* pair_of, cudaStream_t st);

// The router's top-k from its sk [T, 2, NE] (s, s + bias; e.g. from the narrow GEMV's router part) and, with plan,
// the MoE plan: the kernels quench6k_m5_router / quench6k_m5_router_plan run after their logits.
cudaError_t quench6k_m5_router_select(float* sk, float rscale, int T, int* ids, float* wts, int* plan, int* pair_tok, int* pair_of, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (plan && T <= RP_T) M5_LAUNCH(sq_launch(router_plan_small_kernel, 1, NE, 0, st, sk, rscale, T, ids, wts, plan, pair_tok, pair_of));
    SQ_CHECK_LAUNCH(sq_launch(router_topk_kernel, T, 32, 0, st, sk, rscale, ids, wts));
    if (!plan) return cudaSuccess;
    return quench6k_m5_moe_plan(ids, T, plan, pair_tok, pair_of, st);
}

cudaError_t quench6k_m5_router_plan(const float* u, int ldu, const void* gate, const float* bias, float rscale, int T, int* ids, float* wts,
                                    float* sk, int* plan, int* pair_tok, int* pair_of, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (T > RP_T) {
        if (const cudaError_t e = quench6k_m5_router(u, ldu, gate, bias, rscale, T, ids, wts, sk, st); e != cudaSuccess) return e;
        return quench6k_m5_moe_plan(ids, T, plan, pair_tok, pair_of, st);
    }
    if (const cudaError_t e = sq_launch(router_logits_kernel, dim3(NE / 8, T), 256, 0, st, u, ldu, (const __nv_bfloat16*)gate, bias, sk);
        e != cudaSuccess)
        return e;
    M5_LAUNCH(sq_launch(router_plan_small_kernel, 1, NE, 0, st, sk, rscale, T, ids, wts, plan, pair_tok, pair_of));
}

cudaError_t quench6k_m5_moe_plan(const int* ids, int T, int* plan, int* pair_tok, int* pair_of, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    const int n = T * KE, chunks = (n + PLAN_CH - 1) / PLAN_CH;
    SQ_CHECK_LAUNCH(sq_launch(moe_plan_count_kernel, chunks, PLAN_CH, 0, st, ids, n, plan, pair_of));
    SQ_CHECK_LAUNCH(sq_launch(moe_plan_scan_kernel, 1, NE, 0, st, chunks, plan));
    M5_LAUNCH(sq_launch(moe_plan_place_kernel, (n + 255) / 256, 256, 0, st, ids, n, (const int*)plan, pair_tok, pair_of));
}

int quench6k_m5_plan_len(int T) { return PLAN_HEAD + (T * KE + PLAN_CH - 1) / PLAN_CH * NE; }

cudaError_t quench6k_m5_expert_gemm(int mode, const float* x, int ldx, const int* pair_tok, const int* offsets, int pairs,
                                    const uint8_t* wc, const uint8_t* ws, int N, int K, float clamp_c, float* y, int ldy,
                                    cudaStream_t st) {
    if (pairs == 0) return cudaSuccess;
    if (N % 128 == 0 && K % 32 == 0 && ldx % 4 == 0 && ldy % 4 == 0 && (uintptr_t)x % 16 == 0 && (uintptr_t)y % 16 == 0) {
        // The same bits for every tile shape and k step. Grid y: the
        // most pair tiles `pairs` pairs can make (every active expert has a partial tile at most).
        const unsigned tiles = pairs / XG_P + min(pairs, NE);
        // 256-row tiles (8 pairs per thread) when N allows: ~9% faster than 128 rows.
        if (N % 256 == 0) {
            if (mode == 0)
                M5_LAUNCH(sq_launch(expert_tiled_kernel<0, 16, 8>, dim3(N / 256, tiles), 128, 0, st, x, ldx, pair_tok, offsets, wc, ws, N, K, clamp_c, y, ldy));
            M5_LAUNCH(sq_launch(expert_tiled_kernel<1, 16, 8>, dim3(N / 256, tiles), 128, 0, st, x, ldx, pair_tok, offsets, wc, ws, N, K, clamp_c, y, ldy));
        }
        if (mode == 0)
            M5_LAUNCH(sq_launch(expert_tiled_kernel<0, 16, 4>, dim3(N / 128, tiles), 128, 0, st, x, ldx, pair_tok, offsets, wc, ws, N, K, clamp_c, y, ldy));
        M5_LAUNCH(sq_launch(expert_tiled_kernel<1, 32, 4>, dim3(N / 128, tiles), 128, 0, st, x, ldx, pair_tok, offsets, wc, ws, N, K, clamp_c, y, ldy));
    }
    return cudaErrorInvalidValue;
}

cudaError_t quench6k_m5_expert_gemv(int mode, const float* x, int ldx, const int* pair_tok, const int* plan, int pairs,
                                    const uint8_t* wc, const uint8_t* ws, int N, int K, float clamp_c, float* y, int ldy,
                                    cudaStream_t st) {
    if (pairs == 0) return cudaSuccess;
    if (N % EG_DEFAULT_ROWS || K % (32 * EG_U) || ldx % 4 || (uintptr_t)x % 16) return cudaErrorInvalidValue;
    // Single-token fc2 has only KE * LAT / 64 = 120 blocks. A warp per block doubles the grid
    // and stages one input at a time, keeping the per-output FP32 chain intact.
    if (mode == 1 && pairs == KE && N == LAT && K == EH)
        return expert_gemv_launch<1, false, 32, 3, 1>(x, ldx, pair_tok, plan, pairs, wc, ws, N, K, clamp_c, y, ldy, st);
    // mode 2: fc1 with MXFP8 of its input and output rows (K a multiple of 32, EG_ROWS of whole warps).
    if (mode == 2) return expert_gemv_launch<0, true>(x, ldx, pair_tok, plan, pairs, wc, ws, N, K, clamp_c, y, ldy, st);
    return mode == 0 ? expert_gemv_launch<0>(x, ldx, pair_tok, plan, pairs, wc, ws, N, K, clamp_c, y, ldy, st)
                     : expert_gemv_launch<1>(x, ldx, pair_tok, plan, pairs, wc, ws, N, K, clamp_c, y, ldy, st);
}

cudaError_t quench6k_m5_moe_combine(const float* y, int ldy, const int* pair_of, const float* wts, int T, float* acc, int lda,
                                    cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(moe_combine_kernel, T, 256, 0, st, y, ldy, pair_of, wts, acc, lda));
}

cudaError_t quench6k_m5_split(const float* x, int ldx, int rows, int n, void* hi, void* lo, int ldo, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    dim3 grid((n + 255) / 256, rows);
    M5_LAUNCH(sq_launch(split_kernel, grid, 256, 0, st, x, ldx, rows, n, (__nv_bfloat16*)hi, (__nv_bfloat16*)lo, ldo));
}

cudaError_t quench6k_m5_skinny_act(const float* x, int ldx, const void* w, int N, int K, float* y, int ldy, int M, int split, float act_c,
                                   cudaStream_t st) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (M > 16 || K % SK_KS != 0 || ldx % 4 != 0 || (uintptr_t)x % 16 != 0 || (uintptr_t)w % 16 != 0) return cudaErrorInvalidValue;
    return split ? skinny_pick<true, SKW_BF16>(x, ldx, w, nullptr, N, K, y, ldy, M, act_c, st)
                 : skinny_pick<false, SKW_BF16>(x, ldx, w, nullptr, N, K, y, ldy, M, act_c, st);
}

cudaError_t quench6k_m5_skinny(const float* x, int ldx, const void* w, int N, int K, float* y, int ldy, int M, int split, cudaStream_t st) {
    return quench6k_m5_skinny_act(x, ldx, w, N, K, y, ldy, M, split, 0.0f, st);
}

// W: MXFP8 codes [N, K] and E8M0 exponents [N, K / 32].
cudaError_t quench6k_m5_skinny8_act(const float* x, int ldx, const uint8_t* w, const uint8_t* we, int N, int K, float* y, int ldy,
                                    int M, int split, float act_c, cudaStream_t st) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (M > 16 || K % SK_KS8 != 0 || N % 8 != 0 || ldx % 4 != 0 || (uintptr_t)x % 16 != 0 || (uintptr_t)w % 16 != 0 ||
        (uintptr_t)we % 4 != 0)
        return cudaErrorInvalidValue;
    return split ? skinny_pick<true, SKW_MX8>(x, ldx, w, we, N, K, y, ldy, M, act_c, st)
                 : skinny_pick<false, SKW_MX8>(x, ldx, w, we, N, K, y, ldy, M, act_c, st);
}

cudaError_t quench6k_m5_skinny8(const float* x, int ldx, const uint8_t* w, const uint8_t* we, int N, int K, float* y, int ldy, int M,
                                int split, cudaStream_t st) {
    return quench6k_m5_skinny8_act(x, ldx, w, we, N, K, y, ldy, M, split, 0.0f, st);
}

// B12 records of W BF16 [rows, K] (K a multiple of 256) into rec; exceptions counted in *count (not reset),
// their values in side[index] for index < cap.
cudaError_t quench6k_m5_b12_encode(const uint16_t* w, int rows, int K, uint8_t* rec, uint16_t* side, int cap, int* count, cudaStream_t st) {
    if (K % B12_BLOCK != 0 || (uintptr_t)rec % 16 != 0) return cudaErrorInvalidValue;
    const long recs = (long)rows * (K / B12_BLOCK);
    if (recs == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(b12_encode_kernel, dim3((unsigned)((recs + 7) / 8)), 256, 0, st, w, rows, K, rec, side, cap, count));
}

// Adds to *bad the number of values the B12 records decode differently from W.
cudaError_t quench6k_m5_b12_check(const uint8_t* rec, const uint16_t* side, int cap, const uint16_t* w, int rows, int K, int* bad, cudaStream_t st) {
    if (K % B12_BLOCK != 0) return cudaErrorInvalidValue;
    const long n = (long)rows * (K / 16);
    if (n == 0) return cudaSuccess;
    M5_LAUNCH(sq_launch(b12_check_kernel, dim3((unsigned)((n + 255) / 256)), 256, 0, st, rec, side, cap, w, rows, K, bad));
}

// The narrow GEMV (nv_kernel) of `count` parts that share X [M, K]: rows of M in groups of NV_MT.
struct NvPartC {
    const void* w;
    const void* we;
    const float* bias;
    float* y;
    int n, ldy, fmt, epi, raw;
    float c;
};

// Slices of K per row block: the fewest (1, 2, 4, 8, at most the chunks) for 1536 warps (a function of the shape).
static int nv_ks(int n, int K) {
    const int rb = (n + NV_ROWS - 1) / NV_ROWS, chunks = K / 256;
    int ks = 1;
    while (ks < NV_WARPS && rb * ks < 1536 && 2 * ks <= chunks) ks *= 2;
    return ks;
}

int quench6k_m5_nv_ks(int n, int K) { return nv_ks(n, K); }

cudaError_t quench6k_m5_nv(const float* x, int ldx, int K, int M, int split, const NvPartC* parts, int count, cudaStream_t st) {
    if (count < 1 || count > NV_PARTS || K % 256 != 0 || ldx % 4 != 0 || (uintptr_t)x % 16 != 0) return cudaErrorInvalidValue;
    NvArgs a{};
    a.count = count;
    unsigned blocks = 0;
    int fm = 0;
    for (int i = 0; i < count; ++i) {
        const NvPartC& q = parts[i];
        if (q.n <= 0 || q.fmt < 0 || q.fmt > 2 || (q.fmt != NV_BF16 && !q.we && q.fmt == NV_MX8)) return cudaErrorInvalidValue;
        if (q.epi == NV_ROUTER && (q.n != NE || q.ldy < 2 * NE)) return cudaErrorInvalidValue;
        NvPart& p = a.p[i];
        p.w = (const uint8_t*)q.w, p.we = (const uint8_t*)q.we, p.bias = q.bias, p.y = q.y;
        p.n = q.n, p.ldy = q.ldy, p.fmt = q.fmt, p.epi = q.epi, p.raw = q.raw, p.c = q.c;
        p.ks = nv_ks(q.n, K);
        fm |= 1 << q.fmt;
        p.blocks = ((q.n + NV_ROWS - 1) / NV_ROWS + NV_WARPS / p.ks - 1) / (NV_WARPS / p.ks);
        blocks += p.blocks;
    }
    for (int m0 = 0; m0 < M; m0 += NV_MT) {
        const int m = min(NV_MT, M - m0);
        const float* xg = x + (size_t)m0 * ldx;
        cudaError_t e;
#define NV_GO(MT) e = split ? nv_go<MT, true>(a, fm, blocks, xg, ldx, K, m, st) : nv_go<MT, false>(a, fm, blocks, xg, ldx, K, m, st)
        if (m == 1) NV_GO(1); else if (m == 2) NV_GO(2); else if (m <= 4) NV_GO(4); else NV_GO(8);
#undef NV_GO
        if (e != cudaSuccess) return e;
        for (int i = 0; i < count; ++i) a.p[i].y += (size_t)NV_MT * a.p[i].ldy;
    }
    return cudaSuccess;
}

// B12 records [rows, K / 256] -> BF16 [rows, ldo].
cudaError_t quench6k_m5_b12_decode(const uint8_t* rec, const uint16_t* side, int rows, int K, uint16_t* out, int ldo, cudaStream_t st) {
    if (K % B12_BLOCK != 0 || ldo % 8 != 0 || (uintptr_t)out % 16 != 0) return cudaErrorInvalidValue;
    const long nrec = (long)rows * (K / B12_BLOCK);
    if (nrec == 0) return cudaSuccess;
    const unsigned blocks = (unsigned)((nrec + 7) / 8 < 188L * 8 ? (nrec + 7) / 8 : 188L * 8);
    M5_LAUNCH(sq_launch(b12_decode_kernel, dim3(blocks), 256, 0, st, rec, side, nrec, K, out, ldo));
}

// W: B12 records [N, K / 256] (b12.cuh), `side`: the exception records' BF16 values (may be null without any).
cudaError_t quench6k_m5_skinny12(const float* x, int ldx, const uint8_t* w, const uint16_t* side, int N, int K, float* y, int ldy, int M,
                                 int split, cudaStream_t st) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (M > 16 || K % B12_BLOCK != 0 || ldx % 4 != 0 || (uintptr_t)x % 16 != 0 || (uintptr_t)w % 16 != 0) return cudaErrorInvalidValue;
    const uint8_t* sd = reinterpret_cast<const uint8_t*>(side);
    return split ? skinny_pick<true, SKW_B12>(x, ldx, w, sd, N, K, y, ldy, M, 0.0f, st)
                 : skinny_pick<false, SKW_B12>(x, ldx, w, sd, N, K, y, ldy, M, 0.0f, st);
}

cudaError_t quench6k_m5_mxfp4_decode(const uint8_t* wc, const uint8_t* ws, int N, int K, float* out, cudaStream_t st) {
    const long n = (long)N * K;
    M5_LAUNCH(sq_launch(mxfp4_decode_kernel, (unsigned)((n + 255) / 256), 256, 0, st, wc, ws, N, K, out));
}

}  // extern "C"
