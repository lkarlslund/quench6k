// Muse Glimmer 1.5 text model kernels (crates/cuda/src/muse.rs has the launchers and CPU references).
//
// Formats: NVFP4 weights as stored (E2M1 codes [N, K/2], the even element in the low nibble; E4M3 block scales
// [N, K/16]; one FP32 global scale ws2 applied in the epilogue). Residual lanes are FP32.
//
// Linear layers, one function for every number of rows: each output element is one FP32 accumulator over the
// MMAs of its K steps in ascending order (k16 steps for W4A16, k64 steps for W4A4), whatever the tile shape a
// launch picks. A row's bits therefore do not depend on how many rows a launch has, nor on the chunking.
// - W4A16: BF16 activations x (e2m1 x e4m3, exact in BF16) on BF16 MMAs, times ws2.
// - W4A4: NVFP4 activations (quantize_kernel) x NVFP4 weights on the block-scaled FP4 MMA, times alpha[row] x ws2.
//
// Attention: 32 query heads over 2 KV heads of 128, a BF16 cache of slot-major rows [K head 0, K head 1, V head
// 0, V head 1]; a ring of `ring` slots (key j in slot j % ring) or a linear cache (ring 0); a window of `window`
// keys up to the query (0: all earlier keys). Per row (token, KV head; its 16 query heads as one m16 MMA tile):
// keys in tiles of 64 absolute positions, online softmax within absolute groups of 1024 positions, groups folded
// in order. The same per-row arithmetic for any number of rows in a launch: prefill shares key tiles between a
// CTA's rows (attention_kernel), decode splits a row's groups over CTAs and folds them (attn_decode_kernel +
// attn_combine_kernel).
//
// Fused kernels keep the bits of the separate ones: the residual add + next RMS norm (+ quantizer), the gate/up
// GEMM with SwiGLU (+ static quantizer) in its epilogue, GEMVs (up to 16 rows) on the tile GEMMs' MMA chains, and
// for big steps a BF16 GEMM on weights decoded to BF16 (exact) with the W4A16 chain.

#include <cuda_fp8.h>

#include <algorithm>

#include "fp4.cuh"
#include "mma.cuh"

namespace {

using bf16 = __nv_bfloat16;

constexpr int D = 6656;
constexpr int QH = 32, KVH = 2, HD = 128, QPK = QH / KVH;
constexpr int QW = QH * HD;            // 4096
constexpr int KCOL = QW, VCOL = KCOL + KVH * HD, GCOL = VCOL + KVH * HD, QKVG = GCOL + QW;  // 8704
constexpr int KV_ROW = 2 * KVH * HD;  // BF16 values per cache slot
constexpr int ROPE_HALF = HD / 2;

SQ_DEVICE float e4m3f(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = (__nv_fp8_storage_t)c;
    return float(v);
}

// ---- embedding ------------------------------------------------------------------------------------------------

// Grid rows, 512 threads. out[r] = e / sqrt(mean(e^2) + eps), e = e2m1 x e4m3 x ws2 of token row tokens[r]
// (FP32, no gain). Rows with tokens[r] < 0 are left as they are (rows filled by the caller, e.g. images).
__global__ void __launch_bounds__(512) embed_kernel(const int* __restrict__ tokens, const uint8_t* __restrict__ codes,
                                                    const uint8_t* __restrict__ scales, float ws2, float eps, float* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float e[D];
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const int tok = tokens[r];
    if (tok < 0) return;
    const uint8_t* c = codes + (size_t)tok * (D / 2);
    const uint8_t* s = scales + (size_t)tok * (D / 16);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const uint8_t b = c[i >> 1];
        const float v = __fmul_rn(__fmul_rn(e2m1_value(i & 1 ? b >> 4 : b & 15), e4m3f(s[i >> 4])), ws2);
        e[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = block_sum(ss, scratch);
    const float rr = __frcp_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.0f / D), eps)));
    float* o = out + (size_t)r * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = __fmul_rn(e[i], rr);
}

// ---- norms ----------------------------------------------------------------------------------------------------

// Grid rows, 512 threads: y = (x / sqrt(mean(x^2) + eps)) * gain -> BF16 out and / or FP32 out_f (0: none).
__global__ void __launch_bounds__(512) rmsnorm_kernel(const float* __restrict__ x, int ldx, int n, const float* __restrict__ gain, float eps,
                                                      bf16* out, int ldo, float* out_f, int ldf) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float scratch[32];
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = block_sum(ss, scratch);
    const float rr = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float y = __fmul_rn(__fmul_rn(xr[i], rr), gain[i]);
        if (out) out[(size_t)blockIdx.x * ldo + i] = f2bf(y);
        if (out_f) out_f[(size_t)blockIdx.x * ldf + i] = y;
    }
}

// Grid rows, 512 threads: h += (y / sqrt(mean(y^2) + eps)) * gain (the sandwich norms' residual add).
__global__ void __launch_bounds__(512) norm_add_kernel(float* __restrict__ h, const float* __restrict__ y, int ldy, int n,
                                                       const float* __restrict__ gain, float eps) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float scratch[32];
    const float* yr = y + (size_t)blockIdx.x * ldy;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = yr[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = block_sum(ss, scratch);
    const float rr = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    float* hr = h + (size_t)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = __fadd_rn(hr[i], __fmul_rn(__fmul_rn(yr[i], rr), gain[i]));
}

// ---- W4A16 GEMM -----------------------------------------------------------------------------------------------

// Y [M, N] (FP32, ldy) = (A [M, K] BF16 (lda) . W^T) * ws2. Tile BM x BN, k-tiles of 64; the weight tile is
// staged raw (codes and scales) by cp.async, then decoded to BF16 in shared memory once per CTA.
constexpr int W16_BK = 64;
constexpr int W16_ALD = W16_BK + 8;  // BF16 per smem row (144 bytes: ldmatrix rows on distinct banks)

template <int BM, int BN, int STAGES>
struct W16Smem {
    struct Stage {
        __align__(16) bf16 a[BM * W16_ALD];
        __align__(16) uint8_t w[BN * W16_BK / 2];
        __align__(16) uint8_t s[BN * W16_BK / 16];
    } st[STAGES];
    __align__(16) bf16 wb[BN * W16_ALD];
};

SQ_DEVICE void cp_async4(void* smem, const void* gmem, bool valid) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int size = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}
SQ_DEVICE void cp_async8(void* smem, const void* gmem, bool valid) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int size = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

template <int BM, int BN, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(WM* WN * 32) w4a16_kernel(const bf16* __restrict__ A, int lda, const uint8_t* __restrict__ W,
                                                          const uint8_t* __restrict__ Ws, float ws2, float* __restrict__ Y, int ldy, int M,
                                                          int N, int K) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 8;
    static_assert(MI >= 1 && NI >= 2 && NI % 2 == 0, "warp tile");
    using Sm = W16Smem<BM, BN, STAGES>;
    extern __shared__ __align__(16) uint8_t w16_smem[];
    Sm& sm = *reinterpret_cast<Sm*>(w16_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int kt_n = K / W16_BK, KB = K / 2, KS = K / 16;

    auto load = [&](int s, int kt) {
        auto& g = sm.st[s];
        for (int i = tid; i < BM * 8; i += THREADS) {  // A: BM rows x 8 chunks of 16 bytes
            const int r = i >> 3, c = i & 7;
            const bool ok = m0 + r < M;
            cp_async16(&g.a[r * W16_ALD + c * 8], A + (size_t)(ok ? m0 + r : 0) * lda + kt * W16_BK + c * 8, ok);
        }
        for (int i = tid; i < BN * 2; i += THREADS) {  // W codes: BN rows x 2 chunks
            const int r = i >> 1, c = i & 1;
            const bool ok = n0 + r < N;
            cp_async16(&g.w[r * 32 + c * 16], W + (size_t)(ok ? n0 + r : 0) * KB + kt * 32 + c * 16, ok);
        }
        for (int r = tid; r < BN; r += THREADS) {
            const bool ok = n0 + r < N;
            cp_async4(&g.s[r * 4], Ws + (size_t)(ok ? n0 + r : 0) * KS + kt * 4, ok);
        }
    };

    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < kt_n) load(s, s);
        cp_async_commit();
    }
    for (int kt = 0; kt < kt_n; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        // Decode the weight tile: thread item = 8 values (4 code bytes) of one row.
        {
            const auto& g = sm.st[kt % STAGES];
            for (int i = tid; i < BN * 8; i += THREADS) {
                const int r = i >> 3, q = i & 7;
                const float sc = e4m3f(g.s[r * 4 + (q >> 1)]);
                const uint32_t b4 = *reinterpret_cast<const uint32_t*>(&g.w[r * 32 + q * 4]);
                __align__(16) bf16 o[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = f2bf(__fmul_rn(e2m1_value((b4 >> (4 * j)) & 15), sc));
                *reinterpret_cast<uint4*>(&sm.wb[r * W16_ALD + q * 8]) = *reinterpret_cast<const uint4*>(o);
            }
        }
        const int next = kt + STAGES - 1;
        if (next < kt_n) load(next % STAGES, next);
        cp_async_commit();
        __syncthreads();
        const auto& g = sm.st[kt % STAGES];
#pragma unroll
        for (int ks = 0; ks < W16_BK / 16; ++ks) {
            uint32_t a[MI][4], b[NI][2];
#pragma unroll
            for (int i = 0; i < MI; ++i) ldmatrix_x4(a[i], &g.a[(wm * TM + i * 16 + (lane & 15)) * W16_ALD + ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < NI; j += 2) {
                uint32_t r4[4];
                ldmatrix_x4(r4, &sm.wb[(wn * TN + j * 8 + (lane & 7) + ((lane >> 4) << 3)) * W16_ALD + ks * 16 + ((lane >> 3) & 1) * 8]);
                b[j][0] = r4[0], b[j][1] = r4[1], b[j + 1][0] = r4[2], b[j + 1][1] = r4[3];
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NI; ++j) mma_bf16(acc[i][j], a[i], b[j]);
        }
        __syncthreads();  // the next iteration rewrites wb
    }
    cp_async_wait<0>();
    const int g8 = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + wm * TM + i * 16 + g8 + h * 8;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                const int n = n0 + wn * TN + j * 8 + 2 * t4;
                if (n < N) {
                    float2 v = make_float2(__fmul_rn(acc[i][j][2 * h], ws2), __fmul_rn(acc[i][j][2 * h + 1], ws2));
                    *reinterpret_cast<float2*>(Y + (size_t)r * ldy + n) = v;
                }
            }
        }
}

// ---- shared element rules ------------------------------------------------------------------------------------

// One 16-value block's E4M3 scale from its amax (g: the row's global factor).
SQ_DEVICE uint8_t quant_scale(float amax, float g) { return __nv_fp8_e4m3(fminf(__fmul_rn(g, __fmul_rn(amax, 1.0f / 6.0f)), 448.0f)).__x; }
// The factor that maps a value of the block to its E2M1 grid point (0 for a zero scale: every code 0).
SQ_DEVICE float quant_inv(uint8_t sc, float al) {
    const float sb = e4m3f(sc);
    return sb > 0.0f ? __frcp_rn(__fmul_rn(sb, al)) : 0.0f;
}
SQ_DEVICE uint32_t quant_code(float v, float inv) { return inv > 0.0f ? e2m1_code(fminf(fmaxf(__fmul_rn(v, inv), -6.0f), 6.0f)) : 0u; }
// SwiGLU of one gate and up value.
SQ_DEVICE float swiglu1(float g, float u) { return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u); }

// ---- fused norms ----------------------------------------------------------------------------------------------

// Grid rows, 512 threads, the row staged in shared memory. ADD: first h += (y / sqrt(mean(y^2) + post_eps)) *
// post_gain (norm_add_kernel); then the RMS norm of h with gain (rmsnorm_kernel's sums in its order) to BF16 out
// (QUANT false) or quantized like quantize_kernel (QUANT: s_in > 0 static, 0 dynamic) to codes, scales, alpha.
// The bits of the separate kernels.
constexpr int NF_THREADS = 512;
template <bool ADD, bool QUANT>
__global__ void __launch_bounds__(NF_THREADS) norm_fused_kernel(float* __restrict__ h, const float* __restrict__ y, int ldy, const float* __restrict__ post_gain,
                                                               float post_eps, const float* __restrict__ gain, float eps, int n, bf16* __restrict__ out,
                                                               int ldo, float s_in, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                               float* __restrict__ alpha) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float scratch[32];
    extern __shared__ __align__(16) float nf_row[];  // [n]: h, then the normed values (QUANT)
    const int r = blockIdx.x;
    float* hr = h + (size_t)r * n;
    if constexpr (ADD) {
        const float* yr = y + (size_t)r * ldy;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += NF_THREADS) {
            const float v = __ldcg(yr + i);
            ss = __fmaf_rn(v, v, ss);
        }
        ss = block_sum(ss, scratch);
        const float rr = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), post_eps)));
        for (int i = threadIdx.x; i < n; i += NF_THREADS) {
            const float v = __fadd_rn(__ldcg(hr + i), __fmul_rn(__fmul_rn(__ldcg(yr + i), rr), post_gain[i]));
            hr[i] = v;
            nf_row[i] = v;
        }
    } else {
        for (int i = threadIdx.x; i < n; i += NF_THREADS) nf_row[i] = __ldcg(hr + i);
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += NF_THREADS) {
        const float v = nf_row[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = block_sum(ss, scratch);
    const float rr = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    if constexpr (!QUANT) {
        for (int i = threadIdx.x; i < n; i += NF_THREADS) out[(size_t)r * ldo + i] = f2bf(__fmul_rn(__fmul_rn(nf_row[i], rr), gain[i]));
        return;
    } else {
        float am = 0.0f;
        for (int i = threadIdx.x; i < n; i += NF_THREADS) {
            const float v = __fmul_rn(__fmul_rn(nf_row[i], rr), gain[i]);
            nf_row[i] = v;  // each thread rewrites only its own elements
            am = fmaxf(am, fabsf(v));
        }
        float g, al;
        if (s_in > 0.0f) {
            __syncthreads();
            g = __frcp_rn(s_in);
            al = s_in;
        } else {
            am = block_max(am, scratch);  // synchronizes: every normed value is in shared memory
            g = am > 0.0f ? fminf(__fdiv_rn(2688.0f, am), 3.402823466e38f) : 3.402823466e38f;
            al = __fdiv_rn(am, 2688.0f);
        }
        if (threadIdx.x == 0) alpha[r] = al;
        for (int b = threadIdx.x; b < n / 16; b += NF_THREADS) {
            float v[16];
            float bm = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = nf_row[16 * b + i];
                bm = fmaxf(bm, fabsf(v[i]));
            }
            const uint8_t sc = quant_scale(bm, g);
            const float inv = quant_inv(sc, al);
            uint2 packed = make_uint2(0, 0);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t c = quant_code(v[i], inv);
                if (i < 8)
                    packed.x |= c << (4 * i);
                else
                    packed.y |= c << (4 * (i - 8));
            }
            scales[(size_t)r * (n / 16) + b] = sc;
            *reinterpret_cast<uint2*>(codes + (size_t)r * (n / 2) + 8 * b) = packed;
        }
    }
}

// ---- BF16 GEMM (big steps of the W4A16 projections) -----------------------------------------------------------

// The NVFP4 weights decoded to BF16 [N, K] (exact: e2m1 x e4m3 fits BF16), the values w4a16_kernel decodes.
// glu: rows in the GLU order of w4a4_kernel (groups of 16: 8 gate rows, then the same 8 up rows; n = 2 ff).
__global__ void nvfp4_to_bf16_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, size_t blocks, int kb, int ff, bf16* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < blocks; b += (size_t)gridDim.x * blockDim.x) {
        size_t src = b;
        if (ff) {
            const int n = (int)(b / kb), q = (int)(b % kb);
            src = (size_t)((n & 8 ? ff : 0) + (n >> 4) * 8 + (n & 7)) * kb + q;
        }
        const float sc = e4m3f(Ws[src]);
        const uint2 c = *reinterpret_cast<const uint2*>(W + 8 * src);
        __align__(16) bf16 o[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j] = f2bf(__fmul_rn(e2m1_value((c.x >> (4 * j)) & 15), sc));
            o[8 + j] = f2bf(__fmul_rn(e2m1_value((c.y >> (4 * j)) & 15), sc));
        }
        uint4* d = reinterpret_cast<uint4*>(out + 16 * b);
        d[0] = reinterpret_cast<const uint4*>(o)[0];
        d[1] = reinterpret_cast<const uint4*>(o)[1];
    }
}

// Y [M, N] (FP32, ldy) = (A [M, K] BF16 (lda) . Wb [N, K]^T) * ws2: per output the MMA chain of w4a16_kernel (k16
// steps in order into one FP32 accumulator), so the same bits. k-tiles of 32 (64 bytes per row), 16-byte chunk c
// of row r at c ^ ((r >> 1) & 3).
constexpr int GB_BK = 32;
SQ_DEVICE int swzb(int r, int c) { return r * GB_BK + ((c ^ ((r >> 1) & 3)) << 3); }

// GLU (Wb in the GLU row order, N = 2 ff): out = BF16 SwiGLU [M, ff] (the bits of swiglu_kernel's BF16 output) at Y
// reinterpreted as BF16 with row stride ldy.
template <int BM, int BN, int WM, int WN, int STAGES, int MINB, bool GLU = false>
__global__ void __launch_bounds__(WM* WN * 32, MINB) bf16_gemm_kernel(const bf16* __restrict__ A, int lda, const bf16* __restrict__ Wb, float ws2,
                                                                     float* __restrict__ Y, int ldy, int M, int N, int K) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 8;
    static_assert(MI >= 1 && NI >= 2 && NI % 2 == 0, "warp tile");
    extern __shared__ __align__(16) uint8_t gb_smem[];
    bf16* sa = reinterpret_cast<bf16*>(gb_smem);         // [STAGES][BM * 32]
    bf16* sb = sa + STAGES * BM * GB_BK;                   // [STAGES][BN * 32]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int kt_n = K / GB_BK;
    auto load = [&](int s, int kt) {
        bf16* a = sa + s * BM * GB_BK;
        bf16* b = sb + s * BN * GB_BK;
#pragma unroll
        for (int i = tid; i < BM * 4; i += THREADS) {
            const int r = i >> 2, c = i & 3;
            const bool ok = m0 + r < M;
            cp_async16(&a[swzb(r, c)], A + (size_t)(ok ? m0 + r : 0) * lda + kt * GB_BK + c * 8, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += THREADS) {
            const int r = i >> 2, c = i & 3;
            const bool ok = n0 + r < N;
            cp_async16(&b[swzb(r, c)], Wb + (size_t)(ok ? n0 + r : 0) * K + kt * GB_BK + c * 8, ok);
        }
    };
    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < kt_n) load(s, s);
        cp_async_commit();
    }
    for (int kt = 0; kt < kt_n; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int next = kt + STAGES - 1;
        if (next < kt_n) load(next % STAGES, next);
        cp_async_commit();
        const bf16* a_s = sa + (kt % STAGES) * BM * GB_BK;
        const bf16* b_s = sb + (kt % STAGES) * BN * GB_BK;
#pragma unroll
        for (int ks = 0; ks < GB_BK / 16; ++ks) {
            uint32_t a[MI][4], b[NI][2];
#pragma unroll
            for (int i = 0; i < MI; ++i) ldmatrix_x4(a[i], &a_s[swzb(wm * TM + i * 16 + (lane & 15), ks * 2 + (lane >> 4))]);
#pragma unroll
            for (int j = 0; j < NI; j += 2) {
                uint32_t r4[4];
                ldmatrix_x4(r4, &b_s[swzb(wn * TN + j * 8 + (lane & 7) + ((lane >> 4) << 3), ks * 2 + ((lane >> 3) & 1))]);
                b[j][0] = r4[0], b[j][1] = r4[1], b[j + 1][0] = r4[2], b[j + 1][1] = r4[3];
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NI; ++j) mma_bf16(acc[i][j], a[i], b[j]);
        }
    }
    cp_async_wait<0>();
    const int g8 = lane >> 2, t4 = lane & 3;
    if constexpr (GLU) {
        bf16* out = reinterpret_cast<bf16*>(Y);
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm * TM + i * 16 + g8 + h * 8;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < NI; j += 2) {
                    const int col = (n0 + wn * TN + j * 8) / 2 + 2 * t4;
                    if (col >= N / 2) continue;
                    const float a0 = swiglu1(__fmul_rn(acc[i][j][2 * h], ws2), __fmul_rn(acc[i][j + 1][2 * h], ws2));
                    const float a1 = swiglu1(__fmul_rn(acc[i][j][2 * h + 1], ws2), __fmul_rn(acc[i][j + 1][2 * h + 1], ws2));
                    __nv_bfloat162 v;
                    v.x = f2bf(a0), v.y = f2bf(a1);
                    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r * ldy + col) = v;
                }
            }
    } else {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm * TM + i * 16 + g8 + h * 8;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < NI; ++j) {
                    const int n = n0 + wn * TN + j * 8 + 2 * t4;
                    if (n < N)
                        *reinterpret_cast<float2*>(Y + (size_t)r * ldy + n) = make_float2(__fmul_rn(acc[i][j][2 * h], ws2), __fmul_rn(acc[i][j][2 * h + 1], ws2));
                }
            }
    }
}

// ---- NVFP4 activation quantizer -------------------------------------------------------------------------------


// Grid rows, 256 threads. Row x [K] FP32 -> E2M1 codes [K/2], E4M3 block scales [K/16], alpha (the row's
// dequantization factor). Static (s_in > 0): g = 1 / s_in, alpha = s_in. Dynamic (s_in == 0): g = 2688 / amax
// (FLT_MAX for a zero row), alpha = amax / 2688. Per 16-block: sb = e4m3_rn(min(g * (amax_b * (1/6)), 448));
// codes = e2m1_rn(clamp(x * (1 / (sb * alpha)), -6, 6)) (zero when sb is zero).
__global__ void __launch_bounds__(256) quantize_kernel(const float* __restrict__ x, int ldx, int K, float s_in, uint8_t* __restrict__ codes,
                                                       uint8_t* __restrict__ scales, float* __restrict__ alpha) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const float* xr = x + (size_t)r * ldx;
    float g, al;
    if (s_in > 0.0f) {
        g = __frcp_rn(s_in);
        al = s_in;
    } else {
        float am = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) am = fmaxf(am, fabsf(xr[i]));
        am = block_max(am, scratch);
        g = am > 0.0f ? fminf(__fdiv_rn(2688.0f, am), 3.402823466e38f) : 3.402823466e38f;
        al = __fdiv_rn(am, 2688.0f);
    }
    if (threadIdx.x == 0) alpha[r] = al;
    uint8_t* cr = codes + (size_t)r * (K / 2);
    uint8_t* sr = scales + (size_t)r * (K / 16);
    for (int b = threadIdx.x; b < K / 16; b += blockDim.x) {
        float v[16];
        const float4* p = reinterpret_cast<const float4*>(xr + 16 * b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = p[i];
            v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
        }
        float am = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
        const uint8_t sc = quant_scale(am, g);
        const float inv = quant_inv(sc, al);
        uint2 packed = make_uint2(0, 0);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t c = quant_code(v[i], inv);
            if (i < 8)
                packed.x |= c << (4 * i);
            else
                packed.y |= c << (4 * (i - 8));
        }
        sr[b] = sc;
        *reinterpret_cast<uint2*>(cr + 8 * b) = packed;
    }
}

// ---- W4A4 GEMM ------------------------------------------------------------------------------------------------

// Y [M, N] (FP32, ldy) = (A codes [M, K/2], A scales [M, K/16]) . (W codes, W scales)^T * (alpha[row] * ws2) on
// mma kind::mxf4nvf4 m16n8k64. k-tiles of 128 values (64 bytes per row) in shared memory, chunk c of row r at
// c ^ ((r >> 1) & 3).
constexpr int W4_BK = 128, W4_RB = W4_BK / 2;

SQ_DEVICE int swz4(int r, int c) { return r * W4_RB + ((c ^ ((r >> 1) & 3)) << 4); }

SQ_DEVICE void mma_fp4(float* c, const uint32_t* a, const uint32_t* b, uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}

template <int BM, int BN>
struct __align__(16) W4Stage {
    uint8_t a[BM * W4_RB];
    uint8_t b[BN * W4_RB];
    uint8_t as[BM * 8];
    uint8_t bs[BN * 8];
};

// The gate/up GEMM's fused epilogue (GLU): weight rows [gate (ff); up (ff)], N = 2 ff. Tile rows are taken in
// groups of 16: 8 gate rows then the same 8 up rows, so each thread holds gate and up of the same columns; the
// epilogue writes act = SwiGLU (the bits of swiglu_kernel) quantized with the static scale s_out (the bits of
// quantize_kernel): codes [M, ff/2], block scales [M, ff/16], alpha [M] = s_out.
struct GluOut {
    uint8_t* codes;
    uint8_t* scales;
    float* alpha;
    float s_out;
};

// The GLU epilogue of one warp's 16-row x (NJ x 8)-column accumulators (mma fragment layout) for rows r0 + g8 and
// r0 + g8 + 8 of M, tile columns starting at wcol (a multiple of 32): pairs of n8 tiles (gate, up) of the same 8
// act columns, two pairs per 16-column quantizer block.
template <int NJ>
SQ_DEVICE void glu_epilogue(const float (&acc)[NJ][4], int r0, int M, int wcol, int ff, const float* alpha, float ws2, const GluOut& glu) {
    const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
    const float gs = __frcp_rn(glu.s_out);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = r0 + g8 + h * 8;
        const bool live = r < M;  // every lane takes part in the shuffles
        const float sc = __fmul_rn(live ? __ldcg(alpha + r) : 0.0f, ws2);
#pragma unroll
        for (int b = 0; b < NJ / 4; ++b) {
            const int col = wcol / 2 + b * 16;  // the block's first act column
            float v[4];
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    v[2 * p + e] = swiglu1(__fmul_rn(acc[4 * b + 2 * p][2 * h + e], sc), __fmul_rn(acc[4 * b + 2 * p + 1][2 * h + e], sc));
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
            const uint8_t scb = quant_scale(am, gs);
            const float inv = quant_inv(scb, glu.s_out);
            // Thread t4: bytes t4 (columns 2 t4, 2 t4 + 1) and 4 + t4 (8 + 2 t4, 9 + 2 t4) of the block.
            uint32_t lo = quant_code(v[0], inv) | quant_code(v[1], inv) << 4;
            uint32_t hi = quant_code(v[2], inv) | quant_code(v[3], inv) << 4;
            lo <<= 8 * t4, hi <<= 8 * t4;
            lo |= __shfl_xor_sync(0xffffffff, lo, 1), hi |= __shfl_xor_sync(0xffffffff, hi, 1);
            lo |= __shfl_xor_sync(0xffffffff, lo, 2), hi |= __shfl_xor_sync(0xffffffff, hi, 2);
            if (live && t4 == 0 && col < ff) {
                *reinterpret_cast<uint2*>(glu.codes + (size_t)r * (ff / 2) + col / 2) = make_uint2(lo, hi);
                glu.scales[(size_t)r * (ff / 16) + col / 16] = scb;
                if (col == 0) glu.alpha[r] = glu.s_out;
            }
        }
    }
}

// The weight row of GLU tile row n (groups of 16: 8 gate rows, then the same 8 up rows).
SQ_DEVICE int glu_row(int n, int ff) { return (n & 8 ? ff : 0) + (n >> 4) * 8 + (n & 7); }

template <int BM, int BN, int WM, int WN, int STAGES, bool GLU = false, int MINB = 1>
__global__ void __launch_bounds__(WM* WN * 32, MINB) w4a4_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ As,
                                                         const float* __restrict__ alpha, const uint8_t* __restrict__ W,
                                                         const uint8_t* __restrict__ Ws, float ws2, float* __restrict__ Y, int ldy, int M, int N,
                                                         int K, GluOut glu) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / WM, TN = BN / WN, MI = TM / 16, NJ = TN / 8;
    static_assert(MI >= 1 && NJ >= 2 && NJ % 2 == 0, "warp tile");
    static_assert(!GLU || NJ % 4 == 0, "GLU: whole 16-column blocks per warp");
    // The weight row of tile row n (GLU: 8 gate rows, then the same 8 up rows).
    const int ff = N / 2;
    auto wrow = [&](int n) { return GLU ? glu_row(n, ff) : n; };
    using St = W4Stage<BM, BN>;
    extern __shared__ __align__(16) uint8_t w4_smem[];
    St* st = reinterpret_cast<St*>(w4_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int kt_n = K / W4_BK, KB = K / 2, KS = K / 16;

    auto load = [&](int s, int kt) {
        St& g = st[s];
        for (int i = tid; i < BM * 4; i += THREADS) {
            const int r = i >> 2, c = i & 3;
            const bool ok = m0 + r < M;
            cp_async16(&g.a[swz4(r, c)], A + (size_t)(ok ? m0 + r : 0) * KB + kt * W4_RB + c * 16, ok);
        }
        for (int i = tid; i < BN * 4; i += THREADS) {
            const int r = i >> 2, c = i & 3;
            const bool ok = n0 + r < N;
            cp_async16(&g.b[swz4(r, c)], W + (size_t)(ok ? wrow(n0 + r) : 0) * KB + kt * W4_RB + c * 16, ok);
        }
        for (int r = tid; r < BM; r += THREADS) {
            const bool ok = m0 + r < M;
            cp_async8(&g.as[r * 8], As + (size_t)(ok ? m0 + r : 0) * KS + kt * 8, ok);
        }
        for (int r = tid; r < BN; r += THREADS) {
            const bool ok = n0 + r < N;
            cp_async8(&g.bs[r * 8], Ws + (size_t)(ok ? wrow(n0 + r) : 0) * KS + kt * 8, ok);
        }
    };

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < kt_n) load(s, s);
        cp_async_commit();
    }
    const int ta = lane / 4 + (lane % 2) * 8, tb = lane / 4;
    for (int kt = 0; kt < kt_n; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int next = kt + STAGES - 1;
        if (next < kt_n) load(next % STAGES, next);
        cp_async_commit();
        const St& g = st[kt % STAGES];
#pragma unroll
        for (int s = 0; s < 2; ++s) {  // two k64 steps per k-tile, in order
            uint32_t a[MI][4], b[NJ][2], sa[MI], sb[NJ];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const int r = wm * TM + i * 16 + (lane & 15);
                ldmatrix_x4(a[i], &g.a[swz4(r, s * 2 + (lane >> 4))]);
                sa[i] = *reinterpret_cast<const uint32_t*>(&g.as[(wm * TM + i * 16 + ta) * 8 + s * 4]);
            }
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                uint32_t r4[4];
                const int r = wn * TN + j * 8 + (lane & 7) + ((lane >> 4) << 3);
                ldmatrix_x4(r4, &g.b[swz4(r, s * 2 + ((lane >> 3) & 1))]);
                b[j][0] = r4[0], b[j][1] = r4[1], b[j + 1][0] = r4[2], b[j + 1][1] = r4[3];
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) sb[j] = *reinterpret_cast<const uint32_t*>(&g.bs[(wn * TN + j * 8 + tb) * 8 + s * 4]);
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) mma_fp4(acc[i][j], a[i], b[j], sa[i], sb[j]);
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    const int g8 = lane >> 2, t4 = lane & 3;
    if constexpr (GLU) {
#pragma unroll
        for (int i = 0; i < MI; ++i) glu_epilogue<NJ>(acc[i], m0 + wm * TM + i * 16, M, n0 + wn * TN, ff, alpha, ws2, glu);
        return;
    }
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + wm * TM + i * 16 + g8 + h * 8;
            if (r >= M) continue;
            const float sc = __fmul_rn(alpha[r], ws2);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int n = n0 + wn * TN + j * 8 + 2 * t4;
                if (n < N) {
                    float2 v = make_float2(__fmul_rn(acc[i][j][2 * h], sc), __fmul_rn(acc[i][j][2 * h + 1], sc));
                    *reinterpret_cast<float2*>(Y + (size_t)r * ldy + n) = v;
                }
            }
        }
}

// ---- SwiGLU, soft cap -----------------------------------------------------------------------------------------

// act[r, i] = silu(gu[r, i]) * gu[r, ff + i] (FP32): FP32 out_f and / or BF16 out.
__global__ void swiglu_kernel(const float* __restrict__ gu, int rows, int ff, float* out_f, bf16* out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t n = (size_t)rows * ff;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / ff, c = i % ff;
        const float g = gu[r * 2 * ff + c], u = gu[r * 2 * ff + ff + c];
        const float a = swiglu1(g, u);
        if (out_f) out_f[i] = a;
        if (out) out[i] = f2bf(a);
    }
}

// x = cap * tanh(x * mult / cap) in place over rows x n (row stride ld).
__global__ void softcap_kernel(float* x, int rows, int n, int ld, float mult, float cap) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t total = (size_t)rows * n;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        float* p = x + (i / n) * ld + i % n;
        *p = __fmul_rn(tanhf(__fdiv_rn(__fmul_rn(*p, mult), cap)), cap);
    }
}

// ---- attention ------------------------------------------------------------------------------------------------

// RoPE table: rope[r][j] = (cos, sin)(pos_r * theta^(-2j / 128)), angle and functions in FP64; pos_r = rpos[r]
// (device positions) or pos0 + r.
__global__ void rope_table_kernel(int pos0, const int* rpos, int rows, double theta, float2* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * ROPE_HALF) return;
    const int r = i / ROPE_HALF, j = i % ROPE_HALF;
    const int pos = rpos ? __ldcg(rpos + r) : pos0 + r;
    const double inv = pow(theta, -(2.0 * j) / HD);
    double s, c;
    sincos((double)pos * inv, &s, &c);
    out[i] = make_float2((float)c, (float)s);
}

// Where a step's rows are and where their keys and values go. Row r is at position rpos[r] (device; null:
// pos0 + r) of sequence rseq[r] (null: 0) whose cache for the layer is caches[seq] (device table; null: `cache`).
// Keys and values (BF16 slot rows [K h0, K h1, V h0, V h1]) go to the cache slot of the position (position mod
// ring; ring 0: linear) or, with kv_step, to row r of that buffer (big steps of the sliding layers: their rings
// are written after the attention, ring_store_kernel).
struct RowMap {
    int pos0;
    const int* rpos;
    const int* rseq;
    const unsigned long long* caches;
    bf16* cache;
    int ring;
    bf16* kv_step;
};

SQ_DEVICE int row_pos(const RowMap& m, int r) { return m.rpos ? __ldcg(m.rpos + r) : m.pos0 + r; }

SQ_DEVICE bf16* row_slot(const RowMap& m, int r) {
    if (m.kv_step) return m.kv_step + (size_t)r * KV_ROW;
    bf16* base = m.caches ? reinterpret_cast<bf16*>(__ldcg(m.caches + (m.rseq ? __ldcg(m.rseq + r) : 0))) : m.cache;
    const int pos = row_pos(m, r);
    return base + (size_t)(m.ring ? pos % m.ring : pos) * KV_ROW;
}

// Grid (rows, QH + KVH), 128 threads (one per dim). Heads: y = x / sqrt(mean(x^2) + eps) (no weight), times
// q_scale for queries; NeoX RoPE from the table (0: none); queries -> BF16 q [rows, QW]; keys and values (BF16)
// to the row's slot (RowMap).
__global__ void __launch_bounds__(HD) attn_prep_kernel(const float* __restrict__ qkvg, int ld, RowMap map, const float2* __restrict__ rope, float eps,
                                                       float q_scale, bf16* __restrict__ q) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float scratch[32];
    __shared__ float y[HD];
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* row = qkvg + (size_t)r * ld;
    const bool is_q = h < QH;
    const int g = h - QH;
    const float x = is_q ? row[h * HD + d] : row[KCOL + g * HD + d];
    const float ss = block_sum(__fmul_rn(x, x), scratch);
    const float rr = __frcp_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.0f / HD), eps)));
    float v = __fmul_rn(x, rr);
    if (is_q) v = __fmul_rn(v, q_scale);
    if (rope) {
        y[d] = v;
        __syncthreads();
        const float2 cs = rope[(size_t)r * ROPE_HALF + (d & (ROPE_HALF - 1))];
        v = d < ROPE_HALF ? __fsub_rn(__fmul_rn(y[d], cs.x), __fmul_rn(y[d + ROPE_HALF], cs.y))
                          : __fadd_rn(__fmul_rn(y[d], cs.x), __fmul_rn(y[d - ROPE_HALF], cs.y));
    }
    if (is_q) {
        q[(size_t)r * QW + h * HD + d] = f2bf(v);
    } else {
        bf16* slot = row_slot(map, r);
        slot[g * HD + d] = f2bf(v);
        slot[KVH * HD + g * HD + d] = f2bf(row[VCOL + g * HD + d]);
    }
}

// Rows [max(0, rows - ring), rows) of a big step's keys and values (kv_step, positions pos0 + r) into the ring.
__global__ void ring_store_kernel(const bf16* __restrict__ kv_step, int rows, int pos0, int ring, bf16* __restrict__ cache) {
    pdl_launch_dependents();
    pdl_wait();
    const int first = max(0, rows - ring);
    const size_t n = (size_t)(rows - first) * (KV_ROW / 8);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int r = first + (int)(i / (KV_ROW / 8)), c = (int)(i % (KV_ROW / 8)) * 8;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(kv_step + (size_t)r * KV_ROW + c));
        *reinterpret_cast<uint4*>(cache + (size_t)((pos0 + r) % ring) * KV_ROW + c) = v;
    }
}

constexpr float SCORE_C = 0.08838834764831845f * 1.4426950408889634f;  // 1/sqrt(128) * log2(e)
constexpr int AT_TILE = 64, AT_KLD = HD + 8, AT_WARPS = 4;
// Keys fold in groups of 1024 absolute positions: online softmax over the group's 64-key tiles in order, then the
// groups' partials in order (decode splits a row's groups over CTAs). QUENCH6K_MUSE_SWA_GROUP=256: groups of 256 on
// the sliding layers (a window spans at most 9: more decode CTAs; other bits).
constexpr int AT_GROUP = 1024;
inline int at_group(int window) {
    static const int sliding = [] {
        const char* e = getenv("QUENCH6K_MUSE_SWA_GROUP");
        return e && atoi(e) == 256 ? 256 : AT_GROUP;
    }();
    return window > 0 ? sliding : AT_GROUP;
}

struct AttnTile {
    __align__(16) bf16 k[AT_TILE * AT_KLD];
    __align__(16) bf16 v[AT_TILE * AT_KLD];
};

SQ_DEVICE uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <int NT>
struct Partial {
    float m[2], l[2];
    float acc[NT][4];
    SQ_DEVICE void reset() {
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
#pragma unroll
        for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    }
};

// One key tile (keys j0 .. j0 + 63; those outside [lo, hi] masked) into the warp's partial (16 heads x 128).
SQ_DEVICE void attn_tile(const AttnTile& sm, const uint32_t (&qa)[HD / 16][4], int j0, int lo, int hi, Partial<HD / 8>& st) {
    const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
    float sc[AT_TILE / 8][4];
#pragma unroll
    for (int nt = 0; nt < AT_TILE / 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
    // Key fragments of two n-tiles per ldmatrix (each tile's chain over kk in order).
#pragma unroll
    for (int nt = 0; nt < AT_TILE / 8; nt += 2)
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            uint32_t b[4];
            const int m = lane >> 3;
            ldmatrix_x4(b, &sm.k[(nt * 8 + (m >> 1) * 8 + (lane & 7)) * AT_KLD + kk * 16 + (m & 1) * 8]);
            mma_bf16(sc[nt], qa[kk], b);
            mma_bf16(sc[nt + 1], qa[kk], b + 2);
        }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < AT_TILE / 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int j = j0 + nt * 8 + t4 * 2 + (c & 1);
            const float v = j >= lo && j <= hi ? __fmul_rn(sc[nt][c], SCORE_C) : -INFINITY;
            sc[nt][c] = v;
            mx[c >> 1] = fmaxf(mx[c >> 1], v);
        }
    float alpha[2], mn[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 1));
        mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 2));
        mn[h] = fmaxf(st.m[h], mx[h]);
        alpha[h] = exp2f(__fsub_rn(st.m[h], mn[h]));
        st.m[h] = mn[h];
    }
    float sum[2] = {0.0f, 0.0f};
    uint32_t pa[AT_TILE / 16][4];
#pragma unroll
    for (int nt = 0; nt < AT_TILE / 8; ++nt) {
        float pv[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float p = exp2f(__fsub_rn(sc[nt][c], mn[c >> 1]));
            sum[c >> 1] = __fadd_rn(sum[c >> 1], p);
            pv[c] = p;
        }
        pa[nt >> 1][(nt & 1) * 2] = pack_bf16(pv[0], pv[1]);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(pv[2], pv[3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        sum[h] = __fadd_rn(sum[h], __shfl_xor_sync(0xffffffff, sum[h], 1));
        sum[h] = __fadd_rn(sum[h], __shfl_xor_sync(0xffffffff, sum[h], 2));
        st.l[h] = __fadd_rn(__fmul_rn(st.l[h], alpha[h]), sum[h]);
    }
#pragma unroll
    for (int dn = 0; dn < HD / 8; ++dn) {
        st.acc[dn][0] = __fmul_rn(st.acc[dn][0], alpha[0]);
        st.acc[dn][1] = __fmul_rn(st.acc[dn][1], alpha[0]);
        st.acc[dn][2] = __fmul_rn(st.acc[dn][2], alpha[1]);
        st.acc[dn][3] = __fmul_rn(st.acc[dn][3], alpha[1]);
    }
#pragma unroll
    for (int dn = 0; dn < HD / 8; dn += 2)
#pragma unroll
        for (int kk = 0; kk < AT_TILE / 16; ++kk) {
            uint32_t b[4];
            const int m = lane >> 3;
            ldmatrix_x4_trans(b, &sm.v[(kk * 16 + (m & 1) * 8 + (lane & 7)) * AT_KLD + (dn + (m >> 1)) * 8]);
            mma_bf16(st.acc[dn], pa[kk], b);
            mma_bf16(st.acc[dn + 1], pa[kk], b + 2);
        }
}

SQ_DEVICE void fold_ml(float& mt, float& lt, float mg, float lg, float& a, float& b) {
    const float m = fmaxf(mt, mg);
    a = exp2f(__fsub_rn(mt, m));
    b = exp2f(__fsub_rn(mg, m));
    lt = __fadd_rn(__fmul_rn(lt, a), __fmul_rn(lg, b));
    mt = m;
}
SQ_DEVICE float fold_acc(float at, float ag, float a, float b) { return __fadd_rn(__fmul_rn(at, a), __fmul_rn(ag, b)); }

// Grid (ceil(rows / ROWS), KVH), ROWS warps; warp w = row ROWS blockIdx.x + w (position pos0 + row) over its 16
// query heads of KV head blockIdx.y and all 128 dims. The CTA's rows share the key tiles (the union of their key
// ranges, double-buffered by cp.async); each row uses only its own keys [lo, pos] and folds its groups as they end.
// A row's arithmetic does not depend on ROWS or on the other rows. out = bf16(o * sigmoid(gate)).
template <int ROWS>
__global__ void __launch_bounds__(ROWS * 32) attention_kernel(const bf16* __restrict__ qin, const float* __restrict__ gate, int ldg, int rows,
                                                              int pos0, const bf16* __restrict__ cache, int ring, int window,
                                                              const bf16* __restrict__ kv_step, int group, bf16* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ __align__(16) unsigned char at_smem[];
    AttnTile* tiles = reinterpret_cast<AttnTile*>(at_smem);  // [2]
    const int g = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
    const int r0 = blockIdx.x * ROWS, r = r0 + warp;
    const int n_rows = min(ROWS, rows - r0);
    const bool active = warp < n_rows;
    const int pos = pos0 + r;
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    // The CTA's key range.
    const int c_hi = pos0 + r0 + n_rows - 1;
    const int c_lo = window > 0 ? max(0, pos0 + r0 - window + 1) : 0;
    const int t_first = c_lo / AT_TILE, t_last = c_hi / AT_TILE;
    // Keys of tile t within the CTA's range (others zero) into buffer b.
    auto load = [&](int t, int b) {
        const int j0 = t * AT_TILE;
        for (int i = threadIdx.x; i < AT_TILE * (HD / 8) * 2; i += ROWS * 32) {
            const int part = i / (AT_TILE * HD / 8), rem = i % (AT_TILE * HD / 8), kr = rem / (HD / 8), c = (rem % (HD / 8)) * 8;
            const int j = j0 + kr;
            const bool ok = j >= c_lo && j <= c_hi;
            const bf16* slot = !ok ? cache : kv_step && j >= pos0 ? kv_step + (size_t)(j - pos0) * KV_ROW : cache + (size_t)(ring ? j % ring : j) * KV_ROW;
            cp_async16((part ? tiles[b].v : tiles[b].k) + kr * AT_KLD + c, slot + (part ? KVH * HD : 0) + g * HD + c, ok);
        }
        cp_async_commit();
    };
    load(t_first, 0);
    uint32_t qa[HD / 16][4];
    if (active) {
        const uint32_t* base = reinterpret_cast<const uint32_t*>(qin + (size_t)r * QW + (size_t)g * QPK * HD);
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            const int c = kk * 16 + t4 * 2;
            qa[kk][0] = base[(g8 * HD + c) / 2];
            qa[kk][1] = base[((g8 + 8) * HD + c) / 2];
            qa[kk][2] = base[(g8 * HD + c + 8) / 2];
            qa[kk][3] = base[((g8 + 8) * HD + c + 8) / 2];
        }
    }
    Partial<HD / 8> st;
    st.reset();
    float mt[2] = {-INFINITY, -INFINITY}, lt[2] = {0.0f, 0.0f};
    float tot[HD / 8][4];
    bool have_total = false;
    int cur_group = -1;
    const int my_first = lo / AT_TILE, my_last = pos / AT_TILE;
    for (int t = t_first; t <= t_last; ++t) {
        const int j0 = t * AT_TILE;
        if (t < t_last) {
            load(t + 1, (t + 1 - t_first) & 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (active && t >= my_first && t <= my_last) {
            const int grp = j0 / group;
            if (grp != cur_group) {
                if (cur_group >= 0) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float a = 0.0f, b = 1.0f;
                        if (have_total) fold_ml(mt[h], lt[h], st.m[h], st.l[h], a, b);
                        else mt[h] = st.m[h], lt[h] = st.l[h];
#pragma unroll
                        for (int dn = 0; dn < HD / 8; ++dn)
#pragma unroll
                            for (int c = 2 * h; c < 2 * h + 2; ++c) tot[dn][c] = have_total ? fold_acc(tot[dn][c], st.acc[dn][c], a, b) : st.acc[dn][c];
                    }
                    have_total = true;
                }
                st.reset();
                cur_group = grp;
            }
            attn_tile(tiles[(t - t_first) & 1], qa, j0, lo, pos, st);
        }
        __syncthreads();  // the next iteration's load rewrites the other buffer... and this one after it
    }
    if (!active) return;
    const float* grow = gate + (size_t)r * ldg;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float a = 0.0f, b = 1.0f;
        if (have_total) fold_ml(mt[h], lt[h], st.m[h], st.l[h], a, b);
        else lt[h] = st.l[h];
#pragma unroll
        for (int dn = 0; dn < HD / 8; ++dn)
#pragma unroll
            for (int c = 2 * h; c < 2 * h + 2; ++c) {
                const float at = have_total ? fold_acc(tot[dn][c], st.acc[dn][c], a, b) : st.acc[dn][c];
                const int head = g * QPK + g8 + 8 * h, d = dn * 8 + t4 * 2 + (c & 1);
                const float gv = grow[head * HD + d];
                const float sg = __frcp_rn(__fadd_rn(1.0f, expf(-gv)));
                out[(size_t)r * QW + head * HD + d] = f2bf(__fmul_rn(__fdiv_rn(at, lt[h]), sg));
            }
    }
}

// ---- decode attention: split over groups ---------------------------------------------------------------------

// The partial of one (row, KV head, group): the 16 heads' running max and sum and unnormalized output.
struct AttnPart {
    float m[QPK], l[QPK];
    float acc[QPK * HD];
};

constexpr int AD_SLD = AT_TILE + 4;  // FP32 scores per head row in shared memory

// Unpadded key / value tiles: 16-byte chunk c of key row j at chunk c ^ (j & 7) (conflict-free score loads and
// ldmatrix). Keys three tiles deep, values two.
constexpr int AD_KS = 3, AD_VS = 2;
SQ_DEVICE int swzd(int j, int col) { return j * HD + ((((col >> 3) ^ (j & 7))) << 3) + (col & 7); }

struct AttnDecSmem {
    __align__(16) bf16 k[AD_KS][AT_TILE * HD];
    __align__(16) bf16 v[AD_VS][AT_TILE * HD];
    float sc[QPK * AD_SLD];
};

// Grid (gmax, KVH, rows), 8 warps: CTA (gi, g, r) = the gi-th group of row r's keys, KV head g. The same
// arithmetic as attention_kernel's warp for that row and group: each warp computes the scores of 8 of a tile's
// 64 keys (all 16 heads), every warp then runs the tile's online softmax on all 64 scores exactly as one warp
// would, and accumulates P.V for its 16 of the 128 dims. Rows are placed by the RowMap (positions, sequences,
// caches); keys come from the caches (a decode step writes its keys there first).
constexpr int AD_WARPS = 8, AD_NT = AT_TILE / 8 / AD_WARPS, AD_DN = HD / 8 / AD_WARPS;
constexpr int AV_QLD = HD + 8;  // BF16 per query head row in attn_verify_kernel's shared memory
__global__ void __launch_bounds__(AD_WARPS * 32) attn_decode_kernel(const bf16* __restrict__ qin, RowMap map, int window, int group, int gmax,
                                                                     AttnPart* __restrict__ part) {
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ __align__(16) unsigned char ad_smem[];
    AttnDecSmem& sm = *reinterpret_cast<AttnDecSmem*>(ad_smem);
    const int gi = blockIdx.x, g = blockIdx.y, r = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
    const int pos = row_pos(map, r);
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    const int grp = lo / group + gi;
    if (grp > pos / group) return;
    const int t_first = max(grp * group, lo) / AT_TILE, t_last = min(grp * group + group - 1, pos) / AT_TILE;
    const bf16* base = map.caches ? reinterpret_cast<const bf16*>(__ldcg(map.caches + (map.rseq ? __ldcg(map.rseq + r) : 0))) : map.cache;
    // Keys (prt 0) or values (prt 1) of tile t into buffer dst: thread = chunk c of key rows kr0 + 16 q.
    const int ld_c = (threadIdx.x % (HD / 8)) * 8, ld_r = threadIdx.x / (HD / 8);
    constexpr int LD_STEP = AD_WARPS * 32 / (HD / 8);
    auto load = [&](int prt, bf16* dst, int t) {
        const int j0 = t * AT_TILE;
        int slot0 = map.ring ? j0 % map.ring : j0;  // the ring slot of key j0
        const bf16* src = base + (prt ? KVH * HD : 0) + g * HD + ld_c;
#pragma unroll
        for (int kr = ld_r; kr < AT_TILE; kr += LD_STEP) {
            const int j = j0 + kr;
            const bool ok = j >= lo && j <= pos;
            int sl = slot0 + kr;
            if (map.ring && sl >= map.ring) sl -= map.ring;
            cp_async16(dst + swzd(kr, ld_c), src + (size_t)(ok ? sl : 0) * KV_ROW, ok);
        }
    };
    uint32_t qa[HD / 16][4];
    {
        const uint32_t* qb = reinterpret_cast<const uint32_t*>(qin + (size_t)r * QW + (size_t)g * QPK * HD);
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            const int c = kk * 16 + t4 * 2;
            qa[kk][0] = __ldcg(qb + (g8 * HD + c) / 2);
            qa[kk][1] = __ldcg(qb + ((g8 + 8) * HD + c) / 2);
            qa[kk][2] = __ldcg(qb + (g8 * HD + c + 8) / 2);
            qa[kk][3] = __ldcg(qb + ((g8 + 8) * HD + c + 8) / 2);
        }
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float acc[AD_DN][4];
#pragma unroll
    for (int i = 0; i < AD_DN; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    // cp.async groups in order: K(t0), V(t0), K(t0 + 1), then per iteration t: V(t + 1), K(t + 2). Tile t's keys are
    // requested two iterations before they are used, its values one and a half.
    load(0, sm.k[0], t_first);
    cp_async_commit();
    load(1, sm.v[0], t_first);
    cp_async_commit();
    if (t_first + 1 <= t_last) load(0, sm.k[1], t_first + 1);
    cp_async_commit();
    for (int t = t_first; t <= t_last; ++t) {
        const int it = t - t_first;
        cp_async_wait<2>();  // K(t) (pending: V(t), K(t + 1))
        __syncthreads();     // tile t's keys are in; every warp is done with tile t - 1
        if (t + 1 <= t_last) load(1, sm.v[(it + 1) % AD_VS], t + 1);
        cp_async_commit();
        if (t + 2 <= t_last) load(0, sm.k[(it + 2) % AD_KS], t + 2);
        cp_async_commit();
        const bf16* tk = sm.k[it % AD_KS];
        const bf16* tv = sm.v[it % AD_VS];
        float* scs = sm.sc;
        const int j0 = t * AT_TILE;
        // Scores of keys nt * 8 .. + 8 for the warp's AD_NT n-tiles.
#pragma unroll
        for (int q = 0; q < AD_NT; ++q) {
            const int nt = AD_NT * warp + q;
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < HD / 16; ++kk) {
                const int kr = nt * 8 + g8;
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&tk[swzd(kr, kk * 16 + t4 * 2)]),
                                       *reinterpret_cast<const uint32_t*>(&tk[swzd(kr, kk * 16 + t4 * 2 + 8)])};
                mma_bf16(sc, qa[kk], b);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int j = j0 + nt * 8 + t4 * 2 + (c & 1);
                scs[(g8 + 8 * (c >> 1)) * AD_SLD + nt * 8 + t4 * 2 + (c & 1)] = j >= lo && j <= pos ? __fmul_rn(sc[c], SCORE_C) : -INFINITY;
            }
        }
        cp_async_wait<3>();  // V(t) (pending: K(t + 1), V(t + 1), K(t + 2))
        __syncthreads();
        // The tile's online softmax as attn_tile computes it, in every warp.
        float sc[AT_TILE / 8][4];
#pragma unroll
        for (int nt = 0; nt < AT_TILE / 8; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) sc[nt][c] = scs[(g8 + 8 * (c >> 1)) * AD_SLD + nt * 8 + t4 * 2 + (c & 1)];
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < AT_TILE / 8; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) mx[c >> 1] = fmaxf(mx[c >> 1], sc[nt][c]);
        float alpha[2], mn[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 1));
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 2));
            mn[h] = fmaxf(m[h], mx[h]);
            alpha[h] = exp2f(__fsub_rn(m[h], mn[h]));
            m[h] = mn[h];
        }
        float sum[2] = {0.0f, 0.0f};
        uint32_t pa[AT_TILE / 16][4];
#pragma unroll
        for (int nt = 0; nt < AT_TILE / 8; ++nt) {
            float pv[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float p = exp2f(__fsub_rn(sc[nt][c], mn[c >> 1]));
                sum[c >> 1] = __fadd_rn(sum[c >> 1], p);
                pv[c] = p;
            }
            pa[nt >> 1][(nt & 1) * 2] = pack_bf16(pv[0], pv[1]);
            pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(pv[2], pv[3]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            sum[h] = __fadd_rn(sum[h], __shfl_xor_sync(0xffffffff, sum[h], 1));
            sum[h] = __fadd_rn(sum[h], __shfl_xor_sync(0xffffffff, sum[h], 2));
            l[h] = __fadd_rn(__fmul_rn(l[h], alpha[h]), sum[h]);
        }
#pragma unroll
        for (int i = 0; i < AD_DN; ++i) {
            acc[i][0] = __fmul_rn(acc[i][0], alpha[0]);
            acc[i][1] = __fmul_rn(acc[i][1], alpha[0]);
            acc[i][2] = __fmul_rn(acc[i][2], alpha[1]);
            acc[i][3] = __fmul_rn(acc[i][3], alpha[1]);
        }
#pragma unroll
        for (int i = 0; i < AD_DN; i += 2) {
            const int dn = AD_DN * warp + i;
#pragma unroll
            for (int kk = 0; kk < AT_TILE / 16; ++kk) {
                uint32_t b[4];
                const int mm = lane >> 3;
                ldmatrix_x4_trans(b, &tv[swzd(kk * 16 + (mm & 1) * 8 + (lane & 7), (dn + (mm >> 1)) * 8)]);
                mma_bf16(acc[i], pa[kk], b);
                mma_bf16(acc[i + 1], pa[kk], b + 2);
            }
        }
    }
    AttnPart& out = part[((size_t)r * KVH + g) * gmax + gi];
    if (warp == 0 && t4 == 0) {
        out.m[g8] = m[0], out.m[g8 + 8] = m[1];
        out.l[g8] = l[0], out.l[g8 + 8] = l[1];
    }
#pragma unroll
    for (int i = 0; i < AD_DN; ++i) {
        const int dn = AD_DN * warp + i;
#pragma unroll
        for (int c = 0; c < 4; ++c) out.acc[(g8 + 8 * (c >> 1)) * HD + dn * 8 + t4 * 2 + (c & 1)] = acc[i][c];
    }
}

// Verification steps (several consecutive rows of one sequence): attn_decode_kernel's per-row arithmetic with the
// key / value tiles shared by up to RPC rows. Grid (gmax + 1, KVH, rows), 8 warps: CTA (x, g, z) works only when row
// z leads a chunk (the first row of its sequence in the step, or RPC rows after a leader), for the chunk's rows of the
// same sequence (consecutive positions) and absolute key group G = lo(z) / group + x. Each row of the chunk runs,
// in order, exactly the tiles attn_decode_kernel's CTA for (its group index G - lo(row) / group, g, row) runs, with
// the same masks and the same arithmetic (queries from shared memory by ldmatrix: the same fragments), and writes
// the same partial; tiles outside a row's range are skipped by that row. Keys and values two tiles deep.
template <int RPC>
struct AttnVerSmem {
    __align__(16) bf16 k[2][AT_TILE * HD];
    __align__(16) bf16 v[2][AT_TILE * HD];
    __align__(16) bf16 q[RPC][QPK * AV_QLD];
    float sc[QPK * AD_SLD];
};

template <int RPC>
__global__ void __launch_bounds__(AD_WARPS * 32) attn_verify_kernel(const bf16* __restrict__ qin, RowMap map, int rows, int window, int group, int gmax,
                                                                    AttnPart* __restrict__ part) {
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ __align__(16) unsigned char av_smem[];
    AttnVerSmem<RPC>& sm = *reinterpret_cast<AttnVerSmem<RPC>*>(av_smem);
    const int gx = blockIdx.x, g = blockIdx.y, z = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
    auto seq = [&](int r) { return map.rseq ? __ldcg(map.rseq + r) : 0; };
    const int sz = seq(z);
    int first = z;
    while (first > 0 && seq(first - 1) == sz) --first;
    if ((z - first) % RPC != 0) return;
    int n = 1;
    while (n < RPC && z + n < rows && seq(z + n) == sz) ++n;
    int pos[RPC], lo[RPC];
#pragma unroll
    for (int i = 0; i < RPC; ++i) {
        pos[i] = row_pos(map, z + min(i, n - 1));
        lo[i] = window > 0 ? max(0, pos[i] - window + 1) : 0;
    }
    const int G = lo[0] / group + gx;
    const int pos_hi = row_pos(map, z + n - 1);
    if (G > pos_hi / group) return;
    // Each row's tile range in group G (empty: t0 > t1).
    int t0[RPC], t1[RPC];
    int u0 = 0x7fffffff, u1 = -1;
#pragma unroll
    for (int i = 0; i < RPC; ++i) {
        const bool in = i < n && G >= lo[i] / group && G <= pos[i] / group;
        t0[i] = in ? max(G * group, lo[i]) / AT_TILE : 1;
        t1[i] = in ? min(G * group + group - 1, pos[i]) / AT_TILE : 0;
        if (in) u0 = min(u0, t0[i]), u1 = max(u1, t1[i]);
    }
    if (u1 < 0) return;
    const int klo = lo[0], khi = pos_hi;
    const bf16* base = map.caches ? reinterpret_cast<const bf16*>(__ldcg(map.caches + sz)) : map.cache;
    const int ld_c = (threadIdx.x % (HD / 8)) * 8, ld_r = threadIdx.x / (HD / 8);
    constexpr int LD_STEP = AD_WARPS * 32 / (HD / 8);
    auto load = [&](int prt, bf16* dst, int t) {
        const int j0 = t * AT_TILE;
        int slot0 = map.ring ? j0 % map.ring : j0;
        const bf16* src = base + (prt ? KVH * HD : 0) + g * HD + ld_c;
#pragma unroll
        for (int kr = ld_r; kr < AT_TILE; kr += LD_STEP) {
            const int j = j0 + kr;
            const bool ok = j >= klo && j <= khi;
            int sl = slot0 + kr;
            if (map.ring && sl >= map.ring) sl -= map.ring;
            cp_async16(dst + swzd(kr, ld_c), src + (size_t)(ok ? sl : 0) * KV_ROW, ok);
        }
    };
    // The rows' queries (16 heads x 128), padded rows.
    for (int e = threadIdx.x; e < RPC * QPK * (HD / 8); e += AD_WARPS * 32) {
        const int i = e / (QPK * (HD / 8)), rem = e % (QPK * (HD / 8)), h = rem / (HD / 8), c = (rem % (HD / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (i < n) v = __ldcg(reinterpret_cast<const uint4*>(qin + (size_t)(z + i) * QW + (size_t)(g * QPK + h) * HD + c));
        *reinterpret_cast<uint4*>(&sm.q[i][h * AV_QLD + c]) = v;
    }
    float m[RPC][2], l[RPC][2], acc[RPC][AD_DN][4];
#pragma unroll
    for (int i = 0; i < RPC; ++i) {
        m[i][0] = m[i][1] = -INFINITY;
        l[i][0] = l[i][1] = 0.0f;
#pragma unroll
        for (int d = 0; d < AD_DN; ++d) acc[i][d][0] = acc[i][d][1] = acc[i][d][2] = acc[i][d][3] = 0.0f;
    }
    load(0, sm.k[0], u0);
    load(1, sm.v[0], u0);
    cp_async_commit();
    for (int t = u0; t <= u1; ++t) {
        const int it = t - u0;
        cp_async_wait<0>();
        __syncthreads();  // tile t is in; every warp is done with tile t - 1
        if (t + 1 <= u1) {
            load(0, sm.k[(it + 1) & 1], t + 1);
            load(1, sm.v[(it + 1) & 1], t + 1);
        }
        cp_async_commit();
        const bf16* tk = sm.k[it & 1];
        const bf16* tv = sm.v[it & 1];
        const int j0 = t * AT_TILE;
#pragma unroll
        for (int i = 0; i < RPC; ++i) {
            if (t < t0[i] || t > t1[i]) continue;  // uniform over the CTA
            float* scs = sm.sc;
            {
                const int nt = warp;  // AD_NT == 1
                float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < HD / 16; ++kk) {
                    uint32_t qa[4];
                    ldmatrix_x4(qa, &sm.q[i][(lane & 15) * AV_QLD + kk * 16 + (lane >> 4) * 8]);
                    const int kr = nt * 8 + g8;
                    const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&tk[swzd(kr, kk * 16 + t4 * 2)]),
                                           *reinterpret_cast<const uint32_t*>(&tk[swzd(kr, kk * 16 + t4 * 2 + 8)])};
                    mma_bf16(sc, qa, b);
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int j = j0 + nt * 8 + t4 * 2 + (c & 1);
                    scs[(g8 + 8 * (c >> 1)) * AD_SLD + nt * 8 + t4 * 2 + (c & 1)] = j >= lo[i] && j <= pos[i] ? __fmul_rn(sc[c], SCORE_C) : -INFINITY;
                }
            }
            __syncthreads();
            float sc[AT_TILE / 8][4];
#pragma unroll
            for (int nt = 0; nt < AT_TILE / 8; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) sc[nt][c] = scs[(g8 + 8 * (c >> 1)) * AD_SLD + nt * 8 + t4 * 2 + (c & 1)];
            __syncthreads();  // the scores are read before the next row writes them
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < AT_TILE / 8; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) mx[c >> 1] = fmaxf(mx[c >> 1], sc[nt][c]);
            float alpha[2], mn[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 1));
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 2));
                mn[h] = fmaxf(m[i][h], mx[h]);
                alpha[h] = exp2f(__fsub_rn(m[i][h], mn[h]));
                m[i][h] = mn[h];
            }
            float sum[2] = {0.0f, 0.0f};
            uint32_t pa[AT_TILE / 16][4];
#pragma unroll
            for (int nt = 0; nt < AT_TILE / 8; ++nt) {
                float pv[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float p = exp2f(__fsub_rn(sc[nt][c], mn[c >> 1]));
                    sum[c >> 1] = __fadd_rn(sum[c >> 1], p);
                    pv[c] = p;
                }
                pa[nt >> 1][(nt & 1) * 2] = pack_bf16(pv[0], pv[1]);
                pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(pv[2], pv[3]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                sum[h] = __fadd_rn(sum[h], __shfl_xor_sync(0xffffffff, sum[h], 1));
                sum[h] = __fadd_rn(sum[h], __shfl_xor_sync(0xffffffff, sum[h], 2));
                l[i][h] = __fadd_rn(__fmul_rn(l[i][h], alpha[h]), sum[h]);
            }
#pragma unroll
            for (int d = 0; d < AD_DN; ++d) {
                acc[i][d][0] = __fmul_rn(acc[i][d][0], alpha[0]);
                acc[i][d][1] = __fmul_rn(acc[i][d][1], alpha[0]);
                acc[i][d][2] = __fmul_rn(acc[i][d][2], alpha[1]);
                acc[i][d][3] = __fmul_rn(acc[i][d][3], alpha[1]);
            }
#pragma unroll
            for (int d = 0; d < AD_DN; d += 2) {
                const int dn = AD_DN * warp + d;
#pragma unroll
                for (int kk = 0; kk < AT_TILE / 16; ++kk) {
                    uint32_t b[4];
                    const int mm = lane >> 3;
                    ldmatrix_x4_trans(b, &tv[swzd(kk * 16 + (mm & 1) * 8 + (lane & 7), (dn + (mm >> 1)) * 8)]);
                    mma_bf16(acc[i][d], pa[kk], b);
                    mma_bf16(acc[i][d + 1], pa[kk], b + 2);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPC; ++i) {
        if (t0[i] > t1[i]) continue;
        AttnPart& out = part[((size_t)(z + i) * KVH + g) * gmax + (G - lo[i] / group)];
        if (warp == 0 && t4 == 0) {
            out.m[g8] = m[i][0], out.m[g8 + 8] = m[i][1];
            out.l[g8] = l[i][0], out.l[g8 + 8] = l[i][1];
        }
#pragma unroll
        for (int d = 0; d < AD_DN; ++d) {
            const int dn = AD_DN * warp + d;
#pragma unroll
            for (int c = 0; c < 4; ++c) out.acc[(g8 + 8 * (c >> 1)) * HD + dn * 8 + t4 * 2 + (c & 1)] = acc[i][d][c];
        }
    }
}

// Grid (rows, KVH), 256 threads (8 values of the 16 x 128 each): folds row r's group partials in order as
// attention_kernel does and writes out = bf16(o / l * sigmoid(gate)).
__global__ void __launch_bounds__(256) attn_combine_kernel(const AttnPart* __restrict__ part, RowMap map, int window, int group, int gmax,
                                                            const float* __restrict__ gate, int ldg, bf16* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = blockIdx.x, g = blockIdx.y;
    const int pos = row_pos(map, r);
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    const int n = pos / group - lo / group + 1;
    const AttnPart* p = part + ((size_t)r * KVH + g) * gmax;
    const float* grow = gate + (size_t)r * ldg;
    for (int e = threadIdx.x; e < QPK * HD; e += blockDim.x) {
        const int hh = e / HD;
        float mt = __ldcg(&p[0].m[hh]), lt = __ldcg(&p[0].l[hh]), at = __ldcg(&p[0].acc[e]);
        for (int i = 1; i < n; ++i) {
            float a, b;
            fold_ml(mt, lt, __ldcg(&p[i].m[hh]), __ldcg(&p[i].l[hh]), a, b);
            at = fold_acc(at, __ldcg(&p[i].acc[e]), a, b);
        }
        const int head = g * QPK + hh, d = e % HD;
        const float gv = grow[head * HD + d];
        const float sg = __frcp_rn(__fadd_rn(1.0f, expf(-gv)));
        out[(size_t)r * QW + head * HD + d] = f2bf(__fmul_rn(__fdiv_rn(at, lt), sg));
    }
}

// ---- W4A16 GEMV (up to 16 rows) ----------------------------------------------------------------------------------

// Y [M, N] = (A [M, K] BF16 . W^T) * ws2 for M <= MR rows, with the same MMA chain per output as w4a16_kernel (k16
// steps in order from zero, then times ws2): bitwise the same results. CTA: WARPS warps, warp w the columns
// n0 + 8 NJ w .. + 8 NJ; k-chunks of 256 staged by cp.async (A rows, the columns' codes and scales), STAGES deep.
// The weights of the first stages are requested before the PDL wait (they are never written). Codes decode in
// registers: byte -> two E2M1 values (BF16 pair, table), times the block scale (BF16, exact).
constexpr int GV_KC = 256;
constexpr int GV_WLD = GV_KC / 2 + 16;  // code bytes per column in shared memory (8 columns' 16-byte reads: distinct banks)
constexpr int GV_ALD = GV_KC + 8;       // BF16 per A row

template <int MR, int COLS, int STAGES>
struct GvSmem {
    struct Stage {
        __align__(16) bf16 a[MR * GV_ALD];
        __align__(16) uint8_t w[COLS * GV_WLD];
        __align__(16) uint8_t s[COLS * 16];
    } st[STAGES];
    uint32_t lut[256];   // byte -> BF16 pair (low nibble, high nibble)
    uint32_t slut[256];  // E4M3 -> BF16 pair (v, v)
};

SQ_DEVICE uint32_t bf2_bits(float lo, float hi) {
    const __nv_bfloat162 v = __halves2bfloat162(f2bf(lo), f2bf(hi));
    return *reinterpret_cast<const uint32_t*>(&v);
}

SQ_DEVICE uint32_t hmul2_bits(uint32_t a, uint32_t b) {
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

template <int MR, int NJ, int WARPS, int STAGES>
__global__ void __launch_bounds__(WARPS * 32) w4a16_gemv_kernel(const bf16* __restrict__ A, int lda, const uint8_t* __restrict__ W,
                                                              const uint8_t* __restrict__ Ws, float ws2, float* __restrict__ Y, int ldy, int M, int N,
                                                              int K) {
    pdl_launch_dependents();
    constexpr int COLS = WARPS * NJ * 8, THREADS = WARPS * 32;
    using Sm = GvSmem<MR, COLS, STAGES>;
    extern __shared__ __align__(16) uint8_t gv_smem[];
    Sm& sm = *reinterpret_cast<Sm*>(gv_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int n0 = blockIdx.x * COLS;
    const int kc_n = K / GV_KC, KB = K / 2, KS = K / 16;
    for (int i = tid; i < 256; i += THREADS) {
        sm.lut[i] = bf2_bits(e2m1_value(i & 15), e2m1_value(i >> 4));
        const float v = e4m3f((uint8_t)i);
        sm.slut[i] = bf2_bits(v, v);
    }
    // A rows >= M stay zero in every stage.
    for (int i = tid; i < STAGES * (MR - M) * (GV_ALD / 8); i += THREADS) {
        const int stg = i / ((MR - M) * (GV_ALD / 8)), rem = i % ((MR - M) * (GV_ALD / 8));
        *reinterpret_cast<uint4*>(&sm.st[stg].a[(M + rem / (GV_ALD / 8)) * GV_ALD + (rem % (GV_ALD / 8)) * 8]) = make_uint4(0, 0, 0, 0);
    }
    auto load_w = [&](int stg, int kc) {
        auto& g = sm.st[stg];
        for (int i = tid; i < COLS * 9; i += THREADS) {
            const int c = i / 9, q = i % 9;
            const bool ok = n0 + c < N;
            const size_t row = (size_t)(ok ? n0 + c : 0);
            if (q < 8)
                cp_async16(&g.w[c * GV_WLD + q * 16], W + row * KB + kc * (GV_KC / 2) + q * 16, ok);
            else
                cp_async16(&g.s[c * 16], Ws + row * KS + kc * (GV_KC / 16), ok);
        }
    };
    auto load_a = [&](int stg, int kc) {
        auto& g = sm.st[stg];
        for (int i = tid; i < M * (GV_KC / 8); i += THREADS) {
            const int r = i / (GV_KC / 8), c = i % (GV_KC / 8);
            cp_async16(&g.a[r * GV_ALD + c * 8], A + (size_t)r * lda + kc * GV_KC + c * 8, true);
        }
    };
#pragma unroll
    for (int stg = 0; stg < STAGES - 1; ++stg)
        if (stg < kc_n) load_w(stg, stg);
    pdl_wait();
#pragma unroll
    for (int stg = 0; stg < STAGES - 1; ++stg) {
        if (stg < kc_n) load_a(stg, stg);
        cp_async_commit();
    }
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    for (int kc = 0; kc < kc_n; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int next = kc + STAGES - 1;
        if (next < kc_n) {
            load_w(next % STAGES, next);
            load_a(next % STAGES, next);
        }
        cp_async_commit();
        const auto& g = sm.st[kc % STAGES];
        uint4 sv[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) sv[j] = *reinterpret_cast<const uint4*>(&g.s[(warp * NJ * 8 + j * 8 + g8) * 16]);
#pragma unroll
        for (int s2 = 0; s2 < GV_KC / 32; ++s2) {
            uint4 wv[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j) wv[j] = *reinterpret_cast<const uint4*>(&g.w[(warp * NJ * 8 + j * 8 + g8) * GV_WLD + s2 * 16]);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int ks = 2 * s2 + hf;
                uint32_t a[4];
                if constexpr (MR == 16) {
                    ldmatrix_x4(a, &g.a[(lane & 15) * GV_ALD + ks * 16 + (lane >> 4) * 8]);
                } else {
                    uint32_t a2[2];
                    ldmatrix_x2(a2, &g.a[(lane & 7) * GV_ALD + ks * 16 + ((lane >> 3) & 1) * 8]);
                    a[0] = a2[0], a[1] = 0, a[2] = a2[1], a[3] = 0;
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const uint32_t sw = (&sv[j].x)[ks >> 2];
                    const uint32_t sc = sm.slut[(sw >> (8 * (ks & 3))) & 255];
                    const uint32_t w0 = hf ? wv[j].z : wv[j].x, w1 = hf ? wv[j].w : wv[j].y;
                    uint32_t b[2];
                    b[0] = hmul2_bits(sm.lut[(w0 >> (8 * t4)) & 255], sc);
                    b[1] = hmul2_bits(sm.lut[(w1 >> (8 * t4)) & 255], sc);
                    mma_bf16(acc[j], a, b);
                }
            }
        }
    }
    cp_async_wait<0>();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = g8 + h * 8;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int n = n0 + warp * NJ * 8 + j * 8 + 2 * t4;
            if (n < N) *reinterpret_cast<float2*>(Y + (size_t)r * ldy + n) = make_float2(__fmul_rn(acc[j][2 * h], ws2), __fmul_rn(acc[j][2 * h + 1], ws2));
        }
    }
}

// ---- W4A4 GEMV (up to 16 rows) ----------------------------------------------------------------------------------

// Y [M, N] = (A codes, scales) . (W codes, scales)^T * (alpha[row] * ws2) for M <= 16, the same k64 MMA chain per
// output as w4a4_kernel: bitwise the same results. CTA: WARPS warps of NJ n8-tiles (NJ even); k-chunks of 256 values
// (128 code bytes per row, 16-byte chunk c of row r at c ^ (r & 7)) staged by cp.async, STAGES deep; the weights of
// the first stages are requested before the PDL wait.
constexpr int G4_KC = 256, G4_RB = G4_KC / 2;

SQ_DEVICE int swz8(int r, int c) { return r * G4_RB + ((c ^ (r & 7)) << 4); }

template <int COLS, int STAGES>
struct G4Smem {
    struct Stage {
        __align__(16) uint8_t a[16 * G4_RB];
        __align__(16) uint8_t as[16 * 16];
        __align__(16) uint8_t b[COLS * G4_RB];
        __align__(16) uint8_t bs[COLS * 16];
    } st[STAGES];
};

template <int NJ, int WARPS, int STAGES, bool GLU = false>
__global__ void __launch_bounds__(WARPS * 32) w4a4_gemv_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ As,
                                                             const float* __restrict__ alpha, const uint8_t* __restrict__ W,
                                                             const uint8_t* __restrict__ Ws, float ws2, float* __restrict__ Y, int ldy, int M, int N,
                                                             int K, GluOut glu) {
    pdl_launch_dependents();
    static_assert(NJ % 2 == 0, "n8 tiles in pairs");
    static_assert(!GLU || NJ % 4 == 0, "GLU: whole 16-column blocks per warp");
    constexpr int COLS = WARPS * NJ * 8, THREADS = WARPS * 32;
    using Sm = G4Smem<COLS, STAGES>;
    extern __shared__ __align__(16) uint8_t g4_smem[];
    Sm& sm = *reinterpret_cast<Sm*>(g4_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * COLS;
    const int kc_n = K / G4_KC, KB = K / 2, KS = K / 16;
    for (int i = tid; i < STAGES * (16 - M) * 9; i += THREADS) {
        const int stg = i / ((16 - M) * 9), rem = i % ((16 - M) * 9), r = M + rem / 9, c = rem % 9;
        uint8_t* d = c < 8 ? &sm.st[stg].a[r * G4_RB + c * 16] : &sm.st[stg].as[r * 16];
        *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
    }
    auto load_w = [&](int stg, int kc) {
        auto& g = sm.st[stg];
        for (int i = tid; i < COLS * 9; i += THREADS) {
            const int c = i / 9, q = i % 9;
            const bool ok = n0 + c < N;
            const size_t row = (size_t)(ok ? (GLU ? glu_row(n0 + c, N / 2) : n0 + c) : 0);
            if (q < 8)
                cp_async16(&g.b[swz8(c, q)], W + row * KB + kc * G4_RB + q * 16, ok);
            else
                cp_async16(&g.bs[c * 16], Ws + row * KS + kc * (G4_KC / 16), ok);
        }
    };
    auto load_a = [&](int stg, int kc) {
        auto& g = sm.st[stg];
        for (int i = tid; i < M * 9; i += THREADS) {
            const int r = i / 9, q = i % 9;
            if (q < 8)
                cp_async16(&g.a[swz8(r, q)], A + (size_t)r * KB + kc * G4_RB + q * 16, true);
            else
                cp_async16(&g.as[r * 16], As + (size_t)r * KS + kc * (G4_KC / 16), true);
        }
    };
#pragma unroll
    for (int stg = 0; stg < STAGES - 1; ++stg)
        if (stg < kc_n) load_w(stg, stg);
    pdl_wait();
#pragma unroll
    for (int stg = 0; stg < STAGES - 1; ++stg) {
        if (stg < kc_n) load_a(stg, stg);
        cp_async_commit();
    }
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int ta = lane / 4 + (lane % 2) * 8, tb = lane / 4;
    for (int kc = 0; kc < kc_n; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int next = kc + STAGES - 1;
        if (next < kc_n) {
            load_w(next % STAGES, next);
            load_a(next % STAGES, next);
        }
        cp_async_commit();
        const auto& g = sm.st[kc % STAGES];
#pragma unroll
        for (int s = 0; s < G4_KC / 64; ++s) {
            uint32_t a[4], b[NJ][2], sb[NJ];
            ldmatrix_x4(a, &g.a[swz8(lane & 15, s * 2 + (lane >> 4))]);
            const uint32_t sa = *reinterpret_cast<const uint32_t*>(&g.as[ta * 16 + s * 4]);
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                uint32_t r4[4];
                const int r = warp * NJ * 8 + j * 8 + (lane & 7) + ((lane >> 4) << 3);
                ldmatrix_x4(r4, &g.b[swz8(r, s * 2 + ((lane >> 3) & 1))]);
                b[j][0] = r4[0], b[j][1] = r4[1], b[j + 1][0] = r4[2], b[j + 1][1] = r4[3];
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) sb[j] = *reinterpret_cast<const uint32_t*>(&g.bs[(warp * NJ * 8 + j * 8 + tb) * 16 + s * 4]);
#pragma unroll
            for (int j = 0; j < NJ; ++j) mma_fp4(acc[j], a, b[j], sa, sb[j]);
        }
    }
    cp_async_wait<0>();
    if constexpr (GLU) {
        glu_epilogue<NJ>(acc, 0, M, n0 + warp * NJ * 8, N / 2, alpha, ws2, glu);
        return;
    }
    const int g8 = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = g8 + h * 8;
        if (r >= M) continue;
        const float sc = __fmul_rn(__ldcg(alpha + r), ws2);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int n = n0 + warp * NJ * 8 + j * 8 + 2 * t4;
            if (n < N) *reinterpret_cast<float2*>(Y + (size_t)r * ldy + n) = make_float2(__fmul_rn(acc[j][2 * h], sc), __fmul_rn(acc[j][2 * h + 1], sc));
        }
    }
}

template <typename K>
cudaError_t smem_opt_in(K kernel, size_t bytes) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
}

}  // namespace

extern "C" {

cudaError_t quench6k_muse_embed(const int* tokens, int rows, const void* codes, const void* scales, float ws2, float eps, float* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(embed_kernel, dim3(rows), 512, 0, st, tokens, (const uint8_t*)codes, (const uint8_t*)scales, ws2, eps, out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_rmsnorm(const float* x, int ldx, int rows, int n, const float* gain, float eps, void* out, int ldo, float* out_f, int ldf,
                                  cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(rmsnorm_kernel, dim3(rows), 512, 0, st, x, ldx, n, gain, eps, (bf16*)out, ldo, out_f, ldf));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_norm_add(float* h, const float* y, int ldy, int rows, int n, const float* gain, float eps, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(norm_add_kernel, dim3(rows), 512, 0, st, h, y, ldy, n, gain, eps));
    SQ_RETURN_LAUNCH();
}

// Tile configuration: 0 automatic (by M), 1 small (16 rows), 2 large (128 rows). Every configuration gives the same
// bits; the choice is for speed (and for tests of that sameness).
cudaError_t quench6k_muse_w4a16_gemv(const void* a, int lda, const void* w, const void* ws, float ws2, float* y, int ldy, int m, int n, int k, int cfg,
                                     cudaStream_t st);

// QUENCH6K_MUSE_GEMV=0: steps of up to 16 rows on the 16-row tile GEMMs instead of the GEMV kernels (the same bits).
static bool muse_gemv_on() {
    static const bool on = [] {
        const char* e = getenv("QUENCH6K_MUSE_GEMV");
        return !(e && e[0] == '0');
    }();
    return on;
}

cudaError_t quench6k_muse_w4a16(const void* a, int lda, const void* w, const void* ws, float ws2, float* y, int ldy, int m, int n, int k, int cfg,
                                cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (k % W16_BK || lda % 8 || ldy % 2) return cudaErrorInvalidValue;
    if (cfg == 0 && m <= 16 && k % GV_KC == 0 && muse_gemv_on()) return quench6k_muse_w4a16_gemv(a, lda, w, ws, ws2, y, ldy, m, n, k, 0, st);
    if (cfg == 0) cfg = m <= 32 ? 1 : 2;
#define W16_LAUNCH(BM, BN, WM, WN, S)                                                                                                       \
    do {                                                                                                                                   \
        auto kern = w4a16_kernel<BM, BN, WM, WN, S>;                                                                                        \
        const size_t smem = sizeof(W16Smem<BM, BN, S>);                                                                                   \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                      \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const bf16*)a, lda, (const uint8_t*)w, (const uint8_t*)ws, ws2, y, ldy, m, n, k));                \
    } while (0)
    switch (cfg) {
        case 1: W16_LAUNCH(16, 64, 1, 4, 4); break;
        case 2: W16_LAUNCH(128, 128, 2, 4, 3); break;
        case 3: W16_LAUNCH(128, 128, 4, 2, 3); break;
        case 4: W16_LAUNCH(256, 128, 4, 2, 2); break;
        case 5: W16_LAUNCH(128, 256, 2, 4, 2); break;
        case 6: W16_LAUNCH(128, 64, 2, 2, 4); break;
        case 7: W16_LAUNCH(64, 128, 2, 4, 4); break;
        default: return cudaErrorInvalidValue;
    }
#undef W16_LAUNCH
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_quantize(const float* x, int ldx, int rows, int k, float s_in, void* codes, void* scales, float* alpha, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    if (k % 16 || ldx % 4) return cudaErrorInvalidValue;
    SQ_CHECK_LAUNCH(sq_launch(quantize_kernel, dim3(rows), 256, 0, st, x, ldx, k, s_in, (uint8_t*)codes, (uint8_t*)scales, alpha));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_w4a4_gemv(const void* a, const void* as, const float* alpha, const void* w, const void* ws, float ws2, float* y, int ldy, int m,
                                    int n, int k, int cfg, cudaStream_t st);

cudaError_t quench6k_muse_w4a4(const void* a, const void* as, const float* alpha, const void* w, const void* ws, float ws2, float* y, int ldy, int m,
                               int n, int k, int cfg, cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (k % W4_BK || ldy % 2) return cudaErrorInvalidValue;
    if (cfg == 0 && m <= 16 && k % G4_KC == 0 && muse_gemv_on()) return quench6k_muse_w4a4_gemv(a, as, alpha, w, ws, ws2, y, ldy, m, n, k, 0, st);
    if (cfg == 0) cfg = m <= 32 ? 1 : 8;
#define W4_LAUNCH(BM, BN, WM, WN, S)                                                                                                       \
    do {                                                                                                                                   \
        auto kern = w4a4_kernel<BM, BN, WM, WN, S>;                                                                                        \
        const size_t smem = S * sizeof(W4Stage<BM, BN>);                                                                                   \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                      \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const uint8_t*)a, (const uint8_t*)as, alpha, (const uint8_t*)w, (const uint8_t*)ws, ws2, y, ldy, m, n, k, GluOut{}));                \
    } while (0)
#define W4_LAUNCH2(BM, BN, WM, WN, S)                                                                                                       \
    do {                                                                                                                                   \
        auto kern = w4a4_kernel<BM, BN, WM, WN, S, false, 2>;                                                                                        \
        const size_t smem = S * sizeof(W4Stage<BM, BN>);                                                                                   \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                      \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const uint8_t*)a, (const uint8_t*)as, alpha, (const uint8_t*)w, (const uint8_t*)ws, ws2, y, ldy, m, n, k, GluOut{}));                \
    } while (0)
    switch (cfg) {
        case 1: W4_LAUNCH(16, 64, 1, 4, 4); break;
        case 2: W4_LAUNCH(128, 128, 2, 4, 3); break;
        case 3: W4_LAUNCH(128, 128, 2, 4, 4); break;
        case 4: W4_LAUNCH(256, 128, 4, 2, 3); break;
        case 5: W4_LAUNCH(128, 256, 2, 4, 3); break;
        case 6: W4_LAUNCH(256, 128, 4, 2, 2); break;
        case 7: W4_LAUNCH(128, 64, 2, 2, 4); break;
        case 8: W4_LAUNCH2(128, 128, 2, 4, 2); break;
        case 9: W4_LAUNCH2(128, 64, 2, 2, 3); break;
        default: return cudaErrorInvalidValue;
    }
#undef W4_LAUNCH
#undef W4_LAUNCH2
    SQ_RETURN_LAUNCH();
}

// The gate/up GEMM with the SwiGLU + static quantizer epilogue (see GluOut): w = [gate; up] (n = 2 ff rows), K = k.
cudaError_t quench6k_muse_w4a4_glu(const void* a, const void* as, const float* alpha, const void* w, const void* ws, float ws2, int m, int n, int k,
                                   float s_out, void* codes, void* scales, float* alpha_out, int cfg, cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (k % W4_BK || n % 128 || !(s_out > 0.0f)) return cudaErrorInvalidValue;
    const GluOut glu{(uint8_t*)codes, (uint8_t*)scales, alpha_out, s_out};
    if ((cfg == 0 && m <= 16 && k % G4_KC == 0 && muse_gemv_on()) || cfg == 9) {
        if (m > 16 || k % G4_KC) return cudaErrorInvalidValue;
        constexpr int NJ = 4, WARPS = 4, STAGES = 4, COLS = WARPS * NJ * 8;
        auto kern = w4a4_gemv_kernel<NJ, WARPS, STAGES, true>;
        const size_t smem = sizeof(G4Smem<COLS, STAGES>);
        static bool once = false;
        if (!once) {
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));
            once = true;
        }
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3(n / COLS), WARPS * 32, smem, st, (const uint8_t*)a, (const uint8_t*)as, alpha, (const uint8_t*)w,
                                  (const uint8_t*)ws, ws2, (float*)nullptr, 0, m, n, k, glu));
        SQ_RETURN_LAUNCH();
    }
#define GLU_LAUNCH(BM, BN, WM, WN, S)                                                                                                      \
    do {                                                                                                                                   \
        auto kern = w4a4_kernel<BM, BN, WM, WN, S, true>;                                                                                  \
        const size_t smem = S * sizeof(W4Stage<BM, BN>);                                                                                   \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                      \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const uint8_t*)a,             \
                                  (const uint8_t*)as, alpha, (const uint8_t*)w, (const uint8_t*)ws, ws2, (float*)nullptr, 0, m, n, k, glu)); \
    } while (0)
#define GLU_LAUNCH2(BM, BN, WM, WN, S)                                                                                                      \
    do {                                                                                                                                   \
        auto kern = w4a4_kernel<BM, BN, WM, WN, S, true, 2>;                                                                                  \
        const size_t smem = S * sizeof(W4Stage<BM, BN>);                                                                                   \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                      \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const uint8_t*)a,             \
                                  (const uint8_t*)as, alpha, (const uint8_t*)w, (const uint8_t*)ws, ws2, (float*)nullptr, 0, m, n, k, glu)); \
    } while (0)
    if (cfg == 0) cfg = m <= 32 ? 1 : 6;
    switch (cfg) {
        case 1: GLU_LAUNCH(16, 128, 1, 4, 4); break;
        case 2: GLU_LAUNCH(128, 128, 2, 4, 3); break;
        case 3: GLU_LAUNCH(128, 128, 2, 4, 4); break;
        case 4: GLU_LAUNCH(256, 128, 4, 2, 3); break;
        case 5: GLU_LAUNCH(128, 256, 2, 4, 3); break;
        case 6: GLU_LAUNCH2(128, 128, 2, 4, 2); break;
        default: return cudaErrorInvalidValue;
    }
#undef GLU_LAUNCH
#undef GLU_LAUNCH2
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_swiglu(const float* gu, int rows, int ff, float* out_f, void* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    const size_t n = (size_t)rows * ff;
    const int blocks = (int)std::min<size_t>((n + 255) / 256, 4096);
    SQ_CHECK_LAUNCH(sq_launch(swiglu_kernel, dim3(blocks), 256, 0, st, gu, rows, ff, out_f, (bf16*)out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_softcap(float* x, int rows, int n, int ld, float mult, float cap, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    const size_t total = (size_t)rows * n;
    const int blocks = (int)std::min<size_t>((total + 255) / 256, 8192);
    SQ_CHECK_LAUNCH(sq_launch(softcap_kernel, dim3(blocks), 256, 0, st, x, rows, n, ld, mult, cap));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_rope_table(int pos0, const int* rpos, int rows, double theta, float* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(rope_table_kernel, dim3((rows * ROPE_HALF + 255) / 256), 256, 0, st, pos0, rpos, rows, theta, (float2*)out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_attn_prep(const float* qkvg, int ld, int rows, int pos0, const int* rpos, const int* rseq, const unsigned long long* caches,
                                    void* cache, int ring, void* kv_step, const float* rope, float eps, float q_scale, void* q, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    const RowMap map{pos0, rpos, rseq, caches, (bf16*)cache, ring, (bf16*)kv_step};
    SQ_CHECK_LAUNCH(sq_launch(attn_prep_kernel, dim3(rows, QH + KVH), HD, 0, st, qkvg, ld, map, (const float2*)rope, eps, q_scale, (bf16*)q));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_ring_store(const void* kv_step, int rows, int pos0, int ring, void* cache, cudaStream_t st) {
    if (rows == 0 || ring == 0) return cudaSuccess;
    const int n = std::min(rows, ring) * (KV_ROW / 8);
    SQ_CHECK_LAUNCH(sq_launch(ring_store_kernel, dim3(std::min((n + 255) / 256, 1024)), 256, 0, st, (const bf16*)kv_step, rows, pos0, ring, (bf16*)cache));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_attention(const void* q, const float* gate, int ldg, int rows, int pos0, const void* cache, int ring, int window,
                                    const void* kv_step, void* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    // Rows per CTA (QUENCH6K_MUSE_ATT_ROWS=4|8; the same bits).
    static const int per = [] {
        const char* e = getenv("QUENCH6K_MUSE_ATT_ROWS");
        return e && atoi(e) == 4 ? 4 : 8;
    }();
    const size_t smem = 2 * sizeof(AttnTile);
#define AT_LAUNCH(R)                                                                                                                          \
    do {                                                                                                                                      \
        static bool once = false;                                                                                                             \
        if (!once) {                                                                                                                          \
            SQ_CHECK_LAUNCH(smem_opt_in(attention_kernel<R>, smem));                                                                          \
            once = true;                                                                                                                      \
        }                                                                                                                                     \
        SQ_CHECK_LAUNCH(sq_launch(attention_kernel<R>, dim3((rows + R - 1) / R, KVH), R * 32, smem, st, (const bf16*)q, gate, ldg, rows, pos0,  \
                                  (const bf16*)cache, ring, window, (const bf16*)kv_step, at_group(window), (bf16*)out));                     \
    } while (0)
    if (per == 4 || rows <= 4)
        AT_LAUNCH(4);
    else
        AT_LAUNCH(8);
#undef AT_LAUNCH
    SQ_RETURN_LAUNCH();
}

// Bytes of the decode attention's partials for `rows` rows of up to `gmax` groups.
size_t quench6k_muse_attn_part_bytes(int rows, int gmax) { return (size_t)rows * KVH * gmax * sizeof(AttnPart); }

// Groups of a row's keys at most (window > 0: the window's; else for positions up to max_pos).
int quench6k_muse_attn_groups(int window, int max_pos) {
    const int group = at_group(window);
    if (window > 0) return (window - 1 + group - 1) / group + 1;
    return max_pos / group + 1;
}

cudaError_t quench6k_muse_attn_decode(const void* q, const float* gate, int ldg, int rows, const int* rpos, const int* rseq, const unsigned long long* caches,
                                      int ring, int window, int gmax, void* part, void* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    static bool once = false;
    if (!once) {
        SQ_CHECK_LAUNCH(smem_opt_in(attn_decode_kernel, sizeof(AttnDecSmem)));
        once = true;
    }
    const RowMap map{0, rpos, rseq, caches, nullptr, ring, nullptr};
    const int group = at_group(window);
    SQ_CHECK_LAUNCH(sq_launch(attn_decode_kernel, dim3(gmax, KVH, rows), AD_WARPS * 32, sizeof(AttnDecSmem), st, (const bf16*)q, map, window, group, gmax,
                              (AttnPart*)part));
    SQ_CHECK_LAUNCH(sq_launch(attn_combine_kernel, dim3(rows, KVH), 256, 0, st, (const AttnPart*)part, map, window, group, gmax, gate, ldg, (bf16*)out));
    SQ_RETURN_LAUNCH();
}

// attn_decode's partials and output with the key / value tiles shared by up to rpc (2 or 4) consecutive rows of a
// sequence (the same bits).
cudaError_t quench6k_muse_attn_verify(const void* q, const float* gate, int ldg, int rows, const int* rpos, const int* rseq, const unsigned long long* caches,
                                      int ring, int window, int gmax, int rpc, void* part, void* out, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    const RowMap map{0, rpos, rseq, caches, nullptr, ring, nullptr};
    const int group = at_group(window);
#define AV_LAUNCH(R)                                                                                                                       \
    do {                                                                                                                                   \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(attn_verify_kernel<R>, sizeof(AttnVerSmem<R>)));                                                   \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(attn_verify_kernel<R>, dim3(gmax + 1, KVH, rows), AD_WARPS * 32, sizeof(AttnVerSmem<R>), st, (const bf16*)q, map, \
                                  rows, window, group, gmax, (AttnPart*)part));                                                           \
    } while (0)
    switch (rpc) {
        case 2: AV_LAUNCH(2); break;
        case 4: AV_LAUNCH(4); break;
        default: return cudaErrorInvalidValue;
    }
#undef AV_LAUNCH
    SQ_CHECK_LAUNCH(sq_launch(attn_combine_kernel, dim3(rows, KVH), 256, 0, st, (const AttnPart*)part, map, window, group, gmax, gate, ldg, (bf16*)out));
    SQ_RETURN_LAUNCH();
}

// W4A16 for up to 16 rows (the GEMV kernels; the same bits as quench6k_muse_w4a16). cfg: 0 automatic, else a
// variant number for benches.
cudaError_t quench6k_muse_w4a16_gemv(const void* a, int lda, const void* w, const void* ws, float ws2, float* y, int ldy, int m, int n, int k, int cfg,
                                     cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (m > 16 || k % GV_KC || lda % 8 || ldy % 2) return cudaErrorInvalidValue;
#define GV_LAUNCH(MR, NJ, WARPS, STAGES)                                                                                                  \
    do {                                                                                                                                  \
        auto kern = w4a16_gemv_kernel<MR, NJ, WARPS, STAGES>;                                                                             \
        const size_t smem = sizeof(GvSmem<MR, WARPS * NJ * 8, STAGES>);                                                                   \
        static bool once = false;                                                                                                         \
        if (!once) {                                                                                                                      \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                     \
            once = true;                                                                                                                  \
        }                                                                                                                                 \
        constexpr int COLS = WARPS * NJ * 8;                                                                                              \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((n + COLS - 1) / COLS), WARPS * 32, smem, st, (const bf16*)a, lda, (const uint8_t*)w,        \
                                  (const uint8_t*)ws, ws2, y, ldy, m, n, k));                                                             \
    } while (0)
    // Wide matrices with 9-16 rows: 128 columns per CTA (each CTA's A chunk feeds 4x the weights).
    if (cfg == 0) cfg = m <= 8 ? 1 : n >= 16384 ? 8 : 4;
    switch (cfg) {
        case 1: GV_LAUNCH(8, 1, 4, 4); break;
        case 2: GV_LAUNCH(8, 2, 4, 4); break;
        case 3: GV_LAUNCH(8, 1, 4, 6); break;
        case 4: GV_LAUNCH(16, 1, 4, 4); break;
        case 5: GV_LAUNCH(16, 2, 4, 3); break;
        case 6: GV_LAUNCH(8, 1, 8, 4); break;
        case 7: GV_LAUNCH(16, 2, 8, 3); break;
        case 8: GV_LAUNCH(16, 4, 4, 3); break;
        case 9: GV_LAUNCH(16, 2, 4, 4); break;
        default: return cudaErrorInvalidValue;
    }
#undef GV_LAUNCH
    SQ_RETURN_LAUNCH();
}

// W4A4 for up to 16 rows on the GEMV kernels (the same bits as quench6k_muse_w4a4); cfg 0 automatic.
cudaError_t quench6k_muse_w4a4_gemv(const void* a, const void* as, const float* alpha, const void* w, const void* ws, float ws2, float* y, int ldy, int m,
                                    int n, int k, int cfg, cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (m > 16 || k % G4_KC || ldy % 2) return cudaErrorInvalidValue;
#define G4_LAUNCH(NJ, WARPS, STAGES)                                                                                                         \
    do {                                                                                                                                     \
        auto kern = w4a4_gemv_kernel<NJ, WARPS, STAGES>;                                                                                     \
        const size_t smem = sizeof(G4Smem<WARPS * NJ * 8, STAGES>);                                                                          \
        static bool once = false;                                                                                                            \
        if (!once) {                                                                                                                         \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                        \
            once = true;                                                                                                                     \
        }                                                                                                                                    \
        constexpr int COLS = WARPS * NJ * 8;                                                                                                 \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((n + COLS - 1) / COLS), WARPS * 32, smem, st, (const uint8_t*)a, (const uint8_t*)as, alpha,     \
                                  (const uint8_t*)w, (const uint8_t*)ws, ws2, y, ldy, m, n, k, GluOut{}));                                   \
    } while (0)
    if (cfg == 0) cfg = 1;
    switch (cfg) {
        case 1: G4_LAUNCH(2, 4, 4); break;
        case 2: G4_LAUNCH(2, 4, 6); break;
        case 3: G4_LAUNCH(2, 2, 6); break;
        case 4: G4_LAUNCH(4, 4, 4); break;
        default: return cudaErrorInvalidValue;
    }
#undef G4_LAUNCH
    SQ_RETURN_LAUNCH();
}

// glu: the rows in the GLU order (n = 2 ff: [gate; up]).
cudaError_t quench6k_muse_nvfp4_to_bf16(const void* w, const void* ws, int n, int k, int glu, void* out, cudaStream_t st) {
    if (k % 16 || (glu && n % 16)) return cudaErrorInvalidValue;
    const size_t blocks = (size_t)n * k / 16;
    const int grid = (int)std::min<size_t>((blocks + 255) / 256, 188 * 16);
    SQ_CHECK_LAUNCH(sq_launch(nvfp4_to_bf16_kernel, dim3(grid), 256, 0, st, (const uint8_t*)w, (const uint8_t*)ws, blocks, k / 16, glu ? n / 2 : 0,
                              (bf16*)out));
    SQ_RETURN_LAUNCH();
}

// The gate/up GEMM on BF16 weights in the GLU order (quench6k_muse_nvfp4_to_bf16 with glu) with the SwiGLU
// epilogue: out BF16 [m, n / 2] (row stride ldo), the bits of quench6k_muse_w4a16 + quench6k_muse_swiglu.
cudaError_t quench6k_muse_bf16_glu(const void* a, int lda, const void* wb, float ws2, void* out, int ldo, int m, int n, int k, cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (k % GB_BK || lda % 8 || ldo % 2 || n % 128) return cudaErrorInvalidValue;
    constexpr int BM = 128, BN = 128, WM = 2, WN = 4, S = 3;
    auto kern = bf16_gemm_kernel<BM, BN, WM, WN, S, 2, true>;
    const size_t smem = (size_t)S * (BM + BN) * GB_BK * 2;
    static bool once = false;
    if (!once) {
        SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));
        once = true;
    }
    SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, n / BN), WM * WN * 32, smem, st, (const bf16*)a, lda, (const bf16*)wb, ws2, (float*)out,
                              ldo, m, n, k));
    SQ_RETURN_LAUNCH();
}

// Y = (A . Wb^T) * ws2 with BF16 weights Wb [n, k] (from quench6k_muse_nvfp4_to_bf16): the bits of quench6k_muse_w4a16.
cudaError_t quench6k_muse_bf16_gemm(const void* a, int lda, const void* wb, float ws2, float* y, int ldy, int m, int n, int k, int cfg, cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (k % GB_BK || lda % 8 || ldy % 2) return cudaErrorInvalidValue;
#define GB_LAUNCH(BM, BN, WM, WN, S, MINB)                                                                                                  \
    do {                                                                                                                                   \
        auto kern = bf16_gemm_kernel<BM, BN, WM, WN, S, MINB>;                                                                             \
        const size_t smem = (size_t)S * (BM + BN) * GB_BK * 2;                                                                             \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                      \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const bf16*)a, lda,          \
                                  (const bf16*)wb, ws2, y, ldy, m, n, k));                                                                 \
    } while (0)
    if (cfg == 0) cfg = 1;
    switch (cfg) {
        case 1: GB_LAUNCH(128, 128, 2, 4, 3, 2); break;
        case 2: GB_LAUNCH(128, 128, 2, 4, 4, 1); break;
        case 3: GB_LAUNCH(256, 128, 4, 2, 3, 1); break;
        case 4: GB_LAUNCH(128, 256, 2, 4, 3, 1); break;
        case 5: GB_LAUNCH(128, 128, 2, 4, 5, 1); break;
        default: return cudaErrorInvalidValue;
    }
#undef GB_LAUNCH
    SQ_RETURN_LAUNCH();
}

// The fused norms (norm_fused_kernel): y == nullptr: no residual add; codes == nullptr: BF16 out.
cudaError_t quench6k_muse_norm_fused(float* h, const float* y, int ldy, const float* post_gain, float post_eps, const float* gain, float eps, int rows,
                                     int n, void* out, int ldo, float s_in, void* codes, void* scales, float* alpha, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    if (n % 16) return cudaErrorInvalidValue;
    const size_t smem = (size_t)n * 4;
#define NF_LAUNCH(ADD, QUANT)                                                                                                               \
    do {                                                                                                                                   \
        auto kern = norm_fused_kernel<ADD, QUANT>;                                                                                         \
        static bool once = false;                                                                                                          \
        if (!once) {                                                                                                                       \
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));                                                                                      \
            once = true;                                                                                                                   \
        }                                                                                                                                  \
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3(rows), NF_THREADS, smem, st, h, y, ldy, post_gain, post_eps, gain, eps, n, (bf16*)out, ldo,    \
                                  s_in, (uint8_t*)codes, (uint8_t*)scales, alpha));                                                         \
    } while (0)
    if (y && codes)
        NF_LAUNCH(true, true);
    else if (y)
        NF_LAUNCH(true, false);
    else if (codes)
        NF_LAUNCH(false, true);
    else
        NF_LAUNCH(false, false);
#undef NF_LAUNCH
    SQ_RETURN_LAUNCH();
}

}  // extern "C"
