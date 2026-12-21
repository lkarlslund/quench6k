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
// in order. The same per-row arithmetic for any number of rows in a launch.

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
        const float sbf = fminf(__fmul_rn(g, __fmul_rn(am, 1.0f / 6.0f)), 448.0f);
        const uint8_t sc = __nv_fp8_e4m3(sbf).__x;
        const float sb = e4m3f(sc);
        uint2 packed = make_uint2(0, 0);
        if (sb > 0.0f) {
            const float inv = __frcp_rn(__fmul_rn(sb, al));
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float q = fminf(fmaxf(__fmul_rn(v[i], inv), -6.0f), 6.0f);
                const uint32_t c = e2m1_code(q);
                if (i < 8)
                    packed.x |= c << (4 * i);
                else
                    packed.y |= c << (4 * (i - 8));
            }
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

template <int BM, int BN, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(WM* WN * 32) w4a4_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ As,
                                                         const float* __restrict__ alpha, const uint8_t* __restrict__ W,
                                                         const uint8_t* __restrict__ Ws, float ws2, float* __restrict__ Y, int ldy, int M, int N,
                                                         int K) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / WM, TN = BN / WN, MI = TM / 16, NJ = TN / 8;
    static_assert(MI >= 1 && NJ >= 2 && NJ % 2 == 0, "warp tile");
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
            cp_async16(&g.b[swz4(r, c)], W + (size_t)(ok ? n0 + r : 0) * KB + kt * W4_RB + c * 16, ok);
        }
        for (int r = tid; r < BM; r += THREADS) {
            const bool ok = m0 + r < M;
            cp_async8(&g.as[r * 8], As + (size_t)(ok ? m0 + r : 0) * KS + kt * 8, ok);
        }
        for (int r = tid; r < BN; r += THREADS) {
            const bool ok = n0 + r < N;
            cp_async8(&g.bs[r * 8], Ws + (size_t)(ok ? n0 + r : 0) * KS + kt * 8, ok);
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
        const float a = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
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
constexpr int AT_TILE = 64, AT_GROUP = 1024, AT_KLD = HD + 8, AT_WARPS = 4;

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
#pragma unroll
    for (int nt = 0; nt < AT_TILE / 8; ++nt)
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            const bf16* kp = &sm.k[(nt * 8 + g8) * AT_KLD + kk * 16 + t4 * 2];
            const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(kp), *reinterpret_cast<const uint32_t*>(kp + 8)};
            mma_bf16(sc[nt], qa[kk], b);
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

struct AttnSmem {
    AttnTile tile;
    float total[AT_WARPS][HD / 8 * 4][32];
};

// Grid (ceil(rows / 4), KVH), 4 warps; warp w = row 4 blockIdx.x + w (position pos0 + row) over its 16 query
// heads of KV head blockIdx.y and all 128 dims. The CTA's rows share the key tiles (the union of their key
// ranges); each row uses only its own keys [lo, pos] and folds its groups as they end (running total in shared
// memory). out = bf16(o * sigmoid(gate)).
__global__ void __launch_bounds__(AT_WARPS * 32) attention_kernel(const bf16* __restrict__ qin, const float* __restrict__ gate, int ldg, int rows,
                                                                  int pos0, const bf16* __restrict__ cache, int ring, int window,
                                                                  const bf16* __restrict__ kv_step, bf16* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ __align__(16) unsigned char at_smem[];
    AttnSmem& sm = *reinterpret_cast<AttnSmem*>(at_smem);
    const int g = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
    const int r0 = blockIdx.x * AT_WARPS, r = r0 + warp;
    const int n_rows = min(AT_WARPS, rows - r0);
    const bool active = warp < n_rows;
    const int pos = pos0 + r;
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    // The CTA's key range.
    const int c_hi = pos0 + r0 + n_rows - 1;
    const int c_lo = window > 0 ? max(0, pos0 + r0 - window + 1) : 0;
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
    float (*tot)[32] = sm.total[warp];
    bool have_total = false;
    int cur_group = -1;
    const int t_first = c_lo / AT_TILE, t_last = c_hi / AT_TILE;
    const int my_first = lo / AT_TILE, my_last = pos / AT_TILE;
    for (int t = t_first; t <= t_last; ++t) {
        const int j0 = t * AT_TILE;
        __syncthreads();
        // Keys of the tile within the CTA's range (others zero).
        for (int i = threadIdx.x; i < AT_TILE * (HD / 8) * 2; i += AT_WARPS * 32) {
            const int part = i / (AT_TILE * HD / 8), rem = i % (AT_TILE * HD / 8), kr = rem / (HD / 8), c = (rem % (HD / 8)) * 8;
            const int j = j0 + kr;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (j >= c_lo && j <= c_hi) {
                const bf16* slot = kv_step && j >= pos0 ? kv_step + (size_t)(j - pos0) * KV_ROW : cache + (size_t)(ring ? j % ring : j) * KV_ROW;
                val = __ldcg(reinterpret_cast<const uint4*>(slot + (part ? KVH * HD : 0) + g * HD + c));
            }
            *reinterpret_cast<uint4*>((part ? sm.tile.v : sm.tile.k) + kr * AT_KLD + c) = val;
        }
        __syncthreads();
        if (!active || t < my_first || t > my_last) continue;
        const int grp = j0 / AT_GROUP;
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
                        for (int c = 2 * h; c < 2 * h + 2; ++c) {
                            float& tv = tot[dn * 4 + c][lane];
                            tv = have_total ? fold_acc(tv, st.acc[dn][c], a, b) : st.acc[dn][c];
                        }
                }
                have_total = true;
            }
            st.reset();
            cur_group = grp;
        }
        attn_tile(sm.tile, qa, j0, lo, pos, st);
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
                const float at = have_total ? fold_acc(tot[dn * 4 + c][lane], st.acc[dn][c], a, b) : st.acc[dn][c];
                const int head = g * QPK + g8 + 8 * h, d = dn * 8 + t4 * 2 + (c & 1);
                const float gv = grow[head * HD + d];
                const float sg = __frcp_rn(__fadd_rn(1.0f, expf(-gv)));
                out[(size_t)r * QW + head * HD + d] = f2bf(__fmul_rn(__fdiv_rn(at, lt[h]), sg));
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
cudaError_t quench6k_muse_w4a16(const void* a, int lda, const void* w, const void* ws, float ws2, float* y, int ldy, int m, int n, int k, int cfg,
                                cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (k % W16_BK || lda % 8 || ldy % 2) return cudaErrorInvalidValue;
    if (cfg == 0) cfg = m <= 32 ? 1 : 2;
    if (cfg == 1) {
        constexpr int BM = 16, BN = 64, WM = 1, WN = 4, S = 4;
        auto kern = w4a16_kernel<BM, BN, WM, WN, S>;
        const size_t smem = sizeof(W16Smem<BM, BN, S>);
        static bool once = false;
        if (!once) {
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));
            once = true;
        }
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const bf16*)a, lda, (const uint8_t*)w,
                                  (const uint8_t*)ws, ws2, y, ldy, m, n, k));
    } else {
        constexpr int BM = 128, BN = 128, WM = 2, WN = 4, S = 3;
        auto kern = w4a16_kernel<BM, BN, WM, WN, S>;
        const size_t smem = sizeof(W16Smem<BM, BN, S>);
        static bool once = false;
        if (!once) {
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));
            once = true;
        }
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const bf16*)a, lda, (const uint8_t*)w,
                                  (const uint8_t*)ws, ws2, y, ldy, m, n, k));
    }
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_quantize(const float* x, int ldx, int rows, int k, float s_in, void* codes, void* scales, float* alpha, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    if (k % 16 || ldx % 4) return cudaErrorInvalidValue;
    SQ_CHECK_LAUNCH(sq_launch(quantize_kernel, dim3(rows), 256, 0, st, x, ldx, k, s_in, (uint8_t*)codes, (uint8_t*)scales, alpha));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_muse_w4a4(const void* a, const void* as, const float* alpha, const void* w, const void* ws, float ws2, float* y, int ldy, int m,
                               int n, int k, int cfg, cudaStream_t st) {
    if (m == 0) return cudaSuccess;
    if (k % W4_BK || ldy % 2) return cudaErrorInvalidValue;
    if (cfg == 0) cfg = m <= 32 ? 1 : 2;
    if (cfg == 1) {
        constexpr int BM = 16, BN = 64, WM = 1, WN = 4, S = 4;
        auto kern = w4a4_kernel<BM, BN, WM, WN, S>;
        const size_t smem = S * sizeof(W4Stage<BM, BN>);
        static bool once = false;
        if (!once) {
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));
            once = true;
        }
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const uint8_t*)a, (const uint8_t*)as,
                                  alpha, (const uint8_t*)w, (const uint8_t*)ws, ws2, y, ldy, m, n, k));
    } else {
        constexpr int BM = 128, BN = 128, WM = 2, WN = 4, S = 3;
        auto kern = w4a4_kernel<BM, BN, WM, WN, S>;
        const size_t smem = S * sizeof(W4Stage<BM, BN>);
        static bool once = false;
        if (!once) {
            SQ_CHECK_LAUNCH(smem_opt_in(kern, smem));
            once = true;
        }
        SQ_CHECK_LAUNCH(sq_launch(kern, dim3((m + BM - 1) / BM, (n + BN - 1) / BN), WM * WN * 32, smem, st, (const uint8_t*)a, (const uint8_t*)as,
                                  alpha, (const uint8_t*)w, (const uint8_t*)ws, ws2, y, ldy, m, n, k));
    }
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
    static bool once = false;
    if (!once) {
        SQ_CHECK_LAUNCH(smem_opt_in(attention_kernel, sizeof(AttnSmem)));
        once = true;
    }
    SQ_CHECK_LAUNCH(sq_launch(attention_kernel, dim3((rows + AT_WARPS - 1) / AT_WARPS, KVH), AT_WARPS * 32, sizeof(AttnSmem), st, (const bf16*)q,
                              gate, ldg, rows, pos0, (const bf16*)cache, ring, window, (const bf16*)kv_step, (bf16*)out));
    SQ_RETURN_LAUNCH();
}

}  // extern "C"
