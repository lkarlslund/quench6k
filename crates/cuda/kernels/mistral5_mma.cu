// Mistral 5 Nano prefill kernels on the block-scaled tensor cores (mma.sync kind::mxf8f6f4, FP32 accumulation):
// - mx8q: dynamic MXFP8 of FP32 rows as codes (E4M3) + E8M0 exponents, the values of mxfp8_rows in mistral5.cu
//   (scale = the power of two >= amax / 448 per 32 values, E4M3 round-to-nearest-even, saturating);
// - the routed experts as a grouped GEMM over the MoE plan: MXFP8 activations x the stored MXFP4 weights with
//   their E8M0 scales (W4A8, the operands of the FP32 kernels in mistral5.cu, summed by the tensor cores).
//
// A row's result depends only on its own inputs (the tensor cores sum each output over k in a fixed order),
// so the bits do not depend on the chunk or on which rows share a tile.

#include <cuda_fp8.h>

#include <cstdlib>
#include <type_traits>

#include "common.cuh"
#include "mma.cuh"

namespace {

constexpr int NE = 512;

SQ_DEVICE float pow2_ceil_q(float x) {
    if (!(x > 0.0f)) return 0.0f;
    return __uint_as_float((__float_as_uint(x) + 0x7FFFFFu) & 0x7F800000u);
}

// MXFP8 code bytes of 4 values (scaled by inv), little-endian in one word.
SQ_DEVICE uint32_t e4m3x4(float a, float b, float c, float d, float inv) {
    const uint32_t q0 = __nv_cvt_float_to_fp8(a * inv, __NV_SATFINITE, __NV_E4M3), q1 = __nv_cvt_float_to_fp8(b * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t q2 = __nv_cvt_float_to_fp8(c * inv, __NV_SATFINITE, __NV_E4M3), q3 = __nv_cvt_float_to_fp8(d * inv, __NV_SATFINITE, __NV_E4M3);
    return q0 | q1 << 8 | q2 << 16 | q3 << 24;
}

// FP32 x [rows, n] (row stride ldx) -> E4M3 codes [rows, n] (stride ldc) and E8M0 exponents [rows, n / 32]
// (stride lde). Eight threads per group of 32 (four values each).
__global__ void __launch_bounds__(256) mx8q_kernel(const float* __restrict__ x, int ldx, int rows, int n, uint8_t* codes, int ldc,
                                                   uint8_t* exps, int lde) {
    pdl_wait();
    pdl_launch_dependents();
    const int groups = n / 32;
    const long g = ((long)blockIdx.x * 256 + threadIdx.x) >> 3;
    const int sub = threadIdx.x & 7;
    const bool ok = g < (long)rows * groups;
    const int r = ok ? (int)(g / groups) : 0, c = ok ? (int)(g % groups) * 32 + sub * 4 : 0;
    const float4 v = ok ? __ldcg(reinterpret_cast<const float4*>(x + (size_t)r * ldx + c)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (!ok) return;
    const float s = pow2_ceil_q(amax / 448.0f);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    *reinterpret_cast<uint32_t*>(codes + (size_t)r * ldc + c) = e4m3x4(v.x, v.y, v.z, v.w, inv);
    if (sub == 0) exps[(size_t)r * lde + c / 32] = (uint8_t)(__float_as_uint(s) >> 23);
}

// ---- Routed experts ----------------------------------------------------------------------------------------
//
// The plan (mistral5.cu, moe_plan_*): [NE + 1] count of active experts, [NE + 2 + j] expert of active slot j,
// [2 NE + 2 + 2 j] (first pair, pairs). em_tiles_kernel turns it into a list of (expert, first pair, pairs) tiles of
// up to BM pairs: tiles[0] = the count, then one int4 per tile.
//
// expert_mma_kernel<MODE, BM, BN, PARTIAL>: block = one tile x BN rows of the weight (N), BN / 32 warps, each all BM rows x 32
// columns (MI m16 x 4 n8 accumulators). k tiles of 128 (EM_ST cp.async stages): A codes [BM][128] (16-byte chunk c
// of row r at c ^ ((r & 3) << 1)), W FP4 [BN][64] (chunk c of row r at c ^ ((r >> 1) & 3)), W scales (4 per row).
// The activation scales of the whole K are staged once (__ldcg: they are rewritten every layer).
//
// MMA k order: within each 32-value block, lane quad q's fragment registers hold the logical k 8q .. 8q + 3
// (a0 / b0) and 8q + 4 .. 8q + 7 (a2 / b1), the same permutation for A and B: one 8-byte A load and one 4-byte
// (8 x E2M1) W load per fragment. E2M1 values go in bits 5..2 of their byte.
//
// MODE 0 (fc1): x rows by pair_tok (token rows); y = relu(c tanh(BF16(acc) / c))^2, then MXFP8 per 32 columns
// (each warp's 32 columns are one group) -> codes [pairs, N] + exponents [pairs, N / 32] for fc2.
// MODE 1 (fc2): x rows = pairs; y FP32 [pairs, N] (ldy).
constexpr int EM_BK = 128, EM_ST = 3;

SQ_DEVICE uint32_t lds32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// 8 E2M1 codes (one word, element 0 in the low nibble) -> two words of byte containers (value in bits 5..2).
SQ_DEVICE void fp4x8_containers(uint32_t w, uint32_t& b0, uint32_t& b1) {
    const uint32_t ev = w & 0x0F0F0F0Fu, od = (w >> 4) & 0x0F0F0F0Fu;
    b0 = __byte_perm(ev, od, 0x5140) << 2;
    b1 = __byte_perm(ev, od, 0x7362) << 2;
}

// One 32-value block: with PARTIAL, its scaled products are summed from zero by the tensor core and the partial
// joins the FP32 sum c with one round-to-nearest add (the cross-block sum in ascending k, in FP32); otherwise
// the tensor core accumulates into c.
template <int S, bool PARTIAL>
SQ_DEVICE void mma_e4m3_e2m1(float* c, const uint32_t* a, const uint32_t* b, uint32_t sa, uint32_t sb) {
    if constexpr (PARTIAL) {
        float d[4];
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%13,%13,%13,%13}, %10, {%12, 0}, %11, {%12, 0};\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(S), "f"(0.0f));
#pragma unroll
        for (int v = 0; v < 4; ++v) c[v] = __fadd_rn(c[v], d[v]);
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(S));
    }
}

template <int BM>
__global__ void __launch_bounds__(512) em_tiles_kernel(const int* plan, int* tiles) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ int nt[NE];
    const int j = threadIdx.x, count = __ldcg(plan + NE + 1);
    const int p0 = j < count ? __ldcg(plan + 2 * NE + 2 + 2 * j) : 0, np = j < count ? __ldcg(plan + 2 * NE + 3 + 2 * j) : 0;
    const int e = j < count ? __ldcg(plan + NE + 2 + j) : 0, mine = (np + BM - 1) / BM;
    // Exclusive scan of the tile counts (Hillis-Steele in shared memory; integers, exact).
    nt[j] = mine;
    __syncthreads();
    for (int o = 1; o < NE; o <<= 1) {
        const int v = j >= o ? nt[j - o] : 0;
        __syncthreads();
        nt[j] += v;
        __syncthreads();
    }
    const int t0 = nt[j] - mine;
    if (j == NE - 1) tiles[0] = nt[j];
    for (int i = 0; i < mine; ++i)
        reinterpret_cast<int4*>(tiles)[1 + t0 + i] = make_int4(e, p0 + i * BM, min(BM, np - i * BM), 0);
}

template <int BM, int BN>
struct EmCfg {
    static constexpr int MI = BM / 16, WARPS = BN / 32, T = WARPS * 32;
    static constexpr int A_BYTES = BM * EM_BK, B_BYTES = BN * EM_BK / 2, STAGE = A_BYTES + B_BYTES + BN * 4;
    static size_t smem(int K) { return (size_t)EM_ST * STAGE + (size_t)BM * (K / EM_BK) * 4 + BM * 4; }
};

template <int MODE, int BM, int BN, bool PARTIAL>
__global__ void __launch_bounds__(EmCfg<BM, BN>::T) expert_mma_kernel(const uint8_t* xc, const uint8_t* xe, const int* pair_tok,
                                                                      const int* tiles, const uint8_t* __restrict__ wc,
                                                                      const uint8_t* __restrict__ ws, int N, int K, float clamp_c,
                                                                      float* y, int ldy, uint8_t* yc, uint8_t* ye) {
    using C = EmCfg<BM, BN>;
    constexpr int MI = C::MI, T = C::T;
    pdl_wait();
    pdl_launch_dependents();
    extern __shared__ __align__(16) uint8_t em_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, q = lane & 3;
    const int4 tile = blockIdx.y < (unsigned)__ldcg(tiles) ? __ldcg(reinterpret_cast<const int4*>(tiles) + 1 + blockIdx.y) : make_int4(-1, 0, 0, 0);
    if (tile.x < 0) return;
    const int e = tile.x, p0 = tile.y, np = tile.z, n0 = blockIdx.x * BN, KT = K / EM_BK, KS = K / 32;
    uint32_t* as_all = reinterpret_cast<uint32_t*>(em_smem + EM_ST * C::STAGE);  // [BM][KT]
    int* arow = reinterpret_cast<int*>(as_all + BM * KT);
    for (int r = tid; r < BM; r += T) arow[r] = r < np ? (MODE == 0 ? __ldcg(pair_tok + p0 + r) : p0 + r) : -1;
    __syncthreads();
    for (int i = tid; i < BM * KT; i += T) {
        const int r = i / KT, kt = i % KT;
        as_all[i] = arow[r] >= 0 ? __ldcg(reinterpret_cast<const uint32_t*>(xe + (size_t)arow[r] * KS) + kt) : 0x7f7f7f7fu;
    }
    const uint8_t* wbase = wc + ((size_t)e * N + n0) * (K / 2);
    const uint8_t* sbase = ws + ((size_t)e * N + n0) * KS;
    auto load = [&](int st, int kt) {
        uint8_t* a = em_smem + st * C::STAGE;
        uint8_t* b = a + C::A_BYTES;
        uint32_t* bs = reinterpret_cast<uint32_t*>(b + C::B_BYTES);
#pragma unroll
        for (int i = 0; i < BM * 8 / T + (BM * 8 % T ? 1 : 0); ++i) {
            const int idx = tid + i * T;
            if (BM * 8 % T == 0 || idx < BM * 8) {
                const int r = idx >> 3, c = idx & 7, src = arow[r];
                cp_async16(a + r * EM_BK + ((c ^ ((r & 3) << 1)) << 4), xc + (size_t)(src < 0 ? 0 : src) * K + kt * EM_BK + c * 16, src >= 0);
            }
        }
#pragma unroll
        for (int i = 0; i < BN * 4 / T; ++i) {
            const int idx = tid + i * T, r = idx >> 2, c = idx & 3;
            cp_async16(b + r * (EM_BK / 2) + ((c ^ ((r >> 1) & 3)) << 4), wbase + (size_t)r * (K / 2) + kt * (EM_BK / 2) + c * 16, true);
        }
        for (int r = tid; r < BN; r += T) {
            const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(bs + r));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(sbase + (size_t)r * KS + kt * 4));
        }
    };
    float acc[MI][4][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;
#pragma unroll
    for (int s = 0; s < EM_ST - 1; ++s) {
        if (s < KT) load(s, s);
        cp_async_commit();
    }
    const int ta = g8 + (lane & 1) * 8;  // the row whose scale this lane supplies
    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<EM_ST - 2>();
        __syncthreads();
        if (kt + EM_ST - 1 < KT) load((kt + EM_ST - 1) % EM_ST, kt + EM_ST - 1);
        cp_async_commit();
        const uint8_t* a = em_smem + (kt % EM_ST) * C::STAGE;
        const uint8_t* b = a + C::A_BYTES;
        const uint32_t* bs = reinterpret_cast<const uint32_t*>(b + C::B_BYTES);
        uint32_t sa[MI], sb[4];
#pragma unroll
        for (int i = 0; i < MI; ++i) sa[i] = as_all[(i * 16 + ta) * KT + kt];
#pragma unroll
        for (int j = 0; j < 4; ++j) sb[j] = bs[warp * 32 + j * 8 + g8];
        auto step = [&](auto sc) {
            constexpr int s = decltype(sc)::value;
            uint32_t af[MI][4], bf[4][2];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const int r0 = i * 16 + g8, r1 = r0 + 8;
                const int ch = 2 * s + (q >> 1), off = (q & 1) * 8;
                const uint2 u0 = *reinterpret_cast<const uint2*>(a + r0 * EM_BK + ((ch ^ ((r0 & 3) << 1)) << 4) + off);
                const uint2 u1 = *reinterpret_cast<const uint2*>(a + r1 * EM_BK + ((ch ^ ((r1 & 3) << 1)) << 4) + off);
                af[i][0] = u0.x, af[i][2] = u0.y, af[i][1] = u1.x, af[i][3] = u1.y;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = warp * 32 + j * 8 + g8;
                fp4x8_containers(lds32(b + r * (EM_BK / 2) + ((s ^ ((r >> 1) & 3)) << 4) + 4 * q), bf[j][0], bf[j][1]);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_e4m3_e2m1<s, PARTIAL>(acc[i][j], af[i], bf[j], sa[i], sb[j]);
        };
        step(std::integral_constant<int, 0>{});
        step(std::integral_constant<int, 1>{});
        step(std::integral_constant<int, 2>{});
        step(std::integral_constant<int, 3>{});
    }
    cp_async_wait<0>();
    const int col = n0 + warp * 32;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = i * 16 + g8 + h * 8;
            if constexpr (MODE == 1) {
                if (r < np) {
                    float* yr = y + (size_t)(p0 + r) * ldy + col + 2 * q;
#pragma unroll
                    for (int j = 0; j < 4; ++j) *reinterpret_cast<float2*>(yr + j * 8) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                }
            } else {
                float v[8], amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        float x = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + u]));
                        const float t = fmaxf(clamp_c * tanhf(x / clamp_c), 0.0f);
                        x = t * t;
                        v[2 * j + u] = x;
                        amax = fmaxf(amax, fabsf(x));
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (r < np) {
                    const float s = pow2_ceil_q(amax / 448.0f);
                    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                    uint8_t* cr = yc + (size_t)(p0 + r) * N + col + 2 * q;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t lo = __nv_cvt_float_to_fp8(v[2 * j] * inv, __NV_SATFINITE, __NV_E4M3);
                        const uint32_t hi = __nv_cvt_float_to_fp8(v[2 * j + 1] * inv, __NV_SATFINITE, __NV_E4M3);
                        *reinterpret_cast<uint16_t*>(cr + j * 8) = (uint16_t)(lo | hi << 8);
                    }
                    if (q == 0) ye[(size_t)(p0 + r) * (N / 32) + col / 32] = (uint8_t)(__float_as_uint(s) >> 23);
                }
            }
        }
}

template <int MODE, int BM, int BN, bool PARTIAL>
cudaError_t expert_mma_launch(const uint8_t* xc, const uint8_t* xe, const int* pair_tok, const int* tiles, int max_tiles,
                              const uint8_t* wc, const uint8_t* ws, int N, int K, float clamp_c, float* y, int ldy, uint8_t* yc,
                              uint8_t* ye, cudaStream_t st) {
    using C = EmCfg<BM, BN>;
    constexpr int KMAX = 4096;
    static bool attr = false;
    if (!attr) {
        const cudaError_t err = cudaFuncSetAttribute(expert_mma_kernel<MODE, BM, BN, PARTIAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::smem(KMAX));
        if (err != cudaSuccess) return err;
        attr = true;
    }
    if (K > KMAX || K % EM_BK != 0 || N % BN != 0) return cudaErrorInvalidValue;
    return sq_launch(expert_mma_kernel<MODE, BM, BN, PARTIAL>, dim3(N / BN, max_tiles), C::T, C::smem(K), st, xc, xe, pair_tok, tiles, wc, ws, N, K,
                     clamp_c, y, ldy, yc, ye);
}

constexpr int EM_BM = 32;

// ---- Dense MXFP8 GEMM -------------------------------------------------------------------------------------------
//
// Y [M, N] FP32 (row stride ldy) = X . W^T: X as MXFP8 codes [M, K] + exponents [M, K / 32] (mx8q), W as the stored
// MXFP8 codes [N, K] + exponents [N, K / 32]. E4M3 x E4M3 with both scales applied by the MMA; each 32-value block's
// partial joins the FP32 sum in ascending k (as in expert_mma_kernel, with the same k permutation: 8-byte fragment
// loads for both operands). Tile BM x BN, WM x (BN / 32) warps of (BM / WM) x 32; k tiles of 128 in DG_ST cp.async
// stages, 128-byte rows with 16-byte chunk c of row r at c ^ ((r & 3) << 1). The activation scales of the next k
// tile are fetched into registers (__ldcg: rewritten by every quantization) during the current one.
constexpr int DG_ST = 3;

template <int S, bool PARTIAL>
SQ_DEVICE void mma_e4m3_e4m3(float* c, const uint32_t* a, const uint32_t* b, uint32_t sa, uint32_t sb) {
    if constexpr (PARTIAL) {
        float d[4];
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%13,%13,%13,%13}, %10, {%12, 0}, %11, {%12, 0};\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(S), "f"(0.0f));
#pragma unroll
        for (int v = 0; v < 4; ++v) c[v] = __fadd_rn(c[v], d[v]);
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(S));
    }
}

template <int BM, int BN, int WM>
struct DgCfg {
    static constexpr int WN = BN / 32, WARPS = WM * WN, T = WARPS * 32, WR = BM / WM, MI = WR / 16;
    static constexpr int A_BYTES = BM * EM_BK, B_BYTES = BN * EM_BK, STAGE = A_BYTES + B_BYTES + BN * 4;
    static constexpr size_t SMEM = (size_t)DG_ST * STAGE;
};

SQ_DEVICE int dg_swz(int r, int c) { return r * EM_BK + ((c ^ ((r & 3) << 1)) << 4); }

template <int BM, int BN, int WM, bool PARTIAL>
__global__ void __launch_bounds__(DgCfg<BM, BN, WM>::T) mx8_gemm_kernel(const uint8_t* xc, const uint8_t* xe, const uint8_t* __restrict__ wc,
                                                                        const uint8_t* __restrict__ we, float* y, int ldy, int M, int N, int K) {
    using C = DgCfg<BM, BN, WM>;
    constexpr int MI = C::MI, T = C::T;
    pdl_wait();
    pdl_launch_dependents();
    extern __shared__ __align__(16) uint8_t dg_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, q = lane & 3;
    const int wm = warp / C::WN, wn = warp % C::WN;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, KT = K / EM_BK, KS = K / 32;
    auto load = [&](int st, int kt) {
        uint8_t* a = dg_smem + st * C::STAGE;
        uint8_t* b = a + C::A_BYTES;
        uint32_t* bs = reinterpret_cast<uint32_t*>(b + C::B_BYTES);
#pragma unroll
        for (int i = 0; i < BM * 8 / T; ++i) {
            const int idx = tid + i * T, r = idx >> 3, c = idx & 7;
            const bool ok = m0 + r < M;
            cp_async16(a + dg_swz(r, c), xc + (size_t)(ok ? m0 + r : 0) * K + kt * EM_BK + c * 16, ok);
        }
#pragma unroll
        for (int i = 0; i < BN * 8 / T; ++i) {
            const int idx = tid + i * T, r = idx >> 3, c = idx & 7;
            const bool ok = n0 + r < N;
            cp_async16(b + dg_swz(r, c), wc + (size_t)(ok ? n0 + r : 0) * K + kt * EM_BK + c * 16, ok);
        }
        for (int r = tid; r < BN; r += T) {
            const bool ok = n0 + r < N;
            const unsigned sp = static_cast<unsigned>(__cvta_generic_to_shared(bs + r));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(sp), "l"(we + (size_t)(ok ? n0 + r : 0) * KS + kt * 4), "r"(ok ? 4 : 0));
        }
    };
    const int ta = g8 + (lane & 1) * 8;
    auto ascale = [&](int kt, uint32_t* sa) {
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int r = m0 + wm * C::WR + i * 16 + ta;
            sa[i] = r < M ? __ldcg(reinterpret_cast<const uint32_t*>(xe + (size_t)r * KS) + kt) : 0x7f7f7f7fu;
        }
    };
    float acc[MI][4][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;
#pragma unroll
    for (int s = 0; s < DG_ST - 1; ++s) {
        if (s < KT) load(s, s);
        cp_async_commit();
    }
    uint32_t sa[MI], sa_next[MI];
    ascale(0, sa);
    for (int kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) ascale(kt + 1, sa_next);
        cp_async_wait<DG_ST - 2>();
        __syncthreads();
        if (kt + DG_ST - 1 < KT) load((kt + DG_ST - 1) % DG_ST, kt + DG_ST - 1);
        cp_async_commit();
        const uint8_t* a = dg_smem + (kt % DG_ST) * C::STAGE;
        const uint8_t* b = a + C::A_BYTES;
        const uint32_t* bs = reinterpret_cast<const uint32_t*>(b + C::B_BYTES);
        uint32_t sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sb[j] = bs[wn * 32 + j * 8 + g8];
        auto step = [&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const int ch = 2 * s + (q >> 1), off = (q & 1) * 8;
            uint32_t af[MI][4], bf[4][2];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const int r0 = wm * C::WR + i * 16 + g8, r1 = r0 + 8;
                const uint2 u0 = *reinterpret_cast<const uint2*>(a + dg_swz(r0, ch) + off);
                const uint2 u1 = *reinterpret_cast<const uint2*>(a + dg_swz(r1, ch) + off);
                af[i][0] = u0.x, af[i][2] = u0.y, af[i][1] = u1.x, af[i][3] = u1.y;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 u = *reinterpret_cast<const uint2*>(b + dg_swz(wn * 32 + j * 8 + g8, ch) + off);
                bf[j][0] = u.x, bf[j][1] = u.y;
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_e4m3_e4m3<s, PARTIAL>(acc[i][j], af[i], bf[j], sa[i], sb[j]);
        };
        step(std::integral_constant<int, 0>{});
        step(std::integral_constant<int, 1>{});
        step(std::integral_constant<int, 2>{});
        step(std::integral_constant<int, 3>{});
        if (kt + 1 < KT) {
#pragma unroll
            for (int i = 0; i < MI; ++i) sa[i] = sa_next[i];
        }
    }
    cp_async_wait<0>();
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + wm * C::WR + i * 16 + g8 + h * 8;
            if (m >= M) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + wn * 32 + j * 8 + 2 * q;
                if (n + 1 < N) *reinterpret_cast<float2*>(y + (size_t)m * ldy + n) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                else if (n < N) y[(size_t)m * ldy + n] = acc[i][j][2 * h];
            }
        }
}

template <int BM, int BN, int WM, bool PARTIAL>
cudaError_t mx8_gemm_launch(const uint8_t* xc, const uint8_t* xe, const uint8_t* wc, const uint8_t* we, float* y, int ldy, int M, int N, int K,
                            cudaStream_t st) {
    using C = DgCfg<BM, BN, WM>;
    static bool attr = false;
    if (!attr) {
        const cudaError_t err = cudaFuncSetAttribute(mx8_gemm_kernel<BM, BN, WM, PARTIAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM);
        if (err != cudaSuccess) return err;
        attr = true;
    }
    return sq_launch(mx8_gemm_kernel<BM, BN, WM, PARTIAL>, dim3((N + BN - 1) / BN, (M + BM - 1) / BM), C::T, C::SMEM, st, xc, xe, wc, we, y, ldy, M,
                     N, K);
}

// ---- Router logits on the BF16 tensor cores ---------------------------------------------------------------------
//
// sk[t][e] = sigmoid(u[t] . gate[e]), sk[t][NE + e] = sk[t][e] + bias[e], u FP32 [T, D], gate BF16 [NE, D]. u is split
// exactly into three BF16 terms (u = h + m + l; 24 significant bits) and each term's products with the BF16 gate are
// exact in FP32; per 16-k block the three MMAs (l, m, h) start from zero and the partial joins the FP32 sum in
// ascending k. Tile 64 tokens x 64 experts, 4 warps of 32 x 32, k tiles of 32 (two cp.async stages).
constexpr int RD = 3072, RT_BM = 64, RT_BN = 64, RT_BK = 32, RT_AS = 40, RT_BS = 40;  // smem strides (floats / bf16)

SQ_DEVICE uint32_t bf2pack(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// (a, b) -> three BF16 pairs with a = h + m + l exactly (barring underflow).
SQ_DEVICE void split3(float2 x, uint32_t& h, uint32_t& m, uint32_t& l) {
    const __nv_bfloat162 hv = __floats2bfloat162_rn(x.x, x.y);
    const float2 hf = __bfloat1622float2(hv);
    const float rx = x.x - hf.x, ry = x.y - hf.y;
    const __nv_bfloat162 mv = __floats2bfloat162_rn(rx, ry);
    const float2 mf = __bfloat1622float2(mv);
    h = *reinterpret_cast<const uint32_t*>(&hv);
    m = *reinterpret_cast<const uint32_t*>(&mv);
    l = bf2pack(rx - mf.x, ry - mf.y);
}

SQ_DEVICE void mma_bf16_acc(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(128) router_mma_kernel(const float* u, int ldu, const __nv_bfloat16* __restrict__ gate,
                                                         const float* __restrict__ bias, int T, float* sk) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ __align__(16) float As[2][RT_BM * RT_AS];
    __shared__ __align__(16) __nv_bfloat16 Bs[2][RT_BN * RT_BS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, q = lane & 3;
    const int wm = warp >> 1, wn = warp & 1, m0 = blockIdx.y * RT_BM, n0 = blockIdx.x * RT_BN;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < RT_BM * RT_BK / 4 / 128; ++i) {  // A: 64 rows x 8 chunks of 4 floats
            const int idx = tid + i * 128, r = idx >> 3, c = idx & 7;
            const bool ok = m0 + r < T;
            cp_async16(&As[st][r * RT_AS + c * 4], u + (size_t)(ok ? m0 + r : 0) * ldu + kt * RT_BK + c * 4, ok);
        }
#pragma unroll
        for (int i = 0; i < RT_BN * RT_BK / 8 / 128; ++i) {  // B: 64 rows x 4 chunks of 8 bf16
            const int idx = tid + i * 128, r = idx >> 2, c = idx & 3;
            cp_async16(&Bs[st][r * RT_BS + c * 8], gate + (size_t)(n0 + r) * RD + kt * RT_BK + c * 8, true);
        }
    };
    float acc[2][4][4] = {};
    load(0, 0);
    cp_async_commit();
    constexpr int KT = RD / RT_BK;
    for (int kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) load((kt + 1) & 1, kt + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const float* a = As[kt & 1];
        const __nv_bfloat16* b = Bs[kt & 1];
#pragma unroll
        for (int ks = 0; ks < RT_BK / 16; ++ks) {
            uint32_t ah[2][4], am[2][4], al[2][4], bf[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r0 = wm * 32 + i * 16 + g8;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int r = r0 + (f & 1) * 8, c = ks * 16 + 2 * q + (f >> 1) * 8;
                    split3(*reinterpret_cast<const float2*>(a + r * RT_AS + c), ah[i][f], am[i][f], al[i][f]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat16* br = b + (wn * 32 + j * 8 + g8) * RT_BS + ks * 16 + 2 * q;
                bf[j][0] = *reinterpret_cast<const uint32_t*>(br);
                bf[j][1] = *reinterpret_cast<const uint32_t*>(br + 8);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_bf16_acc(d, al[i], bf[j]);
                    mma_bf16_acc(d, am[i], bf[j]);
                    mma_bf16_acc(d, ah[i], bf[j]);
#pragma unroll
                    for (int v = 0; v < 4; ++v) acc[i][j][v] = __fadd_rn(acc[i][j][v], d[v]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = m0 + wm * 32 + i * 16 + g8 + h * 8;
            if (t >= T) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int e = n0 + wn * 32 + j * 8 + 2 * q + c;
                    const float sg = 1.0f / (1.0f + expf(-acc[i][j][2 * h + c]));
                    sk[(size_t)t * 2 * NE + e] = sg;
                    sk[(size_t)t * 2 * NE + NE + e] = sg + bias[e];
                }
        }
}

// ---- BF16 GEMM for long steps ----------------------------------------------------------------------------------
//
// Y [M, N] FP32 (row stride ldy) = X . W^T, X BF16 [M, K] (row stride ldx), W BF16 [N, K]. Each 64-k tile's partial
// (four m16n8k16 MMAs from zero) joins the FP32 sum in ascending k. Tile 128 x 128, 8 warps of 64 x 32, k tiles of 64
// (128-byte rows, swizzled as dg_swz) in BG_ST cp.async stages, fragments by ldmatrix.
constexpr int BG_BM = 128, BG_BN = 128, BG_BK = 64, BG_ST = 3, BG_T = 256;
constexpr size_t BG_SMEM = (size_t)BG_ST * (BG_BM + BG_BN) * BG_BK * 2;

__global__ void __launch_bounds__(BG_T) bf_gemm_kernel(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* __restrict__ w, float* y, int ldy,
                                                       int M, int N, int K) {
    pdl_wait();
    pdl_launch_dependents();
    extern __shared__ __align__(16) uint8_t bg_smem[];
    constexpr int STAGE = (BG_BM + BG_BN) * BG_BK * 2, A_BYTES = BG_BM * BG_BK * 2;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, q = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    // m tiles vary fastest: the blocks resident together share weight tiles, so each weight byte comes from DRAM
    // about once and the (smaller) activations stay in L2.
    const int m0 = blockIdx.x * BG_BM, n0 = blockIdx.y * BG_BN, KT = K / BG_BK;
    auto load = [&](int st, int kt) {
        uint8_t* a = bg_smem + st * STAGE;
        uint8_t* b = a + A_BYTES;
#pragma unroll
        for (int i = 0; i < BG_BM * 8 / BG_T; ++i) {
            const int idx = tid + i * BG_T, r = idx >> 3, c = idx & 7;
            const bool ok = m0 + r < M;
            cp_async16(a + dg_swz(r, c), x + (size_t)(ok ? m0 + r : 0) * ldx + kt * BG_BK + c * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < BG_BN * 8 / BG_T; ++i) {
            const int idx = tid + i * BG_T, r = idx >> 3, c = idx & 7;
            const bool ok = n0 + r < N;
            cp_async16(b + dg_swz(r, c), w + (size_t)(ok ? n0 + r : 0) * K + kt * BG_BK + c * 8, ok);
        }
    };
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;
#pragma unroll
    for (int s = 0; s < BG_ST - 1; ++s) {
        if (s < KT) load(s, s);
        cp_async_commit();
    }
    // ldmatrix lane addresses: A x4 = rows (lane & 15), k half (lane >> 4); B x4 = n rows (lane & 7) + 8 (lane >> 4),
    // k half ((lane >> 3) & 1).
    const int ar = lane & 15, ah = lane >> 4, br = (lane & 7) + ((lane >> 4) << 3), bh = (lane >> 3) & 1;
    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<BG_ST - 2>();
        __syncthreads();
        if (kt + BG_ST - 1 < KT) load((kt + BG_ST - 1) % BG_ST, kt + BG_ST - 1);
        cp_async_commit();
        const uint8_t* a = bg_smem + (kt % BG_ST) * STAGE;
        const uint8_t* b = a + A_BYTES;
        float part[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) part[i][j][v] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < BG_BK / 16; ++ks) {
            uint32_t af[4][4], bf[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) ldmatrix_x4(af[i], a + dg_swz(wm * 64 + i * 16 + ar, ks * 2 + ah));
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                uint32_t r4[4];
                ldmatrix_x4(r4, b + dg_swz(wn * 32 + jj * 16 + br, ks * 2 + bh));
                bf[2 * jj][0] = r4[0], bf[2 * jj][1] = r4[1], bf[2 * jj + 1][0] = r4[2], bf[2 * jj + 1][1] = r4[3];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16_acc(part[i][j], af[i], bf[j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[i][j][v] = __fadd_rn(acc[i][j][v], part[i][j][v]);
    }
    cp_async_wait<0>();
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + wm * 64 + i * 16 + g8 + h * 8;
            if (m >= M) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + wn * 32 + j * 8 + 2 * q;
                if (n + 1 < N) *reinterpret_cast<float2*>(y + (size_t)m * ldy + n) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                else if (n < N) y[(size_t)m * ldy + n] = acc[i][j][2 * h];
            }
        }
}

bool mma_acc_env() {
    static const bool acc = [] {
        const char* e = getenv("QUENCH6K_M5_MMA_ACC");
        return e && e[0] == '1';
    }();
    return acc;
}

}  // namespace

extern "C" {

cudaError_t quench6k_m5_mx8q(const float* x, int ldx, int rows, int n, uint8_t* codes, int ldc, uint8_t* exps, int lde, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    if (n % 32 != 0 || ldx % 4 != 0 || ldc % 4 != 0 || (uintptr_t)x % 16 != 0 || (uintptr_t)codes % 4 != 0) return cudaErrorInvalidValue;
    const long threads = (long)rows * (n / 32) * 8;
    return sq_launch(mx8q_kernel, (unsigned)((threads + 255) / 256), 256, 0, st, x, ldx, rows, n, codes, ldc, exps, lde);
}

// The tile list for `pairs` pairs: i32 [4 + 4 * quench6k_m5_em_max_tiles(pairs)].
int quench6k_m5_em_max_tiles(int pairs) { return pairs / EM_BM + (pairs < NE ? pairs : NE); }

cudaError_t quench6k_m5_em_tiles(const int* plan, int* tiles, cudaStream_t st) {
    return sq_launch(em_tiles_kernel<EM_BM>, 1, NE, 0, st, plan, tiles);
}

// mode 0: fc1 (x codes/exponents of token rows by pair_tok; output MXFP8 codes yc [pairs, N] and exponents
// ye [pairs, N / 32]); mode 1: fc2 (x of pair rows; output FP32 y [pairs, N], ldy).
cudaError_t quench6k_m5_expert_mma(int mode, const uint8_t* xc, const uint8_t* xe, const int* pair_tok, const int* tiles, int pairs,
                                   const uint8_t* wc, const uint8_t* ws, int N, int K, float clamp_c, float* y, int ldy, uint8_t* yc,
                                   uint8_t* ye, cudaStream_t st) {
    if (pairs == 0) return cudaSuccess;
    const int mt = quench6k_m5_em_max_tiles(pairs);
    // QUENCH6K_M5_MMA_ACC=1: the tensor cores accumulate across blocks (A/B timing and precision).
    if (mma_acc_env()) {
        if (mode == 0) return expert_mma_launch<0, EM_BM, 128, false>(xc, xe, pair_tok, tiles, mt, wc, ws, N, K, clamp_c, y, ldy, yc, ye, st);
        return expert_mma_launch<1, EM_BM, 128, false>(xc, xe, pair_tok, tiles, mt, wc, ws, N, K, clamp_c, y, ldy, yc, ye, st);
    }
    if (mode == 0) return expert_mma_launch<0, EM_BM, 128, true>(xc, xe, pair_tok, tiles, mt, wc, ws, N, K, clamp_c, y, ldy, yc, ye, st);
    return expert_mma_launch<1, EM_BM, 128, true>(xc, xe, pair_tok, tiles, mt, wc, ws, N, K, clamp_c, y, ldy, yc, ye, st);
}

// Y [M, N] FP32 (ldy) = X . W^T, X MXFP8 (codes [M, K], exponents [M, K / 32]), W MXFP8 (codes [N, K], exponents
// [N, K / 32]); K % 128 == 0, ldy even.
cudaError_t quench6k_m5_mx8_gemm(const uint8_t* xc, const uint8_t* xe, const uint8_t* wc, const uint8_t* we, float* y, int ldy, int M, int N,
                                 int K, cudaStream_t st) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (K % EM_BK != 0 || ldy % 2 != 0) return cudaErrorInvalidValue;
    if (mma_acc_env()) return mx8_gemm_launch<128, 128, 2, false>(xc, xe, wc, we, y, ldy, M, N, K, st);
    return mx8_gemm_launch<128, 128, 2, true>(xc, xe, wc, we, y, ldy, M, N, K, st);
}

// The router's sigmoid scores for T tokens on the tensor cores (router_mma_kernel); the top-k is the caller's.
cudaError_t quench6k_m5_router_logits_tc(const float* u, int ldu, const void* gate, const float* bias, int T, float* sk, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (ldu % 4 != 0 || (uintptr_t)u % 16 != 0) return cudaErrorInvalidValue;
    return sq_launch(router_mma_kernel, dim3(NE / RT_BN, (T + RT_BM - 1) / RT_BM), 128, 0, st, u, ldu, (const __nv_bfloat16*)gate, bias, T, sk);
}

// Y [M, N] FP32 = X . W^T, X BF16 [M, K], W BF16 [N, K] (bf_gemm_kernel); K a multiple of 64, ldx of 8.
cudaError_t quench6k_m5_bf_gemm(const void* x, int ldx, const void* w, float* y, int ldy, int M, int N, int K, cudaStream_t st) {
    if (K % BG_BK != 0 || ldx % 8 != 0) return cudaErrorInvalidValue;
    if (M == 0 || N == 0) return cudaSuccess;
    static bool attr = false;
    if (!attr) {
        const cudaError_t err = cudaFuncSetAttribute(bf_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)BG_SMEM);
        if (err != cudaSuccess) return err;
        attr = true;
    }
    return sq_launch(bf_gemm_kernel, dim3((M + BG_BM - 1) / BG_BM, (N + BG_BN - 1) / BG_BN), BG_T, BG_SMEM, st, (const __nv_bfloat16*)x, ldx,
                     (const __nv_bfloat16*)w, y, ldy, M, N, K);
}

}  // extern "C"
