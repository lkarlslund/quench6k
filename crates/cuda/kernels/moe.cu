// Sparse MoE (SPEC §7): routing, expert grouping, NVFP4 grouped GEMM (W4A16) and the combine.
//
// A step routes T tokens to TOPK experts each (10 of 512 for Flash-Next, 8 of 256 for Qwen4-35B-A3B):
// P = TOPK T (token, slot) pairs, pair = t * TOPK + slot.
// Pairs are grouped by expert into "rows" (row order within an expert is arbitrary); every expert
// GEMM writes one output row per pair, and the combine reads them back in fixed slot order, so the
// result does not depend on that arbitrary order.

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include "mma.cuh"
#include "qwen_shape.cuh"
#include "variants.cuh"
#include "wfmt.cuh"

namespace {

// One warp per token: softmax over 512 router logits, top 10 (ties: lower expert), renormalized.
template <class M>
__global__ void route_kernel(const float* __restrict__ logits, int ld, int T, int* top_i, float* top_w) {
    constexpr int E = M::E, TOPK = M::TOPK;
    pdl_launch_dependents();
    pdl_wait();
    const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= T) return;
    float v[E / 32];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < E / 32; ++j) {
        v[j] = logits[(size_t)t * ld + j * 32 + lane];
        mx = fmaxf(mx, v[j]);
    }
    mx = warp_max(mx);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < E / 32; ++j) {
        v[j] = __expf(v[j] - mx);
        if (!(v[j] >= 0.0f)) v[j] = 0.0f;  // NaN logits: never pick an out-of-range expert
        sum += v[j];
    }
    sum = warp_sum(sum);
    float chosen_sum = 0, chosen[TOPK];
    int chosen_i[TOPK];
    for (int r = 0; r < TOPK; ++r) {
        float best = -1;
        int best_i = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < E / 32; ++j)
            if (v[j] > best) {
                best = v[j];
                best_i = j * 32 + lane;
            }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, best_i, o);
            if (ob > best || (ob == best && oi < best_i)) {
                best = ob;
                best_i = oi;
            }
        }
        chosen[r] = best / sum;
        chosen_i[r] = best_i;
        chosen_sum += chosen[r];
        if ((best_i & 31) == lane) v[best_i / 32] = -2;  // remove from further rounds
    }
    if (lane == 0)
        for (int r = 0; r < TOPK; ++r) {
            top_i[t * TOPK + r] = chosen_i[r];
            top_w[t * TOPK + r] = chosen[r] / chosen_sum;
        }
}

__global__ void count_kernel(const int* __restrict__ top_i, int pairs, int* counts) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) atomicAdd(&counts[top_i[i]], 1);
}

// One block of 512 threads: expert row offsets, and the list of BM-row tiles (expert, first row).
template <class M>
__global__ void plan_kernel(const int* __restrict__ counts, int* offsets, int* cursor, int* tile_expert, int* tile_row,
                            int* num_tiles, int bm) {
    constexpr int E = M::E;
    pdl_launch_dependents();
    pdl_wait();
    __shared__ int s_rows[E], s_tiles[E];
    const int e = threadIdx.x;
    const int c = counts[e];
    s_rows[e] = c;
    s_tiles[e] = (c + bm - 1) / bm;
    __syncthreads();
    // Simple inclusive scans (512 elements, log steps).
    for (int off = 1; off < E; off <<= 1) {
        const int a = e >= off ? s_rows[e - off] : 0, b = e >= off ? s_tiles[e - off] : 0;
        __syncthreads();
        s_rows[e] += a;
        s_tiles[e] += b;
        __syncthreads();
    }
    const int row_begin = s_rows[e] - c, tile_begin = s_tiles[e] - (c + bm - 1) / bm;
    offsets[e] = row_begin;
    cursor[e] = row_begin;
    if (e == E - 1) {
        offsets[E] = s_rows[e];
        *num_tiles = s_tiles[e];
    }
    for (int i = 0; i * bm < c; ++i) {
        tile_expert[tile_begin + i] = e;
        tile_row[tile_begin + i] = row_begin + i * bm;
    }
}

__global__ void scatter_kernel(const int* __restrict__ top_i, int pairs, int* cursor, int* pair_row) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) pair_row[i] = atomicAdd(&cursor[top_i[i]], 1);
}

// xs[pair_row[pair]] = m[pair / 10]
template <class M>
__global__ void gather_kernel(const __nv_bfloat16* __restrict__ m, const int* __restrict__ pair_row, int pairs,
                              __nv_bfloat16* xs) {
    constexpr int TOPK = M::TOPK, D = M::D;
    pdl_launch_dependents();
    pdl_wait();
    const int pair = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(m + (size_t)(pair / TOPK) * D);
    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)pair_row[pair] * D);
    for (int i = threadIdx.x; i < D / 8; i += blockDim.x) dst[i] = src[i];
}

// ---- NVFP4 (W4A16) grouped GEMM ------------------------------------------------------------
// Y[row, N] = ws2[e] * Xs[row, K] . dequant(W_e)[N, K]^T for every row of expert e's tiles.
// W_e: codes U8 [N, K/2] (low nibble first), scales F8E4M3 [N, K/16].

constexpr int BM = 64, BN = 128, BK = 32, STAGES = 2, THREADS = 256, LDS = BK + 8;

SQ_DEVICE float fp8_to_float(uint8_t v) {
    __nv_fp8_e4m3 f;
    f.__x = v;
    return float(f);
}

__global__ void __launch_bounds__(THREADS) nvfp4_gemm_kernel(const __nv_bfloat16* __restrict__ X,
                                                             const uint64_t* __restrict__ w_ptr,
                                                             const uint64_t* __restrict__ s_ptr,
                                                             const float* __restrict__ ws2, const int* __restrict__ offsets,
                                                             const int* __restrict__ tile_expert,
                                                             const int* __restrict__ tile_row,
                                                             const int* __restrict__ num_tiles, float* Y, int N, int K) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ __align__(16) __nv_bfloat16 sA[STAGES][BM * LDS];
    __shared__ __align__(16) __nv_bfloat16 sB[STAGES][BN * LDS];
    // The tile tables are rewritten in place by the planning kernel just before (PDL): read through L2,
    // not the non-coherent path (an SM's L1 may hold an earlier kernel's lines of them).
    if ((int)blockIdx.y >= __ldcg(num_tiles)) return;
    const int e = __ldcg(tile_expert + blockIdx.y), r0 = __ldcg(tile_row + blockIdx.y);
    const int r_end = min(r0 + BM, __ldcg(offsets + e + 1));
    const uint8_t* W = reinterpret_cast<const uint8_t*>(w_ptr[e]);
    const uint8_t* Sc = reinterpret_cast<const uint8_t*>(s_ptr[e]);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int n0 = blockIdx.x * BN;
    const int k_tiles = K / BK;

    // A tiles via cp.async; B (FP4 codes + FP8 scales) is fetched into registers one k-tile ahead and
    // decoded into shared memory after the current tile's MMAs.
    auto load_a = [&](int stage, int kt) {
        const int k = kt * BK;
        const int r = tid >> 2, c = (tid & 3) * 8;
        const bool ok = r0 + r < r_end;
        cp_async16(&sA[stage][r * LDS + c], X + (size_t)(ok ? r0 + r : r0) * K + k + c, ok);
    };
    uint4 bcodes = make_uint4(0, 0, 0, 0);
    uint16_t bsc = 0;
    const bool b_row = tid < BN && n0 + tid < N;
    auto fetch_b = [&](int kt) {
        if (b_row) {
            const int n = n0 + tid, k = kt * BK;
            bcodes = *reinterpret_cast<const uint4*>(W + (size_t)n * (K / 2) + k / 2);
            bsc = *reinterpret_cast<const uint16_t*>(Sc + (size_t)n * (K / 16) + k / 16);
        }
    };
    auto store_b = [&](int stage) {
        if (tid >= BN) return;
        __nv_bfloat16* dst = &sB[stage][tid * LDS];
        uint32_t packed[16];
        if (b_row) {
            // FP4 x FP8 products are exact in FP16 and then in BF16 (hardware conversions).
            const __half h0 = __float2half(fp8_to_float(bsc & 0xff)), h1 = __float2half(fp8_to_float(bsc >> 8));
            const __half2 s0 = __halves2half2(h0, h0), s1 = __halves2half2(h1, h1);
            const uint8_t* bb = reinterpret_cast<const uint8_t*>(&bcodes);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(bb[i], __NV_E2M1);
                const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&r), i < 8 ? s0 : s1));
                const __nv_bfloat162 v = __floats2bfloat162_rn(f.x, f.y);
                packed[i] = *reinterpret_cast<const uint32_t*>(&v);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) packed[i] = 0;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            *reinterpret_cast<uint4*>(dst + 8 * i) = make_uint4(packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]);
    };

    float acc[2][4][4] = {};
    load_a(0, 0);
    cp_async_commit();
    fetch_b(0);
    store_b(0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait<0>();
        __syncthreads();
        const bool more = kt + 1 < k_tiles;
        if (more) {
            load_a((kt + 1) % STAGES, kt + 1);
            fetch_b(kt + 1);
        }
        cp_async_commit();
        const __nv_bfloat16* a_tile = sA[kt % STAGES];
        const __nv_bfloat16* b_tile = sB[kt % STAGES];
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                ldmatrix_x4(a[i], &a_tile[(warp_m * 32 + i * 16 + (lane & 15)) * LDS + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldmatrix_x4(b[j], &b_tile[(warp_n * 32 + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * LDS + kk +
                                          ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], a[i], &b[j >> 1][(j & 1) * 2]);
        }
        // The other stage was last read by the previous tile's MMAs, which every thread finished
        // before this tile's barrier.
        if (more) store_b((kt + 1) % STAGES);
    }
    const float alpha = ws2[e];
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + warp_m * 32 + i * 16 + g + h * 8;
                const int n = n0 + warp_n * 32 + j * 8 + t4 * 2;
                if (r >= r_end) continue;
                if (n < N) Y[(size_t)r * N + n] = alpha * acc[i][j][h * 2];
                if (n + 1 < N) Y[(size_t)r * N + n + 1] = alpha * acc[i][j][h * 2 + 1];
            }
}

// act[r, i] = bf16(silu(gate[r * ld + i]) * up[r * ld + i]) for i < width
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, int ld, int width,
                              __nv_bfloat16* act, size_t count) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t r = i / width, c = i % width;
    act[i] = f2bf(silu(gate[r * ld + c]) * up[r * ld + c]);
}

// y[t, d] = sum_k w[t, k] * Yd[pair_row[t*10+k], d] + sigmoid(sg[t]) * sh[t, d]
template <class M, typename YT>
__global__ void combine_kernel(const YT* __restrict__ yd, const int* __restrict__ pair_row,
                               const float* __restrict__ top_w, const float* __restrict__ sg, int ld_sg,
                               const float* __restrict__ sh, float* y) {
    constexpr int TOPK = M::TOPK, D = M::D;
    pdl_launch_dependents();
    pdl_wait();
    const int t = blockIdx.x;
    const float g = sigmoidf(sg[(size_t)t * ld_sg]);
    for (int d = blockIdx.y * blockDim.x + threadIdx.x; d < D; d += gridDim.y * blockDim.x) {
        float acc = 0;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) acc += top_w[t * TOPK + k] * (float)yd[(size_t)pair_row[t * TOPK + k] * D + d];
        y[(size_t)t * D + d] = acc + g * sh[(size_t)t * D + d];
    }
}


// Compacts the experts with at least one routed row into active[0 .. *num_active). One block of 512.
template <class M>
__global__ void active_kernel(const int* __restrict__ counts, int* active, int* num_active) {
    constexpr int E = M::E;
    pdl_launch_dependents();
    pdl_wait();
    __shared__ int s[E];
    const int e = threadIdx.x;
    const int flag = counts[e] > 0;
    s[e] = flag;
    __syncthreads();
    for (int off = 1; off < E; off <<= 1) {
        const int a = e >= off ? s[e - off] : 0;
        __syncthreads();
        s[e] += a;
        __syncthreads();
    }
    if (flag) active[s[e] - 1] = e;
    if (e == E - 1) *num_active = s[e];
}

constexpr int SMALL_T = 16;
// Chained small experts: active[CHAIN_AT + slot] counts the gate/up blocks of that slot that finished.
constexpr int CHAIN_AT = 256, CHAIN_SLOTS = 256;

// One block of 512 threads for T <= 16 tokens: routing (softmax, top TOPK, renormalize) and grouping of
// the pairs by expert. Outputs top_i/top_w [T, TOPK], offsets [E + 1], pair_row [TOPK T], row_token
// [TOPK T], active [<= TOPK T] and num_active.
template <class M>
__global__ void __launch_bounds__(512) route_small_kernel(const float* __restrict__ logits, int ld, int T, int* top_i,
                                                          float* top_w, int* offsets, int* pair_row, int* row_token,
                                                          int* active, int* num_active) {
    constexpr int E = M::E, TOPK = M::TOPK, SMALL_PAIRS = SMALL_T * TOPK;
    static_assert(E % 32 == 0 && E <= 512 && SMALL_PAIRS <= 512, "one block of 512 threads");
    pdl_launch_dependents();
    pdl_wait();
    __shared__ int s_top[SMALL_PAIRS];
    __shared__ int s_count[E], s_scan[E];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Threads past E (fewer experts than threads) take no part in the expert scans.
    const bool expert = E >= 512 || tid < E;
    if (expert) s_count[tid] = 0;
    // Per-slot completion counters of chained gate/up -> down (moe.chain), after the slots.
    if (tid < CHAIN_SLOTS) active[CHAIN_AT + tid] = 0;
    __syncthreads();
    // warp w routes token w (16 warps)
    if (warp < T) {
        const int t = warp;
        float v[E / 32];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < E / 32; ++j) {
            v[j] = logits[(size_t)t * ld + j * 32 + lane];
            mx = fmaxf(mx, v[j]);
        }
        mx = warp_max(mx);
        float sum = 0;
#pragma unroll
        for (int j = 0; j < E / 32; ++j) {
            v[j] = __expf(v[j] - mx);
            if (!(v[j] >= 0.0f)) v[j] = 0.0f;  // NaN logits: never pick an out-of-range expert
            sum += v[j];
        }
        sum = warp_sum(sum);
        float chosen[TOPK], chosen_sum = 0;
        int chosen_i[TOPK];
        for (int r = 0; r < TOPK; ++r) {
            float best = -1;
            int best_i = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < E / 32; ++j)
                if (v[j] > best) {
                    best = v[j];
                    best_i = j * 32 + lane;
                }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffff, best, o);
                const int oi = __shfl_xor_sync(0xffffffff, best_i, o);
                if (ob > best || (ob == best && oi < best_i)) {
                    best = ob;
                    best_i = oi;
                }
            }
            chosen[r] = best / sum;
            chosen_i[r] = best_i;
            chosen_sum += chosen[r];
            if ((best_i & 31) == lane) v[best_i / 32] = -2;
        }
        if (lane < TOPK) {
            float c = 0;
            int ci = 0;
#pragma unroll
            for (int r = 0; r < TOPK; ++r)
                if (r == lane) {
                    c = chosen[r];
                    ci = chosen_i[r];
                }
            top_i[t * TOPK + lane] = ci;
            top_w[t * TOPK + lane] = c / chosen_sum;
            s_top[t * TOPK + lane] = ci;
            atomicAdd(&s_count[ci], 1);
        }
    }
    __syncthreads();
    // Inclusive scans over the E experts (counts -> offsets; 0/1 flags -> active list): warp
    // scans, then the warp totals (integer sums: the same results as any scan order).
    const int c = expert ? s_count[tid] : 0;
    const int flag = c > 0;
    __shared__ int s_wc[E / 32], s_wf[E / 32];
    int ic = c, ifl = flag;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int yc = __shfl_up_sync(0xffffffff, ic, o), yf = __shfl_up_sync(0xffffffff, ifl, o);
        if (lane >= o) ic += yc, ifl += yf;
    }
    if (lane == 31 && expert) s_wc[warp] = ic, s_wf[warp] = ifl;
    __syncthreads();
    if (warp == 0) {
        int wc = lane < E / 32 ? s_wc[lane] : 0, wf = lane < E / 32 ? s_wf[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yc = __shfl_up_sync(0xffffffff, wc, o), yf = __shfl_up_sync(0xffffffff, wf, o);
            if (lane >= o) wc += yc, wf += yf;
        }
        if (lane < E / 32) s_wc[lane] = wc - s_wc[lane], s_wf[lane] = wf - s_wf[lane];  // exclusive
    }
    __syncthreads();
    if (expert) {
        ic += s_wc[warp];
        ifl += s_wf[warp];
        s_scan[tid] = ic;
        offsets[tid] = ic - c;
        if (tid == E - 1) offsets[E] = ic;
        if (flag) active[ifl - 1] = tid;
        if (tid == E - 1) *num_active = ifl;
    }
    __syncthreads();
    // rows: pairs ordered by (expert, token, slot) deterministically
    const int pairs = T * TOPK;
    if (tid < pairs) {
        const int e = s_top[tid];
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += s_top[j] == e;
        const int row = (s_scan[e] - (s_scan[e] - (e > 0 ? s_scan[e - 1] : 0))) + rank;
        pair_row[tid] = row;
        row_token[row] = tid / TOPK;
    }
}

// Decodes 32 NVFP4 weights (16 code bytes, two FP8 block scales) to floats; exact in FP16.
SQ_DEVICE void decode32(const uint4 codes, uint16_t sc, float* w) {
    __half2 s0, s1;
    {
        const __half h0 = __float2half(fp8_to_float(sc & 0xff)), h1 = __float2half(fp8_to_float(sc >> 8));
        s0 = __halves2half2(h0, h0);
        s1 = __halves2half2(h1, h1);
    }
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&codes);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(b[i], __NV_E2M1);
        const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&r), i < 8 ? s0 : s1);
        const float2 f = __half22float2(h);
        w[2 * i] = f.x;
        w[2 * i + 1] = f.y;
    }
}

constexpr int EW = 8;  // warps per expert-GEMV CTA

// x[m] . w for one 32-weight chunk of each routed row m, accumulated into acc[m].
SQ_DEVICE void chunk_dot(const float* w, const __nv_bfloat16* xrow, float& acc) {
    const uint4* xp = reinterpret_cast<const uint4*>(xrow);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 xv = __ldg(xp + c);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(w[c * 8 + 2 * i], xf.x, acc);
            acc = fmaf(w[c * 8 + 2 * i + 1], xf.y, acc);
        }
    }
}

// act[row, n] = bf16(silu(gate_e[n] . x) * (up_e[n] . x)) for every row of active expert e,
// x = m[row_token[row]]. grid (640 / 16, active slots). Warp w owns features 2w, 2w + 1 of the block:
// lanes 0-15 stream the gate rows and lanes 16-31 the up rows, five 32-weight chunks per row per lane,
// all loads issued before any arithmetic.
template <class M, int MAXR, int FEAT>
__global__ void __launch_bounds__(EW * 32) gate_up_kernel(const __nv_bfloat16* __restrict__ m,
                                                          const int* __restrict__ row_token,
                                                          const uint64_t* __restrict__ gw, const uint64_t* __restrict__ gs,
                                                          const float* __restrict__ g2, const uint64_t* __restrict__ uw,
                                                          const uint64_t* __restrict__ us, const float* __restrict__ u2,
                                                          const int* __restrict__ offsets, const int* __restrict__ active,
                                                          const int* __restrict__ num_active, __nv_bfloat16* act) {
    constexpr int D = M::D;
    pdl_wait();
    constexpr int N = M::EW, K = D, CHUNKS = K / 32 / 16;
    if ((int)blockIdx.y >= *num_active) return;
    const int e = active[blockIdx.y];
    const int r0 = offsets[e], rows = min(offsets[e + 1] - r0, MAXR);
    const int lane = threadIdx.x & 31, half = lane >> 4, hl = lane & 15;
    const int n0 = (blockIdx.x * EW + (threadIdx.x >> 5)) * FEAT;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(half ? uw[e] : gw[e]) + (size_t)n0 * (K / 2);
    const uint8_t* Sc = reinterpret_cast<const uint8_t*>(half ? us[e] : gs[e]) + (size_t)n0 * (K / 16);
    uint4 codes[FEAT][CHUNKS];
    uint16_t scales[FEAT][CHUNKS];
#pragma unroll
    for (int f = 0; f < FEAT; ++f)
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int k = (hl + 16 * c) * 32;
            codes[f][c] = ld_stream(W + (size_t)f * (K / 2) + k / 2);
            scales[f][c] = ld_stream_u16(Sc + (size_t)f * (K / 16) + k / 16);
        }
    const __nv_bfloat16* xrow[MAXR];
#pragma unroll
    for (int mm = 0; mm < MAXR; ++mm) xrow[mm] = m + (size_t)row_token[r0 + min(mm, rows - 1)] * K;
    float acc[FEAT][MAXR] = {};
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (hl + 16 * c) * 32;
#pragma unroll
        for (int f = 0; f < FEAT; ++f) {
            float w[32];
            decode32(codes[f][c], scales[f][c], w);
#pragma unroll
            for (int mm = 0; mm < MAXR; ++mm)
                if (mm < rows) chunk_dot(w, xrow[mm] + k, acc[f][mm]);
        }
    }
    const float sg = g2[e], su = u2[e];
    // Nothing of the successor can start before this kernel's results: signal at the end.
    pdl_launch_dependents();
#pragma unroll
    for (int f = 0; f < FEAT; ++f)
#pragma unroll
        for (int mm = 0; mm < MAXR; ++mm) {
            if (mm < rows) {
                float v = acc[f][mm];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                const float other = __shfl_xor_sync(0xffffffff, v, 16);
                if (lane == 0) act[(size_t)(r0 + mm) * N + n0 + f] = f2bf(silu(v * sg) * (other * su));
            }
        }
}

// Multi-row variant of gate_up_kernel: half-warp h of warp w owns feature 2w + h and streams both its
// gate and up rows, so each activation chunk it loads serves two weight rows. Same per-row arithmetic
// and reduction order as gate_up_kernel (chunk k = (hl + 16 c) * 32; lanes 0..15 sum, gate then up).
template <class M, int MAXR, bool CHAIN, bool NL1>
__global__ void __launch_bounds__(EW * 32) gate_up_pair_kernel(const __nv_bfloat16* __restrict__ m,
                                                               const int* __restrict__ row_token,
                                                               const uint64_t* __restrict__ gw,
                                                               const uint64_t* __restrict__ gs, const float* __restrict__ g2,
                                                               const uint64_t* __restrict__ uw,
                                                               const uint64_t* __restrict__ us, const float* __restrict__ u2,
                                                               const int* __restrict__ offsets,
                                                               const int* __restrict__ active,
                                                               const int* __restrict__ num_active, __nv_bfloat16* act) {
    constexpr int D = M::D;
    constexpr int N = M::EW, K = D, CHUNKS = K / 32 / 16;
    pdl_wait();
    // Chained: the down kernel may start now; its blocks wait on this slot's counter instead.
    if constexpr (CHAIN) pdl_launch_dependents();
    if ((int)blockIdx.y >= *num_active) return;
    const int e = active[blockIdx.y];
    const int r0 = offsets[e], rows = min(offsets[e + 1] - r0, MAXR);
    const int lane = threadIdx.x & 31, half = lane >> 4, hl = lane & 15;
    const int n = (blockIdx.x * EW + (threadIdx.x >> 5)) * 2 + half;
    const uint8_t* G = reinterpret_cast<const uint8_t*>(gw[e]) + (size_t)n * (K / 2);
    const uint8_t* GS = reinterpret_cast<const uint8_t*>(gs[e]) + (size_t)n * (K / 16);
    const uint8_t* U = reinterpret_cast<const uint8_t*>(uw[e]) + (size_t)n * (K / 2);
    const uint8_t* US = reinterpret_cast<const uint8_t*>(us[e]) + (size_t)n * (K / 16);
    uint4 gc[CHUNKS], uc[CHUNKS];
    uint16_t gsc[CHUNKS], usc[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (hl + 16 * c) * 32;
        if constexpr (NL1) {
            gc[c] = ld_stream(G + k / 2);
            uc[c] = ld_stream(U + k / 2);
            gsc[c] = ld_stream_u16(GS + k / 16);
            usc[c] = ld_stream_u16(US + k / 16);
        } else {
            gc[c] = __ldg(reinterpret_cast<const uint4*>(G + k / 2));
            uc[c] = __ldg(reinterpret_cast<const uint4*>(U + k / 2));
            gsc[c] = __ldg(reinterpret_cast<const uint16_t*>(GS + k / 16));
            usc[c] = __ldg(reinterpret_cast<const uint16_t*>(US + k / 16));
        }
    }
    const __nv_bfloat16* xrow[MAXR];
#pragma unroll
    for (int mm = 0; mm < MAXR; ++mm) xrow[mm] = m + (size_t)row_token[r0 + min(mm, rows - 1)] * K;
    float ag[MAXR] = {}, au[MAXR] = {};
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (hl + 16 * c) * 32;
        float wg[32], wu[32];
        decode32(gc[c], gsc[c], wg);
        decode32(uc[c], usc[c], wu);
#pragma unroll
        for (int mm = 0; mm < MAXR; ++mm) {
            if (mm >= rows) break;
            const uint4* xp = reinterpret_cast<const uint4*>(xrow[mm] + k);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 xv = __ldg(xp + q);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(x2[i]);
                    ag[mm] = fmaf(wg[q * 8 + 2 * i], xf.x, ag[mm]);
                    ag[mm] = fmaf(wg[q * 8 + 2 * i + 1], xf.y, ag[mm]);
                    au[mm] = fmaf(wu[q * 8 + 2 * i], xf.x, au[mm]);
                    au[mm] = fmaf(wu[q * 8 + 2 * i + 1], xf.y, au[mm]);
                }
            }
        }
    }
    if constexpr (!CHAIN) pdl_launch_dependents();
    const float sg = g2[e], su = u2[e];
#pragma unroll
    for (int mm = 0; mm < MAXR; ++mm) {
        if (mm >= rows) break;
        float g = ag[mm], u = au[mm];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            g += __shfl_xor_sync(0xffffffff, g, o);
            u += __shfl_xor_sync(0xffffffff, u, o);
        }
        if (hl == 0) act[(size_t)(r0 + mm) * N + n] = f2bf(silu(g * sg) * (u * su));
    }
    if constexpr (CHAIN) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(const_cast<int*>(active) + CHAIN_AT + blockIdx.y, 1);
    }
}

// yd[row, n] = down_e[n] . act[row] for every row of active expert e. grid (2560 / 64, active slots):
// each warp owns 8 features with 4 lanes per feature, five 32-weight chunks per lane loaded up front.
// CHAIN (launched while gate/up runs, see gate_up_pair_kernel): routing is complete, so the block loads
// its weights at once and then waits until the `parts` gate/up blocks of its slot have finished.
template <class M, int MAXR, bool CHAIN, bool NL1>
__global__ void __launch_bounds__(EW * 32) down_kernel(const __nv_bfloat16* __restrict__ act,
                                                       const uint64_t* __restrict__ dw, const uint64_t* __restrict__ ds,
                                                       const float* __restrict__ d2, const int* __restrict__ offsets,
                                                       const int* __restrict__ active, const int* __restrict__ num_active,
                                                       float* yd, int parts) {
    constexpr int D = M::D;
    if constexpr (!CHAIN) pdl_wait();
    constexpr int K = M::EW, CHUNKS = K / 32 / 4;  // 5 chunks per lane (Flash-Next)
    if ((int)blockIdx.y >= *num_active) return;
    const int e = active[blockIdx.y];
    const int r0 = offsets[e], rows = min(offsets[e + 1] - r0, MAXR);
    const int lane = threadIdx.x & 31, q = lane & 3;
    const int n = (blockIdx.x * EW + (threadIdx.x >> 5)) * 8 + (lane >> 2);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(dw[e]) + (size_t)n * (K / 2);
    const uint8_t* Sc = reinterpret_cast<const uint8_t*>(ds[e]) + (size_t)n * (K / 16);
    uint4 codes[CHUNKS];
    uint16_t scales[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (q + 4 * c) * 32;
        if constexpr (NL1) {
            codes[c] = ld_stream(W + k / 2);
            scales[c] = ld_stream_u16(Sc + k / 16);
        } else {
            codes[c] = ld_stream(W + k / 2);
            scales[c] = ld_stream_u16(Sc + k / 16);
        }
    }
    if constexpr (CHAIN) {
        if (threadIdx.x == 0) {
            const volatile int* done = active + CHAIN_AT + blockIdx.y;
            while (*done < parts) __nanosleep(64);
            __threadfence();
        }
        __syncthreads();
    }
    float acc[MAXR] = {};
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (q + 4 * c) * 32;
        float w[32];
        decode32(codes[c], scales[c], w);
#pragma unroll
        for (int mm = 0; mm < MAXR; ++mm)
            if (mm < rows) chunk_dot(w, act + (size_t)(r0 + mm) * K + k, acc[mm]);
    }
    // Nothing of the successor can start before this kernel's results: signal at the end.
    pdl_launch_dependents();
    const float s = d2[e];
#pragma unroll
    for (int mm = 0; mm < MAXR; ++mm) {
        if (mm < rows) {
            float v = acc[mm];
            v += __shfl_xor_sync(0xffffffff, v, 2);
            v += __shfl_xor_sync(0xffffffff, v, 1);
            if (q == 0) yd[(size_t)(r0 + mm) * D + n] = v * s;
        }
    }
}


// Small batches: the shared expert's down projection with its SwiGLU input computed on the fly from
// the MoE projection rows (gate at column GATE, up at UP, shared-expert gate logit at SG),
// and the routed combine in the epilogue:
//   y[t, n] = sum_k w[t, k] * yd[pair_row[t, k], n] + sigmoid(sg[t]) * (down_s[n] . swiglu(t)).
// One warp per output feature n; K = 640 = 40 chunks of 16, two per lane, loaded before the PDL wait.
template <class M, WFmt F, int MAXT>
__global__ void __launch_bounds__(256) shared_combine_kernel(const float* __restrict__ proj, int ld, int GATE, int UP, int SG, int T,
                                                              const uint8_t* __restrict__ W,
                                                              const float* __restrict__ scale,
                                                              const float* __restrict__ yd,
                                                              const int* __restrict__ pair_row,
                                                              const float* __restrict__ top_w, float* y) {
    constexpr int TOPK = M::TOPK, D = M::D;
    pdl_launch_dependents();
    constexpr int K = M::EW;
    const int lane = threadIdx.x & 31, n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint8_t* row = W + (size_t)n * K * elem_bytes<F>();
    Raw16<F> pre[2];
    float gs[2] = {1.0f, 1.0f};
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int k = (lane + 32 * c) * 16;
        if (k < K) {
            pre[c] = load_raw16<F>(row, k);
            if constexpr (F == WFmt::INT8G) gs[c] = ld_stream_f32(scale + (size_t)n * (K / GROUP) + k / GROUP);
            if constexpr (F == WFmt::MX8)
                gs[c] = ue8m0_value(reinterpret_cast<const uint8_t*>(scale)[(size_t)n * (K / 32) + k / 32]);
        }
    }
    pdl_wait();
    // The SwiGLU input bf16(silu(gate) * up) of every token, computed once per block; column k is
    // stored at k + k / 16 so the lanes' 16-column chunks fall in different banks.
    constexpr int KP = K + K / 16;
    __shared__ float xs[MAXT][KP];
    for (int i = threadIdx.x; i < T * K; i += blockDim.x) {
        const float* pr = proj + (size_t)(i / K) * ld;
        const int kk = i % K;
        xs[i / K][kk + kk / 16] = bf2f(f2bf(silu(pr[GATE + kk]) * pr[UP + kk]));
    }
    __syncthreads();
    float acc[MAXT] = {};
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int k = (lane + 32 * c) * 16;
        if (k >= K) break;
        float w[16];
        decode_raw16<F>(pre[c], w);
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[t] = fmaf(w[i] * gs[c], xs[t][k + k / 16 + i], acc[t]);
        }
    }
    // Routed sum: lanes 10 j + k load slot k of token t0 + j (three tokens per pass); the operands are
    // shuffled to every lane and added in slot order, the same arithmetic and order as combine_kernel,
    // so every batch size gives identical results.
    constexpr int TPP = 32 / TOPK;
#pragma unroll
    for (int t0 = 0; t0 < MAXT; t0 += TPP) {
        if (t0 >= T) break;
        const int tl = t0 + lane / TOPK, pidx = tl * TOPK + lane % TOPK;
        float tw = 0, yv = 0;
        if (lane < TPP * TOPK && tl < T) {
            tw = top_w[pidx];
            yv = yd[(size_t)pair_row[pidx] * D + n];
        }
#pragma unroll
        for (int j = 0; j < TPP; ++j) {
            const int t = t0 + j;
            if (t >= MAXT) break;
            float routed = 0;
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const float a = __shfl_sync(0xffffffff, tw, j * TOPK + k), b = __shfl_sync(0xffffffff, yv, j * TOPK + k);
                routed += a * b;
            }
            const float v = warp_sum(acc[t]);
            if (lane == 0 && t < T) y[(size_t)t * D + n] = routed + sigmoidf(proj[(size_t)t * ld + SG]) * v;
        }
    }
}


// ---- single-token decode: routing fused into the expert gate/up kernel ------------------------

// Softmax over the 512 router logits and top-10 (ties: lower expert), renormalized; computed by one
// warp, results in shared memory. Identical in every block that calls it.
template <class M>
SQ_DEVICE void route_one(const float* logits, int lane, int* s_top, float* s_w) {
    constexpr int E = M::E, TOPK = M::TOPK;
    float v[E / 32];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < E / 32; ++j) {
        v[j] = logits[j * 32 + lane];
        mx = fmaxf(mx, v[j]);
    }
    mx = warp_max(mx);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < E / 32; ++j) {
        v[j] = __expf(v[j] - mx);
        if (!(v[j] >= 0.0f)) v[j] = 0.0f;  // NaN logits: never pick an out-of-range expert
        sum += v[j];
    }
    sum = warp_sum(sum);
    float chosen_sum = 0;
    for (int r = 0; r < TOPK; ++r) {
        float best = -1;
        int best_i = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < E / 32; ++j)
            if (v[j] > best) {
                best = v[j];
                best_i = j * 32 + lane;
            }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, best_i, o);
            if (ob > best || (ob == best && oi < best_i)) {
                best = ob;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_top[r] = best_i;
            s_w[r] = best / sum;
        }
        chosen_sum += best / sum;
        if ((best_i & 31) == lane) v[best_i / 32] = -2;
    }
    if (lane == 0)
        for (int r = 0; r < TOPK; ++r) s_w[r] /= chosen_sum;
}

// grid (640 / 16, 10 routing slots). Each block routes the token itself, then computes
// act[slot, n] = silu(gate_e . m) * (up_e . m) for expert e = top[slot]; block (0, 0) publishes
// top_i/top_w and pair_row[k] = k for the down and combine kernels. EARLY: the dependent kernel may
// launch right after the routing (down_t1_kernel<true> routes itself and prefetches its weights).
template <class M, bool EARLY>
__global__ void __launch_bounds__(EW * 32) gate_up_t1_kernel(const __nv_bfloat16* __restrict__ m,
                                                             const float* __restrict__ logits,
                                                             const uint64_t* __restrict__ gw, const uint64_t* __restrict__ gs,
                                                             const float* __restrict__ g2, const uint64_t* __restrict__ uw,
                                                             const uint64_t* __restrict__ us, const float* __restrict__ u2,
                                                             int* top_i, float* top_w, int* pair_row,
                                                             __nv_bfloat16* act) {
    constexpr int D = M::D, TOPK = M::TOPK;
    constexpr int N = M::EW, K = D, CHUNKS = K / 32 / 16, FEAT = 2;
    __shared__ int s_top[TOPK];
    __shared__ float s_w[TOPK];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, half = lane >> 4, hl = lane & 15;
    pdl_wait();
    if (warp == 0) route_one<M>(logits, lane, s_top, s_w);
    __syncthreads();
    if (EARLY) pdl_launch_dependents();
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < TOPK) {
        top_i[threadIdx.x] = s_top[threadIdx.x];
        top_w[threadIdx.x] = s_w[threadIdx.x];
        pair_row[threadIdx.x] = threadIdx.x;
    }
    const int slot = blockIdx.y, e = s_top[slot];
    const int n0 = (blockIdx.x * EW + warp) * FEAT;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(half ? uw[e] : gw[e]) + (size_t)n0 * (K / 2);
    const uint8_t* Sc = reinterpret_cast<const uint8_t*>(half ? us[e] : gs[e]) + (size_t)n0 * (K / 16);
    uint4 codes[FEAT][CHUNKS];
    uint16_t scales[FEAT][CHUNKS];
#pragma unroll
    for (int f = 0; f < FEAT; ++f)
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int k = (hl + 16 * c) * 32;
            codes[f][c] = ld_stream(W + (size_t)f * (K / 2) + k / 2);
            scales[f][c] = ld_stream_u16(Sc + (size_t)f * (K / 16) + k / 16);
        }
    float acc[FEAT] = {};
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (hl + 16 * c) * 32;
#pragma unroll
        for (int f = 0; f < FEAT; ++f) {
            float w[32];
            decode32(codes[f][c], scales[f][c], w);
            chunk_dot(w, m + k, acc[f]);
        }
    }
    if (!EARLY) pdl_launch_dependents();
    const float sg = g2[e], su = u2[e];
#pragma unroll
    for (int f = 0; f < FEAT; ++f) {
        float v = acc[f];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        const float other = __shfl_xor_sync(0xffffffff, v, 16);
        if (lane == 0) act[(size_t)slot * N + n0 + f] = f2bf(silu(v * sg) * (other * su));
    }
}

// grid (2560 / 64, 10 slots): yd[slot, n] = down_e[n] . act[slot] with e = top_i[slot]. PRE: the
// block routes the token itself from the router logits (final: the gate/up kernel passed its own wait
// on their producer before launching this one), so the expert's weights load before the wait.
template <class M, bool PRE>
__global__ void __launch_bounds__(EW * 32) down_t1_kernel(const __nv_bfloat16* __restrict__ act,
                                                          const uint64_t* __restrict__ dw, const uint64_t* __restrict__ ds,
                                                          const float* __restrict__ d2, const int* __restrict__ top_i,
                                                          float* yd, const float* __restrict__ logits) {
    constexpr int D = M::D, TOPK = M::TOPK;
    constexpr int K = M::EW, CHUNKS = K / 32 / 4;
    __shared__ int s_top[TOPK];
    __shared__ float s_w[TOPK];
    if constexpr (PRE) {
        if (threadIdx.x < 32) route_one<M>(logits, threadIdx.x, s_top, s_w);
        __syncthreads();
    } else {
        pdl_wait();
    }
    const int slot = blockIdx.y, e = PRE ? s_top[slot] : top_i[slot];
    const int lane = threadIdx.x & 31, q = lane & 3;
    const int n = (blockIdx.x * EW + (threadIdx.x >> 5)) * 8 + (lane >> 2);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(dw[e]) + (size_t)n * (K / 2);
    const uint8_t* Sc = reinterpret_cast<const uint8_t*>(ds[e]) + (size_t)n * (K / 16);
    uint4 codes[CHUNKS];
    uint16_t scales[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (q + 4 * c) * 32;
        codes[c] = ld_stream(W + k / 2);
        scales[c] = ld_stream_u16(Sc + k / 16);
    }
    if (PRE) pdl_wait();
    float acc = 0;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int k = (q + 4 * c) * 32;
        float w[32];
        decode32(codes[c], scales[c], w);
        chunk_dot(w, act + (size_t)slot * K + k, acc);
    }
    pdl_launch_dependents();
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (q == 0) yd[(size_t)slot * D + n] = acc * d2[e];
}


// Dense NVFP4 GEMV for one token over K = 2560: y[n] = scale2 * W[n] . x, W in the checkpoint NVFP4
// layout (codes [N, 1280], block scales [N, 160]). Used for the drafter's quantized LM head. A warp
// owns two rows; lanes 0-15 and 16-31 each stream one row, five 32-weight chunks per lane.
template <class M>
__global__ void __launch_bounds__(EW * 32) nvfp4_dense_kernel(const __nv_bfloat16* __restrict__ x,
                                                              const uint8_t* __restrict__ codes,
                                                              const uint8_t* __restrict__ scales, const float* scale2,
                                                              float* y, int N) {
    constexpr int D = M::D;
    constexpr int K = D, CHUNKS = K / 32 / 16;
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, half = lane >> 4, hl = lane & 15;
    const int n = (blockIdx.x * EW + (threadIdx.x >> 5)) * 2 + half;
    const int row = min(n, N - 1);
    const uint8_t* W = codes + (size_t)row * (K / 2);
    const uint8_t* Sc = scales + (size_t)row * (K / 16);
    uint4 c[CHUNKS];
    uint16_t sc[CHUNKS];
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const int k = (hl + 16 * i) * 32;
        c[i] = ld_stream(W + k / 2);
        sc[i] = ld_stream_u16(Sc + k / 16);
    }
    pdl_wait();
    float acc = 0;
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const int k = (hl + 16 * i) * 32;
        float w[32];
        decode32(c[i], sc[i], w);
        chunk_dot(w, x + k, acc);
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (hl == 0 && n < N) y[n] = acc * *scale2;
}

}  // namespace

extern "C" int quench6k_moe_tile_rows() { return BM; }

extern "C" cudaError_t quench6k_moe_route(const float* logits, int ld, int T, int* top_i, float* top_w, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (T == 0) return cudaSuccess;
        SQ_CHECK_LAUNCH(sq_launch(route_kernel<M>, (T + 7) / 8, 256, 0, st, logits, ld, T, top_i, top_w));
        SQ_RETURN_LAUNCH();
    });
}

// Groups the T*10 routed pairs by expert. Scratch: counts/cursor [512], offsets [513],
// tile_expert/tile_row [max tiles], num_tiles [1], pair_row [T*10].
extern "C" cudaError_t quench6k_moe_plan(const int* top_i, int T, int* counts, int* cursor, int* offsets, int* tile_expert,
                                       int* tile_row, int* num_tiles, int* pair_row, int tile_rows, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        const int pairs = T * TOPK;
        cudaError_t err = cudaMemsetAsync(counts, 0, E * sizeof(int), st);
        if (err != cudaSuccess) return err;
        if (pairs > 0) SQ_CHECK_LAUNCH(sq_launch(count_kernel, (pairs + 255) / 256, 256, 0, st, top_i, pairs, counts));
        SQ_CHECK_LAUNCH(sq_launch(plan_kernel<M>, 1, E, 0, st, counts, offsets, cursor, tile_expert, tile_row, num_tiles, tile_rows));
        if (pairs > 0) SQ_CHECK_LAUNCH(sq_launch(scatter_kernel, (pairs + 255) / 256, 256, 0, st, top_i, pairs, cursor, pair_row));
        SQ_RETURN_LAUNCH();
    });
}

extern "C" cudaError_t quench6k_moe_gather(const void* m, const int* pair_row, int T, void* xs, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (T == 0) return cudaSuccess;
        SQ_CHECK_LAUNCH(sq_launch(gather_kernel<M>, T * TOPK, 128, 0, st, static_cast<const __nv_bfloat16*>(m), pair_row, T * TOPK,
                                                static_cast<__nv_bfloat16*>(xs)));
        SQ_RETURN_LAUNCH();
    });
}

extern "C" cudaError_t quench6k_moe_nvfp4_gemm(const void* xs, const uint64_t* w_ptr, const uint64_t* s_ptr,
                                             const float* ws2, const int* offsets, const int* tile_expert,
                                             const int* tile_row, const int* num_tiles, int max_tiles, float* y, int N,
                                             int K, cudaStream_t st) {
    if (K % BK != 0 || max_tiles == 0) return max_tiles == 0 ? cudaSuccess : cudaErrorInvalidValue;
    SQ_CHECK_LAUNCH(sq_launch(nvfp4_gemm_kernel, dim3((N + BN - 1) / BN, max_tiles), THREADS, 0, st, 
        static_cast<const __nv_bfloat16*>(xs), w_ptr, s_ptr, ws2, offsets, tile_expert, tile_row, num_tiles, y, N, K));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_swiglu(const float* gate, const float* up, int ld, int width, void* act, size_t count,
                                     cudaStream_t st) {
    if (count == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(swiglu_kernel, (unsigned)((count + 255) / 256), 256, 0, st, gate, up, ld, width, static_cast<__nv_bfloat16*>(act),
                                                                    count));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_moe_combine(const float* yd, const int* pair_row, const float* top_w, const float* sg,
                                          int ld_sg, const float* sh, float* y, int T, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (T == 0) return cudaSuccess;
        SQ_CHECK_LAUNCH(sq_launch(combine_kernel<M, float>, dim3(T, D / 256), 256, 0, st, yd, pair_row, top_w, sg, ld_sg, sh, y));
        SQ_RETURN_LAUNCH();
    });
}

// As quench6k_moe_combine with BF16 expert outputs.
extern "C" cudaError_t quench6k_moe_combine_bf16(const void* yd, const int* pair_row, const float* top_w, const float* sg,
                                               int ld_sg, const float* sh, float* y, int T, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (T == 0) return cudaSuccess;
        SQ_CHECK_LAUNCH(sq_launch(combine_kernel<M, __nv_bfloat16>, dim3(T, D / 256), 256, 0, st, static_cast<const __nv_bfloat16*>(yd), pair_row,
                                  top_w, sg, ld_sg, sh, y));
        SQ_RETURN_LAUNCH();
    });
}

extern "C" cudaError_t quench6k_moe_active(const int* counts, int* active, int* num_active, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        SQ_CHECK_LAUNCH(sq_launch(active_kernel<M>, 1, E, 0, st, counts, active, num_active));
        SQ_RETURN_LAUNCH();
    });
}

extern "C" int quench6k_moe_small_tokens() { return SMALL_T; }

extern "C" cudaError_t quench6k_moe_route_small(const float* logits, int ld, int T, int* top_i, float* top_w, int* offsets,
                                              int* pair_row, int* row_token, int* active, int* num_active,
                                              cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (T == 0 || T > SMALL_T) return T == 0 ? cudaSuccess : cudaErrorInvalidValue;
        SQ_CHECK_LAUNCH(sq_launch(route_small_kernel<M>, 1, 512, 0, st, logits, ld, T, top_i, top_w, offsets, pair_row, row_token, active, num_active));
        SQ_RETURN_LAUNCH();
    });
}

// gate/up tables: [codes, scales] u64 x 512 each and weight_scale_2 f32 x 512. T bounds the rows per expert.
extern "C" cudaError_t quench6k_moe_gate_up_small(const void* m, const int* row_token, const uint64_t* gw,
                                                const uint64_t* gs, const float* g2, const uint64_t* uw,
                                                const uint64_t* us, const float* u2, const int* offsets,
                                                const int* active, const int* num_active, int max_active, int T,
                                                void* act, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (max_active == 0) return cudaSuccess;
        // Two features per warp, each half-warp streaming one feature's gate and up rows.
        const dim3 grid(EWID / (EW * 2), max_active);
        const auto* x = static_cast<const __nv_bfloat16*>(m);
        auto* a = static_cast<__nv_bfloat16*>(act);
        const bool chain = sq_variant("moe.chain", 1) != 0;
        const bool nl1 = sq_variant("moe.nl1", 1) != 0;
    #define SQ_GU(R) SQ_CHECK_LAUNCH(sq_launch(chain ? (nl1 ? gate_up_pair_kernel<M, R, true, true> : gate_up_pair_kernel<M, R, true, false>) : (nl1 ? gate_up_pair_kernel<M, R, false, true> : gate_up_pair_kernel<M, R, false, false>), grid, EW * 32, 0, st, x, row_token, gw, gs, g2, uw, us, u2, offsets, active, num_active, a))
        // A 5-row instance (kbench rows.gu, full model: -3.5% per 5-row step); exact 3 and 7 measured slower, 6 no faster.
        const int R = sq_rows(T, "rows.gu", 1 << 5);
        if (R <= 1) SQ_GU(1);
        else if (R <= 2) SQ_GU(2);
        else if (R <= 4) SQ_GU(4);
        else if (R <= 5) SQ_GU(5);
        else if (R <= 8) SQ_GU(8);
        else SQ_GU(16);
    #undef SQ_GU
        SQ_RETURN_LAUNCH();
    });
}

extern "C" cudaError_t quench6k_moe_down_small(const void* act, const uint64_t* dw, const uint64_t* ds, const float* d2,
                                             const int* offsets, const int* active, const int* num_active,
                                             int max_active, int T, float* yd, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (max_active == 0) return cudaSuccess;
        const dim3 grid(D / (EW * 8), max_active);
        const auto* x = static_cast<const __nv_bfloat16*>(act);
        const bool chain = sq_variant("moe.chain", 1) != 0;
        const int parts = EWID / (EW * 2);  // gate/up blocks per slot
        const bool nl1 = sq_variant("moe.nl1", 1) != 0;
    #define SQ_DN(R) SQ_CHECK_LAUNCH(sq_launch(chain ? (nl1 ? down_kernel<M, R, true, true> : down_kernel<M, R, true, false>) : (nl1 ? down_kernel<M, R, false, true> : down_kernel<M, R, false, false>), grid, EW * 32, 0, st, x, dw, ds, d2, offsets, active, num_active, yd, parts))
        if (T <= 1) SQ_DN(1);
        else if (T <= 2) SQ_DN(2);
        else if (T <= 4) SQ_DN(4);
        else if (T <= 8) SQ_DN(8);
        else SQ_DN(16);
    #undef SQ_DN
        SQ_RETURN_LAUNCH();
    });
}

// fmt 0 BF16, 3 INT8 (scale per 64) or 4 MXFP8 shared-expert down weights [2560, 640].
extern "C" cudaError_t quench6k_moe_shared_combine(int fmt, const float* proj, int ld, int gate, int up, int sg, int T, const void* w,
                                                 const float* scale, const float* yd, const int* pair_row,
                                                 const float* top_w, float* y, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if (T == 0) return cudaSuccess;
        if (T > SMALL_T) return cudaErrorInvalidValue;
        const auto* w8 = static_cast<const uint8_t*>(w);
    #define SQ_SC(FMT, R) SQ_CHECK_LAUNCH(sq_launch(shared_combine_kernel<M, FMT, R>, D / 8, 256, 0, st, proj, ld, gate, up, sg, T, w8, scale, yd, pair_row, top_w, y))
    #define SQ_SC_T(FMT) \
        if (T <= 1) SQ_SC(FMT, 1); \
        else if (T <= 2) SQ_SC(FMT, 2); \
        else if (T <= 4) SQ_SC(FMT, 4); \
        else if (T <= 8) SQ_SC(FMT, 8); \
        else SQ_SC(FMT, 16);
        if (fmt == 0) {
            SQ_SC_T(WFmt::BF16)
        } else if (fmt == 3) {
            SQ_SC_T(WFmt::INT8G)
        } else if (fmt == 4) {
            SQ_SC_T(WFmt::MX8)
        } else {
            return cudaErrorInvalidValue;
        }
    #undef SQ_SC_T
    #undef SQ_SC
        SQ_RETURN_LAUNCH();
    });
}

// Single-token MoE experts: routing (from the router logits row) fused into gate/up, then down.
// Writes top_i, top_w, pair_row (= slot) and yd [10, 2560] for quench6k_moe_shared_combine.
extern "C" cudaError_t quench6k_moe_experts_t1(const void* m, const float* logits, const uint64_t* gw, const uint64_t* gs,
                                            const float* g2, const uint64_t* uw, const uint64_t* us, const float* u2,
                                            const uint64_t* dw, const uint64_t* ds, const float* d2, int* top_i,
                                            float* top_w, int* pair_row, void* act, float* yd, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        const auto* mb = static_cast<const __nv_bfloat16*>(m);
        auto* ab = static_cast<__nv_bfloat16*>(act);
        // moe.t1_prefetch (kbench variant): the down kernel routes itself and prefetches its weights while
        // gate/up runs.
        if (sq_variant("moe.t1_prefetch", 0)) {
            SQ_CHECK_LAUNCH(sq_launch(gate_up_t1_kernel<M, true>, dim3(EWID / (EW * 2), TOPK), EW * 32, 0, st, mb, logits, gw, gs, g2, uw, us,
                                      u2, top_i, top_w, pair_row, ab));
            SQ_CHECK_LAUNCH(sq_launch(down_t1_kernel<M, true>, dim3(D / (EW * 8), TOPK), EW * 32, 0, st, static_cast<const __nv_bfloat16*>(ab),
                                      dw, ds, d2, static_cast<const int*>(top_i), yd, logits));
        } else {
            SQ_CHECK_LAUNCH(sq_launch(gate_up_t1_kernel<M, false>, dim3(EWID / (EW * 2), TOPK), EW * 32, 0, st, mb, logits, gw, gs, g2, uw, us,
                                      u2, top_i, top_w, pair_row, ab));
            SQ_CHECK_LAUNCH(sq_launch(down_t1_kernel<M, false>, dim3(D / (EW * 8), TOPK), EW * 32, 0, st, static_cast<const __nv_bfloat16*>(ab),
                                      dw, ds, d2, static_cast<const int*>(top_i), yd, logits));
        }
        SQ_RETURN_LAUNCH();
    });
}

// The two halves of quench6k_moe_experts_t1, for edits of the activations between them.
extern "C" cudaError_t quench6k_moe_t1_gate_up(const void* m, const float* logits, const uint64_t* gw, const uint64_t* gs,
                                            const float* g2, const uint64_t* uw, const uint64_t* us, const float* u2,
                                            int* top_i, float* top_w, int* pair_row, void* act, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        SQ_CHECK_LAUNCH(sq_launch(gate_up_t1_kernel<M, false>, dim3(EWID / (EW * 2), TOPK), EW * 32, 0, st,
                                  static_cast<const __nv_bfloat16*>(m), logits, gw, gs, g2, uw, us, u2, top_i, top_w, pair_row,
                                  static_cast<__nv_bfloat16*>(act)));
        SQ_RETURN_LAUNCH();
    });
}

extern "C" cudaError_t quench6k_moe_t1_down(const void* act, const uint64_t* dw, const uint64_t* ds, const float* d2,
                                         const int* top_i, float* yd, const float* logits, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        SQ_CHECK_LAUNCH(sq_launch(down_t1_kernel<M, false>, dim3(D / (EW * 8), TOPK), EW * 32, 0, st,
                                  static_cast<const __nv_bfloat16*>(act), dw, ds, d2, top_i, yd, logits));
        SQ_RETURN_LAUNCH();
    });
}

namespace {

// ---- draft head shortlist: a 1-bit sketch of the head ranks the vocabulary, the exact NVFP4 rows
// rescore each slice's best candidates ------------------------------------------------------------

constexpr int SK_SLICE = 8192, SK_PICK = 8, SK_ROWS = 1;  // rows per sketch thread
// 64-wide column groups of the head
template <class M>
constexpr int SK_GROUPS_OF = M::D / 64;

// masks [group][row]: bit i = (w[row, 64 group + i] >= 0); scales [group][row] = mean |w| of the group.
template <class M>
__global__ void build_sketch_kernel(const __nv_bfloat16* __restrict__ w, unsigned long long* masks, __half* scales, int N) {
    constexpr int D = M::D, SK_GROUPS = SK_GROUPS_OF<M>;
    const size_t item = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (item >= (size_t)N * SK_GROUPS) return;
    const int row = (int)(item % N), g = (int)(item / N);
    const __nv_bfloat16* p = w + (size_t)row * D + g * 64;
    unsigned long long m = 0;
    float sum = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float v = bf2f(p[i]);
        sum += fabsf(v);
        if (v >= 0.0f) m |= 1ull << i;
    }
    masks[item] = m;
    scales[item] = __float2half(sum / 64.0f);
}

// y[row] = sum_g scale_g (2 sum_{bits} x - sum_g x): one row per thread. The block first tabulates,
// for each group and 4-bit position, the sum of x over each of the 16 bit patterns (40 KB), so a
// group costs 16 lookups; every lane reads the same 16-entry table at a time (no bank conflicts).
template <class M>
__global__ void __launch_bounds__(256) sketch_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const unsigned long long* __restrict__ masks,
                                                          const __half* __restrict__ scales, float* y, int N) {
    constexpr int SK_GROUPS = SK_GROUPS_OF<M>;
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float lut[SK_GROUPS * 16][16];  // [group * 16 + nibble position][pattern]
    __shared__ float gsum[SK_GROUPS];
    for (int e = threadIdx.x; e < SK_GROUPS * 16 * 16; e += blockDim.x) {
        const int pos = e / 16, pat = e % 16;
        const __nv_bfloat16* xp = x + pos * 4;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (pat >> i & 1) v += bf2f(xp[i]);
        lut[pos][pat] = v;
    }
    __syncthreads();
    if (threadIdx.x < SK_GROUPS) {
        float t = 0.0f;
        for (int p = 0; p < 16; ++p) t += lut[threadIdx.x * 16 + p][15];
        gsum[threadIdx.x] = t;
    }
    __syncthreads();
    for (int rr = 0; rr < SK_ROWS; ++rr) {
        const int row = (blockIdx.x * SK_ROWS + rr) * blockDim.x + threadIdx.x;
        if (row >= N) return;
        float acc = 0.0f;
        constexpr int GB = 8;
        for (int g0 = 0; g0 < SK_GROUPS; g0 += GB) {
            unsigned long long m[GB];
            float sc[GB];
#pragma unroll
            for (int j = 0; j < GB; ++j) {
                m[j] = __ldg(masks + (size_t)(g0 + j) * N + row);
                sc[j] = __half2float(__ldg(scales + (size_t)(g0 + j) * N + row));
            }
#pragma unroll
            for (int j = 0; j < GB; ++j) {
                const int g = g0 + j;
                float sel = 0.0f;
#pragma unroll
                for (int p = 0; p < 16; ++p) sel += lut[g * 16 + p][(m[j] >> (4 * p)) & 15];
                acc = fmaf(sc[j], 2.0f * sel - gsum[g], acc);
            }
        }
        y[row] = acc;
    }
}

// One block per slice of SK_SLICE rows: the SK_PICK best sketch logits, each rescored exactly with its
// NVFP4 row (one warp per candidate); writes the slice's best (exact logit, row).
template <class M>
__global__ void __launch_bounds__(256) draft_pick_kernel(const float* __restrict__ ys, int N,
                                                         const __nv_bfloat16* __restrict__ x,
                                                         const uint8_t* __restrict__ codes,
                                                         const uint8_t* __restrict__ scales, const float* scale2,
                                                         float* best_v, int* best_i, float* all_v, int* all_i) {
    constexpr int D = M::D;
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float wv[8];
    __shared__ int wi[8], picks[SK_PICK];
    __shared__ float exact[SK_PICK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int base = blockIdx.x * SK_SLICE;
    constexpr int PER = SK_SLICE / 256;
    float v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int r = base + tid + 256 * j;
        v[j] = r < N ? __ldcg(ys + r) : -INFINITY;
    }
    for (int p = 0; p < SK_PICK; ++p) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (v[j] > bv) {
                bv = v[j];
                bi = base + tid + 256 * j;
            }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            wv[warp] = bv;
            wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float b = wv[0];
            int ib = wi[0];
            for (int w = 1; w < 8; ++w)
                if (wv[w] > b || (wv[w] == b && wi[w] < ib)) {
                    b = wv[w];
                    ib = wi[w];
                }
            picks[p] = b == -INFINITY ? -1 : ib;
        }
        __syncthreads();
        const int pick = picks[p];
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (base + tid + 256 * j == pick) v[j] = -INFINITY;
    }
    // Exact NVFP4 logit of candidate `warp`: 80 chunks of 32 weights over the lanes.
    {
        const int r = picks[warp];
        float acc = 0.0f;
        if (r >= 0) {
            const uint8_t* W = codes + (size_t)r * (D / 2);
            const uint8_t* Sc = scales + (size_t)r * (D / 16);
            for (int c = lane; c < D / 32; c += 32) {
                const uint4 cd = __ldg(reinterpret_cast<const uint4*>(W + c * 16));
                const uint16_t sc = __ldg(reinterpret_cast<const uint16_t*>(Sc + c * 2));
                float w[32];
                decode32(cd, sc, w);
                chunk_dot(w, x + c * 32, acc);
            }
            acc = warp_sum(acc) * *scale2;
        }
        if (lane == 0) {
            exact[warp] = r >= 0 ? acc : -INFINITY;
            // Every rescored candidate, for sampled drafts.
            all_v[blockIdx.x * SK_PICK + warp] = r >= 0 ? acc : -INFINITY;
            all_i[blockIdx.x * SK_PICK + warp] = r;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float b = -INFINITY;
        int ib = 0x7fffffff;
        for (int p = 0; p < SK_PICK; ++p)
            if (picks[p] >= 0 && (exact[p] > b || (exact[p] == b && picks[p] < ib))) {
                b = exact[p];
                ib = picks[p];
            }
        best_v[blockIdx.x] = b;
        best_i[blockIdx.x] = ib;
    }
}

// Greedy: the best slice winner. Sampled (sp->draft_sampled): a draw from the drafter's distribution q
// over every rescored candidate (all_v / all_i, `count`), built like the target sampler's: softmax at
// the temperature over the top k, cut at top_p, renormalized; q goes to *qd for the verifier.
__global__ void draft_final_kernel(const float* __restrict__ best_v, const int* __restrict__ best_i, int slices, int* out,
                                   const float* __restrict__ all_v, const int* __restrict__ all_i, int count, SampleParams* sp,
                                   DraftQ* qd) {
    pdl_launch_dependents();
    pdl_wait();
    const int lane = threadIdx.x;
    if (sp != nullptr && sp->draft_sampled && qd != nullptr) {
        // Top k candidates by repeated warp argmax (count <= 32 * 8).
        constexpr int PER = 8;
        float v[PER];
        int id[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int c = lane + 32 * j;
            const bool ok = c < count && all_i[c] >= 0;
            v[j] = ok ? all_v[c] : -INFINITY;
            id[j] = ok ? all_i[c] : 0x7fffffff;
        }
        __shared__ float tv[DRAFT_Q_MAX];
        __shared__ int ti[DRAFT_Q_MAX];
        const int k = min(min(sp->k, DRAFT_Q_MAX), count);
        int got = 0;
        for (; got < k; ++got) {
            float bv = -INFINITY;
            int bi = 0x7fffffff, bj = -1;
#pragma unroll
            for (int j = 0; j < PER; ++j)
                if (v[j] > bv || (v[j] == bv && id[j] < bi)) bv = v[j], bi = id[j], bj = j;
            float wv = bv;
            int wi = bi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, wv, o);
                const int oi = __shfl_xor_sync(0xffffffff, wi, o);
                if (ov > wv || (ov == wv && oi < wi)) wv = ov, wi = oi;
            }
            if (wv == -INFINITY) break;
            if (bj >= 0 && bi == wi && bv == wv) v[bj] = -INFINITY;  // the owner drops it
            if (lane == 0) tv[got] = wv, ti[got] = wi;
        }
        __syncwarp();
        // The proposal distribution, warp-parallel in FP32 (lanes own candidates lane and lane + 32):
        // softmax at the draft temperature, cut to the top_p prefix and above min_p of the best, then
        // one draw. Any proposal keeps sampled rounds exact, as long as the verifier sees these
        // probabilities (qd), which it does.
        const float t = fmaxf(sp->temperature * sp->draft_sampled / 100.0f, 1e-4f);
        float p[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = lane + 32 * h;
            p[h] = i < got ? __expf((tv[i] - tv[0]) / t) : 0.0f;
        }
        // Inclusive prefix sums over candidate order (i = 32 h + lane).
        auto scan = [&](float x) {
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float y = __shfl_up_sync(0xffffffff, x, o);
                if (lane >= o) x += y;
            }
            return x;
        };
        float c0 = scan(p[0]);
        const float half0 = __shfl_sync(0xffffffff, c0, 31);
        float c1 = scan(p[1]) + half0;
        const float total = __shfl_sync(0xffffffff, c1, 31);
        int keep = got;
        if (sp->top_p < 1.0f) {
            const unsigned b0 = __ballot_sync(0xffffffff, lane < got && c0 / total >= sp->top_p);
            const unsigned b1 = __ballot_sync(0xffffffff, lane + 32 < got && c1 / total >= sp->top_p);
            if (b0) keep = min(keep, __ffs(b0));
            else if (b1) keep = min(keep, 32 + __ffs(b1));
        }
        {
            const float p0 = __shfl_sync(0xffffffff, p[0], 0);
            const unsigned m0 = __ballot_sync(0xffffffff, lane >= 1 && lane < keep && p[0] < sp->min_p * p0);
            const unsigned m1 = __ballot_sync(0xffffffff, lane + 32 < keep && p[1] < sp->min_p * p0);
            if (m0) keep = __ffs(m0) - 1;
            else if (m1) keep = 32 + __ffs(m1) - 1;
        }
        const float mass = keep == 0 ? 0.0f : keep <= 32 ? __shfl_sync(0xffffffff, c0, keep - 1) : __shfl_sync(0xffffffff, c1, keep - 33);
        float u = 0.0f;
        if (lane == 0) u = (float)sample_uniform(sp);
        const float rem = mass * __shfl_sync(0xffffffff, u, 0);
        // The first candidate whose inclusive sum reaches rem (the last kept one otherwise).
        const unsigned r0 = __ballot_sync(0xffffffff, lane < keep && c0 >= rem);
        const unsigned r1 = __ballot_sync(0xffffffff, lane + 32 < keep && c1 >= rem);
        const int pick = r0 ? __ffs(r0) - 1 : r1 ? 32 + __ffs(r1) - 1 : max(keep - 1, 0);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = lane + 32 * h;
            if (i < keep) qd->ids[i] = ti[i], qd->probs[i] = p[h] / mass;
        }
        if (lane == 0) {
            qd->count = keep;
            *out = got > 0 ? ti[pick] : best_i[0];
        }
        return;
    }
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int s = lane; s < slices; s += 32)
        if (best_v[s] > bv || (best_v[s] == bv && best_i[s] < bi)) {
            bv = best_v[s];
            bi = best_i[s];
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) *out = bi;
}

}  // namespace

extern "C" size_t quench6k_draft_sketch_bytes(int N) {
    return sq_with_shape([&](auto m) { return (size_t)N * SK_GROUPS_OF<decltype(m)> * (8 + 2); });
}
extern "C" int quench6k_draft_slices(int N) { return (N + SK_SLICE - 1) / SK_SLICE; }
extern "C" int quench6k_draft_picks() { return SK_PICK; }

// sketch: quench6k_draft_sketch_bytes(N) bytes (masks, then scales), from the BF16 head w [N, 2560].
extern "C" cudaError_t quench6k_build_draft_sketch(const void* w, void* sketch, int N, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        auto* masks = static_cast<unsigned long long*>(sketch);
        auto* sc = reinterpret_cast<__half*>(masks + (size_t)N * SK_GROUPS_OF<M>);
        const size_t items = (size_t)N * SK_GROUPS_OF<M>;
        build_sketch_kernel<M><<<(unsigned)((items + 255) / 256), 256, 0, st>>>(static_cast<const __nv_bfloat16*>(w), masks, sc, N);
        return cudaGetLastError();
    });
}

// Draft token for one hidden row x: sketch ranking (logits into ys [N]), per-slice NVFP4 rescoring of
// the best candidates (pick: 2 * slices words), argmax into *out.
extern "C" cudaError_t quench6k_draft_head_argmax(const void* x, const void* sketch, const void* codes, const void* scales,
                                                const float* scale2, float* ys, void* pick, int N, int* out, void* params,
                                                void* q, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        if ((N + SK_SLICE - 1) / SK_SLICE * SK_PICK > 32 * 8) return cudaErrorInvalidValue;
        const auto* xb = static_cast<const __nv_bfloat16*>(x);
        const auto* masks = static_cast<const unsigned long long*>(sketch);
        const auto* sc = reinterpret_cast<const __half*>(masks + (size_t)N * SK_GROUPS_OF<M>);
        const int slices = (N + SK_SLICE - 1) / SK_SLICE;
        float* bv = static_cast<float*>(pick);
        int* bi = reinterpret_cast<int*>(bv + slices);
        float* av = reinterpret_cast<float*>(bi + slices);
        int* ai = reinterpret_cast<int*>(av + slices * SK_PICK);
        SQ_CHECK_LAUNCH(sq_launch(sketch_gemv_kernel<M>, (N + 256 * SK_ROWS - 1) / (256 * SK_ROWS), 256, 0, st, xb, masks, sc, ys, N));
        // Launched without PDL: reading the sketch logits right behind their producer under PDL gave stale
        // values (the buffer is rewritten for every draft).
        draft_pick_kernel<M><<<slices, 256, 0, st>>>(static_cast<const float*>(ys), N, xb, static_cast<const uint8_t*>(codes),
                                                   static_cast<const uint8_t*>(scales), scale2, bv, bi, av, ai);
        SQ_CHECK_LAUNCH(sq_launch(draft_final_kernel, 1, 32, 0, st, static_cast<const float*>(bv), static_cast<const int*>(bi), slices, out,
                                  static_cast<const float*>(av), static_cast<const int*>(ai), slices * SK_PICK, static_cast<SampleParams*>(params),
                                  static_cast<DraftQ*>(q)));
        SQ_RETURN_LAUNCH();
    });
}

extern "C" cudaError_t quench6k_nvfp4_dense_gemv(const void* x, const void* codes, const void* scales, const float* scale2,
                                               float* y, int N, cudaStream_t st) {
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {
        using M = decltype(sq_shape_);
        [[maybe_unused]] constexpr int E = M::E;
        [[maybe_unused]] constexpr int TOPK = M::TOPK;
        [[maybe_unused]] constexpr int D = M::D;
        [[maybe_unused]] constexpr int EWID = M::EW;
        SQ_CHECK_LAUNCH(sq_launch(nvfp4_dense_kernel<M>, (N + 2 * EW - 1) / (2 * EW), EW * 32, 0, st,
                                  static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(codes),
                                  static_cast<const uint8_t*>(scales), scale2, y, N));
        SQ_RETURN_LAUNCH();
    });
}
