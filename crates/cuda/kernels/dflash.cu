// DFlash 2 block drafters: five dense layers that draft a block of positions ([x, mask x (BLOCK - 1)]) in one
// pass, attending to K/V of the target's features at earlier positions (a ring of the last 2048), with two-tap
// dynamic convolutions around each sublayer and a candidate selector that walks one path through the top 16
// tokens of each position. Two drafters, one set of kernels templated over the drafter's shape:
// - Qwen3.8 Flash-Next's (incoai/Qwen3.8-Flash-Next-DFlash2): D 2560, blocks of 8, one sequence per launch,
//   theta 1e4, eps 1e-6.
// - Muse Glimmer 1.5's (Muse-Glimmer-1.5-30B-NVFP4-assistant): D 6656, blocks of 16, several sequences per
//   launch (rows sequence by sequence), theta 5e5 with the rotary angles in FP64, eps 1e-5.
//
// The drafter header (int32): [LO] first position held by the ring, [CTX] position of the first context row of
// this step, [BLK] position of the block's first token, [TOK ..] the block's tokens; Muse's adds [C] context
// rows of the step and [ROW0] their first row in the target's tap buffer, one header of MU_HDR words per
// sequence.

#include <cuda_fp8.h>

#include "mma.cuh"
#include "qwen_shape.cuh"

namespace {

constexpr int TAPS = 5, QH = 32, KVH = 8, HD = 128, RING = 2048, WINDOW = 2048;
constexpr int GROUP = 16, RANK = 256, CAND = 16;
constexpr int H_LO = 0, H_CTX = 1, H_BLK = 2, H_TOK = 3;

struct FnDraft {
    static constexpr bool MUSE = false;
    static constexpr int D = 2560, BLOCK = 8, SPLITS = 64, HDR = 3 + BLOCK;
    static constexpr float EPS = 1e-6f;
};
struct MuDraft {
    static constexpr bool MUSE = true;
    static constexpr int D = 6656, BLOCK = 16, SPLITS = 16, HDR = 32;
    static constexpr float EPS = 1e-5f;
    static constexpr double THETA = 500000.0;
};
constexpr int MU_C = H_TOK + MuDraft::BLOCK, MU_ROW0 = MU_C + 1;
constexpr int MU_LAYERS = 5;

using bf16 = __nv_bfloat16;

// ---- Flash-Next only -------------------------------------------------------------------------------------------

constexpr int FN_H = 4 * FnDraft::D;

// out[r, tap, :] = mean over the 4 residual streams of h[r] (the completed output of a target layer).
__global__ void tap_kernel(const float* __restrict__ h, __nv_bfloat16* __restrict__ out, int tap) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int D = FnDraft::D;
    const int r = blockIdx.x;
    const float* row = h + (size_t)r * FN_H;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        out[((size_t)r * TAPS + tap) * D + d] = f2bf(0.25f * (row[d] + row[D + d] + row[2 * D + d] + row[3 * D + d]));
}

// The block's token embeddings: h[i, :] = table[tokens[i]] (FP32 rows of D).
__global__ void embed_kernel(const int* __restrict__ tokens, const __nv_bfloat16* __restrict__ table, float* __restrict__ h) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int D = FnDraft::D;
    const __nv_bfloat16* row = table + (size_t)tokens[blockIdx.x] * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) h[(size_t)blockIdx.x * D + d] = bf2f(row[d]);
}

// Positions of a drafting step from the round control: c context rows end at the next token's position,
// where the block starts with that token followed by mask tokens.
__global__ void header_kernel(const int* __restrict__ p, const int* __restrict__ x, int c, int* hdr, int mask) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = threadIdx.x;
    if (i == 0) {
        hdr[H_CTX] = *p - c;
        hdr[H_BLK] = *p;
    }
    if (i < FnDraft::BLOCK) hdr[H_TOK + i] = i == 0 ? *x : mask;
}

// ---- shared -----------------------------------------------------------------------------------------------------

// Qwen3 RMSNorm (weight w, not 1 + w): out[r] = w * bf16(x[r] / rms(x[r])).
template <class S>
__global__ void rmsnorm_kernel(const float* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int ldo) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int D = S::D;
    __shared__ float scratch[32];
    const float* row = x + (size_t)blockIdx.x * ldx;
    float ss = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += row[d] * row[d];
    const float r = rsqrtf(block_sum(ss, scratch) / D + S::EPS);
    for (int d = threadIdx.x; d < D; d += blockDim.x) out[(size_t)blockIdx.x * ldo + d] = f2bf(bf2f(w[d]) * bf2f(f2bf(row[d] * r)));
}

// Two-tap dynamic convolution over the block rows (row r is column r % BLOCK of its block): y[r, c] =
// sum_o (base[o, c] + dyn[r, o, c / 16]) x[r - o, c] over the taps o with r % BLOCK >= o, dyn[r, o, g] at
// dyn + r * ld_dyn + o * D / 16 + g. ADD: y is FP32 and accumulates.
template <class S, bool IN_BF16, bool ADD>
__global__ void conv_kernel(const void* __restrict__ x, const float* __restrict__ dyn, int ld_dyn, const __nv_bfloat16* __restrict__ base, void* y) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int D = S::D;
    const int r = blockIdx.x, t = r % S::BLOCK;
    auto xv = [&](int rr, int c) {
        return IN_BF16 ? bf2f(static_cast<const __nv_bfloat16*>(x)[(size_t)rr * D + c]) : static_cast<const float*>(x)[(size_t)rr * D + c];
    };
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (t - o < 0) continue;
            const float k = bf2f(base[o * D + c]) + dyn[(size_t)r * ld_dyn + o * (D / GROUP) + c / GROUP];
            v += k * xv(r - o, c);
        }
        if (ADD) static_cast<float*>(y)[(size_t)r * D + c] += v;
        else static_cast<__nv_bfloat16*>(y)[(size_t)r * D + c] = f2bf(v);
    }
}

// One head row (128 threads, d = threadIdx.x) through the per-head RMSNorm with gain w and rotate-half RoPE at
// position pos: Flash-Next's theta 1e4 in FP32, Muse's theta 5e5 with the angle in FP64.
template <class S>
SQ_DEVICE float head_norm_rope(float v, const __nv_bfloat16* __restrict__ w, int pos, float* vals, float* scratch) {
    const int d = threadIdx.x;
    const float rr = rsqrtf(block_sum(v * v, scratch) / HD + S::EPS);
    vals[d] = bf2f(w[d]) * bf2f(f2bf(v * rr));
    __syncthreads();
    const int i = d % (HD / 2);
    float sn, cs;
    if constexpr (S::MUSE) {
        double sd, cd;
        sincos((double)pos * pow(S::THETA, -(double)(2 * i) / (double)HD), &sd, &cd);
        sn = (float)sd;
        cs = (float)cd;
    } else {
        const float inv_freq = 1.0f / powf(10000.0f, (float)(2 * i) / (float)HD);
        sincosf((float)pos * inv_freq, &sn, &cs);
    }
    const float other = d < HD / 2 ? -vals[d + HD / 2] : vals[d - HD / 2];
    return vals[d] * cs + other * sn;
}

SQ_DEVICE int head_pos(const int* pos, int add) { return (pos != nullptr ? *pos : 0) + add; }

// Flash-Next: per-head RMSNorm and rotary embedding of projected rows [q (nq heads) | k | v] at column offsets;
// row r is at position *pos + add + r. Queries go to q (FP32 [rows, 32, 128]); keys and values to kc / vc (BF16
// [slot, 8, 128]), slot = position % RING with `ring`, else r.
__global__ void qkv_kernel(const float* __restrict__ x, int ld, int q_off, int k_off, int v_off, const __nv_bfloat16* __restrict__ q_norm,
                           const __nv_bfloat16* __restrict__ k_norm, const int* pos_ptr, int pos_add, int nq, float* __restrict__ q,
                           __nv_bfloat16* __restrict__ kc, __nv_bfloat16* __restrict__ vc, int ring) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;  // 128 threads
    const int pos = head_pos(pos_ptr, pos_add) + r;
    const bool is_q = head < nq;
    const int kv = head - nq;
    const float* src = x + (size_t)r * ld + (is_q ? q_off + head * HD : k_off + kv * HD);
    __shared__ float vals[HD];
    __shared__ float scratch[32];
    const float out = head_norm_rope<FnDraft>(src[d], is_q ? q_norm : k_norm, pos, vals, scratch);
    if (is_q) {
        q[((size_t)r * QH + head) * HD + d] = out;
        return;
    }
    const size_t slot = ring ? (size_t)(pos % RING) : (size_t)r;
    kc[(slot * KVH + kv) * HD + d] = f2bf(out);
    vc[(slot * KVH + kv) * HD + d] = f2bf(x[(size_t)r * ld + v_off + kv * HD + d]);
}

// Block attention, split over key ranges. Keys: ring positions [max(LO, BLK - WINDOW + 1), BLK) then the
// block's BLOCK keys; block row i (position BLK + i) sees ring keys after BLK + i - WINDOW and every block key
// (the drafter is not causal). One CTA per (KV head, split[, sequence]) covers that head's 4 query heads x BLOCK
// rows (row rho = j * BLOCK + i: query head g * 4 + j at block row i), register-tiled: each thread scores 2 rows
// x 2 keys of a tile and accumulates 4 rows x 8 dims of the output (4 BLOCK x 4 threads).
// Muse: sequence blockIdx.z has its header at hdr + z * HDR, its rows' queries / block keys at row z * BLOCK,
// its rings at tab[z * tab_stride] (keys [RING, 8, 128], then values).
constexpr int TILE = 16, LDS = HD + 4;
template <class S>
struct AttSmem {
    static constexpr int ROWS = 4 * S::BLOCK;
    float qs[ROWS][LDS];
    float ks[TILE][LDS];
    float vs[TILE][LDS];
    float sc[ROWS][TILE + 1];
};

template <class S>
__global__ void __launch_bounds__(16 * S::BLOCK) attention_kernel(const float* __restrict__ q, const __nv_bfloat16* __restrict__ rk, const __nv_bfloat16* __restrict__ rv,
                                                                  const __nv_bfloat16* __restrict__ bk, const __nv_bfloat16* __restrict__ bv, const int* __restrict__ hdr,
                                                                  const unsigned long long* __restrict__ tab, int tab_stride, float* __restrict__ part) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int BLOCK = S::BLOCK, ROWS = 4 * BLOCK, SPLITS = S::SPLITS, THREADS = 16 * BLOCK;
    const int g = blockIdx.x, split = blockIdx.y, tid = threadIdx.x;
    if constexpr (S::MUSE) {
        const int z = blockIdx.z;
        hdr += z * S::HDR;
        q += (size_t)z * BLOCK * QH * HD;
        bk += (size_t)z * BLOCK * KVH * HD;
        bv += (size_t)z * BLOCK * KVH * HD;
        rk = reinterpret_cast<const __nv_bfloat16*>(__ldg(tab + (size_t)z * tab_stride));
        rv = rk + (size_t)RING * KVH * HD;
        part += (size_t)z * KVH * SPLITS * ROWS * (HD + 2);
    }
    const int blk = hdr[H_BLK];
    const int first = max(hdr[H_LO], blk - WINDOW + 1);
    const int ring_keys = max(0, blk - first);
    const int keys = ring_keys + BLOCK;
    const int chunk = (keys + SPLITS - 1) / SPLITS;
    const int k0 = split * chunk, k1 = min(keys, k0 + chunk);
    extern __shared__ __align__(16) float att_smem[];
    AttSmem<S>& sm = *reinterpret_cast<AttSmem<S>*>(att_smem);
    auto& qs = sm.qs;
    auto& ks = sm.ks;
    auto& vs = sm.vs;
    auto& sc = sm.sc;
    const float scale = rsqrtf((float)HD);
    for (int e = tid; e < ROWS * HD / 4; e += THREADS) {
        const int rho = e / (HD / 4), d = (e % (HD / 4)) * 4, j = rho / BLOCK, i = rho % BLOCK;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t)i * QH + g * 4 + j) * HD + d);
        *reinterpret_cast<float4*>(&qs[rho][d]) = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
    const int sr = (tid / 8) * 2, sk = (tid % 8) * 2;    // scoring: rows sr, sr + 1; keys sk, sk + 1
    const int pr = (tid / 16) * 4, pd = (tid % 16) * 8;  // output: rows pr .. pr + 3, dims pd .. pd + 7
    float m[4], l[4], acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    }
    for (int t0 = k0; t0 < k1; t0 += TILE) {
        __syncthreads();
        // K and V tiles: 16 keys x 16 chunks of 8 dims.
#pragma unroll
        for (int h = 0; h < TILE * 16 / THREADS; ++h) {
            const int e = tid + h * THREADS, kk = e / 16, d0 = (e % 16) * 8, key = t0 + kk;
            uint4 kq = make_uint4(0, 0, 0, 0), vq = kq;
            if (key < k1) {
                const __nv_bfloat16 *kp, *vp;
                if (key < ring_keys) {
                    const size_t slot = (size_t)((first + key) % RING);
                    kp = rk + (slot * KVH + g) * HD;
                    vp = rv + (slot * KVH + g) * HD;
                } else {
                    kp = bk + ((size_t)(key - ring_keys) * KVH + g) * HD;
                    vp = bv + ((size_t)(key - ring_keys) * KVH + g) * HD;
                }
                kq = *reinterpret_cast<const uint4*>(kp + d0);
                vq = *reinterpret_cast<const uint4*>(vp + d0);
            }
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kq);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vq);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __bfloat1622float2(kb[j]), vf = __bfloat1622float2(vb[j]);
                ks[kk][d0 + 2 * j] = kf.x;
                ks[kk][d0 + 2 * j + 1] = kf.y;
                vs[kk][d0 + 2 * j] = vf.x;
                vs[kk][d0 + 2 * j + 1] = vf.y;
            }
        }
        __syncthreads();
        float s[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll 8
        for (int d = 0; d < HD; d += 4) {
            const float4 a0 = *reinterpret_cast<const float4*>(&qs[sr][d]), a1 = *reinterpret_cast<const float4*>(&qs[sr + 1][d]);
            const float4 b0 = *reinterpret_cast<const float4*>(&ks[sk][d]), b1 = *reinterpret_cast<const float4*>(&ks[sk + 1][d]);
            s[0][0] += a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w;
            s[0][1] += a0.x * b1.x + a0.y * b1.y + a0.z * b1.z + a0.w * b1.w;
            s[1][0] += a1.x * b0.x + a1.y * b0.y + a1.z * b0.z + a1.w * b0.w;
            s[1][1] += a1.x * b1.x + a1.y * b1.y + a1.z * b1.z + a1.w * b1.w;
        }
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int key = t0 + sk + c, ri = (sr + a) % BLOCK;
                const bool visible = key < k1 && (key >= ring_keys || first + key > blk + ri - WINDOW);
                sc[sr + a][sk + c] = visible ? s[a][c] : -INFINITY;
            }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float tmax = -INFINITY;
#pragma unroll
            for (int kk = 0; kk < TILE; ++kk) tmax = fmaxf(tmax, sc[pr + r][kk]);
            const float mn = fmaxf(m[r], tmax);
            if (mn == -INFINITY) continue;
            const float f = __expf(m[r] - mn);
            l[r] *= f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[r][e] *= f;
            m[r] = mn;
        }
#pragma unroll 4
        for (int kk = 0; kk < TILE; ++kk) {
            const float4 v0 = *reinterpret_cast<const float4*>(&vs[kk][pd]), v1 = *reinterpret_cast<const float4*>(&vs[kk][pd + 4]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float p = m[r] == -INFINITY ? 0.0f : __expf(sc[pr + r][kk] - m[r]);
                l[r] += p;
                acc[r][0] += p * v0.x;
                acc[r][1] += p * v0.y;
                acc[r][2] += p * v0.z;
                acc[r][3] += p * v0.w;
                acc[r][4] += p * v1.x;
                acc[r][5] += p * v1.y;
                acc[r][6] += p * v1.z;
                acc[r][7] += p * v1.w;
            }
        }
    }
    // part[(g, split, row)]: m, l, o[128]
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float* out = part + ((size_t)(g * SPLITS + split) * ROWS + pr + r) * (HD + 2);
        if (pd == 0) {
            out[0] = m[r];
            out[1] = l[r];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) out[2 + pd + e] = acc[r][e];
    }
}

// Combines the splits: att[i, h * 128 + d] (BF16 [BLOCK, 4096] per sequence blockIdx.z).
template <class S>
__global__ void attention_combine_kernel(const float* __restrict__ part, __nv_bfloat16* __restrict__ att) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int BLOCK = S::BLOCK, ROWS = 4 * BLOCK, SPLITS = S::SPLITS;
    if constexpr (S::MUSE) {
        part += (size_t)blockIdx.z * KVH * SPLITS * ROWS * (HD + 2);
        att += (size_t)blockIdx.z * BLOCK * QH * HD;
    }
    const int i = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int g = h / 4, rho = (h % 4) * BLOCK + i;
    auto at = [&](int s) { return part + ((size_t)(g * SPLITS + s) * ROWS + rho) * (HD + 2); };
    float mx = -INFINITY;
    for (int s = 0; s < SPLITS; ++s) mx = fmaxf(mx, at(s)[0]);
    float l = 0.0f, o = 0.0f;
    for (int s = 0; s < SPLITS; ++s) {
        const float* p = at(s);
        if (p[0] == -INFINITY) continue;
        const float w = __expf(p[0] - mx);
        l += w * p[1];
        o += w * p[2 + d];
    }
    att[(size_t)i * QH * HD + h * HD + d] = f2bf(o / l);
}

// The candidate selector over block rows 1 .. BLOCK - 1: candidates ids / unary logits [BLOCK, 16] (row 0 is the
// block's first token's, unused), the context gate hp [BLOCK, 256]. Position i scores candidate b after
// predecessor a (the previous choice; x for i = 0) as unary(b) + <A(a) * hp_i, B(b)>, and takes the best one,
// or (Flash-Next) samples one at draft_sampled percent of the temperature (recording the distribution in qs[i]
// for the verification). `conf` (Muse; may be null): each pick's probability under the softmax of the 16 scores.
// Muse: one CTA per sequence blockIdx.x (rows z * BLOCK .., header z * HDR, drafts z * (BLOCK - 1) ..).
template <class S>
__global__ void __launch_bounds__(256) select_kernel(const int* __restrict__ ids, const float* __restrict__ vals, const float* __restrict__ hp,
                                                     const __nv_bfloat16* __restrict__ pred_cb, const __nv_bfloat16* __restrict__ succ_cb, const int* __restrict__ x,
                                                     int* drafts, DraftQ* qs, SampleParams* sp, float* conf) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int BLOCK = S::BLOCK, DRAFTS = BLOCK - 1;
    if constexpr (S::MUSE) {
        const int z = blockIdx.x;
        ids += (size_t)z * BLOCK * CAND;
        vals += (size_t)z * BLOCK * CAND;
        hp += (size_t)z * BLOCK * RANK;
        x += z * S::HDR;
        drafts += z * DRAFTS;
        if (conf) conf += z * DRAFTS;
    }
    // Draft i's candidates are the block's row i + 1 (Flash-Next passes rows 1 .. on its own).
    constexpr int R0 = S::MUSE ? 1 : 0;
    const int tid = threadIdx.x, k = tid / 16, part = tid % 16;
    __shared__ float score[CAND];
    __shared__ int pred;
    if (tid == 0) pred = *x;
    const bool sampled = sp != nullptr && sp->draft_sampled > 0 && sp->temperature > 0.0f;
    __syncthreads();
    for (int i = 0; i < DRAFTS; ++i) {
        const int row = i + R0;
        const int cand = ids[row * CAND + k];
        const __nv_bfloat16* a = pred_cb + (size_t)pred * RANK;
        const __nv_bfloat16* b = succ_cb + (size_t)cand * RANK;
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < RANK / 16; ++e) {
            const int r = part * (RANK / 16) + e;
            s += bf2f(a[r]) * hp[row * RANK + r] * bf2f(b[r]);
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (part == 0) score[k] = vals[row * CAND + k] + s;
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int c = 1; c < CAND; ++c)
                if (score[c] > score[best]) best = c;
            int pick = best;
            if (sampled) {
                const double t = fmax((double)sp->temperature * sp->draft_sampled / 100.0, 1e-4);
                double p[CAND], total = 0.0;
                for (int c = 0; c < CAND; ++c) total += p[c] = exp(((double)score[c] - score[best]) / t);
                double u = sample_uniform(sp) * total;
                pick = CAND - 1;
                for (int c = 0; c < CAND; ++c) {
                    u -= p[c];
                    if (u <= 0.0) {
                        pick = c;
                        break;
                    }
                }
                DraftQ& q = qs[i];
                q.count = CAND;
                for (int c = 0; c < CAND; ++c) {
                    q.ids[c] = ids[row * CAND + c];
                    q.probs[c] = (float)(p[c] / total);
                }
            }
            if (conf != nullptr) {
                double total = 0.0;
                for (int c = 0; c < CAND; ++c) total += exp((double)score[c] - score[pick]);
                conf[i] = (float)(1.0 / total);
            }
            pred = ids[row * CAND + pick];
            drafts[i] = pred;
        }
        __syncthreads();
    }
}

// ---- Muse only --------------------------------------------------------------------------------------------------

// Context features: row z * cap + i (i < the sequence's C) = BF16 of the target's taps at row ROW0 + i of the
// tap buffer (FP32 [TAPS, tap_ld, D]), the taps concatenated [TAPS * D]. Rows past C are left as they are.
__global__ void mu_gather_kernel(const float* __restrict__ taps, int tap_ld, const int* __restrict__ hdr, int cap, __nv_bfloat16* __restrict__ feat) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int D = MuDraft::D;
    const int r = blockIdx.x, z = r / cap, i = r % cap;
    const int* h = hdr + z * MuDraft::HDR;
    if (i >= h[MU_C]) return;
    const int src = h[MU_ROW0] + i;
    for (int e = threadIdx.x; e < TAPS * D / 4; e += blockDim.x) {
        const int tap = e / (D / 4), d = (e % (D / 4)) * 4;
        const float4 v = __ldcg(reinterpret_cast<const float4*>(taps + ((size_t)tap * tap_ld + src) * D + d));
        __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(feat + (size_t)r * TAPS * D + tap * D + d);
        o[0] = __floats2bfloat162_rn(v.x, v.y);
        o[1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

// The block rows' embeddings: h[z * BLOCK + i] = the target's NVFP4 embedding row of token TOK[i] of sequence z,
// dequantized in FP32 (e2m1 x e4m3 x ws2), not normalized.
__global__ void __launch_bounds__(256) mu_embed_kernel(const int* __restrict__ hdr, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, float ws2,
                                                       float* __restrict__ h) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int D = MuDraft::D, BLOCK = MuDraft::BLOCK;
    const int r = blockIdx.x, z = r / BLOCK, i = r % BLOCK;
    const int tok = hdr[z * MuDraft::HDR + H_TOK + i];
    const uint8_t* c = codes + (size_t)tok * (D / 2);
    const uint8_t* s = scales + (size_t)tok * (D / 16);
    constexpr float E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int e = threadIdx.x; e < D; e += blockDim.x) {
        const uint8_t b = c[e >> 1];
        const uint8_t q = e & 1 ? b >> 4 : b & 15;
        const float v = q & 8 ? -E2M1[q & 7] : E2M1[q & 7];
        __nv_fp8_e4m3 sc;
        sc.__x = (__nv_fp8_storage_t)s[e >> 4];
        h[(size_t)r * D + e] = __fmul_rn(__fmul_rn(v, float(sc)), ws2);
    }
}

// Context keys and values: projected rows [k (8 heads) | v] (FP32, row stride ld) of row z * cap + i (i < the
// sequence's C; position CTX + i) through the k-norm and RoPE into sequence z's rings at slot position % RING
// (tab[z * tab_stride]: keys [RING, 8, 128] BF16, then values).
__global__ void __launch_bounds__(HD) mu_ctx_kv_kernel(const float* __restrict__ x, int ld, const __nv_bfloat16* __restrict__ k_norm, const int* __restrict__ hdr, int cap,
                                                       const unsigned long long* __restrict__ tab, int tab_stride) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = blockIdx.x, kv = blockIdx.y, d = threadIdx.x;
    const int z = r / cap, i = r % cap;
    const int* h = hdr + z * MuDraft::HDR;
    if (i >= h[MU_C]) return;
    const int pos = h[H_CTX] + i;
    __shared__ float vals[HD];
    __shared__ float scratch[32];
    const float* src = x + (size_t)r * ld;
    const float out = head_norm_rope<MuDraft>(src[kv * HD + d], k_norm, pos, vals, scratch);
    __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(__ldg(tab + (size_t)z * tab_stride));
    __nv_bfloat16* vc = kc + (size_t)RING * KVH * HD;
    const size_t slot = (size_t)(pos % RING);
    kc[(slot * KVH + kv) * HD + d] = f2bf(out);
    vc[(slot * KVH + kv) * HD + d] = f2bf(src[KVH * HD + kv * HD + d]);
}

// The block rows' queries, keys and values: projected rows [q (32 heads) | k (8) | v (8)] (FP32 [rows, 6144]) of
// row z * BLOCK + i (position BLK + i of sequence z) through the q / k norms and RoPE: q FP32 [rows, 32, 128],
// keys and values BF16 [rows, 8, 128].
__global__ void __launch_bounds__(HD) mu_block_qkv_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
                                                          const int* __restrict__ hdr, float* __restrict__ q, __nv_bfloat16* __restrict__ bk, __nv_bfloat16* __restrict__ bv) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int BLOCK = MuDraft::BLOCK, LD = (QH + 2 * KVH) * HD;
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int z = r / BLOCK, i = r % BLOCK;
    const int pos = hdr[z * MuDraft::HDR + H_BLK] + i;
    const bool is_q = head < QH;
    const int kv = head - QH;
    const float* row = x + (size_t)r * LD;
    __shared__ float vals[HD];
    __shared__ float scratch[32];
    const float out = head_norm_rope<MuDraft>(row[head * HD + d], is_q ? q_norm : k_norm, pos, vals, scratch);
    if (is_q) {
        q[((size_t)r * QH + head) * HD + d] = out;
        return;
    }
    bk[((size_t)r * KVH + kv) * HD + d] = f2bf(out);
    bv[((size_t)r * KVH + kv) * HD + d] = f2bf(row[(QH + KVH + kv) * HD + d]);
}

// Y [M, N] (FP32, row stride ldy) = X [M, K] (BF16, row stride ldx) . W^T for BF16 weights W [N, K] (the drafter's
// convolution and selector projections), on tensor cores. CTA (8 columns, 16 rows): warp w takes the K range
// [w K / 8, (w + 1) K / 8) in k16 steps (fragments straight from global memory, a few steps in flight), then the 8
// warps' sums are added in order. Needs K % 128 == 0, ldx and K even.
constexpr int BG_WARPS = 8, BG_UNROLL = 4;
__global__ void __launch_bounds__(BG_WARPS * 32) mu_bf16_gemv_kernel(const bf16* __restrict__ X, int ldx, const bf16* __restrict__ W, float* __restrict__ Y, int ldy,
                                                                    int M, int N, int K) {
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int n0 = blockIdx.x * 8, r0 = blockIdx.y * 16;
    const int kw = K / BG_WARPS, k0 = warp * kw, steps = kw / 16;
    const int n = min(n0 + g8, N - 1);
    const uint32_t* wrow = reinterpret_cast<const uint32_t*>(W + (size_t)n * K + k0 + t4 * 2);
    const bool ra = r0 + g8 < M, rb = r0 + g8 + 8 < M;
    const uint32_t* xa = reinterpret_cast<const uint32_t*>(X + (size_t)(ra ? r0 + g8 : 0) * ldx + k0 + t4 * 2);
    const uint32_t* xb = reinterpret_cast<const uint32_t*>(X + (size_t)(rb ? r0 + g8 + 8 : 0) * ldx + k0 + t4 * 2);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // The weights are never written: their first steps load before the PDL wait.
    uint32_t b[BG_UNROLL][2];
#pragma unroll
    for (int u = 0; u < BG_UNROLL; ++u)
        if (u < steps) b[u][0] = __ldcs(wrow + u * 8), b[u][1] = __ldcs(wrow + u * 8 + 4);
    pdl_wait();
    for (int s0 = 0; s0 < steps; s0 += BG_UNROLL) {
        uint32_t a[BG_UNROLL][4], nb[BG_UNROLL][2];
#pragma unroll
        for (int u = 0; u < BG_UNROLL; ++u) {
            const int st = s0 + u;
            if (st < steps) {
                a[u][0] = ra ? __ldcg(xa + st * 8) : 0u;
                a[u][1] = rb ? __ldcg(xb + st * 8) : 0u;
                a[u][2] = ra ? __ldcg(xa + st * 8 + 4) : 0u;
                a[u][3] = rb ? __ldcg(xb + st * 8 + 4) : 0u;
            }
            const int nx = st + BG_UNROLL;
            if (nx < steps) nb[u][0] = __ldcs(wrow + nx * 8), nb[u][1] = __ldcs(wrow + nx * 8 + 4);
        }
#pragma unroll
        for (int u = 0; u < BG_UNROLL; ++u) {
            if (s0 + u < steps) mma_bf16(acc, a[u], b[u]);
            b[u][0] = nb[u][0], b[u][1] = nb[u][1];
        }
    }
    __shared__ float red[BG_WARPS][16][8];
    red[warp][g8][t4 * 2] = acc[0];
    red[warp][g8][t4 * 2 + 1] = acc[1];
    red[warp][g8 + 8][t4 * 2] = acc[2];
    red[warp][g8 + 8][t4 * 2 + 1] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128) {
        const int r = threadIdx.x / 8, c = threadIdx.x % 8;
        float v = red[0][r][c];
#pragma unroll
        for (int w = 1; w < BG_WARPS; ++w) v += red[w][r][c];
        if (r0 + r < M && n0 + c < N) Y[(size_t)(r0 + r) * ldy + n0 + c] = v;
    }
}

template <class S>
size_t att_smem() {
    return sizeof(AttSmem<S>);
}

template <class S>
cudaError_t launch_attention(dim3 grid, cudaStream_t st, const float* q, const void* rk, const void* rv, const void* bk, const void* bv, const int* hdr,
                             const unsigned long long* tab, int tab_stride, float* part) {
    using B = const __nv_bfloat16*;
    static const cudaError_t attr = cudaFuncSetAttribute(attention_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)att_smem<S>());
    if (attr != cudaSuccess) return attr;
    return sq_launch(attention_kernel<S>, grid, 16 * S::BLOCK, att_smem<S>(), st, q, static_cast<B>(rk), static_cast<B>(rv), static_cast<B>(bk), static_cast<B>(bv), hdr, tab,
                     tab_stride, part);
}

}  // namespace

// ---- Flash-Next launchers ---------------------------------------------------------------------------------------

extern "C" int quench6k_dflash_attention_floats() { return KVH * FnDraft::SPLITS * 4 * FnDraft::BLOCK * (HD + 2); }

extern "C" cudaError_t quench6k_dflash_tap(const float* h, int rows, void* out, int tap, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(tap_kernel, rows, 256, 0, st, h, static_cast<__nv_bfloat16*>(out), tap));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_dflash_rmsnorm(const float* x, int ldx, const void* w, void* out, int ldo, int rows, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(rmsnorm_kernel<FnDraft>, rows, 256, 0, st, x, ldx, static_cast<const __nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(out), ldo));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_dflash_embed(const int* hdr, const void* table, float* h, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    SQ_CHECK_LAUNCH(sq_launch(embed_kernel, FnDraft::BLOCK, 256, 0, st, hdr + H_TOK, static_cast<const __nv_bfloat16*>(table), h));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_dflash_header(const int* p, const int* x, int c, int* hdr, int mask, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    SQ_CHECK_LAUNCH(sq_launch(header_kernel, 1, 32, 0, st, p, x, c, hdr, mask));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_dflash_conv(const void* x, int x_bf16, const float* dyn, int ld_dyn, const void* base, void* y, int add, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    const auto* b = static_cast<const __nv_bfloat16*>(base);
    constexpr int B = FnDraft::BLOCK;
    if (x_bf16 && !add) SQ_CHECK_LAUNCH(sq_launch(conv_kernel<FnDraft, true, false>, B, 256, 0, st, x, dyn, ld_dyn, b, y));
    else if (!x_bf16 && add) SQ_CHECK_LAUNCH(sq_launch(conv_kernel<FnDraft, false, true>, B, 256, 0, st, x, dyn, ld_dyn, b, y));
    else return cudaErrorInvalidValue;
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_dflash_qkv(const float* x, int ld, int q_off, int k_off, int v_off, const void* q_norm, const void* k_norm, const int* pos,
                                           int pos_add, int rows, int nq, float* q, void* kc, void* vc, int ring, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(qkv_kernel, dim3(rows, nq + KVH), HD, 0, st, x, ld, q_off, k_off, v_off, static_cast<const __nv_bfloat16*>(q_norm),
                              static_cast<const __nv_bfloat16*>(k_norm), pos, pos_add, nq, q, static_cast<__nv_bfloat16*>(kc), static_cast<__nv_bfloat16*>(vc), ring));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_dflash_attention(const float* q, const void* rk, const void* rv, const void* bk, const void* bv, const int* hdr, float* part,
                                                 void* att, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    if (rk != nullptr) SQ_CHECK_LAUNCH(launch_attention<FnDraft>(dim3(KVH, FnDraft::SPLITS), st, q, rk, rv, bk, bv, hdr, nullptr, 0, part));
    if (att != nullptr)
        SQ_CHECK_LAUNCH(sq_launch(attention_combine_kernel<FnDraft>, dim3(FnDraft::BLOCK, QH), HD, 0, st, (const float*)part, static_cast<__nv_bfloat16*>(att)));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_dflash_select(const int* ids, const float* vals, const float* hp, const void* pred_cb, const void* succ_cb, const int* x,
                                              int* drafts, void* qs, void* params, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    SQ_CHECK_LAUNCH(sq_launch(select_kernel<FnDraft>, 1, 256, 0, st, ids, vals, hp, static_cast<const __nv_bfloat16*>(pred_cb), static_cast<const __nv_bfloat16*>(succ_cb),
                              x, drafts, (DraftQ*)qs, (SampleParams*)params, (float*)nullptr));
    SQ_RETURN_LAUNCH();
}

// ---- Muse launchers ---------------------------------------------------------------------------------------------

extern "C" int quench6k_mu_dflash_hdr() { return MuDraft::HDR; }
extern "C" int quench6k_mu_dflash_hdr_c() { return MU_C; }
extern "C" int quench6k_mu_dflash_attention_floats(int seqs) { return seqs * KVH * MuDraft::SPLITS * 4 * MuDraft::BLOCK * (HD + 2); }

extern "C" cudaError_t quench6k_mu_dflash_gather(const float* taps, int tap_ld, const int* hdr, int seqs, int cap, void* feat, cudaStream_t st) {
    if (seqs * cap == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(mu_gather_kernel, seqs * cap, 256, 0, st, taps, tap_ld, hdr, cap, static_cast<__nv_bfloat16*>(feat)));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_rmsnorm(const float* x, int ldx, const void* w, void* out, int ldo, int rows, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(rmsnorm_kernel<MuDraft>, rows, 512, 0, st, x, ldx, static_cast<const __nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(out), ldo));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_embed(const int* hdr, int seqs, const void* codes, const void* scales, float ws2, float* h, cudaStream_t st) {
    SQ_CHECK_LAUNCH(sq_launch(mu_embed_kernel, seqs * MuDraft::BLOCK, 256, 0, st, hdr, static_cast<const uint8_t*>(codes), static_cast<const uint8_t*>(scales), ws2, h));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_conv(const void* x, int x_bf16, const float* dyn, int ld_dyn, const void* base, void* y, int add, int rows, cudaStream_t st) {
    const auto* b = static_cast<const __nv_bfloat16*>(base);
    if (rows % MuDraft::BLOCK) return cudaErrorInvalidValue;
    if (x_bf16 && !add) SQ_CHECK_LAUNCH(sq_launch(conv_kernel<MuDraft, true, false>, rows, 512, 0, st, x, dyn, ld_dyn, b, y));
    else if (!x_bf16 && add) SQ_CHECK_LAUNCH(sq_launch(conv_kernel<MuDraft, false, true>, rows, 512, 0, st, x, dyn, ld_dyn, b, y));
    else return cudaErrorInvalidValue;
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_ctx_kv(const float* x, int ld, const void* k_norm, const int* hdr, int seqs, int cap, const unsigned long long* tab, int tab_stride,
                                                 cudaStream_t st) {
    if (seqs * cap == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(mu_ctx_kv_kernel, dim3(seqs * cap, KVH), HD, 0, st, x, ld, static_cast<const __nv_bfloat16*>(k_norm), hdr, cap, tab, tab_stride));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_block_qkv(const float* x, const void* q_norm, const void* k_norm, const int* hdr, int seqs, float* q, void* bk, void* bv,
                                                    cudaStream_t st) {
    SQ_CHECK_LAUNCH(sq_launch(mu_block_qkv_kernel, dim3(seqs * MuDraft::BLOCK, QH + KVH), HD, 0, st, x, static_cast<const __nv_bfloat16*>(q_norm),
                              static_cast<const __nv_bfloat16*>(k_norm), hdr, q, static_cast<__nv_bfloat16*>(bk), static_cast<__nv_bfloat16*>(bv)));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_attention(const float* q, const void* bk, const void* bv, const int* hdr, int seqs, const unsigned long long* tab, int tab_stride,
                                                    float* part, void* att, cudaStream_t st) {
    SQ_CHECK_LAUNCH(launch_attention<MuDraft>(dim3(KVH, MuDraft::SPLITS, seqs), st, q, nullptr, nullptr, bk, bv, hdr, tab, tab_stride, part));
    SQ_CHECK_LAUNCH(sq_launch(attention_combine_kernel<MuDraft>, dim3(MuDraft::BLOCK, QH, seqs), HD, 0, st, (const float*)part, static_cast<__nv_bfloat16*>(att)));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_select(const int* ids, const float* vals, const float* hp, const void* pred_cb, const void* succ_cb, const int* hdr, int seqs,
                                                 int* drafts, float* conf, cudaStream_t st) {
    SQ_CHECK_LAUNCH(sq_launch(select_kernel<MuDraft>, seqs, 256, 0, st, ids, vals, hp, static_cast<const __nv_bfloat16*>(pred_cb), static_cast<const __nv_bfloat16*>(succ_cb),
                              hdr + H_TOK, drafts, (DraftQ*)nullptr, (SampleParams*)nullptr, conf));
    SQ_RETURN_LAUNCH();
}

extern "C" cudaError_t quench6k_mu_dflash_bf16_gemv(const void* x, int ldx, const void* w, float* y, int ldy, int m, int n, int k, cudaStream_t st) {
    if (k % (BG_WARPS * 16) != 0 || ldx % 2 != 0) return cudaErrorInvalidValue;
    if (m == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(mu_bf16_gemv_kernel, dim3((n + 7) / 8, (m + 15) / 16), BG_WARPS * 32, 0, st, static_cast<const bf16*>(x), ldx,
                              static_cast<const bf16*>(w), y, ldy, m, n, k));
    SQ_RETURN_LAUNCH();
}
