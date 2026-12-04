// Inkling 2 Mini (inkling2_loop, thinkingmachines/Inkling-2-Mini): kernels of the text model that the shared
// GEMV/GEMM, top-k and LSE kernels do not cover.
//
// - Residual stream: per decoder layer a partial sum of the current block of 6 layers; each sublayer's input
//   is a softmax mixture (one learned query per input) over the RMS-normalized earlier block sums and the
//   partial ("block attention residual"). Layers 6..17 run three times; passes after the first restart from
//   the state before the loop and mix messages from the previous pass into their inputs (message gates).
//   The engine keeps the stream and the block sums in FP32 (the transformers model keeps them in BF16; the
//   model amplifies that rounding, so FP32 stays closer to an FP32 forward).
// - Attention: no rotary embedding. Queries are scaled and L2-clipped per head; keys and values come from a
//   linear projection, a causal depthwise convolution of width 4 (static taps; the full-attention layers add
//   per-token taps per head) and an L2 clip (keys) or RMS normalization (values). Scores get a relative
//   position bias (per token and head: 16 relative states times a [16, 1024] profile bank, by backward
//   distance < 1024) and the softmax a per-token sink logit. Sliding layers see the last 1024 positions.
//   The output is gated by a sigmoid of the layer input before the output projection.
// - Every sublayer output passes a causal depthwise convolution of width 4 (with a residual and a 1/sqrt(5)
//   scale) before it joins the stream.
// - MoE: sigmoid router with a selection bias, 8 of 128 experts (NVFP4 or MXFP8), softcapped SwiGLU.
//
// Activations are rounded to BF16 only where they are stored as BF16 (projection inputs, caches, rings);
// the transformers model rounds after every operation.

#include <algorithm>

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cooperative_groups.h>

#include "mma.cuh"
#include "variants.cuh"

namespace {

using bf16 = __nv_bfloat16;

constexpr int D = 2304, H = 24, KVH = 8, HD = 128, QD = H * HD, KVD = KVH * HD, GQ = H / KVH;
constexpr int DREL = 16, EXT = 1024, WIN = 1024, CONVK = 4;
constexpr int E = 128, TOPK = 8, FF = 1152;
constexpr float EPS = 1e-6f;
constexpr int MAX_SRC = 8, MAX_Q = 4;

SQ_DEVICE float rb(float x) { return bf2f(f2bf(x)); }

// ---------------------------------------------------------------------------------------------------------
// Sequences of a step. The rows of a step belong to up to MAX_SEQ sequences, each a run of consecutive rows
// (row0[s] .. row0[s + 1] - 1) at positions start[s] + (row - row0[s]). Each sequence's caches and rings
// are listed in its table (device, written once per sequence): per layer visit (and after the visits, per
// drafter layer) TAB slots, see T_*. Kernels find a row's sequence here, so that a captured step serves any
// set of sequences of the same row count.
constexpr int MAX_SEQ = 8, TAB = 8;
enum { T_K = 0, T_V = 1, T_KRING = 2, T_VRING = 3, T_ARING = 4, T_MRING = 5, T_ROWS = 6, T_FEAT = 7 };
// T_FEAT (visit 0's slot): the sequence's drafter features of its last step's last FEAT_ROWS rows (BF16 [FEAT_ROWS,
// 4, D], row t at t % FEAT_ROWS).
constexpr int FEAT_ROWS = 16;
struct Seqs {
    const unsigned long long* tab[MAX_SEQ];
    int start[MAX_SEQ];
    int row0[MAX_SEQ + 1];
    int nseq;
};

// Row g's sequence s, its index t within the sequence's rows, its position and the sequence's table.
struct SeqRow {
    int s, t, pos;
    const unsigned long long* tab;
};

SQ_DEVICE SeqRow seq_row(const Seqs* q, int g) {
    const int n = q->nseq;
    int s = 0;
    for (int i = 1; i < n; ++i) s = g >= q->row0[i] ? i : s;
    const int t = g - q->row0[s];
    return {s, t, q->start[s] + t, q->tab[s]};
}

template <typename T>
SQ_DEVICE T* tab_ptr(const SeqRow& r, int visit, int slot) {
    return reinterpret_cast<T*>(r.tab[visit * TAB + slot]);
}

SQ_DEVICE int tab_rows(const SeqRow& r, int visit) { return (int)r.tab[visit * TAB + T_ROWS]; }

SQ_DEVICE float e4m3_value(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return float(v);
}

SQ_DEVICE float ue8m0(uint8_t b) { return b == 0 ? 5.877471754e-39f : __uint_as_float((uint32_t)b << 23); }

// Sums the values v[i] with live(i) (block-uniform) over the block; every thread gets the sums. `red`
// holds 33 * N floats. Warp w finishes the values w, w + warps, ... (one warp sum each, not every warp
// every value).
template <int N, typename Live>
SQ_DEVICE void block_sums(float (&v)[N], Live live, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    float* fin = red + 32 * N;
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (live(i)) v[i] = warp_sum(v[i]);
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (live(i)) red[i * 32 + warp] = v[i];
    __syncthreads();
    for (int i = warp; i < N; i += warps) {
        const float x = warp_sum(lane < warps ? red[i * 32 + lane] : 0.0f);
        if (lane == 0) fin[i] = x;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (live(i)) v[i] = fin[i];
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------
// Embedding: out[t] = rb(w * rmsnorm(table[token t])) (F32 [T, D]).
constexpr int RT = 256, RPT = D / RT;  // 9 values per thread

__global__ void __launch_bounds__(RT) embed_kernel(const int* __restrict__ tokens, const bf16* __restrict__ table, const bf16* __restrict__ w,
                                                    float* out) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[32];
    const int t = blockIdx.x;
    const bf16* row = table + (size_t)tokens[t] * D;
    float v[RPT], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        v[i] = bf2f(row[threadIdx.x + RT * i]);
        ss += v[i] * v[i];
    }
    const float r = rsqrtf(block_sum(ss, red) / D + EPS);
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int c = threadIdx.x + RT * i;
        out[(size_t)t * D + c] = bf2f(w[c]) * (v[i] * r);
    }
}

// RMSNorm of F32 rows to BF16, for up to MAX_SETS sets (blockIdx.y): out[t] = bf16(w * x * rsqrt(mean x^2 +
// eps)) (w null: unweighted); x rows of D (stride D), out rows at stride ldo.
constexpr int MAX_SETS = 8;
struct RmsSets {
    const float* x[MAX_SETS];
    const bf16* w[MAX_SETS];
    bf16* out[MAX_SETS];
    int ldo[MAX_SETS];
};

__global__ void __launch_bounds__(RT) rms_kernel(RmsSets sets) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[32];
    const int t = blockIdx.x, g = blockIdx.y;
    const float* x = sets.x[g];
    const bf16* w = sets.w[g];
    float v[RPT], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        v[i] = x[(size_t)t * D + threadIdx.x + RT * i];
        ss += v[i] * v[i];
    }
    const float r = rsqrtf(block_sum(ss, red) / D + EPS);
    bf16* out = sets.out[g] + (size_t)t * sets.ldo[g];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int c = threadIdx.x + RT * i;
        out[c] = f2bf(w ? bf2f(w[c]) * (v[i] * r) : v[i] * r);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Block attention residual: for each of nq queries, out[q][t] = sum_s softmax_s(Q_q . n_s / sqrt(D)) n_s,
// n_s = x_s * rsqrt(mean x_s^2 + eps), over the sources x_0 .. x_{ns-1} (F32 [T, D] rows; the last one is
// the partial sum). Outputs F32 [nq][T, D] at out + q * qstride.
// Hidden-width causal convolution of a sublayer output x (this step's rows from `src`, or with `cy` the
// experts' combine sum_k w[t, k] cy[t * 8 + k]; earlier positions' from the ring; all as BF16, conv
// [D, 4]): out = base + (conv + x) / sqrt(5) (base null: 0); the step's rows join the ring.
// Rows are the step's (g); each row's ring is table slot `slot` of layer visit `visit` of its sequence.
struct ConvSrc {
    const float* src;
    const float* cy;
    const float* cw;
    const Seqs* sq;  // null: no convolution
    int visit, slot;
    int ring_rows;
    const bf16* conv;
    const float* base;
    float* out;
};

SQ_DEVICE float hidden_x(const ConvSrc& v, int g, int c) {
    if (!v.cy) return rb(v.src[(size_t)g * D + c]);
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) acc += v.cw[g * TOPK + k] * v.cy[((size_t)g * TOPK + k) * D + c];
    return rb(acc);
}

// The convolution's output at (row g, c), also stored to v.out and (its input) to the ring. Lags within the
// sequence's rows of this step come from them, earlier positions from the ring.
SQ_DEVICE float conv_value(const ConvSrc& v, int g, int c) {
    const SeqRow r = seq_row(v.sq, g);
    bf16* ring = tab_ptr<bf16>(r, v.visit, v.slot);
    const int pos = r.pos;
    float acc = 0.0f, cur = 0.0f;
#pragma unroll
    for (int lag = 0; lag < CONVK; ++lag) {
        float x;
        if (r.t - lag >= 0)
            x = hidden_x(v, g - lag, c);
        else
            x = pos - lag >= 0 ? bf2f(ring[(size_t)((pos - lag) % v.ring_rows) * D + c]) : 0.0f;
        if (lag == 0) cur = x;
        acc += bf2f(v.conv[c * CONVK + CONVK - 1 - lag]) * x;
    }
    ring[(size_t)(pos % v.ring_rows) * D + c] = f2bf(cur);
    const size_t i = (size_t)g * D + c;
    const float y = (v.base ? v.base[i] : 0.0f) + (acc + cur) / 2.2360679775f;
    v.out[i] = y;
    return y;
}

// conv_value split around the dependency wait: the taps and the earlier steps' ring rows first.
struct ConvPre {
    float w[CONVK], xr[CONVK];
    bf16* ring;
    int t, pos;
};

SQ_DEVICE void conv_pre(const ConvSrc& v, int g, int c, ConvPre& pre) {
    const SeqRow r = seq_row(v.sq, g);
    pre.ring = tab_ptr<bf16>(r, v.visit, v.slot);
    pre.t = r.t;
    pre.pos = r.pos;
#pragma unroll
    for (int lag = 0; lag < CONVK; ++lag) {
        pre.w[lag] = bf2f(v.conv[c * CONVK + CONVK - 1 - lag]);
        pre.xr[lag] = r.t - lag < 0 && r.pos - lag >= 0 ? bf2f(pre.ring[(size_t)((r.pos - lag) % v.ring_rows) * D + c]) : 0.0f;
    }
}

SQ_DEVICE float conv_finish(const ConvSrc& v, int g, int c, const ConvPre& pre) {
    float acc = 0.0f, cur = 0.0f;
#pragma unroll
    for (int lag = 0; lag < CONVK; ++lag) {
        const float x = pre.t - lag >= 0 ? hidden_x(v, g - lag, c) : pre.xr[lag];
        if (lag == 0) cur = x;
        acc += pre.w[lag] * x;
    }
    pre.ring[(size_t)(pre.pos % v.ring_rows) * D + c] = f2bf(cur);
    const size_t i = (size_t)g * D + c;
    const float y = (v.base ? v.base[i] : 0.0f) + (acc + cur) / 2.2360679775f;
    v.out[i] = y;
    return y;
}

__global__ void hidden_conv_kernel(ConvSrc v, int T) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D) return;
    conv_value(v, (int)(i / D), (int)(i % D));
}

struct Srcs {
    const float* p[MAX_SRC];
};

constexpr int ART = 768, ARPT = D / ART;  // 3 values per thread

// Optional RMSNorm outputs of the mixtures: o[q] (BF16 rows at stride ldo) = w[q] * rmsnorm(out q).
struct ResNorms {
    const bf16* w[MAX_Q];
    bf16* o[MAX_Q];
    int ldo;
};

template <int NS, int NQ>
// With cv.sq set, the last source (the partial sum) is the output of convolution cv, computed here.
__global__ void __launch_bounds__(ART) attn_res_kernel(Srcs src, const float* __restrict__ queries, float* out, size_t qstride, ResNorms norms,
                                                       ConvSrc cv) {
    constexpr int ns = NS, nq = NQ;
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[33 * (NS + NS * NQ)];
    const int t = blockIdx.x;
    float x[NS][ARPT];
    float acc[NS + NS * NQ];
#pragma unroll
    for (int i = 0; i < NS + NS * NQ; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int i = 0; i < ARPT; ++i) {
            const int c = threadIdx.x + ART * i;
            x[s][i] = s == ns - 1 && cv.sq ? conv_value(cv, t, c) : src.p[s][(size_t)t * D + c];
        }
#pragma unroll
    for (int i = 0; i < ARPT; ++i) {
        const int c = threadIdx.x + ART * i;
        float qv[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) qv[q] = q < nq ? queries[q * D + c] : 0.0f;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            acc[s] += x[s][i] * x[s][i];
#pragma unroll
            for (int q = 0; q < NQ; ++q) acc[NS + s * NQ + q] += qv[q] * x[s][i];
        }
    }
    block_sums(acc, [&](int i) { return i < NS ? i < ns : ((i - NS) / NQ < ns && (i - NS) % NQ < nq); }, red);
    float r[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) r[s] = s < ns ? rsqrtf(acc[s] / D + EPS) : 0.0f;
    const float scale = rsqrtf((float)D);
    float o[NQ][ARPT], ss[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        ss[q] = 0.0f;
        float l[NS], m = -INFINITY;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            l[s] = s < ns && q < nq ? acc[NS + s * NQ + q] * r[s] * scale : -INFINITY;
            m = fmaxf(m, l[s]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            l[s] = s < ns && q < nq ? __expf(l[s] - m) : 0.0f;
            sum += l[s];
        }
        const float inv = q < nq ? 1.0f / sum : 0.0f;
#pragma unroll
        for (int i = 0; i < ARPT; ++i) {
            float v = 0.0f;
#pragma unroll
            for (int s = 0; s < NS; ++s)
                if (s < ns) v += l[s] * inv * (x[s][i] * r[s]);
            o[q][i] = v;
            ss[q] += v * v;
            if (out && q < nq) out[q * qstride + (size_t)t * D + threadIdx.x + ART * i] = v;
        }
    }
    block_sums(ss, [&](int q) { return q < nq && norms.o[q] != nullptr; }, red);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (q >= nq || !norms.o[q]) continue;
        const float rn = rsqrtf(ss[q] / D + EPS);
#pragma unroll
        for (int i = 0; i < ARPT; ++i) {
            const int c = threadIdx.x + ART * i;
            norms.o[q][(size_t)t * norms.ldo + c] = f2bf(bf2f(norms.w[q][c]) * (o[q][i] * rn));
        }
    }
}

// The same mixture for small steps over a cluster of CL blocks per token (CL_T channels each, one per
// thread): each block sums its channels, the cluster adds the blocks' sums through distributed shared
// memory (in block order), so the loads (and a fused convolution's) spread over CL SMs.
constexpr int CL = 8, CL_T = D / CL;  // 288 threads

template <int NS, int NQ>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(CL_T) attn_res_cl_kernel(Srcs src, const float* __restrict__ queries, float* out,
                                                                                        size_t qstride, ResNorms norms, ConvSrc cv) {
    namespace cg = cooperative_groups;
    pdl_launch_dependents();
    constexpr int NV = NS + NS * NQ;
    __shared__ float red[33 * NV];
    __shared__ float part[NV], tot[NV], part2[NQ], tot2[NQ];
    cg::cluster_group cl = cg::this_cluster();
    const int rank = (int)cl.block_rank(), t = blockIdx.x / CL, c = rank * CL_T + threadIdx.x;
    float x[NS], acc[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) acc[i] = 0.0f;
    // Constants and earlier steps' ring rows before the dependency wait.
    float qv[NQ], nw[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        qv[q] = queries[q * D + c];
        nw[q] = norms.o[q] ? bf2f(norms.w[q][c]) : 0.0f;
    }
    ConvPre pre;
    if (cv.sq) conv_pre(cv, t, c, pre);
    // The finished blocks' sums (every source but the last) are written only by copies, which complete
    // before any later kernel starts: they and their terms come before the dependency wait (read past
    // L1, as the buffers are reused).
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        x[s] = __ldcg(src.p[s] + (size_t)t * D + c);
        acc[s] = x[s] * x[s];
#pragma unroll
        for (int q = 0; q < NQ; ++q) acc[NS + s * NQ + q] = qv[q] * x[s];
    }
    pdl_wait();
    {
        constexpr int s = NS - 1;
        x[s] = cv.sq ? conv_finish(cv, t, c, pre) : src.p[s][(size_t)t * D + c];
        acc[s] = x[s] * x[s];
#pragma unroll
        for (int q = 0; q < NQ; ++q) acc[NS + s * NQ + q] = qv[q] * x[s];
    }
    block_sums(acc, [](int) { return true; }, red);
    if (threadIdx.x < NV) part[threadIdx.x] = acc[threadIdx.x < NV ? threadIdx.x : 0];
    cl.sync();
    if (threadIdx.x < NV) {
        float v = 0.0f;
        for (int b = 0; b < CL; ++b) v += cl.map_shared_rank(part, b)[threadIdx.x];
        tot[threadIdx.x] = v;
    }
    __syncthreads();
    float r[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) r[s] = rsqrtf(tot[s] / D + EPS);
    const float scale = rsqrtf((float)D);
    float o[NQ], ss[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float l[NS], m = -INFINITY;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            l[s] = tot[NS + s * NQ + q] * r[s] * scale;
            m = fmaxf(m, l[s]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            l[s] = __expf(l[s] - m);
            sum += l[s];
        }
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < NS; ++s) v += l[s] / sum * (x[s] * r[s]);
        o[q] = v;
        ss[q] = v * v;
        if (out) out[q * qstride + (size_t)t * D + c] = v;
    }
    bool any = false;
#pragma unroll
    for (int q = 0; q < NQ; ++q) any |= norms.o[q] != nullptr;
    if (any) {
        block_sums(ss, [](int) { return true; }, red);
        if (threadIdx.x < NQ) part2[threadIdx.x] = ss[threadIdx.x < NQ ? threadIdx.x : 0];
        cl.sync();
        if (threadIdx.x < NQ) {
            float v = 0.0f;
            for (int b = 0; b < CL; ++b) v += cl.map_shared_rank(part2, b)[threadIdx.x];
            tot2[threadIdx.x] = v;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < NQ; ++q)
            if (norms.o[q]) norms.o[q][(size_t)t * norms.ldo + c] = f2bf(nw[q] * (o[q] * rsqrtf(tot2[q] / D + EPS)));
    }
    // No block may leave while others still read its shared memory.
    cl.sync();
}

// Message gates (up to MAX_Q, blockIdx of the group): out_g = (1 - tanh(F_g z)) hs_g + tanh(G_g z) m_g with
// z = bf16(down_g [rms(hs_g), rms(m_g)]). Step 1 (rms_kernel) writes cat [G][T][2D]; step 2 the BF16 z
// [G][T][64]; step 3 the outputs.
struct MsgGates {
    const float* hs[MAX_Q];
    const float* m[MAX_Q];
    const bf16* down[MAX_Q];  // [64, 2D]
    const bf16* fg[MAX_Q];    // [2D, 64]: forget rows, then gain rows
    float* out[MAX_Q];
};
constexpr int RANK = 64;

// Block (gate, 8 rows of down, token): warp r computes row r of z = bf16(down [rms(hs), rms(m)]), the
// norms taken by each warp itself. The row's weights (constants) load before the dependency wait.
__global__ void __launch_bounds__(256) msg_down_kernel(MsgGates g, int T, bf16* z) {
    pdl_launch_dependents();
    constexpr int J = 2 * D / 256;  // 18 chunks of 8 a lane
    const int gi = blockIdx.x, lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5), t = blockIdx.z;
    const bf16* w = g.down[gi] + (size_t)r * 2 * D;
    uint4 wv[J];
#pragma unroll
    for (int j = 0; j < J; ++j) wv[j] = ld_stream(w + lane * 8 + 256 * j);
    pdl_wait();
    const float* hs = g.hs[gi] + (size_t)t * D;
    const float* m = g.m[gi] + (size_t)t * D;
    auto xval = [&](int j, int e) {
        const int c = lane * 8 + 256 * j + e;
        return c < D ? hs[c] : m[c - D];
    };
    float sh = 0.0f, sm = 0.0f;
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = xval(j, e);
            if (lane * 8 + 256 * j < D)
                sh += v * v;
            else
                sm += v * v;
        }
    const float rh = rsqrtf(warp_sum(sh) / D + EPS), rm = rsqrtf(warp_sum(sm) / D + EPS);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const bf16* wp = reinterpret_cast<const bf16*>(&wv[j]);
        const float rr = lane * 8 + 256 * j < D ? rh : rm;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc += bf2f(wp[e]) * rb(xval(j, e) * rr);
    }
    acc = warp_sum(acc);
    if (lane == 0) z[((size_t)gi * T + t) * RANK + r] = f2bf(acc);
}

// Block (gate * T + t, 256 channels).
__global__ void __launch_bounds__(256) msg_apply_kernel(MsgGates g, const bf16* __restrict__ z, int T) {
    pdl_launch_dependents();
    __shared__ float zs[RANK];
    const int gi = blockIdx.x / T, t = blockIdx.x % T, c = blockIdx.y * 256 + threadIdx.x;
    // The channel's forget and gain rows (constants) load before the dependency wait.
    uint4 fa[RANK / 8], fb[RANK / 8];
    if (c < D) {
        const bf16* wf = g.fg[gi] + (size_t)c * RANK;
        const bf16* wg = g.fg[gi] + (size_t)(D + c) * RANK;
#pragma unroll
        for (int r = 0; r < RANK / 8; ++r) {
            fa[r] = ld_stream(wf + 8 * r);
            fb[r] = ld_stream(wg + 8 * r);
        }
    }
    pdl_wait();
    // z is rewritten at the same addresses every visit: read past L1.
    if (threadIdx.x < RANK) zs[threadIdx.x] = bf2f(__ldcg(z + ((size_t)gi * T + t) * RANK + threadIdx.x));
    __syncthreads();
    if (c >= D) return;
    float f = 0.0f, gg = 0.0f;
#pragma unroll
    for (int r = 0; r < RANK; r += 8) {
        const uint4 a = fa[r / 8];
        const uint4 b = fb[r / 8];
        const bf16* ap = reinterpret_cast<const bf16*>(&a);
        const bf16* bp = reinterpret_cast<const bf16*>(&b);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            f += bf2f(ap[e]) * zs[r + e];
            gg += bf2f(bp[e]) * zs[r + e];
        }
    }
    const size_t i = (size_t)t * D + c;
    g.out[gi][i] = (1.0f - tanhf(f)) * g.hs[gi][i] + tanhf(gg) * g.m[gi][i];
}

// Message gate from precomputed projections (prefill): out = (1 - tanh(f)) hs + tanh(g) m, fg F32 [T, 2D]
// (forget | gain).
__global__ void msg_apply_rows_kernel(const float* __restrict__ hs, const float* __restrict__ m, const float* __restrict__ fg, int T, float* out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D) return;
    const size_t t = i / D, c = i % D;
    out[i] = (1.0f - tanhf(fg[t * 2 * D + c])) * hs[i] + tanhf(fg[t * 2 * D + D + c]) * m[i];
}

// ---------------------------------------------------------------------------------------------------------
// Query side of an attention layer from the fused projection lin [T, ld] (q | gate | relative states |
// sinks): q BF16 [T, 24, 128] scaled, L2-clipped (and log-scaled in full layers); rel F32 [T, 24, 16]
// likewise; sink F32 [T, 24].
SQ_DEVICE float log_tau(int pos) {
    return 1.0f + 0.1f * logf(fmaxf((float)(pos + 1) / 8192.0f, 1.0f));
}

// Keys (blockIdx.y 0) or values (1): the causal convolution of the projection rows (this step's from
// `lin`, earlier positions' from the ring, both as BF16), then per head the L2 clip (keys) or RMS
// normalization (values); stored into the cache (row pos % cache_rows); the step's rows join the ring.
// Static taps conv [KVD, 4] (tap 3 = current position) or, with `dyn`, static_w [4, KVD] (tap 0 = current)
// plus the token's per-head taps dyn[t, h * 4 + lag]. blockIdx.y 2: the query side (q_prep).
struct KvConv {
    const float* lin;
    int ld;
    int ring_slot, cache_slot;  // the sequence table's ring and cache of this side
    const bf16* conv;
    const bf16* static_w;
    const float* dyn;
};

struct QPrep {
    const float* lin;
    int ld;
    const bf16* qscale;
    const bf16* rscale;
    float qclip, rclip;
    int full;
    bf16* q;
    float* rel;
    float* sink;
};

// One query head hh of row `row` (a warp; lane: channels lane * 4 .. + 3): the scaled, L2-clipped query
// (log-scaled by tau) and, in lanes < DREL, its relative state likewise.
SQ_DEVICE void q_head(const QPrep& qp, const float* row, int hh, int lane, const float (&qs)[4], float rsc, float tau, bf16 (&q)[4],
                      float& rel) {
    float vq[4], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vq[i] = row[hh * HD + lane * 4 + i] * qs[i];
        ss += vq[i] * vq[i];
    }
    const float c = fminf(qp.qclip / (sqrtf(warp_sum(ss)) + 1e-6f), 1.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = f2bf(vq[i] * c * tau);
    const float r = lane < DREL ? row[2 * QD + hh * DREL + lane] * rsc : 0.0f;
    const float rc = fminf(qp.rclip / (sqrtf(warp_sum(r * r)) + 1e-6f), 1.0f);
    rel = r * rc * tau;
}

// Key or value head h of step row g (its sequence's row t, position pos), a warp (lane: channels lane * 4
// .. + 3). kv_pre: the taps and earlier steps' ring rows (before the dependency wait); kv_finish: this
// step's projection rows (the sequence's rows g - lag), the convolution and the head's clip (keys) or RMS
// normalization (values); the row joins the ring.
SQ_DEVICE void kv_pre(const KvConv& a, const bf16* ring, int t, int pos, int h, int lane, int ring_rows, float (&xs)[4][CONVK],
                      float (&w)[4][CONVK]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = h * HD + lane * 4 + i;
#pragma unroll
        for (int lag = 0; lag < CONVK; ++lag) {
            xs[i][lag] = t - lag < 0 && pos - lag >= 0 ? bf2f(ring[(size_t)((pos - lag) % ring_rows) * KVD + c]) : 0.0f;
            // Static taps by lag (tap 0 = current position).
            w[i][lag] = a.dyn ? bf2f(a.static_w[lag * KVD + c]) : bf2f(a.conv[c * CONVK + CONVK - 1 - lag]);
        }
    }
}

SQ_DEVICE void kv_finish(const KvConv& a, bf16* ring, bool key, int g, int t, int pos, int h, int lane, int ring_rows, float clip,
                         float (&xs)[4][CONVK], const float (&w)[4][CONVK], bf16 (&out)[4]) {
    float y[4], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = h * HD + lane * 4 + i;
#pragma unroll
        for (int lag = 0; lag < CONVK; ++lag)
            if (t - lag >= 0) xs[i][lag] = rb(a.lin[(size_t)(g - lag) * a.ld + c]);
        ring[(size_t)(pos % ring_rows) * KVD + c] = f2bf(xs[i][0]);
        float acc = 0.0f;
#pragma unroll
        for (int lag = 0; lag < CONVK; ++lag) acc += (w[i][lag] + (a.dyn ? a.dyn[(size_t)g * a.ld + h * CONVK + lag] : 0.0f)) * xs[i][lag];
        y[i] = (acc + xs[i][0]) / (a.dyn ? 3.0f : 2.2360679775f);  // sqrt(2 * 4 + 1), sqrt(4 + 1)
        ss += y[i] * y[i];
    }
    ss = warp_sum(ss);
    const float f = key ? fminf(clip / (sqrtf(ss) + 1e-6f), 1.0f) : rsqrtf(ss / HD + EPS);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = f2bf(y[i] * f);
}

// Block (step row g, 3): keys, values, query side. Rings and caches are those of layer visit `visit` of the
// row's sequence (cache row pos % the cache's rows).
__global__ void __launch_bounds__(256) qkv_prep_kernel(QPrep qp, KvConv k, KvConv v, int ring_rows, float clip, const Seqs* __restrict__ sq,
                                                       int visit) {
    pdl_launch_dependents();
    // Constants and earlier steps' ring rows load before the dependency wait.
    const int g = blockIdx.x, lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    const SeqRow r = seq_row(sq, g);
    const int pos = r.pos;
    if (blockIdx.y == 2) {
        float qs[3][4], rsc[3];
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int hh = h + 8 * u;
#pragma unroll
            for (int i = 0; i < 4; ++i) qs[u][i] = bf2f(qp.qscale[hh * HD + lane * 4 + i]);
            rsc[u] = lane < DREL ? bf2f(qp.rscale[hh * DREL + lane]) : 0.0f;
        }
        pdl_wait();
        const float tau = qp.full ? log_tau(pos) : 1.0f;
        const float* row = qp.lin + (size_t)g * qp.ld;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int hh = h + 8 * u;
            bf16 q[4];
            float rel;
            q_head(qp, row, hh, lane, qs[u], rsc[u], tau, q, rel);
#pragma unroll
            for (int i = 0; i < 4; ++i) qp.q[(size_t)g * QD + hh * HD + lane * 4 + i] = q[i];
            if (lane < DREL) qp.rel[((size_t)g * H + hh) * DREL + lane] = rel;
            if (lane == 0) qp.sink[(size_t)g * H + hh] = row[2 * QD + H * DREL + hh];
        }
        return;
    }
    const KvConv& a = blockIdx.y == 0 ? k : v;
    bf16* ring = tab_ptr<bf16>(r, visit, a.ring_slot);
    float xs[4][CONVK], w[4][CONVK];
    kv_pre(a, ring, r.t, pos, h, lane, ring_rows, xs, w);
    pdl_wait();
    bf16 out[4];
    kv_finish(a, ring, blockIdx.y == 0, g, r.t, pos, h, lane, ring_rows, clip, xs, w, out);
    bf16* dst = tab_ptr<bf16>(r, visit, a.cache_slot) + (size_t)(pos % tab_rows(r, visit)) * KVD + h * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = out[i];
}

// ---------------------------------------------------------------------------------------------------------
// Attention partials of one (query t, KV head g, key split): its 3 query heads over the split's keys.
// Keys of query position p = start + t: up to hi = p (or, with `block`, the block's last position
// start + block - 1 for every query), from max(0, hi - window + 1) (window 0: from 0); split into gridDim.z
// ranges of at least `min_keys`. Scores get the relative position bias when `rel` is set.
// part[(t * H + h) * splits + split] = {max, sum, out[128]} (unnormalized).
constexpr int AT_T = 32, AT_THREADS = 128;

// Keys and values: the caches of table visit `visit` of each row's sequence.
struct AttnArgs {
    const bf16* q;
    const float* rel;
    const Seqs* sq;
    int visit;
    const bf16* proj;
    int window;
    int block;
    int min_keys;
    float* part;
};

// Shared memory of one attention range (see attn_range).
struct AtSmem {
    float qs[GQ][HD];
    float rs[GQ][DREL];
    float ks[AT_T][HD + 1];
    float vs[AT_T][HD];
    float ps[GQ][AT_T];
    float scl[GQ];
    float ml[GQ][2];
};
constexpr int AT_PRE = AT_T * (HD / 8) / AT_THREADS;  // 4 chunks of a tile a thread

// Keys k0 .. k1 - 1 of query position p (KV head g) against the queries in sm.qs / sm.rs: per head the
// running maximum and sum (sm.ml) and o[i] (channel threadIdx.x, unnormalized). pk / pv hold the first
// tile's rows (chunk i = tid + u * AT_THREADS: key i / 16, channels (i % 16) * 8); load(key, c, k, v)
// fetches a later tile's.
template <typename Load>
SQ_DEVICE void attn_range(AtSmem& sm, const bf16* __restrict__ proj, bool rel, int p, int k0, int k1, uint4 (&pk)[AT_PRE],
                          uint4 (&pv)[AT_PRE], Load load, float (&o)[GQ]) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float m = -INFINITY, l = 0.0f;  // per head (warps 0..2, lane-uniform)
#pragma unroll
    for (int i = 0; i < GQ; ++i) o[i] = 0.0f;
    const float scale = rsqrtf((float)HD);
    for (int kb = k0; kb < k1; kb += AT_T) {
        const int nk = min(AT_T, k1 - kb);
        __syncthreads();
        // The tile's rows are in pk / pv (loaded during the previous tile); stage them, then start the next
        // tile's loads so that they overlap this tile's scores and sums.
#pragma unroll
        for (int u = 0; u < AT_PRE; ++u) {
            const int i = tid + u * AT_THREADS;
            const int j = i / (HD / 8), c = (i % (HD / 8)) * 8;
            float kv[8], vv[8];
            if (j < nk) {
                const uint4 kr = pk[u], vr = pv[u];
                const bf16* kp = reinterpret_cast<const bf16*>(&kr);
                const bf16* vp = reinterpret_cast<const bf16*>(&vr);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    kv[e] = bf2f(kp[e]);
                    vv[e] = bf2f(vp[e]);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kv[e] = vv[e] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sm.ks[j][c + e] = kv[e];
                sm.vs[j][c + e] = vv[e];
            }
        }
        if (kb + AT_T < k1) {
#pragma unroll
            for (int u = 0; u < AT_PRE; ++u) {
                const int i = tid + u * AT_THREADS, j = i / (HD / 8), c = (i % (HD / 8)) * 8, key = kb + AT_T + j;
                if (key < k1) load(key, c, pk[u], pv[u]);
            }
        }
        __syncthreads();
        if (warp < GQ) {
            const int j = lane, key = kb + j;
            float s = -INFINITY;
            if (j < nk) {
                float acc = 0.0f;
#pragma unroll 16
                for (int d = 0; d < HD; ++d) acc += sm.qs[warp][d] * sm.ks[j][d];
                s = acc * scale;
                const int dist = p - key;
                if (rel && dist >= 0 && dist < EXT) {
                    float b = 0.0f;
#pragma unroll
                    for (int r = 0; r < DREL; ++r) b += sm.rs[warp][r] * bf2f(proj[r * EXT + dist]);
                    s += b;
                }
            }
            const float mx = fmaxf(m, warp_max(s));
            const float pr = j < nk ? __expf(s - mx) : 0.0f;
            const float c = __expf(m - mx);
            l = l * c + warp_sum(pr);
            m = mx;
            sm.ps[warp][j] = pr;
            if (lane == 0) sm.scl[warp] = c;
        }
        __syncthreads();
        // Each head's sum in key order; the heads' chains interleaved (and a full tile unrolled) so that
        // the shared-memory loads and FMAs overlap.
        float acc[GQ];
#pragma unroll
        for (int i = 0; i < GQ; ++i) acc[i] = o[i] * sm.scl[i];
        auto pv = [&](int j) {
            const float v = sm.vs[j][tid];
#pragma unroll
            for (int i = 0; i < GQ; ++i) acc[i] += sm.ps[i][j] * v;
        };
        if (nk == AT_T) {
#pragma unroll
            for (int j = 0; j < AT_T; ++j) pv(j);
        } else {
            for (int j = 0; j < nk; ++j) pv(j);
        }
#pragma unroll
        for (int i = 0; i < GQ; ++i) o[i] = acc[i];
    }
    __syncthreads();
    // Warps 0..2 hold their head's (m, l); share them.
    if (warp < GQ && lane == 0) {
        sm.ml[warp][0] = m;
        sm.ml[warp][1] = l;
    }
    __syncthreads();
}

// The key range of split `split` of `splits` for query position p: keys up to hi = p (or, with `block`,
// start + block - 1), from max(0, hi - window + 1) (window 0: from 0), ranges of at least min_keys.
SQ_DEVICE void attn_split_keys(int p, int start, int block, int window, int min_keys, int split, int splits, int& k0, int& k1) {
    const int hi = block ? start + block - 1 : p;
    const int lo = window ? max(0, hi - window + 1) : 0;
    const int n = hi + 1 - lo;
    const int per = max(min_keys, (n + splits - 1) / splits);
    k0 = lo + split * per;
    k1 = min(hi + 1, k0 + per);
}

// Block (t, g, split) of attn_kernel (also attn_rows_kernel's for rows it takes alone).
SQ_DEVICE void attn_row(const AttnArgs& a, AtSmem& sm) {
    const int t = blockIdx.x, g = blockIdx.y, split = blockIdx.z, splits = gridDim.z, tid = threadIdx.x;
    const SeqRow sr = seq_row(a.sq, t);
    const int p = sr.pos, start = a.sq->start[sr.s];
    const bf16* kc = tab_ptr<const bf16>(sr, a.visit, T_K);
    const bf16* vc = tab_ptr<const bf16>(sr, a.visit, T_V);
    const int cache_rows = tab_rows(sr, a.visit);
    int k0, k1;
    attn_split_keys(p, start, a.block, a.window, a.min_keys, split, splits, k0, k1);
    // The first tile's keys and values of earlier steps' positions (before start: no kernel of this step
    // writes them) load before the dependency wait; this step's rows after it.
    uint4 pk[AT_PRE], pv[AT_PRE];
    const int first_new = start;
    auto load = [&](int key, int c, uint4& k, uint4& v) {
        const size_t row = (size_t)(key % cache_rows) * KVD + g * HD + c;
        k = *reinterpret_cast<const uint4*>(kc + row);
        v = *reinterpret_cast<const uint4*>(vc + row);
    };
#pragma unroll
    for (int u = 0; u < AT_PRE; ++u) {
        const int i = tid + u * AT_THREADS, j = i / (HD / 8), c = (i % (HD / 8)) * 8, key = k0 + j;
        if (key < k1 && key < first_new) load(key, c, pk[u], pv[u]);
    }
    pdl_wait();
#pragma unroll
    for (int u = 0; u < AT_PRE; ++u) {
        const int i = tid + u * AT_THREADS, j = i / (HD / 8), c = (i % (HD / 8)) * 8, key = k0 + j;
        if (key < k1 && key >= first_new) load(key, c, pk[u], pv[u]);
    }
    for (int i = tid; i < GQ * HD; i += AT_THREADS) sm.qs[i / HD][i % HD] = bf2f(a.q[(size_t)t * QD + (g * GQ + i / HD) * HD + i % HD]);
    if (tid < GQ * DREL) sm.rs[tid / DREL][tid % DREL] = a.rel ? a.rel[((size_t)t * H + g * GQ + tid / DREL) * DREL + tid % DREL] : 0.0f;
    float o[GQ];
    attn_range(sm, a.proj, a.rel != nullptr, p, k0, k1, pk, pv, load, o);
#pragma unroll
    for (int i = 0; i < GQ; ++i) {
        float* dst = a.part + (((size_t)t * H + g * GQ + i) * splits + split) * (2 + HD);
        if (tid == 0) {
            dst[0] = sm.ml[i][0];
            dst[1] = sm.ml[i][1];
        }
        dst[2 + tid] = o[i];
    }
}

__global__ void __launch_bounds__(AT_THREADS) attn_kernel(AttnArgs a) {
    pdl_launch_dependents();
    __shared__ AtSmem sm;
    attn_row(a, sm);
}

// attn_kernel for the rows of one sequence that share a key range's start (verify steps: consecutive
// positions mostly split their keys at the same boundaries; drafter blocks: every row has the same range):
// the rows' tiles of keys and values load once for all of them. Rows of a sequence go in groups of AR_Q
// from its first row; block (t, g, split) of a group's first row takes every row of the group whose split
// starts where its own does, and any other row whose start differs takes itself (block t). Per row
// everything is attn_range's: its own tiles from its k0 (the same tiles for rows of the same k0, its own
// count of keys in its last one), the same score sums, online softmax and value sums in the same order.
constexpr int AR_Q = 8, AR_C = AR_Q * GQ / 4;  // rows of a group; (row, head) items per warp (4 warps)
struct ArSmem {
    float qs[AR_Q][GQ][HD];
    float rs[AR_Q][GQ][DREL];
    float ks[AT_T][HD + 1];
    float vs[AT_T][HD];
    float ps[AR_Q][GQ][AT_T];
    float scl[AR_Q][GQ];
    float ml[AR_Q][GQ][2];
};
constexpr size_t AR_SMEM = sizeof(ArSmem);

__global__ void __launch_bounds__(AT_THREADS) attn_rows_kernel(AttnArgs a) {
    pdl_launch_dependents();
    extern __shared__ __align__(16) unsigned char ar_raw[];
    ArSmem& sm = *reinterpret_cast<ArSmem*>(ar_raw);
    const int t = blockIdx.x, g = blockIdx.y, split = blockIdx.z, splits = gridDim.z, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const SeqRow sr = seq_row(a.sq, t);
    const int start = a.sq->start[sr.s], row0 = a.sq->row0[sr.s], rows = a.sq->row0[sr.s + 1] - row0;
    const int first = row0 + sr.t / AR_Q * AR_Q, gn = min(AR_Q, row0 + rows - first);
    auto range = [&](int r, int& k0, int& k1) { attn_split_keys(start + (r - row0), start, a.block, a.window, a.min_keys, split, splits, k0, k1); };
    int k0, k1t, k0f, k1f;
    range(t, k0, k1t);
    range(first, k0f, k1f);
    // The rows this block computes: rows first + i for bits i of `set`.
    unsigned set = 0;
    if (t == first) {
        for (int i = 0; i < gn; ++i) {
            int r0, r1;
            range(first + i, r0, r1);
            if (r0 == k0) set |= 1u << i;
        }
    } else if (k0 == k0f) {
        return;
    } else {
        set = 1u << (t - first);
    }
    if (set == 1u << (t - first)) {
        // A row alone: attn_kernel's block.
        attn_row(a, *reinterpret_cast<AtSmem*>(ar_raw));
        return;
    }
    int k1 = k0;  // the union of the rows' ranges
    for (int i = 0; i < AR_Q; ++i)
        if (set >> i & 1) {
            int r0, r1;
            range(first + i, r0, r1);
            k1 = max(k1, r1);
        }
    const bf16* kc = tab_ptr<const bf16>(sr, a.visit, T_K);
    const bf16* vc = tab_ptr<const bf16>(sr, a.visit, T_V);
    const int cache_rows = tab_rows(sr, a.visit);
    uint4 pk[AT_PRE], pv[AT_PRE];
    auto load = [&](int key, int c, uint4& k, uint4& v) {
        const size_t row = (size_t)(key % cache_rows) * KVD + g * HD + c;
        k = *reinterpret_cast<const uint4*>(kc + row);
        v = *reinterpret_cast<const uint4*>(vc + row);
    };
#pragma unroll
    for (int u = 0; u < AT_PRE; ++u) {
        const int i = tid + u * AT_THREADS, j = i / (HD / 8), c = (i % (HD / 8)) * 8, key = k0 + j;
        if (key < k1 && key < start) load(key, c, pk[u], pv[u]);
    }
    pdl_wait();
#pragma unroll
    for (int u = 0; u < AT_PRE; ++u) {
        const int i = tid + u * AT_THREADS, j = i / (HD / 8), c = (i % (HD / 8)) * 8, key = k0 + j;
        if (key < k1 && key >= start) load(key, c, pk[u], pv[u]);
    }
    for (int q = 0; q < AR_Q; ++q) {
        if (!(set >> q & 1)) continue;
        const int r = first + q;
        for (int i = tid; i < GQ * HD; i += AT_THREADS) sm.qs[q][i / HD][i % HD] = bf2f(a.q[(size_t)r * QD + (g * GQ + i / HD) * HD + i % HD]);
        if (tid < GQ * DREL) sm.rs[q][tid / DREL][tid % DREL] = a.rel ? a.rel[((size_t)r * H + g * GQ + tid / DREL) * DREL + tid % DREL] : 0.0f;
    }
    // Row q's key range end.
    int rend[AR_Q];
#pragma unroll
    for (int q = 0; q < AR_Q; ++q) {
        int r0, r1 = k0;
        if (set >> q & 1) range(first + q, r0, r1);
        rend[q] = r1;
    }
    const bool rel = a.rel != nullptr;
    const float scale = rsqrtf((float)HD);
    // Per (row, head) item handled by this warp: running maximum and sum (lane-uniform).
    float m[AR_C], l[AR_C];
#pragma unroll
    for (int c = 0; c < AR_C; ++c) {
        m[c] = -INFINITY;
        l[c] = 0.0f;
    }
    float o[AR_Q][GQ];
#pragma unroll
    for (int q = 0; q < AR_Q; ++q)
#pragma unroll
        for (int i = 0; i < GQ; ++i) o[q][i] = 0.0f;
    for (int kb = k0; kb < k1; kb += AT_T) {
        const int nk = min(AT_T, k1 - kb);
        __syncthreads();
#pragma unroll
        for (int u = 0; u < AT_PRE; ++u) {
            const int i = tid + u * AT_THREADS;
            const int j = i / (HD / 8), c = (i % (HD / 8)) * 8;
            float kv[8], vv[8];
            if (j < nk) {
                const uint4 kr = pk[u], vr = pv[u];
                const bf16* kp = reinterpret_cast<const bf16*>(&kr);
                const bf16* vp = reinterpret_cast<const bf16*>(&vr);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    kv[e] = bf2f(kp[e]);
                    vv[e] = bf2f(vp[e]);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kv[e] = vv[e] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sm.ks[j][c + e] = kv[e];
                sm.vs[j][c + e] = vv[e];
            }
        }
        if (kb + AT_T < k1) {
#pragma unroll
            for (int u = 0; u < AT_PRE; ++u) {
                const int i = tid + u * AT_THREADS, j = i / (HD / 8), c = (i % (HD / 8)) * 8, key = kb + AT_T + j;
                if (key < k1) load(key, c, pk[u], pv[u]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < AR_C; ++c) {
            const int item = c * 4 + warp, q = item / GQ, hh = item % GQ;
            if (q >= AR_Q || !(set >> q & 1) || kb >= rend[q]) continue;
            const int nq = min(AT_T, rend[q] - kb), p = start + (first + q - row0);
            const int j = lane, key = kb + j;
            float s = -INFINITY;
            if (j < nq) {
                float acc = 0.0f;
#pragma unroll 16
                for (int d = 0; d < HD; ++d) acc += sm.qs[q][hh][d] * sm.ks[j][d];
                s = acc * scale;
                const int dist = p - key;
                if (rel && dist >= 0 && dist < EXT) {
                    float b = 0.0f;
#pragma unroll
                    for (int r = 0; r < DREL; ++r) b += sm.rs[q][hh][r] * bf2f(a.proj[r * EXT + dist]);
                    s += b;
                }
            }
            const float mx = fmaxf(m[c], warp_max(s));
            const float pr = j < nq ? __expf(s - mx) : 0.0f;
            const float cc = __expf(m[c] - mx);
            l[c] = l[c] * cc + warp_sum(pr);
            m[c] = mx;
            sm.ps[q][hh][j] = pr;
            if (lane == 0) sm.scl[q][hh] = cc;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < AR_Q; ++q) {
            if (!(set >> q & 1) || kb >= rend[q]) continue;
            const int nq = min(AT_T, rend[q] - kb);
            float acc[GQ];
#pragma unroll
            for (int i = 0; i < GQ; ++i) acc[i] = o[q][i] * sm.scl[q][i];
            auto pvs = [&](int j) {
                const float v = sm.vs[j][tid];
#pragma unroll
                for (int i = 0; i < GQ; ++i) acc[i] += sm.ps[q][i][j] * v;
            };
            if (nq == AT_T) {
#pragma unroll
                for (int j = 0; j < AT_T; ++j) pvs(j);
            } else {
                for (int j = 0; j < nq; ++j) pvs(j);
            }
#pragma unroll
            for (int i = 0; i < GQ; ++i) o[q][i] = acc[i];
        }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < AR_C; ++c) {
        const int item = c * 4 + warp, q = item / GQ, hh = item % GQ;
        if (q < AR_Q && (set >> q & 1) && lane == 0) {
            sm.ml[q][hh][0] = m[c];
            sm.ml[q][hh][1] = l[c];
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < AR_Q; ++q) {
        if (!(set >> q & 1)) continue;
        const int r = first + q;
#pragma unroll
        for (int i = 0; i < GQ; ++i) {
            float* dst = a.part + (((size_t)r * H + g * GQ + i) * splits + split) * (2 + HD);
            if (tid == 0) {
                dst[0] = sm.ml[q][i][0];
                dst[1] = sm.ml[q][i][1];
            }
            dst[2 + tid] = o[q][i];
        }
    }
}

// Tensor-core attention for prefill chunks: block (16 query positions t0 .., KV head g), warp w = query head
// g * 3 + w over its 16 positions (one m16 tile). Keys in tiles of 64 through shared memory; S = Q K^T and
// O += P V on BF16 MMAs (P from the S accumulators); the relative bias (keys within 1024 positions) and
// the masks per element; online softmax; then the sink and the output gate. Same arguments as attn_kernel
// (rel required; no block mode).
constexpr int TC_Q = 16, TC_K = 64, TC_W = GQ, TC_LD = HD + 8, TC_B2 = TC_Q + TC_K;
constexpr size_t TC_SMEM = (size_t)(GQ * TC_Q * TC_LD + 2 * TC_K * TC_LD) * 2 + (size_t)TC_W * TC_Q * TC_B2 * 4 + (size_t)GQ * TC_Q * DREL * 4;

__global__ void __launch_bounds__(TC_W * 32) attn_tc_kernel(AttnArgs a, int T, const float* __restrict__ sink, const float* __restrict__ lin, int ld,
                                                            int gate_off, bf16* out) {
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16* Qs = reinterpret_cast<bf16*>(smem_raw);  // [48][TC_LD]
    bf16* Ks = Qs + GQ * TC_Q * TC_LD;               // [64][TC_LD]
    bf16* Vs = Ks + TC_K * TC_LD;                    // [64][TC_LD]
    float* B2 = reinterpret_cast<float*>(Vs + TC_K * TC_LD);  // [3][16][80]
    float* Rs = B2 + TC_W * TC_Q * TC_B2;                     // [3][16][16]
    const int t0 = blockIdx.x * TC_Q, g = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int gq = lane >> 2, t4 = lane & 3;
    // Prefill: one sequence.
    const SeqRow sr = seq_row(a.sq, 0);
    const int start = sr.pos;
    const bf16* kc = tab_ptr<const bf16>(sr, a.visit, T_K);
    const bf16* vc = tab_ptr<const bf16>(sr, a.visit, T_V);
    const int cache_rows = tab_rows(sr, a.visit);
    const int rows = min(TC_Q, T - t0);
    // Q rows (head-major) and relative states.
    for (int i = tid; i < GQ * TC_Q * (HD / 8); i += TC_W * 32) {
        const int r = i / (HD / 8), c = (i % (HD / 8)) * 8, hh = r / TC_Q, qi = r % TC_Q;
        const bool ok = qi < rows;
        cp_async16(Qs + r * TC_LD + c, a.q + (size_t)(t0 + (ok ? qi : 0)) * QD + (g * GQ + hh) * HD + c, ok);
    }
    cp_async_commit();
    for (int i = tid; i < GQ * TC_Q * DREL; i += TC_W * 32) {
        const int hh = i / (TC_Q * DREL), qi = (i / DREL) % TC_Q, r = i % DREL;
        Rs[i] = qi < rows ? a.rel[((size_t)(t0 + qi) * H + g * GQ + hh) * DREL + r] : 0.0f;
    }
    const int p_first = start + t0, p_last = start + t0 + rows - 1;
    const int lo = a.window ? max(0, p_first - a.window + 1) : 0;
    const int h = g * GQ + w;
    // Rows of this thread: gq and gq + 8 (positions p_first + gq, + 8).
    const int pr[2] = {p_first + gq, p_first + gq + 8};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    const float scale = rsqrtf((float)HD);
    float* b2 = B2 + w * TC_Q * TC_B2;
    const float* rs = Rs + w * TC_Q * DREL;
    // The relative states as the A fragment of the bias MMA (16 rows x 16 states, BF16).
    __syncthreads();
    uint32_t ra[4];
    {
        auto pk = [&](int row, int col) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(rs[row * DREL + col], rs[row * DREL + col + 1]);
            return *reinterpret_cast<const uint32_t*>(&v);
        };
        ra[0] = pk(gq, t4 * 2);
        ra[1] = pk(gq + 8, t4 * 2);
        ra[2] = pk(gq, t4 * 2 + 8);
        ra[3] = pk(gq + 8, t4 * 2 + 8);
    }
    for (int kb = lo; kb <= p_last; kb += TC_K) {
        __syncthreads();
        for (int i = tid; i < TC_K * (HD / 8); i += TC_W * 32) {
            const int j = i / (HD / 8), c = (i % (HD / 8)) * 8;
            const bool ok = kb + j <= p_last;
            const size_t row = (size_t)((ok ? kb + j : kb) % cache_rows) * KVD + g * HD + c;
            cp_async16(Ks + j * TC_LD + c, kc + row, ok);
            cp_async16(Vs + j * TC_LD + c, vc + row, ok);
        }
        cp_async_commit();
        // Relative bias by distance, for the tile's distances dmin .. dmin + 78 (row i, key kb + j:
        // d = p_first + i - kb - j, index i + 63 - j).
        const int dmin = p_first - (kb + TC_K - 1);
        const bool bias = dmin < EXT;
        if (bias) {
            // b2[i, x] = rel[i] . proj[:, dmin + x] (zero outside 0 .. EXT - 1) for x < 80: MMAs of
            // 16 rows x 8 distances over the 16 states.
#pragma unroll
            for (int nt = 0; nt < TC_B2 / 8; ++nt) {
                const int d = dmin + nt * 8 + gq;
                const bool ok = d >= 0 && d < EXT;
                auto pv = [&](int r) { return ok ? a.proj[r * EXT + d] : __float2bfloat16(0.0f); };
                const __nv_bfloat162 b01 = __halves2bfloat162(pv(t4 * 2), pv(t4 * 2 + 1));
                const __nv_bfloat162 b23 = __halves2bfloat162(pv(t4 * 2 + 8), pv(t4 * 2 + 9));
                const uint32_t bb[2] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_bf16(c, ra, bb);
                b2[gq * TC_B2 + nt * 8 + t4 * 2] = c[0];
                b2[gq * TC_B2 + nt * 8 + t4 * 2 + 1] = c[1];
                b2[(gq + 8) * TC_B2 + nt * 8 + t4 * 2] = c[2];
                b2[(gq + 8) * TC_B2 + nt * 8 + t4 * 2 + 1] = c[3];
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        float sc[TC_K / 8][4];
#pragma unroll
        for (int j = 0; j < TC_K / 8; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            uint32_t af[4];
            ldmatrix_x4(af, Qs + (w * TC_Q + (lane & 15)) * TC_LD + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < TC_K / 16; ++j) {
                uint32_t bf[4];
                ldmatrix_x4(bf, Ks + (j * 16 + (lane & 7) + ((lane >> 4) << 3)) * TC_LD + kk + ((lane >> 3) & 1) * 8);
                mma_bf16(sc[2 * j], af, bf);
                mma_bf16(sc[2 * j + 1], af, bf + 2);
            }
        }
        // Scale, bias, masks; row maxima.
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < TC_K / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ri = e >> 1, key = kb + j * 8 + t4 * 2 + (e & 1);
                const int i = gq + ri * 8, d = pr[ri] - key;
                float v = sc[j][e] * scale;
                if (bias && d < EXT && d >= 0) v += b2[i * TC_B2 + (i + TC_K - 1 - (key - kb))];
                if (d < 0 || (a.window && d >= a.window) || i >= rows) v = -INFINITY;
                sc[j][e] = v;
                mx[ri] = fmaxf(mx[ri], v);
            }
        float cf[2];
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            mx[ri] = fmaxf(mx[ri], __shfl_xor_sync(0xffffffff, mx[ri], 1));
            mx[ri] = fmaxf(mx[ri], __shfl_xor_sync(0xffffffff, mx[ri], 2));
            const float mn = fmaxf(m[ri], mx[ri]);
            cf[ri] = mn == -INFINITY ? 1.0f : __expf(m[ri] - mn);
            m[ri] = mn;
        }
        float rsum[2] = {0.0f, 0.0f};
        uint32_t pf[TC_K / 16][4];
#pragma unroll
        for (int j = 0; j < TC_K / 8; ++j) {
            float pv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ri = e >> 1;
                pv[e] = m[ri] == -INFINITY ? 0.0f : __expf(sc[j][e] - m[ri]);
                rsum[ri] += pv[e];
            }
            const __nv_bfloat162 lo2 = __floats2bfloat162_rn(pv[0], pv[1]), hi2 = __floats2bfloat162_rn(pv[2], pv[3]);
            pf[j / 2][(j & 1) * 2] = *reinterpret_cast<const uint32_t*>(&lo2);
            pf[j / 2][(j & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&hi2);
        }
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            rsum[ri] += __shfl_xor_sync(0xffffffff, rsum[ri], 1);
            rsum[ri] += __shfl_xor_sync(0xffffffff, rsum[ri], 2);
            l[ri] = l[ri] * cf[ri] + rsum[ri];
        }
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            o[j][0] *= cf[0];
            o[j][1] *= cf[0];
            o[j][2] *= cf[1];
            o[j][3] *= cf[1];
        }
        // O += P V: k-steps of 16 keys; P's A fragment from S tiles 2s, 2s + 1.
#pragma unroll
        for (int ks = 0; ks < TC_K / 16; ++ks) {
            uint32_t af[4] = {pf[ks][0], pf[ks][1], pf[ks][2], pf[ks][3]};
#pragma unroll
            for (int nj = 0; nj < HD / 16; ++nj) {
                uint32_t bf[4];
                ldmatrix_x4_trans(bf, Vs + (ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TC_LD + nj * 16 + (lane >> 4) * 8);
                mma_bf16(o[2 * nj], af, bf);
                mma_bf16(o[2 * nj + 1], af, bf + 2);
            }
        }
    }
    // Sink, normalization, gate.
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int i = gq + ri * 8;
        if (i >= rows) continue;
        const int t = t0 + i;
        const float sk = sink[(size_t)t * H + h];
        const float M = fmaxf(m[ri], sk);
        const float f = __expf(m[ri] - M);
        const float inv = 1.0f / (l[ri] * f + __expf(sk - M));
#pragma unroll
        for (int j = 0; j < HD / 8; ++j)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                const int d = j * 8 + t4 * 2 + x;
                const float gate = sigmoidf(lin[(size_t)t * ld + gate_off + h * HD + d]);
                out[(size_t)t * QD + h * HD + d] = f2bf(o[j][ri * 2 + x] * f * inv * gate);
            }
    }
}

// Merges the splits of (t, head) with the sink (none when null) and applies the output gate (none when lin
// is null): out BF16 [T, 3072] = attention * sigmoid(gate), gate at lin[t * ld + gate_off + h * 128 + d].
__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part, int splits, const float* __restrict__ sink,
                                                        const float* __restrict__ lin, int ld, int gate_off, bf16* out) {
    pdl_launch_dependents();
    pdl_wait();
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* base = part + ((size_t)t * H + h) * splits * (2 + HD);
    const float sk = sink ? sink[(size_t)t * H + h] : -INFINITY;
    float M = sk;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, base[s * (2 + HD)]);
    float L = sink ? __expf(sk - M) : 0.0f, o = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* b = base + s * (2 + HD);
        if (b[1] == 0.0f) continue;
        const float w = __expf(b[0] - M);
        L += b[1] * w;
        o += b[2 + d] * w;
    }
    const float gate = lin ? sigmoidf(lin[(size_t)t * ld + gate_off + h * HD + d]) : 1.0f;
    out[(size_t)t * QD + h * HD + d] = f2bf(o / L * gate);
}

// ---------------------------------------------------------------------------------------------------------
// Router: score = sigmoid(logit); the 8 experts of largest score + bias; weights = score / sum * scale.
__global__ void __launch_bounds__(E) route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, float scale, int* sel_e,
                                                  float* sel_w) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float key[E], sc[E];
    __shared__ float red[32];
    const int t = blockIdx.x, e = threadIdx.x;
    const float s = sigmoidf(logits[(size_t)t * E + e]);
    sc[e] = s;
    key[e] = s + bias[e];
    __syncthreads();
    int rank = 0;
    const float me = key[e];
    for (int f = 0; f < E; ++f) rank += key[f] > me || (key[f] == me && f < e);
    const bool chosen = rank < TOPK;
    const float total = block_sum(chosen ? s : 0.0f, red);
    if (chosen) {
        sel_e[t * TOPK + rank] = e;
        sel_w[t * TOPK + rank] = s / (total + 1e-20f) * scale;
    }
}

// Routing of up to SMALL_ROWS tokens and the pairs' order by expert (ties by pair), one block of 1024
// threads (8 tokens at a time, 128 threads a token).
constexpr int SMALL_ROWS = 64;
// With `groups`: the ordered pairs also in groups of at most EX_G with the same expert (see EX_G).
constexpr int EX_G = 4;
__global__ void __launch_bounds__(1024) route_order_kernel(const float* __restrict__ logits, const float* __restrict__ bias, float scale, int T,
                                                           int* sel_e, float* sel_w, int* order, int* groups) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float key[8][E], picked[8][TOPK];
    __shared__ int se[SMALL_ROWS * TOPK];
    __shared__ int count[E], gbase[E + 1];
    const int g = threadIdx.x / E, e = threadIdx.x % E;
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int t = t0 + g;
        float sc = 0.0f;
        if (t < T) {
            sc = sigmoidf(logits[(size_t)t * E + e]);
            key[g][e] = sc + bias[e];
        }
        __syncthreads();
        if (t < T) {
            const float me = key[g][e];
            int rank = 0;
            for (int f = 0; f < E; ++f) rank += key[g][f] > me || (key[g][f] == me && f < e);
            if (rank < TOPK) {
                se[t * TOPK + rank] = e;
                picked[g][rank] = sc;
            }
        }
        __syncthreads();
        if (t < T && e < TOPK) {
            float total = 0.0f;
            for (int k = 0; k < TOPK; ++k) total += picked[g][k];
            sel_e[t * TOPK + e] = se[t * TOPK + e];
            sel_w[t * TOPK + e] = picked[g][e] / (total + 1e-20f) * scale;
        }
        __syncthreads();
    }
    const int pairs = T * TOPK;
    if (groups) {
        if (threadIdx.x < E) count[threadIdx.x] = 0;
        __syncthreads();
        for (int p = threadIdx.x; p < pairs; p += blockDim.x) atomicAdd(&count[se[p]], 1);
        __syncthreads();
        if (threadIdx.x == 0) {
            int n = 0;
            for (int x = 0; x < E; ++x) {
                gbase[x] = n;
                n += (count[x] + EX_G - 1) / EX_G;
            }
            gbase[E] = n;
            groups[0] = n;
        }
        __syncthreads();
    }
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int ep = se[p];
        int below = 0, before = 0;
        for (int q = 0; q < pairs; ++q) {
            below += se[q] < ep;
            before += se[q] == ep && q < p;
        }
        const int rank = below + before;
        order[rank] = p;
        // groups: [count][first ranks (pairs)][sizes (pairs)].
        if (groups && before % EX_G == 0) {
            const int gid = gbase[ep] + before / EX_G;
            groups[1 + gid] = rank;
            groups[1 + pairs + gid] = min(EX_G, count[ep] - before);
        }
    }
}

// Pairs (t * 8 + k) ordered by expert: order[...] (one block).
__global__ void __launch_bounds__(1024) moe_order_kernel(const int* __restrict__ sel_e, int pairs, int* order) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ int count[E], cursor[E];
    for (int i = threadIdx.x; i < E; i += blockDim.x) count[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&count[sel_e[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0;
        for (int i = 0; i < E; ++i) {
            cursor[i] = o;
            o += count[i];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) order[atomicAdd(&cursor[sel_e[i]], 1)] = i;
}

// Expert weights: NVFP4 (codes [E, R, K / 2] low nibble first, E4M3 scales [E, R, K / 16], s2 [E]) or MXFP8
// (E4M3 [E, R, K], UE8M0 scales [E, R, K / 32]).
struct ExpertW {
    const uint8_t* w;
    const uint8_t* sc;
    const float* s2;
};

// Rows n0 .. n0 + R - 1 of expert e times the BF16 vector x (length K): one warp, F32 sums in all lanes.
// The rows are one contiguous run of 16-byte chunks (NVFP4: 32 values and 2 scale bytes; MXFP8: 16 values
// and half a scale byte); lane l takes chunks l, l + 32, ..., so every load is 16 bytes and every lane is
// busy (R * chunks per row is a multiple of 32 for every Inkling shape).
// Nine chunks' weights in flight per lane (R * chunks per row is a multiple of 288 for every shape).
constexpr int EX_U = 9;

// An input row staged in shared memory for the NVFP4 per-pair kernels: 16-byte piece h (0..3) of chunk cc
// (32 values) at xs_slot(cc, h), swizzled so that 8 lanes reading piece h of 8 consecutive chunks hit
// distinct bank groups (one 128-byte phase, no conflicts).
SQ_DEVICE int xs_slot(int cc, int h) { return cc * 4 + ((h + (cc >> 1)) & 3); }

// Copies `n` values (a multiple of 32) of a BF16 row into `dst` as xs_slot lays them out (one warp); L2:
// through L2 only (rows the kernel just before wrote in place, under PDL), else as rows_dot reads its
// input (the warps of a block often stage the same token's row: 8 pairs a token).
template <bool L2>
SQ_DEVICE void stage_x(const bf16* __restrict__ src, int n, uint4* dst) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    for (int i = threadIdx.x & 31; i < n / 8; i += 32) dst[xs_slot(i >> 2, i & 3)] = L2 ? __ldcg(s + i) : s[i];
    __syncwarp();
}

// One round of a lane's chunks (c0 = lane + 32 * EX_U * round) of rows n0 .. n0 + R - 1 of expert e.
template <bool FP4, int R, int U = EX_U>
SQ_DEVICE void rows_load(const ExpertW& wt, int e, int rows_per_expert, int n0, int K, int c0, uint4 (&wv)[U], uint16_t (&sv)[U]) {
    constexpr int CV = FP4 ? 32 : 16;
    const int cpr = K / CV, total = R * cpr;
    const size_t row0 = (size_t)e * rows_per_expert + n0;
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int c = c0 + 32 * u, r = c / cpr, cc = c % cpr;
        const bool ok = c < total;
        wv[u] = ok ? ld_stream(wt.w + (row0 + r) * (FP4 ? K / 2 : K) + (size_t)cc * 16) : make_uint4(0, 0, 0, 0);
        if constexpr (FP4)
            sv[u] = ok ? *reinterpret_cast<const uint16_t*>(wt.sc + (row0 + r) * (K / 16) + cc * 2) : 0;
        else
            sv[u] = ok ? wt.sc[(row0 + r) * (K / 32) + cc / 2] : 0;
    }
}

// With `pre`, the first round's chunks are already loaded (rows_load at c0 = lane).
// U chunks a lane in flight per round (the sums run in chunk order whatever U).
// XS (NVFP4): x is a row staged in shared memory by stage_x (`xs`), not in global memory.
template <bool FP4, int R, int U = EX_U, bool XS = false>
SQ_DEVICE void rows_dot(const ExpertW& wt, int e, int rows_per_expert, int n0, int K, const bf16* x, float (&out)[R],
                        const uint4* pre_w = nullptr, const uint16_t* pre_s = nullptr, const uint4* xs_row = nullptr) {
    constexpr int CV = FP4 ? 32 : 16;  // values per chunk
    const int lane = threadIdx.x & 31, cpr = K / CV, total = R * cpr;
#pragma unroll
    for (int r = 0; r < R; ++r) out[r] = 0.0f;
    for (int c0 = lane; c0 < total; c0 += 32 * U) {
        uint4 wv[U];
        uint16_t sv[U];
        if (pre_w && c0 == lane) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                wv[u] = pre_w[u];
                sv[u] = pre_s[u];
            }
        } else {
            rows_load<FP4, R, U>(wt, e, rows_per_expert, n0, K, c0, wv, sv);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = c0 + 32 * u;
            if (c >= total) break;
            const int r = c / cpr, cc = c % cpr;
            const uint4 w = wv[u];
            float xs[CV];
            const uint4* src = reinterpret_cast<const uint4*>(x + cc * CV);
#pragma unroll
            for (int h = 0; h < CV / 8; ++h) {
                const uint4 v = XS ? xs_row[xs_slot(cc, h)] : src[h];
                const bf16* pv = reinterpret_cast<const bf16*>(&v);
#pragma unroll
                for (int i = 0; i < 8; ++i) xs[h * 8 + i] = bf2f(pv[i]);
            }
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&w);
            float acc;
            if constexpr (FP4) {
                const uint16_t sc2 = sv[u];
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(b[i], __NV_E2M1);
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                    if (i < 8) {
                        a0 = fmaf(f.x, xs[2 * i], a0);
                        a0 = fmaf(f.y, xs[2 * i + 1], a0);
                    } else {
                        a1 = fmaf(f.x, xs[2 * i], a1);
                        a1 = fmaf(f.y, xs[2 * i + 1], a1);
                    }
                }
                acc = a0 * e4m3_value(sc2 & 0xff) + a1 * e4m3_value(sc2 >> 8);
            } else {
                acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(b + 2 * i), __NV_E4M3);
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                    acc = fmaf(f.x, xs[2 * i], acc);
                    acc = fmaf(f.y, xs[2 * i + 1], acc);
                }
                acc *= ue8m0((uint8_t)sv[u]);
            }
#pragma unroll
            for (int q = 0; q < R; ++q)
                if (q == r) out[q] += acc;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) out[r] = warp_sum(out[r]);
}

SQ_DEVICE float softcap(float x, float cap) { return tanhf(x / cap) * cap; }

// Gate/up of every (pair, 8 interleaved rows) item, pairs in expert order: act[pair, i] for 4 indices i =
// rb(softcap(g, 4) * sigmoid(g) * softcap(u, 25)), g = rb(row 2i . x), u = rb(row 2i + 1 . x).
constexpr int EX_R = 8;

template <bool FP4>
__global__ void __launch_bounds__(256) experts_gate_up_kernel(const bf16* __restrict__ x, const int* __restrict__ sel_e, const int* __restrict__ order,
                                                              ExpertW wt, int pairs, float gcap, float ucap, bf16* act) {
    // Dependents launch only after this kernel's wait: the down kernel may then read the routing (complete)
    // and load its weights before its own wait.
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int warps = gridDim.x * 8, items = pairs * (2 * FF / EX_R);
    for (int item = blockIdx.x * 8 + (threadIdx.x >> 5); item < items; item += warps) {
        const int pair = order[item % pairs], n0 = item / pairs * EX_R;
        const int t = pair / TOPK, e = sel_e[pair];
        float v[EX_R];
        rows_dot<FP4, EX_R>(wt, e, 2 * FF, n0, D, x + (size_t)t * D, v);
        const float s2 = FP4 ? wt.s2[e] : 1.0f;
        if (lane < EX_R / 2) {
            float gv = 0.0f, uv = 0.0f;
#pragma unroll
            for (int i = 0; i < EX_R / 2; ++i)
                if (i == lane) {
                    gv = v[2 * i];
                    uv = v[2 * i + 1];
                }
            const float g = gv * s2, u = uv * s2;
            act[(size_t)pair * FF + n0 / 2 + lane] = f2bf(softcap(g, gcap) * sigmoidf(g) * softcap(u, ucap));
        }
    }
}

// Down of every (pair, 8 rows) item: y[pair, n] = rb(row n . act[pair]) (F32 [pairs, D]).
template <bool FP4>
__global__ void __launch_bounds__(256) experts_down_kernel(const bf16* __restrict__ act, const int* __restrict__ sel_e, const int* __restrict__ order,
                                                           ExpertW wt, int pairs, float* y) {
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int warps = gridDim.x * 8, items = pairs * (D / EX_R);
    // The first item's weights before the dependency wait (the routing is complete: see the gate/up kernel;
    // read past L1, which may hold the previous visit's routing).
    const int first = blockIdx.x * 8 + (threadIdx.x >> 5);
    uint4 pw[EX_U];
    uint16_t ps[EX_U];
    if (first < items) {
        const int e = __ldcg(sel_e + __ldcg(order + first % pairs));
        rows_load<FP4, EX_R>(wt, e, D, first / pairs * EX_R, FF, lane, pw, ps);
    }
    pdl_wait();
    auto finish = [&](int pair, int n0, int e, const float (&v)[EX_R]) {
        const float s2 = FP4 ? wt.s2[e] : 1.0f;
        if (lane < EX_R) {
            float vv = 0.0f;
#pragma unroll
            for (int i = 0; i < EX_R; ++i)
                if (i == lane) vv = v[i];
            y[(size_t)pair * D + n0 + lane] = vv * s2;
        }
    };
    // The first item (its weights preloaded) apart from the loop, so that the preloaded registers are
    // free for the others.
    if (first < items) {
        const int pair = order[first % pairs], n0 = first / pairs * EX_R, e = sel_e[pair];
        float v[EX_R];
        rows_dot<FP4, EX_R>(wt, e, D, n0, FF, act + (size_t)pair * FF, v, pw, ps);
        finish(pair, n0, e, v);
    }
    for (int item = first + warps; item < items; item += warps) {
        const int pair = order[item % pairs], n0 = item / pairs * EX_R;
        const int e = sel_e[pair];
        float v[EX_R];
        rows_dot<FP4, EX_R>(wt, e, D, n0, FF, act + (size_t)pair * FF, v);
        finish(pair, n0, e, v);
    }
}

// The per-pair kernels (NVFP4) with the inputs in shared memory: block b takes the 8 pairs of group
// b % groups (warp w: pair 8 g + w in expert order) and the 8-row blocks slice, slice + slices, ... of
// their items (slice = b / groups); each warp stages its pair's input once instead of reading it per item
// from global memory (64-byte chunks per lane, four times the cache lines of the bytes used). The same
// items and sums as the per-pair kernels (8-row steps of 8 sequences 6% faster, 32-row ones 13%).
__global__ void __launch_bounds__(256) experts_gate_up_s_kernel(const bf16* __restrict__ x, const int* __restrict__ sel_e, const int* __restrict__ order,
                                                                ExpertW wt, int pairs, int slices, float gcap, float ucap, bf16* act) {
    __shared__ uint4 xs[8][D / 8];
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int groups = (pairs + 7) / 8, g = blockIdx.x % groups, slice = blockIdx.x / groups;
    const int pi = g * 8 + warp;
    if (pi >= pairs) return;
    const int pair = __ldcg(order + pi), t = pair / TOPK, e = __ldcg(sel_e + pair);
    stage_x<false>(x + (size_t)t * D, D, xs[warp]);
    const float s2 = wt.s2[e];
    for (int blk = slice; blk < 2 * FF / EX_R; blk += slices) {
        const int n0 = blk * EX_R;
        float v[EX_R];
        rows_dot<true, EX_R, EX_U, true>(wt, e, 2 * FF, n0, D, nullptr, v, nullptr, nullptr, xs[warp]);
        if (lane < EX_R / 2) {
            float gv = 0.0f, uv = 0.0f;
#pragma unroll
            for (int i = 0; i < EX_R / 2; ++i)
                if (i == lane) {
                    gv = v[2 * i];
                    uv = v[2 * i + 1];
                }
            const float gg = gv * s2, u = uv * s2;
            act[(size_t)pair * FF + n0 / 2 + lane] = f2bf(softcap(gg, gcap) * sigmoidf(gg) * softcap(u, ucap));
        }
    }
}

__global__ void __launch_bounds__(256) experts_down_s_kernel(const bf16* __restrict__ act, const int* __restrict__ sel_e, const int* __restrict__ order,
                                                             ExpertW wt, int pairs, int slices, float* y) {
    __shared__ uint4 xs[8][FF / 8];
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int groups = (pairs + 7) / 8, g = blockIdx.x % groups, slice = blockIdx.x / groups;
    const int pi = g * 8 + warp;
    if (pi >= pairs) {
        pdl_wait();
        return;
    }
    // The routing is complete (see experts_gate_up_kernel): the first item's weights load before the wait.
    const int pair = __ldcg(order + pi), e = __ldcg(sel_e + pair);
    uint4 pw[EX_U];
    uint16_t ps[EX_U];
    rows_load<true, EX_R>(wt, e, D, slice * EX_R, FF, lane, pw, ps);
    pdl_wait();
    // act: written by the gate/up kernel just before.
    stage_x<true>(act + (size_t)pair * FF, FF, xs[warp]);
    const float s2 = wt.s2[e];
    auto finish = [&](int n0, const float (&v)[EX_R]) {
        if (lane < EX_R) {
            float vv = 0.0f;
#pragma unroll
            for (int i = 0; i < EX_R; ++i)
                if (i == lane) vv = v[i];
            y[(size_t)pair * D + n0 + lane] = vv * s2;
        }
    };
    // The first block (its weights preloaded) apart from the loop, so that the preloaded registers are
    // free for the others.
    {
        float v[EX_R];
        rows_dot<true, EX_R, EX_U, true>(wt, e, D, slice * EX_R, FF, nullptr, v, pw, ps, xs[warp]);
        finish(slice * EX_R, v);
    }
    for (int blk = slice + slices; blk < D / EX_R; blk += slices) {
        float v[EX_R];
        rows_dot<true, EX_R, EX_U, true>(wt, e, D, blk * EX_R, FF, nullptr, v, nullptr, nullptr, xs[warp]);
        finish(blk * EX_R, v);
    }
}

// rows_dot for up to G inputs (np of them, rows of the same expert): each chunk's weights load and decode
// once, then every input's sums run exactly as rows_dot's (the same chunks, FMAs and order), so each
// input's results are bitwise rows_dot's.
template <bool FP4, int R, int G, int U = EX_U>
SQ_DEVICE void rows_dot_g(const ExpertW& wt, int e, int rows_per_expert, int n0, int K, const bf16* const (&x)[G], int np, float (&out)[G][R]) {
    constexpr int CV = FP4 ? 32 : 16;
    const int lane = threadIdx.x & 31, cpr = K / CV, total = R * cpr;
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) out[j][r] = 0.0f;
    for (int c0 = lane; c0 < total; c0 += 32 * U) {
        uint4 wv[U];
        uint16_t sv[U];
        rows_load<FP4, R, U>(wt, e, rows_per_expert, n0, K, c0, wv, sv);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = c0 + 32 * u;
            if (c >= total) break;
            const int r = c / cpr, cc = c % cpr;
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&wv[u]);
            float2 f[CV / 2];
#pragma unroll
            for (int i = 0; i < CV / 2; ++i) {
                const __half2_raw hr = FP4 ? __nv_cvt_fp4x2_to_halfraw2(b[i], __NV_E2M1)
                                           : __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(b + 2 * i), __NV_E4M3);
                f[i] = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            }
#pragma unroll
            for (int j = 0; j < G; ++j) {
                if (j >= np) break;
                float xs[CV];
                const uint4* src = reinterpret_cast<const uint4*>(x[j] + cc * CV);
#pragma unroll
                for (int h = 0; h < CV / 8; ++h) {
                    const uint4 v = src[h];
                    const bf16* pv = reinterpret_cast<const bf16*>(&v);
#pragma unroll
                    for (int i = 0; i < 8; ++i) xs[h * 8 + i] = bf2f(pv[i]);
                }
                float acc;
                if constexpr (FP4) {
                    const uint16_t sc2 = sv[u];
                    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if (i < 8) {
                            a0 = fmaf(f[i].x, xs[2 * i], a0);
                            a0 = fmaf(f[i].y, xs[2 * i + 1], a0);
                        } else {
                            a1 = fmaf(f[i].x, xs[2 * i], a1);
                            a1 = fmaf(f[i].y, xs[2 * i + 1], a1);
                        }
                    }
                    acc = a0 * e4m3_value(sc2 & 0xff) + a1 * e4m3_value(sc2 >> 8);
                } else {
                    acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc = fmaf(f[i].x, xs[2 * i], acc);
                        acc = fmaf(f[i].y, xs[2 * i + 1], acc);
                    }
                    acc *= ue8m0((uint8_t)sv[u]);
                }
#pragma unroll
                for (int q = 0; q < R; ++q)
                    if (q == r) out[j][q] += acc;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) out[j][r] = warp_sum(out[j][r]);
}

// The gate/up and down kernels over groups of pairs of the same expert (route_order_kernel's groups): one
// warp item per (group, 8 rows), the results per pair bitwise those of the per-pair kernels.
template <bool FP4>
__global__ void __launch_bounds__(256) experts_gate_up_g_kernel(const bf16* __restrict__ x, const int* __restrict__ sel_e, const int* __restrict__ order,
                                                                const int* groups, ExpertW wt, int pairs, float gcap, float ucap, bf16* act) {
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int ng = __ldcg(groups), warps = gridDim.x * 8, items = ng * (2 * FF / EX_R);
    for (int item = blockIdx.x * 8 + (threadIdx.x >> 5); item < items; item += warps) {
        const int g = item % ng, n0 = item / ng * EX_R;
        const int first = __ldcg(groups + 1 + g), np = __ldcg(groups + 1 + pairs + g);
        int pr[EX_G];
        const bf16* xp[EX_G];
#pragma unroll
        for (int j = 0; j < EX_G; ++j) {
            pr[j] = j < np ? __ldcg(order + first + j) : 0;
            xp[j] = x + (size_t)(pr[j] / TOPK) * D;
        }
        const int e = __ldcg(sel_e + pr[0]);
        float v[EX_G][EX_R];
        rows_dot_g<FP4, EX_R, EX_G>(wt, e, 2 * FF, n0, D, xp, np, v);
        const float s2 = FP4 ? wt.s2[e] : 1.0f;
#pragma unroll
        for (int j = 0; j < EX_G; ++j) {
            if (j >= np) break;
            if (lane < EX_R / 2) {
                float gv = 0.0f, uv = 0.0f;
#pragma unroll
                for (int i = 0; i < EX_R / 2; ++i)
                    if (i == lane) {
                        gv = v[j][2 * i];
                        uv = v[j][2 * i + 1];
                    }
                const float gg = gv * s2, u = uv * s2;
                act[(size_t)pr[j] * FF + n0 / 2 + lane] = f2bf(softcap(gg, gcap) * sigmoidf(gg) * softcap(u, ucap));
            }
        }
    }
}

template <bool FP4>
__global__ void __launch_bounds__(256) experts_down_g_kernel(const bf16* __restrict__ act, const int* __restrict__ sel_e, const int* __restrict__ order,
                                                             const int* groups, ExpertW wt, int pairs, float* y) {
    pdl_launch_dependents();
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int ng = __ldcg(groups), warps = gridDim.x * 8, items = ng * (D / EX_R);
    for (int item = blockIdx.x * 8 + (threadIdx.x >> 5); item < items; item += warps) {
        const int g = item % ng, n0 = item / ng * EX_R;
        const int first = __ldcg(groups + 1 + g), np = __ldcg(groups + 1 + pairs + g);
        int pr[EX_G];
        const bf16* ap[EX_G];
#pragma unroll
        for (int j = 0; j < EX_G; ++j) {
            pr[j] = j < np ? __ldcg(order + first + j) : 0;
            ap[j] = act + (size_t)pr[j] * FF;
        }
        const int e = __ldcg(sel_e + pr[0]);
        float v[EX_G][EX_R];
        rows_dot_g<FP4, EX_R, EX_G>(wt, e, D, n0, FF, ap, np, v);
        const float s2 = FP4 ? wt.s2[e] : 1.0f;
#pragma unroll
        for (int j = 0; j < EX_G; ++j) {
            if (j >= np) break;
            if (lane < EX_R) {
                float vv = 0.0f;
#pragma unroll
                for (int i = 0; i < EX_R; ++i)
                    if (i == lane) vv = v[j][i];
                y[(size_t)pr[j] * D + n0 + lane] = vv * s2;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// The LM head (FP8 E4M3 weights with an FP32 scale per 128 x 128 block, K <= 2560) for many rows at once:
// Y[m, n] = X[m] . W[n], bitwise the shared GEMV's (gemv.cu, gemv_kernel<FP8B>) result for every row
// whatever the rows' count: lane l sums the 16-weight chunks at columns 16 l + 512 c in c order, each as
// 16 FMAs of (fp8 value * block scale) and the BF16 input in column order, then warp_sum. The GEMV takes
// at most 16 rows a launch and reads the weights again per launch; here a warp keeps R weight rows and
// walks the inputs in tiles of MT, decoding 4 weights of each row at a time (every input value read once
// per R rows). `blk` > 0: logical row m is row (m / per) blk + 1 + m % per of X and Y (the drafter's blocks
// without their first rows, `per` <= blk - 1 rows of each).
constexpr int LM_CMAX = 5;

SQ_DEVICE int lm_row(int m, int blk, int per) { return blk > 0 ? m / per * blk + 1 + m % per : m; }

// A lane's chunks of its R rows load before the PDL wait.
template <int R, int MT>
__global__ void __launch_bounds__(256) lm_rows_kernel(const bf16* __restrict__ X, int ldx, int M, int blk, int per, const uint8_t* __restrict__ W,
                                                      const float* __restrict__ scale, float* Y, int ldy, int N, int K) {
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 8 + warp) * R;
    uint4 raw[R][LM_CMAX];
    float gs[R][LM_CMAX];
#pragma unroll
    for (int c = 0; c < LM_CMAX; ++c) {
        const int k = lane * 16 + c * 512;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(n0 + r, N - 1);
            raw[r][c] = k < K ? ld_stream(W + (size_t)row * K + k) : make_uint4(0, 0, 0, 0);
            gs[r][c] = k < K ? ld_stream_f32(scale + (size_t)(row >> 7) * (K >> 7) + (k >> 7)) : 0.0f;
        }
    }
    pdl_wait();
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[R][MT];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < MT; ++q) acc[r][q] = 0.0f;
#pragma unroll
        for (int c = 0; c < LM_CMAX; ++c) {
            const int k = lane * 16 + c * 512;
            if (k >= K) break;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float w[R][4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw[r][c]) + 2 * h;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const __half2_raw hh = __nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3);
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hh));
                        w[r][2 * i] = f.x * gs[r][c];
                        w[r][2 * i + 1] = f.y * gs[r][c];
                    }
                }
#pragma unroll
                for (int q = 0; q < MT; ++q) {
                    const int m = lm_row(min(m0 + q, M - 1), blk, per);
                    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k + 4 * h));
                    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 xa = __bfloat1622float2(px[0]), xb = __bfloat1622float2(px[1]);
                    const float xf[4] = {xa.x, xa.y, xb.x, xb.y};
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int i = 0; i < 4; ++i) acc[r][q] = fmaf(w[r][i], xf[i], acc[r][q]);
                }
            }
        }
        constexpr int NS = R * MT;
        if constexpr ((NS & (NS - 1)) == 0 && NS <= 32) {
            float v[NS];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int q = 0; q < MT; ++q) v[r * MT + q] = acc[r][q];
            const float sum = warp_sum_slots(v);
            const int slot = lane / (32 / NS), r = slot / MT, q = slot % MT;
            if (lane % (32 / NS) == 0 && n0 + r < N && m0 + q < M) Y[(size_t)lm_row(m0 + q, blk, per) * ldy + n0 + r] = sum;
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int q = 0; q < MT; ++q) {
                    const float v = warp_sum(acc[r][q]);
                    if (lane == 0 && n0 + r < N && m0 + q < M) Y[(size_t)lm_row(m0 + q, blk, per) * ldy + n0 + r] = v;
                }
        }
    }
}

// lm_rows_kernel with each chunk's weights loaded while the one before computes (two chunks in registers
// instead of all of a lane's; faster for one tile of inputs).
template <int R, int MT>
__global__ void __launch_bounds__(256) lm_rows_stream_kernel(const bf16* __restrict__ X, int ldx, int M, int blk, int per, const uint8_t* __restrict__ W,
                                                             const float* __restrict__ scale, float* Y, int ldy, int N, int K) {
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 8 + warp) * R;
    const int nc = (K - lane * 16 + 511) / 512;  // this lane's chunks
    auto load = [&](int c, uint4 (&raw)[R], float (&gs)[R]) {
        const int k = lane * 16 + c * 512;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(n0 + r, N - 1);
            raw[r] = c < nc ? ld_stream(W + (size_t)row * K + k) : make_uint4(0, 0, 0, 0);
            gs[r] = c < nc ? ld_stream_f32(scale + (size_t)(row >> 7) * (K >> 7) + (k >> 7)) : 0.0f;
        }
    };
    uint4 raw0[R], raw1[R];
    float gs0[R], gs1[R];
    load(0, raw0, gs0);
    load(1, raw1, gs1);
    pdl_wait();
    for (int m0 = 0; m0 < M; m0 += MT) {
        if (m0 > 0) {
            load(0, raw0, gs0);
            load(1, raw1, gs1);
        }
        float acc[R][MT];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < MT; ++q) acc[r][q] = 0.0f;
        auto chunk = [&](int c, const uint4 (&raw)[R], const float (&gs)[R]) {
            const int k = lane * 16 + c * 512;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float w[R][4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw[r]) + 2 * h;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const __half2_raw hh = __nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3);
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hh));
                        w[r][2 * i] = f.x * gs[r];
                        w[r][2 * i + 1] = f.y * gs[r];
                    }
                }
#pragma unroll
                for (int q = 0; q < MT; ++q) {
                    const int m = lm_row(min(m0 + q, M - 1), blk, per);
                    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k + 4 * h));
                    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 xa = __bfloat1622float2(px[0]), xb = __bfloat1622float2(px[1]);
                    const float xf[4] = {xa.x, xa.y, xb.x, xb.y};
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int i = 0; i < 4; ++i) acc[r][q] = fmaf(w[r][i], xf[i], acc[r][q]);
                }
            }
        };
        // Chunks in order, the next one's weights loading meanwhile (two buffers alternate).
        for (int c = 0; c < nc; c += 2) {
            chunk(c, raw0, gs0);
            if (c + 2 < nc) load(c + 2, raw0, gs0);
            if (c + 1 < nc) {
                chunk(c + 1, raw1, gs1);
                if (c + 3 < nc) load(c + 3, raw1, gs1);
            }
        }
        constexpr int NS = R * MT;
        if constexpr ((NS & (NS - 1)) == 0 && NS <= 32) {
            float v[NS];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int q = 0; q < MT; ++q) v[r * MT + q] = acc[r][q];
            const float sum = warp_sum_slots(v);
            const int slot = lane / (32 / NS), r = slot / MT, q = slot % MT;
            if (lane % (32 / NS) == 0 && n0 + r < N && m0 + q < M) Y[(size_t)lm_row(m0 + q, blk, per) * ldy + n0 + r] = sum;
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int q = 0; q < MT; ++q) {
                    const float v = warp_sum(acc[r][q]);
                    if (lane == 0 && n0 + r < N && m0 + q < M) Y[(size_t)lm_row(m0 + q, blk, per) * ldy + n0 + r] = v;
                }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// W4A16 NVFP4 grouped GEMM for prefill (as moe.cu's, with tiles of BM_ rows): Y[row, N] = ws2[e] *
// Xs[row, K] . dequant(W_e)[N, K]^T. Warps 2 x 4, each (BM_ / 2) x 32 outputs.
constexpr int NV_BN = 128;

// ACT (gate/up, rows interleaved gate, up): the epilogue writes act BF16 [rows, N / 2] =
// softcap(g, gcap) sigmoid(g) softcap(u, ucap) (as moe_act_kernel) instead of Y.
template <int BM_, int NV_BK, bool ACT>
__global__ void __launch_bounds__(256) nv4_gemm_kernel(const bf16* __restrict__ X, const uint64_t* __restrict__ w_ptr, const uint64_t* __restrict__ s_ptr,
                                                       const float* __restrict__ ws2, const int* __restrict__ offsets, const int* __restrict__ tile_expert,
                                                       const int* __restrict__ tile_row, const int* __restrict__ num_tiles, float* Y, int N, int K, bf16* act,
                                                       float gcap, float ucap) {
    constexpr int MI = BM_ / 32, NV_LDS = NV_BK + 8, KC = NV_BK / 32;  // KC: 16-byte code chunks a B row
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ __align__(16) unsigned char nv_smem[];
    bf16 (*sA)[BM_ * NV_LDS] = reinterpret_cast<bf16 (*)[BM_ * NV_LDS]>(nv_smem);
    bf16 (*sB)[NV_BN * NV_LDS] = reinterpret_cast<bf16 (*)[NV_BN * NV_LDS]>(nv_smem + 2 * BM_ * NV_LDS * sizeof(bf16));
    if ((int)blockIdx.y >= *num_tiles) return;
    const int e = tile_expert[blockIdx.y], r0 = tile_row[blockIdx.y];
    const int r_end = min(r0 + BM_, offsets[e + 1]);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(w_ptr[e]);
    const uint8_t* Sc = reinterpret_cast<const uint8_t*>(s_ptr[e]);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int n0 = blockIdx.x * NV_BN;
    const int k_tiles = K / NV_BK;
    auto load_a = [&](int stage, int kt) {
#pragma unroll
        for (int u = 0; u < BM_ * (NV_BK / 8) / 256; ++u) {
            const int i = tid + u * 256, r = i / (NV_BK / 8), c = (i % (NV_BK / 8)) * 8;
            const bool ok = r0 + r < r_end;
            cp_async16(&sA[stage][r * NV_LDS + c], X + (size_t)(ok ? r0 + r : r0) * K + kt * NV_BK + c, ok);
        }
    };
    uint4 bcodes[KC];
    uint16_t bsc[KC];
    const bool b_row = tid < NV_BN && n0 + tid < N;
    auto fetch_b = [&](int kt) {
        if (b_row) {
            const int n = n0 + tid, k = kt * NV_BK;
#pragma unroll
            for (int q = 0; q < KC; ++q) {
                bcodes[q] = *reinterpret_cast<const uint4*>(W + (size_t)n * (K / 2) + k / 2 + 16 * q);
                bsc[q] = *reinterpret_cast<const uint16_t*>(Sc + (size_t)n * (K / 16) + k / 16 + 2 * q);
            }
        }
    };
    auto store_b = [&](int stage) {
        if (tid >= NV_BN) return;
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            bf16* dst = &sB[stage][tid * NV_LDS + 32 * q];
            uint32_t packed[16];
            if (b_row) {
                const __half h0 = __float2half(e4m3_value(bsc[q] & 0xff)), h1 = __float2half(e4m3_value(bsc[q] >> 8));
                const __half2 s0 = __halves2half2(h0, h0), s1 = __halves2half2(h1, h1);
                const uint8_t* bb = reinterpret_cast<const uint8_t*>(&bcodes[q]);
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
        }
    };
    float acc[MI][4][4] = {};
    load_a(0, 0);
    cp_async_commit();
    fetch_b(0);
    store_b(0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait<0>();
        __syncthreads();
        const bool more = kt + 1 < k_tiles;
        if (more) {
            load_a((kt + 1) & 1, kt + 1);
            fetch_b(kt + 1);
        }
        cp_async_commit();
        const bf16* a_tile = sA[kt & 1];
        const bf16* b_tile = sB[kt & 1];
#pragma unroll
        for (int kk = 0; kk < NV_BK; kk += 16) {
            uint32_t a[MI][4], b[2][4];
#pragma unroll
            for (int i = 0; i < MI; ++i)
                ldmatrix_x4(a[i], &a_tile[(warp_m * (BM_ / 2) + i * 16 + (lane & 15)) * NV_LDS + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldmatrix_x4(b[j], &b_tile[(warp_n * 32 + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * NV_LDS + kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], a[i], &b[j >> 1][(j & 1) * 2]);
        }
        if (more) store_b((kt + 1) & 1);
    }
    const float alpha = ws2[e];
    const int g8 = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + warp_m * (BM_ / 2) + i * 16 + g8 + h * 8;
                const int n = n0 + warp_n * 32 + j * 8 + t4 * 2;
                if (r >= r_end) continue;
                if constexpr (ACT) {
                    if (n + 1 < N) {
                        const float gv = alpha * acc[i][j][h * 2], uv = alpha * acc[i][j][h * 2 + 1];
                        act[(size_t)r * (N / 2) + n / 2] = f2bf(softcap(gv, gcap) * sigmoidf(gv) * softcap(uv, ucap));
                    }
                } else if (n + 1 < N) {
                    *reinterpret_cast<float2*>(Y + (size_t)r * N + n) = make_float2(alpha * acc[i][j][h * 2], alpha * acc[i][j][h * 2 + 1]);
                } else if (n < N) {
                    Y[(size_t)r * N + n] = alpha * acc[i][j][h * 2];
                }
            }
}

// ---------------------------------------------------------------------------------------------------------
// Skinny GEMM on the tensor cores for small steps (M <= 64 rows of activations): Y[m, n] = X[m] . W[n]
// with INT8 weights and an FP32 scale per 64 of a row (weights dequantized to BF16 in the fragments).
// A block takes 16 weight rows; its 4 warps split K (64-column chunks) and add through shared memory.
// Each lane reads 16 contiguous weights of its rows per chunk: the chunk's K order is permuted the same way
// for both operands (lane t4 of a k16 step s holds columns t4 * 16 + s * 4 .. + 3). Up to three row
// segments with their own inputs and outputs (boundaries multiples of 16).
struct SkinnyArgs {
    const int8_t* w;
    const float* scale;
    const bf16* x[3];
    float* y[3];
    int ldy[3];
    int end[2];
    int nseg, ldx, M, N, K;
};

SQ_DEVICE uint32_t pack_bf16(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

constexpr int SK_W = 4;  // warps a block (K split; 8 measured no faster)

template <int NT>
__global__ void __launch_bounds__(SK_W * 32) skinny_i8_kernel(SkinnyArgs a) {
    pdl_launch_dependents();
    __shared__ float red[SK_W][NT][32][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16;
    int sg = 0;
    if (a.nseg > 1) sg = row0 < a.end[0] ? 0 : (a.nseg > 2 && row0 >= a.end[1] ? 2 : 1);
    const int nb = sg ? a.end[sg - 1] : 0;
    const bf16* X = a.x[sg];
    const int chunks = a.K / 64, per = (chunks + SK_W - 1) / SK_W, c0 = warp * per, c1 = min(chunks, c0 + per);
    const int ra = min(row0 + gq, a.N - 1), rb_ = min(row0 + gq + 8, a.N - 1);
    const int8_t* wa = a.w + (size_t)ra * a.K + t4 * 16;
    const int8_t* wb = a.w + (size_t)rb_ * a.K + t4 * 16;
    const float* sa = a.scale + (size_t)ra * chunks;
    const float* sb = a.scale + (size_t)rb_ * chunks;
    // SK_D chunks' weights in flight per lane (constants: the first ones before the dependency wait).
    constexpr int SK_D = 4;
    uint4 pwa[SK_D], pwb[SK_D];
    float psa[SK_D], psb[SK_D];
#pragma unroll
    for (int d = 0; d < SK_D; ++d) {
        const int ch = c0 + d;
        if (ch < c1) {
            pwa[d] = ld_stream(reinterpret_cast<const uint4*>(wa + (size_t)ch * 64));
            pwb[d] = ld_stream(reinterpret_cast<const uint4*>(wb + (size_t)ch * 64));
            psa[d] = sa[ch];
            psb[d] = sb[ch];
        }
    }
    pdl_wait();
    float c[NT][4] = {};
    for (int ch0 = c0; ch0 < c1; ch0 += SK_D)
#pragma unroll
    for (int d = 0; d < SK_D; ++d) {
        const int ch = ch0 + d;
        if (ch >= c1) break;
        const uint4 qa = pwa[d], qb = pwb[d];
        const float fa = psa[d], fb = psb[d];
        if (ch + SK_D < c1) {
            pwa[d] = ld_stream(reinterpret_cast<const uint4*>(wa + (size_t)(ch + SK_D) * 64));
            pwb[d] = ld_stream(reinterpret_cast<const uint4*>(wb + (size_t)(ch + SK_D) * 64));
            psa[d] = sa[ch + SK_D];
            psb[d] = sb[ch + SK_D];
        }
        // Activations: token n = nt * 8 + gq, columns ch * 64 + t4 * 16 .. + 15 (zero past M).
        uint4 xv[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int n = nt * 8 + gq;
            if (n < a.M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)n * a.ldx + ch * 64 + t4 * 16);
                xv[nt][0] = xp[0];
                xv[nt][1] = xp[1];
            } else {
                xv[nt][0] = xv[nt][1] = make_uint4(0, 0, 0, 0);
            }
        }
        // The chunk is one scale group: the MMAs take the integer codes (exact in BF16) and the sums are
        // scaled per row afterwards (rows gq: c0, c1; gq + 8: c2, c3), so no weight is rounded.
        const int8_t* ba = reinterpret_cast<const int8_t*>(&qa);
        const int8_t* bb = reinterpret_cast<const int8_t*>(&qb);
        float tc[NT][4] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint32_t af[4];
            af[0] = pack_bf16((float)ba[st * 4], (float)ba[st * 4 + 1]);
            af[1] = pack_bf16((float)bb[st * 4], (float)bb[st * 4 + 1]);
            af[2] = pack_bf16((float)ba[st * 4 + 2], (float)ba[st * 4 + 3]);
            af[3] = pack_bf16((float)bb[st * 4 + 2], (float)bb[st * 4 + 3]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[nt][st >> 1]);
                const uint32_t bf[2] = {xw[(st & 1) * 2], xw[(st & 1) * 2 + 1]};
                mma_bf16(tc[nt], af, bf);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            c[nt][0] = fmaf(fa, tc[nt][0], c[nt][0]);
            c[nt][1] = fmaf(fa, tc[nt][1], c[nt][1]);
            c[nt][2] = fmaf(fb, tc[nt][2], c[nt][2]);
            c[nt][3] = fmaf(fb, tc[nt][3], c[nt][3]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][nt][lane][e] = c[nt][e];
    __syncthreads();
    if (warp != 0) return;
    float* Y = a.y[sg];
    const int ldy = a.ldy[sg];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < SK_W; ++w) v += red[w][nt][lane][e];
            const int row = row0 + gq + (e >> 1) * 8, n = nt * 8 + t4 * 2 + (e & 1);
            if (n < a.M && row < a.N) Y[(size_t)n * ldy + row - nb] = v;
        }
}

// out[t, n] = rb(sum_k w[t, k] * y[t * 8 + k, n]) (F32).
__global__ void moe_combine_kernel(const float* __restrict__ y, const float* __restrict__ sel_w, int T, float* out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D) return;
    const size_t t = i / D, n = i % D;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) acc += sel_w[t * TOPK + k] * y[(t * TOPK + k) * D + n];
    out[i] = acc;
}

// ---- Grouped expert GEMMs (prefill) ----------------------------------------------------------------
// Pairs grouped by expert into rows, tiles of `bm` rows per expert (moe.cu's NVFP4 GEMM layout):
// offsets [E + 1], tile_expert / tile_row per tile, num_tiles, pair_row[pair] = the pair's row. One block.
__global__ void __launch_bounds__(1024) moe_plan_kernel(const int* __restrict__ sel_e, int pairs, int bm, int* offsets, int* tile_expert,
                                                        int* tile_row, int* num_tiles, int* pair_row) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ int count[E], cursor[E], tiles[E + 1], rows[E + 1];
    for (int i = threadIdx.x; i < E; i += blockDim.x) count[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&count[sel_e[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int r = 0, tl = 0;
        for (int e = 0; e < E; ++e) {
            rows[e] = r;
            tiles[e] = tl;
            r += count[e];
            tl += (count[e] + bm - 1) / bm;
        }
        rows[E] = r;
        tiles[E] = tl;
        *num_tiles = tl;
    }
    __syncthreads();
    for (int e = threadIdx.x; e <= E; e += blockDim.x) offsets[e] = rows[e];
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        cursor[e] = rows[e];
        for (int i = 0; i * bm < count[e]; ++i) {
            tile_expert[tiles[e] + i] = e;
            tile_row[tiles[e] + i] = rows[e] + i * bm;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) pair_row[i] = atomicAdd(&cursor[sel_e[i]], 1);
}

// xs[pair_row[pair]] = x[pair / 8] (BF16 rows of D).
__global__ void moe_gather_kernel(const bf16* __restrict__ x, const int* __restrict__ pair_row, bf16* xs) {
    pdl_launch_dependents();
    pdl_wait();
    const int pair = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(pair / TOPK) * D);
    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)pair_row[pair] * D);
    for (int i = threadIdx.x; i < D / 8; i += blockDim.x) dst[i] = src[i];
}

// act[row, i] = softcap(g, gcap) * sigmoid(g) * softcap(u, ucap), g = y[row, 2i], u = y[row, 2i + 1].
__global__ void moe_act_kernel(const float* __restrict__ y, int rows, float gcap, float ucap, bf16* act) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * FF) return;
    const float2 gu = reinterpret_cast<const float2*>(y)[i];
    act[i] = f2bf(softcap(gu.x, gcap) * sigmoidf(gu.x) * softcap(gu.y, ucap));
}

// out[t, n] = sum_k w[t, k] * y[pair_row[t * 8 + k], n].
__global__ void moe_combine_rows_kernel(const float* __restrict__ y, const int* __restrict__ pair_row, const float* __restrict__ sel_w, int T,
                                        float* out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D) return;
    const size_t t = i / D, n = i % D;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) acc += sel_w[t * TOPK + k] * y[(size_t)pair_row[t * TOPK + k] * D + n];
    out[i] = acc;
}

// Grouped MXFP8 GEMM (prefill experts of the MXFP8 layers), the layout of moe.cu's NVFP4 GEMM: Y[row, N] =
// Xs[row, K] . W_e[N, K]^T for the rows of expert e's tiles; W_e E4M3 [N, K] at w + e N K, UE8M0 scales
// [N, K / 32] at sc + e N K / 32. E4M3 times a power of two is exact in BF16, so the B tiles are exact.
constexpr int MXG_BM = 64, MXG_BN = 128, MXG_BK = 32, MXG_LDS = MXG_BK + 8;

__global__ void __launch_bounds__(256) mx8_grouped_gemm_kernel(const bf16* __restrict__ X, const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                               const int* __restrict__ offsets, const int* __restrict__ tile_expert,
                                                               const int* __restrict__ tile_row, const int* __restrict__ num_tiles, float* Y, int N,
                                                               int K) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ __align__(16) bf16 sA[2][MXG_BM * MXG_LDS];
    __shared__ __align__(16) bf16 sB[2][MXG_BN * MXG_LDS];
    if ((int)blockIdx.y >= *num_tiles) return;
    const int e = tile_expert[blockIdx.y], r0 = tile_row[blockIdx.y];
    const int r_end = min(r0 + MXG_BM, offsets[e + 1]);
    const uint8_t* W = w + (size_t)e * N * K;
    const uint8_t* Sc = sc + (size_t)e * N * (K / 32);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int n0 = blockIdx.x * MXG_BN;
    const int k_tiles = K / MXG_BK;
    auto load_a = [&](int stage, int kt) {
        const int r = tid >> 2, c = (tid & 3) * 8;
        const bool ok = r0 + r < r_end;
        cp_async16(&sA[stage][r * MXG_LDS + c], X + (size_t)(ok ? r0 + r : r0) * K + kt * MXG_BK + c, ok);
    };
    uint4 b0 = make_uint4(0, 0, 0, 0), b1 = b0;
    uint8_t bsc = 0;
    const bool b_row = tid < MXG_BN && n0 + tid < N;
    auto fetch_b = [&](int kt) {
        if (b_row) {
            const uint4* src = reinterpret_cast<const uint4*>(W + (size_t)(n0 + tid) * K + kt * MXG_BK);
            b0 = src[0];
            b1 = src[1];
            bsc = Sc[(size_t)(n0 + tid) * (K / 32) + kt];
        }
    };
    auto store_b = [&](int stage) {
        if (tid >= MXG_BN) return;
        bf16* dst = &sB[stage][tid * MXG_LDS];
        uint32_t packed[16];
        const float scale = ue8m0(bsc);
        const uint8_t* bb[2] = {reinterpret_cast<const uint8_t*>(&b0), reinterpret_cast<const uint8_t*>(&b1)};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (b_row) {
                const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(bb[i / 8] + 2 * (i % 8)), __NV_E4M3);
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * scale, f.y * scale);
                packed[i] = *reinterpret_cast<const uint32_t*>(&v);
            } else {
                packed[i] = 0;
            }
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
            load_a((kt + 1) % 2, kt + 1);
            fetch_b(kt + 1);
        }
        cp_async_commit();
        const bf16* a_tile = sA[kt % 2];
        const bf16* b_tile = sB[kt % 2];
#pragma unroll
        for (int kk = 0; kk < MXG_BK; kk += 16) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) ldmatrix_x4(a[i], &a_tile[(warp_m * 32 + i * 16 + (lane & 15)) * MXG_LDS + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldmatrix_x4(b[j], &b_tile[(warp_n * 32 + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * MXG_LDS + kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], a[i], &b[j >> 1][(j & 1) * 2]);
        }
        if (more) store_b((kt + 1) % 2);
    }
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
                if (n < N) Y[(size_t)r * N + n] = acc[i][j][h * 2];
                if (n + 1 < N) Y[(size_t)r * N + n + 1] = acc[i][j][h * 2 + 1];
            }
}

// x = cap * tanh(x / cap) over rows of n values (row stride ld).
__global__ void softcap_kernel(float* x, int rows, int n, int ld, float cap) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n) return;
    float* p = x + (i / n) * ld + i % n;
    *p = softcap(*p, cap);
}

// ---------------------------------------------------------------------------------------------------------
// DSpark drafter.

// F32 rows [T, D] to BF16 rows at stride ldd.
__global__ void to_bf16_rows_kernel(const float* __restrict__ src, int T, bf16* dst, int ldd) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D) return;
    dst[(i / D) * ldd + i % D] = f2bf(src[i]);
}

// out row r = bf16(w * rmsnorm(sum_k alpha[k] * f[k])): f = feats row r (BF16 [*, 4, D]), or with rows_from,
// row rows_from[s] % FEAT_ROWS of the features kept by sequence s of row r in sq (T_FEAT).
constexpr int TAPS = 4;
__global__ void __launch_bounds__(RT) mix_kernel(const bf16* __restrict__ feats, const int* __restrict__ rows_from, const Seqs* __restrict__ sq,
                                                 const float* __restrict__ alpha, const bf16* __restrict__ w, bf16* out, int ldo) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[32];
    const int r = blockIdx.x;
    const bf16* f;
    if (rows_from) {
        const SeqRow sr = seq_row(sq, r);
        f = tab_ptr<const bf16>(sr, 0, T_FEAT) + (size_t)(rows_from[sr.s] % FEAT_ROWS) * TAPS * D;
    } else {
        f = feats + (size_t)r * TAPS * D;
    }
    float v[RPT], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int c = threadIdx.x + RT * i;
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < TAPS; ++k) m += alpha[k] * bf2f(f[k * D + c]);
        v[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(block_sum(ss, red) / D + EPS);
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int c = threadIdx.x + RT * i;
        out[(size_t)r * ldo + c] = f2bf(v[i] * inv * bf2f(w[c]));
    }
}

// Each sequence's last FEAT_ROWS rows of the step's features (feats BF16 [T, 4, D]) into its own buffer
// (T_FEAT), so that its drafts do not depend on later steps of other sequences. Block: a row.
__global__ void __launch_bounds__(256) keep_feats_kernel(const bf16* __restrict__ feats, const Seqs* __restrict__ sq) {
    pdl_launch_dependents();
    pdl_wait();
    const int g = blockIdx.x;
    const SeqRow sr = seq_row(sq, g);
    const int n = sq->row0[sr.s + 1] - sq->row0[sr.s];
    if (sr.t < n - FEAT_ROWS) return;
    const uint4* src = reinterpret_cast<const uint4*>(feats + (size_t)g * TAPS * D);
    uint4* dst = reinterpret_cast<uint4*>(tab_ptr<bf16>(sr, 0, T_FEAT) + (size_t)(sr.t % FEAT_ROWS) * TAPS * D);
    for (int i = threadIdx.x; i < TAPS * D / 8; i += blockDim.x) dst[i] = src[i];
}

// Neox RoPE of one 128-wide head held as 4 values per lane (dims 4 lane .. 4 lane + 3): dims d < 64 pair
// with d + 64 (lane + 16).
SQ_DEVICE void rope_head(float (&v)[4], int pos, float theta) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i, j = d & 63;
        const float inv_freq = 1.0f / powf(theta, (float)(2 * j) / HD);
        float sn, cs;
        sincosf((float)pos * inv_freq, &sn, &cs);
        const float other = __shfl_xor_sync(0xffffffff, v[i], 16);
        v[i] = d < 64 ? v[i] * cs - other * sn : v[i] * cs + other * sn;
    }
}

// Per-head RMSNorm (weight w, rounded to BF16) of 4 values per lane.
SQ_DEVICE void head_norm(float (&v)[4], const bf16* w) {
    const int lane = threadIdx.x & 31;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += v[i] * v[i];
    const float inv = rsqrtf(warp_sum(ss) / HD + EPS);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = rb(v[i] * inv * bf2f(w[lane * 4 + i]));
}

// Context keys and values of a drafter layer from kv F32 [T, 2048] (keys | values): keys normalized per head
// (knorm) and rotated by the row's position; both stored to the caches (table visit `visit` of the row's
// sequence, row pos % its rows). Block t, 8 warps (heads).
__global__ void __launch_bounds__(256) ctx_kv_kernel(const float* __restrict__ kv, const bf16* __restrict__ knorm, float theta,
                                                     const Seqs* __restrict__ sq, int visit) {
    pdl_launch_dependents();
    pdl_wait();
    const int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const SeqRow sr = seq_row(sq, t);
    const int pos = sr.pos;
    const size_t at = (size_t)(pos % tab_rows(sr, visit)) * KVD;
    bf16* kcache = tab_ptr<bf16>(sr, visit, T_K);
    bf16* vcache = tab_ptr<bf16>(sr, visit, T_V);
    const float* row = kv + (size_t)t * 2 * KVD + h * HD + lane * 4;
    float k[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) k[i] = row[i];
    head_norm(k, knorm);
    rope_head(k, pos, theta);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kcache[at + h * HD + lane * 4 + i] = f2bf(k[i]);
        vcache[at + h * HD + lane * 4 + i] = f2bf(row[KVD + i]);
    }
}

// The drafter blocks' queries, keys and values from qkv F32 [T, 5120]: q and k normalized per head and
// rotated (the row's position); q to BF16 [T, 3072], k and v to the caches (as ctx_kv_kernel). Block (t,
// head of 40), 1 warp.
__global__ void __launch_bounds__(32) draft_qkv_kernel(const float* __restrict__ qkv, const bf16* __restrict__ qnorm, const bf16* __restrict__ knorm,
                                                       float theta, const Seqs* __restrict__ sq, int visit, bf16* q) {
    pdl_launch_dependents();
    pdl_wait();
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const SeqRow sr = seq_row(sq, t);
    const int pos = sr.pos;
    const size_t at = (size_t)(pos % tab_rows(sr, visit)) * KVD;
    const float* row = qkv + (size_t)t * (QD + 2 * KVD) + h * HD + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = row[i];
    bf16* dst;
    if (h < H) {
        head_norm(v, qnorm);
        rope_head(v, pos, theta);
        dst = q + (size_t)t * QD + h * HD;
    } else if (h < H + KVH) {
        head_norm(v, knorm);
        rope_head(v, pos, theta);
        dst = tab_ptr<bf16>(sr, visit, T_K) + at + (h - H) * HD;
    } else {
        dst = tab_ptr<bf16>(sr, visit, T_V) + at + (h - H - KVH) * HD;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = f2bf(v[i]);
}

// out BF16 [T, n] = silu(gu[:, :n]) * gu[:, n:] (gu F32 [T, 2n]).
__global__ void silu_mul_kernel(const float* __restrict__ gu, int n, int T, bf16* out) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * n) return;
    const size_t t = i / n, c = i % n;
    const float g = gu[t * 2 * n + c];
    out[i] = f2bf(g / (1.0f + expf(-g)) * gu[t * 2 * n + n + c]);
}

// The drafter's blocks (one per sequence of sq): a sequence's row 0 = w * rmsnorm(table[anchor[s]]), its
// other rows = mask (F32 [rows, D]).
__global__ void __launch_bounds__(RT) block_embed_kernel(const int* __restrict__ anchor, const Seqs* __restrict__ sq, const bf16* __restrict__ table,
                                                         const bf16* __restrict__ w, const bf16* __restrict__ mask, float* x) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[32];
    const int r = blockIdx.x;
    const SeqRow sr = seq_row(sq, r);
    if (sr.t > 0) {
#pragma unroll
        for (int i = 0; i < RPT; ++i) x[(size_t)r * D + threadIdx.x + RT * i] = bf2f(mask[threadIdx.x + RT * i]);
        return;
    }
    const bf16* row = table + (size_t)anchor[sr.s] * D;
    float v[RPT], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        v[i] = bf2f(row[threadIdx.x + RT * i]);
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(block_sum(ss, red) / D + EPS);
#pragma unroll
    for (int i = 0; i < RPT; ++i) x[(size_t)r * D + threadIdx.x + RT * i] = rb(bf2f(w[threadIdx.x + RT * i]) * (v[i] * inv));
}

// One Markov step: raw = ctx + bias + W [state, w1[prev]] (W [768, 512]); state' = gate * state + (1 -
// gate) * tanh(cand), latent = tanh(out), each op rounded to BF16 as the reference. Block b, warp w: channel
// c = 8 b + w (rows c, 256 + c, 512 + c). blockIdx.y: the sequence (ctx at a stride of ctx_ss floats; its
// state, prev and latent at strides of 2 * MR, 1 and MR).
constexpr int MR = 256;
__global__ void __launch_bounds__(256) markov_step_kernel(const bf16* __restrict__ w, const float* __restrict__ ctx, int ctx_ss, const bf16* __restrict__ bias,
                                                          const bf16* state_in, const bf16* __restrict__ w1, const int* prev, bf16* state_out,
                                                          bf16* latent) {
    pdl_launch_dependents();
    pdl_wait();
    const int lane = threadIdx.x & 31, c = blockIdx.x * 8 + (threadIdx.x >> 5), sq = blockIdx.y;
    ctx += (size_t)sq * ctx_ss;
    state_in += sq * 2 * MR;
    state_out += sq * 2 * MR;
    prev += sq;
    latent += sq * MR;
    // prev and the state are rewritten at the same addresses between steps: read once per block from L2
    // (an SM's non-coherent L1 may still hold an earlier step's line).
    __shared__ uint4 st_s[MR / 8];
    __shared__ int prev_s;
    if (threadIdx.x < MR / 8) st_s[threadIdx.x] = __ldcg(reinterpret_cast<const uint4*>(state_in) + threadIdx.x);
    if (threadIdx.x == 0) prev_s = __ldcg(prev);
    __syncthreads();
    const bf16* emb = w1 + (size_t)prev_s * MR;
    const bf16* st = reinterpret_cast<const bf16*>(st_s);
    float in[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        in[i] = bf2f(st[lane * 8 + i]);
        in[8 + i] = bf2f(emb[lane * 8 + i]);
    }
    float raw[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const bf16* row = w + (size_t)(g * MR + c) * 2 * MR;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += bf2f(row[lane * 8 + i]) * in[i] + bf2f(row[MR + lane * 8 + i]) * in[8 + i];
        raw[g] = rb(warp_sum(acc) + ctx[g * MR + c] + bf2f(bias[g * MR + c]));
    }
    if (lane == 0) {
        const float gate = rb(1.0f / (1.0f + expf(-raw[0])));
        const float cand = rb(tanhf(raw[1]));
        const float keep = rb(gate * bf2f(st[c]));
        const float update = rb(rb(1.0f - gate) * cand);
        state_out[c] = f2bf(keep + update);
        latent[c] = f2bf(tanhf(raw[2]));
    }
}

// Logits of a Markov step: cap * tanh(bf16(base + fold_b + fold_w . latent) / cap) over V rows, reduced to
// one (max, index) per block (block 256 threads, warp per row, 64 rows per block).
constexpr int MV_ROWS = 64;
// blockIdx.y: the sequence (base at a stride of base_ss; latent MR, best_v 2 * zoff, best_i zoff).
__global__ void __launch_bounds__(256) markov_vocab_kernel(const bf16* __restrict__ fold_w, const float* __restrict__ fold_b, const float* __restrict__ base,
                                                           int base_ss, const bf16* latent, int V, float cap, float* best_v, int* best_i, int zoff) {
    pdl_launch_dependents();
    pdl_wait();
    base += (size_t)blockIdx.y * base_ss;
    latent += blockIdx.y * MR;
    best_v += (size_t)blockIdx.y * 2 * zoff;
    best_i += (size_t)blockIdx.y * zoff;
    __shared__ float bv[8], bz[8];
    __shared__ int bi[8];
    __shared__ uint4 lat_s[MR / 8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // The latent is rewritten at the same address every step: one L2 read per block (not per thread,
    // which would serialize on its few L2 lines), past the possibly stale L1.
    if (threadIdx.x < MR / 8) lat_s[threadIdx.x] = __ldcg(reinterpret_cast<const uint4*>(latent) + threadIdx.x);
    __syncthreads();
    float lat[8];
    {
        const uint4 lv = lat_s[lane];
        const bf16* lp = reinterpret_cast<const bf16*>(&lv);
#pragma unroll
        for (int i = 0; i < 8; ++i) lat[i] = bf2f(lp[i]);
    }
    float mv = -INFINITY, z = 0.0f;
    int mi = 0;
    // Each warp takes 8 consecutive rows at once (8 loads in flight per lane).
    const int r0 = blockIdx.x * MV_ROWS + warp * 8;
    uint4 wv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) wv[j] = r0 + j < V ? __ldg(reinterpret_cast<const uint4*>(fold_w + (size_t)(r0 + j) * MR + lane * 8)) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const bf16* wp = reinterpret_cast<const bf16*>(&wv[j]);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += bf2f(wp[i]) * lat[i];
        acc = warp_sum(acc);
        const int r = r0 + j;
        if (r < V) {
            const float x = softcap(rb(base[r] + fold_b[r] + acc), cap);
            z += __expf(x - cap);
            if (x > mv) {
                mv = x;
                mi = r;
            }
        }
    }
    if (lane == 0) {
        bv[warp] = mv;
        bi[warp] = mi;
        bz[warp] = z;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = bv[0], zz = bz[0];
        int idx = bi[0];
        for (int w = 1; w < 8; ++w) {
            zz += bz[w];
            if (bv[w] > v || (bv[w] == v && bi[w] < idx)) {
                v = bv[w];
                idx = bi[w];
            }
        }
        best_v[blockIdx.x] = v;
        best_i[blockIdx.x] = idx;
        // Sum of exp(logit - cap) next to the values (best_v holds markov_blocks(V) of each).
        best_v[zoff + blockIdx.x] = zz;
    }
}

// The step's pick: the best (max, lowest index) of the blocks' candidates into *out and *prev.
// Candidates of the Markov head's picks: per 256-row block of the vocabulary and per row of `base`
// ([n, V] F32), the C best rows by base + fold_b (rank order; -1 past V). The head's pick is then taken
// over these only (a proposal: verification keeps the output exact).
constexpr int MC_ROWS = 256, MC_MAX = 8;
__global__ void __launch_bounds__(MC_ROWS) markov_cand_kernel(const float* base, const float* __restrict__ fold_b, int V, int C, int* cand) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float sv[MC_ROWS];
    __shared__ int si[MC_ROWS];
    const int r = blockIdx.x * MC_ROWS + threadIdx.x, row = blockIdx.y;
    float mine = r < V ? __ldcg(base + (size_t)row * V + r) + fold_b[r] : -INFINITY;
    int* out = cand + ((size_t)row * gridDim.x + blockIdx.x) * C;
    for (int c = 0; c < C; ++c) {
        sv[threadIdx.x] = mine;
        si[threadIdx.x] = r < V ? r : 0x7fffffff;
        __syncthreads();
        for (int k = MC_ROWS / 2; k > 0; k >>= 1) {
            if (threadIdx.x < k) {
                const float ov = sv[threadIdx.x + k];
                const int oi = si[threadIdx.x + k];
                if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                    sv[threadIdx.x] = ov;
                    si[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        const int win = si[0];
        const bool ok = sv[0] > -INFINITY;
        __syncthreads();
        if (threadIdx.x == 0) out[c] = ok ? win : -1;
        if (r == win) mine = -INFINITY;
    }
}

// markov_vocab_kernel over a candidate list (-1 entries skipped).
__global__ void __launch_bounds__(256) markov_vocab_cand_kernel(const bf16* __restrict__ fold_w, const float* __restrict__ fold_b, const float* base,
                                                                int base_ss, const bf16* latent, const int* cand, int cand_ss, int ncand, float cap,
                                                                float* best_v, int* best_i, int zoff) {
    pdl_launch_dependents();
    pdl_wait();
    base += (size_t)blockIdx.y * base_ss;
    latent += blockIdx.y * MR;
    cand += (size_t)blockIdx.y * cand_ss;
    best_v += (size_t)blockIdx.y * 2 * zoff;
    best_i += (size_t)blockIdx.y * zoff;
    __shared__ float bv[8], bz[8];
    __shared__ int bi[8];
    __shared__ uint4 lat_s[MR / 8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < MR / 8) lat_s[threadIdx.x] = __ldcg(reinterpret_cast<const uint4*>(latent) + threadIdx.x);
    __syncthreads();
    float lat[8];
    {
        const uint4 lv = lat_s[lane];
        const bf16* lp = reinterpret_cast<const bf16*>(&lv);
#pragma unroll
        for (int i = 0; i < 8; ++i) lat[i] = bf2f(lp[i]);
    }
    float mv = -INFINITY, z = 0.0f;
    int mi = 0x7fffffff;
    const int k0 = blockIdx.x * MV_ROWS + warp * 8;
    int rows[8];
    uint4 wv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        rows[j] = k0 + j < ncand ? __ldcg(cand + k0 + j) : -1;
        wv[j] = rows[j] >= 0 ? __ldg(reinterpret_cast<const uint4*>(fold_w + (size_t)rows[j] * MR + lane * 8)) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const bf16* wp = reinterpret_cast<const bf16*>(&wv[j]);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += bf2f(wp[i]) * lat[i];
        acc = warp_sum(acc);
        const int r = rows[j];
        if (r >= 0) {
            const float x = softcap(rb(__ldcg(base + r) + fold_b[r] + acc), cap);
            z += __expf(x - cap);
            if (x > mv || (x == mv && r < mi)) {
                mv = x;
                mi = r;
            }
        }
    }
    if (lane == 0) {
        bv[warp] = mv;
        bi[warp] = mi;
        bz[warp] = z;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = bv[0], zz = bz[0];
        int idx = bi[0];
        for (int w = 1; w < 8; ++w) {
            zz += bz[w];
            if (bv[w] > v || (bv[w] == v && bi[w] < idx)) {
                v = bv[w];
                idx = bi[w];
            }
        }
        best_v[blockIdx.x] = v;
        best_i[blockIdx.x] = idx;
        // Sum of exp(logit - cap) next to the values (best_v holds markov_blocks(V) of each).
        best_v[zoff + blockIdx.x] = zz;
    }
}

// conf: the pick's probability under the head's softmax (over the scored rows).
// Block s: sequence s (best_v / best_i as markov_vocab_kernel; out and conf at a stride of out_ss, prev 1).
__global__ void __launch_bounds__(256) markov_pick_kernel(const float* best_v, const int* best_i, int n, int* out, int* prev, int zoff, float cap,
                                                          float* conf, int out_ss) {
    pdl_launch_dependents();
    pdl_wait();
    best_v += (size_t)blockIdx.x * 2 * zoff;
    best_i += (size_t)blockIdx.x * zoff;
    out += (size_t)blockIdx.x * out_ss;
    conf += (size_t)blockIdx.x * out_ss;
    prev += blockIdx.x;
    __shared__ float sv[256], sz[256];
    __shared__ int si[256];
    float v = -INFINITY, z = 0.0f;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float bv = __ldcg(best_v + i);
        const int bi = __ldcg(best_i + i);
        z += __ldcg(best_v + zoff + i);
        if (bv > v || (bv == v && bi < idx)) {
            v = bv;
            idx = bi;
        }
    }
    sv[threadIdx.x] = v;
    si[threadIdx.x] = idx;
    sz[threadIdx.x] = z;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sz[threadIdx.x] += sz[threadIdx.x + s];
            const float ov = sv[threadIdx.x + s];
            const int oi = si[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *out = si[0];
        *prev = si[0];
        *conf = __expf(sv[0] - cap) / sz[0];
    }
}

// L2 prefetch of up to 16 ranges (constants: the next visit's weights), in pieces of 64 KB.
struct Ranges {
    const char* p[16];
    unsigned bytes[16];
};

__global__ void prefetch_kernel(Ranges r, int n) {
    pdl_launch_dependents();
    for (int i = 0; i < n; ++i) {
        const unsigned pieces = (r.bytes[i] + 65535) / 65536;
        for (unsigned k = threadIdx.x + blockIdx.x * blockDim.x; k < pieces; k += blockDim.x * gridDim.x) {
            const unsigned off = k * 65536, len = min(65536u, r.bytes[i] - off) & ~15u;
            if (len) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(r.p[i] + off), "r"(len) : "memory");
        }
    }
    pdl_wait();
}

// L2 prefetch of the gate/up weights (codes and block scales, each expert's contiguous) of the k best
// experts of each of `rows` routing rows (sel [rows, 8], best first) of one layer, in pieces of 64 KB
// over the grid (the guessed experts of the next visit).
__global__ void prefetch_experts_kernel(const int* __restrict__ sel, int rows, int k, const char* w, size_t wbytes, const char* sc,
                                        size_t scbytes) {
    pdl_launch_dependents();
    pdl_wait();
    const unsigned wp = (unsigned)((wbytes + 65535) / 65536), per = wp + (unsigned)((scbytes + 65535) / 65536);
    for (unsigned i = threadIdx.x + blockIdx.x * blockDim.x; i < rows * k * per; i += blockDim.x * gridDim.x) {
        const unsigned x = i / per;
        const int e = sel[x / k * TOPK + x % k];
        const unsigned j = i % per;
        const bool codes = j < wp;
        const size_t bytes = codes ? wbytes : scbytes, off = (size_t)(codes ? j : j - wp) * 65536;
        const char* p = (codes ? w + (size_t)e * wbytes : sc + (size_t)e * scbytes) + off;
        const unsigned len = (unsigned)min((size_t)65536, bytes - off) & ~15u;
        if (len) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(len) : "memory");
    }
}

int sm_count() {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    return sms;
}

unsigned blocks_for(size_t n, int threads) { return (unsigned)((n + threads - 1) / threads); }

}  // namespace

extern "C" {

cudaError_t quench6k_ink_embed(const int* tokens, int T, const void* table, const void* w, float* out, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(embed_kernel, T, RT, 0, st, tokens, static_cast<const bf16*>(table), static_cast<const bf16*>(w), out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_rms(int sets, const float* const* x, const void* const* w, void* const* out, const int* ldo, int T, cudaStream_t st) {
    if (T == 0 || sets == 0) return cudaSuccess;
    if (sets > MAX_SETS) return cudaErrorInvalidValue;
    RmsSets r{};
    for (int i = 0; i < sets; ++i) {
        r.x[i] = x[i];
        r.w[i] = static_cast<const bf16*>(w[i]);
        r.out[i] = static_cast<bf16*>(out[i]);
        r.ldo[i] = ldo[i];
    }
    SQ_CHECK_LAUNCH(sq_launch(rms_kernel, dim3(T, sets), RT, 0, st, r));
    SQ_RETURN_LAUNCH();
}

// out (null: none) F32 [nq][T, D]; norm_o[q] (null: none) BF16 rows at stride ldo = norm_w[q] * rmsnorm(out q).
// cv_sq (null: no convolution): the convolution's ring is slot cv_slot of table visit cv_visit of each row's
// sequence. small_step: the cluster kernel (small steps; a token's sums do not depend on the step's rows).
cudaError_t quench6k_ink_attn_res(const float* const* src, int ns, const float* queries, int nq, int T, float* out, const void* const* norm_w,
                                  void* const* norm_o, int ldo, const float* cv_src, const float* cv_cy, const float* cv_cw, const void* cv_sq,
                                  int cv_visit, int cv_slot, int cv_ring_rows, const void* cv_conv, const float* cv_base, int small_step,
                                  cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (ns < 1 || ns > MAX_SRC || nq < 1 || nq > MAX_Q) return cudaErrorInvalidValue;
    Srcs s{};
    for (int i = 0; i < ns; ++i) s.p[i] = src[i];
    // With a convolution, the last source's address is where its output goes.
    const ConvSrc cv{cv_src, cv_cy, cv_cw, static_cast<const Seqs*>(cv_sq), cv_visit, cv_slot, cv_ring_rows, static_cast<const bf16*>(cv_conv),
                     cv_base, cv_sq ? const_cast<float*>(src[ns - 1]) : nullptr};
    ResNorms n{};
    n.ldo = ldo;
    for (int i = 0; i < nq && norm_o; ++i) {
        n.w[i] = static_cast<const bf16*>(norm_w[i]);
        n.o[i] = static_cast<bf16*>(norm_o[i]);
    }
    // One instance per (sources, queries) the model uses, so every loop has a compile-time count.
#define SQ_AR(S_, Q_)                                                                                          \
    if (ns == S_ && nq == Q_) {                                                                                \
        SQ_CHECK_LAUNCH(sq_launch(attn_res_kernel<S_, Q_>, T, ART, 0, st, s, queries, out, (size_t)T * D, n, cv)); \
        SQ_RETURN_LAUNCH();                                                                                    \
    }
    // Small steps: clusters of CL blocks a token (QUENCH6K_INK_CLUSTER=0: one block a token).
    static const bool cluster = []() {
        const char* v = getenv("QUENCH6K_INK_CLUSTER");
        return !(v && v[0] == '0');
    }();
#define SQ_ARC(S_, Q_)                                                                                               \
    if (ns == S_ && nq == Q_) {                                                                                      \
        SQ_CHECK_LAUNCH(sq_launch(attn_res_cl_kernel<S_, Q_>, T * CL, CL_T, 0, st, s, queries, out, (size_t)T * D, n, cv)); \
        SQ_RETURN_LAUNCH();                                                                                          \
    }
    if (cluster && small_step) {
        if (T > SMALL_ROWS) return cudaErrorInvalidValue;
        SQ_ARC(1, 1) SQ_ARC(2, 1) SQ_ARC(3, 1) SQ_ARC(4, 1) SQ_ARC(5, 1) SQ_ARC(6, 1)
        SQ_ARC(1, 3) SQ_ARC(2, 3) SQ_ARC(3, 3) SQ_ARC(4, 3) SQ_ARC(5, 3) SQ_ARC(6, 3)
        SQ_ARC(2, 4)
    }
#undef SQ_ARC
    SQ_AR(1, 1) SQ_AR(2, 1) SQ_AR(3, 1) SQ_AR(4, 1) SQ_AR(5, 1) SQ_AR(6, 1)
    SQ_AR(1, 3) SQ_AR(2, 3) SQ_AR(3, 3) SQ_AR(4, 3) SQ_AR(5, 3) SQ_AR(6, 3)
    SQ_AR(2, 4)
#undef SQ_AR
    return cudaErrorInvalidValue;
    SQ_RETURN_LAUNCH();
}

// Message gates of a group of `n` (hs, m, down, fg, out per gate); cat BF16 [n][T][2D], z BF16 [n][T][64].
cudaError_t quench6k_ink_msg_gates(int n, const float* const* hs, const float* const* m, const void* const* down, const void* const* fg,
                                   float* const* out, int T, void* cat, void* z, cudaStream_t st) {
    if (T == 0 || n == 0) return cudaSuccess;
    if (n > MAX_Q) return cudaErrorInvalidValue;
    MsgGates g{};
    RmsSets r{};
    for (int i = 0; i < n; ++i) {
        g.hs[i] = hs[i];
        g.m[i] = m[i];
        g.down[i] = static_cast<const bf16*>(down[i]);
        g.fg[i] = static_cast<const bf16*>(fg[i]);
        g.out[i] = out[i];
        bf16* c = static_cast<bf16*>(cat) + (size_t)i * T * 2 * D;
        r.x[2 * i] = hs[i];
        r.out[2 * i] = c;
        r.x[2 * i + 1] = m[i];
        r.out[2 * i + 1] = c + D;
        r.ldo[2 * i] = r.ldo[2 * i + 1] = 2 * D;
    }
    (void)r;
    (void)cat;
    SQ_CHECK_LAUNCH(sq_launch(msg_down_kernel, dim3(n, RANK / 8, T), 256, 0, st, g, T, static_cast<bf16*>(z)));
    SQ_CHECK_LAUNCH(sq_launch(msg_apply_kernel, dim3(n * T, (D + 255) / 256), 256, 0, st, g, static_cast<const bf16*>(z), T));
    SQ_RETURN_LAUNCH();
}

// The query side (lin_q [T, ldq]: q | gate | relative states | sinks) and the key and value convolutions
// (lin_k / lin_v [T, ldk]: projections, then the full layers' per-token taps): conv static taps [KVD, 4]
// (sliding layers) or null with static_w [4, KVD] (full layers).
// Rings and caches: table visit `visit` of each row's sequence (sq).
cudaError_t quench6k_ink_qkv_prep(const float* lin_q, int ldq, const void* qscale, const void* rscale, float qclip, float rclip, int full,
                                  void* q, float* rel, float* sink, const float* lin_k, const float* lin_v, int ldk, const void* kconv,
                                  const void* vconv, const void* kstatic, const void* vstatic, int ring_rows, const void* sq, int visit, int T,
                                  cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    const QPrep qp{lin_q, ldq, static_cast<const bf16*>(qscale), static_cast<const bf16*>(rscale), qclip, rclip, full, static_cast<bf16*>(q),
                   rel, sink};
    const bool dyn = kconv == nullptr;
    const KvConv k{lin_k, ldk, T_KRING, T_K, static_cast<const bf16*>(kconv), static_cast<const bf16*>(kstatic), dyn ? lin_k + KVD : nullptr};
    const KvConv v{lin_v, ldk, T_VRING, T_V, static_cast<const bf16*>(vconv), static_cast<const bf16*>(vstatic), dyn ? lin_v + KVD : nullptr};
    SQ_CHECK_LAUNCH(sq_launch(qkv_prep_kernel, dim3(T, 3), 256, 0, st, qp, k, v, ring_rows, qclip, static_cast<const Seqs*>(sq), visit));
    SQ_RETURN_LAUNCH();
}

// x from src F32 [T, D], or (cy non-null) the combine sum_k cw[t, k] cy[t * 8 + k]; see hidden_conv_kernel.
cudaError_t quench6k_ink_hidden_conv(const float* src, const float* cy, const float* cw, const void* sq, int visit, int slot, int ring_rows,
                                     const void* conv, const float* base, int T, float* out, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    const ConvSrc v{src, cy, cw, static_cast<const Seqs*>(sq), visit, slot, ring_rows, static_cast<const bf16*>(conv), base, out};
    SQ_CHECK_LAUNCH(sq_launch(hidden_conv_kernel, blocks_for((size_t)T * D, 256), 256, 0, st, v, T));
    SQ_RETURN_LAUNCH();
}

size_t quench6k_ink_attn_part_floats(int T, int splits) { return (size_t)T * H * splits * (2 + HD); }

// Caches: table visit `visit` of each row's sequence (sq). small_step: the split kernels (a token's result does
// not depend on the step's rows), else (prefill, one sequence) the tensor-core kernel where it applies.
cudaError_t quench6k_ink_attention(const void* q, const float* rel, const float* sink, const void* sq, int visit, const void* proj, int window,
                                   int block, int T, int splits, int min_keys, const float* lin, int ld, int gate_off, float* part, void* out,
                                   int small_step, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    const AttnArgs a{static_cast<const bf16*>(q), rel, static_cast<const Seqs*>(sq), visit, static_cast<const bf16*>(proj), window, block,
                     min_keys, part};
    if (rel && sink && lin && block == 0 && !small_step) {
        static bool configured = false;
        if (!configured) {
            const cudaError_t e = cudaFuncSetAttribute(attn_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM);
            if (e != cudaSuccess) return e;
            configured = true;
        }
        SQ_CHECK_LAUNCH(sq_launch(attn_tc_kernel, dim3((T + TC_Q - 1) / TC_Q, KVH), TC_W * 32, TC_SMEM, st, a, T, sink, lin, ld, gate_off,
                                  static_cast<bf16*>(out)));
        SQ_RETURN_LAUNCH();
    }
    // Small steps of several rows: the rows of a sequence share their key tiles (ink.attn_rows=0: per row).
    if (small_step && T > 1 && sq_variant("ink.attn_rows", 1)) {
        static bool configured = false;
        if (!configured) {
            const cudaError_t e = cudaFuncSetAttribute(attn_rows_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)AR_SMEM);
            if (e != cudaSuccess) return e;
            configured = true;
        }
        SQ_CHECK_LAUNCH(sq_launch(attn_rows_kernel, dim3(T, KVH, splits), AT_THREADS, AR_SMEM, st, a));
    } else {
        SQ_CHECK_LAUNCH(sq_launch(attn_kernel, dim3(T, KVH, splits), AT_THREADS, 0, st, a));
    }
    SQ_CHECK_LAUNCH(sq_launch(attn_merge_kernel, dim3(T, H), HD, 0, st, part, splits, sink, lin, ld, gate_off, static_cast<bf16*>(out)));
    SQ_RETURN_LAUNCH();
}

// order (non-null, T <= 16): also the pairs' order by expert, in the same launch.
// groups (with order): the ordered pairs' groups of the grouped expert kernels (1 + 2 T * 8 ints).
cudaError_t quench6k_ink_route(const float* logits, const float* bias, float scale, int T, int* sel_e, float* sel_w, int* order, int* groups,
                               cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (order) {
        if (T > SMALL_ROWS) return cudaErrorInvalidValue;
        SQ_CHECK_LAUNCH(sq_launch(route_order_kernel, 1, 1024, 0, st, logits, bias, scale, T, sel_e, sel_w, order, groups));
        SQ_RETURN_LAUNCH();
    }
    SQ_CHECK_LAUNCH(sq_launch(route_kernel, T, E, 0, st, logits, bias, scale, sel_e, sel_w));
    SQ_RETURN_LAUNCH();
}

// The routed experts of T tokens: order (pairs in expert order; computed here unless `ordered`), act BF16
// [T * 8, 1152], y F32 [T * 8, D], out F32 [T, D] (null: no combine). fp4: NVFP4 weights with s2, else MXFP8.
// groups (non-null, from route with `order`): the grouped kernels (the same bits, fewer weight reads when
// several pairs share an expert).
cudaError_t quench6k_ink_experts(const void* x, const int* sel_e, const float* sel_w, int fp4, const uint8_t* gu_w, const uint8_t* gu_sc,
                                 const float* gu_s2, const uint8_t* d_w, const uint8_t* d_sc, const float* d_s2, float gcap, float ucap,
                                 int T, int* order, int ordered, const int* groups, int staged, void* act, float* y, float* out,
                                 cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    const int pairs = T * TOPK;
    if (!ordered) SQ_CHECK_LAUNCH(sq_launch(moe_order_kernel, 1, 1024, 0, st, sel_e, pairs, order));
    const ExpertW gu{gu_w, gu_sc, gu_s2}, dn{d_w, d_sc, d_s2};
    const int sms = sm_count();
    if (staged && ordered && fp4 && !groups) {
        // Blocks: groups of 8 pairs times slices of their 288 row blocks, about 4 blocks per SM (8 for
        // steps of 24 rows or more: 32-row steps 3% faster, 8-row ones 2% slower; ink.ex_sbps).
        const int g = (pairs + 7) / 8;
        const int bps = sq_variant("ink.ex_sbps", T >= 24 ? 8 : 4);
        const int slices = std::max(1, std::min(2 * FF / EX_R, (sms * bps + g - 1) / g));
        const auto ab = static_cast<bf16*>(act);
        SQ_CHECK_LAUNCH(sq_launch(experts_gate_up_s_kernel, g * slices, 256, 0, st, static_cast<const bf16*>(x), sel_e, (const int*)order, gu, pairs,
                                  slices, gcap, ucap, ab));
        SQ_CHECK_LAUNCH(sq_launch(experts_down_s_kernel, g * slices, 256, 0, st, (const bf16*)ab, sel_e, (const int*)order, dn, pairs, slices, y));
        if (out) SQ_CHECK_LAUNCH(sq_launch(moe_combine_kernel, blocks_for((size_t)T * D, 256), 256, 0, st, (const float*)y, sel_w, T, out));
        SQ_RETURN_LAUNCH();
    }
    if (groups && ordered) {
        const auto xb = static_cast<const bf16*>(x);
        const auto ab = static_cast<bf16*>(act);
        const unsigned gb = (unsigned)std::min<size_t>((size_t)pairs * (2 * FF / EX_R) / 8 + 1, (size_t)sms * 8);
        const unsigned db = (unsigned)std::min<size_t>((size_t)pairs * (D / EX_R) / 8 + 1, (size_t)sms * 8);
        if (fp4) {
            SQ_CHECK_LAUNCH(sq_launch(experts_gate_up_g_kernel<true>, gb, 256, 0, st, xb, sel_e, (const int*)order, groups, gu, pairs, gcap, ucap, ab));
            SQ_CHECK_LAUNCH(sq_launch(experts_down_g_kernel<true>, db, 256, 0, st, (const bf16*)ab, sel_e, (const int*)order, groups, dn, pairs, y));
        } else {
            SQ_CHECK_LAUNCH(sq_launch(experts_gate_up_g_kernel<false>, gb, 256, 0, st, xb, sel_e, (const int*)order, groups, gu, pairs, gcap, ucap, ab));
            SQ_CHECK_LAUNCH(sq_launch(experts_down_g_kernel<false>, db, 256, 0, st, (const bf16*)ab, sel_e, (const int*)order, groups, dn, pairs, y));
        }
        if (out) SQ_CHECK_LAUNCH(sq_launch(moe_combine_kernel, blocks_for((size_t)T * D, 256), 256, 0, st, (const float*)y, sel_w, T, out));
        SQ_RETURN_LAUNCH();
    }
    const unsigned gb = (unsigned)std::min<size_t>((size_t)pairs * (2 * FF / EX_R) / 8 + 1, (size_t)sms * 8);
    const unsigned db = (unsigned)std::min<size_t>((size_t)pairs * (D / EX_R) / 8 + 1, (size_t)sms * 8);
    if (fp4) {
        SQ_CHECK_LAUNCH(sq_launch(experts_gate_up_kernel<true>, gb, 256, 0, st, static_cast<const bf16*>(x), sel_e, (const int*)order, gu, pairs,
                                  gcap, ucap, static_cast<bf16*>(act)));
        SQ_CHECK_LAUNCH(sq_launch(experts_down_kernel<true>, db, 256, 0, st, static_cast<const bf16*>(act), sel_e, (const int*)order, dn, pairs, y));
    } else {
        SQ_CHECK_LAUNCH(sq_launch(experts_gate_up_kernel<false>, gb, 256, 0, st, static_cast<const bf16*>(x), sel_e, (const int*)order, gu,
                                  pairs, gcap, ucap, static_cast<bf16*>(act)));
        SQ_CHECK_LAUNCH(sq_launch(experts_down_kernel<false>, db, 256, 0, st, static_cast<const bf16*>(act), sel_e, (const int*)order, dn, pairs, y));
    }
    if (out) SQ_CHECK_LAUNCH(sq_launch(moe_combine_kernel, blocks_for((size_t)T * D, 256), 256, 0, st, (const float*)y, sel_w, T, out));
    SQ_RETURN_LAUNCH();
}

// The LM head (FP8 block-128 weights [N, K], K <= 2560, a multiple of 128) for M rows: Y[m, n] = X[m] . W[n],
// each row bitwise the shared GEMV's result; `blk` and `per` as lm_rows_kernel's.
cudaError_t quench6k_ink_lm_rows(const void* x, int ldx, int M, int blk, int per, const uint8_t* w, const float* scale, float* y, int ldy,
                                 int N, int K, cudaStream_t st) {
    if (M == 0) return cudaSuccess;
    if (K > LM_CMAX * 512 || K % 128 != 0 || ldx % 4 != 0 || blk == 1 || (blk > 0 && (per < 1 || per > blk - 1))) return cudaErrorInvalidValue;
    const auto xb = static_cast<const bf16*>(x);
    const unsigned grid = (N + 31) / 32;
    // Micro bench (200058 x 2304, 600 W): 8 rows 299 us (GEMV 368), 16: 457 (546), 32: 788 (1087), 64: 1472 (2209).
    if (M <= 8)
        SQ_CHECK_LAUNCH(sq_launch(lm_rows_stream_kernel<4, 8>, grid, 256, 0, st, xb, ldx, M, blk, per, w, scale, y, ldy, N, K));
    else
        SQ_CHECK_LAUNCH(sq_launch(lm_rows_kernel<4, 8>, grid, 256, 0, st, xb, ldx, M, blk, per, w, scale, y, ldy, N, K));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_softcap(float* x, int rows, int n, int ld, float cap, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(softcap_kernel, blocks_for((size_t)rows * n, 256), 256, 0, st, x, rows, n, ld, cap));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_to_bf16_rows(const float* src, int T, void* dst, int ldd, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(to_bf16_rows_kernel, blocks_for((size_t)T * D, 256), 256, 0, st, src, T, static_cast<bf16*>(dst), ldd));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_mix(const void* feats, const int* rows_from, const void* sq, const float* alpha, const void* w, void* out, int ldo,
                             int rows, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(mix_kernel, rows, RT, 0, st, static_cast<const bf16*>(feats), rows_from, static_cast<const Seqs*>(sq), alpha,
                              static_cast<const bf16*>(w), static_cast<bf16*>(out), ldo));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_ctx_kv(const float* kv, const void* knorm, float theta, const void* sq, int visit, int T, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(ctx_kv_kernel, T, 256, 0, st, kv, static_cast<const bf16*>(knorm), theta, static_cast<const Seqs*>(sq), visit));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_draft_qkv(const float* qkv, const void* qnorm, const void* knorm, float theta, const void* sq, int visit, int T, void* q,
                                   cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(draft_qkv_kernel, dim3(T, H + 2 * KVH), 32, 0, st, qkv, static_cast<const bf16*>(qnorm),
                              static_cast<const bf16*>(knorm), theta, static_cast<const Seqs*>(sq), visit, static_cast<bf16*>(q)));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_silu_mul(const float* gu, int n, int T, void* out, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(silu_mul_kernel, blocks_for((size_t)T * n, 256), 256, 0, st, gu, n, T, static_cast<bf16*>(out)));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_block_embed(const int* anchor, const void* sq, const void* table, const void* w, const void* mask, int rows, float* x,
                                     cudaStream_t st) {
    SQ_CHECK_LAUNCH(sq_launch(block_embed_kernel, rows, RT, 0, st, anchor, static_cast<const Seqs*>(sq), static_cast<const bf16*>(table),
                              static_cast<const bf16*>(w), static_cast<const bf16*>(mask), x));
    SQ_RETURN_LAUNCH();
}

size_t quench6k_ink_markov_blocks(int V) { return (size_t)(V + MV_ROWS - 1) / MV_ROWS; }

// One Markov step of `nseq` sequences (see markov_step_kernel / markov_vocab_kernel): writes the picks to out
// and prev. Per sequence: ctx, base, cand and out / conf at strides ctx_ss, base_ss, cand_ss and out_ss; the
// state (two halves of MR), prev, latent and best_v / best_i at their fixed sizes.
cudaError_t quench6k_ink_markov(int nseq, const void* w, const float* ctx, int ctx_ss, const void* bias, const void* state_in, const void* w1,
                                int* prev, void* state_out, void* latent, const void* fold_w, const float* fold_b, const float* base, int base_ss,
                                int V, float cap, float* best_v, int* best_i, int* out, float* conf, int out_ss, const int* cand, int cand_ss,
                                int ncand, cudaStream_t st) {
    if (nseq < 1) return cudaSuccess;
    const int zoff = (V + MV_ROWS - 1) / MV_ROWS;
    SQ_CHECK_LAUNCH(sq_launch(markov_step_kernel, dim3(MR / 8, nseq), 256, 0, st, static_cast<const bf16*>(w), ctx, ctx_ss,
                              static_cast<const bf16*>(bias), static_cast<const bf16*>(state_in), static_cast<const bf16*>(w1), (const int*)prev,
                              static_cast<bf16*>(state_out), static_cast<bf16*>(latent)));
    const int nb = ((cand ? ncand : V) + MV_ROWS - 1) / MV_ROWS;
    if (cand)
        SQ_CHECK_LAUNCH(sq_launch(markov_vocab_cand_kernel, dim3(nb, nseq), 256, 0, st, static_cast<const bf16*>(fold_w), fold_b, base, base_ss,
                                  static_cast<const bf16*>(latent), cand, cand_ss, ncand, cap, best_v, best_i, zoff));
    else
        SQ_CHECK_LAUNCH(sq_launch(markov_vocab_kernel, dim3(nb, nseq), 256, 0, st, static_cast<const bf16*>(fold_w), fold_b, base, base_ss,
                                  static_cast<const bf16*>(latent), V, cap, best_v, best_i, zoff));
    SQ_CHECK_LAUNCH(sq_launch(markov_pick_kernel, nseq, 256, 0, st, (const float*)best_v, (const int*)best_i, nb, out, prev, zoff, cap, conf,
                              out_ss));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_keep_feats(const void* feats, const void* sq, int T, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(keep_feats_kernel, T, 256, 0, st, static_cast<const bf16*>(feats), static_cast<const Seqs*>(sq)));
    SQ_RETURN_LAUNCH();
}

int quench6k_ink_feat_rows() { return FEAT_ROWS; }
int quench6k_ink_seqs_bytes() { return (int)sizeof(Seqs); }
int quench6k_ink_tab_slots() { return TAB; }
int quench6k_ink_small_rows() { return SMALL_ROWS; }

cudaError_t quench6k_ink_moe_plan(const int* sel_e, int T, int bm, int* offsets, int* tile_expert, int* tile_row, int* num_tiles, int* pair_row,
                                  cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(moe_plan_kernel, 1, 1024, 0, st, sel_e, T * TOPK, bm, offsets, tile_expert, tile_row, num_tiles, pair_row));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_moe_gather(const void* x, const int* pair_row, int T, void* xs, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(moe_gather_kernel, T * TOPK, 128, 0, st, static_cast<const bf16*>(x), pair_row, static_cast<bf16*>(xs)));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_moe_act(const float* y, int rows, float gcap, float ucap, void* act, cudaStream_t st) {
    if (rows == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(moe_act_kernel, blocks_for((size_t)rows * FF, 256), 256, 0, st, y, rows, gcap, ucap, static_cast<bf16*>(act)));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_moe_combine_rows(const float* y, const int* pair_row, const float* sel_w, int T, float* out, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(moe_combine_rows_kernel, blocks_for((size_t)T * D, 256), 256, 0, st, y, pair_row, sel_w, T, out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_mx8_grouped_gemm(const void* xs, const uint8_t* w, const uint8_t* sc, const int* offsets, const int* tile_expert,
                                          const int* tile_row, const int* num_tiles, int max_tiles, float* y, int N, int K, cudaStream_t st) {
    if (K % MXG_BK != 0) return cudaErrorInvalidValue;
    if (max_tiles == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(mx8_grouped_gemm_kernel, dim3((N + MXG_BN - 1) / MXG_BN, max_tiles), 256, 0, st, static_cast<const bf16*>(xs), w,
                              sc, offsets, tile_expert, tile_row, num_tiles, y, N, K));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_msg_apply_rows(const float* hs, const float* m, const float* fg, int T, float* out, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(msg_apply_rows_kernel, blocks_for((size_t)T * D, 256), 256, 0, st, hs, m, fg, T, out));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_prefetch(const void* const* p, const size_t* bytes, int n, cudaStream_t st) {
    if (n == 0) return cudaSuccess;
    if (n > 16) return cudaErrorInvalidValue;
    Ranges r{};
    for (int i = 0; i < n; ++i) {
        r.p[i] = static_cast<const char*>(p[i]);
        r.bytes[i] = (unsigned)bytes[i];
    }
    // Spread over many SMs: each SM's bulk-copy unit takes its prefetch requests one at a time, and four
    // blocks moved the next visit's weights at ~0.6 TB/s, into the experts' reads (64 x 32: decode +3%).
    static const int blocks = sq_variant("ink.pf_blocks", 64), threads = sq_variant("ink.pf_threads", 32);
    SQ_CHECK_LAUNCH(sq_launch(prefetch_kernel, blocks, threads, 0, st, r, n));
    SQ_RETURN_LAUNCH();
}

cudaError_t quench6k_ink_prefetch_experts(const int* sel, int rows, int k, const void* w, size_t wbytes, const void* sc, size_t scbytes,
                                          cudaStream_t st) {
    if (rows == 0 || k == 0) return cudaSuccess;
    static const int blocks = sq_variant("ink.pf_blocks", 64), threads = sq_variant("ink.pf_threads", 32);
    SQ_CHECK_LAUNCH(sq_launch(prefetch_experts_kernel, blocks, threads, 0, st, sel, rows, k, static_cast<const char*>(w), wbytes,
                              static_cast<const char*>(sc), scbytes));
    SQ_RETURN_LAUNCH();
}

// The Markov head's candidates for `n` rows of base (see markov_cand_kernel): cand [n][blocks * C].
size_t quench6k_ink_markov_cand_blocks(int V) { return (size_t)(V + MC_ROWS - 1) / MC_ROWS; }

cudaError_t quench6k_ink_markov_cand(const float* base, const float* fold_b, int V, int n, int C, int* cand, cudaStream_t st) {
    if (C < 1 || C > MC_MAX) return cudaErrorInvalidValue;
    SQ_CHECK_LAUNCH(sq_launch(markov_cand_kernel, dim3((V + MC_ROWS - 1) / MC_ROWS, n), MC_ROWS, 0, st, base, fold_b, V, C, cand));
    SQ_RETURN_LAUNCH();
}

// The W4A16 NVFP4 grouped GEMM with tiles of bm rows (64 or 128; the plan's tile size).
// act (non-null): the gate/up activation instead of y (see nv4_gemm_kernel).
cudaError_t quench6k_ink_nv4_gemm(const void* xs, const uint64_t* w_ptr, const uint64_t* s_ptr, const float* ws2, const int* offsets,
                                  const int* tile_expert, const int* tile_row, const int* num_tiles, int max_tiles, int bm, float* y, int N,
                                  int K, void* act, float gcap, float ucap, cudaStream_t st) {
    if (max_tiles == 0) return cudaSuccess;
    const dim3 grid((N + NV_BN - 1) / NV_BN, max_tiles);
    const auto x = static_cast<const bf16*>(xs);
    auto go = [&](auto kern, int bm_, int bk_) -> cudaError_t {
        if (K % bk_ != 0) return cudaErrorInvalidValue;
        const size_t smem = (size_t)2 * (bm_ + NV_BN) * (bk_ + 8) * sizeof(bf16);
        if (smem > 48 * 1024) {
            const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            if (e != cudaSuccess) return e;
        }
        SQ_CHECK_LAUNCH(sq_launch(kern, grid, 256, smem, st, x, w_ptr, s_ptr, ws2, offsets, tile_expert, tile_row, num_tiles, y, N, K,
                                  static_cast<bf16*>(act), gcap, ucap));
        return cudaSuccess;
    };
    cudaError_t e;
    // k-tiles of 32 (64: fewer CTAs per SM, slower).
    if (bm == 128) e = act ? go(nv4_gemm_kernel<128, 32, true>, 128, 32) : go(nv4_gemm_kernel<128, 32, false>, 128, 32);
    else if (bm == 64) e = act ? go(nv4_gemm_kernel<64, 32, true>, 64, 32) : go(nv4_gemm_kernel<64, 32, false>, 64, 32);
    else return cudaErrorInvalidValue;
    if (e != cudaSuccess) return e;
    SQ_RETURN_LAUNCH();
}

// The skinny tensor-core GEMM (INT8 group-64 weights): segments as quench6k_gemv_seg (nseg 1: x0 / y0).
cudaError_t quench6k_ink_skinny_i8(int M, const void* x0, const void* x1, const void* x2, int ldx, const void* w, const float* scale, float* y0,
                                   float* y1, float* y2, int ldy0, int ldy1, int ldy2, int end0, int end1, int nseg, int N, int K,
                                   cudaStream_t st) {
    if (M == 0) return cudaSuccess;
    if (M > SMALL_ROWS || K % 64 != 0 || ldx % 8 != 0 || end0 % 16 != 0 || end1 % 16 != 0) return cudaErrorInvalidValue;
    SkinnyArgs a{static_cast<const int8_t*>(w), scale, {static_cast<const bf16*>(x0), static_cast<const bf16*>(x1 ? x1 : x0),
                 static_cast<const bf16*>(x2 ? x2 : x0)}, {y0, y1, y2}, {ldy0, ldy1, ldy2}, {end0, end1}, nseg, ldx, M, N, K};
    const unsigned grid = (N + 15) / 16;
    // Tiles of 8 tokens (a token's sums never depend on the others: its own MMA column, the same order).
    switch ((M + 7) / 8) {
#define SQ_SK(n)                                                                    \
    case n:                                                                         \
        SQ_CHECK_LAUNCH(sq_launch(skinny_i8_kernel<n>, grid, SK_W * 32, 0, st, a)); \
        break;
        SQ_SK(1) SQ_SK(2) SQ_SK(3) SQ_SK(4) SQ_SK(5) SQ_SK(6) SQ_SK(7) SQ_SK(8)
#undef SQ_SK
    }
    SQ_RETURN_LAUNCH();
}

}  // extern "C"
