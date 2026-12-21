// Projection overlay on a residual writer's output, for any model width: y_t += scale * U (V^T (y_t + y2_t)),
// y and y2 [T, D] FP32 with row stride ld (y2 optional: a second writer whose output the same residual write
// adds to y; one projection of the sum is the projection of both), U and V [r, D] FP32 (rows u_j, v_j),
// r <= 4. An edit W' = W - B diag(s) B^T W of every writer of a block is this with V = B and U = -B diag(s).
// Rows come in segments (the sequences of a batched step), each with its own scale (device data: the
// sequence's variant), or each row takes its sequence's scale from device tables (row -> sequence, sequence ->
// scale: the form a CUDA graph can replay for any mix of sequences); a zero scale writes nothing, so a base row
// keeps its bits.
//
// PDL: the kernel waits for its predecessor before it reads anything or lets its dependents start, and
// reads y, y2 and the scales through L2 (y can come from a side stream joined into a PDL launch).

#include "common.cuh"

namespace {

constexpr int THREADS = 256, MAX_R = 4, MAX_SEGS = 16;

struct ProjSegs {
    const float* scale[MAX_SEGS];
    int end[MAX_SEGS];  // row after each segment
    int n;
    // Per-row scales instead (when row_seq is set): seq_scale[row_seq[t]].
    const int* row_seq;
    const float* seq_scale;
};

template <int PER>
__global__ void __launch_bounds__(THREADS) project_rows_kernel(float* y, const float* y2, int ld, const float* __restrict__ u,
                                                               const float* __restrict__ v, int r, ProjSegs segs) {
    constexpr int D = PER * THREADS;
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x;
    float scale;
    if (segs.row_seq) {
        scale = __ldcg(segs.seq_scale + __ldcg(segs.row_seq + t));
    } else {
        int g = 0;
        while (g + 1 < segs.n && t >= segs.end[g]) ++g;
        scale = __ldcg(segs.scale[g]);
    }
    if (scale == 0.0f) return;
    float* row = y + (size_t)t * ld;
    const float* row2 = y2 ? y2 + (size_t)t * ld : nullptr;
    float x[PER], sum[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int c = threadIdx.x + i * THREADS;
        x[i] = __ldcg(row + c);
        sum[i] = row2 ? x[i] + __ldcg(row2 + c) : x[i];
    }
    float acc[MAX_R];
#pragma unroll
    for (int j = 0; j < MAX_R; ++j) {
        acc[j] = 0.0f;
        if (j < r) {
#pragma unroll
            for (int i = 0; i < PER; ++i) acc[j] = fmaf(v[j * D + threadIdx.x + i * THREADS], sum[i], acc[j]);
            acc[j] = warp_sum(acc[j]);
        }
    }
    __shared__ float part[MAX_R][THREADS / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < MAX_R; ++j) part[j][warp] = acc[j];
    }
    __syncthreads();
    float dot[MAX_R];
#pragma unroll
    for (int j = 0; j < MAX_R; ++j) {
        float d = 0.0f;
#pragma unroll
        for (int w = 0; w < THREADS / 32; ++w) d += part[j][w];
        dot[j] = d * scale;
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int c = threadIdx.x + i * THREADS;
        float out = x[i];
#pragma unroll
        for (int j = 0; j < MAX_R; ++j)
            if (j < r) out = fmaf(dot[j], u[j * D + c], out);
        row[c] = out;
    }
}

template <int PER>
cudaError_t launch_project(float* y, const float* y2, int ld, int T, const float* u, const float* v, int r, const ProjSegs& segs,
                           cudaStream_t st) {
    SQ_CHECK_LAUNCH(sq_launch(project_rows_kernel<PER>, dim3(T), THREADS, 0, st, y, y2, ld, u, v, r, segs));
    SQ_RETURN_LAUNCH();
}

cudaError_t launch_width(float* y, const float* y2, int ld, int d, int T, const float* u, const float* v, int r, const ProjSegs& segs,
                         cudaStream_t st) {
    switch (d) {
        case 2048: return launch_project<8>(y, y2, ld, T, u, v, r, segs, st);
        case 2560: return launch_project<10>(y, y2, ld, T, u, v, r, segs, st);
        case 3072: return launch_project<12>(y, y2, ld, T, u, v, r, segs, st);
        case 4096: return launch_project<16>(y, y2, ld, T, u, v, r, segs, st);
        case 5120: return launch_project<20>(y, y2, ld, T, u, v, r, segs, st);
        case 6144: return launch_project<24>(y, y2, ld, T, u, v, r, segs, st);
        case 6656: return launch_project<26>(y, y2, ld, T, u, v, r, segs, st);
        case 7168: return launch_project<28>(y, y2, ld, T, u, v, r, segs, st);
        case 8192: return launch_project<32>(y, y2, ld, T, u, v, r, segs, st);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

// Segment i covers rows [ends[i - 1], ends[i]) with scale scales[i] (n <= 16 segments). d: the row width, a
// multiple of 256 up to 8192.
extern "C" cudaError_t quench6k_project_rows(float* y, const float* y2, int ld, int d, int T, const float* u, const float* v, int r,
                                           const float* const* scales, const int* ends, int n, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (r < 1 || r > MAX_R || n < 1 || n > MAX_SEGS || ld < d || ends[n - 1] != T) return cudaErrorInvalidValue;
    ProjSegs segs{};
    for (int i = 0; i < n; ++i) segs.scale[i] = scales[i], segs.end[i] = ends[i];
    segs.n = n;
    return launch_width(y, y2, ld, d, T, u, v, r, segs, st);
}

// Row t takes the scale seq_scale[row_seq[t]] (device tables, e.g. a batched step's row -> sequence map).
extern "C" cudaError_t quench6k_project_rows_seq(float* y, const float* y2, int ld, int d, int T, const float* u, const float* v, int r,
                                               const int* row_seq, const float* seq_scale, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (r < 1 || r > MAX_R || ld < d || !row_seq || !seq_scale) return cudaErrorInvalidValue;
    ProjSegs segs{};
    segs.n = 0;
    segs.row_seq = row_seq;
    segs.seq_scale = seq_scale;
    return launch_width(y, y2, ld, d, T, u, v, r, segs, st);
}
