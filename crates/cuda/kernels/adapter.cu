// Rank-1 weight adapter on a block's output projection: y_t += s * (a . x_t) b, with x [T, K] BF16 (the
// projection's input, row stride ldx), y [T, 2560] FP32 (its output), a [K] and b [2560] FP32. The scale
// s is device data (the sequence's variant); a zero scale writes nothing.

#include "qwen_shape.cuh"

namespace {

constexpr int D = 2560, THREADS = 256, PER = D / THREADS;

// grid T.
__global__ void __launch_bounds__(THREADS) adapter_rank1_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int k,
                                                                float* y, const float* __restrict__ a,
                                                                const float* __restrict__ b, const float* __restrict__ scale_ptr) {
    pdl_launch_dependents();
    pdl_wait();
    const float scale = *scale_ptr;
    if (scale == 0.0f) return;
    __shared__ float scratch[32];
    const __nv_bfloat16* row = x + (size_t)blockIdx.x * ldx;
    float dot = 0.0f;
    for (int j = threadIdx.x; j < k; j += THREADS) dot = fmaf(__bfloat162float(row[j]), a[j], dot);
    dot = block_sum(dot, scratch) * scale;
    float* out = y + (size_t)blockIdx.x * D;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * THREADS;
        out[c] = fmaf(dot, b[c], out[c]);
    }
}

}  // namespace

extern "C" cudaError_t quench6k_adapter_rank1(const __nv_bfloat16* x, int ldx, int k, int T, float* y, const float* a,
                                            const float* b, const float* scale, cudaStream_t st) {
    SQ_FLASH_NEXT_ONLY();  // Flash-Next sizes
    if (T == 0) return cudaSuccess;
    SQ_CHECK_LAUNCH(sq_launch(adapter_rank1_kernel, dim3(T), THREADS, 0, st, x, ldx, k, y, a, b, scale));
    SQ_RETURN_LAUNCH();
}

namespace {

// Projection adapter on a block's output: y_t += s * U (V^T y_t), y [T, D] FP32 (row stride D), U and V
// [r, D] FP32 (rows u_j, v_j), r <= 2. An abliteration W' = W - c B B^T W of every residual writer of a
// layer is this with V = B and U = c B. Rows come in segments (the sequences of a batched step), each with
// its own scale (device data); a zero scale writes nothing.
constexpr int MAX_SEGS = 8;
struct AdapterSegs {
    const float* scale[MAX_SEGS];
    int end[MAX_SEGS];  // row after each segment
    int n;
};

template <class M>
__global__ void __launch_bounds__(256) adapter_project_kernel(float* y, const float* __restrict__ u, const float* __restrict__ v,
                                                              int r, AdapterSegs segs) {
    constexpr int D = M::D, PER = D / 256;
    pdl_launch_dependents();
    pdl_wait();
    int g = 0;
    while (g + 1 < segs.n && (int)blockIdx.x >= segs.end[g]) ++g;
    const float scale = *segs.scale[g];
    if (scale == 0.0f) return;
    __shared__ float scratch[32];
    float* row = y + (size_t)blockIdx.x * D;
    float x[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) x[i] = row[threadIdx.x + i * 256];
    float d0 = 0.0f, d1 = 0.0f;
    {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i) acc = fmaf(v[threadIdx.x + i * 256], x[i], acc);
        d0 = block_sum(acc, scratch) * scale;
    }
    if (r == 2) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i) acc = fmaf(v[D + threadIdx.x + i * 256], x[i], acc);
        d1 = block_sum(acc, scratch) * scale;
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int c = threadIdx.x + i * 256;
        float out = fmaf(d0, u[c], x[i]);
        if (r == 2) out = fmaf(d1, u[D + c], out);
        row[c] = out;
    }
}

}  // namespace

// segs rows: segment i covers rows [ends[i - 1], ends[i]) with scale scales[i] (n <= 8 segments).
extern "C" cudaError_t quench6k_adapter_project(float* y, int T, const float* u, const float* v, int r, const float* const* scales,
                                              const int* ends, int n, cudaStream_t st) {
    if (T == 0) return cudaSuccess;
    if (r < 1 || r > 2 || n < 1 || n > MAX_SEGS) return cudaErrorInvalidValue;
    AdapterSegs segs{};
    for (int i = 0; i < n; ++i) segs.scale[i] = scales[i], segs.end[i] = ends[i];
    segs.n = n;
    SQ_SHAPED(SQ_CHECK_LAUNCH(sq_launch(adapter_project_kernel<M>, dim3(T), 256, 0, st, y, u, v, r, segs));
              SQ_RETURN_LAUNCH(););
}
