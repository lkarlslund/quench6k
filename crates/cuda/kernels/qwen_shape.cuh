// Shapes of the Qwen text models the Qwen kernels serve (Qwen3.8 Flash-Next and Qwen4-35B-A3B: the same
// architecture at two sizes). Kernels that depend on a size are templates over a shape and instantiated
// for each; a launcher dispatches on the process's shape, set once when the model loads
// (quench6k_set_qwen_shape). Sizes that both models share stay plain constants in the kernels.
#pragma once
#include "common.cuh"

// Qwen3.8 Flash-Next (qwen4_exp).
struct FlashNextShape {
    static constexpr int D = 2560;    // hidden size (one residual stream)
    static constexpr int RANK = 320;  // HyperConnection low rank
    static constexpr int E = 512;     // routed experts
    static constexpr int TOPK = 10;   // experts per token
    static constexpr int EW = 640;    // expert (and shared expert) intermediate width
    static constexpr int QH = 24;     // attention query heads
    static constexpr int VH = 48;     // GDN value heads (16 key heads)
};

// Qwen4-35B-A3B (qwen4_moe).
struct Qwen4A3BShape {
    static constexpr int D = 2048;
    static constexpr int RANK = 256;
    static constexpr int E = 256;
    static constexpr int TOPK = 8;
    static constexpr int EW = 512;
    static constexpr int QH = 16;
    static constexpr int VH = 32;
};

// The process's shape: 0 Flash-Next, 1 Qwen4-35B-A3B.
inline int sq_qwen_shape_id = 0;

// Calls f(Shape{}) with the process's shape and returns its result.
template <typename F>
auto sq_with_shape(F&& f) {
    if (sq_qwen_shape_id == 1) return f(Qwen4A3BShape{});
    return f(FlashNextShape{});
}

// Launchers of kernels that exist for Flash-Next only (its adapter, steering and DFlash drafter).
#define SQ_FLASH_NEXT_ONLY()                                         \
    do {                                                             \
        if (sq_qwen_shape_id != 0) return cudaErrorInvalidValue;     \
    } while (0)

// Launcher body for the process's shape: `M` names the shape type inside; the body returns a cudaError_t.
#define SQ_SHAPED(...)                                                    \
    return sq_with_shape([&](auto sq_shape_) -> cudaError_t {             \
        using M = decltype(sq_shape_);                                    \
        __VA_ARGS__                                                       \
    })
