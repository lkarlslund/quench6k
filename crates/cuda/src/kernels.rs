//! Typed launchers for quench6k's CUDA kernels. Pointers are raw device addresses (`u64`); every
//! launch is asynchronous on the given stream.

use std::ffi::c_void;

use anyhow::Result;

use crate::{Stream, check, ffi};

fn p(addr: u64) -> *const c_void {
    addr as *const c_void
}

fn pm(addr: u64) -> *mut c_void {
    addr as *mut c_void
}

/// Projection weight storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    Bf16 = 0,
    /// INT8 with an FP32 scale per [`int8_group`] consecutive weights of a row.
    Int8Group = 3,
    /// FP8 E4M3 with a power-of-two (UE8M0 byte) scale per 32 consecutive weights of a row.
    Mxfp8 = 4,
    /// FP8 E4M3 with an FP32 scale per 128 x 128 block (`[ceil(N / 128), K / 128]`).
    Fp8Block = 5,
}

/// The Qwen model shape the Qwen kernels run (see kernels/qwen_shape.cuh).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwenShape {
    /// Qwen3.8 Flash-Next (qwen4_exp).
    FlashNext = 0,
    /// Qwen4-35B-A3B (qwen4_moe).
    Qwen4A3B = 1,
}

/// Selects the Qwen kernels' shape for this process (before any of them launches).
pub fn set_qwen_shape(shape: QwenShape) -> Result<()> {
    check(unsafe { ffi::quench6k_set_qwen_shape(shape as i32) }, "set_qwen_shape")
}

pub fn int8_group() -> usize {
    unsafe { ffi::quench6k_int8_group() as usize }
}

/// BF16 [N, K] -> INT8 [N, K] with scales [N, K / group] = group absmax / 127.
/// BF16 copy of INT8-group weights ([n, k] codes, [n, k / 64] scales), exactly the values the GEMM stages.
pub fn dequant_int8_groups(
    s: &Stream,
    q: u64,
    scale: u64,
    n: usize,
    k: usize,
    out: u64,
) -> Result<()> {
    check(
        unsafe {
            ffi::quench6k_dequant_int8_groups(
                p(q),
                scale as *const f32,
                n as i32,
                k as i32,
                pm(out),
                s.raw(),
            )
        },
        "dequant_int8_groups",
    )
}

pub fn quantize_int8_groups(
    s: &Stream,
    w: u64,
    n: usize,
    k: usize,
    q: u64,
    scale: u64,
) -> Result<()> {
    check(
        unsafe {
            ffi::quench6k_quantize_int8_groups(
                p(w),
                n as i32,
                k as i32,
                pm(q),
                scale as *mut f32,
                s.raw(),
            )
        },
        "quantize_int8_groups",
    )
}

fn opt_f(addr: u64) -> *const f32 {
    if addr == 0 {
        std::ptr::null()
    } else {
        addr as *const f32
    }
}

/// Tensor-core GEMM: Y[M, N] = alpha · X[M, K] · W[N, K]ᵀ (or `+=` with `accumulate`), BF16
/// activations, FP32 output; 8-bit weight formats use the per-row scales at `scale`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(
    s: &Stream,
    x: u64,
    ldx: usize,
    fmt: WeightFormat,
    w: u64,
    ldw: usize,
    scale: u64,
    y: u64,
    ldy: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    accumulate: bool,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemm_bf16_f32(
            fmt as i32,
            p(x),
            ldx as i32,
            p(w),
            ldw as i32,
            opt_f(scale),
            y as *mut f32,
            ldy as i32,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            accumulate as i32,
            s.raw(),
        )
    };
    check(err, "gemm_bf16_f32")
}

/// HyperConnection up-projection fused with the mix: m [rows, 2560] BF16 = mean over the 4 streams of
/// sigmoid(z . W^T) * n * (1 + g), W [10240, k] (g optional).
#[allow(clippy::too_many_arguments)]
pub fn gemm_hc_up_mix(
    s: &Stream,
    z: u64,
    fmt: WeightFormat,
    w: u64,
    scale: u64,
    n: u64,
    g: u64,
    m: u64,
    rows: usize,
    k: usize,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemm_hc_up_mix(
            fmt as i32,
            p(z),
            k as i32,
            p(w),
            k as i32,
            opt_f(scale),
            p(n),
            p(g),
            pm(m),
            rows as i32,
            k as i32,
            s.raw(),
        )
    };
    check(err, "gemm_hc_up_mix")
}

/// [`gemm_f32`] with K split over `splits` CTAs per tile (partial sums [splits, m, n] in `partial`,
/// reduced in split order), for grids too small to fill the GPU.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_split(
    s: &Stream,
    x: u64,
    ldx: usize,
    fmt: WeightFormat,
    w: u64,
    ldw: usize,
    scale: u64,
    y: u64,
    ldy: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    accumulate: bool,
    partial: u64,
    splits: usize,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemm_bf16_f32_split(
            fmt as i32,
            p(x),
            ldx as i32,
            p(w),
            ldw as i32,
            opt_f(scale),
            y as *mut f32,
            ldy as i32,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            accumulate as i32,
            partial as *mut f32,
            splits as i32,
            s.raw(),
        )
    };
    check(err, "gemm_bf16_f32_split")
}

/// Narrow-output GEMM (n <= 336, INT8-group weights): every output column of 64 rows in one CTA.
#[allow(clippy::too_many_arguments)]
pub fn gemm_wide(
    s: &Stream,
    x: u64,
    ldx: usize,
    w: u64,
    ldw: usize,
    scale: u64,
    y: u64,
    ldy: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemm_wide(
            p(x),
            ldx as i32,
            p(w),
            ldw as i32,
            opt_f(scale),
            y as *mut f32,
            ldy as i32,
            m as i32,
            n as i32,
            k as i32,
            s.raw(),
        )
    };
    check(err, "gemm_wide")
}

/// As [`gemm_f32`] with a BF16 output.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16(
    s: &Stream,
    x: u64,
    ldx: usize,
    fmt: WeightFormat,
    w: u64,
    ldw: usize,
    scale: u64,
    y: u64,
    ldy: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    accumulate: bool,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemm_bf16_bf16(
            fmt as i32,
            p(x),
            ldx as i32,
            p(w),
            ldw as i32,
            opt_f(scale),
            pm(y),
            ldy as i32,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            accumulate as i32,
            s.raw(),
        )
    };
    check(err, "gemm_bf16_bf16")
}

/// Batched BF16 GEMM with BF16 output: for b < batch, Y_b = X_b . W_b^T with X_b = X + b * xs,
/// W_b = W + b * ws, Y_b = Y + b * ys (strides in elements).
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_batched(
    s: &Stream,
    x: u64,
    ldx: usize,
    xs: usize,
    w: u64,
    ldw: usize,
    ws: usize,
    y: u64,
    ldy: usize,
    ys: usize,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemm_bf16_batched(
            p(x),
            ldx as i32,
            xs,
            p(w),
            ldw as i32,
            ws,
            pm(y),
            ldy as i32,
            ys,
            m as i32,
            n as i32,
            k as i32,
            batch as i32,
            s.raw(),
        )
    };
    check(err, "gemm_bf16_batched")
}

/// [`gemv`] (no K split) of any number of rows `m`, in CTAs of `mg` rows with `r` weight rows per warp
/// ((mg, r) in {(8, 4), (16, 2)}); the CTAs of one weight tile run together, so the weights
/// stream from DRAM about once. Each row's result is bitwise the one [`gemv`] gives it. Formats BF16 and
/// Fp8Block.
#[allow(clippy::too_many_arguments)]
pub fn gemv_grouped(
    s: &Stream,
    m: usize,
    mg: usize,
    r: usize,
    x: u64,
    ldx: usize,
    fmt: WeightFormat,
    w: u64,
    scale: u64,
    y: u64,
    ldy: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemv_grouped(
            fmt as i32,
            m as i32,
            mg as i32,
            r as i32,
            p(x),
            ldx as i32,
            p(w),
            opt_f(scale),
            y as *mut f32,
            ldy as i32,
            n as i32,
            k as i32,
            1.0,
            0,
            s.raw(),
        )
    };
    check(err, "gemv_grouped")
}

pub fn gemv_max_m() -> usize {
    unsafe { ffi::quench6k_gemv_max_m() as usize }
}

/// Skinny GEMM for M <= 16 rows of BF16 activations, FP32 output; formats as in [`gemm_f32`]. With
/// `splits` > 1 the K range is split across CTAs and `partial` must hold `splits * M * N` floats.
#[allow(clippy::too_many_arguments)]
pub fn gemv(
    s: &Stream,
    m: usize,
    x: u64,
    ldx: usize,
    fmt: WeightFormat,
    w: u64,
    scale: u64,
    y: u64,
    ldy: usize,
    partial: u64,
    n: usize,
    k: usize,
    splits: usize,
    alpha: f32,
    accumulate: bool,
) -> Result<()> {
    let err = unsafe {
        ffi::quench6k_gemv(
            fmt as i32,
            m as i32,
            p(x),
            ldx as i32,
            p(w),
            opt_f(scale),
            y as *mut f32,
            ldy as i32,
            partial as *mut f32,
            n as i32,
            k as i32,
            splits as i32,
            alpha,
            accumulate as i32,
            s.raw(),
        )
    };
    check(err, "gemv")
}

/// [`gemv`] of one weight matrix [n, k] (BF16 or INT8 group) in row segments with their own inputs
/// and outputs: `segs` = (rows, x, y, ldy) in row order (2 or 3; rows multiples of 4), shared `ldx`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_seg(s: &Stream, m: usize, fmt: WeightFormat, w: u64, scale: u64, ldx: usize, segs: &[(usize, u64, u64, usize)], k: usize) -> Result<()> {
    if segs.len() < 2 || segs.len() > 3 {
        return Err(anyhow::anyhow!("gemv_seg: {} segments", segs.len()));
    }
    let g = |i: usize| segs.get(i).copied().unwrap_or((0, 0, 0, 0));
    let (end0, end1) = (g(0).0, g(0).0 + g(1).0);
    let n: usize = segs.iter().map(|x| x.0).sum();
    let err = unsafe {
        ffi::quench6k_gemv_seg(
            fmt as i32,
            m as i32,
            p(g(0).1),
            p(g(1).1),
            p(g(2).1),
            ldx as i32,
            p(w),
            opt_f(scale),
            g(0).2 as *mut f32,
            g(1).2 as *mut f32,
            g(2).2 as *mut f32,
            g(0).3 as i32,
            g(1).3 as i32,
            g(2).3 as i32,
            end0 as i32,
            end1 as i32,
            segs.len() as i32,
            n as i32,
            k as i32,
            s.raw(),
        )
    };
    check(err, "gemv_seg")
}

/// W[n, k] *= 1 + g[k] in place (BF16).
pub fn fold_norm(s: &Stream, w: u64, g: u64, n: usize, k: usize) -> Result<()> {
    check(
        unsafe { ffi::quench6k_fold_norm(pm(w), p(g), n as i32, k as i32, s.raw()) },
        "fold_norm",
    )
}

fn f(addr: u64) -> *const f32 {
    addr as *const f32
}
fn fm(addr: u64) -> *mut f32 {
    addr as *mut f32
}
fn i(addr: u64) -> *const i32 {
    addr as *const i32
}
fn im(addr: u64) -> *mut i32 {
    addr as *mut i32
}
fn n32(v: usize) -> i32 {
    v as i32
}

macro_rules! launch {
    ($name:literal, $call:expr) => {
        check(unsafe { $call }, $name)
    };
}

/// Row-wise top-k (k ≤ 512) of `rows` × `n` FP32 values with row stride `ld`; sorted by value
/// (descending) or by index (ascending). `val` may be 0.
#[allow(clippy::too_many_arguments)]
pub fn topk(
    s: &Stream,
    x: u64,
    rows: usize,
    n: usize,
    ld: usize,
    k: usize,
    sort_by_index: bool,
    idx: u64,
    val: u64,
) -> Result<()> {
    let val = if val == 0 {
        std::ptr::null_mut()
    } else {
        fm(val)
    };
    launch!(
        "topk",
        ffi::quench6k_topk(
            f(x),
            n32(rows),
            n32(n),
            ld,
            n32(k),
            sort_by_index as i32,
            im(idx),
            val,
            s.raw()
        )
    )
}

/// Per-row log-sum-exp, and the logit at `targets[r]` when `targets` is non-zero.
pub fn row_lse(
    s: &Stream,
    x: u64,
    rows: usize,
    n: usize,
    ld: usize,
    targets: u64,
    lse: u64,
    target_logit: u64,
) -> Result<()> {
    let targets = if targets == 0 {
        std::ptr::null()
    } else {
        i(targets)
    };
    launch!(
        "row_lse",
        ffi::quench6k_row_lse(
            f(x),
            n32(rows),
            n32(n),
            ld,
            targets,
            fm(lse),
            fm(target_logit),
            s.raw()
        )
    )
}

pub fn embed(s: &Stream, tokens: u64, t: usize, table: u64, h: u64) -> Result<()> {
    launch!(
        "embed",
        ffi::quench6k_embed(i(tokens), n32(t), p(table), fm(h), s.raw())
    )
}

/// n = rms(h per stream) · (1 + w), or without the weight when `w` is 0.
pub fn grouped_rmsnorm(s: &Stream, h: u64, w: u64, n: u64, t: usize) -> Result<()> {
    launch!(
        "grouped_rmsnorm",
        ffi::quench6k_grouped_rmsnorm(f(h), p(w), pm(n), n32(t), s.raw())
    )
}

pub fn hc_inject(s: &Stream, n: u64, w: u64, inj: u64, t: usize) -> Result<()> {
    launch!(
        "hc_inject",
        ffi::quench6k_hc_inject(p(n), p(w), fm(inj), n32(t), s.raw())
    )
}

/// From the fused HyperConnection projection x [T, 324] (row stride `ld`): the BF16 low-rank activation
/// z [T, 320], and the injection weights [T, 4] when `inj` is non-zero.
pub fn hc_act(s: &Stream, x: u64, ld: usize, z: u64, inj: u64, t: usize) -> Result<()> {
    let inj = if inj == 0 {
        std::ptr::null_mut()
    } else {
        fm(inj)
    };
    launch!(
        "hc_act",
        ffi::quench6k_hc_act(f(x), n32(ld), pm(z), inj, n32(t), s.raw())
    )
}

/// m = mean over streams of sigmoid(u) · n · (1 + g); `g` 0 omits the norm weight.
pub fn hc_mix(s: &Stream, u: u64, n: u64, g: u64, m: u64, t: usize) -> Result<()> {
    launch!(
        "hc_mix",
        ffi::quench6k_hc_mix(f(u), p(n), p(g), pm(m), n32(t), s.raw())
    )
}

/// [`hc_combine`] followed by [`grouped_rmsnorm`] without weight, in one pass (same results).
pub fn hc_combine_norm(s: &Stream, h: u64, y: u64, inj: u64, n: u64, t: usize) -> Result<()> {
    launch!(
        "hc_combine_norm",
        ffi::quench6k_hc_combine_norm(fm(h), f(y), f(inj), pm(n), n32(t), s.raw())
    )
}

/// [`moe_combine_bf16`] then [`hc_combine_norm`] in one pass (same results; y is not written).
#[allow(clippy::too_many_arguments)]
pub fn hc_moe_combine_norm(
    s: &Stream,
    h: u64,
    yd: u64,
    pair_row: u64,
    top_w: u64,
    sg: u64,
    ld_sg: usize,
    sh: u64,
    inj: u64,
    n: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "hc_moe_combine_norm",
        ffi::quench6k_hc_moe_combine_norm(
            fm(h),
            p(yd),
            i(pair_row),
            f(top_w),
            f(sg),
            n32(ld_sg),
            f(sh),
            f(inj),
            pm(n),
            n32(t),
            s.raw()
        )
    )
}

pub fn hc_combine(s: &Stream, h: u64, y: u64, inj: u64, t: usize) -> Result<()> {
    launch!(
        "hc_combine",
        ffi::quench6k_hc_combine(fm(h), f(y), f(inj), n32(t), s.raw())
    )
}

pub fn f32_to_bf16(s: &Stream, x: u64, y: u64, count: usize) -> Result<()> {
    launch!(
        "f32_to_bf16",
        ffi::quench6k_f32_to_bf16(f(x), pm(y), count, s.raw())
    )
}

pub fn add_f32(s: &Stream, y: u64, x: u64, count: usize) -> Result<()> {
    launch!(
        "add_f32",
        ffi::quench6k_add_f32(fm(y), f(x), count, s.raw())
    )
}

pub fn gdn_conv(
    s: &Stream,
    x: u64,
    ldx: usize,
    out: u64,
    state: u64,
    w: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "gdn_conv",
        ffi::quench6k_gdn_conv(f(x), n32(ldx), fm(out), fm(state), p(w), n32(t), s.raw())
    )
}

#[allow(clippy::too_many_arguments)]
/// [`gdn_conv`] followed by [`gdn_prep`] in one pass (same results).
#[allow(clippy::too_many_arguments)]
pub fn gdn_conv_prep(
    s: &Stream,
    x: u64,
    ldx: usize,
    out: u64,
    state: u64,
    w: u64,
    a: u64,
    b: u64,
    ldab: usize,
    a_log: u64,
    dt_bias: u64,
    beta: u64,
    g: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "gdn_conv_prep",
        ffi::quench6k_gdn_conv_prep(
            f(x),
            n32(ldx),
            fm(out),
            fm(state),
            p(w),
            f(a),
            f(b),
            n32(ldab),
            p(a_log),
            p(dt_bias),
            fm(beta),
            fm(g),
            n32(t),
            s.raw()
        )
    )
}

pub fn gdn_prep(
    s: &Stream,
    qkv: u64,
    a: u64,
    b: u64,
    ldab: usize,
    a_log: u64,
    dt_bias: u64,
    beta: u64,
    g: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "gdn_prep",
        ffi::quench6k_gdn_prep(
            fm(qkv),
            f(a),
            f(b),
            n32(ldab),
            p(a_log),
            p(dt_bias),
            fm(beta),
            fm(g),
            n32(t),
            s.raw()
        )
    )
}

/// Token-sequential GDN delta rule over `t` tokens; with `scratch` ([`gdn_chunk_scratch_floats`] floats,
/// 0 for none) the chunked form is used from 64 tokens.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent(
    s: &Stream,
    qkv: u64,
    beta: u64,
    g: u64,
    state: u64,
    out: u64,
    t: usize,
    scratch: u64,
) -> Result<()> {
    launch!(
        "gdn_recurrent",
        ffi::quench6k_gdn_recurrent(
            f(qkv),
            f(beta),
            f(g),
            fm(state),
            fm(out),
            n32(t),
            fm(scratch),
            s.raw()
        )
    )
}

/// Tensor-core chunked GDN (64-token chunks, TF32 MMAs); `scratch`: [`gdn_tc_scratch_floats`] floats.
pub fn gdn_chunked_tc(
    s: &Stream,
    qkv: u64,
    beta: u64,
    g: u64,
    state: u64,
    out: u64,
    t: usize,
    scratch: u64,
) -> Result<()> {
    launch!(
        "gdn_chunked_tc",
        ffi::quench6k_gdn_chunked_tc(
            f(qkv),
            f(beta),
            f(g),
            fm(state),
            fm(out),
            n32(t),
            fm(scratch),
            s.raw()
        )
    )
}

pub fn gdn_tc_scratch_floats(t: usize) -> usize {
    unsafe { ffi::quench6k_gdn_tc_scratch_floats(t as i32) }
}

pub fn gdn_chunk_scratch_floats(t: usize) -> usize {
    unsafe { ffi::quench6k_gdn_chunk_scratch_floats(t as i32) }
}

pub fn gdn_gated_norm(
    s: &Stream,
    o: u64,
    z: u64,
    ldz: usize,
    w: u64,
    y: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "gdn_gated_norm",
        ffi::quench6k_gdn_gated_norm(f(o), f(z), n32(ldz), p(w), pm(y), n32(t), s.raw())
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_qkv_prep(
    s: &Stream,
    qg: u64,
    kv: u64,
    ld: usize,
    q_norm: u64,
    k_norm: u64,
    q: u64,
    kcache: u64,
    vcache: u64,
    pos3: u64,
    start: u64,
    t: usize,
    fp8: bool,
) -> Result<()> {
    launch!(
        "qsa_qkv_prep",
        ffi::quench6k_qsa_qkv_prep(
            f(qg),
            f(kv),
            n32(ld),
            p(q_norm),
            p(k_norm),
            fm(q),
            pm(kcache),
            pm(vcache),
            i(pos3),
            i(start),
            n32(t),
            fp8 as i32,
            s.raw()
        )
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_index_prep(
    s: &Stream,
    idx: u64,
    ld: usize,
    q_ln: u64,
    iq: u64,
    raw: u64,
    pos3: u64,
    start: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "qsa_index_prep",
        ffi::quench6k_qsa_index_prep(
            f(idx),
            n32(ld),
            p(q_ln),
            fm(iq),
            pm(raw),
            i(pos3),
            i(start),
            n32(t),
            s.raw()
        )
    )
}

pub fn qsa_pool(
    s: &Stream,
    raw: u64,
    k_ln: u64,
    pooled: u64,
    pos3: u64,
    start: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "qsa_pool",
        ffi::quench6k_qsa_pool(
            p(raw),
            p(k_ln),
            pm(pooled),
            i(pos3),
            i(start),
            n32(t),
            s.raw()
        )
    )
}

pub fn qsa_index_scores(
    s: &Stream,
    iq: u64,
    pooled: u64,
    scores: u64,
    ld: usize,
    start: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "qsa_index_scores",
        ffi::quench6k_qsa_index_scores(
            f(iq),
            p(pooled),
            fm(scores),
            n32(ld),
            i(start),
            n32(t),
            s.raw()
        )
    )
}

/// Top-512 group selection for the rows whose queries see more than 512 complete groups.
pub fn qsa_select(
    s: &Stream,
    scores: u64,
    t: usize,
    ld: usize,
    start: u64,
    sel: u64,
) -> Result<()> {
    launch!(
        "qsa_select",
        ffi::quench6k_qsa_select(f(scores), n32(t), ld, i(start), im(sel), s.raw())
    )
}

pub fn store_positions(s: &Stream, src: u64, pos3: u64, start: u64, t: usize) -> Result<()> {
    launch!(
        "store_positions",
        ffi::quench6k_store_positions(i(src), im(pos3), i(start), n32(t), s.raw())
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_attention(
    s: &Stream,
    q: u64,
    qg: u64,
    ld: usize,
    kcache: u64,
    vcache: u64,
    sel: u64,
    start: u64,
    t: usize,
    fp8: bool,
    out: u64,
) -> Result<()> {
    launch!(
        "qsa_attention",
        ffi::quench6k_qsa_attention(
            f(q),
            f(qg),
            n32(ld),
            p(kcache),
            p(vcache),
            i(sel),
            i(start),
            n32(t),
            fp8 as i32,
            pm(out),
            s.raw()
        )
    )
}

pub fn moe_tile_rows() -> usize {
    unsafe { ffi::quench6k_moe_tile_rows() as usize }
}

pub fn moe_route(
    s: &Stream,
    logits: u64,
    ld: usize,
    t: usize,
    top_i: u64,
    top_w: u64,
) -> Result<()> {
    launch!(
        "moe_route",
        ffi::quench6k_moe_route(f(logits), n32(ld), n32(t), im(top_i), fm(top_w), s.raw())
    )
}

#[allow(clippy::too_many_arguments)]
/// Groups the routed pairs by expert into tiles of `tile_rows` rows ([`moe_tile_rows`] for the BF16
/// expert GEMM, [`fp4_tile_rows`] for the FP4 one).
#[allow(clippy::too_many_arguments)]
pub fn moe_plan(
    s: &Stream,
    top_i: u64,
    t: usize,
    counts: u64,
    cursor: u64,
    offsets: u64,
    tile_expert: u64,
    tile_row: u64,
    num_tiles: u64,
    pair_row: u64,
    tile_rows: usize,
) -> Result<()> {
    launch!(
        "moe_plan",
        ffi::quench6k_moe_plan(
            i(top_i),
            n32(t),
            im(counts),
            im(cursor),
            im(offsets),
            im(tile_expert),
            im(tile_row),
            im(num_tiles),
            im(pair_row),
            n32(tile_rows),
            s.raw()
        )
    )
}

pub fn moe_gather(s: &Stream, m: u64, pair_row: u64, t: usize, xs: u64) -> Result<()> {
    launch!(
        "moe_gather",
        ffi::quench6k_moe_gather(p(m), i(pair_row), n32(t), pm(xs), s.raw())
    )
}

#[allow(clippy::too_many_arguments)]
/// NVFP4-quantized activation rows in one buffer: codes U8 [rows, K/2], block scales U8 [rows, K/16],
/// row scales F32 [rows] (see `fp4_quant_rows`). Returns (codes, scales, row scales) addresses.
pub fn fp4_rows_layout(base: u64, rows: usize, k: usize) -> (u64, u64, u64) {
    let codes = base;
    let scales = codes + (rows * k / 2) as u64;
    let rscale = (scales + (rows * k / 16) as u64).div_ceil(256) * 256;
    (codes, scales, rscale)
}

/// Bytes of an `fp4_rows_layout` buffer.
pub fn fp4_rows_bytes(rows: usize, k: usize) -> usize {
    (rows * k / 2 + rows * k / 16).div_ceil(256) * 256 + rows * 4
}

pub fn fp4_tile_rows() -> usize {
    unsafe { ffi::quench6k_fp4_tile_rows() as usize }
}

/// Quantizes BF16 rows [rows, k] to NVFP4 into an `fp4_rows_layout` buffer at `out`.
pub fn fp4_quant_rows(s: &Stream, x: u64, rows: usize, k: usize, out: u64) -> Result<()> {
    let (c, sc, r) = fp4_rows_layout(out, rows, k);
    launch!(
        "fp4_quant_rows",
        ffi::quench6k_fp4_quant_rows(
            p(x),
            n32(rows),
            n32(k),
            c as *mut u8,
            sc as *mut u8,
            fm(r),
            s.raw()
        )
    )
}

/// Gathers quantized token rows (`t` tokens at `src`) into routed-pair order (t * topk rows at `dst`).
pub fn fp4_gather(s: &Stream, src: u64, t: usize, k: usize, topk: usize, pair_row: u64, dst: u64) -> Result<()> {
    let (c, sc, r) = fp4_rows_layout(src, t, k);
    let (gc, gsc, gr) = fp4_rows_layout(dst, t * topk, k);
    launch!(
        "fp4_gather",
        ffi::quench6k_fp4_gather(
            c as *const u8,
            sc as *const u8,
            f(r),
            i(pair_row),
            n32(t),
            n32(k),
            n32(topk),
            gc as *mut u8,
            gsc as *mut u8,
            fm(gr),
            s.raw()
        )
    )
}

/// W4A4 grouped expert GEMM over quantized rows (`rows` of them in an `fp4_rows_layout` buffer at `a`).
#[allow(clippy::too_many_arguments)]
pub fn moe_fp4_gemm(
    s: &Stream,
    a: u64,
    rows: usize,
    w_ptr: u64,
    s_ptr: u64,
    ws2: u64,
    offsets: u64,
    tile_expert: u64,
    tile_row: u64,
    num_tiles: u64,
    max_tiles: usize,
    y: u64,
    n: usize,
    k: usize,
) -> Result<()> {
    moe_fp4_gemm_out(
        s,
        a,
        rows,
        w_ptr,
        s_ptr,
        ws2,
        offsets,
        tile_expert,
        tile_row,
        num_tiles,
        max_tiles,
        y,
        n,
        k,
        false,
    )
}

/// [`moe_fp4_gemm`] with an FP32 (`bf16_out` false) or BF16 output.
#[allow(clippy::too_many_arguments)]
pub fn moe_fp4_gemm_out(
    s: &Stream,
    a: u64,
    rows: usize,
    w_ptr: u64,
    s_ptr: u64,
    ws2: u64,
    offsets: u64,
    tile_expert: u64,
    tile_row: u64,
    num_tiles: u64,
    max_tiles: usize,
    y: u64,
    n: usize,
    k: usize,
    bf16_out: bool,
) -> Result<()> {
    let (c, sc, r) = fp4_rows_layout(a, rows, k);
    launch!(
        "moe_fp4_gemm",
        ffi::quench6k_moe_fp4_gemm(
            c as *const u8,
            sc as *const u8,
            f(r),
            w_ptr as *const u64,
            s_ptr as *const u64,
            f(ws2),
            i(offsets),
            i(tile_expert),
            i(tile_row),
            i(num_tiles),
            n32(max_tiles),
            pm(y),
            n32(n),
            n32(k),
            bf16_out as i32,
            s.raw()
        )
    )
}

/// W4A4 gate and up projections with SwiGLU in one grouped GEMM: act BF16 [rows, n] =
/// silu(gate) * up, as [`moe_fp4_gemm`] twice followed by [`swiglu`].
#[allow(clippy::too_many_arguments)]
pub fn moe_fp4_gate_up(
    s: &Stream,
    a: u64,
    rows: usize,
    gate: (u64, u64, u64),
    up: (u64, u64, u64),
    offsets: u64,
    tile_expert: u64,
    tile_row: u64,
    num_tiles: u64,
    max_tiles: usize,
    act: u64,
    n: usize,
    k: usize,
) -> Result<()> {
    let (c, sc, r) = fp4_rows_layout(a, rows, k);
    launch!(
        "moe_fp4_gate_up",
        ffi::quench6k_moe_fp4_gate_up(
            c as *const u8,
            sc as *const u8,
            f(r),
            gate.0 as *const u64,
            gate.1 as *const u64,
            f(gate.2),
            up.0 as *const u64,
            up.1 as *const u64,
            f(up.2),
            i(offsets),
            i(tile_expert),
            i(tile_row),
            i(num_tiles),
            n32(max_tiles),
            pm(act),
            n32(n),
            n32(k),
            s.raw()
        )
    )
}

pub fn moe_nvfp4_gemm(
    s: &Stream,
    xs: u64,
    w_ptr: u64,
    s_ptr: u64,
    ws2: u64,
    offsets: u64,
    tile_expert: u64,
    tile_row: u64,
    num_tiles: u64,
    max_tiles: usize,
    y: u64,
    n: usize,
    k: usize,
) -> Result<()> {
    launch!(
        "moe_nvfp4_gemm",
        ffi::quench6k_moe_nvfp4_gemm(
            p(xs),
            w_ptr as *const u64,
            s_ptr as *const u64,
            f(ws2),
            i(offsets),
            i(tile_expert),
            i(tile_row),
            i(num_tiles),
            n32(max_tiles),
            fm(y),
            n32(n),
            n32(k),
            s.raw()
        )
    )
}

/// act[r, i] = bf16(silu(gate[r·ld + i]) · up[r·ld + i]) for `rows` rows of `width`.
pub fn swiglu(
    s: &Stream,
    gate: u64,
    up: u64,
    ld: usize,
    width: usize,
    act: u64,
    rows: usize,
) -> Result<()> {
    launch!(
        "swiglu",
        ffi::quench6k_swiglu(
            f(gate),
            f(up),
            n32(ld),
            n32(width),
            pm(act),
            rows * width,
            s.raw()
        )
    )
}

#[allow(clippy::too_many_arguments)]
/// [`moe_combine`] with BF16 expert outputs.
#[allow(clippy::too_many_arguments)]
pub fn moe_combine_bf16(
    s: &Stream,
    yd: u64,
    pair_row: u64,
    top_w: u64,
    sg: u64,
    ld_sg: usize,
    sh: u64,
    y: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "moe_combine_bf16",
        ffi::quench6k_moe_combine_bf16(
            p(yd),
            i(pair_row),
            f(top_w),
            f(sg),
            n32(ld_sg),
            f(sh),
            fm(y),
            n32(t),
            s.raw()
        )
    )
}

pub fn moe_combine(
    s: &Stream,
    yd: u64,
    pair_row: u64,
    top_w: u64,
    sg: u64,
    ld_sg: usize,
    sh: u64,
    y: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "moe_combine",
        ffi::quench6k_moe_combine(
            f(yd),
            i(pair_row),
            f(top_w),
            f(sg),
            n32(ld_sg),
            f(sh),
            fm(y),
            n32(t),
            s.raw()
        )
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ple_gate(
    s: &Stream,
    kp: u64,
    h: u64,
    v: u64,
    wk: u64,
    wq: u64,
    wc: u64,
    gv: u64,
    xn: u64,
    t: usize,
) -> Result<()> {
    launch!(
        "ple_gate",
        ffi::quench6k_ple_gate(
            f(kp),
            f(h),
            f(v),
            p(wk),
            p(wq),
            p(wc),
            fm(gv),
            fm(xn),
            n32(t),
            s.raw()
        )
    )
}

/// Speculative-decoding records for a recurrent kernel: (records, control word {replay count, parity}),
/// and whether this step defers its own commit.
#[derive(Clone, Copy)]
pub struct Deferral {
    pub rec: u64,
    pub ctl: u64,
    pub defer: bool,
}

fn deferral(d: Option<Deferral>) -> (*mut f32, *const i32, i32) {
    match d {
        Some(d) => (d.rec as *mut f32, d.ctl as *const i32, d.defer as i32),
        None => (std::ptr::null_mut(), std::ptr::null(), 0),
    }
}

pub fn gdn_record_floats() -> usize {
    unsafe { ffi::quench6k_gdn_record_floats() }
}

pub fn ple_record_floats() -> usize {
    unsafe { ffi::quench6k_ple_record_floats() }
}

#[allow(clippy::too_many_arguments)]
pub fn ple_conv(
    s: &Stream,
    gv: u64,
    xn: u64,
    w: u64,
    state: u64,
    h: u64,
    t: usize,
    spec: Option<Deferral>,
) -> Result<()> {
    let (rec, ctl, defer) = deferral(spec);
    launch!(
        "ple_conv",
        ffi::quench6k_ple_conv(
            f(gv),
            f(xn),
            p(w),
            fm(state),
            fm(h),
            n32(t),
            rec,
            ctl,
            defer,
            s.raw()
        )
    )
}

pub fn moe_active(s: &Stream, counts: u64, active: u64, num_active: u64) -> Result<()> {
    launch!(
        "moe_active",
        ffi::quench6k_moe_active(i(counts), im(active), im(num_active), s.raw())
    )
}

pub fn moe_small_tokens() -> usize {
    unsafe { ffi::quench6k_moe_small_tokens() as usize }
}

/// Routing and expert grouping for at most [`moe_small_tokens`] tokens, in one kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_route_small(
    s: &Stream,
    logits: u64,
    ld: usize,
    t: usize,
    top_i: u64,
    top_w: u64,
    offsets: u64,
    pair_row: u64,
    row_token: u64,
    active: u64,
    num_active: u64,
) -> Result<()> {
    launch!(
        "moe_route_small",
        ffi::quench6k_moe_route_small(
            f(logits),
            n32(ld),
            n32(t),
            im(top_i),
            fm(top_w),
            im(offsets),
            im(pair_row),
            im(row_token),
            im(active),
            im(num_active),
            s.raw()
        )
    )
}

/// Expert gate and up GEMVs with the SwiGLU epilogue (W4A16, small batches).
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_small(
    s: &Stream,
    m: u64,
    row_token: u64,
    gate: (u64, u64, u64),
    up: (u64, u64, u64),
    offsets: u64,
    active: u64,
    num_active: u64,
    max_active: usize,
    t: usize,
    act: u64,
) -> Result<()> {
    launch!(
        "moe_gate_up_small",
        ffi::quench6k_moe_gate_up_small(
            p(m),
            i(row_token),
            gate.0 as *const u64,
            gate.1 as *const u64,
            f(gate.2),
            up.0 as *const u64,
            up.1 as *const u64,
            f(up.2),
            i(offsets),
            i(active),
            i(num_active),
            n32(max_active),
            n32(t),
            pm(act),
            s.raw()
        )
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_down_small(
    s: &Stream,
    act: u64,
    down: (u64, u64, u64),
    offsets: u64,
    active: u64,
    num_active: u64,
    max_active: usize,
    t: usize,
    yd: u64,
) -> Result<()> {
    launch!(
        "moe_down_small",
        ffi::quench6k_moe_down_small(
            p(act),
            down.0 as *const u64,
            down.1 as *const u64,
            f(down.2),
            i(offsets),
            i(active),
            i(num_active),
            n32(max_active),
            n32(t),
            fm(yd),
            s.raw()
        )
    )
}

pub fn qsa_split_floats(t: usize) -> usize {
    unsafe { ffi::quench6k_qsa_split_floats(t as i32) }
}

/// Key-split attention for small batches; `part` holds [`qsa_split_floats`]`(t)` floats.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_split(
    s: &Stream,
    q: u64,
    qg: u64,
    ld: usize,
    kcache: u64,
    vcache: u64,
    sel: u64,
    start: u64,
    t: usize,
    fp8: bool,
    part: u64,
    out: u64,
) -> Result<()> {
    launch!(
        "qsa_attention_split",
        ffi::quench6k_qsa_attention_split(
            f(q),
            f(qg),
            n32(ld),
            p(kcache),
            p(vcache),
            i(sel),
            i(start),
            n32(t),
            fp8 as i32,
            fm(part),
            pm(out),
            s.raw()
        )
    )
}

/// Zeroed u32 words the small-batch GDN kernel needs after the conv history [3, 10240] FP32.
pub fn gdn_conv_tickets() -> usize {
    unsafe { ffi::quench6k_gdn_conv_tickets() }
}

/// Fused small-batch GDN: conv, gating, delta rule and gated norm in one kernel (one block per value head).
#[allow(clippy::too_many_arguments)]
pub fn gdn_fused_small(
    s: &Stream,
    proj: u64,
    ld: usize,
    t: usize,
    conv_w: u64,
    conv_state: u64,
    state: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    z_col: usize,
    a_col: usize,
    b_col: usize,
    y: u64,
    spec: Option<Deferral>,
) -> Result<()> {
    let (rec, ctl, defer) = deferral(spec);
    launch!(
        "gdn_fused_small",
        ffi::quench6k_gdn_fused_small(
            f(proj),
            n32(ld),
            n32(t),
            p(conv_w),
            fm(conv_state),
            fm(state),
            p(a_log),
            p(dt_bias),
            p(norm_w),
            n32(z_col),
            n32(a_col),
            n32(b_col),
            pm(y),
            rec,
            ctl,
            defer,
            s.raw()
        )
    )
}

pub fn argmax_scratch(rows: usize, n: usize) -> usize {
    unsafe { ffi::quench6k_argmax_scratch(rows as i32, n as i32) }
}

/// Row-wise argmax (ties: lower index); `scratch` holds [`argmax_scratch`] bytes.
pub fn argmax(
    s: &Stream,
    x: u64,
    rows: usize,
    n: usize,
    ld: usize,
    scratch: u64,
    out: u64,
) -> Result<()> {
    launch!(
        "argmax",
        ffi::quench6k_argmax(f(x), n32(rows), n32(n), ld, pm(scratch), im(out), s.raw())
    )
}

pub fn hc_small_scratch_floats(t: usize) -> usize {
    unsafe { ffi::quench6k_hc_small_scratch_floats(t as i32) }
}

/// Weight of one projection for kernels that take raw pointers: (format, codes, scales).
pub type Weight = (WeightFormat, u64, u64);

/// One cooperative kernel for a whole HyperConnection on <= 16 tokens: applies the pending residual
/// update `h += y · inj_prev` (when `y` is non-zero), projects through the norm-folded down/injection
/// weights, and writes the block input `m` and, when `inject` is given, the new injection weights.
#[allow(clippy::too_many_arguments)]
pub fn hc_small(
    s: &Stream,
    h: u64,
    t: usize,
    y: u64,
    inj_prev: u64,
    down: Weight,
    inject: Option<Weight>,
    up: Weight,
    g: u64,
    scratch: u64,
    z: u64,
    r: u64,
    inj: u64,
    m: u64,
) -> Result<()> {
    anyhow::ensure!(
        down.0 == up.0 && inject.is_none_or(|w| w.0 == down.0),
        "hc_small needs one weight format"
    );
    let (wi, si, inj) = match inject {
        Some(w) => (p(w.1), f(w.2), fm(inj)),
        None => (std::ptr::null(), std::ptr::null(), std::ptr::null_mut()),
    };
    let y = if y == 0 { std::ptr::null() } else { f(y) };
    launch!(
        "hc_small",
        ffi::quench6k_hc_small(
            down.0 as i32,
            fm(h),
            n32(t),
            y,
            f(inj_prev),
            p(down.1),
            f(down.2),
            wi,
            si,
            p(up.1),
            f(up.2),
            p(g),
            fm(scratch),
            pm(z),
            fm(r),
            inj,
            pm(m),
            s.raw()
        )
    )
}

/// Small batches: shared-expert down projection over swiglu(gate, up) taken from the fused MoE
/// projection rows `proj` (row stride `ld`), plus the weighted routed outputs: the MoE block output y.
#[allow(clippy::too_many_arguments)]
pub fn moe_shared_combine(
    s: &Stream,
    proj: u64,
    ld: usize,
    cols: [usize; 3],
    t: usize,
    down: Weight,
    yd: u64,
    pair_row: u64,
    top_w: u64,
    y: u64,
) -> Result<()> {
    launch!(
        "moe_shared_combine",
        ffi::quench6k_moe_shared_combine(
            down.0 as i32,
            f(proj),
            n32(ld),
            n32(cols[0]),
            n32(cols[1]),
            n32(cols[2]),
            n32(t),
            p(down.1),
            opt_f(down.2),
            f(yd),
            i(pair_row),
            f(top_w),
            fm(y),
            s.raw()
        )
    )
}

/// Single-token MoE experts with routing fused into the gate/up kernel (see the kernel). Tables are
/// (codes, scales, weight_scale_2) device arrays over the 512 experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_t1(
    s: &Stream,
    m: u64,
    logits: u64,
    gate: (u64, u64, u64),
    up: (u64, u64, u64),
    down: (u64, u64, u64),
    top_i: u64,
    top_w: u64,
    pair_row: u64,
    act: u64,
    yd: u64,
) -> Result<()> {
    let t = |a: u64| a as *const u64;
    launch!(
        "moe_experts_t1",
        ffi::quench6k_moe_experts_t1(
            p(m),
            f(logits),
            t(gate.0),
            t(gate.1),
            f(gate.2),
            t(up.0),
            t(up.1),
            f(up.2),
            t(down.0),
            t(down.1),
            f(down.2),
            im(top_i),
            fm(top_w),
            im(pair_row),
            pm(act),
            fm(yd),
            s.raw()
        )
    )
}

/// [`moe_experts_t1`] in two halves (routing and gate/up into `act`, then down into `yd`), so the
/// activations can be edited between them.
#[allow(clippy::too_many_arguments)]
pub fn moe_t1_gate_up(
    s: &Stream,
    m: u64,
    logits: u64,
    gate: (u64, u64, u64),
    up: (u64, u64, u64),
    top_i: u64,
    top_w: u64,
    pair_row: u64,
    act: u64,
) -> Result<()> {
    let t = |a: u64| a as *const u64;
    launch!(
        "moe_t1_gate_up",
        ffi::quench6k_moe_t1_gate_up(
            p(m),
            f(logits),
            t(gate.0),
            t(gate.1),
            f(gate.2),
            t(up.0),
            t(up.1),
            f(up.2),
            im(top_i),
            fm(top_w),
            im(pair_row),
            pm(act),
            s.raw()
        )
    )
}

pub fn moe_t1_down(
    s: &Stream,
    act: u64,
    down: (u64, u64, u64),
    top_i: u64,
    yd: u64,
    logits: u64,
) -> Result<()> {
    let t = |a: u64| a as *const u64;
    launch!(
        "moe_t1_down",
        ffi::quench6k_moe_t1_down(
            p(act),
            t(down.0),
            t(down.1),
            f(down.2),
            i(top_i),
            fm(yd),
            f(logits),
            s.raw()
        )
    )
}

/// Atlas recording of expert activations (BF16 rows of 640): per (pair, unit) of expert `e`,
/// `sum[e, unit] += |act|` and `top[e, unit]` = max of (|act| bits << 32 | negative << 31 | token);
/// `counts[e] += 1` per pair (`counts` may be 0). With `top_i`, pair `p` is token `token0 + p / 10`
/// at row `pair_row[p]`; with `top_i == 0`, row `p` is token `token0 + p` of the shared expert.
#[allow(clippy::too_many_arguments)]
pub fn atlas_record(
    s: &Stream,
    act: u64,
    top_i: u64,
    pair_row: u64,
    pairs: usize,
    token0: usize,
    sum: u64,
    top: u64,
    counts: u64,
) -> Result<()> {
    launch!(
        "atlas_record",
        ffi::quench6k_atlas_record(
            p(act),
            i(top_i),
            i(pair_row),
            n32(pairs),
            n32(token0),
            fm(sum),
            top as *mut u64,
            counts as *mut u32,
            s.raw()
        )
    )
}

/// Columns of routed experts' NVFP4 down projections: `out[p]` (F32 [2560]) = `scale2[e] * W_e[:, unit]`
/// for `e = experts[p]`, `unit = units[p]` (I32 arrays of `count`).
pub fn nvfp4_columns(
    s: &Stream,
    down: (u64, u64, u64),
    experts: u64,
    units: u64,
    count: usize,
    out: u64,
) -> Result<()> {
    let t = |a: u64| a as *const u64;
    launch!(
        "nvfp4_columns",
        ffi::quench6k_nvfp4_columns(
            t(down.0),
            t(down.1),
            f(down.2),
            i(experts),
            i(units),
            n32(count),
            fm(out),
            s.raw()
        )
    )
}

/// Neuron edits on expert activations (BF16 rows of 640): `act[row, unit] = act * scale + add` for
/// each edit `k` (arrays of `n` at `edits`: experts I32, units I32, scale F32, add F32) whose expert is
/// routed for `pair` (row `pair_row[pair]`); with `top_i == 0`, on rows 0..pairs (the shared expert).
pub fn edit_act(
    s: &Stream,
    act: u64,
    top_i: u64,
    pair_row: u64,
    pairs: usize,
    edits: u64,
    n: usize,
) -> Result<()> {
    let at = |k: u64| edits + k * 4 * n as u64;
    launch!(
        "edit_act",
        ffi::quench6k_edit_act(
            pm(act),
            i(top_i),
            i(pair_row),
            n32(pairs),
            i(at(0)),
            i(at(1)),
            f(at(2)),
            f(at(3)),
            n32(n),
            s.raw()
        )
    )
}

/// Router edits: `logits[r, experts[k]] += bias[k]` for `t` rows of stride `ld` (arrays of `n` at
/// `edits`: experts I32, bias F32).
pub fn router_bias(
    s: &Stream,
    logits: u64,
    ld: usize,
    t: usize,
    edits: u64,
    n: usize,
) -> Result<()> {
    launch!(
        "router_bias",
        ffi::quench6k_router_bias(
            fm(logits),
            n32(ld),
            n32(t),
            i(edits),
            f(edits + 4 * n as u64),
            n32(n),
            s.raw()
        )
    )
}

/// Per-neuron readouts of routed experts: `out[p, j] = scale2[e] * down_e[:, j] . r[p]` for expert
/// `e = experts[p]` (`down`: the (codes, scales, weight_scale_2) tables; `r`: F32 [pairs, 2560]; `out`:
/// F32 [pairs, 640]).
pub fn nvfp4_column_dots(
    s: &Stream,
    down: (u64, u64, u64),
    experts: u64,
    pairs: usize,
    r: u64,
    out: u64,
) -> Result<()> {
    let t = |a: u64| a as *const u64;
    launch!(
        "nvfp4_column_dots",
        ffi::quench6k_nvfp4_column_dots(
            t(down.0),
            t(down.1),
            f(down.2),
            i(experts),
            n32(pairs),
            f(r),
            fm(out),
            s.raw()
        )
    )
}

/// NVFP4-quantizes `count` consecutive BF16 matrices of `n` x `k` (checkpoint layout: codes, FP8 block
/// scales per 16, FP32 global scale per matrix). `amax` is scratch for `count` u32.
#[allow(clippy::too_many_arguments)]
pub fn quantize_nvfp4(
    s: &Stream,
    w: u64,
    count: usize,
    n: usize,
    k: usize,
    codes: u64,
    scales: u64,
    scale2: u64,
    amax: u64,
) -> Result<()> {
    launch!(
        "quantize_nvfp4",
        ffi::quench6k_quantize_nvfp4(
            p(w),
            n32(count),
            n32(n),
            n32(k),
            pm(codes),
            pm(scales),
            fm(scale2),
            amax as *mut u32,
            s.raw()
        )
    )
}

/// out[r] = bf16(rms(x[r, :2560]) · (1 + w)) for `rows` rows of FP32 at stride `ldx`.
pub fn rmsnorm_rows(s: &Stream, x: u64, ldx: usize, w: u64, out: u64, rows: usize) -> Result<()> {
    launch!(
        "rmsnorm_rows",
        ffi::quench6k_rmsnorm_rows(f(x), n32(ldx), p(w), pm(out), n32(rows), s.raw())
    )
}

/// Layout of the speculative round control buffer: (max drafts, draft offset, greedy offset, ints).
pub fn spec_layout() -> (usize, usize, usize, usize) {
    unsafe {
        (
            ffi::quench6k_spec_layout(0) as usize,
            ffi::quench6k_spec_layout(1) as usize,
            ffi::quench6k_spec_layout(2) as usize,
            ffi::quench6k_spec_layout(3) as usize,
        )
    }
}

/// Builds MTP step `j`'s step block from the round control buffer (`c` catch-up tokens at step 0).
#[allow(clippy::too_many_arguments)]
pub fn spec_mtp_header(
    s: &Stream,
    rc: u64,
    hdr: u64,
    tokens_off: usize,
    pos_off: usize,
    j: usize,
    c: usize,
) -> Result<()> {
    launch!(
        "spec_mtp_header",
        ffi::quench6k_spec_mtp_header(
            i(rc),
            im(hdr),
            n32(tokens_off),
            n32(pos_off),
            n32(j),
            n32(c),
            s.raw()
        )
    )
}

/// Bytes of a penalty state: repetition f32, presence f32, history size i32, pad.
pub fn penalty_state_bytes() -> usize {
    unsafe { ffi::quench6k_penalty_state_bytes() as usize }
}

/// Adds tokens to a penalty history (state `st`, flags u32 [vocab], list i32 [vocab]) with flag
/// `bits` (1: prompt, 3: output): `ids[0 .. n)`, or `ids[0 .. *n_ptr)` when `n_ptr` is set.
#[allow(clippy::too_many_arguments)]
pub fn penalty_mark(
    s: &Stream,
    st: u64,
    flags: u64,
    list: u64,
    ids: u64,
    n: usize,
    n_ptr: u64,
    bits: u32,
) -> Result<()> {
    launch!(
        "penalty_mark",
        ffi::quench6k_penalty_mark(
            pm(st),
            flags as *mut u32,
            im(list),
            i(ids),
            n32(n),
            i(n_ptr),
            bits,
            s.raw()
        )
    )
}

/// Applies the repetition and presence penalties of a history to `rows` logits rows (stride `ld`).
/// With a round control buffer `rc`, the rows are a speculative verification (see the kernel); else
/// `rows` must be 1.
#[allow(clippy::too_many_arguments)]
pub fn penalty_apply(
    s: &Stream,
    logits: u64,
    rows: usize,
    ld: usize,
    st: u64,
    flags: u64,
    list: u64,
    rc: u64,
) -> Result<()> {
    launch!(
        "penalty_apply",
        ffi::quench6k_penalty_apply(
            fm(logits),
            n32(rows),
            n32(ld),
            p(st),
            flags as *const u32,
            i(list),
            i(rc),
            s.raw()
        )
    )
}

/// Accepts a verification of `n` drafts (see the kernel) and updates the round and control words.
pub fn spec_accept(s: &Stream, rc: u64, ctl: u64, n: usize) -> Result<()> {
    launch!(
        "spec_accept",
        ffi::quench6k_spec_accept(im(rc), im(ctl), n32(n), s.raw())
    )
}

/// MXFP8 (E4M3, power-of-two scale per 32) quantize-dequantize of BF16 rows in place (experiments).
pub fn fake_mxfp8(s: &Stream, x: u64, rows: usize, cols: usize, ld: usize) -> Result<()> {
    launch!(
        "fake_mxfp8",
        ffi::quench6k_fake_mxfp8(
            x as *mut std::ffi::c_void,
            n32(rows),
            n32(cols),
            n32(ld),
            s.raw()
        )
    )
}

/// NVFP4 quantize-dequantize of BF16 activations in place (experiments): per-row scale, per-16 E4M3
/// block scale chosen by least squared error.
/// Symmetric `bits`-bit integer quantize-dequantize of BF16 rows in place, one scale per `group` (experiments).
pub fn fake_int(
    s: &Stream,
    x: u64,
    rows: usize,
    cols: usize,
    group: usize,
    bits: usize,
) -> Result<()> {
    launch!(
        "fake_int",
        ffi::quench6k_fake_int(
            x as *mut std::ffi::c_void,
            n32(rows),
            n32(cols),
            n32(group),
            n32(bits),
            s.raw()
        )
    )
}

pub fn fake_fp4_act(s: &Stream, x: u64, rows: usize, cols: usize) -> Result<()> {
    launch!(
        "fake_fp4_act",
        ffi::quench6k_fake_fp4_act(x as *mut std::ffi::c_void, n32(rows), n32(cols), s.raw())
    )
}

/// Sampled verification of `n` drafts from rows 0 ..= n of sorted top-`k_list` (ids, logits): writes
/// the per-row tokens that `spec_accept` then accepts (see the kernel). `params`: the sampling
/// parameters and generator state, [`SAMPLE_PARAMS_BYTES`] bytes.
/// `qs`: the round's sampled-draft distributions (one [`draft_q_bytes`] record per draft), or 0.
#[allow(clippy::too_many_arguments)]
pub fn spec_sample_rows(
    s: &Stream,
    ids: u64,
    vals: u64,
    k_list: usize,
    n: usize,
    rc: u64,
    params: u64,
    qs: u64,
) -> Result<()> {
    launch!(
        "spec_sample_rows",
        ffi::quench6k_spec_sample_rows(
            i(ids),
            f(vals),
            n32(k_list),
            n32(n),
            im(rc),
            params as *mut std::ffi::c_void,
            p(qs),
            s.raw()
        )
    )
}

/// Layout of the sampled-round parameters: temperature f32, top_p f32, k i32, draft flag i32, seed u64,
/// counter u64, min_p f32, pad.
pub const SAMPLE_PARAMS_BYTES: usize = 40;

/// y[n] = scale2 · W[n] · x for one BF16 token x of 2560, W NVFP4 [n, 2560] (codes, block scales, scale2).
pub fn nvfp4_dense_gemv(
    s: &Stream,
    x: u64,
    codes: u64,
    scales: u64,
    scale2: u64,
    y: u64,
    n: usize,
) -> Result<()> {
    launch!(
        "nvfp4_dense_gemv",
        ffi::quench6k_nvfp4_dense_gemv(
            p(x),
            p(codes),
            p(scales),
            f(scale2),
            fm(y),
            n32(n),
            s.raw()
        )
    )
}

pub fn draft_sketch_bytes(n: usize) -> usize {
    unsafe { ffi::quench6k_draft_sketch_bytes(n as i32) }
}

/// Words of the per-slice pick buffer for [`draft_head_argmax`].
pub fn draft_pick_words(n: usize) -> usize {
    2 * unsafe { ffi::quench6k_draft_slices(n as i32) } as usize
        * (1 + unsafe { ffi::quench6k_draft_picks() } as usize)
}

/// Bytes of one sampled draft's distribution record (see [`draft_head_argmax`]).
/// Round control words: (first committed token, committed token count) after `spec_accept`.
pub fn spec_commit_layout() -> (usize, usize) {
    unsafe {
        (
            ffi::quench6k_spec_layout(5) as usize,
            ffi::quench6k_spec_layout(6) as usize,
        )
    }
}

pub fn draft_q_bytes() -> usize {
    unsafe { ffi::quench6k_spec_layout(4) as usize }
}

pub fn build_draft_sketch(s: &Stream, w: u64, sketch: u64, n: usize) -> Result<()> {
    launch!(
        "build_draft_sketch",
        ffi::quench6k_build_draft_sketch(p(w), pm(sketch), n32(n), s.raw())
    )
}

/// Draft token of one BF16 hidden row: the sketch shortlists 8 candidates per 8192-row slice, the NVFP4
/// head rescores them, and the best goes to `out` (i32). `ys`: n floats; `pick`: [`draft_pick_words`].
#[allow(clippy::too_many_arguments)]
/// With sampling parameters `params` whose draft flag is set (see [`SAMPLE_PARAMS_BYTES`]), the draft is
/// drawn from the drafter's distribution instead, which is written to `q` ([`draft_q_bytes`]); 0: greedy.
#[allow(clippy::too_many_arguments)]
pub fn draft_head_argmax(
    s: &Stream,
    x: u64,
    sketch: u64,
    head: (u64, u64, u64),
    ys: u64,
    pick: u64,
    n: usize,
    out: u64,
    params: u64,
    q: u64,
) -> Result<()> {
    launch!(
        "draft_head_argmax",
        ffi::quench6k_draft_head_argmax(
            p(x),
            p(sketch),
            p(head.0),
            p(head.1),
            f(head.2),
            fm(ys),
            pm(pick),
            n32(n),
            im(out),
            pm(params),
            pm(q),
            s.raw()
        )
    )
}

pub fn steer_max_rank() -> usize {
    unsafe { ffi::quench6k_steer_max_rank() as usize }
}

/// Direction-removal steering of the residual h [t, 4, 2560] at `layer` (see kernels/steer.cu).
#[allow(clippy::too_many_arguments)]
pub fn steer(
    s: &Stream,
    h: u64,
    t: usize,
    directions: u64,
    ranks: u64,
    masks: u64,
    norm_preserve: bool,
    strength: u64,
    layer: usize,
) -> Result<()> {
    launch!(
        "steer",
        ffi::quench6k_steer(
            fm(h),
            n32(t),
            f(directions),
            i(ranks),
            i(masks),
            norm_preserve as i32,
            f(strength),
            n32(layer),
            s.raw()
        )
    )
}

/// Rank-1 adapter on an output projection: y[t] += scale * (a . x[t]) b, x [t, k] BF16 with row stride
/// `ldx`, y [t, 2560] FP32; `scale` is device f32 (see kernels/adapter.cu).
#[allow(clippy::too_many_arguments)]
pub fn adapter_rank1(
    s: &Stream,
    x: u64,
    ldx: usize,
    k: usize,
    t: usize,
    y: u64,
    a: u64,
    b: u64,
    scale: u64,
) -> Result<()> {
    launch!(
        "adapter_rank1",
        ffi::quench6k_adapter_rank1(
            p(x),
            n32(ldx),
            n32(k),
            n32(t),
            fm(y),
            f(a),
            f(b),
            f(scale),
            s.raw()
        )
    )
}

/// Projection adapter on a block's output: y[t] += scale * U (V^T y[t]), y [t, D] FP32, U and V [r, D]
/// FP32 (r <= 2), in segments of rows (`(rows, scale)`: up to 8; each scale is device f32; see
/// kernels/adapter.cu).
pub fn adapter_project(s: &Stream, y: u64, u: u64, v: u64, r: usize, segs: &[(usize, u64)]) -> Result<()> {
    let t: usize = segs.iter().map(|g| g.0).sum();
    let scales: Vec<*const f32> = segs.iter().map(|g| g.1 as *const f32).collect();
    let ends: Vec<i32> = segs
        .iter()
        .scan(0, |e, g| {
            *e += g.0 as i32;
            Some(*e)
        })
        .collect();
    launch!(
        "adapter_project",
        ffi::quench6k_adapter_project(
            fm(y),
            n32(t),
            f(u),
            f(v),
            n32(r),
            scales.as_ptr(),
            ends.as_ptr(),
            segs.len() as i32,
            s.raw()
        )
    )
}

/// Projection overlay on a residual writer's output, any width `d`: y[t] += scale * U (V^T (y[t] + y2[t])),
/// y and y2 [t, d] FP32 with row stride `ld` (`y2` 0: none; it is read, not written), U and V [r, d] FP32
/// (r <= 4), in segments of rows (`(rows, scale)`: up to 16; each scale is device f32, 0 writes nothing; see
/// kernels/projection.cu).
#[allow(clippy::too_many_arguments)]
pub fn project_rows(s: &Stream, y: u64, y2: u64, ld: usize, d: usize, u: u64, v: u64, r: usize, segs: &[(usize, u64)]) -> Result<()> {
    let t: usize = segs.iter().map(|g| g.0).sum();
    let scales: Vec<*const f32> = segs.iter().map(|g| g.1 as *const f32).collect();
    let ends: Vec<i32> = segs
        .iter()
        .scan(0, |e, g| {
            *e += g.0 as i32;
            Some(*e)
        })
        .collect();
    launch!(
        "project_rows",
        ffi::quench6k_project_rows(
            fm(y),
            f(y2),
            n32(ld),
            n32(d),
            n32(t),
            f(u),
            f(v),
            n32(r),
            scales.as_ptr(),
            ends.as_ptr(),
            segs.len() as i32,
            s.raw()
        )
    )
}

/// [`project_rows`] with each row's scale from device tables: row i takes `seq_scale[row_seq[i]]` (I32
/// [t] and F32 [sequences]), the form a CUDA graph can replay for any mix of sequences (0 writes nothing).
#[allow(clippy::too_many_arguments)]
pub fn project_rows_seq(s: &Stream, y: u64, y2: u64, ld: usize, d: usize, t: usize, u: u64, v: u64, r: usize, row_seq: u64, seq_scale: u64) -> Result<()> {
    launch!(
        "project_rows_seq",
        ffi::quench6k_project_rows_seq(
            fm(y),
            f(y2),
            n32(ld),
            n32(d),
            n32(t),
            f(u),
            f(v),
            n32(r),
            row_seq as *const i32,
            f(seq_scale),
            s.raw()
        )
    )
}

/// Vision activation epilogues (SPEC §14).
#[derive(Clone, Copy, Debug)]
pub enum VitAct {
    None = 0,
    GeluTanh = 1,
    GeluErf = 2,
}

/// out[t] = LayerNorm(x[t]) * w + b over `d` columns, BF16.
pub fn vit_layernorm(
    s: &Stream,
    x: u64,
    t: usize,
    d: usize,
    w: u64,
    b: u64,
    out: u64,
) -> Result<()> {
    check(
        unsafe {
            ffi::quench6k_vit_layernorm(
                x as *const f32,
                t as i32,
                d as i32,
                p(w),
                p(b),
                pm(out),
                s.raw(),
            )
        },
        "vit_layernorm",
    )
}

/// out[t, j] = act(y[t, j] + bias[j]) for y [t, n] FP32, BF16 out with row stride `ldo`.
#[allow(clippy::too_many_arguments)]
pub fn vit_bias_act(
    s: &Stream,
    y: u64,
    t: usize,
    n: usize,
    bias: u64,
    act: VitAct,
    out: u64,
    ldo: usize,
) -> Result<()> {
    check(
        unsafe {
            ffi::quench6k_vit_bias_act(
                y as *const f32,
                t as i32,
                n as i32,
                p(bias),
                act as i32,
                pm(out),
                ldo as i32,
                s.raw(),
            )
        },
        "vit_bias_act",
    )
}

/// h (+)= y + bias (+ extra), all [t, n] FP32 (`assign` overwrites h).
#[allow(clippy::too_many_arguments)]
pub fn vit_residual(
    s: &Stream,
    h: u64,
    y: u64,
    bias: u64,
    extra: u64,
    t: usize,
    n: usize,
    assign: bool,
) -> Result<()> {
    check(
        unsafe {
            ffi::quench6k_vit_residual(
                h as *mut f32,
                y as *const f32,
                p(bias),
                opt_f(extra),
                t as i32,
                n as i32,
                assign as i32,
                s.raw(),
            )
        },
        "vit_residual",
    )
}

/// Splits qkv [t, 3456] (+ bias) into q, k (2D RoPE applied) and v, FP32 [t, 16, 72] each.
#[allow(clippy::too_many_arguments)]
pub fn vit_qkv_rope(
    s: &Stream,
    qkv: u64,
    bias: u64,
    cos: u64,
    sin: u64,
    t: usize,
    q: u64,
    k: u64,
    v: u64,
) -> Result<()> {
    check(
        unsafe {
            ffi::quench6k_vit_qkv_rope(
                qkv as *const f32,
                p(bias),
                cos as *const f32,
                sin as *const f32,
                t as i32,
                q as *mut f32,
                k as *mut f32,
                v as *mut f32,
                s.raw(),
            )
        },
        "vit_qkv_rope",
    )
}

/// Bidirectional attention within segments of `seg` patches; BF16 out [t, 1152].
pub fn vit_attention(
    s: &Stream,
    q: u64,
    k: u64,
    v: u64,
    t: usize,
    seg: usize,
    out: u64,
) -> Result<()> {
    check(
        unsafe {
            ffi::quench6k_vit_attention(
                q as *const f32,
                k as *const f32,
                v as *const f32,
                t as i32,
                seg as i32,
                pm(out),
                s.raw(),
            )
        },
        "vit_attention",
    )
}

pub fn to_bf16(s: &Stream, x: u64, n: usize, out: u64) -> Result<()> {
    check(
        unsafe { ffi::quench6k_to_bf16(x as *const f32, n, pm(out), s.raw()) },
        "to_bf16",
    )
}

/// dst [n, ldd] <- src [n, k] BF16, zero columns past k.
pub fn pad_cols(s: &Stream, src: u64, n: usize, k: usize, dst: u64, ldd: usize) -> Result<()> {
    check(
        unsafe { ffi::quench6k_pad_cols(p(src), n as i32, k as i32, pm(dst), ldd as i32, s.raw()) },
        "pad_cols",
    )
}

/// Replaces `rows` embedded residual rows (h [rows, 4 x 2560] FP32) with BF16-rounded vision embeddings.
pub fn embed_rows(s: &Stream, emb: u64, rows: usize, h: u64) -> Result<()> {
    check(
        unsafe { ffi::quench6k_embed_rows(emb as *const f32, rows as i32, h as *mut f32, s.raw()) },
        "embed_rows",
    )
}

/// MXFP8 rows: x BF16 [rows, cols] (row stride `ld`) -> codes [rows, cols] and scale bytes [rows, cols / 32].
/// Also the weight conversion at load (ld = cols).
pub fn mxfp8_rows(
    s: &Stream,
    x: u64,
    rows: usize,
    cols: usize,
    ld: usize,
    codes: u64,
    scales: u64,
) -> Result<()> {
    launch!(
        "mxfp8_rows",
        ffi::quench6k_mxfp8_rows(
            p(x),
            n32(rows),
            n32(cols),
            n32(ld),
            codes as *mut u8,
            scales as *mut u8,
            s.raw()
        )
    )
}

/// Y [m, n] (row stride ldy, FP32) = MXFP8 A [m, k] . MXFP8 W [n, k]^T.
#[allow(clippy::too_many_arguments)]
pub fn gemm_mx8(
    s: &Stream,
    a: u64,
    a_scales: u64,
    w: u64,
    w_scales: u64,
    y: u64,
    ldy: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    launch!(
        "gemm_mx8",
        ffi::quench6k_gemm_mx8(
            a as *const u8,
            a_scales as *const u8,
            w as *const u8,
            w_scales as *const u8,
            fm(y),
            n32(ldy),
            n32(m),
            n32(n),
            n32(k),
            s.raw()
        )
    )
}

/// Bulk L2 prefetch of `n` device byte ranges (`ranges`: n (address, bytes) u64 pairs on the device).
pub fn l2_prefetch(s: &Stream, ranges: u64, n: usize) -> Result<()> {
    launch!(
        "l2_prefetch",
        ffi::quench6k_l2_prefetch(ranges as *const u64, n32(n), s.raw())
    )
}

/// Floats of the DFlash attention split partials.
pub fn dflash_attention_floats() -> usize {
    unsafe { ffi::quench6k_dflash_attention_floats() as usize }
}

fn opt_i(addr: u64) -> *const i32 {
    if addr == 0 {
        std::ptr::null()
    } else {
        addr as *const i32
    }
}

/// out[r, tap, :] (BF16 rows of 5 × 2560) = mean of the 4 residual streams of h[r] (FP32 [rows, 10240]).
pub fn dflash_tap(s: &Stream, h: u64, rows: usize, out: u64, tap: usize) -> Result<()> {
    launch!(
        "dflash_tap",
        ffi::quench6k_dflash_tap(f(h), n32(rows), pm(out), n32(tap), s.raw())
    )
}

/// Qwen3 RMSNorm (weight w): out[r] (BF16, stride `ldo`) of FP32 rows x[r] (stride `ldx`), 2560 wide.
pub fn dflash_rmsnorm(
    s: &Stream,
    x: u64,
    ldx: usize,
    w: u64,
    out: u64,
    ldo: usize,
    rows: usize,
) -> Result<()> {
    launch!(
        "dflash_rmsnorm",
        ffi::quench6k_dflash_rmsnorm(f(x), n32(ldx), p(w), pm(out), n32(ldo), n32(rows), s.raw())
    )
}

/// FP32 embeddings of the 8 block tokens of the drafter header `hdr`.
pub fn dflash_embed(s: &Stream, hdr: u64, table: u64, h: u64) -> Result<()> {
    launch!(
        "dflash_embed",
        ffi::quench6k_dflash_embed(i(hdr), p(table), fm(h), s.raw())
    )
}

/// Drafter header of a step with `c` context rows, from the round control's position and next token.
pub fn dflash_header(s: &Stream, p_: u64, x: u64, c: usize, hdr: u64, mask: i32) -> Result<()> {
    launch!(
        "dflash_header",
        ffi::quench6k_dflash_header(i(p_), i(x), n32(c), im(hdr), mask, s.raw())
    )
}

/// Two-tap dynamic convolution of the 8 block rows: BF16 `x` into BF16 `y`, or FP32 `x` added to FP32 `y`.
#[allow(clippy::too_many_arguments)]
pub fn dflash_conv(
    s: &Stream,
    x: u64,
    x_bf16: bool,
    dyn_: u64,
    ld_dyn: usize,
    base: u64,
    y: u64,
    add: bool,
) -> Result<()> {
    launch!(
        "dflash_conv",
        ffi::quench6k_dflash_conv(
            p(x),
            x_bf16 as i32,
            f(dyn_),
            n32(ld_dyn),
            p(base),
            pm(y),
            add as i32,
            s.raw()
        )
    )
}

/// Head norms and RoPE of projected rows (see the kernel); `pos` (0: none) + `pos_add` + r is row r's position.
#[allow(clippy::too_many_arguments)]
pub fn dflash_qkv(
    s: &Stream,
    x: u64,
    ld: usize,
    offs: (usize, usize, usize),
    q_norm: u64,
    k_norm: u64,
    pos: u64,
    pos_add: usize,
    rows: usize,
    nq: usize,
    q: u64,
    kc: u64,
    vc: u64,
    ring: bool,
) -> Result<()> {
    launch!(
        "dflash_qkv",
        ffi::quench6k_dflash_qkv(
            f(x),
            n32(ld),
            n32(offs.0),
            n32(offs.1),
            n32(offs.2),
            p(q_norm),
            p(k_norm),
            opt_i(pos),
            n32(pos_add),
            n32(rows),
            n32(nq),
            fm(q),
            pm(kc),
            pm(vc),
            ring as i32,
            s.raw()
        )
    )
}

/// Block attention over the ring and the block keys; `part`: [`dflash_attention_floats`]; att BF16 [8, 4096].
#[allow(clippy::too_many_arguments)]
pub fn dflash_attention(
    s: &Stream,
    q: u64,
    rk: u64,
    rv: u64,
    bk: u64,
    bv: u64,
    hdr: u64,
    part: u64,
    att: u64,
) -> Result<()> {
    launch!(
        "dflash_attention",
        ffi::quench6k_dflash_attention(
            f(q),
            p(rk),
            p(rv),
            p(bk),
            p(bv),
            i(hdr),
            fm(part),
            pm(att),
            s.raw()
        )
    )
}

/// Candidate selector: 7 drafts to `drafts` (i32), their distributions to `qs` when sampling (`params`).
#[allow(clippy::too_many_arguments)]
pub fn dflash_select(
    s: &Stream,
    ids: u64,
    vals: u64,
    hp: u64,
    pred_cb: u64,
    succ_cb: u64,
    x: u64,
    drafts: u64,
    qs: u64,
    params: u64,
) -> Result<()> {
    launch!(
        "dflash_select",
        ffi::quench6k_dflash_select(
            i(ids),
            f(vals),
            f(hp),
            p(pred_cb),
            p(succ_cb),
            i(x),
            im(drafts),
            pm(qs),
            pm(params),
            s.raw()
        )
    )
}

/// [`fp4_quant_rows`] with a second term: the residual quantized at the same row scale, its codes and
/// block scales in `out2` (an `fp4_rows_layout` buffer whose row scales stay unused).
/// With `out3` (non-zero): a third term, the residual of the first two.
pub fn fp4_quant_rows2(s: &Stream, x: u64, rows: usize, k: usize, out: u64, out2: u64, out3: u64) -> Result<()> {
    let (c, sc, r) = fp4_rows_layout(out, rows, k);
    let (c2, sc2, _) = fp4_rows_layout(out2, rows, k);
    let (c3, sc3, _) = if out3 != 0 { fp4_rows_layout(out3, rows, k) } else { (0, 0, 0) };
    launch!(
        "fp4_quant_rows2",
        ffi::quench6k_fp4_quant_rows2(
            p(x),
            n32(rows),
            n32(k),
            c as *mut u8,
            sc as *mut u8,
            fm(r),
            c2 as *mut u8,
            sc2 as *mut u8,
            c3 as *mut u8,
            sc3 as *mut u8,
            s.raw()
        )
    )
}

/// [`fp4_gather`] of two-term rows (`src2` / `dst2`: the second terms).
#[allow(clippy::too_many_arguments)]
pub fn fp4_gather2(s: &Stream, src: u64, src2: u64, t: usize, k: usize, topk: usize, pair_row: u64, dst: u64, dst2: u64) -> Result<()> {
    let (c, sc, r) = fp4_rows_layout(src, t, k);
    let (c2, sc2, _) = fp4_rows_layout(src2, t, k);
    let (gc, gsc, gr) = fp4_rows_layout(dst, t * topk, k);
    let (gc2, gsc2, _) = fp4_rows_layout(dst2, t * topk, k);
    launch!(
        "fp4_gather2",
        ffi::quench6k_fp4_gather2(
            c as *const u8,
            sc as *const u8,
            f(r),
            c2 as *const u8,
            sc2 as *const u8,
            i(pair_row),
            n32(t),
            n32(k),
            n32(topk),
            gc as *mut u8,
            gsc as *mut u8,
            fm(gr),
            gc2 as *mut u8,
            gsc2 as *mut u8,
            s.raw()
        )
    )
}

/// [`moe_fp4_gemm`] with two- or three-term activations (`a2`, `a3`: the further terms of the `rows` rows
/// at `a`; `a3` 0 for two), F32 out.
#[allow(clippy::too_many_arguments)]
pub fn moe_fp4_gemm2(
    s: &Stream,
    a: u64,
    a2: u64,
    a3: u64,
    rows: usize,
    w_ptr: u64,
    s_ptr: u64,
    ws2: u64,
    offsets: u64,
    tile_expert: u64,
    tile_row: u64,
    num_tiles: u64,
    max_tiles: usize,
    y: u64,
    n: usize,
    k: usize,
) -> Result<()> {
    let (c, sc, r) = fp4_rows_layout(a, rows, k);
    let (c2, sc2, _) = fp4_rows_layout(a2, rows, k);
    let (c3, sc3, _) = if a3 != 0 { fp4_rows_layout(a3, rows, k) } else { (0, 0, 0) };
    launch!(
        "moe_fp4_gemm2",
        ffi::quench6k_moe_fp4_gemm2(
            c as *const u8,
            sc as *const u8,
            f(r),
            c2 as *const u8,
            sc2 as *const u8,
            c3 as *const u8,
            sc3 as *const u8,
            w_ptr as *const u64,
            s_ptr as *const u64,
            f(ws2),
            i(offsets),
            i(tile_expert),
            i(tile_row),
            i(num_tiles),
            n32(max_tiles),
            fm(y),
            n32(n),
            n32(k),
            s.raw()
        )
    )
}
