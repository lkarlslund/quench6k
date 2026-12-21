//! Launchers for the Muse Glimmer 1.5 vision kernels (`kernels/muse_vision.cu`): patch embedding plus the
//! bilinear position table, LayerNorm, q/k/v bias with 2D RoPE, segmented bidirectional attention (head 96, BF16
//! MMAs), the bias / GELU / residual epilogues, the 2 x 2 merge, the weightless RMSNorm of image rows and their
//! splice into the text model's residual. Pointers are raw device addresses; launches are asynchronous on the
//! stream and deterministic.

#![allow(clippy::too_many_arguments)]

use std::ffi::{c_int, c_void};

use anyhow::Result;

use crate::{Stream, check};

/// Width, heads, head dim, MLP width, blocks.
pub const VD: usize = 1536;
pub const VH: usize = 16;
pub const VHD: usize = 96;
pub const VFF: usize = 8960;
pub const LAYERS: usize = 50;
/// Rotated pairs per head (j, j + 48).
pub const ROT: usize = VHD / 2;
/// Query rows per attention work item.
pub const ATT_ROWS: usize = 64;

pub mod ffi {
    use super::*;
    use crate::ffi::{Error, Stream};

    unsafe extern "C" {
        pub fn quench6k_mv_embed_pos(y: *const f32, perm: *const i32, pi: *const c_void, pw: *const c_void, table: *const c_void, rows: c_int, out: *mut f32, st: Stream) -> Error;
        pub fn quench6k_mv_layernorm(x: *const f32, ldx: c_int, rows: c_int, n: c_int, w: *const f32, b: *const f32, eps: f32, out_f: *mut f32, ldf: c_int, out_b: *mut c_void, ldb: c_int, st: Stream) -> Error;
        pub fn quench6k_mv_qkv_rope(y: *const f32, bias: *const f32, cs: *const c_void, rows: c_int, out: *mut c_void, st: Stream) -> Error;
        pub fn quench6k_mv_attention(qkv: *const c_void, work: *const c_void, items: c_int, segs: *const c_void, out: *mut c_void, st: Stream) -> Error;
        pub fn quench6k_mv_bias_residual(x: *mut f32, y: *const f32, ldy: c_int, bias: *const f32, rows: c_int, st: Stream) -> Error;
        pub fn quench6k_mv_bias_gelu(y: *const f32, ldy: c_int, bias: *const f32, rows: c_int, n: c_int, out: *mut c_void, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_mv_shuffle(h: *const f32, src: *const i32, tokens: c_int, out: *mut c_void, st: Stream) -> Error;
        pub fn quench6k_mv_rms_rows(x: *const f32, rows: c_int, n: c_int, eps: f32, out: *mut f32, st: Stream) -> Error;
        pub fn quench6k_mv_splice(h: *mut f32, rows: c_int, d: c_int, tokens: *const i32, img: *const f32, st: Stream) -> Error;
    }
}

fn f(a: u64) -> *const f32 {
    a as *const f32
}
fn fm(a: u64) -> *mut f32 {
    a as *mut f32
}
fn p(a: u64) -> *const c_void {
    a as *const c_void
}
fn pm(a: u64) -> *mut c_void {
    a as *mut c_void
}
fn n(v: usize) -> c_int {
    v as c_int
}

macro_rules! go {
    ($name:literal, $call:expr) => {
        check(unsafe { $call }, $name)
    };
}

/// out [rows, VD] (window order) = y[perm[w]] + the position embedding of patch perm[w]: sum over k < 4 of
/// pw[i].k x table[pi[i].k] (pi: i32 x 4, pw: f32 x 4 per patch in grid order; table BF16 [1024, VD]).
pub fn embed_pos(s: &Stream, y: u64, perm: u64, pi: u64, pw: u64, table: u64, rows: usize, out: u64) -> Result<()> {
    go!("mv_embed_pos", ffi::quench6k_mv_embed_pos(f(y), perm as *const i32, p(pi), p(pw), p(table), n(rows), fm(out), s.raw()))
}

/// LayerNorm (FP32 gain w and bias b, n <= 1536) of FP32 rows -> FP32 `out_f` and / or BF16 `out_b` (0: none).
pub fn layernorm(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, w: u64, b: u64, eps: f32, out_f: u64, ldf: usize, out_b: u64, ldb: usize) -> Result<()> {
    go!(
        "mv_layernorm",
        ffi::quench6k_mv_layernorm(f(x), n(ldx), n(rows), n(cols), f(w), f(b), eps, fm(out_f), n(ldf), pm(out_b), n(ldb), s.raw())
    )
}

/// BF16 out [rows, 3 VD] = y [rows, 3 VD] (FP32) + bias, q and k rotated: pair (j, j + 48) of every head by the
/// row's angle j, cs FP32 (cos, sin) [rows, 48].
pub fn qkv_rope(s: &Stream, y: u64, bias: u64, cs: u64, rows: usize, out: u64) -> Result<()> {
    go!("mv_qkv_rope", ffi::quench6k_mv_qkv_rope(f(y), f(bias), p(cs), n(rows), pm(out), s.raw()))
}

/// BF16 out [rows, VD] = softmax(q k^T / sqrt(96)) v per head within segments: work items i32 (q0, segment)
/// [items] of up to [`ATT_ROWS`] rows of one segment, segments i32 (begin, end) (qkv BF16 [rows, 3 VD]).
pub fn attention(s: &Stream, qkv: u64, work: u64, items: usize, segs: u64, out: u64) -> Result<()> {
    go!("mv_attention", ffi::quench6k_mv_attention(p(qkv), p(work), n(items), p(segs), pm(out), s.raw()))
}

/// x [rows, VD] += y (row stride ldy) + bias, FP32.
pub fn bias_residual(s: &Stream, x: u64, y: u64, ldy: usize, bias: u64, rows: usize) -> Result<()> {
    go!("mv_bias_residual", ffi::quench6k_mv_bias_residual(fm(x), f(y), n(ldy), f(bias), n(rows), s.raw()))
}

/// BF16 out [rows, cols] (row stride ldo) = GELU (erf) of y (row stride ldy) + bias (0: none).
pub fn bias_gelu(s: &Stream, y: u64, ldy: usize, bias: u64, rows: usize, cols: usize, out: u64, ldo: usize) -> Result<()> {
    go!("mv_bias_gelu", ffi::quench6k_mv_bias_gelu(f(y), n(ldy), f(bias), n(rows), n(cols), pm(out), n(ldo), s.raw()))
}

/// BF16 out [tokens, 4 VD]: column c * 4 + q of token t = h[src[4 t + q], c] (h FP32 [*, VD]).
pub fn shuffle(s: &Stream, h: u64, src: u64, tokens: usize, out: u64) -> Result<()> {
    go!("mv_shuffle", ffi::quench6k_mv_shuffle(f(h), src as *const i32, n(tokens), pm(out), s.raw()))
}

/// FP32 out [rows, cols] = x / sqrt(mean(x^2) + eps), no gain.
pub fn rms_rows(s: &Stream, x: u64, rows: usize, cols: usize, eps: f32, out: u64) -> Result<()> {
    go!("mv_rms_rows", ffi::quench6k_mv_rms_rows(f(x), n(rows), n(cols), eps, fm(out), s.raw()))
}

/// Residual rows h [rows, d] (FP32) of tokens < 0 (device i32 [rows]) take image row -1 - token of `img`
/// (FP32 [*, d]); the others are left as they are.
pub fn splice(s: &Stream, h: u64, rows: usize, d: usize, tokens: u64, img: u64) -> Result<()> {
    go!("mv_splice", ffi::quench6k_mv_splice(fm(h), n(rows), n(d), tokens as *const i32, f(img), s.raw()))
}
