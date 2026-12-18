//! Launchers for the Mistral 5 Nano vision kernels (`kernels/mistral5_vision.cu`): the Pixtral tower's FP32
//! patchify, RMSNorm, 2D RoPE, per-image bidirectional attention, SwiGLU, the 2x2 patch merge, GELU (tanh) and
//! the splice of image embeddings into the text model's residual streams. Pointers are raw device addresses;
//! every launch is asynchronous on the given stream, deterministic, and each row depends only on its image.

#![allow(clippy::too_many_arguments)]

use std::ffi::{c_int, c_void};

use anyhow::Result;

use crate::{Stream, check};

/// Width, heads, head dim, patch size, values per patch (3 x 14 x 14), FFN width, layers.
pub const VD: usize = 2048;
pub const VH: usize = 16;
pub const HD: usize = 128;
pub const PS: usize = 14;
pub const PK: usize = 3 * PS * PS;
pub const VF: usize = 6144;
pub const LAYERS: usize = 30;

pub mod ffi {
    use super::*;
    use crate::ffi::{Error, Stream};

    unsafe extern "C" {
        pub fn quench6k_m5v_patchify(img: *const f32, gh: c_int, gw: c_int, out: *mut f32, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5v_split(x: *const f32, ldx: c_int, rows: c_int, n: c_int, hi: *mut c_void, mid: *mut c_void, lo: *mut c_void, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5v_rmsnorm(x: *const f32, ldx: c_int, rows: c_int, n: c_int, w: *const f32, eps: f32, out: *mut f32, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5v_rope(qkv: *mut f32, n: c_int, cosv: *const f32, sinv: *const f32, st: Stream) -> Error;
        pub fn quench6k_m5v_attention(qkv: *const f32, n: c_int, out: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5v_swiglu(g: *const f32, rows: c_int, n: c_int, out: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5v_gelu_tanh(x: *mut f32, total: usize, st: Stream) -> Error;
        pub fn quench6k_m5v_add(x: *mut f32, y: *const f32, total: usize, st: Stream) -> Error;
        pub fn quench6k_m5v_merge(x: *const f32, gh: c_int, gw: c_int, out: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5v_splice(s: *mut f32, t: c_int, d: c_int, rows: *const i32, emb: *const f32, st: Stream) -> Error;
    }
}

fn f(a: u64) -> *const f32 {
    a as *const f32
}
fn fm(a: u64) -> *mut f32 {
    a as *mut f32
}
fn n(v: usize) -> c_int {
    v as c_int
}

macro_rules! go {
    ($name:literal, $call:expr) => {
        check(unsafe { $call }, $name)
    };
}

/// Patches [gh * gw, ldo] FP32 (column c * 196 + ky * 14 + kx, zero from 588 on) of the CHW FP32 image
/// [3, gh * 14, gw * 14].
pub fn patchify(s: &Stream, img: u64, gh: usize, gw: usize, out: u64, ldo: usize) -> Result<()> {
    go!("m5v_patchify", ffi::quench6k_m5v_patchify(f(img), n(gh), n(gw), fm(out), n(ldo), s.raw()))
}

/// x = hi + mid + lo in BF16 parts (mid and lo optional: 0) for `rows` rows of `cols` values: hi = BF16(x),
/// mid = BF16(x - hi), lo = BF16(x - hi - mid).
pub fn split(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, hi: u64, mid: u64, lo: u64, ldo: usize) -> Result<()> {
    go!(
        "m5v_split",
        ffi::quench6k_m5v_split(f(x), n(ldx), n(rows), n(cols), hi as *mut c_void, mid as *mut c_void, lo as *mut c_void, n(ldo), s.raw())
    )
}

/// out = RMSNorm(x) * w, FP32 (w FP32 [cols]).
pub fn rmsnorm(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, w: u64, eps: f32, out: u64, ldo: usize) -> Result<()> {
    go!("m5v_rmsnorm", ffi::quench6k_m5v_rmsnorm(f(x), n(ldx), n(rows), n(cols), f(w), eps, fm(out), n(ldo), s.raw()))
}

/// Rotates q and k of qkv [rows, 3 * VD] in place (cos / sin FP32 [rows, HD / 2]).
pub fn rope(s: &Stream, qkv: u64, rows: usize, cosv: u64, sinv: u64) -> Result<()> {
    go!("m5v_rope", ffi::quench6k_m5v_rope(fm(qkv), n(rows), f(cosv), f(sinv), s.raw()))
}

/// out [rows, VD] = softmax(q k^T / sqrt(HD)) v over the `rows` patches of one image (qkv [rows, 3 * VD]).
pub fn attention(s: &Stream, qkv: u64, rows: usize, out: u64) -> Result<()> {
    go!("m5v_attention", ffi::quench6k_m5v_attention(f(qkv), n(rows), fm(out), s.raw()))
}

/// out [rows, cols] = silu(g[:, :cols]) * g[:, cols:] (g [rows, 2 * cols]).
pub fn swiglu(s: &Stream, g: u64, rows: usize, cols: usize, out: u64) -> Result<()> {
    go!("m5v_swiglu", ffi::quench6k_m5v_swiglu(f(g), n(rows), n(cols), fm(out), s.raw()))
}

/// GELU (tanh approximation) in place over `total` values.
pub fn gelu_tanh(s: &Stream, x: u64, total: usize) -> Result<()> {
    go!("m5v_gelu_tanh", ffi::quench6k_m5v_gelu_tanh(fm(x), total, s.raw()))
}

/// x += y over `total` FP32 values.
pub fn add(s: &Stream, x: u64, y: u64, total: usize) -> Result<()> {
    go!("m5v_add", ffi::quench6k_m5v_add(fm(x), f(y), total, s.raw()))
}

/// 2x2 merge of one image's rows x [gh * gw, VD] into out [(gh / 2) * (gw / 2), 4 * VD] (column d * 4 + 2 i + j).
pub fn merge(s: &Stream, x: u64, gh: usize, gw: usize, out: u64) -> Result<()> {
    go!("m5v_merge", ffi::quench6k_m5v_merge(f(x), n(gh), n(gw), fm(out), s.raw()))
}

/// Residual streams [t, 3, d] FP32: token i with rows[i] >= 0 (device i32 [t]) gets emb[rows[i]] (FP32 [*, d])
/// in all three streams.
pub fn splice(s: &Stream, streams: u64, t: usize, d: usize, rows: u64, emb: u64) -> Result<()> {
    go!("m5v_splice", ffi::quench6k_m5v_splice(fm(streams), n(t), n(d), rows as *const i32, f(emb), s.raw()))
}
