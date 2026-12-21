//! Launchers for Muse Glimmer 1.5's DFlash2 drafter kernels (`kernels/dflash.cu`, the `MuDraft` shape: D 6656,
//! blocks of 16, several sequences per launch).
//!
//! Sequences of a launch have one header each ([`HDR`] i32 words: [`H_LO`] first position the ring holds,
//! [`H_CTX`] position of the first context row, [`H_BLK`] position of the block's first token, [`H_TOK`] .. the
//! block's 16 tokens, [`H_C`] context rows of the step, [`H_ROW0`] their first row in the tap buffer). Block rows
//! go sequence by sequence ([`BLOCK`] each); context rows in slots of `cap` per sequence. A sequence's rings are
//! at `tab[z * tab_stride]` (keys [RING, 8, 128] BF16, then values).

#![allow(clippy::too_many_arguments)]

use std::ffi::{c_int, c_void};

use anyhow::Result;

use crate::{Stream, check};

pub const D: usize = 6656;
pub const BLOCK: usize = 16;
pub const DRAFTS: usize = BLOCK - 1;
pub const QH: usize = 32;
pub const KVH: usize = 8;
pub const HD: usize = 128;
pub const TAPS: usize = 5;
pub const RING: usize = 2048;
pub const WINDOW: usize = 2048;
pub const RANK: usize = 256;
pub const CAND: usize = 16;
pub const H_LO: usize = 0;
pub const H_CTX: usize = 1;
pub const H_BLK: usize = 2;
pub const H_TOK: usize = 3;
pub const H_C: usize = H_TOK + BLOCK;
pub const H_ROW0: usize = H_C + 1;
pub const HDR: usize = 32;
/// Bytes of one layer's rings (keys, then values) per sequence.
pub const RING_BYTES: usize = 2 * RING * KVH * HD * 2;

pub mod ffi {
    use super::*;
    use crate::ffi::{Error, Stream};

    unsafe extern "C" {
        pub fn quench6k_mu_dflash_hdr() -> c_int;
        pub fn quench6k_mu_dflash_hdr_c() -> c_int;
        pub fn quench6k_mu_dflash_attention_floats(seqs: c_int) -> c_int;
        pub fn quench6k_mu_dflash_gather(
            taps: *const f32,
            tap_ld: c_int,
            hdr: *const i32,
            seqs: c_int,
            cap: c_int,
            feat: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_rmsnorm(
            x: *const f32,
            ldx: c_int,
            w: *const c_void,
            out: *mut c_void,
            ldo: c_int,
            rows: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_embed(
            hdr: *const i32,
            seqs: c_int,
            codes: *const c_void,
            scales: *const c_void,
            ws2: f32,
            h: *mut f32,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_conv(
            x: *const c_void,
            x_bf16: c_int,
            dyn_: *const f32,
            ld_dyn: c_int,
            base: *const c_void,
            y: *mut c_void,
            add: c_int,
            rows: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_ctx_kv(
            x: *const f32,
            ld: c_int,
            k_norm: *const c_void,
            hdr: *const i32,
            seqs: c_int,
            cap: c_int,
            tab: *const u64,
            tab_stride: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_block_qkv(
            x: *const f32,
            q_norm: *const c_void,
            k_norm: *const c_void,
            hdr: *const i32,
            seqs: c_int,
            q: *mut f32,
            bk: *mut c_void,
            bv: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_attention(
            q: *const f32,
            bk: *const c_void,
            bv: *const c_void,
            hdr: *const i32,
            seqs: c_int,
            tab: *const u64,
            tab_stride: c_int,
            part: *mut f32,
            att: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_bf16_gemv(
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_mu_dflash_select(
            ids: *const i32,
            vals: *const f32,
            hp: *const f32,
            pred_cb: *const c_void,
            succ_cb: *const c_void,
            hdr: *const i32,
            seqs: c_int,
            drafts: *mut i32,
            conf: *mut f32,
            st: Stream,
        ) -> Error;
    }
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

/// The kernels' header layout must be this module's.
pub fn check_layout() -> Result<()> {
    let (h, c) = unsafe { (ffi::quench6k_mu_dflash_hdr(), ffi::quench6k_mu_dflash_hdr_c()) };
    anyhow::ensure!(
        h as usize == HDR && c as usize == H_C,
        "drafter header layout: kernels {h}/{c}, host {HDR}/{H_C}"
    );
    Ok(())
}

/// Floats of [`attention`]'s partials for `seqs` sequences.
pub fn attention_floats(seqs: usize) -> usize {
    unsafe { ffi::quench6k_mu_dflash_attention_floats(n(seqs)) as usize }
}

/// Context features: row z * cap + i (i < the header's C) = BF16 of tap rows ROW0 + i of `taps` (FP32 [TAPS,
/// tap_ld, D]) concatenated [TAPS * D].
pub fn gather(s: &Stream, taps: u64, tap_ld: usize, hdr: u64, seqs: usize, cap: usize, feat: u64) -> Result<()> {
    go!(
        "mu_dflash_gather",
        ffi::quench6k_mu_dflash_gather(taps as *const f32, n(tap_ld), hdr as *const i32, n(seqs), n(cap), pm(feat), s.raw())
    )
}

/// RMSNorm with a plain BF16 gain w (eps 1e-5): out BF16 [rows, D] (stride ldo) = w * bf16(x / rms(x)).
pub fn rmsnorm(s: &Stream, x: u64, ldx: usize, w: u64, out: u64, ldo: usize, rows: usize) -> Result<()> {
    go!(
        "mu_dflash_rmsnorm",
        ffi::quench6k_mu_dflash_rmsnorm(x as *const f32, n(ldx), p(w), pm(out), n(ldo), n(rows), s.raw())
    )
}

/// h FP32 [seqs * BLOCK, D] = the NVFP4 embedding rows of the headers' block tokens (not normalized).
pub fn embed(s: &Stream, hdr: u64, seqs: usize, codes: u64, scales: u64, ws2: f32, h: u64) -> Result<()> {
    go!(
        "mu_dflash_embed",
        ffi::quench6k_mu_dflash_embed(hdr as *const i32, n(seqs), p(codes), p(scales), ws2, h as *mut f32, s.raw())
    )
}

/// Two-tap dynamic convolution over block rows: BF16 x -> BF16 y (`add` false), or FP32 x added to FP32 y.
pub fn conv(s: &Stream, x: u64, x_bf16: bool, dyn_: u64, ld_dyn: usize, base: u64, y: u64, add: bool, rows: usize) -> Result<()> {
    go!(
        "mu_dflash_conv",
        ffi::quench6k_mu_dflash_conv(p(x), x_bf16 as c_int, dyn_ as *const f32, n(ld_dyn), p(base), pm(y), add as c_int, n(rows), s.raw())
    )
}

/// Context rows' keys (k-norm, RoPE) and values from projected rows [k | v] (FP32, stride ld) into the rings.
pub fn ctx_kv(s: &Stream, x: u64, ld: usize, k_norm: u64, hdr: u64, seqs: usize, cap: usize, tab: u64, tab_stride: usize) -> Result<()> {
    go!(
        "mu_dflash_ctx_kv",
        ffi::quench6k_mu_dflash_ctx_kv(x as *const f32, n(ld), p(k_norm), hdr as *const i32, n(seqs), n(cap), tab as *const u64, n(tab_stride), s.raw())
    )
}

/// The block rows' queries (FP32 [rows, 32, 128]) and keys / values (BF16 [rows, 8, 128]) from projected rows
/// [q | k | v] (FP32 [rows, 6144]).
pub fn block_qkv(s: &Stream, x: u64, q_norm: u64, k_norm: u64, hdr: u64, seqs: usize, q: u64, bk: u64, bv: u64) -> Result<()> {
    go!(
        "mu_dflash_block_qkv",
        ffi::quench6k_mu_dflash_block_qkv(x as *const f32, p(q_norm), p(k_norm), hdr as *const i32, n(seqs), q as *mut f32, pm(bk), pm(bv), s.raw())
    )
}

/// Block attention over each sequence's ring and block keys: att BF16 [seqs * BLOCK, 4096].
pub fn attention(s: &Stream, q: u64, bk: u64, bv: u64, hdr: u64, seqs: usize, tab: u64, tab_stride: usize, part: u64, att: u64) -> Result<()> {
    go!(
        "mu_dflash_attention",
        ffi::quench6k_mu_dflash_attention(
            q as *const f32,
            p(bk),
            p(bv),
            hdr as *const i32,
            n(seqs),
            tab as *const u64,
            n(tab_stride),
            part as *mut f32,
            pm(att),
            s.raw()
        )
    )
}

/// The candidate selector's greedy walk per sequence: drafts i32 [seqs, DRAFTS] and each pick's probability
/// under the softmax of its 16 scores (`conf` FP32 [seqs, DRAFTS], 0: none).
pub fn select(s: &Stream, ids: u64, vals: u64, hp: u64, pred_cb: u64, succ_cb: u64, hdr: u64, seqs: usize, drafts: u64, conf: u64) -> Result<()> {
    go!(
        "mu_dflash_select",
        ffi::quench6k_mu_dflash_select(
            ids as *const i32,
            vals as *const f32,
            hp as *const f32,
            p(pred_cb),
            p(succ_cb),
            hdr as *const i32,
            n(seqs),
            drafts as *mut i32,
            conf as *mut f32,
            s.raw()
        )
    )
}

/// Y [m, n] (FP32, row stride ldy) = X [m, k] (BF16, row stride ldx) . W^T for BF16 weights [n, k] on tensor cores
/// (k a multiple of 128).
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemv(s: &Stream, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, m: usize, nn: usize, k: usize) -> Result<()> {
    go!(
        "mu_dflash_bf16_gemv",
        ffi::quench6k_mu_dflash_bf16_gemv(p(x), n(ldx), p(w), y as *mut f32, n(ldy), n(m), n(nn), n(k), s.raw())
    )
}
