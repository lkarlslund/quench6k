//! Launchers for the Mistral 5 Nano kernels (`kernels/mistral5.cu`): the wide residual, the gated DeltaProduct
//! mixer (exact sequential recurrence), the sparse MQA attention with its indexer and exact top-k selection, the
//! latent MoE (FP32 router, MXFP4 experts with MXFP8 activations) and helpers. Pointers are raw device
//! addresses (0 for an absent optional input or output); every launch is asynchronous on the given stream.
//!
//! Every result row depends only on its own inputs and its sequence's state, never on the other rows of the
//! launch, and every sum runs in a fixed order: results are deterministic and independent of the chunking.

#![allow(clippy::too_many_arguments)]

use std::ffi::{c_int, c_long, c_void};

use anyhow::Result;

use crate::{Stream, check};

/// Model width.
pub const D: usize = 3072;
/// GDP: heads, q/k head dim, v head dim, Householder steps, conv taps.
pub const GH: usize = 24;
pub const GK: usize = 128;
pub const GV: usize = 64;
pub const GNH: usize = 3;
pub const GTAPS: usize = 4;
/// GDP widths: q, k (all Householder steps), v, the convolved [q | k | v], the gate z.
pub const GQ: usize = GH * GK;
pub const GKW: usize = GH * GNH * GK;
pub const GVW: usize = GH * GNH * GV;
pub const GCONV: usize = GQ + GKW + GVW;
pub const GZ: usize = GH * GV;
/// GDP fused projection [q | k | v | z | decay | beta] and its column offsets.
pub const G_Z_COL: usize = GCONV;
pub const G_DECAY_COL: usize = G_Z_COL + GZ;
pub const G_BETA_COL: usize = G_DECAY_COL + GH;
pub const G_PROJ: usize = G_BETA_COL + GH * GNH;
/// Sparse MQA: query heads, head dim; the indexer's heads and head dim; keys per query.
pub const AH: usize = 16;
pub const AD: usize = 256;
pub const IH: usize = 4;
pub const ID: usize = 128;
/// DSA fused projection [q | k | v | indexer k | indexer weights] and its column offsets.
pub const A_K_COL: usize = AH * AD;
pub const A_V_COL: usize = A_K_COL + AD;
pub const A_IK_COL: usize = A_V_COL + AD;
pub const A_IW_COL: usize = A_IK_COL + ID;
pub const A_PROJ: usize = A_IW_COL + IH;
/// KV cache row: K then V E4M3 codes (2 x 256 bytes), with 4 FP32 scales (one per 128 values).
pub const KV_ROW: usize = 2 * AD;
pub const KV_SCALES: usize = 4;
/// MoE: experts, experts per token, latent width, expert hidden width.
pub const NE: usize = 512;
pub const KE: usize = 10;
pub const LAT: usize = 768;
pub const EH: usize = 4096;

pub mod ffi {
    use super::*;
    use crate::ffi::{Error, Stream};

    unsafe extern "C" {
        pub fn quench6k_m5_prefetch(weights: *const u8, count: c_int, blocks: c_int, sink: *mut u32, st: Stream) -> Error;
        pub fn quench6k_m5_embed(tokens: *const i32, t: c_int, table: *const c_void, s: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_read(s: *const f32, t: c_int, fac: *const f32, w: *const f32, eps: f32, out: *mut c_void, out_f: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_write(s: *mut f32, t: c_int, ret: *const f32, wr: *const f32, u1: *const f32, u2: *const f32, ldu: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_rmsnorm(x: *const f32, ldx: c_int, rows: c_int, n: c_int, w: *const f32, eps: f32, out: *mut c_void, ldo: c_int, out_f: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_layernorm(x: *const f32, ldx: c_int, rows: c_int, n: c_int, w: *const f32, b: *const f32, eps: f32, out: *mut c_void, ldo: c_int, out_f: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_act(x: *const f32, ldx: c_int, rows: c_int, n: c_int, c: f32, out: *mut c_void, ldo: c_int, out_f: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_mxfp8_rows(x: *const f32, ldx: c_int, rows: c_int, n: c_int, out: *mut f32, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_fp8_group(x: *const f32, ldx: c_int, rows: c_int, n: c_int, codes: *mut u8, ldc: c_int, scales: *mut f32, lds: c_int, rowoff: *const i32, st: Stream) -> Error;
        pub fn quench6k_m5_gdp_conv(proj: *const f32, ld: c_int, t: c_int, w: *const f32, state: *mut f32, out: *mut f32, rec: *mut f32, rec_ld: c_long, st: Stream) -> Error;
        pub fn quench6k_m5_gdp_chunks(t: c_int, off: c_int) -> c_int;
        pub fn quench6k_m5_gdp_chunk_floats(t: c_int) -> c_long;
        pub fn quench6k_m5_gdp_scan_chunked(conv: *mut f32, proj: *mut f32, ld: c_int, dcol: c_int, bcol: c_int, a_log: *const f32, dt_bias: *const f32, state: *mut f32, t: c_int, out: *mut f32, ldo: c_int, off: c_int, ws: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_gdp_scan(conv: *const f32, proj: *const f32, ld: c_int, dcol: c_int, bcol: c_int, a_log: *const f32, dt_bias: *const f32, state: *mut f32, t: c_int, out: *mut f32, ldo: c_int, rec: *mut f32, rec_ld: c_long, st: Stream) -> Error;
        pub fn quench6k_m5_gdp_gated_norm(o: *const f32, ldo: c_int, z: *const f32, ldz: c_int, w: *const f32, eps: f32, t: c_int, out: *mut c_void, out_f: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_index_scores(qc: *const u8, qs: *const f32, proj: *const f32, ld: c_int, wcol: c_int, kc: *const u8, ks: *const f32, pos0: c_int, dpos: *const i32, nmax: c_int, t: c_int, topk: c_int, scores: *mut f32, lds: c_long, st: Stream) -> Error;
        pub fn quench6k_m5_select(scores: *const f32, lds: c_long, pos0: c_int, dpos: *const i32, t: c_int, k: c_int, sel: *mut i32, count: *mut i32, st: Stream) -> Error;
        pub fn quench6k_m5_attention(proj: *const f32, ld: c_int, qcol: c_int, kv: *const u8, kvs: *const f32, sel: *const i32, count: *const i32, k: c_int, t: c_int, out: *mut f32, ldo: c_int, part: *mut f32, part_rows: c_int, b16: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_embed_rows(tokens: *const i32, t: c_int, table: *const c_void, img_rows: *const i32, emb: *const f32, out: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_bf16_rows(x: *const f32, ldx: c_int, rows: c_int, n: c_int, out: *mut c_void, ldo: c_int, rowoff: *const i32, st: Stream) -> Error;
        pub fn quench6k_m5_add3(a: *const f32, b: *const f32, c: *const f32, out: *mut f32, n: c_long, st: Stream) -> Error;
        pub fn quench6k_m5_router(u: *const f32, ldu: c_int, gate: *const c_void, bias: *const f32, rscale: f32, t: c_int, ids: *mut i32, wts: *mut f32, sk: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_moe_plan(ids: *const i32, t: c_int, offsets: *mut i32, pair_tok: *mut i32, pair_of: *mut i32, st: Stream) -> Error;
        pub fn quench6k_m5_plan_len(t: c_int) -> c_int;
        pub fn quench6k_m5_expert_gemm(mode: c_int, x: *const f32, ldx: c_int, pair_tok: *const i32, offsets: *const i32, pairs: c_int, wc: *const u8, ws: *const u8, n: c_int, k: c_int, clamp_c: f32, y: *mut f32, ldy: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_expert_gemv(mode: c_int, x: *const f32, ldx: c_int, pair_tok: *const i32, plan: *const i32, pairs: c_int, wc: *const u8, ws: *const u8, n: c_int, k: c_int, clamp_c: f32, y: *mut f32, ldy: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_moe_combine(y: *const f32, ldy: c_int, pair_of: *const i32, wts: *const f32, t: c_int, acc: *mut f32, lda: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_split(x: *const f32, ldx: c_int, rows: c_int, n: c_int, hi: *mut c_void, lo: *mut c_void, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_skinny(x: *const f32, ldx: c_int, w: *const c_void, n: c_int, k: c_int, y: *mut f32, ldy: c_int, m: c_int, split: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_skinny8(x: *const f32, ldx: c_int, w: *const u8, we: *const u8, n: c_int, k: c_int, y: *mut f32, ldy: c_int, m: c_int, split: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_write_read(s: *mut f32, t: c_int, ret: *const f32, wr: *const f32, u1: *const f32, u2: *const f32, ldu: c_int, reads: c_int, fa: *const f32, wa: *const f32, outa: *mut f32, fb: *const f32, wb: *const f32, outb: *mut f32, eps: f32, st: Stream) -> Error;
        pub fn quench6k_m5_router_plan(u: *const f32, ldu: c_int, gate: *const c_void, bias: *const f32, rscale: f32, t: c_int, ids: *mut i32, wts: *mut f32, sk: *mut f32, plan: *mut i32, pair_tok: *mut i32, pair_of: *mut i32, st: Stream) -> Error;
        pub fn quench6k_m5_combine_norm(y: *const f32, ldy: c_int, pair_of: *const i32, wts: *const f32, t: c_int, w: *const f32, eps: f32, out_f: *mut f32, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_skinny_act(x: *const f32, ldx: c_int, w: *const c_void, n: c_int, k: c_int, y: *mut f32, ldy: c_int, m: c_int, split: c_int, act_c: f32, st: Stream) -> Error;
        pub fn quench6k_m5_skinny8_act(x: *const f32, ldx: c_int, w: *const u8, we: *const u8, n: c_int, k: c_int, y: *mut f32, ldy: c_int, m: c_int, split: c_int, act_c: f32, st: Stream) -> Error;
        pub fn quench6k_m5_mx8q(x: *const f32, ldx: c_int, rows: c_int, n: c_int, codes: *mut u8, ldc: c_int, exps: *mut u8, lde: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_em_max_tiles(pairs: c_int) -> c_int;
        pub fn quench6k_m5_em_tiles(plan: *const i32, tiles: *mut i32, st: Stream) -> Error;
        pub fn quench6k_m5_expert_mma(mode: c_int, xc: *const u8, xe: *const u8, pair_tok: *const i32, tiles: *const i32, pairs: c_int, wc: *const u8, ws: *const u8, n: c_int, k: c_int, clamp_c: f32, y: *mut f32, ldy: c_int, yc: *mut u8, ye: *mut u8, st: Stream) -> Error;
        pub fn quench6k_m5_mx8_gemm(xc: *const u8, xe: *const u8, wc: *const u8, we: *const u8, y: *mut f32, ldy: c_int, m: c_int, n: c_int, k: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_gdp_scan_fused(conv: *mut f32, proj: *const f32, ld: c_int, dcol: c_int, bcol: c_int, a_log: *const f32, dt_bias: *const f32, gk: *mut f32, state: *mut f32, t: c_int, out: *mut f32, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_bf_gemm(x: *const c_void, ldx: c_int, w: *const c_void, y: *mut f32, ldy: c_int, m: c_int, n: c_int, k: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_mxfp4_decode(wc: *const u8, ws: *const u8, n: c_int, k: c_int, out: *mut f32, st: Stream) -> Error;
        pub fn quench6k_m5_skinny12(x: *const f32, ldx: c_int, w: *const u8, side: *const u16, n: c_int, k: c_int, y: *mut f32, ldy: c_int, m: c_int, split: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_b12_encode(w: *const u16, rows: c_int, k: c_int, rec: *mut u8, side: *mut u16, cap: c_int, count: *mut c_int, st: Stream) -> Error;
        pub fn quench6k_m5_router_select(sk: *mut f32, rscale: f32, t: c_int, ids: *mut i32, wts: *mut f32, plan: *mut i32, pair_tok: *mut i32, pair_of: *mut i32, st: Stream) -> Error;
        pub fn quench6k_m5_nv(x: *const f32, ldx: c_int, k: c_int, m: c_int, split: c_int, parts: *const NvPart, count: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_nv_ks(n: c_int, k: c_int) -> c_int;
        pub fn quench6k_m5_b12_decode(rec: *const u8, side: *const u16, rows: c_int, k: c_int, out: *mut u16, ldo: c_int, st: Stream) -> Error;
        pub fn quench6k_m5_b12_check(rec: *const u8, side: *const u16, cap: c_int, w: *const u16, rows: c_int, k: c_int, bad: *mut c_int, st: Stream) -> Error;
    }
}

fn p(a: u64) -> *const c_void {
    a as *const c_void
}
fn pm(a: u64) -> *mut c_void {
    a as *mut c_void
}
fn f(a: u64) -> *const f32 {
    a as *const f32
}
fn fm(a: u64) -> *mut f32 {
    a as *mut f32
}
fn i(a: u64) -> *const i32 {
    a as *const i32
}
fn im(a: u64) -> *mut i32 {
    a as *mut i32
}
fn b(a: u64) -> *const u8 {
    a as *const u8
}
fn bm(a: u64) -> *mut u8 {
    a as *mut u8
}
fn n(v: usize) -> c_int {
    v as c_int
}

macro_rules! go {
    ($name:literal, $call:expr) => {
        check(unsafe { $call }, $name)
    };
}

/// Streams S [t, 3, D] (FP32) = the embedding rows of `tokens` (device i32 [t]; table BF16 [vocab, D]).
pub fn embed(s: &Stream, tokens: u64, t: usize, table: u64, streams: u64) -> Result<()> {
    go!("m5_embed", ffi::quench6k_m5_embed(i(tokens), n(t), p(table), fm(streams), s.raw()))
}

/// Wide-residual read: RMSNorm(sum_i fac_i S_i) * w -> BF16 `out` [t, D] (and FP32 `out_f` when non-zero).
pub fn read(s: &Stream, streams: u64, t: usize, fac: &[f32; 3], w: u64, eps: f32, out: u64, out_f: u64) -> Result<()> {
    go!("m5_read", ffi::quench6k_m5_read(f(streams), n(t), fac.as_ptr(), f(w), eps, pm(out), fm(out_f), s.raw()))
}

/// Wide-residual write: S_i = S_i ret_i + w_i (u1 + u2) (u2 optional), updates FP32 rows of stride `ldu`.
pub fn write(s: &Stream, streams: u64, t: usize, ret: &[f32; 3], w: &[f32; 3], u1: u64, u2: u64, ldu: usize) -> Result<()> {
    go!("m5_write", ffi::quench6k_m5_write(fm(streams), n(t), ret.as_ptr(), w.as_ptr(), f(u1), f(u2), n(ldu), s.raw()))
}

/// One input of [`write_read`]: the read's stream factors, its norm weight and its FP32 output rows.
pub struct ReadTo<'a> {
    pub fac: &'a [f32; 3],
    pub norm: u64,
    pub out_f: u64,
}

/// [`write`] then up to two [`read`]s of the updated streams (FP32 outputs): the same bits as the separate
/// kernels, in one launch.
#[allow(clippy::too_many_arguments)]
pub fn write_read(s: &Stream, streams: u64, t: usize, ret: &[f32; 3], w: &[f32; 3], u1: u64, u2: u64, ldu: usize, reads: &[ReadTo], eps: f32) -> Result<()> {
    assert!(reads.len() <= 2);
    let z = [0f32; 3];
    let (fa, wa, oa) = reads.first().map_or((&z, 0, 0), |r| (r.fac, r.norm, r.out_f));
    let (fb, wb, ob) = reads.get(1).map_or((&z, 0, 0), |r| (r.fac, r.norm, r.out_f));
    go!(
        "m5_write_read",
        ffi::quench6k_m5_write_read(
            fm(streams),
            n(t),
            ret.as_ptr(),
            w.as_ptr(),
            f(u1),
            f(u2),
            n(ldu),
            n(reads.len()),
            fa.as_ptr(),
            f(wa),
            fm(oa),
            fb.as_ptr(),
            f(wb),
            fm(ob),
            eps,
            s.raw()
        )
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, w: u64, eps: f32, out: u64, ldo: usize, out_f: u64) -> Result<()> {
    go!("m5_rmsnorm", ffi::quench6k_m5_rmsnorm(f(x), n(ldx), n(rows), n(cols), f(w), eps, pm(out), n(ldo), fm(out_f), s.raw()))
}

#[allow(clippy::too_many_arguments)]
pub fn layernorm(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, w: u64, bias: u64, eps: f32, out: u64, ldo: usize, out_f: u64) -> Result<()> {
    go!(
        "m5_layernorm",
        ffi::quench6k_m5_layernorm(f(x), n(ldx), n(rows), n(cols), f(w), f(bias), eps, pm(out), n(ldo), fm(out_f), s.raw())
    )
}

/// relu(c tanh(x / c))^2 (FP32) -> BF16 `out` and / or FP32 `out_f` (which may be x).
#[allow(clippy::too_many_arguments)]
pub fn act(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, c: f32, out: u64, ldo: usize, out_f: u64) -> Result<()> {
    go!("m5_act", ffi::quench6k_m5_act(f(x), n(ldx), n(rows), n(cols), c, pm(out), n(ldo), fm(out_f), s.raw()))
}

/// Dynamic MXFP8 (power-of-two scale per 32, rounded up; E4M3 RTNE), dequantized to FP32 (in place allowed).
pub fn mxfp8_rows(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, out: u64, ldo: usize) -> Result<()> {
    go!("m5_mxfp8_rows", ffi::quench6k_m5_mxfp8_rows(f(x), n(ldx), n(rows), n(cols), fm(out), n(ldo), s.raw()))
}

/// E4M3 codes with one power-of-two scale (rounded up) per 128 values.
/// `rowoff` (0: none): a device i32 added to the destination row (codes and scales).
#[allow(clippy::too_many_arguments)]
pub fn fp8_group(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, codes: u64, ldc: usize, scales: u64, lds: usize, rowoff: u64) -> Result<()> {
    go!(
        "m5_fp8_group",
        ffi::quench6k_m5_fp8_group(f(x), n(ldx), n(rows), n(cols), bm(codes), n(ldc), fm(scales), n(lds), i(rowoff), s.raw())
    )
}

/// GDP causal conv + SiLU over [q | k | v] (columns 0 .. GCONV of `proj`); state FP32 [3, GCONV] updated.
pub fn gdp_conv(s: &Stream, proj: u64, ld: usize, t: usize, w: u64, state: u64, out: u64) -> Result<()> {
    gdp_conv_rec(s, proj, ld, t, w, state, out, 0, 0)
}

/// [`gdp_conv`] that also writes the conv state after each row r < t - 1 to `rec` + r * `rec_ld` floats (a
/// verification step's records; 0: none).
#[allow(clippy::too_many_arguments)]
pub fn gdp_conv_rec(s: &Stream, proj: u64, ld: usize, t: usize, w: u64, state: u64, out: u64, rec: u64, rec_ld: usize) -> Result<()> {
    go!("m5_gdp_conv", ffi::quench6k_m5_gdp_conv(f(proj), n(ld), n(t), f(w), fm(state), fm(out), fm(rec), rec_ld as c_long, s.raw()))
}

/// The exact GDP recurrence over t tokens; state FP32 [GH, GV, GK] updated; out FP32 [t, GH * GV].
#[allow(clippy::too_many_arguments)]
pub fn gdp_scan(s: &Stream, conv: u64, proj: u64, ld: usize, a_log: u64, dt_bias: u64, state: u64, t: usize, out: u64, ldo: usize) -> Result<()> {
    gdp_scan_rec(s, conv, proj, ld, a_log, dt_bias, state, t, out, ldo, 0, 0)
}

/// Bytes of the chunked scan's workspace ([`gdp_scan_chunked`]) for steps of at most `t` tokens.
pub fn gdp_chunk_bytes(t: usize) -> usize {
    unsafe { ffi::quench6k_m5_gdp_chunk_floats(n(t)) as usize * 4 }
}

/// The GDP recurrence of a long step (no records) by chunks: the states at absolute positions that are multiples
/// of 16 by the chunked (gated delta rule) form, each chunk's outputs by the sequential steps from them. `pos`:
/// the step's first absolute position; `ws`: [`gdp_chunk_bytes`]. Normalizes conv's q, k and rewrites the gate
/// columns of `proj` in place (as [`gdp_scan`] does for long steps).
#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_chunked(s: &Stream, conv: u64, proj: u64, ld: usize, a_log: u64, dt_bias: u64, state: u64, t: usize, out: u64, ldo: usize, pos: usize, ws: u64) -> Result<()> {
    go!(
        "m5_gdp_scan_chunked",
        ffi::quench6k_m5_gdp_scan_chunked(fm(conv), fm(proj), n(ld), n(G_DECAY_COL), n(G_BETA_COL), f(a_log), f(dt_bias), fm(state), n(t), fm(out), n(ldo), n(pos % 16), fm(ws), s.raw())
    )
}

/// [`gdp_scan`] that also writes the state after each row r < t - 1 to `rec` + r * `rec_ld` floats (a
/// verification step's records, t <= 64; 0: none).
#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_rec(s: &Stream, conv: u64, proj: u64, ld: usize, a_log: u64, dt_bias: u64, state: u64, t: usize, out: u64, ldo: usize, rec: u64, rec_ld: usize) -> Result<()> {
    go!(
        "m5_gdp_scan",
        ffi::quench6k_m5_gdp_scan(
            f(conv),
            f(proj),
            n(ld),
            n(G_DECAY_COL),
            n(G_BETA_COL),
            f(a_log),
            f(dt_bias),
            fm(state),
            n(t),
            fm(out),
            n(ldo),
            fm(rec),
            rec_ld as c_long,
            s.raw()
        )
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_gated_norm(s: &Stream, o: u64, ldo: usize, z: u64, ldz: usize, w: u64, eps: f32, t: usize, out: u64, out_f: u64) -> Result<()> {
    go!("m5_gdp_gated_norm", ffi::quench6k_m5_gdp_gated_norm(f(o), n(ldo), f(z), n(ldz), f(w), eps, n(t), pm(out), fm(out_f), s.raw()))
}

/// Indexer scores of t query rows (positions pos0 (+ the device i32 `dpos` when set) ..) over their causal keys;
/// rows with <= topk keys skipped. `nmax` (>= the last row's key count) sizes the grid.
#[allow(clippy::too_many_arguments)]
pub fn index_scores(
    s: &Stream,
    qc: u64,
    qs: u64,
    proj: u64,
    ld: usize,
    kc: u64,
    ks: u64,
    pos0: usize,
    dpos: u64,
    nmax: usize,
    t: usize,
    topk: usize,
    scores: u64,
    lds: usize,
) -> Result<()> {
    go!(
        "m5_index_scores",
        ffi::quench6k_m5_index_scores(
            b(qc),
            f(qs),
            f(proj),
            n(ld),
            n(A_IW_COL),
            b(kc),
            f(ks),
            n(pos0),
            i(dpos),
            n(nmax),
            n(t),
            n(topk),
            fm(scores),
            lds as c_long,
            s.raw()
        )
    )
}

/// Per row: the top-k keys by score (ties: lower index) in ascending index order, or all keys when <= k. The
/// first row is at position pos0 (+ the device i32 `dpos` when set).
#[allow(clippy::too_many_arguments)]
pub fn select(s: &Stream, scores: u64, lds: usize, pos0: usize, dpos: u64, t: usize, k: usize, sel: u64, count: u64) -> Result<()> {
    go!("m5_select", ffi::quench6k_m5_select(f(scores), lds as c_long, n(pos0), i(dpos), n(t), n(k), im(sel), im(count), s.raw()))
}

/// Rows of the decode attention's score buffer ([`attention`] `part`): up to this many rows use it.
pub const ATT_PART_ROWS: usize = 16;
/// Bytes of the decode attention's score buffer for top-k `k`.
pub fn attention_part_bytes(k: usize) -> usize {
    ATT_PART_ROWS * AH * k * 4
}

/// Sparse MQA over the selected keys on the BF16 tensor cores (FP8 cache widened exactly, q and p split exactly into
/// three BF16 terms, FP32 partials; the same function as [`attention`], another summation order).
#[allow(clippy::too_many_arguments)]
pub fn attention_tc(s: &Stream, proj: u64, ld: usize, kv: u64, kvs: u64, sel: u64, count: u64, k: usize, t: usize, out: u64, ldo: usize) -> Result<()> {
    go!(
        "m5_attention_tc",
        ffi::quench6k_m5_attention(f(proj), n(ld), 0, b(kv), f(kvs), i(sel), i(count), n(k), n(t), fm(out), n(ldo), std::ptr::null_mut(), 0, 2, s.raw())
    )
}

/// Sparse MQA over the selected keys; `part` (0: none) is the score buffer of [`attention_part_bytes`], which
/// lets up to [`ATT_PART_ROWS`] rows take the decode kernels (scores in parallel, the same bits).
#[allow(clippy::too_many_arguments)]
pub fn attention(s: &Stream, proj: u64, ld: usize, kv: u64, kvs: u64, sel: u64, count: u64, k: usize, t: usize, out: u64, ldo: usize, part: u64) -> Result<()> {
    go!(
        "m5_attention",
        ffi::quench6k_m5_attention(f(proj), n(ld), 0, b(kv), f(kvs), i(sel), i(count), n(k), n(t), fm(out), n(ldo), fm(part), ATT_PART_ROWS as c_int, 0, s.raw())
    )
}

/// [`attention`] over a BF16 KV cache (the MTP layer's): rows [K BF16 [AD] | V BF16 [AD]] ([`KV16_ROW`] bytes), no
/// scales.
#[allow(clippy::too_many_arguments)]
pub fn attention16(s: &Stream, proj: u64, ld: usize, kv: u64, sel: u64, count: u64, k: usize, t: usize, out: u64, ldo: usize, part: u64) -> Result<()> {
    go!(
        "m5_attention16",
        ffi::quench6k_m5_attention(f(proj), n(ld), 0, b(kv), f(0), i(sel), i(count), n(k), n(t), fm(out), n(ldo), fm(part), ATT_PART_ROWS as c_int, 1, s.raw())
    )
}

/// Bytes of a BF16 KV cache row (K then V).
pub const KV16_ROW: usize = 4 * AD;

/// out (FP32 [t, D]) = the embedding rows of `tokens` (device i32 [t]; table BF16 [vocab, D]), or where
/// `img_rows` (device i32 [t], 0: none) is >= 0, that row of the image embeddings `emb` (FP32 [*, D]).
pub fn embed_rows(s: &Stream, tokens: u64, t: usize, table: u64, img_rows: u64, emb: u64, out: u64) -> Result<()> {
    go!("m5_embed_rows", ffi::quench6k_m5_embed_rows(i(tokens), n(t), p(table), i(img_rows), f(emb), fm(out), s.raw()))
}

/// BF16 (nearest even) copies of FP32 rows: out [rows, n] (ldo elements) from row *rowoff (device i32; 0: none).
#[allow(clippy::too_many_arguments)]
pub fn bf16_rows(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, out: u64, ldo: usize, rowoff: u64) -> Result<()> {
    go!("m5_bf16_rows", ffi::quench6k_m5_bf16_rows(f(x), n(ldx), n(rows), n(cols), pm(out), n(ldo), i(rowoff), s.raw()))
}

/// out = (a + b) + c (c: 0 for none), `count` FP32 values.
pub fn add3(s: &Stream, a: u64, b_: u64, c: u64, out: u64, count: usize) -> Result<()> {
    go!("m5_add3", ffi::quench6k_m5_add3(f(a), f(b_), f(c), fm(out), count as c_long, s.raw()))
}

#[allow(clippy::too_many_arguments)]
/// Router scratch bytes for `t` tokens.
pub fn router_scratch_bytes(t: usize) -> usize {
    t * 2 * NE * 4
}

/// The router: ids and weights of the top KE experts per token; `sk` is scratch of [`router_scratch_bytes`].
#[allow(clippy::too_many_arguments)]
pub fn router(s: &Stream, u: u64, ldu: usize, gate: u64, bias: u64, rscale: f32, t: usize, ids: u64, wts: u64, sk: u64) -> Result<()> {
    go!("m5_router", ffi::quench6k_m5_router(f(u), n(ldu), p(gate), f(bias), rscale, n(t), im(ids), fm(wts), fm(sk), s.raw()))
}

/// Expert-grouping plan; `offsets` holds [`plan_len`]`(t)` i32: [NE + 1] offsets, the active-expert count, the
/// active experts (NE), their (first pair, pairs) (2 NE), their first pair tiles (NE + 1), then scratch.
pub fn moe_plan(s: &Stream, ids: u64, t: usize, offsets: u64, pair_tok: u64, pair_of: u64) -> Result<()> {
    go!("m5_moe_plan", ffi::quench6k_m5_moe_plan(i(ids), n(t), im(offsets), im(pair_tok), im(pair_of), s.raw()))
}

/// [`router`] then [`moe_plan`]: the same ids, weights and plan; up to 16 tokens take one fused kernel after
/// the logits.
#[allow(clippy::too_many_arguments)]
pub fn router_plan(s: &Stream, u: u64, ldu: usize, gate: u64, bias: u64, rscale: f32, t: usize, ids: u64, wts: u64, sk: u64, offsets: u64, pair_tok: u64, pair_of: u64) -> Result<()> {
    go!(
        "m5_router_plan",
        ffi::quench6k_m5_router_plan(f(u), n(ldu), p(gate), f(bias), rscale, n(t), im(ids), fm(wts), fm(sk), im(offsets), im(pair_tok), im(pair_of), s.raw())
    )
}

/// Length (i32) of the plan buffer [`moe_plan`] writes for up to `t` tokens.
pub fn plan_len(t: usize) -> usize {
    unsafe { ffi::quench6k_m5_plan_len(n(t)) as usize }
}

/// Grouped MXFP4 expert GEMM. fc1 (`fc1` true): rows of x by pair_tok, output rounded to BF16 then
/// relu(c tanh(y / c))^2; fc2: rows of x by pair, plain FP32. `pairs`: t * KE of the plan.
#[allow(clippy::too_many_arguments)]
pub fn expert_gemm(
    s: &Stream,
    fc1: bool,
    x: u64,
    ldx: usize,
    pair_tok: u64,
    offsets: u64,
    pairs: usize,
    wc: u64,
    ws: u64,
    rows: usize,
    k: usize,
    clamp_c: f32,
    y: u64,
    ldy: usize,
) -> Result<()> {
    go!(
        "m5_expert_gemm",
        ffi::quench6k_m5_expert_gemm(
            if fc1 { 0 } else { 1 },
            f(x),
            n(ldx),
            i(pair_tok),
            i(offsets),
            n(pairs),
            b(wc),
            b(ws),
            n(rows),
            n(k),
            clamp_c,
            fm(y),
            n(ldy),
            s.raw()
        )
    )
}

pub fn moe_combine(s: &Stream, y: u64, ldy: usize, pair_of: u64, wts: u64, t: usize, acc: u64, lda: usize) -> Result<()> {
    go!("m5_moe_combine", ffi::quench6k_m5_moe_combine(f(y), n(ldy), i(pair_of), f(wts), n(t), fm(acc), n(lda), s.raw()))
}

/// [`moe_combine`] then [`rmsnorm`] over the LAT columns (FP32 out): the same bits, in one launch.
#[allow(clippy::too_many_arguments)]
pub fn combine_norm(s: &Stream, y: u64, ldy: usize, pair_of: u64, wts: u64, t: usize, w: u64, eps: f32, out_f: u64, ldo: usize) -> Result<()> {
    go!("m5_combine_norm", ffi::quench6k_m5_combine_norm(f(y), n(ldy), i(pair_of), f(wts), n(t), f(w), eps, fm(out_f), n(ldo), s.raw()))
}

/// FP32 rows -> BF16 hi (and lo = BF16(x - hi) when non-zero).
#[allow(clippy::too_many_arguments)]
pub fn split(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, hi: u64, lo: u64, ldo: usize) -> Result<()> {
    go!("m5_split", ffi::quench6k_m5_split(f(x), n(ldx), n(rows), n(cols), pm(hi), pm(lo), n(ldo), s.raw()))
}

pub fn mxfp4_decode(s: &Stream, wc: u64, ws: u64, rows: usize, k: usize, out: u64) -> Result<()> {
    go!("m5_mxfp4_decode", ffi::quench6k_m5_mxfp4_decode(b(wc), b(ws), n(rows), n(k), fm(out), s.raw()))
}

/// Y [m, n] FP32 = X [m, k] (FP32, as BF16 hi + lo when `split`, else BF16) . W [n, k]^T (BF16) for m <= 16:
/// bit-identical to the two BF16 GEMMs of the prefill path (hi, then lo accumulated), with W read once.
pub fn skinny(s: &Stream, x: u64, ldx: usize, w: u64, n: usize, k: usize, y: u64, ldy: usize, m: usize, split: bool) -> Result<()> {
    check(
        unsafe { ffi::quench6k_m5_skinny(x as *const f32, ldx as c_int, w as *const c_void, n as c_int, k as c_int, y as *mut f32, ldy as c_int, m as c_int, split as c_int, s.raw()) },
        "m5_skinny",
    )
}

/// [`skinny`] with W as MXFP8 (E4M3 codes `w` [n, k], E8M0 exponents `we` [n, k / 32]: the layout of
/// `gemm_f32`'s `Mxfp8`): the same bits as the BF16 matrix the codes stand for, at about half the bytes.
/// n % 8 == 0, k % 128 == 0, m (k + 8) x 4 <= 52 KiB.
#[allow(clippy::too_many_arguments)]
pub fn skinny8(s: &Stream, x: u64, ldx: usize, w: u64, we: u64, cols: usize, k: usize, y: u64, ldy: usize, m: usize, split: bool) -> Result<()> {
    go!("m5_skinny8", ffi::quench6k_m5_skinny8(f(x), n(ldx), b(w), b(we), n(cols), n(k), fm(y), n(ldy), n(m), split as c_int, s.raw()))
}

const PREFETCH_BLOCKS: usize = 32;
pub const PREFETCH_BYTES: usize = 16 * 1024 * 1024;
pub const PREFETCH_SINK_WORDS: usize = PREFETCH_BLOCKS * 128;

/// Warm the first PREFETCH_BYTES of a B12 GDP input projection in L2.
/// `sink` is private scratch of PREFETCH_SINK_WORDS u32s.
pub fn prefetch_gdp(s: &Stream, weights: u64, sink: u64) -> Result<()> {
    debug_assert!(PREFETCH_BYTES <= b12_bytes(G_PROJ, D));
    go!("m5_prefetch", ffi::quench6k_m5_prefetch(b(weights), n(PREFETCH_BYTES / 16), n(PREFETCH_BLOCKS), sink as *mut u32, s.raw()))
}

/// B12 storage of BF16 matrices (kernels/b12.cuh): records of 256 values of a row, this many bytes each.
pub const B12_BLOCK: usize = 256;
pub const B12_REC: usize = 400;

/// Bytes of a BF16 matrix [rows, k] as B12 records (without the side area of exception records).
pub fn b12_bytes(rows: usize, k: usize) -> usize {
    rows * (k / B12_BLOCK) * B12_REC
}

/// [`skinny`] with W as B12 records `w` ([n, k / 256]; `side`: the exception records' BF16 values, 0 for none):
/// the bits of the BF16 matrix they stand for. k % 256 == 0.
#[allow(clippy::too_many_arguments)]
pub fn skinny12(s: &Stream, x: u64, ldx: usize, w: u64, side: u64, cols: usize, k: usize, y: u64, ldy: usize, m: usize, split: bool) -> Result<()> {
    go!("m5_skinny12", ffi::quench6k_m5_skinny12(f(x), n(ldx), b(w), side as *const u16, n(cols), n(k), fm(y), n(ldy), n(m), split as c_int, s.raw()))
}

/// B12 records of the BF16 matrix `w` [rows, k] into `rec` ([`b12_bytes`]); an exception record (more than 16
/// distinct high bytes) takes the next index of the device i32 `count` (not reset) and its values go to `side`
/// (BF16 [cap, 256]) when the index is below `cap`.
#[allow(clippy::too_many_arguments)]
pub fn b12_encode(s: &Stream, w: u64, rows: usize, k: usize, rec: u64, side: u64, cap: usize, count: u64) -> Result<()> {
    go!("m5_b12_encode", ffi::quench6k_m5_b12_encode(w as *const u16, n(rows), n(k), rec as *mut u8, side as *mut u16, n(cap), im(count), s.raw()))
}

/// Adds to the device i32 `bad` the number of values of `w` (BF16 [rows, k]) that the B12 records `rec` (side
/// area `side` of `cap` records) decode to differently, decoding as the GEMMs do.
#[allow(clippy::too_many_arguments)]
pub fn b12_check(s: &Stream, rec: u64, side: u64, cap: usize, w: u64, rows: usize, k: usize, bad: u64) -> Result<()> {
    go!("m5_b12_check", ffi::quench6k_m5_b12_check(b(rec), side as *const u16, n(cap), w as *const u16, n(rows), n(k), im(bad), s.raw()))
}

/// A matrix of the narrow GEMV ([`nv`]): Y [m, n] at `y` (row stride `ldy`) = X . W^T, W in format `fmt`
/// ([`NV_BF16`], [`NV_MX8`]: `we` the E8M0 exponents, [`NV_B12`]: `we` the side area), with epilogue `epi`
/// ([`NV_STORE`], [`NV_ACT`]: relu(c tanh(y / c))^2, [`NV_ROUTER`]: the router's s = sigmoid(y) at y[t, e] and
/// s + bias[e] at y[t, NE + e]; n = NE).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NvPart {
    pub w: u64,
    pub we: u64,
    pub bias: u64,
    pub y: u64,
    pub n: c_int,
    pub ldy: c_int,
    pub fmt: c_int,
    pub epi: c_int,
    /// X as it is (FP32), not as its hi + lo parts (the router).
    pub raw: c_int,
    pub c: f32,
}

pub const NV_BF16: c_int = 0;
pub const NV_MX8: c_int = 1;
pub const NV_B12: c_int = 2;
pub const NV_STORE: c_int = 0;
pub const NV_ACT: c_int = 1;
pub const NV_ROUTER: c_int = 2;
/// Most parts per [`nv`] launch.
pub const NV_PARTS: usize = 4;

impl NvPart {
    pub fn new(w: u64, we: u64, fmt: c_int, n: usize, y: u64, ldy: usize) -> Self {
        Self { w, we, bias: 0, y, n: n as c_int, ldy: ldy as c_int, fmt, epi: NV_STORE, raw: 0, c: 0.0 }
    }
}

/// Narrow GEMV for decode-sized steps: each part's Y [m, n] = X [m, k] (FP32, 16-byte aligned rows; as BF16 hi + lo
/// parts, `split` false: hi) . W^T with FP32 FMAs; k a multiple of 256. A row's bits do not depend on `m` or on the
/// other parts (see `kernels/mistral5.cu`).
pub fn nv(s: &Stream, x: u64, ldx: usize, k: usize, m: usize, split: bool, parts: &[NvPart]) -> Result<()> {
    go!("m5_nv", ffi::quench6k_m5_nv(f(x), n(ldx), n(k), n(m), split as c_int, parts.as_ptr(), parts.len() as c_int, s.raw()))
}

/// The router's top-k from the logits `sk` ([`router_scratch_bytes`]: s and s + bias per row, e.g. [`nv`]'s router
/// part) and, with `offsets` != 0, the MoE plan ([`moe_plan`]): what [`router`] / [`router_plan`] do after the logits.
pub fn router_select(s: &Stream, sk: u64, rscale: f32, t: usize, ids: u64, wts: u64, offsets: u64, pair_tok: u64, pair_of: u64) -> Result<()> {
    go!("m5_router_select", ffi::quench6k_m5_router_select(fm(sk), rscale, n(t), im(ids), fm(wts), im(offsets), im(pair_tok), im(pair_of), s.raw()))
}

/// The K slices [`nv`] splits a matrix [n, k] into (its sums' order).
pub fn nv_ks(rows: usize, k: usize) -> usize {
    unsafe { ffi::quench6k_m5_nv_ks(n(rows), n(k)) as usize }
}

/// B12 records [rows, k / 256] (with their side area) -> BF16 [rows, ldo] at `out` (16-byte aligned, ldo a multiple of 8).
pub fn b12_decode(s: &Stream, rec: u64, side: u64, rows: usize, k: usize, out: u64, ldo: usize) -> Result<()> {
    go!("m5_b12_decode", ffi::quench6k_m5_b12_decode(b(rec), side as *const u16, n(rows), n(k), out as *mut u16, n(ldo), s.raw()))
}

/// [`skinny`] with the dense FFN activation relu(c tanh(y / c))^2 applied to Y (the bits of [`act`] after it).
#[allow(clippy::too_many_arguments)]
pub fn skinny_act(s: &Stream, x: u64, ldx: usize, w: u64, cols: usize, k: usize, y: u64, ldy: usize, m: usize, split: bool, act_c: f32) -> Result<()> {
    go!("m5_skinny_act", ffi::quench6k_m5_skinny_act(f(x), n(ldx), p(w), n(cols), n(k), fm(y), n(ldy), n(m), split as c_int, act_c, s.raw()))
}

/// [`skinny8`] with the activation of [`skinny_act`].
#[allow(clippy::too_many_arguments)]
pub fn skinny8_act(s: &Stream, x: u64, ldx: usize, w: u64, we: u64, cols: usize, k: usize, y: u64, ldy: usize, m: usize, split: bool, act_c: f32) -> Result<()> {
    go!("m5_skinny8_act", ffi::quench6k_m5_skinny8_act(f(x), n(ldx), b(w), b(we), n(cols), n(k), fm(y), n(ldy), n(m), split as c_int, act_c, s.raw()))
}

/// fc1 [`expert_gemv`] with [`mxfp8_rows`] of its input rows (on load) and of its output rows (in the
/// epilogue): the bits of mxfp8_rows -> expert_gemv -> mxfp8_rows.
#[allow(clippy::too_many_arguments)]
pub fn expert_gemv_fc1_mx(s: &Stream, x: u64, ldx: usize, pair_tok: u64, plan: u64, pairs: usize, wc: u64, ws: u64, rows: usize, k: usize, clamp_c: f32, y: u64, ldy: usize) -> Result<()> {
    go!(
        "m5_expert_gemv",
        ffi::quench6k_m5_expert_gemv(2, f(x), n(ldx), i(pair_tok), i(plan), n(pairs), b(wc), b(ws), n(rows), n(k), clamp_c, fm(y), n(ldy), s.raw())
    )
}

/// The decode form of [`expert_gemm`] (the same bits) for `pairs` = T * KE pairs, a grid over the active
/// experts only; best for a few tokens.
#[allow(clippy::too_many_arguments)]
pub fn expert_gemv(
    s: &Stream,
    fc1: bool,
    x: u64,
    ldx: usize,
    pair_tok: u64,
    plan: u64,
    pairs: usize,
    wc: u64,
    ws: u64,
    rows: usize,
    k: usize,
    clamp_c: f32,
    y: u64,
    ldy: usize,
) -> Result<()> {
    go!(
        "m5_expert_gemv",
        ffi::quench6k_m5_expert_gemv(
            if fc1 { 0 } else { 1 },
            f(x),
            n(ldx),
            i(pair_tok),
            i(plan),
            n(pairs),
            b(wc),
            b(ws),
            n(rows),
            n(k),
            clamp_c,
            fm(y),
            n(ldy),
            s.raw()
        )
    )
}

/// Dynamic MXFP8 of FP32 rows x [rows, cols] as E4M3 codes [rows, cols] (row stride `ldc`) and E8M0 exponents
/// [rows, cols / 32] (row stride `lde`): the values of [`mxfp8_rows`] (code x 2^(exponent - 127)).
pub fn mx8q(s: &Stream, x: u64, ldx: usize, rows: usize, cols: usize, codes: u64, ldc: usize, exps: u64, lde: usize) -> Result<()> {
    go!("m5_mx8q", ffi::quench6k_m5_mx8q(f(x), n(ldx), n(rows), n(cols), bm(codes), n(ldc), bm(exps), n(lde), s.raw()))
}

/// Length (i32) of the tile list [`em_tiles`] writes for `pairs` pairs.
pub fn em_tiles_len(pairs: usize) -> usize {
    4 + 4 * unsafe { ffi::quench6k_m5_em_max_tiles(n(pairs)) as usize }
}

/// The tensor-core expert GEMMs' tile list from the MoE plan ([`moe_plan`]).
pub fn em_tiles(s: &Stream, plan: u64, tiles: u64) -> Result<()> {
    go!("m5_em_tiles", ffi::quench6k_m5_em_tiles(i(plan), im(tiles), s.raw()))
}

/// Grouped expert GEMM on the block-scaled tensor cores: MXFP8 activations (codes `xc` [rows, k], E8M0 exponents
/// `xe` [rows, k / 32]) x the MXFP4 weights, FP32 accumulation; tiles from [`em_tiles`]. fc1 (`fc1` true): x rows by
/// pair_tok, output BF16-rounded, relu(c tanh(y / c))^2, then MXFP8 per 32 as codes `yc` [pairs, rows] and exponents
/// `ye` [pairs, rows / 32]; fc2: x rows = pairs, FP32 output y [pairs, rows] (row stride `ldy`).
#[allow(clippy::too_many_arguments)]
pub fn expert_mma(s: &Stream, fc1: bool, xc: u64, xe: u64, pair_tok: u64, tiles: u64, pairs: usize, wc: u64, ws: u64, rows: usize, k: usize, clamp_c: f32, y: u64, ldy: usize, yc: u64, ye: u64) -> Result<()> {
    go!(
        "m5_expert_mma",
        ffi::quench6k_m5_expert_mma(if fc1 { 0 } else { 1 }, b(xc), b(xe), i(pair_tok), i(tiles), n(pairs), b(wc), b(ws), n(rows), n(k), clamp_c, fm(y), n(ldy), bm(yc), bm(ye), s.raw())
    )
}

/// Y [m, n] FP32 (row stride `ldy`) = X . W^T on the block-scaled tensor cores: X as MXFP8 ([`mx8q`]: codes [m, k],
/// exponents [m, k / 32]), W as the stored MXFP8 codes [n, k] and exponents `we` [n, k / 32]; FP32 sums.
/// k % 128 == 0.
#[allow(clippy::too_many_arguments)]
pub fn mx8_gemm(s: &Stream, xc: u64, xe: u64, w: u64, we: u64, y: u64, ldy: usize, m: usize, cols: usize, k: usize) -> Result<()> {
    go!("m5_mx8_gemm", ffi::quench6k_m5_mx8_gemm(b(xc), b(xe), b(w), b(we), fm(y), n(ldy), n(m), n(cols), n(k), s.raw()))
}

/// Floats of the [`gdp_scan_fused`] scratch per token.
pub const GK_ROW: usize = 12;

/// The GDP recurrence for long chunks with the three Householder updates fused (the state is needed only through
/// four dot products per token; the same function as [`gdp_scan`], FP32, different rounding). Normalizes q and k
/// in place in `conv` (as gdp_scan does for long chunks); `gk`: scratch FP32 [t, GH, GK_ROW].
#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_fused(s: &Stream, conv: u64, proj: u64, ld: usize, a_log: u64, dt_bias: u64, gk: u64, state: u64, t: usize, out: u64, ldo: usize) -> Result<()> {
    go!(
        "m5_gdp_scan_fused",
        ffi::quench6k_m5_gdp_scan_fused(fm(conv), f(proj), n(ld), n(G_DECAY_COL), n(G_BETA_COL), f(a_log), f(dt_bias), fm(gk), fm(state), n(t), fm(out), n(ldo), s.raw())
    )
}

/// `y` [m, cols] FP32 (row stride ldy) = x . w^T on the BF16 tensor cores, x BF16 [m, k] (row stride ldx), w BF16
/// [cols, k]; each 64-k tile's partial is added to the FP32 sum in order. k a multiple of 64.
#[allow(clippy::too_many_arguments)]
pub fn bf_gemm(s: &Stream, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, m: usize, cols: usize, k: usize) -> Result<()> {
    go!("m5_bf_gemm", ffi::quench6k_m5_bf_gemm(p(x), n(ldx), p(w), fm(y), n(ldy), n(m), n(cols), n(k), s.raw()))
}
