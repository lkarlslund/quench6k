//! Launchers for the Muse Glimmer 1.5 text kernels (`kernels/muse.cu`) and CPU references for their tests.
//!
//! Pointers are raw device addresses (0 for an absent optional output); every launch is asynchronous on the
//! given stream. The linear layers compute each output element as one FP32 sum over K in a fixed order for any
//! number of rows and any tile configuration, so a row's bits do not depend on the other rows of a launch.

#![allow(clippy::too_many_arguments)]

use std::ffi::{c_int, c_void};

use anyhow::Result;

use crate::{Stream, check};

/// Model width, query heads, key/value heads, head width, MLP width.
pub const D: usize = 6656;
pub const QH: usize = 32;
pub const KVH: usize = 2;
pub const HD: usize = 128;
pub const FF: usize = 19968;
/// The fused attention projection [q | k | v | gate] and its column offsets.
pub const QW: usize = QH * HD;
pub const KCOL: usize = QW;
pub const VCOL: usize = KCOL + KVH * HD;
pub const GCOL: usize = VCOL + KVH * HD;
pub const QKVG: usize = GCOL + QW;
/// BF16 values per KV-cache slot: K of both KV heads, then V of both.
pub const KV_ROW: usize = 2 * KVH * HD;
/// RoPE table entries per row: (cos, sin) pairs.
pub const ROPE_HALF: usize = HD / 2;

/// Tile configurations of the GEMMs (all give the same bits): automatic by rows, 16-row tiles, 128-row tiles.
pub const CFG_AUTO: i32 = 0;
pub const CFG_SMALL: i32 = 1;
pub const CFG_LARGE: i32 = 2;

pub mod ffi {
    use super::*;
    use crate::ffi::{Error, Stream};

    unsafe extern "C" {
        pub fn quench6k_muse_embed(
            tokens: *const i32,
            rows: c_int,
            codes: *const c_void,
            scales: *const c_void,
            ws2: f32,
            eps: f32,
            out: *mut f32,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_rmsnorm(
            x: *const f32,
            ldx: c_int,
            rows: c_int,
            n: c_int,
            gain: *const f32,
            eps: f32,
            out: *mut c_void,
            ldo: c_int,
            out_f: *mut f32,
            ldf: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_norm_add(
            h: *mut f32,
            y: *const f32,
            ldy: c_int,
            rows: c_int,
            n: c_int,
            gain: *const f32,
            eps: f32,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_w4a16(
            a: *const c_void,
            lda: c_int,
            w: *const c_void,
            ws: *const c_void,
            ws2: f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            cfg: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_quantize(
            x: *const f32,
            ldx: c_int,
            rows: c_int,
            k: c_int,
            s_in: f32,
            codes: *mut c_void,
            scales: *mut c_void,
            alpha: *mut f32,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_w4a4(
            a: *const c_void,
            a_s: *const c_void,
            alpha: *const f32,
            w: *const c_void,
            ws: *const c_void,
            ws2: f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            cfg: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_swiglu(
            gu: *const f32,
            rows: c_int,
            ff: c_int,
            out_f: *mut f32,
            out: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_softcap(
            x: *mut f32,
            rows: c_int,
            n: c_int,
            ld: c_int,
            mult: f32,
            cap: f32,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_rope_table(
            pos0: c_int,
            rpos: *const i32,
            rows: c_int,
            theta: f64,
            out: *mut f32,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_attn_prep(
            qkvg: *const f32,
            ld: c_int,
            rows: c_int,
            pos0: c_int,
            rpos: *const i32,
            rseq: *const i32,
            caches: *const u64,
            cache: *mut c_void,
            ring: c_int,
            kv_step: *mut c_void,
            rope: *const f32,
            eps: f32,
            q_scale: f32,
            q: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_ring_store(
            kv_step: *const c_void,
            rows: c_int,
            pos0: c_int,
            ring: c_int,
            cache: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_attn_part_bytes(rows: c_int, gmax: c_int) -> usize;
        pub fn quench6k_muse_attn_groups(window: c_int, max_pos: c_int) -> c_int;
        pub fn quench6k_muse_attn_decode(
            q: *const c_void,
            gate: *const f32,
            ldg: c_int,
            rows: c_int,
            rpos: *const i32,
            rseq: *const i32,
            caches: *const u64,
            ring: c_int,
            window: c_int,
            gmax: c_int,
            part: *mut c_void,
            out: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_attn_verify(
            q: *const c_void,
            gate: *const f32,
            ldg: c_int,
            rows: c_int,
            rpos: *const i32,
            rseq: *const i32,
            caches: *const u64,
            ring: c_int,
            window: c_int,
            gmax: c_int,
            rpc: c_int,
            part: *mut c_void,
            out: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_w4a16_gemv(
            a: *const c_void,
            lda: c_int,
            w: *const c_void,
            ws: *const c_void,
            ws2: f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            cfg: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_w4a4_glu(
            a: *const c_void,
            a_s: *const c_void,
            alpha: *const f32,
            w: *const c_void,
            ws: *const c_void,
            ws2: f32,
            m: c_int,
            n: c_int,
            k: c_int,
            s_out: f32,
            codes: *mut c_void,
            scales: *mut c_void,
            alpha_out: *mut f32,
            cfg: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_nvfp4_to_bf16(
            w: *const c_void,
            ws: *const c_void,
            n: c_int,
            k: c_int,
            glu: c_int,
            out: *mut c_void,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_bf16_glu(
            a: *const c_void,
            lda: c_int,
            wb: *const c_void,
            ws2: f32,
            out: *mut c_void,
            ldo: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_bf16_gemm(
            a: *const c_void,
            lda: c_int,
            wb: *const c_void,
            ws2: f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            cfg: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_norm_fused(
            h: *mut f32,
            y: *const f32,
            ldy: c_int,
            post_gain: *const f32,
            post_eps: f32,
            gain: *const f32,
            eps: f32,
            rows: c_int,
            n: c_int,
            out: *mut c_void,
            ldo: c_int,
            s_in: f32,
            codes: *mut c_void,
            scales: *mut c_void,
            alpha: *mut f32,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_w4a4_gemv(
            a: *const c_void,
            a_s: *const c_void,
            alpha: *const f32,
            w: *const c_void,
            ws: *const c_void,
            ws2: f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            cfg: c_int,
            st: Stream,
        ) -> Error;
        pub fn quench6k_muse_attention(
            q: *const c_void,
            gate: *const f32,
            ldg: c_int,
            rows: c_int,
            pos0: c_int,
            cache: *const c_void,
            ring: c_int,
            window: c_int,
            kv_step: *const c_void,
            out: *mut c_void,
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

/// An NVFP4 matrix [n, k] on the device: E2M1 codes [n, k / 2], E4M3 block scales [n, k / 16], global scale.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4 {
    pub codes: u64,
    pub scales: u64,
    pub ws2: f32,
    pub n: usize,
    pub k: usize,
}

/// FP32 rows [rows, D] = the embedding rows of `tokens` (device i32; rows with a negative id are left as they
/// are), dequantized in FP32 and RMS-normalized without a gain.
pub fn embed(
    s: &Stream,
    tokens: u64,
    rows: usize,
    table: &Nvfp4,
    eps: f32,
    out: u64,
) -> Result<()> {
    assert_eq!((table.k, table.ws2.is_finite()), (D, true));
    go!(
        "muse_embed",
        ffi::quench6k_muse_embed(
            tokens as *const i32,
            n(rows),
            p(table.codes),
            p(table.scales),
            table.ws2,
            eps,
            fm(out),
            s.raw()
        )
    )
}

/// y = x / sqrt(mean(x^2) + eps) * gain (FP32 gain [n]) -> BF16 `out` (stride ldo) and / or FP32 `out_f` (ldf).
pub fn rmsnorm(
    s: &Stream,
    x: u64,
    ldx: usize,
    rows: usize,
    cols: usize,
    gain: u64,
    eps: f32,
    out: u64,
    ldo: usize,
    out_f: u64,
    ldf: usize,
) -> Result<()> {
    go!(
        "muse_rmsnorm",
        ffi::quench6k_muse_rmsnorm(
            f(x),
            n(ldx),
            n(rows),
            n(cols),
            f(gain),
            eps,
            pm(out),
            n(ldo),
            fm(out_f),
            n(ldf),
            s.raw()
        )
    )
}

/// h [rows, cols] += y / sqrt(mean(y^2) + eps) * gain.
pub fn norm_add(
    s: &Stream,
    h: u64,
    y: u64,
    ldy: usize,
    rows: usize,
    cols: usize,
    gain: u64,
    eps: f32,
) -> Result<()> {
    go!(
        "muse_norm_add",
        ffi::quench6k_muse_norm_add(fm(h), f(y), n(ldy), n(rows), n(cols), f(gain), eps, s.raw())
    )
}

/// y [m, w.n] (FP32, ldy) = BF16 a [m, w.k] (lda) times the NVFP4 matrix, times ws2.
pub fn w4a16(
    s: &Stream,
    a: u64,
    lda: usize,
    w: &Nvfp4,
    y: u64,
    ldy: usize,
    m: usize,
    cfg: i32,
) -> Result<()> {
    go!(
        "muse_w4a16",
        ffi::quench6k_muse_w4a16(
            p(a),
            n(lda),
            p(w.codes),
            p(w.scales),
            w.ws2,
            fm(y),
            n(ldy),
            n(m),
            n(w.n),
            n(w.k),
            cfg,
            s.raw()
        )
    )
}

/// NVFP4 activations of FP32 rows x [rows, k]: codes [rows, k / 2], E4M3 block scales [rows, k / 16] and the
/// rows' dequantization factors alpha [rows]. `s_in` > 0: static (global g = 1 / s_in, alpha = s_in); 0:
/// dynamic per row (g = 2688 / amax, alpha = amax / 2688).
pub fn quantize(
    s: &Stream,
    x: u64,
    ldx: usize,
    rows: usize,
    k: usize,
    s_in: f32,
    codes: u64,
    scales: u64,
    alpha: u64,
) -> Result<()> {
    go!(
        "muse_quantize",
        ffi::quench6k_muse_quantize(
            f(x),
            n(ldx),
            n(rows),
            n(k),
            s_in,
            pm(codes),
            pm(scales),
            fm(alpha),
            s.raw()
        )
    )
}

/// y [m, w.n] (FP32, ldy) = NVFP4 activations (codes, scales, alpha) times the NVFP4 matrix, times alpha x ws2.
pub fn w4a4(
    s: &Stream,
    a: u64,
    a_s: u64,
    alpha: u64,
    w: &Nvfp4,
    y: u64,
    ldy: usize,
    m: usize,
    cfg: i32,
) -> Result<()> {
    go!(
        "muse_w4a4",
        ffi::quench6k_muse_w4a4(
            p(a),
            p(a_s),
            f(alpha),
            p(w.codes),
            p(w.scales),
            w.ws2,
            fm(y),
            n(ldy),
            n(m),
            n(w.n),
            n(w.k),
            cfg,
            s.raw()
        )
    )
}

/// The gate/up W4A4 GEMM (`w` = [gate; up], 2 ff rows) with SwiGLU and the static quantizer (`s_out`) fused into
/// its epilogue: the down projection's input codes [m, ff/2], scales [m, ff/16] and alpha [m] (= `s_out`), the
/// bits of [`w4a4`] + [`swiglu`] + [`quantize`]. The outputs must not alias the inputs.
#[allow(clippy::too_many_arguments)]
pub fn w4a4_glu(
    s: &Stream,
    a: u64,
    a_s: u64,
    alpha: u64,
    w: &Nvfp4,
    m: usize,
    s_out: f32,
    codes: u64,
    scales: u64,
    alpha_out: u64,
    cfg: i32,
) -> Result<()> {
    go!(
        "muse_w4a4_glu",
        ffi::quench6k_muse_w4a4_glu(
            p(a),
            p(a_s),
            f(alpha),
            p(w.codes),
            p(w.scales),
            w.ws2,
            n(m),
            n(w.n),
            n(w.k),
            s_out,
            pm(codes),
            pm(scales),
            fm(alpha_out),
            cfg,
            s.raw()
        )
    )
}

/// act [rows, ff] = silu(gu[:, ..ff]) * gu[:, ff..] (FP32) -> FP32 `out_f` and / or BF16 `out`.
pub fn swiglu(s: &Stream, gu: u64, rows: usize, ff: usize, out_f: u64, out: u64) -> Result<()> {
    go!(
        "muse_swiglu",
        ffi::quench6k_muse_swiglu(f(gu), n(rows), n(ff), fm(out_f), pm(out), s.raw())
    )
}

/// x = cap * tanh(x * mult / cap) in place.
pub fn softcap(
    s: &Stream,
    x: u64,
    rows: usize,
    cols: usize,
    ld: usize,
    mult: f32,
    cap: f32,
) -> Result<()> {
    go!(
        "muse_softcap",
        ffi::quench6k_muse_softcap(fm(x), n(rows), n(cols), n(ld), mult, cap, s.raw())
    )
}

/// (cos, sin) FP32 pairs [rows, ROPE_HALF] of positions pos0 .. pos0 + rows at base `theta` (computed in FP64).
pub fn rope_table(s: &Stream, pos0: usize, rows: usize, theta: f64, out: u64) -> Result<()> {
    rope_table_at(s, pos0, 0, rows, theta, out)
}

/// The RoPE table of rows at positions rpos[r] (device I32 [rows]; 0: pos0 + r).
pub fn rope_table_at(
    s: &Stream,
    pos0: usize,
    rpos: u64,
    rows: usize,
    theta: f64,
    out: u64,
) -> Result<()> {
    go!(
        "muse_rope_table",
        ffi::quench6k_muse_rope_table(
            n(pos0),
            rpos as *const i32,
            n(rows),
            theta,
            fm(out),
            s.raw()
        )
    )
}

/// Where a step's rows are and where their keys and values go ([`attn_prep_map`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct RowMap {
    /// Row r is at position rpos[r] (device I32 [rows]) or, with rpos 0, at pos0 + r.
    pub pos0: usize,
    pub rpos: u64,
    /// Row r belongs to sequence rseq[r] (device I32 [rows]; 0: sequence 0) whose cache is caches[seq] (device U64
    /// table; 0: `cache` for every row).
    pub rseq: u64,
    pub caches: u64,
    pub cache: u64,
    /// Ring slots of the cache (slot = position mod ring); 0: linear (slot = position).
    pub ring: usize,
    /// Keys and values to row r of this BF16 buffer [rows, KV_ROW] instead of the caches (0: the caches).
    pub kv_step: u64,
}

/// From the fused projection rows `qkvg` [rows, ld] FP32: per-head weightless RMSNorm, queries times `q_scale`,
/// NeoX RoPE from `rope` (0: none), queries to BF16 `q` [rows, QW]; keys and values (BF16) into `cache` at the
/// slots of positions pos0 .. pos0 + rows (slot = position mod `ring`; ring 0: the position).
pub fn attn_prep(
    s: &Stream,
    qkvg: u64,
    ld: usize,
    rows: usize,
    pos0: usize,
    rope: u64,
    eps: f32,
    q_scale: f32,
    q: u64,
    cache: u64,
    ring: usize,
) -> Result<()> {
    let map = RowMap {
        pos0,
        cache,
        ring,
        ..Default::default()
    };
    attn_prep_map(s, qkvg, ld, rows, &map, rope, eps, q_scale, q)
}

/// [`attn_prep`] with the rows placed by `map`.
pub fn attn_prep_map(
    s: &Stream,
    qkvg: u64,
    ld: usize,
    rows: usize,
    map: &RowMap,
    rope: u64,
    eps: f32,
    q_scale: f32,
    q: u64,
) -> Result<()> {
    go!(
        "muse_attn_prep",
        ffi::quench6k_muse_attn_prep(
            f(qkvg),
            n(ld),
            n(rows),
            n(map.pos0),
            map.rpos as *const i32,
            map.rseq as *const i32,
            map.caches as *const u64,
            pm(map.cache),
            n(map.ring),
            pm(map.kv_step),
            f(rope),
            eps,
            q_scale,
            pm(q),
            s.raw()
        )
    )
}

/// Rows [max(0, rows - ring), rows) of a step's keys and values `kv_step` (positions pos0 + r) into the ring.
pub fn ring_store(
    s: &Stream,
    kv_step: u64,
    rows: usize,
    pos0: usize,
    ring: usize,
    cache: u64,
) -> Result<()> {
    go!(
        "muse_ring_store",
        ffi::quench6k_muse_ring_store(p(kv_step), n(rows), n(pos0), n(ring), pm(cache), s.raw())
    )
}

/// Causal attention of rows at positions pos0 .. pos0 + rows over `cache` (ring / linear as in [`attn_prep`]),
/// each query seeing the `window` keys up to itself (0: all); out [rows, QW] = bf16(o * sigmoid(gate)), gate FP32
/// [rows, QW] (row stride ldg). With `kv_step`, keys at positions >= pos0 are row (position - pos0) of that
/// buffer (a big step's own keys; the earlier ones in the ring).
pub fn attention(
    s: &Stream,
    q: u64,
    gate: u64,
    ldg: usize,
    rows: usize,
    pos0: usize,
    cache: u64,
    ring: usize,
    window: usize,
    kv_step: u64,
    out: u64,
) -> Result<()> {
    go!(
        "muse_attention",
        ffi::quench6k_muse_attention(
            p(q),
            f(gate),
            n(ldg),
            n(rows),
            n(pos0),
            p(cache),
            n(ring),
            n(window),
            p(kv_step),
            pm(out),
            s.raw()
        )
    )
}

/// CPU references (bit-exact where the kernels use only correctly rounded operations; FP64 otherwise).
pub mod reference {
    use crate::bf16;

    /// Deterministic xorshift generator for test data.
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        pub fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Uniform in [lo, hi).
        pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            lo + (hi - lo) * u
        }
        pub fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..n).map(|_| self.uniform(lo, hi)).collect()
        }
        pub fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| (self.next_u64() >> 56) as u8).collect()
        }
    }

    /// E2M1 value of a 4-bit code (bit 3 the sign).
    pub fn e2m1_value(c: u8) -> f32 {
        let a = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
        if c & 8 != 0 { -a } else { a }
    }

    /// E2M1 code of x, round to nearest even on the grid, saturating at 6 (the kernels' thresholds).
    pub fn e2m1_code(x: f32) -> u8 {
        let a = x.abs();
        let c = (a > 0.25) as u8
            + (a >= 0.75) as u8
            + (a > 1.25) as u8
            + (a >= 1.75) as u8
            + (a > 2.5) as u8
            + (a >= 3.5) as u8
            + (a > 5.0) as u8;
        c | if x < 0.0 && c != 0 { 8 } else { 0 }
    }

    /// E4M3 (fn) value of a code (0x7f / 0xff: NaN).
    pub fn e4m3_value(b: u8) -> f32 {
        let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
        let e = ((b >> 3) & 0xf) as i32;
        let m = (b & 7) as f32;
        if e == 15 && (b & 7) == 7 {
            return f32::NAN;
        }
        if e == 0 {
            s * m / 8.0 * 2f32.powi(-6)
        } else {
            s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
        }
    }

    /// E4M3 code of x, round to nearest even, saturating to +-448.
    pub fn e4m3_code(x: f32) -> u8 {
        if x.is_nan() {
            return 0x7f;
        }
        let sign = ((x.to_bits() >> 24) & 0x80) as u8;
        let a = x.abs();
        if a >= 448.0 {
            return sign | 0x7e;
        }
        if a < 2f32.powi(-6) {
            return sign | (a * 512.0).round_ties_even() as u8;
        }
        let bits = a.to_bits();
        let t = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20;
        sign | (t - (120 << 3)).min(0x7e) as u8
    }

    /// NVFP4 rows [n, k] -> FP32 (e2m1 x e4m3 x ws2, exact but for the last product's rounding).
    pub fn nvfp4_dequant(codes: &[u8], scales: &[u8], ws2: f32, k: usize) -> Vec<f32> {
        let rows = codes.len() * 2 / k;
        let mut out = Vec::with_capacity(rows * k);
        for r in 0..rows {
            for i in 0..k {
                let b = codes[r * k / 2 + i / 2];
                let c = if i % 2 == 0 { b & 15 } else { b >> 4 };
                out.push(e2m1_value(c) * e4m3_value(scales[r * k / 16 + i / 16]) * ws2);
            }
        }
        out
    }

    /// The NVFP4 activation quantizer of one row (the kernel's arithmetic: every step correctly rounded FP32).
    /// Returns codes [k / 2], E4M3 scales [k / 16], alpha.
    pub fn quantize_row(x: &[f32], s_in: f32) -> (Vec<u8>, Vec<u8>, f32) {
        let k = x.len();
        let (g, alpha) = if s_in > 0.0 {
            (1.0 / s_in, s_in)
        } else {
            let am = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let g = if am > 0.0 {
                (2688.0 / am).min(f32::MAX)
            } else {
                f32::MAX
            };
            (g, am / 2688.0)
        };
        let mut codes = vec![0u8; k / 2];
        let mut scales = vec![0u8; k / 16];
        for b in 0..k / 16 {
            let v = &x[16 * b..16 * b + 16];
            let am = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let sbf = (g * (am * (1.0f32 / 6.0))).min(448.0);
            let sc = e4m3_code(sbf);
            let sb = e4m3_value(sc);
            scales[b] = sc;
            if sb > 0.0 {
                let inv = 1.0 / (sb * alpha);
                for (i, &xi) in v.iter().enumerate() {
                    let q = (xi * inv).clamp(-6.0, 6.0);
                    codes[8 * b + i / 2] |= e2m1_code(q) << (4 * (i % 2));
                }
            }
        }
        (codes, scales, alpha)
    }

    /// Dequantized activations of [`quantize_row`] in FP64: q x sb x alpha.
    pub fn act_dequant(codes: &[u8], scales: &[u8], alpha: f32) -> Vec<f64> {
        let k = codes.len() * 2;
        (0..k)
            .map(|i| {
                let b = codes[i / 2];
                let c = if i % 2 == 0 { b & 15 } else { b >> 4 };
                e2m1_value(c) as f64 * e4m3_value(scales[i / 16]) as f64 * alpha as f64
            })
            .collect()
    }

    /// y = x W^T in FP64 for FP64 rows x [m, k] and FP32-valued W [n, k].
    pub fn matmul_f64(x: &[f64], w: &[f32], k: usize) -> Vec<f64> {
        let m = x.len() / k;
        let nn = w.len() / k;
        let mut y = vec![0.0; m * nn];
        for r in 0..m {
            for c in 0..nn {
                y[r * nn + c] = (0..k).map(|i| x[r * k + i] * w[c * k + i] as f64).sum();
            }
        }
        y
    }

    /// RMSNorm in FP64: x / sqrt(mean(x^2) + eps) * gain.
    pub fn rmsnorm_f64(x: &[f32], gain: &[f32], eps: f64) -> Vec<f64> {
        let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
        let r = 1.0 / (ms + eps).sqrt();
        x.iter()
            .zip(gain)
            .map(|(&v, &g)| v as f64 * r * g as f64)
            .collect()
    }

    /// NeoX RoPE (pairs j, j + 64) of one head in FP64 at position `pos`, base `theta`.
    pub fn rope_f64(x: &mut [f64], pos: usize, theta: f64) {
        let h = x.len() / 2;
        for j in 0..h {
            let a = pos as f64 * theta.powf(-(2.0 * j as f64) / x.len() as f64);
            let (s, c) = a.sin_cos();
            let (x1, x2) = (x[j], x[j + h]);
            x[j] = x1 * c - x2 * s;
            x[j + h] = x2 * c + x1 * s;
        }
    }

    pub fn rb(x: f32) -> f32 {
        bf16::round(x)
    }

    /// Attention of one query head row q [HD] over keys / values [n][HD] (FP64, softmax scale 1/sqrt(HD)).
    pub fn attend_f64(q: &[f64], keys: &[Vec<f64>], vals: &[Vec<f64>]) -> Vec<f64> {
        let hd = q.len();
        let sc: Vec<f64> = keys
            .iter()
            .map(|k| k.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt())
            .collect();
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
        let l: f64 = p.iter().sum();
        (0..hd)
            .map(|d| p.iter().zip(vals).map(|(w, v)| w * v[d]).sum::<f64>() / l)
            .collect()
    }
}

/// Bytes of [`attn_decode`]'s partials for `rows` rows of up to `gmax` key groups.
pub fn attn_part_bytes(rows: usize, gmax: usize) -> usize {
    unsafe { ffi::quench6k_muse_attn_part_bytes(n(rows), n(gmax)) }
}

/// Key groups of one row at most: the window's (window > 0), else those of positions up to `max_pos`.
pub fn attn_groups(window: usize, max_pos: usize) -> usize {
    unsafe { ffi::quench6k_muse_attn_groups(n(window), n(max_pos)) as usize }
}

/// [`attention`] for rows placed anywhere (`map`'s positions, sequences and caches; their keys already in the
/// caches), split over (row, KV head, key group) and folded per row in order: the same bits as [`attention`].
/// `gmax` >= [`attn_groups`] of the rows; `part` holds [`attn_part_bytes`].
pub fn attn_decode(
    s: &Stream,
    q: u64,
    gate: u64,
    ldg: usize,
    rows: usize,
    map: &RowMap,
    window: usize,
    gmax: usize,
    part: u64,
    out: u64,
) -> Result<()> {
    assert!(
        map.rpos != 0 && map.caches != 0 && map.kv_step == 0,
        "attn_decode reads positions and caches from the device"
    );
    go!(
        "muse_attn_decode",
        ffi::quench6k_muse_attn_decode(
            p(q),
            f(gate),
            n(ldg),
            n(rows),
            map.rpos as *const i32,
            map.rseq as *const i32,
            map.caches as *const u64,
            n(map.ring),
            n(window),
            n(gmax),
            pm(part),
            pm(out),
            s.raw()
        )
    )
}

/// [`attn_decode`] with the key / value tiles shared by up to `rpc` (2 or 4) consecutive rows of a sequence: the
/// same partials and output, for verification steps.
#[allow(clippy::too_many_arguments)]
pub fn attn_verify(
    s: &Stream,
    q: u64,
    gate: u64,
    ldg: usize,
    rows: usize,
    map: &RowMap,
    window: usize,
    gmax: usize,
    rpc: usize,
    part: u64,
    out: u64,
) -> Result<()> {
    assert!(
        map.rpos != 0 && map.caches != 0 && map.kv_step == 0,
        "attn_verify reads positions and caches from the device"
    );
    go!(
        "muse_attn_verify",
        ffi::quench6k_muse_attn_verify(
            p(q),
            f(gate),
            n(ldg),
            n(rows),
            map.rpos as *const i32,
            map.rseq as *const i32,
            map.caches as *const u64,
            n(map.ring),
            n(window),
            n(gmax),
            n(rpc),
            pm(part),
            pm(out),
            s.raw()
        )
    )
}

/// [`w4a16`] for up to 16 rows on the GEMV kernels (the same bits); `cfg` 0: automatic, else a variant (benches).
pub fn w4a16_gemv(
    s: &Stream,
    a: u64,
    lda: usize,
    w: &Nvfp4,
    y: u64,
    ldy: usize,
    m: usize,
    cfg: i32,
) -> Result<()> {
    go!(
        "muse_w4a16_gemv",
        ffi::quench6k_muse_w4a16_gemv(
            p(a),
            n(lda),
            p(w.codes),
            p(w.scales),
            w.ws2,
            fm(y),
            n(ldy),
            n(m),
            n(w.n),
            n(w.k),
            cfg,
            s.raw()
        )
    )
}

/// [`w4a4`] for up to 16 rows on the GEMV kernels (the same bits); `cfg` 0: automatic, else a variant (benches).
pub fn w4a4_gemv(
    s: &Stream,
    codes: u64,
    scales: u64,
    alpha: u64,
    w: &Nvfp4,
    y: u64,
    ldy: usize,
    m: usize,
    cfg: i32,
) -> Result<()> {
    go!(
        "muse_w4a4_gemv",
        ffi::quench6k_muse_w4a4_gemv(
            p(codes),
            p(scales),
            f(alpha),
            p(w.codes),
            p(w.scales),
            w.ws2,
            fm(y),
            n(ldy),
            n(m),
            n(w.n),
            n(w.k),
            cfg,
            s.raw()
        )
    )
}

/// The NVFP4 matrix decoded to BF16 [n, k] at `out` (exact; the values the W4A16 kernels use).
/// `glu`: the rows of [gate; up] in the GLU order of [`bf16_glu`].
pub fn nvfp4_to_bf16(s: &Stream, w: &Nvfp4, glu: bool, out: u64) -> Result<()> {
    go!(
        "muse_nvfp4_to_bf16",
        ffi::quench6k_muse_nvfp4_to_bf16(
            p(w.codes),
            p(w.scales),
            n(w.n),
            n(w.k),
            glu as c_int,
            pm(out),
            s.raw()
        )
    )
}

/// The gate/up projection ([gate; up] `w`, decoded by [`nvfp4_to_bf16`] with `glu` at `wb`) with SwiGLU fused:
/// BF16 act [m, n / 2] at `out` (row stride `ldo`), the bits of [`w4a16`] + [`swiglu`]'s BF16 output.
#[allow(clippy::too_many_arguments)]
pub fn bf16_glu(
    s: &Stream,
    a: u64,
    lda: usize,
    w: &Nvfp4,
    wb: u64,
    out: u64,
    ldo: usize,
    m: usize,
) -> Result<()> {
    go!(
        "muse_bf16_glu",
        ffi::quench6k_muse_bf16_glu(
            p(a),
            n(lda),
            p(wb),
            w.ws2,
            pm(out),
            n(ldo),
            n(m),
            n(w.n),
            n(w.k),
            s.raw()
        )
    )
}

/// [`w4a16`] with the weights decoded to BF16 first ([`nvfp4_to_bf16`] of `w` at `wb`): the same bits, faster for
/// many rows. `cfg` 0: automatic, else a tile variant (benches).
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemm(
    s: &Stream,
    a: u64,
    lda: usize,
    w: &Nvfp4,
    wb: u64,
    y: u64,
    ldy: usize,
    m: usize,
    cfg: i32,
) -> Result<()> {
    go!(
        "muse_bf16_gemm",
        ffi::quench6k_muse_bf16_gemm(
            p(a),
            n(lda),
            p(wb),
            w.ws2,
            fm(y),
            n(ldy),
            n(m),
            n(w.n),
            n(w.k),
            cfg,
            s.raw()
        )
    )
}

/// Where [`norm_fused`] puts the normed rows.
#[derive(Clone, Copy, Debug)]
pub enum NormOut {
    /// BF16 [rows, n] with row stride `ld`.
    Bf16 { out: u64, ld: usize },
    /// NVFP4 like [`quantize`] (`s_in` > 0 static, 0 dynamic): codes [rows, n/2], scales [rows, n/16], alpha [rows].
    Codes {
        codes: u64,
        scales: u64,
        alpha: u64,
        s_in: f32,
    },
}

/// The residual add of a sandwich norm (`add` = (y, ldy, post_gain, post_eps): h += norm(y) * post_gain, as
/// [`norm_add`]), then the RMS norm of h [rows, n] with `gain` into `out`: the bits of [`norm_add`] + [`rmsnorm`]
/// (+ [`quantize`]).
#[allow(clippy::too_many_arguments)]
pub fn norm_fused(
    s: &Stream,
    h: u64,
    add: Option<(u64, usize, u64, f32)>,
    gain: u64,
    eps: f32,
    rows: usize,
    cols: usize,
    out: NormOut,
) -> Result<()> {
    let (y, ldy, pg, pe) = add.unwrap_or((0, 0, 0, 0.0));
    let (o, ldo, s_in, codes, scales, alpha) = match out {
        NormOut::Bf16 { out, ld } => (out, ld, 0.0, 0, 0, 0),
        NormOut::Codes {
            codes,
            scales,
            alpha,
            s_in,
        } => (0, 0, s_in, codes, scales, alpha),
    };
    go!(
        "muse_norm_fused",
        ffi::quench6k_muse_norm_fused(
            fm(h),
            f(y),
            n(ldy),
            f(pg),
            pe,
            f(gain),
            eps,
            n(rows),
            n(cols),
            pm(o),
            n(ldo),
            s_in,
            pm(codes),
            pm(scales),
            fm(alpha),
            s.raw()
        )
    )
}
