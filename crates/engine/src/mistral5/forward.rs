//! The Mistral 5 Nano forward pass: one sequence, chunks of tokens in order. Every op is row-independent and
//! deterministic (the GDP recurrence is the exact sequential one, attention and the indexer run per query, the
//! expert GEMMs per (token, expert) pair), so the result for a token does not depend on how the sequence is
//! split into chunks: prefill and decode give the same bits.
//!
//! Precision: FP32 residual streams, FP32 projection outputs (BF16 inputs into the GEMMs), the exact FP32 GDP
//! recurrence, an FP8 KV cache and an FP8 indexer (as trained: E4M3 with a power-of-two scale per 128 values),
//! the FP32 sigmoid router, W4A8 routed experts (MXFP8 activations with the scale rounded up, fc1 rounded to
//! BF16 before the clamp) and an FP32 head with a split (hi + lo BF16) final hidden state.

#![allow(clippy::too_many_arguments)]

use anyhow::{Result, ensure};
use quench6k_cuda::kernels::{self as k, WeightFormat};
use quench6k_cuda::mistral5 as m5;
use quench6k_cuda::{DeviceBuffer, Event, Graph, Stream};

use super::{F8Map, Ffn, Mixer, MixerKind, Model};

const F32: usize = 4;
const BF: usize = 2;

/// Per-op timing (`QUENCH6K_M5_PROFILE=1`): every op group synchronized and timed on the host. Slows
/// everything down; only for finding where the time goes.
pub mod prof {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::sync::OnceLock;

    thread_local! {
        static TIMES: RefCell<BTreeMap<&'static str, (f64, u64)>> = const { RefCell::new(BTreeMap::new()) };
    }

    /// QUENCH6K_M5_KNOCKOUT=label[,label..]: skip those op groups (timing studies only: the output is wrong).
    pub fn knocked_out(label: &str) -> bool {
        static K: OnceLock<Vec<String>> = OnceLock::new();
        K.get_or_init(|| std::env::var("QUENCH6K_M5_KNOCKOUT").map(|v| v.split(',').map(str::to_string).collect()).unwrap_or_default())
            .iter()
            .any(|k| k == label)
    }

    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("QUENCH6K_M5_PROFILE").is_ok_and(|v| v == "1"))
    }

    pub fn add(label: &'static str, secs: f64) {
        TIMES.with(|t| {
            let mut t = t.borrow_mut();
            let e = t.entry(label).or_insert((0.0, 0));
            e.0 += secs;
            e.1 += 1;
        });
    }

    pub fn reset() {
        TIMES.with(|t| t.borrow_mut().clear());
    }

    /// Lines "label total_ms calls us_per_call", largest first.
    pub fn report() -> String {
        TIMES.with(|t| {
            let t = t.borrow();
            let mut v: Vec<_> = t.iter().collect();
            v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
            let total: f64 = v.iter().map(|x| x.1.0).sum();
            let mut out = format!("profile total {:.1} ms\n", total * 1e3);
            for (k, (secs, n)) in v {
                out += &format!("{k:>16} {:9.2} ms {:7} calls {:8.1} us\n", secs * 1e3, n, secs * 1e6 / *n as f64);
            }
            out
        })
    }
}

macro_rules! op {
    ($s:expr, $label:expr, $e:expr) => {{
        if prof::knocked_out($label) {
            Ok(())
        } else if prof::on() {
            $s.synchronize()?;
            let t0 = std::time::Instant::now();
            let r = $e;
            $s.synchronize()?;
            prof::add($label, t0.elapsed().as_secs_f64());
            r
        } else {
            $e
        }
    }};
}

/// Most drafts the MTP layer chains per step ([`Model::commit`]); a verification step feeds the pending token and
/// up to this many drafts.
pub const MAX_DRAFTS: usize = 3;
pub const MAX_VERIFY: usize = MAX_DRAFTS + 1;

/// Bytes of one GDP block's recurrent state (FP32 [GH, GV, GK]) and conv state (FP32 [3, GCONV]).
const GDP_STATE: usize = m5::GH * m5::GV * m5::GK * F32;
const GDP_CONV: usize = 3 * m5::GCONV * F32;

/// The MTP layer's caches of a sequence: BF16 KV rows [cap, KV16_ROW], indexer key codes [cap, ID] and scales [cap].
struct MtpCache {
    kv: u64,
    ikc: u64,
    iks: u64,
    /// The main model's final hidden state at position pos - 1 (FP32 [D]), while mtp_pos is pos - 1.
    h_last: u64,
}

/// Per-sequence state: the GDP recurrent and conv states, the FP8 KV cache and the indexer keys; with the MTP
/// layer ([`State::enable_mtp`]) its caches too.
pub struct State {
    pub pos: usize,
    pub cap: usize,
    /// Per block: (state FP32 [GH, GV, GK], conv FP32 [3, GCONV]) for GDP blocks, inside `gdp_base`.
    gdp: Vec<Option<(u64, u64)>>,
    /// Per block: (KV codes [cap, KV_ROW], KV scales [cap, 4], indexer key codes [cap, ID], indexer key scales [cap]).
    kv: Vec<Option<(u64, u64, u64, u64)>>,
    /// Every GDP block's state then conv state, block after block (GDP_STATE + GDP_CONV bytes each).
    gdp_base: u64,
    gdp_bytes: usize,
    /// Image embeddings for the sequence's `[IMG]` tokens (spliced in after the token embedding).
    pub images: Option<super::vision::ImageRows>,
    mtp: Option<MtpCache>,
    mtp_paused: Option<MtpCache>,
    /// The MTP layer has processed positions < mtp_pos (its row at position q reads the token at q + 1 and the
    /// main model's hidden state at q): pos - 1 (h_last holds the hidden state at pos - 1) or pos.
    pub mtp_pos: usize,
    /// A verification step not committed yet: its first position and tokens.
    uncommitted: Option<(usize, Vec<i32>)>,
    _buffers: Vec<DeviceBuffer>,
}

impl State {
    pub fn new(model: &Model, cap: usize, s: &Stream) -> Result<Self> {
        let mut buffers = Vec::new();
        let mut alloc = |bytes: usize| -> Result<u64> {
            let b = DeviceBuffer::zeroed(bytes.max(16))?;
            let a = b.addr();
            buffers.push(b);
            Ok(a)
        };
        let n_gdp = model.blocks.iter().filter(|b| b.spec.mixer == MixerKind::Gdp).count();
        let gdp_bytes = n_gdp * (GDP_STATE + GDP_CONV);
        let gdp_base = alloc(gdp_bytes)?;
        let mut gdp = Vec::new();
        let mut kv = Vec::new();
        let mut at = gdp_base;
        for b in &model.blocks {
            match b.spec.mixer {
                MixerKind::Gdp => {
                    gdp.push(Some((at, at + GDP_STATE as u64)));
                    at += (GDP_STATE + GDP_CONV) as u64;
                    kv.push(None);
                }
                MixerKind::Dsa => {
                    gdp.push(None);
                    kv.push(Some((
                        alloc(cap * m5::KV_ROW)?,
                        alloc(cap * m5::KV_SCALES * F32)?,
                        alloc(cap * m5::ID)?,
                        alloc(cap * F32)?,
                    )));
                }
            }
        }
        s.synchronize()?;
        Ok(Self { pos: 0, cap, gdp, kv, gdp_base, gdp_bytes, images: None, mtp: None, mtp_paused: None, mtp_pos: 0, uncommitted: None, _buffers: buffers })
    }

    /// Allocates the MTP layer's caches (the model must have the layer): [`Model::forward`] then keeps them up
    /// to date and [`Model::commit`] drafts. Call before the first token.
    pub fn enable_mtp(&mut self, model: &Model) -> Result<()> {
        ensure!(model.mtp.is_some(), "the model has no MTP layer");
        ensure!(self.pos == 0, "MTP enabled on a sequence that has started");
        if self.mtp.is_some() {
            return Ok(());
        }
        let cap = self.cap;
        let mut alloc = |bytes: usize| -> Result<u64> {
            let b = DeviceBuffer::zeroed(bytes.max(16))?;
            let a = b.addr();
            self._buffers.push(b);
            Ok(a)
        };
        self.mtp = Some(MtpCache { kv: alloc(cap * m5::KV16_ROW)?, ikc: alloc(cap * m5::ID)?, iks: alloc(cap * F32)?, h_last: alloc(m5::D * F32)? });
        self.mtp_pos = 0;
        Ok(())
    }

    pub fn mtp_on(&self) -> bool {
        self.mtp.is_some()
    }

    /// A copy of the sequence's position and recurrent states (for benches and checks that decode several times
    /// from one prefill: [`State::restore`]; cache rows below the position are not copied, decoding does not
    /// rewrite them).
    pub fn save(&self, s: &Stream) -> Result<Saved> {
        ensure!(self.uncommitted.is_none(), "save with a verification step pending");
        let extra = if self.mtp.is_some() { m5::D * F32 } else { 0 };
        let buf = DeviceBuffer::new(self.gdp_bytes + extra)?;
        s.copy_d2d(buf.addr(), self.gdp_base, self.gdp_bytes)?;
        if let Some(m) = &self.mtp {
            s.copy_d2d(buf.addr() + self.gdp_bytes as u64, m.h_last, extra)?;
        }
        Ok(Saved { pos: self.pos, mtp_pos: self.mtp_pos, buf })
    }

    /// Back to a [`State::save`] of this sequence.
    pub fn restore(&mut self, v: &Saved, s: &Stream) -> Result<()> {
        s.copy_d2d(self.gdp_base, v.buf.addr(), self.gdp_bytes)?;
        if let Some(m) = &self.mtp {
            s.copy_d2d(m.h_last, v.buf.addr() + self.gdp_bytes as u64, m5::D * F32)?;
        }
        self.pos = v.pos;
        self.mtp_pos = v.mtp_pos;
        self.uncommitted = None;
        Ok(())
    }

    /// Turns the MTP layer's upkeep off (plain decoding; the caches stay) or back on ([`State::restore`] a state
    /// saved with it on before drafting again).
    pub fn pause_mtp(&mut self, paused: bool) {
        if paused {
            self.mtp_paused = self.mtp.take().or(self.mtp_paused.take());
        } else if self.mtp.is_none() {
            self.mtp = self.mtp_paused.take();
        }
    }

    /// Back to an empty sequence.
    pub fn reset(&mut self, s: &Stream) -> Result<()> {
        s.memset(self.gdp_base, 0, self.gdp_bytes)?;
        self.pos = 0;
        self.mtp_pos = 0;
        self.uncommitted = None;
        Ok(())
    }
}

/// See [`State::save`].
pub struct Saved {
    pos: usize,
    mtp_pos: usize,
    buf: DeviceBuffer,
}

/// Drafts of the MTP layer and the probability it states for each.
#[derive(Clone, Debug, Default)]
pub struct Drafts {
    pub tokens: Vec<i32>,
    pub conf: Vec<f32>,
}

/// Scratch for chunks of up to `chunk` tokens and `head_rows` logit rows at a time.
pub struct Workspace {
    pub chunk: usize,
    pub head_rows: usize,
    /// Indexer score rows per launch.
    score_rows: usize,
    score_cap: usize,
    /// I32 [1 + chunk]: the first row's position, then the tokens (the position is read on the device).
    tok: u64,
    streams: u64,
    a_f: u64,
    u_f: u64,
    f_f: u64,
    /// BF16 hi / lo parts of a GEMM input [chunk, widest K].
    xhi: u64,
    xlo: u64,
    /// Whether GEMM inputs are split into hi + lo BF16 (near-FP32 activations) or rounded to BF16.
    pub split: bool,
    proj: u64,
    conv: u64,
    o: u64,
    /// FP32 GEMM inputs [chunk, max(AH * AD, GZ, D)].
    x_f: u64,
    y: u64,
    y2: u64,
    ik: u64,
    qin_f: u64,
    iq: u64,
    iqc: u64,
    iqs: u64,
    scores: u64,
    sel: u64,
    /// Decode attention scores.
    att_part: u64,
    /// Router logits scratch.
    router_sk: u64,
    cnt: u64,
    att: u64,
    ids: u64,
    wts: u64,
    offsets: u64,
    pair_tok: u64,
    pair_of: u64,
    lat: u64,
    eh: u64,
    ey: u64,
    acc: u64,
    acc_f: u64,
    h: u64,
    /// Final hidden state FP32 [chunk, D] (read out and normalized).
    pub hf: u64,
    hhi: u64,
    hlo: u64,
    /// Logits FP32 [head_rows, vocab].
    pub logits: u64,
    pub targets: u64,
    pub lse: u64,
    pub target: u64,
    pub top_idx: u64,
    pub top_val: u64,
    pub argmax_scratch: u64,
    pub argmax_out: u64,
    pub dump: Option<std::path::PathBuf>,
    /// Captured small steps by (rows, key-count bucket, state, GDP records).
    graphs: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64, bool), Graph>>,
    /// The shared expert runs on this side stream beside the routed experts (forked from and joined into
    /// the step's stream).
    side: Stream,
    fork: Event,
    join: Event,
    /// GDP records of a verification step: per row but the last, every GDP block's state and conv state in the
    /// state block's layout ([`State`]'s gdp_bytes each).
    rec: u64,
    rec_row: usize,
    /// MTP pass: I32 [1 + chunk] (the first row's position, then the tokens), hidden inputs, embedding rows, the
    /// layer's input x, x + attention, the outputs (FP32 [chunk, D] each).
    mtok: u64,
    mh: u64,
    memb: u64,
    mx: u64,
    mr2: u64,
    pub mout: u64,
    /// The last MTP pass's last output row (the next draft's hidden input).
    mout_last: std::cell::Cell<u64>,
    /// Captured MTP passes by (rows, key-count bucket, cache, heads).
    mgraphs: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64, bool), Graph>>,

    _buffers: Vec<DeviceBuffer>,
}

pub const TOP_K: usize = 32;

impl Workspace {
    /// `cap`: the longest sequence (sizes the indexer score rows).
    pub fn new(model: &Model, chunk: usize, head_rows: usize, cap: usize) -> Result<Self> {
        let cfg = &model.cfg;
        let d = m5::D;
        let c = chunk;
        let score_rows = chunk.min(256);
        let mut buffers = Vec::new();
        let mut alloc = |bytes: usize| -> Result<u64> {
            let b = DeviceBuffer::zeroed(bytes.max(256))?;
            let a = b.addr();
            buffers.push(b);
            Ok(a)
        };
        let proj_w = m5::G_PROJ.max(m5::A_PROJ);
        let n_gdp = model.blocks.iter().filter(|b| b.spec.mixer == MixerKind::Gdp).count();
        let rec_row = n_gdp * (GDP_STATE + GDP_CONV);
        let mtp = model.mtp.is_some();
        let mc = if mtp { c } else { 1 };
        let hidden = cfg.hidden.max(m5::EH);
        let vocab = cfg.vocab;
        Ok(Self {
            chunk,
            head_rows,
            score_rows,
            score_cap: cap,
            tok: alloc((c + 1) * 4)?,
            streams: alloc(c * 3 * d * F32)?,
            a_f: alloc(c * d * F32)?,
            u_f: alloc(c * d * F32)?,
            f_f: alloc(c * d * F32)?,
            xhi: alloc(c * hidden.max(m5::AH * m5::AD) * BF)?,
            xlo: alloc(c * hidden.max(m5::AH * m5::AD) * BF)?,
            split: std::env::var("QUENCH6K_M5_ACT").map(|v| v != "bf16").unwrap_or(true),
            proj: alloc(c * proj_w * F32)?,
            conv: alloc(c * m5::GCONV * F32)?,
            o: alloc(c * m5::GZ * F32)?,
            x_f: alloc(c * (m5::AH * m5::AD).max(m5::GZ).max(d) * F32)?,
            y: alloc(c * d * F32)?,
            y2: alloc(c * d * F32)?,
            ik: alloc(c * m5::ID * F32)?,
            qin_f: alloc(c * d * F32)?,
            iq: alloc(c * m5::IH * m5::ID * F32)?,
            iqc: alloc(c * m5::IH * m5::ID)?,
            iqs: alloc(c * m5::IH * F32)?,
            scores: alloc(score_rows * cap * F32)?,
            sel: alloc(c * cfg.topk * 4)?,
            att_part: alloc(m5::attention_part_bytes(cfg.topk))?,
            router_sk: alloc(m5::router_scratch_bytes(c))?,
            cnt: alloc(c * 4)?,
            att: alloc(c * m5::AH * m5::AD * F32)?,
            ids: alloc(c * m5::KE * 4)?,
            wts: alloc(c * m5::KE * F32)?,
            offsets: alloc(m5::plan_len(c) * 4)?,
            pair_tok: alloc(c * m5::KE * 4)?,
            pair_of: alloc(c * m5::KE * 4)?,
            lat: alloc(c * m5::LAT * F32)?,
            eh: alloc(c * m5::KE * m5::EH * F32)?,
            ey: alloc(c * m5::KE * m5::LAT * F32)?,
            acc: alloc(c * m5::LAT * F32)?,
            acc_f: alloc(c * m5::LAT * F32)?,
            h: alloc(c * hidden * F32)?,
            hf: alloc(c * d * F32)?,
            hhi: alloc(head_rows * d * BF)?,
            hlo: alloc(head_rows * d * BF)?,
            logits: alloc(head_rows * vocab * F32)?,
            targets: alloc(head_rows * 4)?,
            lse: alloc(head_rows * F32)?,
            target: alloc(head_rows * F32)?,
            top_idx: alloc(head_rows * TOP_K * 4)?,
            top_val: alloc(head_rows * TOP_K * F32)?,
            argmax_scratch: alloc(k::argmax_scratch(head_rows, vocab))?,
            argmax_out: alloc(head_rows * 4)?,
            dump: None,
            graphs: Default::default(),
            side: Stream::new()?,
            fork: Event::new()?,
            join: Event::new()?,
            rec: alloc(if c >= MAX_VERIFY { MAX_DRAFTS * rec_row } else { 0 })?,
            rec_row,
            mtok: alloc((mc + 1) * 4)?,
            mh: alloc(mc * d * F32)?,
            memb: alloc(mc * d * F32)?,
            mx: alloc(mc * d * F32)?,
            mr2: alloc(mc * d * F32)?,
            mout: alloc(mc * d * F32)?,
            mout_last: Default::default(),
            mgraphs: Default::default(),

            _buffers: buffers,
        })
    }
}

/// Y [m, n] (FP32) = X [m, kk] (BF16) . W [n, kk]^T (BF16), accumulated into Y when `acc`.
fn gemm(s: &Stream, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, m: usize, n: usize, kk: usize, acc: bool) -> Result<()> {
    k::gemm_f32(s, x, ldx, WeightFormat::Bf16, w, kk, 0, y, ldy, m, n, kk, 1.0, acc)
}

/// Chunks of up to this many rows use the skinny (decode) GEMM.
const SKINNY_ROWS: usize = 16;

/// Steps of up to this many rows run as CUDA graphs (QUENCH6K_M5_GRAPHS=0: eager; never while profiling or
/// dumping), one per row count and bucket of GRAPH_KEYS keys (the indexer grid).
const GRAPH_ROWS: usize = 16;
const GRAPH_KEYS: usize = 4096;
const MAX_GRAPHS: usize = 64;

fn graphs_on(ws: &Workspace) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_GRAPHS").map_or(true, |v| v != "0")) && !prof::on() && ws.dump.is_none()
}

/// Fused small kernels (write + read, router + plan, combine + norm, activation and MXFP8 in the GEMM
/// epilogues): the same bits as the separate kernels. QUENCH6K_M5_FUSE=0 runs the separate ones (A/B).
/// The shared expert on the side stream (QUENCH6K_M5_OVERLAP=0: in line); never while profiling per op.
fn overlap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_OVERLAP").map_or(true, |v| v != "0")) && !prof::on()
}

fn fuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_FUSE").map_or(true, |v| v != "0"))
}

/// [`lin`] then the dense FFN activation in place (FP32): fused into the skinny GEMM's epilogue for few rows.
#[allow(clippy::too_many_arguments)]
fn lin_act(f8: &F8Map, s: &Stream, ws: &Workspace, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, m: usize, n: usize, kk: usize, c: f32) -> Result<()> {
    if fuse_on() && m <= SKINNY_ROWS && kk.is_multiple_of(64) {
        if let Some(&e) = f8.get(&w) {
            if kk.is_multiple_of(128) {
                return m5::skinny8_act(s, x, ldx, w, e, n, kk, y, ldy, m, ws.split, c);
            }
        } else {
            return m5::skinny_act(s, x, ldx, w, n, kk, y, ldy, m, ws.split, c);
        }
    }
    lin(f8, s, ws, x, ldx, w, y, ldy, m, n, kk)?;
    m5::act(s, y, ldy, m, n, c, 0, ldy, y)
}

/// Y [m, n] (FP32) = X [m, kk] (FP32) . W [n, kk]^T (BF16): X split into hi + lo BF16 (two GEMMs, about 16
/// significant bits of the activation) or rounded to BF16 (`ws.split` false).
#[allow(clippy::too_many_arguments)]
fn lin(f8: &F8Map, s: &Stream, ws: &Workspace, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, m: usize, n: usize, kk: usize) -> Result<()> {
    // MXFP8-stored matrices (`f8`): the same bits as their BF16 values, read from the codes.
    let mx = f8.get(&w).copied();
    if m <= SKINNY_ROWS && kk.is_multiple_of(64) {
        // The same bits as the two GEMMs below, reading W once.
        if let Some(e) = mx {
            if kk.is_multiple_of(128) {
                return m5::skinny8(s, x, ldx, w, e, n, kk, y, ldy, m, ws.split);
            }
        } else {
            return m5::skinny(s, x, ldx, w, n, kk, y, ldy, m, ws.split);
        }
    }
    m5::split(s, x, ldx, m, kk, ws.xhi, if ws.split { ws.xlo } else { 0 }, kk)?;
    let (fmt, sc) = match mx {
        Some(e) => (WeightFormat::Mxfp8, e),
        None => (WeightFormat::Bf16, 0),
    };
    k::gemm_f32(s, ws.xhi, kk, fmt, w, kk, sc, y, ldy, m, n, kk, 1.0, false)?;
    if ws.split {
        k::gemm_f32(s, ws.xlo, kk, fmt, w, kk, sc, y, ldy, m, n, kk, 1.0, true)?;
    }
    Ok(())
}

impl Model {
    /// Runs `tokens` (the next tokens of the sequence in `st`) through the trunk; leaves the normalized final
    /// hidden state of every token in `ws.hf` (FP32 [t, D]). With the MTP layer on ([`State::enable_mtp`]), the
    /// layer then catches up over the positions whose next token is known.
    pub fn forward(&self, st: &mut State, ws: &Workspace, s: &Stream, tokens: &[i32]) -> Result<()> {
        ensure!(st.uncommitted.is_none(), "a verification step was not committed");
        let p0 = st.pos;
        self.trunk(st, ws, s, tokens, false)?;
        if st.mtp.is_some() {
            self.mtp_catch_up(st, ws, s, p0, tokens, tokens.len(), None)?;
        }
        Ok(())
    }

    /// A verification step: the pending token and up to [`MAX_DRAFTS`] drafts through the trunk like
    /// [`Model::forward`] (every row's bits as in a plain step), keeping each row's GDP states as records until
    /// [`Model::commit`], which must follow before any other step of the sequence.
    pub fn verify(&self, st: &mut State, ws: &Workspace, s: &Stream, tokens: &[i32]) -> Result<()> {
        ensure!(st.uncommitted.is_none(), "a verification step was not committed");
        ensure!((1..=MAX_VERIFY).contains(&tokens.len()), "{} tokens in a verification step (1 to {MAX_VERIFY})", tokens.len());
        ensure!(ws.chunk >= MAX_VERIFY, "workspace of {} rows: no room for verification records", ws.chunk);
        let p0 = st.pos;
        self.trunk(st, ws, s, tokens, true)?;
        st.uncommitted = Some((p0, tokens.to_vec()));
        Ok(())
    }

    /// Ends a step for drafting. After [`Model::verify`]: keeps the first `keep` fed tokens (1 ..= their count;
    /// the GDP states of the kept rows are committed, the position is set after them). After a plain step
    /// (`keep` 0): nothing changes in the trunk. Then, when the next token is known (`next`, chosen after the
    /// kept rows), the MTP layer runs up to it and drafts up to `want` tokens after it (greedy, each with its
    /// stated probability). Without the MTP layer: no drafts.
    pub fn commit(&self, st: &mut State, ws: &Workspace, s: &Stream, keep: usize, next: Option<i32>, want: usize) -> Result<Drafts> {
        self.commit_with(st, ws, s, keep, next, want, &mut |_| true)
    }

    /// [`Model::commit`], asking `more` (with the stated probabilities of the drafts so far) before each further
    /// draft pass: each costs about a one-token step's head, so a policy can stop once more drafts would not pay.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_with(&self, st: &mut State, ws: &Workspace, s: &Stream, keep: usize, next: Option<i32>, want: usize, more: &mut dyn FnMut(&[f32]) -> bool) -> Result<Drafts> {
        let mut out = Drafts::default();
        let fed = match st.uncommitted.take() {
            Some((a, toks)) => {
                let t = toks.len();
                ensure!((1..=t).contains(&keep), "commit: keep {keep} of {t} rows");
                if keep < t {
                    // The GDP states after the last kept row.
                    s.copy_d2d(st.gdp_base, ws.rec + ((keep - 1) * ws.rec_row) as u64, st.gdp_bytes)?;
                }
                st.pos = a + keep;
                Some((a, toks))
            }
            None => {
                ensure!(keep == 0, "commit: keep {keep} after a plain step");
                None
            }
        };
        if st.mtp.is_none() {
            return Ok(out);
        }
        let want = if next.is_some() { want.min(MAX_DRAFTS).min(st.cap.saturating_sub(st.pos + 1)) } else { 0 };
        let rows = match &fed {
            Some((a, toks)) => self.mtp_catch_up(st, ws, s, *a, toks, keep, next)?,
            None if next.is_some() => self.mtp_catch_up(st, ws, s, st.pos, &[], 0, next)?,
            None => 0,
        };
        // The drafting row is the pass's last (none: the layer had drafted after this token already).
        if want == 0 || next.is_none() || rows == 0 {
            return Ok(out);
        }
        // The pass's last row drafts; each further draft is one row (the previous draft's MTP output as the
        // hidden input, the draft as the token).
        let vocab = self.cfg.vocab;
        let mut pos = st.pos;
        loop {
            k::argmax(s, ws.logits, 1, vocab, vocab, ws.argmax_scratch, ws.argmax_out)?;
            k::row_lse(s, ws.logits, 1, vocab, vocab, ws.argmax_out, ws.lse, ws.target)?;
            let tok = s.download::<i32>(ws.argmax_out, 1)?[0];
            let lse = s.download::<f32>(ws.lse, 1)?[0];
            let tgt = s.download::<f32>(ws.target, 1)?[0];
            out.tokens.push(tok);
            out.conf.push((tgt - lse).exp());
            if out.tokens.len() >= want || !more(&out.conf) {
                break;
            }
            // The draft's row at the next position (its cache row is rewritten by the next catch-up).
            s.copy_d2d(ws.mh, ws.mout_last.get(), m5::D * F32)?;
            self.mtp_pass(st, ws, s, pos, &[tok], true, false)?;
            pos += 1;
        }
        Ok(out)
    }

    /// The MTP layer over the rows from `st.mtp_pos` up to the last one whose next token is known, after a step
    /// fed `toks` at positions a.. of which the first `kept` are kept (the main model's hidden states of those
    /// rows in `ws.hf`, `st.pos` after them), and with `next` the token after them (that row drafts: its logits
    /// in `ws.logits`).
    fn mtp_catch_up(&self, st: &mut State, ws: &Workspace, s: &Stream, a: usize, toks: &[i32], kept: usize, next: Option<i32>) -> Result<usize> {
        let d = m5::D;
        let end = a + kept; // == st.pos
        ensure!(end == st.pos, "MTP catch-up at {end}, sequence at {}", st.pos);
        let mtp = st.mtp.as_ref().expect("MTP caches");
        let start = st.mtp_pos;
        ensure!(start + 1 >= a && start <= end, "MTP layer at {start}, the step at {a}..{end}");
        // Rows q = start .. (next ? end : end - 1): token at q + 1, hidden state at q (h_last for a - 1).
        let mut tokens = Vec::new();
        let mut rows = 0;
        let hrow = |q: usize| -> u64 { if q + 1 == a { mtp.h_last } else { ws.hf + ((q - a) * d * F32) as u64 } };
        let last = if next.is_some() { end } else { end.saturating_sub(1) };
        let mut q = start;
        while q < last {
            tokens.push(if q + 1 < end { toks[q + 1 - a] } else { next.unwrap() });
            q += 1;
        }
        let n = tokens.len();
        if n > 0 {
            ensure!(n <= ws.chunk, "MTP pass of {n} rows (workspace {})", ws.chunk);
            // Hidden inputs: h_last (row a - 1) and the step's rows, contiguous.
            let mut q = start;
            while q < last {
                let src = hrow(q);
                let run = if q + 1 == a { 1 } else { last - q };
                s.copy_d2d(ws.mh + (rows * d * F32) as u64, src, run * d * F32)?;
                rows += run;
                q += run;
            }
        }
        // h_last: the hidden state at end - 1 once the layer stops one short of the end.
        let h_new = if next.is_none() && end > 0 { Some(hrow(end - 1)) } else { None };
        if n > 0 {
            self.mtp_pass(st, ws, s, start, &tokens, next.is_some(), true)?;
        }
        if let Some(src) = h_new.filter(|&src| src != mtp.h_last) {
            s.copy_d2d(mtp.h_last, src, d * F32)?;
        }
        st.mtp_pos = last;
        Ok(n)
    }

    /// One MTP pass over `tokens` at positions pos.. with hidden inputs in `ws.mh`: writes the layer's cache rows
    /// and outputs (`ws.mout`); with `heads`, the last row's logits into `ws.logits`. `images`: splice the
    /// sequence's image embeddings for `[IMG]` tokens.
    fn mtp_pass(&self, st: &State, ws: &Workspace, s: &Stream, pos: usize, tokens: &[i32], heads: bool, images: bool) -> Result<()> {
        let n = tokens.len();
        ensure!(n > 0 && pos + n <= st.cap && pos + n <= ws.score_cap, "MTP pass of {n} rows at {pos}");
        let mut up = Vec::with_capacity(n + 1);
        up.push(pos as i32);
        up.extend_from_slice(tokens);
        s.upload_to(ws.mtok, &up)?;
        let img = match (&st.images, images) {
            (Some(img), true) if img.prepare(s, pos + 1, n)? => img.rows_addr(),
            _ => 0,
        };
        let cache = st.mtp.as_ref().expect("MTP caches").kv;
        if img == 0 && n <= GRAPH_ROWS && graphs_on(ws) {
            let kmax = (pos + n).div_ceil(GRAPH_KEYS) * GRAPH_KEYS;
            let key = (n, kmax, cache, heads);
            let mut graphs = ws.mgraphs.borrow_mut();
            if !graphs.contains_key(&key) {
                if graphs.len() >= MAX_GRAPHS {
                    graphs.clear();
                }
                let g = Graph::capture(s, |s| self.mtp_body(st, ws, s, n, kmax, heads, 0))?;
                graphs.insert(key, g);
            }
            graphs[&key].launch(s)?;
        } else {
            self.mtp_body(st, ws, s, n, pos + n, heads, img)?;
        }
        ws.mout_last.set(ws.mout + ((n - 1) * m5::D * F32) as u64);
        Ok(())
    }

    /// The MTP layer for `n` rows at the device position `ws.mtok[0]` (see [`Model::mtp_pass`]). Enqueues only.
    fn mtp_body(&self, st: &State, ws: &Workspace, s: &Stream, n: usize, kmax: usize, heads: bool, img: u64) -> Result<()> {
        let m = self.mtp.as_ref().expect("MTP layer");
        let c = st.mtp.as_ref().expect("MTP caches");
        let cfg = &self.cfg;
        let d = m5::D;
        let eps = cfg.eps;
        let emb = st.images.as_ref().map_or(0, |i| i.emb.addr());
        op!(s, "mtp", {
            m5::embed_rows(s, ws.mtok + 4, n, self.embed, img, if img != 0 { emb } else { 0 }, ws.memb)?;
            m5::rmsnorm(s, ws.memb, d, n, d, m.norm_e, eps, 0, 2 * d, ws.h)?;
            m5::rmsnorm(s, ws.mh, d, n, d, m.norm_h, eps, 0, 2 * d, ws.h + (d * F32) as u64)?;
            lin(&self.f8, s, ws, ws.h, 2 * d, m.linear, ws.mx, d, n, d, 2 * d)?;
            m5::rmsnorm(s, ws.mx, d, n, d, m.att_norm, eps, 0, d, ws.a_f)?;
            m5::rmsnorm(s, ws.mx, d, n, d, m.moe.shortcut.norm, eps, 0, d, ws.u_f)
        })?;
        self.dsa(&m.dsa, (c.kv, 0, c.ikc, c.iks), true, ws, s, n, kmax, ws.mtok, cfg.mtp_ieps)?;
        op!(s, "mtp", {
            m5::add3(s, ws.mx, ws.y, 0, ws.mr2, n * d)?;
            m5::rmsnorm(s, ws.mr2, d, n, d, m.ffn_norm, eps, 0, d, ws.f_f)
        })?;
        self.moe(&m.moe, ws, s, n)?;
        op!(s, "mtp", {
            m5::add3(s, ws.y, ws.y2, ws.mr2, ws.mx, n * d)?;
            m5::rmsnorm(s, ws.mx, d, n, d, m.out_norm, eps, 0, d, ws.mout)
        })?;
        if heads {
            self.logits_at(ws, s, ws.mout + ((n - 1) * d * F32) as u64, 1)?;
        }
        Ok(())
    }

    /// The trunk for `tokens` at `st.pos` (a graph for few rows); `rec`: keep GDP records (a verification step).
    fn trunk(&self, st: &mut State, ws: &Workspace, s: &Stream, tokens: &[i32], rec: bool) -> Result<()> {
        let t = tokens.len();
        ensure!(t > 0 && t <= ws.chunk, "chunk of {t} tokens (workspace {})", ws.chunk);
        ensure!(st.pos + t <= st.cap, "sequence of {} tokens exceeds the state's {}", st.pos + t, st.cap);
        ensure!(st.pos + t <= ws.score_cap, "sequence of {} tokens exceeds the workspace's {}", st.pos + t, ws.score_cap);
        let cfg = &self.cfg;
        ensure!(tokens.iter().all(|&x| x >= 0 && (x as usize) < cfg.vocab), "token id outside the vocabulary");
        let pos = st.pos;
        let mut up = Vec::with_capacity(t + 1);
        up.push(pos as i32);
        up.extend_from_slice(tokens);
        s.upload_to(ws.tok, &up)?;
        // A chunk holding `[IMG]` tokens needs a host-side row upload before the trunk: it runs eagerly.
        let images = match &st.images {
            Some(img) => img.prepare(s, pos, t)?,
            None => false,
        };
        let rec = rec && t > 1;
        if !images && t <= GRAPH_ROWS && graphs_on(ws) {
            let kmax = (pos + t).div_ceil(GRAPH_KEYS) * GRAPH_KEYS;
            let key = (t, kmax, st.gdp_base, rec);
            let mut graphs = ws.graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                if graphs.len() >= MAX_GRAPHS {
                    graphs.clear();
                }
                let g = Graph::capture(s, |s| self.body(st, ws, s, t, kmax, false, rec))?;
                graphs.insert(key, g);
            }
            graphs[&key].launch(s)?;
        } else {
            self.body(st, ws, s, t, pos + t, images, rec)?;
        }
        st.pos += t;
        Ok(())
    }

    /// The trunk for `t` rows at the device position `ws.tok[0]`; `kmax` >= the last row's key count (sizes the
    /// indexer grid); `images`: splice the image rows [`super::vision::ImageRows::prepare`] uploaded; `rec`: GDP
    /// records of every row but the last into `ws.rec`. Enqueues only (capturable).
    fn body(&self, st: &State, ws: &Workspace, s: &Stream, t: usize, kmax: usize, images: bool, rec: bool) -> Result<()> {
        let cfg = &self.cfg;
        let d = m5::D;
        let eps = cfg.eps;
        let dpos = ws.tok;
        let fuse = fuse_on();
        op!(s, "embed", m5::embed(s, ws.tok + 4, t, self.embed, ws.streams))?;
        if images {
            let img = st.images.as_ref().expect("image rows prepared");
            op!(s, "embed", img.apply(s, ws.streams, t))?;
        }
        let mut gdp_i = 0;
        for (bi, b) in self.blocks.iter().enumerate() {
            let moe = match &b.ffn {
                Some((_, _, Ffn::Moe(m))) => Some(m.as_ref()),
                _ => None,
            };
            // Fused: the previous write ran this block's reads.
            if !fuse || bi == 0 { op!(s, "read", {
                m5::read(s, ws.streams, t, &b.att_read.fac, b.att_read.norm, eps, 0, ws.a_f)?;
                if let Some(m) = moe {
                    m5::read(s, ws.streams, t, &m.shortcut.fac, m.shortcut.norm, eps, 0, ws.u_f)?;
                }
                Ok::<(), anyhow::Error>(())
            })?; }
            // The reads after block bi's last write: the next block's inputs, or the readout.
            let next_reads = |bi: usize| -> Vec<m5::ReadTo> {
                match self.blocks.get(bi + 1) {
                    Some(nb) => {
                        let mut v = vec![m5::ReadTo { fac: &nb.att_read.fac, norm: nb.att_read.norm, out_f: ws.a_f }];
                        if let Some((_, _, Ffn::Moe(m))) = &nb.ffn {
                            v.push(m5::ReadTo { fac: &m.shortcut.fac, norm: m.shortcut.norm, out_f: ws.u_f });
                        }
                        v
                    }
                    None => vec![m5::ReadTo { fac: &self.readout.fac, norm: self.readout.norm, out_f: ws.hf }],
                }
            };

            match &b.mixer {
                Mixer::Gdp(g) => {
                    let (state, conv) = st.gdp[bi].unwrap();
                    let ld = m5::G_PROJ;
                    // This block's records: row r at ws.rec + r * rec_row + (its offset in the state block).
                    let (rs, rc) = if rec {
                        let at = ws.rec + (gdp_i * (GDP_STATE + GDP_CONV)) as u64;
                        (at, at + GDP_STATE as u64)
                    } else {
                        (0, 0)
                    };
                    gdp_i += 1;
                    let rld = ws.rec_row / F32;
                    op!(s, "gdp.proj", lin(&self.f8, s, ws, ws.a_f, d, g.proj, ws.proj, ld, t, ld, d))?;
                    op!(s, "gdp.conv", m5::gdp_conv_rec(s, ws.proj, ld, t, g.conv, conv, ws.conv, rc, rld))?;
                    op!(s, "gdp.scan", m5::gdp_scan_rec(s, ws.conv, ws.proj, ld, g.a_log, g.dt_bias, state, t, ws.o, m5::GZ, rs, rld))?;
                    op!(s, "gdp.norm", m5::gdp_gated_norm(s, ws.o, m5::GZ, ws.proj + (m5::G_Z_COL * F32) as u64, ld, g.o_norm, eps, t, 0, ws.x_f))?;
                    op!(s, "gdp.wo", lin(&self.f8, s, ws, ws.x_f, m5::GZ, g.wo, ws.y, d, t, d, m5::GZ))?;
                }
                Mixer::Dsa(a) => self.dsa(a, st.kv[bi].unwrap(), false, ws, s, t, kmax, dpos, cfg.ieps)?,
            }
            if fuse {
                let reads = match &b.ffn {
                    Some((rd, _, _)) => vec![m5::ReadTo { fac: &rd.fac, norm: rd.norm, out_f: ws.f_f }],
                    None => next_reads(bi),
                };
                op!(s, "write", m5::write_read(s, ws.streams, t, &b.att_write.ret, &b.att_write.w, ws.y, 0, d, &reads, eps))?;
            } else {
                op!(s, "write", m5::write(s, ws.streams, t, &b.att_write.ret, &b.att_write.w, ws.y, 0, d))?;
            }
            if let Some((rd, wr, ffn)) = &b.ffn {
                if !fuse {
                    op!(s, "read", m5::read(s, ws.streams, t, &rd.fac, rd.norm, eps, 0, ws.f_f))?;
                }
                match ffn {
                    Ffn::Dense(dn) => {
                        let h = cfg.hidden;
                        op!(s, "dense", {
                            lin_act(&self.f8, s, ws, ws.f_f, d, dn.w1, ws.h, h, t, h, d, cfg.clamp)?;
                            lin(&self.f8, s, ws, ws.h, h, dn.w2, ws.y, d, t, d, h)
                        })?;
                        if fuse {
                            op!(s, "write", m5::write_read(s, ws.streams, t, &wr.ret, &wr.w, ws.y, 0, d, &next_reads(bi), eps))?;
                        } else {
                            op!(s, "write", m5::write(s, ws.streams, t, &wr.ret, &wr.w, ws.y, 0, d))?;
                        }
                    }
                    Ffn::Moe(m) => {
                        self.moe(m, ws, s, t)?;
                        if fuse {
                            op!(s, "write", m5::write_read(s, ws.streams, t, &wr.ret, &wr.w, ws.y, ws.y2, d, &next_reads(bi), eps))?;
                        } else {
                            op!(s, "write", m5::write(s, ws.streams, t, &wr.ret, &wr.w, ws.y, ws.y2, d))?;
                        }
                    }
                }
            }
            if let Some(dir) = &ws.dump {
                dump_streams(s, ws, t, dir, bi)?;
            }
        }
        if !fuse {
            op!(s, "read", m5::read(s, ws.streams, t, &self.readout.fac, self.readout.norm, eps, 0, ws.hf))?;
        }
        Ok(())
    }

    /// A sparse-MQA mixer over `t` rows of `ws.a_f` at the device position `dpos`, its output in `ws.y`; `cache`:
    /// (KV rows, KV scales, indexer key codes, indexer key scales); `b16`: BF16 KV rows without scales (the MTP
    /// layer's) instead of E4M3 rows with scales.
    fn dsa(&self, a: &super::Dsa, cache: (u64, u64, u64, u64), b16: bool, ws: &Workspace, s: &Stream, t: usize, kmax: usize, dpos: u64, ieps: f32) -> Result<()> {
        let cfg = &self.cfg;
        let d = m5::D;
        let (kv, kvs, ikc, iks) = cache;
        let ld = m5::A_PROJ;
        let col = |c: usize| ws.proj + (c * F32) as u64;
        op!(s, "dsa.proj", lin(&self.f8, s, ws, ws.a_f, d, a.proj, ws.proj, ld, t, ld, d))?;
        // Append K and V (FP8, a scale per 128) and the indexer keys (LayerNorm, FP8) to the cache.
        op!(s, "dsa.kvq", {
        // Rows from the device position.
        if b16 {
            // K and V side by side in proj: one BF16 row of 2 AD values.
            m5::bf16_rows(s, col(m5::A_K_COL), ld, t, 2 * m5::AD, kv, 2 * m5::AD, dpos)?;
        } else {
            m5::fp8_group(s, col(m5::A_K_COL), ld, t, m5::AD, kv, m5::KV_ROW, kvs, m5::KV_SCALES, dpos)?;
            m5::fp8_group(s, col(m5::A_V_COL), ld, t, m5::AD, kv + m5::AD as u64, m5::KV_ROW, kvs + (2 * F32) as u64, m5::KV_SCALES, dpos)?;
        }
        m5::layernorm(s, col(m5::A_IK_COL), ld, t, m5::ID, a.k_norm_w, a.k_norm_b, ieps, 0, m5::ID, ws.ik)?;
        m5::fp8_group(s, ws.ik, m5::ID, t, m5::ID, ikc, m5::ID, iks, 1, dpos)?;
        // Indexer queries: LayerNorm(a) -> wq_b -> FP8 per head.
        let iw = m5::IH * m5::ID;
        m5::layernorm(s, ws.a_f, d, t, d, a.q_norm_w, a.q_norm_b, ieps, 0, d, ws.qin_f)?;
        lin(&self.f8, s, ws, ws.qin_f, d, a.wq_b, ws.iq, iw, t, iw, d)?;
        m5::fp8_group(s, ws.iq, iw, t, iw, ws.iqc, iw, ws.iqs, m5::IH, 0)?;
        Ok::<(), anyhow::Error>(())
        })?;
        // Top-k keys per query.
        let iw = m5::IH * m5::ID;
        let lds = ws.score_cap;
        for r0 in (0..t).step_by(ws.score_rows) {
            let rr = ws.score_rows.min(t - r0);
            op!(s, "dsa.score", m5::index_scores(
                s,
                ws.iqc + (r0 * iw) as u64,
                ws.iqs + (r0 * m5::IH * F32) as u64,
                ws.proj + (r0 * ld * F32) as u64,
                ld,
                ikc,
                iks,
                r0,
                dpos,
                kmax,
                rr,
                cfg.topk,
                ws.scores,
                lds,
            ))?;
            op!(s, "dsa.select", m5::select(s, ws.scores, lds, r0, dpos, rr, cfg.topk, ws.sel + (r0 * cfg.topk * 4) as u64, ws.cnt + (r0 * 4) as u64))?;
        }
        let aw = m5::AH * m5::AD;
        op!(s, "dsa.attn", if b16 {
            m5::attention16(s, ws.proj, ld, kv, ws.sel, ws.cnt, cfg.topk, t, ws.att, aw, ws.att_part)
        } else {
            m5::attention(s, ws.proj, ld, kv, kvs, ws.sel, ws.cnt, cfg.topk, t, ws.att, aw, ws.att_part)
        })?;
        op!(s, "dsa.wo", lin(&self.f8, s, ws, ws.att, aw, a.wo, ws.y, d, t, d, aw))?;
        Ok(())
    }

    /// The latent MoE: routed(`ws.u_f`) into `ws.y` and shared(`ws.f_f`) into `ws.y2`, `t` rows.
    fn moe(&self, m: &super::Moe, ws: &Workspace, s: &Stream, t: usize) -> Result<()> {
        let cfg = &self.cfg;
        let d = m5::D;
        let eps = cfg.eps;
        let fuse = fuse_on();
        let (lat, eh, ke) = (m5::LAT, m5::EH, m5::KE);
        // The shared expert (on the FFN read) beside the routed path.
        // Only while every GEMM of both paths is a skinny one (MXFP8, k a multiple of 128): the others share the
        // split scratch.
        let skinny_fits = |kk: usize| t <= SKINNY_ROWS && kk.is_multiple_of(128);
        let overlap = overlap_on() && skinny_fits(d) && skinny_fits(eh) && skinny_fits(lat);
        let shared = |s: &Stream| -> Result<()> {
            op!(s, "moe.shared", {
                lin_act(&self.f8, s, ws, ws.f_f, d, m.sh1, ws.h, eh, t, eh, d, cfg.clamp)?;
                lin(&self.f8, s, ws, ws.h, eh, m.sh2, ws.y2, d, t, d, eh)
            })
        };
        if overlap {
            ws.fork.record(s)?;
            ws.side.wait(&ws.fork)?;
            shared(&ws.side)?;
            ws.join.record(&ws.side)?;
        }
        // The plan before the down projection: the expert kernels read it before their PDL wait.
        // (Not on a side stream: a captured PDL launch turns every incoming edge, the join's
        // too, into a programmatic one, and fc1 reads the plan before its wait.)
        if fuse {
            op!(s, "moe.router", m5::router_plan(s, ws.u_f, d, m.gate, m.bias, cfg.routed_scale, t, ws.ids, ws.wts, ws.router_sk, ws.offsets, ws.pair_tok, ws.pair_of))?;
        } else {
            op!(s, "moe.router", m5::router(s, ws.u_f, d, m.gate, m.bias, cfg.routed_scale, t, ws.ids, ws.wts, ws.router_sk))?;
            op!(s, "moe.plan", m5::moe_plan(s, ws.ids, t, ws.offsets, ws.pair_tok, ws.pair_of))?;
        }
        // Few tokens: the kernels over the active experts only (the same bits). Fused, the fc1
        // kernel quantizes its input and output rows (MXFP8) itself.
        let gemv = t <= SKINNY_ROWS;
        let mx_fused = fuse && gemv;
        op!(s, "moe.down", {
            lin(&self.f8, s, ws, ws.u_f, d, m.down, ws.lat, lat, t, lat, d)?;
            if mx_fused { Ok(()) } else { m5::mxfp8_rows(s, ws.lat, lat, t, lat, ws.lat, lat) }
        })?;
        op!(s, "moe.fc1", if mx_fused {
            m5::expert_gemv_fc1_mx(s, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
        } else if gemv {
            m5::expert_gemv(s, true, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
        } else {
            m5::expert_gemm(s, true, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
        })?;
        op!(s, "moe.fc2", {
            if !mx_fused {
                m5::mxfp8_rows(s, ws.eh, eh, t * ke, eh, ws.eh, eh)?;
            }
            if gemv {
                m5::expert_gemv(s, false, ws.eh, eh, 0, ws.offsets, t * ke, m.w2c, m.w2s, lat, eh, cfg.clamp, ws.ey, lat)
            } else {
                m5::expert_gemm(s, false, ws.eh, eh, 0, ws.offsets, t * ke, m.w2c, m.w2s, lat, eh, cfg.clamp, ws.ey, lat)
            }
        })?;
        op!(s, "moe.up", {
            if fuse {
                m5::combine_norm(s, ws.ey, lat, ws.pair_of, ws.wts, t, m.norm, eps, ws.acc_f, lat)?;
            } else {
                m5::moe_combine(s, ws.ey, lat, ws.pair_of, ws.wts, t, ws.acc, lat)?;
                m5::rmsnorm(s, ws.acc, lat, t, lat, m.norm, eps, 0, lat, ws.acc_f)?;
            }
            lin(&self.f8, s, ws, ws.acc_f, lat, m.up, ws.y, d, t, d, lat)
        })?;
        // Safe with PDL: the join edge becomes programmatic in the capture, and the write
        // reads y2 only after its wait (which covers every programmatic predecessor).
        if overlap {
            s.wait(&ws.join)?;
        } else {
            shared(s)?;
        }
        Ok(())
    }

    /// Logits FP32 [rows, vocab] in `ws.logits` for hidden rows `row0 .. row0 + rows` of `ws.hf`:
    /// output . (hi + lo) with hi = BF16(h), lo = BF16(h - hi).
    pub fn logits(&self, ws: &Workspace, s: &Stream, row0: usize, rows: usize) -> Result<()> {
        self.logits_at(ws, s, ws.hf + (row0 * m5::D * F32) as u64, rows)
    }

    /// [`Model::logits`] of FP32 hidden rows [rows, D] at `h`.
    pub fn logits_at(&self, ws: &Workspace, s: &Stream, h: u64, rows: usize) -> Result<()> {
        ensure!(rows <= ws.head_rows, "{rows} logit rows (workspace {})", ws.head_rows);
        let d = m5::D;
        let v = self.cfg.vocab;
        let split = std::env::var("QUENCH6K_M5_HEAD").map(|v| v != "bf16").unwrap_or(true);
        if rows <= SKINNY_ROWS {
            return op!(s, "head", m5::skinny(s, h, d, self.head, v, d, ws.logits, v, rows, split));
        }
        op!(s, "head", {
            m5::split(s, h, d, rows, d, ws.hhi, if split { ws.hlo } else { 0 }, d)?;
            gemm(s, ws.hhi, d, self.head, ws.logits, v, rows, v, d, false)?;
            if split {
                gemm(s, ws.hlo, d, self.head, ws.logits, v, rows, v, d, true)?;
            }
            Ok::<(), anyhow::Error>(())
        })
    }

    /// Greedy next tokens of rows of `ws.logits` (ties: lower index).
    pub fn argmax(&self, ws: &Workspace, s: &Stream, rows: usize) -> Result<Vec<i32>> {
        let v = self.cfg.vocab;
        k::argmax(s, ws.logits, rows, v, v, ws.argmax_scratch, ws.argmax_out)?;
        s.download::<i32>(ws.argmax_out, rows)
    }
}

/// Writes the three streams after block `bi` (FP32 [t, 3 * D], appended to `streams-NN.npy`-compatible raw files).
fn dump_streams(s: &Stream, ws: &Workspace, t: usize, dir: &std::path::Path, bi: usize) -> Result<()> {
    use std::io::Write;
    let v = s.download::<f32>(ws.streams, t * 3 * m5::D)?;
    std::fs::create_dir_all(dir)?;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(format!("streams-{bi:02}.f32")))?;
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
    f.write_all(bytes)?;
    Ok(())
}
