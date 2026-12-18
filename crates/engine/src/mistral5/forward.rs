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
use quench6k_cuda::{DeviceBuffer, Graph, Stream};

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

/// Per-sequence state: the GDP recurrent and conv states, the FP8 KV cache and the indexer keys.
pub struct State {
    pub pos: usize,
    pub cap: usize,
    /// Per block: (state FP32 [GH, GV, GK], conv FP32 [3, GCONV]) for GDP blocks.
    gdp: Vec<Option<(u64, u64)>>,
    /// Per block: (KV codes [cap, KV_ROW], KV scales [cap, 4], indexer key codes [cap, ID], indexer key scales [cap]).
    kv: Vec<Option<(u64, u64, u64, u64)>>,
    gdp_bytes: Vec<(u64, usize)>,
    /// Image embeddings for the sequence's `[IMG]` tokens (spliced in after the token embedding).
    pub images: Option<super::vision::ImageRows>,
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
        let mut gdp = Vec::new();
        let mut kv = Vec::new();
        let mut gdp_bytes = Vec::new();
        for b in &model.blocks {
            match b.spec.mixer {
                MixerKind::Gdp => {
                    let sb = m5::GH * m5::GV * m5::GK * F32;
                    let cb = 3 * m5::GCONV * F32;
                    let st = alloc(sb)?;
                    let cv = alloc(cb)?;
                    gdp_bytes.push((st, sb));
                    gdp_bytes.push((cv, cb));
                    gdp.push(Some((st, cv)));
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
        Ok(Self { pos: 0, cap, gdp, kv, gdp_bytes, images: None, _buffers: buffers })
    }

    /// Back to an empty sequence.
    pub fn reset(&mut self, s: &Stream) -> Result<()> {
        for &(a, n) in &self.gdp_bytes {
            s.memset(a, 0, n)?;
        }
        self.pos = 0;
        Ok(())
    }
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
    /// Captured small steps by (rows, key-count bucket, state).
    graphs: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), Graph>>,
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

/// Y [m, n] (FP32) = X [m, kk] (FP32) . W [n, kk]^T (BF16): X split into hi + lo BF16 (two GEMMs, about 16
/// significant bits of the activation) or rounded to BF16 (`ws.split` false).
#[allow(clippy::too_many_arguments)]
fn lin(f8: &F8Map, s: &Stream, ws: &Workspace, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, m: usize, n: usize, kk: usize) -> Result<()> {
    // MXFP8-stored matrices (`f8`): the same bits as their BF16 values, read from the codes.
    let mx = f8.get(&w).copied();
    if m <= SKINNY_ROWS && kk.is_multiple_of(64) {
        // The same bits as the two GEMMs below, reading W once.
        if let Some(e) = mx {
            if kk.is_multiple_of(128) && m * (kk + 8) * 4 <= 52 * 1024 {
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
    /// hidden state of every token in `ws.hf` (FP32 [t, D]).
    pub fn forward(&self, st: &mut State, ws: &Workspace, s: &Stream, tokens: &[i32]) -> Result<()> {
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
        if !images && t <= GRAPH_ROWS && graphs_on(ws) {
            let kmax = (pos + t).div_ceil(GRAPH_KEYS) * GRAPH_KEYS;
            let key = (t, kmax, st.gdp_bytes.first().map_or(0, |x| x.0));
            let mut graphs = ws.graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                if graphs.len() >= MAX_GRAPHS {
                    graphs.clear();
                }
                let g = Graph::capture(s, |s| self.body(st, ws, s, t, kmax, false))?;
                graphs.insert(key, g);
            }
            graphs[&key].launch(s)?;
        } else {
            self.body(st, ws, s, t, pos + t, images)?;
        }
        st.pos += t;
        Ok(())
    }

    /// The trunk for `t` rows at the device position `ws.tok[0]`; `kmax` >= the last row's key count (sizes the
    /// indexer grid); `images`: splice the image rows [`super::vision::ImageRows::prepare`] uploaded. Enqueues
    /// only (capturable).
    fn body(&self, st: &State, ws: &Workspace, s: &Stream, t: usize, kmax: usize, images: bool) -> Result<()> {
        let cfg = &self.cfg;
        let d = m5::D;
        let eps = cfg.eps;
        let dpos = ws.tok;
        op!(s, "embed", m5::embed(s, ws.tok + 4, t, self.embed, ws.streams))?;
        if images {
            let img = st.images.as_ref().expect("image rows prepared");
            op!(s, "embed", img.apply(s, ws.streams, t))?;
        }
        for (bi, b) in self.blocks.iter().enumerate() {
            let moe = match &b.ffn {
                Some((_, _, Ffn::Moe(m))) => Some(m.as_ref()),
                _ => None,
            };
            op!(s, "read", {
                m5::read(s, ws.streams, t, &b.att_read.fac, b.att_read.norm, eps, 0, ws.a_f)?;
                if let Some(m) = moe {
                    m5::read(s, ws.streams, t, &m.shortcut.fac, m.shortcut.norm, eps, 0, ws.u_f)?;
                }
                Ok::<(), anyhow::Error>(())
            })?;

            match &b.mixer {
                Mixer::Gdp(g) => {
                    let (state, conv) = st.gdp[bi].unwrap();
                    let ld = m5::G_PROJ;
                    op!(s, "gdp.proj", lin(&self.f8, s, ws, ws.a_f, d, g.proj, ws.proj, ld, t, ld, d))?;
                    op!(s, "gdp.conv", m5::gdp_conv(s, ws.proj, ld, t, g.conv, conv, ws.conv))?;
                    op!(s, "gdp.scan", m5::gdp_scan(s, ws.conv, ws.proj, ld, g.a_log, g.dt_bias, state, t, ws.o, m5::GZ))?;
                    op!(s, "gdp.norm", m5::gdp_gated_norm(s, ws.o, m5::GZ, ws.proj + (m5::G_Z_COL * F32) as u64, ld, g.o_norm, eps, t, 0, ws.x_f))?;
                    op!(s, "gdp.wo", lin(&self.f8, s, ws, ws.x_f, m5::GZ, g.wo, ws.y, d, t, d, m5::GZ))?;
                }
                Mixer::Dsa(a) => {
                    let (kv, kvs, ikc, iks) = st.kv[bi].unwrap();
                    let ld = m5::A_PROJ;
                    let col = |c: usize| ws.proj + (c * F32) as u64;
                    op!(s, "dsa.proj", lin(&self.f8, s, ws, ws.a_f, d, a.proj, ws.proj, ld, t, ld, d))?;
                    // Append K and V (FP8, a scale per 128) and the indexer keys (LayerNorm, FP8) to the cache.
                    op!(s, "dsa.kvq", {
                    // Rows from the device position.
                    m5::fp8_group(s, col(m5::A_K_COL), ld, t, m5::AD, kv, m5::KV_ROW, kvs, m5::KV_SCALES, dpos)?;
                    m5::fp8_group(s, col(m5::A_V_COL), ld, t, m5::AD, kv + m5::AD as u64, m5::KV_ROW, kvs + (2 * F32) as u64, m5::KV_SCALES, dpos)?;
                    m5::layernorm(s, col(m5::A_IK_COL), ld, t, m5::ID, a.k_norm_w, a.k_norm_b, cfg.ieps, 0, m5::ID, ws.ik)?;
                    m5::fp8_group(s, ws.ik, m5::ID, t, m5::ID, ikc, m5::ID, iks, 1, dpos)?;
                    // Indexer queries: LayerNorm(a) -> wq_b -> FP8 per head.
                    let iw = m5::IH * m5::ID;
                    m5::layernorm(s, ws.a_f, d, t, d, a.q_norm_w, a.q_norm_b, cfg.ieps, 0, d, ws.qin_f)?;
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
                    op!(s, "dsa.attn", m5::attention(s, ws.proj, ld, kv, kvs, ws.sel, ws.cnt, cfg.topk, t, ws.att, aw, ws.att_part))?;
                    op!(s, "dsa.wo", lin(&self.f8, s, ws, ws.att, aw, a.wo, ws.y, d, t, d, aw))?;
                }
            }
            op!(s, "write", m5::write(s, ws.streams, t, &b.att_write.ret, &b.att_write.w, ws.y, 0, d))?;
            if let Some((rd, wr, ffn)) = &b.ffn {
                op!(s, "read", m5::read(s, ws.streams, t, &rd.fac, rd.norm, eps, 0, ws.f_f))?;
                match ffn {
                    Ffn::Dense(dn) => {
                        let h = cfg.hidden;
                        op!(s, "dense", {
                            lin(&self.f8, s, ws, ws.f_f, d, dn.w1, ws.h, h, t, h, d)?;
                            m5::act(s, ws.h, h, t, h, cfg.clamp, 0, h, ws.h)?;
                            lin(&self.f8, s, ws, ws.h, h, dn.w2, ws.y, d, t, d, h)
                        })?;
                        op!(s, "write", m5::write(s, ws.streams, t, &wr.ret, &wr.w, ws.y, 0, d))?;
                    }
                    Ffn::Moe(m) => {
                        let (lat, eh, ke) = (m5::LAT, m5::EH, m5::KE);
                        op!(s, "moe.router", m5::router(s, ws.u_f, d, m.gate, m.bias, cfg.routed_scale, t, ws.ids, ws.wts, ws.router_sk))?;
                        // The plan before the down projection: the expert kernels read it before their PDL wait.
                        op!(s, "moe.plan", m5::moe_plan(s, ws.ids, t, ws.offsets, ws.pair_tok, ws.pair_of))?;
                        op!(s, "moe.down", {
                            lin(&self.f8, s, ws, ws.u_f, d, m.down, ws.lat, lat, t, lat, d)?;
                            m5::mxfp8_rows(s, ws.lat, lat, t, lat, ws.lat, lat)
                        })?;
                        // Few tokens: the kernels over the active experts only (the same bits).
                        let gemv = t <= SKINNY_ROWS;
                        op!(s, "moe.fc1", if gemv {
                            m5::expert_gemv(s, true, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
                        } else {
                            m5::expert_gemm(s, true, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
                        })?;
                        op!(s, "moe.fc2", {
                            m5::mxfp8_rows(s, ws.eh, eh, t * ke, eh, ws.eh, eh)?;
                            if gemv {
                                m5::expert_gemv(s, false, ws.eh, eh, 0, ws.offsets, t * ke, m.w2c, m.w2s, lat, eh, cfg.clamp, ws.ey, lat)
                            } else {
                                m5::expert_gemm(s, false, ws.eh, eh, 0, ws.offsets, t * ke, m.w2c, m.w2s, lat, eh, cfg.clamp, ws.ey, lat)
                            }
                        })?;
                        op!(s, "moe.up", {
                            m5::moe_combine(s, ws.ey, lat, ws.pair_of, ws.wts, t, ws.acc, lat)?;
                            m5::rmsnorm(s, ws.acc, lat, t, lat, m.norm, eps, 0, lat, ws.acc_f)?;
                            lin(&self.f8, s, ws, ws.acc_f, lat, m.up, ws.y, d, t, d, lat)
                        })?;
                        // Shared expert on the FFN read.
                        op!(s, "moe.shared", {
                            lin(&self.f8, s, ws, ws.f_f, d, m.sh1, ws.h, eh, t, eh, d)?;
                            m5::act(s, ws.h, eh, t, eh, cfg.clamp, 0, eh, ws.h)?;
                            lin(&self.f8, s, ws, ws.h, eh, m.sh2, ws.y2, d, t, d, eh)
                        })?;
                        op!(s, "write", m5::write(s, ws.streams, t, &wr.ret, &wr.w, ws.y, ws.y2, d))?;
                    }
                }
            }
            if let Some(dir) = &ws.dump {
                dump_streams(s, ws, t, dir, bi)?;
            }
        }
        op!(s, "read", m5::read(s, ws.streams, t, &self.readout.fac, self.readout.norm, eps, 0, ws.hf))?;
        Ok(())
    }

    /// Logits FP32 [rows, vocab] in `ws.logits` for hidden rows `row0 .. row0 + rows` of `ws.hf`:
    /// output . (hi + lo) with hi = BF16(h), lo = BF16(h - hi).
    pub fn logits(&self, ws: &Workspace, s: &Stream, row0: usize, rows: usize) -> Result<()> {
        ensure!(rows <= ws.head_rows, "{rows} logit rows (workspace {})", ws.head_rows);
        let d = m5::D;
        let v = self.cfg.vocab;
        let h = ws.hf + (row0 * d * F32) as u64;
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
