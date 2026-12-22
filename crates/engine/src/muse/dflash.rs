//! Muse Glimmer 1.5's DFlash2 block drafter (`Muse-Glimmer-1.5-30B-NVFP4-assistant`): five dense layers that draft
//! 15 tokens in one pass over the block [anchor, mask x 15], conditioned on the target's residual after blocks
//! 1, 13, 25, 37 and 49 ([`TAP_LAYERS`]). The kernels are the Flash-Next drafter's, generalized
//! (`kernels/dflash.cu`, [`quench6k_cuda::muse_dflash`]).
//!
//! Per committed position the five taps (BF16, concatenated) go through `fc` (NVFP4 W4A16 [6656, 33280]) and
//! `hidden_norm` (plain gain), then each layer's k / v projections, k-norm and RoPE (theta 5e5) into a ring of the
//! last [`RING`] positions. A drafting pass: the block's rows are the target's NVFP4 embedding rows (no norm), each
//! layer `r += conv1(o_proj(attention(conv0(norm(r)))))` and the same around the SwiGLU MLP, where conv0 / conv1
//! are two-tap dynamic convolutions over the block whose coefficients come from the normed input (`kernel_projection`,
//! BF16) plus a base kernel; attention is non-causal over the block and sees the ring keys within the window
//! (2048). Then the final norm, the target's head (raw logits: no multiplier, no soft cap), the top 16 per row and
//! the candidate selector's greedy walk (unary logit + <P[prev] * hidden_projection(row), S[cand]>, BF16
//! codebooks). Weights as shipped: the projections NVFP4 W4A16 (q | k | v and gate | up stacked; they share their
//! global scales), the convolutions' projections, selector and codebooks BF16.
//!
//! Verification is the target's: only the drafts differ, never the output.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use quench6k_cuda::kernels as k;
use quench6k_cuda::muse as mk;
use quench6k_cuda::muse_dflash as dk;
use quench6k_cuda::{DeviceBuffer, Graph, Stream};
use serde_json::Value;

use super::forward::{TAP_LAYERS, prof};
use super::{D, FF, Loader, Model, Nvfp4};
use crate::checkpoint::Checkpoint;
use crate::model::Linear;
use quench6k_cuda::kernels::WeightFormat;

pub use dk::{BLOCK, DRAFTS, RING};
/// Priors of the draft policy's costs (seconds; refined as steps are timed): a one-token target step, each
/// further row of a verification step, a drafting round (one sequence, 450 W).
pub const POLICY_COSTS: (f64, f64, f64) = (0.0125, 0.00013, 0.0037);

pub const LAYERS: usize = 5;
const QKV: usize = (dk::QH + 2 * dk::KVH) * dk::HD;
const KV: usize = 2 * dk::KVH * dk::HD;
const QW: usize = dk::QH * dk::HD;
/// Dynamic convolution coefficients per row: [side 2][tap 2][group D / 16].
const DYN: usize = 4 * D / 16;
/// Context rows of one prefill pass at most (only the last RING positions of a prompt reach the ring).
pub const PREFILL_CAP: usize = RING;
/// Context rows per sequence of a drafting round (the anchor and the accepted drafts of the last verification).
pub const ROUND_CAP: usize = BLOCK;

struct DLayer {
    in_norm: u64,
    post_norm: u64,
    attn_conv: (Linear, u64),
    mlp_conv: (Linear, u64),
    qkv: Nvfp4,
    /// The k | v rows of `qkv` (context rows need no queries).
    kv: Nvfp4,
    o: Nvfp4,
    q_norm: u64,
    k_norm: u64,
    gu: Nvfp4,
    down: Nvfp4,
}

pub struct Drafter {
    fc: Nvfp4,
    hidden_norm: u64,
    norm: u64,
    layers: Vec<DLayer>,
    select_proj: Linear,
    pred_cb: u64,
    succ_cb: u64,
    pub mask: i32,
    pub device_bytes: usize,
    _buffers: Vec<DeviceBuffer>,
}

/// QUENCH6K_MUSE_DF_CFG=<n>: the W4A16 GEMV variant of the drafter's projections (benches; the same bits).
fn gemv_cfg() -> i32 {
    static C: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("QUENCH6K_MUSE_DF_CFG").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// A W4A16 projection of the drafter's rows: up to 16 on the GEMV kernels.
fn w4(s: &Stream, a: u64, lda: usize, w: &Nvfp4, y: u64, ldy: usize, rows: usize) -> Result<()> {
    if rows <= 16 {
        mk::w4a16_gemv(s, a, lda, w, y, ldy, rows, gemv_cfg())
    } else {
        mk::w4a16(s, a, lda, w, y, ldy, rows, mk::CFG_AUTO)
    }
}

fn bf16_linear(addr: u64, n: usize, kk: usize) -> Linear {
    Linear {
        fmt: WeightFormat::Bf16,
        addr,
        scale: 0,
        n,
        k: kk,
    }
}

impl Drafter {
    /// Loads the drafter from `dir` and checks that it is made for `model` (sizes, taps, vocabulary).
    pub fn load(dir: &Path, model: &Model, s: &Stream) -> Result<Self> {
        dk::check_layout()?;
        let cfg: Value = serde_json::from_slice(
            &std::fs::read(dir.join("config.json")).with_context(|| format!("reading {}/config.json", dir.display()))?,
        )?;
        let dc = &cfg["dflash_config"];
        let num = |v: &Value| v.as_u64().map(|x| x as usize);
        let arch = cfg["architectures"][0].as_str().unwrap_or("");
        ensure!(arch == "DFlash2DraftModel", "{}: architecture {arch:?}, expected DFlash2DraftModel", dir.display());
        let expect = [
            ("hidden_size", num(&cfg["hidden_size"]), D),
            ("num_hidden_layers", num(&cfg["num_hidden_layers"]), LAYERS),
            ("num_attention_heads", num(&cfg["num_attention_heads"]), dk::QH),
            ("num_key_value_heads", num(&cfg["num_key_value_heads"]), dk::KVH),
            ("head_dim", num(&cfg["head_dim"]), dk::HD),
            ("intermediate_size", num(&cfg["intermediate_size"]), FF),
            ("vocab_size", num(&cfg["vocab_size"]), model.cfg.vocab),
            ("sliding_window", num(&cfg["sliding_window"]), dk::WINDOW),
            ("block_size", num(&dc["block_size"]), BLOCK),
            ("conv_kernel_size", num(&dc["conv_kernel_size"]), 2),
            ("conv_group_size", num(&dc["conv_group_size"]), 16),
            ("selector_rank", num(&dc["selector_rank"]), dk::RANK),
            ("selector_top_k", num(&dc["selector_top_k"]), dk::CAND),
        ];
        for (name, got, want) in expect {
            ensure!(got == Some(want), "drafter {name} {got:?}, expected {want}");
        }
        let taps: Vec<usize> = dc["target_layer_ids"].as_array().map(|a| a.iter().filter_map(num).collect()).unwrap_or_default();
        ensure!(taps == TAP_LAYERS, "drafter target layers {taps:?}, expected {TAP_LAYERS:?}");
        ensure!(cfg["is_causal"].as_bool() == Some(false), "the drafter must be non-causal");
        ensure!(
            cfg["rope_parameters"]["rope_theta"].as_f64() == Some(500000.0) && cfg["rope_parameters"]["rope_type"].as_str() == Some("default"),
            "drafter RoPE must be default with theta 500000"
        );
        ensure!(cfg["rms_norm_eps"].as_f64() == Some(1e-5), "drafter rms_norm_eps must be 1e-5");
        ensure!(
            cfg["layer_types"].as_array().is_some_and(|a| a.len() == LAYERS && a.iter().all(|t| t == "sliding_attention")),
            "drafter layers must all be sliding_attention"
        );
        for (key, want) in [("input_embedding_scale", 1.0), ("output_multiplier", 1.0)] {
            ensure!(dc[key].as_f64().unwrap_or(want) == want, "drafter {key} {:?} is not supported", dc[key]);
        }
        ensure!(
            cfg["final_logit_softcapping"].is_null() && dc["final_logit_softcapping"].is_null(),
            "drafter logit softcapping is not supported"
        );
        ensure!(dc["sample_from_anchor"].as_bool() != Some(true), "drafter sample_from_anchor is not supported");
        let qc = &cfg["quantization_config"];
        ensure!(
            qc["quant_algo"].as_str() == Some("W4A16_NVFP4") && num(&qc["group_size"]) == Some(16),
            "drafter quantization {:?}, expected W4A16_NVFP4 in groups of 16",
            qc["quant_algo"]
        );
        let mask = dc["mask_token_id"].as_i64().context("drafter config lacks mask_token_id")? as i32;
        ensure!(mask >= 0 && (mask as usize) < model.cfg.vocab, "drafter mask token {mask}");

        let t0 = std::time::Instant::now();
        let ck = Checkpoint::open(dir)?;
        let mut ld = Loader {
            ck: &ck,
            s,
            buffers: Vec::new(),
            parts: Vec::new(),
            host: Vec::new(),
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("layers.{i}");
            let a = |x: &str| format!("{p}.self_attn.{x}_proj");
            let m = |x: &str| format!("{p}.mlp.{x}_proj");
            let (qn, kn, vn) = (a("q"), a("k"), a("v"));
            let qkv = ld.nvfp4("drafter", &[(&qn, QW), (&kn, KV / 2), (&vn, KV / 2)], D)?;
            let kv = Nvfp4 {
                codes: qkv.codes + (QW * D / 2) as u64,
                scales: qkv.scales + (QW * D / 16) as u64,
                ws2: qkv.ws2,
                n: KV,
                k: D,
            };
            let o = ld.nvfp4("drafter", &[(&a("o"), D)], QW)?;
            let (gn, un) = (m("gate"), m("up"));
            let gu = ld.nvfp4("drafter", &[(&gn, FF), (&un, FF)], D)?;
            let down = ld.nvfp4("drafter", &[(&m("down"), D)], FF)?;
            let mut conv = |c: &str| -> Result<(Linear, u64)> {
                let w = ld.bf16("drafter", &format!("{p}.{c}.kernel_projection.weight"), &[DYN, D])?;
                let base = ld.bf16("drafter", &format!("{p}.{c}.base_kernel"), &[2, 2, D])?;
                Ok((bf16_linear(w, DYN, D), base))
            };
            let (attn_conv, mlp_conv) = (conv("attention_conv")?, conv("mlp_conv")?);
            layers.push(DLayer {
                in_norm: ld.bf16("drafter", &format!("{p}.input_layernorm.weight"), &[D])?,
                post_norm: ld.bf16("drafter", &format!("{p}.post_attention_layernorm.weight"), &[D])?,
                attn_conv,
                mlp_conv,
                qkv,
                kv,
                o,
                q_norm: ld.bf16("drafter", &format!("{p}.self_attn.q_norm.weight"), &[dk::HD])?,
                k_norm: ld.bf16("drafter", &format!("{p}.self_attn.k_norm.weight"), &[dk::HD])?,
                gu,
                down,
            });
        }
        let fc = ld.nvfp4("drafter", &[("fc", D)], dk::TAPS * D)?;
        let hidden_norm = ld.bf16("drafter", "hidden_norm.weight", &[D])?;
        let norm = ld.bf16("drafter", "norm.weight", &[D])?;
        let vocab = model.cfg.vocab;
        let sp = ld.bf16("drafter", "candidate_selector.hidden_projection.weight", &[dk::RANK, D])?;
        let pred_cb = ld.bf16("drafter", "candidate_selector.predecessor_codebook", &[vocab, dk::RANK])?;
        let succ_cb = ld.bf16("drafter", "candidate_selector.successor_codebook", &[vocab, dk::RANK])?;
        let device_bytes = ld.parts.iter().map(|p| p.1).sum();
        // Every tensor of the checkpoint is used.
        let used = LAYERS * 29 + 8;
        ensure!(
            ck.tensors.len() == used,
            "drafter checkpoint has {} tensors, the drafter reads {used}",
            ck.tensors.len()
        );
        eprintln!(
            "DFlash2 drafter {}: {:.2} GiB in {:.1} s",
            dir.display(),
            device_bytes as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            fc,
            hidden_norm,
            norm,
            layers,
            select_proj: bf16_linear(sp, dk::RANK, D),
            pred_cb,
            succ_cb,
            mask,
            device_bytes,
            _buffers: ld.buffers,
        })
    }
}

/// A sequence's drafter state: the context rings ([layer][K, V][RING, 8, 128] BF16) and which positions they
/// hold: those in [max(lo, hi - RING), hi).
pub struct DState {
    rings: DeviceBuffer,
    pub lo: usize,
    pub hi: usize,
}

impl DState {
    pub fn new() -> Result<Self> {
        Ok(Self {
            rings: DeviceBuffer::zeroed(LAYERS * dk::RING_BYTES)?,
            lo: 0,
            hi: 0,
        })
    }

    pub fn bytes() -> usize {
        LAYERS * dk::RING_BYTES
    }

    /// The rings' device memory ([`DState::bytes`] bytes), for stored contexts.
    pub fn rings_addr(&self) -> u64 {
        self.rings.addr()
    }

    fn ring(&self, layer: usize) -> u64 {
        self.rings.addr() + (layer * dk::RING_BYTES) as u64
    }

    /// The first position whose context the rings still hold.
    pub fn first(&self) -> usize {
        self.lo.max(self.hi.saturating_sub(RING))
    }

    /// Back to position `pos`: positions at or after it are forgotten (the target took them back).
    pub fn truncate(&mut self, pos: usize) {
        if pos < self.hi {
            self.lo = self.first().min(pos);
            self.hi = pos;
        }
    }

    /// Forgets everything.
    pub fn reset(&mut self) {
        self.lo = 0;
        self.hi = 0;
    }

    /// Context rows for positions pos0 .. are about to be written: positions from pos0 on are replaced, and a gap
    /// after the held ones starts the rings over.
    fn begin(&mut self, pos0: usize) {
        self.truncate(pos0);
        if pos0 > self.hi {
            self.lo = pos0;
            self.hi = pos0;
        }
    }
}

/// One sequence of a drafting round: its context rows (taps rows `row0 .. row0 + c` of the target's last step,
/// positions `pos .. pos + c`) and its anchor (the token at position `pos + c`, the first not yet in the target).
#[derive(Clone, Copy, Debug)]
pub struct RoundSeq {
    pub pos: usize,
    pub row0: usize,
    pub c: usize,
    pub anchor: i32,
}

/// Step buffers of the drafter for rounds of up to `seqs` sequences.
pub struct Scratch {
    pub seqs: usize,
    ctx_rows: usize,
    hdr: DeviceBuffer,
    tab: DeviceBuffer,
    feat: u64,
    ctx_f: u64,
    ctx_bf: u64,
    ctx_kv: u64,
    h: u64,
    hn: u64,
    hc: u64,
    dynb: u64,
    qkv: u64,
    q: u64,
    bk: u64,
    bv: u64,
    att: u64,
    part: u64,
    o: u64,
    gu: u64,
    act: u64,
    out: u64,
    pub logits: u64,
    ids: u64,
    vals: u64,
    hp: u64,
    drafts: u64,
    conf: u64,
    /// Captured rounds by sequence count (and the tap buffer they read).
    graphs: std::collections::HashMap<(usize, u64, usize), Graph>,
    seen: std::collections::HashSet<(usize, u64, usize)>,
    _bufs: Vec<DeviceBuffer>,
}

impl Scratch {
    pub fn new(model: &Model, seqs: usize) -> Result<Self> {
        let seqs = seqs.max(1);
        let mut bufs = Vec::new();
        let mut alloc = |bytes: usize| -> Result<u64> {
            let b = DeviceBuffer::zeroed(bytes.max(256))?;
            let a = b.addr();
            bufs.push(b);
            Ok(a)
        };
        let r = seqs * BLOCK;
        let c = PREFILL_CAP.max(seqs * ROUND_CAP);
        let v = model.cfg.vocab;
        let sc = Self {
            seqs,
            ctx_rows: c,
            hdr: DeviceBuffer::zeroed(seqs * dk::HDR * 4)?,
            tab: DeviceBuffer::zeroed(LAYERS * seqs * 8)?,
            feat: alloc(c * dk::TAPS * D * 2)?,
            ctx_f: alloc(c * D * 4)?,
            ctx_bf: alloc(c * D * 2)?,
            ctx_kv: alloc(c * KV * 4)?,
            h: alloc(r * D * 4)?,
            hn: alloc(r * D * 2)?,
            hc: alloc(r * D * 2)?,
            dynb: alloc(r * DYN * 4)?,
            qkv: alloc(r * QKV * 4)?,
            q: alloc(r * QW * 4)?,
            bk: alloc(r * KV / 2 * 2)?,
            bv: alloc(r * KV / 2 * 2)?,
            att: alloc(r * QW * 2)?,
            part: alloc(dk::attention_floats(seqs) * 4)?,
            o: alloc(r * D * 4)?,
            gu: alloc(r * 2 * FF * 4)?,
            act: alloc(r * FF * 2)?,
            out: alloc(r * D * 2)?,
            logits: alloc(r * v * 4)?,
            ids: alloc(r * dk::CAND * 4)?,
            vals: alloc(r * dk::CAND * 4)?,
            hp: alloc(r * dk::RANK * 4)?,
            drafts: alloc(seqs * DRAFTS * 4)?,
            conf: alloc(seqs * DRAFTS * 4)?,
            graphs: Default::default(),
            seen: Default::default(),
            _bufs: Vec::new(),
        };
        Ok(Self { _bufs: bufs, ..sc })
    }

    pub fn device_bytes(&self) -> usize {
        self._bufs.iter().map(|b| b.bytes()).sum::<usize>() + self.hdr.bytes() + self.tab.bytes()
    }

    /// Headers and ring tables of `states` (one header per sequence: lo, ctx, blk, block tokens, c, row0).
    fn upload(&self, d: &Drafter, s: &Stream, states: &[&DState], hdrs: &[[i32; dk::HDR]]) -> Result<()> {
        let n = states.len();
        let mut tab = vec![0u64; LAYERS * self.seqs];
        for (z, st) in states.iter().enumerate() {
            for l in 0..LAYERS {
                tab[l * self.seqs + z] = st.ring(l);
            }
        }
        let _ = d;
        let flat: Vec<i32> = hdrs.iter().flatten().copied().collect();
        debug_assert_eq!(flat.len(), n * dk::HDR);
        s.upload_to(self.hdr.addr(), &flat)?;
        s.upload_to(self.tab.addr(), &tab)
    }
}

fn header(lo: usize, ctx: usize, c: usize, row0: usize, blk: usize, anchor: i32, mask: i32) -> [i32; dk::HDR] {
    let mut h = [0i32; dk::HDR];
    h[dk::H_LO] = lo as i32;
    h[dk::H_CTX] = ctx as i32;
    h[dk::H_BLK] = blk as i32;
    h[dk::H_TOK] = anchor;
    for t in &mut h[dk::H_TOK + 1..dk::H_TOK + BLOCK] {
        *t = mask;
    }
    h[dk::H_C] = c as i32;
    h[dk::H_ROW0] = row0 as i32;
    h
}

/// Drafts of a round: per sequence [`DRAFTS`] tokens and each one's probability among its candidates.
#[derive(Clone, Debug, Default)]
pub struct Drafts {
    pub tokens: Vec<Vec<i32>>,
    pub conf: Vec<Vec<f32>>,
}

/// QUENCH6K_MUSE_DRAFT_GRAPHS=0: drafting rounds run eagerly (the same bits).
fn graphs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_MUSE_DRAFT_GRAPHS").map_or(true, |v| v != "0"))
}

impl Drafter {
    /// Adds context rows (a prompt's prefill): tap rows `row0 .. row0 + rows` of `taps` (FP32 [TAP_LAYERS, tap_ld,
    /// D], the target workspace's) at positions `pos0 ..`. Only the last [`RING`] positions are kept, so callers
    /// may skip earlier ones.
    #[allow(clippy::too_many_arguments)]
    pub fn context(
        &self,
        sc: &Scratch,
        st: &mut DState,
        s: &Stream,
        taps: u64,
        tap_ld: usize,
        row0: usize,
        rows: usize,
        pos0: usize,
    ) -> Result<()> {
        // Rows that would be overwritten in the ring right away are skipped.
        let skip = rows.saturating_sub(RING);
        let (row0, rows, pos0) = (row0 + skip, rows - skip, pos0 + skip);
        if rows == 0 {
            return Ok(());
        }
        st.begin(pos0);
        let mut done = 0;
        while done < rows {
            let n = (rows - done).min(PREFILL_CAP.min(sc.ctx_rows));
            let h = header(st.lo, pos0 + done, n, row0 + done, 0, 0, self.mask);
            sc.upload(self, s, &[&*st], &[h])?;
            self.context_pass(sc, s, taps, tap_ld, 1, n)?;
            done += n;
            st.hi = pos0 + done;
        }
        Ok(())
    }

    /// Context projection of `seqs` sequences' rows (slots of `cap` rows each; the headers say how many are real).
    fn context_pass(&self, sc: &Scratch, s: &Stream, taps: u64, tap_ld: usize, seqs: usize, cap: usize) -> Result<()> {
        let rows = seqs * cap;
        let hdr = sc.hdr.addr();
        dk::gather(s, taps, tap_ld, hdr, seqs, cap, sc.feat)?;
        prof::mark(s, "df_gather")?;
        w4(s, sc.feat, dk::TAPS * D, &self.fc, sc.ctx_f, D, rows)?;
        prof::mark(s, "df_fc")?;
        dk::rmsnorm(s, sc.ctx_f, D, self.hidden_norm, sc.ctx_bf, D, rows)?;
        prof::mark(s, "df_norm")?;
        for (i, l) in self.layers.iter().enumerate() {
            w4(s, sc.ctx_bf, D, &l.kv, sc.ctx_kv, KV, rows)?;
            prof::mark(s, "df_ctx_kvproj")?;
            dk::ctx_kv(s, sc.ctx_kv, KV, l.k_norm, hdr, seqs, cap, sc.tab.addr() + (i * sc.seqs * 8) as u64, 1)?;
            prof::mark(s, "df_ctx_kv")?;
        }
        Ok(())
    }

    fn bf16_lin(&self, s: &Stream, x: u64, w: &Linear, y: u64, ldy: usize, rows: usize) -> Result<()> {
        dk::bf16_gemv(s, x, w.k, w.addr, y, ldy, rows, w.n, w.k)
    }

    /// The block pass of `seqs` sequences (headers uploaded): drafts and their probabilities in the scratch.
    fn block_pass(&self, model: &Model, sc: &Scratch, s: &Stream, seqs: usize) -> Result<()> {
        let rows = seqs * BLOCK;
        let hdr = sc.hdr.addr();
        let e = &model.embed;
        dk::embed(s, hdr, seqs, e.codes, e.scales, e.ws2, sc.h)?;
        prof::mark(s, "df_embed")?;
        let side1 = (2 * D / 16 * 4) as u64;
        for (i, l) in self.layers.iter().enumerate() {
            // Attention: norm, convolution, projections, head norms and RoPE, block attention, output projection,
            // convolution added to the residual.
            dk::rmsnorm(s, sc.h, D, l.in_norm, sc.hn, D, rows)?;
            prof::mark(s, "df_norm")?;
            self.bf16_lin(s, sc.hn, &l.attn_conv.0, sc.dynb, DYN, rows)?;
            prof::mark(s, "df_convproj")?;
            dk::conv(s, sc.hn, true, sc.dynb, DYN, l.attn_conv.1, sc.hc, false, rows)?;
            prof::mark(s, "df_conv")?;
            w4(s, sc.hc, D, &l.qkv, sc.qkv, QKV, rows)?;
            prof::mark(s, "df_qkv")?;
            dk::block_qkv(s, sc.qkv, l.q_norm, l.k_norm, hdr, seqs, sc.q, sc.bk, sc.bv)?;
            prof::mark(s, "df_qknorm")?;
            dk::attention(s, sc.q, sc.bk, sc.bv, hdr, seqs, sc.tab.addr() + (i * sc.seqs * 8) as u64, 1, sc.part, sc.att)?;
            prof::mark(s, "df_attn")?;
            w4(s, sc.att, QW, &l.o, sc.o, D, rows)?;
            prof::mark(s, "df_o")?;
            dk::conv(s, sc.o, false, sc.dynb + side1, DYN, l.attn_conv.1 + (2 * D * 2) as u64, sc.h, true, rows)?;
            prof::mark(s, "df_conv")?;
            // MLP, the same way.
            dk::rmsnorm(s, sc.h, D, l.post_norm, sc.hn, D, rows)?;
            prof::mark(s, "df_norm")?;
            self.bf16_lin(s, sc.hn, &l.mlp_conv.0, sc.dynb, DYN, rows)?;
            prof::mark(s, "df_convproj")?;
            dk::conv(s, sc.hn, true, sc.dynb, DYN, l.mlp_conv.1, sc.hc, false, rows)?;
            prof::mark(s, "df_conv")?;
            w4(s, sc.hc, D, &l.gu, sc.gu, 2 * FF, rows)?;
            prof::mark(s, "df_gu")?;
            mk::swiglu(s, sc.gu, rows, FF, 0, sc.act)?;
            prof::mark(s, "df_swiglu")?;
            w4(s, sc.act, FF, &l.down, sc.o, D, rows)?;
            prof::mark(s, "df_down")?;
            dk::conv(s, sc.o, false, sc.dynb + side1, DYN, l.mlp_conv.1 + (2 * D * 2) as u64, sc.h, true, rows)?;
            prof::mark(s, "df_conv")?;
        }
        dk::rmsnorm(s, sc.h, D, self.norm, sc.out, D, rows)?;
        prof::mark(s, "df_norm")?;
        // Every block row through the target's head (raw logits), its top 16, the selector's projection and walk
        // (row 0 of each block, the anchor's, is not used).
        let v = model.cfg.vocab;
        w4(s, sc.out, D, &model.head, sc.logits, v, rows)?;
        prof::mark(s, "df_head")?;
        k::topk(s, sc.logits, rows, v, v, dk::CAND, false, sc.ids, sc.vals)?;
        prof::mark(s, "df_topk")?;
        self.bf16_lin(s, sc.out, &self.select_proj, sc.hp, dk::RANK, rows)?;
        prof::mark(s, "df_selproj")?;
        dk::select(s, sc.ids, sc.vals, sc.hp, self.pred_cb, self.succ_cb, hdr, seqs, sc.drafts, sc.conf)?;
        prof::mark(s, "df_select")
    }

    /// A drafting round for `states` (at most `sc.seqs`): each sequence's context rows from the target's last step
    /// (tap rows of `taps`, FP32 [TAP_LAYERS, tap_ld, D]) into its rings, then the block pass from its anchor.
    /// Runs as a CUDA graph per sequence count.
    #[allow(clippy::too_many_arguments)]
    pub fn round(
        &self,
        model: &Model,
        sc: &mut Scratch,
        s: &Stream,
        states: &mut [&mut DState],
        seqs: &[RoundSeq],
        taps: u64,
        tap_ld: usize,
    ) -> Result<Drafts> {
        let n = states.len();
        ensure!(n == seqs.len() && (1..=sc.seqs).contains(&n), "{n} sequences in a drafting round (1 to {})", sc.seqs);
        let mut hdrs = Vec::with_capacity(n);
        for (st, q) in states.iter_mut().zip(seqs) {
            ensure!(q.c <= ROUND_CAP, "{} context rows in a drafting round", q.c);
            let pos = q.pos;
            st.begin(pos);
            let blk = pos + q.c;
            hdrs.push(header(st.first(), pos, q.c, q.row0, blk, q.anchor, self.mask));
            // The rings hold the new rows once the round has run.
            st.hi = blk;
        }
        let refs: Vec<&DState> = states.iter().map(|st| &**st).collect();
        prof::mark(s, "start")?;
        sc.upload(self, s, &refs, &hdrs)?;
        prof::mark(s, "df_upload")?;
        let body = |sc: &Scratch, s: &Stream| -> Result<()> {
            self.context_pass(sc, s, taps, tap_ld, n, ROUND_CAP)?;
            self.block_pass(model, sc, s, n)
        };
        let key = (n, taps, tap_ld);
        if graphs_on() && !super::forward::prof::on() {
            if let Some(g) = sc.graphs.get(&key) {
                g.launch(s)?;
            } else if sc.seen.insert(key) {
                body(sc, s)?;
            } else {
                let g = Graph::capture(s, |s| body(sc, s))?;
                g.launch(s)?;
                sc.graphs.insert(key, g);
            }
        } else {
            body(sc, s)?;
        }
        let tok = s.download::<i32>(sc.drafts, n * DRAFTS)?;
        let conf = s.download::<f32>(sc.conf, n * DRAFTS)?;
        prof::mark(s, "df_download")?;
        prof::flush()?;
        Ok(Drafts {
            tokens: tok.chunks(DRAFTS).map(|c| c.to_vec()).collect(),
            conf: conf.chunks(DRAFTS).map(|c| c.to_vec()).collect(),
        })
    }

    /// Debug / reference checks: the block rows' top-16 candidates and logits (FP32) and the selector's hidden
    /// projection of the last round, per block row of sequence 0.
    pub fn last_candidates(&self, sc: &Scratch, s: &Stream) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>)> {
        Ok((
            s.download::<i32>(sc.ids, BLOCK * dk::CAND)?,
            s.download::<f32>(sc.vals, BLOCK * dk::CAND)?,
            s.download::<f32>(sc.hp, BLOCK * dk::RANK)?,
        ))
    }
}
