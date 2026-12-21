//! The Muse Glimmer text forward pass (eager): a step of up to `chunk` tokens of one sequence through the 52
//! blocks, then logits of chosen rows.
//!
//! One function on every path: prefill, decode and (later) verification steps run the same kernels with the same
//! per-row arithmetic, so a row's results do not depend on how the sequence is split into steps.
//!
//! Per block (FP32 residual h):
//!   a = bf16(norm_in(h)); [q|k|v|g] = W4A16(a); q, k: weightless per-head norms (q x 3.87), RoPE on sliding
//!   layers; K, V -> BF16 cache; o = attention(q) * sigmoid(g) -> BF16; h += norm_post_attn(W4A16(o));
//!   m = norm_pre_ff(h); h += norm_post_ff(down(silu(gate(m)) * up(m))), the MLP per [`MlpAct`];
//! then logits = 20 tanh(0.196 W4A16(bf16(norm(h) w)) / 20).

use anyhow::{Result, ensure};
use quench6k_cuda::kernels as k;
use quench6k_cuda::muse as mk;
use quench6k_cuda::{DeviceBuffer, Stream};

use super::{D, FF, MlpAct, Model, QKVG};

/// Ranked logits kept per scored position.
pub const TOP_K: usize = 32;

/// The drafter's context taps: the residual after these blocks (DFlash2 `target_layer_ids`).
pub const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];

/// A sequence's state: its position and its KV caches (BF16 slot rows [K | V] of both KV heads).
pub struct State {
    pub pos: usize,
    /// Positions the global layers' caches hold.
    pub cap: usize,
    /// Slots of the sliding layers' rings (0: they are linear like the global layers').
    pub ring: usize,
    caches: Vec<DeviceBuffer>,
}

impl State {
    /// Caches for `cap` positions and steps of up to `chunk` tokens.
    pub fn new(model: &Model, cap: usize, chunk: usize) -> Result<Self> {
        // A ring holds a step's keys and the window before each of them.
        let ring = model.cfg.window + chunk;
        let ring = if ring < cap { ring } else { 0 };
        let mut caches = Vec::with_capacity(model.layers.len());
        for l in &model.layers {
            let slots = if l.sliding && ring > 0 { ring } else { cap };
            caches.push(DeviceBuffer::zeroed(slots * mk::KV_ROW * 2)?);
        }
        Ok(Self {
            pos: 0,
            cap,
            ring,
            caches,
        })
    }

    pub fn device_bytes(&self) -> usize {
        self.caches.iter().map(|c| c.bytes()).sum()
    }
}

/// Step buffers for steps of up to `chunk` tokens and logits of up to `head_rows` rows.
pub struct Workspace {
    pub chunk: usize,
    pub head_rows: usize,
    /// FP32 residual [chunk, D].
    pub h: u64,
    /// BF16 projection input [chunk, max(D, FF)].
    pub a16: u64,
    /// FP32 norm output [chunk, D] (the MLP quantizer's input).
    pub af: u64,
    pub qkvg: u64,
    pub q16: u64,
    pub att16: u64,
    /// FP32 projection output [chunk, D].
    pub y: u64,
    /// FP32 [chunk, 2 FF].
    pub gu: u64,
    /// FP32 [chunk, FF].
    pub act: u64,
    /// NVFP4 activations: codes [chunk, FF / 2], scales [chunk, FF / 16], alpha [chunk].
    pub codes: u64,
    pub scales: u64,
    pub alpha: u64,
    pub rope: u64,
    pub tokens: u64,
    /// Logits FP32 [head_rows, vocab].
    pub logits: u64,
    pub targets: u64,
    pub lse: u64,
    pub target: u64,
    pub top_idx: u64,
    pub top_val: u64,
    pub argmax: u64,
    pub argmax_scratch: u64,
    /// Drafter taps (FP32 [TAP_LAYERS, chunk, D]) when enabled.
    pub taps: Option<u64>,
    /// Appends each step's residual rows after every block to `<dir>/h-NN.f32` (FP32 [rows, D], block NN) and the
    /// embedding rows to `h-emb.f32` (checks against other engines' streams).
    pub dump: Option<std::path::PathBuf>,
    /// Image rows (FP32 [*, D], vision::Embeddings) for steps with image tokens: a token id -1 - k takes row k.
    pub image_rows: u64,
    _bufs: Vec<DeviceBuffer>,
}

impl Workspace {
    pub fn new(model: &Model, chunk: usize, head_rows: usize) -> Result<Self> {
        let v = model.cfg.vocab;
        let mut bufs = Vec::new();
        let mut alloc = |bytes: usize| -> Result<u64> {
            let b = DeviceBuffer::zeroed(bytes.max(256))?;
            let a = b.addr();
            bufs.push(b);
            Ok(a)
        };
        let c = chunk;
        let am_scratch = k::argmax_scratch(head_rows, v);
        Ok(Self {
            chunk,
            head_rows,
            h: alloc(c * D * 4)?,
            a16: alloc(c * FF * 2)?,
            af: alloc(c * D * 4)?,
            qkvg: alloc(c * QKVG * 4)?,
            q16: alloc(c * mk::QW * 2)?,
            att16: alloc(c * mk::QW * 2)?,
            y: alloc(c * D * 4)?,
            gu: alloc(c * 2 * FF * 4)?,
            act: alloc(c * FF * 4)?,
            codes: alloc(c * FF / 2)?,
            scales: alloc(c * FF / 16)?,
            alpha: alloc(c * 4)?,
            rope: alloc(c * mk::ROPE_HALF * 8)?,
            tokens: alloc(c * 4)?,
            logits: alloc(head_rows * v * 4)?,
            targets: alloc(head_rows * 4)?,
            lse: alloc(head_rows * 4)?,
            target: alloc(head_rows * 4)?,
            top_idx: alloc(head_rows * TOP_K * 4)?,
            top_val: alloc(head_rows * TOP_K * 4)?,
            argmax: alloc(head_rows * 4)?,
            argmax_scratch: alloc(am_scratch)?,
            taps: None,
            dump: None,
            image_rows: 0,
            _bufs: bufs,
        })
    }

    /// Keeps the residual after each of [`TAP_LAYERS`] for the step's rows (the drafter's context features).
    pub fn enable_taps(&mut self) -> Result<()> {
        let b = DeviceBuffer::zeroed(TAP_LAYERS.len() * self.chunk * D * 4)?;
        self.taps = Some(b.addr());
        self._bufs.push(b);
        Ok(())
    }

    pub fn device_bytes(&self) -> usize {
        self._bufs.iter().map(|b| b.bytes()).sum()
    }
}

impl Model {
    /// One step: `tokens` at the sequence's next positions through every block. The residual after the last
    /// block stays in `ws.h` for [`Model::logits`].
    pub fn forward(
        &self,
        st: &mut State,
        ws: &Workspace,
        s: &Stream,
        tokens: &[i32],
    ) -> Result<()> {
        let t = tokens.len();
        ensure!(
            (1..=ws.chunk).contains(&t),
            "{t} tokens in a step (1 to {})",
            ws.chunk
        );
        ensure!(
            st.pos + t <= st.cap,
            "position {} past the state's capacity {}",
            st.pos + t,
            st.cap
        );
        ensure!(
            tokens
                .iter()
                .all(|&x| (x as usize) < self.cfg.vocab || (x < 0 && ws.image_rows != 0)),
            "token id outside the vocabulary"
        );
        let cfg = &self.cfg;
        let pos0 = st.pos;
        s.upload_to(ws.tokens, tokens)?;
        mk::embed(s, ws.tokens, t, &self.embed, cfg.eps, ws.h)?;
        if tokens.iter().any(|&x| x < 0) {
            quench6k_cuda::muse_vision::splice(s, ws.h, t, D, ws.tokens, ws.image_rows)?;
        }
        mk::rope_table(s, pos0, t, cfg.theta, ws.rope)?;
        self.dump(ws, s, "emb", t)?;
        let cfg_auto = mk::CFG_AUTO;
        for (i, l) in self.layers.iter().enumerate() {
            let cache = st.caches[i].addr();
            let ring = if l.sliding { st.ring } else { 0 };
            // Attention.
            mk::rmsnorm(s, ws.h, D, t, D, l.norms[0], cfg.eps, ws.a16, D, 0, 0)?;
            mk::w4a16(s, ws.a16, D, &l.qkvg, ws.qkvg, QKVG, t, cfg_auto)?;
            mk::attn_prep(
                s,
                ws.qkvg,
                QKVG,
                t,
                pos0,
                if l.sliding { ws.rope } else { 0 },
                cfg.eps,
                cfg.q_scale,
                ws.q16,
                cache,
                ring,
            )?;
            let window = if l.sliding { cfg.window } else { 0 };
            mk::attention(
                s,
                ws.q16,
                ws.qkvg + (mk::GCOL * 4) as u64,
                QKVG,
                t,
                pos0,
                cache,
                ring,
                window,
                ws.att16,
            )?;
            mk::w4a16(s, ws.att16, mk::QW, &l.o, ws.y, D, t, cfg_auto)?;
            mk::norm_add(s, ws.h, ws.y, D, t, D, l.norms[1], cfg.post_eps)?;
            // MLP.
            match self.mlp {
                MlpAct::Bf16 => {
                    mk::rmsnorm(s, ws.h, D, t, D, l.norms[2], cfg.eps, ws.a16, D, 0, 0)?;
                    mk::w4a16(s, ws.a16, D, &l.gu, ws.gu, 2 * FF, t, cfg_auto)?;
                    mk::swiglu(s, ws.gu, t, FF, 0, ws.a16)?;
                    mk::w4a16(s, ws.a16, FF, &l.down, ws.y, D, t, cfg_auto)?;
                }
                MlpAct::Static | MlpAct::Dynamic => {
                    let st_in = |x: f32| if self.mlp == MlpAct::Static { x } else { 0.0 };
                    mk::rmsnorm(s, ws.h, D, t, D, l.norms[2], cfg.eps, 0, 0, ws.af, D)?;
                    mk::quantize(
                        s,
                        ws.af,
                        D,
                        t,
                        D,
                        st_in(l.gu_in),
                        ws.codes,
                        ws.scales,
                        ws.alpha,
                    )?;
                    mk::w4a4(
                        s,
                        ws.codes,
                        ws.scales,
                        ws.alpha,
                        &l.gu,
                        ws.gu,
                        2 * FF,
                        t,
                        cfg_auto,
                    )?;
                    mk::swiglu(s, ws.gu, t, FF, ws.act, 0)?;
                    mk::quantize(
                        s,
                        ws.act,
                        FF,
                        t,
                        FF,
                        st_in(l.down_in),
                        ws.codes,
                        ws.scales,
                        ws.alpha,
                    )?;
                    mk::w4a4(
                        s, ws.codes, ws.scales, ws.alpha, &l.down, ws.y, D, t, cfg_auto,
                    )?;
                }
            }
            mk::norm_add(s, ws.h, ws.y, D, t, D, l.norms[3], cfg.post_eps)?;
            if let Some(taps) = ws.taps
                && let Some(j) = TAP_LAYERS.iter().position(|&x| x == i)
            {
                s.copy_d2d(taps + (j * ws.chunk * D * 4) as u64, ws.h, t * D * 4)?;
            }
            self.dump(ws, s, &format!("{i:02}"), t)?;
        }
        st.pos += t;
        Ok(())
    }

    fn dump(&self, ws: &Workspace, s: &Stream, name: &str, t: usize) -> Result<()> {
        let Some(dir) = &ws.dump else { return Ok(()) };
        use std::io::Write;
        std::fs::create_dir_all(dir)?;
        let h = s.download::<f32>(ws.h, t * D)?;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(format!("h-{name}.f32")))?;
        f.write_all(&h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(())
    }

    /// Logits FP32 [rows, vocab] in `ws.logits` of rows row0 .. row0 + rows of the last step.
    pub fn logits(&self, ws: &Workspace, s: &Stream, row0: usize, rows: usize) -> Result<()> {
        ensure!(
            rows <= ws.head_rows,
            "{rows} logit rows (workspace {})",
            ws.head_rows
        );
        let v = self.cfg.vocab;
        let h = ws.h + (row0 * D * 4) as u64;
        mk::rmsnorm(
            s,
            h,
            D,
            rows,
            D,
            self.final_norm,
            self.cfg.eps,
            ws.a16,
            D,
            0,
            0,
        )?;
        mk::w4a16(s, ws.a16, D, &self.head, ws.logits, v, rows, mk::CFG_AUTO)?;
        mk::softcap(
            s,
            ws.logits,
            rows,
            v,
            v,
            self.cfg.output_multiplier,
            self.cfg.softcap,
        )
    }

    /// Argmax of the first `rows` logit rows.
    pub fn argmax(&self, ws: &Workspace, s: &Stream, rows: usize) -> Result<Vec<i32>> {
        let v = self.cfg.vocab;
        k::argmax(s, ws.logits, rows, v, v, ws.argmax_scratch, ws.argmax)?;
        s.download::<i32>(ws.argmax, rows)
    }
}
