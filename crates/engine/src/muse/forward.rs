//! The Muse Glimmer text forward pass and its serving API.
//!
//! One function on every path: prefill, decode and verification steps run the same per-row arithmetic, so a
//! row's bits do not depend on how a sequence is split into steps, on how many rows or sequences a step has, or
//! on which other sequences share it.
//!
//! Per block (FP32 residual h):
//!   a = bf16(norm_in(h)); [q|k|v|g] = W4A16(a); q, k: weightless per-head norms (q x 3.87), RoPE on sliding
//!   layers; K, V -> BF16 cache; o = attention(q) * sigmoid(g) -> BF16; h += norm_post_attn(W4A16(o));
//!   m = norm_pre_ff(h); h += norm_post_ff(down(silu(gate(m)) * up(m))), the MLP per [`MlpAct`];
//! then logits = 20 tanh(0.196 W4A16(bf16(norm(h) w)) / 20).
//!
//! # Serving API
//!
//! - [`State`]: one sequence. The global layers' caches are linear (13 KiB per position, mapped as the sequence
//!   grows: [`State::growable`], [`State::reserve`], [`State::trim`]); the sliding layers' are rings of
//!   [`ring_slots`] positions (the window, a step of [`MAX_STEP`] rows and a rewind margin of [`RING_MARGIN`]),
//!   fixed per sequence ([`State::ring_bytes`]). `history` holds the tokens at positions < `pos`.
//! - [`Workspace`]: step buffers shared by every sequence; [`Workspace::with_seqs`] sizes it for batched steps of up
//!   to `seqs` sequences.
//! - [`Model::forward`]: one sequence, any step of 1 ..= `ws.chunk` tokens (prefill chunks, decode, verification).
//!   Canonical chunked prefill: any split of a prompt into steps gives the same bits.
//! - [`Model::step`]: several sequences in one pass, 1 ..= [`MAX_STEP`] tokens each (the pending token and its
//!   drafts); rows sequence by sequence. Each sequence's rows, caches and logits get the bits of its step alone.
//! - [`Model::logits`] / [`Model::argmax`]: logits of rows of the last step (FP32 [rows, vocab] in `ws.logits`).
//! - [`State::truncate`]: back to an earlier position after rejected drafts (at most [`RING_MARGIN`] + 16
//!   positions behind the furthest position the rings were written to).
//! - [`State::snapshot`] at a prompt's end and [`State::rewind`] (prefix reuse): the global caches keep every
//!   position; the rings only the last ones, so going back further than the margin restores a snapshot of the
//!   rings taken at or after the position wanted (the server takes one before a prompt's last chunk and one
//!   at its end; the latest four are kept).
//! - Images: token ids < 0 leave their embedding rows to `State::images` ([`ImageRows`]), which fills them after
//!   the embedding of each [`Model::forward`] step; [`Model::step`] refuses them.
//! - Drafter taps: [`Workspace::enable_taps`] keeps the residual after the blocks of [`TAP_LAYERS`] for every row
//!   of each step.
//! - Overlay ([`super::overlay`], an abliteration edit loaded as `Model::overlay`): each sequence runs at its own
//!   scale ([`State::set_overlay_scale`]; 0, the default, is the base model and its rows keep their bits).

use anyhow::{Result, bail, ensure};
use quench6k_cuda::kernels as k;
use quench6k_cuda::muse as mk;
use quench6k_cuda::{DeviceBuffer, Graph, Stream, VmBuffer};

use super::{D, FF, MlpAct, Model, QKVG};

/// Ranked logits kept per scored position.
pub const TOP_K: usize = 32;

/// The drafter's context taps: the residual after these blocks (DFlash2 `target_layer_ids`).
pub const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];

/// Most rows of one sequence in a [`Model::step`] (the pending token and up to 15 drafts).
pub const MAX_STEP: usize = 16;

/// Positions the rings keep beyond a window and a step, so that a step's rejected rows can be taken back.
pub const RING_MARGIN: usize = 64;

/// Steps of one sequence of more rows than this keep their own keys in a step buffer and write the rings after
/// the attention (a step of r rows written straight into a ring of `ring_slots` would overwrite keys of its
/// first rows' windows once r > ring_slots - window).
const DIRECT_ROWS: usize = 64;

/// Snapshots of the rings a state keeps ([`State::snapshot`]), the latest taken: the server takes two per
/// prompt (before its last chunk and at its end), so the last two prompts'.
const SNAPS: usize = 4;

/// Positions a growable state maps ahead of what a step needs ([`State::reserve`]).
const RESERVE_STEP: usize = 4096;

const KV_BYTES: usize = mk::KV_ROW * 2;

/// Ring slots of the sliding layers' caches: the window, a step and the rewind margin.
pub fn ring_slots(model: &Model) -> usize {
    model.cfg.window + MAX_STEP + RING_MARGIN
}

/// Rows for the image placeholders of a step (token ids < 0; [`vision::ImageRows`](super::vision::ImageRows)
/// takes id -1 - k as its row k).
pub trait ImageRows {
    /// Writes the FP32 rows [D] of the step's tokens with negative ids into `h` (FP32 [tokens.len(), D]; row i
    /// is position pos0 + i), after the embedding has written the others. `ids` holds the step's tokens on the
    /// device (i32 [tokens.len()]).
    fn fill(&self, s: &Stream, pos0: usize, tokens: &[i32], ids: u64, h: u64) -> Result<()>;
}

/// What [`State::export`] wrote besides the bytes and the sequence's tokens: its positions, snapshots, drafter
/// positions and image keys, and the layout the bytes follow (checked on import).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Exported {
    pub pos: usize,
    pub ring_hi: usize,
    /// Snapshots (position, ring_hi), oldest first.
    pub snaps: Vec<(usize, usize)>,
    /// The drafter's rings' held positions (lo, hi).
    pub draft: Option<(usize, usize)>,
    pub image_keys: Vec<(usize, u64)>,
    pub layout: Vec<usize>,
}

/// A snapshot of the rings ([`State::snapshot`]).
struct Snap {
    /// The sequence's position when taken.
    at: usize,
    /// The rings held positions < ring_hi (the last `ring` of them).
    ring_hi: usize,
    buf: DeviceBuffer,
}

/// A sequence's state: its position, tokens and KV caches (BF16 slot rows [K h0, K h1, V h0, V h1]).
pub struct State {
    pub pos: usize,
    /// Positions the global layers' caches can hold.
    pub cap: usize,
    /// The tokens at positions < pos.
    pub history: Vec<i32>,
    /// Tokens of the last step.
    pub last_t: usize,
    /// Rows for the image placeholders (token ids < 0) of the steps to come.
    pub images: Option<std::sync::Arc<dyn ImageRows>>,
    /// What the images at the sequence's image runs are: (first position, content key), ascending
    /// ([`State::rewind`] keeps no positions past the first image that changed).
    pub image_keys: Vec<(usize, u64)>,
    /// Ring slots of the sliding layers.
    ring: usize,
    /// The rings hold the keys of positions < ring_hi (the last `ring` of them; positions >= pos are dropped
    /// rows).
    ring_hi: usize,
    window: usize,
    /// Every sliding layer's ring, one after another.
    rings: DeviceBuffer,
    ring_bytes: usize,
    /// The global layers' linear caches.
    globals: Vec<VmBuffer>,
    /// Per layer: its cache's address.
    addr: Vec<u64>,
    eager: bool,
    snaps: Vec<Snap>,
    /// The DFlash2 drafter's state of the sequence when it drafts ([`super::dflash::DState`]: positions follow
    /// the sequence's).
    pub draft: Option<super::dflash::DState>,
    /// The scale of the model's overlay for this sequence ([`State::set_overlay_scale`]).
    overlay_scale: f32,
}

impl State {
    /// A sequence of up to `cap` positions with every cache mapped (and zeroed) now.
    pub fn new(model: &Model, cap: usize, s: &Stream) -> Result<Self> {
        Self::build(model, cap, true, s)
    }

    /// A sequence of up to `cap` positions whose global caches are mapped as it grows ([`State::reserve`]).
    pub fn growable(model: &Model, cap: usize, s: &Stream) -> Result<Self> {
        Self::build(model, cap, false, s)
    }

    fn build(model: &Model, cap: usize, eager: bool, s: &Stream) -> Result<Self> {
        ensure!(cap > 0, "a state of no positions");
        let ring = ring_slots(model);
        let ring_bytes = Self::ring_bytes(model);
        let rings = DeviceBuffer::new(ring_bytes.max(256))?;
        s.memset(rings.addr(), 0, ring_bytes)?;
        let mut globals = Vec::new();
        let mut addr = Vec::with_capacity(model.layers.len());
        let mut r = 0;
        for l in &model.layers {
            if l.sliding {
                addr.push(rings.addr() + (r * ring * KV_BYTES) as u64);
                r += 1;
            } else {
                let mut b = VmBuffer::reserve(cap * KV_BYTES)?;
                if eager {
                    b.map_to(cap * KV_BYTES)?;
                    s.memset(b.addr(), 0, cap * KV_BYTES)?;
                }
                addr.push(b.addr());
                globals.push(b);
            }
        }
        s.synchronize()?;
        Ok(Self {
            pos: 0,
            cap,
            history: Vec::new(),
            last_t: 0,
            images: None,
            image_keys: Vec::new(),
            ring,
            ring_hi: 0,
            window: model.cfg.window,
            rings,
            ring_bytes,
            globals,
            addr,
            eager,
            snaps: Vec::new(),
            draft: None,
            overlay_scale: 0.0,
        })
    }

    /// Cache bytes per position (the global layers').
    pub fn position_bytes(model: &Model) -> usize {
        model.layers.iter().filter(|l| !l.sliding).count() * KV_BYTES
    }

    /// Bytes of the sliding layers' rings: fixed whatever the length; each snapshot holds as many.
    pub fn ring_bytes(model: &Model) -> usize {
        model.layers.iter().filter(|l| l.sliding).count() * ring_slots(model) * KV_BYTES
    }

    /// Device bytes a growable sequence of `positions` positions needs: rings, snapshots and global caches (whole
    /// mapping pieces).
    pub fn plan_bytes(model: &Model, positions: usize) -> usize {
        let piece = quench6k_cuda::vm_granularity().unwrap_or(2 << 20);
        let globals = model.layers.iter().filter(|l| !l.sliding).count();
        Self::ring_bytes(model) * (1 + SNAPS)
            + positions * Self::position_bytes(model)
            + globals * piece
    }

    /// Device memory the sequence holds now.
    pub fn device_bytes(&self) -> usize {
        self.ring_bytes * (1 + self.snaps.len())
            + self.globals.iter().map(|b| b.mapped()).sum::<usize>()
    }

    /// Positions every global cache has memory for.
    pub fn mapped_positions(&self) -> usize {
        self.globals
            .iter()
            .map(|b| b.mapped() / KV_BYTES)
            .min()
            .unwrap_or(self.cap)
            .min(self.cap)
    }

    /// Maps cache memory for positions < `positions` (at most the capacity; RESERVE_STEP positions ahead when
    /// that fits). Out of device memory: an error whose message contains "out of memory".
    pub fn reserve(&mut self, positions: usize) -> Result<()> {
        let want = positions.min(self.cap);
        if want <= self.mapped_positions() {
            return Ok(());
        }
        let ahead = want
            .max(self.mapped_positions() + RESERVE_STEP)
            .min(self.cap);
        for b in self.globals.iter_mut() {
            match b.map_to(ahead * KV_BYTES) {
                Err(_) if ahead > want => b.map_to(want * KV_BYTES),
                r => r,
            }
            .map_err(|e| e.context(format!("caches for {want} positions")))?;
        }
        Ok(())
    }

    /// Unmaps cache memory beyond `positions` (waits for the device when it releases memory) and forgets the
    /// positions there.
    pub fn trim(&mut self, positions: usize, s: &Stream) -> Result<()> {
        let positions = positions.min(self.cap);
        if positions < self.pos {
            if self.ring_ok(positions, self.ring_hi) {
                self.truncate(positions)?;
            } else {
                self.reset(s)?;
            }
        }
        self.snaps.retain(|sn| sn.at <= positions);
        if self.eager {
            return Ok(());
        }
        let mut sync = false;
        for b in self.globals.iter_mut() {
            if b.mapped() > positions * KV_BYTES {
                if !sync {
                    quench6k_cuda::synchronize()?;
                    sync = true;
                }
                b.unmap_to(positions * KV_BYTES)?;
            }
        }
        Ok(())
    }

    /// Whether rings holding positions < `hi` still hold the window before position `b`.
    fn ring_ok(&self, b: usize, hi: usize) -> bool {
        b <= hi && (hi <= self.ring || b + self.ring >= hi + self.window - 1)
    }

    /// Back to position `pos` (<= the current one), e.g. after a step's rejected drafts. Fails when the rings
    /// no longer hold the window before it (more than about [`RING_MARGIN`] positions behind the furthest step).
    pub fn truncate(&mut self, pos: usize) -> Result<()> {
        ensure!(
            pos <= self.pos,
            "truncate to {pos} past the position {}",
            self.pos
        );
        ensure!(
            self.ring_ok(pos, self.ring_hi),
            "truncate to {pos}: the rings hold positions from {}",
            self.ring_hi.saturating_sub(self.ring)
        );
        self.pos = pos;
        self.history.truncate(pos);
        self.snaps.retain(|sn| sn.at <= pos);
        if let Some(d) = &mut self.draft {
            d.truncate(pos);
        }
        Ok(())
    }

    /// Remembers the rings at the current position (a prompt's end), so that [`State::rewind`] can come back to
    /// it (or up to [`RING_MARGIN`] positions before it) after the rings have moved on. Keeps the latest [`SNAPS`].
    pub fn snapshot(&mut self, s: &Stream) -> Result<()> {
        let pos = self.pos;
        if pos == 0 || self.snaps.last().is_some_and(|sn| sn.at == pos) {
            return Ok(());
        }
        let buf = match self.snaps.iter().position(|sn| sn.at == pos) {
            Some(i) => self.snaps.remove(i).buf,
            None if self.snaps.len() >= SNAPS => self.snaps.remove(0).buf,
            None => DeviceBuffer::new(self.ring_bytes.max(256))?,
        };
        s.copy_d2d(buf.addr(), self.rings.addr(), self.ring_bytes)?;
        self.snaps.push(Snap {
            at: pos,
            ring_hi: self.ring_hi,
            buf,
        });
        Ok(())
    }

    /// Positions of the snapshots kept.
    pub fn snapshots(&self) -> Vec<usize> {
        self.snaps.iter().map(|sn| sn.at).collect()
    }

    /// Keeps the longest cached prefix of `prompt` the caches can continue from and returns its length B (0:
    /// start over): at most the common prefix of the history and the prompt, below the prompt's length (its last
    /// token runs again for its logits), before the first image whose content differs from the one the sequence
    /// held (`keys`: the prompt's images, which the sequence holds afterwards), and where the live rings or a
    /// snapshot's still hold the window before it.
    pub fn rewind(&mut self, prompt: &[i32], keys: &[(usize, u64)], s: &Stream) -> Result<usize> {
        let common = self
            .history
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let same = self
            .image_keys
            .iter()
            .zip(keys)
            .take_while(|(a, b)| a == b)
            .count();
        let image_limit = match (self.image_keys.get(same), keys.get(same)) {
            (Some(a), Some(b)) => a.0.min(b.0),
            (Some(a), None) => a.0,
            (None, Some(b)) => b.0,
            (None, None) => usize::MAX,
        };
        let limit = common
            .min(prompt.len().saturating_sub(1))
            .min(image_limit)
            .min(self.pos);
        self.image_keys = keys.to_vec();
        // The live rings, else the snapshot that keeps the most.
        let mut b = 0;
        let mut from = None;
        if limit > 0 && self.ring_ok(limit, self.ring_hi) {
            b = limit;
        } else {
            for (i, sn) in self.snaps.iter().enumerate() {
                let c = sn.at.min(limit);
                if c > b && self.ring_ok(c, sn.ring_hi) {
                    b = c;
                    from = Some(i);
                }
            }
        }
        if b == 0 {
            let keys = std::mem::take(&mut self.image_keys);
            self.reset(s)?;
            self.image_keys = keys;
            return Ok(0);
        }
        if let Some(i) = from {
            let sn = &self.snaps[i];
            s.copy_d2d(self.rings.addr(), sn.buf.addr(), self.ring_bytes)?;
            self.ring_hi = sn.ring_hi;
        }
        self.pos = b;
        self.history.truncate(b);
        self.last_t = 0;
        self.snaps.retain(|sn| sn.at <= b);
        if let Some(d) = &mut self.draft {
            d.truncate(b);
        }
        Ok(b)
    }

    /// Device ranges of everything a stored sequence of `pos` positions holds, in order: the rings, each
    /// snapshot's, the drafter's rings, each global cache's rows below `pos`.
    fn export_pieces(&self, pos: usize, snaps: &[u64]) -> Vec<(u64, usize)> {
        let mut v = vec![(self.rings.addr(), self.ring_bytes)];
        v.extend(snaps.iter().map(|&a| (a, self.ring_bytes)));
        if let Some(d) = &self.draft {
            v.push((d.rings_addr(), super::dflash::DState::bytes()));
        }
        v.extend(self.globals.iter().map(|b| (b.addr(), pos * KV_BYTES)));
        v
    }

    fn export_layout(&self) -> Vec<usize> {
        vec![self.ring_bytes, self.ring, self.window, self.globals.len(), self.draft.as_ref().map_or(0, |_| super::dflash::DState::bytes())]
    }

    /// The sequence as host bytes for a context store: everything [`State::rewind`] and the steps after it read
    /// (rings, snapshots, the drafter's rings, global cache rows below the position).
    pub fn export(&self, s: &Stream) -> Result<(Exported, Vec<u8>)> {
        let (e, pieces) = self.export_ranges()?;
        let data = crate::context_store::download(s, &pieces)?;
        Ok((e, data))
    }

    /// [`State::export`] without the copy: what it writes besides the bytes, and the device ranges whose bytes
    /// in order are its data (valid while the sequence is not changed, e.g. for a
    /// [`crate::context_store::Background`]).
    pub fn export_ranges(&self) -> Result<(Exported, Vec<(u64, usize)>)> {
        ensure!(self.mapped_positions() >= self.pos, "export of {} positions with {} mapped", self.pos, self.mapped_positions());
        let snaps: Vec<u64> = self.snaps.iter().map(|sn| sn.buf.addr()).collect();
        let pieces = self.export_pieces(self.pos, &snaps);
        let e = Exported {
            pos: self.pos,
            ring_hi: self.ring_hi,
            snaps: self.snaps.iter().map(|sn| (sn.at, sn.ring_hi)).collect(),
            draft: self.draft.as_ref().map(|d| (d.lo, d.hi)),
            image_keys: self.image_keys.clone(),
            layout: self.export_layout(),
        };
        Ok((e, pieces))
    }

    /// Back to an [`State::export`]ed sequence (`history`: its tokens): this one's contents are replaced. Out of
    /// device memory (caches, snapshots): an error whose message contains "out of memory", the sequence empty.
    pub fn import(&mut self, e: &Exported, history: &[i32], data: &[u8], s: &Stream) -> Result<()> {
        let pieces = self.import_ranges(e, history, s)?;
        if let Err(err) = crate::context_store::upload(s, data, &pieces) {
            let _ = self.reset(s);
            return Err(err);
        }
        Ok(())
    }

    /// [`State::import`] without the copy: the sequence is set up as the stored one (memory mapped, snapshots
    /// allocated) and the device ranges its data goes to are returned, in the data's order. Its contents are
    /// those of the stored sequence once the data is there (the work queued on `s` after it must not run
    /// before); a copy that fails leaves a sequence to [`State::reset`].
    pub fn import_ranges(&mut self, e: &Exported, history: &[i32], s: &Stream) -> Result<Vec<(u64, usize)>> {
        ensure!(e.layout == self.export_layout(), "a stored context of another layout");
        ensure!(history.len() == e.pos && e.pos <= self.cap && e.pos > 0, "a stored context of {} positions ({} tokens)", e.pos, history.len());
        ensure!(e.snaps.iter().all(|&(a, _)| a > 0 && a <= e.pos), "a stored context's positions");
        self.reset(s)?;
        self.reserve(e.pos)?;
        let mut snaps = Vec::with_capacity(e.snaps.len());
        for &(at, ring_hi) in &e.snaps {
            snaps.push(Snap { at, ring_hi, buf: DeviceBuffer::new(self.ring_bytes.max(256))? });
        }
        let addrs: Vec<u64> = snaps.iter().map(|sn| sn.buf.addr()).collect();
        let pieces = self.export_pieces(e.pos, &addrs);
        self.snaps = snaps;
        self.pos = e.pos;
        self.ring_hi = e.ring_hi;
        self.history = history.to_vec();
        self.image_keys = e.image_keys.clone();
        self.last_t = 0;
        if let (Some(d), Some((lo, hi))) = (&mut self.draft, e.draft) {
            d.lo = lo;
            d.hi = hi;
        }
        Ok(pieces)
    }

    /// A copy of the sequence's position and rings (for checks and benches that decode several times from one
    /// prefill: [`State::restore`]; the global caches below the position are not copied, decoding does not
    /// rewrite them).
    pub fn save(&self, s: &Stream) -> Result<Saved> {
        let buf = DeviceBuffer::new(self.ring_bytes.max(256))?;
        s.copy_d2d(buf.addr(), self.rings.addr(), self.ring_bytes)?;
        Ok(Saved {
            pos: self.pos,
            ring_hi: self.ring_hi,
            history: self.history.clone(),
            buf,
        })
    }

    /// Back to a [`State::save`] of this sequence.
    pub fn restore(&mut self, v: &Saved, s: &Stream) -> Result<()> {
        s.copy_d2d(self.rings.addr(), v.buf.addr(), self.ring_bytes)?;
        self.pos = v.pos;
        self.ring_hi = v.ring_hi;
        self.history.clone_from(&v.history);
        self.snaps.retain(|sn| sn.at <= v.pos);
        if let Some(d) = &mut self.draft {
            d.truncate(v.pos);
        }
        Ok(())
    }

    /// The scale of the model's overlay ([`super::overlay`]) for this sequence: 0 (the default) the base model,
    /// 1 the edited one. A change empties the sequence (its caches hold the other model's states).
    pub fn set_overlay_scale(&mut self, scale: f32, s: &Stream) -> Result<()> {
        ensure!(scale.is_finite(), "overlay scale {scale}");
        if scale.to_bits() != self.overlay_scale.to_bits() {
            self.overlay_scale = scale;
            self.reset(s)?;
        }
        Ok(())
    }

    pub fn overlay_scale(&self) -> f32 {
        self.overlay_scale
    }

    /// Back to an empty sequence (snapshots and image keys forgotten).
    pub fn reset(&mut self, _s: &Stream) -> Result<()> {
        self.pos = 0;
        self.ring_hi = 0;
        self.history.clear();
        self.last_t = 0;
        self.snaps.clear();
        self.image_keys.clear();
        if let Some(d) = &mut self.draft {
            d.reset();
        }
        Ok(())
    }

    /// Checksums ([`quench6k_cuda::device_checksum`]) of the global caches' rows below the position and of the
    /// rings' slots of the last positions (up to a window): for bitwise comparisons of sequences.
    pub fn checksums(&self, s: &Stream) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        for b in &self.globals {
            let n = self.pos * KV_BYTES;
            out.push(if n == 0 {
                0
            } else {
                quench6k_cuda::device_checksum(b.addr(), n, s)?
            });
        }
        // Ring slots of positions max(0, pos - window) .. pos, in position order.
        let lo = self.pos.saturating_sub(self.window);
        if self.pos == lo {
            return Ok(out);
        }
        let tmp = DeviceBuffer::new((self.pos - lo) * KV_BYTES)?;
        let sliding = self
            .addr
            .iter()
            .filter(|a| !self.globals.iter().any(|b| b.addr() == **a));
        for &a in sliding {
            // At most two runs of slots (the ring wraps once within a window).
            let mut p = lo;
            while p < self.pos {
                let run = (self.pos - p).min(self.ring - p % self.ring);
                s.copy_d2d(
                    tmp.addr() + ((p - lo) * KV_BYTES) as u64,
                    a + ((p % self.ring) * KV_BYTES) as u64,
                    run * KV_BYTES,
                )?;
                p += run;
            }
            out.push(quench6k_cuda::device_checksum(
                tmp.addr(),
                (self.pos - lo) * KV_BYTES,
                s,
            )?);
        }
        Ok(out)
    }
}

/// See [`State::save`].
pub struct Saved {
    pos: usize,
    ring_hi: usize,
    history: Vec<i32>,
    buf: DeviceBuffer,
}

/// Step buffers for steps of up to `chunk` rows (`seqs` sequences at most) and logits of up to `head_rows` rows.
pub struct Workspace {
    pub chunk: usize,
    pub head_rows: usize,
    /// Sequences a batched step takes ([`Model::step`]).
    pub seqs: usize,
    /// FP32 residual [chunk, D].
    pub h: u64,
    /// BF16 projection input [chunk, max(D, FF)].
    pub a16: u64,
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
    /// The gate/up input's NVFP4 activations when the down input is written by the fused epilogue: codes
    /// [chunk, D / 2], scales [chunk, D / 16], alpha [chunk].
    codes_in: u64,
    scales_in: u64,
    alpha_in: u64,
    /// BF16 weights of one projection for big steps (0: none), and its size.
    wbf: u64,
    wbf_bytes: usize,
    pub rope: u64,
    /// I32 [3 chunk]: a step's tokens, then its rows' positions, then their sequences.
    rows: u64,
    /// U64 [layers, seqs]: each sequence's cache per layer.
    tables: u64,
    /// F32 [seqs]: each sequence's overlay scale (uploaded for steps with an adapted sequence).
    seq_scales: u64,
    /// BF16 [chunk, KV_ROW]: a big step's own keys and values of a sliding layer (0 when chunk <= DIRECT_ROWS).
    kv_step: u64,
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
    layers: usize,
    /// The decode attention's partials (grown on demand).
    part: std::cell::RefCell<Option<DeviceBuffer>>,
    /// Captured small steps by (rows, global key groups, partials buffer, overlay launched); steps seen once (run
    /// eagerly first).
    graphs: std::cell::RefCell<std::collections::HashMap<GraphKey, Graph>>,
    seen: std::cell::RefCell<std::collections::HashSet<GraphKey>>,
    _bufs: Vec<DeviceBuffer>,
}

impl Workspace {
    /// A workspace for one sequence at a time.
    pub fn new(model: &Model, chunk: usize, head_rows: usize) -> Result<Self> {
        Self::with_seqs(model, chunk, head_rows, 1)
    }

    /// A workspace for steps of up to `chunk` rows, batched steps of up to `seqs` sequences ([`Model::step`]) and
    /// logits of up to `head_rows` rows.
    pub fn with_seqs(model: &Model, chunk: usize, head_rows: usize, seqs: usize) -> Result<Self> {
        ensure!(
            chunk > 0 && head_rows > 0 && seqs > 0,
            "workspace of {chunk} rows, {head_rows} logit rows, {seqs} sequences"
        );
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
        // The biggest W4A16 matrix of a block (the MLP's in BF16 mode).
        let wbf_bytes = 2 * if model.mlp == MlpAct::Bf16 {
            2 * FF * D
        } else {
            QKVG * D
        };
        let layers = model.layers.len();
        Ok(Self {
            chunk,
            head_rows,
            seqs,
            h: alloc(c * D * 4)?,
            a16: alloc(c * FF * 2)?,
            qkvg: alloc(c * QKVG * 4)?,
            q16: alloc(c * mk::QW * 2)?,
            att16: alloc(c * mk::QW * 2)?,
            y: alloc(c * D * 4)?,
            gu: alloc(c * 2 * FF * 4)?,
            act: alloc(c * FF * 4)?,
            codes: alloc(c * FF / 2)?,
            scales: alloc(c * FF / 16)?,
            alpha: alloc(c * 4)?,
            codes_in: alloc(c * D / 2)?,
            scales_in: alloc(c * D / 16)?,
            alpha_in: alloc(c * 4)?,
            wbf: if c >= DEQUANT_ROWS {
                alloc(wbf_bytes)?
            } else {
                0
            },
            wbf_bytes,
            rope: alloc(c * mk::ROPE_HALF * 8)?,
            rows: alloc(3 * c * 4)?,
            tables: alloc(layers * seqs * 8)?,
            seq_scales: alloc(seqs * 4)?,
            kv_step: if c > DIRECT_ROWS {
                alloc(c * KV_BYTES)?
            } else {
                0
            },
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
            layers,
            part: Default::default(),
            graphs: Default::default(),
            seen: Default::default(),
            _bufs: bufs,
        })
    }

    /// Keeps the residual after each of [`TAP_LAYERS`] for the step's rows (the drafter's context features).
    pub fn enable_taps(&mut self) -> Result<()> {
        if self.taps.is_some() {
            return Ok(());
        }
        let b = DeviceBuffer::zeroed(TAP_LAYERS.len() * self.chunk * D * 4)?;
        self.taps = Some(b.addr());
        self._bufs.push(b);
        // Steps captured before do not copy the taps.
        self.graphs.borrow_mut().clear();
        self.seen.borrow_mut().clear();
        Ok(())
    }

    pub fn device_bytes(&self) -> usize {
        self._bufs.iter().map(|b| b.bytes()).sum::<usize>()
            + self.part.borrow().as_ref().map_or(0, |b| b.bytes())
    }

    /// The decode attention's partials buffer, at least `bytes` (allocated or grown when smaller).
    fn part(&self, bytes: usize) -> Result<u64> {
        let mut p = self.part.borrow_mut();
        if p.as_ref().is_none_or(|b| b.bytes() < bytes) {
            self.graphs.borrow_mut().clear();
            *p = None;
            *p = Some(DeviceBuffer::new(bytes.next_power_of_two().max(1 << 20))?);
        }
        Ok(p.as_ref().unwrap().addr())
    }
}

/// Steps of one sequence of up to this many rows take the split decode attention (more rows: the kernel that
/// shares key tiles between consecutive rows); batched steps always do.
const DECODE_ATTN_ROWS: usize = MAX_STEP;

/// QUENCH6K_MUSE_DECODE_ATTN=0: every step on the key-tile-sharing attention kernel (the same bits).
fn decode_attn_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_MUSE_DECODE_ATTN").map_or(true, |v| v != "0"))
}

/// Rows of a sequence sharing key tiles in the split attention of the global layers, by the step's bucket of key
/// groups (`gmax`, multiples of [`GROUP_BUCKET`]): once a layer's keys outgrow the L2 cache, rows reading them
/// each on their own go to DRAM for every row. Sliding layers (2K keys) keep a row per CTA. QUENCH6K_MUSE_VERIFY_RPC
/// = 1, 2 or 4 sets it for every context (the same bits).
fn verify_rpc(gmax: usize) -> usize {
    static R: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let forced = *R.get_or_init(|| {
        std::env::var("QUENCH6K_MUSE_VERIFY_RPC")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|r| [1, 2, 4].contains(r))
    });
    // Measured (16 rows, 450 W): no gain below 48K positions, 1.04x verify at 64K, 1.6x at 256K.
    forced.unwrap_or(if gmax >= 4 * GROUP_BUCKET { 4 } else { 1 })
}

/// Steps of up to 64 rows run as CUDA graphs (QUENCH6K_MUSE_GRAPHS=0: eagerly), one per row count and bucket of
/// GROUP_BUCKET key groups of the global layers (16K positions).
const GROUP_BUCKET: usize = 16;
const MAX_GRAPHS: usize = 64;

fn graphs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_MUSE_GRAPHS").map_or(true, |v| v != "0"))
}

/// How a step runs.
#[derive(Clone, Copy)]
struct Plan {
    big: bool,
    split: bool,
    gmax_s: usize,
    gmax_g: usize,
    /// The overlay runs (a sequence of the step is adapted).
    overlay: bool,
}

/// A captured step's shape: (rows, global key groups, partials buffer, overlay launched).
type GraphKey = (usize, usize, u64, bool);

/// Per-op GPU times of eager steps (QUENCH6K_MUSE_PROF=1; steps then run without graphs): an event after each op,
/// the time between consecutive events charged to the op.
pub mod prof {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    use anyhow::Result;
    use quench6k_cuda::{Event, Stream};

    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("QUENCH6K_MUSE_PROF").is_ok_and(|v| v == "1"))
    }

    thread_local! {
        static MARKS: RefCell<(Vec<Event>, Vec<&'static str>)> = const { RefCell::new((Vec::new(), Vec::new())) };
        static TOTAL: RefCell<BTreeMap<&'static str, (f64, usize)>> = const { RefCell::new(BTreeMap::new()) };
    }

    /// Marks the end of op `label` (the first mark of a step: `start`).
    pub fn mark(s: &Stream, label: &'static str) -> Result<()> {
        if !on() {
            return Ok(());
        }
        MARKS.with(|m| -> Result<()> {
            let mut m = m.borrow_mut();
            let n = m.1.len();
            if m.0.len() <= n {
                m.0.push(Event::timing()?);
            }
            m.0[n].record(s)?;
            m.1.push(label);
            Ok(())
        })
    }

    /// Adds the step's marks to the totals.
    pub fn flush() -> Result<()> {
        if !on() {
            return Ok(());
        }
        MARKS.with(|m| -> Result<()> {
            let mut m = m.borrow_mut();
            let n = m.1.len();
            if n > 1 {
                m.0[n - 1].synchronize()?;
            }
            for i in 1..n {
                let ms = Event::elapsed_ms(&m.0[i - 1], &m.0[i])? as f64;
                TOTAL.with(|t| {
                    let mut t = t.borrow_mut();
                    let e = t.entry(m.1[i]).or_insert((0.0, 0));
                    e.0 += ms;
                    e.1 += 1;
                });
            }
            m.1.clear();
            Ok(())
        })
    }

    /// The totals (ms, count per op) since the last reset, largest first.
    pub fn report() -> String {
        TOTAL.with(|t| {
            let t = t.borrow();
            let all: f64 = t.values().map(|v| v.0).sum();
            let mut v: Vec<_> = t.iter().collect();
            v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
            let mut out = format!("total {all:.2} ms\n");
            for (k, (ms, n)) in v {
                out += &format!(
                    "  {k:16} {ms:9.3} ms {:5.1}% {n:6} calls {:8.1} us/call\n",
                    100.0 * ms / all,
                    1e3 * ms / *n as f64
                );
            }
            out
        })
    }

    pub fn reset() {
        TOTAL.with(|t| t.borrow_mut().clear());
    }
}

/// Steps of at least this many rows run the W4A16 projections as BF16 GEMMs on decoded weights
/// (QUENCH6K_MUSE_DEQUANT=0: the W4A16 kernel, the same bits).
const DEQUANT_ROWS: usize = 1024;

fn dequant_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_MUSE_DEQUANT").map_or(true, |v| v != "0"))
}

/// Static-MLP steps take the gate/up GEMM with the fused SwiGLU + quantizer epilogue (QUENCH6K_MUSE_GLU=0: the
/// separate kernels, the same bits).
fn glu_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_MUSE_GLU").map_or(true, |v| v != "0"))
}

/// A sequence's rows in a step.
struct Seg {
    row0: usize,
    t: usize,
    pos0: usize,
}

impl Model {
    /// One step of one sequence: `tokens` (1 ..= `ws.chunk`; ids < 0 are image rows, see [`ImageRows`]) at the
    /// sequence's next positions through every block. The residual after the last block stays in `ws.h` for
    /// [`Model::logits`].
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
            tokens
                .iter()
                .all(|&x| x < 0 || (x as usize) < self.cfg.vocab),
            "token id outside the vocabulary"
        );
        ensure!(
            st.images.is_some() || tokens.iter().all(|&x| x >= 0),
            "image placeholders without image rows"
        );
        self.prepare(st, t)?;
        let segs = [Seg {
            row0: 0,
            t,
            pos0: st.pos,
        }];
        self.upload_rows(ws, s, &[&*st], &segs, &[tokens])?;
        let images = st
            .images
            .as_deref()
            .filter(|_| tokens.iter().any(|&x| x < 0));
        self.run(
            &[&*st],
            &segs,
            ws,
            s,
            t,
            images.map(|img| (img, st.pos, tokens)),
        )?;
        Self::advance(st, tokens);
        Ok(())
    }

    /// One step of several sequences (at most `ws.seqs`, each with 1 ..= [`MAX_STEP`] tokens, no image rows): rows
    /// in `ws.h` sequence by sequence. Each sequence's rows, caches and logits get the bits of its step alone
    /// ([`Model::forward`]).
    pub fn step(
        &self,
        states: &mut [&mut State],
        ws: &Workspace,
        s: &Stream,
        tokens: &[&[i32]],
    ) -> Result<()> {
        let n = states.len();
        ensure!(
            n == tokens.len() && (1..=ws.seqs).contains(&n),
            "{n} sequences, {} token lists (1 to {})",
            tokens.len(),
            ws.seqs
        );
        let t: usize = tokens.iter().map(|x| x.len()).sum();
        ensure!(
            t <= ws.chunk,
            "batched step of {t} rows (workspace {})",
            ws.chunk
        );
        let mut segs = Vec::with_capacity(n);
        let mut row0 = 0;
        for (st, toks) in states.iter_mut().zip(tokens) {
            ensure!(
                (1..=MAX_STEP).contains(&toks.len()),
                "{} tokens of a sequence in a batched step (1 to {MAX_STEP})",
                toks.len()
            );
            ensure!(
                toks.iter()
                    .all(|&x| x >= 0 && (x as usize) < self.cfg.vocab),
                "token id outside the vocabulary"
            );
            self.prepare(st, toks.len())?;
            segs.push(Seg {
                row0,
                t: toks.len(),
                pos0: st.pos,
            });
            row0 += toks.len();
        }
        let refs: Vec<&State> = states.iter().map(|st| &**st).collect();
        self.upload_rows(ws, s, &refs, &segs, tokens)?;
        self.run(&refs, &segs, ws, s, t, None)?;
        for (st, toks) in states.iter_mut().zip(tokens) {
            Self::advance(st, toks);
        }
        Ok(())
    }

    fn prepare(&self, st: &mut State, t: usize) -> Result<()> {
        ensure!(
            st.pos + t <= st.cap,
            "position {} past the state's capacity {}",
            st.pos + t,
            st.cap
        );
        ensure!(
            st.addr.len() == self.layers.len(),
            "a state of another model"
        );
        st.reserve(st.pos + t)
    }

    fn advance(st: &mut State, tokens: &[i32]) {
        st.pos += tokens.len();
        st.ring_hi = st.ring_hi.max(st.pos);
        st.history.extend_from_slice(tokens);
        st.last_t = tokens.len();
    }

    /// Tokens, row positions and sequences, and the per-layer cache tables of a step.
    fn upload_rows(
        &self,
        ws: &Workspace,
        s: &Stream,
        states: &[&State],
        segs: &[Seg],
        tokens: &[&[i32]],
    ) -> Result<()> {
        let t: usize = segs.iter().map(|g| g.t).sum();
        let mut v = Vec::with_capacity(3 * ws.chunk);
        for toks in tokens {
            v.extend_from_slice(toks);
        }
        v.resize(ws.chunk, 0);
        for g in segs {
            v.extend((0..g.t).map(|r| (g.pos0 + r) as i32));
        }
        v.resize(2 * ws.chunk, 0);
        for (j, g) in segs.iter().enumerate() {
            v.extend(std::iter::repeat_n(j as i32, g.t));
        }
        v.resize(2 * ws.chunk + t, 0);
        s.upload_to(ws.rows, &v)?;
        let mut tab = vec![0u64; ws.layers * ws.seqs];
        for (j, st) in states.iter().enumerate() {
            for (i, &a) in st.addr.iter().enumerate() {
                tab[i * ws.seqs + j] = a;
            }
        }
        s.upload_to(ws.tables, &tab)?;
        self.upload_overlay_scales(ws, s, states)
    }

    /// Whether the overlay runs in a step of `states`: the model has one and a sequence is adapted.
    fn overlay_on(&self, states: &[&State]) -> bool {
        self.overlay.is_some() && states.iter().any(|st| st.overlay_scale != 0.0)
    }

    /// The sequences' overlay scales for a step that runs the overlay (row j of `ws.seq_scales`: sequence j).
    fn upload_overlay_scales(&self, ws: &Workspace, s: &Stream, states: &[&State]) -> Result<()> {
        if !self.overlay_on(states) {
            return Ok(());
        }
        let v: Vec<f32> = states.iter().map(|st| st.overlay_scale).collect();
        s.upload_to(ws.seq_scales, &v)
    }

    /// The overlay ([`super::overlay`]) on layer `i`'s attention (`mlp` false) or MLP output in `ws.y` (FP32
    /// [t, D]), before its post-norm: each row at its sequence's scale. Nothing when no sequence of the step is
    /// adapted or the writer is not edited. `x`: the writer's BF16 input (address, width, row stride), for
    /// [`super::overlay::dump`] only.
    #[allow(clippy::too_many_arguments)]
    fn overlay_writer(&self, ws: &Workspace, s: &Stream, i: usize, mlp: bool, t: usize, plan: &Plan, one_seq: bool, x: Option<(u64, usize, usize)>) -> Result<()> {
        if !plan.overlay {
            return Ok(());
        }
        let Some((u, v, r)) = self.overlay.as_ref().and_then(|o| o.writer(i, mlp)) else {
            return Ok(());
        };
        let rseq = ws.rows + (2 * ws.chunk * 4) as u64;
        let dump = super::overlay::dump_dir().filter(|_| one_seq);
        let tag = || format!("l{i:02}-{}", if mlp { "mlp" } else { "attn" });
        if let Some(dir) = dump {
            let tag = tag();
            if let Some((xa, w, ld)) = x {
                super::overlay::dump(dir, s, &tag, "x", xa, t, w, ld, true)?;
            }
            super::overlay::dump(dir, s, &tag, "y", ws.y, t, D, D, false)?;
        }
        k::project_rows_seq(s, ws.y, 0, D, D, t, u, v, r, rseq, ws.seq_scales)?;
        prof::mark(s, "overlay")?;
        if let Some(dir) = dump {
            super::overlay::dump(dir, s, &tag(), "yp", ws.y, t, D, D, false)?;
        }
        Ok(())
    }

    /// The embedding (and image rows) and the blocks over a step's rows; small steps as CUDA graphs.
    fn run(
        &self,
        states: &[&State],
        segs: &[Seg],
        ws: &Workspace,
        s: &Stream,
        t: usize,
        images: Option<(&dyn ImageRows, usize, &[i32])>,
    ) -> Result<()> {
        prof::mark(s, "start")?;
        let plan = self.plan(states, segs, t);
        if plan.split {
            // The partials buffer before any capture (it may grow).
            ws.part(mk::attn_part_bytes(t, plan.gmax_s.max(plan.gmax_g)))?;
        }
        let graph = plan.split
            && images.is_none()
            && ws.dump.is_none()
            && !(plan.overlay && super::overlay::dump_dir().is_some())
            && graphs_on()
            && !prof::on();
        if graph {
            let key = (t, plan.gmax_g, ws.part(0)?, plan.overlay);
            if let Some(g) = ws.graphs.borrow().get(&key) {
                return g.launch(s);
            }
            // The first time eagerly (kernels load and set their attributes), then captured.
            if ws.seen.borrow_mut().insert(key) {
                mk::embed(s, ws.rows, t, &self.embed, self.cfg.eps, ws.h)?;
                return self.body(states, segs, ws, s, t, &plan);
            }
            let g = Graph::capture(s, |s| {
                mk::embed(s, ws.rows, t, &self.embed, self.cfg.eps, ws.h)?;
                self.body(states, segs, ws, s, t, &plan)
            })?;
            g.launch(s)?;
            let mut graphs = ws.graphs.borrow_mut();
            if graphs.len() >= MAX_GRAPHS {
                graphs.clear();
            }
            graphs.insert(key, g);
            return Ok(());
        }
        mk::embed(s, ws.rows, t, &self.embed, self.cfg.eps, ws.h)?;
        prof::mark(s, "embed")?;
        if let Some((img, pos0, tokens)) = images {
            img.fill(s, pos0, tokens, ws.rows, ws.h)?;
        }
        self.body(states, segs, ws, s, t, &plan)
    }

    /// A W4A16 projection of a step's rows: big steps decode the weights to BF16 first, then the BF16 GEMM (the
    /// same bits).
    #[allow(clippy::too_many_arguments)]
    fn lin16(
        ws: &Workspace,
        s: &Stream,
        a: u64,
        lda: usize,
        w: &mk::Nvfp4,
        y: u64,
        ldy: usize,
        t: usize,
    ) -> Result<()> {
        if t >= DEQUANT_ROWS && ws.wbf != 0 && w.n * w.k * 2 <= ws.wbf_bytes && dequant_on() {
            mk::nvfp4_to_bf16(s, w, false, ws.wbf)?;
            mk::bf16_gemm(s, a, lda, w, ws.wbf, y, ldy, t, mk::CFG_AUTO)
        } else {
            mk::w4a16(s, a, lda, w, y, ldy, t, mk::CFG_AUTO)
        }
    }

    fn plan(&self, states: &[&State], segs: &[Seg], t: usize) -> Plan {
        let n = states.len();
        // One sequence's big step: the sliding layers' keys go through the step buffer.
        let big = n == 1 && t > DIRECT_ROWS;
        // Few rows: the attention split over key groups (the same bits).
        let split = !big && (n > 1 || t <= DECODE_ATTN_ROWS) && decode_attn_on();
        let max_pos = segs.iter().map(|g| g.pos0 + g.t - 1).max().unwrap_or(0);
        // Global layers: groups in buckets (one graph per bucket).
        let gmax_g = mk::attn_groups(0, max_pos).next_multiple_of(GROUP_BUCKET);
        Plan {
            big,
            split,
            gmax_s: mk::attn_groups(self.cfg.window, 0),
            gmax_g,
            overlay: Self::overlay_on(self, states),
        }
    }

    /// The blocks over a step's rows (embedded in `ws.h`).
    fn body(
        &self,
        states: &[&State],
        segs: &[Seg],
        ws: &Workspace,
        s: &Stream,
        t: usize,
        plan: &Plan,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let rpos = ws.rows + (ws.chunk * 4) as u64;
        let rseq = ws.rows + (2 * ws.chunk * 4) as u64;
        let Plan {
            big,
            split,
            gmax_s,
            gmax_g,
            ..
        } = *plan;
        mk::rope_table_at(s, 0, rpos, t, cfg.theta, ws.rope)?;
        prof::mark(s, "rope")?;
        self.dump(ws, s, "emb", t)?;
        let cfg_auto = mk::CFG_AUTO;
        let ring = states[0].ring;
        let a16 = mk::NormOut::Bf16 { out: ws.a16, ld: D };
        // Each norm after the first is fused with the residual add before it (the same bits).
        if let Some(l) = self.layers.first() {
            mk::norm_fused(s, ws.h, None, l.norms[0], cfg.eps, t, D, a16)?;
            prof::mark(s, "norm")?;
        }
        for (i, l) in self.layers.iter().enumerate() {
            let ring_l = if l.sliding { ring } else { 0 };
            let kv_step = if big && l.sliding { ws.kv_step } else { 0 };
            // Attention (a16: norm_pre_attn(h)).
            Self::lin16(ws, s, ws.a16, D, &l.qkvg, ws.qkvg, QKVG, t)?;
            prof::mark(s, "qkvg")?;
            let map = mk::RowMap {
                pos0: 0,
                rpos,
                rseq,
                caches: ws.tables + (i * ws.seqs * 8) as u64,
                cache: 0,
                ring: ring_l,
                kv_step,
            };
            mk::attn_prep_map(
                s,
                ws.qkvg,
                QKVG,
                t,
                &map,
                if l.sliding { ws.rope } else { 0 },
                cfg.eps,
                cfg.q_scale,
                ws.q16,
            )?;
            prof::mark(s, "attn_prep")?;
            let window = if l.sliding { cfg.window } else { 0 };
            if split {
                let gmax = if l.sliding { gmax_s } else { gmax_g };
                let part = ws.part(mk::attn_part_bytes(t, gmax))?;
                let rpc = if l.sliding { 1 } else { verify_rpc(gmax) };
                if t > states.len() && rpc > 1 {
                    // A sequence with several rows: their key tiles shared (the same bits).
                    mk::attn_verify(
                        s,
                        ws.q16,
                        ws.qkvg + (mk::GCOL * 4) as u64,
                        QKVG,
                        t,
                        &map,
                        window,
                        gmax,
                        rpc,
                        part,
                        ws.att16,
                    )?;
                } else {
                    mk::attn_decode(
                        s,
                        ws.q16,
                        ws.qkvg + (mk::GCOL * 4) as u64,
                        QKVG,
                        t,
                        &map,
                        window,
                        gmax,
                        part,
                        ws.att16,
                    )?;
                }
                prof::mark(s, "attn_split")?;
            } else {
                for (j, g) in segs.iter().enumerate() {
                    let q = ws.q16 + (g.row0 * mk::QW * 2) as u64;
                    mk::attention(
                        s,
                        q,
                        ws.qkvg + ((g.row0 * QKVG + mk::GCOL) * 4) as u64,
                        QKVG,
                        g.t,
                        g.pos0,
                        states[j].addr[i],
                        ring_l,
                        window,
                        kv_step,
                        ws.att16 + (g.row0 * mk::QW * 2) as u64,
                    )?;
                }
                prof::mark(s, "attn_tiles")?;
            }
            if kv_step != 0 {
                mk::ring_store(s, kv_step, t, segs[0].pos0, ring, states[0].addr[i])?;
                prof::mark(s, "ring_store")?;
            }
            Self::lin16(ws, s, ws.att16, mk::QW, &l.o, ws.y, D, t)?;
            prof::mark(s, "o")?;
            self.overlay_writer(ws, s, i, false, t, plan, segs.len() == 1, Some((ws.att16, mk::QW, mk::QW)))?;
            // h += norm_post_attn(o); the MLP's input norm_pre_ff(h) per mode.
            let st_in = |x: f32| if self.mlp == MlpAct::Static { x } else { 0.0 };
            let glu = self.mlp == MlpAct::Static && glu_on();
            let mlp_in = match self.mlp {
                MlpAct::Bf16 => a16,
                _ if glu => mk::NormOut::Codes {
                    codes: ws.codes_in,
                    scales: ws.scales_in,
                    alpha: ws.alpha_in,
                    s_in: l.gu_in,
                },
                _ => mk::NormOut::Codes {
                    codes: ws.codes,
                    scales: ws.scales,
                    alpha: ws.alpha,
                    s_in: st_in(l.gu_in),
                },
            };
            mk::norm_fused(
                s,
                ws.h,
                Some((ws.y, D, l.norms[1], cfg.post_eps)),
                l.norms[2],
                cfg.eps,
                t,
                D,
                mlp_in,
            )?;
            prof::mark(s, "norm_add_norm")?;
            // MLP.
            match self.mlp {
                MlpAct::Bf16 if t >= DEQUANT_ROWS && ws.wbf != 0 && dequant_on() => {
                    // Decoded weights in the GLU order, SwiGLU in the GEMM's epilogue (the same bits).
                    mk::nvfp4_to_bf16(s, &l.gu, true, ws.wbf)?;
                    // BF16 act in the (FP32-sized) act buffer: a16 is the GEMM's input.
                    mk::bf16_glu(s, ws.a16, D, &l.gu, ws.wbf, ws.act, FF, t)?;
                    prof::mark(s, "gate_up_glu")?;
                    Self::lin16(ws, s, ws.act, FF, &l.down, ws.y, D, t)?;
                    prof::mark(s, "down")?;
                }
                MlpAct::Bf16 => {
                    Self::lin16(ws, s, ws.a16, D, &l.gu, ws.gu, 2 * FF, t)?;
                    prof::mark(s, "gate_up")?;
                    mk::swiglu(s, ws.gu, t, FF, 0, ws.a16)?;
                    prof::mark(s, "swiglu")?;
                    Self::lin16(ws, s, ws.a16, FF, &l.down, ws.y, D, t)?;
                    prof::mark(s, "down")?;
                }
                _ if glu => {
                    // SwiGLU and the down input's quantizer in the gate/up GEMM's epilogue (the same bits).
                    mk::w4a4_glu(
                        s,
                        ws.codes_in,
                        ws.scales_in,
                        ws.alpha_in,
                        &l.gu,
                        t,
                        l.down_in,
                        ws.codes,
                        ws.scales,
                        ws.alpha,
                        cfg_auto,
                    )?;
                    prof::mark(s, "gate_up_glu")?;
                    mk::w4a4(
                        s, ws.codes, ws.scales, ws.alpha, &l.down, ws.y, D, t, cfg_auto,
                    )?;
                    prof::mark(s, "down")?;
                }
                MlpAct::Static | MlpAct::Dynamic => {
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
                    prof::mark(s, "gate_up")?;
                    mk::swiglu(s, ws.gu, t, FF, ws.act, 0)?;
                    prof::mark(s, "swiglu")?;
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
                    prof::mark(s, "quantize")?;
                    mk::w4a4(
                        s, ws.codes, ws.scales, ws.alpha, &l.down, ws.y, D, t, cfg_auto,
                    )?;
                    prof::mark(s, "down")?;
                }
            }
            // The MLP's BF16 input (dumps only): in `a16`, or in `act` when the GLU ran in the GEMM's epilogue.
            let mlp_x = (self.mlp == MlpAct::Bf16).then(|| {
                let fused = t >= DEQUANT_ROWS && ws.wbf != 0 && dequant_on();
                (if fused { ws.act } else { ws.a16 }, FF, FF)
            });
            self.overlay_writer(ws, s, i, true, t, plan, segs.len() == 1, mlp_x)?;
            // h += norm_post_ff(mlp); the next layer's norm_pre_attn(h).
            match self.layers.get(i + 1) {
                Some(next) => mk::norm_fused(
                    s,
                    ws.h,
                    Some((ws.y, D, l.norms[3], cfg.post_eps)),
                    next.norms[0],
                    cfg.eps,
                    t,
                    D,
                    a16,
                )?,
                None => mk::norm_add(s, ws.h, ws.y, D, t, D, l.norms[3], cfg.post_eps)?,
            }
            prof::mark(s, "norm_add_norm")?;
            if let Some(taps) = ws.taps
                && let Some(j) = TAP_LAYERS.iter().position(|&x| x == i)
            {
                s.copy_d2d(taps + (j * ws.chunk * D * 4) as u64, ws.h, t * D * 4)?;
            }
            self.dump(ws, s, &format!("{i:02}"), t)?;
        }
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
        if rows == 0 {
            bail!("no logit rows");
        }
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
        prof::mark(s, "final_norm")?;
        mk::w4a16(s, ws.a16, D, &self.head, ws.logits, v, rows, mk::CFG_AUTO)?;
        prof::mark(s, "head")?;
        mk::softcap(
            s,
            ws.logits,
            rows,
            v,
            v,
            self.cfg.output_multiplier,
            self.cfg.softcap,
        )?;
        prof::mark(s, "softcap")?;
        prof::flush()
    }

    /// Argmax of the first `rows` logit rows.
    pub fn argmax(&self, ws: &Workspace, s: &Stream, rows: usize) -> Result<Vec<i32>> {
        let v = self.cfg.vocab;
        k::argmax(s, ws.logits, rows, v, v, ws.argmax_scratch, ws.argmax)?;
        s.download::<i32>(ws.argmax, rows)
    }
}
