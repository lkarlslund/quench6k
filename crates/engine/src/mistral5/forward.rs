//! The Mistral 5 Nano forward pass. Decode and verification use the same arithmetic for each row.
//! Prefill steps above GEMV_TOKENS use different projection and attention kernels and can round differently.
//!
//! Precision: FP32 residual streams, FP32 projection outputs (BF16 inputs into the GEMMs), the exact FP32 GDP
//! recurrence, an FP8 KV cache and an FP8 indexer (as trained: E4M3 with a power-of-two scale per 128 values),
//! the FP32 sigmoid router, W4A8 routed experts (MXFP8 activations with the scale rounded up, fc1 rounded to
//! BF16 before the clamp) and an FP32 head with a split (hi + lo BF16) final hidden state.

#![allow(clippy::too_many_arguments)]

use anyhow::{Result, ensure};
use quench6k_cuda::kernels::{self as k, WeightFormat};
use quench6k_cuda::mistral5 as m5;
use quench6k_cuda::{DeviceBuffer, Event, Graph, Stream, VmBuffer};

use super::{DraftHead, F8Map, Ffn, Mixer, MixerKind, Model, draft};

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
    /// The main model's final hidden state at position pos - 1 (FP32 [D]) (see [`State::mtp_pos`]).
    h_last: u64,
}

/// Positions a growable state maps ahead of what a step needs ([`State::reserve`]).
const RESERVE_STEP: usize = 4096;
/// Snapshots a state keeps ([`State::snapshot`]), the latest taken: the server takes two per prompt (before
/// its last chunk and at its end), so the last two prompts' (a retry of either, or a branch after the
/// earlier one's end, reuses all but at most a chunk).
const SNAPS: usize = 4;

/// A fresh [`State`] graph identity.
fn next_graph_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Per-sequence state: the GDP recurrent and conv states, the FP8 KV cache and the indexer keys; with the MTP
/// layer ([`State::enable_mtp`]) its caches too. The per-position caches are address ranges for `cap` positions,
/// mapped all at once ([`State::new`]) or as the sequence grows ([`State::growable`], [`State::reserve`]).
pub struct State {
    /// Graphs capture several independent allocations. Reusing the address of one after slot eviction
    /// does not imply the other allocations are at their old addresses.
    graph_id: u64,
    pub pos: usize,
    pub cap: usize,
    /// The tokens at positions < pos.
    pub history: Vec<i32>,
    /// Tokens of the last step.
    pub last_t: usize,
    /// Per block: (state FP32 [GH, GV, GK], conv FP32 [3, GCONV]) for GDP blocks, inside `gdp_base`.
    gdp: Vec<Option<(u64, u64)>>,
    /// Per block: (KV codes [cap, KV_ROW], KV scales [cap, 4], indexer key codes [cap, ID], indexer key scales [cap]).
    kv: Vec<Option<(u64, u64, u64, u64)>>,
    /// Every GDP block's state then conv state, block after block (GDP_STATE + GDP_CONV bytes each).
    gdp_base: u64,
    gdp_bytes: usize,
    /// Image embeddings for the sequence's `[IMG]` tokens (spliced in after the token embedding).
    pub images: Option<super::vision::ImageRows>,
    /// What the images at the sequence's `[IMG]` runs are: (first position, content key), ascending.
    pub image_keys: Vec<(usize, u64)>,
    mtp: Option<MtpCache>,
    mtp_paused: Option<MtpCache>,
    /// The MTP layer has processed positions < mtp_pos (its row at position q reads the token at q + 1 and the
    /// main model's hidden state at q): pos - 1 (h_last holds the hidden state at pos - 1) or pos.
    pub mtp_pos: usize,
    /// A verification step not committed yet: its first position and tokens.
    uncommitted: Option<(usize, Vec<i32>)>,
    /// GDP block and h_last at positions where a prompt ended ([`State::snapshot`]), oldest first.
    snaps: Vec<(usize, DeviceBuffer)>,
    /// The per-position caches, their bytes per position, and whether they are the MTP layer's.
    vm: Vec<(VmBuffer, usize, bool)>,
    /// Map every position at once (zeroed) instead of as the sequence grows.
    eager: bool,
    /// The scale of the model's overlay for this sequence ([`State::set_overlay_scale`]), and on the device.
    overlay_scale: f32,
    overlay_dev: DeviceBuffer,
    _buffers: Vec<DeviceBuffer>,
}

impl State {
    /// A sequence of up to `cap` positions with its caches mapped (and zeroed) now.
    pub fn new(model: &Model, cap: usize, s: &Stream) -> Result<Self> {
        Self::build(model, cap, true, false, s)
    }

    /// A sequence of up to `cap` positions whose caches are mapped as it grows ([`State::reserve`]); `mtp`:
    /// with the MTP layer's caches ([`State::enable_mtp`]).
    pub fn growable(model: &Model, cap: usize, mtp: bool, s: &Stream) -> Result<Self> {
        Self::build(model, cap, false, mtp && model.mtp.is_some(), s)
    }

    fn build(model: &Model, cap: usize, eager: bool, mtp: bool, s: &Stream) -> Result<Self> {
        let n_gdp = model.blocks.iter().filter(|b| b.spec.mixer == MixerKind::Gdp).count();
        let gdp_bytes = n_gdp * (GDP_STATE + GDP_CONV);
        let gdp_buf = DeviceBuffer::new(gdp_bytes.max(16))?;
        s.memset(gdp_buf.addr(), 0, gdp_bytes)?;
        let gdp_base = gdp_buf.addr();
        let overlay_dev = DeviceBuffer::new(16)?;
        s.memset(overlay_dev.addr(), 0, 16)?;
        let mut st = Self {
            graph_id: next_graph_id(),
            pos: 0,
            cap,
            history: Vec::new(),
            last_t: 0,
            gdp: Vec::new(),
            kv: Vec::new(),
            gdp_base,
            gdp_bytes,
            images: None,
            image_keys: Vec::new(),
            mtp: None,
            mtp_paused: None,
            mtp_pos: 0,
            uncommitted: None,
            snaps: Vec::new(),
            vm: Vec::new(),
            eager,
            overlay_scale: 0.0,
            overlay_dev,
            _buffers: vec![gdp_buf],
        };
        let mut at = gdp_base;
        for b in &model.blocks {
            match b.spec.mixer {
                MixerKind::Gdp => {
                    st.gdp.push(Some((at, at + GDP_STATE as u64)));
                    at += (GDP_STATE + GDP_CONV) as u64;
                    st.kv.push(None);
                }
                MixerKind::Dsa => {
                    st.gdp.push(None);
                    let c = (st.cache(m5::KV_ROW, false, s)?, st.cache(m5::KV_SCALES * F32, false, s)?, st.cache(m5::ID, false, s)?, st.cache(F32, false, s)?);
                    st.kv.push(Some(c));
                }
            }
        }
        if mtp {
            st.enable_mtp(model)?;
        }
        s.synchronize()?;
        Ok(st)
    }

    /// A per-position cache of `row` bytes per position (mapped and zeroed for every position when eager).
    fn cache(&mut self, row: usize, mtp: bool, s: &Stream) -> Result<u64> {
        let mut b = VmBuffer::reserve(self.cap.max(1) * row)?;
        if self.eager {
            b.map_to(self.cap.max(1) * row)?;
            s.memset(b.addr(), 0, self.cap.max(1) * row)?;
        }
        let a = b.addr();
        self.vm.push((b, row, mtp));
        Ok(a)
    }

    /// Allocates the MTP layer's caches (the model must have the layer): [`Model::forward`] then keeps them up
    /// to date and [`Model::commit`] drafts. Call before the first token.
    pub fn enable_mtp(&mut self, model: &Model) -> Result<()> {
        ensure!(model.mtp.is_some(), "the model has no MTP layer");
        ensure!(self.pos == 0, "MTP enabled on a sequence that has started");
        self.pause_mtp(false);
        if self.mtp.is_some() {
            return Ok(());
        }
        // Not on a stream: the default stream's zero fill completes before any later work.
        let h = DeviceBuffer::zeroed(m5::D * F32)?;
        let h_last = h.addr();
        self._buffers.push(h);
        let s = Stream::new()?;
        let m = MtpCache { kv: self.cache(m5::KV16_ROW, true, &s)?, ikc: self.cache(m5::ID, true, &s)?, iks: self.cache(F32, true, &s)?, h_last };
        s.synchronize()?;
        self.mtp = Some(m);
        self.mtp_pos = 0;
        Ok(())
    }

    pub fn mtp_on(&self) -> bool {
        self.mtp.is_some()
    }

    /// Cache bytes per position of a sequence of `model` (with the MTP layer's when `mtp`).
    pub fn position_bytes(model: &Model, mtp: bool) -> usize {
        let dsa = model.blocks.iter().filter(|b| b.spec.mixer == MixerKind::Dsa).count();
        let mtp = if mtp && model.mtp.is_some() { m5::KV16_ROW + m5::ID + F32 } else { 0 };
        dsa * (m5::KV_ROW + m5::KV_SCALES * F32 + m5::ID + F32) + mtp
    }

    /// Bytes of the recurrent states (and h_last): fixed whatever the length; each snapshot holds as many.
    pub fn state_bytes(model: &Model) -> usize {
        let n_gdp = model.blocks.iter().filter(|b| b.spec.mixer == MixerKind::Gdp).count();
        n_gdp * (GDP_STATE + GDP_CONV) + m5::D * F32
    }

    /// Device bytes a growable sequence of `positions` positions needs: its states, its snapshots and caches
    /// (whole mapping pieces).
    pub fn plan_bytes(model: &Model, mtp: bool, positions: usize) -> usize {
        let piece = quench6k_cuda::vm_granularity().unwrap_or(2 << 20);
        let caches = 4 * model.blocks.iter().filter(|b| b.spec.mixer == MixerKind::Dsa).count() + if mtp { 3 } else { 0 };
        Self::state_bytes(model) * (1 + SNAPS) + positions * Self::position_bytes(model, mtp) + caches * piece
    }

    /// Device memory the sequence holds now.
    pub fn device_bytes(&self) -> usize {
        let snap = self.gdp_bytes + m5::D * F32;
        self.gdp_bytes + if self.mtp.is_some() { m5::D * F32 } else { 0 } + self.snaps.len() * snap + self.vm.iter().map(|(b, _, _)| b.mapped()).sum::<usize>()
    }

    /// Positions every cache has memory for.
    pub fn mapped_positions(&self) -> usize {
        self.vm.iter().map(|(b, row, _)| b.mapped() / row).min().unwrap_or(self.cap).min(self.cap)
    }

    /// Maps cache memory for positions < `positions` (at most the capacity; RESERVE_STEP positions ahead when
    /// that fits). Out of device memory: an error whose message contains "out of memory".
    pub fn reserve(&mut self, positions: usize) -> Result<()> {
        let want = positions.min(self.cap);
        if want <= self.mapped_positions() {
            return Ok(());
        }
        let ahead = want.max(self.mapped_positions() + RESERVE_STEP).min(self.cap);
        for (b, row, _) in self.vm.iter_mut() {
            match b.map_to(ahead * *row) {
                Err(_) if ahead > want => b.map_to(want * *row),
                r => r,
            }
            .map_err(|e| e.context(format!("caches for {want} positions")))?;
        }
        Ok(())
    }

    /// Unmaps cache memory beyond `positions` (waits for the device when it releases memory) and drops the
    /// snapshots past it. A sequence longer than that is forgotten: its recurrent states cannot be rewound.
    pub fn trim(&mut self, positions: usize, s: &Stream) -> Result<()> {
        let positions = positions.min(self.cap);
        if positions < self.pos {
            self.reset(s)?;
        }
        self.snaps.retain(|(at, _)| *at <= positions);
        if self.eager {
            return Ok(());
        }
        let mut sync = false;
        for (b, row, _) in self.vm.iter_mut() {
            if b.mapped() > positions * *row {
                if !sync {
                    quench6k_cuda::synchronize()?;
                    sync = true;
                }
                b.unmap_to(positions * *row)?;
            }
        }
        Ok(())
    }

    /// Remembers the GDP states and h_last at the current position (after a prefill step, or at a prompt's
    /// end before its first draft: the MTP layer one position behind), so that [`State::rewind`] can come
    /// back to it. Keeps the latest [`SNAPS`].
    pub fn snapshot(&mut self, s: &Stream) -> Result<()> {
        ensure!(self.uncommitted.is_none(), "snapshot with a verification step pending");
        let pos = self.pos;
        if pos == 0 || self.snaps.last().is_some_and(|(at, _)| *at == pos) {
            return Ok(());
        }
        if self.mtp.is_some() {
            ensure!(self.mtp_pos + 1 == pos, "snapshot with the MTP layer at {}, the sequence at {pos}", self.mtp_pos);
        }
        let i = self.snaps.iter().position(|(at, _)| *at == pos);
        let buf = match i {
            Some(i) => self.snaps.remove(i).1,
            None if self.snaps.len() >= SNAPS => self.snaps.remove(0).1,
            None => DeviceBuffer::new(self.gdp_bytes + m5::D * F32)?,
        };
        s.copy_d2d(buf.addr(), self.gdp_base, self.gdp_bytes)?;
        if let Some(m) = &self.mtp {
            s.copy_d2d(buf.addr() + self.gdp_bytes as u64, m.h_last, m5::D * F32)?;
        }
        self.snaps.push((pos, buf));
        Ok(())
    }

    /// Positions of the snapshots kept.
    pub fn snapshots(&self) -> Vec<usize> {
        self.snaps.iter().map(|(at, _)| *at).collect()
    }

    /// Keeps the longest cached prefix of `prompt` whose recurrent states are known (the live sequence's
    /// position, or a snapshot's) and returns its length B (0: start over): at most the common prefix of the
    /// history and the prompt, below the prompt's length (its last token runs again for its logits), and before
    /// the first image whose content differs from the one the sequence held (`keys`: the prompt's images, which
    /// the sequence holds afterwards). A shorter final step can cross the prefill/decode rounding boundary.
    pub fn rewind(&mut self, prompt: &[i32], keys: &[(usize, u64)], s: &Stream) -> Result<usize> {
        ensure!(self.uncommitted.is_none(), "rewind with a verification step pending");
        let common = self.history.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let same = self.image_keys.iter().zip(keys).take_while(|(a, b)| a == b).count();
        let image_limit = match (self.image_keys.get(same), keys.get(same)) {
            (Some(a), Some(b)) => a.0.min(b.0),
            (Some(a), None) => a.0,
            (None, Some(b)) => b.0,
            (None, None) => usize::MAX,
        };
        let limit = common.min(prompt.len().saturating_sub(1)).min(image_limit);
        self.image_keys = keys.to_vec();
        let b = if self.pos <= limit {
            self.pos
        } else {
            match self.snaps.iter().filter(|(at, _)| *at <= limit).max_by_key(|(at, _)| *at) {
                Some((at, buf)) => {
                    s.copy_d2d(self.gdp_base, buf.addr(), self.gdp_bytes)?;
                    if let Some(m) = &self.mtp {
                        s.copy_d2d(m.h_last, buf.addr() + self.gdp_bytes as u64, m5::D * F32)?;
                    }
                    *at
                }
                None => 0,
            }
        };
        if b == 0 {
            self.reset(s)?;
            self.image_keys = keys.to_vec();
            return Ok(0);
        }
        self.pos = b;
        self.history.truncate(b);
        self.last_t = 0;
        // The MTP layer redoes its row at b - 1 (it read the token at b, which may change): h_last holds the
        // hidden state there (kept by every step and snapshot).
        self.mtp_pos = b - 1;
        self.snaps.retain(|(at, _)| *at <= b);
        Ok(b)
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
        Ok(Saved { pos: self.pos, mtp_pos: self.mtp_pos, history: self.history.clone(), buf })
    }

    /// Back to a [`State::save`] of this sequence.
    pub fn restore(&mut self, v: &Saved, s: &Stream) -> Result<()> {
        s.copy_d2d(self.gdp_base, v.buf.addr(), self.gdp_bytes)?;
        if let Some(m) = &self.mtp {
            s.copy_d2d(m.h_last, v.buf.addr() + self.gdp_bytes as u64, m5::D * F32)?;
        }
        self.pos = v.pos;
        self.mtp_pos = v.mtp_pos;
        self.history.clone_from(&v.history);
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

    /// The scale of the model's overlay ([`super::overlay`]) for this sequence: 0 (the default) the base model,
    /// 1 the edited one. A change empties the sequence (its caches hold the other model's states). Steps of
    /// sequences at scale 0 do not launch the overlay at all, so the sequence's graphs are captured anew.
    pub fn set_overlay_scale(&mut self, scale: f32, s: &Stream) -> Result<()> {
        if scale.to_bits() != self.overlay_scale.to_bits() {
            s.upload_to(self.overlay_dev.addr(), &[scale])?;
            self.overlay_scale = scale;
            self.graph_id = next_graph_id();
            self.reset(s)?;
        }
        Ok(())
    }

    pub fn overlay_scale(&self) -> f32 {
        self.overlay_scale
    }

    /// Back to an empty sequence (the snapshots and image keys forgotten).
    pub fn reset(&mut self, s: &Stream) -> Result<()> {
        s.memset(self.gdp_base, 0, self.gdp_bytes)?;
        self.pos = 0;
        self.mtp_pos = 0;
        self.history.clear();
        self.last_t = 0;
        self.snaps.clear();
        self.image_keys.clear();
        self.uncommitted = None;
        Ok(())
    }

    /// Checksums ([`quench6k_cuda::device_checksum`]) of the GDP states and of every cache's rows below the
    /// position (the MTP layer's below its position): for bitwise comparisons of sequences.
    pub fn checksums(&self, s: &Stream) -> Result<Vec<u64>> {
        let mut out = vec![quench6k_cuda::device_checksum(self.gdp_base, self.gdp_bytes, s)?];
        for (b, row, mtp) in &self.vm {
            let n = if *mtp { self.mtp_pos } else { self.pos } * row;
            out.push(if n == 0 { 0 } else { quench6k_cuda::device_checksum(b.addr(), n, s)? });
        }
        Ok(out)
    }
}

/// What [`State::export`] wrote besides the bytes and the sequence's tokens: its positions, snapshots and image
/// keys, and the layout the bytes follow (checked on import).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Exported {
    pub pos: usize,
    pub mtp_pos: usize,
    /// Snapshot positions, oldest first.
    pub snaps: Vec<usize>,
    pub image_keys: Vec<(usize, u64)>,
    /// Bytes of the recurrent states (with h_last when the MTP layer is on) and of a snapshot, then bytes per
    /// position of each cache.
    pub layout: Vec<usize>,
}

impl State {
    fn export_layout(&self) -> Vec<usize> {
        let h = if self.mtp.is_some() || self.mtp_paused.is_some() { m5::D * F32 } else { 0 };
        let mut v = vec![self.gdp_bytes + h, self.gdp_bytes + m5::D * F32];
        v.extend(self.vm.iter().map(|(_, row, _)| *row));
        v
    }

    /// Device ranges of everything a stored sequence of `pos` positions holds, in order: the GDP states (and
    /// h_last), each snapshot, each cache's rows below `pos`.
    fn export_pieces(&self, pos: usize, snaps: &[u64]) -> Vec<(u64, usize)> {
        let mut v = vec![(self.gdp_base, self.gdp_bytes)];
        if let Some(m) = self.mtp.as_ref().or(self.mtp_paused.as_ref()) {
            v.push((m.h_last, m5::D * F32));
        }
        v.extend(snaps.iter().map(|&a| (a, self.gdp_bytes + m5::D * F32)));
        v.extend(self.vm.iter().map(|(b, row, _)| (b.addr(), pos * row)));
        v
    }

    /// The sequence as host bytes for a context store: everything [`State::rewind`] and the steps after it read
    /// (recurrent states, snapshots, cache rows below the position). The sequence must be between requests.
    pub fn export(&self, s: &Stream) -> Result<(Exported, Vec<u8>)> {
        let (e, pieces) = self.export_ranges()?;
        let data = crate::context_store::download(s, &pieces)?;
        Ok((e, data))
    }

    /// [`State::export`] without the copy: what it writes besides the bytes, and the device ranges whose bytes
    /// in order are its data (valid while the sequence is not changed, e.g. for a
    /// [`crate::context_store::Background`]).
    pub fn export_ranges(&self) -> Result<(Exported, Vec<(u64, usize)>)> {
        ensure!(self.uncommitted.is_none(), "export with a verification step pending");
        ensure!(self.mapped_positions() >= self.pos, "export of {} positions with {} mapped", self.pos, self.mapped_positions());
        let snaps: Vec<u64> = self.snaps.iter().map(|(_, b)| b.addr()).collect();
        let pieces = self.export_pieces(self.pos, &snaps);
        let e = Exported {
            pos: self.pos,
            mtp_pos: self.mtp_pos,
            snaps: self.snaps.iter().map(|(at, _)| *at).collect(),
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
        ensure!(e.mtp_pos <= e.pos && e.snaps.iter().all(|&a| a > 0 && a <= e.pos), "a stored context's positions");
        self.reset(s)?;
        self.reserve(e.pos)?;
        let mut snaps = Vec::with_capacity(e.snaps.len());
        for &at in &e.snaps {
            snaps.push((at, DeviceBuffer::new(self.gdp_bytes + m5::D * F32)?));
        }
        let addrs: Vec<u64> = snaps.iter().map(|(_, b)| b.addr()).collect();
        let pieces = self.export_pieces(e.pos, &addrs);
        self.snaps = snaps;
        self.pos = e.pos;
        self.mtp_pos = e.mtp_pos;
        self.history = history.to_vec();
        self.image_keys = e.image_keys.clone();
        self.last_t = 0;
        Ok(pieces)
    }
}

/// See [`State::save`].
pub struct Saved {
    pos: usize,
    mtp_pos: usize,
    history: Vec<i32>,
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
    pub score_cap: usize,
    /// I32 [1 + chunk]: the first row's position, then the tokens (the position is read on the device).
    tok: u64,
    streams: u64,
    a_f: u64,
    u_f: u64,
    f_f: u64,
    /// BF16 hi / lo parts of a GEMM input [chunk, widest K].
    xhi: u64,
    xlo: u64,
    /// A B12 matrix decoded to BF16 for the GEMMs of more than 2 SKINNY_ROWS rows (B12_SCRATCH bytes; 0 when
    /// no step needs it).
    b12w: u64,
    /// Whether GEMM inputs are split into hi + lo BF16 (near-FP32 activations) or rounded to BF16.
    pub split: bool,
    proj: u64,
    conv: u64,
    o: u64,
    /// FP32 GEMM inputs [chunk, max(AH * AD, GZ, D)].
    x_f: u64,
    y: u64,
    y2: u64,
    /// The routed experts' output FP32 [min(chunk, GEMV_TOKENS), D] when they run beside the mixer
    /// ([`Model::routed_early`]).
    yr: u64,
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
    /// MXFP8 GEMM inputs for the tensor-core paths: E4M3 codes [chunk, widest K] and E8M0 exponents [chunk, widest K / 32].
    mxc: u64,
    mxe: u64,
    /// The tensor-core expert GEMMs' tile list ([`m5::em_tiles`]).
    tiles: u64,
    /// The fused GDP scan's per-token scalars ([`m5::gdp_scan_fused`]).
    gk: u64,
    /// The chunked GDP scan's workspace (long steps).
    gch: u64,
    /// fc1 output: FP32 [chunk * KE, EH], or as MXFP8 codes [pairs, EH] then exponents [pairs, EH / 32].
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
    /// I32 token IDs followed by two FP32 columns for draft confidence.
    pub argmax_out: u64,
    pub dump: Option<std::path::PathBuf>,
    /// Captured small steps by (rows, key-count bucket, state, GDP records).
    graphs: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64, bool), Graph>>,
    /// The shared expert runs on this side stream beside the routed experts (forked from and joined into
    /// the step's stream).
    side: Stream,
    fork: Event,
    join: Event,
    /// Read-only lookahead into the next GDP block's weights during single-row decode.
    prefetch: Stream,
    prefetch_start: Event,
    prefetch_done: Event,
    prefetch_sink: u64,
    /// The main path of a step while the routed experts run on `side` ([`on_main`]): a stream of the device's
    /// greatest priority.
    hp: Stream,
    hp_fork: Event,
    hp_join: Event,
    /// GDP records of a verification step: per row but the last, every GDP block's state and conv state in the
    /// state block's layout ([`State`]'s gdp_bytes each).
    rec: u64,
    rec_row: usize,
    /// Bytes of one sequence's records ((verify rows - 1) rows) and the most rows of a verification step.
    seq_rec: usize,
    pub verify_rows: usize,
    /// Sequences a batched step takes ([`Model::verify_batch`]).
    pub seqs: usize,
    /// I32 [seqs]: the positions of a batched step's sequences (trunk, then MTP pass).
    bpos: u64,
    mbpos: u64,
    /// FP32 [max(seqs, head_rows), D]: hidden rows gathered for the head.
    gath: u64,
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
    /// Captured MTP passes by (rows, key-count bucket, state, heads, draft head).
    mgraphs: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64, bool, usize), Graph>>,

    _buffers: Vec<DeviceBuffer>,
}

pub const TOP_K: usize = 32;

impl Workspace {
    /// `cap`: the longest sequence (sizes the indexer score rows).
    pub fn new(model: &Model, chunk: usize, head_rows: usize, cap: usize) -> Result<Self> {
        Self::with_seqs(model, chunk, head_rows, cap, 1, MAX_VERIFY)
    }

    /// A workspace for batched steps of up to `seqs` sequences of up to `verify_rows` rows each
    /// ([`Model::verify_batch`]); `head_rows` should hold them all.
    pub fn with_seqs(model: &Model, chunk: usize, head_rows: usize, cap: usize, seqs: usize, verify_rows: usize) -> Result<Self> {
        ensure!(chunk > 0, "a step must have room for at least one token");
        ensure!(seqs >= 1 && (1..=MAX_VERIFY).contains(&verify_rows), "{seqs} sequences of {verify_rows} rows");
        ensure!(seqs == 1 || chunk >= seqs * verify_rows, "workspace of {chunk} rows for {seqs} sequences of {verify_rows} rows");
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
            b12w: if !model.f8.b12.is_empty() && c.max(head_rows) > 2 * SKINNY_ROWS { alloc(B12_SCRATCH)? } else { 0 },
            split: std::env::var("QUENCH6K_M5_ACT").map(|v| v != "bf16").unwrap_or(true),
            proj: alloc(c * proj_w * F32)?,
            conv: alloc(c * m5::GCONV * F32)?,
            o: alloc(c * m5::GZ * F32)?,
            x_f: alloc(c * (m5::AH * m5::AD).max(m5::GZ).max(d) * F32)?,
            y: alloc(c * d * F32)?,
            y2: alloc(c * d * F32)?,
            yr: alloc(c.min(GEMV_TOKENS) * d * F32)?,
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
            mxc: alloc(c * hidden.max(m5::AH * m5::AD).max(2 * d))?,
            mxe: alloc(c * hidden.max(m5::AH * m5::AD).max(2 * d) / 32)?,
            tiles: alloc(m5::em_tiles_len(c * m5::KE) * 4)?,
            gk: alloc(c * m5::GH * m5::GK_ROW * F32)?,
            gch: alloc(if c > GEMV_TOKENS && gdp_chunked_on() { m5::gdp_chunk_bytes(c) } else { 0 })?,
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
            argmax_out: alloc(head_rows * 3 * 4)?,
            dump: None,
            graphs: Default::default(),
            side: Stream::new()?,
            fork: Event::new()?,
            join: Event::new()?,
            prefetch: Stream::new()?,
            prefetch_start: Event::new()?,
            prefetch_done: Event::new()?,
            prefetch_sink: alloc(m5::PREFETCH_SINK_WORDS * 4)?,
            hp: Stream::high_priority()?,
            hp_fork: Event::new()?,
            hp_join: Event::new()?,
            rec: alloc(if c >= verify_rows { seqs * (verify_rows - 1) * rec_row } else { 0 })?,
            rec_row,
            seq_rec: (verify_rows - 1) * rec_row,
            verify_rows,
            seqs,
            bpos: alloc(seqs * 4)?,
            mbpos: alloc(seqs * 4)?,
            gath: alloc(seqs.max(head_rows) * d * F32)?,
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
/// Bytes of the BF16 matrix a GEMM of many rows decodes a B12 matrix to: the GDP projections, and the head in
/// slices of HEAD_SLICE rows.
const B12_SCRATCH: usize = m5::G_PROJ * m5::D * BF;
const HEAD_SLICE: usize = 16384;
const _: () = assert!(HEAD_SLICE <= m5::G_PROJ && m5::D * m5::GZ <= m5::G_PROJ * m5::D);
/// Up to this many tokens the routed experts take the kernels over the active experts only (the same bits as the
/// tiled GEMM): decode steps, batched ones included.
const GEMV_TOKENS: usize = 64;

/// Steps of up to this many rows run as CUDA graphs (QUENCH6K_M5_GRAPHS=0: eager; never while profiling or
/// dumping), one per row count and bucket of GRAPH_KEYS keys (the indexer grid).
const GRAPH_ROWS: usize = 16;
const GRAPH_KEYS: usize = 4096;
const MAX_GRAPHS: usize = 64;

/// Keep all-keys graphs separate. Above topk the indexer must run even on the first replay.
fn graph_keys(keys: usize, topk: usize) -> usize {
    if keys <= topk { topk } else { keys.div_ceil(GRAPH_KEYS) * GRAPH_KEYS }
}

fn graphs_on(ws: &Workspace) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_GRAPHS").map_or(true, |v| v != "0")) && !prof::on() && ws.dump.is_none()
}

/// Few-row steps on two streams (never while profiling per op): by default the routed experts run on the side
/// stream from the block's start, beside the mixer, the residual write and the shared expert (they read only the
/// shortcut read made before the mixer), and the main path runs on a high-priority stream ([`on_main`]).
/// QUENCH6K_M5_OVERLAP=1: only the shared expert beside the routed experts; 0: everything in line.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Overlap {
    Off,
    Shared,
    Routed,
}

/// Runs `f` (enqueues only) on the high-priority stream when the routed experts run beside the main path
/// ([`Overlap::Routed`]): the block scheduler then starts the main path's blocks first and the routed experts take
/// what is left. Joined back into `s`.
fn on_main(ws: &Workspace, s: &Stream, f: impl FnOnce(&Stream) -> Result<()>) -> Result<()> {
    if overlap() != Overlap::Routed {
        return f(s);
    }
    ws.hp_fork.record(s)?;
    ws.hp.wait(&ws.hp_fork)?;
    f(&ws.hp)?;
    ws.hp_join.record(&ws.hp)?;
    s.wait(&ws.hp_join)
}

fn overlap() -> Overlap {
    static ON: std::sync::OnceLock<Overlap> = std::sync::OnceLock::new();
    let o = *ON.get_or_init(|| match std::env::var("QUENCH6K_M5_OVERLAP").as_deref() {
        Ok("0") => Overlap::Off,
        Ok("1") => Overlap::Shared,
        _ => Overlap::Routed,
    });
    if prof::on() { Overlap::Off } else { o }
}

/// Steps of more than GEMV_TOKENS rows (prefill): the routed experts on the block-scaled tensor cores (MXFP8
/// activations x MXFP4 weights as the recipe has them, FP32 sums), the router logits and the sparse attention on
/// the BF16 tensor cores (exact three-term splits, FP32 sums), BF16 activations into the linears
/// (QUENCH6K_M5_MMA=0: the FP32 expert, router and attention kernels and hi + lo activations, the numerics of decode).
fn mma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_MMA").map_or(true, |v| v != "0"))
}

/// QUENCH6K_M5_GDP_FUSED=1: long chunks (more than GEMV_TOKENS rows) run the GDP recurrence with the three
/// Householder updates fused (opt-in until its error over long sequences is measured against FP64).
fn gdp_fused_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_GDP_FUSED").is_ok_and(|v| v == "1"))
}

/// Long steps: the sparse attention on the tensor cores (QUENCH6K_M5_ATT_TC=0: the FP32 kernels).
fn att_tc_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_ATT_TC").map_or(true, |v| v != "0"))
}

/// QUENCH6K_M5_DUMP_ATT=PREFIX (tests of the attention kernels on real inputs): the inputs of the sparse attention
/// in the Nth (QUENCH6K_M5_DUMP_ATT_CALL, default 0) single-sequence FP8 DSA step to PREFIX.att: t, topk, nk
/// (u64 each; nk: 1 + the largest selected key), then q [t, AH AD] FP32, sel [t, topk] i32, count [t] i32, KV
/// rows [nk, KV_ROW] u8, scales [nk, KV_SCALES] FP32.
fn dump_att(s: &Stream, p: &Part, ws: &Workspace, ld: usize, topk: usize) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static CFG: std::sync::OnceLock<Option<(String, usize)>> = std::sync::OnceLock::new();
    let cfg = CFG.get_or_init(|| {
        let p = std::env::var("QUENCH6K_M5_DUMP_ATT").ok()?;
        Some((p, std::env::var("QUENCH6K_M5_DUMP_ATT_CALL").ok().and_then(|v| v.parse().ok()).unwrap_or(0)))
    });
    let Some((prefix, want)) = cfg else { return Ok(()) };
    if CALLS.fetch_add(1, Ordering::Relaxed) != *want {
        return Ok(());
    }
    s.synchronize()?;
    let (t, aw) = (p.t, m5::AH * m5::AD);
    let (kv, kvs, _, _) = p.cache;
    let proj: Vec<f32> = s.download(ws.proj + (p.row0 * ld * F32) as u64, t * ld)?;
    let sel: Vec<i32> = s.download(ws.sel + (p.row0 * topk * 4) as u64, t * topk)?;
    let cnt: Vec<i32> = s.download(ws.cnt + (p.row0 * 4) as u64, t)?;
    // Cache rows: up to the largest selected key.
    let nk = (0..t).flat_map(|r| sel[r * topk..r * topk + cnt[r] as usize].iter()).fold(0, |m, &i| m.max(i as usize + 1));
    let mut out: Vec<u8> = Vec::new();
    for v in [t, topk, nk] {
        out.extend((v as u64).to_le_bytes());
    }
    for r in 0..t {
        out.extend(proj[r * ld..r * ld + aw].iter().flat_map(|x| x.to_le_bytes()));
    }
    out.extend(sel.iter().flat_map(|x| x.to_le_bytes()));
    out.extend(cnt.iter().flat_map(|x| x.to_le_bytes()));
    out.extend(s.download::<u8>(kv, nk * m5::KV_ROW)?);
    out.extend(s.download::<f32>(kvs, nk * m5::KV_SCALES)?.iter().flat_map(|x| x.to_le_bytes()));
    std::fs::write(format!("{prefix}.att"), out)?;
    Ok(())
}

/// QUENCH6K_M5_DUMP_GDP=PREFIX (tests of the GDP recurrence on real inputs): appends each single-sequence step's
/// projection rows [t, G_PROJ] FP32 of GDP layer QUENCH6K_M5_DUMP_GDP_LAYER (default 0) to PREFIX.proj, and writes
/// the layer's conv weights [GCONV, 4], a_log [GH] and dt_bias [GH] (FP32) to PREFIX.params once.
fn dump_gdp(s: &Stream, gdp_i: usize, g: &super::Gdp, proj: u64, ld: usize, t: usize) -> Result<()> {
    use std::io::Write;
    static CFG: std::sync::OnceLock<Option<(String, usize)>> = std::sync::OnceLock::new();
    let cfg = CFG.get_or_init(|| {
        let p = std::env::var("QUENCH6K_M5_DUMP_GDP").ok()?;
        Some((p, std::env::var("QUENCH6K_M5_DUMP_GDP_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(0)))
    });
    let Some((prefix, layer)) = cfg else { return Ok(()) };
    if gdp_i != *layer {
        return Ok(());
    }
    s.synchronize()?;
    let rows: Vec<f32> = s.download(proj, t * ld)?;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{prefix}.proj"))?;
    f.write_all(&rows.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    let pp = format!("{prefix}.params");
    if !std::path::Path::new(&pp).exists() {
        let mut v: Vec<f32> = s.download(g.conv, m5::GCONV * 4)?;
        v.extend(s.download::<f32>(g.a_log, m5::GH)?);
        v.extend(s.download::<f32>(g.dt_bias, m5::GH)?);
        std::fs::write(&pp, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    Ok(())
}

/// Long steps' GDP recurrence by chunks (QUENCH6K_M5_GDP_CHUNKED=1; experimental: more precise over long ranges,
/// slower so far).
fn gdp_chunked_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_GDP_CHUNKED").is_ok_and(|v| v == "1"))
}

fn w8a8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_W8A8").is_ok_and(|v| v == "1"))
}

/// Fused small kernels (write + read, router + plan, combine + norm, activation and MXFP8 in the GEMM
/// epilogues): the same bits as the separate kernels. QUENCH6K_M5_FUSE=0 runs the separate ones (A/B).
fn fuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_FUSE").map_or(true, |v| v != "0"))
}

/// Steps of up to GEMV_TOKENS rows: projections whose shape suits it (few rows of W, or enough of K per warp) on the
/// narrow GEMV (FP32 FMAs, several matrices of one input per launch, `m5::nv`) instead of the skinny GEMM.
/// QUENCH6K_M5_NV=0: the skinny GEMM for all (A/B timing; other bits).
fn nv_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_M5_NV").map_or(true, |v| v != "0"))
}

/// Whether `m` rows of X (FP32 at `x`, row stride `ldx`) times W [n, kk] take the narrow GEMV: up to 1024 rows of W
/// (the skinny GEMM's 8 rows per warp leave most of the GPU idle there), or at least 3 chunks of 256 of K per warp
/// (fewer: the skinny GEMM is faster, e.g. the GDP output and the latent expansion).
fn nv_lin(m: usize, n: usize, kk: usize, x: u64, ldx: usize) -> bool {
    nv_on()
        && m <= GEMV_TOKENS
        && kk.is_multiple_of(256)
        && x.is_multiple_of(16)
        && ldx.is_multiple_of(4)
        && (n <= 1024 || kk / 256 >= 3 * m5::nv_ks(n, kk))
}

/// The narrow GEMV's format of `w` and its second pointer (MXFP8 exponents, B12 side area).
fn nv_fmt(f8: &F8Map, w: u64) -> (i32, u64) {
    if let Some(&e) = f8.get(&w) {
        (m5::NV_MX8, e)
    } else if let Some(&side) = f8.b12.get(&w) {
        (m5::NV_B12, side)
    } else {
        (m5::NV_BF16, 0)
    }
}

/// The narrow GEMV's part for `w` [n, kk] into Y at `y` (row stride `ldy`).
fn nv_part(f8: &F8Map, w: u64, n: usize, y: u64, ldy: usize) -> m5::NvPart {
    let (fmt, we) = nv_fmt(f8, w);
    m5::NvPart::new(w, we, fmt, n, y, ldy)
}

/// [`lin`] then the dense FFN activation in place (FP32): fused into the skinny GEMM's epilogue for few rows.
#[allow(clippy::too_many_arguments)]
/// Whether [`lin`] takes the skinny kernels for `m` rows (W read once per up to SKINNY_ROWS rows; no split
/// scratch): BF16 W up to SKINNY_ROWS rows, MXFP8 W (`mx`) up to 2 * SKINNY_ROWS rows in two halves.
fn skinny_lin(mx: bool, m: usize, kk: usize) -> bool {
    if mx { m <= 2 * SKINNY_ROWS && kk.is_multiple_of(128) } else { m <= SKINNY_ROWS && kk.is_multiple_of(64) }
}

fn lin_act(f8: &F8Map, s: &Stream, ws: &Workspace, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, m: usize, n: usize, kk: usize, c: f32) -> Result<()> {
    if nv_lin(m, n, kk, x, ldx) {
        let mut p = nv_part(f8, w, n, y, ldy);
        p.epi = m5::NV_ACT;
        p.c = c;
        return m5::nv(s, x, ldx, kk, m, ws.split, &[p]);
    }
    if let Some(&e) = f8.get(&w).filter(|_| fuse_on() && m > SKINNY_ROWS && skinny_lin(true, m, kk)) {
        // Two halves: each row's bits as in a step of its own.
        m5::skinny8_act(s, x, ldx, w, e, n, kk, y, ldy, SKINNY_ROWS, ws.split, c)?;
        let r = SKINNY_ROWS;
        return m5::skinny8_act(s, x + (r * ldx * F32) as u64, ldx, w, e, n, kk, y + (r * ldy * F32) as u64, ldy, m - r, ws.split, c);
    }
    if fuse_on() && m <= SKINNY_ROWS && kk.is_multiple_of(64) {
        if let Some(&e) = f8.get(&w) {
            if kk.is_multiple_of(128) {
                return m5::skinny8_act(s, x, ldx, w, e, n, kk, y, ldy, m, ws.split, c);
            }
        } else if !f8.b12.contains_key(&w) {
            return m5::skinny_act(s, x, ldx, w, n, kk, y, ldy, m, ws.split, c);
        }
    }
    lin(f8, s, ws, x, ldx, w, y, ldy, m, n, kk)?;
    m5::act(s, y, ldy, m, n, c, 0, ldy, y)
}

/// Y [m, n] (FP32) = X [m, kk] (FP32) . W [n, kk]^T (BF16): X split into hi + lo BF16 (two GEMMs, about 16
/// significant bits of the activation) or rounded to BF16 (`ws.split` false).
#[allow(clippy::too_many_arguments)]
fn lin(f8: &F8Map, s: &Stream, ws: &Workspace, x: u64, ldx: usize, mut w: u64, y: u64, ldy: usize, m: usize, n: usize, kk: usize) -> Result<()> {
    if nv_lin(m, n, kk, x, ldx) {
        return m5::nv(s, x, ldx, kk, m, ws.split, &[nv_part(f8, w, n, y, ldy)]);
    }
    // B12 matrices (lossless 12-bit BF16): the skinny GEMM decodes them as it reads them (up to 2 SKINNY_ROWS rows:
    // in two halves, the bits of each row as in a step of its own); more rows take the BF16 GEMMs on the matrix
    // decoded to BF16. The same bits as the BF16 matrix either way.
    if let Some(&side) = f8.b12.get(&w) {
        if m <= 2 * SKINNY_ROWS {
            let r = m.min(SKINNY_ROWS);
            m5::skinny12(s, x, ldx, w, side, n, kk, y, ldy, r, ws.split)?;
            if m > r {
                m5::skinny12(s, x + (r * ldx * F32) as u64, ldx, w, side, n, kk, y + (r * ldy * F32) as u64, ldy, m - r, ws.split)?;
            }
            return Ok(());
        }
        ensure!(ws.b12w != 0 && n * kk * BF <= B12_SCRATCH, "B12 matrix [{n}, {kk}] without its decode scratch");
        m5::b12_decode(s, w, side, n, kk, ws.b12w, kk)?;
        w = ws.b12w;
    }
    // MXFP8-stored matrices (`f8`): the same bits as their BF16 values, read from the codes.
    let mx = f8.get(&w).copied();
    if m > GEMV_TOKENS && mma_on() {
        // Prefill: BF16 activations (one pass) into every linear, at least as precise as the reference (MXFP8
        // activations into its MXFP8 linears). QUENCH6K_M5_W8A8=1: the reference's MXFP8 activations there
        // (tensor cores, FP32 sums of the 32-value block partials; measurably less precise, for comparison).
        if let Some(e) = mx.filter(|_| kk.is_multiple_of(128) && w8a8_on()) {
            m5::mx8q(s, x, ldx, m, kk, ws.mxc, kk, ws.mxe, kk / 32)?;
            return m5::mx8_gemm(s, ws.mxc, ws.mxe, w, e, y, ldy, m, n, kk);
        }
        m5::split(s, x, ldx, m, kk, ws.xhi, 0, kk)?;
        let (fmt, sc) = match mx {
            Some(e) => (WeightFormat::Mxfp8, e),
            None => (WeightFormat::Bf16, 0),
        };
        return k::gemm_f32(s, ws.xhi, kk, fmt, w, kk, sc, y, ldy, m, n, kk, 1.0, false);
    }
    if let Some(e) = mx.filter(|_| m > SKINNY_ROWS && skinny_lin(true, m, kk)) {
        // Two halves: each row's bits as in a step of its own.
        m5::skinny8(s, x, ldx, w, e, n, kk, y, ldy, SKINNY_ROWS, ws.split)?;
        let r = SKINNY_ROWS;
        return m5::skinny8(s, x + (r * ldx * F32) as u64, ldx, w, e, n, kk, y + (r * ldy * F32) as u64, ldy, m - r, ws.split);
    }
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

/// One sequence's rows in a step: rows `row0 .. row0 + t` of the step's buffers, at the positions from the device
/// i32 at `dpos` on; `kmax` >= its last row's key count (sizes the indexer grid); `rec`: where its rows' GDP records
/// go (0: none).
#[derive(Clone, Copy)]
struct Seg<'a> {
    st: &'a State,
    row0: usize,
    t: usize,
    kmax: usize,
    dpos: u64,
    rec: u64,
}

/// One sequence's rows of a sparse-MQA mixer (see [`Seg`]) and its cache (KV rows, KV scales, indexer key codes,
/// indexer key scales).
#[derive(Clone, Copy)]
struct Part {
    row0: usize,
    t: usize,
    kmax: usize,
    dpos: u64,
    cache: (u64, u64, u64, u64),
}

/// One sequence's rows in a batched MTP pass (see [`Seg`]): its rows' MTP caches.
#[derive(Clone, Copy)]
struct MSeg {
    row0: usize,
    n: usize,
    kmax: usize,
    dpos: u64,
    kv: u64,
    ikc: u64,
    iks: u64,
}

impl Model {
    /// Runs `tokens` (the next tokens of the sequence in `st`) through the trunk; leaves the normalized final
    /// hidden state of every token in `ws.hf` (FP32 [t, D]). With the MTP layer on ([`State::enable_mtp`]), the
    /// layer then catches up over the positions whose next token is known.
    pub fn forward(&self, st: &mut State, ws: &Workspace, s: &Stream, tokens: &[i32]) -> Result<()> {
        ensure!(st.uncommitted.is_none(), "a verification step was not committed");
        let p0 = st.pos;
        self.trunk(st, ws, s, tokens, false)?;
        st.history.extend_from_slice(tokens);
        st.last_t = tokens.len();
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
        ensure!((1..=ws.verify_rows).contains(&tokens.len()), "{} tokens in a verification step (1 to {})", tokens.len(), ws.verify_rows);
        ensure!(ws.chunk >= ws.verify_rows, "workspace of {} rows: no room for verification records", ws.chunk);
        let p0 = st.pos;
        self.trunk(st, ws, s, tokens, true)?;
        st.history.extend_from_slice(tokens);
        st.last_t = tokens.len();
        st.uncommitted = Some((p0, tokens.to_vec()));
        Ok(())
    }

    /// [`Model::verify`] for several sequences in one pass (at most `ws.seqs`, each with 1 ..= `ws.verify_rows`
    /// tokens, rows in `ws.hf` sequence by sequence): each sequence's rows and states get the bits of its step
    /// alone. Runs eagerly (no CUDA graph); [`Model::commit_batch`] must follow.
    pub fn verify_batch(&self, states: &mut [&mut State], ws: &Workspace, s: &Stream, tokens: &[&[i32]]) -> Result<()> {
        let n = states.len();
        ensure!(n == tokens.len() && (1..=ws.seqs).contains(&n), "{n} sequences, {} token lists (1 to {})", tokens.len(), ws.seqs);
        let t: usize = tokens.iter().map(|x| x.len()).sum();
        ensure!(t <= ws.chunk, "batched step of {t} rows (workspace {})", ws.chunk);
        let cfg = &self.cfg;
        let mut up = Vec::with_capacity(t + 1);
        up.push(0);
        let mut pos = Vec::with_capacity(n);
        for (st, toks) in states.iter().zip(tokens) {
            ensure!(st.uncommitted.is_none(), "a verification step was not committed");
            ensure!((1..=ws.verify_rows).contains(&toks.len()), "{} tokens in a verification step (1 to {})", toks.len(), ws.verify_rows);
            // A single-sequence prefill workspace can be too small to allocate verification records.
            ensure!(toks.len() == 1 || ws.chunk >= ws.verify_rows, "workspace of {} rows: no room for verification records", ws.chunk);
            ensure!(st.pos + toks.len() <= st.cap, "sequence of {} tokens exceeds the state's {}", st.pos + toks.len(), st.cap);
            ensure!(st.pos + toks.len() <= ws.score_cap, "sequence of {} tokens exceeds the workspace's {}", st.pos + toks.len(), ws.score_cap);
            ensure!(toks.iter().all(|&x| x >= 0 && (x as usize) < cfg.vocab), "token id outside the vocabulary");
            if let Some(img) = &st.images {
                ensure!(!img.covers(st.pos, toks.len()), "image tokens in a batched step");
            }
            up.extend_from_slice(toks);
            pos.push(st.pos as i32);
        }
        s.upload_to(ws.tok, &up)?;
        s.upload_to(ws.bpos, &pos)?;
        {
            let mut segs = Vec::with_capacity(n);
            let mut row0 = 0;
            for (j, (st, toks)) in states.iter().zip(tokens).enumerate() {
                let tj = toks.len();
                let rec = if tj > 1 { ws.rec + (j * ws.seq_rec) as u64 } else { 0 };
                segs.push(Seg { st, row0, t: tj, kmax: st.pos + tj, dpos: ws.bpos + (j * 4) as u64, rec });
                row0 += tj;
            }
            self.body(&segs, ws, s, t, false, false)?;
        }
        for (st, toks) in states.iter_mut().zip(tokens) {
            let p0 = st.pos;
            st.pos += toks.len();
            st.history.extend_from_slice(toks);
            st.last_t = toks.len();
            st.uncommitted = Some((p0, toks.to_vec()));
        }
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

    /// The verification records' part of a commit: keeps `keep` of the fed rows.
    fn keep_rows(st: &mut State, ws: &Workspace, s: &Stream, j: usize, keep: usize) -> Result<Option<(usize, Vec<i32>)>> {
        match st.uncommitted.take() {
            Some((a, toks)) => {
                let t = toks.len();
                ensure!((1..=t).contains(&keep), "commit: keep {keep} of {t} rows");
                if keep < t {
                    // The GDP states after the last kept row.
                    s.copy_d2d(st.gdp_base, ws.rec + (j * ws.seq_rec + (keep - 1) * ws.rec_row) as u64, st.gdp_bytes)?;
                }
                st.pos = a + keep;
                st.history.truncate(st.pos);
                Ok(Some((a, toks)))
            }
            None => {
                ensure!(keep == 0, "commit: keep {keep} after a plain step");
                Ok(None)
            }
        }
    }

    /// [`Model::commit`], asking `more` (with the stated probabilities of the drafts so far) before each further
    /// draft pass: each costs about a one-token step's head, so a policy can stop once more drafts would not pay.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_with(&self, st: &mut State, ws: &Workspace, s: &Stream, keep: usize, next: Option<i32>, want: usize, more: &mut dyn FnMut(&[f32]) -> bool) -> Result<Drafts> {
        ensure!(next.is_none_or(|id| (id as usize) < self.cfg.vocab), "next token outside the vocabulary");
        let mut out = Drafts::default();
        let fed = Self::keep_rows(st, ws, s, 0, keep)?;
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
        let width = self.draft_width();
        let mut pos = st.pos;
        loop {
            let (toks, conf) = self.draft_picks(ws, s, 1, width)?;
            let tok = toks[0];
            out.tokens.push(tok);
            out.conf.push(conf[0]);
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

    /// [`Model::commit_with`] for the sequences of a [`Model::verify_batch`] (the same order): per sequence `keep`,
    /// `next` and `want`; `more(j, conf)` per sequence. One MTP pass catches every sequence's layer up and drafts
    /// once, then one pass per further draft (the sequences still drafting). Each sequence's caches, states and
    /// drafts get the bits of its commit alone. Runs eagerly.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_batch(
        &self,
        states: &mut [&mut State],
        ws: &Workspace,
        s: &Stream,
        keep: &[usize],
        next: &[Option<i32>],
        want: &[usize],
        more: &mut dyn FnMut(usize, &[f32]) -> bool,
    ) -> Result<Vec<Drafts>> {
        let n = states.len();
        ensure!(n <= ws.seqs, "commit of {n} sequences (workspace {})", ws.seqs);
        ensure!(keep.len() == n && next.len() == n && want.len() == n, "commit of {n} sequences: {} keeps, {} nexts, {} wants", keep.len(), next.len(), want.len());
        ensure!(next.iter().flatten().all(|&id| (id as usize) < self.cfg.vocab), "next token outside the vocabulary");
        let mut out = vec![Drafts::default(); n];
        // The trunk rows of the step, sequence by sequence (each sequence's rows from the first fed one).
        let mut fed = Vec::with_capacity(n);
        let mut row0 = 0;
        for (j, st) in states.iter_mut().enumerate() {
            let f = Self::keep_rows(st, ws, s, j, keep[j])?;
            let t = f.as_ref().map_or(0, |(_, toks)| toks.len());
            fed.push((f, row0));
            row0 += t;
        }
        let d = m5::D;
        let row = |r: usize| (r * d * F32) as u64;
        // Catch-up rows per sequence with the MTP layer: q = start .. last (token at q + 1, hidden state at q).
        let mut tokens = Vec::new();
        let mut segs: Vec<MSeg> = Vec::new();
        let mut seg_of = vec![None; n];
        let mut mpos = Vec::new();
        let mut rows = 0;
        let mut wants = vec![0usize; n];
        for (j, st) in states.iter_mut().enumerate() {
            let Some(mtp) = st.mtp.as_ref() else { continue };
            let (a, toks, kept, hf0) = match &fed[j] {
                (Some((a, toks)), r0) => (*a, toks.as_slice(), keep[j], *r0),
                (None, r0) => (st.pos, &[][..], 0, *r0),
            };
            let end = a + kept;
            let start = st.mtp_pos;
            ensure!(start + 1 >= a && start <= end, "MTP layer at {start}, the step at {a}..{end}");
            let last = if next[j].is_some() { end } else { end.saturating_sub(1) };
            let hrow = |q: usize| -> u64 { if q + 1 == a { mtp.h_last } else { ws.hf + row(hf0 + q - a) } };
            let nj = last.saturating_sub(start);
            if nj > 0 {
                ensure!(rows + nj <= ws.chunk, "MTP pass of {} rows (workspace {})", rows + nj, ws.chunk);
                let mut q = start;
                while q < last {
                    tokens.push(if q + 1 < end { toks[q + 1 - a] } else { next[j].unwrap() });
                    q += 1;
                }
                let mut q = start;
                let mut r = rows;
                while q < last {
                    let run = if q + 1 == a { 1 } else { last - q };
                    s.copy_d2d(ws.mh + row(r), hrow(q), run * d * F32)?;
                    r += run;
                    q += run;
                }
                seg_of[j] = Some(segs.len());
                segs.push(MSeg { row0: rows, n: nj, kmax: start + nj, dpos: ws.mbpos + (segs.len() * 4) as u64, kv: mtp.kv, ikc: mtp.ikc, iks: mtp.iks });
                mpos.push(start as i32);
                rows += nj;
            }
            // h_last: the hidden state at end - 1 (rewind and the next catch-up read it).
            if end > 0 {
                let src = hrow(end - 1);
                if src != mtp.h_last {
                    s.copy_d2d(mtp.h_last, src, d * F32)?;
                }
            }
            st.mtp_pos = last;
            if next[j].is_some() && nj > 0 {
                wants[j] = want[j].min(MAX_DRAFTS).min(st.cap.saturating_sub(st.pos + 1));
            }
        }
        if rows == 0 {
            return Ok(out);
        }
        // The h_last copies above read hidden rows the pass does not write, and the pass reads ws.mh: order holds.
        let mut up = Vec::with_capacity(rows + 1);
        up.push(0);
        up.extend_from_slice(&tokens);
        s.upload_to(ws.mtok, &up)?;
        s.upload_to(ws.mbpos, &mpos)?;
        self.mtp_body(&segs, ws, s, rows, None, 0, 0)?;
        // Drafting rows: each drafting sequence's last row.
        let mut drafting: Vec<usize> = (0..n).filter(|&j| wants[j] > 0).collect();
        let mut last_rows: Vec<u64> = drafting.iter().map(|&j| {
            let g = segs[seg_of[j].unwrap()];
            ws.mout + row(g.row0 + g.n - 1)
        }).collect();
        while !drafting.is_empty() {
            let k = drafting.len();
            ensure!(k <= ws.head_rows, "{k} drafting sequences (head rows {})", ws.head_rows);
            for (i, &src) in last_rows.iter().enumerate() {
                s.copy_d2d(ws.gath + row(i), src, d * F32)?;
            }
            let width = self.draft_logits(ws, s, ws.gath, k)?;
            let (toks, conf) = self.draft_picks(ws, s, k, width)?;
            let mut cont = Vec::new();
            for (i, &j) in drafting.iter().enumerate() {
                out[j].tokens.push(toks[i]);
                out[j].conf.push(conf[i]);
                if out[j].tokens.len() < wants[j] && more(j, &out[j].conf) {
                    cont.push(i);
                }
            }
            if cont.is_empty() {
                break;
            }
            // One row per continuing sequence: the draft at the next position, the previous MTP output as the
            // hidden input (its cache row is rewritten by the next catch-up).
            let mut segs = Vec::with_capacity(cont.len());
            let mut up = vec![0];
            let mut mpos = Vec::new();
            for (r, &i) in cont.iter().enumerate() {
                let j = drafting[i];
                let st = &states[j];
                let m = st.mtp.as_ref().unwrap();
                s.copy_d2d(ws.mh + row(r), last_rows[i], d * F32)?;
                let p = st.pos + out[j].tokens.len() - 1;
                up.push(*out[j].tokens.last().unwrap());
                mpos.push(p as i32);
                segs.push(MSeg { row0: r, n: 1, kmax: p + 1, dpos: ws.mbpos + (r * 4) as u64, kv: m.kv, ikc: m.ikc, iks: m.iks });
            }
            s.upload_to(ws.mtok, &up)?;
            s.upload_to(ws.mbpos, &mpos)?;
            self.mtp_body(&segs, ws, s, cont.len(), None, 0, 0)?;
            drafting = cont.iter().map(|&i| drafting[i]).collect();
            last_rows = (0..cont.len()).map(|r| ws.mout + row(r)).collect();
        }
        Ok(out)
    }

    /// The MTP layer over the rows from `st.mtp_pos` up to the last one whose next token is known, after a step
    /// fed `toks` at positions a.. of which the first `kept` are kept (the main model's hidden states of those
    /// rows in `ws.hf`, `st.pos` after them), and with `next` the token after them (that row drafts: its logits
    /// in `ws.logits`). h_last then holds the hidden state at `st.pos - 1`.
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
        // h_last: the hidden state at end - 1 (read when the layer stops one short of the end, and by rewind).
        let h_new = if end > 0 { Some(hrow(end - 1)) } else { None };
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
        let c = st.mtp.as_ref().expect("MTP caches");
        let emb = st.images.as_ref().map_or(0, |i| i.emb.addr());
        let seg = |kmax: usize| MSeg { row0: 0, n, kmax, dpos: ws.mtok, kv: c.kv, ikc: c.ikc, iks: c.iks };
        let head = if heads { Some(n - 1) } else { None };
        if img == 0 && n <= GRAPH_ROWS && graphs_on(ws) {
            let kmax = graph_keys(pos + n, self.cfg.topk);
            let key = (n, kmax, st.graph_id, heads, if heads { self.draft_sel.load(std::sync::atomic::Ordering::Relaxed).min(self.draft.len()) } else { 0 });
            let mut graphs = ws.mgraphs.borrow_mut();
            if !graphs.contains_key(&key) {
                if graphs.len() >= MAX_GRAPHS {
                    graphs.clear();
                }
                // The kernels keep the priority of the stream they were captured on ([`on_main`]).
                let g = Graph::capture_prio(s, |s| self.mtp_body(&[seg(kmax)], ws, s, n, head, 0, 0))?;
                graphs.insert(key, g);
            }
            graphs[&key].launch(s)?;
        } else {
            self.mtp_body(&[seg(pos + n)], ws, s, n, head, img, if img != 0 { emb } else { 0 })?;
        }
        ws.mout_last.set(ws.mout + ((n - 1) * m5::D * F32) as u64);
        Ok(())
    }

    /// The MTP layer for `n` rows (tokens at `ws.mtok + 4`, hidden inputs in `ws.mh`) of the sequences `segs`.
    /// `head`: the logits of that row into `ws.logits`; `img`, `emb`: image rows (see [`Model::mtp_pass`]).
    /// Enqueues only.
    fn mtp_body(&self, segs: &[MSeg], ws: &Workspace, s: &Stream, n: usize, head: Option<usize>, img: u64, emb: u64) -> Result<()> {
        on_main(ws, s, |s| self.mtp_body_on(segs, ws, s, n, head, img, emb))
    }

    fn mtp_body_on(&self, segs: &[MSeg], ws: &Workspace, s: &Stream, n: usize, head: Option<usize>, img: u64, emb: u64) -> Result<()> {
        let m = self.mtp.as_ref().expect("MTP layer");
        let cfg = &self.cfg;
        let d = m5::D;
        let eps = cfg.eps;
        op!(s, "mtp", {
            m5::embed_rows(s, ws.mtok + 4, n, self.embed, img, emb, ws.memb)?;
            m5::rmsnorm(s, ws.memb, d, n, d, m.norm_e, eps, 0, 2 * d, ws.h)?;
            m5::rmsnorm(s, ws.mh, d, n, d, m.norm_h, eps, 0, 2 * d, ws.h + (d * F32) as u64)?;
            lin(&self.f8, s, ws, ws.h, 2 * d, m.linear, ws.mx, d, n, d, 2 * d)?;
            m5::rmsnorm(s, ws.mx, d, n, d, m.att_norm, eps, 0, d, ws.a_f)?;
            m5::rmsnorm(s, ws.mx, d, n, d, m.moe.shortcut.norm, eps, 0, d, ws.u_f)
        })?;
        // The routed experts read only u: on the side stream beside the attention.
        let early = self.routed_early(&m.moe, ws, n);
        if early {
            self.moe_fork(&m.moe, ws, s, n)?;
        }
        let parts: Vec<Part> = segs.iter().map(|g| Part { row0: g.row0, t: g.n, kmax: g.kmax, dpos: g.dpos, cache: (g.kv, 0, g.ikc, g.iks) }).collect();
        self.dsa(&m.dsa, &parts, true, ws, s, n, cfg.mtp_ieps)?;
        op!(s, "mtp", {
            m5::add3(s, ws.mx, ws.y, 0, ws.mr2, n * d)?;
            m5::rmsnorm(s, ws.mr2, d, n, d, m.ffn_norm, eps, 0, d, ws.f_f)
        })?;
        let yr = self.moe(&m.moe, ws, s, n, early)?;
        op!(s, "mtp", {
            m5::add3(s, yr, ws.y2, ws.mr2, ws.mx, n * d)?;
            m5::rmsnorm(s, ws.mx, d, n, d, m.out_norm, eps, 0, d, ws.mout)
        })?;
        if let Some(r) = head {
            self.draft_logits(ws, s, ws.mout + (r * d * F32) as u64, 1)?;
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
        let rec = if rec && t > 1 { ws.rec } else { 0 };
        if !images && t <= GRAPH_ROWS && graphs_on(ws) {
            let kmax = graph_keys(pos + t, cfg.topk);
            let key = (t, kmax, st.graph_id, rec != 0);
            let mut graphs = ws.graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                if graphs.len() >= MAX_GRAPHS {
                    graphs.clear();
                }
                let seg = Seg { st, row0: 0, t, kmax, dpos: ws.tok, rec };
                // The kernels keep the priority of the stream they were captured on ([`on_main`]).
                let prefetch = t == 1 && overlap() == Overlap::Routed && std::env::var("QUENCH6K_M5_PREFETCH").as_deref() != Ok("0");
                let g = Graph::capture_prio(s, |s| self.body(&[seg], ws, s, t, false, prefetch))?;
                graphs.insert(key, g);
            }
            graphs[&key].launch(s)?;
        } else {
            let seg = Seg { st, row0: 0, t, kmax: pos + t, dpos: ws.tok, rec };
            self.body(&[seg], ws, s, t, images, false)?;
        }
        st.pos += t;
        Ok(())
    }

    /// The trunk for `t` rows (tokens at `ws.tok + 4`) of the sequences `segs` (each with its rows, positions and
    /// caches); `images`: splice the image rows [`super::vision::ImageRows::prepare`] uploaded (one sequence).
    /// Enqueues only (capturable).
    fn body(&self, segs: &[Seg], ws: &Workspace, s: &Stream, t: usize, images: bool, prefetch: bool) -> Result<()> {
        on_main(ws, s, |s| self.body_on(segs, ws, s, t, images, prefetch))
    }

    fn body_on(&self, segs: &[Seg], ws: &Workspace, s: &Stream, t: usize, images: bool, prefetch: bool) -> Result<()> {
        let cfg = &self.cfg;
        let d = m5::D;
        let eps = cfg.eps;
        let fuse = fuse_on();
        op!(s, "embed", m5::embed(s, ws.tok + 4, t, self.embed, ws.streams))?;
        if images {
            ensure!(segs.len() == 1, "image rows in a step of {} sequences", segs.len());
            let img = segs[0].st.images.as_ref().expect("image rows prepared");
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
            // Start before the routed experts. Waiting until after the mixer leaves too little time.
            let warming = if prefetch && let Some(Mixer::Gdp(g)) = self.blocks.get(bi + 1).map(|b| &b.mixer)
                && self.f8.b12.contains_key(&g.proj)
            {
                ws.prefetch_start.record(s)?;
                ws.prefetch.wait(&ws.prefetch_start)?;
                m5::prefetch_gdp(&ws.prefetch, g.proj, ws.prefetch_sink)?;
                ws.prefetch_done.record(&ws.prefetch)?;
                true
            } else {
                false
            };
            // The routed experts read only the shortcut read (made before the mixer): on the side stream from here.
            let early = moe.is_some_and(|m| self.routed_early(m, ws, t));
            if let (true, Some(m)) = (early, moe) {
                self.moe_fork(m, ws, s, t)?;
            }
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
                    let ld = m5::G_PROJ;
                    let rld = ws.rec_row / F32;
                    let at = |r: usize, w: usize| ((r * w) * F32) as u64;
                    op!(s, "gdp.proj", lin(&self.f8, s, ws, ws.a_f, d, g.proj, ws.proj, ld, t, ld, d))?;
                    for seg in segs {
                        let (state, conv) = seg.st.gdp[bi].unwrap();
                        // This block's records: row r at rec + r * rec_row + (its offset in the state block).
                        let (rs, rc) = if seg.rec != 0 {
                            let a = seg.rec + (gdp_i * (GDP_STATE + GDP_CONV)) as u64;
                            (a, a + GDP_STATE as u64)
                        } else {
                            (0, 0)
                        };
                        let (proj, cv, o) = (ws.proj + at(seg.row0, ld), ws.conv + at(seg.row0, m5::GCONV), ws.o + at(seg.row0, m5::GZ));
                        if segs.len() == 1 {
                            dump_gdp(s, gdp_i, g, proj, ld, seg.t)?;
                        }
                        op!(s, "gdp.conv", m5::gdp_conv_rec(s, proj, ld, seg.t, g.conv, conv, cv, rc, rld))?;
                        if seg.t > GEMV_TOKENS && rs == 0 && mma_on() && gdp_chunked_on() {
                            op!(s, "gdp.scan", m5::gdp_scan_chunked(s, cv, proj, ld, g.a_log, g.dt_bias, state, seg.t, o, m5::GZ, seg.st.pos, ws.gch))?;
                        } else if seg.t > GEMV_TOKENS && rs == 0 && gdp_fused_on() {
                            op!(s, "gdp.scan", m5::gdp_scan_fused(s, cv, proj, ld, g.a_log, g.dt_bias, ws.gk, state, seg.t, o, m5::GZ))?;
                        } else {
                            op!(s, "gdp.scan", m5::gdp_scan_rec(s, cv, proj, ld, g.a_log, g.dt_bias, state, seg.t, o, m5::GZ, rs, rld))?;
                        }
                    }
                    gdp_i += 1;
                    op!(s, "gdp.norm", m5::gdp_gated_norm(s, ws.o, m5::GZ, ws.proj + (m5::G_Z_COL * F32) as u64, ld, g.o_norm, eps, t, 0, ws.x_f))?;
                    op!(s, "gdp.wo", lin(&self.f8, s, ws, ws.x_f, m5::GZ, g.wo, ws.y, d, t, d, m5::GZ))?;
                }
                Mixer::Dsa(a) => {
                    let parts: Vec<Part> = segs.iter().map(|g| Part { row0: g.row0, t: g.t, kmax: g.kmax, dpos: g.dpos, cache: g.st.kv[bi].unwrap() }).collect();
                    self.dsa(a, &parts, false, ws, s, t, cfg.ieps)?
                }
            }
            let x = match &b.mixer {
                Mixer::Gdp(_) => (ws.x_f, m5::GZ),
                Mixer::Dsa(_) => (ws.att, m5::AH * m5::AD),
            };
            self.overlay(bi, "mixer", segs, s, t, ws.y, 0, &[("x", x.0, x.1)])?;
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
                        self.overlay(bi, "ffn", segs, s, t, ws.y, 0, &[("x", ws.h, h)])?;
                        if fuse {
                            op!(s, "write", m5::write_read(s, ws.streams, t, &wr.ret, &wr.w, ws.y, 0, d, &next_reads(bi), eps))?;
                        } else {
                            op!(s, "write", m5::write(s, ws.streams, t, &wr.ret, &wr.w, ws.y, 0, d))?;
                        }
                    }
                    Ffn::Moe(m) => {
                        let yr = self.moe(m, ws, s, t, early)?;
                        // The routed and shared outputs go into the streams in one write: one projection of their sum.
                        self.overlay(bi, "ffn", segs, s, t, yr, ws.y2, &[("xu", ws.acc_f, m5::LAT), ("xs", ws.h, m5::EH)])?;
                        if fuse {
                            op!(s, "write", m5::write_read(s, ws.streams, t, &wr.ret, &wr.w, yr, ws.y2, d, &next_reads(bi), eps))?;
                        } else {
                            op!(s, "write", m5::write(s, ws.streams, t, &wr.ret, &wr.w, yr, ws.y2, d))?;
                        }
                    }
                }
            }
            if warming {
                s.wait(&ws.prefetch_done)?;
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

    /// The overlay ([`super::overlay`]) of block `bi` on a residual writer's output `y` (FP32 [t, D]; with `y2`,
    /// a second output the same write adds), each sequence's rows at its scale. Nothing without an overlay.
    /// `inputs`: the writers' inputs (address, width), for [`super::overlay::dump`] only.
    fn overlay(&self, bi: usize, group: &str, segs: &[Seg], s: &Stream, t: usize, y: u64, y2: u64, inputs: &[(&str, u64, usize)]) -> Result<()> {
        let Some((u, v, r)) = self.overlay.as_ref().and_then(|o| o.block(bi)) else {
            return Ok(());
        };
        // Only base rows: nothing to launch (the kernel would write nothing).
        if segs.iter().all(|g| g.st.overlay_scale == 0.0) {
            return Ok(());
        }
        let rows: Vec<(usize, u64)> = segs.iter().map(|g| (g.t, g.st.overlay_dev.addr())).collect();
        ensure!(rows.iter().map(|x| x.0).sum::<usize>() == t, "overlay: segments do not cover the step's {t} rows");
        let dump = super::overlay::dump_dir().filter(|_| segs.len() == 1 && t > GRAPH_ROWS);
        if let Some(dir) = dump {
            let mut bufs = inputs.to_vec();
            bufs.extend([("y", y, m5::D), ("y2", y2, m5::D)]);
            super::overlay::dump(dir, s, &format!("b{bi:02}-{group}"), t, &bufs)?;
        }
        op!(s, "overlay", k::project_rows(s, y, y2, m5::D, m5::D, u, v, r, &rows))?;
        if let Some(dir) = dump {
            super::overlay::dump(dir, s, &format!("b{bi:02}-{group}"), t, &[("yp", y, m5::D)])?;
        }
        Ok(())
    }

    /// A sparse-MQA mixer over `t` rows of `ws.a_f` (the sequences `parts`, each with its rows, positions and
    /// cache: KV rows, KV scales, indexer key codes, indexer key scales), its output in `ws.y`; `b16`: BF16 KV
    /// rows without scales (the MTP layer's) instead of E4M3 rows with scales.
    fn dsa(&self, a: &super::Dsa, parts: &[Part], b16: bool, ws: &Workspace, s: &Stream, t: usize, ieps: f32) -> Result<()> {
        let cfg = &self.cfg;
        let d = m5::D;
        let ld = m5::A_PROJ;
        let iw = m5::IH * m5::ID;
        let col = |r: usize, c: usize| ws.proj + ((r * ld + c) * F32) as u64;
        op!(s, "dsa.proj", lin(&self.f8, s, ws, ws.a_f, d, a.proj, ws.proj, ld, t, ld, d))?;
        // Append K and V (FP8, a scale per 128) and the indexer keys (LayerNorm, FP8) to the caches.
        op!(s, "dsa.kvq", {
        for p in parts {
            let (kv, kvs, _, _) = p.cache;
            // Rows from the device position.
            if b16 {
                // K and V side by side in proj: one BF16 row of 2 AD values.
                m5::bf16_rows(s, col(p.row0, m5::A_K_COL), ld, p.t, 2 * m5::AD, kv, 2 * m5::AD, p.dpos)?;
            } else {
                m5::fp8_group(s, col(p.row0, m5::A_K_COL), ld, p.t, m5::AD, kv, m5::KV_ROW, kvs, m5::KV_SCALES, p.dpos)?;
                m5::fp8_group(s, col(p.row0, m5::A_V_COL), ld, p.t, m5::AD, kv + m5::AD as u64, m5::KV_ROW, kvs + (2 * F32) as u64, m5::KV_SCALES, p.dpos)?;
            }
        }
        m5::layernorm(s, col(0, m5::A_IK_COL), ld, t, m5::ID, a.k_norm_w, a.k_norm_b, ieps, 0, m5::ID, ws.ik)?;
        for p in parts {
            let (_, _, ikc, iks) = p.cache;
            m5::fp8_group(s, ws.ik + (p.row0 * m5::ID * F32) as u64, m5::ID, p.t, m5::ID, ikc, m5::ID, iks, 1, p.dpos)?;
        }
        // select emits 0..n directly when n <= topk. Future queries still need the cached keys above.
        // Keep the full projection for mixed batches so each row uses the same arithmetic as before.
        if parts.iter().any(|p| p.kmax > cfg.topk) {
            m5::layernorm(s, ws.a_f, d, t, d, a.q_norm_w, a.q_norm_b, ieps, 0, d, ws.qin_f)?;
            lin(&self.f8, s, ws, ws.qin_f, d, a.wq_b, ws.iq, iw, t, iw, d)?;
            m5::fp8_group(s, ws.iq, iw, t, iw, ws.iqc, iw, ws.iqs, m5::IH, 0)?;
        }
        Ok::<(), anyhow::Error>(())
        })?;
        // Top-k keys per query.
        let lds = ws.score_cap;
        for p in parts {
            let (_, _, ikc, iks) = p.cache;
            for r0 in (0..p.t).step_by(ws.score_rows) {
                let rr = ws.score_rows.min(p.t - r0);
                let r = p.row0 + r0;
                op!(s, "dsa.score", m5::index_scores(
                    s,
                    ws.iqc + (r * iw) as u64,
                    ws.iqs + (r * m5::IH * F32) as u64,
                    col(r, 0),
                    ld,
                    ikc,
                    iks,
                    r0,
                    p.dpos,
                    // The last query of this score tile cannot see later rows of the step.
                    p.kmax - (p.t - r0 - rr),
                    rr,
                    cfg.topk,
                    ws.scores,
                    lds,
                ))?;
                op!(s, "dsa.select", m5::select(s, ws.scores, lds, r0, p.dpos, rr, cfg.topk, ws.sel + (r * cfg.topk * 4) as u64, ws.cnt + (r * 4) as u64))?;
            }
        }
        let aw = m5::AH * m5::AD;
        if !b16 && parts.len() == 1 {
            dump_att(s, &parts[0], ws, ld, cfg.topk)?;
        }
        op!(s, "dsa.attn", {
            for p in parts {
                let (kv, kvs, _, _) = p.cache;
                let (q, sel, cnt, out) = (col(p.row0, 0), ws.sel + (p.row0 * cfg.topk * 4) as u64, ws.cnt + (p.row0 * 4) as u64, ws.att + (p.row0 * aw * F32) as u64);
                if b16 {
                    m5::attention16(s, q, ld, kv, sel, cnt, cfg.topk, p.t, out, aw, ws.att_part)?;
                } else if t > GEMV_TOKENS && mma_on() && att_tc_on() {
                    m5::attention_tc(s, q, ld, kv, kvs, sel, cnt, cfg.topk, p.t, out, aw)?;
                } else {
                    m5::attention(s, q, ld, kv, kvs, sel, cnt, cfg.topk, p.t, out, aw, ws.att_part)?;
                }
            }
            Ok::<(), anyhow::Error>(())
        })?;
        op!(s, "dsa.wo", lin(&self.f8, s, ws, ws.att, aw, a.wo, ws.y, d, t, d, aw))?;
        Ok(())
    }

    /// Whether the routed experts of `m` run on the side stream from the block's start ([`Overlap::Routed`]):
    /// only while their GEMMs are narrow GEMVs or skinny ones and their experts the few-row kernels, so they share no scratch
    /// with the mixer or the shared expert.
    fn routed_early(&self, m: &super::Moe, ws: &Workspace, t: usize) -> bool {
        let skinny_fits = |w: u64, x: u64, n: usize, kk: usize| nv_lin(t, n, kk, x, kk) || skinny_lin(self.f8.contains_key(&w), t, kk);
        overlap() == Overlap::Routed && t <= GEMV_TOKENS && skinny_fits(m.down, ws.u_f, m5::LAT, m5::D) && skinny_fits(m.up, ws.acc_f, m5::D, m5::LAT)
    }

    /// Enqueues the routed experts of `m` (on `ws.u_f`, into `ws.yr`) on the side stream, forked from `s`;
    /// [`Model::moe`] with `early` joins them.
    fn moe_fork(&self, m: &super::Moe, ws: &Workspace, s: &Stream, t: usize) -> Result<()> {
        ws.fork.record(s)?;
        ws.side.wait(&ws.fork)?;
        self.routed(m, ws, &ws.side, t, ws.yr)?;
        ws.join.record(&ws.side)
    }

    /// The latent MoE: routed(`ws.u_f`) and shared(`ws.f_f`) into `ws.y2`, `t` rows. Returns where the routed
    /// output is: `ws.y`, or `ws.yr` when `early` (the routed experts were forked by [`Model::moe_fork`]; this
    /// joins them).
    fn moe(&self, m: &super::Moe, ws: &Workspace, s: &Stream, t: usize, early: bool) -> Result<u64> {
        let cfg = &self.cfg;
        let d = m5::D;
        let eh = m5::EH;
        let shared = |s: &Stream| -> Result<()> {
            op!(s, "moe.shared", {
                lin_act(&self.f8, s, ws, ws.f_f, d, m.sh1, ws.h, eh, t, eh, d, cfg.clamp)?;
                lin(&self.f8, s, ws, ws.h, eh, m.sh2, ws.y2, d, t, d, eh)
            })
        };
        if early {
            shared(s)?;
            // Safe with PDL: the join edge becomes programmatic in the capture, and the consumer (the
            // residual write) reads the routed output only after its wait.
            s.wait(&ws.join)?;
            return Ok(ws.yr);
        }
        // The shared expert (on the FFN read) beside the routed path.
        // Only while every GEMM of both paths is a skinny one (MXFP8, k a multiple of 128): the others share the
        // split scratch.
        let skinny_fits = |w: u64, x: u64, n: usize, kk: usize| nv_lin(t, n, kk, x, kk) || skinny_lin(self.f8.contains_key(&w), t, kk);
        let overlap = overlap() != Overlap::Off
            && skinny_fits(m.sh1, ws.f_f, eh, d)
            && skinny_fits(m.sh2, ws.h, d, eh)
            && skinny_fits(m.down, ws.u_f, m5::LAT, d)
            && skinny_fits(m.up, ws.acc_f, d, m5::LAT);
        if overlap {
            ws.fork.record(s)?;
            ws.side.wait(&ws.fork)?;
            shared(&ws.side)?;
            ws.join.record(&ws.side)?;
        }
        self.routed(m, ws, s, t, ws.y)?;
        // Safe with PDL: the join edge becomes programmatic in the capture, and the write
        // reads y2 only after its wait (which covers every programmatic predecessor).
        if overlap {
            s.wait(&ws.join)?;
        } else {
            shared(s)?;
        }
        Ok(ws.y)
    }

    /// The routed experts of the latent MoE `m` on `ws.u_f` into `out` (FP32 [t, D]).
    fn routed(&self, m: &super::Moe, ws: &Workspace, s: &Stream, t: usize, out: u64) -> Result<()> {
        let cfg = &self.cfg;
        let d = m5::D;
        let eps = cfg.eps;
        let fuse = fuse_on();
        let (lat, eh, ke) = (m5::LAT, m5::EH, m5::KE);
        // The plan before the down projection: the expert kernels read it before their PDL wait.
        // (Router, plan and experts on one stream: a captured PDL launch turns every incoming edge, an event
        // join's too, into a programmatic one, and fc1 reads the plan before its wait.)
        // Few rows: the router logits (FP32 inputs) on the narrow GEMV. Not in one launch with the latent
        // compression (moe.down, which shares the input): fc1 reads the plan before its PDL wait, which is safe
        // only with a launch between them (each kernel waits before it lets its dependents start).
        if nv_lin(t, m5::NE, d, ws.u_f, d) {
            op!(s, "moe.router", {
                let mut r = m5::NvPart::new(m.gate, 0, m5::NV_BF16, m5::NE, ws.router_sk, 2 * m5::NE);
                r.epi = m5::NV_ROUTER;
                r.raw = 1;
                r.bias = m.bias;
                m5::nv(s, ws.u_f, d, d, t, ws.split, &[r])?;
                if fuse {
                    m5::router_select(s, ws.router_sk, cfg.routed_scale, t, ws.ids, ws.wts, ws.offsets, ws.pair_tok, ws.pair_of)
                } else {
                    m5::router_select(s, ws.router_sk, cfg.routed_scale, t, ws.ids, ws.wts, 0, 0, 0)?;
                    m5::moe_plan(s, ws.ids, t, ws.offsets, ws.pair_tok, ws.pair_of)
                }
            })?;
        } else if fuse {
            op!(s, "moe.router", m5::router_plan(s, ws.u_f, d, m.gate, m.bias, cfg.routed_scale, t, ws.ids, ws.wts, ws.router_sk, ws.offsets, ws.pair_tok, ws.pair_of))?;
        } else {
            op!(s, "moe.router", m5::router(s, ws.u_f, d, m.gate, m.bias, cfg.routed_scale, t, ws.ids, ws.wts, ws.router_sk))?;
            op!(s, "moe.plan", m5::moe_plan(s, ws.ids, t, ws.offsets, ws.pair_tok, ws.pair_of))?;
        }
        // Few tokens: the kernels over the active experts only (the same bits). Fused, the fc1
        // kernel quantizes its input and output rows (MXFP8) itself.
        let gemv = t <= GEMV_TOKENS;
        let mx_fused = fuse && gemv;
        // Many tokens: MXFP8 activations x MXFP4 weights on the tensor cores (the operands of the FP32 kernels;
        // fc1 writes fc2's MXFP8 input in place of its FP32 output).
        let tc = !gemv && mma_on();
        let pairs = t * ke;
        let (ehc, ehe) = (ws.eh, ws.eh + (pairs * eh) as u64);
        op!(s, "moe.down", {
            lin(&self.f8, s, ws, ws.u_f, d, m.down, ws.lat, lat, t, lat, d)?;
            if mx_fused {
                Ok(())
            } else if tc {
                m5::mx8q(s, ws.lat, lat, t, lat, ws.mxc, lat, ws.mxe, lat / 32)
            } else {
                m5::mxfp8_rows(s, ws.lat, lat, t, lat, ws.lat, lat)
            }
        })?;
        op!(s, "moe.fc1", if tc {
            m5::em_tiles(s, ws.offsets, ws.tiles)?;
            m5::expert_mma(s, true, ws.mxc, ws.mxe, ws.pair_tok, ws.tiles, pairs, m.w1c, m.w1s, eh, lat, cfg.clamp, 0, 0, ehc, ehe)
        } else if mx_fused {
            m5::expert_gemv_fc1_mx(s, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
        } else if gemv {
            m5::expert_gemv(s, true, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
        } else {
            m5::expert_gemm(s, true, ws.lat, lat, ws.pair_tok, ws.offsets, t * ke, m.w1c, m.w1s, eh, lat, cfg.clamp, ws.eh, eh)
        })?;
        op!(s, "moe.fc2", if tc {
            m5::expert_mma(s, false, ehc, ehe, 0, ws.tiles, pairs, m.w2c, m.w2s, lat, eh, cfg.clamp, ws.ey, lat, 0, 0)
        } else {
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
            lin(&self.f8, s, ws, ws.acc_f, lat, m.up, out, d, t, d, lat)
        })?;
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
            return op!(s, "head", self.head_skinny(s, h, ws.logits, rows, split));
        }
        let b12 = self.f8.b12.get(&self.head).copied();
        if b12.is_some() && rows <= 2 * SKINNY_ROWS {
            // In two halves (each row's bits as in a step of its own, the bits of the GEMMs below).
            let r = SKINNY_ROWS;
            return op!(s, "head", {
                self.head_skinny(s, h, ws.logits, r, split)?;
                self.head_skinny(s, h + (r * d * F32) as u64, ws.logits + (r * v * F32) as u64, rows - r, split)
            });
        }
        op!(s, "head", {
            m5::split(s, h, d, rows, d, ws.hhi, if split { ws.hlo } else { 0 }, d)?;
            match b12 {
                // B12: slices of HEAD_SLICE vocabulary rows decoded to BF16 (each logit's bits do not depend on the
                // GEMM's N).
                Some(side) => {
                    ensure!(ws.b12w != 0, "B12 head without its decode scratch");
                    for c0 in (0..v).step_by(HEAD_SLICE) {
                        let nc = HEAD_SLICE.min(v - c0);
                        m5::b12_decode(s, self.head + (c0 * (d / m5::B12_BLOCK) * m5::B12_REC) as u64, side, nc, d, ws.b12w, d)?;
                        let y = ws.logits + (c0 * F32) as u64;
                        k::gemm_f32(s, ws.hhi, d, WeightFormat::Bf16, ws.b12w, d, 0, y, v, rows, nc, d, 1.0, false)?;
                        if split {
                            k::gemm_f32(s, ws.hlo, d, WeightFormat::Bf16, ws.b12w, d, 0, y, v, rows, nc, d, 1.0, true)?;
                        }
                    }
                }
                None => {
                    gemm(s, ws.hhi, d, self.head, ws.logits, v, rows, v, d, false)?;
                    if split {
                        gemm(s, ws.hlo, d, self.head, ws.logits, v, rows, v, d, true)?;
                    }
                }
            }
            Ok::<(), anyhow::Error>(())
        })
    }

    /// Logits FP32 [rows, vocab] at `out` for FP32 hidden rows [rows, D] at `h`, in groups of up to
    /// SKINNY_ROWS rows (each row's bits as in a step of one row; `out` holds `rows` rows).
    pub fn logits_to(&self, ws: &Workspace, s: &Stream, h: u64, rows: usize, out: u64) -> Result<()> {
        ensure!(out != ws.logits || rows <= ws.head_rows, "{rows} logit rows (workspace {})", ws.head_rows);
        let d = m5::D;
        let v = self.cfg.vocab;
        let split = std::env::var("QUENCH6K_M5_HEAD").map(|v| v != "bf16").unwrap_or(true);
        for r0 in (0..rows).step_by(SKINNY_ROWS) {
            let n = SKINNY_ROWS.min(rows - r0);
            op!(s, "head", self.head_skinny(s, h + (r0 * d * F32) as u64, out + (r0 * v * F32) as u64, n, split))?;
        }
        Ok(())
    }

    /// Logits FP32 [rows, vocab] at `y` of FP32 hidden rows [rows, D] at `h` through the skinny GEMM (rows <= 16).
    fn head_skinny(&self, s: &Stream, h: u64, y: u64, rows: usize, split: bool) -> Result<()> {
        let (d, v) = (m5::D, self.cfg.vocab);
        match self.f8.b12.get(&self.head) {
            Some(&side) => m5::skinny12(s, h, d, self.head, side, v, d, y, v, rows, split),
            None => m5::skinny(s, h, d, self.head, v, d, y, v, rows, split),
        }
    }

    /// The draft head drafts use now ([`Model::draft`] at `draft_sel`), or None for the full head.
    pub fn draft_head(&self) -> Option<&DraftHead> {
        self.draft.get(self.draft_sel.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Columns of the draft logits ([`Model::draft_logits`]).
    fn draft_width(&self) -> usize {
        self.draft_head().map_or(self.cfg.vocab, |h| h.rows)
    }

    /// Draft logits FP32 [rows, width] in `ws.logits` for the MTP layer's FP32 output rows [rows, D] at `h`, in
    /// groups of up to SKINNY_ROWS rows: the draft head's rows (width its row count) or the full head's (width
    /// vocab). Returns the width. Enqueues only (capturable).
    fn draft_logits(&self, ws: &Workspace, s: &Stream, h: u64, rows: usize) -> Result<usize> {
        let Some(dh) = self.draft_head() else {
            self.logits_to(ws, s, h, rows, ws.logits)?;
            return Ok(self.cfg.vocab);
        };
        ensure!(rows <= ws.head_rows, "{rows} draft rows (workspace {})", ws.head_rows);
        let d = m5::D;
        let n = dh.rows;
        let split = std::env::var("QUENCH6K_M5_HEAD").map(|v| v != "bf16").unwrap_or(true);
        for r0 in (0..rows).step_by(SKINNY_ROWS) {
            let m = SKINNY_ROWS.min(rows - r0);
            let (x, y) = (h + (r0 * d * F32) as u64, ws.logits + (r0 * n * F32) as u64);
            op!(s, "draft.head", match dh.format {
                draft::Format::Bf16 => m5::skinny(s, x, d, dh.w, n, d, y, n, m, split),
                draft::Format::Mx => m5::skinny8(s, x, d, dh.w, dh.we, n, d, y, n, m, split),
            })?;
        }
        Ok(n)
    }

    /// The greedy draft of each of `rows` rows of draft logits (`width` columns, [`Model::draft_logits`]) and
    /// its stated probability: the softmax over those columns.
    fn draft_picks(&self, ws: &Workspace, s: &Stream, rows: usize, width: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        k::argmax(s, ws.logits, rows, width, width, ws.argmax_scratch, ws.argmax_out)?;
        // Pack [ids, logsumexp, target logits] into one download. Each column has
        // exactly `rows` words, including when a batch uses fewer than head_rows.
        let lse_out = ws.argmax_out + (rows * F32) as u64;
        let target_out = lse_out + (rows * F32) as u64;
        k::row_lse(s, ws.logits, rows, width, width, ws.argmax_out, lse_out, target_out)?;
        let packed = s.download::<u32>(ws.argmax_out, 3 * rows)?;
        let (idx, scores) = packed.split_at(rows);
        let (lse, tgt) = scores.split_at(rows);
        let toks = match self.draft_head() {
            Some(dh) if !dh.ids.is_empty() => {
                ensure!(width == dh.rows, "draft logits of {width} columns, the draft head has {}", dh.rows);
                idx.iter().map(|&i| dh.ids[i as usize]).collect()
            }
            _ => idx.iter().map(|&i| i as i32).collect(),
        };
        let conf = tgt.iter().zip(lse).map(|(&t, &l)| (f32::from_bits(t) - f32::from_bits(l)).exp()).collect();
        Ok((toks, conf))
    }

    /// The logits of rows 0 .. rows of `ws.hf` (a batched step's) into `ws.logits` ([`Model::logits_to`]).
    pub fn logits_rows(&self, ws: &Workspace, s: &Stream, rows: usize) -> Result<()> {
        self.logits_to(ws, s, ws.hf, rows, ws.logits)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_buckets_separate_sparse_queries() {
        for k in [1024, 2048, 4096] {
            for keys in 1..=2 * GRAPH_KEYS + 1 {
                let bound = graph_keys(keys, k);
                assert!(bound >= keys);
                assert_eq!(bound <= k, keys <= k);
            }
        }
    }

    // Compare the packed download against separate results, including ties and
    // partial batches. An offset based on workspace capacity would mix rows here.
    fn check_draft_picks(model: &Model, ws: &Workspace, s: &Stream) -> Result<()> {
        let width = model.draft_width();
        for rows in [1, 3, ws.head_rows] {
            let mut logits = vec![-15.0f32; rows * width];
            for (i, row) in logits.chunks_exact_mut(width).enumerate() {
                row[i] = i as f32;
                row[width - 1] = i as f32;
            }
            s.upload_to(ws.logits, &logits)?;
            let (ids, conf) = model.draft_picks(ws, s, rows, width)?;
            let targets: Vec<_> = (0..rows as i32).collect();
            s.upload_to(ws.targets, &targets)?;
            k::row_lse(s, ws.logits, rows, width, width, ws.targets, ws.lse, ws.target)?;
            let lse = s.download::<f32>(ws.lse, rows)?;
            let tgt = s.download::<f32>(ws.target, rows)?;
            for i in 0..rows {
                let id = model.draft_head().and_then(|dh| dh.ids.get(i)).copied().unwrap_or(i as i32);
                assert_eq!(ids[i], id);
                assert_eq!(conf[i].to_bits(), (tgt[i] - lse[i]).exp().to_bits());
            }
        }
        Ok(())
    }

    /// Keep a workspace across slot evictions. Replay one-token graphs through the switch to sparse
    /// attention, comparing the hidden rows and caches with an eager pass on the same tokens.
    #[test]
    #[ignore = "requires QUENCH6K_TEST_MISTRAL5 and a GPU with room for the checkpoint"]
    fn graph_replay_after_slot_replacement() -> Result<()> {
        let path = std::env::var("QUENCH6K_TEST_MISTRAL5")?;
        quench6k_cuda::set_device(0)?;
        let s = Stream::new()?;
        let model = Model::load(std::path::Path::new(&path), &s)?;
        let k = model.cfg.topk;
        {
            let tiny = Workspace::new(&model, 2, MAX_VERIFY, 8)?;
            let mut st = State::new(&model, 8, &s)?;
            assert!(model.verify_batch(&mut [&mut st], &tiny, &s, &[&[1, 2]]).is_err());
            assert_eq!(st.pos, 0);
        }
        let ws = Workspace::new(&model, k, MAX_VERIFY, k + 8)?;
        assert!(graphs_on(&ws) && model.mtp.is_some());
        check_draft_picks(&model, &ws, &s)?;
        let prefix: Vec<_> = (0..k - 2).map(|i| (1000 + i % 313) as i32).collect();
        let run = |cap, eager| -> Result<_> {
            let mut st = State::growable(&model, cap, true, &s)?;
            st.reserve(k + 6)?;
            model.forward(&mut st, &ws, &s, &prefix)?;
            let mut hidden = Vec::new();
            for tok in 2000..2008 {
                if eager {
                    model.verify_batch(&mut [&mut st], &ws, &s, &[&[tok]])?;
                    model.commit_batch(&mut [&mut st], &ws, &s, &[1], &[None], &[0], &mut |_, _| false)?;
                } else {
                    model.forward(&mut st, &ws, &s, &[tok])?;
                }
                hidden.extend(s.download::<u32>(ws.hf, m5::D)?);
                hidden.extend(s.download::<u32>(ws.mout, m5::D)?);
            }
            Ok((hidden, st.checksums(&s)?))
        };
        let expected = run(k + 8, true)?;
        for (i, cap) in [k + 8, 65536].into_iter().enumerate() {
            let actual = run(cap, false)?;
            assert!(actual.0 == expected.0, "slot {i}: hidden states differ");
            assert_eq!(actual.1, expected.1, "slot {i}: cache or recurrence differs");
            assert_eq!(ws.graphs.borrow().len(), (i + 1) * 2);
            assert_eq!(ws.mgraphs.borrow().len(), (i + 1) * 2);
        }
        Ok(())
    }
}
