//! Muse Glimmer 1.5 in the server's slot scheduler ([`super::slots`]): each slot's sequence its own growable
//! [`State`] (global-layer caches mapped as it grows, sliding-layer rings, snapshots at prompt ends), one shared
//! [`Workspace`]. A cached prefix is reused at any position ([`State::rewind`]); the forward pass's rows do not
//! depend on how a sequence is split into steps or batched, so prefill is canonical in any chunks. The decoding
//! sequences step together through [`Model::step`] with the drafts of the DFlash2 drafter when one is given
//! (`--dflash`, [`Dflash`]), else prompt-lookup drafts. Requests are rendered by the checkpoint's chat template
//! over the request as sent ([`render`]; the format and its output parsing are in [`crate::muse_chat`]).
//!
//! Images ([`render`], [`Engine::set_images`]): each `<|patch|>` of the template expands into the image's run,
//! the vision tower encodes each image alone (cached by content), and the prompt's patch tokens take the rows
//! while it is prefilled (eager steps; the sequence's history keeps the patch tokens, so a conversation's next
//! turn reuses the prefix up to the first image whose content changed). With an abliteration edit loaded
//! (`--adapter`), each sequence runs at its request's scale ([`SlotEngine::set_variant`]: 0 base, 1 edited).

use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use quench6k_cuda::Stream;
use quench6k_engine::muse::Model;
use quench6k_engine::muse::dflash::{self as df, DState, RoundSeq};
use quench6k_engine::muse::forward::{MAX_STEP, State, Workspace};
use quench6k_engine::muse::image::Pixels;
use quench6k_engine::muse::vision::{self as mv, Embeddings, Vision};
use quench6k_engine::session::ImageInput;

use super::slots::{After, CopyJob, Draft, Drafter, Drafting, Fed, GpuSampler, Pieces, Saved, Shared, SlotEngine, SlotSampler, StepCandidates};
use crate::chat::Chat;
use crate::mistral5_chat::Json;

/// Tokens per prefill step by default (QUENCH6K_MUSE_CHUNK).
const CHUNK: usize = 4096;

pub(super) struct Engine<'m> {
    model: &'m Model,
    s: &'m Stream,
    ws: Workspace,
    /// Sampling candidates of the last batched step.
    cand: Option<Shared>,
    eos: Vec<i32>,
    /// The DFlash2 drafter (`--dflash`).
    dflash: Option<Dflash>,
    vision: Option<&'m Vision>,
    /// The image keys of the request being admitted ([`SlotEngine::images`] to [`SlotEngine::rewind`]).
    keys: Vec<(usize, u64)>,
    /// Rows of recent images by content key, most recent last.
    cache: Vec<(u64, Embeddings)>,
}

impl<'m> Engine<'m> {
    /// `vision`: the tower (None: image requests fail); `seqs`: the scheduler's slots (sequences of one batched
    /// step at most); `eos`: the stop tokens.
    pub(super) fn new(model: &'m Model, s: &'m Stream, vision: Option<&'m Vision>, seqs: usize, eos: Vec<i32>) -> Result<Self> {
        let seqs = seqs.max(1);
        let free = quench6k_cuda::mem_info().map_or(0, |(f, _)| f);
        let chunk = std::env::var("QUENCH6K_MUSE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK).max(seqs * MAX_STEP);
        let mut ws = Workspace::with_seqs(model, chunk, seqs * MAX_STEP, seqs)?;
        let dflash = Dflash::load(model, s, seqs, &mut ws)?;
        eprintln!(
            "muse worker: workspace {:.2} GiB ({chunk}-token prefill steps); {} bytes per position, {:.0} MiB of rings per sequence (and per snapshot)",
            free.saturating_sub(quench6k_cuda::mem_info().map_or(0, |(f, _)| f)) as f64 / (1u64 << 30) as f64,
            State::position_bytes(model),
            State::ring_bytes(model) as f64 / (1u64 << 20) as f64
        );
        let cand = StepCandidates::shared("muse", model.cfg.vocab, seqs * MAX_STEP)?;
        Ok(Self { model, s, ws, cand, eos, dflash, vision, keys: Vec::new(), cache: Vec::new() })
    }
}

impl<'m> SlotEngine for Engine<'m> {
    type State = State;
    type Sampler = GpuSampler<'m>;

    fn name(&self) -> &'static str {
        "muse"
    }
    fn chunk(&self) -> usize {
        self.ws.chunk
    }
    /// Every path runs the same per-row arithmetic: any split gives the same bits (checked: QUENCH6K_SPLIT_CHECK).
    /// Pieces of more than 64 rows at multiples of 128 positions keep the calls efficient.
    fn chunk_invariant(&self) -> Option<Pieces> {
        Some(Pieces { granule: 128, min: 64 })
    }
    fn max_step(&self) -> usize {
        MAX_STEP
    }
    fn eos(&self) -> &[i32] {
        &self.eos
    }
    fn drafting(&self) -> Drafting {
        if self.dflash.is_some() {
            return Dflash::drafting();
        }
        Drafting {
            kind: Drafter::None,
            drafts: 0,
            costs: (0.012, 0.0005, 0.0),
            lookup: quench6k_cuda::variants::get("muse.lookup", 1) != 0,
        }
    }
    fn new_sampler(&self) -> Result<Self::Sampler> {
        GpuSampler::new(self.s, self.model.cfg.vocab, self.cand.clone())
    }
    fn new_state(&mut self, capacity: usize) -> Result<State> {
        let mut st = State::growable(self.model, capacity, self.s)?;
        if self.dflash.is_some() {
            st.draft = Some(DState::new()?);
        }
        Ok(st)
    }
    fn growable(&self) -> bool {
        true
    }
    fn batched(&self) -> bool {
        true
    }
    fn reserve(&mut self, st: &mut State, positions: usize) -> Result<()> {
        st.reserve(positions)
    }
    fn trim(&mut self, st: &mut State, positions: usize) {
        if let Err(e) = st.trim(positions, self.s) {
            eprintln!("muse worker: trim: {e:#}");
        }
    }
    fn device_bytes(&self, st: &State) -> usize {
        st.device_bytes() + st.draft.as_ref().map_or(0, |_| DState::bytes())
    }
    fn bytes_per_position(&self) -> usize {
        State::position_bytes(self.model)
    }
    fn plan_bytes(&self, positions: usize) -> usize {
        State::plan_bytes(self.model, positions) + if self.dflash.is_some() { DState::bytes() } else { 0 }
    }
    fn free_bytes(&self) -> usize {
        quench6k_cuda::mem_info().map_or(0, |(f, _)| f)
    }
    fn history<'a>(&self, st: &'a State) -> &'a [i32] {
        &st.history
    }
    fn pos(&self, st: &State) -> usize {
        st.pos
    }
    fn last_t(&self, st: &State) -> usize {
        st.last_t
    }
    fn images(&mut self, st: &mut State, prompt: &[i32], images: &[Arc<ImageInput>]) -> Result<()> {
        self.set_images(st, prompt, images)
    }
    fn release(&mut self, st: &mut State) {
        st.images = None;
    }
    fn variant(&self, st: &State) -> f32 {
        st.overlay_scale()
    }
    fn set_variant(&mut self, st: &mut State, scale: f32) -> Result<()> {
        ensure!(scale == 0.0 || self.model.overlay.is_some(), "no adapter is loaded");
        st.set_overlay_scale(scale, self.s)
    }
    fn prompt_images(&self) -> Vec<(usize, u64)> {
        self.keys.clone()
    }
    fn held_images(&self, st: &State) -> Vec<(usize, u64)> {
        st.image_keys.clone()
    }
    fn rewind_limit(&self) -> &'static str {
        "the sliding-window rings go back only near their end or a snapshot"
    }
    fn store_id(&self) -> Option<String> {
        Some(format!("muse-ctx1/chunk{}/dflash{}", self.ws.chunk, self.dflash.is_some()))
    }
    fn save(&mut self, st: &State) -> Result<Saved> {
        let (e, data) = st.export(self.s)?;
        Ok(Saved { snaps: e.snaps.iter().map(|sn| sn.0).collect(), images: e.image_keys.clone(), meta: serde_json::to_value(&e)?, data })
    }
    fn save_background(&mut self, st: &State) -> Result<Option<(Saved, Box<dyn CopyJob>)>> {
        let (e, pieces) = st.export_ranges()?;
        let job = quench6k_engine::context_store::Background::download(self.s, pieces)?;
        let snaps = e.snaps.iter().map(|sn| sn.0).collect();
        Ok(Some((Saved { snaps, images: e.image_keys.clone(), meta: serde_json::to_value(&e)?, data: Vec::new() }, Box::new(job))))
    }
    fn load(&mut self, st: &mut State, tokens: &[i32], meta: &serde_json::Value, data: &[u8]) -> Result<()> {
        let e: quench6k_engine::muse::forward::Exported = serde_json::from_value(meta.clone())?;
        st.import(&e, tokens, data, self.s)
    }
    fn load_ranges(&mut self, st: &mut State, tokens: &[i32], meta: &serde_json::Value) -> Result<Option<Vec<(u64, usize)>>> {
        let e: quench6k_engine::muse::forward::Exported = serde_json::from_value(meta.clone())?;
        st.import_ranges(&e, tokens, self.s).map(Some)
    }
    fn copy_in(&mut self, data: quench6k_engine::context_store::ContextData, ranges: Vec<(u64, usize)>) -> Result<Box<dyn CopyJob<()>>> {
        Ok(Box::new(quench6k_engine::context_store::Background::upload(self.s, data, ranges)?))
    }
    fn checksums(&self, st: &State, src: u64) -> Result<String> {
        let logits = quench6k_cuda::device_checksum(src, self.model.cfg.vocab * 4, self.s)?;
        let state = st.checksums(self.s)?.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x).wrapping_mul(0x100_0000_01b3));
        Ok(format!("logits {logits:016x} state {state:016x}"))
    }
    fn rewind(&mut self, st: &mut State, prompt: &[i32]) -> Result<usize> {
        // Kept until the next request's images: a restored context is rewound again.
        let keys = self.keys.clone();
        st.rewind(prompt, &keys, self.s)
    }
    fn snapshot(&mut self, st: &mut State) -> Result<()> {
        st.snapshot(self.s)
    }
    fn reset(&mut self, st: &mut State) {
        st.images = None;
        if let Err(e) = st.reset(self.s) {
            eprintln!("muse worker: reset: {e:#}");
        }
    }
    fn sync(&self) -> Result<()> {
        self.s.synchronize()
    }
    fn prefill(&mut self, st: &mut State, tokens: &[i32], last: bool) -> Result<u64> {
        if let Some(c) = &self.cand {
            // The logits are about to be overwritten.
            c.borrow_mut().invalidate();
        }
        self.forward_prompt(st, tokens)?;
        self.prefill_context(st, tokens.len())?;
        if last {
            self.model.logits(&self.ws, self.s, tokens.len() - 1, 1)?;
        }
        Ok(self.ws.logits)
    }
    fn draft(&mut self, st: &mut State, token: i32, _row: usize, room: usize) -> Result<Draft> {
        self.draft_after_prefill(st, token, room)
    }
    fn step(
        &mut self,
        states: &mut [&mut State],
        tokens: &[&[i32]],
        after: &mut After<'_, <Self::Sampler as SlotSampler>::Src>,
    ) -> Vec<Result<Option<Draft>>> {
        let started = std::time::Instant::now();
        let at: Vec<usize> = states.iter().map(|st| st.pos).collect();
        let rows: usize = tokens.iter().map(|t| t.len()).sum();
        if let Some(c) = &self.cand {
            c.borrow_mut().invalidate();
        }
        let run = self
            .model
            .step(states, &self.ws, self.s, tokens)
            .and_then(|()| self.model.logits(&self.ws, self.s, 0, rows))
            .and_then(|()| match &self.cand {
                Some(c) => c.borrow_mut().launch(self.s, self.ws.logits, rows),
                None => Ok(()),
            });
        if let Err(e) = run {
            let msg = format!("{e:#}");
            return states.iter().map(|_| Err(anyhow!("{msg}"))).collect();
        }
        // Logits sequence by sequence, row by row.
        let row_bytes = (self.model.cfg.vocab * 4) as u64;
        let mut row = 0;
        let mut out = Vec::with_capacity(states.len());
        let mut kept = Vec::with_capacity(states.len());
        for (i, st) in states.iter_mut().enumerate() {
            let src = self.ws.logits + row as u64 * row_bytes;
            let row0 = row;
            row += tokens[i].len();
            let v = after(i, src, Fed { at: at[i], started }).and_then(|v| {
                ensure!(v.keep >= 1, "a step keeps its first row");
                st.truncate(at[i] + v.keep)?;
                Ok(v)
            });
            kept.push(v.as_ref().ok().map(|v| (row0, v.keep, v.draft)));
            out.push(v.map(|_| None));
        }
        if self.dflash.is_some() {
            self.draft_round(states, &at, &kept, &mut out);
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------------------

// Drafting with the DFlash2 drafter (`--dflash`): the target's taps go into each sequence's drafter rings as its
// positions are committed (prefill chunks, the kept rows of each step); after a step, one batched drafting round
// for the sequences that go on with drafts. Under an adapter overlay the drafter drafts for the edited target.

/// A sequence's rows after a step: its first row in the step, the rows kept, and the drafts it asked for (the
/// anchor, its row and the room for drafts; see `Verdict`).
type Kept = Option<(usize, usize, Option<(i32, usize, usize)>)>;

/// The drafter and its step buffers.
pub(super) struct Dflash {
    d: df::Drafter,
    sc: df::Scratch,
}

impl Dflash {
    /// The drafter of `--dflash`, when given (the target's workspace then keeps the taps).
    fn load(model: &Model, s: &Stream, seqs: usize, ws: &mut Workspace) -> Result<Option<Self>> {
        let Some(dir) = crate::DFLASH.get().and_then(Option::as_ref) else { return Ok(None) };
        let d = df::Drafter::load(dir, model, s)?;
        let sc = df::Scratch::new(model, seqs)?;
        ws.enable_taps()?;
        eprintln!(
            "muse worker: DFlash2 drafter {:.2} GiB, buffers {:.2} GiB, {:.0} MiB per sequence",
            d.device_bytes as f64 / (1u64 << 30) as f64,
            sc.device_bytes() as f64 / (1u64 << 30) as f64,
            DState::bytes() as f64 / (1u64 << 20) as f64
        );
        Ok(Some(Self { d, sc }))
    }

    /// Up to 15 drafts per pass, each with its probability among the drafter's candidates. Costs (450 W, short
    /// context): a one-row step 11.7 ms, each further row about 0.11 ms, a pass 3.5 ms.
    fn drafting() -> Drafting {
        Drafting { kind: Drafter::Conf, drafts: df::DRAFTS, costs: df::POLICY_COSTS, lookup: false }
    }
}

impl Engine<'_> {
    /// A prefill chunk's rows (the last `rows` positions of `st`) into the drafter's rings.
    fn prefill_context(&mut self, st: &mut State, rows: usize) -> Result<()> {
        let (Some(f), Some(dst), Some(taps)) = (&self.dflash, st.draft.as_mut(), self.ws.taps) else { return Ok(()) };
        f.d.context(&f.sc, dst, self.s, taps, self.ws.chunk, 0, rows, st.pos - rows)
    }

    /// Drafts after a prompt: the anchor `token` at the state's position (its context is in the rings).
    fn draft_after_prefill(&mut self, st: &mut State, token: i32, room: usize) -> Result<Draft> {
        let empty = Draft { tokens: Vec::new(), conf: Vec::new(), secs: 0.0 };
        let Some(f) = &mut self.dflash else { return Ok(empty) };
        let Some(dst) = st.draft.as_mut() else { return Ok(empty) };
        let t = std::time::Instant::now();
        let taps = self.ws.taps.unwrap_or(0);
        let q = RoundSeq { pos: st.pos, row0: 0, c: 0, anchor: token };
        let d = f.d.round(self.model, &mut f.sc, self.s, &mut [dst], &[q], taps, self.ws.chunk)?;
        Ok(Self::take(d.tokens[0].clone(), d.conf[0].clone(), room, t.elapsed().as_secs_f64()))
    }

    fn take(mut tokens: Vec<i32>, mut conf: Vec<f32>, room: usize, secs: f64) -> Draft {
        tokens.truncate(room);
        conf.truncate(room);
        Draft { tokens, conf, secs }
    }

    /// After a step: each sequence's kept rows into its drafter rings, then one drafting round for those that
    /// asked for drafts (`kept[i]`: the sequence's first step row, rows kept, the anchor and room asked for). An
    /// error fails the sequences that asked.
    fn draft_round(&mut self, states: &mut [&mut State], at: &[usize], kept: &[Kept], out: &mut [Result<Option<Draft>>]) {
        let Some(f) = &mut self.dflash else { return };
        let Some(taps) = self.ws.taps else { return };
        let t = std::time::Instant::now();
        let mut asked = Vec::new();
        let mut rs = Vec::new();
        let mut res: Result<()> = Ok(());
        for (i, st) in states.iter_mut().enumerate() {
            let (Some((row0, keep, draft)), Some(dst)) = (kept[i], st.draft.as_mut()) else { continue };
            match draft {
                Some((anchor, _, room)) => {
                    asked.push((i, room));
                    rs.push(RoundSeq { pos: at[i], row0, c: keep, anchor });
                }
                // No drafts wanted: the kept rows still go into the rings.
                None => res = res.and_then(|()| f.d.context(&f.sc, dst, self.s, taps, self.ws.chunk, row0, keep, at[i])),
            }
        }
        if let Err(e) = res {
            let msg = format!("{e:#}");
            for o in out.iter_mut() {
                *o = Err(anyhow!("drafter context: {msg}"));
            }
            return;
        }
        if asked.is_empty() {
            return;
        }
        let mut dsts: Vec<&mut DState> = Vec::with_capacity(asked.len());
        let mut it = asked.iter().map(|a| a.0).peekable();
        for (i, st) in states.iter_mut().enumerate() {
            if it.peek() == Some(&i) {
                it.next();
                dsts.push(st.draft.as_mut().expect("drafter state"));
            }
        }
        match f.d.round(self.model, &mut f.sc, self.s, &mut dsts, &rs, taps, self.ws.chunk) {
            Ok(d) => {
                let secs = t.elapsed().as_secs_f64() / asked.len() as f64;
                for (j, &(i, room)) in asked.iter().enumerate() {
                    if out[i].is_ok() {
                        out[i] = Ok(Some(Self::take(d.tokens[j].clone(), d.conf[j].clone(), room, secs)));
                    }
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                for &(i, _) in &asked {
                    out[i] = Err(anyhow!("drafter: {msg}"));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Images: rows per request, prompt steps with image rows.

/// Image rows kept for reuse (a conversation sends its images again with every turn), at most this many bytes
/// besides the current request's.
const IMAGE_CACHE_BYTES: usize = 512 << 20;

/// A content key of an image (FNV-1a over its grid and pixel bits).
fn image_key(px: &Pixels) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    eat(&(px.gh as u64).to_le_bytes());
    eat(&(px.gw as u64).to_le_bytes());
    for v in &px.data {
        eat(&v.to_le_bytes());
    }
    h
}

impl Engine<'_> {
    /// The rows of the prompt's images on the state (the request's images in prompt order: each image's patches
    /// as [`render`] made them, `starts` its first patch's position), each image encoded alone unless cached,
    /// and their content keys for the following [`SlotEngine::rewind`].
    fn set_images(&mut self, st: &mut State, prompt: &[i32], images: &[Arc<ImageInput>]) -> Result<()> {
        st.images = None;
        self.keys.clear();
        if images.is_empty() {
            return Ok(());
        }
        let mut fresh: Vec<(u64, Embeddings)> = Vec::new();
        let mut order = Vec::with_capacity(images.len());
        for im in images {
            let [frames, gh, gw] = im.input.grid;
            ensure!(frames == 1 && im.starts.len() == 1, "image input of {frames} frames");
            let px = Pixels::from_f32(gh, gw, &im.input.pixels)?;
            let key = image_key(&px);
            self.keys.push((im.starts[0], key));
            order.push(key);
            if !self.cache.iter().chain(&fresh).any(|(k, _)| *k == key) {
                let v = self.vision.ok_or_else(|| anyhow!("this server has no vision tower (started with --no-vision)"))?;
                fresh.push((key, v.encode(self.s, &[px], None)?));
            }
        }
        let find = |k: u64| self.cache.iter().chain(&fresh).find(|(c, _)| *c == k).map(|(_, e)| e).unwrap();
        let parts: Vec<&Embeddings> = order.iter().map(|&k| find(k)).collect();
        let emb = Embeddings::concat(self.s, &parts)?;
        st.images = Some(Arc::new(mv::ImageRows::new(emb, prompt)?));
        // The cache: this request's images most recent; older ones dropped beyond the byte budget.
        let mut used: Vec<(u64, Embeddings)> = fresh;
        for &k in &order {
            if let Some(i) = self.cache.iter().position(|(c, _)| *c == k) {
                used.push(self.cache.remove(i));
            }
        }
        let mut older: usize = self.cache.iter().map(|(_, e)| e.bytes()).sum();
        while older > IMAGE_CACHE_BYTES && !self.cache.is_empty() {
            older -= self.cache.remove(0).1.bytes();
        }
        self.cache.extend(used);
        Ok(())
    }

    /// A prompt step: its patch tokens (counted from the sequence's start, the k-th taking image row k) as the
    /// engine's image ids while it runs; the history keeps the patch tokens.
    fn forward_prompt(&mut self, st: &mut State, tokens: &[i32]) -> Result<()> {
        if st.images.is_none() || !tokens.contains(&mv::IMAGE_TOKEN) {
            return self.model.forward(st, &self.ws, self.s, tokens);
        }
        let before = st.history.iter().filter(|&&t| t == mv::IMAGE_TOKEN).count();
        self.model.forward(st, &self.ws, self.s, &patch_ids(before, tokens))?;
        let n = st.history.len();
        st.history[n - tokens.len()..].copy_from_slice(tokens);
        Ok(())
    }
}

/// A prompt step's ids for the engine: its patch tokens as image rows (-1 - k for the k-th patch token of the
/// sequence; `before` patch tokens precede the step).
fn patch_ids(before: usize, tokens: &[i32]) -> Vec<i32> {
    let mut k = before as i32;
    tokens
        .iter()
        .map(|&t| {
            if t == mv::IMAGE_TOKEN {
                k += 1;
                -k
            } else {
                t
            }
        })
        .collect()
}

/// The bytes of an image part's URL (a base64 data URL; the server fetches no URLs).
pub(super) type Fetch<'a> = &'a dyn Fn(&str) -> Result<Vec<u8>, String>;

/// Whether a message content part is an image or a video.
fn is_media(part: &Json) -> bool {
    matches!(
        part.get("type").and_then(Json::as_str),
        Some("image" | "input_image" | "image_url" | "video" | "input_video" | "video_url")
    )
}

/// The media parts of the request's messages, in prompt order.
fn media_parts(body: &Json) -> Vec<&Json> {
    body.get("messages")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|m| m.get("content").and_then(Json::as_array))
        .flatten()
        .filter(|p| is_media(p))
        .collect()
}

/// Largest decoded image (pixels before the processor's resize to at most 4096 tokens).
const MAX_DECODE_PIXELS: usize = 64 << 20;

/// An image part's preprocessed patches, from its base64 data URL (`image_url` as an object with `url` or a
/// string, `input_image`'s `image_url`, or `image`).
fn image_pixels(part: &Json, vision: bool, fetch: Fetch<'_>) -> Result<Pixels, String> {
    if !vision {
        return Err("this server has no vision tower (started with --no-vision)".into());
    }
    let url = match part.get("type").and_then(Json::as_str) {
        Some("image_url" | "input_image") => part.get("image_url").and_then(|u| u.get("url").or(Some(u))).and_then(Json::as_str),
        _ => part.get("image").and_then(Json::as_str),
    }
    .ok_or("image part without a URL")?;
    let bytes = fetch(url)?;
    quench6k_engine::muse::image::preprocess(&bytes, MAX_DECODE_PIXELS).map_err(|e| format!("image: {e:#}"))
}

/// The template's prompt ids with each `<|patch|>` expanded into its image's run (`<|image_start|>`, one patch
/// token per image row, `<|image_end|>`), and one [`ImageInput`] per image: its patches (BF16 values as FP32)
/// and the position of its first patch token.
fn expand_images(ids: &[i32], pixels: Vec<Pixels>) -> Result<(Vec<i32>, Vec<Arc<ImageInput>>), String> {
    let per: Vec<usize> = pixels.iter().map(Pixels::tokens).collect();
    if pixels.is_empty() && !ids.contains(&mv::IMAGE_TOKEN) {
        return Ok((ids.to_vec(), Vec::new()));
    }
    if ids.contains(&mv::IMAGE_START) {
        return Err("image markers in the text".into());
    }
    let ids = mv::expand_prompt(ids, &per).map_err(|e| format!("{e:#}"))?;
    let starts: Vec<usize> = ids.iter().enumerate().filter(|(_, t)| **t == mv::IMAGE_START).map(|(i, _)| i + 1).collect();
    let images = pixels
        .into_iter()
        .zip(starts)
        .map(|(px, start)| {
            Arc::new(ImageInput {
                starts: vec![start],
                input: quench6k_engine::vision::VisionInput { grid: [1, px.gh, px.gw], pixels: px.to_f32() },
            })
        })
        .collect();
    Ok((ids, images))
}

/// A chat request (`body`: as sent, key order kept) rendered by the template into prompt ids, with the
/// reasoning effort (None: the template's default) and thinking off as [`crate::muse_chat::effort`]
/// maps them.
///
/// Images: the template writes one `<|patch|>` per image part; each expands into the image's run
/// ([`expand_images`], as the reference processor expands it), with one [`ImageInput`] per image from the
/// parts' bytes (`fetch`: base64 data URLs only). Video parts are refused.
pub(super) fn render(
    chat: &Chat,
    body: &Json,
    effort: Option<&str>,
    thinking_off: bool,
    vision: bool,
    fetch: Fetch<'_>,
) -> Result<(Vec<i32>, Vec<Arc<ImageInput>>), String> {
    if !matches!(body, Json::Object(_)) {
        return Err("the request must be a JSON object".into());
    }
    let media = media_parts(body);
    if media.iter().any(|p| p.get("type").and_then(Json::as_str).is_some_and(|t| t.contains("video"))) {
        return Err("video inputs are not supported for this model yet".into());
    }
    let pixels = media.iter().map(|p| image_pixels(p, vision, fetch)).collect::<Result<Vec<_>, String>>()?;
    let text = chat.render_muse(body, effort, thinking_off).map_err(|e| format!("chat template: {e:#}"))?;
    let ids = chat.encode(&text).map_err(|e| format!("{e:#}"))?;
    expand_images(&ids, pixels)
}

/// Tests need QUENCH6K_TEST_MUSE (the model directory) and the vLLM chat fixtures
/// (QUENCH6K_TEST_MUSE_CHAT, else QUENCH6K_TEST_MUSE_ORACLE/chat); skipped otherwise.
#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::Value;

    use super::super::{Seg, Segmenter, validate_calls};
    use super::*;
    use crate::chat::TextStream;
    use crate::muse_chat::tests::{chat, chat_fixtures, ids_of, read_json};

    fn json_value(v: &Json) -> Value {
        serde_json::from_str(&v.dumps()).unwrap()
    }

    /// The text of a parsed field (None and null as empty).
    fn text_of(v: Option<&Json>) -> String {
        v.and_then(Json::as_str).unwrap_or("").to_string()
    }

    /// vLLM's completions (served with its muse_glimmer reasoning and tool parsers) through the server's
    /// output path, token by token: the reasoning, content and tool calls equal vLLM's parsed message;
    /// the streamed pieces add up to the same; the tool calls pass the server's validation.
    #[test]
    fn vllm_completions_parse_alike() {
        let (Some(chat), Some(dir)) = (chat(), chat_fixtures()) else { return };
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
        files.sort();
        let (mut n, mut calls_seen) = (0, 0);
        for f in files {
            let c = read_json(&f);
            let (Some(req), Some(done), Some(msg)) = (c.get("request"), c.get("completion_token_ids"), c.get("message")) else { continue };
            let name = c.get("name").and_then(Json::as_str).unwrap_or("?").to_string();
            let tools = req.get("tools").map(json_value);
            let ids = ids_of(done);
            let mut seg = Segmenter::new(false);
            seg.muse = true;
            let mut stream = TextStream::default();
            let (mut reasoning, mut content) = (String::new(), String::new());
            for &id in &ids {
                let piece = stream.push(chat, id).unwrap();
                for s in seg.feed(&piece, &[]) {
                    match s {
                        Seg::Reasoning(t) => reasoning += &t,
                        Seg::Content(t) => content += &t,
                        _ => {}
                    }
                }
            }
            let (r, cont, calls) = crate::muse_chat::parse_output(&seg.text, tools.as_ref());
            content += &seg.tail(&cont).unwrap_or_default();
            assert_eq!(r.as_deref().unwrap_or(""), text_of(msg.get("reasoning")), "{name}: reasoning");
            assert_eq!(cont, text_of(msg.get("content")), "{name}: content");
            assert_eq!(reasoning, r.clone().unwrap_or_default(), "{name}: streamed reasoning");
            assert_eq!(content, cont, "{name}: streamed content");
            let want: Vec<&Json> = msg.get("tool_calls").and_then(Json::as_array).unwrap_or(&[]).iter().collect();
            assert_eq!(calls.len(), want.len(), "{name}: tool calls");
            for (a, b) in calls.iter().zip(&want) {
                let f = b.get("function").unwrap();
                assert_eq!(a["name"].as_str(), f.get("name").and_then(Json::as_str), "{name}");
                assert_eq!(a["arguments"].as_str(), f.get("arguments").and_then(Json::as_str), "{name}");
            }
            if let Some(t) = &tools {
                assert!(validate_calls(&seg.text, t).is_ok(), "{name}: {:?}", validate_calls(&seg.text, t));
            }
            eprintln!("{name:22} reasoning {:5} B, content {:5} B, {} calls: as vLLM", r.map_or(0, |r| r.len()), cont.len(), calls.len());
            calls_seen += calls.len();
            n += 1;
        }
        eprintln!("{n} completions parse as vLLM's ({calls_seen} tool calls)");
        assert!(n > 0);
    }

    /// Image parts expand into their images' runs at their `<|patch|>`; the step ids count patch tokens from
    /// the sequence's start; mismatches are refused.
    #[test]
    fn images_expand_and_number() {
        let px = |gh: usize, gw: usize| Pixels::from_f32(gh, gw, &vec![0.5; gh * gw * quench6k_engine::muse::image::PATCH_VALUES]).unwrap();
        let p = mv::IMAGE_TOKEN;
        let (s0, e0) = (mv::IMAGE_START, mv::IMAGE_END);
        // A 2 x 2-patch image (1 row) and a 4 x 2 one (2 rows).
        let (ids, images) = expand_images(&[7, p, 8, p, 9], vec![px(2, 2), px(4, 2)]).unwrap();
        assert_eq!(ids, [7, s0, p, e0, 8, s0, p, p, e0, 9]);
        assert_eq!(images.iter().map(|im| (im.starts[0], im.input.grid)).collect::<Vec<_>>(), [(2, [1, 2, 2]), (6, [1, 4, 2])]);
        assert!(images[1].input.pixels.iter().all(|&v| v == 0.5));
        // Text only: unchanged.
        let (ids2, im2) = expand_images(&[7, 8], Vec::new()).unwrap();
        assert!(ids2 == [7, 8] && im2.is_empty());
        // Placeholders and images must pair up; image markers in the text are refused.
        assert!(expand_images(&[7, p, 8], Vec::new()).is_err());
        assert!(expand_images(&[7, p, p], vec![px(2, 2)]).is_err());
        assert!(expand_images(&[7, 8], vec![px(2, 2)]).is_err());
        assert!(expand_images(&[s0, p, e0], vec![px(2, 2)]).is_err());
        // Step ids: the k-th patch token of the sequence is image row k, whatever the step split.
        assert_eq!(patch_ids(0, &ids), [7, s0, -1, e0, 8, s0, -2, -3, e0, 9]);
        assert_eq!(patch_ids(1, &ids[6..]), [-2, -3, e0, 9]);
        assert_eq!(patch_ids(0, &[1, 2]), [1, 2]);
        // Content keys: the grid and every pixel count.
        assert_ne!(image_key(&px(2, 4)), image_key(&px(4, 2)));
        let mut q = px(2, 2);
        let k = image_key(&q);
        q.data[17] ^= 1;
        assert_ne!(image_key(&q), k);
    }

    /// The fixture's image parts (`{"type": "image", "file": F}`) as OpenAI data-URL parts.
    fn with_data_urls(v: &Json, images: &std::path::Path) -> Json {
        use base64::Engine as _;
        match v {
            Json::Object(_) if v.get("type").and_then(Json::as_str) == Some("image") => {
                let file = v.get("file").and_then(Json::as_str).expect("image file");
                let b64 = base64::engine::general_purpose::STANDARD.encode(std::fs::read(images.join(file)).unwrap());
                Json::object(vec![("type", Json::str("image_url")), ("image_url", Json::object(vec![("url", Json::Str(format!("data:image/png;base64,{b64}")))]))])
            }
            Json::Object(o) => Json::Object(o.iter().map(|(k, x)| (k.clone(), with_data_urls(x, images))).collect()),
            Json::Array(a) => Json::Array(a.iter().map(|x| with_data_urls(x, images)).collect()),
            other => other.clone(),
        }
    }

    /// The vision fixtures through the server's render path (images as data URLs): the prompt ids vLLM's
    /// processor made (QUENCH6K_TEST_MUSE_ORACLE/vllm/<name>/chat.json) and its pixel arrays, bit for bit.
    #[test]
    fn vision_prompts_match_vllm() {
        let (Some(chat), Some(fx), Some(oracle)) = (
            chat(),
            std::env::var_os("QUENCH6K_TEST_MUSE_FIXTURES").map(PathBuf::from),
            std::env::var_os("QUENCH6K_TEST_MUSE_ORACLE").map(PathBuf::from),
        ) else {
            return;
        };
        let mut n = 0;
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&fx).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("request.json").exists()).collect();
        dirs.sort();
        for d in dirs {
            let name = d.file_name().unwrap().to_string_lossy().to_string();
            let Some(want) = std::fs::read_to_string(oracle.join("vllm").join(&name).join("chat.json")).ok() else { continue };
            let req = read_json(&d.join("request.json"));
            if !req.dumps().contains("\"image\"") {
                continue;
            }
            let body = with_data_urls(&req, &fx.join("images"));
            let want = ids_of(crate::mistral5_chat::pyjson::parse(&want).unwrap().get("prompt_ids").unwrap());
            let (e, off) = crate::muse_chat::effort(req.get("reasoning_effort").and_then(Json::as_str), None).unwrap();
            let (ids, images) = render(chat, &body, e, off, true, &super::super::fetch_image).unwrap();
            assert!(ids == want, "{name}: prompt ids differ from vLLM's");
            for (k, im) in images.iter().enumerate() {
                assert_eq!(ids[im.starts[0] - 1], mv::IMAGE_START, "{name}: image {k} start");
                let (shape, v) = mv::read_npy_f32(&oracle.join("vllm").join(&name).join(format!("image-{k}-pixel_values.npy"))).unwrap();
                let [_, gh, gw] = im.input.grid;
                assert_eq!(shape[0], gh * gw, "{name}: image {k} patches");
                assert!(v.iter().zip(&im.input.pixels).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: image {k} pixels differ");
            }
            eprintln!("{name:16} {:5} ids as vLLM's, {} images", ids.len(), images.len());
            n += 1;
        }
        assert!(n >= 4, "{n} vision fixtures");
    }

    /// Anthropic image blocks render as their OpenAI equivalents; video parts and images without a tower are
    /// refused; text requests render as before.
    #[test]
    fn anthropic_images_and_refusals() {
        let Some(chat) = chat() else { return };
        // A 40 x 30 24-bit BMP (rows bottom-up, BGR, padded to 4 bytes).
        let png = {
            let (w, h) = (40u32, 30u32);
            let row = (3 * w).next_multiple_of(4);
            let mut b = Vec::new();
            b.extend(b"BM");
            b.extend((54 + row * h).to_le_bytes());
            b.extend([0u8; 4]);
            b.extend(54u32.to_le_bytes());
            b.extend(40u32.to_le_bytes());
            b.extend(w.to_le_bytes());
            b.extend(h.to_le_bytes());
            b.extend(1u16.to_le_bytes());
            b.extend(24u16.to_le_bytes());
            b.extend([0u8; 24]);
            for y in 0..h {
                for x in 0..w {
                    b.extend([90u8, (y * 8) as u8, (x * 6) as u8]);
                }
                b.extend(std::iter::repeat_n(0u8, (row - 3 * w) as usize));
            }
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD.encode(b)
        };
        let openai = format!(
            r#"{{"messages": [{{"role": "user", "content": [{{"type": "image_url", "image_url": {{"url": "data:image/bmp;base64,{png}"}}}}, {{"type": "text", "text": "What is it?"}}]}}]}}"#
        );
        let anth: Value = serde_json::from_str(&format!(
            r#"{{"model": "m", "max_tokens": 10, "messages": [{{"role": "user", "content": [{{"type": "image", "source": {{"type": "base64", "media_type": "image/bmp", "data": "{png}"}}}}, {{"type": "text", "text": "What is it?"}}]}}]}}"#
        ))
        .unwrap();
        let raw = crate::mistral5_chat::pyjson::parse(&serde_json::to_string(&anth).unwrap()).unwrap();
        let converted = super::super::from_anthropic(&anth);
        let body = super::super::mistral5::anthropic(&converted, &raw);
        let fetch = &super::super::fetch_image;
        let a = render(chat, &body, Some("low"), false, true, fetch).unwrap();
        let o = render(chat, &crate::mistral5_chat::pyjson::parse(&openai).unwrap(), Some("low"), false, true, fetch).unwrap();
        assert!(a.0 == o.0 && a.1.len() == 1 && a.1[0].input.pixels == o.1[0].input.pixels);
        assert!(a.0.contains(&mv::IMAGE_START));
        assert!(render(chat, &crate::mistral5_chat::pyjson::parse(&openai).unwrap(), Some("low"), false, false, fetch).unwrap_err().contains("vision"));
        let video = crate::mistral5_chat::pyjson::parse(r#"{"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}}]}]}"#).unwrap();
        assert!(render(chat, &video, Some("low"), false, true, fetch).unwrap_err().contains("video"));
        let remote = crate::mistral5_chat::pyjson::parse(r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]}"#).unwrap();
        assert!(render(chat, &remote, Some("low"), false, true, fetch).is_err());
        let body = crate::mistral5_chat::pyjson::parse(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#).unwrap();
        let (ids, images) = render(chat, &body, Some("low"), false, true, fetch).unwrap();
        assert!(images.is_empty() && ids[0] == 200000);
    }
}
