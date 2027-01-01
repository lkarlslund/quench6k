//! Mistral 5 checkpoints in the server's slot scheduler ([`super::slots`]): each slot's sequence its own
//! growable [`State`] (DSA and indexer caches mapped as it grows, its GDP states, the MTP layer's caches and
//! snapshots at prompt ends), one shared [`Workspace`]. A cached prefix is reused at any position
//! ([`State::rewind`]). Steps of more than 64 rows and steps of at most 64 run on different kernels (each set's
//! rows independent of how a sequence is split): when the part left after a reused prefix is 64 rows or fewer,
//! it can differ in rounding from a cold prefill of the same prompt; both kernel sets pass the precision
//! gate. With the chunked GDP recurrence (`QUENCH6K_M5_GDP_CHUNKED=1`) a reused prefix keeps the bits only
//! when it ends at a multiple of 16 positions. The decoding sequences step together through [`Model::verify_batch`] (each
//! sequence's bits as alone) with the drafts of the checkpoint's MTP layer ([`Model::commit_batch`]: the GDP
//! states keep the accepted rows; the layer drafts greedily and states each draft's probability, drafting
//! stops once their product falls below a bound, and the scheduler's policy verifies as many as pay off).
//! Images: the vision tower encodes each image alone (cached by content), and the prompt's `[IMG]` tokens
//! take the embedding rows while it is prefilled.

use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use quench6k_cuda::Stream;
use quench6k_engine::mistral5::Model;
use quench6k_engine::mistral5::forward::{MAX_DRAFTS, State, Workspace};
use quench6k_engine::mistral5::image::Pixels;
use quench6k_engine::mistral5::vision::{Embeddings, ImageRows, Vision};
use quench6k_engine::session::ImageInput;

use super::slots::{After, CopyJob, Draft, Drafter, Drafting, Fed, GpuSampler, Pieces, Saved, Shared, SlotEngine, SlotSampler, StepCandidates};

/// Tokens per prefill call (the workspace's step size) by default (QUENCH6K_M5_CHUNK). The workspace grows
/// by about 0.65 GiB per 1024 tokens; long steps run faster with more rows (8192: +11% prefill at 8K over 2048).
const CHUNK: usize = 8192;
/// Drafts per pass by default (QUENCH6K_M5_DRAFTS).
const DRAFTS: usize = 2;
/// Drafting stops once the drafts' stated probabilities multiply below this (QUENCH6K_M5_STOP_CONF).
const STOP_CONF: f32 = crate::mistral5::STOP_CONF;
/// Image embeddings kept for reuse (a conversation sends its images again with every turn).
const IMAGE_CACHE: usize = 16;

pub(super) struct Engine<'m> {
    model: &'m Model,
    s: &'m Stream,
    vision: Option<&'m Vision>,
    ws: Workspace,
    chunk: usize,
    drafts: usize,
    stop_conf: f32,
    /// Sampling candidates of the last batched step.
    cand: Option<Shared>,
    eos: Vec<i32>,
    /// The image keys of the request being admitted ([`SlotEngine::images`] to [`SlotEngine::rewind`]).
    keys: Vec<(usize, u64)>,
    /// Embeddings of recent images by content hash, most recent last.
    cache: Vec<(u64, Embeddings)>,
}

impl<'m> Engine<'m> {
    /// `seqs`: the scheduler's slots (sequences of one batched step at most).
    /// `seqs`: the scheduler's slots (sequences of one batched step at most); `eos`: the end-of-turn token.
    pub(super) fn new(model: &'m Model, s: &'m Stream, vision: Option<&'m Vision>, context: usize, seqs: usize, eos: Vec<i32>) -> Result<Self> {
        let seqs = seqs.max(1);
        let free = quench6k_cuda::mem_info().map_or(0, |(f, _)| f);
        let drafts = if model.mtp.is_some() {
            std::env::var("QUENCH6K_M5_DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(DRAFTS).min(MAX_DRAFTS)
        } else {
            0
        };
        let stop_conf = std::env::var("QUENCH6K_M5_STOP_CONF").ok().and_then(|v| v.parse().ok()).unwrap_or(STOP_CONF);
        let rows = 1 + drafts;
        let chunk = std::env::var("QUENCH6K_M5_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK).max(seqs * rows);
        let ws = Workspace::with_seqs(model, chunk, seqs * rows, context + 8, seqs, rows.max(2))?;
        eprintln!(
            "mistral5 worker: workspace {:.2} GiB ({chunk}-token prefill steps); {} bytes per position, {:.0} MiB of recurrent state per sequence (and per snapshot); {drafts} drafts, stop at {stop_conf}",
            free.saturating_sub(quench6k_cuda::mem_info().map_or(0, |(f, _)| f)) as f64 / (1u64 << 30) as f64,
            State::position_bytes(model, drafts > 0),
            State::state_bytes(model) as f64 / (1u64 << 20) as f64
        );
        let cand = StepCandidates::shared("mistral5", model.cfg.vocab, seqs * rows)?;
        Ok(Self { model, s, vision, ws, chunk, drafts, stop_conf, cand, eos, keys: Vec::new(), cache: Vec::new() })
    }
}

/// A content key of an image (FNV-1a over its size and pixel bits).
fn image_key(px: &Pixels) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    eat(px.cols as u64);
    eat(px.rows as u64);
    for v in &px.data {
        eat(v.to_bits() as u64);
    }
    h
}

impl<'m> SlotEngine for Engine<'m> {
    type State = State;
    type Sampler = GpuSampler<'m>;

    fn name(&self) -> &'static str {
        "mistral5"
    }
    fn chunk(&self) -> usize {
        self.chunk
    }
    /// Steps of more than 64 rows (GEMV_TOKENS) take the prefill kernels, whose rows do not depend on how a
    /// sequence is split (checked with `QUENCH6K_SPLIT_CHECK`); pieces end at multiples of 128 positions
    /// (also what the chunked GDP recurrence needs to keep its bits: multiples of 16).
    fn chunk_invariant(&self) -> Option<Pieces> {
        Some(Pieces { granule: 128, min: 64 })
    }
    fn max_step(&self) -> usize {
        1 + self.drafts
    }
    fn eos(&self) -> &[i32] {
        &self.eos
    }
    fn drafting(&self) -> Drafting {
        Drafting {
            kind: if self.drafts > 0 { Drafter::Conf } else { Drafter::None },
            drafts: self.drafts,
            costs: crate::mistral5::draft_costs(self.model, self.drafts),
            lookup: false,
        }
    }
    fn new_sampler(&self) -> Result<Self::Sampler> {
        GpuSampler::new(self.s, self.model.cfg.vocab, self.cand.clone())
    }
    fn new_state(&mut self, capacity: usize) -> Result<State> {
        ensure!(capacity <= self.ws.score_cap, "a state of {capacity} positions (workspace {})", self.ws.score_cap);
        State::growable(self.model, capacity, self.drafts > 0, self.s)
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
            eprintln!("mistral5 worker: trim: {e:#}");
        }
    }
    fn device_bytes(&self, st: &State) -> usize {
        st.device_bytes()
    }
    fn bytes_per_position(&self) -> usize {
        State::position_bytes(self.model, self.drafts > 0)
    }
    fn plan_bytes(&self, positions: usize) -> usize {
        State::plan_bytes(self.model, self.drafts > 0, positions)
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
        st.images = None;
        self.keys.clear();
        if images.is_empty() {
            return Ok(());
        }
        // Each image encoded alone (its rows do not depend on the request's other images) unless cached.
        let mut fresh: Vec<(u64, Embeddings)> = Vec::new();
        let mut order = Vec::with_capacity(images.len());
        for im in images {
            let [frames, rows, cols] = im.input.grid;
            ensure!(frames == 1 && im.starts.len() == 1, "image input of {frames} frames");
            let px = Pixels { cols, rows, data: im.input.pixels.clone() };
            let key = image_key(&px);
            self.keys.push((im.starts[0], key));
            order.push(key);
            if !self.cache.iter().chain(&fresh).any(|(k, _)| *k == key) {
                let v = self.vision.ok_or_else(|| anyhow!("this server has no vision tower (started with --no-vision)"))?;
                let t = std::time::Instant::now();
                let (rows, cols) = (px.rows, px.cols);
                fresh.push((key, v.encode(self.s, &[px], None)?));
                eprintln!("mistral5 worker: image of {rows}x{cols} patches encoded in {:.2}s", t.elapsed().as_secs_f64());
            }
        }
        let find = |k: u64| self.cache.iter().chain(&fresh).find(|(c, _)| *c == k).map(|(_, e)| e).unwrap();
        let parts: Vec<&Embeddings> = order.iter().map(|&k| find(k)).collect();
        let emb = Embeddings::concat(self.s, &parts)?;
        st.images = Some(ImageRows::new(emb, prompt, self.chunk)?);
        // The cache: this request's images most recent.
        let mut used: Vec<(u64, Embeddings)> = fresh;
        for &k in &order {
            if let Some(i) = self.cache.iter().position(|(c, _)| *c == k) {
                used.push(self.cache.remove(i));
            }
        }
        self.cache.extend(used);
        let over = self.cache.len().saturating_sub(IMAGE_CACHE);
        self.cache.drain(..over);
        Ok(())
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
        "the recurrent state goes back only to snapshots"
    }
    fn store_id(&self) -> Option<String> {
        Some(format!("mistral5-ctx1/chunk{}/mtp{}/gdp{}", self.chunk, self.drafts > 0, std::env::var("QUENCH6K_M5_GDP_CHUNKED").unwrap_or_default()))
    }
    fn save(&mut self, st: &State) -> Result<Saved> {
        let (e, data) = st.export(self.s)?;
        Ok(Saved { snaps: e.snaps.clone(), images: e.image_keys.clone(), meta: serde_json::to_value(&e)?, data })
    }
    fn save_background(&mut self, st: &State) -> Result<Option<(Saved, Box<dyn CopyJob>)>> {
        let (e, pieces) = st.export_ranges()?;
        let job = quench6k_engine::context_store::Background::download(self.s, pieces)?;
        Ok(Some((Saved { snaps: e.snaps.clone(), images: e.image_keys.clone(), meta: serde_json::to_value(&e)?, data: Vec::new() }, Box::new(job))))
    }
    fn load(&mut self, st: &mut State, tokens: &[i32], meta: &serde_json::Value, data: &[u8]) -> Result<()> {
        let e: quench6k_engine::mistral5::forward::Exported = serde_json::from_value(meta.clone())?;
        st.import(&e, tokens, data, self.s)
    }
    fn load_ranges(&mut self, st: &mut State, tokens: &[i32], meta: &serde_json::Value) -> Result<Option<Vec<(u64, usize)>>> {
        let e: quench6k_engine::mistral5::forward::Exported = serde_json::from_value(meta.clone())?;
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
            eprintln!("mistral5 worker: reset: {e:#}");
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
        if std::env::var_os("QUENCH6K_M5_LOG_PREFILL").is_some() {
            eprintln!("mistral5 prefill: {} tokens at {}", tokens.len(), st.pos);
        }
        self.model.forward(st, &self.ws, self.s, tokens)?;
        if last {
            self.model.logits(&self.ws, self.s, tokens.len() - 1, 1)?;
        }
        Ok(self.ws.logits)
    }
    fn draft(&mut self, st: &mut State, token: i32, _row: usize, room: usize) -> Result<Draft> {
        // After a prefill (a plain step): the MTP layer at the prompt's last position, then the drafts.
        let t = std::time::Instant::now();
        let want = room.min(self.drafts);
        let stop = self.stop_conf;
        let d = self.model.commit_with(st, &self.ws, self.s, 0, Some(token), want, &mut |c| c.iter().product::<f32>() >= stop)?;
        Ok(Draft { tokens: d.tokens, conf: d.conf, secs: t.elapsed().as_secs_f64() })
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
        // One sequence: the single-sequence path (CUDA graphs); several: one eager batched pass.
        let fwd = if states.len() == 1 {
            self.model.verify(states[0], &self.ws, self.s, tokens[0]).and_then(|()| self.model.logits(&self.ws, self.s, 0, rows))
        } else {
            self.model.verify_batch(states, &self.ws, self.s, tokens).and_then(|()| self.model.logits_rows(&self.ws, self.s, rows))
        };
        let run = fwd.and_then(|()| match &self.cand {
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
        let mut out: Vec<Result<Option<Draft>>> = Vec::with_capacity(states.len());
        let (mut keep, mut next, mut want) = (Vec::new(), Vec::new(), Vec::new());
        for (i, fed) in tokens.iter().enumerate() {
            let src = self.ws.logits + row as u64 * row_bytes;
            row += fed.len();
            match after(i, src, Fed { at: at[i], started }) {
                Ok(v) => {
                    keep.push(v.keep);
                    match v.draft {
                        Some((tok, _, room)) if self.drafts > 0 => {
                            next.push(Some(tok));
                            want.push(room.min(self.drafts));
                        }
                        _ => {
                            next.push(None);
                            want.push(0);
                        }
                    }
                    out.push(Ok(None));
                }
                Err(e) => {
                    // The request ends; its sequence keeps the fed token.
                    keep.push(1);
                    next.push(None);
                    want.push(0);
                    out.push(Err(e));
                }
            }
        }
        // The verdicts into the GDP states, then the MTP layer catches up (one pass for every sequence) and
        // drafts for the sequences that asked; the time is shared out evenly.
        let t = std::time::Instant::now();
        let stop = self.stop_conf;
        let drafts = if states.len() == 1 {
            self.model.commit_with(states[0], &self.ws, self.s, keep[0], next[0], want[0], &mut |c| c.iter().product::<f32>() >= stop).map(|d| vec![d])
        } else {
            self.model.commit_batch(states, &self.ws, self.s, &keep, &next, &want, &mut |_, c| c.iter().product::<f32>() >= stop)
        };
        match drafts {
            Ok(drafts) => {
                let asked = want.iter().filter(|&&w| w > 0).count().max(1);
                let secs = t.elapsed().as_secs_f64() / asked as f64;
                for (i, d) in drafts.into_iter().enumerate() {
                    if want[i] > 0 && out[i].is_ok() {
                        out[i] = Ok(Some(Draft { tokens: d.tokens, conf: d.conf, secs }));
                    }
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                for o in out.iter_mut() {
                    *o = Err(anyhow!("commit: {msg}"));
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------------------
// Requests: the chat format of mistral_common (crate::mistral5_chat) over the request as sent.

use crate::chat::M5Chat;
use crate::mistral5_chat::{ChatFormat, Effort, ImageSize, Json, Request};
use serde_json::Value;

/// Largest decoded image (pixels before the model's own resize to at most 1540 px a side).
const MAX_DECODE_PIXELS: usize = 64 << 20;

/// The request's reasoning effort in the model's terms (low, high, max): none, minimal and low are low,
/// medium and high are high, xhigh and max are max. Thinking turned off (`enable_thinking: false`, or the
/// server's `--no-thinking` for requests that set nothing) is low: the model has no setting without
/// reasoning. Nothing set: the format's default (high).
pub(super) fn effort(effort: Option<&str>, thinking: Option<bool>) -> Result<Option<Effort>, String> {
    Ok(match effort {
        Some("none" | "minimal" | "low") => Some(Effort::Low),
        Some("medium" | "high") => Some(Effort::High),
        Some("xhigh" | "max") => Some(Effort::Max),
        Some(other) => return Err(format!("reasoning_effort {other:?}: use none, minimal, low, medium, high, xhigh or max")),
        None if thinking == Some(false) => Some(Effort::Low),
        None => None,
    })
}

/// A serde_json value as [`Json`] (object keys in serde_json's order: sorted).
pub(super) fn py(v: &Value) -> Json {
    match v {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Number(n) if n.is_i64() || n.is_u64() => Json::Int(n.to_string()),
        Value::Number(n) => Json::Float(n.as_f64().unwrap_or(0.0)),
        Value::String(s) => Json::Str(s.clone()),
        Value::Array(a) => Json::Array(a.iter().map(py).collect()),
        Value::Object(o) => Json::Object(o.iter().map(|(k, v)| (k.clone(), py(v))).collect()),
    }
}

fn get_mut<'a>(v: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match v {
        Json::Object(o) => o.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// The chat-completions form of an Anthropic request (`converted`, from the server's conversion) with the
/// parts whose key order reaches the prompt taken from the request as sent (`raw`): the tools' input
/// schemas and the inputs of past tool calls.
pub(super) fn anthropic(converted: &Value, raw: &Json) -> Json {
    let mut out = py(converted);
    // Tools: one per raw tool, in order.
    let schemas: Vec<Option<&Json>> = raw.get("tools").and_then(Json::as_array).unwrap_or(&[]).iter().map(|t| t.get("input_schema")).collect();
    if let Some(Json::Array(tools)) = get_mut(&mut out, "tools") {
        for (t, schema) in tools.iter_mut().zip(schemas) {
            if let (Some(f), Some(schema)) = (get_mut(t, "function"), schema)
                && let Some(p) = get_mut(f, "parameters")
            {
                *p = schema.clone();
            }
        }
    }
    // Past tool calls: the raw tool_use blocks in order, as the conversion collects them.
    let inputs: Vec<&Json> = raw
        .get("messages")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|m| m.get("content").and_then(Json::as_array))
        .flatten()
        .filter(|b| b.get("type").and_then(Json::as_str) == Some("tool_use"))
        .map(|b| b.get("input").unwrap_or(&Json::Null))
        .collect();
    let mut inputs = inputs.into_iter();
    if let Some(Json::Array(msgs)) = get_mut(&mut out, "messages") {
        for m in msgs.iter_mut() {
            if let Some(Json::Array(calls)) = get_mut(m, "tool_calls") {
                for c in calls.iter_mut() {
                    let input = inputs.next();
                    if let (Some(f), Some(input)) = (get_mut(c, "function"), input)
                        && let (Some(a), Json::Object(_)) = (get_mut(f, "arguments"), input)
                    {
                        *a = input.clone();
                    }
                }
            }
        }
    }
    out
}

/// The bytes of an image part's URL (a base64 data URL).
pub(super) type Fetch<'a> = &'a dyn Fn(&str) -> Result<Vec<u8>, String>;

/// A chat request (`body`: as sent, key order kept) rendered into prompt ids exactly as mistral_common
/// renders it, with its images preprocessed (one span each, at its first `[IMG]` token).
pub(super) fn render(m5: &M5Chat, body: &Json, effort: Option<Effort>, vision: bool, fetch: Fetch<'_>) -> Result<(Vec<i32>, Vec<Arc<ImageInput>>), String> {
    // The effort is the server's mapping; the rest of the request as sent.
    let body = match body {
        Json::Object(o) => Json::Object(o.iter().filter(|(k, _)| k != "reasoning_effort").cloned().collect()),
        _ => return Err("the request must be a JSON object".into()),
    };
    let mut pixels: Vec<Pixels> = Vec::new();
    let mut image = |part: &Json| -> Result<ImageSize> {
        anyhow::ensure!(vision, "this server has no vision tower (started with --no-vision)");
        let url = match part.get("type").and_then(Json::as_str) {
            Some("image_url") => part.get("image_url").and_then(|u| u.get("url").or(Some(u))).and_then(Json::as_str),
            _ => part.get("image").and_then(Json::as_str),
        }
        .ok_or_else(|| anyhow!("image part without a URL"))?;
        let bytes = fetch(url).map_err(|e| anyhow!("{e}"))?;
        let (width, height, px) = quench6k_engine::mistral5::image::preprocess_checked(&bytes, MAX_DECODE_PIXELS)?;
        pixels.push(px);
        Ok(ImageSize { width: width as u32, height: height as u32 })
    };
    let mut req = Request::from_openai(&body, &mut image).map_err(|e| format!("{e:#}"))?;
    if effort.is_some() {
        req.effort = effort;
    }
    let enc = ChatFormat::new(&m5.tok).and_then(|f| f.encode(&req)).map_err(|e| format!("{e:#}"))?;
    if enc.images.len() != pixels.len() {
        return Err(format!("{} image spans for {} images", enc.images.len(), pixels.len()));
    }
    let mut images = Vec::with_capacity(pixels.len());
    for (span, px) in enc.images.iter().zip(pixels) {
        if (span.cols as usize, span.rows as usize) != (px.cols, px.rows) {
            return Err(format!("image grid {}x{} in the prompt, {}x{} preprocessed", span.cols, span.rows, px.cols, px.rows));
        }
        images.push(Arc::new(ImageInput {
            starts: vec![span.start],
            input: quench6k_engine::vision::VisionInput { grid: [1, px.rows, px.cols], pixels: px.data },
        }));
    }
    Ok((enc.ids.into_iter().map(|i| i as i32).collect(), images))
}

/// Tests that need the checkpoint's tekken.json run when QUENCH6K_TEST_MISTRAL5 names the model directory;
/// QUENCH6K_TEST_MISTRAL5_FIXTURES: the stage 0 fixtures (request.json, prompt.json, images/);
/// QUENCH6K_TEST_MISTRAL5_ORACLE: the fork's oracle outputs (fork/<name>/chat.json, image-N.npy).
#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use base64::Engine as _;
    use serde_json::json;

    use super::*;
    use crate::chat::{Chat, TextStream};
    use crate::mistral5_chat::{output, pyjson};

    fn env_dir(var: &str) -> Option<PathBuf> {
        std::env::var_os(var).map(PathBuf::from)
    }

    fn chat() -> Option<Chat> {
        let dir = env_dir("QUENCH6K_TEST_MISTRAL5")?;
        let c = Chat::load(&dir, None).expect("Mistral 5 chat");
        assert!(c.m5.is_some());
        Some(c)
    }

    fn ids_of(v: &Json) -> Vec<i32> {
        v.as_array().expect("ids").iter().map(|x| match x {
            Json::Int(s) => s.parse().expect("id"),
            _ => panic!("id"),
        }).collect()
    }

    /// The fixture's image parts (`{"type": "image", "file": F}`) as OpenAI data-URL parts.
    fn with_data_urls(v: &Json, images: &Path) -> Json {
        match v {
            Json::Object(o) if v.get("type").and_then(Json::as_str) == Some("image") => {
                let file = v.get("file").and_then(Json::as_str).expect("image file");
                let _ = o;
                let b64 = base64::engine::general_purpose::STANDARD.encode(std::fs::read(images.join(file)).unwrap());
                Json::object(vec![("type", Json::str("image_url")), ("image_url", Json::object(vec![("url", Json::Str(format!("data:image/png;base64,{b64}")))]))])
            }
            Json::Object(o) => Json::Object(o.iter().map(|(k, x)| (k.clone(), with_data_urls(x, images))).collect()),
            Json::Array(a) => Json::Array(a.iter().map(|x| with_data_urls(x, images)).collect()),
            other => other.clone(),
        }
    }

    fn fixture_dirs(dir: &Path, file: &str) -> Vec<PathBuf> {
        let mut d: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.join(file).exists()).collect();
        d.sort();
        d
    }

    /// The server's render path (the request as sent, its effort through the server's mapping, images as
    /// data URLs through preprocessing) gives the prompt ids mistral_common gives for every stage 0
    /// fixture, and the pixels the fork computed.
    #[test]
    fn server_render_matches_fixtures() {
        let (Some(chat), Some(dir)) = (chat(), env_dir("QUENCH6K_TEST_MISTRAL5_FIXTURES")) else { return };
        let m5 = chat.m5.as_ref().unwrap();
        let oracle = env_dir("QUENCH6K_TEST_MISTRAL5_ORACLE");
        let mut n = 0;
        for d in fixture_dirs(&dir, "prompt.json") {
            let name = d.file_name().unwrap().to_string_lossy().to_string();
            let req = pyjson::parse(&std::fs::read_to_string(d.join("request.json")).unwrap()).unwrap();
            let body = with_data_urls(&req, &dir.join("images"));
            let want = ids_of(pyjson::parse(&std::fs::read_to_string(d.join("prompt.json")).unwrap()).unwrap().get("prompt_ids").unwrap());
            let e = effort(req.get("reasoning_effort").and_then(Json::as_str), None).unwrap();
            let (ids, images) = render(m5, &body, e, true, &super::super::fetch_image).unwrap();
            assert!(ids == want, "{name}: prompt ids differ");
            for (k, im) in images.iter().enumerate() {
                assert_eq!(ids[im.starts[0]], quench6k_engine::mistral5::vision::IMG, "{name}: image {k} start");
                if let Some(o) = &oracle {
                    let (shape, px) = quench6k_engine::mistral5::vision::read_npy(&o.join("fork").join(&name).join(format!("image-{k}.npy"))).unwrap();
                    assert_eq!(shape, vec![3, im.input.grid[1] * 28, im.input.grid[2] * 28], "{name}: image {k} size");
                    assert!(px.iter().zip(&im.input.pixels).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: image {k} pixels differ from the fork's");
                }
            }
            eprintln!("{name:16} {:7} ids match, {} images", want.len(), images.len());
            n += 1;
        }
        assert_eq!(n, 18);
    }

    /// Anthropic requests render as their chat-completions equivalents (tool schemas and call inputs in the
    /// order sent).
    #[test]
    fn anthropic_requests_render_like_openai() {
        let (Some(chat), Some(dir)) = (chat(), env_dir("QUENCH6K_TEST_MISTRAL5_FIXTURES")) else { return };
        let m5 = chat.m5.as_ref().unwrap();
        let want = ids_of(pyjson::parse(&std::fs::read_to_string(dir.join("tool-result/prompt.json")).unwrap()).unwrap().get("prompt_ids").unwrap());
        // tool-result in Anthropic form; key order of the schema and inputs as in the OpenAI fixture.
        let text = r#"{"model": "m", "max_tokens": 10, "output_config": {"effort": "low"},
          "tools": [{"name": "get_weather", "description": "Get the current weather for a city.", "input_schema": SCHEMA}],
          "messages": [
            {"role": "user", "content": "Is it warmer in Copenhagen or in Oslo right now? Use celsius."},
            {"role": "assistant", "content": [
              {"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {"city": "Copenhagen", "unit": "celsius"}},
              {"type": "tool_use", "id": "toolu_b", "name": "get_weather", "input": {"city": "Oslo", "unit": "celsius"}}]},
            {"role": "user", "content": [
              {"type": "tool_result", "tool_use_id": "toolu_a", "content": "{\"city\": \"Copenhagen\", \"temperature\": 7.5, \"unit\": \"celsius\", \"sky\": \"overcast\"}"},
              {"type": "tool_result", "tool_use_id": "toolu_b", "content": "{\"city\": \"Oslo\", \"temperature\": -2.0, \"unit\": \"celsius\", \"sky\": \"light snow\"}"}]}]}"#;
        let fx = pyjson::parse(&std::fs::read_to_string(dir.join("tool-result/request.json")).unwrap()).unwrap();
        let schema = fx.get("tools").unwrap().as_array().unwrap()[0].get("function").unwrap().get("parameters").unwrap().dumps();
        let text = text.replace("SCHEMA", &schema);
        let raw = pyjson::parse(&text).unwrap();
        let req: Value = serde_json::from_str(&text).unwrap();
        let converted = super::super::from_anthropic(&req);
        let body = anthropic(&converted, &raw);
        let kw = converted.get("chat_template_kwargs").unwrap();
        let e = effort(kw.get("reasoning_effort").and_then(Value::as_str), kw.get("enable_thinking").and_then(Value::as_bool)).unwrap();
        let (ids, _) = render(m5, &body, e, true, &super::super::fetch_image).unwrap();
        assert!(ids == want, "Anthropic tool-result renders differently");
        // Without the raw order (serde_json sorts keys) the schema renders differently: the patch matters.
        let (sorted, _) = render(m5, &py(&converted), e, true, &super::super::fetch_image).unwrap();
        assert!(sorted != want);
    }

    #[test]
    fn efforts_map() {
        assert_eq!(effort(Some("none"), None), Ok(Some(Effort::Low)));
        assert_eq!(effort(Some("minimal"), None), Ok(Some(Effort::Low)));
        assert_eq!(effort(Some("medium"), None), Ok(Some(Effort::High)));
        assert_eq!(effort(Some("xhigh"), None), Ok(Some(Effort::Max)));
        assert_eq!(effort(Some("max"), Some(false)), Ok(Some(Effort::Max)));
        assert_eq!(effort(None, Some(false)), Ok(Some(Effort::Low)));
        assert_eq!(effort(None, None), Ok(None));
        assert!(effort(Some("huge"), None).is_err());
    }

    /// The fork's completions through the server's output path (streamed token by token, then parsed):
    /// the reasoning, content and tool calls mistral_common's parser finds.
    #[test]
    fn oracle_outputs_through_the_server_path() {
        let (Some(chat), Some(dir)) = (chat(), env_dir("QUENCH6K_TEST_MISTRAL5_ORACLE")) else { return };
        let m5 = chat.m5.as_ref().unwrap();
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]}}}]);
        let mut n = 0;
        for d in fixture_dirs(&dir.join("fork"), "chat.json") {
            let c = pyjson::parse(&std::fs::read_to_string(d.join("chat.json")).unwrap()).unwrap();
            let ids = ids_of(c.get("completion_ids").unwrap());
            let mut stream = TextStream::default();
            let mut text = String::new();
            for &id in &ids {
                text += &stream.push(&chat, id).unwrap();
            }
            assert_eq!(text, chat.decode(&ids, true).unwrap());
            // Continuing after a prefix (a tool-call retry) gives the same text.
            let half = ids.len() / 2;
            let mut rest = String::new();
            let mut s2 = TextStream::after(&chat, &ids[..half]).unwrap();
            for &id in &ids[half..] {
                rest += &s2.push(&chat, id).unwrap();
            }
            assert_eq!(chat.decode(&ids[..half], true).unwrap() + &rest, text);
            let u: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
            let want = output::parse(&m5.tok, &u, Some(vec!["get_weather".into()]), 0).unwrap();
            let (reasoning, content, calls) = super::super::parse_output(&text, false, Some(&tools));
            assert_eq!(reasoning.as_deref().map(str::trim), want.reasoning.as_deref().map(str::trim), "{}", d.display());
            assert_eq!(content.trim(), want.content.trim(), "{}", d.display());
            if want.finished {
                assert_eq!(calls.len(), want.calls.len(), "{}", d.display());
                for (a, b) in calls.iter().zip(&want.calls) {
                    assert_eq!(a["function"]["name"], b.name.as_str());
                    assert_eq!(a["function"]["arguments"], b.arguments.as_str(), "{}", d.display());
                }
                assert!(super::super::validate_calls(text.split("</think>").last().unwrap(), &tools).is_ok(), "{}", d.display());
            }
            eprintln!("{:16} {} calls", d.file_name().unwrap().to_string_lossy(), calls.len());
            n += 1;
        }
        assert_eq!(n, 18);
    }
}
