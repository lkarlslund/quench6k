//! Muse Glimmer 1.5 in the server's slot scheduler ([`super::slots`]): each slot's sequence its own growable
//! [`State`] (global-layer caches mapped as it grows, sliding-layer rings, snapshots at prompt ends), one shared
//! [`Workspace`]. A cached prefix is reused at any position ([`State::rewind`]); the forward pass's rows do not
//! depend on how a sequence is split into steps or batched, so prefill is canonical in any chunks. The decoding
//! sequences step together through [`Model::step`] with the drafts of the DFlash2 drafter when one is given
//! (`--dflash`, [`Dflash`]), else prompt-lookup drafts. Requests are rendered by the checkpoint's chat template
//! over the request as sent ([`render`]; the format and its output parsing are in [`crate::muse_chat`]).

use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use quench6k_cuda::Stream;
use quench6k_engine::muse::Model;
use quench6k_engine::muse::dflash::{self as df, DState, RoundSeq};
use quench6k_engine::muse::forward::{MAX_STEP, State, Workspace};
use quench6k_engine::session::ImageInput;

use super::slots::{After, Draft, Drafter, Drafting, Fed, GpuSampler, Shared, SlotEngine, SlotSampler, StepCandidates};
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
}

impl<'m> Engine<'m> {
    /// `seqs`: the scheduler's slots (sequences of one batched step at most); `eos`: the stop tokens.
    pub(super) fn new(model: &'m Model, s: &'m Stream, seqs: usize, eos: Vec<i32>) -> Result<Self> {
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
        Ok(Self { model, s, ws, cand, eos, dflash })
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
    fn rewind(&mut self, st: &mut State, prompt: &[i32]) -> Result<usize> {
        // Text only so far: no image keys (the vision stage passes the prompt's images here).
        st.rewind(prompt, &[], self.s)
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
        self.model.forward(st, &self.ws, self.s, tokens)?;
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
        Drafting { kind: Drafter::Conf, drafts: df::DRAFTS, costs: (0.0117, 0.00011, 0.0035), lookup: false }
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
    fn draft_round(&mut self, states: &mut [&mut State], at: &[usize], kept: &[Option<(usize, usize, Option<(i32, usize, usize)>)>], out: &mut [Result<Option<Draft>>]) {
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

/// A chat request (`body`: as sent, key order kept) rendered by the template into prompt ids, with the
/// reasoning effort (None: the template's default) and thinking off as [`crate::muse_chat::effort`]
/// maps them.
///
/// Images: the template writes one `<|patch|>` per image part; the vision stage expands each into the
/// image's rows (`<|image_start|>`, patch tokens, `<|image_end|>`) and returns one [`ImageInput`] per
/// image here, from the parts' bytes (`fetch`). Until then a request with image or video parts fails.
pub(super) fn render(
    chat: &Chat,
    body: &Json,
    effort: Option<&str>,
    thinking_off: bool,
    _vision: bool,
    _fetch: Fetch<'_>,
) -> Result<(Vec<i32>, Vec<Arc<ImageInput>>), String> {
    if !matches!(body, Json::Object(_)) {
        return Err("the request must be a JSON object".into());
    }
    if !media_parts(body).is_empty() {
        return Err("image and video inputs are not supported for this model yet".into());
    }
    let text = chat.render_muse(body, effort, thinking_off).map_err(|e| format!("chat template: {e:#}"))?;
    let ids = chat.encode(&text).map_err(|e| format!("{e:#}"))?;
    Ok((ids, Vec::new()))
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

    /// Image parts are refused until the vision stage; text requests render.
    #[test]
    fn media_refused_for_now() {
        let Some(chat) = chat() else { return };
        let fetch = |_: &str| -> Result<Vec<u8>, String> { Err("no".into()) };
        let body = crate::mistral5_chat::pyjson::parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}, {"type": "text", "text": "What is it?"}]}]}"#,
        )
        .unwrap();
        assert!(render(chat, &body, Some("low"), false, true, &fetch).unwrap_err().contains("not supported"));
        let body = crate::mistral5_chat::pyjson::parse(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#).unwrap();
        let (ids, images) = render(chat, &body, Some("low"), false, true, &fetch).unwrap();
        assert!(images.is_empty() && ids[0] == 200000);
    }
}
