//! Speculative decoding of Muse Glimmer 1.5 with its DFlash2 drafter: `muse spec-check` (greedy output with
//! drafts equals greedy output without, per fixture alone and all fixtures batched; acceptance against vLLM's
//! DFlash run of the same prompt), `muse draft-dump` (the drafter's inputs and outputs for the FP32 reference,
//! tools/ref/muse_dflash_ref.py).

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use quench6k_cuda::Stream;
use quench6k_engine::muse::Model;
use quench6k_engine::muse::dflash::{self as df, DState, Drafter, RoundSeq, Scratch};
use quench6k_engine::muse::forward::{MAX_STEP, State, TAP_LAYERS, Workspace};
use quench6k_engine::hy4::policy::DraftPolicy;
use quench6k_engine::muse::vision as mv;

/// How many of a round's drafts are verified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Width {
    /// A fixed number (1 ..= 15).
    Fixed(usize),
    /// The drafts while the product of their stated probabilities stays at or above p (at least one).
    Cutoff(f32),
    /// The server's choice ([`DraftPolicy::drafts_conf`]: the count with the most expected tokens per second,
    /// from the stated probabilities as calibrated so far and the timed steps), the drafter run every round.
    Policy,
}

impl Width {
    pub fn parse(s: &str) -> Result<Self> {
        if s == "policy" {
            return Ok(Width::Policy);
        }
        if let Some(p) = s.strip_prefix('p') {
            let p: f32 = p.parse().with_context(|| format!("width {s:?}"))?;
            ensure!((0.0..=1.0).contains(&p), "cutoff {p} outside 0..1");
            return Ok(Width::Cutoff(p));
        }
        let w: usize = s.parse().with_context(|| format!("width {s:?}: a count 1..15, p<cutoff> or policy"))?;
        ensure!((1..=df::DRAFTS).contains(&w), "width {w} outside 1..{}", df::DRAFTS);
        Ok(Width::Fixed(w))
    }

    pub fn name(&self) -> String {
        match self {
            Width::Fixed(w) => w.to_string(),
            Width::Cutoff(p) => format!("p{p}"),
            Width::Policy => "policy".into(),
        }
    }

    /// Drafts to verify given their stated probabilities (`policy`: the sequence's draft policy).
    pub fn pick(&self, conf: &[f32], policy: &DraftPolicy) -> usize {
        match *self {
            Width::Fixed(w) => w.min(conf.len()),
            Width::Policy => policy.drafts_conf(conf),
            Width::Cutoff(p) => {
                let mut prod = 1.0f32;
                let mut n = 0;
                for &c in conf {
                    prod *= c;
                    if prod < p {
                        break;
                    }
                    n += 1;
                }
                n.max(1)
            }
        }
    }
}

/// One sequence's speculative decoding: the target state, the drafter state, the pending anchor and the context
/// rows its last verification left in the tap buffer.
pub struct SpecSeq {
    pub st: State,
    pub dst: DState,
    pub anchor: i32,
    pub c: usize,
    pub row0: usize,
    pub out: Vec<i32>,
    pub rounds: usize,
    pub accepted: usize,
    pub done: bool,
    /// Rounds whose draft k was accepted (k < 15).
    pub per_pos: [usize; df::DRAFTS],
    /// For `Width::Policy`.
    pub policy: DraftPolicy,
}

/// A new sequence's draft policy, with the server's priors.
pub fn new_policy() -> DraftPolicy {
    let (step, row, draft) = df::POLICY_COSTS;
    DraftPolicy::new(df::DRAFTS, step, row, draft)
}

/// Prefills `ids` (image rows as negative ids) with the drafter's context from the last RING positions; returns
/// the greedy token after the prompt.
pub fn prefill(m: &Model, d: Option<(&Drafter, &Scratch, &mut DState)>, ws: &Workspace, s: &Stream, st: &mut State, ids: &[i32], chunk: usize) -> Result<i32> {
    let mut at = 0;
    let mut last = 0;
    let keep_from = ids.len().saturating_sub(df::RING);
    let mut d = d;
    while at < ids.len() {
        let c = chunk.min(ws.chunk).min(ids.len() - at);
        m.forward(st, ws, s, &ids[at..at + c])?;
        if let Some((dr, sc, dst)) = d.as_mut()
            && at + c > keep_from
        {
            let r0 = keep_from.saturating_sub(at);
            dr.context(sc, dst, s, ws.taps.context("taps off")?, ws.chunk, r0, c - r0, at + r0)?;
        }
        at += c;
        last = c - 1;
    }
    m.logits(ws, s, last, 1)?;
    Ok(m.argmax(ws, s, 1)?[0])
}

/// A drafting round and a verification step for every sequence not done (batched), greedy: each keeps its
/// drafts up to the first that differs from the target's argmax, then the target's token.
#[allow(clippy::too_many_arguments)]
pub fn round(m: &Model, d: &Drafter, sc: &mut Scratch, ws: &Workspace, s: &Stream, seqs: &mut [&mut SpecSeq], width: Width, n: usize, stop: &[i32]) -> Result<(f64, f64)> {
    let t0 = Instant::now();
    let live: Vec<usize> = (0..seqs.len()).filter(|&i| !seqs[i].done).collect();
    if live.is_empty() {
        return Ok((0.0, 0.0));
    }
    let taps = ws.taps.context("taps off")?;
    let rs: Vec<RoundSeq> = live
        .iter()
        .map(|&i| RoundSeq { pos: seqs[i].st.pos - seqs[i].c, row0: seqs[i].row0, c: seqs[i].c, anchor: seqs[i].anchor })
        .collect();
    let drafts = {
        let mut dsts: Vec<&mut DState> = Vec::with_capacity(live.len());
        for (i, q) in seqs.iter_mut().enumerate() {
            if live.contains(&i) {
                dsts.push(&mut q.dst);
            }
        }
        d.round(m, sc, s, &mut dsts, &rs, taps, ws.chunk)?
    };
    let t1 = Instant::now();
    let mut toks: Vec<Vec<i32>> = Vec::with_capacity(live.len());
    for (j, &i) in live.iter().enumerate() {
        let q = &seqs[i];
        let room = n.saturating_sub(q.out.len()).max(1);
        let w = width.pick(&drafts.conf[j], &q.policy).min(room - 1).min(MAX_STEP - 1);
        let mut t = vec![q.anchor];
        t.extend_from_slice(&drafts.tokens[j][..w]);
        toks.push(t);
    }
    let at: Vec<usize> = live.iter().map(|&i| seqs[i].st.pos).collect();
    let rows: usize = toks.iter().map(|t| t.len()).sum();
    {
        let mut sts: Vec<&mut State> = Vec::with_capacity(live.len());
        for (i, q) in seqs.iter_mut().enumerate() {
            if live.contains(&i) {
                sts.push(&mut q.st);
            }
        }
        let refs: Vec<&[i32]> = toks.iter().map(|t| t.as_slice()).collect();
        m.step(&mut sts, ws, s, &refs)?;
    }
    m.logits(ws, s, 0, rows)?;
    let am = m.argmax(ws, s, rows)?;
    let mut row0 = 0;
    for (j, &i) in live.iter().enumerate() {
        let t = &toks[j];
        let w = t.len() - 1;
        let g = &am[row0..row0 + t.len()];
        let mut a = 0;
        while a < w && t[a + 1] == g[a] {
            a += 1;
        }
        let q = &mut *seqs[i];
        q.st.truncate(at[j] + a + 1)?;
        if width == Width::Policy {
            q.policy.update_conf(&drafts.conf[j], w, a, t1.elapsed().as_secs_f64(), Some((t1 - t0).as_secs_f64()));
        }
        q.rounds += 1;
        q.accepted += a;
        for k in 0..a {
            q.per_pos[k] += 1;
        }
        for &x in t[1..=a].iter().chain(std::iter::once(&g[a])) {
            if !q.done {
                q.out.push(x);
                q.done = stop.contains(&x) || q.out.len() >= n;
            }
        }
        q.anchor = g[a];
        q.c = a + 1;
        q.row0 = row0;
        row0 += t.len();
    }
    Ok(((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64()))
}

/// A fixture's prompt (vLLM's DFlash run's when there is one), its completion length there, and vLLM's tokens per
/// verification (greedy, sampled).
struct Case {
    name: String,
    prompt: Vec<i32>,
    n_vllm: Option<usize>,
    acc_vllm: Option<(f64, f64)>,
    vllm_pos: Option<Vec<usize>>,
    vllm_rounds: usize,
    images: Option<std::sync::Arc<mv::ImageRows>>,
}

fn vllm_acc(path: &Path) -> Option<f64> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    let sm = &v["spec_metrics"];
    let drafts = sm["vllm:spec_decode_num_drafts"].as_f64()?;
    let acc = sm["vllm:spec_decode_num_accepted_tokens"].as_f64()?;
    Some(1.0 + acc / drafts)
}

fn case(f: &Path, images: Option<std::sync::Arc<mv::ImageRows>>) -> Result<Case> {
    let name = f.file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
    let dflash = f.join("chat-dflash.json");
    let (prompt, n_vllm) = if dflash.exists() {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&dflash)?)?;
        let p: Vec<i32> = serde_json::from_value(v["prompt_ids"].clone()).context("chat-dflash.json prompt_ids")?;
        let n = v["completion_ids"].as_array().map(|a| a.len());
        (p, n)
    } else {
        (super::muse::prompt_of(f)?, None)
    };
    let acc_vllm = vllm_acc(&dflash).zip(vllm_acc(&f.join("chat-dflash-sampled.json")));
    let mut vllm_pos = None;
    let mut vllm_rounds = 0;
    if let Ok(b) = std::fs::read(&dflash) {
        let v: serde_json::Value = serde_json::from_slice(&b)?;
        let sm = &v["spec_metrics"];
        vllm_rounds = sm["vllm:spec_decode_num_drafts"].as_f64().unwrap_or(0.0) as usize;
        vllm_pos = (0..df::DRAFTS)
            .map(|k| sm[format!("vllm:spec_decode_num_accepted_tokens_per_pos[{k}]")].as_f64().map(|x| x as usize))
            .collect();
    }
    Ok(Case { name, prompt, n_vllm, acc_vllm, vllm_pos, vllm_rounds, images })
}

/// Greedy decoding without drafts: the prefill's token and n - 1 more (until a stop token).
#[allow(clippy::too_many_arguments)]
fn plain(m: &Model, ws: &Workspace, s: &Stream, st: &mut State, ids: &[i32], chunk: usize, n: usize, stop: &[i32]) -> Result<(Vec<i32>, f64)> {
    let mut next = prefill(m, None, ws, s, st, ids, chunk)?;
    s.synchronize()?;
    let t0 = Instant::now();
    let mut out = vec![next];
    while out.len() < n && !stop.contains(&next) {
        m.step(&mut [&mut *st], ws, s, &[&[next]])?;
        m.logits(ws, s, 0, 1)?;
        next = m.argmax(ws, s, 1)?[0];
        out.push(next);
    }
    Ok((out, t0.elapsed().as_secs_f64()))
}

#[allow(clippy::too_many_arguments)]
pub fn spec_check(
    model_dir: &Path,
    drafter_dir: &Path,
    fixtures: &[std::path::PathBuf],
    n: usize,
    widths: &[Width],
    chunk: usize,
    batch: bool,
    mlp: Option<&str>,
    adapter: Option<&Path>,
) -> Result<()> {
    let (m, s) = super::muse::load_with(model_dir, mlp, None, adapter)?;
    // With an overlay: the even fixtures adapted, the odd ones base (mixed in batched steps).
    let scale_all = super::muse::overlay_scale(&m);
    let scale_of = |i: usize| if i.is_multiple_of(2) { scale_all } else { 0.0 };
    let d = Drafter::load(drafter_dir, &m, &s)?;
    let seqs = if batch { fixtures.len().max(1) } else { 1 };
    let mut ws = Workspace::with_seqs(&m, chunk.max(seqs * MAX_STEP), seqs * MAX_STEP, seqs)?;
    ws.enable_taps()?;
    let mut sc = Scratch::new(&m, seqs)?;
    let stop = m.cfg.stop.clone();
    let mut vision = None;
    let mut cases = Vec::new();
    for f in fixtures {
        let mut c = case(f, None)?;
        c.images = super::muse::fixture_images(model_dir, &s, f, &super::muse::ImageArgs::default(), &mut vision, &c.prompt)?;
        cases.push(c);
    }
    drop(vision);
    let ids_of = |c: &Case| -> Vec<i32> {
        match &c.images {
            Some(r) => r.tokens(&c.prompt, 0),
            None => c.prompt.clone(),
        }
    };
    let n_of = |c: &Case| if n > 0 { n } else { c.n_vllm.unwrap_or(256) };
    let mut ok = true;
    println!("{}", super::muse::gpu_line());
    // Plain greedy decoding, each fixture alone.
    let mut plains = Vec::new();
    for (ci, c) in cases.iter().enumerate() {
        let mut st = State::new(&m, c.prompt.len() + n_of(c) + 2 * MAX_STEP, &s)?;
        st.set_overlay_scale(scale_of(ci), &s)?;
        st.images = c.images.clone().map(|r| r as std::sync::Arc<dyn quench6k_engine::muse::forward::ImageRows>);
        let (out, secs) = plain(&m, &ws, &s, &mut st, &ids_of(c), chunk, n_of(c), &stop)?;
        println!("{:22} plain: {} tokens, {:.1} tok/s, overlay scale {}", c.name, out.len(), (out.len() - 1) as f64 / secs, scale_of(ci));
        plains.push(out);
    }
    for &width in widths {
        // Each fixture alone.
        let (mut tot_r, mut tot_t) = (0usize, 0usize);
        for (ci, (c, want)) in cases.iter().zip(&plains).enumerate() {
            let nn = n_of(c);
            let mut q = SpecSeq {
                st: State::new(&m, c.prompt.len() + nn + 2 * MAX_STEP, &s)?,
                dst: DState::new()?,
                anchor: 0,
                c: 0,
                row0: 0,
                out: Vec::new(),
                rounds: 0,
                accepted: 0,
                done: false,
                per_pos: [0; df::DRAFTS],
                policy: new_policy(),
            };
            q.st.set_overlay_scale(scale_of(ci), &s)?;
            q.st.images = c.images.clone().map(|r| r as std::sync::Arc<dyn quench6k_engine::muse::forward::ImageRows>);
            q.anchor = prefill(&m, Some((&d, &sc, &mut q.dst)), &ws, &s, &mut q.st, &ids_of(c), chunk)?;
            q.out.push(q.anchor);
            q.done = stop.contains(&q.anchor) || nn <= 1;
            s.synchronize()?;
            let t0 = Instant::now();
            let (mut td, mut tv) = (0.0, 0.0);
            while !q.done {
                let (a, b) = round(&m, &d, &mut sc, &ws, &s, &mut [&mut q], width, nn, &stop)?;
                td += a;
                tv += b;
            }
            let secs = t0.elapsed().as_secs_f64();
            let same = q.out == *want;
            ok &= same;
            let tpr = (q.out.len() - 1) as f64 / q.rounds.max(1) as f64;
            tot_r += q.rounds;
            tot_t += q.out.len() - 1;
            println!(
                "{:22} width {:5}: {} ({} tokens, {} rounds, {:.2} tokens per round; vLLM 15 drafts {}), {:.1} tok/s",
                c.name,
                width.name(),
                if same { "identical" } else { "DIFFERENT" },
                q.out.len(),
                q.rounds,
                tpr,
                c.acc_vllm.map_or("-".into(), |(g, sm)| format!("{g:.2} greedy, {sm:.2} sampled")),
                (q.out.len() - 1) as f64 / secs
            );
            println!(
                "  per round: draft {:.2} ms, verify {:.2} ms; accepted per draft position {:?}{}",
                td * 1e3 / q.rounds.max(1) as f64,
                tv * 1e3 / q.rounds.max(1) as f64,
                q.per_pos,
                c.vllm_pos.as_ref().map_or(String::new(), |v| format!(" (vLLM {v:?} of {} rounds)", c.vllm_rounds))
            );
            if !same {
                let i = q.out.iter().zip(want).position(|(a, b)| a != b).unwrap_or(q.out.len().min(want.len()));
                println!("  first difference at token {i} (plain {:?}, drafted {:?})", want.get(i), q.out.get(i));
            }
        }
        println!("width {}: {:.2} tokens per round over all fixtures", width.name(), tot_t as f64 / tot_r.max(1) as f64);
        if !batch || cases.len() < 2 {
            continue;
        }
        // All fixtures in batched rounds.
        let mut qs = Vec::new();
        for (ci, c) in cases.iter().enumerate() {
            let nn = n_of(c);
            let mut q = SpecSeq {
                st: State::new(&m, c.prompt.len() + nn + 2 * MAX_STEP, &s)?,
                dst: DState::new()?,
                anchor: 0,
                c: 0,
                row0: 0,
                out: Vec::new(),
                rounds: 0,
                accepted: 0,
                done: false,
                per_pos: [0; df::DRAFTS],
                policy: new_policy(),
            };
            q.st.set_overlay_scale(scale_of(ci), &s)?;
            q.st.images = c.images.clone().map(|r| r as std::sync::Arc<dyn quench6k_engine::muse::forward::ImageRows>);
            q.anchor = prefill(&m, Some((&d, &sc, &mut q.dst)), &ws, &s, &mut q.st, &ids_of(c), chunk)?;
            q.out.push(q.anchor);
            q.done = stop.contains(&q.anchor) || nn <= 1;
            qs.push(q);
        }
        s.synchronize()?;
        let t0 = Instant::now();
        let mut steps = 0;
        while qs.iter().any(|q| !q.done) {
            let mut refs: Vec<&mut SpecSeq> = qs.iter_mut().collect();
            round(&m, &d, &mut sc, &ws, &s, &mut refs, width, usize::MAX, &stop)?;
            steps += 1;
            // Each sequence stops at its own length.
            for (q, c) in qs.iter_mut().zip(&cases) {
                let nn = n_of(c);
                if q.out.len() >= nn {
                    q.out.truncate(nn);
                    q.done = true;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let total: usize = qs.iter().map(|q| q.out.len() - 1).sum();
        let mut same_all = true;
        for ((q, want), c) in qs.iter().zip(&plains).zip(&cases) {
            if q.out != *want {
                same_all = false;
                let i = q.out.iter().zip(want).position(|(a, b)| a != b).unwrap_or(q.out.len().min(want.len()));
                println!("  batched {}: DIFFERENT at token {i}", c.name);
            }
        }
        ok &= same_all;
        println!(
            "batched width {}: {} sequences, {} steps, {}: {:.1} tok/s together",
            width.name(),
            qs.len(),
            steps,
            if same_all { "all identical to plain greedy" } else { "DIFFERENCES" },
            total as f64 / secs
        );
    }
    println!(
        "{}",
        if ok { "spec-check: drafted greedy output identical to plain greedy on every fixture" } else { "spec-check: DIFFERENCES" }
    );
    ensure!(ok, "spec-check found differences");
    Ok(())
}

/// The drafter's inputs and outputs at cut points of fixtures' sequences (prompt end, then every `step` tokens of
/// the stored completion, `cuts` in all): per fixture `taps.bin` (BF16 [positions, 5, 6656] from position
/// `pos_lo`, the context the drafter reads) and `drafts.json` (per cut: position, anchor, drafts, their
/// probabilities, each block row's top-16 ids and logits and the selector's hidden projection).
pub fn draft_dump(model_dir: &Path, drafter_dir: &Path, fixtures: &[std::path::PathBuf], out: &Path, cuts: usize, step: usize, chunk: usize) -> Result<()> {
    let (m, s) = super::muse::load(model_dir, None, None)?;
    let d = Drafter::load(drafter_dir, &m, &s)?;
    let mut ws = Workspace::new(&m, chunk, MAX_STEP)?;
    ws.enable_taps()?;
    let mut sc = Scratch::new(&m, 1)?;
    let taps_dev = ws.taps.context("taps")?;
    const D: usize = quench6k_engine::muse::D;
    for f in fixtures {
        let name = f.file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
        let (tokens, pl) = super::muse::sequence(f)?;
        ensure!(!tokens.contains(&mv::IMAGE_TOKEN), "{name}: image fixtures are not supported here");
        let points: Vec<usize> = (0..cuts).map(|i| pl + i * step).filter(|&p| p < tokens.len()).collect();
        ensure!(!points.is_empty(), "{name}: no cut points");
        let hi = *points.last().unwrap();
        let lo = points[0].saturating_sub(df::RING);
        // Prefill tokens[..hi], keeping the taps of positions lo..hi on the host ([position][tap][D]).
        let mut st = State::new(&m, hi + MAX_STEP, &s)?;
        let mut host = vec![0f32; (hi - lo) * TAP_LAYERS.len() * D];
        let mut at = 0;
        while at < hi {
            let c = chunk.min(hi - at);
            m.forward(&mut st, &ws, &s, &tokens[at..at + c])?;
            for (j, _) in TAP_LAYERS.iter().enumerate() {
                let r0 = lo.saturating_sub(at).min(c);
                if r0 == c {
                    continue;
                }
                let v = s.download::<f32>(taps_dev + ((j * ws.chunk + r0) * D * 4) as u64, (c - r0) * D)?;
                for (r, row) in v.chunks(D).enumerate() {
                    let p = at + r0 + r - lo;
                    host[(p * TAP_LAYERS.len() + j) * D..][..D].copy_from_slice(row);
                }
            }
            at += c;
        }
        let dir = out.join(&name);
        std::fs::create_dir_all(&dir)?;
        let bf: Vec<u8> = host.iter().flat_map(|&x| quench6k_cuda::bf16::from_f32(x).to_le_bytes()).collect();
        std::fs::write(dir.join("taps.bin"), bf)?;
        // Per cut: a fresh drafter state given the taps of the last RING positions (as BF16 values in FP32, the
        // values the drafter reads), then one round from the cut's token.
        let mut cuts_json = Vec::new();
        let buf = quench6k_cuda::DeviceBuffer::new(TAP_LAYERS.len() * df::RING * D * 4)?;
        for &p in &points {
            let p0 = p.saturating_sub(df::RING);
            let rows = p - p0;
            let mut t = vec![0f32; TAP_LAYERS.len() * df::RING * D];
            for r in 0..rows {
                for j in 0..TAP_LAYERS.len() {
                    let src = &host[((p0 + r - lo) * TAP_LAYERS.len() + j) * D..][..D];
                    t[(j * df::RING + r) * D..][..D].copy_from_slice(src);
                }
            }
            s.upload_to(buf.addr(), &t)?;
            let mut dst = DState::new()?;
            d.context(&sc, &mut dst, &s, buf.addr(), df::RING, 0, rows, p0)?;
            let anchor = tokens[p];
            let dr = d.round(&m, &mut sc, &s, &mut [&mut dst], &[RoundSeq { pos: p, row0: 0, c: 0, anchor }], buf.addr(), df::RING)?;
            let (ids, vals, hp) = d.last_candidates(&sc, &s)?;
            cuts_json.push(serde_json::json!({
                "pos": p, "anchor": anchor, "drafts": dr.tokens[0], "conf": dr.conf[0],
                "ids": ids, "vals": vals, "hp": hp,
                "target_next": tokens.get(p + 1..(p + 1 + df::DRAFTS).min(tokens.len())),
            }));
            println!("{name} cut {p}: drafts {:?}", dr.tokens[0]);
        }
        std::fs::write(
            dir.join("drafts.json"),
            serde_json::to_vec(&serde_json::json!({"pos_lo": lo, "positions": hi - lo, "mask": d.mask, "cuts": cuts_json}))?,
        )?;
    }
    Ok(())
}

/// Tokens of a filler source: a fixture's chat-dflash.json / chat.json prompt, or its sequence.
fn filler_tokens(f: &Path) -> Result<Vec<i32>> {
    for name in ["chat-dflash.json", "chat.json"] {
        let p = f.join(name);
        if p.exists() {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p)?)?;
            return serde_json::from_value(v["prompt_ids"].clone()).with_context(|| format!("{}: prompt_ids", p.display()));
        }
    }
    super::muse::prompt_of(f)
}

/// Decoding speed with and without drafts at given contexts: each source fixture's prompt after filler tokens (the
/// start of the filler fixture's prompt) up to the context; plain greedy decoding of n tokens, then speculative
/// decoding at each width, checked identical to the plain output.
#[allow(clippy::too_many_arguments)]
pub fn spec_bench(
    model_dir: &Path,
    drafter_dir: &Path,
    sources: &[std::path::PathBuf],
    filler: &Path,
    ctxs: &[usize],
    n: usize,
    widths: &[Width],
    chunk: usize,
    adapter: Option<&Path>,
) -> Result<()> {
    let (m, s) = super::muse::load_with(model_dir, None, None, adapter)?;
    let scale = super::muse::overlay_scale(&m);
    let d = Drafter::load(drafter_dir, &m, &s)?;
    let mut ws = Workspace::with_seqs(&m, chunk, MAX_STEP, 1)?;
    ws.enable_taps()?;
    let mut sc = Scratch::new(&m, 1)?;
    let stop: Vec<i32> = Vec::new();
    let fill = filler_tokens(filler)?;
    let mut ok = true;
    for &ctx in ctxs {
        for src in sources {
            let name = src.file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
            let p = filler_tokens(src)?;
            ensure!(!p.contains(&mv::IMAGE_TOKEN), "{name}: image prompts are not supported here");
            let pre = ctx.saturating_sub(p.len());
            ensure!(pre <= fill.len(), "filler has {} tokens, {pre} needed", fill.len());
            let prompt: Vec<i32> = fill[..pre].iter().chain(&p).copied().collect();
            let cap = prompt.len() + n + 2 * MAX_STEP;
            let mut st = State::growable(&m, cap, &s)?;
            st.reserve(cap)?;
            st.set_overlay_scale(scale, &s)?;
            let (want, secs) = plain(&m, &ws, &s, &mut st, &prompt, chunk, n, &stop)?;
            drop(st);
            let g = super::muse::gpu_line();
            println!("ctx {:>7} {name:12} plain {:6.1} tok/s | gpu [{g}]", prompt.len(), (want.len() - 1) as f64 / secs);
            for &width in widths {
                let mut q = SpecSeq {
                    st: State::growable(&m, cap, &s)?,
                    dst: DState::new()?,
                    anchor: 0,
                    c: 0,
                    row0: 0,
                    out: Vec::new(),
                    rounds: 0,
                    accepted: 0,
                    done: false,
                    per_pos: [0; df::DRAFTS],
                    policy: new_policy(),
                };
                q.st.reserve(cap)?;
                q.st.set_overlay_scale(scale, &s)?;
                q.anchor = prefill(&m, Some((&d, &sc, &mut q.dst)), &ws, &s, &mut q.st, &prompt, chunk)?;
                q.out.push(q.anchor);
                s.synchronize()?;
                let t0 = Instant::now();
                let (mut td, mut tv) = (0.0, 0.0);
                while !q.done {
                    let (a, b) = round(&m, &d, &mut sc, &ws, &s, &mut [&mut q], width, n, &stop)?;
                    td += a;
                    tv += b;
                }
                let secs = t0.elapsed().as_secs_f64();
                let same = q.out == want;
                ok &= same;
                println!(
                    "ctx {:>7} {name:12} width {:5}: {:6.1} tok/s, {:.2} tokens per round, draft {:.2} ms, verify {:.2} ms{}",
                    prompt.len(),
                    width.name(),
                    (q.out.len() - 1) as f64 / secs,
                    (q.out.len() - 1) as f64 / q.rounds.max(1) as f64,
                    td * 1e3 / q.rounds.max(1) as f64,
                    tv * 1e3 / q.rounds.max(1) as f64,
                    if same { "" } else { " DIFFERENT from plain" }
                );
                if quench6k_engine::muse::forward::prof::on() {
                    println!("{}", quench6k_engine::muse::forward::prof::report());
                    quench6k_engine::muse::forward::prof::reset();
                }
            }
        }
    }
    println!("{}", if ok { "spec-bench: drafted output identical to plain everywhere" } else { "spec-bench: DIFFERENCES" });
    ensure!(ok, "spec-bench found differences");
    Ok(())
}
