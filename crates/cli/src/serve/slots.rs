//! The server's worker loop for the models with engines of their own (Inkling 2, Hy4-flash, Flint): up
//! to --slots requests at once, each slot with its own sequence state and cached prefix, over any
//! engine that implements [`SlotEngine`].
//!
//! - A request goes to the free slot whose state holds the longest prefix of its prompt, else to the
//!   least recently used one.
//! - Prompts take turns at chunk boundaries. Prefill as a whole shares time with decode steps
//!   (--prefill-share). While others decode, engines whose rows do not depend on the split
//!   ([`SlotEngine::chunk_invariant`]) prefill in pieces of about --prefill-piece-ms, sized from what
//!   the calls so far cost ([`PrefillCost`]), so decoding streams pause for a piece, not a chunk.
//! - The decoding requests step together: one [`SlotEngine::step`] for all of them, each with its own
//!   drafts (the engine's drafter, or prompt lookup) and sampling. Alone a request's [`DraftPolicy`]
//!   picks its drafts; several at once, the batch's draft plan ([`StepCost::plan`]) weighs the drafts'
//!   chances against what their rows and drafter passes cost the whole step, learnt from the steps
//!   run. A batched step's sampling candidates come from the device together ([`StepCandidates`]).
//! - Memory: a request starts when its plan (prompt + expected completion + a margin, in
//!   [`SlotEngine::plan_bytes`]) fits next to the running requests' plans in free device memory and
//!   what idle slots hold; idle slots give their memory up when the device is full (least recently used
//!   first, the whole state); a request that does not fit waits for running ones to finish, and one that
//!   does not fit with nothing else on the device fails. Running requests that together outgrow the
//!   device: the newest one beyond its plan ends (else the newest one), with an error that says so;
//!   requests within their plans go on.
//!
//! - Context store (engines with [`SlotEngine::store_id`]): a slot's conversation is saved (cache rows,
//!   recurrent states and snapshots, tokens, image keys, adapter variant) when the slot has been idle a
//!   moment, before another request overwrites it, before its state is dropped for memory or moved out
//!   (limits, POST /v1/memory/free), and at shutdown or unload; a request whose prompt a stored context
//!   serves better than any slot restores it instead of prefilling. Restored contexts continue with the
//!   bits of the live ones. While others run, engines that can ([`SlotEngine::save_background`],
//!   [`SlotEngine::load_ranges`]) copy beside their steps.
//! - Each admission logs one `reuse:` line: the slot and stored context sharing the most with the prompt,
//!   what was reused, and why not more.
//!
//! A sequence's results never depend on which others share its steps: the engine's batched step is
//! bit-identical to its steps alone, a sequence's tokens do not depend on how many drafts it verifies
//! (a verified row's bits are those of the plain step's), and sampling and stopping are the request's
//! own. Draft counts, which other requests' plans affect, change only how fast a request goes.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::Result;
use quench6k_engine::context_store::{ContextStore, StoreOptions};
use quench6k_engine::hy4::policy::{DraftPolicy, MAX_DRAFTS};
use quench6k_engine::session::{Finish, GenParams};
use serde_json::{Value, json};

use super::{Exit, Job, Metrics, Msg, Work, memory};

/// Device memory the admission plan leaves free (snapshots, CUDA graphs, allocator slack).
const HEADROOM: usize = 1 << 30;
/// Positions a request's plan holds beyond its prompt and expected completion.
const PLAN_MARGIN: usize = 4096;
/// Batched steps without drafts before the sequences try them (see Sched::probe), at first and at most.
const PROBE_EVERY: usize = 32;
const PROBE_MAX: usize = 1024;
/// A changed idle slot's context is saved to the store after this long idle (nothing running), or after
/// BUSY_SAVE while other requests run (engines without background saves: a save holds their steps for its
/// copy; with them, the host link and memory are still worth sparing in a quick agent loop).
const IDLE_SAVE: Duration = Duration::from_secs(2);
pub(super) const BUSY_SAVE: Duration = Duration::from_secs(60);
/// A save also waits ten times its copy's estimated time (device-to-host bytes per second, as measured
/// for stored contexts): a conversation in a quick agent loop is not copied (and written to disk) after
/// every turn, and its next turn rarely waits for a copy.
const SAVE_RATE: f64 = 2.0e9;
const SAVE_WAIT_COPIES: f64 = 10.0;
/// Most time saving contexts at shutdown (systemd and serve-models stop a server after a minute).
const PERSIST_TIME: Duration = Duration::from_secs(40);

/// Most positions (at most `limit`) one sequence's plan ([`SlotEngine::plan_bytes`], monotonic) fits in
/// `avail` device bytes less the headroom.
pub(super) fn positions_in(avail: usize, limit: usize, plan: impl Fn(usize) -> usize) -> usize {
    let avail = avail.saturating_sub(HEADROOM);
    if plan(limit) <= avail {
        return limit;
    }
    // plan(lo) <= avail < plan(hi), or nothing fits.
    let (mut lo, mut hi) = (0, limit);
    if plan(0) > avail {
        return 0;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if plan(mid) <= avail { lo = mid } else { hi = mid }
    }
    lo
}

/// Where a sampler finds a step's logits.
pub(super) trait SlotSampler {
    /// A step's logits for one sequence (a device address for the GPU engines).
    type Src: Copy;
    /// Loads `rows` rows of logits from `src`.
    fn fetch(&mut self, src: Self::Src, rows: usize, p: &GenParams) -> Result<()>;
    /// The token of fetched row `row`; `generated`: the request's output so far.
    fn pick(&mut self, row: usize, p: &GenParams, generated: &[i32]) -> i32;
}

/// A drafter pass's result.
pub(super) struct Draft {
    pub tokens: Vec<i32>,
    /// The drafter's stated probability of each draft (drafters that state them; else empty).
    pub conf: Vec<f32>,
    /// Seconds of the pass.
    pub secs: f64,
}

/// A sequence fed in a step: its position before the step, and when its step began.
#[derive(Clone, Copy)]
pub(super) struct Fed {
    pub at: usize,
    pub started: Instant,
}

/// A line T = a + b x fitted by decayed least squares over recent observations, with two prior
/// observations at `anchors` (weight 2 each) from the model's costs.
struct LinFit {
    prior: (f64, f64),
    anchors: [f64; 2],
    /// Decayed sums of 1, x, x^2, T, x T.
    sums: [f64; 5],
}

impl LinFit {
    fn new(prior: (f64, f64), anchors: [f64; 2]) -> Self {
        Self { prior, anchors, sums: [0.0; 5] }
    }

    fn add(&mut self, x: f64, secs: f64) {
        for v in &mut self.sums {
            *v *= 0.98;
        }
        for (v, y) in self.sums.iter_mut().zip([1.0, x, x * x, secs, x * secs]) {
            *v += y;
        }
    }

    fn fit(&self) -> (f64, f64) {
        let (a0, b0) = self.prior;
        let mut m = self.sums;
        for x in self.anchors {
            let t = a0 + b0 * x;
            for (v, y) in m.iter_mut().zip([1.0, x, x * x, t, x * t]) {
                *v += 2.0 * y;
            }
        }
        let det = m[0] * m[2] - m[1] * m[1];
        let b = ((m[0] * m[4] - m[1] * m[3]) / det).max(b0 * 0.1);
        let a = ((m[3] - b * m[1]) / m[0]).max(0.0);
        (a, b)
    }
}

/// What batched steps and drafter passes cost, learnt from the ones run: a step of n sequences without
/// drafts (recent times per n), each count of rows beyond that (recent excess per n and rows: a
/// step's time need not grow evenly with its rows, e.g. where kernels change shape), a line over rows
/// where neither was seen (T = a + b R, with a prior from the model's draft costs), and drafter passes
/// against the sequences they draft for (another line: most of a pass is fixed).
struct StepCost {
    rows: LinFit,
    plain: Vec<Option<f64>>,
    extra: Vec<Vec<Option<f64>>>,
    pass: LinFit,
    /// Step shapes (sequences, rows) and pass sizes seen (the first of each is not learnt from: engines
    /// capture a CUDA graph per shape then).
    seen: Vec<Vec<bool>>,
    seen_pass: Vec<bool>,
}

/// A batched step's drafts: per sequence the most drafts to verify, and what a row of the step is worth
/// in expected tokens (drafts stated less likely than that are not worth their rows).
#[derive(Clone, Debug, PartialEq)]
struct Plan {
    limits: Vec<usize>,
    row_value: f64,
}

/// A sequence's part in a batched step's draft plan: the chance each draft is accepted given the ones
/// before it (per position: a first draft is often likelier than later ones), the most drafts it can
/// take, and whether its drafts need a drafter pass. Drafters that state each draft's probability keep
/// only the drafts worth their rows after the pass: for them the drafts kept and accepted per pass
/// recently (`kept`), and a plan's drafts say how many rows its pass is expected to bring.
#[derive(Clone, Copy)]
struct Want {
    q: [f64; MAX_DRAFTS],
    most: usize,
    pass: bool,
    kept: Option<(f64, f64)>,
}

impl StepCost {
    /// `one_token`, `per_token`, `pass`: the model's costs of a one-token step, each further token and a
    /// drafter pass; `seqs` sequences of up to `max_step` tokens.
    fn new(one_token: f64, per_token: f64, pass: f64, seqs: usize, max_step: usize) -> Self {
        Self {
            rows: LinFit::new(((one_token - per_token).max(per_token), per_token), [1.0, 16.0]),
            plain: vec![None; seqs + 1],
            extra: vec![vec![None; seqs * max_step + 1]; seqs + 1],
            // A pass mostly fixed, each further sequence a quarter of it more.
            pass: LinFit::new((0.75 * pass, 0.25 * pass), [1.0, 8.0]),
            seen: vec![vec![false; seqs * max_step + 1]; seqs + 1],
            seen_pass: vec![false; seqs + 1],
        }
    }

    /// Records a batched step of `seqs` sequences and `rows` rows. A step is taken at no more than 1.5
    /// times what was expected (and no less than half), so that a slow outlier (the first step of a
    /// shape captures a CUDA graph) moves the estimates only a little; a step shape that really costs
    /// more is learnt over a few steps.
    fn add(&mut self, seqs: usize, rows: usize, secs: f64) {
        if let Some(seen) = self.seen.get_mut(seqs).and_then(|s| s.get_mut(rows))
            && !std::mem::replace(seen, true)
        {
            return;
        }
        let expected = self.time(seqs, rows);
        let secs = secs.clamp(0.5 * expected, 1.5 * expected);
        self.rows.add(rows as f64, secs);
        if seqs >= self.plain.len() || rows >= self.extra[seqs].len() {
            return;
        }
        let ema = |v: &mut Option<f64>, x: f64, w: f64| *v = Some(v.map_or(x, |o| o + w * (x - o)));
        if rows == seqs {
            ema(&mut self.plain[seqs], secs, 0.1);
        } else {
            let base = self.time(seqs, seqs);
            ema(&mut self.extra[seqs][rows], secs - base, 0.2);
        }
    }

    /// Records a drafter pass for `seqs` sequences.
    fn add_pass(&mut self, seqs: usize, secs: f64) {
        if let Some(seen) = self.seen_pass.get_mut(seqs)
            && !std::mem::replace(seen, true)
        {
            return;
        }
        let expected = self.pass_time(seqs);
        self.pass.add(seqs as f64, secs.clamp(0.5 * expected, 1.5 * expected));
    }

    /// Expected seconds of a step of `seqs` sequences and `rows` rows: the recent plain step's, plus the
    /// recent excess of the nearest row count at or below `rows` seen, plus the fitted cost of rows beyond
    /// it (and never less than for fewer rows).
    fn time(&self, seqs: usize, rows: usize) -> f64 {
        let (a, b) = self.rows.fit();
        let Some(plain) = self.plain.get(seqs) else {
            return a + b * rows as f64;
        };
        let base = plain.unwrap_or(a + b * seqs as f64);
        let ex = &self.extra[seqs];
        let (mut t, mut at, mut excess) = (base, seqs, 0.0);
        for r in seqs + 1..=rows {
            if let Some(e) = ex.get(r).copied().flatten() {
                (at, excess) = (r, e);
            }
            t = t.max(base + excess + b * (r - at) as f64);
        }
        t
    }

    fn pass_time(&self, seqs: usize) -> f64 {
        if seqs == 0 {
            return 0.0;
        }
        let (c, d) = self.pass.fit();
        c + d * seqs as f64
    }

    /// The drafts of a batched step of `wants.len()` sequences with the most expected tokens per second:
    /// drafts are added in order of their chance of being accepted (q, q^2, .. per sequence), each
    /// adding a row (and the first of a sequence that needs a drafter pass, its part in the pass), and
    /// the best of these plans is kept. A sequence's drafts change only how fast it goes, never its
    /// tokens, so the plan may weigh the sequences against each other.
    fn plan(&self, wants: &[Want]) -> Plan {
        let n = wants.len();
        let mut gains: Vec<(f64, usize)> = Vec::new();
        for (i, w) in wants.iter().enumerate() {
            if w.most == 0 {
                continue;
            }
            match w.kept {
                // A pass's kept drafts as rows of their mean chance.
                Some((kept, accepted)) => {
                    let rows = (kept.round() as usize).clamp(1, w.most);
                    gains.extend(std::iter::repeat_n(((accepted / rows as f64).min(0.99), i), rows));
                }
                None => {
                    let mut p = 1.0;
                    for &q in &w.q[..w.most.min(MAX_DRAFTS)] {
                        p *= q.clamp(0.0, 0.99);
                        gains.push((p, i));
                    }
                }
            }
        }
        // Stable: a sequence's drafts stay in their order.
        gains.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut k = vec![0; n];
        let (mut tokens, mut rows, mut passes) = (n as f64, n, 0);
        let mut best = (tokens / self.time(n, rows), 0);
        for (j, &(g, i)) in gains.iter().enumerate() {
            k[i] += 1;
            if k[i] == 1 && wants[i].pass {
                passes += 1;
            }
            tokens += g;
            rows += 1;
            let rate = tokens / (self.time(n, rows) + self.pass_time(passes));
            if rate > best.0 {
                best = (rate, j + 1);
            }
        }
        let mut limits = vec![0; n];
        for &(_, i) in &gains[..best.1] {
            limits[i] += 1;
        }
        // A row's cost: the mean over the plan's rows, at least the next 8.
        let rows = (n + best.1).max(n + 8);
        let row = (self.time(n, rows) - self.time(n, n)) / (rows - n) as f64;
        Plan { limits, row_value: best.0 * row }
    }

    /// The share of a step of `seqs` sequences and `rows` rows that a sequence feeding `own` rows costs:
    /// the fixed part split evenly plus its own rows (what the sequence costs the batch; the draft
    /// policy sees that share as the step's time).
    fn share(&self, seqs: usize, own: usize, rows: usize) -> f64 {
        if seqs <= 1 {
            return 1.0;
        }
        let (a, b) = self.rows.fit();
        (a / seqs as f64 + b * own as f64) / (a + b * rows as f64)
    }
}

/// What a prefill call costs, learnt from the calls run: T = f + n (u + v x) seconds for n tokens at mean
/// position x (a fixed part, e.g. reading the weights once per call, and a per-token part that grows with
/// the context the tokens attend to). Decayed least squares over recent calls, the fixed part slightly
/// damped (which settles the split between the two while every call so far had the same length: then
/// the time is taken per token). Units: n in thousands of tokens, x in millions of positions.
struct PrefillCost {
    /// Decayed sums of the normal equations over the features (1, n, n x): matrix and right-hand side.
    m: [[f64; 3]; 3],
    r: [f64; 3],
    calls: usize,
}

/// The damping of the fixed part: its diagonal entry in the normal equations grows by this share of itself.
const PREFILL_DAMPING: f64 = 0.01;
/// A piece's fixed part is at most this share of its time (a piece takes at least the fixed part / this):
/// cutting a prompt into pieces must not mostly spend the prefill's share on fixed costs.
const PIECE_FIXED_SHARE: f64 = 0.35;

impl PrefillCost {
    fn new() -> Self {
        Self { m: [[0.0; 3]; 3], r: [0.0; 3], calls: 0 }
    }

    fn features(n: usize, at: usize) -> [f64; 3] {
        let nk = n as f64 / 1024.0;
        let x = (at as f64 + n as f64 / 2.0) / (1u64 << 20) as f64;
        [1.0, nk, nk * x]
    }

    /// Records a call of `n` tokens from position `at` that took `secs`.
    fn add(&mut self, n: usize, at: usize, secs: f64) {
        if n == 0 || !secs.is_finite() {
            return;
        }
        let x = Self::features(n, at);
        for i in 0..3 {
            for j in 0..3 {
                self.m[i][j] = 0.95 * self.m[i][j] + x[i] * x[j];
            }
            self.r[i] = 0.95 * self.r[i] + x[i] * secs;
        }
        self.calls += 1;
    }

    /// (f, u, v): the fit, each at least 0 (u a little more).
    fn fit(&self) -> [f64; 3] {
        let mut a = self.m;
        let mut b = self.r;
        // Damping the fixed part only: what calls of one length cannot tell apart is taken per token
        // (pieces then come out shorter, not longer, than the target).
        a[0][0] += PREFILL_DAMPING * a[0][0] + 1e-12;
        for (i, row) in a.iter_mut().enumerate().skip(1) {
            row[i] += 1e-9 * row[i] + 1e-12;
        }
        // Gaussian elimination with partial pivoting (the matrix is positive definite).
        for c in 0..3 {
            let p = (c..3).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
            a.swap(c, p);
            b.swap(c, p);
            let (top, rest) = a.split_at_mut(c + 1);
            for (i, row) in rest.iter_mut().enumerate() {
                let k = row[c] / top[c][c];
                for (x, &y) in row[c..].iter_mut().zip(&top[c][c..]) {
                    *x -= k * y;
                }
                b[c + 1 + i] -= k * b[c];
            }
        }
        let mut x = [0.0; 3];
        for c in (0..3).rev() {
            x[c] = (b[c] - (c + 1..3).map(|j| a[c][j] * x[j]).sum::<f64>()) / a[c][c];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return [0.0, 1e-6, 0.0];
        }
        [x[0].max(0.0), x[1].max(1e-6), x[2].max(0.0)]
    }

    /// Expected seconds of a call of `n` tokens from `at`.
    #[cfg(test)]
    fn time(&self, n: usize, at: usize) -> f64 {
        let c = self.fit();
        let x = Self::features(n, at);
        c[0] + c[1] * x[1] + c[2] * x[2]
    }

    /// Tokens of a call from `at` expected to take `target` seconds (and at least the fixed part over
    /// [`PIECE_FIXED_SHARE`]); at least 1.
    fn tokens_for(&self, target: f64, at: usize) -> usize {
        let [f, u, v] = self.fit();
        let t = target.max(f / PIECE_FIXED_SHARE) - f;
        // Per token at the piece's middle: solve t = n (u + v (at + n / 2)) for n (in thousands).
        let (xa, scale) = (at as f64 / (1u64 << 20) as f64, 1024.0 / (1u64 << 20) as f64);
        let (qa, qb) = (v * scale / 2.0, u + v * xa);
        let nk = if qa > 1e-12 { (-qb + (qb * qb + 4.0 * qa * t).sqrt()) / (2.0 * qa) } else { t / qb };
        ((nk * 1024.0) as usize).max(1)
    }
}

/// Decode steps by how many sequences they ran (QUENCH6K_SLOT_STATS=1): printed and reset when the
/// worker goes idle.
#[derive(Default, Clone, Copy)]
struct StepStats {
    steps: usize,
    rows: usize,
    /// Seconds of whole decode rounds (step, sampling, drafter pass), of the step up to its last
    /// sequence's logits, and of drafter passes.
    wall: f64,
    step: f64,
    pass: f64,
    passes: usize,
    /// Sequences of drafter passes, drafts verified and accepted, tokens emitted.
    drafting: usize,
    drafted: usize,
    accepted: usize,
    emitted: usize,
    /// Next-step draft plans: their batch limits (summed), how many were 0, and the drafts planned.
    plans: usize,
    limit: usize,
    limit0: usize,
    planned: usize,
}

struct Stats {
    by_seqs: Vec<StepStats>,
    /// QUENCH6K_SLOT_STATS=2: also every 25th step's draft plan.
    plans: bool,
}

impl Stats {
    fn from_env(slots: usize) -> Option<Self> {
        let v = std::env::var("QUENCH6K_SLOT_STATS").unwrap_or_default();
        (v == "1" || v == "2").then(|| Self { by_seqs: vec![StepStats::default(); slots + 1], plans: v == "2" })
    }

    fn print(&mut self, name: &str) {
        for (n, s) in self.by_seqs.iter().enumerate() {
            if s.steps == 0 {
                continue;
            }
            let k = s.steps as f64;
            let seq_steps = (n * s.steps) as f64;
            eprintln!(
                "{name} stats: {n} seqs: {} steps, {:.2} rows/step, round {:.2} ms (step {:.2}, drafter {:.2} in {} passes of {:.1} seqs), \
                 per seq-step: {:.2} drafted {:.2} accepted {:.3} tokens; plans: limit {:.2} (0 in {:.0}%), {:.2} drafts; {:.0} tok/s",
                s.steps,
                s.rows as f64 / k,
                1e3 * s.wall / k,
                1e3 * s.step / k,
                1e3 * s.pass / s.passes.max(1) as f64,
                s.passes,
                s.drafting as f64 / s.passes.max(1) as f64,
                s.drafted as f64 / seq_steps,
                s.accepted as f64 / seq_steps,
                s.emitted as f64 / seq_steps,
                s.limit as f64 / s.plans.max(1) as f64,
                100.0 * s.limit0 as f64 / s.plans.max(1) as f64,
                s.planned as f64 / s.plans.max(1) as f64,
                s.emitted as f64 / s.wall.max(1e-9),
            );
        }
        self.by_seqs.iter_mut().for_each(|s| *s = StepStats::default());
    }
}

/// What a step's sequence keeps: its first `keep` fed tokens (the rest are dropped), and, when the
/// request goes on with drafts, the token to draft after, the step row it was chosen from and the most
/// drafts it can use (a drafter may compute only those: the rest would be dropped).
pub(super) struct Verdict {
    pub keep: usize,
    pub draft: Option<(i32, usize, usize)>,
}

/// Called per sequence of a step once its logits are ready.
pub(super) type After<'a, S> = dyn FnMut(usize, S, Fed) -> Result<Verdict> + 'a;

/// How a model drafts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Drafter {
    /// No drafter: prompt-lookup drafts when `lookup`.
    None,
    /// A drafter that states each draft's probability ([`DraftPolicy::drafts_conf`]).
    Conf,
    /// A drafter whose draft count [`DraftPolicy::drafts`] picks.
    Count,
}

pub(super) struct Drafting {
    pub kind: Drafter,
    /// Drafts per drafter pass.
    pub drafts: usize,
    /// Initial costs ([`DraftPolicy::new`], and the priors of batched steps' [`StepCost`]): a one-token
    /// step, each further token, a drafter pass.
    pub costs: (f64, f64, f64),
    /// Prompt-lookup drafts without a drafter.
    pub lookup: bool,
}

/// One engine serving several sequences. Prefill runs one sequence at a time ([`SlotEngine::prefill`]),
/// decoding all of them in one [`SlotEngine::step`].
pub(super) trait SlotEngine {
    type State;
    type Sampler: SlotSampler;

    /// Log name ("inkling", ...).
    fn name(&self) -> &'static str;
    /// Tokens per prefill chunk.
    fn chunk(&self) -> usize;
    /// Most tokens of a prefill call while alone: consecutive whole chunks (not a
    /// sequence's first) go in one call up to this many (default: one chunk per call).
    fn max_prefill(&self) -> usize {
        self.chunk()
    }
    /// Whether a prompt's prefill may be cut into calls that end inside a chunk with the bits of the whole
    /// chunks (logits, state and everything after them): the calls' ends at multiples of
    /// [`Pieces::granule`], each call and what it leaves of its chunk more than [`Pieces::min`] tokens.
    /// None (the default): only whole chunks. Only an engine whose forward pass is proven split-invariant
    /// says so; the scheduler then prefills in short pieces while other requests decode.
    fn chunk_invariant(&self) -> Option<Pieces> {
        None
    }
    /// Most tokens of one sequence in a step (the pending token and its drafts).
    fn max_step(&self) -> usize;
    /// Tokens that end a generation besides the request's stop tokens.
    fn eos(&self) -> &[i32];
    fn drafting(&self) -> Drafting;
    fn new_sampler(&self) -> Result<Self::Sampler>;

    /// A sequence state for up to `capacity` positions. Out of device memory: an error whose message
    /// contains "out of memory".
    fn new_state(&mut self, capacity: usize) -> Result<Self::State>;
    /// Whether states map memory as they grow ([`SlotEngine::reserve`], [`SlotEngine::trim`]); states
    /// that do not are dropped to free memory.
    fn growable(&self) -> bool;
    /// Whether [`SlotEngine::step`] runs its sequences in one batched pass (their step time is shared)
    /// rather than one after another.
    fn batched(&self) -> bool;
    /// Device bytes per position of a state's full-length caches.
    fn bytes_per_position(&self) -> usize;
    /// Maps memory for positions < `positions`. Out of device memory: an error whose message contains
    /// "out of memory", nothing changed.
    fn reserve(&mut self, st: &mut Self::State, positions: usize) -> Result<()>;
    /// Unmaps memory beyond `positions` and forgets the cached tokens there.
    fn trim(&mut self, st: &mut Self::State, positions: usize);
    fn device_bytes(&self, st: &Self::State) -> usize;
    /// Device bytes a state needs to hold `positions` positions (0 while unknown).
    fn plan_bytes(&self, positions: usize) -> usize;
    /// Free device memory.
    fn free_bytes(&self) -> usize;
    /// Free and total device memory.
    fn device_memory(&self) -> (usize, usize) {
        quench6k_cuda::mem_info().unwrap_or((0, 0))
    }

    /// The tokens a state holds.
    fn history<'a>(&self, st: &'a Self::State) -> &'a [i32];
    fn pos(&self, st: &Self::State) -> usize;
    /// Tokens of the state's last step.
    fn last_t(&self, st: &Self::State) -> usize;
    /// The images of `prompt` (its image spans in order), set on the state before
    /// [`SlotEngine::rewind`]. On allocation failure the scheduler may retry with the same state and
    /// inputs. Engines without vision ignore them.
    fn images(&mut self, _st: &mut Self::State, _prompt: &[i32], _images: &[std::sync::Arc<quench6k_engine::session::ImageInput>]) -> Result<()> {
        Ok(())
    }
    /// The prompt is done, or the request left the slot before (its client went away): drops what only
    /// its prefill needed (image rows); the computed prefix stays cached.
    fn release(&mut self, _st: &mut Self::State) {}
    /// The adapter scale the state's sequence runs at (its caches hold that model's states); 0 for engines
    /// without adapters.
    fn variant(&self, _st: &Self::State) -> f32 {
        0.0
    }
    /// Sets the adapter scale of the state's sequence for a request (before [`SlotEngine::images`] and
    /// [`SlotEngine::rewind`]); a change empties the state. Engines without adapters take only 0.
    fn set_variant(&mut self, _st: &mut Self::State, scale: f32) -> Result<()> {
        anyhow::ensure!(scale == 0.0, "adapters are not supported for this model");
        Ok(())
    }
    /// The image keys (first position, content key) of the request being admitted, after
    /// [`SlotEngine::images`]; and of the sequence a state holds.
    fn prompt_images(&self) -> Vec<(usize, u64)> {
        Vec::new()
    }
    fn held_images(&self, _st: &Self::State) -> Vec<(usize, u64)> {
        Vec::new()
    }
    /// What keeps a rewind below the common prefix (images aside), for the reuse log.
    fn rewind_limit(&self) -> &'static str {
        "reuse goes back only to the live state or chunk-boundary snapshots"
    }
    /// Identity of the engine's stored contexts (layout and numerics; the model's is added); None: no
    /// context store (contexts moved out of device memory are dropped).
    fn store_id(&self) -> Option<String> {
        None
    }
    /// A state's context for the store (between requests).
    fn save(&mut self, _st: &Self::State) -> Result<Saved> {
        anyhow::bail!("contexts of this model are not stored")
    }
    /// [`SlotEngine::save`] beside the engine's later work: the [`Saved`] without its data, and the copy of
    /// the data running while other sequences step. The state must not change until the copy is done or
    /// dropped. None (the default): saves hold the worker for their copy.
    fn save_background(&mut self, _st: &Self::State) -> Result<Option<(Saved, Box<dyn CopyJob>)>> {
        Ok(None)
    }
    /// Restores a [`SlotEngine::save`]d context (`tokens`: its history, `meta`: its [`Saved::meta`]) into
    /// `st`, replacing what it holds; its variant is set already. Out of device memory: an error whose
    /// message contains "out of memory".
    fn load(&mut self, _st: &mut Self::State, _tokens: &[i32], _meta: &Value, _data: &[u8]) -> Result<()> {
        anyhow::bail!("contexts of this model are not stored")
    }
    /// [`SlotEngine::load`] with the copy beside the engine's later work: `st` set up as the stored context
    /// (memory mapped, snapshots allocated) and the device ranges its data goes to, in the data's order; then
    /// [`SlotEngine::copy_in`]. Until that copy is done the state is not used; a copy that fails leaves a
    /// state to [`SlotEngine::reset`]. Out of device memory: an error whose message contains "out of
    /// memory". None (the default): [`SlotEngine::load`] only.
    fn load_ranges(&mut self, _st: &mut Self::State, _tokens: &[i32], _meta: &Value) -> Result<Option<Vec<(u64, usize)>>> {
        Ok(None)
    }
    /// Starts copying a stored context's data into the ranges of [`SlotEngine::load_ranges`], after the work
    /// queued so far.
    fn copy_in(&mut self, _data: quench6k_engine::context_store::ContextData, _ranges: Vec<(u64, usize)>) -> Result<Box<dyn CopyJob<()>>> {
        anyhow::bail!("contexts of this model are not restored in the background")
    }
    /// Checksums of a prompt's last logits (`src`) and of the state after its prefill, for bitwise
    /// comparisons of requests (QUENCH6K_SLOT_CHECKSUMS).
    fn checksums(&self, _st: &Self::State, _src: <Self::Sampler as SlotSampler>::Src) -> Result<String> {
        anyhow::bail!("no checksums for this model")
    }
    /// Keeps the longest reusable cached prefix of `prompt` (at most all but its last token).
    fn rewind(&mut self, st: &mut Self::State, prompt: &[i32]) -> Result<usize>;
    /// Remembers the state at the current position (for [`SlotEngine::rewind`]): at a prompt's end, and
    /// before a prompt's last prefill call (at most one chunk before its end).
    fn snapshot(&mut self, st: &mut Self::State) -> Result<()>;
    fn reset(&mut self, st: &mut Self::State);
    /// Waits for the queued work (before progress callbacks).
    fn sync(&self) -> Result<()>;

    /// A prefill chunk of at most [`SlotEngine::chunk`] tokens; with `last`, the logits of its last token
    /// (one row) are at the returned source.
    fn prefill(&mut self, st: &mut Self::State, tokens: &[i32], last: bool) -> Result<<Self::Sampler as SlotSampler>::Src>;
    /// Drafts after `token`, chosen after row `row` of the state's last step (at most `room` are used).
    /// Called right after that step.
    fn draft(&mut self, st: &mut Self::State, token: i32, row: usize, room: usize) -> Result<Draft>;
    /// One decode step: `tokens[i]` (1..=max_step) through `states[i]`, logits for every fed token. Per
    /// sequence, once its logits are ready, `after(i, logits, fed)` says what it keeps; the step then
    /// truncates the state to `fed.at + keep` and runs the requested drafts. Results per sequence (an
    /// engine that cannot tell whose fault an error is returns it for each). Every sequence's results
    /// are bit-identical to its steps alone.
    fn step(
        &mut self,
        states: &mut [&mut Self::State],
        tokens: &[&[i32]],
        after: &mut After<'_, <Self::Sampler as SlotSampler>::Src>,
    ) -> Vec<Result<Option<Draft>>>;
}

/// A context's data being copied off the device ([`SlotEngine::save_background`]); dropping it cancels the
/// copy (waiting for the part in flight).
pub(super) trait CopyJob<T = Vec<u8>> {
    /// Whether the copy is over.
    fn done(&self) -> bool;
    /// Waits for the copy (a save's: the context's data).
    fn wait(self: Box<Self>) -> Result<T>;
}

impl<T: Send + 'static> CopyJob<T> for quench6k_engine::context_store::Background<T> {
    fn done(&self) -> bool {
        quench6k_engine::context_store::Background::done(self)
    }
    fn wait(self: Box<Self>) -> Result<T> {
        quench6k_engine::context_store::Background::wait(*self)
    }
}

/// A request's stored context being copied onto the device ([`SlotEngine::load_ranges`]) while others
/// decode; the request's prefill waits for it. Dropping it cancels the copy.
struct Restoring {
    copy: Box<dyn CopyJob<()>>,
    /// The entry and its positions.
    id: usize,
    n: usize,
    started: Instant,
    /// For the reuse line: what the slots held of the prompt at admission, where its images and the slot's
    /// first differ, the best stored context.
    held: Vec<(usize, usize, bool, bool)>,
    images: usize,
    stored: Option<(usize, usize, usize)>,
}

/// How a restore went: done (its positions), or copying in the background.
enum Restore {
    Done(usize),
    Copying(Box<dyn CopyJob<()>>, usize),
}

/// A save of idle slot `slot`'s context running in the background ([`SlotEngine::save_background`]).
struct Saving {
    slot: usize,
    saved: Saved,
    job: Box<dyn CopyJob>,
    tokens: Vec<i32>,
    tag: String,
    started: Instant,
}

/// A state's context for the store ([`SlotEngine::save`]).
pub(super) struct Saved {
    /// Positions the state can rewind to besides its own (snapshots).
    pub snaps: Vec<usize>,
    /// Image keys of the sequence.
    pub images: Vec<(usize, u64)>,
    /// The engine's own metadata ([`SlotEngine::load`] gets it back).
    pub meta: Value,
    pub data: Vec<u8>,
}

/// Where a [`SlotEngine::chunk_invariant`] engine's prefill calls may end besides chunk boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pieces {
    /// Calls end at multiples of this many positions (or at the chunk's or prompt's end).
    pub granule: usize,
    /// Calls that cut a chunk have more than this many tokens, and so has what they leave of it (engines
    /// whose few-row steps take other kernels).
    pub min: usize,
}

/// Where a call from `at` that would end at `end` (a chunk's or the prompt's end) ends when it is to take
/// about `want` tokens: at a multiple of the granule, more than `min` tokens in and leaving more than `min`
/// before `end`; else at `end`.
pub(super) fn cut(at: usize, end: usize, want: usize, p: Pieces) -> usize {
    let granule = p.granule.max(1);
    let lowest = (at + p.min + 1).next_multiple_of(granule);
    let cut = ((at + want) / granule * granule).max(lowest);
    if cut + p.min >= end { end } else { cut }
}

pub(super) struct Config {
    pub slots: usize,
    /// Each slot's capacity (prompt + completion).
    pub context: usize,
    pub plan_tokens: usize,
    pub prefill_share: f64,
    /// What one prefill call may take while other requests decode ([`SlotEngine::chunk_invariant`]
    /// engines; --prefill-piece-ms; 0: whole chunks).
    pub prefill_piece: Duration,
    /// How long a changed idle slot waits while others run before its context is saved ([`BUSY_SAVE`];
    /// QUENCH6K_BUSY_SAVE_SECS).
    pub busy_save: Duration,
    pub unload_idle: Option<Duration>,
    /// The context store's tiers and the model's identity (engines with [`SlotEngine::store_id`]).
    pub store: Option<StoreOptions>,
}

/// The store's tag of an adapter scale ("" for the base model).
fn variant_tag(scale: f32) -> String {
    if scale == 0.0 { String::new() } else { format!("adapter={scale}") }
}

/// Positions before the first image that differs between a sequence's images (`held`) and a prompt's
/// (`keys`): (first position, content key), ascending.
pub(super) fn image_limit(held: &[(usize, u64)], keys: &[(usize, u64)]) -> usize {
    let same = held.iter().zip(keys).take_while(|(a, b)| a == b).count();
    match (held.get(same), keys.get(same)) {
        (Some(a), Some(b)) => a.0.min(b.0),
        (Some(a), None) => a.0,
        (None, Some(b)) => b.0,
        (None, None) => usize::MAX,
    }
}

fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// What a stored context (its tokens, snapshot positions and images) can give `prompt`: its length when
/// the prompt continues it, else its highest snapshot at or below where they part (below the prompt's
/// last token and its first changed image); and the tokens they share.
fn stored_reuse(tokens: &[i32], snaps: &[usize], images: &[(usize, u64)], prompt: &[i32], keys: &[(usize, u64)]) -> (usize, usize) {
    let common = common_prefix(tokens, prompt);
    let limit = common.min(prompt.len().saturating_sub(1)).min(image_limit(images, keys));
    let keep = if tokens.len() <= limit { tokens.len() } else { snaps.iter().copied().filter(|&a| a <= limit).max().unwrap_or(0) };
    (keep, common)
}

/// How a request drafts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Plain,
    Lookup,
    Conf,
    Count,
}

struct Req {
    job: Job,
    slot: usize,
    /// Admission order (the newest request gives way first when running requests outgrow the device).
    order: u64,
    reused: usize,
    /// Prompt tokens computed or reused so far.
    at: usize,
    /// Positions the memory plan holds.
    planned: usize,
    budget: usize,
    /// Seconds computing the prompt.
    prefill: f64,
    decode_start: Instant,
    decoding: bool,
    generated: Vec<i32>,
    hist: Vec<i32>,
    /// The next token to feed and the row of the last step it was chosen from.
    pending: i32,
    row: usize,
    mode: Mode,
    policy: DraftPolicy,
    /// Recent acceptance rate (prompt-lookup draft lengths).
    rate: f64,
    /// Drafts to verify in the next step, with their stated probabilities and drafter time.
    draft: Vec<i32>,
    conf: Vec<f32>,
    draft_secs: Option<f64>,
    /// The planned draft's batch limit, room and (counting drafters) count.
    limit: usize,
    room: usize,
    count: usize,
    drafted: usize,
    accepted: usize,
    steps: usize,
    done: Option<Finish>,
    /// Chance each draft is accepted given the ones before it, for batched steps' draft plans
    /// ([`StepCost::plan`]), and whether a draft at that position was judged yet (a position never
    /// tried is taken to be as likely as the one before it).
    q: [f64; MAX_DRAFTS],
    judged: [bool; MAX_DRAFTS],
    /// Drafts kept and accepted per drafter pass recently (drafters that state probabilities).
    kept: (f64, f64),
    /// In a batched step's plan, what a row is worth in expected tokens (None alone).
    row_value: Option<f64>,
    /// Drafters that state each draft's probability: kept and judged drafts (pseudo-counts included)
    /// per tenth of the stated probability, for batched steps (alone, the draft policy calibrates its
    /// own).
    calib: [(f64, f64); 10],
    /// Its stored context being copied onto the device (the prefill waits for it).
    restoring: Option<Restoring>,
}

impl Req {
    /// Sends a token; Some when the run is over.
    fn emit(&mut self, tok: i32, eos: &[i32], metrics: &Metrics) -> Option<Finish> {
        self.generated.push(tok);
        metrics.live[self.slot].output();
        self.hist.push(tok);
        if self.job.tx.send(Msg::Token(tok)).is_err() {
            return Some(Finish::Cancelled);
        }
        if self.job.params.stop_tokens.contains(&tok) || eos.contains(&tok) {
            return Some(Finish::Stop);
        }
        (self.generated.len() >= self.budget).then_some(Finish::Length)
    }

    /// The chance a draft stated at `conf` is accepted (given the ones before it), from this request's
    /// drafts so far.
    fn calibrated(&self, conf: f32) -> f64 {
        let (kept, judged) = self.calib[((conf.max(0.0) * 10.0) as usize).min(9)];
        kept / judged
    }

    /// The pending token already gives us one prediction. Each draft adds
    /// one more, so the last output position never needs a draft of its own.
    fn remaining_drafts(&self) -> usize {
        self.budget.saturating_sub(self.generated.len() + 1)
    }

    /// What a sequence wants from a batched step's draft plan.
    fn want(&self, max_step: usize) -> Want {
        let most = if self.mode == Mode::Plain { 0 } else { (max_step - 1).min(self.remaining_drafts()) };
        let kept = (self.mode == Mode::Conf).then_some(self.kept);
        let mut q = self.q;
        for k in 1..MAX_DRAFTS {
            if !self.judged[k] {
                q[k] = q[k - 1];
            }
        }
        Want { q, most, pass: matches!(self.mode, Mode::Conf | Mode::Count), kept }
    }

    /// Plans the next step's drafts at position `pos` (the pending token's): prompt-lookup drafts now,
    /// or the drafter pass to run (Some). `plan`: in a batched step, this sequence's most drafts and what
    /// a row is worth (None alone: the draft policy decides).
    fn plan_draft(&mut self, pos: usize, context: usize, max_step: usize, plan: Option<(usize, f64)>) -> Option<(i32, usize)> {
        self.draft.clear();
        self.conf.clear();
        self.draft_secs = None;
        // Several sequences stepping together: the batch's plan (made before this step) says which
        // sequences' drafter passes pay and what a row is worth; this sequence's drafts are those whose
        // chance, as of this step, is worth a row (drafters that state probabilities: the pass's drafts
        // are kept while they are worth a row, from about as many as the plan expects).
        let likely = |row: f64| {
            let mut p = 1.0;
            self.want(max_step).q[..(max_step - 1).min(MAX_DRAFTS)]
                .iter()
                .take_while(|&&q| {
                    p *= q;
                    p > row
                })
                .count()
        };
        let limit = match plan {
            None => max_step - 1,
            // Prompt lookup costs no pass: every 8th step a draft at least, to keep its estimate current
            // (lookups that find nothing cost nothing).
            Some((_, row)) if self.mode == Mode::Lookup => likely(row).max((self.steps % 8 == 7) as usize),
            Some((0, _)) => 0,
            Some((k, _)) if self.mode == Mode::Conf => (k + 2).min(max_step - 1),
            Some((k, row)) => likely(row).clamp(1, k),
        };
        self.row_value = plan.map(|p| p.1);
        let cap = if self.rate < 0.15 {
            1
        } else if self.rate < 0.35 {
            2
        } else if self.rate < 0.6 {
            4
        } else {
            max_step - 1
        };
        self.limit = limit;
        self.room = self.remaining_drafts().min(context.saturating_sub(pos + 1)).min(limit);
        match self.mode {
            Mode::Plain => None,
            Mode::Lookup => {
                self.draft = crate::flint::lookup_draft(&self.hist, cap.min(self.room));
                None
            }
            Mode::Conf => (self.room > 0 && (plan.is_some() || self.policy.want_draft())).then_some((self.pending, self.row)),
            Mode::Count => {
                self.count = if plan.is_some() { self.room } else { self.policy.drafts().min(self.room) };
                (self.count > 0).then_some((self.pending, self.row))
            }
        }
    }

    /// Drafts the drafter pass is to compute for this request (at most): what [`Req::take_draft`] can
    /// keep of it.
    fn pass_room(&self) -> usize {
        if self.mode == Mode::Count { self.count } else { self.room }
    }

    /// Takes the drafter's pass planned by [`Req::plan_draft`].
    fn take_draft(&mut self, d: Draft) {
        let mut tokens = d.tokens;
        match self.mode {
            Mode::Conf => {
                if !tokens.is_empty() {
                    self.conf = d.conf;
                    let conf = &self.conf[..tokens.len().min(self.conf.len())];
                    let keep = match self.row_value {
                        // Batched: drafts while their chance of being accepted is worth a row.
                        Some(row) => {
                            let mut p = 1.0;
                            conf.iter()
                                .take_while(|&&c| {
                                    p *= self.calibrated(c);
                                    p > row
                                })
                                .count()
                        }
                        None => self.policy.drafts_conf(conf),
                    };
                    tokens.truncate(keep.min(self.room));
                    self.draft_secs = Some(d.secs);
                }
            }
            _ => {
                tokens.truncate(self.count);
                self.draft_secs = (!tokens.is_empty()).then_some(d.secs);
            }
        }
        self.draft = tokens;
    }

    /// Takes a step's logits: picks and emits tokens while they match the drafts, updates the draft
    /// policy, and plans the next drafts.
    #[allow(clippy::too_many_arguments)]
    fn verify<S: SlotSampler>(
        &mut self,
        sampler: &mut S,
        src: S::Src,
        fed: Fed,
        share: f64,
        plan: Option<(usize, f64)>,
        eos: &[i32],
        context: usize,
        max_step: usize,
        metrics: &Metrics,
    ) -> Result<Verdict> {
        let draft = std::mem::take(&mut self.draft);
        sampler.fetch(src, draft.len() + 1, &self.job.params)?;
        // The step's time this sequence accounts for (all of it when it ran alone).
        let verify_secs = fed.started.elapsed().as_secs_f64() * share;
        self.steps += 1;
        self.drafted += draft.len();
        let mut j = 0;
        let done = loop {
            let tok = sampler.pick(j, &self.job.params, &self.generated);
            let done = self.emit(tok, eos, metrics);
            if done.is_none() && j < draft.len() && tok == draft[j] {
                j += 1;
                continue;
            }
            self.pending = tok;
            break done;
        };
        self.accepted += j;
        if !draft.is_empty() {
            self.rate = 0.8 * self.rate + 0.2 * (j as f64 / draft.len() as f64);
            // Prompt lookups come in runs (repeated text): their estimate follows faster.
            let w = if self.mode == Mode::Lookup { 0.25 } else { 0.1 };
            for (k, q) in self.q.iter_mut().enumerate().take(draft.len().min(j + 1)) {
                let hit = (k < j) as u8 as f64;
                *q = if self.judged[k] { *q + w * (hit - *q) } else { 0.5 * (*q + hit) };
                self.judged[k] = true;
            }
        }
        if self.mode == Mode::Conf && self.draft_secs.is_some() {
            let (kept, acc) = &mut self.kept;
            *kept += 0.2 * (draft.len() as f64 - *kept);
            *acc += 0.2 * (j as f64 - *acc);
        }
        if self.mode == Mode::Conf {
            for (k, &c) in self.conf.iter().enumerate().take(draft.len().min(j + 1)) {
                let b = &mut self.calib[((c.max(0.0) * 10.0) as usize).min(9)];
                if b.1 > 200.0 {
                    b.0 *= 0.995;
                    b.1 *= 0.995;
                }
                b.0 += (k < j) as u8 as f64;
                b.1 += 1.0;
            }
        }
        match self.mode {
            Mode::Conf => self.policy.update_conf(&self.conf, draft.len(), j, verify_secs, self.draft_secs),
            Mode::Count => self.policy.update(draft.len(), j, verify_secs, self.draft_secs),
            _ => {}
        }
        self.row = j;
        self.done = done;
        let next = if done.is_none() {
            self.plan_draft(fed.at + 1 + j, context, max_step, plan)
        } else {
            None
        };
        Ok(Verdict { keep: 1 + j, draft: next.map(|(tok, row)| (tok, row, self.pass_room())) })
    }
}

struct Sched<'a, E: SlotEngine> {
    /// A save copying an idle slot's context in the background (first: dropped, which waits for its copy,
    /// before the states it reads).
    saving: Option<Saving>,
    e: E,
    cfg: &'a Config,
    metrics: &'a Metrics,
    eos: Vec<i32>,
    drafting: Drafting,
    /// Before the states: a request's background restore ([`Restoring`]) is dropped (which waits for its
    /// copy) before the state it writes.
    reqs: Vec<Option<Req>>,
    states: Vec<Option<E::State>>,
    samplers: Vec<E::Sampler>,
    /// When each slot last served a request (the least recently used idle slot gives way first).
    used: Vec<Instant>,
    /// Slots whose prompts are being computed, in round-robin order.
    prefilling: VecDeque<usize>,
    plan_wait_logged: bool,
    /// Running and prefilling counts when the queue head exhausted reclaimable memory.
    allocation_blocked: Option<(usize, usize)>,
    cost: StepCost,
    /// What prefill calls cost (pieces while others decode: [`SlotEngine::chunk_invariant`]).
    prefill_cost: PrefillCost,
    /// Requests admitted so far.
    admitted: u64,
    stats: Option<Stats>,
    /// Batched steps since the plan last had drafts, and after how many all sequences that can draft
    /// try them once anyway (doubling while that does not pay: estimates of sequences that do not
    /// draft are not updated).
    probe: (usize, usize),
    /// When the next memory report is due.
    publisher: memory::Publisher,
    store: Option<ContextStore>,
    /// Per slot: whether its context changed since it was saved, and the stored entry it was saved as or
    /// restored from.
    dirty: Vec<bool>,
    saved_as: Vec<Option<usize>>,
}

fn is_oom(e: &anyhow::Error) -> bool {
    format!("{e:#}").contains("out of memory")
}

impl<E: SlotEngine> Sched<'_, E> {
    fn busy(&self) -> bool {
        self.reqs.iter().any(Option::is_some)
    }

    fn device_bytes(&self, i: usize) -> usize {
        self.states[i].as_ref().map_or(0, |st| self.e.device_bytes(st))
    }

    /// Positions a request's plan holds: its prompt and expected completion, plus a margin.
    fn plan_positions(&self, prompt: usize, max_tokens: usize) -> usize {
        let budget = max_tokens.min(self.cfg.context.saturating_sub(prompt));
        (prompt + budget.min(self.cfg.plan_tokens) + PLAN_MARGIN).min(self.cfg.context)
    }

    /// Whether a request's plan fits on `slot` next to the running requests' plans, from free device
    /// memory and what idle slots hold. With nothing running, any request starts.
    fn admits(&self, slot: usize, planned: usize) -> bool {
        if !self.busy() {
            return true;
        }
        let need = self.e.plan_bytes(planned).saturating_sub(self.device_bytes(slot));
        let outstanding: usize = (0..self.cfg.slots)
            .filter_map(|i| self.reqs[i].as_ref().map(|r| self.e.plan_bytes(r.planned).saturating_sub(self.device_bytes(i))))
            .sum();
        let reclaimable: usize = (0..self.cfg.slots).filter(|&i| i != slot && self.reqs[i].is_none()).map(|i| self.device_bytes(i)).sum();
        let free = self.e.free_bytes().saturating_sub(HEADROOM);
        need + outstanding <= free + reclaimable
    }

    /// Frees device memory for `keep`: mapped memory past the positions other slots hold or (decoding
    /// requests) their next step needs (growable states), else the whole state of the least recently
    /// used idle slot (its caches and its fixed buffers: an emptied state keeps nothing worth its rings).
    /// False when nothing is left.
    fn free_memory(&mut self, keep: usize) -> bool {
        self.trim_memory(Some(keep)) || self.drop_idle(keep)
    }

    /// Keep a growing slot's reservation intact. Before image processing no slot is growing, so
    /// even the selected slot can give up mappings beyond its cached prefix.
    fn trim_memory(&mut self, growing: Option<usize>) -> bool {
        if self.e.growable() {
            let before: usize = (0..self.cfg.slots).map(|i| self.device_bytes(i)).sum();
            let next_step = 2 * self.e.max_step();
            // A state being restored in the background is written to: left alone.
            for i in (0..self.cfg.slots).filter(|&i| Some(i) != growing && self.reqs[i].as_ref().is_none_or(|r| r.restoring.is_none())) {
                let decoding = self.reqs[i].as_ref().is_some_and(|r| r.decoding);
                if let Some(st) = self.states[i].as_mut() {
                    // A decoding request's next step was mapped already (decode maps every request's
                    // before the step): keep it.
                    let pos = self.e.pos(st);
                    let hold = if decoding { (pos + next_step).min(self.cfg.context) } else { pos };
                    self.e.trim(st, hold);
                }
            }
            return (0..self.cfg.slots).map(|i| self.device_bytes(i)).sum::<usize>() < before;
        }
        false
    }

    fn drop_idle(&mut self, keep: usize) -> bool {
        let lru = (0..self.cfg.slots)
            .filter(|&i| i != keep && self.reqs[i].is_none() && self.device_bytes(i) > 0)
            .min_by_key(|&i| self.used[i]);
        let Some(i) = lru else {
            return false;
        };
        self.drop_state(i);
        true
    }

    /// Drops idle slot `i`'s state (its caches and fixed buffers): its conversation is prefilled again
    /// when it goes on.
    fn drop_state(&mut self, i: usize) -> memory::Freed {
        let tokens = self.states[i].as_ref().map_or(0, |st| self.e.history(st).len());
        let bytes = self.device_bytes(i) as u64;
        // The device may still use the state's buffers.
        if let Err(e) = self.e.sync() {
            eprintln!("{} worker: {e:#}", self.e.name());
        }
        let stored = self.stash(i).and_then(|id| self.store.as_ref()?.stored_tokens(id));
        self.states[i] = None;
        self.allocation_blocked = None;
        self.dirty[i] = false;
        eprintln!(
            "{} worker: slot {i}: context of {tokens} tokens {} device memory",
            self.e.name(),
            if stored.is_some() { "moved to the context store from" } else { "dropped from" }
        );
        self.metrics.kv_bytes[i].store(self.device_bytes(i) as u64, Ordering::Relaxed);
        memory::Freed { slot: i, tokens, bytes, stored }
    }

    /// Saves idle slot `i`'s context to the store unless it holds it already (unchanged since saved or
    /// restored, or the same tokens): its entry. A save replaces the entry it extends (the same
    /// conversation, earlier).
    fn stash(&mut self, i: usize) -> Option<usize> {
        // A background save of this context: finished first (then the context is saved).
        if self.saving.as_ref().is_some_and(|sv| sv.slot == i) {
            self.finish_saving();
        }
        let store = self.store.as_mut()?;
        let st = self.states[i].as_ref()?;
        let n = self.e.pos(st);
        if n == 0 || self.reqs[i].is_some() {
            return None;
        }
        if !self.dirty[i]
            && let Some(id) = self.saved_as[i].filter(|&id| store.stored_tokens(id).is_some())
        {
            return Some(id);
        }
        let tokens = self.e.history(st).to_vec();
        let tag = variant_tag(self.e.variant(st));
        if let Some(id) = store.entry_id(&tokens, &tag) {
            (self.dirty[i], self.saved_as[i]) = (false, Some(id));
            return Some(id);
        }
        let t = Instant::now();
        let saved = match self.e.sync().and_then(|()| self.e.save(st)) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{} worker: slot {i}: saving the context: {e:#}", self.e.name());
                return None;
            }
        };
        let copy = t.elapsed().as_secs_f64();
        self.store_saved(i, tokens, tag, saved, format!("copy {copy:.2}s"), t)
    }

    /// Puts slot `i`'s saved context (`tokens`, variant `tag`) into the store: its entry. It replaces the entry
    /// it extends (the same conversation, earlier). `how`: for the log line; `t`: when the save began.
    fn store_saved(&mut self, i: usize, tokens: Vec<i32>, tag: String, saved: Saved, how: String, t: Instant) -> Option<usize> {
        let store = self.store.as_mut()?;
        let n = tokens.len();
        let meta = json!({"snaps": saved.snaps, "images": saved.images, "engine": saved.meta}).to_string();
        let bytes = saved.data.len();
        let id = match store.insert_meta(tokens.clone(), &tag, meta, saved.data) {
            Ok(Some(id)) => id,
            Ok(None) => {
                eprintln!("{} worker: slot {i}: a context of {n} tokens ({} MiB) does not fit the context store", self.e.name(), bytes >> 20);
                return None;
            }
            Err(e) => {
                eprintln!("{} worker: slot {i}: storing the context: {e:#}", self.e.name());
                return None;
            }
        };
        if let Some(old) = self.saved_as[i].filter(|&old| old != id) {
            let extended = store.entries(&tag).any(|(e, toks, _)| e == old && tokens.starts_with(toks));
            if extended && let Err(e) = store.remove(old) {
                eprintln!("{} worker: removing a stored context: {e:#}", self.e.name());
            }
        }
        (self.dirty[i], self.saved_as[i]) = (false, Some(id));
        eprintln!(
            "{} worker: slot {i}: context of {n} tokens saved to the context store ({} MiB: {how}, {:.2}s in all)",
            self.e.name(),
            bytes >> 20,
            t.elapsed().as_secs_f64()
        );
        Some(id)
    }

    /// Starts saving idle slot `i`'s changed context in the background (engines that can; at most one at a
    /// time): whether it started. The slot's state then stays as it is until the save is finished
    /// ([`Sched::poll_saving`], [`Sched::stash`]) or cancelled ([`Sched::cancel_saving`]).
    fn start_saving(&mut self, i: usize) -> bool {
        if self.saving.is_some() || self.reqs[i].is_some() {
            return false;
        }
        let (Some(store), Some(st)) = (self.store.as_ref(), self.states[i].as_ref()) else { return false };
        if self.e.pos(st) == 0 {
            return false;
        }
        let tokens = self.e.history(st).to_vec();
        let tag = variant_tag(self.e.variant(st));
        if let Some(id) = store.entry_id(&tokens, &tag) {
            (self.dirty[i], self.saved_as[i]) = (false, Some(id));
            return true;
        }
        match self.e.save_background(st) {
            Ok(Some((saved, job))) => {
                self.saving = Some(Saving { slot: i, saved, job, tokens, tag, started: Instant::now() });
                true
            }
            Ok(None) => false,
            Err(e) => {
                eprintln!("{} worker: slot {i}: saving the context: {e:#}", self.e.name());
                // Not again until it changes.
                self.dirty[i] = false;
                true
            }
        }
    }

    /// Stores the background save once its copy is over.
    fn poll_saving(&mut self) {
        if self.saving.as_ref().is_some_and(|sv| sv.job.done()) {
            self.finish_saving();
        }
    }

    /// Waits for the background save and stores it.
    fn finish_saving(&mut self) {
        let Some(sv) = self.saving.take() else { return };
        let i = sv.slot;
        match sv.job.wait() {
            Ok(data) => {
                let copy = sv.started.elapsed().as_secs_f64();
                let saved = Saved { data, ..sv.saved };
                self.store_saved(i, sv.tokens, sv.tag, saved, format!("copied in the background in {copy:.2}s"), sv.started);
            }
            Err(e) => {
                eprintln!("{} worker: slot {i}: saving the context: {e:#}", self.e.name());
                self.dirty[i] = false;
            }
        }
        self.publish_memory(true);
    }

    /// Cancels a background save of slot `i` (its state is about to change); the context stays changed.
    fn cancel_saving(&mut self, i: usize) {
        if self.saving.as_ref().is_some_and(|sv| sv.slot == i) {
            let sv = self.saving.take().unwrap();
            eprintln!("{} worker: slot {i}: background save cancelled after {:.2}s", self.e.name(), sv.started.elapsed().as_secs_f64());
        }
    }

    /// Replaces slot `slot`'s context (its variant set) with stored entry `id`.
    /// `background`: the copy may run beside the other requests' steps (engines that can): then Copying, and
    /// the state is the stored context's once the copy is done.
    fn restore(&mut self, slot: usize, id: usize, background: bool) -> Result<Restore> {
        let store = self.store.as_mut().expect("store");
        let meta = store.meta(id).map(str::to_string).ok_or_else(|| anyhow::anyhow!("the stored context is gone"))?;
        let (tokens, data) = store.get(id)?;
        let meta: Value = serde_json::from_str(&meta)?;
        let n = tokens.len();
        self.with_memory(slot, |e, st| e.reserve(st, n))?;
        if background && let Some(ranges) = self.with_memory(slot, |e, st| e.load_ranges(st, &tokens, &meta["engine"]))? {
            return match self.e.copy_in(data, ranges) {
                Ok(copy) => Ok(Restore::Copying(copy, n)),
                Err(err) => {
                    self.e.reset(self.states[slot].as_mut().unwrap());
                    Err(err)
                }
            };
        }
        self.with_memory(slot, |e, st| e.load(st, &tokens, &meta["engine"], data.as_slice()))?;
        (self.dirty[slot], self.saved_as[slot]) = (false, Some(id));
        Ok(Restore::Done(n))
    }

    /// Ends `slot`'s background restore (waiting for its copy): its state is the stored context's, or empty
    /// when the copy failed; then the prompt's reuse as at admission.
    fn finish_restore(&mut self, slot: usize) {
        let r = self.reqs[slot].as_mut().unwrap();
        let rs = r.restoring.take().unwrap();
        let ids = r.job.ids.clone();
        let note = match rs.copy.wait() {
            Ok(()) => {
                (self.dirty[slot], self.saved_as[slot]) = (false, Some(rs.id));
                format!("restored {} from the context store in {:.2}s beside other requests' steps", rs.n, rs.started.elapsed().as_secs_f64())
            }
            Err(e) => {
                eprintln!("{} worker: slot {slot}: restoring a stored context: {e:#}", self.e.name());
                self.e.reset(self.states[slot].as_mut().unwrap());
                "restoring the stored context failed".to_string()
            }
        };
        let reused = {
            let st = self.states[slot].as_mut().unwrap();
            self.e.rewind(st, &ids)
        };
        let reused = match reused {
            Ok(b) => b,
            Err(e) => {
                self.fail(slot, &e);
                return;
            }
        };
        eprintln!("{}", self.reuse_line(slot, &ids, reused, &rs.held, rs.images, rs.stored, Some(note)));
        self.dirty[slot] = true;
        let r = self.reqs[slot].as_mut().unwrap();
        r.reused = reused;
        r.at = reused;
        r.prefill = rs.started.elapsed().as_secs_f64();
        self.metrics.live[slot].prefill(reused, reused);
        if let Some(cb) = &r.job.params.progress {
            (cb.0)(reused, reused);
        }
    }

    /// The stored context of variant `tag` that gives `prompt` the most: (entry, positions it gives, tokens
    /// shared).
    fn stored_best(&self, prompt: &[i32], tag: &str, keys: &[(usize, u64)]) -> Option<(usize, usize, usize)> {
        let store = self.store.as_ref()?;
        let mut best: Option<(usize, usize, usize)> = None;
        for (id, tokens, meta) in store.entries(tag) {
            if tokens.first() != prompt.first() {
                continue;
            }
            let m: Value = serde_json::from_str(meta).unwrap_or_default();
            let snaps: Vec<usize> = serde_json::from_value(m["snaps"].clone()).unwrap_or_default();
            let images: Vec<(usize, u64)> = serde_json::from_value(m["images"].clone()).unwrap_or_default();
            let (keep, common) = stored_reuse(tokens, &snaps, &images, prompt, keys);
            if best.is_none_or(|b| (keep, common) > (b.1, b.2)) {
                best = Some((id, keep, common));
            }
        }
        best
    }

    /// Saves every idle slot's changed context (the most recently used first, for at most `limit`), then
    /// writes the store's host tier to disk.
    fn persist(&mut self, limit: Duration) {
        if self.store.is_none() {
            return;
        }
        let t = Instant::now();
        let mut order: Vec<usize> = (0..self.cfg.slots).filter(|&i| self.dirty[i] && self.reqs[i].is_none()).collect();
        order.sort_by_key(|&i| Reverse(self.used[i]));
        let mut left = 0;
        for i in order {
            if t.elapsed() >= limit {
                left += 1;
                continue;
            }
            self.stash(i);
        }
        if left > 0 {
            eprintln!("{} worker: {left} changed context(s) not saved: out of time", self.e.name());
        }
        if let Some(store) = self.store.as_mut()
            && let Err(e) = store.persist()
        {
            eprintln!("{} worker: writing stored contexts: {e:#}", self.e.name());
        }
    }

    /// Saves one changed idle slot's context once it has been idle `after` (longer for a large one: see
    /// SAVE_WAIT_COPIES).
    fn save_idle(&mut self, after: Duration) {
        if self.store.is_none() {
            return;
        }
        let wait = |b: usize| after.max(Duration::from_secs_f64(SAVE_WAIT_COPIES * b as f64 / SAVE_RATE));
        let due = (0..self.cfg.slots)
            .filter(|&i| self.dirty[i] && self.reqs[i].is_none() && self.used[i].elapsed() >= wait(self.device_bytes(i)))
            .min_by_key(|&i| self.used[i]);
        if let Some(i) = due {
            // While others run, a save that can copy in the background does (one at a time): their steps
            // go on meanwhile.
            if self.busy() && (self.saving.is_some() || self.start_saving(i)) {
                return;
            }
            if self.stash(i).is_none() {
                // Not storable (too big, an error): not again until it changes.
                self.dirty[i] = false;
            }
            self.publish_memory(true);
        }
    }

    /// The slots' memory for a report.
    fn slot_reports(&self) -> Vec<memory::SlotReport> {
        (0..self.cfg.slots)
            .map(|i| {
                let running = self.reqs[i].is_some();
                memory::SlotReport {
                    kv_bytes: self.device_bytes(i) as u64,
                    snapshot_bytes: 0,
                    tokens: self.states[i].as_ref().map_or(0, |st| self.e.history(st).len()) as u64,
                    running,
                    idle_seconds: if running { 0.0 } else { self.used[i].elapsed().as_secs_f64() },
                }
            })
            .collect()
    }

    /// Drops the states of `slots` that are idle and hold memory.
    fn release(&mut self, slots: &[usize]) -> Vec<memory::Freed> {
        let idle: Vec<usize> = slots.iter().copied().filter(|&i| self.reqs[i].is_none() && self.states[i].is_some()).collect();
        idle.into_iter().map(|i| self.drop_state(i)).collect()
    }

    /// Moves out the idle contexts the limits (--idle-context-gib, --idle-context-minutes) do not allow.
    fn enforce_limits(&mut self) {
        let (cap, idle) = self.metrics.memory.limits.get();
        if cap.is_none() && idle.is_none() {
            return;
        }
        let over = memory::over_limits(&self.slot_reports(), cap, idle);
        if !over.is_empty() {
            self.release(&over);
            self.publish_memory(true);
        }
    }

    /// Publishes the memory report when due (`changed`: now).
    fn publish_memory(&mut self, changed: bool) {
        let shape = (0..self.cfg.slots).map(|i| (self.reqs[i].is_some(), self.states[i].is_some()));
        if self.publisher.due(changed, shape) {
            let store = self.store.as_ref().map(|s| {
                let u = s.usage();
                memory::StoreReport {
                    entries: u.entries,
                    host_bytes: u.host_bytes as u64,
                    host_limit: u.host_limit as u64,
                    disk: u.disk,
                    disk_bytes: u.disk_bytes as u64,
                }
            });
            self.metrics.memory.publish(memory::Report::measure(self.slot_reports(), store, self.e.device_memory()));
        }
    }

    /// Positions one sequence could hold with every other slot's memory given up: free device memory
    /// (less the headroom) and what all states hold now.
    fn positions_alone(&self) -> usize {
        let held: usize = (0..self.cfg.slots).map(|i| self.device_bytes(i)).sum();
        positions_in(self.e.free_bytes() + held, self.cfg.context, |p| self.e.plan_bytes(p))
    }

    /// Why memory ran out on `slot` at `positions`.
    fn memory_note(&self, slot: usize, positions: usize) -> String {
        let others = (0..self.cfg.slots).filter(|&i| i != slot && self.reqs[i].is_some()).count();
        if others > 0 {
            format!(
                "slot {slot}: device memory for {positions} positions is held by {others} running request(s) (this request is the newest{})",
                if self.beyond_plan(slot) { " beyond its plan" } else { "" }
            )
        } else {
            format!(
                "slot {slot}: device memory is full at {positions} positions: one sequence fits about {} positions on this device (--context {})",
                self.positions_alone(),
                self.cfg.context
            )
        }
    }

    /// Whether running request `slot` has grown beyond the positions its admission planned for.
    fn beyond_plan(&self, slot: usize) -> bool {
        match (&self.reqs[slot], &self.states[slot]) {
            (Some(r), Some(st)) => self.e.pos(st) + 2 * self.e.max_step() > r.planned,
            _ => false,
        }
    }

    /// The running request that gives way when running requests outgrow the device: the newest one
    /// beyond its plan, else the newest one (`slot` among them).
    fn gives_way(&self) -> Option<usize> {
        let running = || (0..self.cfg.slots).filter(|&i| self.reqs[i].is_some());
        let order = |i: &usize| self.reqs[*i].as_ref().map_or(0, |r| r.order);
        running().filter(|&i| self.beyond_plan(i)).max_by_key(order).or_else(|| running().max_by_key(order))
    }

    /// Runs `f` on `slot`'s state, freeing memory elsewhere while it fails for lack of it: idle slots'
    /// memory first, then the running request that gives way ([`Sched::gives_way`]; when that is `slot`'s
    /// own, the error).
    fn with_memory<T>(&mut self, slot: usize, mut f: impl FnMut(&mut E, &mut E::State) -> Result<T>) -> Result<T> {
        loop {
            let st = self.states[slot].as_mut().expect("slot state");
            match f(&mut self.e, st) {
                Err(e) if is_oom(&e) => {
                    if self.free_memory(slot) {
                        continue;
                    }
                    // Restoring an idle slot during admission is optional. It must never displace
                    // a running request when a stored context turns out to be too large.
                    if self.reqs[slot].is_none() {
                        return Err(e);
                    }
                    let pos = self.states[slot].as_ref().map_or(0, |st| self.e.pos(st));
                    match self.gives_way() {
                        Some(v) if v != slot => {
                            let note = self.give_way_note(v, slot, pos);
                            self.fail(v, &anyhow::anyhow!("{note}"));
                            // Its memory goes now (it is idle, but the most recently used).
                            let _ = self.e.sync();
                            self.states[v] = None;
                            self.metrics.kv_bytes[v].store(0, Ordering::Relaxed);
                        }
                        _ => return Err(e.context(self.memory_note(slot, pos))),
                    }
                }
                r => return r,
            }
        }
    }

    /// Why running request `v` ended for `slot`'s memory at `pos` positions.
    fn give_way_note(&self, v: usize, slot: usize, pos: usize) -> String {
        let (r, at) = (self.reqs[v].as_ref().unwrap(), self.states[v].as_ref().map_or(0, |st| self.e.pos(st)));
        format!(
            "device memory is full: slot {v} stopped at {at} positions ({}) so that slot {slot} can go on at {pos} positions; {} requests were running",
            if self.beyond_plan(v) {
                format!("the newest request beyond its plan of {} positions", r.planned)
            } else {
                "the newest request".to_string()
            },
            self.reqs.iter().flatten().count()
        )
    }

    /// Gives `slot` a state, freeing memory elsewhere while the device is full.
    fn ensure_state(&mut self, slot: usize) -> Result<()> {
        if self.states[slot].is_some() {
            return Ok(());
        }
        loop {
            match self.e.new_state(self.cfg.context) {
                Ok(st) => {
                    let bytes = self.e.device_bytes(&st);
                    eprintln!(
                        "{} worker: slot {slot}: state {:.2} GiB for {} tokens",
                        self.e.name(),
                        bytes as f64 / (1u64 << 30) as f64,
                        self.cfg.context
                    );
                    self.states[slot] = Some(st);
                    return Ok(());
                }
                Err(e) if is_oom(&e) => {
                    if !self.free_memory(slot) {
                        return Err(e);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Vision scratch space is transient and isn't part of the token plan. Reclaim on demand,
    /// keeping the selected prefix until the other idle slots have given up their memory.
    fn prepare_images(&mut self, slot: usize, job: &Job) -> Result<()> {
        loop {
            let st = self.states[slot].as_mut().unwrap();
            let Err(e) = self.e.images(st, &job.ids, &job.params.images) else {
                return Ok(());
            };
            if !is_oom(&e) || job.tx.is_closed() {
                return Err(e);
            }
            if self.trim_memory(None) || self.drop_idle(slot) {
                continue;
            }
            // Even the selected slot is still idle. Save its prefix for restoration after
            // encoding. If it cannot be saved, prefer waiting for a running request to finish.
            if !self.e.growable() || self.e.pos(self.states[slot].as_ref().unwrap()) == 0 {
                return Err(e);
            }
            if self.stash(slot).is_none() && self.busy() {
                return Err(e);
            }
            let before = self.device_bytes(slot);
            self.e.trim(self.states[slot].as_mut().unwrap(), 0);
            if self.device_bytes(slot) >= before {
                return Err(e);
            }
        }
    }

    /// Ends `slot`'s request with an error; its state starts over.
    fn fail(&mut self, slot: usize, e: &anyhow::Error) {
        let Some(mut r) = self.reqs[slot].take() else {
            return;
        };
        // A restore's copy ends before the state starts over.
        drop(r.restoring.take());
        eprintln!(
            "{} worker: slot {slot}, prompt {}, {} generated: {e:#}",
            self.e.name(),
            r.job.ids.len(),
            r.generated.len()
        );
        self.prefilling.retain(|&s| s != slot);
        if let Some(st) = self.states[slot].as_mut() {
            self.e.reset(st);
        }
        self.used[slot] = Instant::now();
        self.metrics.live[slot].end(true);
        let _ = r.job.tx.send(Msg::Error(format!("{e:#}")));
    }

    /// Ends `slot`'s request.
    fn complete(&mut self, slot: usize) {
        let Some(r) = self.reqs[slot].take() else {
            return;
        };
        let finish = r.done.unwrap_or(Finish::Cancelled);
        let secs = r.decode_start.elapsed().as_secs_f64();
        let n = r.generated.len();
        let spec_note = if r.mode != Mode::Plain && r.steps > 0 {
            let kind = match r.mode {
                Mode::Lookup => "lookup",
                _ => "drafter",
            };
            format!(
                ", {kind} {}/{} drafts accepted, {:.2} tokens/step",
                r.accepted,
                r.drafted,
                n.saturating_sub(1) as f64 / r.steps as f64
            )
        } else {
            String::new()
        };
        let prompt = r.job.ids.len();
        eprintln!(
            "done: slot {slot}, prompt {prompt} ({} reused) prefill {:.2}s ({:.0} tok/s), {n} generated in {secs:.2}s ({:.1} tok/s){spec_note}, {finish:?}",
            r.reused,
            r.prefill,
            (prompt - r.reused) as f64 / r.prefill.max(1e-9),
            n.saturating_sub(1) as f64 / secs.max(1e-9),
        );
        self.metrics.done(slot, prompt, r.reused, n, r.prefill, secs);
        self.metrics.live[slot].end(false);
        self.used[slot] = Instant::now();
        let _ = r.job.tx.send(Msg::Done(finish, r.reused));
    }

    /// The reuse line of a request admitted on `slot` (counts and positions only): what it reused, the slot
    /// and the stored context that share the most with its prompt, and why less was reused. `held`: per slot
    /// (tokens shared, held, busy, same variant) before admission; `images`: where the slot's images and the
    /// prompt's first differ; `stored`: the best stored context (entry, usable, shared).
    #[allow(clippy::too_many_arguments)]
    fn reuse_line(
        &self,
        slot: usize,
        prompt: &[i32],
        reused: usize,
        held: &[(usize, usize, bool, bool)],
        images: usize,
        stored: Option<(usize, usize, usize)>,
        restored: Option<String>,
    ) -> String {
        let len = prompt.len();
        let (common, had, _, same) = held[slot];
        let mut line = format!("reuse: {} slot {slot}, prompt {len}: reused {reused}", self.e.name());
        let mut why: Vec<String> = Vec::new();
        match &restored {
            Some(note) if note.starts_with("restored") => line += &format!(" ({note})"),
            Some(note) => why.push(note.clone()),
            None => line += &format!(" (slot held {had}, {common} in common)"),
        }
        let best = (0..held.len()).filter(|&i| i != slot && held[i].0 > 0).max_by_key(|&i| (held[i].0, Reverse(i)));
        if let Some(k) = best {
            let (c, h, busy, same_k) = held[k];
            line += &format!("; best other slot {k}: {c} of {h} in common");
            if c.min(len - 1) > reused {
                why.push(if !same_k {
                    format!("slot {k} holds the other adapter variant")
                } else if busy {
                    format!("slot {k} is busy")
                } else {
                    format!("slot {k} shares only a beginning with its conversation")
                });
            }
        }
        if let Some((_, keep, c)) = stored {
            line += &format!("; best stored: {c} in common, {keep} usable");
            if restored.is_none() && keep > reused {
                why.push("the stored context gives too little more to restore".into());
            }
        }
        if restored.is_none() {
            if !same && had > 0 {
                why.push("the slot held the other adapter variant".into());
            } else {
                let ideal = common.min(len - 1);
                if images < ideal && reused <= images {
                    why.push(format!("image changed at {images}"));
                }
                let limit = ideal.min(images);
                if reused < limit {
                    why.push(format!("{limit} wanted: {}", self.e.rewind_limit()));
                }
            }
        }
        if !why.is_empty() {
            line += &format!("; less: {}", why.join(", "));
        }
        line
    }

    fn running_counts(&self) -> (usize, usize) {
        (self.reqs.iter().flatten().count(), self.prefilling.len())
    }

    /// An actual allocation failed even after reclamation. Wait for a prefill to release its
    /// image rows or a running request to leave, instead of retrying at every token.
    fn wait_for_allocation(&mut self, job: &Job, e: &anyhow::Error) -> bool {
        if !is_oom(e) || !self.busy() {
            return false;
        }
        self.allocation_blocked = Some(self.running_counts());
        eprintln!("{} worker: request of {} prompt tokens waits for device memory: {e:#}", self.e.name(), job.ids.len());
        true
    }

    /// Starts queued requests on free slots while their plans fit.
    fn admit(&mut self, queue: &mut VecDeque<Job>) {
        while let Some(job) = queue.front() {
            if job.tx.is_closed() {
                self.allocation_blocked = None;
                self.plan_wait_logged = false;
                queue.pop_front();
                self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
                continue;
            }
            if self.allocation_blocked.is_some_and(|counts| counts == self.running_counts()) {
                break;
            }
            self.allocation_blocked = None;
            if job.ids.is_empty() || job.ids.len() >= self.cfg.context {
                let job = queue.pop_front().unwrap();
                self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
                let msg = if job.ids.is_empty() {
                    "empty prompt".to_string()
                } else {
                    format!("prompt of {} tokens exceeds the context of {}", job.ids.len(), self.cfg.context)
                };
                let _ = job.tx.send(Msg::Error(msg));
                continue;
            }
            // The free slot whose conversation the request continues (it holds the most of the prompt,
            // at least half of what it holds), else the least recently used one: a slot is not taken
            // from another conversation for a shared beginning (a system prompt, a template header).
            let free = (0..self.cfg.slots)
                .filter(|&i| self.reqs[i].is_none())
                .max_by_key(|&i| {
                    let (common, held) = self.states[i].as_ref().map_or((0, 0), |st| {
                        let h = self.e.history(st);
                        // A conversation of the other variant (base or adapted) is not continued.
                        let same = self.e.variant(st) == job.params.adapter_scale;
                        (if same { h.iter().zip(&job.ids).take_while(|(a, b)| a == b).count() } else { 0 }, h.len())
                    });
                    let continues = if 2 * common >= held { common.min(job.ids.len() - 1) } else { 0 };
                    (continues, Reverse(self.used[i]), Reverse(i))
                });
            let Some(slot) = free else {
                break;
            };
            let planned = self.plan_positions(job.ids.len(), job.params.max_tokens);
            if !self.admits(slot, planned) {
                if !self.plan_wait_logged {
                    eprintln!("{} worker: request of {} prompt tokens waits for device memory", self.e.name(), job.ids.len());
                    self.plan_wait_logged = true;
                }
                break;
            }
            self.plan_wait_logged = false;
            if let Err(e) = self.ensure_state(slot) {
                if self.wait_for_allocation(job, &e) {
                    break;
                }
                let job = queue.pop_front().unwrap();
                self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
                eprintln!("{} worker: slot {slot}, prompt {}: {e:#}", self.e.name(), job.ids.len());
                let _ = job.tx.send(Msg::Error(format!("{e:#}")));
                continue;
            }
            // A prompt whose caches cannot fit on the device even alone fails now (growable states:
            // the per-request limit is memory, not only --context). After the slot has its state, so
            // that the engine knows a state's fixed size.
            if self.e.growable() && !self.busy() && job.ids.len() + 1 > self.positions_alone() {
                let job = queue.pop_front().unwrap();
                self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
                let msg = format!(
                    "prompt of {} tokens does not fit in device memory: one sequence fits about {} positions on this device (--context {})",
                    job.ids.len(),
                    self.positions_alone(),
                    self.cfg.context
                );
                eprintln!("{} worker: {msg}", self.e.name());
                let _ = job.tx.send(Msg::Error(msg));
                continue;
            }
            // What every slot holds of the prompt (for the reuse line): tokens shared, held, busy, same
            // variant; and the images of the slot's conversation.
            let scale = job.params.adapter_scale;
            let held: Vec<(usize, usize, bool, bool)> = (0..self.cfg.slots)
                .map(|i| {
                    self.states[i].as_ref().map_or((0, 0, false, true), |st| {
                        let h = self.e.history(st);
                        (common_prefix(h, &job.ids), h.len(), self.reqs[i].is_some(), self.e.variant(st) == scale)
                    })
                })
                .collect();
            let held_images = self.states[slot].as_ref().map_or(Vec::new(), |st| self.e.held_images(st));
            // The slot's conversation into the store before this request overwrites much of it.
            let (common, had, _, same) = held[slot];
            let upper = if same { common.min(job.ids.len() - 1) } else { 0 };
            if self.dirty[slot] && had > upper + self.e.chunk() {
                self.stash(slot);
            }
            // A background save of the slot's context: not needed (the request continues it), or over.
            self.cancel_saving(slot);
            if let Err(e) = self.e.set_variant(self.states[slot].as_mut().unwrap(), job.params.adapter_scale) {
                let job = queue.pop_front().unwrap();
                self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
                eprintln!("{} worker: slot {slot}, adapter: {e:#}", self.e.name());
                let _ = job.tx.send(Msg::Error(format!("{e:#}")));
                continue;
            }
            if let Err(e) = self.prepare_images(slot, job) {
                if self.wait_for_allocation(job, &e) {
                    break;
                }
                let job = queue.pop_front().unwrap();
                self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
                eprintln!("{} worker: slot {slot}, images: {e:#}", self.e.name());
                let _ = job.tx.send(Msg::Error(format!("images: {e:#}")));
                continue;
            }
            let job = queue.pop_front().unwrap();
            self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
            self.used[slot] = Instant::now();
            self.metrics.live[slot].begin(job.ids.len(), job.model);
            let t0 = Instant::now();
            let keys = self.e.prompt_images();
            let mut reused = {
                let st = self.states[slot].as_mut().unwrap();
                self.e.rewind(st, &job.ids)
            };
            // A stored context that gives the prompt clearly more is restored (a copy over the host link
            // costs far less per position than computing it).
            let stored = self.stored_best(&job.ids, &variant_tag(scale), &keys);
            let mut restore_note = None;
            let mut restoring = None;
            if let (Ok(b), Some((id, keep, _))) = (&reused, stored)
                && keep > *b + (keep / 32).max(self.e.chunk() / 8)
            {
                let t = Instant::now();
                // While others decode, the copy runs beside their steps (engines that can), the request
                // waiting for it in its prefill turns.
                let others = self.reqs.iter().flatten().any(|r| r.decoding);
                restore_note = Some(match self.restore(slot, id, others) {
                    Ok(Restore::Done(n)) => format!("restored {n} from the context store in {:.2}s", t.elapsed().as_secs_f64()),
                    Ok(Restore::Copying(copy, n)) => {
                        let images = image_limit(&held_images, &keys);
                        restoring = Some(Restoring { copy, id, n, started: t, held: held.clone(), images, stored });
                        String::new()
                    }
                    // The state is as rewound, or emptied by a load that failed (its image rows kept).
                    Err(e) => {
                        eprintln!("{} worker: slot {slot}: restoring a stored context: {e:#}", self.e.name());
                        "restoring the stored context failed".to_string()
                    }
                });
                if restoring.is_none() {
                    let st = self.states[slot].as_mut().unwrap();
                    reused = self.e.rewind(st, &job.ids);
                }
            }
            if restoring.is_none()
                && let Ok(b) = &reused
            {
                let line = self.reuse_line(slot, &job.ids, *b, &held, image_limit(&held_images, &keys), stored, restore_note);
                eprintln!("{line}");
            }
            self.dirty[slot] = true;
            let d = &self.drafting;
            let mode = if !job.mtp {
                Mode::Plain
            } else {
                match d.kind {
                    Drafter::Conf => Mode::Conf,
                    Drafter::Count => Mode::Count,
                    Drafter::None if d.lookup => Mode::Lookup,
                    Drafter::None => Mode::Plain,
                }
            };
            let budget = job.params.max_tokens.min(self.cfg.context - job.ids.len()).max(1);
            self.admitted += 1;
            let r = Req {
                hist: job.ids.clone(),
                job,
                slot,
                order: self.admitted,
                reused: 0,
                at: 0,
                planned,
                budget,
                prefill: 0.0,
                decode_start: Instant::now(),
                decoding: false,
                generated: Vec::new(),
                pending: 0,
                row: 0,
                mode,
                policy: DraftPolicy::new(d.drafts, d.costs.0, d.costs.1, d.costs.2),
                rate: 0.5,
                draft: Vec::new(),
                conf: Vec::new(),
                draft_secs: None,
                limit: 0,
                room: 0,
                count: 0,
                drafted: 0,
                accepted: 0,
                steps: 0,
                done: None,
                q: [0.6; MAX_DRAFTS],
                judged: [false; MAX_DRAFTS],
                kept: (2.0, 1.6),
                row_value: None,
                // Prior: stated probabilities are taken at 80 %, worth 4 drafts per tenth.
                calib: std::array::from_fn(|i| (4.0 * 0.8 * (i as f64 + 0.5) / 10.0, 4.0)),
                restoring: None,
            };
            self.reqs[slot] = Some(r);
            if let Some(rs) = restoring {
                // Its reuse once the copy is done ([`Sched::finish_restore`]).
                self.reqs[slot].as_mut().unwrap().restoring = Some(rs);
                self.prefilling.push_back(slot);
                continue;
            }
            match reused {
                Ok(reused) => {
                    let r = self.reqs[slot].as_mut().unwrap();
                    r.reused = reused;
                    r.at = reused;
                    r.prefill = t0.elapsed().as_secs_f64();
                    self.metrics.live[slot].prefill(reused, reused);
                    // Prefill begins: the client can tell it from waiting for a slot.
                    if let Some(cb) = &r.job.params.progress {
                        (cb.0)(reused, reused);
                    }
                    self.prefilling.push_back(slot);
                }
                Err(e) => self.fail(slot, &e),
            }
        }
    }

    /// One engine call, including sampling and drafting if it finishes the prompt. The logits
    /// and hidden rows in the shared workspace must be consumed before another slot runs.
    /// `piece`: the call's time while others decode (engines that may cut chunks), else a chunk.
    /// Returns the slot to rotate on the next turn if this prompt still has work.
    fn advance(&mut self, merge_chunks: bool, piece: Option<Duration>) -> Option<usize> {
        let slot = self.prefilling[0];
        if self.reqs[slot].as_ref().unwrap().job.tx.is_closed() {
            // The client went away; the chunks computed so far stay cached (a restore being copied: the
            // state starts over).
            self.prefilling.pop_front();
            let restoring = self.reqs[slot].as_mut().unwrap().restoring.take().is_some();
            if let Some(st) = self.states[slot].as_mut() {
                if restoring {
                    self.e.reset(st);
                }
                self.e.release(st);
            }
            self.reqs[slot] = None;
            self.used[slot] = Instant::now();
            self.metrics.live[slot].end(false);
            return None;
        }
        if let Some(rs) = &self.reqs[slot].as_ref().unwrap().restoring {
            // Its stored context still being copied: its turn goes to the others (or, with nobody decoding,
            // to waiting for the copy).
            let others = self.reqs.iter().flatten().any(|r| r.decoding);
            if rs.copy.done() || !others {
                self.finish_restore(slot);
            }
            return self.reqs[slot].is_some().then_some(slot);
        }
        let t = Instant::now();
        let r = self.prefill_slice(slot, merge_chunks, piece);
        if let Some(r) = self.reqs[slot].as_mut() {
            r.prefill += t.elapsed().as_secs_f64();
        }
        match r {
            Ok(None) => return Some(slot),
            Ok(Some(src)) => {
                self.prefilling.pop_front();
                if let Err(e) = self.first_token(slot, src) {
                    self.fail(slot, &e);
                } else if self.reqs[slot].as_ref().is_some_and(|r| r.done.is_some()) {
                    self.complete(slot);
                }
            }
            Err(e) => self.fail(slot, &e),
        }
        None
    }

    /// Where a call from `at` that would end at `end` (a chunk's end or the prompt's) ends when it is to
    /// take about `target` ([`SlotEngine::chunk_invariant`] engines; others: at `end`).
    fn piece_end(&self, at: usize, end: usize, target: Duration) -> usize {
        let Some(Pieces { granule, min }) = self.e.chunk_invariant() else {
            return end;
        };
        let want = if self.prefill_cost.calls == 0 {
            // Nothing measured yet: an eighth of a chunk.
            (self.e.chunk() / 8).max(1)
        } else {
            self.prefill_cost.tokens_for(target.as_secs_f64(), at)
        };
        cut(at, end, want, Pieces { granule, min })
    }

    /// Some(logits of the prompt's last token) once the prompt is done.
    #[allow(clippy::type_complexity)]
    fn prefill_slice(&mut self, slot: usize, merge_chunks: bool, piece: Option<Duration>) -> Result<Option<<E::Sampler as SlotSampler>::Src>> {
        let chunk = self.e.chunk();
        let r = self.reqs[slot].as_ref().unwrap();
        let (at, len) = (r.at, r.job.ids.len());
        if at == len {
            // A prompt is never fully cached: rewind keeps at most all but its last token.
            anyhow::bail!("nothing to prefill");
        }
        // Chunks end at multiples of the chunk size (or the prompt's end) whatever was reused, so a
        // prompt's prefill is the same computation however much of it was cached.
        let mut end = ((at / chunk + 1) * chunk).min(len);
        // Alone: several whole chunks in one call, ending at the same
        // multiples of the chunk size, except a sequence's first chunk (where an engine may keep its
        // lowest snapshot) and the chunk holding the prompt's last token (see below).
        if merge_chunks && at > 0 && at.is_multiple_of(chunk) && end == at + chunk {
            end = at + (self.e.max_prefill() / chunk).min((len - at - 1) / chunk).max(1) * chunk;
        }
        // While others decode, engines whose calls may end inside a chunk with the same bits take it in
        // pieces of about `piece` each: the decoding requests wait that long at most, not a whole chunk.
        if let Some(target) = piece {
            end = self.piece_end(at, end, target);
        }
        let last = end == len;
        let ids = r.job.ids[at..end].to_vec();
        self.with_memory(slot, |e, st| e.reserve(st, end))?;
        // Before the prompt's last call (at most one chunk): a snapshot, so that the same prompt
        // again (a retry, a regenerated answer) or one that branches after this point reuses all
        // but that chunk. Engines whose recurrent state goes back only to snapshots would otherwise
        // have none below the prompt's end (rewind keeps at most all but the last token).
        if last && at > 0 {
            self.with_memory(slot, |e, st| e.snapshot(st))?;
        }
        // A chunk that ran out of memory after it advanced the sequence (an engine allocating at a
        // boundary) is not fed again.
        let started = Instant::now();
        let src = self.with_memory(slot, |e, st| {
            anyhow::ensure!(e.pos(st) == at, "prefill chunk at {at} failed after advancing the sequence to {}", e.pos(st));
            e.prefill(st, &ids, last)
        })?;
        // Bound queued GPU work as well as host work. Charge this chunk's time to its own
        // request and to the decode budget before deciding whose turn is next.
        let r = self.reqs[slot].as_mut().unwrap();
        if !last || r.job.params.progress.is_some() {
            self.e.sync()?;
            // A call's time is known once waited for (the last one's is not: its logits are read later).
            self.prefill_cost.add(end - at, at, started.elapsed().as_secs_f64());
        }
        r.at = end;
        self.metrics.live[slot].prefill(end, r.reused);
        if let Some(cb) = &r.job.params.progress {
            (cb.0)(end, r.reused);
        }
        Ok(last.then_some(src))
    }

    /// The prompt's end: snapshot, first token, first drafts.
    fn first_token(&mut self, slot: usize, src: <E::Sampler as SlotSampler>::Src) -> Result<()> {
        if std::env::var_os("QUENCH6K_SLOT_CHECKSUMS").is_some() {
            let st = self.states[slot].as_ref().unwrap();
            match self.e.checksums(st, src) {
                Ok(sums) => eprintln!("checksums: {} slot {slot}, {} positions: {sums}", self.e.name(), self.e.pos(st)),
                Err(e) => eprintln!("checksums: {e:#}"),
            }
        }
        self.with_memory(slot, |e, st| e.snapshot(st))?;
        // The prompt is in the caches: what only its prefill needed (image rows) goes.
        self.e.release(self.states[slot].as_mut().unwrap());
        self.metrics.live[slot].decoding();
        let r = self.reqs[slot].as_mut().unwrap();
        r.decode_start = Instant::now();
        r.decoding = true;
        let sampler = &mut self.samplers[slot];
        sampler.fetch(src, 1, &r.job.params)?;
        let first = sampler.pick(0, &r.job.params, &r.generated);
        r.done = r.emit(first, &self.eos, self.metrics);
        r.pending = first;
        if r.done.is_some() {
            return Ok(());
        }
        let st = self.states[slot].as_ref().unwrap();
        r.row = self.e.last_t(st) - 1;
        let pos = self.e.pos(st);
        let decoding: Vec<usize> = (0..self.cfg.slots).filter(|&i| self.reqs[i].as_ref().is_some_and(|r| r.decoding)).collect();
        let plan = self.plan(&decoding).map(|p| (p.limits[decoding.iter().position(|&i| i == slot).unwrap()], p.row_value));
        let r = self.reqs[slot].as_mut().unwrap();
        if let Some((tok, row)) = r.plan_draft(pos, self.cfg.context, self.e.max_step(), plan) {
            let room = r.pass_room();
            // The drafter writes its block past the prompt.
            let want = (pos + 2 * self.e.max_step()).min(self.cfg.context);
            self.with_memory(slot, |e, st| e.reserve(st, want))?;
            let st = self.states[slot].as_mut().unwrap();
            let d = self.e.draft(st, tok, row, room)?;
            if self.e.batched() {
                self.cost.add_pass(1, d.secs);
            }
            self.reqs[slot].as_mut().unwrap().take_draft(d);
        }
        Ok(())
    }

    /// The draft plan of a batched step of the decoding requests in `slots` (None alone, or when the
    /// engine steps its sequences one after another: each request's draft policy decides).
    fn plan(&self, slots: &[usize]) -> Option<Plan> {
        if !self.e.batched() || slots.len() < 2 {
            return None;
        }
        let wants: Vec<Want> = slots.iter().map(|&i| self.reqs[i].as_ref().unwrap().want(self.e.max_step())).collect();
        let plan = self.cost.plan(&wants);
        if self.stats.as_ref().is_some_and(|s| s.plans) && self.reqs[slots[0]].as_ref().unwrap().steps % 25 == 0 {
            let n = slots.len();
            let ms = |x: f64| format!("{:.2}", 1e3 * x);
            eprintln!(
                "{} plan: q {:?} -> {:?}, row value {:.2}; T({n}, {n}..{}) {:?} ms, pass 1/{n}: {}/{} ms",
                self.e.name(),
                wants.iter().map(|w| w.kept.map_or(format!("{:.2}/{:.2}", w.q[0], w.q[1]), |(k, a)| format!("{a:.1}/{k:.1}"))).collect::<Vec<_>>(),
                plan.limits,
                plan.row_value,
                n + 8,
                (n..=n + 8).map(|r| ms(self.cost.time(n, r))).collect::<Vec<_>>(),
                ms(self.cost.pass_time(1)),
                ms(self.cost.pass_time(n)),
            );
        }
        Some(plan)
    }

    /// One decode step of every decoding request.
    fn decode(&mut self) {
        let max_step = self.e.max_step();
        // Memory for each request's next step (and its drafter's block); a request that cannot get it
        // ends with an error.
        for slot in 0..self.cfg.slots {
            if !self.reqs[slot].as_ref().is_some_and(|r| r.decoding) {
                continue;
            }
            let pos = self.e.pos(self.states[slot].as_ref().unwrap());
            let want = (pos + 2 * max_step).min(self.cfg.context);
            if let Err(e) = self.with_memory(slot, |e, st| e.reserve(st, want)) {
                self.fail(slot, &e);
            }
        }
        let order: Vec<usize> = (0..self.cfg.slots).filter(|&i| self.reqs[i].as_ref().is_some_and(|r| r.decoding)).collect();
        if order.is_empty() {
            return;
        }
        let tokens: Vec<Vec<i32>> = order
            .iter()
            .map(|&i| {
                let r = self.reqs[i].as_ref().unwrap();
                std::iter::once(r.pending).chain(r.draft.iter().copied()).collect()
            })
            .collect();
        let token_refs: Vec<&[i32]> = tokens.iter().map(Vec::as_slice).collect();
        // The next step's drafts, planned for the sequences of this one.
        let mut plan = self.plan(&order);
        if let Some(p) = plan.as_mut() {
            let wants: Vec<Want> = order.iter().map(|&i| self.reqs[i].as_ref().unwrap().want(max_step)).collect();
            if p.limits.iter().any(|&k| k > 0) || wants.iter().all(|w| w.most == 0) {
                self.probe = (0, PROBE_EVERY);
            } else {
                self.probe.0 += 1;
                if self.probe.0 >= self.probe.1 {
                    // One draft each (in one drafter pass), to see whether drafting pays now.
                    for (k, w) in p.limits.iter_mut().zip(&wants) {
                        *k = w.most.min(1);
                    }
                    self.probe = (0, (2 * self.probe.1).min(PROBE_MAX));
                }
            }
        }
        let plans: Vec<Option<(usize, f64)>> = (0..order.len()).map(|i| plan.as_ref().map(|p| (p.limits[i], p.row_value))).collect();
        let mut states: Vec<&mut E::State> = self
            .states
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| order.contains(i))
            .map(|(_, st)| st.as_mut().unwrap())
            .collect();
        // A batched step's time is shared out by what each sequence costs it (see StepCost); steps run
        // one after another time each sequence alone.
        let rows: usize = tokens.iter().map(Vec::len).sum();
        let batched = self.e.batched();
        let shares: Vec<f64> = tokens
            .iter()
            .map(|t| if batched { self.cost.share(tokens.len(), t.len(), rows) } else { 1.0 })
            .collect();
        let mut step_secs = 0.0f64;
        let round = Instant::now();
        let mut kept = 0;
        let (reqs, samplers, eos, metrics, context) = (&mut self.reqs, &mut self.samplers, &self.eos, self.metrics, self.cfg.context);
        let results = self.e.step(&mut states, &token_refs, &mut |i, src, fed| {
            let slot = order[i];
            let v = reqs[slot].as_mut().unwrap().verify(&mut samplers[slot], src, fed, shares[i], plans[i], eos, context, max_step, metrics);
            step_secs = step_secs.max(fed.started.elapsed().as_secs_f64());
            if let Ok(v) = &v {
                kept += v.keep;
            }
            v
        });
        drop(states);
        if batched && step_secs > 0.0 {
            self.cost.add(order.len(), rows, step_secs);
        }
        let (mut pass, mut drafting) = (0.0, 0);
        let mut plans = Vec::new();
        for (i, result) in results.into_iter().enumerate() {
            let slot = order[i];
            match result {
                Ok(d) => {
                    let r = self.reqs[slot].as_mut().unwrap();
                    if let Some(d) = d {
                        pass += d.secs;
                        drafting += 1;
                        r.take_draft(d);
                    }
                    if r.done.is_some() {
                        self.complete(slot);
                    } else {
                        plans.push((r.limit, r.draft.len()));
                    }
                }
                Err(e) => self.fail(slot, &e),
            }
        }
        if batched && drafting > 0 {
            self.cost.add_pass(drafting, pass);
        }
        if let Some(st) = self.stats.as_mut() {
            let s = &mut st.by_seqs[order.len()];
            s.steps += 1;
            s.rows += rows;
            s.wall += round.elapsed().as_secs_f64();
            s.step += step_secs;
            s.pass += pass;
            s.passes += (drafting > 0) as usize;
            s.drafting += drafting;
            s.drafted += rows - order.len();
            s.accepted += kept.saturating_sub(order.len());
            s.emitted += kept;
            for (limit, planned) in plans {
                s.plans += 1;
                s.limit += limit;
                s.limit0 += (limit == 0) as usize;
                s.planned += planned;
            }
        }
    }

    fn publish(&mut self) {
        let running = self.reqs.iter().flatten().count();
        self.metrics.running.store(running as u64, Ordering::Relaxed);
        for i in 0..self.cfg.slots {
            self.metrics.kv_bytes[i].store(self.device_bytes(i) as u64, Ordering::Relaxed);
        }
        self.publish_memory(false);
    }
}

/// Serves requests until the channel closes or the model is to be unloaded (an unload request, or
/// --unload-idle without requests).
pub(super) fn schedule<E: SlotEngine>(e: E, cfg: &Config, jobs: &mpsc::Receiver<Work>, metrics: &Metrics, waiting: Vec<Work>) -> Exit {
    let setup = || -> Result<Vec<E::Sampler>> { (0..cfg.slots).map(|_| e.new_sampler()).collect() };
    let samplers = match setup() {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{} worker: {err:#}", e.name());
            for w in waiting {
                super::fail_work(w, metrics, &format!("{err:#}"));
            }
            return Exit::Unload(Vec::new());
        }
    };
    let drafting_costs = e.drafting().costs;
    let max_step = e.max_step();
    let store = match (e.store_id(), &cfg.store) {
        (Some(id), Some(opts)) => {
            let mut opts = opts.clone();
            opts.model_id = format!("{}/{id}", opts.model_id);
            match ContextStore::open(opts) {
                Ok(st) => {
                    eprintln!("{} worker: context store: {} stored contexts", e.name(), st.len());
                    Some(st)
                }
                Err(err) => {
                    eprintln!("{} worker: no context store: {err:#}", e.name());
                    None
                }
            }
        }
        _ => None,
    };
    let mut s = Sched {
        saving: None,
        eos: e.eos().to_vec(),
        drafting: e.drafting(),
        e,
        cfg,
        metrics,
        states: (0..cfg.slots).map(|_| None).collect(),
        samplers,
        reqs: (0..cfg.slots).map(|_| None).collect(),
        used: vec![Instant::now(); cfg.slots],
        prefilling: VecDeque::new(),
        plan_wait_logged: false,
        allocation_blocked: None,
        cost: StepCost::new(drafting_costs.0, drafting_costs.1, drafting_costs.2, cfg.slots, max_step),
        prefill_cost: PrefillCost::new(),
        admitted: 0,
        stats: Stats::from_env(cfg.slots),
        probe: (0, PROBE_EVERY),
        publisher: memory::Publisher::default(),
        store,
        dirty: vec![false; cfg.slots],
        saved_as: vec![None; cfg.slots],
    };
    let mut queue: VecDeque<Job> = VecDeque::new();
    // Unload requests wait until nothing runs or is queued.
    let mut unload: Vec<mpsc::Sender<()>> = Vec::new();
    // Requests to move idle contexts out of device memory, and to save contexts (shutdown).
    let mut frees: Vec<memory::FreeJob> = Vec::new();
    let mut persists: Vec<mpsc::Sender<()>> = Vec::new();
    let take = |w: Work, queue: &mut VecDeque<Job>, unload: &mut Vec<mpsc::Sender<()>>, frees: &mut Vec<memory::FreeJob>, persists: &mut Vec<mpsc::Sender<()>>| match w {
        Work::Generate(q) => queue.push_back(q.job),
        Work::Inspect(job) => {
            let _ = job.tx.send(Err("inspection is not supported for this model".into()));
        }
        Work::Scan(job) => {
            let _ = job.tx.send(Err("atlases are not supported for this model".into()));
        }
        Work::Lens(job) => {
            let _ = job.tx.send(Err("not supported for this model".into()));
        }
        Work::Persist(ack) => persists.push(ack),
        Work::Unload(ack) => unload.push(ack),
        Work::Memory(job) => frees.push(job),
    };
    for w in waiting {
        take(w, &mut queue, &mut unload, &mut frees, &mut persists);
    }
    let mut idle_since = Instant::now();
    // Decode time owed to the running requests for the prefill time spent (see --prefill-share).
    let mut decode_credit = 0.0f64;
    let mut previous_prefill = None;
    let share = cfg.prefill_share.clamp(0.05, 1.0);
    loop {
        s.poll_saving();
        s.enforce_limits();
        s.publish();
        if let Some(store) = s.store.as_mut()
            && let Err(e) = store.poll()
        {
            eprintln!("{} worker: stored contexts: {e:#}", s.e.name());
        }
        if !persists.is_empty() {
            s.persist(PERSIST_TIME);
            for ack in persists.drain(..) {
                let _ = ack.send(());
            }
        }
        if !s.busy() && queue.is_empty() {
            if let Some(st) = s.stats.as_mut() {
                st.print(s.e.name());
            }
            if !unload.is_empty() || cfg.unload_idle.is_some_and(|d| idle_since.elapsed() >= d) {
                // The reloaded model starts from the store.
                s.persist(PERSIST_TIME);
                return Exit::Unload(unload);
            }
            s.save_idle(IDLE_SAVE);
            match jobs.recv_timeout(Duration::from_millis(100)) {
                Ok(w) => take(w, &mut queue, &mut unload, &mut frees, &mut persists),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    s.persist(PERSIST_TIME);
                    return Exit::Closed;
                }
            }
        }
        while let Ok(w) = jobs.try_recv() {
            take(w, &mut queue, &mut unload, &mut frees, &mut persists);
        }
        // Between steps: no running request is touched, and requests arriving meanwhile wait for this.
        for job in frees.drain(..) {
            let r = job.targets(&s.slot_reports()).map(|targets| s.release(&targets));
            s.publish_memory(true);
            let _ = job.tx.send(r);
        }
        if !persists.is_empty() {
            continue;
        }
        s.save_idle(cfg.busy_save);
        idle_since = Instant::now();
        s.admit(&mut queue);
        s.publish();
        let running = s.reqs.iter().flatten().any(|r| r.decoding);
        if !running || s.prefilling.is_empty() {
            decode_credit = 0.0;
        }
        if !s.prefilling.is_empty() && (!running || decode_credit <= 0.0) {
            let t = Instant::now();
            super::rotate_prefill(&mut s.prefilling, previous_prefill, |&slot| slot);
            // While requests decode, a prefill call takes about --prefill-piece-ms (engines that can cut
            // chunks); else whole chunks (several in one call for a prompt alone).
            let piece = (running && share < 1.0 && !cfg.prefill_piece.is_zero()).then_some(cfg.prefill_piece);
            previous_prefill = s.advance(!running && s.prefilling.len() == 1, piece);
            if running {
                decode_credit += t.elapsed().as_secs_f64() * (1.0 - share) / share;
            }
            continue;
        }
        if !running {
            // Waiting for memory with nothing to run cannot happen (admission then always starts one),
            // but never spin.
            if !queue.is_empty() && s.prefilling.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
            continue;
        }
        let t = Instant::now();
        s.decode();
        decode_credit -= t.elapsed().as_secs_f64();
    }
}

/// A batched step's top candidates of every logits row, enqueued right after the step: one top-k launch
/// per SAMPLE_ROWS rows and one download, waited for by the first sequence that takes them (instead of a
/// launch, download and synchronization per sequence). Each row's candidates are those of a launch for
/// its sequence's rows alone (top-k works row by row; launches of at most SAMPLE_ROWS rows take the same
/// path as a sequence's own fetch). A sequence whose parameters want another number of candidates
/// fetches its own ([`crate::flint::Sampler::fetch`]); the next step then uses the pool most sequences
/// asked for.
pub(super) struct StepCandidates {
    vocab: usize,
    max_rows: usize,
    /// Candidate ids [rows, pool] (i32), then values [rows, pool] (f32), per launch of SAMPLE_ROWS rows.
    dev: quench6k_cuda::DeviceBuffer,
    host: quench6k_cuda::PinnedBuffer,
    done: quench6k_cuda::Event,
    /// The step's logits (address of row 0), rows and pool; None when the logits are not the step's.
    step: Option<(u64, usize, usize)>,
    /// Whether `done` has been waited on, and the candidates unpacked into `ids`/`vals` [rows, pool].
    ready: bool,
    ids: Vec<i32>,
    vals: Vec<f32>,
    /// Pools the sequences of the current step fetched with.
    asked: Vec<usize>,
}

/// [`StepCandidates`] shared by an engine and its slots' samplers.
pub(super) type Shared = std::rc::Rc<std::cell::RefCell<StepCandidates>>;

impl StepCandidates {
    /// Candidates of up to `max_rows` logits rows of `vocab` columns (variant `<name>.batch_topk`, default
    /// on; None when off).
    pub(super) fn shared(name: &str, vocab: usize, max_rows: usize) -> Result<Option<Shared>> {
        if quench6k_cuda::variants::get(&format!("{name}.batch_topk"), 1) == 0 {
            return Ok(None);
        }
        Ok(Some(std::rc::Rc::new(std::cell::RefCell::new(Self::new(vocab, max_rows)?))))
    }

    fn new(vocab: usize, max_rows: usize) -> Result<Self> {
        let bytes = max_rows * crate::flint::POOL * 8;
        Ok(Self {
            vocab,
            max_rows,
            dev: quench6k_cuda::DeviceBuffer::new(bytes)?,
            host: quench6k_cuda::PinnedBuffer::new(bytes)?,
            done: quench6k_cuda::Event::new()?,
            step: None,
            ready: false,
            ids: Vec::new(),
            vals: Vec::new(),
            asked: Vec::new(),
        })
    }

    /// The pool most of the last step's fetches asked for (1 when none did).
    fn pool(&self) -> usize {
        let mut best = (0, 1);
        for &p in &self.asked {
            let n = self.asked.iter().filter(|&&q| q == p).count();
            if n > best.0 || (n == best.0 && p < best.1) {
                best = (n, p);
            }
        }
        best.1
    }

    /// Forgets the step's candidates (before the logits buffer is written again, e.g. by a prefill).
    pub(super) fn invalidate(&mut self) {
        self.step = None;
    }

    /// Enqueues the candidates of `rows` logits rows at `logits` (after the step that writes them).
    pub(super) fn launch(&mut self, s: &quench6k_cuda::Stream, logits: u64, rows: usize) -> Result<()> {
        use crate::flint::SAMPLE_ROWS;
        let pool = self.pool();
        self.asked.clear();
        self.step = None;
        self.ready = false;
        if rows > self.max_rows {
            return Ok(());
        }
        let row_bytes = (self.vocab * 4) as u64;
        let mut r = 0;
        while r < rows {
            let n = (rows - r).min(SAMPLE_ROWS);
            let at = self.dev.addr() + (r * pool * 8) as u64;
            quench6k_cuda::kernels::topk(s, logits + r as u64 * row_bytes, n, self.vocab, self.vocab, pool, false, at, at + (n * pool * 4) as u64)?;
            r += n;
        }
        unsafe { s.copy_d2h(self.host.as_ptr(), self.dev.addr(), rows * pool * 8)? };
        self.done.record(s)?;
        self.step = Some((logits, rows, pool));
        Ok(())
    }

    /// The candidates of `rows` rows at `src` when this step's batch has them with `pool` per row.
    fn take(&mut self, src: u64, rows: usize, pool: usize) -> Result<Option<(&[i32], &[f32])>> {
        use crate::flint::SAMPLE_ROWS;
        self.asked.push(pool);
        let Some((base, total, have)) = self.step else { return Ok(None) };
        let row_bytes = (self.vocab * 4) as u64;
        if have != pool || src < base || !(src - base).is_multiple_of(row_bytes) || ((src - base) / row_bytes) as usize + rows > total {
            return Ok(None);
        }
        if !self.ready {
            self.done.synchronize()?;
            let raw = self.host.as_slice();
            let word = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
            self.ids.clear();
            self.vals.clear();
            let mut r = 0;
            while r < total {
                let n = (total - r).min(SAMPLE_ROWS);
                let at = r * pool * 2;
                self.ids.extend((0..n * pool).map(|i| word(at + i) as i32));
                self.vals.extend((0..n * pool).map(|i| f32::from_bits(word(at + n * pool + i))));
                r += n;
            }
            self.ready = true;
        }
        let first = ((src - base) / row_bytes) as usize;
        Ok(Some((&self.ids[first * pool..(first + rows) * pool], &self.vals[first * pool..(first + rows) * pool])))
    }
}

/// The GPU engines' sampler: top candidates of a step's logits rows on the device (the batched step's
/// [`StepCandidates`] when they fit, else its own fetch), sampling on the host
/// ([`crate::flint::Sampler`]); one per slot (its random state is the request's).
pub(super) struct GpuSampler<'s> {
    s: &'s quench6k_cuda::Stream,
    vocab: usize,
    shared: Option<Shared>,
    inner: crate::flint::Sampler,
}

impl<'s> GpuSampler<'s> {
    pub(super) fn new(s: &'s quench6k_cuda::Stream, vocab: usize, shared: Option<Shared>) -> Result<Self> {
        Ok(Self { s, vocab, shared, inner: crate::flint::Sampler::new()? })
    }
}

impl SlotSampler for GpuSampler<'_> {
    /// F32 logits [rows, vocab] on the device.
    type Src = u64;
    fn fetch(&mut self, src: u64, rows: usize, p: &GenParams) -> Result<()> {
        if let Some(c) = &self.shared {
            let pool = crate::flint::Sampler::pool(p);
            let mut c = c.borrow_mut();
            if let Some((ids, vals)) = c.take(src, rows, pool)? {
                self.inner.load(ids, vals, pool);
                return Ok(());
            }
        }
        self.inner.fetch(self.s, src, rows, self.vocab, p)
    }
    fn pick(&mut self, row: usize, p: &GenParams, generated: &[i32]) -> i32 {
        self.inner.pick(row, p, generated)
    }
}

/// [`SlotEngine::step`] for engines without a batched step: each sequence's step alone, in turn. Its
/// drafter pass runs right after its own step, while the workspace still holds that step's features.
/// `one` runs a step of one sequence and returns where its logits are; `truncate` drops positions.
#[cfg(test)]
pub(super) fn step_each<E: SlotEngine>(
    e: &mut E,
    states: &mut [&mut E::State],
    tokens: &[&[i32]],
    after: &mut After<'_, <E::Sampler as SlotSampler>::Src>,
    mut one: impl FnMut(&mut E, &mut E::State, &[i32]) -> Result<<E::Sampler as SlotSampler>::Src>,
    mut truncate: impl FnMut(&mut E::State, usize),
) -> Vec<Result<Option<Draft>>> {
    let mut out = Vec::with_capacity(states.len());
    for (i, (st, toks)) in states.iter_mut().zip(tokens).enumerate() {
        let mut run = || -> Result<Option<Draft>> {
            let fed = Fed { at: e.pos(st), started: Instant::now() };
            let src = one(e, st, toks)?;
            let v = after(i, src, fed)?;
            truncate(st, fed.at + v.keep);
            v.draft.map(|(tok, row, room)| e.draft(st, tok, row, room)).transpose()
        };
        out.push(run());
    }
    out
}

#[cfg(test)]
mod tests;
