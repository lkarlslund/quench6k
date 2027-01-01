//! The slot scheduler over a CPU mock engine: a "model" whose next token is a hash of the sequence so
//! far, states that count device bytes against a budget, a drafter that guesses two tokens right and the
//! third wrong, and failures on request.

use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex};

use tokio::sync::mpsc as tmpsc;

use quench6k_engine::{session::ImageInput, vision::VisionInput};

use super::*;
use crate::serve::{Metrics, QueuedJob};

/// The mock model: the token after a sequence is a function of a running hash of it (states keep the
/// hash of every prefix, so long sequences cost nothing per step).
const H0: u64 = 0xcbf2_9ce4_8422_2325;

fn fold(x: u64, t: i32) -> u64 {
    (x ^ t as u64).wrapping_mul(0x100_0000_01b3)
}

fn tok_of(x: u64) -> i32 {
    (x % 40) as i32 + 1
}

/// Greedy output for `prompt`: `n` tokens, or up to the first stop token.
fn expected(prompt: &[i32], n: usize, stop: &[i32]) -> Vec<i32> {
    let mut x = prompt.iter().fold(H0, |x, &t| fold(x, t));
    let mut out = Vec::new();
    while out.len() < n {
        let t = tok_of(x);
        x = fold(x, t);
        out.push(t);
        if stop.contains(&t) {
            break;
        }
    }
    out
}

const GIB: usize = 1 << 30;

/// A prompt token whose sequence fails on its third decode step.
const FAIL: i32 = 999;

struct MState {
    id: usize,
    hist: Vec<i32>,
    /// pre[i]: the hash of hist[..i].
    pre: Vec<u64>,
    cap: usize,
    /// Device bytes held (fixed part, mapped positions, snapshot).
    bytes: usize,
    /// Positions mapped (growable states).
    mapped: usize,
    /// Whether the snapshot buffer is allocated.
    snap: bool,
    /// Recurrent mode: positions the state can go back to besides its own (latest last).
    snaps: Vec<usize>,
    last_t: usize,
    steps: usize,
    used: Arc<AtomicUsize>,
    log: Arc<Mutex<Vec<String>>>,
}

impl MState {
    fn truncate(&mut self, pos: usize) {
        self.hist.truncate(pos);
        self.pre.truncate(self.hist.len() + 1);
        self.snaps.retain(|&s| s <= pos);
    }
}

impl Drop for MState {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Ordering::Relaxed);
        self.log.lock().unwrap().push(format!("drop {}", self.id));
    }
}

struct MSampler {
    rows: [i32; 8],
}

impl SlotSampler for MSampler {
    type Src = [i32; 8];
    fn fetch(&mut self, src: [i32; 8], _rows: usize, _p: &GenParams) -> Result<()> {
        self.rows = src;
        Ok(())
    }
    fn pick(&mut self, row: usize, _p: &GenParams, _generated: &[i32]) -> i32 {
        self.rows[row]
    }
}

#[derive(Clone)]
struct Opts {
    /// Device bytes.
    total: usize,
    /// Free bytes the engine reports beyond what is free (the default: the scheduler's headroom, so
    /// that it can use all of `total`; 0 for a real device's view).
    bonus: usize,
    /// Device bytes per position, of a new state (growable: before any position), and of a snapshot
    /// allocated when a sequence first reaches `snap_at` positions (0: none).
    per: usize,
    fixed: usize,
    snap: usize,
    snap_at: usize,
    /// The snapshot is allocated after the step that reaches `snap_at` has fed its tokens (an engine
    /// that fails after advancing the sequence).
    snap_late: bool,
    /// Positions mapped at once (growable states).
    grain: usize,
    growable: bool,
    drafter: Drafter,
    chunk: usize,
    /// Sleep per prefill chunk and per sequence step.
    prefill_ms: u64,
    step_ms: u64,
    /// A recurrent state (as Mistral 5's): a rewind goes back only to the live position or a snapshot
    /// ([`SlotEngine::snapshot`], the latest 4 kept).
    recurrent: bool,
    /// Most tokens of a prefill call (0: one chunk).
    max_prefill: usize,
    /// Prefill calls may end inside chunks ([`SlotEngine::chunk_invariant`]).
    pieces: Option<Pieces>,
    /// Sleep per prefill token (microseconds), besides prefill_ms per call.
    prefill_us: u64,
    /// Saves copy in the background ([`SlotEngine::save_background`]) for this long (0: no background saves).
    bg_save_ms: u64,
    /// Restores copy in the background ([`SlotEngine::load_ranges`]) for this long (0: no background restores).
    bg_load_ms: u64,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            total: 1 << 20,
            bonus: HEADROOM,
            per: 1,
            fixed: 0,
            snap: 0,
            snap_at: 0,
            snap_late: false,
            grain: 1,
            growable: false,
            drafter: Drafter::None,
            chunk: 4,
            prefill_ms: 0,
            step_ms: 0,
            recurrent: false,
            max_prefill: 0,
            pieces: None,
            prefill_us: 0,
            bg_save_ms: 0,
            bg_load_ms: 0,
        }
    }
}

impl Opts {
    /// Hy4-flash as measured (longctx-check): 4.46 GiB free after the weights and workspace, 17,664
    /// bytes per position, 0.15 GiB per state (rings, drafter buffers, snapshots), mapping 1024
    /// positions ahead.
    fn hy4() -> Self {
        Self {
            total: (4.46 * GIB as f64) as usize,
            bonus: 0,
            per: 17_664,
            fixed: (0.15 * GIB as f64) as usize,
            grain: 1024,
            growable: true,
            chunk: 2048,
            ..Default::default()
        }
    }

    /// Flint as measured (longctx-check): 70.98 GiB free after the weights and workspace, 28,672 bytes
    /// per position, its rings (0.55 GiB once grown) counted as a state's fixed part.
    fn flint() -> Self {
        Self {
            total: (70.98 * GIB as f64) as usize,
            bonus: 0,
            per: 28_672,
            fixed: (0.55 * GIB as f64) as usize,
            grain: 512,
            growable: true,
            chunk: 4096,
            ..Default::default()
        }
    }

    /// Inkling 2 Mini as measured on the device (longctx-check): free memory after the weights and
    /// workspace, 36 KiB per position, 3.09 GiB of rings per sequence and a 0.17 GiB snapshot at the
    /// first canonical boundary (which the plans do not count), mapping 2 MiB per cache (1024 positions).
    fn inkling() -> Self {
        Self {
            total: (75.46 * GIB as f64) as usize,
            bonus: 0,
            per: 36 * 1024,
            fixed: (3.09 * GIB as f64) as usize,
            snap: (0.17 * GIB as f64) as usize,
            snap_at: 2048,
            grain: 1024,
            growable: true,
            chunk: 2048,
            ..Default::default()
        }
    }
}

struct Mock {
    o: Opts,
    /// Sleep per sequence step (ms), changeable while the scheduler runs.
    pace: Arc<AtomicU64>,
    used: Arc<AtomicUsize>,
    /// Events: "prefill <state>", "step <states>", "new <state>".
    log: Arc<Mutex<Vec<String>>>,
    ids: usize,
    capacity: usize,
    /// The state of the last forward (a draft must follow its own sequence's step).
    last: usize,
    /// Held by a test while it sends requests that must arrive together: prefill waits for it.
    gate: Arc<Mutex<()>>,
}

impl Mock {
    /// Logits of the last (up to 8) fed tokens: the token after each.
    fn rows(st: &MState, toks: &[i32]) -> [i32; 8] {
        let n = toks.len().min(8);
        let mut x = *st.pre.last().unwrap();
        let mut rows = [0; 8];
        for (i, &t) in toks.iter().enumerate() {
            x = fold(x, t);
            if i + n >= toks.len() {
                rows[i + n - toks.len()] = tok_of(x);
            }
        }
        rows
    }

    /// Takes `bytes` of device memory.
    fn take(&self, bytes: usize, what: &str) -> Result<()> {
        if self.used.load(Ordering::Relaxed) + bytes > self.o.total {
            anyhow::bail!("mock {what}: out of memory");
        }
        self.used.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    fn feed(&mut self, st: &mut MState, toks: &[i32]) -> Result<[i32; 8]> {
        anyhow::ensure!(st.hist.len() + toks.len() <= st.cap, "context full");
        anyhow::ensure!(!self.o.growable || st.hist.len() + toks.len() <= st.mapped, "positions not reserved");
        let snap = self.o.snap > 0 && !st.snap && st.hist.len() + toks.len() >= self.o.snap_at;
        if snap && !self.o.snap_late {
            self.take(self.o.snap, "snapshot")?;
            st.snap = true;
            st.bytes += self.o.snap;
        }
        let rows = Self::rows(st, toks);
        for &t in toks {
            let x = fold(*st.pre.last().unwrap(), t);
            st.pre.push(x);
        }
        st.hist.extend_from_slice(toks);
        st.last_t = toks.len();
        self.last = st.id;
        if snap && self.o.snap_late {
            self.take(self.o.snap, "snapshot")?;
            st.snap = true;
            st.bytes += self.o.snap;
        }
        Ok(rows)
    }
}

impl SlotEngine for Mock {
    type State = MState;
    type Sampler = MSampler;

    fn name(&self) -> &'static str {
        "mock"
    }
    fn chunk(&self) -> usize {
        self.o.chunk
    }
    fn max_prefill(&self) -> usize {
        self.o.max_prefill.max(self.o.chunk)
    }
    fn chunk_invariant(&self) -> Option<Pieces> {
        self.o.pieces
    }
    fn max_step(&self) -> usize {
        8
    }
    fn eos(&self) -> &[i32] {
        &[]
    }
    fn drafting(&self) -> Drafting {
        Drafting { kind: self.o.drafter, drafts: 3, costs: (0.001, 0.0001, 0.0001), lookup: true }
    }
    fn new_sampler(&self) -> Result<MSampler> {
        Ok(MSampler { rows: [0; 8] })
    }
    fn new_state(&mut self, capacity: usize) -> Result<MState> {
        let bytes = self.o.fixed + if self.o.growable { 0 } else { capacity * self.o.per };
        self.take(bytes, "alloc")?;
        self.ids += 1;
        self.log.lock().unwrap().push(format!("new {}", self.ids));
        Ok(MState {
            id: self.ids,
            hist: Vec::new(),
            pre: vec![H0],
            cap: capacity,
            bytes,
            mapped: 0,
            snap: false,
            snaps: Vec::new(),
            last_t: 0,
            steps: 0,
            used: self.used.clone(),
            log: self.log.clone(),
        })
    }
    fn growable(&self) -> bool {
        self.o.growable
    }
    fn batched(&self) -> bool {
        true
    }
    fn bytes_per_position(&self) -> usize {
        self.o.per
    }
    fn reserve(&mut self, st: &mut MState, positions: usize) -> Result<()> {
        if !self.o.growable {
            return Ok(());
        }
        let want = positions.next_multiple_of(self.o.grain).min(st.cap);
        if want > st.mapped {
            let add = (want - st.mapped) * self.o.per;
            self.take(add, "map")?;
            st.bytes += add;
            st.mapped = want;
        }
        Ok(())
    }
    fn trim(&mut self, st: &mut MState, positions: usize) {
        let keep = positions.next_multiple_of(self.o.grain);
        if self.o.growable && keep < st.mapped {
            let sub = (st.mapped - keep) * self.o.per;
            self.used.fetch_sub(sub, Ordering::Relaxed);
            st.bytes -= sub;
            st.mapped = keep;
        }
        st.truncate(positions);
    }
    fn device_bytes(&self, st: &MState) -> usize {
        st.bytes
    }
    fn plan_bytes(&self, positions: usize) -> usize {
        self.o.fixed + if self.o.growable { positions } else { self.capacity } * self.o.per
    }
    fn free_bytes(&self) -> usize {
        self.o.total - self.used.load(Ordering::Relaxed) + self.o.bonus
    }
    fn device_memory(&self) -> (usize, usize) {
        (self.free_bytes(), self.o.total + self.o.bonus)
    }
    fn history<'a>(&self, st: &'a MState) -> &'a [i32] {
        &st.hist
    }
    fn pos(&self, st: &MState) -> usize {
        st.hist.len()
    }
    fn last_t(&self, st: &MState) -> usize {
        st.last_t
    }
    fn images(&mut self, _st: &mut MState, _prompt: &[i32], images: &[Arc<ImageInput>]) -> Result<()> {
        for im in images {
            self.log.lock().unwrap().push("images".into());
            let bytes = im.input.patches();
            anyhow::ensure!(bytes > 0, "invalid image");
            self.take(bytes, "vision")?;
            self.used.fetch_sub(bytes, Ordering::Relaxed);
        }
        Ok(())
    }
    fn rewind(&mut self, st: &mut MState, prompt: &[i32]) -> Result<usize> {
        let common = st.hist.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let mut keep = common.min(prompt.len() - 1);
        if self.o.recurrent && st.hist.len() > keep {
            keep = st.snaps.iter().copied().filter(|&s| s <= keep).max().unwrap_or(0);
        }
        st.truncate(keep);
        Ok(keep)
    }
    fn store_id(&self) -> Option<String> {
        Some("mock".into())
    }
    fn save(&mut self, st: &MState) -> Result<Saved> {
        self.log.lock().unwrap().push(format!("save {} {}", st.id, st.hist.len()));
        let data = st.pre.iter().flat_map(|x| x.to_le_bytes()).collect();
        Ok(Saved { snaps: st.snaps.clone(), images: Vec::new(), meta: serde_json::json!({"snaps": st.snaps}), data })
    }
    fn save_background(&mut self, st: &MState) -> Result<Option<(Saved, Box<dyn CopyJob>)>> {
        if self.o.bg_save_ms == 0 {
            return Ok(None);
        }
        self.log.lock().unwrap().push(format!("save-bg {} {}", st.id, st.hist.len()));
        let data: Vec<u8> = st.pre.iter().flat_map(|x| x.to_le_bytes()).collect();
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (stop, ms, log) = (cancel.clone(), self.o.bg_save_ms, self.log.clone());
        let h = std::thread::spawn(move || {
            let t = Instant::now();
            while t.elapsed() < Duration::from_millis(ms) {
                if stop.load(Ordering::Relaxed) {
                    log.lock().unwrap().push("save-bg cancelled".into());
                    return None;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            log.lock().unwrap().push("save-bg copied".into());
            Some(data)
        });
        let saved = Saved { snaps: st.snaps.clone(), images: Vec::new(), meta: serde_json::json!({"snaps": st.snaps}), data: Vec::new() };
        Ok(Some((saved, Box::new(MockCopy { h: Some(h), cancel }))))
    }
    fn load(&mut self, st: &mut MState, tokens: &[i32], meta: &serde_json::Value, data: &[u8]) -> Result<()> {
        self.log.lock().unwrap().push(format!("load {} {}", st.id, tokens.len()));
        let pre: Vec<u64> = data.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        anyhow::ensure!(pre.len() == tokens.len() + 1, "stored context of {} hashes for {} tokens", pre.len(), tokens.len());
        let mut x = H0;
        for (i, &t) in tokens.iter().enumerate() {
            anyhow::ensure!(pre[i] == x, "stored hashes differ at {i}");
            x = fold(x, t);
        }
        self.reserve(st, tokens.len())?;
        st.hist = tokens.to_vec();
        st.pre = pre;
        st.snaps = serde_json::from_value(meta["snaps"].clone())?;
        Ok(())
    }
    fn load_ranges(&mut self, st: &mut MState, tokens: &[i32], meta: &serde_json::Value) -> Result<Option<Vec<(u64, usize)>>> {
        if self.o.bg_load_ms == 0 {
            return Ok(None);
        }
        self.log.lock().unwrap().push(format!("load-bg {} {}", st.id, tokens.len()));
        self.reserve(st, tokens.len())?;
        st.truncate(0);
        for &t in tokens {
            let x = fold(*st.pre.last().unwrap(), t);
            st.pre.push(x);
        }
        st.hist = tokens.to_vec();
        st.snaps = serde_json::from_value(meta["snaps"].clone())?;
        Ok(Some(vec![(0, (tokens.len() + 1) * 8)]))
    }
    fn copy_in(&mut self, data: quench6k_engine::context_store::ContextData, ranges: Vec<(u64, usize)>) -> Result<Box<dyn CopyJob<()>>> {
        anyhow::ensure!(data.as_slice().len() == ranges[0].1, "stored context of {} bytes for {}", data.as_slice().len(), ranges[0].1);
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (stop, ms, log) = (cancel.clone(), self.o.bg_load_ms, self.log.clone());
        let h = std::thread::spawn(move || {
            let t = Instant::now();
            while t.elapsed() < Duration::from_millis(ms) {
                if stop.load(Ordering::Relaxed) {
                    log.lock().unwrap().push("load-bg cancelled".into());
                    return None;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            log.lock().unwrap().push("load-bg copied".into());
            Some(())
        });
        Ok(Box::new(MockCopy { h: Some(h), cancel }))
    }
    fn snapshot(&mut self, st: &mut MState) -> Result<()> {
        let pos = st.hist.len();
        if self.o.recurrent && pos > 0 {
            st.snaps.retain(|&s| s != pos);
            st.snaps.push(pos);
            if st.snaps.len() > 4 {
                st.snaps.remove(0);
            }
            self.log.lock().unwrap().push(format!("snapshot {} {pos}", st.id));
        }
        Ok(())
    }
    fn reset(&mut self, st: &mut MState) {
        st.truncate(0);
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
    fn prefill(&mut self, st: &mut MState, tokens: &[i32], _last: bool) -> Result<[i32; 8]> {
        drop(self.gate.lock().unwrap());
        self.log.lock().unwrap().push(format!("prefill {}", st.id));
        self.log.lock().unwrap().push(format!("chunk {} {}..{}", st.id, st.hist.len(), st.hist.len() + tokens.len()));
        std::thread::sleep(Duration::from_millis(self.o.prefill_ms) + Duration::from_micros(self.o.prefill_us * tokens.len() as u64));
        let rows = self.feed(st, tokens)?;
        // The last token's logits in row 0.
        Ok([rows[tokens.len().min(8) - 1]; 8])
    }
    fn draft(&mut self, st: &mut MState, token: i32, row: usize, room: usize) -> Result<Draft> {
        anyhow::ensure!(self.last == st.id, "draft after another sequence's step");
        anyhow::ensure!(row < st.last_t, "draft row {row} of a {}-token step", st.last_t);
        let mut x = fold(*st.pre.last().unwrap(), token);
        let mut tokens = Vec::new();
        for _ in 0..2 {
            let t = tok_of(x);
            x = fold(x, t);
            tokens.push(t);
        }
        tokens.push(tok_of(x) % 40 + 1);
        self.log.lock().unwrap().push(format!("draft room {room}"));
        anyhow::ensure!(room >= 1, "a drafter pass for no drafts");
        // A drafter computing only the drafts that can be used (the first ones are the same).
        tokens.truncate(room);
        let mut conf = vec![0.95, 0.95, 0.2];
        conf.truncate(room);
        Ok(Draft { tokens, conf, secs: 0.0001 })
    }
    fn step(&mut self, states: &mut [&mut MState], tokens: &[&[i32]], after: &mut After<'_, [i32; 8]>) -> Vec<Result<Option<Draft>>> {
        let ids: Vec<String> = states.iter().map(|s| s.id.to_string()).collect();
        self.log.lock().unwrap().push(format!("step {}", ids.join(",")));
        step_each(
            self,
            states,
            tokens,
            after,
            |e, st, toks| {
                let ms = e.pace.load(Ordering::Relaxed);
                if ms > 0 {
                    std::thread::sleep(Duration::from_millis(ms));
                }
                st.steps += 1;
                anyhow::ensure!(!(st.hist.contains(&FAIL) && st.steps >= 3), "injected failure");
                e.feed(st, toks)
            },
            |st, pos| st.truncate(pos),
        )
    }
}

/// A mock background copy: a thread that sleeps, then hands over the data (None when cancelled).
struct MockCopy<T> {
    h: Option<std::thread::JoinHandle<Option<T>>>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

impl<T> CopyJob<T> for MockCopy<T> {
    fn done(&self) -> bool {
        self.h.as_ref().is_none_or(|h| h.is_finished())
    }
    fn wait(mut self: Box<Self>) -> Result<T> {
        self.h.take().unwrap().join().unwrap().ok_or_else(|| anyhow::anyhow!("cancelled"))
    }
}

impl<T> Drop for MockCopy<T> {
    fn drop(&mut self) {
        if let Some(h) = self.h.take() {
            self.cancel.store(true, Ordering::Relaxed);
            let _ = h.join();
        }
    }
}

fn params(max_tokens: usize, stop: Vec<i32>) -> GenParams {
    GenParams {
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        presence_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 0,
        stop_tokens: stop,
        steering_strength: 0.0,
        adapter_scale: 0.0,
        boundaries: Vec::new(),
        capture: false,
        images: Vec::new(),
        progress: None,
        edits: None,
        record: None,
        fresh: false,
    }
}

struct Server {
    jobs: mpsc::Sender<Work>,
    log: Arc<Mutex<Vec<String>>>,
    pace: Arc<AtomicU64>,
    used: Arc<AtomicUsize>,
    gate: Arc<Mutex<()>>,
    metrics: Arc<Metrics>,
    worker: std::thread::JoinHandle<bool>,
}

/// The scheduler over a mock on a thread; joins true when it ended with Exit::Unload.
fn server(slots: usize, context: usize, o: Opts) -> Server {
    server_with(slots, context, o, 1.0)
}

fn server_with(slots: usize, context: usize, o: Opts, prefill_share: f64) -> Server {
    server_cfg(Config { slots, context, plan_tokens: 16384, prefill_share, prefill_piece: Duration::from_millis(125), busy_save: BUSY_SAVE, unload_idle: None, store: None }, o)
}

/// A context store in a fresh directory of its own (removed when dropped).
struct StoreDir(std::path::PathBuf);

impl StoreDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("quench6k-slot-store-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        Self(d)
    }
    fn opts(&self, host_bytes: usize) -> StoreOptions {
        StoreOptions { host_bytes, dir: Some(self.0.clone()), disk_bytes: 0, max_age: None, model_id: "m".into() }
    }
    fn files(&self) -> usize {
        std::fs::read_dir(&self.0).map_or(0, |d| d.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "ctx")).count())
    }
}

impl Drop for StoreDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn store_server(slots: usize, o: Opts, store: StoreOptions) -> Server {
    server_cfg(Config { slots, context: 1024, plan_tokens: 16384, prefill_share: 1.0, prefill_piece: Duration::from_millis(125), busy_save: BUSY_SAVE, unload_idle: None, store: Some(store) }, o)
}

/// A conversation outlives a restart (its context saved when the server stops, from the disk tier),
/// and continues with the tokens it would have had: from where it was, its last turn retried, and a
/// branch after its earlier prompt's end.
#[test]
fn store_keeps_conversations_across_restarts() {
    let dir = StoreDir::new("restart");
    let o = Opts { chunk: 8, recurrent: true, ..Default::default() };
    let srv = store_server(2, o.clone(), dir.opts(0));
    let a = prompt(1, 45);
    let (ga, _) = collect(srv.send(a.clone(), 6, false));
    let b = [a.clone(), ga.clone(), prompt(2, 20)].concat();
    let (gb, _) = collect(srv.send(b.clone(), 6, false));
    srv.stop();
    assert_eq!(dir.files(), 1, "the conversation's latest context, once");
    // After the restart: the conversation goes on from its last position.
    let srv = store_server(2, o.clone(), dir.opts(0));
    let c = [b.clone(), gb.clone(), prompt(3, 10)].concat();
    let (gc, end) = collect(srv.send(c.clone(), 6, false));
    assert_eq!((gc, end), (expected(&c, 6, &[]), Ok((Finish::Length, b.len() + gb.len() - 1))));
    assert!(srv.log().iter().any(|l| l.starts_with("load ")), "{:?}", srv.log());
    srv.stop();
    // The same prompt again after another restart (its snapshot before the last chunk), and a branch
    // after the previous prompt's end.
    let srv = store_server(1, o.clone(), dir.opts(0));
    let (g, end) = collect(srv.send(c.clone(), 6, false));
    assert_eq!((g, end), (expected(&c, 6, &[]), Ok((Finish::Length, c.len() / 8 * 8))));
    srv.stop();
    let srv = store_server(1, o, dir.opts(0));
    assert_ne!(gb[0], 5);
    let d = [b.clone(), vec![5; 12]].concat();
    let (g, end) = collect(srv.send(d.clone(), 4, false));
    assert_eq!((g, end), (expected(&d, 4, &[]), Ok((Finish::Length, b.len()))));
    srv.stop();
}

/// Moving contexts out (POST /v1/memory/free, a slot taken by another conversation, the idle limits)
/// keeps them in the store; their conversations come back from it on any slot.
#[test]
fn moved_out_contexts_come_back_from_the_store() {
    let dir = StoreDir::new("free");
    let o = Opts { growable: true, chunk: 8, recurrent: true, ..Default::default() };
    let srv = store_server(1, o, dir.opts(1 << 20));
    let a = prompt(1, 40);
    let (ga, _) = collect(srv.send(a.clone(), 5, false));
    let freed = srv.free(None).unwrap();
    assert_eq!(freed.len(), 1);
    assert_eq!(freed[0].stored, Some(a.len() + ga.len() - 1));
    assert_eq!(srv.used.load(Ordering::Relaxed), 0);
    let a2 = [a.clone(), ga.clone(), vec![3]].concat();
    let (g, end) = collect(srv.send(a2.clone(), 5, false));
    assert_eq!((g.clone(), end), (expected(&a2, 5, &[]), Ok((Finish::Length, a.len() + ga.len() - 1))));
    // Another conversation on the only slot: a's is saved first, and comes back after.
    let b = prompt(2, 30);
    let (gb, end) = collect(srv.send(b.clone(), 5, false));
    assert_eq!((gb, end), (expected(&b, 5, &[]), Ok((Finish::Length, 0))));
    let a3 = [a2.clone(), g, vec![4]].concat();
    let (g3, end) = collect(srv.send(a3.clone(), 5, false));
    // Its context held a2's conversation up to its last token (fed with the next request).
    assert_eq!((g3, end), (expected(&a3, 5, &[]), Ok((Finish::Length, a3.len() - 2))));
    let log = srv.log();
    assert_eq!(log.iter().filter(|l| l.starts_with("load ")).count(), 2, "{log:?}");
    srv.stop();
}

/// An idle slot's changed context is saved on its own after a moment (a crash then loses nothing).
#[test]
fn idle_contexts_are_saved() {
    let dir = StoreDir::new("idle");
    let srv = store_server(2, Opts { chunk: 8, recurrent: true, ..Default::default() }, dir.opts(0));
    let a = prompt(1, 30);
    let _ = collect(srv.send(a.clone(), 5, false));
    let t = Instant::now();
    while dir.files() == 0 && t.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(dir.files(), 1);
    assert!(t.elapsed() >= IDLE_SAVE.saturating_sub(Duration::from_millis(500)));
    // Unchanged: not saved again.
    std::thread::sleep(IDLE_SAVE + Duration::from_millis(300));
    assert_eq!(srv.log().iter().filter(|l| l.starts_with("save ")).count(), 1);
    srv.stop();
}

fn server_cfg(cfg: Config, o: Opts) -> Server {
    let (jobs, rx) = mpsc::channel();
    let log = Arc::new(Mutex::new(Vec::new()));
    let pace = Arc::new(AtomicU64::new(o.step_ms));
    let used = Arc::new(AtomicUsize::new(0));
    let context = cfg.context;
    let gate = Arc::new(Mutex::new(()));
    let mock = Mock { o, pace: pace.clone(), used: used.clone(), log: log.clone(), ids: 0, capacity: context, last: 0, gate: gate.clone() };
    let mut metrics = Metrics::new(cfg.slots);
    metrics.models = ["m", "m-uncensored"].map(crate::serve::dashboard::ModelUsage::new).into();
    let metrics = Arc::new(metrics);
    let worker_metrics = metrics.clone();
    let worker = std::thread::spawn(move || {
        matches!(schedule(mock, &cfg, &rx, &worker_metrics, Vec::new()), Exit::Unload(_))
    });
    Server { jobs, log, pace, used, gate, metrics, worker }
}

type Reply = tmpsc::UnboundedReceiver<Msg>;

impl Server {
    fn send(&self, ids: Vec<i32>, max_tokens: usize, mtp: bool) -> Reply {
        self.send_p(ids, params(max_tokens, Vec::new()), mtp)
    }
    fn send_p(&self, ids: Vec<i32>, params: GenParams, mtp: bool) -> Reply {
        self.send_m(ids, params, mtp, 0)
    }
    /// A request naming model `model` (0: "m", 1: "m-uncensored").
    fn send_m(&self, ids: Vec<i32>, params: GenParams, mtp: bool, model: usize) -> Reply {
        let (tx, rx) = tmpsc::unbounded_channel();
        let job = Job { ids, params, mtp, tx, capture: None, model };
        self.jobs.send(Work::Generate(QueuedJob { job, cache_key: Vec::new() })).unwrap();
        rx
    }
    fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
    /// Moves idle contexts out (one slot, or all idle ones), as POST /v1/memory/free.
    fn free(&self, slot: Option<usize>) -> std::result::Result<Vec<memory::Freed>, String> {
        let (tx, rx) = mpsc::channel();
        self.jobs.send(Work::Memory(memory::FreeJob { slot, tx })).unwrap();
        rx.recv().unwrap()
    }
    /// Waits (up to 5 s) for `f` of the device bytes in use.
    fn wait_used(&self, f: impl Fn(usize) -> bool) -> usize {
        let t = Instant::now();
        loop {
            let used = self.used.load(Ordering::Relaxed);
            if f(used) || t.elapsed() > Duration::from_secs(5) {
                return used;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn stop(self) -> bool {
        drop(self.jobs);
        self.worker.join().unwrap()
    }
}

/// Tokens and the end: Ok((finish, reused)) or the error.
fn collect(mut rx: Reply) -> (Vec<i32>, std::result::Result<(Finish, usize), String>) {
    let mut toks = Vec::new();
    loop {
        match rx.blocking_recv() {
            Some(Msg::Token(t)) => toks.push(t),
            Some(Msg::Progress(..)) => {}
            Some(Msg::Done(f, reused)) => return (toks, Ok((f, reused))),
            Some(Msg::Error(e)) => return (toks, Err(e)),
            None => return (toks, Err("channel closed".into())),
        }
    }
}

fn prompt(seed: i32, len: usize) -> Vec<i32> {
    (0..len as i32).map(|i| 100 + (seed * 37 + i * 11) % 200).collect()
}

/// Concurrent requests give the same tokens as alone, with and without drafts of every kind, and
/// really share steps.
#[test]
fn concurrent_requests_match_alone() {
    for drafter in [Drafter::None, Drafter::Count, Drafter::Conf] {
        for mtp in [false, true] {
            let srv = server(4, 512, Opts { drafter, ..Default::default() });
            let prompts: Vec<Vec<i32>> = (0..4).map(|i| prompt(i, 5 + 7 * i as usize)).collect();
            // All arrive before the first prefill (see run_layout).
            let gate = srv.gate.lock().unwrap();
            let rxs: Vec<Reply> = prompts.iter().enumerate().map(|(i, p)| srv.send(p.clone(), 40 + 10 * i, mtp)).collect();
            drop(gate);
            for (i, rx) in rxs.into_iter().enumerate() {
                let (toks, end) = collect(rx);
                assert_eq!(end, Ok((Finish::Length, 0)), "{drafter:?} mtp {mtp} request {i}");
                assert_eq!(toks, expected(&prompts[i], 40 + 10 * i, &[]), "{drafter:?} mtp {mtp} request {i}");
            }
            let log = srv.log();
            assert!(log.iter().any(|l| l.starts_with("step ") && l.contains(',')), "no shared step: {log:?}");
            srv.stop();
        }
    }
}

/// Finished generations count under the model name their request named, also when requests for
/// both names run at once.
#[test]
fn usage_is_counted_by_requested_name() {
    let srv = server(4, 512, Opts::default());
    let gate = srv.gate.lock().unwrap();
    let rxs: Vec<Reply> = [(0, 0, 20), (1, 1, 30), (2, 0, 10), (3, 1, 5)]
        .into_iter()
        .map(|(seed, model, n)| srv.send_m(prompt(seed, 10 + seed as usize), params(n, Vec::new()), true, model))
        .collect();
    drop(gate);
    for rx in rxs {
        assert!(collect(rx).1.is_ok());
    }
    let base = srv.metrics.models[0].totals();
    let adapted = srv.metrics.models[1].totals();
    assert_eq!((base.generations, base.prompt_tokens, base.generated_tokens), (2, 10 + 12, 20 + 10));
    assert_eq!((adapted.generations, adapted.prompt_tokens, adapted.generated_tokens), (2, 11 + 13, 30 + 5));
    assert!(base.last_used > 0 && adapted.last_used > 0);
    srv.stop();
}

/// A request goes to the free slot holding the longest prefix of its prompt, else to the least
/// recently used one.
#[test]
fn prefix_slot_and_lru_choice() {
    let srv = server(2, 512, Opts::default());
    let a = prompt(1, 9);
    let b = prompt(2, 11);
    let (ga, _) = collect(srv.send(a.clone(), 6, false));
    let (gb, _) = collect(srv.send(b.clone(), 6, false));
    // Unrelated: the least recently used slot (a's).
    let (_, end) = collect(srv.send(prompt(3, 5), 4, false));
    assert_eq!(end, Ok((Finish::Length, 0)));
    // b's conversation goes on: b's slot, its prompt and output but the last token (never fed) reused.
    let mut b2 = [b.clone(), gb.clone(), vec![7, 8]].concat();
    let (g, end) = collect(srv.send(b2.clone(), 5, false));
    assert_eq!(end, Ok((Finish::Length, b.len() + gb.len() - 1)));
    assert_eq!(g, expected(&b2, 5, &[]));
    // a's slot was overwritten.
    let a2 = [a.clone(), ga.clone(), vec![3]].concat();
    let (g, end) = collect(srv.send(a2.clone(), 5, false));
    assert_eq!(end, Ok((Finish::Length, 0)));
    assert_eq!(g, expected(&a2, 5, &[]));
    // b's conversation still cached.
    b2.extend(&expected(&b2, 4, &[]));
    let (_, end) = collect(srv.send(b2.clone(), 3, false));
    assert!(matches!(end, Ok((Finish::Length, r)) if r > b.len()), "{end:?}");
    srv.stop();
}

/// Fixed-size states: a request on a slot without a state drops the least recently used idle slot's
/// state when the device is full.
#[test]
fn idle_state_evicted_for_new_request() {
    let srv = server(3, 100, Opts { total: 250, ..Default::default() });
    let a = prompt(1, 9);
    let b = prompt(2, 9);
    let (ga, _) = collect(srv.send(a.clone(), 5, false));
    let (gb, _) = collect(srv.send(b.clone(), 5, false));
    let c = prompt(3, 9);
    let (g, end) = collect(srv.send(c.clone(), 5, false));
    assert_eq!(end, Ok((Finish::Length, 0)));
    assert_eq!(g, expected(&c, 5, &[]));
    // a's state (least recently used) went; b's stayed.
    let b2 = [b.clone(), gb.clone(), vec![1]].concat();
    let (_, end) = collect(srv.send(b2, 3, false));
    assert_eq!(end, Ok((Finish::Length, b.len() + gb.len() - 1)));
    let a2 = [a, ga, vec![1]].concat();
    let (g, end) = collect(srv.send(a2.clone(), 3, false));
    assert_eq!((g, end), (expected(&a2, 3, &[]), Ok((Finish::Length, 0))));
    assert_eq!(srv.log().iter().filter(|l| l.starts_with("new ")).count(), 4);
    srv.stop();
}

/// A request whose plan does not fit next to a running one waits for it, then takes its memory.
#[test]
fn request_waits_for_memory() {
    let srv = server(2, 100, Opts { total: 150, step_ms: 1, ..Default::default() });
    let a = prompt(1, 9);
    let b = prompt(2, 9);
    let ra = srv.send(a.clone(), 60, true);
    let rb = srv.send(b.clone(), 10, true);
    let (ga, ea) = collect(ra);
    let (gb, eb) = collect(rb);
    assert_eq!((ga, ea), (expected(&a, 60, &[]), Ok((Finish::Length, 0))));
    assert_eq!((gb, eb), (expected(&b, 10, &[]), Ok((Finish::Length, 0))));
    let log = srv.log();
    assert!(!log.iter().any(|l| l.starts_with("step ") && l.contains(',')), "{log:?}");
    // b's state was made after a's last step.
    let last_a = log.iter().rposition(|l| l == "step 1").unwrap();
    let new_b = log.iter().position(|l| l == "new 2").unwrap();
    assert!(new_b > last_a, "{log:?}");
    srv.stop();
}

/// The mock vision encoder needs one temporary byte per patch.
fn image_params(bytes: usize) -> GenParams {
    let mut p = params(3, Vec::new());
    p.images.push(Arc::new(ImageInput { starts: vec![0], input: VisionInput { pixels: Vec::new(), grid: [1, 1, bytes] } }));
    p
}

#[test]
fn images_trim_excess_mapping_and_keep_prefix() {
    let srv = server(1, 200, Opts { total: 200, growable: true, ..Default::default() });
    let _ = collect(srv.send(prompt(1, 160), 2, false));
    let a = prompt(2, 10);
    let (ga, _) = collect(srv.send(a.clone(), 3, false));
    let b = [a, ga, vec![5]].concat();
    let result = collect(srv.send_p(b.clone(), image_params(100), false));
    assert_eq!(result, (expected(&b, 3, &[]), Ok((Finish::Length, b.len() - 2))));
    let log = srv.log();
    assert_eq!(log.iter().filter(|l| *l == "images").count(), 2, "{log:?}");
    assert!(!log.iter().any(|l| l.starts_with("drop ")));
    srv.stop();
}

#[test]
fn images_reclaim_idle_and_restore_conversation() {
    let dir = StoreDir::new("vision");
    let srv = store_server(2, Opts { total: 2200, ..Default::default() }, dir.opts(4096));
    let a = prompt(1, 20);
    let (ga, _) = collect(srv.send(a.clone(), 3, false));
    let b = prompt(2, 10);
    let result = collect(srv.send_p(b.clone(), image_params(500), false));
    assert_eq!(result, (expected(&b, 3, &[]), Ok((Finish::Length, 0))));
    let c = [a, ga, vec![5]].concat();
    let result = collect(srv.send(c.clone(), 3, false));
    assert_eq!(result, (expected(&c, 3, &[]), Ok((Finish::Length, c.len() - 2))));
    let log = srv.log();
    assert!(log.iter().any(|l| l == "drop 1") && log.iter().any(|l| l.starts_with("load ")), "{log:?}");
    srv.stop();
}

#[test]
fn images_can_borrow_space_from_the_selected_prefix() {
    let dir = StoreDir::new("vision-prefix");
    let o = Opts { total: 280, bonus: HEADROOM + 2048, chunk: 64, growable: true, recurrent: true, ..Default::default() };
    let srv = store_server(2, o, dir.opts(4096));
    let a = prompt(1, 150);
    let (ga, _) = collect(srv.send(a.clone(), 3, false));
    let b = [a, ga, vec![5]].concat();
    let c = prompt(2, 55);
    let gate = srv.gate.lock().unwrap();
    let rc = srv.send(c.clone(), 20, false);
    assert!(srv.wait_used(|n| n >= 152 + 55) >= 152 + 55);
    let rb = srv.send_p(b.clone(), image_params(120), false);
    drop(gate);
    assert_eq!(collect(rb), (expected(&b, 3, &[]), Ok((Finish::Length, b.len() - 2))));
    assert_eq!(collect(rc), (expected(&c, 20, &[]), Ok((Finish::Length, 0))));
    let log = srv.log();
    assert!(log.iter().any(|l| l == "load 1 152"), "{log:?}");
    assert!(log.iter().any(|l| l.starts_with("step ") && l.contains(',')), "{log:?}");
    srv.stop();
}

#[test]
fn optional_restore_does_not_stop_a_running_request() {
    let dir = StoreDir::new("restore-pressure");
    // The branch fits beside the running request. Loading the entire old conversation would not.
    let o = Opts { total: 205, bonus: HEADROOM + 2048, chunk: 64, growable: true, recurrent: true, ..Default::default() };
    let srv = store_server(2, o, dir.opts(4096));
    let mut branch = prompt(1, 21);
    let (_, end) = collect(srv.send(branch.clone(), 140, false));
    assert!(end.is_ok());
    assert_eq!(srv.free(None).unwrap()[0].stored, Some(160));
    branch.push(77);
    let a = prompt(2, 55);
    let gate = srv.gate.lock().unwrap();
    let ra = srv.send(a.clone(), 25, false);
    assert_eq!(srv.wait_used(|n| n >= 55), 55);
    let rb = srv.send_p(branch.clone(), image_params(80), false);
    drop(gate);
    assert_eq!(collect(ra), (expected(&a, 25, &[]), Ok((Finish::Length, 0))));
    assert_eq!(collect(rb), (expected(&branch, 3, &[]), Ok((Finish::Length, 0))));
    srv.stop();
}

#[test]
fn images_wait_without_retrying_every_step() {
    let srv = server(2, 100, Opts { total: 225, chunk: 16, ..Default::default() });
    let a = prompt(1, 9);
    let b = prompt(2, 10);
    let gate = srv.gate.lock().unwrap();
    let ra = srv.send(a.clone(), 50, false);
    assert_eq!(srv.wait_used(|n| n >= 100), 100);
    let rb = srv.send_p(b.clone(), image_params(80), false);
    drop(gate);
    assert_eq!(collect(ra), (expected(&a, 50, &[]), Ok((Finish::Length, 0))));
    assert_eq!(collect(rb), (expected(&b, 3, &[]), Ok((Finish::Length, 0))));
    let log = srv.log();
    // Once while busy, once after completion, once with the idle state freed.
    assert_eq!(log.iter().filter(|l| *l == "images").count(), 3, "{log:?}");
    srv.stop();
}

#[test]
fn images_propagate_non_memory_and_irrecoverable_errors() {
    let srv = server(2, 100, Opts { total: 225, ..Default::default() });
    let _ = collect(srv.send(prompt(1, 9), 3, false));
    let b = prompt(2, 10);
    let (_, end) = collect(srv.send_p(b.clone(), image_params(0), false));
    assert_eq!(end.unwrap_err(), "images: invalid image");
    assert!(!srv.log().iter().any(|l| l.starts_with("drop ")));
    let (_, end) = collect(srv.send_p(b.clone(), image_params(300), false));
    assert!(end.unwrap_err().contains("out of memory"));
    assert_eq!(collect(srv.send(b.clone(), 3, false)), (expected(&b, 3, &[]), Ok((Finish::Length, 0))));
    srv.stop();
}

/// Growable states: idle slots' mapped memory goes first; a request bigger than the device fails.
#[test]
fn growable_memory_is_shared() {
    let srv = server(2, 200, Opts { total: 220, growable: true, ..Default::default() });
    let a = prompt(1, 20);
    let (ga, end) = collect(srv.send(a.clone(), 30, true));
    assert_eq!(end, Ok((Finish::Length, 0)));
    // b needs most of the device: a's idle memory is unmapped.
    let b = prompt(2, 120);
    let (gb, end) = collect(srv.send(b.clone(), 60, true));
    assert_eq!(end, Ok((Finish::Length, 0)));
    assert_eq!(gb, expected(&b, 60, &[]));
    let a2 = [a, ga, vec![5]].concat();
    let (g, end) = collect(srv.send(a2.clone(), 5, true));
    assert_eq!(end, Ok((Finish::Length, 0)));
    assert_eq!(g, expected(&a2, 5, &[]));
    srv.stop();
    // Nothing else holds memory and it still does not fit: an error.
    let srv = server(2, 400, Opts { total: 100, growable: true, ..Default::default() });
    let (_, end) = collect(srv.send(prompt(1, 150), 5, true));
    assert!(end.as_ref().is_err_and(|e| e.contains("does not fit in device memory") && e.contains("about 100 positions")), "{end:?}");
    // The prompt fits, its completion runs out of memory: an error that says so.
    let (g, end) = collect(srv.send(prompt(3, 80), 50, true));
    assert!(end.as_ref().is_err_and(|e| e.contains("device memory is full at")), "{end:?}");
    assert!(!g.is_empty() && g.len() < 50 && g == expected(&prompt(3, 80), g.len(), &[]));
    // The slot works afterwards.
    let p = prompt(2, 10);
    let (g, end) = collect(srv.send(p.clone(), 5, true));
    assert_eq!((g, end), (expected(&p, 5, &[]), Ok((Finish::Length, 0))));
    srv.stop();
}

/// Fixed-size states bigger than the device: an error, and the server goes on.
#[test]
fn state_bigger_than_device_fails() {
    let srv = server(2, 100, Opts { total: 50, ..Default::default() });
    let (_, end) = collect(srv.send(prompt(1, 10), 5, false));
    assert!(end.as_ref().is_err_and(|e| e.contains("out of memory")), "{end:?}");
    srv.stop();
}

/// A request whose client went away ends (queued: before starting); the others go on.
#[test]
fn cancellation() {
    let srv = server(2, 4096, Opts { step_ms: 1, ..Default::default() });
    // Its client is gone before the scheduler can take it.
    let (tx, rx) = tmpsc::unbounded_channel();
    drop(rx);
    let job = Job { ids: prompt(9, 10), params: params(50, Vec::new()), mtp: false, tx, capture: None, model: 0 };
    srv.jobs.send(Work::Generate(QueuedJob { job, cache_key: Vec::new() })).unwrap();
    let a = prompt(1, 10);
    let mut ra = srv.send(a.clone(), 3000, false);
    let b = prompt(2, 10);
    let rb = srv.send(b.clone(), 40, false);
    for _ in 0..5 {
        assert!(matches!(ra.blocking_recv(), Some(Msg::Token(_))));
    }
    drop(ra);
    let (gb, eb) = collect(rb);
    assert_eq!((gb, eb), (expected(&b, 40, &[]), Ok((Finish::Length, 0))));
    let c = prompt(3, 10);
    let (gc, ec) = collect(srv.send(c.clone(), 10, false));
    assert_eq!((gc, ec), (expected(&c, 10, &[]), Ok((Finish::Length, 0))));
    let log = srv.log();
    // The dropped queued request never got a state; a stopped long before its 3000 tokens.
    assert_eq!(log.iter().filter(|l| l.starts_with("new ")).count(), 2, "{log:?}");
    let a_steps = log.iter().filter(|l| l.starts_with("step ") && l[5..].split(',').any(|s| s == "1")).count();
    assert!(a_steps < 1000, "{a_steps} steps of the cancelled request");
    srv.stop();
}

/// An error in one slot ends only its request; the slot serves the next one.
#[test]
fn error_isolation() {
    for mtp in [false, true] {
        let srv = server(2, 512, Opts { drafter: Drafter::Count, ..Default::default() });
        let bad = [prompt(1, 6), vec![FAIL], prompt(4, 3)].concat();
        let rbad = srv.send(bad, 50, mtp);
        let good = prompt(2, 12);
        let rgood = srv.send(good.clone(), 50, mtp);
        let (_, e) = collect(rbad);
        assert!(e.as_ref().is_err_and(|e| e.contains("injected failure")), "{e:?}");
        let (g, e) = collect(rgood);
        assert_eq!((g, e), (expected(&good, 50, &[]), Ok((Finish::Length, 0))));
        let p = prompt(3, 8);
        let (g, e) = collect(srv.send(p.clone(), 20, mtp));
        assert_eq!((g, e), (expected(&p, 20, &[]), Ok((Finish::Length, 0))));
        srv.stop();
    }
}

#[test]
fn draft_only_for_extra_predictions() {
    for drafter in [Drafter::Count, Drafter::Conf] {
        for budget in 2..=3 {
            let srv = server(1, 64, Opts { drafter, ..Default::default() });
            let p = prompt(1, 10);
            let (g, end) = collect(srv.send(p.clone(), budget, true));
            assert_eq!(end, Ok((Finish::Length, 0)));
            assert_eq!(g, expected(&p, budget, &[]));
            let log = srv.log();
            let rooms: Vec<_> = log.iter().filter_map(|line| line.strip_prefix("draft room ")).collect();
            assert_eq!(rooms, if budget == 2 { vec![] } else { vec!["1"] }, "{log:?}");
            srv.stop();
        }
    }
}

/// Stop tokens, budgets and the context limit.
#[test]
fn stops_budgets_and_context() {
    let srv = server(2, 64, Opts::default());
    let p = prompt(1, 10);
    let full = expected(&p, 20, &[]);
    let (g, e) = collect(srv.send_p(p.clone(), params(20, vec![full[4]]), true));
    let stopped = expected(&p, 20, &[full[4]]);
    assert_eq!((g, e), (stopped.clone(), Ok((Finish::Stop, 0))));
    assert!(stopped.len() <= 5);
    // max_tokens beyond the context: the context ends it.
    let (g, e) = collect(srv.send(prompt(2, 50), 100, true));
    assert_eq!(g.len(), 14);
    assert_eq!(e, Ok((Finish::Length, 0)));
    let (g, e) = collect(srv.send(prompt(3, 64), 10, true));
    assert!(g.is_empty() && e.as_ref().is_err_and(|e| e.contains("exceeds the context")), "{e:?}");
    let (_, e) = collect(srv.send(Vec::new(), 10, true));
    assert!(e.is_err());
    srv.stop();
}

/// An unload request waits for the running requests.
#[test]
fn unload_waits_for_running() {
    let srv = server(2, 512, Opts { step_ms: 1, ..Default::default() });
    let p = prompt(1, 10);
    let rx = srv.send(p.clone(), 50, false);
    let (ack, acked) = mpsc::channel();
    srv.jobs.send(Work::Unload(ack)).unwrap();
    let (g, e) = collect(rx);
    assert_eq!((g, e), (expected(&p, 50, &[]), Ok((Finish::Length, 0))));
    assert!(srv.worker.join().unwrap());
    drop(acked);
}

/// A short request arriving during a long prefill takes the next turn. The two longer
/// prompts then alternate, even without a decoder to make them yield. Use a progress callback
/// to inject both arrivals at a known boundary, independent of host thread scheduling.
#[test]
fn prefill_rotates_after_admitting_new_arrivals() {
    let srv = server(3, 512, Opts { chunk: 8, max_prefill: 64, recurrent: true, drafter: Drafter::Conf, ..Default::default() });
    let (a, b, c) = (prompt(1, 41), prompt(2, 5), prompt(3, 27));
    let (tx, rx) = mpsc::channel();
    let gate = Arc::new(Mutex::new(()));
    let hold = gate.lock().unwrap();
    let block = gate.clone();
    let mut p = params(10, Vec::new());
    p.progress = Some(quench6k_engine::session::Progress(Arc::new(move |pos, _| {
        if pos == 8 {
            tx.send(()).unwrap();
            drop(block.lock().unwrap());
        }
    })));
    let ra = srv.send_p(a.clone(), p, true);
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let rb = srv.send(b.clone(), 1, false);
    let rc = srv.send(c.clone(), 10, true);
    drop(hold);

    for (prompt, reply, n) in [(&b, rb, 1), (&c, rc, 10), (&a, ra, 10)] {
        assert_eq!(collect(reply), (expected(prompt, n, &[]), Ok((Finish::Length, 0))));
    }
    let turns: Vec<_> = srv.log().iter().filter_map(|line| line.strip_prefix("prefill ")?.parse::<usize>().ok()).collect();
    assert_eq!(turns, [1, 2, 3, 1, 3, 1, 3, 1, 3, 1, 1]);
    // Each prompt kept its own pre-final snapshot despite sharing the workspace.
    for (prompt, reused) in [(a, 40), (c, 24)] {
        let reply = srv.send(prompt.clone(), 10, true);
        assert_eq!(collect(reply), (expected(&prompt, 10, &[]), Ok((Finish::Length, reused))));
    }
    srv.stop();
}

/// A prompt prefilled while another request decodes takes turns with its steps (--prefill-share).
#[test]
fn prefill_interleaves_with_decode() {
    let srv = server_with(2, 16384, Opts { chunk: 128, prefill_ms: 1, step_ms: 1, ..Default::default() }, 0.5);
    let a = prompt(1, 4);
    let mut ra = srv.send(a.clone(), 1000, true);
    let mut ga = Vec::new();
    for _ in 0..3 {
        let Some(Msg::Token(t)) = ra.blocking_recv() else { panic!() };
        ga.push(t);
    }
    let b = prompt(2, 10000);
    let (gb, eb) = collect(srv.send(b.clone(), 10, true));
    assert_eq!((gb, eb), (expected(&b, 10, &[]), Ok((Finish::Length, 0))));
    let (rest, ea) = collect(ra);
    ga.extend(rest);
    assert_eq!((ga, ea), (expected(&a, 1000, &[]), Ok((Finish::Length, 0))));
    let log = srv.log();
    let first = log.iter().position(|l| l == "prefill 2").unwrap();
    let last = log.iter().rposition(|l| l == "prefill 2").unwrap();
    let between = log[first..last].iter().filter(|l| l.starts_with("step ")).count();
    assert!(between > 5, "{between} steps during the prefill: {:?}", &log[first..=last]);
    srv.stop();
}

/// The step-cost fit follows observed steps; a sequence's shares add up to the step.
#[test]
fn step_cost_shares() {
    let mut c = StepCost::new(0.010, 0.0018, 0.0024, 8, 8);
    for i in 0..400 {
        let r = [1, 2, 4, 8, 12, 32][i % 6];
        c.add(r.min(8), r, 0.0078 + 0.002 * r as f64);
    }
    let (a, b) = c.rows.fit();
    assert!((a - 0.0078).abs() < 0.0003 && (b - 0.002).abs() < 0.0001, "{a} {b}");
    assert_eq!(c.share(1, 4, 4), 1.0);
    let widths = [1, 4, 2, 1];
    let total: f64 = widths.iter().map(|&w| c.share(4, w, 8)).sum();
    assert!((total - 1.0).abs() < 1e-9, "{total}");
    // Eight sequences: a plain row costs (a/8 + b), three more drafts 3b more.
    let plain = c.share(8, 1, 8) * (a + 8.0 * b);
    assert!((plain - (a / 8.0 + b)).abs() < 1e-9);
}

/// The batch's draft plan: drafts where their rows pay, none where the rows and the drafter pass cost
/// more than they return; a step shape that costs more than its rows (learnt from steps run) is
/// avoided; drafts without a drafter pass (prompt lookup) pay sooner.
#[test]
fn draft_plans() {
    let want = |q, pass| Want { q: [q; MAX_DRAFTS], most: 7, pass, kept: None };
    // Inkling-like: plain steps of 8 sequences 11.6 ms, 0.75 ms per row beyond, drafter passes
    // 1 + 0.28 ms per sequence.
    let mut c = StepCost::new(0.0045, 0.0008, 0.0006, 8, 8);
    for _ in 0..50 {
        for r in [8, 16, 24, 32] {
            c.add(8, r, 0.0116 + 0.00075 * (r - 8) as f64);
        }
        for m in [1, 8] {
            c.add_pass(m, 0.001 + 0.00028 * m as f64);
        }
    }
    assert!((c.time(8, 20) - (0.0116 + 0.00075 * 12.0)).abs() < 2e-4, "{}", c.time(8, 20));
    assert!((c.pass_time(4) - (0.001 + 0.00028 * 4.0)).abs() < 1e-4, "{}", c.pass_time(4));
    let p = c.plan(&[want(0.9, true); 8]);
    assert!(p.limits.iter().all(|&k| k >= 2), "{p:?}");
    assert!(p.row_value > 0.3 && p.row_value < 0.9, "{p:?}");
    assert_eq!(c.plan(&[want(0.3, true); 8]).limits, vec![0; 8]);
    // Drafters that state probabilities: a pass that brings a likely draft pays, one whose kept drafts
    // are rarely accepted does not; the plan says about how many rows a pass brings.
    let kept = |k, a| Want { q: [0.6; MAX_DRAFTS], most: 7, pass: true, kept: Some((k, a)) };
    let p = c.plan(&[kept(1.2, 1.15); 8]);
    assert_eq!(p.limits, vec![1; 8], "{p:?}");
    assert_eq!(c.plan(&[kept(0.4, 0.3); 8]).limits, vec![0; 8]);
    // Sequences that cannot draft (plain requests) get none; the others still do.
    let mut wants = vec![want(0.9, true); 8];
    wants[3].most = 0;
    let p = c.plan(&wants);
    assert!(p.limits[3] == 0 && p.limits[0] >= 2, "{p:?}");
    // Hy4-like: 2 sequences 11.7 ms plus 1.9 ms a row, 8 sequences 21.8 ms, drafter passes 2.3 ms.
    let mut c = StepCost::new(0.010, 0.0018, 0.0024, 8, 8);
    for _ in 0..50 {
        for r in [2, 4, 6] {
            c.add(2, r, 0.0117 + 0.0019 * (r - 2) as f64);
        }
        c.add(8, 8, 0.0218);
        c.add_pass(1, 0.0023);
        c.add_pass(2, 0.0024);
    }
    let p2 = c.plan(&[want(0.6, true); 2]);
    assert!(p2.limits.iter().all(|&k| k >= 1), "{p2:?}");
    // Likely drafts pay at 8 sequences too, until a step of 9 rows turns out to cost 8 ms more than
    // the plain step (and the rows beyond it as much each as before).
    let p8 = c.plan(&[want(0.9, true); 8]);
    assert!(p8.limits.iter().all(|&k| k >= 1), "{p8:?}");
    for _ in 0..5 {
        c.add(8, 9, 0.030);
    }
    assert_eq!(c.plan(&[want(0.9, true); 8]).limits, vec![0; 8]);
    // Prompt-lookup drafts (no pass) at the same chance still pay their rows.
    assert!(c.plan(&[want(0.75, false); 2]).limits.iter().sum::<usize>() >= 2);
}

/// A new conversation sharing only a beginning (a system prompt) with an idle slot's takes a free
/// slot; the idle conversation keeps its own.
#[test]
fn shared_beginning_does_not_take_a_slot() {
    let srv = server(2, 512, Opts::default());
    let system = prompt(7, 6);
    let a = [system.clone(), prompt(1, 30)].concat();
    let (ga, _) = collect(srv.send(a.clone(), 5, false));
    let b = [system.clone(), prompt(2, 30)].concat();
    let (gb, end) = collect(srv.send(b.clone(), 5, false));
    assert_eq!((gb, end), (expected(&b, 5, &[]), Ok((Finish::Length, 0))));
    let a2 = [a.clone(), ga.clone(), vec![9]].concat();
    let (_, end) = collect(srv.send(a2, 3, false));
    assert_eq!(end, Ok((Finish::Length, a.len() + ga.len() - 1)));
    srv.stop();
}

/// Prefill chunks end at multiples of the chunk size whatever was reused.
#[test]
fn prefill_chunks_are_aligned() {
    let srv = server(1, 512, Opts { chunk: 8, ..Default::default() });
    let a = prompt(1, 13);
    let (ga, _) = collect(srv.send(a.clone(), 4, false));
    // Continues a's conversation: 13 + 3 tokens reused, the rest from position 16 in chunks of 8.
    let a2 = [a.clone(), ga.clone(), prompt(2, 20)].concat();
    let (_, end) = collect(srv.send(a2.clone(), 2, false));
    assert_eq!(end, Ok((Finish::Length, a.len() + ga.len() - 1)));
    let chunks: Vec<String> = srv.log().into_iter().filter(|l| l.starts_with("chunk ")).collect();
    assert_eq!(chunks, ["chunk 1 0..8", "chunk 1 8..13", "chunk 1 16..24", "chunk 1 24..32", "chunk 1 32..37"]);
    srv.stop();
}

/// A recurrent engine (rewinds only to snapshots, as Mistral 5): the same prompt again (a retry, a
/// regenerated answer) reuses all but its last chunk, and a prompt that branches inside the last turn
/// reuses up to the earlier prompt's end; the output is the same as fresh.
#[test]
fn recurrent_prompt_again_reuses_all_but_a_chunk() {
    let srv = server(1, 1024, Opts { chunk: 8, recurrent: true, ..Default::default() });
    let a = prompt(1, 45);
    let (ga, end) = collect(srv.send(a.clone(), 6, false));
    assert_eq!((ga.clone(), end), (expected(&a, 6, &[]), Ok((Finish::Length, 0))));
    // The snapshot before the last chunk (40..45) and at the prompt's end.
    let snaps: Vec<String> = srv.log().into_iter().filter(|l| l.starts_with("snapshot ")).collect();
    assert_eq!(snaps, ["snapshot 1 40", "snapshot 1 45"]);
    for _ in 0..2 {
        let (g, end) = collect(srv.send(a.clone(), 6, false));
        assert_eq!((g, end), (ga.clone(), Ok((Finish::Length, 40))));
    }
    // The next turn, then a branch inside it (after the first prompt's end) and a retry of the first.
    let b = [a.clone(), ga.clone(), prompt(2, 20)].concat();
    let (gb, end) = collect(srv.send(b.clone(), 4, false));
    assert_eq!((gb, end), (expected(&b, 4, &[]), Ok((Finish::Length, a.len() + ga.len() - 1))));
    let c = [a.clone(), vec![7; 30]].concat();
    let (gc, end) = collect(srv.send(c.clone(), 4, false));
    assert_eq!((gc, end), (expected(&c, 4, &[]), Ok((Finish::Length, a.len()))));
    let (g, end) = collect(srv.send(a.clone(), 6, false));
    assert_eq!((g, end), (ga, Ok((Finish::Length, 40))));
    srv.stop();
}

/// Several chunks in one call (nobody decoding) stop before the chunk holding the prompt's last token,
/// also when the prompt ends at a chunk boundary.
#[test]
fn merged_calls_leave_the_last_chunk_alone() {
    let srv = server(1, 1024, Opts { chunk: 8, max_prefill: 64, recurrent: true, ..Default::default() });
    for (len, want) in [(45, vec!["0..8", "8..40", "40..45"]), (40, vec!["0..8", "8..32", "32..40"])] {
        let p = prompt(len as i32, len);
        let before = srv.log().len();
        let (g, end) = collect(srv.send(p.clone(), 2, false));
        assert_eq!((g, end), (expected(&p, 2, &[]), Ok((Finish::Length, 0))));
        let chunks: Vec<String> = srv.log()[before..].iter().filter_map(|l| l.strip_prefix("chunk ")).map(|l| l.split_once(' ').unwrap().1.to_string()).collect();
        assert_eq!(chunks, want);
        let (_, end) = collect(srv.send(p.clone(), 2, false));
        assert_eq!(end, Ok((Finish::Length, want.last().unwrap().split_once("..").unwrap().0.parse().unwrap())));
    }
    srv.stop();
}

/// The most sequences any step ran together.
fn widest(log: &[String]) -> usize {
    log.iter().filter_map(|l| l.strip_prefix("step ")).map(|l| l.split(',').count()).max().unwrap_or(0)
}

/// Requests of the given prompt lengths sent at once (32 tokens each, no drafts): all complete with
/// their own tokens; returns the most that stepped together.
fn run_layout(srv: &Server, lens: &[usize]) -> usize {
    let prompts: Vec<Vec<i32>> = lens.iter().enumerate().map(|(i, &n)| prompt(i as i32, n)).collect();
    // All arrive before the first prefill: else a sending thread descheduled between two sends lets
    // the requests already sent finish before the next one starts, and fewer step together.
    let gate = srv.gate.lock().unwrap();
    let rxs: Vec<Reply> = prompts.iter().map(|p| srv.send(p.clone(), 32, false)).collect();
    drop(gate);
    for (i, rx) in rxs.into_iter().enumerate() {
        let (g, e) = collect(rx);
        assert_eq!(e, Ok((Finish::Length, 0)), "{lens:?}: request {i}");
        assert!(g == expected(&prompts[i], 32, &[]), "{lens:?}: request {i}: wrong tokens");
    }
    widest(&srv.log())
}

/// Inkling's catalog setting (8 slots, --context 1048576) on the measured device: one conversation of
/// 1M, two of 512K, four of 256K, eight of 128K, or a mix, run at the same time (each with its plan:
/// prompt + completion + margin); two of 1M take turns.
#[test]
fn inkling_conversations_share_the_device() {
    let ctx = 1 << 20;
    for n in [1usize, 2, 4, 8] {
        let srv = server(8, ctx, Opts::inkling());
        let len = ctx / n - PLAN_MARGIN - 64;
        assert_eq!(run_layout(&srv, &vec![len; n]), n, "{n} x {len}");
        srv.stop();
    }
    let srv = server(8, ctx, Opts::inkling());
    let mix = [600_000, 150_000, 150_000, 50_000, 50_000, 50_000, 20_000, 20_000];
    assert_eq!(run_layout(&srv, &mix), 8, "{mix:?}");
    srv.stop();
    let srv = server(8, ctx, Opts::inkling());
    assert_eq!(run_layout(&srv, &[ctx - 8192, ctx - 8192]), 1);
    srv.stop();
}

/// Flint (8 slots, --context 262144): eight conversations of 256K fit at once.
#[test]
fn flint_conversations_share_the_device() {
    let ctx = 1 << 18;
    for n in [1usize, 2, 4, 8] {
        let srv = server(8, ctx, Opts::flint());
        let len = ctx / n - PLAN_MARGIN - 64;
        assert_eq!(run_layout(&srv, &vec![len; n]), n, "{n} x {len}");
        srv.stop();
    }
    let srv = server(8, ctx, Opts::flint());
    assert_eq!(run_layout(&srv, &[ctx - PLAN_MARGIN - 64; 8]), 8);
    srv.stop();
}

/// Hy4-flash (8 slots, --context 262144): the device holds about 200K positions in all, so a 250K
/// prompt fails at once with an error that says how much fits; 190K runs alone, two of 90K, four of 38K
/// and eight of 12K run at once (plans: prompt + completion + PLAN_MARGIN, and 0.15 GiB per state), two
/// of 120K take turns.
#[test]
fn hy4_conversations_share_what_fits() {
    let ctx = 1 << 18;
    let srv = server(8, ctx, Opts::hy4());
    let (g, e) = collect(srv.send(prompt(1, 250_000), 8, false));
    assert!(g.is_empty() && e.as_ref().is_err_and(|e| e.contains("does not fit in device memory") && e.contains("one sequence fits about")), "{e:?}");
    assert_eq!(run_layout(&srv, &[190_000]), 1);
    srv.stop();
    for (n, len) in [(2usize, 90_000usize), (4, 38_000), (8, 12_000)] {
        let srv = server(8, ctx, Opts::hy4());
        assert_eq!(run_layout(&srv, &vec![len; n]), n, "{n} x {len}");
        srv.stop();
    }
    let srv = server(8, ctx, Opts::hy4());
    assert_eq!(run_layout(&srv, &[120_000, 120_000]), 1);
    srv.stop();
}

/// Requests at --context: a prompt of the whole context fails with an error; one token short of it
/// gets its one token.
#[test]
fn inkling_context_limit() {
    let ctx = 1 << 20;
    let srv = server(8, ctx, Opts::inkling());
    let (g, e) = collect(srv.send(prompt(1, ctx), 8, false));
    assert!(g.is_empty() && e.as_ref().is_err_and(|e| e.contains("exceeds the context of 1048576")), "{e:?}");
    let p = prompt(2, ctx - 1);
    let (g, e) = collect(srv.send(p.clone(), 8, false));
    assert_eq!((g, e), (expected(&p, 1, &[]), Ok((Finish::Length, 0))));
    srv.stop();
}

/// Idle conversations give their whole state up (caches and rings), least recently used first, for a
/// new conversation of 1M; the most recent ones stay cached.
#[test]
fn idle_conversations_give_way_to_a_long_one() {
    let ctx = 1 << 20;
    let srv = server(8, ctx, Opts::inkling());
    let convs: Vec<Vec<i32>> = (0..8).map(|i| prompt(i, 100_000)).collect();
    let mut outs = Vec::new();
    for c in &convs {
        let (g, e) = collect(srv.send(c.clone(), 8, false));
        assert_eq!(e, Ok((Finish::Length, 0)));
        outs.push(g);
    }
    let long = prompt(99, ctx - 8192);
    let (g, e) = collect(srv.send(long.clone(), 32, false));
    assert_eq!((g, e), (expected(&long, 32, &[]), Ok((Finish::Length, 0))));
    // Conversation 0's slot (least recently used) took the long one; then 1, 2, .. gave way in order.
    let dropped: Vec<usize> = srv.log().iter().filter_map(|l| l.strip_prefix("drop ")?.parse().ok()).collect();
    assert!(!dropped.is_empty() && dropped.iter().enumerate().all(|(k, &id)| id == k + 2), "{dropped:?}");
    // The most recent conversation goes on from its cache; the first evicted one starts over.
    let go_on = |i: usize| {
        let p = [convs[i].clone(), outs[i].clone(), vec![5]].concat();
        let (g, e) = collect(srv.send(p.clone(), 4, false));
        assert_eq!(g, expected(&p, 4, &[]));
        e.unwrap().1
    };
    assert_eq!(go_on(7), convs[7].len() + outs[7].len() - 1);
    assert_eq!(go_on(1), 0);
    srv.stop();
}

/// A decoding conversation that grows into memory an idle one holds takes it (the idle one is dropped
/// while the request decodes) and completes.
#[test]
fn decode_growth_takes_idle_memory() {
    let ctx = 1 << 20;
    let o = Opts::inkling();
    let srv = server(2, ctx, o.clone());
    let idle = prompt(1, ctx - 8192);
    let (_, e) = collect(srv.send(idle, 8, false));
    assert_eq!(e, Ok((Finish::Length, 0)));
    // A prompt whose prefill fits beside the idle conversation, whose completion does not.
    let avail = o.total - srv.used.load(Ordering::Relaxed) - o.fixed - o.snap;
    let fits = avail / o.per / o.grain * o.grain;
    let p = prompt(2, fits - 2 * o.grain);
    let n = 4 * o.grain;
    let (g, e) = collect(srv.send(p.clone(), n, false));
    assert_eq!(e, Ok((Finish::Length, 0)));
    assert!(g == expected(&p, n, &[]));
    let log = srv.log();
    let dropped = log.iter().position(|l| l == "drop 1").expect("idle state dropped");
    let last_chunk = log.iter().rposition(|l| l.starts_with("chunk 2 ")).unwrap();
    assert!(dropped > last_chunk, "dropped during the prefill, not the decode");
    srv.stop();
}

/// Running requests that together outgrow the device: the newest one beyond its plan ends with an
/// error that says so; the older one completes.
#[test]
fn outgrowing_requests_newest_gives_way() {
    let cfg = Config { slots: 2, context: 100_000, plan_tokens: 100, prefill_share: 1.0, prefill_piece: Duration::from_millis(125), busy_save: BUSY_SAVE, unload_idle: None, store: None };
    // Plans: 4000 + 100 + 4096 and 5000 + 100 + 4096 positions; both grow past them.
    let srv = server_cfg(cfg, Opts { total: 20_000, growable: true, step_ms: 1, ..Default::default() });
    let a = prompt(1, 4000);
    let mut ra = srv.send(a.clone(), 14_000, false);
    let Some(Msg::Token(first)) = ra.blocking_recv() else { panic!() };
    let b = prompt(2, 5000);
    let mut rb = srv.send(b.clone(), 8000, false);
    let Some(Msg::Token(b_first)) = rb.blocking_recv() else { panic!() };
    srv.pace.store(0, Ordering::Relaxed);
    let (gb, eb) = collect(rb);
    let (ga, ea) = collect(ra);
    assert_eq!(([vec![first], ga].concat(), ea), (expected(&a, 14_000, &[]), Ok((Finish::Length, 0))));
    assert!(eb.as_ref().is_err_and(|e| e.contains("newest") && e.contains("beyond its plan")), "{eb:?}");
    let gb = [vec![b_first], gb].concat();
    assert!(gb.len() > 4196 && gb.len() < 8000 && gb == expected(&b, gb.len(), &[]), "{}", gb.len());
    srv.stop();
}

/// An older request beyond its plan gives way to a newer one within its plan.
#[test]
fn outgrowing_requests_plans_are_kept() {
    let cfg = Config { slots: 2, context: 100_000, plan_tokens: 100, prefill_share: 1.0, prefill_piece: Duration::from_millis(125), busy_save: BUSY_SAVE, unload_idle: None, store: None };
    let srv = server_cfg(cfg, Opts { total: 20_000, growable: true, step_ms: 1, ..Default::default() });
    // A's plan: 1000 + 100 + 4096 positions; it grows to 3500 before B (plan 9000 + 100 + 4096) starts.
    let a = prompt(1, 1000);
    let mut ra = srv.send(a.clone(), 16_000, false);
    let mut ga = Vec::new();
    while ga.len() < 2500 {
        let Some(Msg::Token(t)) = ra.blocking_recv() else { panic!() };
        ga.push(t);
    }
    let b = prompt(2, 9000);
    let mut rb = srv.send(b.clone(), 4000, false);
    let Some(Msg::Token(b_first)) = rb.blocking_recv() else { panic!() };
    srv.pace.store(0, Ordering::Relaxed);
    let (gb, eb) = collect(rb);
    assert_eq!(([vec![b_first], gb].concat(), eb), (expected(&b, 4000, &[]), Ok((Finish::Length, 0))));
    let (rest, ea) = collect(ra);
    ga.extend(rest);
    assert!(ea.as_ref().is_err_and(|e| e.contains("beyond its plan")), "{ea:?}");
    assert!(ga.len() > 4196 && ga.len() < 16_000 && ga == expected(&a, ga.len(), &[]), "{}", ga.len());
    srv.stop();
}

/// A prefill chunk that runs out of memory after it advanced the sequence is not fed a second time:
/// the request fails with an error that says so, and the server goes on.
#[test]
fn prefill_failing_after_advancing_is_not_repeated() {
    let o = Opts { total: 250, growable: true, snap: 150, snap_at: 64, snap_late: true, chunk: 32, ..Default::default() };
    let srv = server(2, 1000, o);
    // An idle conversation (below the snapshot's position) holds memory the snapshot needs.
    let (_, e) = collect(srv.send(prompt(1, 40), 8, false));
    assert_eq!(e, Ok((Finish::Length, 0)));
    let (g, e) = collect(srv.send(prompt(2, 100), 8, false));
    assert!(g.is_empty() && e.as_ref().is_err_and(|e| e.contains("after advancing")), "{e:?}");
    let p = prompt(3, 20);
    let (g, e) = collect(srv.send(p.clone(), 8, false));
    assert_eq!((g, e), (expected(&p, 8, &[]), Ok((Finish::Length, 0))));
    srv.stop();
}

/// Freeing moves idle slots' contexts out (their states dropped: the conversation is prefilled again
/// when it goes on) and never touches a running request, which completes as it would have.
#[test]
fn free_drops_idle_contexts_only() {
    let srv = server(3, 512, Opts { step_ms: 2, ..Default::default() });
    let a = prompt(1, 9);
    let b = prompt(2, 11);
    let (ga, _) = collect(srv.send(a.clone(), 6, false));
    let (_gb, _) = collect(srv.send(b.clone(), 6, false));
    let c = prompt(3, 7);
    let rc = srv.send(c.clone(), 200, false);
    // Running: c's slot.
    while srv.metrics.live.iter().all(|l| l.phase() != 2) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let running = (0..3).find(|&i| srv.metrics.live[i].phase() == 2).unwrap();
    let e = srv.free(Some(running)).unwrap_err();
    assert!(e.contains("running"), "{e}");
    let freed = srv.free(None).unwrap();
    assert_eq!(freed.len(), 2, "{freed:?}");
    assert!(freed.iter().all(|f| f.slot != running && f.stored.is_none() && f.bytes > 0), "{freed:?}");
    assert_eq!(freed.iter().map(|f| f.tokens).sum::<usize>(), a.len() + b.len() + 2 * 6 - 2);
    // Nothing left to free.
    assert!(srv.free(None).unwrap().is_empty());
    let (g, end) = collect(rc);
    assert_eq!((g, end), (expected(&c, 200, &[]), Ok((Finish::Length, 0))));
    // a's conversation goes on from nothing, with the same tokens.
    let a2 = [a.clone(), ga.clone(), vec![5]].concat();
    let (g, end) = collect(srv.send(a2.clone(), 5, false));
    assert_eq!((g, end), (expected(&a2, 5, &[]), Ok((Finish::Length, 0))));
    let log = srv.log();
    assert_eq!(log.iter().filter(|l| l.starts_with("drop ")).count(), 2, "{log:?}");
    srv.stop();
}

/// The idle-context limits move idle contexts out on their own: the cap least recently used first,
/// the timer once a slot has been idle long enough.
#[test]
fn idle_limits_move_contexts_out() {
    let srv = server(3, 512, Opts { growable: true, fixed: 100, ..Default::default() });
    let (a, b) = (prompt(1, 40), prompt(2, 20));
    let _ = collect(srv.send(a.clone(), 4, false));
    let (gb, _) = collect(srv.send(b.clone(), 4, false));
    let held = srv.used.load(Ordering::Relaxed);
    assert!(held > 200, "{held}");
    // A cap that holds b's context but not a's too: a's (least recently used) goes.
    let limits = &srv.metrics.memory.limits;
    limits.init(memory::Setting { idle_context_gib: Some(150.0 / (1u64 << 30) as f64), idle_context_minutes: None }, None);
    let left = srv.wait_used(|u| u < held);
    assert!(left > 100 && left <= 150, "{left}");
    let b2 = [b.clone(), gb.clone(), vec![3]].concat();
    let (_, end) = collect(srv.send(b2, 3, false));
    assert_eq!(end, Ok((Finish::Length, b.len() + gb.len() - 1)));
    // The timer: idle for 0 minutes moves everything idle out.
    limits.init(memory::Setting { idle_context_gib: None, idle_context_minutes: Some(0.0) }, None);
    assert_eq!(srv.wait_used(|u| u == 0), 0);
    limits.init(memory::Setting::default(), None);
    let (g, end) = collect(srv.send(a.clone(), 4, false));
    assert_eq!((g, end), (expected(&a, 4, &[]), Ok((Finish::Length, 0))));
    srv.stop();
}

/// Calls cut inside a chunk end at multiples of the granule, more than `min` tokens in, leaving more than
/// `min` of the chunk; otherwise at the chunk's end.
#[test]
fn pieces_cut_at_the_granule() {
    let p = Pieces { granule: 128, min: 64 };
    assert_eq!(cut(0, 8192, 1, p), 128);
    assert_eq!(cut(0, 8192, 300, p), 256);
    assert_eq!(cut(0, 8192, 8150, p), 8064);
    assert_eq!(cut(0, 8192, 10_000, p), 8192);
    // Not more than `min` left of the chunk: the chunk's end.
    assert_eq!(cut(0, 8120, 8100, p), 8120);
    assert_eq!(cut(0, 8150, 8100, p), 8064);
    // From a position off the granule (a reused prefix): more than `min` tokens in.
    assert_eq!(cut(8000, 16384, 1, p), 8192);
    assert_eq!(cut(8150, 16384, 1, p), 8320);
    assert_eq!(cut(8100, 8192, 1, p), 8192);
    // A short chunk is never cut.
    assert_eq!(cut(0, 100, 1, p), 100);
}

/// The prefill cost fit: from whole chunks alone, pieces that take about the target (the fixed part
/// unknown); with pieces of several lengths, the fixed part too, and pieces that stay efficient.
#[test]
fn prefill_cost_sizes_pieces() {
    // Mistral 5-like: 30 ms a call, 0.08 s per 1K tokens, 0.5 s more per 1K tokens per 1M positions.
    let truth = |n: usize, at: usize| 0.03 + n as f64 / 1024.0 * (0.08 + 0.5 * (at as f64 + n as f64 / 2.0) / (1u64 << 20) as f64);
    let mut c = PrefillCost::new();
    for k in 0..90 {
        c.add(8192, k * 8192, truth(8192, k * 8192));
    }
    for at in [32_768, 700_000] {
        let n = c.tokens_for(0.125, at);
        let t = truth(n, at);
        assert!(t > 0.1 && t < 0.16, "at {at}: {n} tokens take {t:.3}s");
    }
    // Pieces of several lengths: the fit finds the fixed part.
    for k in 0..40 {
        let n = [128, 256, 640, 1280][k % 4];
        let at = 600_000 + k * 700;
        c.add(n, at, truth(n, at));
    }
    let [f, u, v] = c.fit();
    assert!((f - 0.03).abs() < 0.004 && (u - 0.08).abs() < 0.01 && (v - 0.5).abs() < 0.05, "{f} {u} {v}");
    for (at, lo, hi) in [(32_768, 900, 1100), (700_000, 200, 260)] {
        let n = c.tokens_for(0.125, at);
        assert!(n >= lo && n <= hi, "at {at}: {n} tokens");
        assert!((c.time(n, at) - 0.125).abs() < 0.005);
    }
    // A target below what the fixed part allows: pieces of at least the fixed part / PIECE_FIXED_SHARE.
    let n = c.tokens_for(0.01, 700_000);
    assert!(truth(n, 700_000) >= 0.03 / PIECE_FIXED_SHARE * 0.95, "{n}");
}

fn server_pieces(o: Opts, piece: Duration) -> Server {
    server_cfg(Config { slots: 2, context: 16384, plan_tokens: 16384, prefill_share: 0.5, prefill_piece: piece, busy_save: BUSY_SAVE, unload_idle: None, store: None }, o)
}

/// The calls of state `id` logged as (from, to).
fn calls_of(log: &[String], id: usize) -> Vec<(usize, usize)> {
    log.iter()
        .filter_map(|l| l.strip_prefix(&format!("chunk {id} ")))
        .map(|r| {
            let (a, b) = r.split_once("..").unwrap();
            (a.parse().unwrap(), b.parse().unwrap())
        })
        .collect()
}

/// An engine whose calls may end inside chunks: a prompt prefilled while another request decodes goes in
/// pieces (at the granule, never across a chunk boundary, each and what it leaves of its chunk more than
/// `min`), sized to about --prefill-piece-ms from the measured costs; its output is the same, and the
/// snapshot before its last piece lets the prompt again reuse all but that piece. Alone, whole chunks.
#[test]
fn invariant_prefill_goes_in_pieces_while_others_decode() {
    let pieces = Pieces { granule: 8, min: 4 };
    let o = Opts { chunk: 256, prefill_us: 20, step_ms: 1, recurrent: true, pieces: Some(pieces), ..Default::default() };
    let srv = server_pieces(o, Duration::from_millis(1));
    // Alone: whole chunks.
    let b = prompt(2, 3000);
    let (gb, end) = collect(srv.send(b.clone(), 4, false));
    assert_eq!((gb.clone(), end), (expected(&b, 4, &[]), Ok((Finish::Length, 0))));
    let alone = calls_of(&srv.log(), 1);
    assert!(alone.iter().all(|&(a, e)| e - a == 256 || e == b.len()), "{alone:?}");
    // While a decodes: pieces.
    let a = prompt(1, 4);
    let mut ra = srv.send(a.clone(), 100_000, false);
    let Some(Msg::Token(first)) = ra.blocking_recv() else { panic!() };
    let c = prompt(3, 3000);
    let before = srv.log().len();
    let (gc, end) = collect(srv.send(c.clone(), 4, false));
    assert_eq!((gc, end), (expected(&c, 4, &[]), Ok((Finish::Length, 0))));
    let log = srv.log()[before..].to_vec();
    let id = log.iter().find_map(|l| l.strip_prefix("chunk ")?.split_once(' ')?.0.parse::<usize>().ok()).unwrap();
    let calls = calls_of(&log, id);
    assert!(calls.len() > 3000 / 256 + 5, "{calls:?}");
    let mut at = 0;
    for &(a0, e) in &calls {
        assert_eq!(a0, at, "{calls:?}");
        let chunk_end = ((a0 / 256 + 1) * 256).min(c.len());
        assert!(e <= chunk_end, "{a0}..{e} crosses a chunk boundary");
        if e < chunk_end {
            assert!(e % 8 == 0 && e - a0 > 4 && chunk_end - e > 4, "{a0}..{e}");
        }
        at = e;
    }
    assert_eq!(at, c.len());
    // Steps ran between the pieces.
    let first_call = log.iter().position(|l| l.starts_with(&format!("chunk {id} "))).unwrap();
    let last_call = log.iter().rposition(|l| l.starts_with(&format!("chunk {id} "))).unwrap();
    assert!(log[first_call..last_call].iter().filter(|l| l.starts_with("step ")).count() >= calls.len() / 2);
    // The snapshot before the last piece: the prompt again reuses all but it.
    let last_from = calls.last().unwrap().0;
    assert!(log.iter().any(|l| *l == format!("snapshot {id} {last_from}")), "{last_from}");
    let (g, end) = collect(srv.send(c.clone(), 4, false));
    assert_eq!((g, end), (expected(&c, 4, &[]), Ok((Finish::Length, last_from))));
    drop(ra);
    let _ = first;
    srv.stop();
}

/// An engine whose calls must end at chunk boundaries prefills whole chunks while others decode.
#[test]
fn canonical_prefill_keeps_chunks_while_others_decode() {
    let o = Opts { chunk: 256, prefill_us: 20, step_ms: 1, ..Default::default() };
    let srv = server_pieces(o, Duration::from_millis(1));
    let a = prompt(1, 4);
    let mut ra = srv.send(a.clone(), 100_000, false);
    let Some(Msg::Token(_)) = ra.blocking_recv() else { panic!() };
    let c = prompt(3, 3000);
    let (gc, end) = collect(srv.send(c.clone(), 4, false));
    assert_eq!((gc, end), (expected(&c, 4, &[]), Ok((Finish::Length, 0))));
    let calls = calls_of(&srv.log(), 2);
    assert!(calls.iter().all(|&(a0, e)| a0 % 256 == 0 && (e - a0 == 256 || e == c.len())), "{calls:?}");
    drop(ra);
    srv.stop();
}

fn bg_store_server(o: Opts, store: StoreOptions, busy_save: Duration) -> Server {
    server_cfg(Config { slots: 2, context: 100_000, plan_tokens: 16384, prefill_share: 0.5, prefill_piece: Duration::from_millis(125), busy_save, unload_idle: None, store: Some(store) }, o)
}

/// Waits (up to 10 s) until the log has a line `line`.
fn wait_log(srv: &Server, line: &str) -> bool {
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(10) {
        if srv.log().iter().any(|l| l == line || l.starts_with(&format!("{line} "))) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

/// While another request decodes, an idle slot's changed context is copied in the background: the steps go
/// on during the copy, the context reaches the store, and the conversation continues from the slot as it was.
#[test]
fn busy_saves_copy_beside_the_steps() {
    let dir = StoreDir::new("bgsave");
    let o = Opts { chunk: 8, recurrent: true, step_ms: 1, bg_save_ms: 300, ..Default::default() };
    let srv = bg_store_server(o, dir.opts(0), Duration::from_millis(50));
    let b = prompt(2, 30);
    let (gb, _) = collect(srv.send(b.clone(), 3, false));
    let ra = srv.send(prompt(1, 5), 100_000, false);
    assert!(wait_log(&srv, "save-bg"), "{:?}", srv.log());
    assert!(wait_log(&srv, "save-bg copied"));
    let log = srv.log();
    let (from, to) = (log.iter().position(|l| l.starts_with("save-bg ")).unwrap(), log.iter().position(|l| l == "save-bg copied").unwrap());
    let steps = log[from..to].iter().filter(|l| l.starts_with("step ")).count();
    assert!(steps >= 10, "{steps} steps during a 300 ms copy");
    let t = Instant::now();
    while dir.files() == 0 && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(dir.files(), 1);
    // Saved once; the conversation goes on from its slot.
    let saves = |l: &String| l.starts_with("save ") || (l.starts_with("save-bg ") && l != "save-bg copied" && l != "save-bg cancelled");
    assert_eq!(srv.log().iter().filter(|l| saves(l)).count(), 1);
    let b2 = [b.clone(), gb.clone(), vec![3]].concat();
    let (g, end) = collect(srv.send(b2.clone(), 4, false));
    assert_eq!((g, end), (expected(&b2, 4, &[]), Ok((Finish::Length, b.len() + gb.len() - 1))));
    drop(ra);
    srv.stop();
}

/// The slot's conversation going on cancels its background save at once; moving the context out waits for
/// the save instead (and stores it).
#[test]
fn background_saves_give_way() {
    let dir = StoreDir::new("bgcancel");
    let o = Opts { chunk: 8, recurrent: true, step_ms: 1, bg_save_ms: 5000, ..Default::default() };
    let srv = bg_store_server(o, dir.opts(0), Duration::from_millis(50));
    let b = prompt(2, 30);
    let (gb, _) = collect(srv.send(b.clone(), 3, false));
    let ra = srv.send(prompt(1, 5), 100_000, false);
    assert!(wait_log(&srv, "save-bg"));
    let t = Instant::now();
    let b2 = [b.clone(), gb.clone(), vec![3]].concat();
    let (g, end) = collect(srv.send(b2.clone(), 4, false));
    assert_eq!((g.clone(), end), (expected(&b2, 4, &[]), Ok((Finish::Length, b.len() + gb.len() - 1))));
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    assert!(wait_log(&srv, "save-bg cancelled"));
    // Again idle: saved in the background; moved out meanwhile: the move waits for it.
    let log_len = srv.log().len();
    let t = Instant::now();
    while !srv.log()[log_len..].iter().any(|l| l.starts_with("save-bg ")) && t.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(2));
    }
    let freed = srv.free(None).unwrap();
    assert_eq!(freed.len(), 1, "{freed:?}");
    assert_eq!(freed[0].stored, Some(b2.len() + g.len() - 1));
    assert!(srv.log().iter().any(|l| l == "save-bg copied"));
    drop(ra);
    srv.stop();
}

/// While another request decodes, a stored context is restored in the background: the steps go on during
/// the copy, the request's prefill waits for it and reuses it; a request that goes away meanwhile leaves
/// its slot empty, and the conversation comes back from the store again.
#[test]
fn restores_copy_beside_the_steps() {
    let dir = StoreDir::new("bgload");
    let o = Opts { chunk: 8, recurrent: true, step_ms: 1, bg_load_ms: 300, ..Default::default() };
    let srv = bg_store_server(o, dir.opts(1 << 20), BUSY_SAVE);
    let b = prompt(2, 30);
    let (gb, _) = collect(srv.send(b.clone(), 3, false));
    assert_eq!(srv.free(None).unwrap().len(), 1);
    let ra = srv.send(prompt(1, 5), 100_000, false);
    assert!(wait_log(&srv, "step"));
    let b2 = [b.clone(), gb.clone(), vec![3]].concat();
    let (g, end) = collect(srv.send(b2.clone(), 4, false));
    assert_eq!((g, end), (expected(&b2, 4, &[]), Ok((Finish::Length, b.len() + gb.len() - 1))));
    let log = srv.log();
    let from = log.iter().position(|l| l.starts_with("load-bg ") && l != "load-bg copied").unwrap();
    let to = log.iter().position(|l| l == "load-bg copied").unwrap();
    let steps = log[from..to].iter().filter(|l| l.starts_with("step ")).count();
    assert!(steps >= 10, "{steps} steps during a 300 ms copy");
    // Its prefill came after the copy.
    let first_chunk = log[from..].iter().position(|l| l.starts_with("chunk ")).unwrap() + from;
    assert!(first_chunk > to, "{:?}", &log[from..]);
    // Moved out again; a request that goes away while its context is copied back.
    assert_eq!(srv.free(None).unwrap().len(), 1);
    let before = srv.log().len();
    let b3 = [b2.clone(), expected(&b2, 4, &[]), vec![5]].concat();
    let rx = srv.send(b3.clone(), 4, false);
    let t = Instant::now();
    while !srv.log()[before..].iter().any(|l| l.starts_with("load-bg ")) && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(rx);
    assert!(wait_log(&srv, "load-bg cancelled"));
    let (g, end) = collect(srv.send(b3.clone(), 4, false));
    assert_eq!((g, end), (expected(&b3, 4, &[]), Ok((Finish::Length, b2.len() + 3))));
    drop(ra);
    srv.stop();
}
