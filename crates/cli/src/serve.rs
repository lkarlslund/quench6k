//! OpenAI-compatible HTTP serving (`quench6k serve`): `/v1/models` and `/v1/chat/completions` with
//! streaming, reasoning (`reasoning_content`) and tool calls, and Anthropic `/v1/messages`. One GPU worker thread owns the model and
//! the generation session; requests queue for it.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use quench6k_engine::session::{Finish, GenParams, Progress, Session, prompt_key};
use serde_json::{Value, json};
use tokio::sync::mpsc as tmpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::chat::{Chat, TextStream};

mod atlas;
mod dashboard;
mod fit;
mod flint;
mod hy4;
mod inkling;
mod memory;
mod mistral5;
mod muse;
mod nemotron;
mod progress;
mod slots;
mod split_check;

/// The environment variable a parent sets to follow the server's load (serve/progress.rs).
pub(crate) use progress::ENV as LOAD_PROGRESS_ENV;

pub struct ServeOptions {
    pub model: PathBuf,
    pub listen: SocketAddr,
    pub context: usize,
    pub drafts: usize,
    pub name: String,
    pub steer: crate::SteerArgs,
    /// With a steering pack: the name of the steered model (the base name is served unsteered).
    pub steered_name: Option<String>,
    /// With an adapter: the name of the adapted model (the base name is served without it).
    pub adapted_name: Option<String>,
    pub cache_host_gib: f64,
    pub cache_dir: Option<PathBuf>,
    pub cache_disk_gib: f64,
    pub cache_max_age_days: Option<f64>,
    pub stats_dir: Option<PathBuf>,
    pub stats_retention_days: u32,
    pub chat_template: Option<PathBuf>,
    pub tool_retries: usize,
    pub default_max_tokens: usize,
    /// Whether chat requests that do not say think (false: --no-thinking).
    pub thinking: bool,
    /// Concurrent request slots.
    pub slots: usize,
    pub plan_tokens: usize,
    pub prefill_share: f64,
    /// What one prefill call may take while other requests decode (slot engines that can cut chunks).
    pub prefill_piece: std::time::Duration,
    pub capture_dir: Option<PathBuf>,
    /// Canonical directory of text files atlases may be built from by path.
    pub atlas_dir: Option<PathBuf>,
    pub vision: bool,
    pub image_max_pixels: usize,
    pub video_max_frames: usize,
    /// Unload the model after this long without requests (the next request loads it again).
    pub unload_idle: Option<std::time::Duration>,
    /// Device memory idle slots' contexts may hold together, in GiB (None: no cap).
    pub idle_context_gib: Option<f64>,
    /// Minutes a slot may sit idle before its context is moved out of device memory (None: never).
    pub idle_context_minutes: Option<f64>,
}

/// Identity of the served model and numerics for stored contexts: config.json (and an overlay's
/// manifest), the weight files' names, sizes and modification times, plus the profile.
fn model_id(model_dir: &std::path::Path, steer: &crate::SteerArgs) -> Result<String> {
    let mut config = quench6k_engine::checkpoint::identity(model_dir);
    config.extend(quench6k_engine::checkpoint::weights_stamp(model_dir)?);
    if let Some(dir) = crate::DFLASH.get().and_then(Option::as_ref) {
        config.extend(b"/dflash");
        config.extend(quench6k_engine::checkpoint::identity(dir));
        config.extend(quench6k_engine::checkpoint::weights_stamp(dir)?);
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let kv: &[u8] = if quench6k_engine::forward::KV_FP8.load(std::sync::atomic::Ordering::Relaxed) {
        b"/kv8"
    } else {
        b""
    };
    // "squash" is the project's former name, kept so stored contexts stay valid.
    for b in config.iter().chain(b"int8g/squash-1".iter()).chain(kv) {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    // Packs are small relative to the checkpoint. Hash the bytes so replacing a pack
    // with an equally sized one under the same name also invalidates saved state.
    let mut include = |tag: &[u8], path: &std::path::Path| -> Result<()> {
        let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        for b in tag.iter().chain(&data.len().to_le_bytes()).chain(&data) {
            h = (h ^ *b as u64).wrapping_mul(0x100_0000_01b3);
        }
        Ok(())
    };
    if let Some(dir) = &steer.adapter {
        if let Some(edit) = quench6k_engine::adapter::edit_file(dir) {
            include(b"/edit", &edit)?;
        } else {
            include(b"/adapter-config", &dir.join("adapter_config.json"))?;
            include(b"/adapter", &dir.join("adapter_model.safetensors"))?;
        }
    }
    if let Some(path) = &steer.steering {
        include(b"/steering", path)?;
    }
    Ok(format!("{h:016x}"))
}

enum Work {
    Generate(QueuedJob),
    /// Logit attribution of the next-token prediction after a prompt.
    Inspect(InspectJob),
    /// Neuron statistics over a corpus (see `atlas`).
    Scan(atlas::ScanJob),
    /// What neurons write toward.
    Lens(atlas::LensJob),
    /// Write stored contexts to disk, then acknowledge.
    Persist(mpsc::Sender<()>),
    /// Unload the model once no request is running or queued, then acknowledge.
    Unload(mpsc::Sender<()>),
    /// Move idle slots' contexts out of device memory.
    Memory(memory::FreeJob),
}

/// Answers work that cannot run (the model failed to load).
fn fail_work(w: Work, metrics: &Metrics, msg: &str) {
    match w {
        Work::Generate(queued) => {
            metrics.queued.fetch_sub(1, Ordering::Relaxed);
            metrics.errors.fetch_add(1, Ordering::Relaxed);
            let _ = queued.job.tx.send(Msg::Error(msg.to_string()));
        }
        Work::Inspect(job) => {
            let _ = job.tx.send(Err(msg.to_string()));
        }
        Work::Scan(job) => {
            let _ = job.tx.send(Err(msg.to_string()));
        }
        Work::Lens(job) => {
            let _ = job.tx.send(Err(msg.to_string()));
        }
        Work::Persist(ack) | Work::Unload(ack) => {
            let _ = ack.send(());
        }
        Work::Memory(job) => {
            let _ = job.tx.send(Err(msg.to_string()));
        }
    }
}

/// Why a GPU worker's scheduler returned.
enum Exit {
    /// The request channel closed.
    Closed,
    /// Unload the model (contexts persisted); acknowledge these requesters once it is gone.
    Unload(Vec<mpsc::Sender<()>>),
}

/// Model states for `/metrics` and `/health`.
const MODEL_UNLOADED: u64 = 0;
const MODEL_LOADING: u64 = 1;
const MODEL_LOADED: u64 = 2;

/// A queued generation and where its tokens go.
struct Job {
    ids: Vec<i32>,
    params: GenParams,
    /// Speculative decoding allowed (request field "mtp", default true).
    mtp: bool,
    tx: tmpsc::UnboundedSender<Msg>,
    /// Activation capture: the output file and metadata to embed.
    capture: Option<(PathBuf, Value)>,
    /// The requested model name ([`Metrics::models`] index): what its usage is counted under.
    model: usize,
}

struct InspectJob {
    ids: Vec<i32>,
    params: GenParams,
    target: Option<i32>,
    contrast: Option<i32>,
    edits_last: bool,
    tx: tokio::sync::oneshot::Sender<std::result::Result<quench6k_engine::inspect::Report, String>>,
}

struct QueuedJob {
    job: Job,
    /// Pixel hashing happens once on the HTTP side, never in the decode/admission loop.
    cache_key: Vec<i32>,
}

enum Msg {
    Token(i32),
    /// Prefill progress: (prompt tokens computed, of which served from cache).
    Progress(usize, usize),
    /// Finished, with the prompt tokens served from the prefix cache.
    Done(Finish, usize),
    Error(String),
}

/// Keep diagnostic serialization from issuing one file write per token.
fn write_trace_json(writer: impl std::io::Write, record: &Value) -> Result<()> {
    use std::io::Write;
    let mut writer = std::io::BufWriter::with_capacity(64 << 10, writer);
    serde_json::to_writer(&mut writer, record)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn trace_record(record: impl FnOnce() -> Value) {
    if let Some(path) = std::env::var_os("QUENCH6K_TRACE") {
        let result = (|| -> Result<()> {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            write_trace_json(file, &record())
        })();
        if let Err(err) = result {
            eprintln!("writing request trace: {err:#}");
        }
    }
}

/// Counters and gauges for `/metrics`, per slot where it matters.
#[derive(Default)]
struct Metrics {
    live: Vec<dashboard::LiveSlot>,
    history: Mutex<dashboard::History>,
    archive: std::sync::OnceLock<Arc<dashboard::Archive>>,
    requests: AtomicU64,
    generations: Vec<AtomicU64>,
    prompt_tokens: Vec<AtomicU64>,
    cached_tokens: Vec<AtomicU64>,
    generated_tokens: Vec<AtomicU64>,
    prefill_micros: Vec<AtomicU64>,
    decode_micros: Vec<AtomicU64>,
    /// Attention-cache memory mapped per slot (bytes).
    kv_bytes: Vec<AtomicU64>,
    errors: AtomicU64,
    /// Tool calls aimed at Alibaba's training-time fetch proxy (see [`proxy_call`]), and calls dropped
    /// because every retry produced one.
    proxy_calls: AtomicU64,
    proxy_dropped: AtomicU64,
    /// Requests waiting for a slot, and requests running.
    queued: AtomicU64,
    running: AtomicU64,
    /// MODEL_UNLOADED, MODEL_LOADING or MODEL_LOADED.
    model_state: AtomicU64,
    /// Model loads after the first (requests that found the model unloaded).
    reloads: AtomicU64,
    /// Device memory by what holds it, and the limits on idle contexts.
    memory: memory::Shared,
    /// Usage by served model name ([`model_names`] order).
    models: Vec<dashboard::ModelUsage>,
}

impl Metrics {
    fn model_state_name(&self) -> &'static str {
        match self.model_state.load(Ordering::Relaxed) {
            MODEL_UNLOADED => "unloaded",
            MODEL_LOADING => "loading",
            _ => "loaded",
        }
    }
}

impl Metrics {
    fn new(slots: usize) -> Self {
        let per = || (0..slots).map(|_| AtomicU64::new(0)).collect();
        Self {
            live: (0..slots).map(|_| dashboard::LiveSlot::default()).collect(),
            generations: per(),
            prompt_tokens: per(),
            cached_tokens: per(),
            generated_tokens: per(),
            prefill_micros: per(),
            decode_micros: per(),
            kv_bytes: per(),
            ..Default::default()
        }
    }

    fn done(
        &self,
        slot: usize,
        prompt: usize,
        cached: usize,
        generated: usize,
        prefill: f64,
        decode: f64,
    ) {
        let add = |c: &[AtomicU64], v: u64| {
            if let Some(c) = c.get(slot) {
                c.fetch_add(v, Ordering::Relaxed);
            }
        };
        add(&self.generations, 1);
        add(&self.prompt_tokens, prompt as u64);
        add(&self.cached_tokens, cached as u64);
        add(&self.generated_tokens, generated as u64);
        add(&self.prefill_micros, (prefill * 1e6) as u64);
        add(&self.decode_micros, (decode * 1e6) as u64);
        if let Some(m) = self.live.get(slot).and_then(|l| self.models.get(l.model())) {
            m.done(prompt, cached, generated, prefill + decode);
        }
    }

    /// The usage record of a requested model name (the base model's for any other name).
    fn model_index(&self, name: &str) -> usize {
        self.models.iter().position(|m| m.name == name).unwrap_or(0)
    }

    fn model_request(&self, model: usize) {
        if let Some(m) = self.models.get(model) {
            m.request();
        }
    }

    fn model_error(&self, model: usize) {
        if let Some(m) = self.models.get(model) {
            m.errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The Prometheus text exposition.
    fn render(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let per_slot: [(&str, &str, &[AtomicU64], f64); 6] = [
            (
                "generations_total",
                "Finished generations (a tool-call retry counts again)",
                &self.generations,
                1.0,
            ),
            (
                "prompt_tokens_total",
                "Prompt tokens",
                &self.prompt_tokens,
                1.0,
            ),
            (
                "prompt_tokens_cached_total",
                "Prompt tokens served from the context cache",
                &self.cached_tokens,
                1.0,
            ),
            (
                "generation_tokens_total",
                "Generated tokens",
                &self.generated_tokens,
                1.0,
            ),
            (
                "prefill_seconds_total",
                "Time in prefill",
                &self.prefill_micros,
                1e-6,
            ),
            (
                "decode_seconds_total",
                "Time decoding",
                &self.decode_micros,
                1e-6,
            ),
        ];
        for (name, help, c, scale) in per_slot {
            let _ = writeln!(
                out,
                "# HELP quench6k_{name} {help}.\n# TYPE quench6k_{name} counter"
            );
            for (slot, v) in c.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "quench6k_{name}{{slot=\"{slot}\"}} {}",
                    v.load(Ordering::Relaxed) as f64 * scale
                );
            }
        }
        let _ = writeln!(
            out,
            "# HELP quench6k_kv_cache_bytes Attention-cache device memory in use.\n# TYPE quench6k_kv_cache_bytes gauge"
        );
        for (slot, v) in self.kv_bytes.iter().enumerate() {
            let _ = writeln!(
                out,
                "quench6k_kv_cache_bytes{{slot=\"{slot}\"}} {}",
                v.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "# HELP quench6k_errors_total Generations that failed.\n# TYPE quench6k_errors_total counter\nquench6k_errors_total {}",
            self.errors.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP quench6k_proxy_tool_calls_total Tool calls with an Alibaba fetch-proxy URL (regenerated).\n# TYPE quench6k_proxy_tool_calls_total counter\nquench6k_proxy_tool_calls_total {}\n# HELP quench6k_proxy_tool_calls_dropped_total Tool calls dropped because every retry produced a proxy URL.\n# TYPE quench6k_proxy_tool_calls_dropped_total counter\nquench6k_proxy_tool_calls_dropped_total {}",
            self.proxy_calls.load(Ordering::Relaxed),
            self.proxy_dropped.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP quench6k_requests_waiting Requests waiting for a slot.\n# TYPE quench6k_requests_waiting gauge\nquench6k_requests_waiting {}",
            self.queued.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP quench6k_requests_running Requests prefilling or decoding.\n# TYPE quench6k_requests_running gauge\nquench6k_requests_running {}",
            self.running.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP quench6k_model_loaded Whether the model is loaded (0 unloaded, 1 loading, 2 loaded).\n# TYPE quench6k_model_loaded gauge\nquench6k_model_loaded {}",
            self.model_state.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP quench6k_model_reloads_total Model loads after an unload.\n# TYPE quench6k_model_reloads_total counter\nquench6k_model_reloads_total {}",
            self.reloads.load(Ordering::Relaxed)
        );
        out
    }
}

struct App {
    flint: bool,
    chat: Chat,
    metrics: Arc<Metrics>,
    jobs: mpsc::Sender<Work>,
    name: String,
    /// Steering strength used when a request carries none (the loaded pack's, or 0).
    default_strength: f32,
    steering: bool,
    /// The steered model's name and strength (with a pack loaded).
    steered: Option<(String, f32)>,
    /// The adapted model's name (with an adapter loaded).
    adapted: Option<String>,
    tool_retries: usize,
    default_max_tokens: usize,
    /// top_k for requests that set none (the checkpoint's generation_config for Muse Glimmer, else 20).
    default_top_k: usize,
    /// The server's thinking default (`--no-thinking`: false), for requests that do not choose.
    thinking: bool,
    tool_call_token: Option<i32>,
    capture_dir: Option<PathBuf>,
    atlas_dir: Option<PathBuf>,
    atlases: atlas::Atlases,
    /// Longest prompt + completion in tokens (per slot), reported as `max_model_len`.
    context: usize,
    /// Server start (the `created` time of the models).
    started: u64,
    vision: bool,
    image_max_pixels: usize,
    video_max_frames: usize,
    /// Where limits set from the dashboard are saved (the statistics directory).
    settings_dir: Option<PathBuf>,
}

impl App {
    /// Count both the worker's local queue and requests still in its mailbox.
    fn enqueue(&self, job: Job) -> std::result::Result<(), mpsc::SendError<Work>> {
        let cache_key = if self.flint {
            Vec::new()
        } else {
            prompt_key(&job.ids, &job.params.images)
        };
        self.metrics.queued.fetch_add(1, Ordering::Relaxed);
        self.jobs
            .send(Work::Generate(QueuedJob { job, cache_key }))
            .inspect_err(|_| {
                self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
            })
    }
}

/// The checkpoint's sampling top_k (`generation_config.json`; its temperature 1 and top_p 0.95 are the
/// server's defaults already).
fn generation_top_k(model: &std::path::Path) -> Option<usize> {
    let text = std::fs::read_to_string(model.join("generation_config.json")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    v.get("top_k").and_then(Value::as_u64).map(|k| k as usize)
}

pub fn run(opts: ServeOptions) -> Result<()> {
    progress::start();
    let result = serve(opts);
    if let Err(e) = &result {
        progress::failed(e);
    }
    result
}

fn serve(opts: ServeOptions) -> Result<()> {
    let chat = Chat::load(&opts.model, opts.chat_template.as_deref())?;
    // The token a tool-call block starts with (rewinding to it drops the whole block).
    let tool_call_token = if let Some(m) = &chat.m5 {
        Some(m.calls as i32)
    } else if let Some(m) = &chat.muse {
        // A tool message starts at its header ([`Chat::tool_call_start`] finds it).
        Some(m.ids.start)
    } else if chat.inkling {
        // A call's message header precedes its JSON token: no rewinding to the block's start.
        None
    } else if chat.hy4 {
        chat.token_id("<tool_calls:opensource>")
    } else {
        chat.token_id("<tool_call>")
    };
    let (jobs_tx, jobs_rx) = mpsc::channel::<Work>();
    // The first load reports the context the server serves (`--context`, or fewer positions when one
    // sequence cannot hold that many on this device: serve/fit.rs).
    let (ready_tx, ready_rx) = mpsc::channel::<Result<usize>>();
    let (model_dir, context, drafts, steer, slots, plan_tokens, prefill_share) = (
        opts.model.clone(),
        opts.context,
        opts.drafts,
        opts.steer.clone(),
        opts.slots,
        opts.plan_tokens,
        opts.prefill_share.clamp(0.05, 1.0),
    );
    let store = quench6k_engine::context_store::StoreOptions {
        host_bytes: (opts.cache_host_gib * 1073741824.0) as usize,
        dir: opts.cache_dir.clone(),
        disk_bytes: (opts.cache_disk_gib * 1073741824.0) as usize,
        max_age: opts
            .cache_max_age_days
            .map(|d| std::time::Duration::from_secs_f64(d * 86400.0)),
        model_id: String::new(),
    };
    // The slot scheduler's models keep their contexts in a store of their own: --cache-dir, else a
    // directory under the user's cache directory (apart from the session's contexts, whose disk limit
    // would otherwise count and delete them first).
    let slot_store = quench6k_engine::context_store::StoreOptions {
        dir: opts.cache_dir.clone().or_else(default_slot_store_dir),
        ..store.clone()
    };
    let steering = steer.steering.is_some();
    let hy4 = quench6k_engine::hy4::Hy4Model::is_hy4(&opts.model);
    let inkling = quench6k_engine::inkling::InklingModel::is_inkling(&opts.model);
    let nemotron = quench6k_engine::nemotron::NemotronModel::is_nemotron(&opts.model);
    let mistral5 = chat.m5.is_some();
    let m5_eos = chat.stop_tokens.clone();
    let muse = chat.muse.is_some();
    // Flint, Hy4-flash, Inkling 2, Nemotron-H, Mistral 5 and Muse Glimmer run in the slot scheduler
    // (serve/slots.rs) over their own engines, without the session's features (steering, adapters, edits,
    // stored contexts; vision and abliteration edit files as adapters only for Mistral 5 and Muse Glimmer).
    let flint = quench6k_engine::flint::FlintModel::is_flint(&opts.model) || hy4 || inkling || nemotron || mistral5 || muse;
    anyhow::ensure!(
        !(flint && steering),
        "steering packs are not supported for this model"
    );
    anyhow::ensure!(
        !flint || mistral5 || muse || steer.adapter.is_none(),
        "adapters are not supported for this model"
    );
    if let (true, Some(a)) = (mistral5 || muse, &steer.adapter) {
        anyhow::ensure!(
            quench6k_engine::adapter::edit_file(a).is_some(),
            "{}: this model takes an abliteration edit file (or a directory with {}) as its adapter",
            a.display(),
            quench6k_engine::adapter::EDIT_FILE
        );
    }
    let vision = opts.vision && (!flint || mistral5 || muse);
    // With a pack, the base name runs unsteered and the steered name applies --strength (default 1).
    let steered = steering.then(|| {
        (
            opts.steered_name
                .clone()
                .unwrap_or_else(|| format!("{}-steered", opts.name)),
            opts.steer.strength.unwrap_or(1.0),
        )
    });
    let adapted = opts.steer.adapter.is_some().then(|| {
        opts.adapted_name
            .clone()
            .unwrap_or_else(|| format!("{}-adapted", opts.name))
    });
    let mut metrics = Metrics::new(slots);
    metrics.models = std::iter::once(opts.name.as_str())
        .chain(steered.as_ref().map(|(name, _)| name.as_str()))
        .chain(adapted.as_deref())
        .map(dashboard::ModelUsage::new)
        .collect();
    let metrics = Arc::new(metrics);
    let settings_dir = memory::settings_dir(opts.stats_dir.as_ref());
    metrics.memory.limits.init(
        memory::Setting {
            idle_context_gib: opts.idle_context_gib,
            idle_context_minutes: opts.idle_context_minutes,
        },
        settings_dir
            .as_deref()
            .and_then(|d| memory::load_setting(d, &opts.name)),
    );
    metrics.memory.unloaded();
    let worker_metrics = metrics.clone();
    let unload_idle = opts.unload_idle;
    std::thread::spawn(move || {
        let metrics = worker_metrics;
        let mut context = context;
        // The first load reports to startup (a failure ends the server); later loads are started by a
        // request that found the model unloaded and report failures to the requests waiting.
        let mut ready = Some(ready_tx);
        let mut waiting: Vec<Work> = Vec::new();
        loop {
            metrics.model_state.store(MODEL_LOADING, Ordering::Relaxed);
            let t0 = std::time::Instant::now();
            let reload = ready.is_none();
            let loaded = |metrics: &Metrics| {
                metrics.model_state.store(MODEL_LOADED, Ordering::Relaxed);
                if reload {
                    metrics.reloads.fetch_add(1, Ordering::Relaxed);
                    println!("model loaded again in {:.1}s", t0.elapsed().as_secs_f64());
                }
            };
            // The store's identity of the model (its weights, adapter and drafter), refreshed every load.
            let slot_opts = (mistral5 || muse).then(|| model_id(&model_dir, &steer)).and_then(|id| match id {
                Ok(id) => Some(quench6k_engine::context_store::StoreOptions { model_id: id, ..slot_store.clone() }),
                Err(e) => {
                    eprintln!("no context store: {e:#}");
                    None
                }
            });
            let mut cfg = slots::Config {
                slots,
                context,
                plan_tokens,
                prefill_share,
                prefill_piece: opts.prefill_piece,
                busy_save: std::env::var("QUENCH6K_BUSY_SAVE_SECS")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .map_or(slots::BUSY_SAVE, std::time::Duration::from_secs_f64),
                unload_idle,
                store: slot_opts,
            };
            // A model with an engine of its own loaded: report, then run the slot scheduler.
            let started = |ready: &mut Option<mpsc::Sender<Result<usize>>>, context: usize| {
                if let Some(tx) = ready.take() {
                    let _ = tx.send(Ok(context));
                }
                loaded(&metrics);
                for slot in &metrics.live {
                    slot.end(false);
                }
            };
            let first = ready.is_some();
            let run = if mistral5 {
                weights(|| -> Result<_> {
                    let (model, stream) = crate::mistral5::load_with(&model_dir, steer.adapter.as_deref())?;
                    let tower = if vision { Some(quench6k_engine::mistral5::vision::Vision::load(&model_dir, &stream)?) } else { None };
                    Ok((model, stream, tower))
                })
                .and_then(|(model, stream, tower)| {
                    let engine = mistral5::Engine::new(&model, &stream, tower.as_ref(), cfg.context, cfg.slots, m5_eos.clone());
                    let exit = serve_slots(engine, &mut cfg, first, |c| started(&mut ready, c), &jobs_rx, &metrics, &mut waiting);
                    drop(tower);
                    drop(model);
                    drop(stream);
                    exit
                })
            } else if muse {
                weights(|| -> Result<_> {
                    let (model, stream) = crate::muse::load_serve(&model_dir, steer.adapter.as_deref())?;
                    let act = quench6k_engine::muse::vision::VisionAct::from_env()?;
                    let tower = if vision { Some(quench6k_engine::muse::vision::Vision::load(&model_dir, &stream, act)?) } else { None };
                    Ok((model, stream, tower))
                })
                .and_then(|(model, stream, tower)| {
                    let engine = muse::Engine::new(&model, &stream, tower.as_ref(), cfg.slots, m5_eos.clone());
                    let exit = serve_slots(engine, &mut cfg, first, |c| started(&mut ready, c), &jobs_rx, &metrics, &mut waiting);
                    drop(tower);
                    drop(model);
                    drop(stream);
                    exit
                })
            } else if nemotron {
                weights(|| crate::nemotron::load(&model_dir)).and_then(|(model, stream)| {
                    let engine = nemotron::Engine::new(&model, &stream);
                    let exit = serve_slots(engine, &mut cfg, first, |c| started(&mut ready, c), &jobs_rx, &metrics, &mut waiting);
                    drop(model);
                    drop(stream);
                    exit
                })
            } else if inkling {
                weights(|| crate::inkling::load(&model_dir)).and_then(|(model, stream)| {
                    let engine = inkling::Engine::new(&model, &stream);
                    let exit = serve_slots(engine, &mut cfg, first, |c| started(&mut ready, c), &jobs_rx, &metrics, &mut waiting);
                    drop(model);
                    drop(stream);
                    exit
                })
            } else if hy4 {
                weights(|| crate::hy4::load(&model_dir)).and_then(|(model, stream)| {
                    let engine = hy4::Engine::new(&model, &stream);
                    let exit = serve_slots(engine, &mut cfg, first, |c| started(&mut ready, c), &jobs_rx, &metrics, &mut waiting);
                    drop(model);
                    drop(stream);
                    exit
                })
            } else if flint {
                weights(|| crate::flint::load(&model_dir)).and_then(|(model, stream)| {
                    let engine = flint::Engine::new(&model, &stream);
                    let exit = serve_slots(engine, &mut cfg, first, |c| started(&mut ready, c), &jobs_rx, &metrics, &mut waiting);
                    drop(model);
                    drop(stream);
                    exit
                })
            } else {
                let setup = (|| -> Result<_> {
                    let (mut model, stream) = weights(|| {
                        crate::load(&model_dir, quench6k_engine::model::Precision::Default, true)
                    })?;
                    weights(|| steer.attach(&mut model, &stream))?;
                    // Refresh on every load, including the first request after an idle unload.
                    let id = model_id(&model_dir, &steer)?;
                    let mut store = store.clone();
                    store.model_id = id.clone();
                    let mut session =
                        Session::new(&model, &stream, context, PREFILL_CHUNK, drafts, store)?;
                    session.set_plan_tokens(plan_tokens);
                    let observer_metrics = metrics.clone();
                    session.set_prefill_observer(move |slot, done, cached| {
                        observer_metrics.live[slot].prefill(done, cached);
                    });
                    if vision {
                        let ckpt = quench6k_engine::checkpoint::Checkpoint::open(&model_dir)?;
                        session.set_vision(weights(|| {
                            quench6k_engine::vision::VisionModel::load(
                                &ckpt,
                                quench6k_engine::loader::LoadOptions::default(),
                                &stream,
                            )
                        })?);
                    }
                    println!(
                        "context store: {} stored contexts",
                        session.stored_contexts()
                    );
                    Ok((model, stream, session, id))
                })();
                setup.map(|(model, stream, mut session, id)| {
                    // Fixed-size slots: a sequence of `context` positions fits, or the session failed.
                    if let Some(tx) = ready.take() {
                        let _ = tx.send(Ok(context));
                    }
                    if let Err(e) = session.add_slots(&model, &stream, slots) {
                        eprintln!("{} of {slots} slots: {e:#}", session.slots());
                    }
                    for (i, slot) in metrics.live.iter().enumerate() {
                        if i < session.slots() {
                            slot.end(false);
                        } else {
                            slot.unavailable();
                        }
                    }
                    loaded(&metrics);
                    let exit = schedule(
                        &model,
                        &stream,
                        &mut session,
                        &id,
                        &jobs_rx,
                        &metrics,
                        prefill_share,
                        std::mem::take(&mut waiting),
                        unload_idle,
                    );
                    // The session's graphs and buffers refer to the model's, and both to the stream.
                    drop(session);
                    drop(model);
                    drop(stream);
                    exit
                })
            };
            // Reloads keep the first load's (possibly capped) context.
            context = cfg.context;
            metrics.model_state.store(MODEL_UNLOADED, Ordering::Relaxed);
            for slot in &metrics.live {
                slot.unavailable();
            }
            for bytes in &metrics.kv_bytes {
                bytes.store(0, Ordering::Relaxed);
            }
            metrics.memory.unloaded();
            match run {
                Ok(Exit::Closed) => return,
                Ok(Exit::Unload(acks)) => {
                    println!("model unloaded");
                    for ack in acks {
                        let _ = ack.send(());
                    }
                }
                Err(e) => {
                    if let Some(tx) = ready.take() {
                        let _ = tx.send(Err(e));
                        return;
                    }
                    eprintln!("loading the model: {e:#}");
                    for w in waiting.drain(..) {
                        fail_work(w, &metrics, &format!("loading the model: {e:#}"));
                    }
                }
            }
            // Unloaded: the next request loads the model again.
            loop {
                match jobs_rx.recv() {
                    Ok(
                        w @ (Work::Generate(_) | Work::Inspect(_) | Work::Scan(_) | Work::Lens(_)),
                    ) => {
                        waiting.push(w);
                        break;
                    }
                    Ok(Work::Persist(ack) | Work::Unload(ack)) => {
                        let _ = ack.send(());
                    }
                    // Nothing of the model is on the device.
                    Ok(Work::Memory(job)) => {
                        let _ = job.tx.send(Ok(Vec::new()));
                    }
                    Err(_) => return,
                }
            }
        }
    });
    let context = ready_rx.recv().context("worker thread")??;
    progress::set(progress::OPENING);
    let sampler = dashboard::start(metrics.clone(), opts.stats_dir, opts.stats_retention_days)?;
    let default_strength = 0.0;
    if let Some(name) = &adapted {
        println!("models: {} (base), {name} (adapter)", opts.name);
    }
    if let Some((name, strength)) = &steered {
        println!(
            "models: {} (unsteered), {name} (steering strength {strength})",
            opts.name
        );
    }
    let app = Arc::new(App {
        flint,
        chat,
        metrics,
        jobs: jobs_tx.clone(),
        name: opts.name,
        default_strength,
        steering,
        steered,
        adapted,
        tool_retries: opts.tool_retries,
        default_max_tokens: opts.default_max_tokens,
        default_top_k: if muse { generation_top_k(&opts.model).unwrap_or(20) } else { 20 },
        thinking: opts.thinking,
        tool_call_token,
        capture_dir: opts.capture_dir.clone(),
        atlas_dir: opts.atlas_dir.clone(),
        atlases: Default::default(),
        context,
        started: now(),
        vision,
        image_max_pixels: opts.image_max_pixels,
        video_max_frames: opts.video_max_frames,
        settings_dir,
    });
    let router = Router::new()
        .route("/", get(dashboard::index))
        .route("/assets/{file}", get(dashboard::asset))
        .route("/stats", get(dashboard::stats))
        .route("/v1/memory", get(memory::get))
        .route("/v1/memory/free", post(memory::free))
        .route("/v1/memory/limits", post(memory::limits))
        .route("/health", get(health))
        .route("/v1/unload", post(unload))
        .route("/v1/models", get(models))
        .route("/v1/models/{*id}", get(model))
        .route("/props", get(props))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/completions", post(completions))
        .route("/tokenize", post(tokenize))
        .route("/inspect", get(dashboard::inspect_page))
        .route("/v1/inspect", post(inspect))
        .route("/atlas", get(dashboard::atlas_page))
        .route("/v1/atlas", get(atlas::list).post(atlas::create))
        .route("/v1/atlas/{name}", axum::routing::delete(atlas::delete))
        .route("/v1/atlas/{name}/neurons", get(atlas::neurons))
        .route("/v1/atlas/{name}/experts", get(atlas::experts))
        .route("/v1/lens", post(atlas::lens))
        .route("/detokenize", post(detokenize))
        .route("/metrics", get(metrics_text))
        // axum's default of 2 MB is less than a long conversation with tool output or an image or video data URL.
        .layer(axum::extract::DefaultBodyLimit::max(512 << 20))
        .with_state(app);
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(opts.listen).await?;
        progress::set(progress::READY);
        println!("serving on http://{}", opts.listen);
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        // Keep stored contexts across the restart.
        let (ack_tx, ack_rx) = mpsc::channel();
        if jobs_tx.send(Work::Persist(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
        sampler.stop();
        println!("stopped");
        // Exit without tearing down the GPU worker: destroying its CUDA graphs while the runtime
        // shuts down crashes, and the driver frees everything at exit anyway.
        use std::io::Write;
        let _ = std::io::stdout().flush();
        std::process::exit(0)
    })
}

/// The slot scheduler's context store without --cache-dir: `$XDG_CACHE_HOME/quench6k/slot-contexts` (or
/// `~/.cache/...`).
fn default_slot_store_dir() -> Option<PathBuf> {
    let root = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(root.join("quench6k/slot-contexts"))
}

/// Runs a model load with its allocations counted as the model's weights.
fn weights<T>(load: impl FnOnce() -> T) -> T {
    let _scope = quench6k_cuda::accounting::scope(quench6k_cuda::accounting::Kind::Weights);
    progress::set(progress::READING);
    let loaded = load();
    progress::set(progress::BUILDING);
    loaded
}

/// The slot scheduler over an engine (Inkling 2, Hy4-flash, Flint) once its setup succeeded, else the
/// error (like a failed load: the waiting work stays in `waiting`). On the first load the context is capped to what one sequence fits on the
/// device ([`fit::fit_context`]); `started` gets the context served.
fn serve_slots<E: slots::SlotEngine>(
    engine: Result<E>,
    cfg: &mut slots::Config,
    first: bool,
    started: impl FnOnce(usize),
    jobs: &mpsc::Receiver<Work>,
    metrics: &Metrics,
    waiting: &mut Vec<Work>,
) -> Result<Exit> {
    let mut e = engine.context("worker setup")?;
    // A development check instead of serving (see serve/split_check.rs).
    if let Ok(lens) = std::env::var("QUENCH6K_SPLIT_CHECK") {
        let lens: Vec<usize> = lens.split(',').filter_map(|v| v.trim().parse().ok()).collect();
        let ok = split_check::check(&mut e, &lens, cfg.context)?;
        std::process::exit(if ok { 0 } else { 1 });
    }
    if first {
        progress::set(progress::SIZING);
        cfg.context = fit::fit_context(&mut e, cfg.slots, cfg.context)?;
    }
    started(cfg.context);
    Ok(slots::schedule(e, cfg, jobs, metrics, std::mem::take(waiting)))
}

/// Rotate at the start of the next turn, after admission. Even a prompt that was alone
/// gives way to arrivals during its last chunk. A cancelled or failed slot may be gone.
fn rotate_prefill<T>(
    pending: &mut std::collections::VecDeque<T>,
    previous: Option<usize>,
    slot: impl Fn(&T) -> usize,
) {
    if pending.len() > 1 && previous == Some(slot(&pending[0])) {
        pending.rotate_left(1);
    }
}

const PREFILL_CHUNK: usize = 8192;
const PREFILL_SLICE: usize = 4096;

fn schedule(
    model: &quench6k_engine::model::Model,
    s: &quench6k_cuda::Stream,
    session: &mut Session,
    model_id: &str,
    jobs: &mpsc::Receiver<Work>,
    metrics: &Metrics,
    prefill_share: f64,
    waiting: Vec<Work>,
    unload_idle: Option<std::time::Duration>,
) -> Exit {
    use quench6k_engine::session::{ReservationFailure, Run};
    struct Active {
        run: Run,
        tx: tmpsc::UnboundedSender<Msg>,
        reused: usize,
        capture: Option<(PathBuf, Value)>,
        generated: Vec<i32>,
        /// Prompt tokens, prefill seconds, and when decoding started.
        prompt: usize,
        prefill: f64,
        decode_start: std::time::Instant,
    }
    /// A request whose prompt is being prefilled, in slices between the running requests' steps.
    struct Pending {
        pf: quench6k_engine::session::Prefill,
        tx: tmpsc::UnboundedSender<Msg>,
        capture: Option<(PathBuf, Value)>,
        prompt: usize,
        /// Seconds spent computing the prompt.
        secs: f64,
        /// A segment of the front scan job (recorded, never decoded).
        scan: bool,
    }
    let end = |session: &mut Session, slot: usize, failed: bool| {
        metrics.live[slot].end(failed);
        session.end(slot);
    };
    // Sends tokens; Some when the run is over (Cancelled when the client went away).
    fn emit(a: &mut Active, toks: &[i32], metrics: &Metrics) -> Option<Finish> {
        for &t in toks {
            if a.tx.send(Msg::Token(t)).is_err() {
                return Some(Finish::Cancelled);
            }
            a.generated.push(t);
            metrics.live[a.run.slot].output();
            if let Some(f) = a.run.accept(t) {
                return Some(f);
            }
        }
        None
    }
    // Completes a finished run: writes its capture, then reports.
    let complete = |mut a: Active, f: Finish, session: &mut Session| {
        if let Some((path, meta)) = &mut a.capture {
            meta["model_id"] = json!(model_id);
            let result = session
                .finish_capture(model, s, &mut a.run)
                .and_then(|c| match c {
                    Some(c) => write_capture(path, meta, &a.generated, &c),
                    None => Ok(()),
                });
            if let Err(e) = result {
                end(session, a.run.slot, true);
                let _ = a.tx.send(Msg::Error(format!("capture: {e:#}")));
                return;
            }
        }
        let secs = a.decode_start.elapsed().as_secs_f64();
        let n = a.generated.len();
        metrics.done(a.run.slot, a.prompt, a.reused, n, a.prefill, secs);
        let (rounds, accepted) = session.spec_stats(a.run.slot);
        let mtp = if a.run.is_spec() && rounds > 0 {
            format!(
                ", MTP {:.2} tokens/round",
                (rounds + accepted) as f64 / rounds as f64
            )
        } else {
            String::new()
        };
        eprintln!(
            "done: slot {}, prompt {} ({} reused) prefill {:.2}s ({:.0} tok/s), {} generated in {:.2}s ({:.1} tok/s){mtp}, {:?}",
            a.run.slot,
            a.prompt,
            a.reused,
            a.prefill,
            (a.prompt - a.reused) as f64 / a.prefill.max(1e-9),
            n,
            secs,
            n.saturating_sub(1) as f64 / secs.max(1e-9),
            f
        );
        trace_record(
            || json!({"slot": a.run.slot, "finish": format!("{f:?}"), "generated": a.generated}),
        );
        end(session, a.run.slot, false);
        let _ = a.tx.send(Msg::Done(f, a.reused));
    };
    let nslots = session.slots();
    let mut slots: Vec<Option<Active>> = (0..nslots).map(|_| None).collect();
    let mut queue: std::collections::VecDeque<QueuedJob> = std::collections::VecDeque::new();
    // Unload requests wait until nothing runs or is queued.
    let mut unload: Vec<mpsc::Sender<()>> = Vec::new();
    let mut idle_since = std::time::Instant::now();
    let mut waiting_for_memory = false;
    let mut prefilling: std::collections::VecDeque<Pending> = std::collections::VecDeque::new();
    let mut previous_prefill = None;
    // Decode time owed to the running requests for the prefill time spent (see --prefill-share).
    let mut decode_credit = 0.0f64;
    let mut inspects: std::collections::VecDeque<InspectJob> = std::collections::VecDeque::new();
    let mut scans: std::collections::VecDeque<atlas::ScanJob> = std::collections::VecDeque::new();
    let take = |w: Work,
                queue: &mut std::collections::VecDeque<QueuedJob>,
                unload: &mut Vec<mpsc::Sender<()>>,
                inspects: &mut std::collections::VecDeque<InspectJob>,
                scans: &mut std::collections::VecDeque<atlas::ScanJob>,
                session: &mut Session| match w {
        Work::Generate(job) => queue.push_back(job),
        Work::Inspect(job) => inspects.push_back(job),
        Work::Scan(job) => scans.push_back(job),
        Work::Lens(job) => {
            let r = session
                .lens(model, s, &job.neurons)
                .map_err(|e| format!("{e:#}"));
            let _ = job.tx.send(r);
        }
        Work::Persist(ack) => {
            if let Err(e) = session.persist() {
                eprintln!("persisting contexts: {e:#}");
            }
            let _ = ack.send(());
        }
        Work::Unload(ack) => unload.push(ack),
        Work::Memory(job) => {
            let r = job
                .targets(&session_slots(session).collect::<Vec<_>>())
                .and_then(|targets| release(session, &targets));
            metrics.memory.publish(session_report(session, session_slots(session).collect()));
            let _ = job.tx.send(r);
        }
    };
    // Requests that arrived while the model was unloaded.
    for w in waiting {
        take(
            w,
            &mut queue,
            &mut unload,
            &mut inspects,
            &mut scans,
            session,
        );
    }
    let mut publisher = memory::Publisher::default();
    let mut reports = Vec::with_capacity(nslots);
    loop {
        if let Err(e) = session.poll_cache() {
            eprintln!("background context persistence: {e:#}");
        }
        // Idle contexts beyond the limits leave device memory (between steps, before admission).
        let (cap, idle) = metrics.memory.limits.get();
        reports.clear();
        reports.extend(session_slots(session));
        let mut changed = false;
        if cap.is_some() || idle.is_some() {
            let over = memory::over_limits(&reports, cap, idle);
            if !over.is_empty() {
                if let Err(e) = release(session, &over) {
                    eprintln!("moving idle contexts out of device memory: {e}");
                }
                reports.clear();
                reports.extend(session_slots(session));
                changed = true;
            }
        }
        for (value, slot) in metrics.kv_bytes.iter().zip(&reports) {
            value.store(slot.kv_bytes, Ordering::Relaxed);
        }
        if publisher.due(changed, reports.iter().map(|m| (m.running, m.bytes() > 0))) {
            metrics.memory.publish(session_report(session, reports.clone()));
        }
        metrics.running.store(
            (slots.iter().flatten().count() + prefilling.len()) as u64,
            Ordering::Relaxed,
        );
        if slots.iter().all(Option::is_none)
            && queue.is_empty()
            && prefilling.is_empty()
            && inspects.is_empty()
            && scans.is_empty()
        {
            if !unload.is_empty() || unload_idle.is_some_and(|d| idle_since.elapsed() >= d) {
                // Keep the slots' contexts: the reloaded model starts from the store.
                if let Err(e) = session.persist() {
                    eprintln!("persisting contexts: {e:#}");
                }
                return Exit::Unload(unload);
            }
            match jobs.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(w) => take(
                    w,
                    &mut queue,
                    &mut unload,
                    &mut inspects,
                    &mut scans,
                    session,
                ),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Exit::Closed,
            }
        }
        while let Ok(w) = jobs.try_recv() {
            take(
                w,
                &mut queue,
                &mut unload,
                &mut inspects,
                &mut scans,
                session,
            );
        }
        // Inspections run whole between steps on a free slot (the one holding most of the prompt).
        while let Some(job) = inspects.front() {
            let key = quench6k_engine::session::prompt_key(&job.ids, &[]);
            let free = (0..nslots)
                .filter(|&i| slots[i].is_none() && !prefilling.iter().any(|p| p.pf.slot() == i))
                .map(|i| {
                    let (reusable, held) = session.cached_prefix_key(i, &key, job.params.variant());
                    (reusable, std::cmp::Reverse(held), std::cmp::Reverse(i))
                })
                .max();
            let Some((_, _, std::cmp::Reverse(slot))) = free else {
                break;
            };
            if !session.admits(slot, job.ids.len(), 1) {
                break;
            }
            let job = inspects.pop_front().unwrap();
            let t0 = std::time::Instant::now();
            let r = session
                .inspect(model, s, slot, &job.ids, &job.params, job.target, job.contrast, job.edits_last)
                .map_err(|e| format!("{e:#}"));
            eprintln!(
                "inspect: slot {slot}, prompt {} in {:.2}s{}",
                job.ids.len(),
                t0.elapsed().as_secs_f64(),
                r.as_ref().err().map_or(String::new(), |e| format!(": {e}"))
            );
            let _ = job.tx.send(r);
        }
        // Scan jobs: one segment at a time, prefilled like a request (taking turns with running
        // requests by --prefill-share) with the recorder attached.
        if let Some(job) = scans.front_mut()
            && !prefilling.iter().any(|p| p.scan)
        {
            let free = (0..nslots)
                .filter(|&i| slots[i].is_none() && !prefilling.iter().any(|p| p.pf.slot() == i))
                .min_by_key(|&i| session.cached_prefix_key(i, &[], job.variant).1);
            if job.tx.is_closed() {
                scans.pop_front();
            } else if job.next == job.segments.len() {
                // Every segment recorded.
                let job = scans.pop_front().unwrap();
                let r = job
                    .recorder
                    .as_ref()
                    .map_or(Err(anyhow::anyhow!("empty corpus")), |r| r.download(s))
                    .map_err(|e| format!("{e:#}"));
                let _ = job.tx.send(r);
            } else if let Some(slot) = free
                && session.admits(slot, job.segment_len(), 1)
            {
                match job.start(session, s, slot) {
                    Ok(pf) => prefilling.push_back(Pending {
                        prompt: pf.remaining(),
                        pf,
                        tx: job.keep.0.clone(),
                        capture: None,
                        secs: 0.0,
                        scan: true,
                    }),
                    Err(e) => {
                        session.end(slot);
                        let job = scans.pop_front().unwrap();
                        let _ = job.tx.send(Err(format!("{e:#}")));
                    }
                }
            }
        }
        idle_since = std::time::Instant::now();
        // Admit queued requests into free slots: the one whose GPU cache holds the most of the prompt,
        // else the one holding the shortest context (the cheapest to stash and overwrite).
        while let Some(queued) = queue.front() {
            let job = &queued.job;
            let free = (0..nslots)
                .filter(|&i| slots[i].is_none() && !prefilling.iter().any(|p| p.pf.slot() == i))
                .map(|i| {
                    let (reusable, held) =
                        session.cached_prefix_key(i, &queued.cache_key, job.params.variant());
                    (reusable, std::cmp::Reverse(held), std::cmp::Reverse(i))
                })
                .max();
            let Some((_, _, std::cmp::Reverse(free))) = free else {
                break;
            };
            // Memory planning: a request whose plan does not fit next to the running ones waits.
            if !session.admits(free, job.ids.len(), job.params.max_tokens) {
                if !waiting_for_memory {
                    eprintln!(
                        "request of {} prompt tokens waits for attention-cache memory",
                        job.ids.len()
                    );
                    waiting_for_memory = true;
                }
                break;
            }
            waiting_for_memory = false;
            let job = queue.pop_front().unwrap().job;
            metrics.queued.fetch_sub(1, Ordering::Relaxed);
            metrics.live[free].begin(job.ids.len(), job.model);
            // Requests decode speculatively, together in group rounds when several are running (requests
            // with plain decoding take batched plain steps; see Session::step).
            let speculate = job.mtp;
            let t0 = std::time::Instant::now();
            match session.start(s, free, &job.ids, &job.params, speculate) {
                Ok(pf) => {
                    trace_record(|| json!({"slot": free, "reused": pf.reused(), "ids": job.ids}));
                    prefilling.push_back(Pending {
                        pf,
                        tx: job.tx,
                        capture: job.capture,
                        prompt: job.ids.len(),
                        secs: t0.elapsed().as_secs_f64(),
                        scan: false,
                    });
                }
                Err(e) => {
                    eprintln!("starting slot {free}, prompt {}: {e:#}", job.ids.len());
                    end(session, free, true);
                    let _ = job.tx.send(Msg::Error(format!("{e:#}")));
                }
            }
        }
        metrics.running.store(
            (slots.iter().flatten().count() + prefilling.len()) as u64,
            Ordering::Relaxed,
        );
        // Revisit admission between prefill turns, even when nobody is decoding.
        let running = slots.iter().any(Option::is_some);
        if !running || prefilling.is_empty() {
            decode_credit = 0.0;
        }
        if !prefilling.is_empty() && (!running || decode_credit <= 0.0) {
            rotate_prefill(&mut prefilling, previous_prefill.take(), |p| p.pf.slot());
            let p = &mut prefilling[0];
            if p.tx.is_closed() {
                let p = prefilling.pop_front().unwrap();
                end(session, p.pf.slot(), false);
                continue;
            }
            let t = std::time::Instant::now();
            let r = session.advance(
                model,
                s,
                &mut p.pf,
                if running { PREFILL_SLICE } else { PREFILL_CHUNK },
            );
            let secs = t.elapsed().as_secs_f64();
            p.secs += secs;
            if running {
                decode_credit += secs * (1.0 - prefill_share) / prefill_share;
            }
            match r {
                Ok(false) => previous_prefill = Some(p.pf.slot()),
                Ok(true) if p.scan => {
                    let p = prefilling.pop_front().unwrap();
                    session.end(p.pf.slot());
                    if let Some(job) = scans.front() {
                        job.done(p.prompt);
                    }
                }
                Ok(true) => {
                    let p = prefilling.pop_front().unwrap();
                    let (slot, reused) = (p.pf.slot(), p.pf.reused());
                    metrics.live[slot].decoding();
                    match session.finish(model, s, p.pf) {
                        Ok((run, toks)) => {
                            let mut a = Active {
                                run,
                                tx: p.tx,
                                reused,
                                capture: p.capture,
                                generated: Vec::new(),
                                prompt: p.prompt,
                                prefill: p.secs,
                                decode_start: std::time::Instant::now(),
                            };
                            match emit(&mut a, &toks, metrics) {
                                Some(f) => complete(a, f, session),
                                None => slots[slot] = Some(a),
                            }
                        }
                        Err(e) => {
                            eprintln!(
                                "finishing prefill of slot {slot}, prompt {}: {e:#}",
                                p.prompt
                            );
                            end(session, slot, true);
                            let _ = p.tx.send(Msg::Error(format!("{e:#}")));
                        }
                    }
                }
                Err(e) if p.scan => {
                    let p = prefilling.pop_front().unwrap();
                    eprintln!("scanning a corpus segment on slot {}: {e:#}", p.pf.slot());
                    session.end(p.pf.slot());
                    if let Some(job) = scans.pop_front() {
                        let _ = job.tx.send(Err(format!("{e:#}")));
                    }
                }
                Err(e) => {
                    let p = prefilling.pop_front().unwrap();
                    eprintln!(
                        "prefilling slot {}, prompt {}, {} tokens remaining: {e:#}",
                        p.pf.slot(),
                        p.prompt,
                        p.pf.remaining()
                    );
                    end(session, p.pf.slot(), true);
                    let _ = p.tx.send(Msg::Error(format!("{e:#}")));
                }
            }
            continue;
        }
        metrics.running.store(
            (slots.iter().flatten().count() + prefilling.len()) as u64,
            Ordering::Relaxed,
        );
        // Step the running requests together.
        let mut runs: Vec<&mut quench6k_engine::session::Run> =
            slots.iter_mut().flatten().map(|a| &mut a.run).collect();
        if runs.is_empty() {
            continue;
        }
        let t = std::time::Instant::now();
        let result = session.step(model, s, &mut runs);
        drop(runs);
        decode_credit -= t.elapsed().as_secs_f64();
        match result {
            Ok(toks) => {
                let mut k = 0;
                for slot in slots.iter_mut() {
                    if let Some(a) = slot {
                        let done = emit(a, &toks[k], metrics);
                        k += 1;
                        if let Some(f) = done {
                            complete(slot.take().unwrap(), f, session);
                        }
                    }
                }
            }
            Err(e) if e.is::<ReservationFailure>() => {
                // Step reserves the whole batch before decoding. Only this slot failed.
                let failed = e.downcast_ref::<ReservationFailure>().unwrap().0;
                let a = slots[failed].take().unwrap();
                eprintln!("{e:#}, prompt {}, {} generated", a.prompt, a.generated.len());
                end(session, failed, true);
                let _ = a.tx.send(Msg::Error(format!("{e:#}")));
            }
            Err(e) => {
                let active: Vec<_> = slots
                    .iter()
                    .flatten()
                    .map(|a| (a.run.slot, a.prompt, a.generated.len()))
                    .collect();
                eprintln!("GPU decode step failed (slot, prompt, generated) {active:?}: {e:#}");
                for slot in slots.iter_mut() {
                    if let Some(a) = slot.take() {
                        end(session, a.run.slot, true);
                        let _ = a.tx.send(Msg::Error(format!("{e:#}")));
                    }
                }
            }
        }
    }
}

fn session_slots(session: &Session) -> impl Iterator<Item = memory::SlotReport> + '_ {
    session
        .slot_memory()
        .map(|m| memory::SlotReport {
            kv_bytes: m.kv_bytes as u64,
            snapshot_bytes: m.snapshot_bytes as u64,
            tokens: m.tokens as u64,
            running: m.busy,
            idle_seconds: if m.busy {
                0.0
            } else {
                m.used.elapsed().as_secs_f64()
            },
        })
}

fn session_report(session: &Session, slots: Vec<memory::SlotReport>) -> memory::Report {
    let store = session.stores_contexts().then(|| {
        let u = session.store_usage();
        memory::StoreReport {
            entries: u.entries,
            host_bytes: u.host_bytes as u64,
            host_limit: u.host_limit as u64,
            disk: u.disk,
            disk_bytes: u.disk_bytes as u64,
        }
    });
    memory::Report::measure(
        slots,
        store,
        quench6k_cuda::mem_info().unwrap_or((0, 0)),
    )
}

/// Moves the contexts of idle `slots` out of device memory: into the store, then released.
fn release(session: &mut Session, slots: &[usize]) -> std::result::Result<Vec<memory::Freed>, String> {
    let moved = session.release_many(slots).map_err(|e| format!("{e:#}"))?;
    Ok(moved.into_iter().map(|(slot, r)| memory::Freed {
        slot,
        tokens: r.tokens,
        bytes: r.bytes as u64,
        stored: r.stored,
    }).collect())
}

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"status": "ok", "model": app.metrics.model_state_name()}))
}

/// POST /v1/unload: unloads the model once no request is running or queued (stored contexts are
/// written to the store first) and answers when it is gone; the next request loads it again.
async fn unload(State(app): State<Arc<App>>) -> Response {
    let (ack_tx, ack_rx) = mpsc::channel();
    if app.jobs.send(Work::Unload(ack_tx)).is_err() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "the GPU worker has stopped",
        )
        .into_response();
    }
    match tokio::task::spawn_blocking(move || ack_rx.recv()).await {
        Ok(Ok(())) => Json(json!({"status": "unloaded"})).into_response(),
        _ => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the GPU worker did not unload",
        )
        .into_response(),
    }
}

/// The served model names: the base model, the steered one with a pack loaded, and the adapted one
/// with an adapter loaded.
fn model_names(app: &App) -> impl Iterator<Item = &str> {
    std::iter::once(app.name.as_str())
        .chain(app.steered.as_ref().map(|(name, _)| name.as_str()))
        .chain(app.adapted.as_deref())
}

/// A model object with its context limit under vLLM's (`max_model_len`) and OpenRouter's
/// (`context_length`) names.
fn model_object(app: &App, name: &str) -> Value {
    json!({"id": name, "object": "model", "created": app.started, "owned_by": "quench6k",
           "max_model_len": app.context, "context_length": app.context})
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let data: Vec<Value> = model_names(&app)
        .map(|name| model_object(&app, name))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

/// GET /props: the context limit and slots under llama.cpp's names, for clients that read them there.
async fn props(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"model_alias": app.name, "n_ctx": app.context, "total_slots": app.metrics.live.len(),
                "default_generation_settings": {"n_ctx": app.context}}))
}

async fn model(State(app): State<Arc<App>>, Path(id): Path<String>) -> Response {
    match model_names(&app).find(|&name| name == id) {
        Some(name) => Json(model_object(&app, name)).into_response(),
        None => ApiError {
            code: Some("model_not_found"),
            ..error(StatusCode::NOT_FOUND, format!("model '{id}' not found"))
        }
        .into_response(),
    }
}

/// A rejected request: OpenAI-style as a response, Anthropic-style through `anthropic`.
struct ApiError {
    status: StatusCode,
    code: Option<&'static str>,
    message: String,
}

fn error(status: StatusCode, msg: impl Into<String>) -> ApiError {
    ApiError {
        status,
        code: None,
        message: msg.into(),
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        (
            self.status,
            Json(json!({"error": {"message": self.message, "type": kind, "code": self.code}})),
        )
            .into_response()
    }
}

impl ApiError {
    fn anthropic(self) -> Response {
        let kind = match self.status {
            StatusCode::NOT_FOUND => "not_found_error",
            s if s.is_server_error() => "api_error",
            _ => "invalid_request_error",
        };
        (
            self.status,
            Json(json!({"type": "error", "error": {"type": kind, "message": self.message}})),
        )
            .into_response()
    }
}

/// Rejects a prompt that leaves no room for a completion in the context.
fn check_context(app: &App, p: &Prepared) -> Result<(), ApiError> {
    if p.ids.len() < app.context {
        return Ok(());
    }
    let msg = format!(
        "prompt of {} tokens exceeds the context of {} tokens",
        p.ids.len(),
        app.context
    );
    Err(ApiError {
        code: Some("context_length_exceeded"),
        ..error(StatusCode::BAD_REQUEST, msg)
    })
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A suffix for response and tool-call ids that is unique for the server's life: clients
/// pair tool results with tool calls by id, and ids built from the second they were made
/// in collided when two responses finished in the same second (Claude Code then marked
/// one call "[Tool use interrupted]").
fn unique_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!(
        "{nanos:x}{:06x}",
        NEXT.fetch_add(1, Ordering::Relaxed) & 0xff_ffff
    )
}

/// What the request asks for, after rendering and tokenizing.
struct Prepared {
    capture: Option<(PathBuf, Value)>,
    ids: Vec<i32>,
    params: GenParams,
    stops: Vec<String>,
    thinking: bool,
    tools: Option<Value>,
    stream: bool,
    /// Stream prefill progress chunks ("return_progress", as llama.cpp's server).
    progress: bool,
    mtp: bool,
    /// The model name reported back (base or steered).
    model: String,
}

fn prepare(app: &App, req: &Value) -> Result<Prepared, ApiError> {
    prepare_with(app, req, None)
}

/// [`prepare`] with the request as sent (`raw`: key order kept), for chat formats that render JSON in it
/// (Mistral 5's tools and tool-call arguments).
fn prepare_with(app: &App, req: &Value, raw: Option<&crate::mistral5_chat::Json>) -> Result<Prepared, ApiError> {
    let tools = req
        .get("tools")
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
        .cloned();
    let (mut ids, images, mut thinking) = render_chat(app, req, tools.as_ref(), raw)?;
    // Debugging: "prompt_ids" replays a traced prompt (text-only) in place of the rendered messages.
    if let Some(raw) = req.get("prompt_ids").and_then(Value::as_array) {
        ids = raw
            .iter()
            .filter_map(Value::as_i64)
            .map(|v| v as i32)
            .collect();
        let tail = app
            .chat
            .decode(&ids[ids.len().saturating_sub(4)..], false)
            .unwrap_or_default();
        thinking = app.chat.opens_thinking(&tail);
    }
    prepare_ids(app, req, ids, images, thinking, tools)
}

type Media = Vec<std::sync::Arc<quench6k_engine::session::ImageInput>>;

/// OpenAI reasoning efforts in the template's terms: the Flash-Next templates take xhigh, medium and
/// low, so "none" and "minimal" turn thinking off and "high" is xhigh. Other values pass through.
fn reasoning(enable_thinking: Option<bool>, effort: Option<&str>) -> (Option<bool>, Option<&str>) {
    match effort {
        Some("none" | "minimal") => (Some(false), None),
        Some("high") => (enable_thinking, Some("xhigh")),
        _ => (enable_thinking, effort),
    }
}

/// The request's enable_thinking, or else the server's default (`--no-thinking`: off), which applies
/// only to requests that set no reasoning effort either.
fn thinking_choice(server: bool, request: Option<bool>, effort: Option<&str>) -> Option<bool> {
    request.or((!server && effort.is_none()).then_some(false))
}

/// `messages` through the chat template: the prompt's tokens (media expanded), its media, and whether
/// the prompt opens a reasoning block.
fn render_chat(
    app: &App,
    req: &Value,
    tools: Option<&Value>,
    raw: Option<&crate::mistral5_chat::Json>,
) -> Result<(Vec<i32>, Media, bool), ApiError> {
    let messages = req
        .get("messages")
        .filter(|m| m.is_array())
        .ok_or_else(|| error(StatusCode::BAD_REQUEST, "messages must be an array"))?;
    let kwargs = req
        .get("chat_template_kwargs")
        .cloned()
        .unwrap_or(Value::Null);
    let effort = kwargs
        .get("reasoning_effort")
        .or_else(|| req.get("reasoning_effort"))
        .and_then(Value::as_str);
    let choice = thinking_choice(
        app.thinking,
        kwargs.get("enable_thinking").and_then(Value::as_bool),
        effort,
    );
    if let Some(m5) = &app.chat.m5 {
        // Mistral 5: mistral_common's format over the request as sent; the output opens its own reasoning.
        let effort = mistral5::effort(effort, choice).map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
        let body = raw.cloned().unwrap_or_else(|| mistral5::py(req));
        let (ids, images) = tokio::task::block_in_place(|| mistral5::render(m5, &body, effort, app.vision, &fetch_image))
            .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
        return Ok((ids, images, false));
    }
    if app.chat.muse.is_some() {
        // Muse Glimmer: the template over the request as sent; the output opens its own reasoning.
        let (effort, off) = crate::muse_chat::effort(effort, choice).map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
        let body = raw.cloned().unwrap_or_else(|| mistral5::py(req));
        let (ids, images) = tokio::task::block_in_place(|| muse::render(&app.chat, &body, effort, off, app.vision, &fetch_image))
            .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
        return Ok((ids, images, false));
    }
    // Qwen4's template has its own effort levels (Chat maps the others to them).
    let (enable_thinking, effort) = if app.chat.qwen4 {
        (choice, effort)
    } else {
        reasoning(choice, effort)
    };
    let t0 = std::time::Instant::now();
    let (messages, images, videos) = extract_images(app, messages)?;
    let text = app
        .chat
        .render(&messages, tools, enable_thinking, effort)
        .map_err(|e| error(StatusCode::BAD_REQUEST, format!("chat template: {e:#}")))?;
    let thinking = app.chat.opens_thinking(&text);
    let t1 = std::time::Instant::now();
    let ids = app
        .chat
        .encode(&text)
        .map_err(|e| error(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    if std::env::var_os("QUENCH6K_TIMING").is_some() {
        eprintln!(
            "prepare: render {:.1} ms, encode {:.1} ms ({} tokens)",
            (t1 - t0).as_secs_f64() * 1e3,
            t1.elapsed().as_secs_f64() * 1e3,
            ids.len()
        );
    }
    let (ids, images) = app
        .chat
        .expand_media(&ids, images, videos)
        .map_err(|e| error(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    Ok((ids, images, thinking))
}

/// A raw prompt's tokens: a string (special tokens included as text) or a list of token ids.
fn raw_ids(app: &App, prompt: Option<&Value>) -> Result<Vec<i32>, ApiError> {
    match prompt {
        Some(Value::String(text)) => app
            .chat
            .encode(text)
            .map_err(|e| error(StatusCode::BAD_REQUEST, format!("{e:#}"))),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => raw_ids(app, a.first()),
        Some(Value::Array(a)) if a.iter().all(Value::is_i64) => Ok(a
            .iter()
            .filter_map(Value::as_i64)
            .map(|v| v as i32)
            .collect()),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_array() => raw_ids(app, a.first()),
        _ => Err(error(
            StatusCode::BAD_REQUEST,
            "prompt must be a string or a list of token ids (one prompt per request)",
        )),
    }
}

/// Model edits of a request ("edits": a list). A neuron: {"layer", "expert" or "shared": true, "unit",
/// "scale" (default 1), "add" (default 0)}; activation = activation * scale + add. A router edit:
/// {"layer", "expert", "ban": true} or {"layer", "expert", "router_bias"}.
fn parse_edits(v: Option<&Value>) -> Result<Option<Arc<quench6k_engine::edits::Edits>>, ApiError> {
    use quench6k_engine::edits::{Edit, Edits};
    let Some(list) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let bad = |m: &str| error(StatusCode::BAD_REQUEST, format!("edits: {m}"));
    let list = list.as_array().ok_or_else(|| bad("must be a list"))?;
    if list.is_empty() {
        return Ok(None);
    }
    let mut edits = Vec::new();
    for e in list {
        let int = |k: &str| e.get(k).and_then(Value::as_u64).map(|v| v as usize);
        let num = |k: &str| e.get(k).and_then(Value::as_f64).map(|v| v as f32);
        let layer = int("layer").ok_or_else(|| bad("each edit needs a layer"))?;
        let shared = e.get("shared").and_then(Value::as_bool).unwrap_or(false);
        let expert = int("expert");
        edits.push(if let Some(unit) = int("unit") {
            if expert.is_some() == shared {
                return Err(bad("a neuron edit names an expert or \"shared\": true"));
            }
            Edit::Neuron {
                layer,
                expert,
                unit,
                scale: num("scale").unwrap_or(1.0),
                add: num("add").unwrap_or(0.0),
            }
        } else {
            let expert = expert.ok_or_else(|| bad("a router edit names an expert"))?;
            let bias = if e.get("ban").and_then(Value::as_bool) == Some(true) {
                f32::NEG_INFINITY
            } else {
                num("router_bias")
                    .ok_or_else(|| bad("a router edit needs \"ban\" or \"router_bias\""))?
            };
            Edit::Router {
                layer,
                expert,
                bias,
            }
        });
    }
    Edits::new(edits)
        .map(|e| Some(Arc::new(e)))
        .map_err(|e| bad(&format!("{e:#}")))
}

/// Sampling and request options common to the chat and raw completion endpoints.
fn prepare_ids(
    app: &App,
    req: &Value,
    ids: Vec<i32>,
    images: Media,
    thinking: bool,
    tools: Option<Value>,
) -> Result<Prepared, ApiError> {
    if ids.is_empty() {
        return Err(error(StatusCode::BAD_REQUEST, "empty prompt"));
    }
    if req.get("n").and_then(Value::as_u64).is_some_and(|n| n != 1) {
        return Err(error(StatusCode::BAD_REQUEST, "n must be 1"));
    }
    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(Value::as_u64)
        .map_or(app.default_max_tokens, |n| n as usize);
    let temperature = req
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    let top_p = req.get("top_p").and_then(Value::as_f64).unwrap_or(0.95) as f32;
    let top_k = req.get("top_k").and_then(Value::as_u64).map_or(app.default_top_k, |k| k as usize);
    let min_p = req
        .get("min_p")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(0.0, 1.0) as f32;
    let presence_penalty = req
        .get("presence_penalty")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(-2.0, 2.0) as f32;
    let repetition_penalty = req
        .get("repetition_penalty")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    if !(repetition_penalty > 0.0 && repetition_penalty.is_finite()) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "repetition_penalty must be positive",
        ));
    }
    let seed = req
        .get("seed")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| now() ^ 0x5eed);
    let stops = match req.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    };
    // The requested model: the steered one, the adapted one, or else the base model (any other name).
    let requested = req.get("model").and_then(Value::as_str);
    let steered = app
        .steered
        .as_ref()
        .filter(|(name, _)| requested == Some(name.as_str()));
    let adapted = app
        .adapted
        .as_ref()
        .filter(|name| requested == Some(name.as_str()));
    let model = steered
        .map(|(name, _)| name)
        .or(adapted)
        .unwrap_or(&app.name)
        .clone();
    let adapter_scale = if adapted.is_some() { 1.0 } else { 0.0 };
    let steering_strength = match req
        .get("steering")
        .and_then(|s| s.get("steering_strength"))
        .and_then(Value::as_f64)
    {
        Some(_) if !app.steering => {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "steering requested but no pack is loaded",
            ));
        }
        Some(a) => a as f32,
        None => steered.map_or(app.default_strength, |(_, strength)| *strength),
    };
    let capture = match req.get("capture") {
        None | Some(Value::Null) => None,
        Some(c) => {
            let name = c.get("name").and_then(Value::as_str).unwrap_or("");
            if name.is_empty()
                || name.contains('/')
                || name.contains('\\')
                || name.contains("..")
                || name.starts_with('.')
            {
                return Err(error(
                    StatusCode::BAD_REQUEST,
                    "capture.name must be a plain file name",
                ));
            }
            let Some(dir) = &app.capture_dir else {
                return Err(error(
                    StatusCode::BAD_REQUEST,
                    "capture requested but the server has no --capture-dir",
                ));
            };
            let meta = json!({"engine": "quench6k", "prompt_ids": ids, "temperature": temperature, "top_p": top_p,
                              "top_k": top_k, "min_p": min_p, "presence_penalty": presence_penalty, "repetition_penalty": repetition_penalty, "seed": seed, "steering_strength": steering_strength, "request": c});
            Some((dir.join(format!("{name}.safetensors")), meta))
        }
    };
    let params = GenParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repetition_penalty,
        seed,
        stop_tokens: app.chat.stop_tokens.clone(),
        steering_strength,
        adapter_scale,
        boundaries: app.chat.boundaries(&ids),
        capture: capture.is_some(),
        images,
        progress: None,
        edits: parse_edits(req.get("edits"))?,
        record: None,
        fresh: false,
    };
    if app.flint && params.edits.is_some() {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "edits are not supported for this model",
        ));
    }
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let progress = stream
        && req
            .get("return_progress")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let mtp = req.get("mtp").and_then(Value::as_bool).unwrap_or(true) && params.edits.is_none();
    Ok(Prepared {
        capture,
        ids,
        params,
        stops,
        thinking,
        tools,
        stream,
        progress,
        mtp,
        model,
    })
}

/// Splits generated text into (reasoning, content, tool calls).
/// Replaces image and video parts of message contents (OpenAI-style `image_url` / `video_url` with
/// a data URL) by template placeholders and preprocesses them, in order.
#[allow(clippy::type_complexity)]
fn extract_images(
    app: &App,
    messages: &Value,
) -> Result<
    (
        Value,
        Vec<quench6k_engine::vision::VisionInput>,
        Vec<quench6k_engine::vision::VideoClip>,
    ),
    ApiError,
> {
    use base64::Engine;
    let mut out = messages.clone();
    let (mut images, mut videos) = (Vec::new(), Vec::new());
    for m in out.as_array_mut().into_iter().flatten() {
        let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts.iter_mut() {
            let kind = part
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let url = match kind.as_str() {
                "image_url" | "video_url" => part
                    .get(kind.as_str())
                    .and_then(|u| u.get("url").or(Some(u)))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                "image" | "video" => part
                    .get(kind.as_str())
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                _ => continue,
            };
            if !app.vision {
                return Err(error(
                    StatusCode::BAD_REQUEST,
                    "this server has no vision tower (started with --no-vision)",
                ));
            }
            let url =
                url.ok_or_else(|| error(StatusCode::BAD_REQUEST, "image part without a URL"))?;
            let data = url
                .strip_prefix("data:")
                .and_then(|r| r.split_once(";base64,"))
                .map(|(_, d)| d)
                .ok_or_else(|| {
                    error(
                        StatusCode::BAD_REQUEST,
                        "images must be data URLs (data:<type>;base64,...)",
                    )
                })?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data.trim())
                .map_err(|e| error(StatusCode::BAD_REQUEST, format!("media base64: {e}")))?;
            if kind.starts_with("video") {
                // ffmpeg reads the clip from a private temporary file.
                let path = std::env::temp_dir().join(format!(
                    "quench6k-video-{}-{}",
                    std::process::id(),
                    now() ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9)
                ));
                std::fs::write(&path, &bytes)
                    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, format!("video: {e}")))?;
                let clip = quench6k_engine::vision::preprocess_video(
                    &path,
                    4096,
                    25165824,
                    app.video_max_frames,
                );
                let _ = std::fs::remove_file(&path);
                videos.push(
                    clip.map_err(|e| error(StatusCode::BAD_REQUEST, format!("video: {e:#}")))?,
                );
                *part = json!({"type": "video"});
            } else {
                let input =
                    quench6k_engine::vision::preprocess_image(&bytes, 65536, app.image_max_pixels)
                        .map_err(|e| error(StatusCode::BAD_REQUEST, format!("image: {e:#}")))?;
                images.push(input);
                *part = json!({"type": "image"});
            }
        }
    }
    Ok((out, images, videos))
}

/// The bytes of an image URL: only base64 data URLs (`data:<type>;base64,...`), as for the other vision
/// models; the server fetches nothing.
fn fetch_image(url: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    let data = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(";base64,"))
        .map(|(_, d)| d)
        .ok_or("images must be base64 data URLs (data:<type>;base64,...)")?;
    base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|e| format!("image base64: {e}"))
}

/// [`parse_output`], or Muse Glimmer's ([`crate::muse_chat::parse_output`]: several reasoning blocks).
fn parse_reply(app: &App, text: &str, thinking: bool, tools: Option<&Value>) -> (Option<String>, String, Vec<Value>) {
    if app.chat.muse.is_none() {
        return parse_output(text, thinking, tools);
    }
    let (reasoning, content, calls) = crate::muse_chat::parse_output(text, tools);
    let calls = calls
        .into_iter()
        .enumerate()
        .map(|(i, f)| json!({"id": format!("call_{}_{i}", unique_id()), "type": "function", "function": f}))
        .collect();
    (reasoning, content, calls)
}

fn parse_output(
    text: &str,
    thinking: bool,
    tools: Option<&Value>,
) -> (Option<String>, String, Vec<Value>) {
    // Models that decide per turn whether to reason (Flint) open their output with <think>.
    let (thinking, text) = match text.trim_start().strip_prefix("<think>") {
        Some(rest) if !thinking => (true, rest),
        _ => (thinking, text),
    };
    let (reasoning, rest) = if thinking {
        match think_end(text) {
            Some((i, j)) => (Some(text[..i].trim().to_string()), text[j..].trim_start()),
            None => (Some(text.trim().to_string()), ""),
        }
    } else {
        (None, text)
    };
    let mut calls = Vec::new();
    let content_end = rest.find("<tool_call>").unwrap_or(rest.len());
    let mut cursor = content_end;
    while let Some(start) = rest[cursor..].find("<tool_call>") {
        let body_start = cursor + start + "<tool_call>".len();
        let Some(end) = rest[body_start..].find("</tool_call>") else {
            break;
        };
        if let Some(call) = parse_tool_call(&rest[body_start..body_start + end], tools) {
            calls.push(json!({"id": format!("call_{}_{}", unique_id(), calls.len()), "type": "function", "function": call}));
        }
        cursor = body_start + end + "</tool_call>".len();
    }
    // Leading whitespace after </think> is layout; trailing whitespace is kept (it can precede a stop
    // string) unless tool calls follow.
    let content = rest[..content_end].trim_start();
    let content = if calls.is_empty() {
        content
    } else {
        content.trim_end()
    };
    (reasoning, content.to_string(), calls)
}

/// `<function=NAME>` then `<parameter=ARG>\nvalue\n</parameter>` blocks (or a JSON object). Values are kept as strings
/// when the tool schema says so, otherwise parsed as JSON when they are valid JSON.
fn parse_tool_call(body: &str, tools: Option<&Value>) -> Option<Value> {
    // Mistral 5 (crate::chat::M5Chat::text): NAME[ARGS]{json}; the arguments as Python's json writes them,
    // key order kept (the form the next turn's prompt renders).
    if let Some((name, args)) = body.split_once("[ARGS]") {
        let name = name.trim();
        let args = crate::mistral5_chat::pyjson::parse(args.trim()).ok()?;
        if name.is_empty() || !matches!(args, crate::mistral5_chat::Json::Object(_)) {
            return None;
        }
        return Some(json!({"name": name, "arguments": args.dumps()}));
    }
    // JSON style (hermes): {"name": ..., "arguments": {...}}.
    if body.trim_start().starts_with('{') {
        let v: Value = serde_json::from_str(body.trim()).ok()?;
        let name = v.get("name")?.as_str()?.to_string();
        // Inkling names them "args".
        let args = match v.get("arguments").or_else(|| v.get("args")) {
            Some(Value::String(a)) => serde_json::from_str::<Value>(a).ok()?,
            Some(a @ Value::Object(_)) => a.clone(),
            None => json!({}),
            _ => return None,
        };
        return Some(json!({"name": name, "arguments": args.to_string()}));
    }
    // Flint (GLM style): NAME<arg_key>ARG</arg_key><arg_value>value</arg_value>...
    if body.contains("<arg_key>") || (!body.contains("<function=") && !body.contains('<')) {
        let name = body[..body.find('<').unwrap_or(body.len())]
            .trim()
            .to_string();
        if name.is_empty() {
            return None;
        }
        let schema = tools.and_then(|t| t.as_array()).and_then(|a| {
            a.iter().find(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    == Some(name.as_str())
            })
        });
        let mut args = serde_json::Map::new();
        let mut cursor = 0;
        while let Some(k) = body[cursor..].find("<arg_key>") {
            let ks = cursor + k + "<arg_key>".len();
            let ke = body[ks..].find("</arg_key>")? + ks;
            let vs = body[ke..].find("<arg_value>")? + ke + "<arg_value>".len();
            let ve = body[vs..].find("</arg_value>")? + vs;
            let arg = body[ks..ke].trim().to_string();
            let ty = schema
                .and_then(|s| s.pointer(&format!("/function/parameters/properties/{arg}/type")))
                .and_then(Value::as_str);
            args.insert(arg, param_value(&body[vs..ve], ty));
            cursor = ve + "</arg_value>".len();
        }
        return Some(json!({"name": name, "arguments": Value::Object(args).to_string()}));
    }
    let f = body.find("<function=")? + "<function=".len();
    let name_end = body[f..].find('>')? + f;
    let name = body[f..name_end].trim().to_string();
    let schema = tools.and_then(|t| t.as_array()).and_then(|a| {
        a.iter().find(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                == Some(name.as_str())
        })
    });
    let mut args = serde_json::Map::new();
    let mut cursor = name_end;
    while let Some(p) = body[cursor..].find("<parameter=") {
        let ps = cursor + p + "<parameter=".len();
        let pe = body[ps..].find('>')? + ps;
        let arg = body[ps..pe].trim().to_string();
        let ve = body[pe + 1..].find("</parameter>")? + pe + 1;
        let raw = body[pe + 1..ve]
            .strip_prefix('\n')
            .unwrap_or(&body[pe + 1..ve]);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let ty = schema
            .and_then(|s| s.pointer(&format!("/function/parameters/properties/{arg}/type")))
            .and_then(Value::as_str);
        let value = param_value(raw, ty);
        args.insert(arg, value);
        cursor = ve + "</parameter>".len();
    }
    Some(json!({"name": name, "arguments": Value::Object(args).to_string()}))
}

/// Converts a `<parameter>` body to the schema's type. Booleans and null are accepted in any case
/// (`False`, `None`: the model sometimes writes Python literals), as vLLM's Qwen3-Coder parser does.
fn param_value(raw: &str, ty: Option<&str>) -> Value {
    if ty == Some("string") {
        return Value::String(raw.to_string());
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" if ty == Some("boolean") || ty.is_none() => return Value::Bool(true),
        "false" if ty == Some("boolean") || ty.is_none() => return Value::Bool(false),
        "null" | "none" => return Value::Null,
        _ => {}
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn finish_reason(finish: Finish, tool_calls: bool) -> &'static str {
    match finish {
        _ if tool_calls => "tool_calls",
        Finish::Length => "length",
        Finish::Stop | Finish::Cancelled => "stop",
    }
}

/// A request body: its JSON, and for chat formats that render JSON from it (Mistral 5, Muse Glimmer) the
/// same with its key order kept.
fn parse_body(app: &App, body: &[u8]) -> Result<(Value, Option<crate::mistral5_chat::Json>), ApiError> {
    let req: Value = serde_json::from_slice(body).map_err(|e| error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))?;
    let raw = match app.chat.m5.is_some() || app.chat.muse.is_some() {
        true => {
            let text = std::str::from_utf8(body).map_err(|e| error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))?;
            Some(crate::mistral5_chat::pyjson::parse(text).map_err(|e| error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e:#}")))?)
        }
        false => None,
    };
    Ok((req, raw))
}

async fn chat_completions(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    app.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let (req, raw) = match parse_body(&app, &body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    let p = match prepare_with(&app, &req, raw.as_ref()).and_then(|p| check_context(&app, &p).map(|()| p)) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let id = format!("chatcmpl-{}", unique_id());
    if p.stream {
        stream_response(app, p, id).await
    } else {
        full_response(app, p, id).await
    }
}

/// Appends `piece` to `text` and reports whether a stop string now occurs (text cut before it).
fn apply_stops(text: &mut String, stops: &[String]) -> bool {
    for s in stops.iter().filter(|s| !s.is_empty()) {
        if let Some(i) = text.find(s.as_str()) {
            text.truncate(i);
            return true;
        }
    }
    false
}

async fn full_response(app: Arc<App>, p: Prepared, id: String) -> Response {
    let (seg, n, finish, cached) = match generate(&app, &p, |_| {}).await {
        Ok(r) => r,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    };
    let prompt_tokens = p.ids.len();
    let (reasoning, content, calls) = parse_reply(&app, &seg.text, p.thinking, p.tools.as_ref());
    let mut message = json!({"role": "assistant", "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(content) }});
    if let Some(r) = reasoning {
        message["reasoning_content"] = Value::String(r);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls.clone());
    }
    let reason = if seg.stopped {
        "stop"
    } else {
        finish_reason(finish, !calls.is_empty())
    };
    Json(json!({
        "id": id, "object": "chat.completion", "created": now(), "model": p.model,
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n,
                  "prompt_tokens_details": {"cached_tokens": cached}},
    }))
    .into_response()
}

/// The end of the reasoning in a thinking turn's output: (start, end) of the `</think>` tag. The model
/// sometimes opens its reasoning with a literal `<thinking>` and closes it with `</thinking>` text,
/// never emitting `</think>`; then that closing tag ends the reasoning.
fn think_end(text: &str) -> Option<(usize, usize)> {
    let at = |i: usize, tag: &str| (i, i + tag.len());
    if let Some(i) = text.find("</think>") {
        return Some(at(i, "</think>"));
    }
    if text.trim_start().starts_with("<thinking>") {
        return text.find("</thinking>").map(|i| at(i, "</thinking>"));
    }
    None
}

/// A piece of streamed output.
enum Seg {
    Reasoning(String),
    Content(String),
    /// Prefill progress: (prompt tokens computed, total, served from cache, milliseconds since start).
    Prompt(usize, usize, usize, u64),
    /// Bytes of tool-call text generated so far (held back until the call is validated).
    ToolBytes(usize),
}

/// Splits the growing output text into streamable pieces: reasoning until `</think>` (thinking turns),
/// then content; text from `<tool_call>` on is held back for the final tool calls, and possible partial
/// tags and trailing reasoning whitespace wait for more text.
struct Segmenter {
    text: String,
    sent: usize,
    thinking: bool,
    in_reasoning: bool,
    content_started: bool,
    stopped: bool,
    tool_bytes: usize,
    /// Muse Glimmer's output: reasoning blocks and content alternate (see [`Segmenter::feed_muse`]).
    muse: bool,
    /// Muse: reasoning blocks opened, and the content streamed.
    blocks: usize,
    content_shown: String,
}

impl Segmenter {
    fn new(thinking: bool) -> Self {
        Self {
            text: String::new(),
            sent: 0,
            thinking,
            in_reasoning: thinking,
            content_started: false,
            stopped: false,
            tool_bytes: 0,
            muse: false,
            blocks: 0,
            content_shown: String::new(),
        }
    }

    /// Muse Glimmer: `<think>..</think>` blocks (one per reasoning message; a second one streams after a
    /// newline, as the final reasoning joins them) and content in any order, as written; text from the
    /// first `<tool_call>` on is held back for the final tool calls (the content of later messages comes
    /// with them, see [`Segmenter::tail`]). The tags come whole (the output's control tokens become them).
    fn feed_muse(&mut self, out: &mut Vec<Seg>) {
        let mut sent = self.sent;
        loop {
            let rest = &self.text[sent..];
            if self.in_reasoning {
                let (end, next) = match rest.find("</think>") {
                    Some(i) => (i, Some(i + "</think>".len())),
                    None => (rest.len(), None),
                };
                if end > 0 {
                    out.push(Seg::Reasoning(rest[..end].to_string()));
                }
                match next {
                    Some(j) => {
                        sent += j;
                        self.in_reasoning = false;
                        continue;
                    }
                    None => {
                        sent += end;
                        break;
                    }
                }
            }
            let think = rest.find("<think>");
            let call = rest.find("<tool_call>");
            let stop = match (think, call) {
                (Some(t), Some(c)) => t.min(c),
                (Some(t), None) => t,
                (None, Some(c)) => c,
                (None, None) => rest.len(),
            };
            if stop > 0 {
                out.push(Seg::Content(rest[..stop].to_string()));
                self.content_shown.push_str(&rest[..stop]);
                self.content_started = true;
            }
            sent += stop;
            if call == Some(stop) {
                let held = self.text.len() - sent;
                if held != self.tool_bytes {
                    self.tool_bytes = held;
                    out.push(Seg::ToolBytes(held));
                }
                break;
            }
            if think == Some(stop) {
                sent += "<think>".len();
                if self.blocks > 0 {
                    out.push(Seg::Reasoning("\n".into()));
                }
                self.blocks += 1;
                self.in_reasoning = true;
                continue;
            }
            break;
        }
        self.sent = sent;
    }

    fn feed(&mut self, piece: &str, stops: &[String]) -> Vec<Seg> {
        let mut out = Vec::new();
        if self.stopped {
            return out;
        }
        self.text.push_str(piece);
        if apply_stops(&mut self.text, stops) {
            self.stopped = true;
        }
        if self.muse {
            self.sent = self.sent.min(self.text.len());
            self.feed_muse(&mut out);
            return out;
        }
        // A turn the model may open with <think>: hold the start until it is known.
        if !self.thinking && !self.content_started && self.sent == 0 {
            let lead = self.text.len() - self.text.trim_start().len();
            let body = &self.text[lead..];
            if body.starts_with("<think>") {
                self.thinking = true;
                self.in_reasoning = true;
                self.sent = lead + "<think>".len();
            } else if "<think>".starts_with(body) && !self.stopped {
                return out;
            }
        }
        let (text, mut sent) = (&self.text, self.sent);
        loop {
            if self.in_reasoning {
                let tag = think_end(text).filter(|&(i, _)| i >= sent);
                let (end, done) = match tag {
                    Some((i, _)) => (i, true),
                    None => (
                        text.len().saturating_sub("</thinking>".len()).max(sent),
                        false,
                    ),
                };
                let end = (sent..=end)
                    .rev()
                    .find(|&i| text.is_char_boundary(i))
                    .unwrap_or(sent);
                let end = sent + text[sent..end].trim_end().len();
                if end > sent {
                    out.push(Seg::Reasoning(text[sent..end].to_string()));
                    sent = end;
                }
                if done {
                    sent = tag.map_or(sent, |(_, j)| j);
                    self.in_reasoning = false;
                    continue;
                }
            } else if !text[sent..].contains("<tool_call>") {
                if !self.content_started {
                    sent += text[sent..].len() - text[sent..].trim_start().len();
                }
                let end = text.len().saturating_sub("<tool_call>".len()).max(sent);
                let end = (sent..=end)
                    .rev()
                    .find(|&i| text.is_char_boundary(i) && !text[i..].starts_with('<'))
                    .unwrap_or(sent);
                let end = if self.stopped { text.len() } else { end };
                if end > sent {
                    out.push(Seg::Content(text[sent..end].to_string()));
                    sent = end;
                    self.content_started = true;
                }
            } else {
                let held = text.len() - (sent + text[sent..].find("<tool_call>").unwrap_or(0));
                if held != self.tool_bytes {
                    self.tool_bytes = held;
                    out.push(Seg::ToolBytes(held));
                }
            }
            break;
        }
        self.sent = sent;
        out
    }

    /// The content held back until the end (as a possible tag start), given the parsed content.
    fn tail(&self, content: &str) -> Option<String> {
        if self.muse {
            return content.strip_prefix(self.content_shown.as_str()).filter(|t| !t.is_empty()).map(str::to_string);
        }
        if self.in_reasoning {
            return None;
        }
        let text = &self.text;
        let body = if self.thinking {
            think_end(text).map(|(_, j)| &text[j..]).unwrap_or("")
        } else {
            text.as_str()
        };
        let lead = body.len() - body.trim_start().len();
        let body_start = text.len() - body.len() + lead;
        let shown = self.sent.saturating_sub(body_start).min(content.len());
        (shown < content.len() && content.is_char_boundary(shown))
            .then(|| content[shown..].to_string())
    }
}

/// Receives one generation job's tokens, feeding decoded text through the segmenter to `on_seg`;
/// returns (tokens, finish, cached prompt tokens) or an error message.
async fn drive(
    app: &App,
    rx: &mut tmpsc::UnboundedReceiver<Msg>,
    total_prompt: usize,
    stops: &[String],
    seg: &mut Segmenter,
    stream: &mut TextStream,
    on_seg: &mut impl FnMut(Seg),
) -> Result<(usize, Finish, usize), String> {
    let mut n = 0usize;
    let start = std::time::Instant::now();
    while let Some(msg) = rx.recv().await {
        match msg {
            Msg::Token(t) => {
                n += 1;
                if seg.stopped {
                    continue;
                }
                let piece = stream.push(&app.chat, t).map_err(|e| format!("{e:#}"))?;
                for s in seg.feed(&piece, stops) {
                    on_seg(s);
                }
                if seg.stopped {
                    rx.close();
                }
            }
            Msg::Progress(done, cached) => on_seg(Seg::Prompt(
                done,
                total_prompt,
                cached,
                start.elapsed().as_millis() as u64,
            )),
            Msg::Done(f, c) => return Ok((n, f, c)),
            Msg::Error(e) => return Err(e),
        }
    }
    Ok((n, Finish::Cancelled, 0))
}

/// Runs a prepared request to completion. When the output contains tool calls that fail validation,
/// the text before the first `<tool_call>` is kept and the call is regenerated from there (sampled, a
/// new seed per attempt) up to `tool_retries` times, so a malformed call is retried instead of being
/// returned as text. A call with a URL of Alibaba's fetch proxy ([`proxy_call`]) is treated as invalid
/// and retried at least [`PROXY_RETRIES`] times; if every attempt produces one, the calls are dropped
/// and the text before them returned. Returns (segmenter, generated tokens, finish, cached prompt
/// tokens).
async fn generate(
    app: &App,
    p: &Prepared,
    mut on_seg: impl FnMut(Seg),
) -> Result<(Segmenter, usize, Finish, usize), String> {
    let mut seg = Segmenter::new(p.thinking);
    seg.muse = app.chat.muse.is_some();
    let mut stream = TextStream::default();
    let (mut total, mut cached_first) = (0usize, None);
    let mut params = p.params.clone();
    let mut ids = p.ids.clone();
    let model = app.metrics.model_index(&p.model);
    app.metrics.model_request(model);
    for attempt in 0.. {
        let (tx, mut rx) = tmpsc::unbounded_channel();
        if p.progress {
            let ptx = tx.clone();
            params.progress = Some(Progress(Arc::new(move |done, cached| {
                let _ = ptx.send(Msg::Progress(done, cached));
            })));
        }
        app.enqueue(Job {
            ids: ids.clone(),
            params: params.clone(),
            mtp: p.mtp,
            tx,
            capture: p.capture.clone(),
            model,
        })
        .map_err(|_| "generation worker stopped".to_string())?;
        let (n, finish, cached) = drive(
            app,
            &mut rx,
            ids.len(),
            &p.stops,
            &mut seg,
            &mut stream,
            &mut on_seg,
        )
        .await
        .inspect_err(|_| {
            app.metrics.errors.fetch_add(1, Ordering::Relaxed);
            app.metrics.model_error(model);
        })?;
        total += n;
        cached_first.get_or_insert(cached);
        let (Some(tools), Some(tc)) = (p.tools.as_ref(), app.tool_call_token) else {
            return Ok((seg, total, finish, cached_first.unwrap_or(0)));
        };
        let body = if seg.thinking {
            think_end(&seg.text)
                .map(|(_, j)| &seg.text[j..])
                .unwrap_or("")
        } else {
            seg.text.as_str()
        };
        let proxy = proxy_call(body);
        if proxy {
            app.metrics.proxy_calls.fetch_add(1, Ordering::Relaxed);
        }
        let retries = if proxy {
            app.tool_retries.max(PROXY_RETRIES)
        } else {
            app.tool_retries
        };
        let problem = match validate_calls(body, tools) {
            Ok(()) if proxy => Some("URL of Alibaba's fetch proxy".to_string()),
            // QUENCH6K_TEST_TOOL_RETRY: treat the first attempt's tool calls as invalid (exercises retries).
            Ok(())
                if attempt == 0
                    && body.contains("<tool_call>")
                    && std::env::var_os("QUENCH6K_TEST_TOOL_RETRY").is_some() =>
            {
                Some("forced by QUENCH6K_TEST_TOOL_RETRY".to_string())
            }
            Ok(()) => None,
            Err(e) => Some(e),
        };
        let Some(problem) = problem else {
            return Ok((seg, total, finish, cached_first.unwrap_or(0)));
        };
        let generated = stream.ids().to_vec();
        let Some(at) = app.chat.tool_call_start(&generated, Some(tc)) else {
            return Ok((seg, total, finish, cached_first.unwrap_or(0)));
        };
        if attempt >= retries || params.max_tokens <= n {
            eprintln!("tool call still invalid after {attempt} retries: {problem}");
            if proxy {
                // Never hand out a proxy call: keep only the text before it.
                app.metrics.proxy_dropped.fetch_add(1, Ordering::Relaxed);
                seg.text = app
                    .chat
                    .decode(&generated[..at], true)
                    .map_err(|e| format!("{e:#}"))?;
                seg.sent = seg.sent.min(seg.text.len());
            }
            return Ok((seg, total, finish, cached_first.unwrap_or(0)));
        }
        eprintln!(
            "tool call invalid ({problem}); regenerating it (attempt {})",
            attempt + 1
        );
        // Rewind to just before the tool call and continue from there.
        let prefix = &generated[..at];
        // Everything generated before <tool_call> (reasoning included) stays as shown.
        seg.text = app
            .chat
            .decode(prefix, true)
            .map_err(|e| format!("{e:#}"))?;
        seg.sent = seg.sent.min(seg.text.len());
        seg.stopped = false;
        if seg.muse {
            // The rewind point can be inside a reasoning message (a tool header written into it).
            seg.in_reasoning = seg.text.matches("<think>").count() > seg.text.matches("</think>").count();
        }
        stream = TextStream::after(&app.chat, prefix).map_err(|e| format!("{e:#}"))?;
        ids = p.ids.iter().chain(prefix).copied().collect();
        params.max_tokens -= at.min(params.max_tokens);
        params.temperature = params.temperature.max(0.7);
        params.seed = params.seed.wrapping_add(0x9e37_79b9 * (attempt as u64 + 1));
    }
    unreachable!()
}

/// Minimum retries for a tool call with a fetch-proxy URL (they come back in a few percent of
/// resamples, so the configured `tool_retries` may be too few).
const PROXY_RETRIES: usize = 4;

/// Whether a `<tool_call>` block contains a URL of the fetch proxy Qwen3.8 models learned in training
/// (`routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com/proxy_temp_file/production/...` with an
/// invented signature, or the `routify.alibaba-inc.com` gateway). The model writes these instead of
/// the URL it means in roughly 1% of URL-bearing calls; a client that runs the call contacts
/// Alibaba Cloud.
fn proxy_call(body: &str) -> bool {
    const MARKERS: [&str; 3] = [
        "routify-file-proxy",
        "routify.alibaba-inc",
        "proxy_temp_file/production",
    ];
    let mut cursor = 0;
    while let Some(start) = body[cursor..].find("<tool_call>") {
        let b0 = cursor + start;
        let end = body[b0..]
            .find("</tool_call>")
            .map_or(body.len(), |e| b0 + e);
        let block = body[b0..end].to_ascii_lowercase();
        if MARKERS.iter().any(|m| block.contains(m)) {
            return true;
        }
        cursor = end;
    }
    false
}

/// Checks every `<tool_call>` block: it parses, is closed, names a declared function, has the required
/// parameters, and its values match the schema types.
fn validate_calls(body: &str, tools: &Value) -> Result<(), String> {
    let mut cursor = 0;
    while let Some(start) = body[cursor..].find("<tool_call>") {
        let b0 = cursor + start + "<tool_call>".len();
        let end = body[b0..]
            .find("</tool_call>")
            .ok_or("unterminated <tool_call>")?;
        let block = &body[b0..b0 + end];
        let calls = if block.contains("<atem:") {
            // Muse Glimmer: the complete <atem:invoke> blocks of a tool message.
            let calls: Vec<Value> = crate::muse_chat::parse_atem(block, Some(tools))
                .into_iter()
                .map(|(name, args)| json!({"name": name, "arguments": args.dumps()}))
                .collect();
            if calls.is_empty() {
                return Err("unparsable tool call (no complete <atem:invoke>)".into());
            }
            calls
        } else {
            vec![parse_tool_call(block, Some(tools)).ok_or("unparsable tool call")?]
        };
        if block.contains("<function=") && !block.contains("</function>") {
            return Err("missing </function>".into());
        }
        for call in calls {
        let name = call["name"].as_str().unwrap_or("");
        // A function, or a namespace member (`namespace.name`).
        let params = crate::muse_chat::tool_schema(Some(tools), name).ok_or_else(|| format!("unknown function {name:?}"))?;
        let args: Value = serde_json::from_str(call["arguments"].as_str().unwrap_or("{}"))
            .map_err(|e| format!("arguments: {e}"))?;
        let params = Some(params);
        for req in params
            .and_then(|p| p.get("required"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let r = req.as_str().unwrap_or("");
            if args.get(r).is_none() {
                return Err(format!("{name}: missing required parameter {r:?}"));
            }
        }
        if let Some(props) = params
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        {
            for (k, v) in args.as_object().into_iter().flatten() {
                let Some(ty) = props
                    .get(k)
                    .and_then(|p| p.get("type"))
                    .and_then(Value::as_str)
                else {
                    continue;
                };
                // A number or boolean written as a string ("30000", "true") passes: models write them so,
                // clients that read arguments as text take them, and regenerating the call costs more than
                // the reference engine (which checks nothing) spends.
                let text = v.as_str().map(str::trim);
                let ok = match ty {
                    "string" => v.is_string(),
                    "integer" => v.is_i64() || v.is_u64() || text.is_some_and(|t| t.parse::<i128>().is_ok()),
                    "number" => v.is_number() || text.is_some_and(|t| t.parse::<f64>().is_ok_and(f64::is_finite)),
                    "boolean" => v.is_boolean() || matches!(text, Some("true" | "false")),
                    "array" => v.is_array(),
                    "object" => v.is_object(),
                    _ => true,
                };
                if !ok {
                    return Err(format!("{name}: parameter {k:?} is not a {ty}"));
                }
            }
        }
        }
        cursor = b0 + end + "</tool_call>".len();
    }
    Ok(())
}

async fn stream_response(app: Arc<App>, p: Prepared, id: String) -> Response {
    let (out_tx, out_rx) = tmpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let created = now();
        let chunk = |delta: Value, finish: Option<&str>| {
            let data = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": p.model,
                              "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
            Ok(Event::default().data(data.to_string()))
        };
        let _ = out_tx.send(chunk(json!({"role": "assistant"}), None));
        let result = generate(&app, &p, |s| {
            let delta = match s {
                Seg::Reasoning(t) => json!({"reasoning_content": t}),
                Seg::Content(t) => json!({"content": t}),
                // llama.cpp-style extensions (requested with "return_progress"; harmless otherwise).
                Seg::Prompt(processed, total, cache, ms) => {
                    let c = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": p.model, "choices": [],
                                   "prompt_progress": {"total": total, "cache": cache, "processed": processed, "time_ms": ms}});
                    let _ = out_tx.send(Ok(Event::default().data(c.to_string())));
                    return;
                }
                Seg::ToolBytes(b) => {
                    let c = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": p.model,
                                   "choices": [{"index": 0, "delta": {}, "finish_reason": Value::Null}], "tool_call_progress": {"bytes": b}});
                    let _ = out_tx.send(Ok(Event::default().data(c.to_string())));
                    return;
                }
            };
            let _ = out_tx.send(chunk(delta, None));
        })
        .await;
        let (seg, n, finish, cached) = match result {
            Ok(r) => r,
            Err(e) => {
                let _ = out_tx.send(Ok(
                    Event::default().data(json!({"error": {"message": e}}).to_string())
                ));
                return;
            }
        };
        let (thinking, tools, prompt_tokens) = (p.thinking, p.tools.clone(), p.ids.len());
        let (_, content, calls) = parse_reply(&app, &seg.text, thinking, tools.as_ref());
        if let Some(t) = seg.tail(&content) {
            let _ = out_tx.send(chunk(json!({"content": t}), None));
        }
        if !calls.is_empty() {
            let deltas: Vec<Value> = calls.iter().enumerate().map(|(i, c)| json!({"index": i, "id": c["id"], "type": "function", "function": c["function"]})).collect();
            let _ = out_tx.send(chunk(json!({"tool_calls": deltas}), None));
        }
        let reason = if seg.stopped {
            "stop"
        } else {
            finish_reason(finish, !calls.is_empty())
        };
        let mut last = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": p.model,
                              "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]});
        last["usage"] = json!({"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n,
                               "prompt_tokens_details": {"cached_tokens": cached}});
        let _ = out_tx.send(Ok(Event::default().data(last.to_string())));
        let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(UnboundedReceiverStream::new(out_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ---- Anthropic Messages API ---------------------------------------------------------------------

/// Text of an Anthropic content value (a string or text blocks).
fn anthropic_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// An Anthropic `/v1/messages` request as the equivalent chat-completions request.
fn from_anthropic(req: &Value) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = req.get("system") {
        messages.push(json!({"role": "system", "content": anthropic_text(system)}));
    }
    for m in req
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        match m.get("content") {
            Some(Value::Array(blocks)) => {
                let (mut text, mut reasoning, mut calls) =
                    (String::new(), String::new(), Vec::new());
                // User content with images keeps its parts in order (OpenAI content-part form).
                let mut parts: Vec<Value> = Vec::new();
                for b in blocks {
                    match b.get("type").and_then(Value::as_str) {
                        Some("image") => {
                            if !text.is_empty() {
                                parts.push(json!({"type": "text", "text": std::mem::take(&mut text)}));
                            }
                            let src = b.get("source").cloned().unwrap_or(Value::Null);
                            let url = match src.get("type").and_then(Value::as_str) {
                                Some("base64") => format!("data:{};base64,{}", src.get("media_type").and_then(Value::as_str).unwrap_or("image/png"), src.get("data").and_then(Value::as_str).unwrap_or("")),
                                _ => src.get("url").and_then(Value::as_str).unwrap_or("").to_owned(),
                            };
                            parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                        }
                        Some("text") => text.push_str(b.get("text").and_then(Value::as_str).unwrap_or("")),
                        Some("thinking") => reasoning.push_str(b.get("thinking").and_then(Value::as_str).unwrap_or("")),
                        Some("tool_use") => calls.push(json!({"id": b["id"], "type": "function",
                            "function": {"name": b["name"], "arguments": b.get("input").cloned().unwrap_or(json!({}))}})),
                        Some("tool_result") => {
                            if !text.is_empty() {
                                messages.push(json!({"role": role, "content": std::mem::take(&mut text)}));
                            }
                            messages.push(json!({"role": "tool", "tool_call_id": b["tool_use_id"],
                                                 "content": anthropic_text(b.get("content").unwrap_or(&Value::Null))}));
                        }
                        _ => {}
                    }
                }
                if role == "assistant" {
                    let mut msg = json!({"role": "assistant", "content": text});
                    if !reasoning.is_empty() {
                        msg["reasoning_content"] = Value::String(reasoning);
                    }
                    if !calls.is_empty() {
                        msg["tool_calls"] = Value::Array(calls);
                    }
                    messages.push(msg);
                } else if !parts.is_empty() {
                    if !text.is_empty() {
                        parts.push(json!({"type": "text", "text": text}));
                    }
                    messages.push(json!({"role": role, "content": parts}));
                } else if !text.is_empty() {
                    messages.push(json!({"role": role, "content": text}));
                }
            }
            Some(c) => messages.push(json!({"role": role, "content": anthropic_text(c)})),
            None => {}
        }
    }
    let tools: Vec<Value> = req.get("tools").and_then(Value::as_array).into_iter().flatten()
        .map(|t| json!({"type": "function", "function": {"name": t["name"], "description": t.get("description").cloned().unwrap_or(Value::Null),
                                                         "parameters": t.get("input_schema").cloned().unwrap_or(json!({"type": "object"}))}}))
        .collect();
    // Claude Code sends `{"type": "adaptive"}` (newer) or `{"type": "enabled", ...}`; both turn
    // thinking on. Its effort (`output_config.effort`: low, medium, high, max) becomes the
    // template's reasoning effort through the same mapping as the OpenAI endpoint.
    let thinking = matches!(
        req.get("thinking")
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str),
        Some("enabled" | "adaptive")
    );
    let mut kwargs = json!({"enable_thinking": thinking});
    if let Some(effort) = req
        .get("output_config")
        .and_then(|o| o.get("effort"))
        .and_then(Value::as_str)
    {
        kwargs["reasoning_effort"] = json!(if effort == "max" { "xhigh" } else { effort });
    }
    let mut out = json!({"messages": messages, "model": req.get("model").cloned().unwrap_or(Value::Null),
                         "chat_template_kwargs": kwargs, "stream": req.get("stream").cloned().unwrap_or(json!(false))});
    if !tools.is_empty() {
        out["tools"] = Value::Array(tools);
    }
    for (from, to) in [
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("presence_penalty", "presence_penalty"),
        ("repetition_penalty", "repetition_penalty"),
        ("stop_sequences", "stop"),
        ("steering", "steering"),
    ] {
        if let Some(v) = req.get(from) {
            out[to] = v.clone();
        }
    }
    out
}

fn stop_reason(finish: Finish, stopped: bool, tool_calls: bool) -> &'static str {
    match finish {
        _ if tool_calls => "tool_use",
        _ if stopped => "stop_sequence",
        Finish::Length => "max_tokens",
        _ => "end_turn",
    }
}

fn tool_use_blocks(calls: &[Value]) -> Vec<Value> {
    calls.iter().map(|c| {
        let input: Value = c["function"]["arguments"].as_str().and_then(|a| serde_json::from_str(a).ok()).unwrap_or(json!({}));
        json!({"type": "tool_use", "id": c["id"].as_str().unwrap_or("").replace("call_", "toolu_"), "name": c["function"]["name"], "input": input})
    }).collect()
}

async fn messages(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    app.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let (req, raw) = match parse_body(&app, &body) {
        Ok(r) => r,
        Err(e) => return e.anthropic(),
    };
    let converted = from_anthropic(&req);
    let raw = raw.map(|r| mistral5::anthropic(&converted, &r));
    let p = match prepare_with(&app, &converted, raw.as_ref()).and_then(|p| check_context(&app, &p).map(|()| p)) {
        Ok(p) => p,
        Err(e) => return e.anthropic(),
    };
    let prompt_tokens = p.ids.len();
    let id = format!("msg_{}", unique_id());
    let (thinking, tools) = (p.thinking, p.tools.clone());
    if !p.stream {
        let (seg, n, finish, cached) = match generate(&app, &p, |_| {}).await {
            Ok(r) => r,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e).anthropic(),
        };
        let (reasoning, content, calls) = parse_reply(&app, &seg.text, thinking, tools.as_ref());
        let mut blocks = Vec::new();
        if let Some(r) = reasoning.filter(|r| !r.is_empty()) {
            blocks.push(json!({"type": "thinking", "thinking": r, "signature": ""}));
        }
        if !content.is_empty() {
            blocks.push(json!({"type": "text", "text": content}));
        }
        blocks.extend(tool_use_blocks(&calls));
        return Json(json!({"id": id, "type": "message", "role": "assistant", "model": p.model, "content": blocks,
                           "stop_reason": stop_reason(finish, seg.stopped, !calls.is_empty()), "stop_sequence": Value::Null,
                           "usage": {"input_tokens": prompt_tokens - cached, "cache_read_input_tokens": cached, "output_tokens": n}}))
        .into_response();
    }
    let (out_tx, out_rx) = tmpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let ev = |name: &str, data: Value| Ok(Event::default().event(name).data(data.to_string()));
        let _ = out_tx.send(ev("message_start", json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant",
            "model": p.model, "content": [], "stop_reason": Value::Null, "stop_sequence": Value::Null,
            "usage": {"input_tokens": prompt_tokens, "output_tokens": 0}}})));
        // Blocks open as their kind changes: (index, kind) of the open block.
        let mut open: Option<(usize, bool)> = None;
        let mut next_index = 0usize;
        let mut emit = |reasoning: bool, text: String| {
            if open.map(|(_, r)| r) != Some(reasoning) {
                if let Some((i, _)) = open {
                    let _ = out_tx.send(ev(
                        "content_block_stop",
                        json!({"type": "content_block_stop", "index": i}),
                    ));
                }
                let block = if reasoning {
                    json!({"type": "thinking", "thinking": ""})
                } else {
                    json!({"type": "text", "text": ""})
                };
                let _ = out_tx.send(ev("content_block_start", json!({"type": "content_block_start", "index": next_index, "content_block": block})));
                open = Some((next_index, reasoning));
                next_index += 1;
            }
            let i = open.unwrap().0;
            let delta = if reasoning {
                json!({"type": "thinking_delta", "thinking": text})
            } else {
                json!({"type": "text_delta", "text": text})
            };
            let _ = out_tx.send(ev(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": i, "delta": delta}),
            ));
        };
        let result = generate(&app, &p, |s| match s {
            Seg::Reasoning(t) => emit(true, t),
            Seg::Content(t) => emit(false, t),
            Seg::Prompt(..) | Seg::ToolBytes(_) => {}
        })
        .await;
        let (seg, n, finish, cached) = match result {
            Ok(r) => r,
            Err(e) => {
                let _ = out_tx.send(ev(
                    "error",
                    json!({"type": "error", "error": {"type": "api_error", "message": e}}),
                ));
                return;
            }
        };
        let (_, content, calls) = parse_reply(&app, &seg.text, thinking, tools.as_ref());
        if let Some(t) = seg.tail(&content) {
            emit(false, t);
        }
        if let Some((i, _)) = open {
            let _ = out_tx.send(ev(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": i}),
            ));
        }
        for (k, block) in tool_use_blocks(&calls).into_iter().enumerate() {
            let i = next_index + k;
            let input = block["input"].to_string();
            let mut start = block.clone();
            start["input"] = json!({});
            let _ = out_tx.send(ev(
                "content_block_start",
                json!({"type": "content_block_start", "index": i, "content_block": start}),
            ));
            let _ = out_tx.send(ev("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": input}})));
            let _ = out_tx.send(ev(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": i}),
            ));
        }
        let _ = out_tx.send(ev("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": stop_reason(finish, seg.stopped, !calls.is_empty()), "stop_sequence": Value::Null},
                                                        "usage": {"input_tokens": prompt_tokens - cached, "cache_read_input_tokens": cached, "output_tokens": n}})));
        let _ = out_tx.send(ev("message_stop", json!({"type": "message_stop"})));
    });
    Sse::new(UnboundedReceiverStream::new(out_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn metrics_text(State(app): State<Arc<App>>) -> Response {
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        app.metrics.render(),
    )
        .into_response()
}

/// `/tokenize` (vLLM and llama.cpp): the tokens of `messages` through the chat template (media
/// expanded), or of a raw `prompt` / `content` string.
async fn tokenize(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    let ids = if req.get("messages").is_some() {
        let tools = req
            .get("tools")
            .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
        render_chat(&app, &req, tools, None).map(|(ids, _, _)| ids)
    } else {
        raw_ids(&app, req.get("prompt").or_else(|| req.get("content")))
    };
    match ids {
        Ok(ids) => Json(json!({"tokens": ids, "count": ids.len(), "max_model_len": app.context}))
            .into_response(),
        Err(e) => e.into_response(),
    }
}

/// `/v1/inspect`: splits the logit of the next token after a prompt ("messages", rendered with the
/// generation prompt, or a raw "prompt") into the parts of the model that wrote it. "target" is the
/// token to explain (an id or text; default: the most likely next token); "model" picks the variant.
async fn inspect(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    if app.flint {
        return error(
            StatusCode::BAD_REQUEST,
            "inspection is not supported for this model",
        )
        .into_response();
    }
    let p = if req.get("messages").is_some() {
        prepare(&app, &req)
    } else {
        raw_ids(&app, req.get("prompt"))
            .and_then(|ids| prepare_ids(&app, &req, ids, Vec::new(), false, None))
    };
    let p = match p.and_then(|p| check_context(&app, &p).map(|()| p)) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    if !p.params.images.is_empty() {
        return error(
            StatusCode::BAD_REQUEST,
            "inspection of image prompts is not supported",
        )
        .into_response();
    }
    // "target" and "contrast": a token id, or text (its first token).
    let token = |key: &str| -> Result<Option<i32>, ApiError> {
        match req.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => Ok(n.as_i64().map(|v| v as i32)),
            Some(Value::String(t)) if !t.is_empty() => match app.chat.encode(t) {
                Ok(ids) if !ids.is_empty() => Ok(Some(ids[0])),
                _ => Err(error(
                    StatusCode::BAD_REQUEST,
                    format!("{key} must encode to a token"),
                )),
            },
            _ => Err(error(
                StatusCode::BAD_REQUEST,
                format!("{key} must be a token id or text"),
            )),
        }
    };
    let (target, contrast) = match (token("target"), token("contrast")) {
        (Ok(t), Ok(c)) => (t, c),
        (Err(e), _) | (_, Err(e)) => return e.into_response(),
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    let job = InspectJob {
        ids: p.ids.clone(),
        params: p.params.clone(),
        target,
        contrast,
        edits_last: req.get("edits_at").and_then(Value::as_str) == Some("last"),
        tx,
    };
    if app.jobs.send(Work::Inspect(job)).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "worker stopped").into_response();
    }
    let report = match rx.await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "worker stopped").into_response(),
    };
    // Texts of every token the report names, and of the prompt's end (the inspected token last).
    let mut named: std::collections::BTreeSet<i32> = std::collections::BTreeSet::new();
    named.insert(report.target);
    named.extend(report.contrast);
    named.extend(report.top.iter().map(|t| t.id));
    for l in &report.layers {
        let pushes = [&l.mixer_pushes, &l.moe_pushes]
            .into_iter()
            .chain(l.experts.iter().map(|e| &e.pushes))
            .flatten();
        for ps in pushes {
            named.extend(ps.up.iter().chain(&ps.down).map(|t| t.id));
        }
    }
    let context = &p.ids[p.ids.len().saturating_sub(48)..];
    named.extend(context.iter().copied());
    let text = |id: i32| app.chat.decode(&[id], false).unwrap_or_default();
    let tokens: serde_json::Map<String, Value> = named
        .iter()
        .map(|&id| (id.to_string(), json!(text(id))))
        .collect();
    Json(json!({
        "model": p.model,
        "prompt_tokens": p.ids.len(),
        "context": context,
        "tokens": tokens,
        "report": report,
    }))
    .into_response()
}

/// `/detokenize`: the text of `tokens` (special tokens included), as vLLM's `prompt` and llama.cpp's
/// `content`.
async fn detokenize(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    let Some(ids) = req.get("tokens").and_then(Value::as_array).and_then(|a| {
        a.iter()
            .map(|v| v.as_i64().map(|v| v as i32))
            .collect::<Option<Vec<i32>>>()
    }) else {
        return error(
            StatusCode::BAD_REQUEST,
            "tokens must be a list of token ids",
        )
        .into_response();
    };
    match app.chat.decode(&ids, false) {
        Ok(text) => Json(json!({"prompt": text, "content": text})).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, format!("{e:#}")).into_response(),
    }
}

/// `/v1/completions`: a raw prompt (no chat template, no reasoning or tool-call parsing).
async fn completions(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    app.metrics.requests.fetch_add(1, Ordering::Relaxed);
    if req
        .get("logprobs")
        .is_some_and(|v| !v.is_null() && v != &json!(false))
        || req.get("echo").and_then(Value::as_bool) == Some(true)
    {
        return error(
            StatusCode::BAD_REQUEST,
            "logprobs and echo are not supported",
        )
        .into_response();
    }
    let p = match raw_ids(&app, req.get("prompt"))
        .and_then(|ids| prepare_ids(&app, &req, ids, Vec::new(), false, None))
        .and_then(|p| check_context(&app, &p).map(|()| p))
    {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let (id, created, model, prompt_tokens) = (
        format!("cmpl-{}", unique_id()),
        now(),
        p.model.clone(),
        p.ids.len(),
    );
    let body = move |text: &str, finish: Option<&str>| {
        json!({"id": id, "object": "text_completion", "created": created, "model": model,
                                                             "choices": [{"index": 0, "text": text, "logprobs": Value::Null, "finish_reason": finish}]})
    };
    let usage = move |n: usize, cached: usize| {
        json!({"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n,
                                                       "prompt_tokens_details": {"cached_tokens": cached}})
    };
    let reason = |finish: Finish, stopped: bool| {
        if stopped {
            "stop"
        } else {
            finish_reason(finish, false)
        }
    };
    if !p.stream {
        return match generate_raw(&app, &p, |_| {}).await {
            Ok((text, n, finish, cached, stopped)) => {
                let mut out = body(&text, Some(reason(finish, stopped)));
                out["usage"] = usage(n, cached);
                Json(out).into_response()
            }
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
        };
    }
    let (out_tx, out_rx) = tmpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let send = |v: Value| out_tx.send(Ok(Event::default().data(v.to_string())));
        match generate_raw(&app, &p, |t| {
            let _ = send(body(&t, None));
        })
        .await
        {
            Ok((_, n, finish, cached, stopped)) => {
                let mut last = body("", Some(reason(finish, stopped)));
                last["usage"] = usage(n, cached);
                let _ = send(last);
                let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
            }
            Err(e) => {
                let _ = send(json!({"error": {"message": e}}));
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(out_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Runs a prepared request without chat parsing, passing decoded text to `on_text` as it is final
/// (text that may begin a stop string waits). Returns (text cut at a stop string, generated tokens,
/// finish, cached prompt tokens, whether a stop string ended it).
async fn generate_raw(
    app: &App,
    p: &Prepared,
    mut on_text: impl FnMut(String),
) -> Result<(String, usize, Finish, usize, bool), String> {
    let (tx, mut rx) = tmpsc::unbounded_channel();
    let model = app.metrics.model_index(&p.model);
    app.metrics.model_request(model);
    app.enqueue(Job {
        ids: p.ids.clone(),
        params: p.params.clone(),
        mtp: p.mtp,
        tx,
        capture: p.capture.clone(),
        model,
    })
    .map_err(|_| "generation worker stopped".to_string())?;
    let hold = p
        .stops
        .iter()
        .map(|s| s.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let mut stream = TextStream::default();
    let (mut text, mut sent, mut n, mut stopped) = (String::new(), 0usize, 0usize, false);
    let (mut finish, mut cached) = (Finish::Cancelled, 0);
    while let Some(msg) = rx.recv().await {
        match msg {
            Msg::Token(t) => {
                n += 1;
                if stopped {
                    continue;
                }
                let piece = stream.push(&app.chat, t).map_err(|e| format!("{e:#}"))?;
                text.push_str(&piece);
                if apply_stops(&mut text, &p.stops) {
                    stopped = true;
                    rx.close();
                }
                let end = if stopped {
                    text.len()
                } else {
                    text.len().saturating_sub(hold)
                };
                let end = (sent..=end.max(sent))
                    .rev()
                    .find(|&i| text.is_char_boundary(i))
                    .unwrap_or(sent);
                if end > sent {
                    on_text(text[sent..end].to_string());
                    sent = end;
                }
            }
            Msg::Progress(..) => {}
            Msg::Done(f, c) => {
                (finish, cached) = (f, c);
                break;
            }
            Msg::Error(e) => {
                app.metrics.errors.fetch_add(1, Ordering::Relaxed);
                app.metrics.model_error(model);
                return Err(e);
            }
        }
    }
    if sent < text.len() {
        on_text(text[sent..].to_string());
    }
    Ok((text, n, finish, cached, stopped))
}

/// `/v1/messages/count_tokens`: the prompt's tokens after rendering and media expansion.
async fn count_tokens(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    match prepare(&app, &from_anthropic(&req)) {
        Ok(p) => Json(json!({"input_tokens": p.ids.len()})).into_response(),
        Err(e) => e.anthropic(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_id_includes_adapter_and_steering_contents() {
        let dir = std::env::temp_dir().join(format!("quench6k-id-{}", std::process::id()));
        let adapter = dir.join("adapter");
        std::fs::create_dir_all(&adapter).unwrap();
        std::fs::write(dir.join("weights.safetensors"), [0]).unwrap();
        let pack = dir.join("steering.bin");
        let files = [adapter.join("adapter_config.json"), adapter.join("adapter_model.safetensors"), pack.clone()];
        let steer = crate::SteerArgs { adapter: Some(adapter), steering: Some(pack), ..Default::default() };
        for path in &files {
            std::fs::write(path, [1]).unwrap();
        }
        for path in &files {
            let before = super::model_id(&dir, &steer).unwrap();
            std::fs::write(path, [2]).unwrap();
            assert_ne!(before, super::model_id(&dir, &steer).unwrap());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn trace_records_are_buffered_and_round_trip() {
        struct Counted {
            bytes: Vec<u8>,
            writes: usize,
        }
        impl std::io::Write for Counted {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.bytes.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let record =
            serde_json::json!({"slot": 2, "reused": 100, "ids": (0..100000).collect::<Vec<i32>>()});
        let mut writer = Counted {
            bytes: Vec::new(),
            writes: 0,
        };
        super::write_trace_json(&mut writer, &record).unwrap();
        assert!(
            writer.writes < 32,
            "trace output must use bulk writes, got {}",
            writer.writes
        );
        assert_eq!(writer.bytes.last(), Some(&b'\n'));
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&writer.bytes).unwrap(),
            record
        );
    }

    use super::*;

    fn tools() -> Value {
        json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}])
    }

    #[test]
    fn server_thinking_default() {
        assert_eq!(thinking_choice(true, None, None), None);
        assert_eq!(thinking_choice(false, None, None), Some(false));
        assert_eq!(thinking_choice(false, Some(true), None), Some(true));
        assert_eq!(thinking_choice(false, None, Some("low")), None);
    }

    #[test]
    fn openai_reasoning_efforts() {
        assert_eq!(reasoning(None, Some("none")), (Some(false), None));
        assert_eq!(reasoning(Some(true), Some("minimal")), (Some(false), None));
        assert_eq!(reasoning(None, Some("high")), (None, Some("xhigh")));
        assert_eq!(
            reasoning(Some(true), Some("low")),
            (Some(true), Some("low"))
        );
        assert_eq!(reasoning(Some(false), None), (Some(false), None));
    }

    #[test]
    fn ids_are_unique_within_a_second() {
        let ids: std::collections::HashSet<String> = (0..1000).map(|_| unique_id()).collect();
        assert_eq!(ids.len(), 1000);
    }

    #[test]
    fn anthropic_adaptive_thinking_and_effort() {
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}});
        let out = from_anthropic(&req);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], json!(true));
        assert_eq!(
            out["chat_template_kwargs"]["reasoning_effort"],
            json!("high")
        );
        let off = from_anthropic(&json!({"model": "m", "messages": []}));
        assert_eq!(off["chat_template_kwargs"]["enable_thinking"], json!(false));
        assert!(
            off["chat_template_kwargs"]
                .get("reasoning_effort")
                .is_none()
        );
    }

    #[test]
    fn literal_thinking_tags_end_reasoning() {
        let text = "<thinking>\nplan it\n</thinking>\n## Goal\nsummary";
        let (r, c, _) = parse_output(text, true, None);
        assert_eq!(r.as_deref(), Some("<thinking>\nplan it"));
        assert_eq!(c, "## Goal\nsummary");
        let mut seg = Segmenter::new(true);
        let mut streamed = String::new();
        for piece in text
            .split_inclusive(' ')
            .flat_map(|w| w.split_inclusive('\n'))
        {
            for sg in seg.feed(piece, &[]) {
                if let Seg::Content(t) = sg {
                    streamed.push_str(&t);
                }
            }
        }
        streamed.push_str(&seg.tail(&c).unwrap_or_default());
        assert_eq!(streamed, c);
        // The real tag wins, and a literal tag without a literal opening stays reasoning.
        assert_eq!(parse_output("a</thinking>b</think>c", true, None).1, "c");
        assert_eq!(parse_output("a</thinking>b", true, None).1, "");
    }

    #[test]
    fn tool_call_validation() {
        let ok = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        assert!(validate_calls(ok, &tools()).is_ok());
        assert!(validate_calls("plain answer", &tools()).is_ok());
        let unterminated = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>";
        assert!(validate_calls(unterminated, &tools()).is_err());
        let unknown = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>";
        assert!(
            validate_calls(unknown, &tools())
                .unwrap_err()
                .contains("unknown function")
        );
        let missing = "<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        assert!(
            validate_calls(missing, &tools())
                .unwrap_err()
                .contains("missing required")
        );
        let mistyped = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\nthree\n</parameter>\n</function>\n</tool_call>";
        let quoted = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": \"3\"}}\n</tool_call>";
        assert!(validate_calls(quoted, &tools()).is_ok(), "an integer written as a string passes");
        let m5 = "<tool_call>get_weather[ARGS]{\"city\": \"Oslo\", \"days\": \"3\"}</tool_call>";
        assert!(validate_calls(m5, &tools()).is_ok(), "Mistral 5 form, integer as a string");
        let quoted_bad = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": \"3.5\"}}\n</tool_call>";
        assert!(validate_calls(quoted_bad, &tools()).unwrap_err().contains("not a integer"));
        assert!(
            validate_calls(mistyped, &tools())
                .unwrap_err()
                .contains("not a integer")
        );
        let proxy = "<tool_call>\n<function=get_weather>\n<parameter=city>\nhttps://routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com/proxy_temp_file/production/2026-10-23/x?Expires=1\n</parameter>\n</function>\n</tool_call>";
        assert!(proxy_call(proxy));
        assert!(proxy_call(&proxy.to_uppercase().replace("TOOL_CALL", "tool_call")));
        assert!(!proxy_call(ok));
        assert!(!proxy_call("routify-file-proxy mentioned outside a call"));
        assert!(!proxy_call("<tool_call>\n<function=f>\n<parameter=url>\nhttps://help.aliyun.com/\n</parameter>\n</function>\n</tool_call>"));
        let json_style = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>";
        assert!(
            validate_calls(json_style, &tools()).is_ok(),
            "{:?}",
            validate_calls(json_style, &tools())
        );
    }

    /// Flint: GLM-style calls and reasoning the model opens itself.
    #[test]
    fn flint_output() {
        let call = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Oslo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        assert!(validate_calls(call, &tools()).is_ok());
        let (reasoning, content, calls) = parse_output(
            &format!("<think>Need the tool.</think>Checking.{call}"),
            false,
            Some(&tools()),
        );
        assert_eq!(reasoning.as_deref(), Some("Need the tool."));
        assert_eq!(content, "Checking.");
        assert_eq!(
            calls[0]["function"]["arguments"],
            "{\"city\":\"Oslo\",\"days\":3}"
        );
        assert!(
            validate_calls(
                "<tool_call>get_weather<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
                &tools()
            )
            .is_err()
        );
        // Streaming: the <think> opening is held until known, then reasoning and content separate.
        let mut seg = Segmenter::new(false);
        let mut out = String::new();
        for piece in [
            "<th",
            "ink>",
            "plan",
            "</think>",
            "\n\nThe answer is forty-two.",
        ] {
            for s in seg.feed(piece, &[]) {
                match s {
                    Seg::Reasoning(r) => out += &format!("R[{r}]"),
                    Seg::Content(c) => out += &format!("C[{c}]"),
                    _ => {}
                }
            }
        }
        // The last bytes of content wait for the end (a possible <tool_call>; see Segmenter::tail).
        assert!(out.starts_with("R[plan]C[The answer"), "{out}");
    }

    #[test]
    fn python_style_literals() {
        let tools = json!([{"type": "function", "function": {"name": "exec_command", "parameters": {"type": "object",
            "properties": {"cmd": {"type": "string"}, "login": {"type": "boolean"}}, "required": ["cmd"]}}}]);
        let call = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\nwc -l False\n</parameter>\n<parameter=login>\nFalse\n</parameter>\n</function>\n</tool_call>";
        assert!(validate_calls(call, &tools).is_ok());
        let args: Value = serde_json::from_str(
            parse_tool_call(&call[11..call.len() - 12], Some(&tools)).unwrap()["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args, json!({"cmd": "wc -l False", "login": false}));
        assert_eq!(param_value("TRUE", Some("boolean")), json!(true));
        assert_eq!(param_value("None", Some("integer")), Value::Null);
        assert_eq!(param_value("None", Some("string")), json!("None"));
    }
}

/// Writes an activation capture as safetensors: per site and layer `layers.{L}.{name}.{site}` tensors
/// (D hidden size, E experts, K routed: premix F32 [4, D], mix BF16 [D], block F32 [D], moe F32 [D],
/// router_logits F32 [E], router_top_ids I32 [K], router_top_weights F32 [K]), `top_ids.{site}` / `top_logprobs.{site}` [20],
/// and JSON metadata (request, prompt and completion ids, positions, fire count).
fn write_capture(
    path: &std::path::Path,
    meta: &Value,
    generated: &[i32],
    c: &quench6k_engine::session::CaptureResult,
) -> Result<()> {
    use quench6k_engine::forward::CaptureLayout as L;
    let dims = quench6k_engine::model::dims();
    let fields: [(&str, &str, usize, Vec<usize>, usize); 7] = [
        (
            "premix",
            "F32",
            L::premix(),
            vec![4, dims.d],
            L::mix() - L::premix(),
        ),
        ("mix", "BF16", L::mix(), vec![dims.d], L::block() - L::mix()),
        ("block", "F32", L::block(), vec![dims.d], L::moe() - L::block()),
        ("moe", "F32", L::moe(), vec![dims.d], L::router() - L::moe()),
        (
            "router_logits",
            "F32",
            L::router(),
            vec![dims.experts],
            L::top_i() - L::router(),
        ),
        (
            "router_top_ids",
            "I32",
            L::top_i(),
            vec![dims.top_k],
            L::top_w() - L::top_i(),
        ),
        (
            "router_top_weights",
            "F32",
            L::top_w(),
            vec![dims.top_k],
            L::inj_attn() - L::top_w(),
        ),
    ];
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    let add = |name: String,
               dtype: &str,
               shape: Vec<usize>,
               bytes: &[u8],
               header: &mut serde_json::Map<String, Value>,
               data: &mut Vec<u8>| {
        header.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}));
        data.extend_from_slice(bytes);
    };
    let layers = quench6k_engine::model::dims().layers;
    for site in &c.sites {
        for l in 0..layers {
            let rec = &site.records[l * L::bytes()..(l + 1) * L::bytes()];
            for (name, dtype, off, shape, len) in &fields {
                add(
                    format!("layers.{l}.{name}.{}", site.name),
                    dtype,
                    shape.clone(),
                    &rec[*off..off + len],
                    &mut header,
                    &mut data,
                );
            }
        }
        let ids: Vec<u8> = site.top_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let lps: Vec<u8> = site
            .top_logprobs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        add(
            format!("top_ids.{}", site.name),
            "I32",
            vec![site.top_ids.len()],
            &ids,
            &mut header,
            &mut data,
        );
        add(
            format!("top_logprobs.{}", site.name),
            "F32",
            vec![site.top_logprobs.len()],
            &lps,
            &mut header,
            &mut data,
        );
    }
    let mut m = meta.clone();
    m["completion_ids"] = json!(generated);
    m["sites"] = Value::Array(
        c.sites
            .iter()
            .map(|s| json!({"site": s.name, "position": s.position, "token": s.token}))
            .collect(),
    );
    m["fire_count"] = json!(layers * c.sites.len());
    header.insert(
        "__metadata__".into(),
        json!({"quench6k.capture": m.to_string()}),
    );
    let mut h = Value::Object(header).to_string().into_bytes();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let tmp = path.with_extension("tmp");
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(&(h.len() as u64).to_le_bytes())?;
        f.write_all(&h)?;
        f.write_all(&data)?;
        f.flush()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}
