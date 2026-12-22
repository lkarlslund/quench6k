//! `quench6k serve-models`: one endpoint for several models, loaded on demand. Nothing loads at start;
//! `/v1/models` lists every model of the catalog (answered without loading). A request names its model
//! (the body's "model"): when another model is loaded, the server switches only once that model has been
//! idle (no request running) for the settle period; until then the request gets an error (503 with
//! Retry-After), so two clients asking for different models cannot make it load and unload in turns.
//! Reads (GET) never load a model, and do not count as use (an open dashboard does not keep a model
//! from settling).
//!
//! Each model runs as its own `quench6k serve` child process on a local port (ending it frees all of its
//! GPU memory); requests are passed through to it, streams included.
//!
//! The catalog is a JSON file:
//!
//! ```json
//! {"settle_secs": 60,
//!  "models": [
//!    {"args": ["--model", "/models/a", "--name", "a", "--context", "131072", "--kv", "fp8"]},
//!    {"args": ["--model", "/models/b", "--name", "b"], "env": {"QUENCH6K_INK_GUESS": "1"}}
//!  ]}
//! ```
//!
//! `args` are `quench6k serve` arguments without `--listen`; a model's names (its `--name`, plus the
//! adapted or steered name with `--adapter` or `--steering`) and context come from them. A model's server
//! may serve less context than its `--context` (what one sequence fits in device memory): once it has
//! loaded, its `/v1/models` context is listed instead, and remembered across restarts in a state file
//! (`$XDG_STATE_HOME/quench6k/serve-models-contexts.json`), keyed by the entry's args and env.
//!
//! By hand: `POST /v1/load {"model": name}` loads a model without waiting for the settle period (only
//! while no request is running), `POST /v1/unload` stops the loaded one; the loaded model's dashboard
//! has a model picker for both, and `/` shows a status page of its own while no model serves: the
//! load in progress, a failed load, or the picker alone.
//!
//! Loads are followed on `/health` (`load`): a child server writes its progress (phase, model-file
//! bytes read, seconds) to a file named by `QUENCH6K_LOAD_PROGRESS` (serve/progress.rs), which is read
//! here while it starts; the bytes a load read and the seconds it took are remembered per entry (in the
//! state file, next to the contexts) as the next load's estimate. `/usage` lists the usage of every
//! catalog model by name, from each entry's statistics directory (`--stats-dir`).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex as SyncMutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::get;
use serde_json::{Value, json};
use tokio::sync::{Mutex, watch};

pub struct Options {
    pub catalog: PathBuf,
    pub listen: SocketAddr,
    /// Overrides the catalog's settle_secs.
    pub settle: Option<f64>,
}

/// One catalog model: its serve arguments and what they serve.
struct Entry {
    args: Vec<String>,
    env: HashMap<String, String>,
    names: Vec<String>,
    /// The context listed: the catalog's, or (learned) the one its server serves.
    context: AtomicUsize,
    /// What learned contexts are stored under ([`entry_key`]).
    key: String,
    /// Its server's statistics directory (`--stats-dir`, or the default one).
    stats_dir: Option<PathBuf>,
    /// The model-file bytes its last load read and the seconds it took (the next load's estimate).
    last_load: SyncMutex<Option<LoadCost>>,
}

/// What a load read and how long it took, until it served.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
struct LoadCost {
    bytes: u64,
    seconds: f64,
}

/// A model load as `/health` reports it.
struct Load {
    /// When it was asked for.
    asked: Instant,
    /// What it waits for before its server starts (the previous model stopping).
    waiting: Option<String>,
    /// The server's last progress report, once it started.
    progress: Option<Value>,
    /// Seconds from asked to served (or failed), once over.
    took: Option<f64>,
}

/// A request for another model than the loaded one, refused until that has settled.
struct Wanted {
    entry: usize,
    at: Instant,
    why: String,
    retry_after: u64,
}

/// The running (or starting) child.
struct Backend {
    entry: usize,
    child: Option<tokio::process::Child>,
    /// None while loading; Ok(port) when serving; Err when the load failed.
    status: watch::Receiver<Option<std::result::Result<u16, String>>>,
    load: Arc<SyncMutex<Load>>,
}

struct Shared {
    backend: Option<Backend>,
    /// Requests passed to the backend and not finished.
    running: usize,
    /// When the last request to the backend started or ended.
    active: Instant,
    /// The last request refused for a switch (shown on `/health` while it may come again).
    wanted: Option<Wanted>,
    /// The last failed load a request cleared to try again ([`load_report`] with `error`), until the
    /// next load.
    failed: Option<Value>,
}

struct App {
    entries: Vec<Entry>,
    /// Where learned contexts are kept (none without a state directory).
    state: Option<PathBuf>,
    settle: Duration,
    exe: PathBuf,
    started: u64,
    shared: Mutex<Shared>,
    client: hyper_util::client::legacy::Client<hyper_util::client::legacy::connect::HttpConnector, Body>,
}

pub fn run(opts: Options, identity: impl Fn(&[String]) -> Result<(Vec<String>, usize, Option<PathBuf>)>) -> Result<()> {
    let text = std::fs::read_to_string(&opts.catalog).with_context(|| format!("reading {}", opts.catalog.display()))?;
    let cat: Value = serde_json::from_str(&text).with_context(|| format!("parsing {}", opts.catalog.display()))?;
    let settle = opts.settle.or_else(|| cat["settle_secs"].as_f64()).unwrap_or(60.0);
    let mut entries = Vec::new();
    for m in cat["models"].as_array().context("catalog: no \"models\" array")? {
        let args: Vec<String> = m["args"]
            .as_array()
            .context("catalog: a model without \"args\"")?
            .iter()
            .map(|a| a.as_str().map(str::to_string).context("catalog: args must be strings"))
            .collect::<Result<_>>()?;
        if args.iter().any(|a| a == "--listen" || a.starts_with("--listen=")) {
            bail!("catalog: --listen is chosen by serve-models");
        }
        let env = m["env"]
            .as_object()
            .map(|o| o.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string()))).collect())
            .unwrap_or_default();
        let (names, context, stats_dir) = identity(&args)?;
        let key = entry_key(&args, &env);
        // The server's default: what it finds in its environment (the entry's over serve-models').
        let var = |k: &str| env.get(k).map(Into::into).or_else(|| std::env::var_os(k));
        let stats_dir = stats_dir.or_else(|| default_stats_dir(var("XDG_STATE_HOME"), var("HOME")));
        entries.push(Entry {
            args,
            env,
            names,
            context: AtomicUsize::new(context),
            key,
            stats_dir,
            last_load: SyncMutex::new(None),
        });
    }
    let state = state_file(std::env::var_os("XDG_STATE_HOME"), std::env::var_os("HOME"));
    if let Some(path) = &state {
        apply_learned(&entries, &read_learned(path));
        let loads = read_loads(path);
        for e in &entries {
            *e.last_load.lock().unwrap() = loads.get(&e.key).copied();
        }
    }
    let mut seen = std::collections::HashSet::new();
    for n in entries.iter().flat_map(|e| &e.names) {
        if !seen.insert(n.clone()) {
            bail!("catalog: model name {n} appears twice");
        }
    }
    for e in &entries {
        println!("model {} (context {})", e.names.join(", "), e.context.load(Ordering::Relaxed));
    }
    let app = Arc::new(App {
        entries,
        state,
        settle: Duration::from_secs_f64(settle),
        exe: std::env::current_exe()?,
        started: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        shared: Mutex::new(Shared { backend: None, running: 0, active: Instant::now(), wanted: None, failed: None }),
        client: hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
            .build(hyper_util::client::legacy::connect::HttpConnector::new()),
    });
    let router = Router::new()
        .route("/health", get(health))
        .route("/usage", get(usage))
        .route("/v1/models", get(models))
        .route("/v1/models/{*id}", get(model))
        .route("/v1/unload", axum::routing::post(unload))
        .route("/v1/load", axum::routing::post(load))
        .fallback(pass)
        .layer(axum::extract::DefaultBodyLimit::max(512 << 20))
        .with_state(app.clone());
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(opts.listen).await?;
        println!("serving {} models on http://{} (switching after {settle} s idle)", app.entries.len(), opts.listen);
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        let mut sh = app.shared.lock().await;
        if let Some(b) = sh.backend.take() {
            stop(b).await;
        }
        println!("stopped");
        Ok(())
    })
}

fn model_object(app: &App, e: &Entry, name: &str, loaded: bool) -> Value {
    let context = e.context.load(Ordering::Relaxed);
    json!({"id": name, "object": "model", "created": app.started, "owned_by": "quench6k",
           "max_model_len": context, "context_length": context, "loaded": loaded})
}

/// The learned-context state file: `$XDG_STATE_HOME/quench6k/serve-models-contexts.json`, or under
/// `~/.local/state` without (or with a relative) `XDG_STATE_HOME`.
fn state_file(xdg_state_home: Option<std::ffi::OsString>, home: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let base = xdg_state_home
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| home.filter(|h| !h.is_empty()).map(|h| PathBuf::from(h).join(".local/state")))?;
    Some(base.join("quench6k").join("serve-models-contexts.json"))
}

/// Lists the learned contexts of the entries that have one (never more than the catalog's).
fn apply_learned(entries: &[Entry], learned: &HashMap<String, usize>) {
    for e in entries {
        if let Some(&c) = learned.get(&e.key) {
            e.context.fetch_min(c, Ordering::Relaxed);
        }
    }
}

/// A catalog entry's identity for learned contexts: its args and env (a changed entry learns again).
fn entry_key(args: &[String], env: &HashMap<String, String>) -> String {
    let mut env: Vec<_> = env.iter().collect();
    env.sort();
    json!({"args": args, "env": env}).to_string()
}

/// The state file's object (empty when the file is missing or unreadable).
fn read_state(path: &FsPath) -> serde_json::Map<String, Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|v| match v {
            Value::Object(o) => Some(o),
            _ => None,
        })
        .unwrap_or_default()
}

/// Sets `section.key` in the state file (everything else kept), replacing the file atomically.
fn write_state(path: &FsPath, section: &str, key: &str, value: Value) -> Result<()> {
    let mut state = read_state(path);
    if !state.get(section).is_some_and(Value::is_object) {
        state.insert(section.to_string(), json!({}));
    }
    let map = state[section].as_object_mut().expect("an object");
    if map.get(key) == Some(&value) {
        return Ok(());
    }
    map.insert(key.to_string(), value);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&state)? + "\n").with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))?;
    Ok(())
}

/// Learned contexts by entry key (empty when the file is missing or unreadable).
fn read_learned(path: &FsPath) -> HashMap<String, usize> {
    read_state(path)
        .get("contexts")
        .and_then(Value::as_object)
        .map(|o| o.iter().filter_map(|(k, c)| Some((k.clone(), c.as_u64()? as usize))).collect())
        .unwrap_or_default()
}

/// Stores a learned context (the file's other entries kept), replacing the file atomically.
fn write_learned(path: &FsPath, key: &str, context: usize) -> Result<()> {
    write_state(path, "contexts", key, json!(context))
}

/// The last load of each entry by key.
fn read_loads(path: &FsPath) -> HashMap<String, LoadCost> {
    read_state(path)
        .get("loads")
        .and_then(Value::as_object)
        .map(|o| o.iter().filter_map(|(k, c)| Some((k.clone(), serde_json::from_value(c.clone()).ok()?))).collect())
        .unwrap_or_default()
}

/// A server's default statistics directory (serve/dashboard/archive.rs: `$XDG_STATE_HOME/quench6k/stats`,
/// else under `~/.local/state`).
fn default_stats_dir(xdg_state_home: Option<std::ffi::OsString>, home: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let root = xdg_state_home.map(PathBuf::from).or_else(|| home.map(|h| PathBuf::from(h).join(".local/state")))?;
    Some(root.join("quench6k/stats"))
}

/// The context a loaded model's server serves (its `/v1/models`).
async fn served_context(app: &App, port: u16) -> Result<usize> {
    let req = axum::http::Request::get(format!("http://127.0.0.1:{port}/v1/models")).body(Body::empty())?;
    let resp = app.client.request(req).await?;
    anyhow::ensure!(resp.status().is_success(), "/v1/models: HTTP {}", resp.status());
    let body = axum::body::to_bytes(Body::new(resp.into_body()), 1 << 20).await?;
    let v: Value = serde_json::from_slice(&body)?;
    v["data"][0]["max_model_len"].as_u64().map(|c| c as usize).context("/v1/models: no max_model_len")
}

/// Lists (and stores) the context entry `i`'s server serves, once it has loaded.
async fn learn_context(app: &App, i: usize, port: u16) {
    let e = &app.entries[i];
    let served = match served_context(app, port).await {
        Ok(c) => c,
        Err(err) => {
            eprintln!("{}: reading its context: {err:#}", e.names[0]);
            return;
        }
    };
    let before = e.context.swap(served, Ordering::Relaxed);
    if served != before {
        println!("model {} serves context {served} (listed {before} before)", e.names[0]);
    }
    if let Some(path) = &app.state
        && let Err(err) = write_learned(path, &e.key, served)
    {
        eprintln!("storing the learned context of {}: {err:#}", e.names[0]);
    }
}

async fn loaded_entry(app: &App) -> Option<usize> {
    let sh = app.shared.lock().await;
    sh.backend.as_ref().filter(|b| matches!(*b.status.borrow(), Some(Ok(_)))).map(|b| b.entry)
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let loaded = loaded_entry(&app).await;
    let data: Vec<Value> = app
        .entries
        .iter()
        .enumerate()
        .flat_map(|(i, e)| e.names.iter().map(move |n| (i, e, n)))
        .map(|(i, e, n)| model_object(&app, e, n, loaded == Some(i)))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn model(State(app): State<Arc<App>>, Path(id): Path<String>) -> Response {
    let loaded = loaded_entry(&app).await;
    match find(&app, &id) {
        Some(i) => Json(model_object(&app, &app.entries[i], &id, loaded == Some(i))).into_response(),
        None => error(StatusCode::NOT_FOUND, Some("model_not_found"), format!("model '{id}' not found"), false),
    }
}

/// GET /health: the loaded (or loading) model and its state, the running requests, and the catalog's
/// models (each entry's first name: what the dashboard's model picker offers). `load` follows the
/// backend's load ([`load_report`]); `switch` is a request for another model refused within the last
/// retry period, waiting for the loaded one to settle.
async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    let sh = app.shared.lock().await;
    let (model, state, failure) = match &sh.backend {
        None => (Value::Null, "unloaded", Value::Null),
        Some(b) => {
            let (state, failure) = match &*b.status.borrow() {
                None => ("loading", Value::Null),
                Some(Ok(_)) => ("loaded", Value::Null),
                Some(Err(e)) => ("failed", json!(e)),
            };
            (json!(app.entries[b.entry].names[0]), state, failure)
        }
    };
    // With the backend cleared after a failed load, the failure is still reported.
    let load = sh.backend.as_ref().map_or_else(|| sh.failed.clone().unwrap_or(Value::Null), |b| load_report(&app, b));
    let switch = match (&sh.wanted, &sh.backend) {
        (Some(w), Some(b)) if w.entry != b.entry && w.at.elapsed() < Duration::from_secs(w.retry_after + 15) => {
            let waited = w.at.elapsed().as_secs();
            json!({"model": app.entries[w.entry].names[0], "waiting_for": app.entries[b.entry].names[0],
                   "why": w.why, "retry_after": w.retry_after.saturating_sub(waited), "settle_secs": app.settle.as_secs_f64()})
        }
        _ => Value::Null,
    };
    let models: Vec<&str> = app.entries.iter().map(|e| e.names[0].as_str()).collect();
    Json(json!({"status": "ok", "model": model, "state": state, "error": failure, "running": sh.running,
                "models": models, "load": load, "switch": switch}))
}

/// A backend's load: `phase` ("waiting" while the previous model stops, "starting" until its server
/// reports, then the server's phases: serve/progress.rs), `waiting` (what for), `elapsed` (seconds since
/// it was asked for; frozen once over), `server_elapsed` and `bytes` (the server's own clock and the
/// model-file bytes it read), `expected_seconds` and `expected_bytes` (the entry's last load, when
/// known), `took` (seconds until it served or failed), and `failed_in` (the server's phase when it
/// failed to start).
fn load_report(app: &App, b: &Backend) -> Value {
    let e = &app.entries[b.entry];
    let cost = *e.last_load.lock().unwrap();
    let l = b.load.lock().unwrap();
    let p = l.progress.as_ref();
    let phase = match (&l.waiting, &*b.status.borrow()) {
        (_, Some(Ok(_))) => "ready",
        (_, Some(Err(_))) => "failed",
        (Some(_), None) => "waiting",
        (None, None) => p.and_then(|p| p["phase"].as_str()).unwrap_or("starting"),
    };
    let tenths = |s: f64| (s * 10.0).round() / 10.0;
    json!({
        "model": e.names[0],
        "phase": phase,
        "server_phase": p.map(|p| p["phase"].clone()),
        "failed_in": p.map(|p| p["failed_in"].clone()),
        "waiting": l.waiting,
        "elapsed": tenths(l.took.unwrap_or_else(|| l.asked.elapsed().as_secs_f64())),
        "server_elapsed": p.map(|p| p["elapsed"].clone()),
        "bytes": p.map(|p| p["bytes"].clone()),
        "expected_seconds": cost.map(|c| tenths(c.seconds)),
        "expected_bytes": cost.map(|c| c.bytes),
        "took": l.took.map(tenths),
    })
}

/// The usage fields of a model name ([`usage`]), as the servers store them.
const USAGE_FIELDS: [&str; 8] =
    ["requests", "generations", "prompt_tokens", "cached_tokens", "generated_tokens", "errors", "busy_ms", "last_used"];

/// GET /usage: the usage of every catalog model by name (requests that named it, their generations'
/// prompt, cached and generated tokens, errors, prefill plus decode time, last use), read from each
/// entry's statistics directory (its server writes it every second while it runs). `entries` has each
/// directory's totals, and what it recorded before usage was recorded by name (`before_by_model`).
async fn usage(State(app): State<Arc<App>>) -> Response {
    let loaded = loaded_entry(&app).await;
    let mut models = Vec::new();
    let mut entries = Vec::new();
    for (i, e) in app.entries.iter().enumerate() {
        let (checkpoint, problem) = match &e.stats_dir {
            None => (Value::Null, Some("no statistics directory".to_string())),
            Some(dir) => match std::fs::read(dir.join("checkpoint.json")) {
                Ok(data) => match serde_json::from_slice::<Value>(&data) {
                    Ok(v) => (v, None),
                    Err(err) => (Value::Null, Some(format!("reading its statistics: {err}"))),
                },
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => (Value::Null, None),
                Err(err) => (Value::Null, Some(format!("reading its statistics: {err}"))),
            },
        };
        for name in &e.names {
            let stored = &checkpoint["models"][name.as_str()];
            let mut m = serde_json::Map::new();
            m.insert("name".into(), json!(name));
            m.insert("loaded".into(), json!(loaded == Some(i)));
            for f in USAGE_FIELDS {
                m.insert(f.into(), json!(stored[f].as_u64().unwrap_or(0)));
            }
            models.push(Value::Object(m));
        }
        entries.push(json!({"names": e.names, "stats_since": checkpoint["since"], "by_model_since": checkpoint["models_since"],
                            "totals": checkpoint["totals"], "before_by_model": checkpoint["before_models"], "error": problem}));
    }
    ([(header::CACHE_CONTROL, "no-store")], Json(json!({"models": models, "entries": entries}))).into_response()
}

/// POST /v1/unload: stops the loaded model once no request is running (not while one is loading).
async fn unload(State(app): State<Arc<App>>) -> Response {
    let mut sh = app.shared.lock().await;
    if let Some(r) = busy(&app, &sh) {
        return with_anthropic(r, false);
    }
    if let Some(b) = sh.backend.take() {
        stop(b).await;
    }
    Json(json!({"status": "unloaded"})).into_response()
}

/// POST /v1/load {"model": name}: loads a model by hand, switching from the loaded one without the
/// settle period, once no request is running. Answers at once (202 while loading); `/health` follows it.
async fn load(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    let Some(name) = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v["model"].as_str().map(str::to_string)) else {
        return error(StatusCode::BAD_REQUEST, None, "the body must be {\"model\": name}".into(), false);
    };
    let Some(want) = find(&app, &name) else {
        return error(StatusCode::NOT_FOUND, Some("model_not_found"), format!("model '{name}' not found"), false);
    };
    let mut sh = app.shared.lock().await;
    if let Some(b) = &sh.backend
        && b.entry == want
    {
        match &*b.status.borrow() {
            Some(Ok(_)) => return Json(json!({"status": "loaded", "model": name})).into_response(),
            None => return (StatusCode::ACCEPTED, Json(json!({"status": "loading", "model": name}))).into_response(),
            Some(Err(_)) => {} // a failed load: try again
        }
    }
    if let Some(r) = busy(&app, &sh) {
        return with_anthropic(r, false);
    }
    begin_load(&app, &mut sh, want);
    (StatusCode::ACCEPTED, Json(json!({"status": "loading", "model": name}))).into_response()
}

/// Why the loaded model cannot be stopped by hand now: requests are running, or a model is loading.
fn busy(app: &App, sh: &Shared) -> Option<Rejection> {
    let b = sh.backend.as_ref()?;
    let current = &app.entries[b.entry].names[0];
    let message = if b.status.borrow().is_none() {
        format!("model {current} is loading; wait until it has loaded")
    } else if sh.running > 0 {
        format!("model {current} is serving {} request(s); retry when they have finished", sh.running)
    } else {
        return None;
    };
    Some(Rejection { status: StatusCode::CONFLICT, code: "model_busy", message, retry_after: None })
}

fn find(app: &App, name: &str) -> Option<usize> {
    app.entries.iter().position(|e| e.names.iter().any(|n| n == name))
}

/// An error response, Anthropic-style for /v1/messages paths.
fn error(status: StatusCode, code: Option<&str>, msg: String, anthropic: bool) -> Response {
    let body = if anthropic {
        let kind = match status {
            StatusCode::NOT_FOUND => "not_found_error",
            StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
            s if s.is_server_error() => "api_error",
            _ => "invalid_request_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": msg}})
    } else {
        let kind = if status.is_server_error() { "server_error" } else { "invalid_request_error" };
        json!({"error": {"message": msg, "type": kind, "code": code}})
    };
    (status, Json(body)).into_response()
}

/// Every other route: requests naming a model go to it (loading it when allowed); the rest go to the
/// loaded model, if any. Reads (GET, HEAD) never load a model: with no model loaded, or another model
/// than the one named (`?model=`) loaded, they get 404, the answer clients expect from a server that
/// does not offer an endpoint (llama.cpp's /props, say) - not an error that makes them give up probing.
async fn pass(State(app): State<Arc<App>>, req: Request) -> Response {
    let anthropic = req.uri().path().starts_with("/v1/messages");
    let (parts, body) = req.into_parts();
    let bytes = match axum::body::to_bytes(body, 512 << 20).await {
        Ok(b) => b,
        Err(e) => return error(StatusCode::BAD_REQUEST, None, format!("reading the request: {e}"), anthropic),
    };
    let named = serde_json::from_slice::<Value>(&bytes).ok().and_then(|v| v["model"].as_str().map(str::to_string));
    if parts.method == Method::GET || parts.method == Method::HEAD {
        let asked = named.or_else(|| {
            axum::extract::Query::<HashMap<String, String>>::try_from_uri(&parts.uri).ok()?.0.remove("model")
        });
        let loaded = loaded_entry(&app).await;
        let serves = match (&asked, loaded) {
            (_, None) => false,
            (None, Some(_)) => true,
            (Some(name), Some(l)) => find(&app, name) == Some(l),
        };
        if !serves {
            if asked.is_none() && parts.uri.path() == "/" && parts.method == Method::GET {
                return picker_page(&app).await;
            }
            let what = asked.map_or_else(|| "no model is loaded".to_string(), |n| format!("'{n}' is not loaded"));
            let msg = format!("{} is answered by a loaded model only, and {what}; model details are at /v1/models", parts.uri.path());
            return error(StatusCode::NOT_FOUND, Some("not_found"), msg, anthropic);
        }
        // Reads are not counted as use: an open dashboard polling /stats must not keep the model from
        // settling (or from being stopped by hand).
        let Some(port) = loaded_port(&app).await else {
            return error(StatusCode::NOT_FOUND, Some("not_found"), "no model is loaded".into(), anthropic);
        };
        return proxy(&app, port, None, parts, bytes, anthropic).await;
    }
    let entry = match &named {
        Some(name) => match find(&app, name) {
            Some(i) => Some(i),
            None => return error(StatusCode::NOT_FOUND, Some("model_not_found"), format!("model '{name}' not found"), anthropic),
        },
        None => None,
    };
    forward(&app, entry, parts, bytes, anthropic).await
}

/// Passes a request to the model of `entry` (the loaded one for `None`), loading it when allowed.
async fn forward(app: &Arc<App>, entry: Option<usize>, parts: axum::http::request::Parts, bytes: axum::body::Bytes, anthropic: bool) -> Response {
    let port = match acquire(app, entry).await {
        Ok(p) => p,
        Err(r) => return with_anthropic(r, anthropic),
    };
    proxy(app, port, Some(Running(app.clone())), parts, bytes, anthropic).await
}

/// The loaded model's port (none while nothing is loaded, or a model loads).
async fn loaded_port(app: &App) -> Option<u16> {
    let sh = app.shared.lock().await;
    sh.backend.as_ref().and_then(|b| b.status.borrow().as_ref().and_then(|s| s.as_ref().ok().copied()))
}

/// Passes a request to the model server on `port`; `guard` (a counted request) ends with the response.
async fn proxy(app: &Arc<App>, port: u16, guard: Option<Running>, parts: axum::http::request::Parts, bytes: axum::body::Bytes, anthropic: bool) -> Response {
    let uri = format!("http://127.0.0.1:{port}{}", parts.uri.path_and_query().map_or("/", |p| p.as_str()));
    let mut out = axum::http::Request::builder().method(parts.method).uri(uri);
    for (k, v) in parts.headers.iter() {
        if k != header::HOST && k != header::CONTENT_LENGTH {
            out = out.header(k, v);
        }
    }
    let out = out.header(header::CONTENT_LENGTH, bytes.len()).body(Body::from(bytes)).expect("request");
    match app.client.request(out).await {
        Ok(resp) => {
            let (parts, body) = resp.into_parts();
            Response::from_parts(parts, Body::new(Tracked { inner: body, _guard: guard }))
        }
        Err(e) => error(StatusCode::BAD_GATEWAY, None, format!("the model's server: {e}"), anthropic),
    }
}

fn with_anthropic(r: Rejection, anthropic: bool) -> Response {
    let mut resp = error(r.status, Some(r.code), r.message, anthropic);
    if let Some(s) = r.retry_after {
        resp.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(s));
    }
    resp
}

struct Rejection {
    status: StatusCode,
    code: &'static str,
    message: String,
    retry_after: Option<u64>,
}

/// Counts a passed-through request until its response body ends or is dropped.
struct Running(Arc<App>);

impl Drop for Running {
    fn drop(&mut self) {
        let app = self.0.clone();
        tokio::spawn(async move {
            let mut sh = app.shared.lock().await;
            sh.running -= 1;
            sh.active = Instant::now();
        });
    }
}

struct Tracked<B> {
    inner: B,
    _guard: Option<Running>,
}

impl<B: hyper::body::Body + Unpin> hyper::body::Body for Tracked<B> {
    type Data = B::Data;
    type Error = B::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<std::result::Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        std::pin::Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.inner.size_hint()
    }
}

/// The port of the model `entry` (None: whichever is loaded) with one more running request counted:
/// loads it when nothing is loaded, or switches to it once the loaded model has settled.
async fn acquire(app: &Arc<App>, entry: Option<usize>) -> std::result::Result<u16, Rejection> {
    loop {
        let mut sh = app.shared.lock().await;
        let want = match (entry, &sh.backend) {
            (Some(i), _) => i,
            (None, Some(b)) => b.entry,
            (None, None) => {
                return Err(Rejection {
                    status: StatusCode::BAD_REQUEST,
                    code: "no_model_loaded",
                    message: "no model is loaded; name one (see /v1/models)".into(),
                    retry_after: None,
                });
            }
        };
        if let Some(b) = &sh.backend {
            if b.entry == want {
                let status = b.status.borrow().clone();
                match status {
                    Some(Ok(port)) => {
                        sh.running += 1;
                        sh.active = Instant::now();
                        return Ok(port);
                    }
                    Some(Err(e)) => {
                        // A failed load: report it, and let the next request try again.
                        let mut report = load_report(app, b);
                        report["error"] = json!(e);
                        sh.failed = Some(report);
                        sh.backend = None;
                        return Err(Rejection { status: StatusCode::SERVICE_UNAVAILABLE, code: "model_load_failed", message: e, retry_after: None });
                    }
                    None => {
                        let mut rx = b.status.clone();
                        drop(sh);
                        let _ = rx.changed().await;
                        continue;
                    }
                }
            }
            // Another model: switch only when it is loaded and has been idle for the settle period.
            let current = &app.entries[b.entry].names[0];
            let loading = b.status.borrow().is_none();
            let idle = sh.active.elapsed();
            if loading || sh.running > 0 || idle < app.settle {
                let wait = if loading || sh.running > 0 { app.settle } else { app.settle - idle };
                let why = if loading {
                    "is loading".to_string()
                } else if sh.running > 0 {
                    format!("is serving {} request(s)", sh.running)
                } else {
                    format!("was used {:.0} s ago", idle.as_secs_f64())
                };
                let retry_after = wait.as_secs_f64().ceil() as u64;
                sh.wanted = Some(Wanted { entry: want, at: Instant::now(), why: why.clone(), retry_after });
                return Err(Rejection {
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    code: "model_switch_blocked",
                    message: format!(
                        "model {current} {why}; switching to {} needs it idle for {:.0} s (retry later)",
                        app.entries[want].names[0],
                        app.settle.as_secs_f64()
                    ),
                    retry_after: Some(retry_after),
                });
            }
        }
        // Load `want` (after stopping the loaded model) in the background; this request waits for it.
        begin_load(app, &mut sh, want);
    }
}

/// Makes `want` the backend, loading it in the background after stopping the current one.
fn begin_load(app: &Arc<App>, sh: &mut Shared, want: usize) {
    let old = sh.backend.take();
    let (tx, rx) = watch::channel(None);
    // Stopping a server that failed to load (or never started) takes no time.
    let waiting = old.as_ref().filter(|b| b.child.is_some()).map(|b| format!("{} to stop", app.entries[b.entry].names[0]));
    let load = Arc::new(SyncMutex::new(Load { asked: Instant::now(), waiting, progress: None, took: None }));
    sh.backend = Some(Backend { entry: want, child: None, status: rx, load: load.clone() });
    sh.wanted = None;
    sh.failed = None;
    let app = app.clone();
    tokio::spawn(async move {
        if let Some(b) = old {
            stop(b).await;
        }
        load.lock().unwrap().waiting = None;
        let result = start(&app, want, &load).await;
        if let Ok((_, port)) = &result {
            learn_context(&app, want, *port).await;
        }
        {
            let mut l = load.lock().unwrap();
            l.took = Some(l.asked.elapsed().as_secs_f64());
        }
        let mut sh = app.shared.lock().await;
        let status = match result {
            Ok((child, port)) => {
                if let Some(b) = sh.backend.as_mut().filter(|b| b.entry == want) {
                    b.child = Some(child);
                }
                Ok(port)
            }
            Err(e) => {
                eprintln!("loading {}: {e:#}", app.entries[want].names[0]);
                Err(format!("loading {}: {e:#}", app.entries[want].names[0]))
            }
        };
        sh.active = Instant::now();
        let _ = tx.send(Some(status));
    });
}

/// The status page shown at `/` while no model serves (the loaded model's dashboard has a picker of
/// its own): a load in progress, a failed load, or the model picker alone. Its script follows
/// `/health`; the heading is set here already, so that the page says what is happening without it.
async fn picker_page(app: &App) -> Response {
    let heading = {
        let sh = app.shared.lock().await;
        match &sh.backend {
            Some(b) if b.status.borrow().is_none() => Some(format!("Loading <b>{}</b>", escape(&app.entries[b.entry].names[0]))),
            Some(b) if matches!(*b.status.borrow(), Some(Err(_))) => Some("Loading failed".to_string()),
            None if sh.failed.is_some() => Some("Loading failed".to_string()),
            _ => None,
        }
    };
    let page = include_str!("multi.html");
    let page = match heading {
        Some(h) => page.replacen(r#"<h1 id="title">No model loaded<span>.</span></h1>"#, &format!(r#"<h1 id="title">{h}<span>.</span></h1>"#), 1),
        None => page.to_string(),
    };
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], page).into_response()
}

/// Text for HTML.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// A server's progress file (removed when dropped).
struct ProgressFile(PathBuf);

impl ProgressFile {
    /// The server's last report (None before its first, or when unreadable).
    fn read(&self) -> Option<Value> {
        serde_json::from_slice(&std::fs::read(&self.0).ok()?).ok()
    }
}

impl Drop for ProgressFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Starts a model's server and waits until it answers, following its progress in `load`.
async fn start(app: &App, i: usize, load: &SyncMutex<Load>) -> Result<(tokio::process::Child, u16)> {
    let e = &app.entries[i];
    let port = std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    println!("loading {} on port {port}", e.names[0]);
    let file = ProgressFile(std::env::temp_dir().join(format!("quench6k-serve-models-{}-{port}.json", std::process::id())));
    let _ = std::fs::remove_file(&file.0);
    let t0 = Instant::now();
    let mut child = tokio::process::Command::new(&app.exe)
        .arg("serve")
        .args(&e.args)
        .arg("--listen")
        .arg(format!("127.0.0.1:{port}"))
        .envs(&e.env)
        .env(crate::serve::LOAD_PROGRESS_ENV, &file.0)
        .kill_on_drop(true)
        .spawn()
        .context("starting quench6k serve")?;
    let follow = || {
        let report = file.read();
        if report.is_some() {
            load.lock().unwrap().progress = report.clone();
        }
        report
    };
    loop {
        if let Some(status) = child.try_wait()? {
            // A server that failed to start says why in its last report.
            match follow().as_ref().and_then(|r| r["error"].as_str()) {
                Some(why) => bail!("{why} (the model's server exited: {status})"),
                None => bail!("the model's server exited ({status}) while loading"),
            }
        }
        if tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
            let seconds = t0.elapsed().as_secs_f64();
            println!("{} loaded in {seconds:.1} s", e.names[0]);
            let bytes = follow().and_then(|r| r["bytes"].as_u64());
            if let Some(bytes) = bytes {
                let cost = LoadCost { bytes, seconds };
                *e.last_load.lock().unwrap() = Some(cost);
                if let Some(path) = &app.state
                    && let Err(err) = write_state(path, "loads", &e.key, json!(cost))
                {
                    eprintln!("storing the load time of {}: {err:#}", e.names[0]);
                }
            }
            return Ok((child, port));
        }
        follow();
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// Stops a model's server (SIGINT: it keeps its stored contexts), killing it after a minute.
async fn stop(b: Backend) {
    let Some(mut child) = b.child else { return };
    if let Some(pid) = child.id() {
        let _ = tokio::process::Command::new("kill").arg("-INT").arg(pid.to_string()).status().await;
    }
    match tokio::time::timeout(Duration::from_secs(60), child.wait()).await {
        Ok(_) => {}
        Err(_) => {
            let _ = child.kill().await;
        }
    }
    println!("model unloaded");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(args: &[&str], context: usize) -> Entry {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let env = HashMap::new();
        let key = entry_key(&args, &env);
        Entry { args, env, names: vec!["m".into()], context: AtomicUsize::new(context), key, stats_dir: None, last_load: SyncMutex::new(None) }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("quench6k-multi-{tag}-{}-{nanos}", std::process::id()))
    }

    #[test]
    fn state_file_follows_xdg() {
        let f = |x: Option<&str>, h: Option<&str>| state_file(x.map(Into::into), h.map(Into::into));
        let want = |base: &str| Some(PathBuf::from(base).join("quench6k/serve-models-contexts.json"));
        assert_eq!(f(Some("/x/state"), Some("/h")), want("/x/state"));
        // A relative XDG_STATE_HOME is ignored (the XDG spec), as an unset one.
        assert_eq!(f(Some("rel"), Some("/h")), want("/h/.local/state"));
        assert_eq!(f(None, Some("/h")), want("/h/.local/state"));
        assert_eq!(f(None, None), None);
    }

    #[test]
    fn entry_keys_follow_args_and_env() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let env = |kv: &[(&str, &str)]| kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<HashMap<_, _>>();
        let a = args(&["--model", "/m", "--context", "262144"]);
        let k = entry_key(&a, &env(&[("A", "1"), ("B", "2")]));
        assert_eq!(k, entry_key(&a, &env(&[("B", "2"), ("A", "1")])));
        assert_ne!(k, entry_key(&a, &env(&[("A", "1")])));
        assert_ne!(k, entry_key(&args(&["--model", "/m", "--context", "131072"]), &env(&[("A", "1"), ("B", "2")])));
    }

    #[test]
    fn learned_contexts_persist_per_entry() {
        let dir = temp_dir("learned");
        let path = dir.join("quench6k/serve-models-contexts.json");
        assert!(read_learned(&path).is_empty());
        let hy4 = entry(&["--model", "/hy4", "--slots", "8", "--context", "262144"], 262_144);
        let ink = entry(&["--model", "/ink", "--context", "1048576"], 1 << 20);
        write_learned(&path, &hy4.key, 202_752).unwrap();
        write_learned(&path, &ink.key, 1 << 20).unwrap();
        // A restart lists the learned contexts before any load.
        let fresh = [
            entry(&["--model", "/hy4", "--slots", "8", "--context", "262144"], 262_144),
            entry(&["--model", "/ink", "--context", "1048576"], 1 << 20),
            // A changed entry (other args) is not matched: it lists its catalog context.
            entry(&["--model", "/hy4", "--slots", "4", "--context", "262144"], 262_144),
        ];
        apply_learned(&fresh, &read_learned(&path));
        let listed: Vec<usize> = fresh.iter().map(|e| e.context.load(Ordering::Relaxed)).collect();
        assert_eq!(listed, [202_752, 1 << 20, 262_144]);
        // Relearning replaces the value and keeps the other entries.
        write_learned(&path, &hy4.key, 200_704).unwrap();
        let learned = read_learned(&path);
        assert_eq!(learned.len(), 2);
        assert_eq!(learned[&hy4.key], 200_704);
        // A learned value never lists more than the catalog's context.
        let small = entry(&["--model", "/ink", "--context", "1048576"], 65_536);
        apply_learned(std::slice::from_ref(&small), &learned);
        assert_eq!(small.context.load(Ordering::Relaxed), 65_536);
        // An unreadable file counts as empty and is replaced on the next write.
        std::fs::write(&path, "not json").unwrap();
        assert!(read_learned(&path).is_empty());
        write_learned(&path, &hy4.key, 202_752).unwrap();
        assert_eq!(read_learned(&path)[&hy4.key], 202_752);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn named(name: &str) -> Entry {
        let mut e = entry(&["--model", &format!("/{name}")], 4096);
        e.names = vec![name.into(), format!("{name}-alias")];
        e
    }

    fn test_app(entries: Vec<Entry>) -> Arc<App> {
        Arc::new(App {
            entries,
            state: None,
            settle: Duration::from_secs(60),
            // No executable: every load fails at once (what the hand-load path does with a failure).
            exe: PathBuf::new(),
            started: 0,
            shared: Mutex::new(Shared { backend: None, running: 0, active: Instant::now(), wanted: None, failed: None }),
            client: hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
                .build(hyper_util::client::legacy::connect::HttpConnector::new()),
        })
    }

    async fn call(app: &Arc<App>, path: &str, body: &str) -> (StatusCode, Value) {
        let resp = if path == "/health" {
            health(State(app.clone())).await.into_response()
        } else if path == "/v1/unload" {
            unload(State(app.clone())).await
        } else {
            load(State(app.clone()), axum::body::Bytes::from(body.to_string())).await
        };
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    /// A backend in a given state (Some(Ok(port)): loaded), without a child process.
    fn backend(entry: usize, status: Option<std::result::Result<u16, String>>) -> Backend {
        let (_tx, rx) = watch::channel(status);
        let load = Load { asked: Instant::now(), waiting: None, progress: None, took: None };
        Backend { entry, child: None, status: rx, load: Arc::new(SyncMutex::new(load)) }
    }

    #[test]
    fn hand_load_and_unload() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let app = test_app(vec![named("a"), named("b")]);
            let (s, h) = call(&app, "/health", "").await;
            assert_eq!(s, StatusCode::OK);
            assert_eq!(h["models"], json!(["a", "b"]));
            assert_eq!(h["state"], "unloaded");
            assert_eq!(call(&app, "/v1/load", "{}").await.0, StatusCode::BAD_REQUEST);
            assert_eq!(call(&app, "/v1/load", r#"{"model": "c"}"#).await.0, StatusCode::NOT_FOUND);

            // Loaded: the same model (any of its names) is a no-op; another one switches at once (no settle).
            app.shared.lock().await.backend = Some(backend(0, Some(Ok(1))));
            app.shared.lock().await.active = Instant::now();
            let (s, v) = call(&app, "/v1/load", r#"{"model": "a-alias"}"#).await;
            assert_eq!((s, v["status"].as_str()), (StatusCode::OK, Some("loaded")));
            // ...but not while requests run, and neither does unload.
            app.shared.lock().await.running = 2;
            let (s, v) = call(&app, "/v1/load", r#"{"model": "b"}"#).await;
            assert_eq!(s, StatusCode::CONFLICT);
            assert!(v["error"]["message"].as_str().unwrap().contains("serving 2 request(s)"), "{v}");
            assert_eq!(call(&app, "/v1/unload", "").await.0, StatusCode::CONFLICT);
            app.shared.lock().await.running = 0;
            // Loading: unload and other loads wait; the same model reports loading.
            app.shared.lock().await.backend = Some(backend(0, None));
            assert_eq!(call(&app, "/v1/unload", "").await.0, StatusCode::CONFLICT);
            assert_eq!(call(&app, "/v1/load", r#"{"model": "b"}"#).await.0, StatusCode::CONFLICT);
            assert_eq!(call(&app, "/v1/load", r#"{"model": "a"}"#).await.0, StatusCode::ACCEPTED);
            // Unload of a loaded model.
            app.shared.lock().await.backend = Some(backend(0, Some(Ok(1))));
            let (s, _) = call(&app, "/v1/unload", "").await;
            assert_eq!(s, StatusCode::OK);
            assert!(app.shared.lock().await.backend.is_none());

            // A hand load runs in the background; its failure shows on /health, and loading again retries.
            let (s, v) = call(&app, "/v1/load", r#"{"model": "b-alias"}"#).await;
            assert_eq!((s, v["status"].as_str()), (StatusCode::ACCEPTED, Some("loading")));
            let mut h = Value::Null;
            for _ in 0..100 {
                h = call(&app, "/health", "").await.1;
                if h["state"] != "loading" {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert_eq!(h["state"], "failed");
            assert_eq!(h["model"], "b");
            assert!(h["error"].as_str().unwrap().starts_with("loading b:"), "{h}");
            assert_eq!(call(&app, "/v1/load", r#"{"model": "b"}"#).await.0, StatusCode::ACCEPTED);
        });
    }

    #[test]
    fn reads_do_not_count_as_use() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let fake = Router::new()
                .route("/stats", get(|| async { Json(json!({"ok": true})) }))
                .route("/v1/x", axum::routing::post(|| async { Json(json!({"ok": true})) }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move { axum::serve(listener, fake).await });
            let app = test_app(vec![named("a")]);
            let idle = Instant::now() - Duration::from_secs(100);
            {
                let mut sh = app.shared.lock().await;
                sh.backend = Some(backend(0, Some(Ok(port))));
                sh.active = idle;
            }
            let send = |method: Method, path: &str| {
                let req = Request::builder().method(method).uri(path).body(Body::empty()).unwrap();
                pass(State(app.clone()), req)
            };
            let resp = send(Method::GET, "/stats").await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(app.shared.lock().await.running, 0);
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert_eq!(app.shared.lock().await.active, idle, "a read refreshed the idle clock");
            // Other requests count while they run and refresh the idle clock when they end.
            let resp = send(Method::POST, "/v1/x").await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(app.shared.lock().await.running, 1);
            axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
            let sh = app.shared.lock().await;
            assert_eq!(sh.running, 0);
            assert!(sh.active > idle);
        });
    }

    async fn page(app: &Arc<App>) -> String {
        let req = Request::builder().uri("/").body(Body::empty()).unwrap();
        let resp = pass(State(app.clone()), req).await;
        String::from_utf8(axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap()
    }

    /// A load is followed on /health through the server's progress file, and `/` shows it (not the
    /// picker's "No model loaded"); a server that fails to start says why and in which phase.
    #[cfg(unix)]
    #[test]
    fn load_progress_is_followed() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("progress");
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("fake-serve");
        // A stand-in for `quench6k serve`: reports as serve/progress.rs does, then fails to start.
        let script = r#"#!/bin/sh
f="$QUENCH6K_LOAD_PROGRESS"
w() { printf '%s' "$1" > "$f.tmp" && mv "$f.tmp" "$f"; }
w '{"phase":"starting","bytes":0,"elapsed":0.1}'
sleep 0.4
w '{"phase":"reading weights","bytes":1000,"elapsed":0.5}'
sleep 0.4
w '{"phase":"reading weights","bytes":5000,"elapsed":0.9}'
sleep 0.4
w '{"phase":"failed","failed_in":"building","error":"out of device memory","bytes":9000,"elapsed":1.3}'
exit 1
"#;
        std::fs::write(&exe, script).unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let mut app = test_app(vec![named("a"), named("b")]);
            Arc::get_mut(&mut app).unwrap().exe = exe.clone();
            assert!(page(&app).await.contains("No model loaded"));
            let (s, _) = call(&app, "/v1/load", r#"{"model": "b"}"#).await;
            assert_eq!(s, StatusCode::ACCEPTED);
            assert!(page(&app).await.contains("<h1 id=\"title\">Loading <b>b</b>"));
            let mut seen = Vec::new();
            let mut h = Value::Null;
            for _ in 0..200 {
                h = call(&app, "/health", "").await.1;
                if h["state"] != "loading" {
                    break;
                }
                assert_eq!(h["load"]["model"], "b");
                seen.push((h["load"]["phase"].as_str().unwrap().to_string(), h["load"]["bytes"].as_u64()));
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            assert!(seen.contains(&("reading weights".to_string(), Some(1000))), "{seen:?}");
            assert!(seen.contains(&("reading weights".to_string(), Some(5000))), "{seen:?}");
            // Bytes only grow.
            let bytes: Vec<u64> = seen.iter().filter_map(|s| s.1).collect();
            assert!(bytes.windows(2).all(|w| w[0] <= w[1]), "{bytes:?}");
            assert_eq!(h["state"], "failed");
            assert!(h["error"].as_str().unwrap().contains("out of device memory"), "{h}");
            assert_eq!(h["load"]["phase"], "failed");
            assert_eq!(h["load"]["failed_in"], "building");
            assert!(h["load"]["took"].as_f64().unwrap() > 1.0, "{h}");
            assert!(page(&app).await.contains("<h1 id=\"title\">Loading failed"));
            // A request clears the failed backend to try again; /health still reports the failure.
            let body = r#"{"model": "b"}"#;
            let req = Request::builder().method(Method::POST).uri("/v1/chat/completions").body(Body::from(body)).unwrap();
            assert_eq!(pass(State(app.clone()), req).await.status(), StatusCode::SERVICE_UNAVAILABLE);
            let h = call(&app, "/health", "").await.1;
            assert_eq!(h["state"], "unloaded");
            assert!(h["load"]["error"].as_str().unwrap().contains("out of device memory"), "{h}");
            assert!(page(&app).await.contains("Loading failed"));
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A request for another model than the loaded, busy one is refused, and /health says it waits.
    #[test]
    fn refused_switch_shows_on_health() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let app = test_app(vec![named("a"), named("b")]);
            {
                let mut sh = app.shared.lock().await;
                sh.backend = Some(backend(0, Some(Ok(1))));
                sh.active = Instant::now();
            }
            assert!(call(&app, "/health", "").await.1["switch"].is_null());
            let refused = acquire(&app, Some(1)).await.err().unwrap();
            assert_eq!(refused.status, StatusCode::SERVICE_UNAVAILABLE);
            let h = call(&app, "/health", "").await.1;
            assert_eq!(h["switch"]["model"], "b");
            assert_eq!(h["switch"]["waiting_for"], "a");
            assert!(h["switch"]["why"].as_str().unwrap().starts_with("was used"), "{h}");
            assert_eq!(h["load"]["phase"], "ready");
        });
    }

    /// /usage lists every catalog name with its stored usage, base and adapted names apart.
    #[test]
    fn usage_lists_every_name() {
        let dir = temp_dir("usage");
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = json!({"version": 1, "since": 1000, "totals": {"requests": 12},
            "models": {"a": {"requests": 3, "generated_tokens": 30, "busy_ms": 1500, "last_used": 7},
                       "a-alias": {"requests": 2, "generated_tokens": 20}},
            "models_since": 2000, "before_models": {"requests": 7}});
        std::fs::write(dir.join("checkpoint.json"), checkpoint.to_string()).unwrap();
        let mut a = named("a");
        a.stats_dir = Some(dir.clone());
        let mut b = named("b");
        b.stats_dir = Some(dir.join("missing"));
        let app = test_app(vec![a, b]);
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let resp = usage(State(app.clone())).await;
            let v: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap()).unwrap();
            let names: Vec<&str> = v["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
            assert_eq!(names, ["a", "a-alias", "b", "b-alias"]);
            assert_eq!(v["models"][0]["requests"], 3);
            assert_eq!(v["models"][0]["busy_ms"], 1500);
            assert_eq!(v["models"][1]["requests"], 2);
            assert_eq!(v["models"][1]["generated_tokens"], 20);
            assert_eq!(v["models"][2]["requests"], 0);
            assert_eq!(v["entries"][0]["before_by_model"]["requests"], 7);
            assert_eq!(v["entries"][0]["by_model_since"], 2000);
            assert!(v["entries"][1]["error"].is_null(), "a missing directory is a server that never ran");
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn state_file_keeps_contexts_and_loads() {
        let dir = temp_dir("state");
        let path = dir.join("state.json");
        write_learned(&path, "k", 4096).unwrap();
        let cost = LoadCost { bytes: 123, seconds: 4.5 };
        write_state(&path, "loads", "k", json!(cost)).unwrap();
        write_learned(&path, "j", 2048).unwrap();
        assert_eq!(read_learned(&path).len(), 2);
        assert_eq!(read_loads(&path)["k"], cost);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn loaded_server_context_is_learned_and_stored() {
        let dir = temp_dir("serve");
        let path = dir.join("contexts.json");
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            // A model server that serves less than its catalog context.
            let fake = Router::new().route(
                "/v1/models",
                get(|| async { Json(json!({"object": "list", "data": [{"id": "m", "max_model_len": 198_656}]})) }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move { axum::serve(listener, fake).await });
            let app = App {
                entries: vec![entry(&["--model", "/hy4", "--context", "262144"], 262_144)],
                state: Some(path.clone()),
                settle: Duration::from_secs(60),
                exe: PathBuf::new(),
                started: 0,
                shared: Mutex::new(Shared { backend: None, running: 0, active: Instant::now(), wanted: None, failed: None }),
                client: hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
                    .build(hyper_util::client::legacy::connect::HttpConnector::new()),
            };
            learn_context(&app, 0, port).await;
            let listed = model_object(&app, &app.entries[0], "m", true);
            assert_eq!(listed["max_model_len"], 198_656);
            assert_eq!(listed["context_length"], 198_656);
            assert_eq!(read_learned(&path)[&app.entries[0].key], 198_656);
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
