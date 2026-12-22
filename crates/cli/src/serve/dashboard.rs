//! Embedded dashboard and bounded, server-side wall-clock telemetry. The sampler never touches CUDA.
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{App, Metrics, model_names};
mod archive;
pub(super) use archive::Archive;
pub(super) use archive::default_dir as default_stats_dir;
use archive::{ModelTotals, Totals, Writer};

const HISTORY_SECONDS: usize = 3600;
const PHASES: [&str; 5] = ["idle", "prefill", "decode", "error", "unavailable"];

#[derive(Default)]
pub(super) struct LiveSlot {
    phase: AtomicU64,
    prompt: AtomicU64,
    cached: AtomicU64,
    progress: AtomicU64,
    generated: AtomicU64,
    // Cumulative live counters; completed-generation counters retain their existing semantics.
    prefilled_total: AtomicU64,
    generated_total: AtomicU64,
    /// The running request's model name ([`Metrics::models`] index): what its usage is counted under.
    model: AtomicU64,
}

impl LiveSlot {
    pub(super) fn begin(&self, prompt: usize, model: usize) {
        self.model.store(model as u64, Ordering::Relaxed);
        self.prompt.store(prompt as u64, Ordering::Relaxed);
        self.cached.store(0, Ordering::Relaxed);
        self.progress.store(0, Ordering::Relaxed);
        self.generated.store(0, Ordering::Relaxed);
        self.phase.store(1, Ordering::Relaxed);
    }

    pub(super) fn prefill(&self, done: usize, cached: usize) {
        let previous = self.progress.swap(done as u64, Ordering::Relaxed);
        self.cached.store(cached as u64, Ordering::Relaxed);
        self.prefilled_total.fetch_add(
            (done as u64).saturating_sub(previous.max(cached as u64)),
            Ordering::Relaxed,
        );
    }

    pub(super) fn decoding(&self) {
        self.phase.store(2, Ordering::Relaxed);
    }

    pub(super) fn output(&self) {
        self.generated.fetch_add(1, Ordering::Relaxed);
        self.generated_total.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn end(&self, failed: bool) {
        self.phase
            .store(if failed { 3 } else { 0 }, Ordering::Relaxed);
    }

    pub(super) fn unavailable(&self) {
        self.phase.store(4, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn phase(&self) -> u64 {
        self.phase.load(Ordering::Relaxed)
    }

    /// The model name index of the slot's (last) request.
    pub(super) fn model(&self) -> usize {
        self.model.load(Ordering::Relaxed) as usize
    }
}

/// Usage of one served model name (the base model, or the adapted or steered one): requests that
/// named it and the generations they ran. Generations are counted when they finish.
#[derive(Default)]
pub(super) struct ModelUsage {
    pub(super) name: String,
    requests: AtomicU64,
    generations: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    generated_tokens: AtomicU64,
    pub(super) errors: AtomicU64,
    /// Prefill plus decode time of its generations.
    busy_micros: AtomicU64,
    /// When it was last used (milliseconds since the epoch; 0: never).
    last_used: AtomicU64,
}

impl ModelUsage {
    pub(super) fn new(name: &str) -> Self {
        Self { name: name.to_string(), ..Default::default() }
    }

    /// A request named this model.
    pub(super) fn request(&self) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.last_used.store(timestamp(), Ordering::Relaxed);
    }

    pub(super) fn done(&self, prompt: usize, cached: usize, generated: usize, seconds: f64) {
        self.generations.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens.fetch_add(prompt as u64, Ordering::Relaxed);
        self.cached_tokens.fetch_add(cached as u64, Ordering::Relaxed);
        self.generated_tokens.fetch_add(generated as u64, Ordering::Relaxed);
        self.busy_micros.fetch_add((seconds * 1e6) as u64, Ordering::Relaxed);
        self.last_used.store(timestamp(), Ordering::Relaxed);
    }

    pub(super) fn totals(&self) -> ModelTotals {
        ModelTotals {
            requests: self.requests.load(Ordering::Relaxed),
            generations: self.generations.load(Ordering::Relaxed),
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            cached_tokens: self.cached_tokens.load(Ordering::Relaxed),
            generated_tokens: self.generated_tokens.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
            busy_ms: self.busy_micros.load(Ordering::Relaxed) / 1000,
            last_used: self.last_used.load(Ordering::Relaxed),
        }
    }
}

/// This run's usage by model name (names never used are left out).
fn model_totals(metrics: &Metrics) -> std::collections::BTreeMap<String, ModelTotals> {
    metrics
        .models
        .iter()
        .map(|m| (m.name.clone(), m.totals()))
        .filter(|(_, t)| *t != ModelTotals::default())
        .collect()
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
struct Sample {
    timestamp: u64,
    #[serde(default)]
    seconds: f64,
    output_tps: Vec<f64>,
    prefill_tps: Vec<f64>,
    kv_bytes: Vec<u64>,
    prefilling: usize,
    decoding: usize,
    queued: u64,
    #[serde(default)]
    totals: Totals,
}

#[derive(Default)]
pub(super) struct History {
    samples: VecDeque<Sample>,
    previous: Vec<(u64, u64)>,
    elapsed: f64,
    totals: Totals,
}

impl History {
    fn record(&mut self, metrics: &Metrics, timestamp: u64, elapsed: f64) {
        let dt = elapsed - self.elapsed;
        let mut sample = Sample {
            timestamp,
            seconds: dt.max(0.0),
            output_tps: Vec::new(),
            prefill_tps: Vec::new(),
            kv_bytes: Vec::new(),
            prefilling: 0,
            decoding: 0,
            queued: metrics.queued.load(Ordering::Relaxed),
            totals: Totals::default(),
        };
        let mut counters = Vec::with_capacity(metrics.live.len());
        for (i, slot) in metrics.live.iter().enumerate() {
            let output = slot.generated_total.load(Ordering::Relaxed);
            let prefill = slot.prefilled_total.load(Ordering::Relaxed);
            let (old_output, old_prefill) =
                self.previous.get(i).copied().unwrap_or((output, prefill));
            let rate = |current: u64, old: u64| {
                if dt > 0.0 {
                    (current.saturating_sub(old) as f64 / dt * 100.0).round() / 100.0
                } else {
                    0.0
                }
            };
            sample.output_tps.push(rate(output, old_output));
            sample.prefill_tps.push(rate(prefill, old_prefill));
            sample
                .kv_bytes
                .push(metrics.kv_bytes[i].load(Ordering::Relaxed));
            match slot.phase.load(Ordering::Relaxed) {
                1 => sample.prefilling += 1,
                2 => sample.decoding += 1,
                _ => {}
            }
            counters.push((output, prefill));
        }
        let totals = Totals::read(metrics);
        sample.totals = totals.difference(&self.totals);
        self.totals = totals;
        self.previous = counters;
        self.elapsed = elapsed;
        self.samples.push_back(sample);
        while self.samples.len() > HISTORY_SECONDS + 1 {
            self.samples.pop_front();
        }
    }
}

fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) struct Sampler {
    stop: std::sync::mpsc::Sender<()>,
    thread: std::thread::JoinHandle<()>,
}

impl Sampler {
    pub(super) fn stop(self) {
        let _ = self.stop.send(());
        let _ = self.thread.join();
    }
}

pub(super) fn start(
    metrics: Arc<Metrics>,
    dir: Option<std::path::PathBuf>,
    days: u32,
) -> anyhow::Result<Sampler> {
    let (archive, mut writer) = Writer::open(
        match dir {
            Some(dir) => dir,
            None => archive::default_dir()?,
        },
        days,
    )?;
    let _ = metrics.archive.set(archive.clone());
    let (stop, receive) = std::sync::mpsc::channel();
    let thread = std::thread::Builder::new()
        .name("dashboard-sampler".into())
        .spawn(move || {
            let epoch = Instant::now();
            loop {
                let elapsed = epoch.elapsed().as_secs_f64();
                let (sample, totals, dt) = {
                    // Inference only updates atomics; no disk I/O under the history lock.
                    let mut history = metrics.history.lock().unwrap_or_else(|e| e.into_inner());
                    let dt = (elapsed - history.elapsed).max(0.0);
                    history.record(&metrics, timestamp(), elapsed);
                    (
                        history.samples.back().unwrap().clone(),
                        history.totals.clone(),
                        dt,
                    )
                };
                writer.set_models(&model_totals(&metrics));
                let result = writer.record(&sample, &totals, dt);
                archive.report(result);
                match receive.recv_timeout(Duration::from_secs(1)) {
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    _ => break,
                }
            }
            // Capture counters advanced since the last sample, then drain the minute and WAL.
            let totals = Totals::read(&metrics);
            writer.set_models(&model_totals(&metrics));
            let result = writer.finish(&totals);
            archive.report(result);
        })?;
    Ok(Sampler { stop, thread })
}

#[derive(Default, Deserialize)]
pub(super) struct Since {
    since: Option<u64>,
    range: Option<u64>,
}

pub(super) async fn stats(State(app): State<Arc<App>>, Query(query): Query<Since>) -> Response {
    let metrics = &app.metrics;
    let now = timestamp();
    let archive = metrics.archive.get().cloned();
    let retention = archive
        .as_ref()
        .map_or(HISTORY_SECONDS as u64, |a| a.retention_seconds);
    let range = query
        .range
        .unwrap_or(HISTORY_SECONDS as u64)
        .clamp(60, retention);
    let start = now.saturating_sub(range * 1000);
    let (live, latest) = {
        let history = metrics.history.lock().unwrap_or_else(|e| e.into_inner());
        (
            history
                .samples
                .iter()
                .filter(|s| s.timestamp >= start)
                .cloned()
                .collect::<Vec<_>>(),
            history.samples.back().cloned(),
        )
    };
    let resolution = if range <= HISTORY_SECONDS as u64 {
        1000
    } else {
        ((range * 1000).div_ceil(1800 * 60000) * 60000).max(60000)
    };
    let mut samples = Vec::new();
    if let Some(archive) = archive.clone() {
        // Historical queries run off Tokio's reactor and are bounded to two concurrent scans.
        let end = if resolution == 1000 {
            live.first().map_or(now, |s| s.timestamp / 60000 * 60000)
        } else {
            now
        };
        let from = query
            .since
            .map_or(start, |s| start.max(s.saturating_add(1)));
        if from < end {
            let permit = match archive.queries.clone().try_acquire_owned() {
                Ok(permit) => permit,
                Err(_) => {
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "performance history queries busy",
                    )
                        .into_response();
                }
            };
            let result = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                archive.query(from, end, resolution.max(60000))
            })
            .await;
            match result {
                Ok(Ok(stored)) => samples = stored,
                other => {
                    eprintln!("reading performance history: {other:?}");
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "cannot read performance history; see server logs",
                    )
                        .into_response();
                }
            }
        }
    }
    if resolution == 1000 {
        samples.extend(
            live.into_iter()
                .filter(|s| query.since.is_none_or(|since| s.timestamp > since)),
        );
    }
    let slots: Vec<_> = metrics.live.iter().enumerate().map(|(i, slot)| {
        let phase = slot.phase.load(Ordering::Relaxed).min(4) as usize;
        json!({
            "id": i, "phase": PHASES[phase],
            "prompt_tokens": slot.prompt.load(Ordering::Relaxed),
            "cached_tokens": slot.cached.load(Ordering::Relaxed),
            "prefilled_tokens": slot.progress.load(Ordering::Relaxed),
            "generated_tokens": slot.generated.load(Ordering::Relaxed),
            "kv_bytes": metrics.kv_bytes[i].load(Ordering::Relaxed),
            "output_tps": latest.as_ref().and_then(|s| s.output_tps.get(i)).copied().unwrap_or(0.0),
            "prefill_tps": latest.as_ref().and_then(|s| s.prefill_tps.get(i)).copied().unwrap_or(0.0),
        })
    }).collect();
    let session_totals = Totals::read(metrics);
    let totals = archive
        .as_ref()
        .map_or_else(|| session_totals.clone(), |a| a.base.add(&session_totals));
    let session_models = model_totals(metrics);
    let usage_by_model = archive
        .as_ref()
        .map_or_else(|| session_models.clone(), |a| archive::merge_models(&a.base_models, &session_models));
    let value = json!({
        "server": {
            "name": app.name, "models": model_names(&app).collect::<Vec<_>>(),
            "started_at": app.started * 1000, "context": app.context,
            "slots": metrics.live.len(), "history_seconds": retention,
            "sample_interval_ms": resolution, "kv_memory_available": true,
            "stats_since": archive.as_ref().map(|a| a.since),
            "storage_error": archive.as_ref().and_then(|a| a.error.lock().unwrap_or_else(|e| e.into_inner()).clone()),
            "kv_format": if quench6k_engine::forward::KV_FP8.load(Ordering::Relaxed) { "FP8" } else { "BF16" },
        },
        "totals": totals, "session_totals": session_totals,
        // Lifetime usage by requested model name, recorded since `usage_by_model_since`; what was
        // recorded before (by an older server, not by name) is `usage_before_by_model`.
        "usage_by_model": usage_by_model,
        "usage_by_model_since": archive.as_ref().map(|a| a.models_since),
        "usage_before_by_model": archive.as_ref().map(|a| a.before_models.clone()),
        "current": { "timestamp": now, "queued": metrics.queued.load(Ordering::Relaxed), "slots": slots },
        "samples": samples,
    });
    ([(header::CACHE_CONTROL, "no-store")], Json(value)).into_response()
}

fn asset_response(content_type: &'static str, body: &'static [u8]) -> Response {
    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "no-cache"),
            (
                header::HeaderName::from_static("x-content-type-options"),
                "nosniff",
            ),
        ],
        body,
    )
        .into_response()
}

pub(super) async fn index() -> Response {
    asset_response("text/html; charset=utf-8", include_bytes!("ui/index.html"))
}

pub(super) async fn atlas_page() -> Response {
    asset_response("text/html; charset=utf-8", include_bytes!("ui/atlas.html"))
}

pub(super) async fn inspect_page() -> Response {
    asset_response(
        "text/html; charset=utf-8",
        include_bytes!("ui/inspect.html"),
    )
}

pub(super) async fn asset(Path(file): Path<String>) -> Response {
    match file.as_str() {
        "atlas.js" => asset_response(
            "text/javascript; charset=utf-8",
            include_bytes!("ui/atlas.js"),
        ),
        "inspect.js" => asset_response(
            "text/javascript; charset=utf-8",
            include_bytes!("ui/inspect.js"),
        ),
        "dashboard.css" => asset_response(
            "text/css; charset=utf-8",
            include_bytes!("ui/dashboard.css"),
        ),
        "dashboard.js" => asset_response(
            "text/javascript; charset=utf-8",
            include_bytes!("ui/dashboard.js"),
        ),
        "alpine.min.js" => asset_response(
            "text/javascript; charset=utf-8",
            include_bytes!("ui/vendor/alpine.min.js"),
        ),
        "echarts.min.js" => asset_response(
            "text/javascript; charset=utf-8",
            include_bytes!("ui/vendor/echarts.min.js"),
        ),
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_rates_exclude_reused_tokens_and_include_inflight_output() {
        let metrics = Metrics::new(2);
        let mut history = History::default();
        history.record(&metrics, 1000, 0.0);
        metrics.live[0].begin(1000, 0);
        metrics.live[0].prefill(900, 900);
        metrics.live[0].prefill(1000, 900);
        metrics.live[0].decoding();
        for _ in 0..10 {
            metrics.live[0].output();
        }
        metrics.live[1].begin(200, 0);
        metrics.live[1].prefill(200, 0);
        metrics.queued.store(3, Ordering::Relaxed);
        history.record(&metrics, 3000, 2.0);
        let sample = history.samples.back().unwrap();
        assert_eq!(sample.output_tps, [5.0, 0.0]);
        assert_eq!(sample.prefill_tps, [50.0, 100.0]);
        assert_eq!(
            (sample.prefilling, sample.decoding, sample.queued),
            (1, 1, 3)
        );
        assert_eq!(metrics.generations[0].load(Ordering::Relaxed), 0);
        // Request reuse resets only current-request state, never the cumulative live counters.
        metrics.live[0].end(false);
        metrics.live[0].begin(100, 0);
        metrics.live[0].prefill(100, 100);
        history.record(&metrics, 4000, 3.0);
        assert_eq!(history.samples.back().unwrap().prefill_tps[0], 0.0);
    }

    #[test]
    fn history_is_bounded_and_idle_slots_return_to_zero() {
        let metrics = Metrics::new(1);
        let mut history = History::default();
        for t in 0..HISTORY_SECONDS + 5 {
            history.record(&metrics, t as u64 * 1000, t as f64);
        }
        assert_eq!(history.samples.len(), HISTORY_SECONDS + 1);
        assert_eq!(history.samples.front().unwrap().timestamp, 4000);
        let sample = history.samples.back().unwrap();
        assert_eq!(sample.output_tps, [0.0]);
        assert_eq!((sample.prefilling, sample.decoding), (0, 0));
    }
}
