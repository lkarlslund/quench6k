//! Device memory of the served model: what holds it (`GET /v1/memory`, the dashboard's memory bar),
//! moving idle slots' contexts out of it (`POST /v1/memory/free`), and limits on what idle contexts
//! hold (`POST /v1/memory/limits`; defaults from --idle-context-gib and --idle-context-minutes, changes
//! kept per model name in the statistics directory).
//!
//! The GPU worker owns the slots: it publishes a [`Report`] ([`Publisher`]) and does all freeing itself, between steps, so a request arriving meanwhile is
//! scheduled against the memory as it is. The HTTP side only reads the report and queues work.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{App, Work, error};

/// How often the worker refreshes the report while nothing changes.
pub(super) const PUBLISH_EVERY: Duration = Duration::from_millis(500);
const GIB: f64 = 1073741824.0;
/// No limit (in [`Limits`]' atomics).
const NONE: u64 = u64::MAX;
/// The saved limits, by model name, in the statistics directory.
const SETTINGS_FILE: &str = "memory-limits.json";

/// One slot's memory in a [`Report`].
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct SlotReport {
    /// Context memory moving the slot's context out releases (attention caches; for the slot
    /// scheduler's models the whole sequence state), less `snapshot_bytes`.
    pub kv_bytes: u64,
    /// Recurrent-state snapshots along the context.
    pub snapshot_bytes: u64,
    /// Tokens the context holds.
    pub tokens: u64,
    /// A request runs on the slot (its memory is never moved out).
    pub running: bool,
    /// Seconds since a request last started or ended on the slot.
    pub idle_seconds: f64,
}

impl SlotReport {
    pub fn bytes(&self) -> u64 {
        self.kv_bytes + self.snapshot_bytes
    }
}

/// The context store's tiers (models with one).
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct StoreReport {
    pub entries: usize,
    pub host_bytes: u64,
    pub host_limit: u64,
    pub disk: bool,
    pub disk_bytes: u64,
}

/// What the worker last saw.
#[derive(Clone, Debug, Default)]
pub(super) struct Report {
    pub loaded: bool,
    /// Unix milliseconds.
    pub timestamp: u64,
    /// cudaMemGetInfo.
    pub free: u64,
    pub total: u64,
    /// Bytes of this process's live allocations, and those of them the model load made.
    pub tracked: u64,
    pub weights: u64,
    pub slots: Vec<SlotReport>,
    /// Some: freed contexts go to this store; None: they are dropped (prefilled again when needed).
    pub store: Option<StoreReport>,
}

impl Report {
    /// The device now (`device`: free and total bytes), with the worker's view of its slots.
    pub fn measure(
        slots: Vec<SlotReport>,
        store: Option<StoreReport>,
        device: (usize, usize),
    ) -> Self {
        use quench6k_cuda::accounting::{self, Kind};
        let tracked = accounting::total() as u64;
        let weights = accounting::bytes(Kind::Weights) as u64;
        let (free, total) = device;
        Self {
            loaded: true,
            timestamp: unix_ms(),
            free: free as u64,
            total: total as u64,
            tracked,
            weights,
            slots,
            store,
        }
    }

    /// The breakdown: every byte of the device in exactly one category.
    pub fn to_json(&self, limits: &Limits) -> Value {
        let (mut running, mut idle, mut snapshots) = (0u64, 0u64, 0u64);
        for s in &self.slots {
            if s.running {
                running += s.kv_bytes;
            } else {
                idle += s.kv_bytes;
            }
            snapshots += s.snapshot_bytes;
        }
        let contexts = running + idle + snapshots;
        let used = self.total.saturating_sub(self.free);
        // Workspaces, per-slot fixed buffers, samplers: what the process allocated besides the model
        // load and the contexts.
        let buffers = self.tracked.saturating_sub(self.weights + contexts);
        // The CUDA context, modules, graphs, allocation rounding, and other processes.
        let other = used.saturating_sub(self.tracked);
        json!({
            "loaded": self.loaded,
            "timestamp": self.timestamp,
            "device": {"total": self.total, "free": self.free, "used": used},
            "process_allocated": self.tracked,
            "categories": {
                "weights": self.weights,
                "buffers": buffers,
                "running_contexts": running,
                "idle_contexts": idle,
                "snapshots": snapshots,
                "other": other,
                "free": self.free,
            },
            "slots": self.slots.iter().enumerate().map(|(i, s)| {
                let mut v = serde_json::to_value(s).unwrap_or_default();
                v["id"] = json!(i);
                v
            }).collect::<Vec<_>>(),
            "freeing": if self.store.is_some() { "store" } else { "drop" },
            "store": self.store,
            "limits": limits.to_json(),
        })
    }
}

/// Limits on idle contexts' device memory, read by the worker on every pass.
pub(super) struct Limits {
    /// Bytes idle slots' contexts may hold together (NONE: no cap).
    cap: AtomicU64,
    /// Milliseconds a slot may sit idle before its context is moved out (NONE: never).
    idle_ms: AtomicU64,
    /// The command line's values, and whether the current ones were set from the dashboard and saved.
    defaults: Mutex<Setting>,
    saved: AtomicBool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            cap: AtomicU64::new(NONE),
            idle_ms: AtomicU64::new(NONE),
            defaults: Mutex::new(Setting::default()),
            saved: AtomicBool::new(false),
        }
    }
}

/// A pair of limits as set: GiB of idle contexts and minutes idle (None: no limit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
pub(super) struct Setting {
    pub idle_context_gib: Option<f64>,
    pub idle_context_minutes: Option<f64>,
}

impl Setting {
    /// Negative, NaN or infinite values mean no limit.
    fn clean(self) -> Self {
        let ok = |v: Option<f64>| v.filter(|v| v.is_finite() && *v >= 0.0);
        Self {
            idle_context_gib: ok(self.idle_context_gib),
            idle_context_minutes: ok(self.idle_context_minutes),
        }
    }
}

impl Limits {
    fn set(&self, s: Setting) {
        let s = s.clean();
        self.cap.store(
            s.idle_context_gib.map_or(NONE, |g| (g * GIB) as u64),
            Ordering::Relaxed,
        );
        self.idle_ms.store(
            s.idle_context_minutes
                .map_or(NONE, |m| (m * 60000.0) as u64),
            Ordering::Relaxed,
        );
    }

    fn current(&self) -> Setting {
        let cap = self.cap.load(Ordering::Relaxed);
        let idle = self.idle_ms.load(Ordering::Relaxed);
        Setting {
            idle_context_gib: (cap != NONE).then(|| cap as f64 / GIB),
            idle_context_minutes: (idle != NONE).then(|| idle as f64 / 60000.0),
        }
    }

    /// The command line's limits; `saved` (the model's entry in the settings file) applies over them.
    pub fn init(&self, defaults: Setting, saved: Option<Setting>) {
        *self.defaults.lock().unwrap_or_else(|e| e.into_inner()) = defaults.clean();
        self.saved.store(saved.is_some(), Ordering::Relaxed);
        self.set(saved.unwrap_or(defaults));
    }

    /// The cap in bytes and the idle time, when set.
    pub fn get(&self) -> (Option<u64>, Option<Duration>) {
        let cap = self.cap.load(Ordering::Relaxed);
        let idle = self.idle_ms.load(Ordering::Relaxed);
        (
            (cap != NONE).then_some(cap),
            (idle != NONE).then(|| Duration::from_millis(idle)),
        )
    }

    fn to_json(&self) -> Value {
        let current = self.current();
        let defaults = *self.defaults.lock().unwrap_or_else(|e| e.into_inner());
        json!({
            "idle_context_gib": current.idle_context_gib,
            "idle_context_minutes": current.idle_context_minutes,
            "defaults": defaults,
            "saved": self.saved.load(Ordering::Relaxed),
        })
    }
}

/// The report and limits shared by the worker and the HTTP side.
#[derive(Default)]
pub(super) struct Shared {
    pub limits: Limits,
    report: Mutex<Report>,
}

impl Shared {
    pub fn publish(&self, report: Report) {
        *self.report.lock().unwrap_or_else(|e| e.into_inner()) = report;
    }

    /// The model is not loaded: nothing of it is on the device.
    pub fn unloaded(&self) {
        self.publish(Report {
            timestamp: unix_ms(),
            ..Default::default()
        });
    }

    pub fn to_json(&self) -> Value {
        self.report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .to_json(&self.limits)
    }
}

/// When the worker's next report is due: every [`PUBLISH_EVERY`], and at once when a request starts or
/// ends, a slot's context comes or goes, or the worker freed memory.
#[derive(Default)]
pub(super) struct Publisher {
    last: Option<Instant>,
    shape: u64,
}

impl Publisher {
    /// Whether to publish now (`changed`: always), given the slots' (running, holding memory) states.
    pub fn due(&mut self, changed: bool, slots: impl Iterator<Item = (bool, bool)>) -> bool {
        let shape = slots
            .enumerate()
            .fold(0u64, |h, (i, (running, held))| {
                h | (running as u64) << (2 * i) | (held as u64) << (2 * i + 1)
            });
        if changed || shape != self.shape || self.last.is_none_or(|t| t.elapsed() >= PUBLISH_EVERY) {
            self.last = Some(Instant::now());
            self.shape = shape;
            true
        } else {
            false
        }
    }
}

/// Idle slots whose contexts the limits move out, in order: those idle for longer than `idle`, then
/// the least recently used others while idle contexts hold more than `cap`.
pub(super) fn over_limits(
    slots: &[SlotReport],
    cap: Option<u64>,
    idle: Option<Duration>,
) -> Vec<usize> {
    let mut held: Vec<usize> = (0..slots.len())
        .filter(|&i| !slots[i].running && slots[i].bytes() > 0)
        .collect();
    // Least recently used first.
    held.sort_by(|&a, &b| slots[b].idle_seconds.total_cmp(&slots[a].idle_seconds));
    let mut out = Vec::new();
    if let Some(idle) = idle {
        out.extend(
            held.iter()
                .copied()
                .filter(|&i| slots[i].idle_seconds >= idle.as_secs_f64()),
        );
    }
    if let Some(cap) = cap {
        let mut total: u64 = held
            .iter()
            .filter(|i| !out.contains(i))
            .map(|&i| slots[i].bytes())
            .sum();
        for &i in &held {
            if total <= cap {
                break;
            }
            if !out.contains(&i) {
                total -= slots[i].bytes();
                out.push(i);
            }
        }
    }
    out
}

/// A slot whose context was moved out of device memory.
#[derive(Clone, Debug, Serialize)]
pub(super) struct Freed {
    pub slot: usize,
    pub tokens: usize,
    pub bytes: u64,
    /// Tokens of the context the store holds (its next request reloads them); None: dropped.
    pub stored: Option<usize>,
}

/// Work for the GPU worker: move out the context of one idle slot, or of every idle slot.
pub(super) struct FreeJob {
    pub slot: Option<usize>,
    pub tx: mpsc::Sender<Result<Vec<Freed>, String>>,
}

impl FreeJob {
    /// The slots to free among `slots` (running ones never), or why none can be.
    pub fn targets(&self, slots: &[SlotReport]) -> Result<Vec<usize>, String> {
        match self.slot {
            Some(i) if i >= slots.len() => Err(format!("no slot {i}")),
            Some(i) if slots[i].running => Err(format!(
                "slot {i} is running a request; its context can be moved out once it is idle"
            )),
            Some(i) => Ok(vec![i]),
            None => Ok((0..slots.len())
                .filter(|&i| !slots[i].running && slots[i].bytes() > 0)
                .collect()),
        }
    }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// The saved limits of `model` in `dir`'s settings file.
pub(super) fn load_setting(dir: &Path, model: &str) -> Option<Setting> {
    let text = std::fs::read_to_string(dir.join(SETTINGS_FILE)).ok()?;
    match serde_json::from_str::<std::collections::BTreeMap<String, Setting>>(&text) {
        Ok(mut all) => all.remove(model),
        Err(e) => {
            eprintln!("ignoring {}: {e}", dir.join(SETTINGS_FILE).display());
            None
        }
    }
}

/// Saves (Some) or forgets (None) the limits of `model` in `dir`'s settings file, replacing it whole
/// so that a crash leaves the old or the new file.
fn save_setting(dir: &Path, model: &str, setting: Option<Setting>) -> anyhow::Result<()> {
    let path = dir.join(SETTINGS_FILE);
    let mut all: std::collections::BTreeMap<String, Setting> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    match setting {
        Some(s) => all.insert(model.to_string(), s),
        None => all.remove(model),
    };
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{SETTINGS_FILE}.tmp"));
    std::fs::write(&tmp, serde_json::to_vec_pretty(&all)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// GET /v1/memory.
pub(super) async fn get(State(app): State<Arc<App>>) -> Response {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(app.metrics.memory.to_json()),
    )
        .into_response()
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FreeBody {
    /// Slot index (the `id` of `/stats` and `/v1/memory`, from 0); absent: every idle slot.
    slot: Option<usize>,
}

/// POST /v1/memory/free {"slot": i} or {} (every idle slot): moves contexts out of device
/// memory once the worker gets to it (between steps) and answers what it moved.
pub(super) async fn free(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    let body: FreeBody = if body.iter().all(u8::is_ascii_whitespace) {
        FreeBody::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(b) => b,
            Err(e) => {
                return error(StatusCode::BAD_REQUEST, format!("invalid body: {e}")).into_response();
            }
        }
    };
    let slot = body.slot;
    let (tx, rx) = mpsc::channel();
    if app.jobs.send(Work::Memory(FreeJob { slot, tx })).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "the GPU worker has stopped").into_response();
    }
    match tokio::task::spawn_blocking(move || rx.recv()).await {
        Ok(Ok(Ok(freed))) => {
            let bytes: u64 = freed.iter().map(|f| f.bytes).sum();
            Json(json!({"freed": freed, "bytes": bytes, "memory": app.metrics.memory.to_json()}))
                .into_response()
        }
        Ok(Ok(Err(e))) => error(StatusCode::CONFLICT, e).into_response(),
        _ => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the GPU worker did not answer",
        )
        .into_response(),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LimitsBody {
    /// GiB idle contexts may hold (null: no cap).
    #[serde(default)]
    idle_context_gib: Option<f64>,
    /// Minutes idle before a context is moved out (null: never).
    #[serde(default)]
    idle_context_minutes: Option<f64>,
    /// Back to the command line's limits (the saved ones are forgotten).
    #[serde(default)]
    reset: bool,
}

/// POST /v1/memory/limits {"idle_context_gib": g|null, "idle_context_minutes": m|null} or
/// {"reset": true}: sets the limits for this model, saved across restarts; the worker applies them on
/// its next pass.
pub(super) async fn limits(State(app): State<Arc<App>>, Json(body): Json<LimitsBody>) -> Response {
    let limits = &app.metrics.memory.limits;
    let invalid = |v: Option<f64>| v.is_some_and(|v| !v.is_finite() || v < 0.0);
    if !body.reset && (invalid(body.idle_context_gib) || invalid(body.idle_context_minutes)) {
        return error(
            StatusCode::BAD_REQUEST,
            "limits are non-negative numbers, or null for none",
        )
        .into_response();
    }
    let setting = (!body.reset).then_some(Setting {
        idle_context_gib: body.idle_context_gib,
        idle_context_minutes: body.idle_context_minutes,
    });
    let defaults = *limits.defaults.lock().unwrap_or_else(|e| e.into_inner());
    limits.set(setting.unwrap_or(defaults));
    limits.saved.store(setting.is_some(), Ordering::Relaxed);
    let saved = match &app.settings_dir {
        Some(dir) => {
            let (dir, name) = (dir.clone(), app.name.clone());
            match tokio::task::spawn_blocking(move || save_setting(&dir, &name, setting)).await {
                Ok(Ok(())) => None,
                Ok(Err(e)) => Some(format!("{e:#}")),
                Err(e) => Some(e.to_string()),
            }
        }
        None => Some("no statistics directory".to_string()),
    };
    if let Some(e) = &saved {
        eprintln!("saving memory limits: {e}");
        limits.saved.store(false, Ordering::Relaxed);
    }
    Json(json!({"limits": limits.to_json(), "save_error": saved})).into_response()
}

/// The settings directory: the statistics directory the dashboard uses.
pub(super) fn settings_dir(stats_dir: Option<&PathBuf>) -> Option<PathBuf> {
    stats_dir.cloned().or_else(|| super::dashboard::default_stats_dir().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(bytes: u64, running: bool, idle: f64) -> SlotReport {
        SlotReport {
            kv_bytes: bytes,
            snapshot_bytes: 0,
            tokens: bytes,
            running,
            idle_seconds: idle,
        }
    }

    #[test]
    fn limits_pick_idle_slots_lru_first() {
        let slots = [
            slot(10, false, 5.0),
            slot(20, true, 900.0),
            slot(30, false, 50.0),
            slot(0, false, 1000.0),
            slot(40, false, 1.0),
        ];
        assert_eq!(over_limits(&slots, None, None), Vec::<usize>::new());
        // Idle for at least 10 s: slots 2 and 0 (never the running one, nothing for an empty one).
        assert_eq!(over_limits(&slots, None, Some(Duration::from_secs(10))), [2]);
        assert_eq!(over_limits(&slots, None, Some(Duration::from_secs(5))), [2, 0]);
        // 80 idle bytes, cap 45: the least recently used go first until at most 45 remain.
        assert_eq!(over_limits(&slots, Some(45), None), [2, 0]);
        assert_eq!(over_limits(&slots, Some(50), None), [2]);
        assert_eq!(over_limits(&slots, Some(80), None), Vec::<usize>::new());
        assert_eq!(over_limits(&slots, Some(0), None), [2, 0, 4]);
        // Both: the timer's slots count as gone for the cap.
        assert_eq!(
            over_limits(&slots, Some(10), Some(Duration::from_secs(10))),
            [2, 0, 4]
        );
        assert_eq!(
            over_limits(&slots, Some(40), Some(Duration::from_secs(10))),
            [2, 0]
        );
        assert_eq!(
            over_limits(&slots, Some(50), Some(Duration::from_secs(10))),
            [2]
        );
    }

    #[test]
    fn free_targets_skip_running_slots() {
        let slots = [slot(10, false, 1.0), slot(20, true, 1.0), slot(0, false, 1.0)];
        let (tx, _rx) = mpsc::channel();
        let job = |slot| FreeJob { slot, tx: tx.clone() };
        assert_eq!(job(None).targets(&slots), Ok(vec![0]));
        assert_eq!(job(Some(0)).targets(&slots), Ok(vec![0]));
        assert!(job(Some(1)).targets(&slots).unwrap_err().contains("running"));
        assert!(job(Some(3)).targets(&slots).is_err());
    }

    #[test]
    fn breakdown_accounts_for_the_whole_device() {
        let report = Report {
            loaded: true,
            timestamp: 0,
            free: 1000,
            total: 10000,
            tracked: 8000,
            weights: 5000,
            slots: vec![
                SlotReport { kv_bytes: 1000, snapshot_bytes: 200, tokens: 1, running: true, idle_seconds: 0.0 },
                SlotReport { kv_bytes: 700, snapshot_bytes: 100, tokens: 1, running: false, idle_seconds: 9.0 },
            ],
            store: None,
        };
        let v = report.to_json(&Limits::default());
        let c = &v["categories"];
        assert_eq!(
            (c["running_contexts"].as_u64(), c["idle_contexts"].as_u64(), c["snapshots"].as_u64()),
            (Some(1000), Some(700), Some(300))
        );
        assert_eq!(c["buffers"], 8000 - 5000 - 2000);
        assert_eq!(c["other"], 9000 - 8000);
        let sum: u64 = c.as_object().unwrap().values().map(|v| v.as_u64().unwrap()).sum();
        assert_eq!(sum, 10000);
        assert_eq!(v["freeing"], "drop");
    }

    #[test]
    fn settings_round_trip_per_model() {
        let dir = std::env::temp_dir().join(format!("quench6k-memory-{}", std::process::id()));
        let a = Setting { idle_context_gib: Some(8.0), idle_context_minutes: None };
        let b = Setting { idle_context_gib: None, idle_context_minutes: Some(30.0) };
        save_setting(&dir, "a", Some(a)).unwrap();
        save_setting(&dir, "b", Some(b)).unwrap();
        assert_eq!(load_setting(&dir, "a"), Some(a));
        assert_eq!(load_setting(&dir, "b"), Some(b));
        save_setting(&dir, "a", None).unwrap();
        assert_eq!(load_setting(&dir, "a"), None);
        assert_eq!(load_setting(&dir, "b"), Some(b));
        let limits = Limits::default();
        limits.init(Setting { idle_context_gib: Some(1.0), idle_context_minutes: Some(-1.0) }, None);
        assert_eq!(limits.get(), (Some(1 << 30), None));
        limits.init(Setting::default(), Some(b));
        assert_eq!(limits.get(), (None, Some(Duration::from_secs(1800))));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
