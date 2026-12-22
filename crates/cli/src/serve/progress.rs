//! Load progress for a parent process (`quench6k serve-models`). With `QUENCH6K_LOAD_PROGRESS` set to a
//! file path, the server writes its startup progress there as one JSON object, replaced atomically
//! every 200 ms until it serves:
//!
//! ```json
//! {"phase": "reading weights", "bytes": 4294967296, "elapsed": 12.4, "pid": 1234}
//! ```
//!
//! `phase` is one of [`PHASES`]; `bytes` counts model-file bytes read so far (every weight reader goes
//! through `quench6k_engine::fileio`); `elapsed` is seconds since the process started. A start that
//! fails writes `{"phase": "failed", "failed_in": phase, "error": ...}` before the process exits. Without the variable
//! nothing is written; the phases cost an atomic store each.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// The phases, in order.
pub(super) const PHASES: [&str; 7] = [
    "starting",
    "reading weights",
    "building",
    "sizing context",
    "opening",
    "ready",
    "failed",
];
pub(super) const STARTING: usize = 0;
pub(super) const READING: usize = 1;
pub(super) const BUILDING: usize = 2;
pub(super) const SIZING: usize = 3;
pub(super) const OPENING: usize = 4;
pub(super) const READY: usize = 5;
const FAILED: usize = 6;

/// The environment variable naming the progress file.
pub(crate) const ENV: &str = "QUENCH6K_LOAD_PROGRESS";

static PHASE: AtomicUsize = AtomicUsize::new(STARTING);
static START: OnceLock<Instant> = OnceLock::new();
static ERROR: OnceLock<String> = OnceLock::new();
/// The phase a failed start failed in.
static FAILED_IN: AtomicUsize = AtomicUsize::new(STARTING);
/// The file, once [`start`] found the variable; writes hold the lock (the reporter and [`failed`]).
static FILE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Enters a phase. Once ready or failed, the phase stays (a reload after an idle unload passes
/// through the loading phases again, unreported).
pub(super) fn set(phase: usize) {
    let _ = PHASE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |p| (p < READY).then_some(phase));
}

fn snapshot() -> Value {
    let phase = PHASE.load(Ordering::Relaxed).min(FAILED);
    let mut v = json!({
        "phase": PHASES[phase],
        "bytes": quench6k_engine::fileio::bytes_read(),
        "elapsed": (START.get().map_or(0.0, |t| t.elapsed().as_secs_f64()) * 10.0).round() / 10.0,
        "pid": std::process::id(),
    });
    if let Some(e) = ERROR.get() {
        v["error"] = json!(e);
        v["failed_in"] = json!(PHASES[FAILED_IN.load(Ordering::Relaxed).min(FAILED)]);
    }
    v
}

/// Replaces `path` with `value` (a reader sees the old or the new object, never a part).
fn write(path: &Path, value: &Value) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, value.to_string())?;
    std::fs::rename(&tmp, path)
}

/// Writes the progress file (when there is one); false once there is nothing more to report.
fn report() -> bool {
    let file = FILE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = file.as_ref() else { return false };
    let v = snapshot();
    if let Err(e) = write(path, &v) {
        eprintln!("writing load progress to {}: {e}", path.display());
    }
    PHASE.load(Ordering::Relaxed) < READY
}

/// Starts the clock and, with [`ENV`] set, the reporter thread.
pub(super) fn start() {
    let _ = START.set(Instant::now());
    let Some(path) = std::env::var_os(ENV).filter(|p| !p.is_empty()) else { return };
    *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(PathBuf::from(path));
    let _ = std::thread::Builder::new().name("load-progress".into()).spawn(|| {
        while report() {
            std::thread::sleep(Duration::from_millis(200));
        }
    });
}

/// Reports a failed start (the process is about to exit).
pub(super) fn failed(e: &anyhow::Error) {
    FAILED_IN.store(PHASE.swap(FAILED, Ordering::Relaxed), Ordering::Relaxed);
    let _ = ERROR.set(format!("{e:#}"));
    report();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_stop_at_ready() {
        // The statics are process-wide: this is the only test that moves them.
        set(READING);
        assert_eq!(snapshot()["phase"], "reading weights");
        set(BUILDING);
        set(READY);
        set(READING);
        assert_eq!(snapshot()["phase"], "ready");
        let dir = std::env::temp_dir().join(format!("quench6k-progress-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("p.json");
        write(&path, &snapshot()).unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(v["phase"], "ready");
        assert!(v["bytes"].is_u64() && v["pid"].is_u64());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
