//! Stored contexts for prefix reuse beyond the GPU-resident conversation: each entry is the complete
//! sequence state at a prompt position (recurrent state, position table and attention caches up to
//! it) keyed by its tokens. New entries are persisted eagerly by a bounded background writer and leave
//! host memory once written: reads map the file, so the kernel's page cache holds recently used
//! contexts and gives the memory back under pressure. Without a disk tier entries stay in host memory
//! up to a byte budget. Disk entries survive restarts and are indexed at startup. The
//! disk tier is kept within a size and an age limit by deleting the least recently used files; a file's
//! modification time is its entry's last use, so the order survives restarts. Entries of a model
//! variant (a steering strength, an adapter) carry its tag and only match prompts of that variant.
//! An entry may carry metadata of its writer's (`meta`, kept in the file's header). Stored contexts are
//! conversation data: the store refuses a directory inside a git checkout.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, ensure};

#[derive(Clone, Debug, Default)]
pub struct StoreOptions {
    /// Host memory for entries not yet written to disk; without `dir`, for all entries (0: none).
    pub host_bytes: usize,
    /// Directory for the disk tier and persistence (None: no disk tier).
    pub dir: Option<PathBuf>,
    /// Most bytes of context files in `dir`, including those of other models (0: no limit).
    pub disk_bytes: usize,
    /// Context files unused for longer are deleted (None: no limit).
    pub max_age: Option<Duration>,
    /// Identity of the model and numerics; entries written under another identity are ignored.
    pub model_id: String,
}

/// A store's entries and bytes per tier ([`ContextStore::usage`]).
#[derive(Clone, Debug, Default)]
pub struct StoreUsage {
    pub entries: usize,
    /// Bytes of entries in host memory, and the most it holds.
    pub host_bytes: usize,
    pub host_limit: usize,
    /// Whether there is a disk tier, and the bytes of this model's entries in it.
    pub disk: bool,
    pub disk_bytes: usize,
}

struct Entry {
    id: usize,
    tokens: Vec<i32>,
    /// The model variant the state was computed with ("" for the base model).
    variant: String,
    /// The writer's metadata ("" for none).
    meta: String,
    bytes: usize,
    /// The data in host memory (until written, with a disk tier), and its file; at least one of them.
    host: Option<Arc<Vec<u8>>>,
    pending: bool,
    disk_evicted: bool,
    write_error: Option<String>,
    /// Removed while its write was in flight: deleted once the write completes.
    doomed: bool,
    file: Option<PathBuf>,
    /// Last written or loaded.
    used: SystemTime,
}

impl Entry {
    fn file_bytes(&self) -> usize {
        self.bytes + 4 * self.tokens.len()
    }
}

pub struct ContextStore {
    opts: StoreOptions,
    entries: Vec<Entry>,
    /// Context files of other models or numerics (path, bytes, modified), oldest first: deleted before
    /// any entry.
    foreign: Vec<(PathBuf, usize, SystemTime)>,
    writer: Option<DiskWriter>,
    next_id: usize,
    host_bytes: usize,
    written_bytes: usize,
    /// A completion (including one collected by get or insert) can unblock the writer.
    maintenance_due: bool,
    next_expiry: Option<SystemTime>,
}

/// One bounded disk task; its buffer remains owned and accounted for by its host-tier entry.
type WriteTask = Box<dyn FnOnce() -> WriteResult + Send>;

struct WriteResult {
    id: usize,
    path: PathBuf,
    result: Result<()>,
}

struct DiskWriter {
    tx: Option<mpsc::SyncSender<WriteTask>>,
    rx: mpsc::Receiver<WriteResult>,
    thread: Option<std::thread::JoinHandle<()>>,
    busy: bool,
}

impl DiskWriter {
    fn new() -> Result<Self> {
        Self::with_executor(|job| job())
    }

    fn with_executor(
        mut run: impl FnMut(WriteTask) -> WriteResult + Send + 'static,
    ) -> Result<Self> {
        let (tx, jobs) = mpsc::sync_channel::<WriteTask>(1);
        let (done, rx) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("context-writer".into())
            .spawn(move || {
                while let Ok(job) = jobs.recv() {
                    if done.send(run(job)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            rx,
            thread: Some(thread),
            busy: false,
        })
    }

    fn submit(&mut self, task: WriteTask) -> Result<()> {
        anyhow::ensure!(!self.busy, "context writer already busy");
        self.tx
            .as_ref()
            .unwrap()
            .try_send(task)
            .map_err(|_| anyhow::anyhow!("context writer queue unavailable"))?;
        self.busy = true;
        Ok(())
    }

    fn completion(&mut self, wait: bool) -> Result<Option<WriteResult>> {
        if !self.busy {
            return Ok(None);
        }
        let result = if wait {
            Some(self.rx.recv().context("context writer stopped")?)
        } else {
            match self.rx.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("context writer stopped"),
            }
        };
        if result.is_some() {
            self.busy = false;
        }
        Ok(result)
    }
}

impl Drop for DiskWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn slow_io(start: Instant) -> bool {
    start.elapsed() >= Duration::from_millis(100) || std::env::var_os("QUENCH6K_TIMING").is_some()
}

const MAGIC: &[u8; 8] = b"SQCTX01\0";

/// A stored context's data: its host copy or its mapped file.
pub enum ContextData {
    Host(Arc<Vec<u8>>),
    File { map: memmap2::Mmap, offset: usize },
}

impl ContextData {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Host(data) => data,
            Self::File { map, offset } => &map[*offset..],
        }
    }
}

impl ContextStore {
    pub fn open(opts: StoreOptions) -> Result<Self> {
        let mut entries = Vec::new();
        let mut foreign = Vec::new();
        if let Some(dir) = &opts.dir {
            ensure!(
                !inside_checkout(dir),
                "context directory {} is inside a git checkout: stored contexts are conversation data and must not get near a repository",
                dir.display()
            );
            std::fs::create_dir_all(dir)
                .with_context(|| format!("context directory {}", dir.display()))?;
            for e in std::fs::read_dir(dir)? {
                let path = e?.path();
                match path.extension().and_then(|x| x.to_str()) {
                    Some("ctx") => {}
                    // Another store may still be writing in this directory.
                    Some("tmp") => {
                        if std::fs::metadata(&path)
                            .and_then(|m| m.modified())
                            .is_ok_and(|t| t.elapsed().is_ok_and(|age| age >= Duration::from_secs(86400)))
                        {
                            let _ = std::fs::remove_file(&path);
                        }
                        continue;
                    }
                    _ => continue,
                }
                let meta = std::fs::metadata(&path)?;
                let used = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                match read_header(&path) {
                    Ok(Header { model_id, tokens, bytes, meta: header_meta }) => match variant_of(&model_id, &opts.model_id) {
                        Some(variant) => entries.push(Entry {
                            id: entries.len(),
                            pending: false,
                            disk_evicted: false,
                            write_error: None,
                            doomed: false,
                            tokens,
                            variant: variant.to_string(),
                            meta: header_meta,
                            bytes,
                            host: None,
                            file: Some(path),
                            used,
                        }),
                        None => foreign.push((path, meta.len() as usize, used)),
                    },
                    Err(e) => eprintln!("ignoring context file {}: {e:#}", path.display()),
                }
            }
        }
        foreign.sort_by_key(|f| f.2);
        let next_id = entries.len();
        let writer = if opts.dir.is_some() {
            Some(DiskWriter::new()?)
        } else {
            None
        };
        let mut store = Self {
            next_id,
            host_bytes: 0,
            written_bytes: entries.iter().map(Entry::file_bytes).sum(),
            maintenance_due: false,
            next_expiry: None,
            writer,
            opts,
            entries,
            foreign,
        };
        store.trim_disk();
        Ok(store)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn enabled(&self) -> bool {
        self.opts.host_bytes > 0 || self.opts.dir.is_some()
    }

    /// Entries and bytes per tier.
    pub fn usage(&self) -> StoreUsage {
        StoreUsage {
            entries: self.entries.len(),
            host_bytes: self.host_bytes,
            host_limit: self.opts.host_bytes,
            disk: self.opts.dir.is_some(),
            disk_bytes: self.written_bytes,
        }
    }

    /// The entry of `variant` with the longest token prefix of `prompt` (shorter than the prompt):
    /// (stable entry ID, length).
    pub fn best(&self, prompt: &[i32], variant: &str) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .filter(|e| {
                !e.doomed
                    && e.variant == variant
                    && e.tokens.len() < prompt.len()
                    && prompt.starts_with(&e.tokens)
            })
            .max_by_key(|e| e.tokens.len())
            .map(|e| (e.id, e.tokens.len()))
    }

    /// The entry of `variant` holding exactly `tokens`.
    pub fn entry_id(&self, tokens: &[i32], variant: &str) -> Option<usize> {
        self.entries.iter().find(|e| !e.doomed && e.variant == variant && e.tokens == tokens).map(|e| e.id)
    }

    /// Tokens of entry `id` (None: gone).
    pub fn stored_tokens(&self, id: usize) -> Option<usize> {
        self.entries.iter().find(|e| e.id == id && !e.doomed).map(|e| e.tokens.len())
    }

    /// The entries of `variant`: (stable ID, tokens, metadata), for writers that match prompts themselves.
    pub fn entries(&self, variant: &str) -> impl Iterator<Item = (usize, &[i32], &str)> {
        let variant = variant.to_string();
        self.entries
            .iter()
            .filter(move |e| !e.doomed && e.variant == variant)
            .map(|e| (e.id, e.tokens.as_slice(), e.meta.as_str()))
    }

    /// The metadata of entry `id`.
    pub fn meta(&self, id: usize) -> Option<&str> {
        self.entries.iter().find(|e| e.id == id && !e.doomed).map(|e| e.meta.as_str())
    }

    /// Forgets entry `id` and deletes its file (an entry being written: once written).
    pub fn remove(&mut self, id: usize) -> Result<()> {
        self.poll_io(false)?;
        let Ok(i) = self.index(id) else { return Ok(()) };
        if self.entries[i].pending {
            self.entries[i].doomed = true;
            return Ok(());
        }
        let file = self.entries[i].file.clone();
        self.remove_entry(i);
        if let Some(path) = file
            && let Err(e) = std::fs::remove_file(&path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!("deleting context file {}: {e}", path.display());
        }
        Ok(())
    }

    /// Check before allocating host memory or transferring the state off the GPU.
    pub(crate) fn can_store(&self, tokens: usize, bytes: usize) -> bool {
        bytes <= self.opts.host_bytes || (self.opts.dir.is_some()
            && (self.opts.disk_bytes == 0 || bytes + 4 * tokens <= self.opts.disk_bytes))
    }

    /// Adds an immutable host entry and starts eager background persistence. The writer shares this
    /// allocation; queued/in-flight bytes still count against the host budget until writing finishes.
    /// Returns the stable ID if retained, or None if neither tier can hold the entry.
    pub fn insert(&mut self, tokens: Vec<i32>, variant: &str, data: Vec<u8>) -> Result<Option<usize>> {
        self.insert_meta(tokens, variant, String::new(), data)
    }

    /// [`ContextStore::insert`] with the writer's metadata (kept in the file's header).
    pub fn insert_meta(&mut self, tokens: Vec<i32>, variant: &str, meta: String, data: Vec<u8>) -> Result<Option<usize>> {
        let bytes = data.len();
        if !self.can_store(tokens.len(), bytes) {
            return Ok(None);
        }
        self.poll_io(false)?;
        // Make room before committing the new allocation. A failed spill must not leave another
        // entry behind on every subsequent insertion attempt.
        self.evict_to(self.opts.host_bytes.saturating_sub(bytes))?;
        let id = self.next_id;
        self.next_id += 1;
        self.host_bytes += bytes;
        self.entries.push(Entry {
            id,
            tokens,
            variant: variant.to_string(),
            meta,
            bytes,
            host: Some(Arc::new(data)),
            file: None,
            used: SystemTime::now(),
            pending: false,
            disk_evicted: false,
            write_error: None,
            doomed: false,
        });
        let result = self.schedule_write().and_then(|()| self.evict());
        if result.is_err() {
            if let Some(i) = self.entries.iter().position(|e| e.id == id && !e.pending) {
                self.remove_entry(i);
            }
        }
        result?;
        Ok(self.index(id).ok().map(|_| id))
    }

    /// Returns an entry by its stable ID: its host copy, or else its file mapped (read through the page
    /// cache, so loading uses no memory of the process's own).
    pub fn get(&mut self, id: usize) -> Result<(Vec<i32>, ContextData)> {
        self.poll_io(false)?;
        let i = self.index(id)?;
        self.entries[i].used = SystemTime::now();
        self.maintenance_due |= self.entries[i].disk_evicted;
        self.entries[i].disk_evicted = false;
        let e = &self.entries[i];
        let data = match (&e.host, &e.file) {
            (Some(host), _) => ContextData::Host(host.clone()),
            (None, Some(path)) => map_data(path, &file_model_id(&self.opts.model_id, &e.variant), e)?,
            (None, None) => anyhow::bail!("context has neither host data nor a disk file"),
        };
        if let Some(path) = &self.entries[i].file {
            if let Err(err) = std::fs::File::options()
                .write(true)
                .open(path)
                .and_then(|f| f.set_modified(self.entries[i].used))
            {
                eprintln!("marking context file {} as used: {err}", path.display());
            }
        }
        Ok((self.entries[i].tokens.clone(), data))
    }

    fn index(&self, id: usize) -> Result<usize> {
        self.entries
            .iter()
            .position(|e| e.id == id)
            .context("context entry is no longer available")
    }

    /// Collect completed writes and keep the eager writer busy, without waiting on disk I/O.
    pub fn poll(&mut self) -> Result<()> {
        self.poll_io(false)?;
        if self.maintenance_due || self.next_expiry.is_some_and(|t| SystemTime::now() >= t) {
            self.schedule_write()?;
            self.trim_disk();
            self.maintenance_due = false;
        }
        Ok(())
    }

    fn poll_io(&mut self, wait: bool) -> Result<()> {
        let result = match &mut self.writer {
            Some(writer) => writer.completion(wait)?,
            None => None,
        };
        if let Some(result) = result {
            self.maintenance_due = true;
            let i = self.index(result.id)?;
            self.entries[i].pending = false;
            if self.entries[i].doomed {
                self.remove_entry(i);
                if let Err(e) = std::fs::remove_file(&result.path)
                    && e.kind() != std::io::ErrorKind::NotFound
                {
                    eprintln!("deleting context file {}: {e}", result.path.display());
                }
                return Ok(());
            }
            match result.result {
                Ok(()) => {
                    let e = &mut self.entries[i];
                    // A request may have reused the host entry while the writer was working.
                    if let Err(err) = std::fs::File::options()
                        .write(true)
                        .open(&result.path)
                        .and_then(|f| f.set_modified(e.used))
                    {
                        eprintln!(
                            "marking context file {} as used: {err}",
                            result.path.display()
                        );
                    }
                    self.host_bytes -= e.bytes;
                    self.written_bytes += e.file_bytes();
                    e.file = Some(result.path);
                    // Reads map the file from now on.
                    e.host = None;
                }
                Err(err) => {
                    let message = format!("persisting context {}: {err:#}", result.path.display());
                    self.entries[i].write_error = Some(message.clone());
                    anyhow::bail!("{message}");
                }
            }
        }
        Ok(())
    }

    fn fits_disk(&self, e: &Entry) -> bool {
        self.opts.disk_bytes == 0 || e.file_bytes() <= self.opts.disk_bytes
    }

    fn start_write(&mut self, id: usize) -> Result<()> {
        let i = self.index(id)?;
        let e = &self.entries[i];
        let dir = self.opts.dir.as_ref().context("disk cache disabled")?;
        let tokens = e.tokens.clone();
        let model_id = file_model_id(&self.opts.model_id, &e.variant);
        let path = dir.join(file_name(&tokens, &model_id));
        let data = e.host.as_ref().context("context has no host data")?.clone();
        let meta = e.meta.clone();
        let used = e.used;
        let bytes = e.bytes;
        self.writer
            .as_mut()
            .context("disk writer unavailable")?
            .submit(Box::new(move || {
                let start = Instant::now();
                let result = write_file(&path, &model_id, &tokens, &meta, data.as_slice(), used);
                if slow_io(start) {
                    eprintln!(
                        "cache disk write: {} MiB in {:.3}s{}",
                        bytes >> 20,
                        start.elapsed().as_secs_f64(),
                        if result.is_err() { " (failed)" } else { "" }
                    );
                }
                WriteResult { id, path, result }
            }))?;
        self.entries[i].pending = true;
        // Reserve the in-flight file's bytes against the disk budget as well.
        self.trim_disk();
        Ok(())
    }

    fn schedule_write(&mut self) -> Result<()> {
        if self.writer.as_ref().is_none_or(|w| w.busy) {
            return Ok(());
        }
        let id = self
            .entries
            .iter()
            .filter(|e| {
                e.host.is_some()
                    && e.file.is_none()
                    && !e.pending
                    && !e.doomed
                    && !e.disk_evicted
                    && e.write_error.is_none()
                    && self.fits_disk(e)
            })
            .min_by_key(|e| e.used)
            .map(|e| e.id);
        if let Some(id) = id {
            self.start_write(id)?;
        }
        Ok(())
    }

    fn ensure_file(&mut self, id: usize) -> Result<()> {
        loop {
            self.poll_io(false)?;
            let e = &self.entries[self.index(id)?];
            if e.file.is_some() {
                return Ok(());
            }
            if let Some(err) = &e.write_error {
                anyhow::bail!("{err}");
            }
            if self.writer.as_ref().is_some_and(|w| w.busy) {
                let start = Instant::now();
                self.poll_io(true)?;
                if slow_io(start) {
                    eprintln!(
                        "cache writer backpressure: {:.3}s",
                        start.elapsed().as_secs_f64()
                    );
                }
            } else {
                self.start_write(id)?;
            }
        }
    }

    fn remove_entry(&mut self, i: usize) {
        let e = self.entries.remove(i);
        debug_assert!(!e.pending);
        if e.host.is_some() {
            self.host_bytes -= e.bytes;
        }
        if e.file.is_some() {
            self.written_bytes -= e.file_bytes();
        }
    }

    fn disk_bytes(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.file.is_some() || e.pending)
            .map(Entry::file_bytes)
            .sum::<usize>()
            + self.foreign.iter().map(|f| f.1).sum::<usize>()
    }

    /// Keep host memory bounded. Pending writes retain their host allocation; if disk cannot keep
    /// up, explicit backpressure waits for completion rather than growing an unbounded queue.
    fn evict(&mut self) -> Result<()> {
        self.evict_to(self.opts.host_bytes)
    }

    fn evict_to(&mut self, budget: usize) -> Result<()> {
        while self.host_bytes > budget {
            self.poll_io(false)?;
            if self.host_bytes <= budget {
                break;
            }
            let Some(id) = self
                .entries
                .iter()
                .filter(|e| e.host.is_some())
                .min_by_key(|e| e.used)
                .map(|e| e.id)
            else {
                break;
            };
            let i = self.index(id)?;
            if self.entries[i].doomed {
                // Removed while being written: its memory goes once the write completes.
                self.poll_io(true)?;
                continue;
            }
            if self.opts.dir.is_none()
                || self.entries[i].disk_evicted
                || !self.fits_disk(&self.entries[i])
            {
                if self.entries[i].pending {
                    self.poll_io(true)?;
                    continue;
                }
                self.remove_entry(i);
            } else {
                self.ensure_file(id)?;
                self.trim_disk();
            }
        }
        self.schedule_write()?;
        Ok(())
    }

    /// Deletes context files until the disk tier fits its size and age limits: other models' files first
    /// (oldest first), then the least recently used entries' (an entry whose data is also in host memory
    /// stays, without its file).
    fn trim_disk(&mut self) {
        let cutoff = self
            .opts
            .max_age
            .and_then(|a| SystemTime::now().checked_sub(a));
        let expired = |used: SystemTime| cutoff.is_some_and(|c| used < c);
        let mut total = self.disk_bytes();
        loop {
            let over = self.opts.disk_bytes > 0 && total > self.opts.disk_bytes;
            let (path, bytes) = if self.foreign.first().is_some_and(|f| over || expired(f.2)) {
                let (path, bytes, _) = self.foreign.remove(0);
                (path, bytes)
            } else {
                let Some(i) = self
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.file.is_some())
                    .min_by_key(|(_, e)| e.used)
                    .map(|(i, _)| i)
                else {
                    break;
                };
                if !over && !expired(self.entries[i].used) {
                    break;
                }
                let bytes = self.entries[i].file_bytes();
                let path = self.entries[i].file.take().unwrap();
                self.written_bytes -= bytes;
                self.entries[i].disk_evicted = true;
                if self.entries[i].host.is_none() {
                    self.remove_entry(i);
                }
                (path, bytes)
            };
            if let Err(e) = std::fs::remove_file(&path)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                eprintln!("deleting context file {}: {e}", path.display());
            }
            total -= bytes;
        }
        // A read can postpone expiry. Waking once at the earlier deadline is harmless.
        self.next_expiry = self.opts.max_age.and_then(|age| {
            self.entries.iter().filter(|e| e.file.is_some()).map(|e| e.used)
                .chain(self.foreign.first().map(|f| f.2))
                .min()?.checked_add(age)
        });
    }

    /// Drain background writes and persist each eligible host entry once before shutdown.
    pub fn persist(&mut self) -> Result<()> {
        if self.opts.dir.is_none() {
            return Ok(());
        }
        self.poll_io(false)?;
        let ids: Vec<_> = self
            .entries
            .iter()
            .filter(|e| {
                e.host.is_some() && e.file.is_none() && !e.disk_evicted && !e.doomed && self.fits_disk(e)
            })
            .map(|e| e.id)
            .collect();
        for id in ids {
            self.ensure_file(id)?;
        }
        if self.writer.as_ref().is_some_and(|w| w.busy) {
            self.poll_io(true)?;
        }
        self.trim_disk();
        Ok(())
    }
}

/// Copies device ranges (address, bytes) one after another into host memory (pageable: the store writes
/// it to disk and frees it; the host link is the bound anyway).
pub fn download(s: &quench6k_cuda::Stream, pieces: &[(u64, usize)]) -> Result<Vec<u8>> {
    let total = pieces.iter().map(|p| p.1).sum();
    let mut buf = vec![0u8; total];
    let mut off = 0;
    for &(addr, bytes) in pieces {
        if bytes > 0 {
            unsafe { s.copy_d2h(buf.as_mut_ptr().add(off), addr, bytes)? };
        }
        off += bytes;
    }
    s.synchronize()?;
    Ok(buf)
}

/// Bytes a [`Background`] copy moves at a time (it stops between them when cancelled).
const BACKGROUND_PART: usize = 16 << 20;

/// A [`download`] or [`upload`] on a thread and a stream of their own, after the work queued on a stream so far:
/// the caller's thread goes on (the host link copies beside the caller's kernels). The device ranges must stay
/// valid, and untouched by other work, until it is done or dropped; dropping it waits for the part being copied
/// (at most [`BACKGROUND_PART`] bytes) and leaves the rest.
pub struct Background<T: Send + 'static> {
    handle: Option<std::thread::JoinHandle<Result<T>>>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

/// Copies `bytes` at `off` of the pieces' concatenation in parts (`copy(piece address + at, host offset, n)`),
/// stopping when `stop` is set.
fn copy_parts(s: &quench6k_cuda::Stream, pieces: &[(u64, usize)], stop: &std::sync::atomic::AtomicBool, mut copy: impl FnMut(u64, usize, usize) -> Result<()>) -> Result<()> {
    let mut off = 0;
    for &(addr, bytes) in pieces {
        let mut done = 0;
        while done < bytes {
            ensure!(!stop.load(std::sync::atomic::Ordering::Relaxed), "cancelled");
            let n = (bytes - done).min(BACKGROUND_PART);
            copy(addr + done as u64, off + done, n)?;
            s.synchronize()?;
            done += n;
        }
        off += bytes;
    }
    Ok(())
}

impl<T: Send + 'static> Background<T> {
    fn spawn(after: &quench6k_cuda::Stream, name: &str, f: impl FnOnce(&quench6k_cuda::Stream, &std::sync::atomic::AtomicBool) -> Result<T> + Send + 'static) -> Result<Self> {
        let ready = quench6k_cuda::Event::new()?;
        ready.record(after)?;
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = cancel.clone();
        let handle = std::thread::Builder::new().name(name.into()).spawn(move || -> Result<T> {
            quench6k_cuda::set_device(0)?;
            let s = quench6k_cuda::Stream::new()?;
            s.wait(&ready)?;
            f(&s, &stop)
        })?;
        Ok(Self { handle: Some(handle), cancel })
    }

    /// Whether the copy is over (its result is ready for [`Background::wait`]).
    pub fn done(&self) -> bool {
        self.handle.as_ref().is_none_or(|h| h.is_finished())
    }

    /// Waits for the copy.
    pub fn wait(mut self) -> Result<T> {
        let h = self.handle.take().expect("background copy");
        h.join().map_err(|_| anyhow::anyhow!("the context copy thread panicked"))?
    }
}

impl Background<Vec<u8>> {
    /// [`download`] of `pieces` (device address, bytes) after the work queued on `after`.
    pub fn download(after: &quench6k_cuda::Stream, pieces: Vec<(u64, usize)>) -> Result<Self> {
        Self::spawn(after, "context-save", move |s, stop| {
            let total = pieces.iter().map(|p| p.1).sum();
            let mut buf = vec![0u8; total];
            let ptr = buf.as_mut_ptr();
            copy_parts(s, &pieces, stop, |dev, host, n| unsafe { s.copy_d2h(ptr.add(host), dev, n) })?;
            Ok(buf)
        })
    }
}

impl Background<()> {
    /// [`upload`] of `data` into `pieces` after the work queued on `after` (the work queued there later must not
    /// read them before the copy is done).
    pub fn upload(after: &quench6k_cuda::Stream, data: ContextData, pieces: Vec<(u64, usize)>) -> Result<Self> {
        ensure!(data.as_slice().len() == pieces.iter().map(|p| p.1).sum::<usize>(), "stored context of {} bytes for {} pieces", data.as_slice().len(), pieces.len());
        Self::spawn(after, "context-restore", move |s, stop| {
            let src = data.as_slice();
            copy_parts(s, &pieces, stop, |dev, host, n| unsafe { s.copy_h2d(dev, src.as_ptr().add(host), n) })
        })
    }
}

impl<T: Send + 'static> Drop for Background<T> {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = h.join();
        }
    }
}

/// Copies `data` back into device ranges laid out as [`download`] read them.
pub fn upload(s: &quench6k_cuda::Stream, data: &[u8], pieces: &[(u64, usize)]) -> Result<()> {
    ensure!(data.len() == pieces.iter().map(|p| p.1).sum::<usize>(), "stored context of {} bytes for {} pieces", data.len(), pieces.len());
    let mut off = 0;
    for &(addr, bytes) in pieces {
        if bytes > 0 {
            unsafe { s.copy_h2d(addr, data.as_ptr().add(off), bytes)? };
        }
        off += bytes;
    }
    s.synchronize()
}

/// Namespace the token hash by the complete model and variant identity.
fn file_name(tokens: &[i32], model_id: &str) -> String {
    let h = tokens
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .chain(model_id.bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
        });
    format!("{h:016x}.ctx")
}

/// The identity a variant's files are written under: the model's, plus "+variant".
fn file_model_id(model_id: &str, variant: &str) -> String {
    if variant.is_empty() {
        model_id.to_string()
    } else {
        format!("{model_id}+{variant}")
    }
}

/// The variant of a file written under `file_id`, when it belongs to `model_id`.
fn variant_of<'a>(file_id: &'a str, model_id: &str) -> Option<&'a str> {
    if file_id == model_id {
        return Some("");
    }
    file_id
        .strip_prefix(model_id)
        .and_then(|rest| rest.strip_prefix('+'))
}

/// File: magic, u64 header length, JSON header {model_id, tokens, bytes[, meta]}, token ids (i32 LE),
/// data. Its modification time is `used`, the entry's last use.
fn write_file(
    path: &Path,
    model_id: &str,
    tokens: &[i32],
    meta: &str,
    data: &[u8],
    used: SystemTime,
) -> Result<()> {
    let mut header = serde_json::json!({"model_id": model_id, "tokens": tokens.len(), "bytes": data.len()});
    if !meta.is_empty() {
        header["meta"] = meta.into();
    }
    let header = header.to_string();
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "{}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(MAGIC)?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header.as_bytes())?;
        for t in tokens {
            f.write_all(&t.to_le_bytes())?;
        }
        f.write_all(data)?;
        f.into_inner()
            .map_err(|e| e.into_error())?
            .set_modified(used)?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// The token IDs a context file holds (the conversation, as the model saw it).
pub fn file_tokens(path: &Path) -> Result<Vec<i32>> {
    Ok(read_header(path)?.tokens)
}

/// Whether `dir` (or the directory it would be created in) lies inside a git checkout.
pub fn inside_checkout(dir: &Path) -> bool {
    let Ok(abs) = std::path::absolute(dir) else { return false };
    abs.ancestors().any(|a| a.join(".git").exists())
}

/// A context file's header and tokens.
struct Header {
    model_id: String,
    tokens: Vec<i32>,
    bytes: usize,
    meta: String,
}

fn read_header(path: &Path) -> Result<Header> {
    read_header_from(&std::fs::File::open(path)?)
}

fn read_header_from(file: &std::fs::File) -> Result<Header> {
    let size = file.metadata()?.len();
    let mut f = std::io::BufReader::new(file);
    let mut head = [0u8; 16];
    f.read_exact(&mut head)?;
    ensure!(&head[..8] == MAGIC, "not a quench6k context file");
    let len = u64::from_le_bytes(head[8..].try_into().unwrap());
    ensure!(len <= size - 16, "truncated context header");
    let mut header = vec![0u8; len.try_into()?];
    f.read_exact(&mut header)?;
    let h: serde_json::Value = serde_json::from_slice(&header)?;
    let tokens = h["tokens"].as_u64().context("tokens")?;
    let bytes = h["bytes"].as_u64().context("bytes")?;
    let token_bytes = tokens.checked_mul(4).context("context token count overflow")?;
    ensure!(
        token_bytes.checked_add(bytes) == Some(size - 16 - len),
        "inconsistent context file length"
    );
    let mut raw = vec![0u8; token_bytes.try_into()?];
    f.read_exact(&mut raw)?;
    let tokens = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok(Header {
        model_id: h["model_id"].as_str().context("model_id")?.to_owned(),
        tokens,
        bytes: bytes.try_into()?,
        meta: h["meta"].as_str().unwrap_or_default().to_owned(),
    })
}

/// Check the identity on the same open file we map, even if a writer replaced the path since indexing.
fn map_data(path: &Path, expected: &str, entry: &Entry) -> Result<ContextData> {
    let f = std::fs::File::open(path)?;
    let Header { model_id, tokens, bytes, .. } = read_header_from(&f)?;
    ensure!(
        model_id == expected && tokens == entry.tokens && bytes == entry.bytes,
        "context file {} changed since indexing", path.display()
    );
    // Safety: writers replace files by rename and never modify an existing mapping.
    let map = unsafe { memmap2::Mmap::map(&f)? };
    let offset = map.len().checked_sub(bytes).context("truncated context")?;
    let _ = map.advise(memmap2::Advice::Sequential);
    Ok(ContextData::File { map, offset })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(bytes: usize, fill: u8) -> Vec<u8> {
        vec![fill; bytes]
    }

    fn files(dir: &Path) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        v.sort();
        v
    }

    fn age(path: &Path, days: u64) {
        let t = SystemTime::now() - Duration::from_secs(days * 86400);
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(t)
            .unwrap();
    }

    #[test]
    fn disk_tier_limits() {
        let dir = std::env::temp_dir().join(format!("quench6k-store-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("left.tmp"), b"partial").unwrap();
        age(&dir.join("left.tmp"), 2);
        let opts = |disk_bytes, max_age| StoreOptions {
            host_bytes: 1000,
            dir: Some(dir.clone()),
            disk_bytes,
            max_age,
            model_id: "m".into(),
        };
        // A file of another model, written by a store with another identity.
        let mut other = ContextStore::open(StoreOptions {
            model_id: "other".into(),
            ..opts(0, None)
        })
        .unwrap();
        other.insert(vec![9], "", data(1000, 9)).unwrap();
        other.persist().unwrap();
        let other_file = files(&dir)
            .into_iter()
            .find(|p| p.extension().unwrap() == "ctx")
            .unwrap();
        age(&other_file, 1);

        // Each entry is 1000 bytes + 4 per token; the host tier holds one.
        let mut st = ContextStore::open(opts(3000, None)).unwrap();
        assert!(
            !dir.join("left.tmp").exists(),
            "a partial write is cleaned up"
        );
        assert_eq!(st.len(), 0);
        st.insert(vec![1], "", data(1000, 1)).unwrap();
        st.persist().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        st.insert(vec![1, 2], "", data(1000, 2)).unwrap();
        st.persist().unwrap();
        assert!(
            !other_file.exists(),
            "foreign files leave first as disk space is reserved"
        );
        assert_eq!(files(&dir).len(), 2);
        // Renew [1] before the next eager write, making [1, 2] the disk LRU.
        let (id, _) = st.best(&[1, 7], "").unwrap();
        assert_eq!(st.get(id).unwrap().1.as_slice()[0], 1);
        std::thread::sleep(Duration::from_millis(20));
        st.insert(vec![4], "", data(1000, 4)).unwrap();
        st.persist().unwrap();
        assert!(st.best(&[4, 5], "").is_some_and(|(_, n)| n == 1));
        assert!(
            st.best(&[1, 2, 5], "").is_some_and(|(_, n)| n == 1),
            "[1, 2] was deleted"
        );
        assert_eq!(files(&dir).len(), 2);
        drop(st);

        // At startup the order comes from the files' modification times; an age limit deletes old ones.
        let mut names = files(&dir);
        names.retain(|p| p.extension().unwrap() == "ctx");
        let st = ContextStore::open(opts(0, None)).unwrap();
        assert_eq!(st.len(), 2);
        drop(st);
        age(&names[0], 10);
        let st = ContextStore::open(opts(0, Some(Duration::from_secs(5 * 86400)))).unwrap();
        assert_eq!(st.len(), 1);
        assert!(!names[0].exists() && names[1].exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn test_store(name: &str, host_bytes: usize, disk_bytes: usize) -> (ContextStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!("quench6k-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ContextStore::open(StoreOptions {
            host_bytes,
            disk_bytes,
            dir: Some(dir.clone()),
            model_id: "test".into(),
            ..Default::default()
        })
        .unwrap();
        (store, dir)
    }

    fn blocked_writer() -> (DiskWriter, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (started, ready) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let mut first = true;
        let writer = DiskWriter::with_executor(move |job| {
            if first {
                first = false;
                started.send(()).unwrap();
                gate.recv().unwrap();
            }
            job()
        })
        .unwrap();
        (writer, ready, release)
    }

    #[test]
    fn pending_write_is_nonblocking_readable_and_memory_accounted() {
        let (mut store, dir) = test_store("pending-cache", 2000, 0);
        let (writer, ready, release) = blocked_writer();
        store.writer = Some(writer);
        store.insert(vec![1], "", data(1000, 7)).unwrap();
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(store.entries[0].pending);
        assert!(store.entries[0].file.is_none());
        assert_eq!(store.host_bytes, 1000);
        let id = store.best(&[1, 2], "").unwrap().0;
        assert_eq!(store.get(id).unwrap().1.as_slice()[999], 7);
        store.insert(vec![2], "", data(500, 9)).unwrap();
        assert_eq!(store.host_bytes, 1500);
        assert_eq!(store.entries.iter().filter(|e| e.pending).count(), 1);
        release.send(()).unwrap();
        store.persist().unwrap();
        assert!(store.entries.iter().all(|e| e.file.is_some() && !e.pending));
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn disk_backpressure_bounds_host_memory_and_shutdown_drains() {
        let (mut store, dir) = test_store("bounded-cache", 1000, 0);
        let (writer, ready, release) = blocked_writer();
        store.writer = Some(writer);
        store.insert(vec![1], "", data(1000, 1)).unwrap();
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        let (started, waiting) = mpsc::channel();
        let (finished, done) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            started.send(()).unwrap();
            store.insert(vec![2], "", data(1000, 2)).unwrap();
            finished.send(()).unwrap();
            store
        });
        waiting.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(
            done.recv_timeout(Duration::from_millis(30)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        release.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut store = thread.join().unwrap();
        assert!(store.host_bytes <= 1000);
        store.persist().unwrap();
        assert!(!store.writer.as_ref().unwrap().busy);
        drop(store);
        let mut restored = ContextStore::open(StoreOptions {
            host_bytes: 1000,
            dir: Some(dir.clone()),
            model_id: "test".into(),
            ..Default::default()
        })
        .unwrap();
        for (tokens, value) in [(vec![1, 9], 1), (vec![2, 9], 2)] {
            let id = restored.best(&tokens, "").unwrap().0;
            assert_eq!(restored.get(id).unwrap().1.as_slice()[0], value);
        }
        drop(restored);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn written_entries_leave_host_memory() {
        let (mut store, dir) = test_store("written-cache", 4000, 0);
        for value in 1..=3 {
            store
                .insert(vec![value], "", data(1000, value as u8))
                .unwrap();
        }
        store.persist().unwrap();
        assert_eq!(store.host_bytes, 0);
        for value in [1, 2, 3, 1] {
            let id = store.best(&[value, 9], "").unwrap().0;
            let (_, d) = store.get(id).unwrap();
            assert!(matches!(d, ContextData::File { .. }));
            assert_eq!(d.as_slice(), &data(1000, value as u8)[..]);
            assert_eq!(store.host_bytes, 0);
        }
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn idle_poll_expires_files_and_updates_usage() {
        let (mut store, dir) = test_store("poll-age", 0, 0);
        store.insert(vec![1], "", data(128, 1)).unwrap();
        assert_eq!(store.usage().host_bytes, 0);
        assert_eq!(store.usage().disk_bytes, 132);
        store.opts.max_age = Some(Duration::from_secs(60));
        store.poll().unwrap();
        assert!(store.next_expiry.is_some());
        assert!(!store.maintenance_due);
        store.entries[0].used = SystemTime::UNIX_EPOCH;
        store.next_expiry = Some(SystemTime::UNIX_EPOCH);
        store.poll().unwrap();
        assert_eq!(store.usage().disk_bytes, 0);
        assert!(store.next_expiry.is_none());
        assert!(store.is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn disk_budget_deletes_least_recently_used() {
        let (mut store, dir) = test_store("disk-budget-cache", 4000, 1500);
        for value in 1..=3 {
            store
                .insert(vec![value], "", data(1000, value as u8))
                .unwrap();
            store.persist().unwrap();
        }
        assert!(store.disk_bytes() <= 1500);
        assert_eq!(store.len(), 1);
        store.poll().unwrap();
        assert!(!store.writer.as_ref().unwrap().busy);
        let id = store.best(&[3, 9], "").unwrap().0;
        assert_eq!(store.get(id).unwrap().1.as_slice()[0], 3);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn background_write_failure_keeps_host_data_and_surfaces_error() {
        let (mut store, dir) = test_store("failed-cache", 1000, 0);
        let failed_path = dir.join("failed.ctx");
        store.writer = Some(
            DiskWriter::with_executor(move |job| {
                drop(job);
                WriteResult {
                    id: 0,
                    path: failed_path.clone(),
                    result: Err(anyhow::anyhow!("injected disk failure")),
                }
            })
            .unwrap(),
        );
        store.insert(vec![1], "", data(1000, 4)).unwrap();
        assert!(format!("{:#}", store.persist().unwrap_err()).contains("injected disk failure"));
        assert!(store.entries[0].file.is_none());
        assert!(store.entries[0].write_error.is_some());
        let id = store.best(&[1, 9], "").unwrap().0;
        assert_eq!(store.get(id).unwrap().1.as_slice()[0], 4);
        assert!(store.persist().is_err());
        assert!(store.insert(vec![2], "", data(1000, 5)).is_err());
        assert_eq!(store.host_bytes, 1000);
        assert_eq!(
            store.len(),
            1,
            "failed spills must not accumulate new host allocations"
        );
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn oversized_context_preserves_existing_entries() {
        let mut store = ContextStore::open(StoreOptions { host_bytes: 8, ..Default::default() }).unwrap();
        let id = store.insert(vec![1], "", data(8, 1)).unwrap().unwrap();
        assert_eq!(store.insert(vec![2], "", data(9, 2)).unwrap(), None);
        assert_eq!(store.stored_tokens(id), Some(1));
        assert_eq!(store.get(id).unwrap().1.as_slice(), &[1; 8]);
        let next = store.insert(vec![3, 4], "", data(8, 3)).unwrap().unwrap();
        assert_eq!(store.stored_tokens(id), None);
        assert_eq!(store.stored_tokens(next), Some(2));
    }

    #[test]
    fn oversized_disk_entries_do_not_loop_or_leave_partial_files() {
        let (mut store, dir) = test_store("oversize-cache", 0, 1000);
        assert_eq!(store.insert(vec![1], "", data(1000, 2)).unwrap(), None);
        store.persist().unwrap();
        assert!(store.is_empty());
        assert!(files(&dir).is_empty());
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn metadata_survives_restart_and_removal_deletes() {
        let (mut st, dir) = test_store("meta-cache", 1 << 20, 0);
        let a = st.insert_meta(vec![1, 2, 3], "", "{\"snaps\":[2]}".into(), data(64, 1)).unwrap().unwrap();
        let b = st.insert_meta(vec![1, 2, 3, 4], "adapter=1", "x".into(), data(64, 2)).unwrap().unwrap();
        st.persist().unwrap();
        assert_eq!(files(&dir).len(), 2);
        drop(st);
        let mut st = ContextStore::open(StoreOptions { host_bytes: 1 << 20, dir: Some(dir.clone()), model_id: "test".into(), ..Default::default() }).unwrap();
        let base: Vec<_> = st.entries("").map(|(i, t, m)| (i, t.to_vec(), m.to_string())).collect();
        assert_eq!(base.len(), 1);
        assert_eq!((base[0].1.as_slice(), base[0].2.as_str()), (&[1, 2, 3][..], "{\"snaps\":[2]}"));
        assert_eq!(st.entries("adapter=1").map(|e| e.2.to_string()).collect::<Vec<_>>(), ["x"]);
        let _ = (a, b);
        st.remove(base[0].0).unwrap();
        assert_eq!(st.entries("").count(), 0);
        assert_eq!(files(&dir).len(), 1);
        // An entry removed while its write is in flight goes once written.
        let (writer, ready, release) = blocked_writer();
        st.writer = Some(writer);
        let c = st.insert(vec![7], "", data(64, 7)).unwrap().unwrap();
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        st.remove(c).unwrap();
        assert!(st.entry_id(&[7], "").is_none());
        release.send(()).unwrap();
        st.persist().unwrap();
        assert_eq!(st.len(), 1);
        assert_eq!(files(&dir).len(), 1);
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_a_directory_inside_a_checkout() {
        let root = std::env::temp_dir().join(format!("quench6k-checkout-{}", std::process::id()));
        std::fs::create_dir_all(root.join(".git")).unwrap();
        let err = ContextStore::open(StoreOptions { dir: Some(root.join("cache/contexts")), ..Default::default() });
        assert!(err.is_err_and(|e| format!("{e}").contains("git checkout")));
        assert!(!root.join("cache").exists(), "nothing is created there");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn variant_ids() {
        assert_eq!(variant_of("m", "m"), Some(""));
        assert_eq!(variant_of("m+adapter=1", "m"), Some("adapter=1"));
        assert_eq!(variant_of("mx", "m"), None);
        assert_ne!(file_name(&[1, 2], ""), file_name(&[1, 2], "adapter=1"));
    }

    #[test]
    fn models_share_a_directory_without_sharing_contexts() {
        let (mut a, dir) = test_store("model-cache", 0, 0);
        a.insert(vec![1], "", data(16, 42)).unwrap();
        let mut b = ContextStore::open(StoreOptions {
            model_id: "other".into(),
            ..a.opts.clone()
        }).unwrap();
        b.insert(vec![1], "", data(16, 93)).unwrap();
        assert_eq!(a.get(0).unwrap().1.as_slice()[0], 42);
        assert_eq!(b.get(0).unwrap().1.as_slice()[0], 93);
        assert_eq!(ContextStore::open(a.opts.clone()).unwrap().len(), 1);
        let path = a.entries[0].file.as_ref().unwrap().clone();
        for (id, token) in [("other", 1), ("test", 2)] {
            write_file(&path, id, &[token], "", &data(16, 93), SystemTime::now()).unwrap();
            assert!(a.get(0).is_err());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn variants_are_separate() {
        let dir = std::env::temp_dir().join(format!(
            "quench6k-store-variant-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let opts = StoreOptions {
            host_bytes: 0,
            dir: Some(dir.clone()),
            disk_bytes: 0,
            max_age: None,
            model_id: "m".into(),
        };
        let mut st = ContextStore::open(opts.clone()).unwrap();
        st.insert(vec![1, 2], "", data(10, 1)).unwrap();
        st.insert(vec![1, 2], "adapter=1", data(10, 2)).unwrap();
        assert_eq!(
            files(&dir).len(),
            2,
            "the same tokens, one file per variant"
        );
        drop(st);
        let mut st = ContextStore::open(opts).unwrap();
        let (i, _) = st.best(&[1, 2, 3], "adapter=1").unwrap();
        assert_eq!(st.get(i).unwrap().1.as_slice()[0], 2);
        let (i, _) = st.best(&[1, 2, 3], "").unwrap();
        assert_eq!(st.get(i).unwrap().1.as_slice()[0], 1);
        assert!(st.best(&[1, 2, 3], "steer=0.5").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
