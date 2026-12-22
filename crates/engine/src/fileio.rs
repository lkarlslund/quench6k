//! Positional file reads and direct-I/O opens on Unix and Windows.

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes read through [`read_at`] (and counted by [`count_read`]) by this process.
static READ: AtomicU64 = AtomicU64::new(0);

/// Bytes of model files this process has read so far: what a server reports as load progress.
pub fn bytes_read() -> u64 {
    READ.load(Ordering::Relaxed)
}

/// Counts `n` bytes taken from a memory-mapped weight file (reads that do not go through [`read_at`]).
pub fn count_read(n: usize) {
    READ.fetch_add(n as u64, Ordering::Relaxed);
}

/// Reads into `buf` from `offset`; returns the bytes read (0 at the end of the file).
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    let n = std::os::unix::fs::FileExt::read_at(file, buf, offset);
    #[cfg(windows)]
    let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset);
    if let Ok(n) = n {
        count_read(n);
    }
    n
}

/// Fills `buf` from `offset`.
pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match read_at(file, buf, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Opens `path` for reads that bypass the page cache (Linux `O_DIRECT`); None where unsupported.
pub fn open_direct(path: &Path) -> Option<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_DIRECT differs between architectures.
        const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) {
            0o200000
        } else {
            0o40000
        };
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(path)
            .ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}
