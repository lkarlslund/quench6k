//! A published abliteration edit ([`crate::adapter::EditFile`], per-writer layout) served as an overlay: the
//! edit `W' = (I - s V V^T) W` of layer i's `o_proj` or `down_proj` is applied to the projection's output,
//! `y - s V (V^T y)`, before the post-attention or post-feedforward norm and the residual add (the sandwich
//! norms take the writer's output as it is), which is the same as running the edited weights. Sequences run at
//! their own scale (1 edited, 0 base: the kernel then writes nothing and the base keeps its bits), so one copy
//! of the weights serves both.

use std::path::Path;

use anyhow::{Context, Result};
use quench6k_cuda::{DeviceBuffer, Stream};

use super::{D, Model};
use crate::adapter::{EditFile, edit_file};

pub struct Overlay {
    /// Per layer, per writer (attention, MLP): (U [r, D], V [r, D], r) for
    /// [`quench6k_cuda::kernels::project_rows_seq`].
    writers: Vec<[Option<(DeviceBuffer, DeviceBuffer, usize)>; 2]>,
}

impl Overlay {
    /// Loads the edit file `path` (or the [`crate::adapter::EDIT_FILE`] in that directory) for `model`.
    pub fn load(path: &Path, model: &Model, s: &Stream) -> Result<Self> {
        let file = edit_file(path).with_context(|| format!("{}: not an edit file (or a directory with {})", path.display(), crate::adapter::EDIT_FILE))?;
        let edits = EditFile::read(&file)?.per_writer(D, model.cfg.layers)?;
        let mut writers: Vec<[Option<(DeviceBuffer, DeviceBuffer, usize)>; 2]> = (0..model.layers.len()).map(|_| [None, None]).collect();
        for e in &edits {
            // A model loaded with fewer blocks (quick checks) keeps the edits of the blocks it has.
            let Some(w) = writers.get_mut(e.layer) else { continue };
            let (u, v) = e.edit.factors();
            let (du, dv) = (DeviceBuffer::new(u.len() * 4)?, DeviceBuffer::new(v.len() * 4)?);
            s.upload(&du, &u)?;
            s.upload(&dv, &v)?;
            w[e.mlp as usize] = Some((du, dv, e.edit.r));
        }
        s.synchronize()?;
        Ok(Self { writers })
    }

    /// The edited writers: (layer, mlp).
    pub fn edited(&self) -> Vec<(usize, bool)> {
        let mut out = Vec::new();
        for (i, w) in self.writers.iter().enumerate() {
            for (k, x) in w.iter().enumerate() {
                if x.is_some() {
                    out.push((i, k == 1));
                }
            }
        }
        out
    }

    /// Layer `layer`'s factors (U, V, r) for its attention (`mlp` false) or MLP output, if edited.
    pub fn writer(&self, layer: usize, mlp: bool) -> Option<(u64, u64, usize)> {
        self.writers.get(layer)?[mlp as usize].as_ref().map(|(u, v, r)| (u.addr(), v.addr(), *r))
    }
}

/// QUENCH6K_MUSE_DUMP_OVERLAY=DIR (checks of the overlay against explicitly edited weights,
/// `tools/ref/muse_overlay_check.py`): each eager single-sequence step writes, per edited writer, its input
/// (`x`: BF16 as FP32, [t, width]) and its output before (`y`) and after (`yp`) the projection (FP32 [t, D]) to
/// DIR/l<layer>-<attn|mlp>-<name>.f32 (raw; overwritten by later steps). The MLP's input is dumped only with
/// BF16 activations (`--mlp bf16`).
pub(crate) fn dump_dir() -> Option<&'static Path> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("QUENCH6K_MUSE_DUMP_OVERLAY").map(Into::into)).as_deref()
}

/// Writes FP32 (`bf16` false) or BF16 rows [t, width] at `addr` as FP32 to DIR/`tag`-`name`.f32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dump(dir: &Path, s: &Stream, tag: &str, name: &str, addr: u64, t: usize, width: usize, ld: usize, bf16: bool) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    s.synchronize()?;
    let mut v: Vec<f32> = Vec::with_capacity(t * width);
    if bf16 {
        let raw: Vec<u16> = s.download(addr, t * ld)?;
        for r in 0..t {
            v.extend(raw[r * ld..r * ld + width].iter().map(|&b| f32::from_bits((b as u32) << 16)));
        }
    } else {
        let raw: Vec<f32> = s.download(addr, t * ld)?;
        for r in 0..t {
            v.extend_from_slice(&raw[r * ld..r * ld + width]);
        }
    }
    std::fs::write(dir.join(format!("{tag}-{name}.f32")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}
