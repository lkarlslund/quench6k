//! A published abliteration edit ([`crate::adapter::EditFile`], per-block layout) served as an overlay: the
//! edit `W' = W - B diag(s) B^T W` of every residual writer of a block is applied to the writers' outputs,
//! `y - B diag(s) (B^T y)`, before the residual write mixes them into the three streams, which is the same as
//! running the edited weights. A block's residual writers are the mixer's output projection (GDP or sparse
//! attention `wo`), and the FFN's: a dense FFN's `w2`, or a latent MoE's shared expert `w2` and routed
//! `routed_expert_up_proj` (the routed experts reach the streams only through it), whose outputs one write
//! adds, so one projection of their sum edits both. Sequences run at their own scale (1 edited, 0 base: the
//! kernel then writes nothing and the base keeps its bits), so one copy of the weights serves both.
//! The edit file numbers blocks as the model does: by the mixers of `hybrid_layer_pattern`.

use std::path::Path;

use anyhow::{Context, Result};
use quench6k_cuda::{DeviceBuffer, Stream};

use super::Model;
use crate::adapter::{EditFile, edit_file};

pub struct Overlay {
    /// Per block: (U [r, D], V [r, D], r) for [`quench6k_cuda::kernels::project_rows`].
    blocks: Vec<Option<(DeviceBuffer, DeviceBuffer, usize)>>,
}

impl Overlay {
    /// Loads the edit file `path` (or the [`crate::adapter::EDIT_FILE`] in that directory) for `model`.
    pub fn load(path: &Path, model: &Model, s: &Stream) -> Result<Self> {
        let file = edit_file(path).with_context(|| format!("{}: not an edit file (or a directory with {})", path.display(), crate::adapter::EDIT_FILE))?;
        let edits = EditFile::read(&file)?.per_block(super::D, model.blocks.len())?;
        let mut blocks: Vec<Option<(DeviceBuffer, DeviceBuffer, usize)>> = (0..model.blocks.len()).map(|_| None).collect();
        for e in &edits {
            let (u, v) = e.factors();
            let (du, dv) = (DeviceBuffer::new(u.len() * 4)?, DeviceBuffer::new(v.len() * 4)?);
            s.upload(&du, &u)?;
            s.upload(&dv, &v)?;
            blocks[e.block] = Some((du, dv, e.r));
        }
        s.synchronize()?;
        Ok(Self { blocks })
    }

    /// The edited blocks.
    pub fn block_indices(&self) -> Vec<usize> {
        (0..self.blocks.len()).filter(|&b| self.blocks[b].is_some()).collect()
    }

    /// Block `bi`'s factors (U, V, r), if it is edited.
    pub fn block(&self, bi: usize) -> Option<(u64, u64, usize)> {
        self.blocks.get(bi)?.as_ref().map(|(u, v, r)| (u.addr(), v.addr(), *r))
    }
}

/// QUENCH6K_M5_DUMP_OVERLAY=DIR (checks of the overlay against explicitly edited weights): each eager
/// single-sequence step writes, per edited block and writer group (`mixer`, `ffn`), the writers' inputs and
/// their outputs before (`y`, `y2`) and after (`yp`) the projection to DIR/b<block>-<group>-<name>.f32 (FP32
/// [t, width], raw; overwritten by later steps).
pub(crate) fn dump_dir() -> Option<&'static Path> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("QUENCH6K_M5_DUMP_OVERLAY").map(Into::into)).as_deref()
}

pub(crate) fn dump(dir: &Path, s: &Stream, tag: &str, t: usize, bufs: &[(&str, u64, usize)]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    s.synchronize()?;
    for &(name, addr, width) in bufs {
        if addr == 0 {
            continue;
        }
        let v: Vec<f32> = s.download(addr, t * width)?;
        std::fs::write(dir.join(format!("{tag}-{name}.f32")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    Ok(())
}
