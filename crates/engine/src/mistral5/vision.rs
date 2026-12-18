//! The Mistral 5 Nano vision encoder: the Pixtral tower (30 layers, width 2048, 16 heads of 128, patch 14,
//! 2D RoPE with theta 1e4, RMSNorm, SwiGLU 6144), the pre-projector RMSNorm, the 2x2 patch merger and the
//! GELU (tanh) adapter to the text width, and [`ImageRows`], which puts the embeddings in place of the
//! `[IMG]` tokens' embeddings.
//!
//! Precision: FP32 activations throughout; each projection takes its FP32 input exactly, split into three BF16
//! parts, against the BF16 weights as stored, accumulated in FP32 over K slices of 128; attention (within each
//! image, bidirectional) and the norms run in FP32. Every row depends only on its own image and
//! every sum runs in a fixed order, so the embeddings are deterministic.
//!
//! Images come preprocessed ([`super::image`]): FP32 CHW with sides in whole 28 px cells.

#![allow(clippy::too_many_arguments)]

use std::path::Path;

use anyhow::{Context, Result, ensure};
use quench6k_cuda::kernels::{self as k, WeightFormat};
use quench6k_cuda::mistral5_vision::{self as v, HD, LAYERS, PK, PS, VD, VF};
use quench6k_cuda::{DeviceBuffer, Stream};

use super::image::Pixels;
use crate::checkpoint::{Checkpoint, DType};

/// Text width (the adapter's output).
pub const D: usize = quench6k_cuda::mistral5::D;
/// The `[IMG]` token, which takes an image embedding row.
pub const IMG: i32 = 10;
pub const IMG_BREAK: i32 = 12;
pub const IMG_END: i32 = 13;
/// The patch projection's K: 588 values padded to whole GEMM K tiles.
const PKP: usize = 608;
const EPS: f32 = 1e-5;
/// K slice of the projections (see `lin` in [`Vision::encode`]).
const KSLICE: usize = 128;
const ROPE_THETA: f64 = 10000.0;
const F32: usize = 4;

struct Layer {
    attn_norm: u64,
    /// BF16 [3 * VD, VD]: wq | wk | wv.
    qkv: u64,
    wo: u64,
    ffn_norm: u64,
    /// BF16 [2 * VF, VD]: w1 | w3.
    w13: u64,
    w2: u64,
}

pub struct Vision {
    /// BF16 [VD, PKP] (zero past 588).
    patch: u64,
    ln_pre: u64,
    layers: Vec<Layer>,
    pre_norm: u64,
    /// BF16 [VD, 4 * VD].
    merge: u64,
    /// BF16 [D, VD] and [D, D].
    w_in: u64,
    w_out: u64,
    pub device_bytes: usize,
    _buffers: Vec<DeviceBuffer>,
}

/// Image embeddings: FP32 [rows, D] on the device, the images' rows in order.
pub struct Embeddings {
    pub rows: usize,
    /// Rows per image.
    pub per_image: Vec<usize>,
    buf: DeviceBuffer,
}

impl Embeddings {
    pub fn addr(&self) -> u64 {
        self.buf.addr()
    }
    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.rows * D * F32
    }

    /// The images of `parts` in order, in one buffer (device copies: the same bits).
    pub fn concat(s: &Stream, parts: &[&Embeddings]) -> Result<Self> {
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        let buf = DeviceBuffer::new((rows * D * F32).max(16))?;
        let mut r0 = 0;
        for p in parts {
            if p.rows > 0 {
                s.copy_d2d(buf.addr() + (r0 * D * F32) as u64, p.addr(), p.rows * D * F32)?;
            }
            r0 += p.rows;
        }
        Ok(Self { rows, per_image: parts.iter().flat_map(|p| p.per_image.iter().copied()).collect(), buf })
    }

    /// From host rows FP32 [rows, D] (e.g. another implementation's embeddings, for comparisons).
    pub fn from_host(s: &Stream, data: &[f32], per_image: Vec<usize>) -> Result<Self> {
        ensure!(data.len().is_multiple_of(D), "{} values: not whole rows of {D}", data.len());
        let rows = data.len() / D;
        ensure!(per_image.iter().sum::<usize>() == rows, "rows per image {per_image:?} do not add up to {rows}");
        let buf = DeviceBuffer::new((data.len() * F32).max(16))?;
        s.upload_to(buf.addr(), data)?;
        Ok(Self { rows, per_image, buf })
    }

    pub fn download(&self, s: &Stream) -> Result<Vec<f32>> {
        s.download::<f32>(self.buf.addr(), self.rows * D)
    }
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

struct Up<'a> {
    ck: &'a Checkpoint,
    s: &'a Stream,
    buffers: Vec<DeviceBuffer>,
    bytes: usize,
}

impl Up<'_> {
    fn raw(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        let info = self.ck.get(name)?;
        ensure!(info.dtype == DType::BF16, "{name}: {:?}, expected BF16", info.dtype);
        ensure!(info.shape == shape, "{name}: shape {:?}, expected {shape:?}", info.shape);
        self.ck.read(name)
    }
    fn put(&mut self, bytes: &[u8]) -> Result<u64> {
        let b = DeviceBuffer::new(bytes.len().max(16))?;
        self.s.upload_to(b.addr(), bytes)?;
        let a = b.addr();
        self.bytes += bytes.len();
        self.buffers.push(b);
        Ok(a)
    }
    /// BF16 matrices with the same K stacked row-wise.
    fn stack(&mut self, names: &[(&str, usize)], kk: usize) -> Result<u64> {
        let mut all = Vec::new();
        for &(n, rows) in names {
            all.extend(self.raw(&format!("{n}.weight"), &[rows, kk])?);
        }
        self.put(&all)
    }
    /// A BF16 norm weight as FP32.
    fn norm(&mut self, name: &str, n: usize) -> Result<u64> {
        let b = self.raw(name, &[n])?;
        let f: Vec<f32> = b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        let bytes: Vec<u8> = f.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.put(&bytes)
    }
}

/// Checks the vision settings in `params.json` against the tower built here.
pub fn check_params(dir: &Path) -> Result<()> {
    let p: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("params.json")).context("params.json")?)?;
    let ve = p.get("vision_encoder").context("params.json: no vision_encoder")?;
    let want: [(&str, f64); 10] = [
        ("hidden_size", VD as f64),
        ("num_hidden_layers", LAYERS as f64),
        ("num_attention_heads", (VD / HD) as f64),
        ("intermediate_size", VF as f64),
        ("patch_size", PS as f64),
        ("spatial_merge_size", 2.0),
        ("rope_theta", ROPE_THETA),
        ("max_image_size", super::image::MAX_SIZE as f64),
        ("image_token_id", IMG as f64),
        ("image_end_token_id", IMG_END as f64),
    ];
    for (k, v) in want {
        let got = ve.get(k).and_then(|x| x.as_f64()).with_context(|| format!("vision_encoder.{k}"))?;
        ensure!(got == v, "vision_encoder.{k} = {got}, expected {v}");
    }
    ensure!(ve.get("adapter_bias").and_then(|x| x.as_bool()) == Some(false), "vision adapter with bias");
    ensure!(ve.get("projector_gelu_tanh_approximate").and_then(|x| x.as_bool()) == Some(true), "adapter GELU is not tanh");
    ensure!(ve.get("add_pre_mm_projector_layer_norm").and_then(|x| x.as_bool()) == Some(true), "no pre-projector norm");
    ensure!(ve.get("mm_projector_id").and_then(|x| x.as_str()) == Some("patch_merge"), "projector is not patch_merge");
    Ok(())
}

/// Number of vision tensors [`Vision::load`] reads (276).
pub const TENSORS: usize = 2 + LAYERS * 9 + 4;

impl Vision {
    /// The 276 vision tensors of the checkpoint in `dir`, on the device.
    pub fn load(dir: &Path, s: &Stream) -> Result<Self> {
        check_params(dir)?;
        let ck = Checkpoint::open(dir)?;
        Self::load_from(&ck, s)
    }

    pub fn load_from(ck: &Checkpoint, s: &Stream) -> Result<Self> {
        let mut up = Up { ck, s, buffers: Vec::new(), bytes: 0 };
        // patch_conv [VD, 3, 14, 14] flattened (c, ky, kx), padded to PKP columns.
        let pc = up.raw("vision_encoder.patch_conv.weight", &[VD, 3, PS, PS])?;
        let mut padded = vec![0u8; VD * PKP * 2];
        for r in 0..VD {
            padded[r * PKP * 2..r * PKP * 2 + PK * 2].copy_from_slice(&pc[r * PK * 2..(r + 1) * PK * 2]);
        }
        let patch = up.put(&padded)?;
        let ln_pre = up.norm("vision_encoder.ln_pre.weight", VD)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let p = format!("vision_encoder.transformer.layers.{l}.");
            let a = format!("{p}attention.");
            let f = format!("{p}feed_forward.");
            layers.push(Layer {
                attn_norm: up.norm(&format!("{p}attention_norm.weight"), VD)?,
                qkv: up.stack(&[(&format!("{a}wq"), VD), (&format!("{a}wk"), VD), (&format!("{a}wv"), VD)], VD)?,
                wo: up.stack(&[(&format!("{a}wo"), VD)], VD)?,
                ffn_norm: up.norm(&format!("{p}ffn_norm.weight"), VD)?,
                w13: up.stack(&[(&format!("{f}w1"), VF), (&format!("{f}w3"), VF)], VD)?,
                w2: up.stack(&[(&format!("{f}w2"), VD)], VF)?,
            });
        }
        let pre_norm = up.norm("pre_mm_projector_norm.weight", VD)?;
        let merge = up.stack(&[("patch_merger.merging_layer", VD)], 4 * VD)?;
        let w_in = up.stack(&[("vision_language_adapter.w_in", D)], VD)?;
        let w_out = up.stack(&[("vision_language_adapter.w_out", D)], D)?;
        Ok(Self { patch, ln_pre, layers, pre_norm, merge, w_in, w_out, device_bytes: up.bytes, _buffers: up.buffers })
    }

    /// Embeddings of `images` (rows of each image in order: (rows * 2) x (cols * 2) patches merged 2x2, i.e.
    /// one row per image token, row-major over the token grid). With `dump`, writes the tower's activations
    /// as .npy (FP32): `vision-ln-pre`, `vision-layer-NN`, `vision-pre-norm`, `vision-merged`, `vision-embeds`.
    pub fn encode(&self, s: &Stream, images: &[Pixels], dump: Option<&Path>) -> Result<Embeddings> {
        ensure!(!images.is_empty(), "no images");
        let grids: Vec<(usize, usize)> = images.iter().map(|p| (p.rows * 2, p.cols * 2)).collect();
        let sizes: Vec<usize> = grids.iter().map(|g| g.0 * g.1).collect();
        let n: usize = sizes.iter().sum();
        let nm = n / 4;
        let alloc = |bytes: usize| DeviceBuffer::new(bytes.max(16));
        let img_max = images.iter().map(|p| p.data.len()).max().unwrap_or(0);
        let img = alloc(img_max * F32)?;
        let x = alloc(n * VD * F32)?;
        let h = alloc(n * VD * F32)?;
        let t = alloc(n * VD * F32)?;
        let o = alloc(n * VD * F32)?;
        let wide = alloc(n * 2 * VF * F32)?; // patches, qkv, w1 | w3 outputs, merged rows
        let act = alloc(n * VF * F32)?;
        let hi = alloc(n * VF * 2)?;
        let mid = alloc(n * VF * 2)?;
        let lo = alloc(n * VF * 2)?;
        let cosv = alloc(n * HD / 2 * F32)?;
        let sinv = alloc(n * HD / 2 * F32)?;
        let out = alloc(nm * D * F32)?;

        // y [m, nn] = x [m, kk] . W^T: x split into three BF16 parts (hi + mid + lo = x exactly), one GEMM per
        // part and per K slice of KSLICE, every product added into y in FP32 by the GEMM's epilogue. The tensor
        // cores' own FP32 accumulation loses bits on long K (2.8e-6 relative error on the qkv projection with
        // K = 2048 in one piece, 2.2e-7 in slices of 128, against an FP64 product).
        let lin = |xa: u64, w: u64, y: u64, m: usize, nn: usize, kk: usize| -> Result<()> {
            v::split(s, xa, kk, m, kk, hi.addr(), mid.addr(), lo.addr(), kk)?;
            let ch = if kk.is_multiple_of(KSLICE) { KSLICE } else { kk };
            let mut first = true;
            for part in [hi.addr(), mid.addr(), lo.addr()] {
                for k0 in (0..kk).step_by(ch) {
                    let off = (k0 * 2) as u64;
                    k::gemm_f32(s, part + off, kk, WeightFormat::Bf16, w + off, kk, 0, y, nn, m, nn, ch, 1.0, !first)?;
                    first = false;
                }
            }
            Ok(())
        };
        let save = |name: &str, a: u64, rows: usize, cols: usize| -> Result<()> {
            let Some(d) = dump else { return Ok(()) };
            let host = s.download::<f32>(a, rows * cols)?;
            write_npy(&d.join(format!("{name}.npy")), &host, &[rows, cols])
        };
        if let Some(d) = dump {
            std::fs::create_dir_all(d)?;
        }

        // Patches of every image, projected.
        let mut row0 = 0;
        for (p, &(gh, gw)) in images.iter().zip(&grids) {
            s.upload_to(img.addr(), &p.data)?;
            v::patchify(s, img.addr(), gh, gw, wide.addr() + (row0 * PKP * F32) as u64, PKP)?;
            row0 += gh * gw;
        }
        lin(wide.addr(), self.patch, t.addr(), n, VD, PKP)?;
        v::rmsnorm(s, t.addr(), VD, n, VD, self.ln_pre, EPS, x.addr(), VD)?;
        save("vision-ln-pre", x.addr(), n, VD)?;

        // 2D RoPE angles per patch: pair i < 32 turns with the row at theta^(-4i / 128), pair 32 + i with the
        // column at theta^(-(4i + 2) / 128), in f64, then cos / sin rounded to FP32.
        let base: Vec<f64> = (0..HD / 2).map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f64 / HD as f64)).collect();
        let (mut cs, mut sn) = (Vec::with_capacity(n * HD / 2), Vec::with_capacity(n * HD / 2));
        for &(gh, gw) in &grids {
            for r in 0..gh {
                for c in 0..gw {
                    for i in 0..HD / 2 {
                        let a = if i < HD / 4 { r as f64 * base[2 * i] } else { c as f64 * base[2 * (i - HD / 4) + 1] };
                        cs.push(a.cos() as f32);
                        sn.push(a.sin() as f32);
                    }
                }
            }
        }
        s.upload_to(cosv.addr(), &cs)?;
        s.upload_to(sinv.addr(), &sn)?;

        for (li, l) in self.layers.iter().enumerate() {
            v::rmsnorm(s, x.addr(), VD, n, VD, l.attn_norm, EPS, h.addr(), VD)?;
            lin(h.addr(), l.qkv, wide.addr(), n, 3 * VD, VD)?;
            v::rope(s, wide.addr(), n, cosv.addr(), sinv.addr())?;
            let mut r0 = 0;
            for &m in &sizes {
                v::attention(s, wide.addr() + (r0 * 3 * VD * F32) as u64, m, o.addr() + (r0 * VD * F32) as u64)?;
                r0 += m;
            }
            lin(o.addr(), l.wo, t.addr(), n, VD, VD)?;
            v::add(s, x.addr(), t.addr(), n * VD)?;
            v::rmsnorm(s, x.addr(), VD, n, VD, l.ffn_norm, EPS, h.addr(), VD)?;
            lin(h.addr(), l.w13, wide.addr(), n, 2 * VF, VD)?;
            v::swiglu(s, wide.addr(), n, VF, act.addr())?;
            lin(act.addr(), l.w2, t.addr(), n, VD, VF)?;
            v::add(s, x.addr(), t.addr(), n * VD)?;
            save(&format!("vision-layer-{li:02}"), x.addr(), n, VD)?;
        }
        v::rmsnorm(s, x.addr(), VD, n, VD, self.pre_norm, EPS, h.addr(), VD)?;
        save("vision-pre-norm", h.addr(), n, VD)?;
        let mut r0 = 0;
        for &(gh, gw) in &grids {
            v::merge(s, h.addr() + (r0 * VD * F32) as u64, gh, gw, wide.addr() + (r0 / 4 * 4 * VD * F32) as u64)?;
            r0 += gh * gw;
        }
        lin(wide.addr(), self.merge, t.addr(), nm, VD, 4 * VD)?;
        save("vision-merged", t.addr(), nm, VD)?;
        lin(t.addr(), self.w_in, act.addr(), nm, D, VD)?;
        v::gelu_tanh(s, act.addr(), nm * D)?;
        lin(act.addr(), self.w_out, out.addr(), nm, D, D)?;
        save("vision-embeds", out.addr(), nm, D)?;
        s.synchronize()?;
        Ok(Embeddings { rows: nm, per_image: sizes.iter().map(|m| m / 4).collect(), buf: out })
    }
}

/// Image embeddings placed at a sequence's `[IMG]` tokens, in order: the k-th `[IMG]` of the sequence takes
/// embedding row k. The text forward calls [`ImageRows::splice`] right after the token embedding of each
/// chunk, before the blocks.
pub struct ImageRows {
    pub emb: Embeddings,
    /// Sequence positions of the `[IMG]` tokens, ascending.
    positions: Vec<usize>,
    /// Row index per token of a chunk (-1: not an image token), i32 [chunk cap].
    rows: DeviceBuffer,
    cap: usize,
}

impl ImageRows {
    /// For the sequence `tokens` (at least every token up to the last `[IMG]`), with `chunk` tokens per
    /// forward call at most.
    pub fn new(emb: Embeddings, tokens: &[i32], chunk: usize) -> Result<Self> {
        let positions: Vec<usize> = tokens.iter().enumerate().filter(|(_, t)| **t == IMG).map(|(i, _)| i).collect();
        ensure!(
            positions.len() == emb.rows,
            "{} [IMG] tokens in the sequence, {} image embedding rows",
            positions.len(),
            emb.rows
        );
        Ok(Self { emb, positions, rows: DeviceBuffer::new(chunk.max(1) * 4)?, cap: chunk.max(1) })
    }

    /// Host side of the splice for the chunk at sequence positions pos..pos + t: uploads the chunk's row
    /// index (synchronous copy) and returns whether the chunk holds any `[IMG]` token. Not capturable; call it
    /// before the trunk, and [`ImageRows::apply`] (device only) right after the token embedding when it returns
    /// true.
    pub fn prepare(&self, s: &Stream, pos: usize, t: usize) -> Result<bool> {
        let first = self.positions.partition_point(|&p| p < pos);
        let last = self.positions.partition_point(|&p| p < pos + t);
        if first == last {
            return Ok(false);
        }
        ensure!(t <= self.cap, "chunk of {t} tokens, image rows sized for {}", self.cap);
        let mut rows = vec![-1i32; t];
        for (k, &p) in self.positions[first..last].iter().enumerate() {
            rows[p - pos] = (first + k) as i32;
        }
        s.upload_to(self.rows.addr(), &rows)?;
        Ok(true)
    }

    /// Whether positions pos..pos + t hold any `[IMG]` token of the sequence.
    pub fn covers(&self, pos: usize, t: usize) -> bool {
        self.positions.partition_point(|&p| p < pos) != self.positions.partition_point(|&p| p < pos + t)
    }

    /// The row index the last [`ImageRows::prepare`] uploaded (device i32 [t]: the image embedding row, or -1).
    pub fn rows_addr(&self) -> u64 {
        self.rows.addr()
    }

    /// Replaces the three residual streams (FP32 [t, 3, D] at `streams`) of the chunk's `[IMG]` tokens with
    /// their image embedding rows, per the row index the last [`ImageRows::prepare`] uploaded.
    pub fn apply(&self, s: &Stream, streams: u64, t: usize) -> Result<()> {
        v::splice(s, streams, t, D, self.rows.addr(), self.emb.addr())
    }

    /// [`ImageRows::prepare`] then [`ImageRows::apply`] (eager callers).
    pub fn splice(&self, s: &Stream, streams: u64, pos: usize, t: usize) -> Result<()> {
        if self.prepare(s, pos, t)? {
            self.apply(s, streams, t)?;
        }
        Ok(())
    }
}

/// Reads a little-endian FP32 (`<f4`) C-order .npy array: (shape, values).
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(b.len() > 10 && &b[..6] == b"\x93NUMPY", "{}: not a .npy file", path.display());
    let (hlen, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into()?) as usize, 12) };
    let header = std::str::from_utf8(&b[at..at + hlen])?;
    ensure!(header.contains("'descr': '<f4'"), "{}: not little-endian FP32 ({header})", path.display());
    ensure!(header.contains("'fortran_order': False"), "{}: Fortran order", path.display());
    let sh = header.split("'shape': (").nth(1).and_then(|r| r.split(')').next()).context("npy shape")?;
    let shape: Vec<usize> = sh.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
    let data = &b[at + hlen..];
    let count: usize = shape.iter().product();
    ensure!(data.len() == count * 4, "{}: {} data bytes for shape {shape:?}", path.display(), data.len());
    Ok((shape, data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()))
}

/// Writes a little-endian FP32 C-order .npy array.
pub fn write_npy(path: &Path, data: &[f32], shape: &[usize]) -> Result<()> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let tuple = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {tuple}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(path, out).with_context(|| path.display().to_string())
}

/// A fixture's preprocessed images (`image-0.npy`, `image-1.npy`, ... FP32 CHW).
pub fn fixture_images(dir: &Path) -> Result<Vec<Pixels>> {
    let mut out = Vec::new();
    for i in 0.. {
        let p = dir.join(format!("image-{i}.npy"));
        if !p.exists() {
            break;
        }
        let (shape, data) = read_npy(&p)?;
        ensure!(shape.len() == 3 && shape[0] == 3, "{}: shape {shape:?}, expected [3, H, W]", p.display());
        out.push(Pixels::from_chw(shape[1], shape[2], data)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_round_trip() {
        let dir = std::env::temp_dir().join(format!("q6k-npy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.npy");
        let v: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 3.0).collect();
        write_npy(&p, &v, &[2, 3, 4]).unwrap();
        let (sh, back) = read_npy(&p).unwrap();
        assert_eq!(sh, vec![2, 3, 4]);
        assert_eq!(back, v);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tensor_count() {
        assert_eq!(TENSORS, 276);
    }
}
