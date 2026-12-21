//! The Muse Glimmer 1.5 vision encoder and its connection to the text model: the 50-block ViT (width 1536, 16
//! heads of 96, MLP 8960, patch 14 over two identical frames), the 2 x 2 merge, the adapter, the projection to the
//! text width and the weightless RMSNorm, then [`ImageRows`], which puts the rows in place of the `<|patch|>`
//! tokens.
//!
//! Tower (as the reference server runs the 1.5 configuration):
//! - patch embedding: a bias-free linear of the 1176 values of each patch, plus the 32 x 32 position table
//!   sampled bilinearly at the patch's grid position ("ij" layout: row (y + 0.5) 32 / gh - 0.5, column
//!   (x + 0.5) 32 / gw - 0.5, zero outside the table), then `ln_pre`;
//! - 50 pre-norm blocks x += proj(attn(ln_1 x)), x += fc2(gelu(fc1(ln_2 x))) with biases everywhere and exact
//!   (erf) GELU; attention is bidirectional within the image in blocks 3, 7, ..., 47 and 49 and within the
//!   unshifted 32 x 32-patch tiles of the grid in the other 37 blocks;
//! - 2D RoPE on q and k: pairs (j, j + 48) of each head turn by (col + 1) f_j for j < 24 and (row + 1) f_(j-24)
//!   for j >= 24, f_i = 10000^(-2i / 48) (1-based positions);
//! - `ln_post`, the 2 x 2 merge (column c * 4 + dy * 2 + dx), adapter gelu(fc2(gelu(fc1 x))) (6144 -> 4096 ->
//!   4096, no biases), projection 4096 -> 6656 and RMSNorm without a gain (eps 1e-5).
//!
//! Weights as stored in the NVFP4 package: q/k/v/proj and fc2 MXFP8 (E4M3, a power-of-two scale per 32), fc1
//! NVFP4 (W4A16), the patch embedding, position table, adapter and projection BF16.
//!
//! Precision: FP32 residual stream and epilogues; BF16 inputs to every projection (FP32 accumulation); the MXFP8
//! projections take BF16 activations by default (exact weights converted to BF16 while staging) or, with
//! [`VisionAct::Mxfp8`], activations quantized to MXFP8 per 32 (the reference server's W8A8); attention on BF16
//! Q, K, V with FP32 softmax. Rows are computed in the window order (each tile's patches contiguous) and every
//! row depends only on its own image.

#![allow(clippy::too_many_arguments)]

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use quench6k_cuda::kernels::{self as k, WeightFormat};
use quench6k_cuda::muse as mk;
use quench6k_cuda::muse_vision::{self as v, ATT_ROWS, LAYERS, ROT, VD, VFF, VH};
use quench6k_cuda::{DeviceBuffer, Stream};
use serde_json::Value;

use super::image::{MERGE, PATCH, PATCH_VALUES, Pixels, TEMPORAL};
use crate::checkpoint::{Checkpoint, DType};

/// Text width (the projection's output).
pub const D: usize = mk::D;
/// The `<|patch|>` token (config `image_token_id`), and the markers around an image's tokens.
pub const IMAGE_TOKEN: i32 = 200092;
pub const IMAGE_START: i32 = 200080;
pub const IMAGE_END: i32 = 200081;
/// The patch embedding's K padded to whole GEMM K tiles.
const PVP: usize = 1184;
const MERGED: usize = VD * MERGE * MERGE;
const ADAPTER: usize = 4096;
const POS: usize = 32;
const EPS: f32 = 1e-5;
const ROPE_THETA: f64 = 10000.0;
/// Patches encoded per group of images (the reference server's chunk; images are independent).
const GROUP_PATCHES: usize = 16384;
const F32: usize = 4;

/// Activations into the MXFP8 projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionAct {
    /// BF16 activations against the MXFP8 weights (W8A16).
    Bf16,
    /// Activations quantized to MXFP8 per 32 (W8A8, as the reference server runs the package).
    Mxfp8,
}

impl VisionAct {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "bf16" => Self::Bf16,
            "mxfp8" => Self::Mxfp8,
            other => bail!("vision activations {other:?}: bf16 or mxfp8"),
        })
    }
    /// QUENCH6K_MUSE_VISION_ACT, else BF16.
    pub fn from_env() -> Result<Self> {
        match std::env::var("QUENCH6K_MUSE_VISION_ACT") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Bf16),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Mxfp8 => "mxfp8",
        }
    }
}

/// Checks `config.json`'s vision settings against the tower built here; returns the full-attention blocks.
pub fn check_config(c: &Value) -> Result<Vec<bool>> {
    let vc = &c["vision_config"];
    let num = |o: &Value, k: &str| o[k].as_f64().with_context(|| format!("config {k}"));
    for (k, want) in [
        ("hidden_size", VD as f64),
        ("num_attention_heads", VH as f64),
        ("intermediate_size", VFF as f64),
        ("num_hidden_layers", LAYERS as f64),
        ("patch_size", PATCH as f64),
        ("patch_temporal", TEMPORAL as f64),
        ("merge_size", MERGE as f64),
        ("pos_emb_height", POS as f64),
        ("pos_emb_width", POS as f64),
        ("layer_norm_eps", 1e-5),
    ] {
        let got = num(vc, k)?;
        ensure!(got == want, "vision_config.{k} = {got}, the tower supports {want}");
    }
    ensure!(vc["use_ij_pos_encoding"].as_bool() == Some(true), "vision_config.use_ij_pos_encoding is not true");
    ensure!(vc["hidden_act"].as_str() == Some("gelu"), "vision_config.hidden_act {}", vc["hidden_act"]);
    ensure!(num(&vc["rope_parameters"], "rope_theta")? == ROPE_THETA, "vision RoPE base");
    ensure!(c["projector_hidden_act"].as_str() == Some("gelu"), "projector_hidden_act {}", c["projector_hidden_act"]);
    ensure!(num(c, "out_hidden_size")? == MERGED as f64, "out_hidden_size");
    ensure!(num(c, "projector_hidden_size")? == ADAPTER as f64, "projector_hidden_size");
    ensure!(c["image_token_id"].as_i64() == Some(IMAGE_TOKEN as i64), "image_token_id {}", c["image_token_id"]);
    let types = vc["layer_types"].as_array().context("vision_config.layer_types")?;
    ensure!(types.len() == LAYERS, "vision_config.layer_types: {} entries", types.len());
    types
        .iter()
        .map(|t| match t.as_str() {
            Some("full_attention") => Ok(true),
            Some("window_attention") => Ok(false),
            _ => bail!("vision layer type {t}"),
        })
        .collect()
}

/// An MXFP8 matrix: E4M3 codes [n, k], UE8M0 scale bytes [n, k / 32].
#[derive(Clone, Copy, Debug)]
pub struct Mx8 {
    pub codes: u64,
    pub scales: u64,
    pub n: usize,
    pub k: usize,
}

struct Layer {
    full: bool,
    /// FP32 LayerNorm gains and biases.
    ln1: (u64, u64),
    ln2: (u64, u64),
    /// [q | k | v] rows [3 VD, VD] and their FP32 biases [3 VD].
    qkv: Mx8,
    qkv_b: u64,
    proj: Mx8,
    proj_b: u64,
    fc1: mk::Nvfp4,
    fc1_b: u64,
    fc2: Mx8,
    fc2_b: u64,
}

pub struct Vision {
    pub act: VisionAct,
    /// BF16 [VD, PVP] (zero past 1176).
    patch: u64,
    /// BF16 [1024, VD].
    pos_table: u64,
    ln_pre: (u64, u64),
    ln_post: (u64, u64),
    layers: Vec<Layer>,
    /// BF16 [4096, 6144], [4096, 4096], [6656, 4096].
    ad1: u64,
    ad2: u64,
    proj: u64,
    pub device_bytes: usize,
    _buffers: Vec<DeviceBuffer>,
}

/// Image rows: FP32 [rows, D] on the device, the images' rows in order.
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
    /// From host rows FP32 [rows, D] (e.g. another implementation's rows, for comparisons).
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
    /// The rows of `parts` one after another (images encoded alone, e.g. cached by content, for one prompt).
    pub fn concat(s: &Stream, parts: &[&Embeddings]) -> Result<Self> {
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        let buf = DeviceBuffer::new((rows * D * F32).max(16))?;
        let mut at = 0;
        for p in parts {
            s.copy_d2d(buf.addr() + (at * D * F32) as u64, p.addr(), p.rows * D * F32)?;
            at += p.rows;
        }
        Ok(Self { rows, per_image: parts.iter().flat_map(|p| p.per_image.iter().copied()).collect(), buf })
    }
    /// Device bytes of the rows.
    pub fn bytes(&self) -> usize {
        self.rows * D * F32
    }
}

struct Up<'a> {
    ck: &'a Checkpoint,
    s: &'a Stream,
    buffers: Vec<DeviceBuffer>,
    bytes: usize,
}

fn bf16_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
}

impl Up<'_> {
    fn raw(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<Vec<u8>> {
        let info = self.ck.get(name)?;
        ensure!(info.dtype == dtype, "{name}: {:?}, expected {dtype:?}", info.dtype);
        ensure!(info.shape == shape, "{name}: shape {:?}, expected {shape:?}", info.shape);
        self.ck.read(name)
    }
    fn put(&mut self, bytes: &[u8]) -> Result<u64> {
        let b = DeviceBuffer::new(bytes.len().max(16))?;
        self.s.upload_to(b.addr(), bytes)?;
        self.s.synchronize()?;
        let a = b.addr();
        self.bytes += bytes.len();
        self.buffers.push(b);
        Ok(a)
    }
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<u64> {
        let b = self.raw(name, DType::BF16, shape)?;
        self.put(&b)
    }
    /// BF16 vectors (concatenated) as FP32.
    fn f32s(&mut self, names: &[String], n: usize) -> Result<u64> {
        let mut all = Vec::new();
        for name in names {
            all.extend(bf16_to_f32(&self.raw(name, DType::BF16, &[n])?));
        }
        let bytes: Vec<u8> = all.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.put(&bytes)
    }
    fn ln(&mut self, base: &str) -> Result<(u64, u64)> {
        Ok((self.f32s(&[format!("{base}.weight")], VD)?, self.f32s(&[format!("{base}.bias")], VD)?))
    }
    /// MXFP8 matrices with the same K stacked row-wise.
    fn mx8(&mut self, bases: &[String], n: usize, kk: usize) -> Result<Mx8> {
        let (mut c, mut sc) = (Vec::new(), Vec::new());
        for b in bases {
            c.extend(self.raw(&format!("{b}.weight"), DType::F8E4M3, &[n, kk])?);
            sc.extend(self.raw(&format!("{b}.weight_scale_inv"), DType::U8, &[n, kk / 32])?);
        }
        Ok(Mx8 { codes: self.put(&c)?, scales: self.put(&sc)?, n: n * bases.len(), k: kk })
    }
    fn nvfp4(&mut self, base: &str, n: usize, kk: usize) -> Result<mk::Nvfp4> {
        let c = self.raw(&format!("{base}.weight"), DType::U8, &[n, kk / 2])?;
        let sc = self.raw(&format!("{base}.weight_scale"), DType::F8E4M3, &[n, kk / 16])?;
        let w2 = self.raw(&format!("{base}.weight_scale_2"), DType::F32, &[1])?;
        let ws2 = f32::from_le_bytes(w2[..4].try_into().unwrap());
        ensure!(ws2.is_finite() && ws2 > 0.0, "{base}.weight_scale_2 = {ws2}");
        Ok(mk::Nvfp4 { codes: self.put(&c)?, scales: self.put(&sc)?, ws2, n, k: kk })
    }
}

pub const TOWER: &str = "model.vision_tower.";

/// Number of vision tensors [`Vision::load`] reads: 9 outside the blocks, 23 per block.
pub const TENSORS: usize = 9 + LAYERS * 23;

impl Vision {
    pub fn load(dir: &Path, s: &Stream, act: VisionAct) -> Result<Self> {
        let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json")?)?;
        let ck = Checkpoint::open(dir)?;
        Self::load_from(&c, &ck, s, act)
    }

    pub fn load_from(c: &Value, ck: &Checkpoint, s: &Stream, act: VisionAct) -> Result<Self> {
        let full = check_config(c)?;
        let mut up = Up { ck, s, buffers: Vec::new(), bytes: 0 };
        let pe = up.raw(&format!("{TOWER}patch_embedder.patch_embedding.weight"), DType::BF16, &[VD, PATCH_VALUES])?;
        let mut padded = vec![0u8; VD * PVP * 2];
        for r in 0..VD {
            padded[r * PVP * 2..r * PVP * 2 + PATCH_VALUES * 2].copy_from_slice(&pe[r * PATCH_VALUES * 2..(r + 1) * PATCH_VALUES * 2]);
        }
        let patch = up.put(&padded)?;
        let pos_table = up.bf16(&format!("{TOWER}patch_embedder.position_embedding_table.weight"), &[POS * POS, VD])?;
        let ln_pre = up.ln(&format!("{TOWER}ln_pre"))?;
        let ln_post = up.ln(&format!("{TOWER}ln_post"))?;
        let mut layers = Vec::with_capacity(LAYERS);
        for (l, &full) in full.iter().enumerate() {
            let p = format!("{TOWER}layers.{l}.");
            let qkv_names: Vec<String> = ["q", "k", "v"].iter().map(|x| format!("{p}attn.{x}_proj")).collect();
            layers.push(Layer {
                full,
                ln1: up.ln(&format!("{p}norm1"))?,
                ln2: up.ln(&format!("{p}norm2"))?,
                qkv: up.mx8(&qkv_names, VD, VD)?,
                qkv_b: up.f32s(&qkv_names.iter().map(|b| format!("{b}.bias")).collect::<Vec<_>>(), VD)?,
                proj: up.mx8(&[format!("{p}attn.proj")], VD, VD)?,
                proj_b: up.f32s(&[format!("{p}attn.proj.bias")], VD)?,
                fc1: up.nvfp4(&format!("{p}mlp.fc1"), VFF, VD)?,
                fc1_b: up.f32s(&[format!("{p}mlp.fc1.bias")], VFF)?,
                fc2: up.mx8(&[format!("{p}mlp.fc2")], VD, VFF)?,
                fc2_b: up.f32s(&[format!("{p}mlp.fc2.bias")], VD)?,
            });
        }
        let ad1 = up.bf16("model.vision_adapter.fc1.weight", &[ADAPTER, MERGED])?;
        let ad2 = up.bf16("model.vision_adapter.fc2.weight", &[ADAPTER, ADAPTER])?;
        let proj = up.bf16("model.vision_projection.weight", &[D, ADAPTER])?;
        Ok(Self { act, patch, pos_table, ln_pre, ln_post, layers, ad1, ad2, proj, device_bytes: up.bytes, _buffers: up.buffers })
    }

    /// Rows of `images` (each image's tokens row-major over its grid of 2 x 2-patch cells), in groups of up to
    /// 16384 patches. With `dump`, writes FP32 .npy of the first group's stages (grid order): `vision-embed`
    /// (after ln_pre), `vision-layer-NN`, `vision-post` (after ln_post), `vision-adapter`, `vision-rows`.
    pub fn encode(&self, s: &Stream, images: &[Pixels], dump: Option<&Path>) -> Result<Embeddings> {
        ensure!(!images.is_empty(), "no images");
        let per_image: Vec<usize> = images.iter().map(|p| p.tokens()).collect();
        let rows: usize = per_image.iter().sum();
        let out = DeviceBuffer::new((rows * D * F32).max(16))?;
        let mut i = 0;
        let mut r0 = 0;
        let mut first = true;
        while i < images.len() {
            let mut j = i + 1;
            let mut n = images[i].patches();
            while j < images.len() && n + images[j].patches() <= GROUP_PATCHES {
                n += images[j].patches();
                j += 1;
            }
            let group = &images[i..j];
            self.encode_group(s, group, out.addr() + (r0 * D * F32) as u64, if first { dump } else { None })?;
            r0 += group.iter().map(|p| p.tokens()).sum::<usize>();
            first = false;
            i = j;
        }
        s.synchronize()?;
        Ok(Embeddings { rows, per_image, buf: out })
    }

    fn encode_group(&self, s: &Stream, images: &[Pixels], out: u64, dump: Option<&Path>) -> Result<()> {
        let mut prof = Prof::new();
        let lay = Layout::new(images);
        let n = lay.patches;
        let nm = n / 4;
        let alloc = |bytes: usize| DeviceBuffer::new(bytes.max(256));
        let pix = alloc(n * PVP * 2)?;
        let y = alloc(n * VFF.max(3 * VD) * F32)?;
        let x = alloc(n * VD * F32)?;
        let t = alloc(n * VD * F32)?;
        let a = alloc(n * VFF * 2)?;
        let qkv = alloc(n * 3 * VD * 2)?;
        let att = alloc(n * VD * 2)?;
        let (qc, qs) = match self.act {
            VisionAct::Mxfp8 => (Some(alloc(n * VFF)?), Some(alloc(n * VFF / 32)?)),
            VisionAct::Bf16 => (None, None),
        };
        let sh = alloc(nm * MERGED * 2)?;
        let af = alloc(nm * D * F32)?;
        let ab = alloc(nm * ADAPTER * 2)?;
        let dev_i32 = |v: &[i32]| -> Result<DeviceBuffer> {
            let b = alloc(v.len() * 4)?;
            s.upload_to(b.addr(), v)?;
            Ok(b)
        };
        let perm = dev_i32(&lay.perm)?;
        let shuffle_src = dev_i32(&lay.shuffle)?;
        let win_work = dev_i32(&lay.win_work)?;
        let win_segs = dev_i32(&lay.win_segs)?;
        let full_work = dev_i32(&lay.full_work)?;
        let full_segs = dev_i32(&lay.full_segs)?;
        let pos_i = dev_i32(&lay.pos_idx)?;
        let pos_w = alloc(lay.pos_w.len() * 4)?;
        s.upload_to(pos_w.addr(), &lay.pos_w)?;
        let cs = alloc(lay.cs.len() * 4)?;
        s.upload_to(cs.addr(), &lay.cs)?;
        // Patches, K padded with zeros.
        let mut host = vec![0u16; n * PVP];
        let mut r = 0;
        for p in images {
            for q in 0..p.patches() {
                host[r * PVP..r * PVP + PATCH_VALUES].copy_from_slice(&p.data[q * PATCH_VALUES..(q + 1) * PATCH_VALUES]);
                r += 1;
            }
        }
        s.upload_to(pix.addr(), &host)?;
        s.synchronize()?;
        drop(host);

        let save = |name: &str, addr: u64, cols: usize, window: bool| -> Result<()> {
            let Some(d) = dump else { return Ok(()) };
            std::fs::create_dir_all(d)?;
            let h = s.download::<f32>(addr, n * cols)?;
            let mut g = vec![0f32; n * cols];
            for w in 0..n {
                let src = if window { w } else { lay.perm[w] as usize };
                let dst = if window { lay.perm[w] as usize } else { w };
                g[dst * cols..(dst + 1) * cols].copy_from_slice(&h[src * cols..(src + 1) * cols]);
            }
            write_npy(&d.join(format!("{name}.npy")), &g, &[n, cols])
        };
        let mx = |a_bf: u64, w: &Mx8, yy: u64, m: usize| -> Result<()> {
            match (self.act, qc.as_ref(), qs.as_ref()) {
                (VisionAct::Mxfp8, Some(c), Some(sc)) => {
                    k::mxfp8_rows(s, a_bf, m, w.k, w.k, c.addr(), sc.addr())?;
                    k::gemm_mx8(s, c.addr(), sc.addr(), w.codes, w.scales, yy, w.n, m, w.n, w.k)
                }
                _ => k::gemm_f32(s, a_bf, w.k, WeightFormat::Mxfp8, w.codes, w.k, w.scales, yy, w.n, m, w.n, w.k, 1.0, false),
            }
        };

        prof.tick(s, "setup")?;
        // Patch embedding (grid order), positions and the window order, ln_pre.
        k::gemm_f32(s, pix.addr(), PVP, WeightFormat::Bf16, self.patch, PVP, 0, y.addr(), VD, n, VD, PVP, 1.0, false)?;
        v::embed_pos(s, y.addr(), perm.addr(), pos_i.addr(), pos_w.addr(), self.pos_table, n, t.addr())?;
        v::layernorm(s, t.addr(), VD, n, VD, self.ln_pre.0, self.ln_pre.1, EPS, x.addr(), VD, 0, 0)?;
        save("vision-embed", x.addr(), VD, true)?;
        prof.tick(s, "embed")?;
        for (li, l) in self.layers.iter().enumerate() {
            v::layernorm(s, x.addr(), VD, n, VD, l.ln1.0, l.ln1.1, EPS, 0, 0, a.addr(), VD)?;
            prof.tick(s, "norms, bias, GELU")?;
            mx(a.addr(), &l.qkv, y.addr(), n)?;
            prof.tick(s, "qkv")?;
            v::qkv_rope(s, y.addr(), l.qkv_b, cs.addr(), n, qkv.addr())?;
            prof.tick(s, "norms, bias, GELU")?;
            let (work, segs, items) = if l.full {
                (&full_work, &full_segs, lay.full_work.len() / 2)
            } else {
                (&win_work, &win_segs, lay.win_work.len() / 2)
            };
            v::attention(s, qkv.addr(), work.addr(), items, segs.addr(), att.addr())?;
            prof.tick(s, if l.full { "attention, full" } else { "attention, windows" })?;
            mx(att.addr(), &l.proj, y.addr(), n)?;
            prof.tick(s, "proj")?;
            v::bias_residual(s, x.addr(), y.addr(), VD, l.proj_b, n)?;
            v::layernorm(s, x.addr(), VD, n, VD, l.ln2.0, l.ln2.1, EPS, 0, 0, a.addr(), VD)?;
            prof.tick(s, "norms, bias, GELU")?;
            mk::w4a16(s, a.addr(), VD, &l.fc1, y.addr(), VFF, n, mk::CFG_AUTO)?;
            prof.tick(s, "fc1")?;
            v::bias_gelu(s, y.addr(), VFF, l.fc1_b, n, VFF, a.addr(), VFF)?;
            prof.tick(s, "norms, bias, GELU")?;
            mx(a.addr(), &l.fc2, y.addr(), n)?;
            prof.tick(s, "fc2")?;
            v::bias_residual(s, x.addr(), y.addr(), VD, l.fc2_b, n)?;
            prof.tick(s, "norms, bias, GELU")?;
            save(&format!("vision-layer-{li:02}"), x.addr(), VD, true)?;
        }
        v::layernorm(s, x.addr(), VD, n, VD, self.ln_post.0, self.ln_post.1, EPS, t.addr(), VD, 0, 0)?;
        save("vision-post", t.addr(), VD, true)?;
        v::shuffle(s, t.addr(), shuffle_src.addr(), nm, sh.addr())?;
        k::gemm_f32(s, sh.addr(), MERGED, WeightFormat::Bf16, self.ad1, MERGED, 0, af.addr(), ADAPTER, nm, ADAPTER, MERGED, 1.0, false)?;
        v::bias_gelu(s, af.addr(), ADAPTER, 0, nm, ADAPTER, ab.addr(), ADAPTER)?;
        k::gemm_f32(s, ab.addr(), ADAPTER, WeightFormat::Bf16, self.ad2, ADAPTER, 0, af.addr(), ADAPTER, nm, ADAPTER, ADAPTER, 1.0, false)?;
        v::bias_gelu(s, af.addr(), ADAPTER, 0, nm, ADAPTER, ab.addr(), ADAPTER)?;
        k::gemm_f32(s, ab.addr(), ADAPTER, WeightFormat::Bf16, self.proj, ADAPTER, 0, af.addr(), D, nm, D, ADAPTER, 1.0, false)?;
        v::rms_rows(s, af.addr(), nm, D, EPS, out)?;
        if let Some(d) = dump {
            let h = s.download::<f32>(out, nm * D)?;
            write_npy(&d.join("vision-rows.npy"), &h, &[nm, D])?;
        }
        s.synchronize()?;
        prof.tick(s, "merge, adapter, projection")?;
        prof.report(n);
        Ok(())
    }
}

/// Per-stage times of one encode with QUENCH6K_MUSE_VISION_PROFILE set (the stream is synchronized after every
/// stage, so the total is above the unprofiled time).
struct Prof {
    last: Option<std::time::Instant>,
    acc: Vec<(&'static str, f64)>,
}

impl Prof {
    fn new() -> Self {
        let on = std::env::var_os("QUENCH6K_MUSE_VISION_PROFILE").is_some();
        Prof { last: on.then(std::time::Instant::now), acc: Vec::new() }
    }

    fn tick(&mut self, s: &Stream, name: &'static str) -> Result<()> {
        let Some(t0) = self.last else { return Ok(()) };
        s.synchronize()?;
        let now = std::time::Instant::now();
        let ms = now.duration_since(t0).as_secs_f64() * 1e3;
        match self.acc.iter_mut().find(|(k, _)| *k == name) {
            Some(e) => e.1 += ms,
            None => self.acc.push((name, ms)),
        }
        self.last = Some(now);
        Ok(())
    }

    fn report(&self, patches: usize) {
        if self.last.is_none() {
            return;
        }
        let total: f64 = self.acc.iter().map(|e| e.1).sum();
        let parts: Vec<String> = self.acc.iter().map(|(k, ms)| format!("{k} {ms:.1}")).collect();
        eprintln!("vision profile, {patches} patches: {total:.1} ms = {}", parts.join(", "));
    }
}

/// Host-side layout of a group of images: the window order, attention segments, position samples, RoPE angles
/// and the merge's sources.
pub struct Layout {
    pub patches: usize,
    /// perm[w] = grid-order patch at window position w (offsets of earlier images included).
    pub perm: Vec<i32>,
    /// Work items (q0, segment) and segments (begin, end) of the window and the full blocks.
    pub win_work: Vec<i32>,
    pub win_segs: Vec<i32>,
    pub full_work: Vec<i32>,
    pub full_segs: Vec<i32>,
    /// Per grid-order patch: 4 table rows and 4 weights.
    pub pos_idx: Vec<i32>,
    pub pos_w: Vec<f32>,
    /// Per window position: (cos, sin) of the 48 angles.
    pub cs: Vec<f32>,
    /// Per merged token and q = dy * 2 + dx: the window position of its patch.
    pub shuffle: Vec<i32>,
}

/// The position table's bilinear samples for a grid of gh x gw patches, in FP32 as the reference computes them:
/// (row, column) of patch i -> 4 table rows (floor/floor, floor/ceil, ceil/floor, ceil/ceil) and weights (zero
/// for samples outside the table).
pub fn pos_samples(gh: usize, gw: usize) -> (Vec<i32>, Vec<f32>) {
    let axis = |g: usize| -> Vec<(i64, f32)> {
        let step = (POS as f64 / g as f64) as f32;
        (0..g)
            .map(|i| {
                let p = (i as f32 + 0.5f32) * step - 0.5f32;
                let fl = p.floor();
                (fl as i64, p - fl)
            })
            .collect()
    };
    let (hs, ws) = (axis(gh), axis(gw));
    let valid = |i: i64| (0..POS as i64).contains(&i);
    let clip = |i: i64| i.clamp(0, POS as i64 - 1);
    let mut idx = Vec::with_capacity(gh * gw * 4);
    let mut wt = Vec::with_capacity(gh * gw * 4);
    for &(hf, hfr) in &hs {
        for &(wf, wfr) in &ws {
            let (hc, wc) = (hf + 1, wf + 1);
            let corners = [(hf, wf, (1.0 - hfr) * (1.0 - wfr)), (hf, wc, (1.0 - hfr) * wfr), (hc, wf, hfr * (1.0 - wfr)), (hc, wc, hfr * wfr)];
            for (h, w, x) in corners {
                idx.push((clip(h) * POS as i64 + clip(w)) as i32);
                wt.push(if valid(h) && valid(w) { x } else { 0.0 });
            }
        }
    }
    (idx, wt)
}

/// Grid-order patches in the window order: 32 x 32 tiles of the grid row-major, each tile's patches row-major;
/// and the tiles' sizes.
pub fn window_order(gh: usize, gw: usize) -> (Vec<usize>, Vec<usize>) {
    let (th, tw) = (gh.div_ceil(POS), gw.div_ceil(POS));
    let mut order = Vec::with_capacity(gh * gw);
    let mut sizes = Vec::with_capacity(th * tw);
    for ty in 0..th {
        for tx in 0..tw {
            let before = order.len();
            for r in ty * POS..((ty + 1) * POS).min(gh) {
                for c in tx * POS..((tx + 1) * POS).min(gw) {
                    order.push(r * gw + c);
                }
            }
            sizes.push(order.len() - before);
        }
    }
    (order, sizes)
}

impl Layout {
    pub fn new(images: &[Pixels]) -> Self {
        let inv_freq: Vec<f64> = (0..ROT / 2).map(|i| ROPE_THETA.powf(-((2 * i) as f64) / ROT as f64)).collect();
        let mut l = Layout {
            patches: 0,
            perm: Vec::new(),
            win_work: Vec::new(),
            win_segs: Vec::new(),
            full_work: Vec::new(),
            full_segs: Vec::new(),
            pos_idx: Vec::new(),
            pos_w: Vec::new(),
            cs: Vec::new(),
            shuffle: Vec::new(),
        };
        let add_seg = |work: &mut Vec<i32>, segs: &mut Vec<i32>, b: usize, e: usize| {
            let id = (segs.len() / 2) as i32;
            segs.extend([b as i32, e as i32]);
            for q0 in (b..e).step_by(ATT_ROWS) {
                work.extend([q0 as i32, id]);
            }
        };
        for p in images {
            let (gh, gw) = (p.gh, p.gw);
            let off = l.patches;
            let (order, sizes) = window_order(gh, gw);
            let mut inv = vec![0usize; gh * gw];
            for (w, &i) in order.iter().enumerate() {
                inv[i] = w;
                l.perm.push((off + i) as i32);
                let (row, col) = ((i / gw + 1) as f64, (i % gw + 1) as f64);
                for j in 0..ROT {
                    let a = if j < ROT / 2 { col * inv_freq[j] } else { row * inv_freq[j - ROT / 2] };
                    l.cs.extend([a.cos() as f32, a.sin() as f32]);
                }
            }
            let mut b = off;
            for sz in sizes {
                add_seg(&mut l.win_work, &mut l.win_segs, b, b + sz);
                b += sz;
            }
            add_seg(&mut l.full_work, &mut l.full_segs, off, off + gh * gw);
            let (pi, pw) = pos_samples(gh, gw);
            l.pos_idx.extend(pi);
            l.pos_w.extend(pw);
            for rr in 0..gh / MERGE {
                for cc in 0..gw / MERGE {
                    for dy in 0..MERGE {
                        for dx in 0..MERGE {
                            l.shuffle.push((off + inv[(rr * MERGE + dy) * gw + cc * MERGE + dx]) as i32);
                        }
                    }
                }
            }
            l.patches += gh * gw;
        }
        l
    }
}

/// Image rows placed at a sequence's `<|patch|>` tokens in order: the k-th `<|patch|>` of the sequence takes row
/// k. [`ImageRows::tokens`] gives a step's token ids with the image tokens replaced by -1 - row, which the text
/// forward reads as "row of the image rows" (this type is the text engine's [`super::forward::ImageRows`] hook).
pub struct ImageRows {
    pub emb: Embeddings,
    /// Sequence positions of the `<|patch|>` tokens, ascending.
    positions: Vec<usize>,
}

impl ImageRows {
    /// For the sequence `tokens` (at least every token up to the last `<|patch|>`).
    pub fn new(emb: Embeddings, tokens: &[i32]) -> Result<Self> {
        let positions: Vec<usize> = tokens.iter().enumerate().filter(|(_, t)| **t == IMAGE_TOKEN).map(|(i, _)| i).collect();
        ensure!(positions.len() == emb.rows, "{} <|patch|> tokens in the sequence, {} image rows", positions.len(), emb.rows);
        Ok(Self { emb, positions })
    }

    /// The ids of the step at positions pos..pos + t: image tokens as -1 - row.
    pub fn tokens(&self, step: &[i32], pos: usize) -> Vec<i32> {
        step_ids(&self.positions, step, pos)
    }
}

/// The engine's image hook: step token ids -1 - k take row k of the sequence's image rows ([`ImageRows::tokens`]).
impl super::forward::ImageRows for ImageRows {
    fn fill(&self, s: &Stream, _pos0: usize, tokens: &[i32], ids: u64, h: u64) -> Result<()> {
        ensure!(
            tokens.iter().all(|&x| x >= 0 || ((-1 - x) as usize) < self.emb.rows),
            "image row past the sequence's {} image rows",
            self.emb.rows
        );
        v::splice(s, h, tokens.len(), D, ids, self.emb.addr())
    }
}

/// `step` (the tokens at positions pos..) with the image tokens at `positions` (ascending; the k-th takes image
/// row k) replaced by -1 - k.
pub fn step_ids(positions: &[usize], step: &[i32], pos: usize) -> Vec<i32> {
    let first = positions.partition_point(|&p| p < pos);
    let mut out = step.to_vec();
    for (k, &p) in positions[first..].iter().enumerate() {
        if p >= pos + step.len() {
            break;
        }
        out[p - pos] = -1 - (first + k) as i32;
    }
    out
}

/// Expands every `<|patch|>` of a prompt that carries one per image (the collapsed form) into the image's
/// `<|image_start|> <|patch|> x tokens <|image_end|>`. A prompt already in the expanded form (with
/// `<|image_start|>`) is checked against the images' token counts and returned as it is.
pub fn expand_prompt(ids: &[i32], tokens_per_image: &[usize]) -> Result<Vec<i32>> {
    if ids.contains(&IMAGE_START) {
        let mut runs = Vec::new();
        let mut i = 0;
        while i < ids.len() {
            if ids[i] == IMAGE_START {
                let mut j = i + 1;
                while j < ids.len() && ids[j] == IMAGE_TOKEN {
                    j += 1;
                }
                ensure!(j < ids.len() && ids[j] == IMAGE_END, "<|image_start|> at {i} without <|image_end|> after its patches");
                runs.push(j - i - 1);
                i = j;
            }
            i += 1;
        }
        ensure!(runs == tokens_per_image, "image token runs {runs:?}, the images have {tokens_per_image:?}");
        ensure!(ids.iter().filter(|&&t| t == IMAGE_TOKEN).count() == runs.iter().sum::<usize>(), "<|patch|> outside an image");
        return Ok(ids.to_vec());
    }
    let n = ids.iter().filter(|&&t| t == IMAGE_TOKEN).count();
    ensure!(n == tokens_per_image.len(), "{n} <|patch|> placeholders, {} images", tokens_per_image.len());
    let mut out = Vec::with_capacity(ids.len() + tokens_per_image.iter().sum::<usize>() + 2 * n);
    let mut k = 0;
    for &t in ids {
        if t == IMAGE_TOKEN {
            out.push(IMAGE_START);
            out.extend(std::iter::repeat_n(IMAGE_TOKEN, tokens_per_image[k]));
            out.push(IMAGE_END);
            k += 1;
        } else {
            out.push(t);
        }
    }
    Ok(out)
}

/// A little-endian C-order .npy array of FP32 (`<f4`) or INT64 (`<i8`, converted to f64 losslessly below
/// 2^53): (shape, values as f64 for i8 / f32 widened).
pub enum Npy {
    F32(Vec<usize>, Vec<f32>),
    I64(Vec<usize>, Vec<i64>),
}

pub fn read_npy(path: &Path) -> Result<Npy> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(b.len() > 10 && &b[..6] == b"\x93NUMPY", "{}: not a .npy file", path.display());
    let (hlen, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into()?) as usize, 12) };
    let header = std::str::from_utf8(&b[at..at + hlen])?;
    ensure!(header.contains("'fortran_order': False"), "{}: Fortran order", path.display());
    let sh = header.split("'shape': (").nth(1).and_then(|r| r.split(')').next()).context("npy shape")?;
    let shape: Vec<usize> = sh.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
    let data = &b[at + hlen..];
    let count: usize = shape.iter().product();
    if header.contains("'descr': '<f4'") {
        ensure!(data.len() == count * 4, "{}: {} data bytes for shape {shape:?}", path.display(), data.len());
        Ok(Npy::F32(shape, data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()))
    } else if header.contains("'descr': '<i8'") {
        ensure!(data.len() == count * 8, "{}: {} data bytes for shape {shape:?}", path.display(), data.len());
        Ok(Npy::I64(shape, data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()))
    } else {
        bail!("{}: dtype not <f4 or <i8 ({header})", path.display())
    }
}

pub fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    match read_npy(path)? {
        Npy::F32(s, v) => Ok((s, v)),
        Npy::I64(..) => bail!("{}: INT64, expected FP32", path.display()),
    }
}

pub use crate::mistral5::vision::write_npy;

/// A reference image directory: `pixel_values.npy` (FP32 [patches, 1176]) and `grid_thw.npy` (INT64 [t, h, w]),
/// or a fixture's `image-N-pixel_values.npy` / `image-N-grid_thw.npy` with `prefix` "image-N-".
pub fn read_pixels(dir: &Path, prefix: &str) -> Result<Pixels> {
    let g = match read_npy(&dir.join(format!("{prefix}grid_thw.npy")))? {
        Npy::I64(_, v) => v,
        Npy::F32(..) => bail!("grid_thw: FP32"),
    };
    ensure!(g.len() == 3 && g[0] == 1, "grid_thw {g:?}: one frame group expected");
    let (shape, data) = read_npy_f32(&dir.join(format!("{prefix}pixel_values.npy")))?;
    ensure!(shape.len() == 2 && shape[1] == PATCH_VALUES, "pixel_values shape {shape:?}");
    Pixels::from_f32(g[1] as usize, g[2] as usize, &data)
}

/// A fixture's images as the reference preprocessed them (`image-0-...`, `image-1-...`).
pub fn fixture_pixels(dir: &Path) -> Result<Vec<Pixels>> {
    let mut out = Vec::new();
    for i in 0.. {
        let prefix = format!("image-{i}-");
        if !dir.join(format!("{prefix}pixel_values.npy")).exists() {
            break;
        }
        out.push(read_pixels(dir, &prefix)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows() {
        // 34 x 46 patches: tiles 2 x 2 (32 x 32, 32 x 14, 2 x 32, 2 x 14).
        let (order, sizes) = window_order(34, 46);
        assert_eq!(sizes, vec![1024, 448, 64, 28]);
        assert_eq!(order.len(), 34 * 46);
        assert_eq!(&order[..3], &[0, 1, 2]);
        assert_eq!(order[32], 46); // second row of the first tile
        assert_eq!(order[1024], 32); // first patch of the second tile
        let mut s = order.clone();
        s.sort();
        assert!(s.iter().enumerate().all(|(i, &v)| i == v));
    }

    #[test]
    fn positions() {
        // A 32 x 32 grid samples the table exactly: weight 1 on the patch's own row.
        let (idx, w) = pos_samples(32, 32);
        for i in [0usize, 33, 1023] {
            assert_eq!(idx[i * 4], i as i32);
            assert_eq!(w[i * 4], 1.0);
            assert_eq!(w[i * 4 + 1..i * 4 + 4], [0.0, 0.0, 0.0]);
        }
        // 64 rows: row 0 samples at -0.25: floor -1 is outside (weight 0), ceil 0 takes 0.75.
        let (idx, w) = pos_samples(64, 32);
        assert_eq!((w[0], w[2]), (0.0, 0.75));
        assert_eq!(idx[2], 0);
        // Weights of an interior patch sum to one.
        let s: f32 = w[(10 * 32 + 5) * 4..(10 * 32 + 5) * 4 + 4].iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn prompt_expansion() {
        let ids = [1, IMAGE_TOKEN, 5, IMAGE_TOKEN, 7];
        let e = expand_prompt(&ids, &[2, 1]).unwrap();
        assert_eq!(e, vec![1, IMAGE_START, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_END, 5, IMAGE_START, IMAGE_TOKEN, IMAGE_END, 7]);
        assert_eq!(expand_prompt(&e, &[2, 1]).unwrap(), e);
        assert!(expand_prompt(&e, &[1, 2]).is_err());
        assert!(expand_prompt(&ids, &[2]).is_err());
    }

    #[test]
    fn image_rows_tokens() {
        let seq = [1, IMAGE_START, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_END, IMAGE_START, IMAGE_TOKEN, IMAGE_END];
        let positions = [2usize, 3, 6];
        assert_eq!(step_ids(&positions, &seq[0..3], 0), vec![1, IMAGE_START, -1]);
        assert_eq!(step_ids(&positions, &seq[3..8], 3), vec![-2, IMAGE_END, IMAGE_START, -3, IMAGE_END]);
    }

    #[test]
    fn tensor_count() {
        assert_eq!(TENSORS, 1159);
    }
}
