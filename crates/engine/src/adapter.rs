//! Weight adapters from a PEFT LoRA directory (`adapter_config.json` and `adapter_model.safetensors`), applied
//! with a per-sequence scale, so one loaded model serves the base and the adapted variant side by side:
//!
//! - Rank 1 on the blocks' output projections (`linear_attn.out_proj`, `self_attn.o_proj`), Flash-Next: the
//!   forward pass adds `scale * b (a . x)` to a projection's output.
//! - Projections (abliterations): a LoRA whose every module on a layer has the same `lora_B = c B` (B
//!   orthonormal, r <= 2) and `lora_A = B^T W` edits each residual writer as `W' = W + c B B^T W`, so the
//!   layer's block outputs (attention, and the MLP's routed and shared experts together) become
//!   `y + c B (B^T y)`. The targets may be the output projections, `mlp.shared_expert.down_proj` and the
//!   fused routed experts (`mlp.experts.down_proj` through PEFT's `target_parameters`). The loader checks
//!   the structure against the model's output projections and refuses anything else.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use quench6k_cuda::{DeviceBuffer, Stream};

use crate::model::{Block, Model, dims};

/// Input width of the output projections (GDN value heads, QSA heads).
pub const K: usize = 6144;

pub struct Adapter {
    /// Rank 1 (Flash-Next), per layer: (a [K] F32, b [2560] F32 with lora_alpha / r folded in).
    pub layers: Vec<Option<(DeviceBuffer, DeviceBuffer)>>,
    /// Projections, per layer: (U [r, D], V [r, D], r) with `y += scale U (V^T y)` on both block outputs.
    pub projections: Vec<Option<(DeviceBuffer, DeviceBuffer, usize)>>,
}

fn f16(bits: u16) -> f32 {
    let (sign, exp, mant) = (
        (bits >> 15) as u32,
        ((bits >> 10) & 0x1f) as i32,
        (bits & 0x3ff) as u32,
    );
    let v = match exp {
        0 => mant as f32 * (-24f32).exp2(),
        31 => {
            if mant == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(((exp + 112) as u32) << 23 | mant << 13),
    };
    if sign == 1 { -v } else { v }
}

fn floats(dtype: &str, data: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F16" => data
            .chunks_exact(2)
            .map(|b| f16(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        "BF16" => data
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
            .collect(),
        "F32" => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        other => bail!("adapter tensor dtype {other}"),
    })
}

impl Adapter {
    pub fn load(dir: &Path, model: &Model, stream: &Stream) -> Result<Self> {
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("adapter_config.json"))
                .with_context(|| format!("reading {}/adapter_config.json", dir.display()))?,
        )?;
        let r = config["r"].as_u64().context("adapter_config.json: r")?;
        if dims().shape != quench6k_cuda::kernels::QwenShape::FlashNext || r != 1 {
            return Self::load_projection(dir, &config, model, stream);
        }
        crate::model::require_flash_next("a rank-1 adapter")?;
        ensure!(r == 1, "only rank-1 adapters are supported (r = {r})");
        let scaling = config["lora_alpha"]
            .as_f64()
            .context("adapter_config.json: lora_alpha")? as f32
            / r as f32;
        let bytes = std::fs::read(dir.join("adapter_model.safetensors"))
            .with_context(|| format!("reading {}/adapter_model.safetensors", dir.display()))?;
        ensure!(bytes.len() >= 8, "adapter file too short");
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        ensure!(
            8 + header_len <= bytes.len(),
            "adapter header exceeds the file"
        );
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..8 + header_len])?;
        let data = &bytes[8 + header_len..];
        let tensor = |name: &str, want: [usize; 2]| -> Result<Vec<f32>> {
            let t = header
                .get(name)
                .with_context(|| format!("adapter has no {name}"))?;
            let shape: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
            ensure!(shape == want, "{name}: shape {shape:?}, want {want:?}");
            let [a, b]: [usize; 2] = serde_json::from_value(t["data_offsets"].clone())?;
            ensure!(
                a <= b && b <= data.len(),
                "{name}: data range outside the file"
            );
            floats(t["dtype"].as_str().unwrap_or(""), &data[a..b])
        };
        let mut layers: Vec<Option<(DeviceBuffer, DeviceBuffer)>> =
            (0..dims().layers).map(|_| None).collect();
        let mut found = 0;
        for name in header.keys().filter(|n| n.ends_with(".lora_A.weight")) {
            let module = name.trim_end_matches(".lora_A.weight");
            let rest = module
                .split(".layers.")
                .nth(1)
                .with_context(|| format!("{name}: no layer index"))?;
            let (layer, proj) = rest
                .split_once('.')
                .with_context(|| format!("{name}: no module"))?;
            let layer: usize = layer
                .parse()
                .with_context(|| format!("{name}: layer index"))?;
            ensure!(
                layer < dims().layers && module.contains("model.language_model.layers."),
                "{name}: not a text-model layer"
            );
            match (proj, &model.layers[layer].block) {
                ("linear_attn.out_proj", Block::Gdn(_)) | ("self_attn.o_proj", Block::Qsa(_)) => {}
                _ => bail!(
                    "{name}: unsupported module (adapters cover linear_attn.out_proj and self_attn.o_proj)"
                ),
            }
            let a = tensor(name, [1, K])?;
            let b: Vec<f32> = tensor(&format!("{module}.lora_B.weight"), [dims().d, 1])?
                .iter()
                .map(|v| v * scaling)
                .collect();
            let (da, db) = (DeviceBuffer::zeroed(K * 4)?, DeviceBuffer::zeroed(dims().d * 4)?);
            stream.upload(&da, &a)?;
            stream.upload(&db, &b)?;
            ensure!(
                layers[layer].replace((da, db)).is_none(),
                "{name}: two adapters on layer {layer}"
            );
            found += 1;
        }
        ensure!(found > 0, "no lora_A tensors in {}", dir.display());
        stream.synchronize()?;
        Ok(Self {
            layers,
            projections: (0..dims().layers).map(|_| None).collect(),
        })
    }

    /// The projection form (see the module documentation): per layer, `U = lora_B * lora_alpha / r` and
    /// `V = lora_B / c`, after checking that every module of the layer has the same `lora_B`, that its
    /// columns are `c` times an orthonormal basis, and that the output projection's `lora_A` is
    /// `V^T W` for the model's own weight W (which also fixes the sign of c).
    fn load_projection(dir: &Path, config: &serde_json::Value, model: &Model, stream: &Stream) -> Result<Self> {
        let r = config["r"].as_u64().context("adapter_config.json: r")? as usize;
        ensure!((1..=2).contains(&r), "projection adapters of rank 1 or 2 (r = {r})");
        let scaling = config["lora_alpha"]
            .as_f64()
            .context("adapter_config.json: lora_alpha")?
            / r as f64;
        ensure!(
            !config["use_dora"].as_bool().unwrap_or(false) && !config["use_rslora"].as_bool().unwrap_or(false),
            "DoRA and rsLoRA adapters are not supported"
        );
        let bytes = std::fs::read(dir.join("adapter_model.safetensors"))
            .with_context(|| format!("reading {}/adapter_model.safetensors", dir.display()))?;
        ensure!(bytes.len() >= 8, "adapter file too short");
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        ensure!(8 + header_len <= bytes.len(), "adapter header exceeds the file");
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..8 + header_len])?;
        let data = &bytes[8 + header_len..];
        let tensor = |name: &str| -> Result<(Vec<usize>, Vec<f64>)> {
            let t = header.get(name).with_context(|| format!("adapter has no {name}"))?;
            let shape: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
            let [a, b]: [usize; 2] = serde_json::from_value(t["data_offsets"].clone())?;
            ensure!(a <= b && b <= data.len(), "{name}: data range outside the file");
            let v = floats(t["dtype"].as_str().unwrap_or(""), &data[a..b])?;
            ensure!(v.len() == shape.iter().product::<usize>(), "{name}: size does not match its shape");
            Ok((shape, v.into_iter().map(f64::from).collect()))
        };
        let d = dims().d;
        let (n_layers, experts) = (dims().layers, dims().experts);
        // Modules by layer: (module path after the layer index, lora_A, lora_B).
        let mut per_layer: Vec<Vec<String>> = vec![Vec::new(); n_layers];
        for name in header.keys().filter(|n| n.ends_with(".lora_A.weight")) {
            let module = name.trim_end_matches(".lora_A.weight");
            let rest = module
                .split("model.language_model.layers.")
                .nth(1)
                .with_context(|| format!("{name}: not a text-model layer"))?;
            let (layer, proj) = rest.split_once('.').with_context(|| format!("{name}: no module"))?;
            let layer: usize = layer.parse().with_context(|| format!("{name}: layer index"))?;
            ensure!(layer < n_layers, "{name}: layer {layer} out of range");
            per_layer[layer].push(proj.to_string());
            let _ = module;
        }
        let prefix = |layer: usize| {
            header
                .keys()
                .find(|n| n.contains(&format!("model.language_model.layers.{layer}.")))
                .map(|n| n[..n.find(&format!("model.language_model.layers.{layer}.")).unwrap()].to_string())
                .unwrap_or_default()
        };
        let mut projections: Vec<Option<(DeviceBuffer, DeviceBuffer, usize)>> = (0..n_layers).map(|_| None).collect();
        for (layer, modules) in per_layer.iter().enumerate() {
            if modules.is_empty() {
                continue;
            }
            let base = format!("{}model.language_model.layers.{layer}.", prefix(layer));
            let out = match &model.layers[layer].block {
                Block::Gdn(g) => ("linear_attn.out_proj", g.out),
                Block::Qsa(q) => ("self_attn.o_proj", q.o),
            };
            for m in modules {
                ensure!(
                    m == out.0 || m == "mlp.shared_expert.down_proj" || m == "mlp.experts",
                    "{base}{m}: unsupported module (projection adapters cover the output projections, \
                     mlp.shared_expert.down_proj and mlp.experts.down_proj)"
                );
            }
            ensure!(
                modules.iter().any(|m| m == out.0),
                "layer {layer}: the adapter does not edit {}, so it is not a projection of the layer's outputs",
                out.0
            );
            ensure!(
                modules.iter().any(|m| m == "mlp.shared_expert.down_proj") && modules.iter().any(|m| m == "mlp.experts"),
                "layer {layer}: a projection adapter must edit both MLP writers (shared and routed experts)"
            );
            // lora_B [d, r] of the output projection: c times an orthonormal basis.
            let (bshape, lb) = tensor(&format!("{base}{}.lora_B.weight", out.0))?;
            ensure!(bshape == [d, r], "{base}{}.lora_B.weight: shape {bshape:?}, want [{d}, {r}]", out.0);
            let col = |m: &[f64], j: usize, cols: usize| -> Vec<f64> { (0..d).map(|i| m[i * cols + j]).collect() };
            let bcols: Vec<Vec<f64>> = (0..r).map(|j| col(&lb, j, r)).collect();
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let c2 = dot(&bcols[0], &bcols[0]);
            ensure!(c2 > 0.0, "layer {layer}: zero lora_B");
            for i in 0..r {
                for j in 0..r {
                    let want = if i == j { c2 } else { 0.0 };
                    ensure!(
                        (dot(&bcols[i], &bcols[j]) - want).abs() <= 1e-4 * c2,
                        "layer {layer}: lora_B's columns are not a scaled orthonormal basis"
                    );
                }
            }
            // The other writers carry the same lora_B (the routed experts' in PEFT's target_parameters
            // layout: column j * experts + e holds expert e's column j).
            let same = |name: &str, cols: usize, map: &dyn Fn(usize) -> usize| -> Result<()> {
                let (shape, b) = tensor(name)?;
                ensure!(shape == [d, cols], "{name}: shape {shape:?}, want [{d}, {cols}]");
                for k in 0..cols {
                    let j = map(k);
                    let diff = (0..d).map(|i| (b[i * cols + k] - bcols[j][i]).abs()).fold(0.0, f64::max);
                    ensure!(diff <= 1e-6 * c2.sqrt(), "{name}: lora_B differs from {}'s on this layer", out.0);
                }
                Ok(())
            };
            same(&format!("{base}mlp.shared_expert.down_proj.lora_B.weight"), r, &|k| k)?;
            same(&format!("{base}mlp.experts.lora_B.weight"), r * experts, &|k| k / experts)?;
            let (ashape, _) = tensor(&format!("{base}mlp.experts.lora_A.weight"))?;
            ensure!(
                ashape == [r * experts, dims().expert_width],
                "{base}mlp.experts.lora_A.weight: shape {ashape:?}"
            );
            // lora_A of the output projection is V^T W for the model's weight: fixes the sign of c.
            let (ashape, la) = tensor(&format!("{base}{}.lora_A.weight", out.0))?;
            let k = out.1.k;
            ensure!(ashape == [r, k], "{base}{}.lora_A.weight: shape {ashape:?}, want [{r}, {k}]", out.0);
            let w = weight_f64(&out.1, stream)?;
            let mut g = vec![0f64; r * k];
            for (i, wrow) in w.chunks_exact(k).enumerate() {
                for j in 0..r {
                    let bj = bcols[j][i];
                    for (gx, wx) in g[j * k..(j + 1) * k].iter_mut().zip(wrow) {
                        *gx += bj * wx;
                    }
                }
            }
            // A = G / c: c = <G, G> / <G, A>.
            let c = dot(&g, &g) / dot(&g, &la);
            ensure!(
                (c * c - c2).abs() <= 1e-3 * c2,
                "layer {layer}: lora_A is not lora_B^T W / c for the model's {} (|c|^2 {c2:.4} vs c^2 {:.4})",
                out.0,
                c * c
            );
            let resid = la.iter().zip(&g).map(|(a, gx)| (a - gx / c).powi(2)).sum::<f64>().sqrt();
            ensure!(
                resid <= 1e-3 * dot(&la, &la).sqrt(),
                "layer {layer}: lora_A is not lora_B^T W / c for the model's {}",
                out.0
            );
            // y += scaling lora_B (lora_B^T y / c).
            let u: Vec<f32> = (0..r).flat_map(|j| bcols[j].iter().map(|v| (v * scaling) as f32).collect::<Vec<_>>()).collect();
            let v: Vec<f32> = (0..r).flat_map(|j| bcols[j].iter().map(|x| (x / c) as f32).collect::<Vec<_>>()).collect();
            let (du, dv) = (DeviceBuffer::zeroed(r * d * 4)?, DeviceBuffer::zeroed(r * d * 4)?);
            stream.upload(&du, &u)?;
            stream.upload(&dv, &v)?;
            projections[layer] = Some((du, dv, r));
        }
        ensure!(projections.iter().any(Option::is_some), "no lora_A tensors in {}", dir.display());
        stream.synchronize()?;
        Ok(Self {
            layers: (0..n_layers).map(|_| None).collect(),
            projections,
        })
    }

    /// Layers the adapter changes.
    pub fn layer_indices(&self) -> Vec<usize> {
        (0..dims().layers)
            .filter(|&l| self.layers[l].is_some() || self.projections[l].is_some())
            .collect()
    }
}

/// A projection weight [n, k] from the device as f64 (BF16 as stored; INT8 groups dequantized).
fn weight_f64(w: &crate::model::Linear, stream: &Stream) -> Result<Vec<f64>> {
    use quench6k_cuda::kernels::WeightFormat;
    let n = w.n * w.k;
    let bits: Vec<u16> = match w.fmt {
        WeightFormat::Bf16 => stream.download(w.addr, n)?,
        WeightFormat::Int8Group => {
            let tmp = DeviceBuffer::new(n * 2)?;
            quench6k_cuda::kernels::dequant_int8_groups(stream, w.addr, w.scale, w.n, w.k, tmp.addr())?;
            stream.download(tmp.addr(), n)?
        }
        other => bail!("{other:?} output projections are not supported by projection adapters"),
    };
    Ok(bits.into_iter().map(|b| f32::from_bits((b as u32) << 16) as f64).collect())
}

/// The file name of a published abliteration edit ([`EditFile`]).
pub const EDIT_FILE: &str = "abliteration_edit.safetensors";

/// The edit file `path` names: the file itself, or a directory holding [`EDIT_FILE`] and no PEFT
/// `adapter_config.json` (that is a LoRA directory). None: not an edit file.
pub fn edit_file(path: &Path) -> Option<std::path::PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    let f = path.join(EDIT_FILE);
    (path.is_dir() && f.is_file() && !path.join("adapter_config.json").exists()).then_some(f)
}

/// A projection `W' = W - B diag(s) B^T W` of a block's residual writers: B [d, r] (row-major, columns
/// orthonormal), s [r]. Applied to a writer's output y as `y - B diag(s) (B^T y)`.
#[derive(Clone, Debug)]
pub struct BlockEdit {
    pub block: usize,
    pub r: usize,
    pub b: Vec<f64>,
    pub s: Vec<f64>,
}

impl BlockEdit {
    /// The kernel factors ([`quench6k_cuda::kernels::project_rows`]): U [r, d] = -s_j B_j and V [r, d] = B_j
    /// (rows), FP32.
    pub fn factors(&self) -> (Vec<f32>, Vec<f32>) {
        let (r, d) = (self.r, self.b.len() / self.r);
        let col = |j: usize| (0..d).map(move |i| self.b[i * r + j]);
        let u = (0..r).flat_map(|j| col(j).map(move |x| (-self.s[j] * x) as f32)).collect();
        let v = (0..r).flat_map(|j| col(j).map(|x| x as f32)).collect();
        (u, v)
    }
}

/// One residual writer's projection in the per-writer layout ([`EditFile::per_writer`]): layer `layer`'s
/// attention output (`mlp` false: `o_proj`) or MLP output (`mlp` true: `down_proj`).
#[derive(Clone, Debug)]
pub struct WriterEdit {
    pub layer: usize,
    pub mlp: bool,
    /// The projection (its `block` is the layer).
    pub edit: BlockEdit,
}

/// The method the per-writer layout must state (its metadata's `how` or `method`).
pub const PER_WRITER_METHOD: &str = "W' = (I - s V V^T) W";

/// A published abliteration edit (OpenUncensored's `abliteration_edit.safetensors`): the projections that
/// edit a model's residual writers, applied at run time instead of loading edited weights. The reader is
/// generic (F32 tensors, metadata); [`EditFile::per_block`] reads the per-block layout, `B.<block>` [d, r]
/// and `s.<block>` [r] with `W' = W - s B B^T W` on every residual writer of the block (Mistral 5 Nano);
/// [`EditFile::per_writer`] the per-writer layout, `V.layers.<i>.<attn|mlp>.V` [d, r] and `.s` [r] with
/// `W' = (I - s V V^T) W` on layer i's `o_proj` or `down_proj` (Muse Glimmer).
pub struct EditFile {
    pub path: std::path::PathBuf,
    pub metadata: std::collections::BTreeMap<String, String>,
    /// Tensors by name: (shape, values).
    pub tensors: std::collections::BTreeMap<String, (Vec<usize>, Vec<f64>)>,
}

impl EditFile {
    /// Reads every tensor (F32 only) and the metadata, checking the header against the file.
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(bytes.len() >= 8, "{}: too short for safetensors", path.display());
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        ensure!(header_len <= bytes.len() - 8, "{}: header exceeds the file", path.display());
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..8 + header_len]).with_context(|| format!("{}: header", path.display()))?;
        let data = &bytes[8 + header_len..];
        let mut metadata = std::collections::BTreeMap::new();
        let mut tensors = std::collections::BTreeMap::new();
        let mut ranges = Vec::new();
        for (name, t) in &header {
            if name == "__metadata__" {
                for (k, v) in t.as_object().context("__metadata__ is not an object")? {
                    metadata.insert(k.clone(), v.as_str().with_context(|| format!("metadata {k} is not a string"))?.to_string());
                }
                continue;
            }
            ensure!(t["dtype"].as_str() == Some("F32"), "{name}: dtype {} (edit files hold F32 tensors)", t["dtype"]);
            let shape: Vec<usize> = serde_json::from_value(t["shape"].clone()).with_context(|| format!("{name}: shape"))?;
            let [a, b]: [usize; 2] = serde_json::from_value(t["data_offsets"].clone()).with_context(|| format!("{name}: data_offsets"))?;
            ensure!(a <= b && b <= data.len(), "{name}: data range outside the file");
            ensure!(b - a == 4 * shape.iter().product::<usize>(), "{name}: size does not match its shape {shape:?}");
            let v: Vec<f64> = floats("F32", &data[a..b])?.into_iter().map(f64::from).collect();
            ensure!(v.iter().all(|x| x.is_finite()), "{name}: values that are not finite");
            ranges.push((a, b));
            tensors.insert(name.clone(), (shape, v));
        }
        ranges.sort_unstable();
        ensure!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "{}: tensors overlap", path.display());
        Ok(Self { path: path.to_path_buf(), metadata, tensors })
    }

    /// Checks that `b` [d, r] has orthonormal columns and `s` [r] (or one value for every column) finite
    /// strengths; returns the projection.
    pub fn projection(&self, block: usize, b_name: &str, s_name: &str, d: usize) -> Result<BlockEdit> {
        let (bshape, b) = self.tensors.get(b_name).with_context(|| format!("{}: no {b_name}", self.path.display()))?;
        let (sshape, s) = self.tensors.get(s_name).with_context(|| format!("{}: no {s_name}", self.path.display()))?;
        ensure!(bshape.len() == 2 && bshape[0] == d && (1..=4).contains(&bshape[1]), "{b_name}: shape {bshape:?}, want [{d}, r] with r 1 to 4");
        let r = bshape[1];
        ensure!(sshape == &[r] || sshape == &[1], "{s_name}: shape {sshape:?}, want [{r}]");
        let s: Vec<f64> = if s.len() == r { s.clone() } else { vec![s[0]; r] };
        ensure!(s.iter().all(|x| x.is_finite() && x.abs() <= 4.0), "{s_name}: strengths {s:?} (finite, at most 4 in size)");
        for i in 0..r {
            for j in 0..r {
                let dot: f64 = (0..d).map(|k| b[k * r + i] * b[k * r + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                ensure!((dot - want).abs() <= 1e-5, "{b_name}: columns not orthonormal (column {i} . column {j} = {dot:.3e})");
            }
        }
        Ok(BlockEdit { block, r, b: b.clone(), s })
    }

    /// The per-block layout: `B.<block>` and `s.<block>` for blocks below `blocks`, width `d`, and nothing
    /// else; the metadata's `method` must state `W' = W - s B B^T W` (the sign and form these are applied
    /// with), and its `blocks` (`first-last`), when present, must match the tensors. Sorted by block.
    pub fn per_block(&self, d: usize, blocks: usize) -> Result<Vec<BlockEdit>> {
        let method = self.metadata.get("method").map(String::as_str).unwrap_or("");
        ensure!(
            method.contains("W' = W - s B B^T W"),
            "{}: the metadata's method does not state W' = W - s B B^T W (got {method:?})",
            self.path.display()
        );
        let mut found = std::collections::BTreeSet::new();
        for name in self.tensors.keys() {
            let (kind, n) = name.split_once('.').with_context(|| format!("{name}: not B.<block> or s.<block>"))?;
            ensure!(kind == "B" || kind == "s", "{name}: not B.<block> or s.<block>");
            let n: usize = n.parse().with_context(|| format!("{name}: block index"))?;
            ensure!(n.to_string() == name[2..], "{name}: block index");
            ensure!(n < blocks, "{name}: block {n} out of range (the model has {blocks})");
            found.insert(n);
        }
        ensure!(!found.is_empty(), "{}: no edits", self.path.display());
        let edits = found
            .iter()
            .map(|&n| self.projection(n, &format!("B.{n}"), &format!("s.{n}"), d))
            .collect::<Result<Vec<_>>>()?;
        if let Some(range) = self.metadata.get("blocks") {
            let (a, b) = range.split_once('-').with_context(|| format!("metadata blocks {range:?}"))?;
            let (a, b): (usize, usize) = (a.trim().parse()?, b.trim().parse()?);
            ensure!(
                found.iter().copied().eq(a..=b),
                "{}: metadata blocks {range} but tensors for {:?}",
                self.path.display(),
                found
            );
        }
        Ok(edits)
    }
}

impl EditFile {
    /// The per-writer layout: `V.layers.<i>.<attn|mlp>.V` [d, r] (orthonormal columns: unit norm at rank 1)
    /// with its `V.layers.<i>.<attn|mlp>.s` [r] or [1] for layers below `layers`, width `d`. Besides those only
    /// informational tensors, which record how V was made and are checked for consistency, not used:
    /// `direction` [d] (the refusal direction r), per edited layer `layers.<i>.B` [d, 1] (the layer's
    /// direction, unit norm) and `layers.<i>.s` [1] (its strength: the layer's writers' s), and per edited
    /// writer `gain.<i>.<attn|mlp>` [d] (its post-norm gain 1 + w), with V = ±(gain ⊙ r) / |gain ⊙ r| for the
    /// layer's direction r (|cos| >= 1 - 1e-4): the projection removes r from what the writer adds after its
    /// norm. The metadata's `how` (or `method`) must state `W' = (I - s V V^T) W`. Sorted by layer, attention
    /// first.
    pub fn per_writer(&self, d: usize, layers: usize) -> Result<Vec<WriterEdit>> {
        let how = self.metadata.get("how").or_else(|| self.metadata.get("method")).map(String::as_str).unwrap_or("");
        ensure!(
            how.contains(PER_WRITER_METHOD),
            "{}: the metadata does not state {PER_WRITER_METHOD} (how: {how:?})",
            self.path.display()
        );
        // (layer, mlp) -> which of V and s are present; gains by writer.
        let mut writers: std::collections::BTreeMap<(usize, bool), [bool; 2]> = std::collections::BTreeMap::new();
        let mut gains = std::collections::BTreeSet::new();
        // Layers with a direction (`layers.<i>.B`) or strength (`layers.<i>.s`) of their own.
        let mut per_layer: std::collections::BTreeMap<usize, [bool; 2]> = std::collections::BTreeMap::new();
        let writer = |layer: &str, kind: &str, name: &str| -> Result<(usize, bool)> {
            let i: usize = layer.parse().with_context(|| format!("{name}: layer index"))?;
            ensure!(i.to_string() == layer, "{name}: layer index");
            ensure!(i < layers, "{name}: layer {i} out of range (the model has {layers})");
            let mlp = match kind {
                "attn" => false,
                "mlp" => true,
                _ => anyhow::bail!("{name}: writer {kind:?} (attn or mlp)"),
            };
            Ok((i, mlp))
        };
        for (name, (shape, _)) in &self.tensors {
            let parts: Vec<&str> = name.split('.').collect();
            match parts.as_slice() {
                ["V", "layers", layer, kind, which @ ("V" | "s")] => {
                    let w = writer(layer, kind, name)?;
                    writers.entry(w).or_default()[(*which == "s") as usize] = true;
                }
                ["gain", layer, kind] => {
                    ensure!(shape == &[d], "{name}: shape {shape:?}, want [{d}]");
                    gains.insert(writer(layer, kind, name)?);
                }
                ["direction"] => ensure!(shape == &[d], "{name}: shape {shape:?}, want [{d}]"),
                ["layers", layer, which @ ("B" | "s")] => {
                    let (i, _) = writer(layer, "attn", name)?;
                    let want: &[usize] = if *which == "B" { &[d, 1] } else { &[1] };
                    ensure!(shape == want, "{name}: shape {shape:?}, want {want:?}");
                    per_layer.entry(i).or_default()[(*which == "s") as usize] = true;
                }
                _ => anyhow::bail!("{name}: not V.layers.<i>.<attn|mlp>.<V|s>, layers.<i>.<B|s>, gain.<i>.<attn|mlp> or direction"),
            }
        }
        ensure!(!writers.is_empty(), "{}: no edits", self.path.display());
        let mut out = Vec::with_capacity(writers.len());
        for (&(layer, mlp), have) in &writers {
            let base = format!("V.layers.{layer}.{}", if mlp { "mlp" } else { "attn" });
            ensure!(have[0] && have[1], "{base}: needs both .V and .s");
            let edit = self.projection(layer, &format!("{base}.V"), &format!("{base}.s"), d)?;
            out.push(WriterEdit { layer, mlp, edit });
        }
        for g in &gains {
            ensure!(writers.contains_key(g), "gain.{}.{}: a writer without an edit", g.0, if g.1 { "mlp" } else { "attn" });
        }
        // The informational tensors agree with V (rank 1): a layer's direction is unit, its strength the
        // writers' s, and each writer's V lies along its gain times the layer's direction.
        for &i in per_layer.keys() {
            ensure!(writers.contains_key(&(i, false)) || writers.contains_key(&(i, true)), "layers.{i}: a layer without an edit");
            if let Some((_, b)) = self.tensors.get(&format!("layers.{i}.B")) {
                let n = b.iter().map(|x| x * x).sum::<f64>().sqrt();
                ensure!((n - 1.0).abs() <= 1e-5, "layers.{i}.B: norm {n:.6} (a unit direction)");
            }
            if let Some((_, ls)) = self.tensors.get(&format!("layers.{i}.s")) {
                for e in out.iter().filter(|e| e.layer == i) {
                    ensure!(e.edit.s.iter().all(|x| (x - ls[0]).abs() <= 1e-6), "layers.{i}.s {} but the writers' s {:?}", ls[0], e.edit.s);
                }
            }
        }
        for e in out.iter().filter(|e| e.edit.r == 1) {
            let kind = if e.mlp { "mlp" } else { "attn" };
            let r = self.tensors.get(&format!("layers.{}.B", e.layer)).or_else(|| self.tensors.get("direction"));
            let (Some((_, r)), Some((_, g))) = (r, self.tensors.get(&format!("gain.{}.{kind}", e.layer))) else { continue };
            let u: Vec<f64> = g.iter().zip(r).map(|(g, r)| g * r).collect();
            let n = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            let cos = u.iter().zip(&e.edit.b).map(|(a, b)| a * b).sum::<f64>() / n.max(1e-300);
            ensure!(
                cos.abs() >= 1.0 - 1e-4,
                "V.layers.{}.{kind}.V is not along gain ⊙ direction (cos {cos:.6})",
                e.layer
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_values() {
        use super::f16;
        assert_eq!(f16(0x3c00), 1.0);
        assert_eq!(f16(0xc000), -2.0);
        assert_eq!(f16(0x0001), 2f32.powi(-24));
        assert_eq!(f16(0x7bff), 65504.0);
        assert!(f16(0x7c00).is_infinite());
    }

    /// A safetensors file of F32 tensors (name, shape, values) with string metadata.
    fn write_edit(path: &std::path::Path, meta: &[(&str, &str)], tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let m: serde_json::Map<String, serde_json::Value> = meta.iter().map(|(k, v)| (k.to_string(), (*v).into())).collect();
        header.insert("__metadata__".into(), m.into());
        let mut data = Vec::new();
        for (name, shape, v) in tensors {
            let a = data.len();
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            header.insert(name.to_string(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [a, data.len()]}));
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        out.extend(data);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn edit_file_per_block() {
        use super::{EDIT_FILE, EditFile, edit_file};
        let dir = std::env::temp_dir().join(format!("q6k-edit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(EDIT_FILE);
        let method = [("method", "per-block basis. W' = W - s B B^T W on every dense residual writer"), ("blocks", "1-2")];
        // d = 4, r = 2: B's columns e0 and (e1 + e2) / sqrt 2.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let b = vec![1.0, 0.0, 0.0, h, 0.0, h, 0.0, 0.0];
        let good = vec![
            ("B.1", vec![4, 2], b.clone()),
            ("s.1", vec![2], vec![1.0, 0.5]),
            ("B.2", vec![4, 2], b.clone()),
            ("s.2", vec![1], vec![1.15]),
        ];
        write_edit(&path, &method, &good);
        assert_eq!(edit_file(&dir).as_deref(), Some(path.as_path()));
        assert_eq!(edit_file(&path).as_deref(), Some(path.as_path()));
        let e = EditFile::read(&path).unwrap().per_block(4, 3).unwrap();
        assert_eq!(e.iter().map(|x| (x.block, x.r)).collect::<Vec<_>>(), [(1, 2), (2, 2)]);
        assert_eq!(e[1].s, [1.15f32 as f64; 2]);
        // U = -s_j B_j, V = B_j as rows.
        let (u, v) = e[0].factors();
        assert_eq!(v, [1.0, 0.0, 0.0, 0.0, 0.0, h, h, 0.0]);
        assert_eq!(u, [-1.0, 0.0, 0.0, 0.0, 0.0, -0.5 * h, -0.5 * h, 0.0]);
        // Refused: a block out of range, another width, a basis that is not orthonormal, a non-finite
        // strength, a tensor of another layout, another dtype's method, metadata blocks that disagree.
        let file = EditFile::read(&path).unwrap();
        assert!(file.per_block(4, 2).is_err());
        assert!(file.per_block(8, 3).is_err());
        let refuse = |meta: &[(&str, &str)], t: &[(&str, Vec<usize>, Vec<f32>)]| {
            write_edit(&path, meta, t);
            EditFile::read(&path).and_then(|f| f.per_block(4, 3)).is_err()
        };
        let with = |i: usize, x: (&'static str, Vec<usize>, Vec<f32>)| {
            let mut t = good.clone();
            t[i] = x;
            t
        };
        assert!(refuse(&method, &with(0, ("B.1", vec![4, 2], vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]))));
        assert!(refuse(&method, &with(1, ("s.1", vec![2], vec![f32::NAN, 1.0]))));
        assert!(refuse(&method, &with(1, ("s.1", vec![3], vec![1.0, 1.0, 1.0]))));
        assert!(refuse(&method, &with(1, ("s.x", vec![2], vec![1.0, 1.0]))));
        assert!(refuse(&method, &with(1, ("lora_A.1", vec![2], vec![1.0, 1.0]))));
        assert!(refuse(&method, &good[..3]));
        assert!(refuse(&[("method", "W' = W + s B B^T W")], &good));
        assert!(refuse(&[method[0], ("blocks", "1-3")], &good));
        std::fs::write(dir.join("adapter_config.json"), "{}").unwrap();
        assert!(edit_file(&dir).is_none(), "a PEFT directory is not an edit file");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn edit_file_per_writer() {
        use super::{EDIT_FILE, EditFile};
        let dir = std::env::temp_dir().join(format!("q6k-edit-w-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(EDIT_FILE);
        let how = [("how", "for each edited layer i and kind in {attn, mlp}: W' = (I - s V V^T) W on o_proj / down_proj")];
        // d = 4: direction r = (1, 1, 0, 0) / sqrt 2; gains (1, 3, 1, 1) and (2, 2, 1, 1); V = ±norm(gain ⊙ r).
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let r = vec![h, h, 0.0, 0.0];
        let (g0, g1) = (vec![1.0, 3.0, 1.0, 1.0], vec![2.0, 2.0, 1.0, 1.0]);
        let n0 = 10f32.sqrt();
        let v0 = vec![1.0 / n0, 3.0 / n0, 0.0, 0.0];
        let v1 = vec![-h, -h, 0.0, 0.0];
        let good = vec![
            ("V.layers.0.attn.V", vec![4, 1], v0.clone()),
            ("V.layers.0.attn.s", vec![1], vec![1.0]),
            ("V.layers.2.mlp.V", vec![4, 1], v1.clone()),
            ("V.layers.2.mlp.s", vec![1], vec![0.5]),
            ("gain.0.attn", vec![4], g0.clone()),
            ("gain.2.mlp", vec![4], g1.clone()),
            ("direction", vec![4], r.clone()),
            ("layers.2.B", vec![4, 1], r.clone()),
            ("layers.2.s", vec![1], vec![0.5]),
        ];
        write_edit(&path, &how, &good);
        let e = EditFile::read(&path).unwrap().per_writer(4, 3).unwrap();
        assert_eq!(e.iter().map(|x| (x.layer, x.mlp, x.edit.r)).collect::<Vec<_>>(), [(0, false, 1), (2, true, 1)]);
        assert_eq!(e[1].edit.s, [0.5]);
        let (u, v) = e[1].edit.factors();
        assert_eq!(v, v1);
        assert_eq!(u, [0.5 * h, 0.5 * h, 0.0, 0.0]);
        // Without the informational tensors it reads the same; "method" also names the form.
        write_edit(&path, &[("method", how[0].1)], &good[..4]);
        assert_eq!(EditFile::read(&path).unwrap().per_writer(4, 3).unwrap().len(), 2);
        let refuse = |meta: &[(&str, &str)], t: &[(&str, Vec<usize>, Vec<f32>)]| {
            write_edit(&path, meta, t);
            EditFile::read(&path).and_then(|f| f.per_writer(4, 3)).is_err()
        };
        let with = |i: usize, x: (&'static str, Vec<usize>, Vec<f32>)| {
            let mut t = good.clone();
            t[i] = x;
            t
        };
        // Refused: another method, a layer out of range, another width, V not of unit norm, a strength that is
        // not finite, an s without its V, another writer kind, a stray tensor, a gain of a writer without an
        // edit, V not along gain ⊙ direction, a per-block file.
        assert!(refuse(&[("how", "W' = W - s B B^T W")], &good));
        assert!(EditFile::read(&path).and_then(|f| f.per_writer(4, 2)).is_err());
        write_edit(&path, &how, &good);
        assert!(EditFile::read(&path).unwrap().per_writer(4, 2).is_err());
        assert!(EditFile::read(&path).unwrap().per_writer(8, 3).is_err());
        assert!(refuse(&how, &with(0, ("V.layers.0.attn.V", vec![4, 1], vec![1.0, 1.0, 0.0, 0.0]))));
        assert!(refuse(&how, &with(1, ("V.layers.0.attn.s", vec![1], vec![f32::INFINITY]))));
        assert!(refuse(&how, &good[1..]));
        assert!(refuse(&how, &with(0, ("V.layers.0.ffn.V", vec![4, 1], v0.clone()))));
        assert!(refuse(&how, &with(6, ("extra", vec![4], r.clone()))));
        assert!(refuse(&how, &with(4, ("gain.1.attn", vec![4], g0.clone()))));
        assert!(refuse(&how, &with(4, ("gain.0.attn", vec![4], g1.clone()))));
        assert!(refuse(&how, &[("B.1", vec![4, 1], v1.clone()), ("s.1", vec![1], vec![1.0])]));
        // The per-layer direction and strength: a layer's strength is its writers' s, its direction a unit
        // vector along which V lies (after the gain), of an edited layer.
        assert!(refuse(&how, &with(8, ("layers.2.s", vec![1], vec![1.0]))));
        assert!(refuse(&how, &with(7, ("layers.2.B", vec![4, 1], vec![1.0, 1.0, 0.0, 0.0]))));
        assert!(refuse(&how, &with(7, ("layers.2.B", vec![4, 1], vec![0.0, 0.0, 1.0, 0.0]))));
        assert!(refuse(&how, &with(7, ("layers.1.B", vec![4, 1], r.clone()))));
        assert!(refuse(&how, &with(7, ("layers.2.B", vec![4], r.clone()))));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
