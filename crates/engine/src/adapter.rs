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
}
