//! A ModelOpt NVFP4 safetensors Flint checkpoint (config.json: FlintForCausalLM, quantization_config
//! quant_method "modelopt", W4A16 NVFP4 with groups of 16) presented as the tensors of the GGUF the
//! loader reads: the same names, types, shapes and bytes, so both formats load through the same code
//! into the same device structures.
//!
//! A ModelOpt NVFP4 matrix [N, K] is `weight` U8 [N, K/2] (two E2M1 codes per byte, the even element
//! in the low nibble), `weight_scale` F8_E4M3 [N, K/16] and `weight_scale_2` F32 (one value). The GGUF
//! form: 36-byte blocks of 64 values per row, four scale bytes (the same E4M3 bytes) and four 8-byte
//! groups of 16 values, byte j holding value j in the low nibble and value j + 8 in the high nibble;
//! the per-matrix scale is the F32 tensor `<name>.scale`. Experts stack along the rows (expert-major),
//! their per-matrix scales into one F32 vector. Norms and sinks are F32, the router and the embedding
//! BF16.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use super::{EW, EXPERTS, HD, HKV, HQ, VOCAB};
use crate::checkpoint::{Checkpoint, DType};
use crate::gguf::GgmlType;

/// A tensor as the GGUF holds it.
pub struct Tensor<'a> {
    pub ty: GgmlType,
    /// ggml order: dims[0] is the contiguous (input) dimension.
    pub dims: Vec<usize>,
    pub data: Cow<'a, [u8]>,
}

/// The model metadata the loader checks and uses.
pub struct Meta {
    pub layers: usize,
    pub hidden: usize,
    pub window: usize,
    pub sliding: Vec<bool>,
    pub rope: Vec<bool>,
    pub dense_lead: usize,
    pub max_context: usize,
    pub stop_tokens: Vec<i32>,
}

fn config(dir: &Path) -> Result<Value> {
    let path = dir.join("config.json");
    serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))
}

/// Whether `dir` holds a ModelOpt NVFP4 Flint checkpoint (judged by its config.json).
pub fn detect(dir: &Path) -> bool {
    dir.is_dir() && config(dir).is_ok_and(|c| is_modelopt_flint(&c))
}

fn is_modelopt_flint(c: &Value) -> bool {
    let arch = c["architectures"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("FlintForCausalLM")));
    let q = &c["quantization_config"];
    arch && q["quant_method"].as_str() == Some("modelopt")
        && q["quant_algo"]
            .as_str()
            .is_some_and(|a| a.contains("NVFP4"))
}

pub struct Modelopt {
    pub ckpt: Checkpoint,
    cfg: Value,
    gen_cfg: Option<Value>,
    /// Checkpoint tensors read so far (every one must be by the end of a load).
    touched: Mutex<HashSet<String>>,
}

/// GGUF name -> (HF base name, stacked experts).
fn hf_base(name: &str) -> Option<(String, bool)> {
    let base = name
        .strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".scale"))?;
    let top = match base {
        "token_embd" => Some("model.embed_tokens"),
        "output_norm" => Some("model.norm"),
        "output" => Some("lm_head"),
        _ => None,
    };
    if let Some(t) = top {
        return Some((t.to_string(), false));
    }
    let rest = base.strip_prefix("blk.")?;
    let (i, part) = rest.split_once('.')?;
    let i: usize = i.parse().ok()?;
    let (hf, experts) = match part {
        "attn_norm" => ("input_layernorm", false),
        "ffn_norm" => ("post_attention_layernorm", false),
        "attn_q" => ("self_attn.q_proj", false),
        "attn_k" => ("self_attn.k_proj", false),
        "attn_v" => ("self_attn.v_proj", false),
        "attn_output" => ("self_attn.o_proj", false),
        "attn_q_norm" => ("self_attn.q_norm", false),
        "attn_k_norm" => ("self_attn.k_norm", false),
        "attn_sinks" => ("self_attn.softmax_offset", false),
        "ffn_gate" => ("mlp.gate_proj", false),
        "ffn_up" => ("mlp.up_proj", false),
        "ffn_down" => ("mlp.down_proj", false),
        "ffn_gate_inp" => ("mlp.gate", false),
        "ffn_gate_shexp" => ("mlp.shared_expert.gate_proj", false),
        "ffn_up_shexp" => ("mlp.shared_expert.up_proj", false),
        "ffn_down_shexp" => ("mlp.shared_expert.down_proj", false),
        "ffn_gate_exps" => ("gate_proj", true),
        "ffn_up_exps" => ("up_proj", true),
        "ffn_down_exps" => ("down_proj", true),
        _ => return None,
    };
    Some((format!("model.layers.{i}.{hf}"), experts))
}

/// The HF name of expert `e`'s matrix in a stacked-experts base ("model.layers.N.<proj>").
fn expert(base: &str, e: usize) -> String {
    let (layer, proj) = base.rsplit_once('.').unwrap();
    format!("{layer}.mlp.experts.{e}.{proj}")
}

/// Appends the GGUF NVFP4 blocks of a ModelOpt matrix of `rows` rows and `k` inputs.
pub fn to_blocks(codes: &[u8], scales: &[u8], rows: usize, k: usize, out: &mut Vec<u8>) {
    let (kb, cr, sr) = (k / 64, k / 2, k / 16);
    out.reserve(rows * kb * 36);
    for n in 0..rows {
        for b in 0..kb {
            out.extend_from_slice(&scales[n * sr + b * 4..][..4]);
            for s in 0..4 {
                let q = &codes[n * cr + b * 32 + s * 8..][..8];
                let v = |i: usize| (q[i / 2] >> (4 * (i % 2))) & 15;
                for j in 0..8 {
                    out.push(v(j) | (v(j + 8) << 4));
                }
            }
        }
    }
}

fn bf16_to_f32(b: &[u8]) -> Vec<u8> {
    b.chunks_exact(2).flat_map(|c| [0, 0, c[0], c[1]]).collect()
}

impl Modelopt {
    pub fn open(dir: &Path) -> Result<Self> {
        let cfg = config(dir)?;
        ensure!(
            is_modelopt_flint(&cfg),
            "{}: not a ModelOpt NVFP4 Flint checkpoint",
            dir.display()
        );
        let gen_cfg = std::fs::read(dir.join("generation_config.json"))
            .ok()
            .map(|b| serde_json::from_slice(&b))
            .transpose()
            .context("parsing generation_config.json")?;
        Ok(Self {
            ckpt: Checkpoint::open(dir)?,
            cfg,
            gen_cfg,
            touched: Mutex::new(HashSet::new()),
        })
    }

    /// Metadata from config.json (and generation_config.json for the stop tokens), with every setting
    /// the engine hard-codes checked.
    pub fn meta(&self) -> Result<Meta> {
        let c = &self.cfg;
        let int = |key: &str| -> Result<usize> {
            c[key]
                .as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("config.json: {key} missing"))
        };
        let expect = |key: &str, want: usize| -> Result<()> {
            let v = int(key)?;
            ensure!(
                v == want,
                "config.json: {key} = {v}, the engine supports {want}"
            );
            Ok(())
        };
        let expect_v = |key: &str, ok: bool| -> Result<()> {
            ensure!(ok, "config.json: unsupported {key} = {}", c[key]);
            Ok(())
        };
        expect("num_attention_heads", HQ)?;
        expect("num_key_value_heads", HKV)?;
        expect("head_dim", HD)?;
        expect("vocab_size", VOCAB)?;
        expect("num_experts", EXPERTS)?;
        expect("num_experts_per_tok", 6)?;
        expect("moe_intermediate_size", EW)?;
        expect("shared_expert_intermediate_size", 2 * EW)?;
        expect("decoder_sparse_step", 1)?;
        let eps = c["rms_norm_eps"].as_f64();
        expect_v("rms_norm_eps", eps == Some(1e-6))?;
        let theta = c["rope_theta"]
            .as_f64()
            .or_else(|| c["rope_parameters"]["rope_theta"].as_f64());
        expect_v("rope_theta", theta == Some(10000.0))?;
        if let Some(t) = c["rope_parameters"]["rope_type"].as_str() {
            ensure!(t == "default", "config.json: unsupported rope_type {t}");
        }
        expect_v("hidden_act", c["hidden_act"].as_str() == Some("silu"))?;
        let scoring = c["scoring_func"]
            .as_str()
            .or_else(|| c["router_score_function"].as_str());
        ensure!(
            scoring.is_none_or(|s| s == "sigmoid"),
            "config.json: unsupported router scoring {scoring:?}"
        );
        expect_v(
            "norm_topk_prob",
            c["norm_topk_prob"].as_bool() != Some(false),
        )?;
        expect_v(
            "router_expert_bias",
            c["router_expert_bias"].as_bool() != Some(true),
        )?;
        expect_v(
            "attention_bias",
            c["attention_bias"].as_bool() != Some(true),
        )?;
        expect_v(
            "attention_sink",
            c["attention_sink"].as_bool() != Some(false),
        )?;
        expect_v(
            "tie_word_embeddings",
            c["tie_word_embeddings"].as_bool() != Some(true),
        )?;
        let q = &c["quantization_config"];
        ensure!(
            q["group_size"].as_u64() == Some(16),
            "quantization_config: group_size {} is not 16",
            q["group_size"]
        );
        ensure!(
            q["quant_algo"].as_str() == Some("W4A16_NVFP4"),
            "quantization_config: quant_algo {} (only W4A16_NVFP4 weights are supported)",
            q["quant_algo"]
        );

        let layers = int("num_hidden_layers")?;
        let types = c["layer_types"]
            .as_array()
            .context("config.json: layer_types missing")?;
        ensure!(
            types.len() == layers,
            "config.json: layer_types has {} entries",
            types.len()
        );
        let sliding = types
            .iter()
            .map(|t| match t.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => bail!("config.json: unknown layer type {t}"),
            })
            .collect::<Result<Vec<bool>>>()?;
        let list = |key: &str| -> Result<Vec<usize>> {
            c[key]
                .as_array()
                .with_context(|| format!("config.json: {key} missing"))?
                .iter()
                .map(|v| v.as_u64().map(|v| v as usize).context("not an index"))
                .collect()
        };
        let no_rope = list("no_rope_layer_indices")?;
        let rope = (0..layers).map(|i| !no_rope.contains(&i)).collect();
        let dense = list("mlp_only_layers")?;
        ensure!(
            dense.iter().enumerate().all(|(i, &l)| i == l),
            "config.json: mlp_only_layers {dense:?} are not the leading layers"
        );
        let eos = |v: &Value| -> Vec<i32> {
            match v {
                Value::Array(a) => a
                    .iter()
                    .filter_map(|t| t.as_i64())
                    .map(|t| t as i32)
                    .collect(),
                Value::Number(n) => n.as_i64().map(|t| vec![t as i32]).unwrap_or_default(),
                _ => Vec::new(),
            }
        };
        let mut stop_tokens = self
            .gen_cfg
            .as_ref()
            .map(|g| eos(&g["eos_token_id"]))
            .unwrap_or_default();
        if stop_tokens.is_empty() {
            stop_tokens = eos(&c["eos_token_id"]);
        }
        Ok(Meta {
            layers,
            hidden: int("hidden_size")?,
            window: int("sliding_window")?,
            sliding,
            rope,
            dense_lead: dense.len(),
            max_context: int("max_position_embeddings")?,
            stop_tokens,
        })
    }

    fn read(&self, name: &str, dtype: DType) -> Result<(Vec<u8>, Vec<usize>)> {
        let t = self.ckpt.get(name)?;
        ensure!(
            t.dtype == dtype,
            "{name}: {:?}, expected {dtype:?}",
            t.dtype
        );
        let shape = t.shape.clone();
        let data = self.ckpt.read(name)?;
        self.touched.lock().unwrap().insert(name.to_string());
        Ok((data, shape))
    }

    /// The per-matrix scale (`weight_scale_2`, one F32) of the ModelOpt matrix `base`.
    fn scale2(&self, base: &str) -> Result<[u8; 4]> {
        let name = format!("{base}.weight_scale_2");
        let (b, shape) = self.read(&name, DType::F32)?;
        ensure!(
            shape.iter().product::<usize>() == 1,
            "{name}: shape {shape:?}"
        );
        Ok(b[..4].try_into().unwrap())
    }

    /// Appends the blocks of the ModelOpt matrix `base`; returns its (rows, K).
    fn blocks(&self, base: &str, out: &mut Vec<u8>) -> Result<(usize, usize)> {
        let (codes, cs) = self.read(&format!("{base}.weight"), DType::U8)?;
        let (scales, ss) = self.read(&format!("{base}.weight_scale"), DType::F8E4M3)?;
        ensure!(cs.len() == 2 && ss.len() == 2, "{base}: not a matrix");
        let (rows, k) = (cs[0], cs[1] * 2);
        ensure!(
            ss == [rows, k / 16] && k % 64 == 0,
            "{base}: weight {cs:?} and weight_scale {ss:?} do not match"
        );
        to_blocks(&codes, &scales, rows, k, out);
        Ok((rows, k))
    }

    /// Whether the GGUF tensor `name` exists in this checkpoint.
    pub fn has(&self, name: &str) -> bool {
        let Some((base, experts)) = hf_base(name) else {
            return false;
        };
        let t = &self.ckpt.tensors;
        if experts {
            t.contains_key(&format!("{}.weight", expert(&base, 0)))
        } else {
            t.contains_key(&format!("{base}.weight")) || t.contains_key(&base)
        }
    }

    /// The GGUF tensor `name`.
    pub fn tensor(&self, name: &str) -> Result<Tensor<'static>> {
        let (base, experts) =
            hf_base(name).with_context(|| format!("tensor {name}: no ModelOpt counterpart"))?;
        let scale = name.ends_with(".scale");
        if experts {
            if scale {
                let mut data = Vec::with_capacity(EXPERTS * 4);
                for e in 0..EXPERTS {
                    data.extend(self.scale2(&expert(&base, e))?);
                }
                return Ok(Tensor {
                    ty: GgmlType::F32,
                    dims: vec![EXPERTS],
                    data: data.into(),
                });
            }
            // Experts read and re-ordered by groups in parallel threads, concatenated in order.
            let threads = std::thread::available_parallelism()
                .map_or(8, |n| n.get())
                .clamp(1, 16);
            let per = EXPERTS.div_ceil(threads);
            let parts: Vec<Result<(Vec<u8>, Vec<(usize, usize)>)>> = std::thread::scope(|sc| {
                let handles: Vec<_> = (0..EXPERTS)
                    .step_by(per)
                    .map(|e0| {
                        let base = &base;
                        sc.spawn(move || {
                            let mut d = Vec::new();
                            let shapes = (e0..(e0 + per).min(EXPERTS))
                                .map(|e| self.blocks(&expert(base, e), &mut d))
                                .collect::<Result<Vec<_>>>()?;
                            Ok((d, shapes))
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut data = Vec::new();
            let mut shape = None;
            for part in parts {
                let (d, shapes) = part?;
                for s in shapes {
                    ensure!(
                        shape.is_none_or(|p| p == s),
                        "{name}: experts differ in shape"
                    );
                    shape = Some(s);
                }
                data.extend_from_slice(&d);
            }
            let (rows, k) = shape.unwrap();
            return Ok(Tensor {
                ty: GgmlType::Nvfp4,
                dims: vec![k, rows, EXPERTS],
                data: data.into(),
            });
        }
        if self
            .ckpt
            .tensors
            .contains_key(&format!("{base}.weight_scale"))
        {
            if scale {
                let data = self.scale2(&base)?.to_vec();
                return Ok(Tensor {
                    ty: GgmlType::F32,
                    dims: vec![1],
                    data: data.into(),
                });
            }
            let mut data = Vec::new();
            let (rows, k) = self.blocks(&base, &mut data)?;
            return Ok(Tensor {
                ty: GgmlType::Nvfp4,
                dims: vec![k, rows],
                data: data.into(),
            });
        }
        ensure!(!scale, "tensor {name}: {base} is not quantized");
        let hf = if self.ckpt.tensors.contains_key(&base) {
            base
        } else {
            format!("{base}.weight")
        };
        let (b, shape) = self.read(&hf, DType::BF16)?;
        Ok(match shape[..] {
            // Norms and sinks: F32.
            [n] => Tensor {
                ty: GgmlType::F32,
                dims: vec![n],
                data: bf16_to_f32(&b).into(),
            },
            // The embedding and the router: BF16 [rows, cols].
            [r, c] => Tensor {
                ty: GgmlType::Bf16,
                dims: vec![c, r],
                data: b.into(),
            },
            _ => bail!("{hf}: unexpected shape {shape:?}"),
        })
    }

    /// Checkpoint tensors not read so far (a complete load reads every one).
    pub fn unread(&self) -> Vec<String> {
        let touched = self.touched.lock().unwrap();
        let mut v: Vec<String> = self
            .ckpt
            .tensors
            .keys()
            .filter(|k| !touched.contains(*k))
            .cloned()
            .collect();
        v.sort();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(hf_base("output.scale"), Some(("lm_head".into(), false)));
        assert_eq!(
            hf_base("blk.7.attn_sinks.weight"),
            Some(("model.layers.7.self_attn.softmax_offset".into(), false))
        );
        let (b, e) = hf_base("blk.3.ffn_down_exps.weight").unwrap();
        assert!(e);
        assert_eq!(expert(&b, 17), "model.layers.3.mlp.experts.17.down_proj");
        assert_eq!(hf_base("blk.3.ffn_exp_probs_b.bias"), None);
        assert_eq!(hf_base("blk.3.attn_q.bias"), None);
    }

    #[test]
    fn blocks_layout() {
        // One row of 64 values: value i has code i % 16.
        let codes: Vec<u8> = (0..32)
            .map(|c| ((2 * c) % 16 | (((2 * c + 1) % 16) << 4)) as u8)
            .collect();
        let scales = [1u8, 2, 3, 4];
        let mut out = Vec::new();
        to_blocks(&codes, &scales, 1, 64, &mut out);
        assert_eq!(out.len(), 36);
        assert_eq!(out[..4], scales);
        for s in 0..4 {
            for j in 0..8 {
                // Low nibble value j, high nibble value j + 8 of the 16-value group.
                assert_eq!(out[4 + s * 8 + j], (j | ((j + 8) << 4)) as u8);
            }
        }
    }
}
