//! Mistral 5 Nano (the consolidated `NemoChonk` checkpoint: `params.json`, `consolidated-*.safetensors`,
//! `tekken.json`) text model: configuration, tensor coverage, weights on the device and the memory plan.
//! The forward pass is in [`forward`]; the kernels in `kernels/mistral5.cu` ([`quench6k_cuda::mistral5`]).
//!
//! `hybrid_layer_pattern` lists 72 sublayers that form 40 blocks of one mixer (`M` gated DeltaProduct, `*`
//! sparse MQA) and at most one FFN (`E` latent MoE, `-` dense). A block's MoE tensors carry the mixer's
//! sublayer index, a dense FFN's its own. Three FP32 residual streams are read and written through
//! sigmoid-weighted connections (the wide residual).
//!
//! Formats kept on the device:
//! - BF16 projections as stored; the "FP8" projections (BF16 masters with an F32 power-of-two scale per 1 x 32
//!   block) quantized at load to E4M3 x scale, which is exact in BF16, and kept as BF16;
//! - routed experts MXFP4 as stored (E2M1 codes, E8M0 scale per 32), stacked per layer;
//! - the embedding BF16; the head and the GDP mixers' projections B12 (BF16 values losslessly in 12 bits,
//!   `kernels/b12.cuh`; encoded and checked at load, BF16 where a matrix does not round-trip or with
//!   `QUENCH6K_M5_B12=0`); norms and other small vectors FP32;
//! - with the MTP layer, a draft head for its drafts: the head's rows of the most frequent tokens as MXFP8
//!   ([`draft`]).
//!
//! The MTP layer (`mtp_*`, when params.json has an `mtp` block) is loaded with the text model: one single-stream
//! block (sparse MQA with its own indexer and a BF16 KV cache, a shortcut latent MoE) applied up to `mtp.depth`
//! times in a chain ([`forward`]). Vision tensors are loaded by [`vision`].

pub mod draft;
pub mod forward;
pub mod image;
pub mod overlay;
pub mod vision;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use quench6k_cuda::mistral5 as m5;
use quench6k_cuda::{DeviceBuffer, Stream};
use serde_json::Value;

use crate::checkpoint::{Checkpoint, DType};

pub use m5::{D, EH, KE, LAT, NE};

/// Mixer of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    Gdp,
    Dsa,
}

/// FFN of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    Dense,
    Moe,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    pub mixer_layer: usize,
    pub mixer: MixerKind,
    pub ffn_layer: Option<usize>,
    pub ffn: Option<FfnKind>,
}

impl BlockSpec {
    /// Where the FFN's connection and norm tensors live: a dense FFN at its own sublayer, a MoE (whose
    /// tensors all carry the mixer's index) at the mixer's.
    pub fn ffn_prefix(&self) -> Option<String> {
        match self.ffn? {
            FfnKind::Dense => Some(format!("layers.{}.", self.ffn_layer?)),
            FfnKind::Moe => Some(format!("layers.{}.", self.mixer_layer)),
        }
    }
}

/// The blocks of a hybrid layer pattern.
pub fn pattern_blocks(pattern: &str) -> Result<Vec<BlockSpec>> {
    let mut blocks: Vec<BlockSpec> = Vec::new();
    for (i, ch) in pattern.chars().enumerate() {
        match ch {
            'M' | '*' => blocks.push(BlockSpec {
                mixer_layer: i,
                mixer: if ch == 'M' { MixerKind::Gdp } else { MixerKind::Dsa },
                ffn_layer: None,
                ffn: None,
            }),
            '-' | 'E' => {
                let b = blocks.last_mut().with_context(|| format!("pattern {pattern:?}: {ch:?} at {i} has no mixer"))?;
                ensure!(b.ffn.is_none(), "pattern {pattern:?}: two FFNs after the mixer at {}", b.mixer_layer);
                b.ffn_layer = Some(i);
                b.ffn = Some(if ch == '-' { FfnKind::Dense } else { FfnKind::Moe });
            }
            other => bail!("pattern {pattern:?}: unknown sublayer {other:?} at {i}"),
        }
    }
    Ok(blocks)
}

#[derive(Clone, Debug)]
pub struct Config {
    pub dim: usize,
    pub vocab: usize,
    pub n_layers: usize,
    pub pattern: String,
    pub blocks: Vec<BlockSpec>,
    pub eps: f32,
    /// The indexer's LayerNorm epsilon.
    pub ieps: f32,
    pub topk: usize,
    pub routed_scale: f32,
    pub clamp: f32,
    pub max_forget: f32,
    pub hidden: usize,
    pub fp8_kv: bool,
    pub fp8_indexer: bool,
    /// The MTP layer's chain depth (0: no MTP layer).
    pub mtp_depth: usize,
    /// The MTP indexer's LayerNorm epsilon.
    pub mtp_ieps: f32,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("params.json");
        let v: Value = serde_json::from_slice(&std::fs::read(&p).with_context(|| p.display().to_string())?)?;
        Self::from_params(&v)
    }

    pub fn from_params(v: &Value) -> Result<Self> {
        let u = |path: &[&str]| -> Result<usize> {
            let mut x = v;
            for k in path {
                x = x.get(k).with_context(|| format!("params.json: no {}", path.join(".")))?;
            }
            x.as_u64().map(|n| n as usize).with_context(|| format!("params.json: {} is not an integer", path.join(".")))
        };
        let fl = |path: &[&str]| -> Result<f32> {
            let mut x = v;
            for k in path {
                x = x.get(k).with_context(|| format!("params.json: no {}", path.join(".")))?;
            }
            x.as_f64().map(|n| n as f32).with_context(|| format!("params.json: {} is not a number", path.join(".")))
        };
        let bo = |path: &[&str]| -> bool {
            let mut x = v;
            for k in path {
                match x.get(k) {
                    Some(y) => x = y,
                    None => return false,
                }
            }
            x.as_bool().unwrap_or(false)
        };
        let pattern = v["hybrid_layer_pattern"].as_str().context("params.json: hybrid_layer_pattern")?.to_string();
        let cfg = Config {
            dim: u(&["dim"])?,
            vocab: u(&["vocab_size"])?,
            n_layers: u(&["n_layers"])?,
            blocks: pattern_blocks(&pattern)?,
            pattern,
            eps: fl(&["norm_eps"])?,
            ieps: fl(&["dsa", "norm_eps"]).unwrap_or(1e-6),
            topk: u(&["dsa", "topk"])?,
            routed_scale: fl(&["moe", "routed_scale"])?,
            clamp: fl(&["squared_relu_tanh_clamp_scale"])?,
            max_forget: fl(&["residual", "wide_residual", "retention", "max_forget"])?,
            hidden: u(&["hidden_dim"])?,
            fp8_kv: bo(&["dsa", "fp8_kv_cache"]),
            fp8_indexer: bo(&["dsa", "fp8_indexer"]),
            mtp_depth: if v.get("mtp").is_some_and(|m| !m.is_null()) { u(&["mtp", "depth"])? } else { 0 },
            mtp_ieps: fl(&["mtp", "dsa", "norm_eps"]).unwrap_or(1e-6),
        };
        if cfg.mtp_depth > 0 {
            // The forward implements this MTP form (ML5 mtp.py with params.json's mtp block).
            ensure!(u(&["mtp", "n_layers"])? == 1, "params.json: mtp.n_layers must be 1");
            ensure!(bo(&["mtp", "is_moe"]) && bo(&["mtp", "shortcut_moe"]), "params.json: only the shortcut-MoE MTP layer is implemented");
            ensure!(v["mtp"]["norm_strategy"].as_str() == Some("megatron"), "params.json: mtp.norm_strategy must be megatron");
            ensure!(v["mtp"]["dspark"].is_null(), "params.json: mtp.dspark is not implemented");
            ensure!(u(&["mtp", "dsa", "topk"])? == u(&["dsa", "topk"])?, "params.json: mtp.dsa.topk differs from dsa.topk");
            ensure!(u(&["mtp", "dsa", "n_heads"])? == m5::IH && u(&["mtp", "dsa", "head_dim"])? == m5::ID, "params.json: mtp.dsa indexer shape");
            ensure!(bo(&["mtp", "dsa", "fp8_indexer"]) && !bo(&["mtp", "dsa", "fp8_kv_cache"]), "params.json: the MTP layer must have an FP8 indexer and a BF16 KV cache");
            ensure!(v["mtp"]["dsa"]["sharing"].is_null(), "params.json: mtp.dsa.sharing is not implemented");
        }
        // The kernels are built for these shapes.
        let want: [(&[&str], usize); 15] = [
            (&["dim"], m5::D),
            (&["n_heads"], m5::AH),
            (&["n_kv_heads"], 1),
            (&["head_dim"], m5::AD),
            (&["dsa", "n_heads"], m5::IH),
            (&["dsa", "head_dim"], m5::ID),
            (&["gdp", "n_qk_heads"], m5::GH),
            (&["gdp", "n_v_heads"], m5::GH),
            (&["gdp", "qk_head_dim"], m5::GK),
            (&["gdp", "v_head_dim"], m5::GV),
            (&["gdp", "num_householder"], m5::GNH),
            (&["gdp", "conv_kernel_size"], m5::GTAPS),
            (&["moe", "num_experts"], m5::NE),
            (&["moe", "num_experts_per_tok"], m5::KE),
            (&["moe", "expert_latent_dim"], m5::LAT),
        ];
        for (path, val) in want {
            let got = u(path)?;
            ensure!(got == val, "params.json: {} = {got}, the kernels support {val}", path.join("."));
        }
        ensure!(u(&["moe", "expert_hidden_dim"])? == m5::EH, "params.json: moe.expert_hidden_dim");
        ensure!(u(&["residual", "wide_residual", "num_residuals"])? == 3, "params.json: three residual streams expected");
        ensure!(cfg.pattern.len() == cfg.n_layers, "params.json: pattern of {} sublayers, n_layers {}", cfg.pattern.len(), cfg.n_layers);
        ensure!(cfg.fp8_kv && cfg.fp8_indexer, "params.json: only the FP8 KV cache and FP8 indexer are implemented");
        ensure!((1..=4096).contains(&cfg.topk), "params.json: dsa.topk {} outside 1..=4096", cfg.topk);
        Ok(cfg)
    }
}

// ---- tensor coverage ----------------------------------------------------------------------------------------

/// Which part of the model a checkpoint tensor belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Text,
    Mtp,
    Vision,
}

pub fn part_of(name: &str) -> Option<Part> {
    let head = name.split('.').next().unwrap_or("");
    match head {
        "layers" | "tok_embeddings" | "norm" | "output" | "wide_residual_readout" => Some(Part::Text),
        "mtp_layers" | "mtp_linear" | "mtp_norm" | "mtp_norm_e" | "mtp_norm_h" => Some(Part::Mtp),
        "vision_encoder" | "vision_language_adapter" | "patch_merger" | "pre_mm_projector_norm" => Some(Part::Vision),
        _ => None,
    }
}

fn read_names(pre: &str) -> Vec<String> {
    vec![format!("{pre}.reader.read_logit"), format!("{pre}.writer.write_logit"), format!("{pre}.writer.discount.retention_logit")]
}

/// Every tensor name the text model uses.
pub fn text_tensors(cfg: &Config) -> Vec<String> {
    let mut v: Vec<String> = ["tok_embeddings.weight", "norm.weight", "output.weight", "wide_residual_readout.read_logit"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    for b in &cfg.blocks {
        let m = b.mixer_layer;
        let pre = format!("layers.{m}.");
        v.extend(read_names(&format!("{pre}attention_connection")));
        v.push(format!("{pre}attention_norm.weight"));
        let at = format!("{pre}attention.");
        match b.mixer {
            MixerKind::Gdp => {
                for n in ["wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo", "o_norm", "q_conv1d", "k_conv1d", "v_conv1d"] {
                    v.push(format!("{at}{n}.weight"));
                }
                v.push(format!("{at}decay.A_log"));
                v.push(format!("{at}decay.dt_bias"));
            }
            MixerKind::Dsa => {
                for n in ["wq", "wk", "wv", "wo", "indexer.wq_b"] {
                    v.push(format!("{at}{n}.weight"));
                    v.push(format!("{at}{n}.qscale_weight"));
                }
                for n in ["indexer.wk.weight", "indexer.weights_proj.weight", "indexer.k_norm.weight", "indexer.k_norm.bias"] {
                    v.push(format!("{at}{n}"));
                }
                v.push(format!("{at}indexer.q_input_norm.weight"));
                v.push(format!("{at}indexer.q_input_norm.bias"));
            }
        }
        let Some(fk) = b.ffn else { continue };
        let fpre = b.ffn_prefix().unwrap();
        v.extend(read_names(&format!("{fpre}ffn_connection")));
        v.push(format!("{fpre}ffn_norm.weight"));
        match fk {
            FfnKind::Dense => {
                for n in ["w1", "w2"] {
                    v.push(format!("{fpre}ffn.ffn.{n}.weight"));
                    v.push(format!("{fpre}ffn.ffn.{n}.qscale_weight"));
                }
            }
            FfnKind::Moe => {
                for n in ["gate.weight", "router_biases", "routed_expert_down_proj.weight", "routed_expert_norm.weight", "routed_expert_up_proj.weight"] {
                    v.push(format!("{pre}{n}"));
                }
                for n in ["w1", "w2"] {
                    v.push(format!("{pre}shared_experts.{n}.weight"));
                    v.push(format!("{pre}shared_experts.{n}.qscale_weight"));
                }
                v.push(format!("{pre}shortcut_moe_reader.read_logit"));
                v.push(format!("{pre}shortcut_moe_pre_norm.weight"));
                for e in 0..m5::NE {
                    for n in ["w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"] {
                        v.push(format!("{pre}experts.{e}.{n}"));
                    }
                }
            }
        }
    }
    v
}

pub struct Coverage {
    pub total: usize,
    pub by_part: BTreeMap<Part, usize>,
    /// Text tensors the model expects that the checkpoint lacks.
    pub missing: Vec<String>,
    /// Text tensors in the checkpoint the model does not use; tensors of no known part.
    pub unused: Vec<String>,
    pub unknown: Vec<String>,
}

/// Classifies every checkpoint tensor and checks the text part against [`text_tensors`].
pub fn coverage(ck: &Checkpoint, cfg: &Config) -> Coverage {
    let want: BTreeSet<String> = text_tensors(cfg).into_iter().collect();
    let mut by_part = BTreeMap::new();
    let mut unknown = Vec::new();
    let mut unused = Vec::new();
    for name in ck.tensors.keys() {
        match part_of(name) {
            Some(p) => {
                *by_part.entry(p).or_insert(0) += 1;
                if p == Part::Text && !want.contains(name) {
                    unused.push(name.clone());
                }
            }
            None => unknown.push(name.clone()),
        }
    }
    let missing = want.iter().filter(|n| !ck.tensors.contains_key(*n)).cloned().collect();
    unknown.sort();
    unused.sort();
    Coverage { total: ck.tensors.len(), by_part, missing, unused, unknown }
}

/// Checks the shards against `consolidated.safetensors.index.json` (when present): every indexed tensor is in
/// the file the index names.
pub fn check_index(dir: &Path, ck: &Checkpoint) -> Result<()> {
    let p = dir.join("consolidated.safetensors.index.json");
    let Ok(bytes) = std::fs::read(&p) else { return Ok(()) };
    let v: Value = serde_json::from_slice(&bytes)?;
    let map = v["weight_map"].as_object().context("index: weight_map")?;
    for (name, file) in map {
        let info = ck.get(name)?;
        let path = &ck.files[info.file].path;
        ensure!(
            path.file_name().and_then(|f| f.to_str()) == file.as_str(),
            "{name}: in {}, the index says {file}",
            path.display()
        );
    }
    ensure!(map.len() == ck.tensors.len(), "index lists {} tensors, the shards hold {}", map.len(), ck.tensors.len());
    Ok(())
}

// ---- numerics of the stored formats -------------------------------------------------------------------------

/// E4M3 value of a code (0x7f / 0xff: NaN).
pub fn e4m3_value(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 15 && (b & 7) == 7 {
        return f32::NAN;
    }
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// E4M3 code of x: round to nearest even, saturating to +-448 (as a saturating cast to float8_e4m3fn).
pub fn e4m3_code(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = ((x.to_bits() >> 24) & 0x80) as u8;
    let a = x.abs();
    if a >= 448.0 {
        return sign | 0x7e;
    }
    if a < 2f32.powi(-6) {
        // Subnormals are the multiples of 2^-9 (the scaling is exact); 8 x 2^-9 is the smallest normal.
        return sign | (a * 512.0).round_ties_even() as u8;
    }
    let bits = a.to_bits();
    // Round the 23-bit mantissa to 3 bits, ties to even; a carry moves into the exponent.
    let t = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20;
    sign | (t - (120 << 3)).min(0x7e) as u8
}

/// E2M1 value of a 4-bit code.
pub fn e2m1_value(c: u8) -> f32 {
    let a = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
    if c & 8 != 0 { -a } else { a }
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// E4M3 codes and E8M0 exponents of MXFP8-valued BF16 rows [n, k] (scales [n, k / 32]), or None when some value
/// is not exactly code x scale.
fn mxfp8_codes(w: &[u16], scale: &[f32], k: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    if !k.is_multiple_of(32) || scale.len() * 32 != w.len() {
        return None;
    }
    let table: Vec<f32> = (0..=255u8).map(e4m3_value).collect();
    let exps: Vec<u8> = scale.iter().map(|s| (s.to_bits() >> 23) as u8).collect();
    let mut codes = vec![0u8; w.len()];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let per = (w.len() / 32).div_ceil(threads).max(1) * 32;
    let ok = std::thread::scope(|sc| {
        let hs: Vec<_> = codes
            .chunks_mut(per)
            .zip(w.chunks(per))
            .enumerate()
            .map(|(ci, (o, src))| {
                let table = &table;
                sc.spawn(move || {
                    o.iter_mut().zip(src).enumerate().all(|(j, (dst, &bits))| {
                        let s = scale[(ci * per + j) / 32];
                        let q = e4m3_code(bf16_to_f32(bits) / s);
                        *dst = q;
                        (table[q as usize] * s).to_bits() == (bits as u32) << 16
                    })
                })
            })
            .collect();
        hs.into_iter().all(|h| h.join().unwrap_or(false))
    });
    ok.then_some((codes, exps))
}

/// MXFP8 weight quantization: BF16 master rows [n, k] with F32 scales [n, k / 32] -> E4M3(w / s) * s as BF16
/// bits (exact: the value has at most 4 significant bits and s is a power of two). Errors on a scale that is
/// not a positive power of two.
pub fn mxfp8_weight(w: &[u16], scale: &[f32], k: usize) -> Result<Vec<u16>> {
    ensure!(k.is_multiple_of(32) && w.len().is_multiple_of(k) && scale.len() * 32 == w.len(), "mxfp8_weight: shapes");
    for &s in scale {
        let b = s.to_bits();
        ensure!(s > 0.0 && s.is_finite() && b & 0x7FFFFF == 0 && b >> 23 != 0, "mxfp8 scale {s} is not a normal power of two");
    }
    let table: Vec<f32> = (0..=255u8).map(e4m3_value).collect();
    let mut out = vec![0u16; w.len()];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let per = (w.len() / 32).div_ceil(threads) * 32;
    std::thread::scope(|sc| {
        for (ci, (o, src)) in out.chunks_mut(per.max(32)).zip(w.chunks(per.max(32))).enumerate() {
            let table = &table;
            let base = ci * per.max(32);
            sc.spawn(move || {
                for (j, (dst, &bits)) in o.iter_mut().zip(src).enumerate() {
                    let s = scale[(base + j) / 32];
                    let q = e4m3_code(bf16_to_f32(bits) / s);
                    let v = table[q as usize] * s;
                    debug_assert_eq!(v.to_bits() & 0xFFFF, 0);
                    *dst = (v.to_bits() >> 16) as u16;
                }
            });
        }
    });
    Ok(out)
}

/// MXFP4 rows [n, k / 2] (element 2i in the low nibble of byte i) with E8M0 scales [n, k / 32] -> FP32 [n, k].
pub fn mxfp4_decode(codes: &[u8], scales: &[u8], k: usize) -> Vec<f32> {
    let n = codes.len() * 2 / k;
    let mut out = Vec::with_capacity(n * k);
    for r in 0..n {
        for i in 0..k {
            let b = codes[r * k / 2 + i / 2];
            let c = if i % 2 == 0 { b & 15 } else { b >> 4 };
            let s = f32::from_bits((scales[r * k / 32 + i / 32] as u32) << 23);
            out.push(e2m1_value(c) * s);
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ---- weights on the device ----------------------------------------------------------------------------------

/// A wide-residual read: stream factors sigmoid(r_i) and the RMSNorm weight (FP32, device).
#[derive(Clone, Copy, Debug)]
pub struct Read {
    pub fac: [f32; 3],
    pub norm: u64,
}

/// A wide-residual write: S_i = S_i ret_i + w_i u.
#[derive(Clone, Copy, Debug)]
pub struct Write {
    pub ret: [f32; 3],
    pub w: [f32; 3],
}

pub struct Gdp {
    /// BF16 [G_PROJ, D]: q, k, v, z (wo_gate), decay, beta; B12 records when registered in `Model::f8.b12`.
    pub proj: u64,
    /// FP32 [GCONV, 4].
    pub conv: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub o_norm: u64,
    /// BF16 [D, GZ] (B12 like `proj`).
    pub wo: u64,
}

pub struct Dsa {
    /// BF16 [A_PROJ, D]: q, k, v (MXFP8 values), indexer k, indexer head weights.
    pub proj: u64,
    /// BF16 [IH * ID, D] (MXFP8 values).
    pub wq_b: u64,
    pub q_norm_w: u64,
    pub q_norm_b: u64,
    pub k_norm_w: u64,
    pub k_norm_b: u64,
    /// BF16 [D, AH * AD] (MXFP8 values).
    pub wo: u64,
}

pub struct Moe {
    pub shortcut: Read,
    /// BF16 [NE, D].
    pub gate: u64,
    pub bias: u64,
    /// BF16 [LAT, D], [D, LAT].
    pub down: u64,
    pub up: u64,
    pub norm: u64,
    /// MXFP4 experts stacked: w1 codes [NE, EH, LAT / 2], scales [NE, EH, LAT / 32]; w2 [NE, LAT, EH / 2], [NE, LAT, EH / 32].
    pub w1c: u64,
    pub w1s: u64,
    pub w2c: u64,
    pub w2s: u64,
    /// Shared expert BF16 (MXFP8 values) [EH, D], [D, EH].
    pub sh1: u64,
    pub sh2: u64,
}

pub struct Dense {
    /// BF16 (MXFP8 values) [hidden, D], [D, hidden].
    pub w1: u64,
    pub w2: u64,
}

pub enum Mixer {
    Gdp(Gdp),
    Dsa(Dsa),
}

pub enum Ffn {
    Dense(Dense),
    Moe(Box<Moe>),
}

/// The MTP layer: x = linear([RMSNorm_e(E[token]); RMSNorm_h(h)]); a = x + attn(RMSNorm_att(x)); out =
/// RMSNorm_out(routed(RMSNorm_sc(x)) + shared(RMSNorm_ffn(a)) + a) (the next step's h; logits from the shared head).
pub struct Mtp {
    /// MXFP8 [D, 2 D].
    pub linear: u64,
    pub norm_e: u64,
    pub norm_h: u64,
    pub att_norm: u64,
    pub ffn_norm: u64,
    pub out_norm: u64,
    pub dsa: Dsa,
    /// The shortcut norm is `moe.shortcut.norm` (its stream factors are unused).
    pub moe: Moe,
}

pub struct Block {
    pub spec: BlockSpec,
    pub att_read: Read,
    pub att_write: Write,
    pub mixer: Mixer,
    pub ffn: Option<(Read, Write, Ffn)>,
}

/// The draft head ([`draft`]): rows of the head for the token ids `ids`, BF16 or MXFP8.
pub struct DraftHead {
    /// Row r's token id, ascending; empty: row r is token r (every token).
    pub ids: Vec<i32>,
    pub rows: usize,
    /// BF16 [rows, D], or MXFP8 E4M3 codes [rows, D] with E8M0 exponents `we` [rows, D / 32].
    pub w: u64,
    pub we: u64,
    pub format: draft::Format,
}

/// Packed weight forms by the matrix's address: MXFP8 (see `Loader::linear_mx`; codes to exponents, `get` and
/// `contains_key`) and B12 (see `Loader::b12_matrix`; records to the side area of exception records, `b12`).
#[derive(Default)]
pub struct F8Map {
    mx: std::collections::HashMap<u64, u64>,
    pub b12: std::collections::HashMap<u64, u64>,
}

impl F8Map {
    /// The exponents of the MXFP8 matrix at `w`.
    pub fn get(&self, w: &u64) -> Option<&u64> {
        self.mx.get(w)
    }

    /// Whether `w` is an MXFP8 matrix.
    pub fn contains_key(&self, w: &u64) -> bool {
        self.mx.contains_key(w)
    }
}

/// QUENCH6K_M5_B12=0: the GDP projections and the head stay BF16 (otherwise B12, the same values in about 0.78
/// of the bytes).
fn b12_on() -> bool {
    std::env::var("QUENCH6K_M5_B12").map_or(true, |v| v != "0")
}

/// B12 encoding at load: BF16 bytes per piece of rows, and exception records a matrix may have (the published
/// checkpoint has one, in the head).
const B12_PIECE: usize = 256 << 20;
const B12_CAP: usize = 4096;

/// Device scratch of the B12 encoding: a piece of BF16 rows, exception records, counters (exceptions, wrong values).
struct B12Scratch {
    w: DeviceBuffer,
    side: DeviceBuffer,
    ctr: DeviceBuffer,
}

pub struct Model {
    pub cfg: Config,
    pub f8: F8Map,
    pub blocks: Vec<Block>,
    /// BF16 [vocab, D].
    pub embed: u64,
    /// BF16 [vocab, D], or B12 records (registered in `f8.b12`).
    pub head: u64,
    pub readout: Read,
    pub mtp: Option<Mtp>,
    /// The MTP layer's draft heads ([`draft`]; usually one); none: drafts use `head`.
    pub draft: Vec<DraftHead>,
    /// The draft head drafts use: an index into `draft`, or past its end for `head` (A/B timing).
    pub draft_sel: std::sync::atomic::AtomicUsize,
    /// A published abliteration edit applied at run time ([`overlay`]), at each sequence's scale.
    pub overlay: Option<overlay::Overlay>,
    pub device_bytes: usize,
    /// Device bytes by part, in load order.
    pub parts: Vec<(String, usize)>,
    _buffers: Vec<DeviceBuffer>,
}

struct Loader<'a> {
    ck: &'a Checkpoint,
    /// None: a dry run that only checks shapes and counts bytes.
    s: Option<&'a Stream>,
    buffers: Vec<DeviceBuffer>,
    parts: Vec<(String, usize)>,
    read_bytes: usize,
    f8: F8Map,
    b12: Option<B12Scratch>,
    /// B12 matrices, exception records, their BF16 bytes and their device bytes.
    b12_stats: [usize; 4],
}

impl<'a> Loader<'a> {
    fn alloc(&mut self, part: &str, bytes: usize) -> Result<u64> {
        let a = if self.s.is_some() {
            let b = DeviceBuffer::new(bytes.max(16)).with_context(|| format!("allocating {bytes} bytes for {part}"))?;
            let a = b.addr();
            self.buffers.push(b);
            a
        } else {
            0
        };
        self.account(part, bytes);
        Ok(a)
    }

    fn account(&mut self, part: &str, bytes: usize) {
        match self.parts.iter_mut().find(|p| p.0 == part) {
            Some(p) => p.1 += bytes,
            None => self.parts.push((part.to_string(), bytes)),
        }
    }

    /// A BF16 matrix [rows, k] (k a multiple of 256) as B12 records, its rows given piece by piece by `fill(first row,
    /// rows, out)`: encoded on the device, then every value decoded as the GEMMs decode it and compared with the
    /// BF16 value. Returns the records and the side area of exception records (0: none), or None (with a message)
    /// if a value does not decode exactly or there are more than B12_CAP exception records.
    fn b12_matrix(&mut self, part: &str, rows: usize, k: usize, mut fill: impl FnMut(usize, usize, &mut [u16]) -> Result<()>) -> Result<Option<(u64, u64)>> {
        let s = self.s.context("B12 encoding without a stream")?;
        if self.b12.is_none() {
            self.b12 = Some(B12Scratch {
                w: DeviceBuffer::new(B12_PIECE)?,
                side: DeviceBuffer::new(B12_CAP * m5::B12_BLOCK * 2)?,
                ctr: DeviceBuffer::new(8)?,
            });
        }
        let sc = self.b12.as_ref().unwrap();
        let (wtmp, side_tmp, ctr) = (sc.w.addr(), sc.side.addr(), sc.ctr.addr());
        let row_bytes = m5::b12_bytes(1, k);
        let rec = DeviceBuffer::new(m5::b12_bytes(rows, k)).with_context(|| format!("allocating B12 records for {part}"))?;
        let per = (B12_PIECE / (2 * k)).clamp(1, rows.max(1));
        let mut host = vec![0u16; per * k];
        s.upload_to(ctr, &[0i32, 0])?;
        for r0 in (0..rows).step_by(per) {
            let n = per.min(rows - r0);
            fill(r0, n, &mut host[..n * k])?;
            s.upload_to(wtmp, &host[..n * k])?;
            let at = rec.addr() + (r0 * row_bytes) as u64;
            m5::b12_encode(s, wtmp, n, k, at, side_tmp, B12_CAP, ctr)?;
            m5::b12_check(s, at, side_tmp, B12_CAP, wtmp, n, k, ctr + 4)?;
        }
        let c: Vec<i32> = s.download(ctr, 2)?;
        if c[1] != 0 || c[0] as usize > B12_CAP {
            eprintln!("{part}: B12 [{rows}, {k}] kept as BF16 ({} values decode differently, {} exception records)", c[1], c[0]);
            return Ok(None);
        }
        let side = if c[0] > 0 {
            let bytes = c[0] as usize * m5::B12_BLOCK * 2;
            let a = self.alloc(part, bytes)?;
            s.copy_d2d(a, side_tmp, bytes)?;
            a
        } else {
            0
        };
        let w = rec.addr();
        self.b12_stats[0] += 1;
        self.b12_stats[1] += c[0] as usize;
        self.b12_stats[2] += rows * k * 2;
        self.b12_stats[3] += rec.bytes() + c[0] as usize * m5::B12_BLOCK * 2;
        self.account(part, rec.bytes());
        self.buffers.push(rec);
        self.f8.b12.insert(w, side);
        Ok(Some((w, side)))
    }

    fn info(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<u64> {
        let info = self.ck.get(name)?;
        ensure!(info.dtype == dtype, "{name}: {:?}, expected {dtype:?}", info.dtype);
        ensure!(info.shape == shape, "{name}: shape {:?}, expected {shape:?}", info.shape);
        Ok(info.bytes)
    }

    fn read_into(&mut self, name: &str, dst: &mut [u8]) -> Result<()> {
        let info = self.ck.get(name)?;
        ensure!(dst.len() as u64 == info.bytes, "{name}: {} bytes, expected {}", info.bytes, dst.len());
        crate::fileio::read_exact_at(&self.ck.files[info.file].file, dst, info.offset).with_context(|| format!("reading {name}"))?;
        self.read_bytes += dst.len();
        Ok(())
    }

    fn bf16s(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        let bytes = self.info(name, DType::BF16, shape)? as usize;
        let mut v = vec![0u16; bytes / 2];
        let dst = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), bytes) };
        self.read_into(name, dst)?;
        Ok(v)
    }

    /// A small BF16 or F32 tensor as F32 values.
    fn f32s(&mut self, name: &str, count: usize) -> Result<Vec<f32>> {
        let info = self.ck.get(name)?.clone();
        ensure!(info.shape.iter().product::<usize>() == count, "{name}: shape {:?}, expected {count} values", info.shape);
        let mut b = vec![0u8; info.bytes as usize];
        self.read_into(name, &mut b)?;
        Ok(match info.dtype {
            DType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            DType::BF16 => b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            other => bail!("{name}: {other:?}, expected F32 or BF16"),
        })
    }

    fn upload<T: Copy>(&mut self, part: &str, v: &[T]) -> Result<u64> {
        let a = self.alloc(part, std::mem::size_of_val(v))?;
        if let Some(s) = self.s {
            s.upload_to(a, v)?;
        }
        Ok(a)
    }

    fn vec_f32(&mut self, part: &str, name: &str, count: usize) -> Result<u64> {
        let v = self.f32s(name, count)?;
        self.upload(part, &v)
    }

    /// A projection [n, k] as BF16 rows: BF16 as stored, or MXFP8-quantized from the BF16 master when the
    /// checkpoint has `qscale_weight` for it.
    fn rows(&mut self, base: &str, n: usize, k: usize) -> Result<Vec<u16>> {
        let w = self.bf16s(&format!("{base}.weight"), &[n, k])?;
        let sname = format!("{base}.qscale_weight");
        if !self.ck.tensors.contains_key(&sname) {
            return Ok(w);
        }
        self.info(&sname, DType::F32, &[n, k / 32])?;
        let sc = self.f32s(&sname, n * k / 32)?;
        mxfp8_weight(&w, &sc, k).with_context(|| base.to_string())
    }

    /// Projections of the same input stacked row-wise into one BF16 matrix.
    fn linear(&mut self, part: &str, parts: &[(&str, usize)], k: usize) -> Result<u64> {
        self.linear_as(part, parts, k, false)
    }

    /// [`Self::linear`] for matrices used only through the forward's `lin`: when every part is MXFP8-valued,
    /// stored as MXFP8 only (E4M3 codes [rows, k] and E8M0 exponents [rows, k / 32], registered in `f8`): the
    /// GEMMs read the exact BF16 values from them, with the BF16 matrix's bits, at about half the bytes.
    fn linear_mx(&mut self, part: &str, parts: &[(&str, usize)], k: usize) -> Result<u64> {
        self.linear_as(part, parts, k, true)
    }

    fn linear_as(&mut self, part: &str, parts: &[(&str, usize)], k: usize, mx: bool) -> Result<u64> {
        let rows: usize = parts.iter().map(|p| p.1).sum();
        let f8 = mx && rows.is_multiple_of(8) && k.is_multiple_of(128) && parts.iter().all(|p| self.ck.tensors.contains_key(&format!("{}.qscale_weight", p.0)));
        if self.s.is_none() {
            for &(base, n) in parts {
                self.info(&format!("{base}.weight"), DType::BF16, &[n, k])?;
                let sname = format!("{base}.qscale_weight");
                if self.ck.tensors.contains_key(&sname) {
                    self.info(&sname, DType::F32, &[n, k / 32])?;
                }
            }
            return self.alloc(part, if f8 { rows * k + rows * k / 32 } else { rows * k * 2 });
        }
        let mut all = Vec::with_capacity(rows * k);
        let mut scales = Vec::new();
        for &(base, n) in parts {
            all.extend(self.rows(base, n, k)?);
            if f8 {
                scales.extend(self.f32s(&format!("{base}.qscale_weight"), n * k / 32)?);
            }
        }
        if f8 {
            match mxfp8_codes(&all, &scales, k) {
                Some((codes, exps)) => {
                    let w = self.upload(part, &codes)?;
                    let e = self.upload(part, &exps)?;
                    self.f8.mx.insert(w, e);
                    return Ok(w);
                }
                None => eprintln!("{}: not exactly MXFP8, kept as BF16", parts[0].0),
            }
        }
        self.upload(part, &all)
    }

    /// [`Self::linear`] stored as B12 (see [`Self::b12_matrix`]; QUENCH6K_M5_B12=0 or a matrix that does not encode
    /// exactly: BF16), for matrices used only through the forward's `lin`.
    fn linear_b12(&mut self, part: &str, parts: &[(&str, usize)], k: usize) -> Result<u64> {
        if !b12_on() || !k.is_multiple_of(m5::B12_BLOCK) {
            return self.linear(part, parts, k);
        }
        let rows: usize = parts.iter().map(|p| p.1).sum();
        if self.s.is_none() {
            for &(base, n) in parts {
                self.info(&format!("{base}.weight"), DType::BF16, &[n, k])?;
            }
            return self.alloc(part, m5::b12_bytes(rows, k));
        }
        let mut all = Vec::with_capacity(rows * k);
        for &(base, n) in parts {
            all.extend(self.rows(base, n, k)?);
        }
        match self.b12_matrix(part, rows, k, |r0, n, out| {
            out.copy_from_slice(&all[r0 * k..(r0 + n) * k]);
            Ok(())
        })? {
            Some((w, _)) => Ok(w),
            None => self.upload(part, &all),
        }
    }

    /// A large BF16 tensor uploaded in pieces.
    fn big_bf16(&mut self, part: &str, name: &str, shape: &[usize]) -> Result<u64> {
        let bytes = self.info(name, DType::BF16, shape)? as usize;
        let dst = self.alloc(part, bytes)?;
        let Some(s) = self.s else { return Ok(dst) };
        let info = self.ck.get(name)?.clone();
        const PIECE: usize = 256 << 20;
        let mut buf = vec![0u8; PIECE.min(bytes)];
        let mut at = 0;
        while at < bytes {
            let len = PIECE.min(bytes - at);
            crate::fileio::read_exact_at(&self.ck.files[info.file].file, &mut buf[..len], info.offset + at as u64)?;
            s.upload_to(dst + at as u64, &buf[..len])?;
            at += len;
        }
        self.read_bytes += bytes;
        Ok(dst)
    }

    /// [`Self::big_bf16`] for the head, and a draft head for each of `drafts` (format, the ids of its rows or
    /// None for all), read again from the checkpoint.
    fn head(&mut self, name: &str, shape: &[usize], drafts: Vec<(draft::Format, Option<Vec<i32>>)>) -> Result<(u64, Vec<DraftHead>)> {
        let head = self.head_b12(name, shape)?;
        let mut out = Vec::with_capacity(drafts.len());
        for (format, ids) in drafts {
            out.push(self.draft_head(name, shape, format, ids)?);
        }
        Ok((head, out))
    }

    /// The head as B12 (see [`Self::b12_matrix`]), read in pieces; BF16 with QUENCH6K_M5_B12=0 or if it does not
    /// encode exactly.
    fn head_b12(&mut self, name: &str, shape: &[usize]) -> Result<u64> {
        let (rows, k) = (shape[0], shape[1]);
        if !b12_on() || !k.is_multiple_of(m5::B12_BLOCK) {
            return self.big_bf16("head", name, shape);
        }
        self.info(name, DType::BF16, shape)?;
        if self.s.is_none() {
            return self.alloc("head", m5::b12_bytes(rows, k));
        }
        let info = self.ck.get(name)?.clone();
        let ck = self.ck;
        let mut read = 0usize;
        let got = self.b12_matrix("head", rows, k, |r0, n, out| {
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * k * 2) };
            crate::fileio::read_exact_at(&ck.files[info.file].file, dst, info.offset + (r0 * k * 2) as u64)?;
            read += n * k * 2;
            Ok(())
        })?;
        self.read_bytes += read;
        match got {
            Some((w, _)) => Ok(w),
            None => self.big_bf16("head", name, shape),
        }
    }

    fn draft_head(&mut self, name: &str, shape: &[usize], format: draft::Format, ids: Option<Vec<i32>>) -> Result<DraftHead> {
        let (vocab, k) = (shape[0], shape[1]);
        let rows = ids.as_ref().map_or(vocab, |v| v.len());
        ensure!(rows.is_multiple_of(8) && k.is_multiple_of(128), "draft head of {rows} rows");
        let ids = ids.unwrap_or_default();
        if self.s.is_none() {
            self.alloc("draft head", match format {
                draft::Format::Bf16 => rows * k * 2,
                draft::Format::Mx => rows * k + rows * k / 32,
            })?;
            return Ok(DraftHead { ids, rows, w: 0, we: 0, format });
        }
        // Whole runs of consecutive ids at a time.
        let info = self.ck.get(name)?.clone();
        let file = &self.ck.files[info.file].file;
        let row = k * 2;
        let mut sel = vec![0u16; rows * k];
        let mut runs: Vec<(usize, usize, usize)> = Vec::new(); // (first id, count, first row)
        if ids.is_empty() {
            runs.push((0, vocab, 0));
        }
        for (r, &id) in ids.iter().enumerate() {
            match runs.last_mut() {
                Some(last) if last.0 + last.1 == id as usize => last.1 += 1,
                _ => runs.push((id as usize, 1, r)),
            }
        }
        for (id0, n, r0) in runs {
            let dst = unsafe { std::slice::from_raw_parts_mut(sel[r0 * k..(r0 + n) * k].as_mut_ptr().cast::<u8>(), n * row) };
            crate::fileio::read_exact_at(file, dst, info.offset + (id0 * row) as u64)?;
        }
        self.read_bytes += rows * row;
        let (w, we) = match format {
            draft::Format::Bf16 => (self.upload("draft head", &sel)?, 0),
            draft::Format::Mx => {
                let (codes, exps) = draft::mxfp8_quantize(&sel, k);
                (self.upload("draft head", &codes)?, self.upload("draft head", &exps)?)
            }
        };
        Ok(DraftHead { ids, rows, w, we, format })
    }

    /// The 512 experts' tensor `suffix` (U8 [rows, cols] each) stacked into one device buffer, read in parallel.
    fn experts(&mut self, part: &str, pre: &str, suffix: &str, rows: usize, cols: usize) -> Result<u64> {
        let each = rows * cols;
        for e in 0..m5::NE {
            self.info(&format!("{pre}experts.{e}.{suffix}"), DType::U8, &[rows, cols])?;
        }
        let dst = self.alloc(part, each * m5::NE)?;
        let Some(s) = self.s else { return Ok(dst) };
        const GROUP: usize = 64;
        let mut buf = vec![0u8; each * GROUP];
        let threads = 8usize;
        for g0 in (0..m5::NE).step_by(GROUP) {
            let ck = self.ck;
            let errs: Vec<Result<()>> = std::thread::scope(|sc| {
                let handles: Vec<_> = buf
                    .chunks_mut(each * GROUP / threads)
                    .enumerate()
                    .map(|(ti, chunk)| {
                        sc.spawn(move || -> Result<()> {
                            for (j, dst) in chunk.chunks_mut(each).enumerate() {
                                let e = g0 + ti * (GROUP / threads) + j;
                                let info = ck.get(&format!("{pre}experts.{e}.{suffix}"))?;
                                crate::fileio::read_exact_at(&ck.files[info.file].file, dst, info.offset)?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in errs {
                r?;
            }
            s.upload_to(dst + (g0 * each) as u64, &buf)?;
            self.read_bytes += buf.len();
        }
        Ok(dst)
    }

    /// A sparse-MQA mixer's weights at `at` (`layers.N.attention.`, `mtp_layers.0.attention.`).
    fn dsa(&mut self, part: &str, at: &str) -> Result<Dsa> {
        let d = m5::D;
        let names: Vec<(String, usize)> = vec![
            (format!("{at}wq"), m5::AH * m5::AD),
            (format!("{at}wk"), m5::AD),
            (format!("{at}wv"), m5::AD),
            (format!("{at}indexer.wk"), m5::ID),
            (format!("{at}indexer.weights_proj"), m5::IH),
        ];
        let refs: Vec<(&str, usize)> = names.iter().map(|(a, b)| (a.as_str(), *b)).collect();
        let ix = format!("{at}indexer.");
        Ok(Dsa {
            proj: self.linear_mx(part, &refs, d)?,
            wq_b: self.linear_mx(part, &[(&format!("{ix}wq_b"), m5::IH * m5::ID)], d)?,
            q_norm_w: self.vec_f32("norms", &format!("{ix}q_input_norm.weight"), d)?,
            q_norm_b: self.vec_f32("norms", &format!("{ix}q_input_norm.bias"), d)?,
            k_norm_w: self.vec_f32("norms", &format!("{ix}k_norm.weight"), m5::ID)?,
            k_norm_b: self.vec_f32("norms", &format!("{ix}k_norm.bias"), m5::ID)?,
            wo: self.linear_mx(part, &[(&format!("{at}wo"), d)], m5::AH * m5::AD)?,
        })
    }

    /// A latent MoE's weights at `pre` (`layers.N.`, `mtp_layers.0.`) with its shortcut read.
    fn moe(&mut self, parts: [&str; 3], pre: &str, shortcut: Read) -> Result<Moe> {
        let d = m5::D;
        let [router, experts, shared] = parts;
        self.info(&format!("{pre}router_biases"), DType::F32, &[m5::NE])?;
        Ok(Moe {
            shortcut,
            gate: self.linear(router, &[(&format!("{pre}gate"), m5::NE)], d)?,
            bias: self.vec_f32(router, &format!("{pre}router_biases"), m5::NE)?,
            down: self.linear_mx(router, &[(&format!("{pre}routed_expert_down_proj"), m5::LAT)], d)?,
            up: self.linear_mx(router, &[(&format!("{pre}routed_expert_up_proj"), d)], m5::LAT)?,
            norm: self.vec_f32("norms", &format!("{pre}routed_expert_norm.weight"), m5::LAT)?,
            w1c: self.experts(experts, pre, "w1.weight", m5::EH, m5::LAT / 2)?,
            w1s: self.experts(experts, pre, "w1.weight_scale", m5::EH, m5::LAT / 32)?,
            w2c: self.experts(experts, pre, "w2.weight", m5::LAT, m5::EH / 2)?,
            w2s: self.experts(experts, pre, "w2.weight_scale", m5::LAT, m5::EH / 32)?,
            sh1: self.linear_mx(shared, &[(&format!("{pre}shared_experts.w1"), m5::EH)], d)?,
            sh2: self.linear_mx(shared, &[(&format!("{pre}shared_experts.w2"), d)], m5::EH)?,
        })
    }

    fn read_conn(&mut self, part: &str, logit: &str, norm: &str) -> Result<Read> {
        let r = self.f32s(logit, 3)?;
        Ok(Read {
            fac: [sigmoid(r[0]), sigmoid(r[1]), sigmoid(r[2])],
            norm: self.vec_f32(part, norm, m5::D)?,
        })
    }

    fn write_conn(&mut self, pre: &str, max_forget: f32) -> Result<Write> {
        let w = self.f32s(&format!("{pre}.writer.write_logit"), 3)?;
        let q = self.f32s(&format!("{pre}.writer.discount.retention_logit"), 3)?;
        let mut out = Write { ret: [0.0; 3], w: [0.0; 3] };
        for i in 0..3 {
            out.w[i] = 2.0 * sigmoid(w[i]);
            out.ret[i] = 1.0 - max_forget * sigmoid(-q[i]);
        }
        Ok(out)
    }
}

/// What [`Model::build`] returns: the coverage, device bytes by part and the model (None for a dry run).
type Built = (Coverage, Vec<(String, usize)>, Option<Model>);

impl Model {
    pub fn load(dir: &Path, s: &Stream) -> Result<Self> {
        let (_, _, model) = Self::build(dir, Some(s))?;
        model.context("no model")
    }

    fn build(dir: &Path, s: Option<&Stream>) -> Result<Built> {
        let t0 = std::time::Instant::now();
        let cfg = Config::load(dir)?;
        let ck = Checkpoint::open(dir)?;
        check_index(dir, &ck)?;
        let cov = coverage(&ck, &cfg);
        ensure!(cov.missing.is_empty(), "checkpoint lacks {} text tensors, e.g. {}", cov.missing.len(), cov.missing[0]);
        ensure!(cov.unknown.is_empty(), "checkpoint has {} tensors of no known part, e.g. {}", cov.unknown.len(), cov.unknown[0]);
        ensure!(cov.unused.is_empty(), "checkpoint has {} unused text tensors, e.g. {}", cov.unused.len(), cov.unused[0]);
        let dry = s.is_none();
        let mut l = Loader { ck: &ck, s, buffers: Vec::new(), parts: Vec::new(), read_bytes: 0, f8: F8Map::default(), b12: None, b12_stats: [0; 4] };
        let d = m5::D;
        let mf = cfg.max_forget;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for (bi, spec) in cfg.blocks.iter().enumerate() {
            let m = spec.mixer_layer;
            let pre = format!("layers.{m}.");
            let att_read = l.read_conn("norms", &format!("{pre}attention_connection.reader.read_logit"), &format!("{pre}attention_norm.weight"))?;
            let att_write = l.write_conn(&format!("{pre}attention_connection"), mf)?;
            let at = format!("{pre}attention.");
            let mixer = match spec.mixer {
                MixerKind::Gdp => {
                    let names: Vec<(String, usize)> = vec![
                        (format!("{at}wq"), m5::GQ),
                        (format!("{at}wk"), m5::GKW),
                        (format!("{at}wv"), m5::GVW),
                        (format!("{at}wo_gate"), m5::GZ),
                        (format!("{at}w_decay"), m5::GH),
                        (format!("{at}w_beta"), m5::GH * m5::GNH),
                    ];
                    let refs: Vec<(&str, usize)> = names.iter().map(|(a, b)| (a.as_str(), *b)).collect();
                    let proj = l.linear_b12("gdp projections", &refs, d)?;
                    let mut conv = l.f32s(&format!("{at}q_conv1d.weight"), m5::GQ * 4)?;
                    conv.extend(l.f32s(&format!("{at}k_conv1d.weight"), m5::GKW * 4)?);
                    conv.extend(l.f32s(&format!("{at}v_conv1d.weight"), m5::GVW * 4)?);
                    Mixer::Gdp(Gdp {
                        proj,
                        conv: l.upload("gdp small", &conv)?,
                        a_log: l.vec_f32("gdp small", &format!("{at}decay.A_log"), m5::GH)?,
                        dt_bias: l.vec_f32("gdp small", &format!("{at}decay.dt_bias"), m5::GH)?,
                        o_norm: l.vec_f32("gdp small", &format!("{at}o_norm.weight"), m5::GZ)?,
                        wo: l.linear_b12("gdp projections", &[(&format!("{at}wo"), d)], m5::GZ)?,
                    })
                }
                MixerKind::Dsa => Mixer::Dsa(l.dsa("dsa projections", &at)?),
            };
            let ffn = match spec.ffn {
                None => None,
                Some(kind) => {
                    let fpre = spec.ffn_prefix().unwrap();
                    let rd = l.read_conn("norms", &format!("{fpre}ffn_connection.reader.read_logit"), &format!("{fpre}ffn_norm.weight"))?;
                    let wr = l.write_conn(&format!("{fpre}ffn_connection"), mf)?;
                    let f = match kind {
                        FfnKind::Dense => {
                            let h = cfg.hidden;
                            Ffn::Dense(Dense {
                                w1: l.linear_mx("dense ffn", &[(&format!("{fpre}ffn.ffn.w1"), h)], d)?,
                                w2: l.linear_mx("dense ffn", &[(&format!("{fpre}ffn.ffn.w2"), d)], h)?,
                            })
                        }
                        FfnKind::Moe => {
                            let shortcut = l.read_conn("norms", &format!("{pre}shortcut_moe_reader.read_logit"), &format!("{pre}shortcut_moe_pre_norm.weight"))?;
                            Ffn::Moe(Box::new(l.moe(["router + latent", "routed experts", "shared experts"], &pre, shortcut)?))
                        }
                    };
                    Some((rd, wr, f))
                }
            };
            blocks.push(Block { spec: spec.clone(), att_read, att_write, mixer, ffn });
            if !dry {
                eprint!("\rloaded block {}/{} ({:.0}s, {:.1} GB read)", bi + 1, cfg.blocks.len(), t0.elapsed().as_secs_f64(), l.read_bytes as f64 / 1e9);
            }
        }
        if !dry {
            eprintln!();
        }
        let embed = l.big_bf16("embedding", "tok_embeddings.weight", &[cfg.vocab, d])?;
        // The draft head only with the MTP layer.
        let mtp_on = cfg.mtp_depth > 0 && std::env::var("QUENCH6K_M5_MTP").map_or(true, |v| v != "0");
        let mut drafts = Vec::new();
        for (f, rows) in if mtp_on { draft::from_env()? } else { Vec::new() } {
            drafts.push((f, rows.map(|r| draft::vocab(r, cfg.vocab)).transpose()?));
        }
        let (head, draft) = l.head("output.weight", &[cfg.vocab, d], drafts)?;
        let readout = l.read_conn("norms", "wide_residual_readout.read_logit", "norm.weight")?;
        // QUENCH6K_M5_MTP=0: without the MTP layer.
        let mtp = if mtp_on {
            let pre = "mtp_layers.0.";
            let shortcut = Read { fac: [1.0, 0.0, 0.0], norm: l.vec_f32("mtp", &format!("{pre}shortcut_moe_pre_norm.weight"), d)? };
            Some(Mtp {
                linear: l.linear_mx("mtp", &[("mtp_linear", d)], 2 * d)?,
                norm_e: l.vec_f32("mtp", "mtp_norm_e.weight", d)?,
                norm_h: l.vec_f32("mtp", "mtp_norm_h.weight", d)?,
                att_norm: l.vec_f32("mtp", &format!("{pre}attention_norm.weight"), d)?,
                ffn_norm: l.vec_f32("mtp", &format!("{pre}ffn_norm.weight"), d)?,
                out_norm: l.vec_f32("mtp", "mtp_norm.weight", d)?,
                dsa: l.dsa("mtp", &format!("{pre}attention."))?,
                moe: l.moe(["mtp", "mtp experts", "mtp"], pre, shortcut)?,
            })
        } else {
            None
        };
        let device_bytes = l.parts.iter().map(|p| p.1).sum();
        let parts = std::mem::take(&mut l.parts);
        let buffers = std::mem::take(&mut l.buffers);
        let f8 = std::mem::take(&mut l.f8);
        l.b12 = None;
        if dry {
            return Ok((cov, parts, None));
        }
        eprintln!("loaded in {:.1}s: {:.2} GiB on the device", t0.elapsed().as_secs_f64(), device_bytes as f64 / (1u64 << 30) as f64);
        let [n12, x12, b16, b12] = l.b12_stats;
        if n12 > 0 {
            eprintln!(
                "B12: {n12} BF16 matrices in {:.2} GiB instead of {:.2} GiB, {x12} exception records",
                b12 as f64 / (1u64 << 30) as f64,
                b16 as f64 / (1u64 << 30) as f64
            );
        }
        let pc = parts.clone();
        Ok((cov, pc, Some(Model { cfg, f8, blocks, embed, head, readout, mtp, draft, draft_sel: 0.into(), overlay: None, device_bytes, parts, _buffers: buffers })))
    }
}

// ---- memory plan --------------------------------------------------------------------------------------------

/// Device bytes by part of the weights as [`Model::load`] keeps them, from the checkpoint headers (and the
/// small connection tensors) alone: the loader's own walk without allocating or reading the large tensors.
pub fn weight_plan(dir: &Path) -> Result<(Coverage, Vec<(String, usize)>)> {
    let (cov, parts, _) = Model::build(dir, None)?;
    Ok((cov, parts))
}

/// Per-sequence state bytes: fixed (GDP recurrent and conv states) and per token of context (KV + indexer keys).
pub fn state_bytes(cfg: &Config) -> (usize, usize) {
    let gdp = cfg.blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count();
    let dsa = cfg.blocks.len() - gdp;
    let fixed = gdp * (m5::GH * m5::GV * m5::GK + 3 * m5::GCONV) * 4;
    let per_token = dsa * (m5::KV_ROW + m5::KV_SCALES * 4 + m5::ID + 4);
    (fixed, per_token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quench6k_cuda::nemotron::reference::e4m3_encode;

    #[test]
    fn e4m3_code_matches_exhaustive_search() {
        // Every 251st FP32 pattern up to 2^9 and beyond the saturation point, both signs, plus the edges.
        let mut xs: Vec<f32> = (0..0x4500_0000u32).step_by(251).map(f32::from_bits).collect();
        xs.extend([0.0, 2f32.powi(-6), 2f32.powi(-9), 2f32.powi(-10), 1.5 * 2f32.powi(-10), 448.0, 447.9, 464.0, 480.0, 1e9, f32::INFINITY]);
        for e in -12..10 {
            for m in 0..16 {
                // Midpoints between adjacent E4M3 values (ties).
                xs.push((1.0 + m as f32 / 16.0) * 2f32.powi(e));
            }
        }
        for &x in &xs {
            for v in [x, -x] {
                assert_eq!(e4m3_code(v), e4m3_encode(v), "x = {v:e} ({:#x})", v.to_bits());
            }
        }
    }

    #[test]
    fn mxfp8_weight_is_exact_bf16() {
        let w: Vec<u16> = (0..4096u32).map(|i| ((i.wrapping_mul(2654435761) >> 16) as u16) & 0xBFFF).collect();
        let sc: Vec<f32> = (0..128).map(|i| 2f32.powi((i % 7) as i32 - 9)).collect();
        let q = mxfp8_weight(&w, &sc, 32).unwrap();
        for (i, (&a, &b)) in w.iter().zip(&q).enumerate() {
            let x = bf16_to_f32(a);
            let s = sc[i / 32];
            let want = e4m3_value(e4m3_encode(x / s)) * s;
            assert_eq!(bf16_to_f32(b).to_bits(), want.to_bits(), "{i}");
        }
        assert!(mxfp8_weight(&w, &[3.0; 128], 32).is_err());
    }

    #[test]
    fn mxfp4_decode_matches_lut() {
        let lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0f32];
        let codes: Vec<u8> = (0..=255u8).collect();
        let scales: Vec<u8> = (0..16).map(|i| 118 + i as u8).collect();
        let v = mxfp4_decode(&codes, &scales, 64);
        for (i, x) in v.iter().enumerate() {
            let b = codes[i / 2];
            let c = if i % 2 == 0 { b & 15 } else { b >> 4 };
            let want = lut[c as usize] * 2f32.powi(scales[i / 32] as i32 - 127);
            assert_eq!(x.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn pattern() {
        let b = pattern_blocks("M-M*EM").unwrap();
        assert_eq!(b.len(), 4);
        assert_eq!(b[0].ffn_prefix().as_deref(), Some("layers.1."));
        assert_eq!(b[1].ffn, None);
        assert_eq!(b[2].ffn_prefix().as_deref(), Some("layers.3."));
        assert_eq!(b[3].ffn, None);
        assert!(pattern_blocks("-M").is_err());
    }
}
