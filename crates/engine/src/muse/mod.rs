//! Meta Muse Glimmer 1.5 (`MuseGlimmerForConditionalGeneration`, the ModelOpt MIXED_PRECISION NVFP4 package):
//! configuration, checkpoint coverage, the memory plan and the text weights on the device. The forward pass is in
//! [`forward`]; the kernels in `kernels/muse.cu` ([`quench6k_cuda::muse`]).
//!
//! The text model: 52 pre-norm blocks with Gemma-style sandwich norms (four centered RMSNorms, gain 1 + w; the
//! post-norms with eps 1e-8), the embedding rows RMS-normalized without a gain, attention with 32 query and 2
//! key/value heads of 128 (weightless per-head q/k norms, queries times 3.87, a sigmoid output gate over the
//! layer input), NeoX RoPE (theta 5e5) on the 39 sliding-window layers (window 2048) and none on the 13 global
//! layers (3, 7, ..., 51), a SwiGLU MLP of 19968, the final norm with a plain gain, and logits soft-capped at 20
//! after a multiplier of 1/sqrt(26).
//!
//! Formats kept on the device, as stored: every text weight NVFP4 (E2M1 codes, an E4M3 scale per 16, one FP32
//! global scale), [q | k | v | gate] and [gate | up] stacked row-wise (they share their global scale, and the MLP
//! pair its input scale); norms as FP32 gains. Activations: BF16 into the W4A16 projections (attention, head);
//! the MLP per [`MlpAct`]. Residual lanes FP32.

pub mod dflash;
pub mod forward;
pub mod image;
pub mod overlay;
pub mod vision;

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use quench6k_cuda::muse as mk;
use quench6k_cuda::{DeviceBuffer, Stream};
use serde_json::Value;

use crate::checkpoint::{Checkpoint, DType};
use crate::flint::modelopt::{self, Algo, QuantConfig};

pub use mk::{D, FF, HD, KVH, QH, QKVG};

/// The MLP's activation function: the switch between the three precisions under evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpAct {
    /// NVFP4 activations with the calibrated static input scales (as vLLM serves the package): W4A4.
    Static,
    /// NVFP4 activations with a dynamic scale per token (the quantization-aware training's rule): W4A4.
    Dynamic,
    /// BF16 activations into the NVFP4 weights: W4A16.
    Bf16,
}

impl MlpAct {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "static" | "a" => Self::Static,
            "dynamic" | "b" => Self::Dynamic,
            "bf16" | "c" => Self::Bf16,
            other => bail!("MLP activations {other:?}: static, dynamic or bf16"),
        })
    }

    /// QUENCH6K_MUSE_MLP, or the provisional default (static, as served by vLLM) until the decision runs.
    pub fn from_env() -> Result<Self> {
        match std::env::var("QUENCH6K_MUSE_MLP") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Static),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Dynamic => "dynamic",
            Self::Bf16 => "bf16",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub layers: usize,
    pub vocab: usize,
    pub eps: f32,
    pub post_eps: f32,
    pub q_scale: f32,
    pub output_multiplier: f32,
    pub softcap: f32,
    pub window: usize,
    pub max_positions: usize,
    /// Per layer: sliding window (with RoPE) or global (no RoPE).
    pub sliding: Vec<bool>,
    /// The RoPE base of the sliding layers.
    pub theta: f64,
    pub bos: i32,
    pub stop: Vec<i32>,
    pub image_token: i32,
}

fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let c = read_json(&dir.join("config.json"))?;
        let gen_cfg = read_json(&dir.join("generation_config.json")).ok();
        Self::from_json(&c, gen_cfg.as_ref())
    }

    pub fn from_json(c: &Value, gen_cfg: Option<&Value>) -> Result<Self> {
        ensure!(
            c["architectures"].as_array().is_some_and(|a| a
                .iter()
                .any(|v| v.as_str() == Some("MuseGlimmerForConditionalGeneration"))),
            "config.json: not MuseGlimmerForConditionalGeneration"
        );
        let t = &c["text_config"];
        let u = |k: &str| -> Result<usize> {
            t[k].as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("text_config.{k}"))
        };
        let fl =
            |k: &str| -> Result<f64> { t[k].as_f64().with_context(|| format!("text_config.{k}")) };
        // The kernels are built for these shapes.
        for (k, want) in [
            ("hidden_size", D),
            ("num_attention_heads", QH),
            ("num_key_value_heads", KVH),
            ("head_dim", HD),
            ("intermediate_size", FF),
        ] {
            let got = u(k)?;
            ensure!(
                got == want,
                "text_config.{k} = {got}, the kernels support {want}"
            );
        }
        ensure!(
            t["hidden_activation"].as_str() == Some("silu"),
            "text_config.hidden_activation {}",
            t["hidden_activation"]
        );
        ensure!(
            t["attention_bias"].as_bool() != Some(true),
            "text_config.attention_bias is not supported"
        );
        ensure!(
            t["tie_word_embeddings"].as_bool() != Some(true),
            "text_config: tied embeddings are not supported"
        );
        if let Some(rt) = t["rope_parameters"]["rope_type"].as_str() {
            ensure!(
                rt == "default",
                "text_config.rope_parameters.rope_type {rt}"
            );
        }
        ensure!(
            t["attn_logit_softcapping"].is_null(),
            "text_config.attn_logit_softcapping is not supported"
        );
        let layers = u("num_hidden_layers")?;
        let types = t["layer_types"]
            .as_array()
            .context("text_config.layer_types")?;
        let thetas = t["layer_rope_theta"]
            .as_array()
            .context("text_config.layer_rope_theta")?;
        ensure!(
            types.len() == layers && thetas.len() == layers,
            "text_config: layer_types / layer_rope_theta lengths"
        );
        let mut sliding = Vec::with_capacity(layers);
        let mut theta = None;
        for (i, (ty, th)) in types.iter().zip(thetas).enumerate() {
            let th = th.as_f64().context("layer_rope_theta: not a number")?;
            match ty.as_str() {
                Some("sliding_attention") => {
                    ensure!(th > 0.0, "layer {i}: sliding without RoPE");
                    ensure!(
                        theta.is_none_or(|t| t == th),
                        "layer {i}: RoPE base {th} differs from the other layers'"
                    );
                    theta = Some(th);
                    sliding.push(true);
                }
                Some("full_attention") => {
                    ensure!(
                        th == 0.0,
                        "layer {i}: global layer with RoPE (theta {th}) is not supported"
                    );
                    sliding.push(false);
                }
                _ => bail!("layer {i}: unknown layer type {ty}"),
            }
        }
        let eos = |v: &Value| -> Vec<i32> {
            match v {
                Value::Array(a) => a
                    .iter()
                    .filter_map(Value::as_i64)
                    .map(|x| x as i32)
                    .collect(),
                Value::Number(n) => n.as_i64().map(|x| vec![x as i32]).unwrap_or_default(),
                _ => Vec::new(),
            }
        };
        ensure!(
            t["final_logit_softcapping"]
                .as_f64()
                .is_some_and(|c| c > 0.0),
            "text_config.final_logit_softcapping must be positive"
        );
        let mut stop = gen_cfg.map(|g| eos(&g["eos_token_id"])).unwrap_or_default();
        if stop.is_empty() {
            stop = eos(&t["eos_token_id"]);
        }
        Ok(Self {
            layers,
            vocab: u("vocab_size")?,
            eps: fl("rms_norm_eps")? as f32,
            post_eps: fl("post_norm_eps")? as f32,
            q_scale: fl("qk_scale_factor")? as f32,
            output_multiplier: fl("output_multiplier")? as f32,
            softcap: fl("final_logit_softcapping")? as f32,
            window: u("sliding_window")?,
            max_positions: u("max_position_embeddings")?,
            sliding,
            theta: theta.unwrap_or(0.0),
            bos: t["bos_token_id"].as_i64().unwrap_or(200000) as i32,
            stop,
            image_token: c["image_token_id"].as_i64().unwrap_or(-1) as i32,
        })
    }
}

// ---- tensor names, coverage and the plan ----------------------------------------------------------------------

pub const PREFIX: &str = "model.language_model.";

/// Projections of a text layer, their output rows and inputs.
pub fn layer_linears(i: usize) -> [(String, usize, usize); 8] {
    let p = format!("{PREFIX}layers.{i}.");
    [
        (format!("{p}self_attn.q_proj"), QH * HD, D),
        (format!("{p}self_attn.k_proj"), KVH * HD, D),
        (format!("{p}self_attn.v_proj"), KVH * HD, D),
        (format!("{p}self_attn.gate_proj"), QH * HD, D),
        (format!("{p}self_attn.o_proj"), D, QH * HD),
        (format!("{p}mlp.gate_proj"), FF, D),
        (format!("{p}mlp.up_proj"), FF, D),
        (format!("{p}mlp.down_proj"), D, FF),
    ]
}

pub const NORMS: [&str; 4] = [
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
];

/// Every text tensor with its dtype and shape (the format the forward reads).
pub fn text_tensors(cfg: &Config) -> Vec<(String, DType, Vec<usize>)> {
    let mut v = Vec::new();
    let nv =
        |v: &mut Vec<(String, DType, Vec<usize>)>, base: &str, n: usize, k: usize, w4a4: bool| {
            v.push((format!("{base}.weight"), DType::U8, vec![n, k / 2]));
            v.push((
                format!("{base}.weight_scale"),
                DType::F8E4M3,
                vec![n, k / 16],
            ));
            // ModelOpt writes the MLP's scalars with shape [] and the others with [1].
            let s = if w4a4 { vec![] } else { vec![1] };
            v.push((format!("{base}.weight_scale_2"), DType::F32, s.clone()));
            if w4a4 {
                v.push((format!("{base}.input_scale"), DType::F32, s));
            }
        };
    nv(
        &mut v,
        &format!("{PREFIX}embed_tokens"),
        cfg.vocab,
        D,
        false,
    );
    nv(&mut v, "lm_head", cfg.vocab, D, false);
    v.push((format!("{PREFIX}norm.weight"), DType::BF16, vec![D]));
    for i in 0..cfg.layers {
        for (j, (base, n, k)) in layer_linears(i).into_iter().enumerate() {
            nv(&mut v, &base, n, k, j >= 5);
        }
        for nm in NORMS {
            v.push((
                format!("{PREFIX}layers.{i}.{nm}.weight"),
                DType::BF16,
                vec![D],
            ));
        }
    }
    v
}

/// The part of the model a checkpoint tensor belongs to.
pub fn part_of(name: &str) -> &'static str {
    if name.starts_with(PREFIX) || name.starts_with("lm_head.") {
        "text"
    } else if name.starts_with("model.vision_tower.")
        || name.starts_with("model.vision_adapter.")
        || name.starts_with("model.vision_projection.")
    {
        "vision"
    } else {
        "other"
    }
}

pub struct Coverage {
    pub total: usize,
    pub by_part: BTreeMap<&'static str, usize>,
    /// Modules per stored format (checked against the quantization config).
    pub formats: BTreeMap<Algo, usize>,
    /// Text tensors the forward expects that are missing or of another dtype / shape.
    pub bad: Vec<String>,
    /// Text tensors the forward does not read; tensors of no known part.
    pub unused: Vec<String>,
}

/// Classifies every tensor, checks every module's stored format against the quantization config (refusing an
/// unknown algorithm or a mismatch) and the text tensors against [`text_tensors`].
pub fn coverage(ck: &Checkpoint, cfg: &Config, qc: &QuantConfig) -> Result<Coverage> {
    let formats = modelopt::check_formats(ck, qc)?;
    let want = text_tensors(cfg);
    let mut bad = Vec::new();
    for (name, dt, shape) in &want {
        match ck.tensors.get(name) {
            None => bad.push(format!("{name}: missing")),
            Some(i) if i.dtype != *dt || i.shape != *shape => bad.push(format!(
                "{name}: {:?} {:?}, expected {dt:?} {shape:?}",
                i.dtype, i.shape
            )),
            _ => {}
        }
    }
    let names: std::collections::HashSet<&str> = want.iter().map(|w| w.0.as_str()).collect();
    let mut by_part = BTreeMap::new();
    let mut unused = Vec::new();
    for name in ck.tensors.keys() {
        let p = part_of(name);
        *by_part.entry(p).or_insert(0) += 1;
        if (p == "text" && !names.contains(name.as_str())) || p == "other" {
            unused.push(name.clone());
        }
    }
    unused.sort();
    bad.sort();
    Ok(Coverage {
        total: ck.tensors.len(),
        by_part,
        formats,
        bad,
        unused,
    })
}

/// Device bytes of the text model by part, and of the KV cache.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub parts: Vec<(&'static str, usize)>,
    /// KV bytes per position of the global layers; per slot of the sliding layers' rings.
    pub global_kv_per_pos: usize,
    pub sliding_kv_per_slot: usize,
    pub sliding_layers: usize,
}

impl Plan {
    pub fn new(cfg: &Config) -> Self {
        let nv = |n: usize, k: usize| n * k / 2 + n * k / 16;
        let attn = nv(QKVG, D) + nv(D, QH * HD);
        let mlp = nv(2 * FF, D) + nv(D, FF);
        let parts = vec![
            ("embedding", nv(cfg.vocab, D)),
            ("attention", cfg.layers * attn),
            ("mlp", cfg.layers * mlp),
            ("head", nv(cfg.vocab, D)),
            ("norms", (cfg.layers * 4 + 1) * D * 4),
        ];
        let sl = cfg.sliding.iter().filter(|&&s| s).count();
        let row = mk::KV_ROW * 2;
        Self {
            parts,
            global_kv_per_pos: (cfg.layers - sl) * row,
            sliding_kv_per_slot: sl * row,
            sliding_layers: sl,
        }
    }

    pub fn weights(&self) -> usize {
        self.parts.iter().map(|p| p.1).sum()
    }
}

// ---- CPU dequantization (checks) ------------------------------------------------------------------------------

/// E4M3 (fn) value of a code.
pub fn e4m3_value(b: u8) -> f32 {
    mk::reference::e4m3_value(b)
}

/// Value (row r, column i) of an NVFP4 matrix with `k` inputs as stored: codes [n, k / 2] (the even element in
/// the low nibble), E4M3 scales [n, k / 16]: e2m1 x e4m3 x ws2 (FP32; the first product is exact).
pub fn nvfp4_value(codes: &[u8], scales: &[u8], ws2: f32, k: usize, r: usize, i: usize) -> f32 {
    let b = codes[r * k / 2 + i / 2];
    let c = if i.is_multiple_of(2) { b & 15 } else { b >> 4 };
    mk::reference::e2m1_value(c) * e4m3_value(scales[r * k / 16 + i / 16]) * ws2
}

/// Value (row r, column i) of an MXFP8 matrix: E4M3 codes [n, k], UE8M0 scales [n, k / 32] (ModelOpt's
/// `weight_scale_inv`): e4m3 x 2^(byte - 127).
pub fn mxfp8_value(codes: &[u8], scales: &[u8], k: usize, r: usize, i: usize) -> f32 {
    let e = scales[r * k / 32 + i / 32];
    let s = if e == 0 {
        2f32.powi(-127)
    } else {
        f32::from_bits((e as u32) << 23)
    };
    e4m3_value(codes[r * k + i]) * s
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

// ---- weights on the device ------------------------------------------------------------------------------------

pub use mk::Nvfp4;

/// One block's weights.
pub struct Layer {
    pub sliding: bool,
    /// [q | k | v | gate] rows [QKVG, D].
    pub qkvg: Nvfp4,
    pub o: Nvfp4,
    /// [gate | up] rows [2 FF, D].
    pub gu: Nvfp4,
    pub down: Nvfp4,
    /// The calibrated static input scales of the MLP pair and of down_proj.
    pub gu_in: f32,
    pub down_in: f32,
    /// FP32 gains 1 + w: input, post-attention, pre-feedforward, post-feedforward.
    pub norms: [u64; 4],
}

/// A device matrix with a label and the checkpoint matrices it stacks (base name, rows).
pub type StackedMatrix = (String, Nvfp4, Vec<(String, usize)>);

pub struct Model {
    pub cfg: Config,
    pub mlp: MlpAct,
    pub embed: Nvfp4,
    pub head: Nvfp4,
    /// FP32 gain w of the final norm.
    pub final_norm: u64,
    pub layers: Vec<Layer>,
    /// A published abliteration edit applied at run time ([`overlay`]), at each sequence's scale.
    pub overlay: Option<overlay::Overlay>,
    pub device_bytes: usize,
    pub parts: Vec<(String, usize)>,
    _buffers: Vec<DeviceBuffer>,
}

/// Load options.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Load only the first N blocks (truncated models for quick checks).
    pub layers: Option<usize>,
    /// MLP activations (default: [`MlpAct::from_env`]).
    pub mlp: Option<MlpAct>,
}

struct Loader<'a> {
    ck: &'a Checkpoint,
    s: &'a Stream,
    buffers: Vec<DeviceBuffer>,
    parts: Vec<(String, usize)>,
    host: Vec<u8>,
}

impl Loader<'_> {
    fn alloc(&mut self, part: &str, bytes: usize) -> Result<u64> {
        let b = DeviceBuffer::new(bytes.max(16))
            .with_context(|| format!("allocating {bytes} bytes for {part}"))?;
        let a = b.addr();
        self.buffers.push(b);
        match self.parts.iter_mut().find(|p| p.0 == part) {
            Some(p) => p.1 += bytes,
            None => self.parts.push((part.to_string(), bytes)),
        }
        Ok(a)
    }

    fn read(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<usize> {
        let info = self.ck.get(name)?;
        ensure!(
            info.dtype == dtype,
            "{name}: {:?}, expected {dtype:?}",
            info.dtype
        );
        ensure!(
            info.shape.iter().product::<usize>() == shape.iter().product::<usize>(),
            "{name}: shape {:?}, expected {shape:?}",
            info.shape
        );
        let n = info.bytes as usize;
        if self.host.len() < n {
            self.host.resize(n, 0);
        }
        crate::fileio::read_exact_at(
            &self.ck.files[info.file].file,
            &mut self.host[..n],
            info.offset,
        )
        .with_context(|| format!("reading {name}"))?;
        Ok(n)
    }

    fn scalar(&mut self, name: &str) -> Result<f32> {
        self.read(name, DType::F32, &[1])?;
        let v = f32::from_le_bytes(self.host[..4].try_into().unwrap());
        ensure!(v.is_finite() && v > 0.0, "{name} = {v}");
        Ok(v)
    }

    /// NVFP4 matrices of the same input (and the same global scale) stacked row-wise.
    fn nvfp4(&mut self, part: &str, bases: &[(&str, usize)], k: usize) -> Result<Nvfp4> {
        let rows: usize = bases.iter().map(|b| b.1).sum();
        let ws2 = self.scalar(&format!("{}.weight_scale_2", bases[0].0))?;
        for (b, _) in &bases[1..] {
            let other = self.scalar(&format!("{b}.weight_scale_2"))?;
            ensure!(
                other.to_bits() == ws2.to_bits(),
                "{b}: weight_scale_2 {other} differs from {}'s {ws2}: cannot stack",
                bases[0].0
            );
        }
        let codes = self.alloc(part, rows * k / 2)?;
        let scales = self.alloc(part, rows * k / 16)?;
        let mut r0 = 0;
        for &(b, n) in bases {
            let len = self.read(&format!("{b}.weight"), DType::U8, &[n, k / 2])?;
            self.s
                .upload_to(codes + (r0 * k / 2) as u64, &self.host[..len])?;
            let len = self.read(&format!("{b}.weight_scale"), DType::F8E4M3, &[n, k / 16])?;
            self.s
                .upload_to(scales + (r0 * k / 16) as u64, &self.host[..len])?;
            // The uploads read the host buffer asynchronously; it is reused next.
            self.s.synchronize()?;
            r0 += n;
        }
        Ok(Nvfp4 {
            codes,
            scales,
            ws2,
            n: rows,
            k,
        })
    }

    /// A BF16 tensor as stored (dtype and element count checked).
    fn bf16(&mut self, part: &str, name: &str, shape: &[usize]) -> Result<u64> {
        let len = self.read(name, DType::BF16, shape)?;
        let a = self.alloc(part, len)?;
        self.s.upload_to(a, &self.host[..len])?;
        self.s.synchronize()?;
        Ok(a)
    }

    /// A norm's FP32 gain: w + offset.
    fn gain(&mut self, part: &str, name: &str, offset: f32) -> Result<u64> {
        let len = self.read(name, DType::BF16, &[D])?;
        let v: Vec<f32> = self.host[..len]
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) + offset)
            .collect();
        let a = self.alloc(part, D * 4)?;
        self.s.upload_to(a, &v)?;
        self.s.synchronize()?;
        Ok(a)
    }
}

impl Model {
    pub fn load(dir: &Path, s: &Stream, opts: &LoadOptions) -> Result<Self> {
        let cfg = Config::load(dir)?;
        let qc = QuantConfig::read(dir)?;
        let ck = Checkpoint::open(dir)?;
        let cov = coverage(&ck, &cfg, &qc)?;
        ensure!(cov.bad.is_empty(), "text tensors: {}", cov.bad.join("; "));
        let mlp = match opts.mlp {
            Some(m) => m,
            None => MlpAct::from_env()?,
        };
        let n_layers = opts.layers.unwrap_or(cfg.layers).min(cfg.layers);
        let mut ld = Loader {
            ck: &ck,
            s,
            buffers: Vec::new(),
            parts: Vec::new(),
            host: Vec::new(),
        };
        let embed = ld.nvfp4(
            "embedding",
            &[(&format!("{PREFIX}embed_tokens"), cfg.vocab)],
            D,
        )?;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let l = layer_linears(i);
            let b = |j: usize| (l[j].0.as_str(), l[j].1);
            let qkvg = ld.nvfp4("attention", &[b(0), b(1), b(2), b(3)], D)?;
            let o = ld.nvfp4("attention", &[b(4)], QH * HD)?;
            let gu = ld.nvfp4("mlp", &[b(5), b(6)], D)?;
            let down = ld.nvfp4("mlp", &[b(7)], FF)?;
            let gu_in = ld.scalar(&format!("{}.input_scale", l[5].0))?;
            let up_in = ld.scalar(&format!("{}.input_scale", l[6].0))?;
            ensure!(
                gu_in.to_bits() == up_in.to_bits(),
                "layer {i}: gate and up input scales differ ({gu_in}, {up_in})"
            );
            let down_in = ld.scalar(&format!("{}.input_scale", l[7].0))?;
            let mut norms = [0u64; 4];
            for (j, nm) in NORMS.iter().enumerate() {
                norms[j] = ld.gain("norms", &format!("{PREFIX}layers.{i}.{nm}.weight"), 1.0)?;
            }
            layers.push(Layer {
                sliding: cfg.sliding[i],
                qkvg,
                o,
                gu,
                down,
                gu_in,
                down_in,
                norms,
            });
            if (i + 1) % 13 == 0 {
                eprint!("\rloaded {} / {n_layers} layers", i + 1);
            }
        }
        eprintln!();
        let final_norm = ld.gain("norms", &format!("{PREFIX}norm.weight"), 0.0)?;
        let head = ld.nvfp4("head", &[("lm_head", cfg.vocab)], D)?;
        let device_bytes = ld.parts.iter().map(|p| p.1).sum();
        let (parts, buffers) = (ld.parts, ld.buffers);
        Ok(Self {
            cfg,
            mlp,
            embed,
            head,
            final_norm,
            layers,
            overlay: None,
            device_bytes,
            parts,
            _buffers: buffers,
        })
    }

    /// The fused device matrices with the checkpoint tensors they hold (for byte checks): (label, matrix,
    /// parts as (base name, rows)).
    pub fn matrices(&self) -> Vec<StackedMatrix> {
        let mut v = vec![(
            "embedding".to_string(),
            self.embed,
            vec![(format!("{PREFIX}embed_tokens"), self.cfg.vocab)],
        )];
        for (i, l) in self.layers.iter().enumerate() {
            let ll = layer_linears(i);
            let p = |js: &[usize]| {
                js.iter()
                    .map(|&j| (ll[j].0.clone(), ll[j].1))
                    .collect::<Vec<_>>()
            };
            v.push((format!("layer {i} qkvg"), l.qkvg, p(&[0, 1, 2, 3])));
            v.push((format!("layer {i} o"), l.o, p(&[4])));
            v.push((format!("layer {i} gate_up"), l.gu, p(&[5, 6])));
            v.push((format!("layer {i} down"), l.down, p(&[7])));
        }
        v.push((
            "head".to_string(),
            self.head,
            vec![("lm_head".to_string(), self.cfg.vocab)],
        ));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_and_mxfp8_values() {
        // Row 1 of a [2, 32] NVFP4 matrix: byte j holds element 2j (low nibble) and 2j + 1 (high nibble).
        let mut codes = vec![0u8; 32];
        codes[16] = 0x92; // elements 0 (code 2 = 1.0) and 1 (code 9 = -0.5)
        codes[31] = 0x7f; // elements 30 (code 15 = -6) and 31 (code 7 = 6)
        let scales = [0u8, 0, 0x38, 0x40]; // row 1: E4M3 1.0 for elements 0..15, 2.0 for 16..31
        assert_eq!(nvfp4_value(&codes, &scales, 0.5, 32, 1, 0), 0.5);
        assert_eq!(nvfp4_value(&codes, &scales, 0.5, 32, 1, 1), -0.25);
        assert_eq!(nvfp4_value(&codes, &scales, 0.5, 32, 1, 30), -6.0);
        assert_eq!(nvfp4_value(&codes, &scales, 0.5, 32, 1, 31), 6.0);
        // MXFP8 [1, 64]: two scales, 2^(115 - 127) and 2^(117 - 127).
        let mut c = vec![0u8; 64];
        c[0] = 0x38; // 1.0
        c[40] = 0xc4; // -3.0
        let s = [115u8, 117];
        assert_eq!(mxfp8_value(&c, &s, 64, 0, 0), 2f32.powi(-12));
        assert_eq!(mxfp8_value(&c, &s, 64, 0, 40), -3.0 * 2f32.powi(-10));
        assert_eq!(e4m3_value(0x7e), 448.0);
        assert_eq!(e4m3_value(0x01), 2f32.powi(-9));
    }

    #[test]
    fn mlp_switch() {
        assert_eq!(MlpAct::parse("static").unwrap(), MlpAct::Static);
        assert_eq!(MlpAct::parse("b").unwrap(), MlpAct::Dynamic);
        assert_eq!(MlpAct::parse("bf16").unwrap(), MlpAct::Bf16);
        assert!(MlpAct::parse("fp8").is_err());
    }

    #[test]
    fn config_layers() {
        let types: Vec<&str> = (0..8)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let thetas: Vec<f64> = (0..8).map(|i| if i % 4 == 3 { 0.0 } else { 5e5 }).collect();
        let c = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "image_token_id": 200092,
            "text_config": {
                "hidden_size": 6656, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
                "intermediate_size": 19968, "hidden_activation": "silu", "num_hidden_layers": 8,
                "layer_types": types, "layer_rope_theta": thetas, "vocab_size": 202048, "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0, "sliding_window": 2048, "max_position_embeddings": 1048576,
                "eos_token_id": 200001, "rope_parameters": {"rope_type": "default", "rope_theta": 5e5}
            }
        });
        let g = serde_json::json!({"eos_token_id": [200001, 200008]});
        let cfg = Config::from_json(&c, Some(&g)).unwrap();
        assert_eq!(
            cfg.sliding,
            [true, true, true, false, true, true, true, false]
        );
        assert_eq!((cfg.theta, cfg.stop.clone()), (5e5, vec![200001, 200008]));
        let mut bad = c.clone();
        bad["text_config"]["layer_rope_theta"][3] = serde_json::json!(1e4);
        assert!(
            Config::from_json(&bad, None).is_err(),
            "RoPE on a global layer is refused"
        );
        let mut bad = c;
        bad["text_config"]["num_key_value_heads"] = serde_json::json!(8);
        assert!(
            Config::from_json(&bad, None).is_err(),
            "other shapes are refused"
        );
        let plan = Plan::new(&cfg);
        assert_eq!(plan.sliding_layers, 6);
        assert_eq!(plan.global_kv_per_pos, 2 * 1024);
    }
}
