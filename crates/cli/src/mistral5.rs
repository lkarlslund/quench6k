//! Commands for Mistral 5 Nano (the consolidated NemoChonk checkpoint).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use quench6k_cuda::kernels as k;
use quench6k_engine::checkpoint::Checkpoint;
use quench6k_engine::hy4::policy::DraftPolicy;
use quench6k_engine::mistral5::forward::{MAX_DRAFTS, MAX_VERIFY, State, TOP_K, Workspace};
use quench6k_engine::mistral5::vision::{self as m5v, ImageRows, Vision};
use quench6k_engine::mistral5::{self as m5e, Config, Model};
use quench6k_engine::oracle::Distributions;

#[derive(Subcommand)]
pub enum Mistral5Cmd {
    /// Tensor coverage and device memory by part (from params.json and the safetensors headers; no GPU).
    Plan {
        #[arg(long)]
        model: PathBuf,
        /// Device memory in GiB.
        #[arg(long, default_value_t = 95.0)]
        device_gib: f64,
        /// Context per sequence.
        #[arg(long, default_value_t = 131072)]
        ctx: usize,
    },
    /// Writes load-time weight conversions for checking against tools/ref (no GPU for MXFP8): the MXFP8
    /// projections `--mxfp8` as BF16 bits ([n, k] u16, `<name>.bf16`), and with `--mxfp4 <layer>:<expert>` the
    /// expert's w1/w2 decoded on the GPU and on the CPU (`<name>.f32`; the two are compared here).
    CheckWeights {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, num_args = 0..)]
        mxfp8: Vec<String>,
        #[arg(long)]
        mxfp4: Option<String>,
    },
    /// Teacher-forced distributions of fixtures' sequences (oracle.distributions/1).
    Score {
        #[arg(long)]
        model: PathBuf,
        /// Fixture directories with sequence.json.
        #[arg(long, num_args = 1..)]
        fixture: Vec<PathBuf>,
        /// Output directory: writes <fixture><suffix>.{json,bin}.
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "", allow_hyphen_values = true)]
        suffix: String,
        #[arg(long, default_value_t = 512)]
        chunk: usize,
        /// Score only the first N tokens.
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Stream dumps after every block (streams-NN.f32, F32 [T, 3 * D]) under <dir>/<fixture>.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Score each fixture this many times in the process and check that every run is bit-identical.
        #[arg(long, default_value_t = 1)]
        repeat: usize,
        /// Take image embeddings from <dir>/<fixture>/image-embeds.npy (FP32 [rows, D]) instead of the
        /// vision encoder (for comparisons).
        #[arg(long)]
        image_embeds: Option<PathBuf>,
        /// Also score the MTP layer's first step (teacher-forced: position p reads token p + 1 and the trunk's
        /// hidden state at p, scored against token p + 2): <fixture><suffix>-mtp1.{json,bin}.
        #[arg(long)]
        mtp: bool,
        /// Write the trunk's final normed hidden states (FP32 [T, D], raw) to <out>/<fixture><suffix>-h.f32.
        #[arg(long)]
        dump_h: bool,
        /// Abliteration edit file (or a directory with abliteration_edit.safetensors) applied as an overlay to
        /// every sequence (QUENCH6K_ADAPTER_SCALE: another scale, e.g. 0 for the base model with it loaded).
        #[arg(long)]
        adapter: Option<PathBuf>,
    },
    /// Image embeddings of the vision encoder: from a fixture's preprocessed `image-N.npy`, or from image
    /// files preprocessed here (written as `image-N.npy` to `--out`). Writes `vision-embeds.npy` and, with
    /// `--layers`, every layer's activations to `--out`.
    Vision {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        fixture: Option<PathBuf>,
        #[arg(long, num_args = 1..)]
        image: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        /// Only preprocess `--image` files (no GPU).
        #[arg(long)]
        preprocess_only: bool,
        #[arg(long)]
        layers: bool,
        /// Encode this many times and check that every run is bit-identical.
        #[arg(long, default_value_t = 1)]
        repeat: usize,
    },
    /// Greedy generation from token ids (decode the ids with the tokenizer outside); a fixture's images are
    /// encoded and spliced in.
    Generate {
        #[arg(long)]
        model: PathBuf,
        /// Prompt ids, comma-separated.
        #[arg(long, value_delimiter = ',')]
        ids: Vec<i32>,
        /// Or prompt ids from a file (separated by commas or white space): long prompts.
        #[arg(long)]
        ids_file: Option<PathBuf>,
        /// Or a fixture: its sequence.json prompt (the first prompt_len tokens).
        #[arg(long)]
        fixture: Option<PathBuf>,
        #[arg(long, default_value_t = 256)]
        n: usize,
        #[arg(long, default_value_t = 512)]
        chunk: usize,
        /// Stop ids (default: 2, the end of sequence).
        #[arg(long, value_delimiter = ',', default_values_t = [2])]
        stop: Vec<i32>,
        /// Write {"prompt": [...], "completion": [...]} here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Speculative decoding with this many MTP drafts per step (0: plain decode); greedy output is the same.
        #[arg(long, default_value_t = 0)]
        mtp: usize,
        /// Abliteration edit file (or a directory with abliteration_edit.safetensors) applied as an overlay to
        /// every sequence (QUENCH6K_ADAPTER_SCALE: another scale, e.g. 0 for the base model with it loaded).
        #[arg(long)]
        adapter: Option<PathBuf>,
    },
    /// Batched decoding check: each prompt decoded alone, then all of them together in batched steps (from the
    /// same prefills, up to 8 prompts); every sequence's tokens and state checksums must be the same.
    BatchCheck {
        #[arg(long)]
        model: PathBuf,
        /// Fixtures (their sequence.json prompt, images included).
        #[arg(long, num_args = 0..)]
        fixture: Vec<PathBuf>,
        /// Prompt id files (commas or white space).
        #[arg(long, num_args = 0..)]
        ids_file: Vec<PathBuf>,
        #[arg(long, default_value_t = 64)]
        n: usize,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
        #[arg(long, value_delimiter = ',', default_values_t = [2])]
        stop: Vec<i32>,
        /// MTP drafts per step (0: plain batched steps).
        #[arg(long, default_value_t = 2)]
        mtp: usize,
        /// Draft another token only while the product of the drafts' stated probabilities is at least this.
        #[arg(long, default_value_t = 0.7)]
        stop_conf: f32,
        /// Also run the batch with only the first k prompts for each k listed (the first prompt with 0 .. k - 1
        /// others).
        #[arg(long, value_delimiter = ',')]
        sizes: Vec<usize>,
        /// Abliteration edit file (or a directory with abliteration_edit.safetensors) applied as an overlay to
        /// the odd-numbered sequences (the even ones decode the base model in the same batches).
        #[arg(long)]
        adapter: Option<PathBuf>,
    },
    /// Speculative decoding check: per prompt, plain greedy decode and MTP decode at each width from one prefill;
    /// the tokens must be identical. Prints acceptance and decode speed.
    MtpCheck {
        #[arg(long)]
        model: PathBuf,
        /// Fixtures (their sequence.json prompt, images included).
        #[arg(long, num_args = 0..)]
        fixture: Vec<PathBuf>,
        /// Prompt id files (commas or white space).
        #[arg(long, num_args = 0..)]
        ids_file: Vec<PathBuf>,
        #[arg(long, default_value_t = 128)]
        n: usize,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
        #[arg(long, value_delimiter = ',', default_values_t = [2])]
        stop: Vec<i32>,
        #[arg(long, value_delimiter = ',', default_values_t = [1, 2, 3])]
        widths: Vec<usize>,
        /// Decode each configuration this many times (the last is timed: the first captures the graphs).
        #[arg(long, default_value_t = 2)]
        reps: usize,
        /// Sampled decoding at this temperature (0: greedy): each position's token from a uniform of (seed,
        /// position) on the host, drafts accepted while equal to it. Timings then include the host sampling.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Draft another token only while the product of the drafts' stated probabilities is at least this.
        /// Defaults to 0 for fixed widths and 0.7 with --adaptive.
        #[arg(long)]
        stop_conf: Option<f32>,
        /// Use the service's single-request policy to skip drafts and choose how many to verify.
        #[arg(long)]
        adaptive: bool,
        /// Heads to draft with at each width, in turn: `draft` (the draft head QUENCH6K_M5_DRAFT_HEAD and
        /// QUENCH6K_M5_DRAFT_VOCAB set up; `draftN` the Nth when it lists several) and `full` (the model's head).
        #[arg(long, value_delimiter = ',', default_values_t = [String::from("draft")])]
        heads: Vec<String>,
        /// Write each prompt's plain completion (token ids, JSON) to DIR/NAME.json.
        #[arg(long)]
        save: Option<PathBuf>,
        /// Abliteration edit file (or a directory with abliteration_edit.safetensors) applied as an overlay to
        /// every sequence (QUENCH6K_ADAPTER_SCALE: another scale, e.g. 0 for the base model with it loaded).
        #[arg(long)]
        adapter: Option<PathBuf>,
    },
}


pub fn run(cmd: Mistral5Cmd) -> Result<()> {
    match cmd {
        Mistral5Cmd::Plan { model, device_gib, ctx } => plan(&model, device_gib, ctx),
        Mistral5Cmd::CheckWeights { model, out, mxfp8, mxfp4 } => check_weights(&model, &out, &mxfp8, mxfp4.as_deref()),
        Mistral5Cmd::Score { model, fixture, out, suffix, chunk, limit, dump, repeat, image_embeds, mtp, dump_h, adapter } => {
            ensure!(repeat > 0 && !fixture.is_empty(), "score needs at least one fixture and a positive repeat count");
            let (m, s) = load_with(&model, adapter.as_deref())?;
            let vision = if image_embeds.is_none() && fixture.iter().any(|f| f.join("image-0.npy").exists()) { Some(Vision::load(&model, &s)?) } else { None };
            for f in &fixture {
                let name = f.file_name().context("fixture name")?.to_string_lossy().to_string();
                let path = out.join(format!("{name}{suffix}"));
                let first = score(&m, vision.as_ref(), image_embeds.as_deref(), &s, f, &path, chunk, limit, dump.as_deref(), mtp, dump_h)?;
                for r in 1..repeat {
                    let again = score(&m, vision.as_ref(), image_embeds.as_deref(), &s, f, &out.join(format!("{name}{suffix}-repeat")), chunk, limit, None, mtp, false)?;
                    ensure!(first.len() == again.len(), "{name}: repeat {r}: missing scores");
                    for (a, b) in first.iter().zip(&again) {
                        check_repeat(a, b).with_context(|| format!("{name}: repeat {r}, {}", a.meta.extra["mode"]))?;
                    }
                    println!("{name}: repeat {r}: identical");
                }
            }
            Ok(())
        }
        Mistral5Cmd::BatchCheck { model, fixture, ids_file, n, chunk, stop, mtp, stop_conf, sizes, adapter } => {
            let prompts = prompt_list(&fixture, &ids_file)?;
            ensure!((1..=8).contains(&prompts.len()), "1 to 8 prompts");
            ensure!(mtp <= MAX_DRAFTS, "--mtp {mtp}: at most {MAX_DRAFTS} drafts");
            let (m, s) = load_with(&model, adapter.as_deref())?;
            let mut all = true;
            let mut sizes = sizes;
            if sizes.is_empty() {
                sizes.push(prompts.len());
            }
            for k in sizes {
                ensure!((1..=prompts.len()).contains(&k), "batch size {k} of {} prompts", prompts.len());
                all &= batch_check(&m, &s, &model, &prompts[..k], n, chunk, &stop, mtp, stop_conf)?;
            }
            println!("{}", if all { "batch-check: all identical" } else { "batch-check: DIFFERENCES" });
            ensure!(all, "batched steps changed the output");
            Ok(())
        }
        Mistral5Cmd::MtpCheck { model, fixture, ids_file, n, chunk, stop, widths, reps, temperature, seed, stop_conf, adaptive, heads, save, adapter } => {
            let stop_conf = stop_conf.unwrap_or(if adaptive { STOP_CONF } else { 0.0 });
            let prompts = prompt_list(&fixture, &ids_file)?;
            ensure!(widths.iter().all(|&w| (1..=MAX_DRAFTS).contains(&w)), "widths 1 to {MAX_DRAFTS}");
            let (m, s) = load_with(&model, adapter.as_deref())?;
            for h in &heads {
                ensure!(h == "full" || head_index(h).is_some_and(|i| i < m.draft.len()), "--heads {h}: draft, draft0 .. draft{}, or full", m.draft.len().saturating_sub(1));
            }
            for (i, d) in m.draft.iter().enumerate() {
                println!("draft{i}: {} rows, {:?}", d.rows, d.format);
            }
            let sample = (temperature > 0.0).then_some((temperature, seed));
            let same = mtp_check(&m, &s, &model, &prompts, n, chunk, &stop, &widths, reps, sample, stop_conf, adaptive, &heads, save.as_deref())?;
            println!("{}", if same { "mtp-check: all identical" } else { "mtp-check: DIFFERENCES" });
            ensure!(same, "speculative decoding changed the output");
            Ok(())
        }
        Mistral5Cmd::Vision { model, fixture, image, out, preprocess_only, layers, repeat } => {

            vision(model.as_deref(), fixture.as_deref(), &image, &out, preprocess_only, layers, repeat)
        }
        Mistral5Cmd::Generate { model, ids, ids_file, fixture, n, chunk, stop, out, mtp, adapter } => {
            let prompt = match (&fixture, ids_file) {
                (Some(f), _) => {
                    let (tokens, pl) = sequence(f)?;
                    tokens[..pl].to_vec()
                }
                (None, Some(p)) => std::fs::read_to_string(&p)?
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|w| !w.is_empty())
                    .map(|w| w.parse::<i32>())
                    .collect::<Result<Vec<_>, _>>()?,
                (None, None) => ids,
            };
            ensure!(!prompt.is_empty(), "no prompt ids");
            let (m, s) = load_with(&model, adapter.as_deref())?;
            let images = match &fixture {
                Some(f) => m5v::fixture_images(f)?,
                None => Vec::new(),
            };
            let emb = if images.is_empty() { None } else { Some(Vision::load(&model, &s)?.encode(&s, &images, None)?) };
            generate(&m, &s, &prompt, emb, n, chunk, &stop, out.as_deref(), mtp)
        }
    }
}

/// [`load`], then the abliteration edit `adapter` as the model's overlay.
pub(crate) fn load_with(dir: &Path, adapter: Option<&Path>) -> Result<(Model, quench6k_cuda::Stream)> {
    let (mut m, s) = load(dir)?;
    if let Some(a) = adapter {
        attach_overlay(&mut m, a, &s)?;
    }
    Ok((m, s))
}

/// Loads the abliteration edit `path` as `m`'s overlay.
pub(crate) fn attach_overlay(m: &mut Model, path: &Path, s: &quench6k_cuda::Stream) -> Result<()> {
    let o = m5e::overlay::Overlay::load(path, m, s)?;
    println!("adapter {}: projection overlay on blocks {:?}", path.display(), o.block_indices());
    m.overlay = Some(o);
    Ok(())
}

/// The overlay scale of the commands' sequences: 1 with an overlay loaded (QUENCH6K_ADAPTER_SCALE: another
/// scale, e.g. 0 for the base model with it loaded), else 0.
fn overlay_scale(m: &Model) -> f32 {
    let set = std::env::var("QUENCH6K_ADAPTER_SCALE").ok().and_then(|v| v.parse().ok());
    if m.overlay.is_some() { set.unwrap_or(1.0) } else { 0.0 }
}

pub(crate) fn load(dir: &Path) -> Result<(Model, quench6k_cuda::Stream)> {
    quench6k_cuda::set_device(0)?;
    let s = quench6k_cuda::Stream::new()?;
    let m = Model::load(dir, &s)?;
    for (part, bytes) in &m.parts {
        eprintln!("  {part:18} {:8.2} GiB", *bytes as f64 / (1u64 << 30) as f64);
    }
    Ok((m, s))
}

fn gib(b: usize) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn plan(dir: &Path, device_gib: f64, ctx: usize) -> Result<()> {
    let cfg = Config::load(dir)?;
    let ck = Checkpoint::open(dir)?;
    m5e::check_index(dir, &ck)?;
    let cov = m5e::coverage(&ck, &cfg);
    println!("{} tensors: {:?}", cov.total, cov.by_part);
    println!(
        "text: {} expected tensors, {} missing, {} unused, {} of no known part",
        m5e::text_tensors(&cfg).len(),
        cov.missing.len(),
        cov.unused.len(),
        cov.unknown.len()
    );
    for n in cov.missing.iter().chain(&cov.unused).chain(&cov.unknown).take(10) {
        println!("  {n}");
    }
    let nb = |m: m5e::MixerKind, f: Option<m5e::FfnKind>| cfg.blocks.iter().filter(|b| b.mixer == m && b.ffn == f).count();
    use m5e::{FfnKind as F, MixerKind as M};
    println!(
        "{} blocks: GDP+MoE {}, GDP {}, GDP+dense {}, DSA+MoE {}, DSA {}",
        cfg.blocks.len(),
        nb(M::Gdp, Some(F::Moe)),
        nb(M::Gdp, None),
        nb(M::Gdp, Some(F::Dense)),
        nb(M::Dsa, Some(F::Moe)),
        nb(M::Dsa, None)
    );
    let (_, parts) = m5e::weight_plan(dir)?;
    let mut total = 0;
    println!("weights on the device:");
    for (p, b) in &parts {
        println!("  {p:18} {:8.2} GiB", gib(*b));
        total += b;
    }
    println!("  {:18} {:8.2} GiB", "total", gib(total));
    let (fixed, per_tok) = m5e::state_bytes(&cfg);
    println!(
        "per sequence: {:.1} MiB fixed (GDP states) + {} bytes per token (FP8 KV + indexer keys): {:.2} GiB at {ctx}",
        fixed as f64 / (1 << 20) as f64,
        per_tok,
        gib(fixed + per_tok * ctx)
    );
    let free = device_gib * (1u64 << 30) as f64 - total as f64 - 4.0 * (1u64 << 30) as f64;
    println!(
        "with {device_gib} GiB and 4 GiB of workspace: {:.1} sequences of {ctx} tokens",
        free / (fixed + per_tok * ctx) as f64
    );
    Ok(())
}

fn check_weights(dir: &Path, out: &Path, mx8: &[String], mx4: Option<&str>) -> Result<()> {
    let ck = Checkpoint::open(dir)?;
    std::fs::create_dir_all(out)?;
    for base in mx8 {
        let w = ck.get(&format!("{base}.weight"))?.clone();
        let (n, kk) = (w.shape[0], w.shape[1]);
        let wb = ck.read(&format!("{base}.weight"))?;
        let wv: Vec<u16> = wb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let sb = ck.read(&format!("{base}.qscale_weight"))?;
        let sv: Vec<f32> = sb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let t0 = Instant::now();
        let q = m5e::mxfp8_weight(&wv, &sv, kk)?;
        let bytes: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{base}.bf16")), bytes)?;
        println!("{base}: [{n}, {kk}] quantized in {:.2}s", t0.elapsed().as_secs_f64());
    }
    if let Some(spec) = mx4 {
        let (layer, e) = spec.split_once(':').context("--mxfp4 layer:expert")?;
        quench6k_cuda::set_device(0)?;
        let s = quench6k_cuda::Stream::new()?;
        for (w, rows, kk) in [("w1", m5e::EH, m5e::LAT), ("w2", m5e::LAT, m5e::EH)] {
            let name = format!("layers.{layer}.experts.{e}.{w}");
            let codes = ck.read(&format!("{name}.weight"))?;
            let scales = ck.read(&format!("{name}.weight_scale"))?;
            let cpu = m5e::mxfp4_decode(&codes, &scales, kk);
            let dc = quench6k_cuda::DeviceBuffer::new(codes.len())?;
            let ds = quench6k_cuda::DeviceBuffer::new(scales.len())?;
            let dout = quench6k_cuda::DeviceBuffer::new(rows * kk * 4)?;
            s.upload(&dc, &codes)?;
            s.upload(&ds, &scales)?;
            quench6k_cuda::mistral5::mxfp4_decode(&s, dc.addr(), ds.addr(), rows, kk, dout.addr())?;
            let gpu = s.download::<f32>(dout.addr(), rows * kk)?;
            let diff = cpu.iter().zip(&gpu).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("{name}: [{rows}, {kk}] GPU vs CPU LUT decode: {diff} values differ");
            let bytes: Vec<u8> = gpu.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(out.join(format!("{name}.f32")), bytes)?;
        }
    }
    Ok(())
}

fn sequence(fixture: &Path) -> Result<(Vec<i32>, usize)> {
    #[derive(serde::Deserialize)]
    struct Sequence {
        tokens: Vec<i32>,
        prompt_len: usize,
    }
    let path = fixture.join("sequence.json");
    let Sequence { tokens, prompt_len } = serde_json::from_slice(&std::fs::read(&path).with_context(|| path.display().to_string())?)
        .with_context(|| format!("invalid {}", path.display()))?;
    ensure!((1..=tokens.len()).contains(&prompt_len), "sequence.json: prompt_len {prompt_len} for {} tokens", tokens.len());
    Ok((tokens, prompt_len))
}

fn vision(model: Option<&Path>, fixture: Option<&Path>, files: &[PathBuf], out: &Path, preprocess_only: bool, layers: bool, repeat: usize) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let images = match fixture {
        Some(f) => m5v::fixture_images(f)?,
        None => {
            let mut v = Vec::new();
            for (i, p) in files.iter().enumerate() {
                let px = m5e::image::preprocess(&std::fs::read(p).with_context(|| p.display().to_string())?)?;
                m5v::write_npy(&out.join(format!("image-{i}.npy")), &px.data, &[3, px.height(), px.width()])?;
                println!("{}: {} x {} tokens, {} x {} px", p.display(), px.cols, px.rows, px.width(), px.height());
                v.push(px);
            }
            v
        }
    };
    ensure!(!images.is_empty(), "no images (--fixture with image-N.npy, or --image)");
    if preprocess_only {
        return Ok(());
    }
    let model = model.context("--model")?;
    quench6k_cuda::set_device(0)?;
    let s = quench6k_cuda::Stream::new()?;
    let t0 = Instant::now();
    let v = Vision::load(model, &s)?;
    eprintln!("vision: {:.2} GiB in {:.1}s", gib(v.device_bytes), t0.elapsed().as_secs_f64());
    let t1 = Instant::now();
    let e = v.encode(&s, &images, layers.then_some(out))?;
    let first = e.download(&s)?;
    println!("{} images, {} embedding rows {:?} in {:.2}s", images.len(), e.rows, e.per_image, t1.elapsed().as_secs_f64());
    m5v::write_npy(&out.join("vision-embeds.npy"), &first, &[e.rows, m5v::D])?;
    for r in 1..repeat {
        let again = v.encode(&s, &images, None)?.download(&s)?;
        let differ = first.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("repeat {r}: {differ} of {} values differ from the first run", first.len());
    }
    Ok(())
}

/// Compare every stored score, including the target even when it falls outside the top K.
fn check_repeat(a: &Distributions, b: &Distributions) -> Result<()> {
    ensure!(a.meta.positions == b.meta.positions && a.meta.top_k == b.meta.top_k, "different score dimensions");
    let k = a.meta.top_k;
    for i in 0..a.meta.positions {
        let rank = i * k..(i + 1) * k;
        ensure!(
            a.lse[i].to_bits() == b.lse[i].to_bits()
                && a.target[i].to_bits() == b.target[i].to_bits()
                && a.top_ids[rank.clone()] == b.top_ids[rank.clone()]
                && a.top_logits[rank.clone()].iter().zip(&b.top_logits[rank]).all(|(x, y)| x.to_bits() == y.to_bits()),
            "scores differ at position {i}"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn score(
    model: &Model,
    vision: Option<&Vision>,
    image_embeds: Option<&Path>,
    s: &quench6k_cuda::Stream,
    fixture: &Path,
    out: &Path,
    chunk: usize,
    limit: usize,
    dump: Option<&Path>,
    mtp: bool,
    dump_h: bool,
) -> Result<Vec<Distributions>> {
    let (mut tokens, prompt_len) = sequence(fixture)?;
    if limit > 0 {
        tokens.truncate(limit);
    }
    ensure!(tokens.len() >= 2, "{}: fewer than two tokens", fixture.display());
    let prompt_len = prompt_len.min(tokens.len());
    let vocab = model.cfg.vocab;
    ensure!(tokens.iter().all(|&x| x >= 0 && (x as usize) < vocab), "token id outside the vocabulary");
    let head_rows = 64;
    let cap = tokens.len() + 8;
    let mut ws = Workspace::new(model, chunk, head_rows, cap)?;
    if let Some(d) = dump {
        let dir = d.join(fixture.file_name().unwrap_or_default());
        if dir.exists() {
            for e in std::fs::read_dir(&dir)? {
                let p = e?.path();
                if p.extension().is_some_and(|x| x == "f32") {
                    std::fs::remove_file(p)?;
                }
            }
        }
        ws.dump = Some(dir);
    }
    let mut st = State::new(model, cap, s)?;
    st.set_overlay_scale(overlay_scale(model), s)?;
    if mtp {
        st.enable_mtp(model)?;
    }
    let images = m5v::fixture_images(fixture)?;
    if !images.is_empty() {
        let t0 = Instant::now();
        let e = match image_embeds {
            Some(d) => {
                let (shape, data) = m5v::read_npy(&d.join(fixture.file_name().unwrap_or_default()).join("image-embeds.npy"))?;
                ensure!(shape.len() == 2 && shape[1] == m5v::D, "image-embeds.npy: shape {shape:?}");
                let per_image = images.iter().map(|p| p.rows * p.cols).collect();
                m5v::Embeddings::from_host(s, &data, per_image)?
            }
            None => vision.context("fixture with images, vision encoder not loaded")?.encode(s, &images, None)?,
        };
        eprintln!("{} images: {} embedding rows in {:.2}s", images.len(), e.rows, t0.elapsed().as_secs_f64());
        st.images = Some(ImageRows::new(e, &tokens, chunk)?);
    }
    let p = tokens.len() - 1;
    let (mut lse, mut target, mut top_ids, mut top_logits) = (vec![], vec![], vec![], vec![]);
    // MTP step 1: positions 0 .. T - 2 (token p + 2 exists).
    let pm = tokens.len().saturating_sub(2);
    let mut md = (vec![], vec![], vec![], vec![]);
    let mut hidden: Vec<f32> = Vec::new();
    let t0 = Instant::now();
    let mut at = 0;
    while at < p {
        let n = chunk.min(tokens.len() - at);
        let m0 = st.mtp_pos;
        model.forward(&mut st, &ws, s, &tokens[at..at + n])?;
        if dump_h {
            hidden.extend(s.download::<f32>(ws.hf, n * model.cfg.dim)?);
        }
        if mtp {
            // The catch-up's rows m0 .. st.mtp_pos are in ws.mout.
            let rows = st.mtp_pos.min(pm).saturating_sub(m0);
            for r0 in (0..rows).step_by(head_rows) {
                let rr = head_rows.min(rows - r0);
                let q = m0 + r0;
                model.logits_at(&ws, s, ws.mout + (r0 * model.cfg.dim * 4) as u64, rr)?;
                s.upload_to(ws.targets, &tokens[q + 2..q + 2 + rr])?;
                k::row_lse(s, ws.logits, rr, vocab, vocab, ws.targets, ws.lse, ws.target)?;
                k::topk(s, ws.logits, rr, vocab, vocab, TOP_K, false, ws.top_idx, ws.top_val)?;
                md.0.extend(s.download::<f32>(ws.lse, rr)?);
                md.1.extend(s.download::<f32>(ws.target, rr)?);
                md.2.extend(s.download::<i32>(ws.top_idx, rr * TOP_K)?);
                md.3.extend(s.download::<f32>(ws.top_val, rr * TOP_K)?);
            }
        }
        let rows = n.min(p - at);
        for r0 in (0..rows).step_by(head_rows) {
            let rr = head_rows.min(rows - r0);
            model.logits(&ws, s, r0, rr)?;
            s.upload_to(ws.targets, &tokens[at + r0 + 1..at + r0 + 1 + rr])?;
            k::row_lse(s, ws.logits, rr, vocab, vocab, ws.targets, ws.lse, ws.target)?;
            k::topk(s, ws.logits, rr, vocab, vocab, TOP_K, false, ws.top_idx, ws.top_val)?;
            lse.extend(s.download::<f32>(ws.lse, rr)?);
            target.extend(s.download::<f32>(ws.target, rr)?);
            top_ids.extend(s.download::<i32>(ws.top_idx, rr * TOP_K)?);
            top_logits.extend(s.download::<f32>(ws.top_val, rr * TOP_K)?);
        }
        at += n;
        eprint!("\rscored {at}/{} ({:.0} tok/s)", tokens.len(), at as f64 / t0.elapsed().as_secs_f64());
    }
    eprintln!();
    let secs = t0.elapsed().as_secs_f64();
    let mut extra = serde_json::Map::new();
    extra.insert("mode".into(), "teacher_forced".into());
    extra.insert("chunk".into(), chunk.into());
    extra.insert("seconds".into(), ((secs * 10.0).round() / 10.0).into());
    let d = Distributions {
        meta: quench6k_engine::oracle::DistributionMeta {
            engine: "quench6k-mistral5".into(),
            format: "oracle.distributions/1".into(),
            positions: p,
            prompt_len,
            top_k: TOP_K,
            extra,
        },
        lse,
        target,
        top_ids,
        top_logits,
    };
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    d.validate(&tokens, prompt_len)?;
    d.save(out)?;
    if dump_h {
        let name = format!("{}-h.f32", out.file_name().unwrap_or_default().to_string_lossy());
        std::fs::write(out.with_file_name(name), hidden.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    let mut scores = Vec::new();
    if mtp {
        ensure!(md.0.len() == pm, "MTP step 1: {} of {pm} positions", md.0.len());
        let mut extra = d.meta.extra.clone();
        extra.insert("mode".into(), "teacher_forced_mtp".into());
        extra.insert("mtp_step".into(), 1.into());
        let dm = Distributions {
            meta: quench6k_engine::oracle::DistributionMeta { positions: pm, prompt_len: prompt_len.min(pm + 1), extra, ..d.meta.clone() },
            lse: md.0,
            target: md.1,
            top_ids: md.2,
            top_logits: md.3,
        };
        let name = format!("{}-mtp1", out.file_name().unwrap_or_default().to_string_lossy());
        if pm > 0 {
            dm.validate(&tokens[1..], dm.meta.prompt_len)?;
        }
        dm.save(&out.with_file_name(name))?;
        let top1 = (0..pm).filter(|&q| dm.top_ids[q * TOP_K] == tokens[q + 2]).count() as f64 / pm.max(1) as f64;
        let nll: f64 = dm.logprob().iter().map(|v| -v).sum::<f64>() / pm.max(1) as f64;
        let tail = (prompt_len.saturating_sub(1)..pm).collect::<Vec<_>>();
        let top1c = tail.iter().filter(|&&q| dm.top_ids[q * TOP_K] == tokens[q + 2]).count() as f64 / tail.len().max(1) as f64;
        println!("{}: MTP step 1: top-1 {top1:.3} (completion {top1c:.3}), mean NLL {nll:.4}", fixture.display());
        scores.push(dm);
    }
    let nll: f64 = d.logprob().iter().map(|v| -v).sum::<f64>() / p as f64;
    println!("{}: {p} positions in {secs:.1}s ({:.0} tok/s), mean NLL {nll:.4}", fixture.display(), tokens.len() as f64 / secs);
    scores.push(d);
    Ok(scores)
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &Model,
    s: &quench6k_cuda::Stream,
    prompt: &[i32],
    images: Option<m5v::Embeddings>,
    n: usize,
    chunk: usize,
    stop: &[i32],
    out: Option<&Path>,
    mtp: usize,
) -> Result<()> {
    let cap = prompt.len() + n + 8;
    let ws = Workspace::new(model, chunk, MAX_VERIFY, cap)?;
    let mut st = State::new(model, cap, s)?;
    st.set_overlay_scale(overlay_scale(model), s)?;
    ensure!(mtp <= MAX_DRAFTS, "--mtp {mtp}: at most {MAX_DRAFTS} drafts");
    if mtp > 0 {
        st.enable_mtp(model)?;
    }
    if let Some(e) = images {
        st.images = Some(ImageRows::new(e, prompt, chunk)?);
    }
    let t0 = Instant::now();
    let mut at = 0;
    let mut last = 0;
    while at < prompt.len() {
        let m = chunk.min(prompt.len() - at);
        model.forward(&mut st, &ws, s, &prompt[at..at + m])?;
        at += m;
        last = m - 1;
    }
    model.logits(&ws, s, last, 1)?;
    let next = model.argmax(&ws, s, 1)?[0];
    s.synchronize()?;
    let prefill = t0.elapsed().as_secs_f64();
    let mut completion = vec![next];
    if quench6k_engine::mistral5::forward::prof::on() {
        eprint!("prefill {}", quench6k_engine::mistral5::forward::prof::report());
    }
    quench6k_engine::mistral5::forward::prof::reset();
    let t1 = Instant::now();
    // Drafting stops once the drafts' stated probabilities multiply to under 0.7 (measured best at 2 drafts).
    let stats = decode_with(model, &mut st, &ws, s, &mut completion, n, stop, mtp, None, STOP_CONF, false)?;
    let decode = t1.elapsed().as_secs_f64();
    if mtp > 0 {
        eprintln!("{}", stats.line(mtp, completion.len() - 1));
    }
    if quench6k_engine::mistral5::forward::prof::on() {
        eprint!("decode {}", quench6k_engine::mistral5::forward::prof::report());
    }
    eprintln!(
        "prefill {} tokens in {prefill:.2}s ({:.0} tok/s); decode {} tokens in {decode:.2}s ({:.1} tok/s)",
        prompt.len(),
        prompt.len() as f64 / prefill,
        completion.len() - 1,
        (completion.len() - 1) as f64 / decode.max(1e-9)
    );
    let j = serde_json::json!({"prompt": prompt, "completion": completion});
    println!("{}", serde_json::to_string(&completion)?);
    if let Some(o) = out {
        std::fs::write(o, serde_json::to_vec(&j)?)?;
    }
    Ok(())
}

pub(crate) const STOP_CONF: f32 = 0.7;

/// Initial seconds for one verification row, each extra row and the draft pass.
/// Shared by the service and the single-request adaptive check.
pub(crate) fn draft_costs(model: &Model, drafts: usize) -> (f64, f64, f64) {
    // At three drafts the verification width can reach four rows. Start with
    // measured single-row and marginal costs before the policy has timed them.
    if drafts == 3 && model.draft_head().is_some() {
        (0.0054, 0.0010, 0.0004)
    } else {
        (0.0070, 0.0004, if model.draft_head().is_none() { 0.0013 } else { 0.0004 })
    }
}

/// Acceptance counts of a speculative decode.
#[derive(Default)]
struct MtpStats {
    steps: usize,
    proposed: usize,
    fed: usize,
    accepted: usize,
    /// Per draft position: drafts judged, drafts accepted.
    tried: [usize; MAX_DRAFTS],
    hit: [usize; MAX_DRAFTS],
}

impl MtpStats {
    fn line(&self, w: usize, tokens: usize) -> String {
        let rate: Vec<String> = (0..w).map(|i| format!("{:.2}", self.hit[i] as f64 / self.tried[i].max(1) as f64)).collect();
        format!(
            "mtp {w}: {} steps, {} drafts, {} accepted ({:.2}), by position {}; {:.2} tokens per step",
            self.steps,
            self.fed,
            self.accepted,
            self.accepted as f64 / self.fed.max(1) as f64,
            rate.join(" / "),
            tokens as f64 / self.steps.max(1) as f64
        )
    }
}

/// A token from logits rows `0 .. rows` of `ws.logits`, row r for sequence position `pos0 + r`: greedy, or sampled
/// at (temperature, seed) from the softmax by inverse CDF in vocabulary order with a uniform that depends only
/// on (seed, position): the same logits bits give the same token however the steps are grouped.
fn picks(model: &Model, ws: &Workspace, s: &quench6k_cuda::Stream, rows: usize, pos0: usize, sample: Option<(f32, u64)>) -> Result<Vec<i32>> {
    let Some((temp, seed)) = sample else {
        return model.argmax(ws, s, rows);
    };
    let v = model.cfg.vocab;
    let logits = s.download::<f32>(ws.logits, rows * v)?;
    Ok((0..rows)
        .map(|r| {
            let row = &logits[r * v..(r + 1) * v];
            let mx = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
            let w: Vec<f64> = row.iter().map(|&x| ((x as f64 - mx) / temp as f64).exp()).collect();
            let total: f64 = w.iter().sum();
            // splitmix64 of (seed, position) -> uniform in [0, 1).
            let mut z = seed ^ ((pos0 + r) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let u = (z >> 11) as f64 / (1u64 << 53) as f64 * total;
            let mut acc = 0.0;
            for (i, &x) in w.iter().enumerate() {
                acc += x;
                if acc > u {
                    return i as i32;
                }
            }
            (v - 1) as i32
        })
        .collect())
}

/// Decode after a prefill whose first token is `completion[0]`, up to `n` tokens or a stop token: plain steps
/// (`mtp` 0) or verification steps with up to `mtp` MTP drafts, drafting stopped once the drafts' stated
/// probabilities multiply to under `stop_conf`; the tokens are the same. Greedy, or sampled with `sample` =
/// (temperature, seed): drafts are greedy MTP drafts, accepted while the token sampled for their row equals
/// them (the scheduler's scheme).
#[allow(clippy::too_many_arguments)]
fn decode_with(model: &Model, st: &mut State, ws: &Workspace, s: &quench6k_cuda::Stream, completion: &mut Vec<i32>, n: usize, stop: &[i32], mtp: usize, sample: Option<(f32, u64)>, stop_conf: f32, adaptive: bool) -> Result<MtpStats> {
    let mut more = |c: &[f32]| c.iter().product::<f32>() >= stop_conf;
    let mut stats = MtpStats::default();
    let mut next = *completion.last().context("no first token")?;
    if mtp == 0 {
        while completion.len() < n && !stop.contains(&next) {
            let pos = st.pos;
            model.forward(st, ws, s, &[next])?;
            model.logits(ws, s, 0, 1)?;
            next = picks(model, ws, s, 1, pos, sample)?[0];
            completion.push(next);
        }
        return Ok(stats);
    }
    if completion.len() >= n || stop.contains(&next) {
        return Ok(stats);
    }
    let mut policy = adaptive.then(|| {
        let (step, row, draft) = draft_costs(model, mtp);
        DraftPolicy::new(mtp, step, row, draft)
    });
    let mut keep = 0;
    loop {
        let mut want = mtp.min(n - completion.len() - 1);
        if policy.as_ref().is_some_and(|p| !p.want_draft()) {
            want = 0;
        }
        let started = policy.as_ref().map(|_| Instant::now());
        let d = model.commit_with(st, ws, s, keep, (want > 0).then_some(next), want, &mut more)?;
        let draft_secs = started.filter(|_| want > 0).map(|t| t.elapsed().as_secs_f64());
        let mut drafts = d.tokens;
        stats.proposed += drafts.len();
        if let Some(p) = &policy {
            drafts.truncate(p.drafts_conf(&d.conf));
        }
        let mut feed = vec![next];
        feed.extend_from_slice(&drafts);
        let pos = st.pos;
        let verify = policy.as_ref().map(|_| Instant::now());
        model.verify(st, ws, s, &feed)?;
        model.logits(ws, s, 0, feed.len())?;
        let picks = picks(model, ws, s, feed.len(), pos, sample)?;
        stats.steps += 1;
        stats.fed += drafts.len();
        let mut j = 0;
        loop {
            let tok = picks[j];
            completion.push(tok);
            next = tok;
            if completion.len() >= n || stop.contains(&tok) {
                model.commit(st, ws, s, j + 1, None, 0)?;
                stats.accepted += j;
                return Ok(stats);
            }
            if j < drafts.len() {
                stats.tried[j] += 1;
                if tok == drafts[j] {
                    stats.hit[j] += 1;
                    j += 1;
                    continue;
                }
            }
            break;
        }
        stats.accepted += j;
        if let (Some(p), Some(verify)) = (&mut policy, verify) {
            p.update_conf(&d.conf, drafts.len(), j, verify.elapsed().as_secs_f64(), draft_secs);
        }
        keep = j + 1;
    }
}

/// A named prompt and the fixture it came from (for its images).
type Prompt = (String, Vec<i32>, Option<PathBuf>);

/// Prompts of fixtures (their sequence.json prompt; the fixture for its images) and of id files.
fn prompt_list(fixture: &[PathBuf], ids_file: &[PathBuf]) -> Result<Vec<Prompt>> {
    let mut prompts = Vec::new();
    for f in fixture {
        let (tokens, pl) = sequence(f)?;
        prompts.push((f.file_name().unwrap_or_default().to_string_lossy().to_string(), tokens[..pl].to_vec(), Some(f.clone())));
    }
    for p in ids_file {
        let ids = std::fs::read_to_string(p)?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|w| !w.is_empty())
            .map(|w| w.parse::<i32>())
            .collect::<Result<Vec<_>, _>>()?;
        prompts.push((p.file_stem().unwrap_or_default().to_string_lossy().to_string(), ids, None));
    }
    Ok(prompts)
}

/// See `mistral5 batch-check`: growable states as the server uses them; greedy; `w` drafts per step.
#[allow(clippy::too_many_arguments)]
fn batch_check(model: &Model, s: &quench6k_cuda::Stream, dir: &Path, prompts: &[Prompt], n: usize, chunk: usize, stop: &[i32], w: usize, stop_conf: f32) -> Result<bool> {
    let k = prompts.len();
    let rows = 1 + w;
    let cap = prompts.iter().map(|p| p.1.len()).max().unwrap_or(0) + n + 8;
    let ws = Workspace::with_seqs(model, chunk, k * rows, cap, k, rows.max(2))?;
    let mut vision: Option<Vision> = None;
    let mut states = Vec::with_capacity(k);
    let mut saved = Vec::with_capacity(k);
    let mut firsts = Vec::with_capacity(k);
    for (i, (name, prompt, fixture)) in prompts.iter().enumerate() {
        let mut st = State::growable(model, cap, true, s)?;
        // With an overlay: the odd-numbered sequences edited, the even ones the base model.
        if i % 2 == 1 && model.overlay.is_some() {
            st.set_overlay_scale(overlay_scale(model), s)?;
            println!("{name}: adapted");
        }
        st.reserve(cap)?;
        if let Some(f) = fixture {
            let images = m5v::fixture_images(f)?;
            if !images.is_empty() {
                if vision.is_none() {
                    vision = Some(Vision::load(dir, s)?);
                }
                let e = vision.as_ref().unwrap().encode(s, &images, None)?;
                st.images = Some(ImageRows::new(e, prompt, chunk)?);
            }
        }
        let mut at = 0;
        let mut last = 0;
        while at < prompt.len() {
            let m = chunk.min(prompt.len() - at);
            model.forward(&mut st, &ws, s, &prompt[at..at + m])?;
            at += m;
            last = m - 1;
        }
        model.logits(&ws, s, last, 1)?;
        firsts.push(model.argmax(&ws, s, 1)?[0]);
        saved.push(st.save(s)?);
        states.push(st);
        println!("{name}: prompt {} tokens", prompt.len());
    }
    // Alone.
    let mut alone = Vec::with_capacity(k);
    let t0 = Instant::now();
    let mut total = 0;
    for (i, st) in states.iter_mut().enumerate() {
        st.restore(&saved[i], s)?;
        st.pause_mtp(w == 0);
        let mut out = vec![firsts[i]];
        let stats = decode_with(model, st, &ws, s, &mut out, n, stop, w, None, stop_conf, false)?;
        st.pause_mtp(false);
        s.synchronize()?;
        total += out.len() - 1;
        alone.push((out, st.checksums(s)?, (stats.steps, stats.fed)));
    }
    let alone_tps = total as f64 / t0.elapsed().as_secs_f64();
    // Together.
    for (i, st) in states.iter_mut().enumerate() {
        st.restore(&saved[i], s)?;
        st.pause_mtp(w == 0);
    }
    let mut outs: Vec<Vec<i32>> = firsts.iter().map(|&f| vec![f]).collect();
    let mut drafts: Vec<Vec<i32>> = vec![Vec::new(); k];
    let mut active: Vec<usize> = (0..k).filter(|&i| outs[i].len() < n && !stop.contains(&firsts[i])).collect();
    let mut more = |c: &[f32]| c.iter().product::<f32>() >= stop_conf;
    s.synchronize()?;
    quench6k_engine::mistral5::forward::prof::reset();
    let t1 = Instant::now();
    if w > 0 && n > 2 {
        for &i in &active {
            drafts[i] = model.commit_with(&mut states[i], &ws, s, 0, Some(firsts[i]), w.min(n - 2), &mut more)?.tokens;
        }
    }
    let (mut steps, mut seqsum) = (0, 0);
    // Per sequence: steps and drafts verified (the same drafts alone and together give the same counts).
    let mut counts = vec![(0usize, 0usize); k];
    while !active.is_empty() {
        let feeds: Vec<Vec<i32>> = active.iter().map(|&i| std::iter::once(*outs[i].last().unwrap()).chain(drafts[i].iter().copied()).collect()).collect();
        let refs: Vec<&[i32]> = feeds.iter().map(|f| f.as_slice()).collect();
        let total_rows: usize = feeds.iter().map(|f| f.len()).sum();
        {
            let mut sts: Vec<&mut State> = Vec::new();
            for (i, st) in states.iter_mut().enumerate() {
                if active.contains(&i) {
                    sts.push(st);
                }
            }
            model.verify_batch(&mut sts, &ws, s, &refs)?;
        }
        model.logits_rows(&ws, s, total_rows)?;
        let picks = model.argmax(&ws, s, total_rows)?;
        steps += 1;
        seqsum += active.len();
        let (mut keep, mut next, mut want) = (Vec::new(), Vec::new(), Vec::new());
        let mut row = 0;
        let mut still = Vec::new();
        for (a, &i) in active.iter().enumerate() {
            let feed = &feeds[a];
            counts[i].0 += 1;
            counts[i].1 += feed.len() - 1;
            let mut j = 0;
            let mut done = false;
            loop {
                let tok = picks[row + j];
                outs[i].push(tok);
                if outs[i].len() >= n || stop.contains(&tok) {
                    done = true;
                    break;
                }
                if j + 1 < feed.len() && tok == feed[j + 1] {
                    j += 1;
                    continue;
                }
                break;
            }
            row += feed.len();
            keep.push(j + 1);
            if done {
                next.push(None);
                want.push(0);
            } else {
                let count = w.min(n - outs[i].len() - 1);
                next.push((count > 0).then_some(*outs[i].last().unwrap()));
                want.push(count);
                still.push(i);
            }
        }
        let got = {
            let mut sts: Vec<&mut State> = Vec::new();
            for (i, st) in states.iter_mut().enumerate() {
                if active.contains(&i) {
                    sts.push(st);
                }
            }
            model.commit_batch(&mut sts, &ws, s, &keep, &next, &want, &mut |_, c| c.iter().product::<f32>() >= stop_conf)?
        };
        for (a, &i) in active.iter().enumerate() {
            drafts[i] = got[a].tokens.clone();
        }
        active = still;
    }
    s.synchronize()?;
    let secs = t1.elapsed().as_secs_f64();
    if quench6k_engine::mistral5::forward::prof::on() {
        eprint!("together {}", quench6k_engine::mistral5::forward::prof::report());
    }
    let total: usize = outs.iter().map(|o| o.len() - 1).sum();
    let mut same = true;
    for (i, st) in states.iter_mut().enumerate() {
        st.pause_mtp(false);
        let sums = st.checksums(s)?;
        let tok_same = outs[i] == alone[i].0;
        let state_same = sums == alone[i].1;
        // (Plain decoding alone keeps no counts.)
        let drafts_same = w == 0 || counts[i] == alone[i].2;
        same &= tok_same && state_same && drafts_same;
        let verdict = match (tok_same, state_same) {
            (true, true) if drafts_same => format!("identical ({} steps, {} drafts)", counts[i].0, counts[i].1),
            (true, true) => format!("tokens and states identical, DRAFTS DIFFER ({:?} alone, {:?} together)", alone[i].2, counts[i]),
            (true, false) => "tokens identical, STATES DIFFER".to_string(),
            _ => {
                let at = outs[i].iter().zip(&alone[i].0).take_while(|(a, b)| a == b).count();
                format!("DIFFER at {at} ({} vs {} tokens)", outs[i].len(), alone[i].0.len())
            }
        };
        println!("  batch {k}, mtp {w}: {}: {} tokens; {verdict}", prompts[i].0, outs[i].len());
    }
    println!(
        "  batch {k}, mtp {w}: alone {alone_tps:.1} tok/s; together {:.1} tok/s ({steps} steps, {:.2} sequences per step)",
        total as f64 / secs.max(1e-9),
        seqsum as f64 / steps.max(1) as f64
    );
    Ok(same)
}

/// The draft head index of `--heads` NAME: `draft` 0, `draftN` N (None: not a draft head).
fn head_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("draft")?;
    if rest.is_empty() { Some(0) } else { rest.parse().ok() }
}

/// Plain greedy decode and speculative decode at each width from one prefill per prompt: the tokens must be the
/// same; prints acceptance and decode speed (each decode `reps` times, the last timed).
#[allow(clippy::too_many_arguments)]
fn mtp_check(model: &Model, s: &quench6k_cuda::Stream, dir: &Path, prompts: &[Prompt], n: usize, chunk: usize, stop: &[i32], widths: &[usize], reps: usize, sample: Option<(f32, u64)>, stop_conf: f32, adaptive: bool, heads: &[String], save: Option<&Path>) -> Result<bool> {
    let mut all_same = true;
    let mut vision: Option<Vision> = None;
    for (name, prompt, fixture) in prompts {
        let cap = prompt.len() + n + 8;
        let ws = Workspace::new(model, chunk, MAX_VERIFY, cap)?;
        let mut st = State::new(model, cap, s)?;
        st.set_overlay_scale(overlay_scale(model), s)?;
        st.enable_mtp(model)?;
        if let Some(f) = fixture {
            let images = m5v::fixture_images(f)?;
            if !images.is_empty() {
                if vision.is_none() {
                    vision = Some(Vision::load(dir, s)?);
                }
                let e = vision.as_ref().unwrap().encode(s, &images, None)?;
                st.images = Some(ImageRows::new(e, prompt, chunk)?);
            }
        }
        let t0 = Instant::now();
        let mut at = 0;
        let mut last = 0;
        while at < prompt.len() {
            let m = chunk.min(prompt.len() - at);
            model.forward(&mut st, &ws, s, &prompt[at..at + m])?;
            at += m;
            last = m - 1;
        }
        model.logits(&ws, s, last, 1)?;
        let first = picks(model, &ws, s, 1, prompt.len() - 1, sample)?[0];
        s.synchronize()?;
        println!("{name}: prompt {} tokens, prefill {:.1}s", prompt.len(), t0.elapsed().as_secs_f64());
        let saved = st.save(s)?;
        let mut plain = Vec::new();
        let mut mtp_state = None;
        let runs = std::iter::once((0, "draft")).chain(widths.iter().flat_map(|&w| heads.iter().map(move |h| (w, h.as_str()))));
        for (wi, (w, head)) in runs.enumerate() {
            model.draft_sel.store(head_index(head).unwrap_or(usize::MAX), std::sync::atomic::Ordering::Relaxed);
            let mut secs = 0.0;
            let mut out = Vec::new();
            let mut stats = MtpStats::default();
            for rep in 0..reps.max(1) {
                st.restore(&saved, s)?;
                st.pause_mtp(w == 0);
                out = vec![first];
                s.synchronize()?;
                let t = Instant::now();
                stats = decode_with(model, &mut st, &ws, s, &mut out, n, stop, w, sample, stop_conf, adaptive)?;
                s.synchronize()?;
                secs = t.elapsed().as_secs_f64();
                // Adaptive timing can choose different widths on a replay. Check warmups too.
                if wi == 0 && rep == 0 {
                    plain.clone_from(&out);
                }
                if rep + 1 < reps || wi == 0 {
                    ensure!(out == plain, "{name}: width {w} {head} repetition {rep} disagrees with plain decode");
                }
                if wi > 0 && out == plain {
                    // Plain runs pause the MTP cache, so compare committed state among MTP runs.
                    let state = (st.pos, st.mtp_pos, st.checksums(s)?);
                    if let Some(expected) = &mtp_state {
                        ensure!(&state == expected, "{name}: MTP {w} {head} repetition {rep} changed the committed state");
                    } else {
                        mtp_state = Some(state);
                    }
                }
                st.pause_mtp(false);
            }
            let tps = (out.len() - 1) as f64 / secs.max(1e-9);
            if wi == 0 {
                println!("  plain: {} tokens, {tps:.1} tok/s", out.len());
                if let Some(dir) = save {
                    std::fs::create_dir_all(dir)?;
                    std::fs::write(dir.join(format!("{name}.json")), serde_json::to_string(&out)?)?;
                }
                continue;
            }
            let same = out == plain;
            all_same &= same;
            let verdict = if same {
                "identical".to_string()
            } else {
                let i = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
                format!("DIFFER at {i} ({} vs {} tokens)", out.len(), plain.len())
            };
            let mut label = if heads.len() > 1 { format!(" [{head}]") } else { String::new() };
            if adaptive {
                label.push_str(&format!(" [adaptive, {} proposed]", stats.proposed));
            }
            println!("  {}; {tps:.1} tok/s; {verdict}{label}", stats.line(w, out.len() - 1));
        }
        model.draft_sel.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(all_same)
}

#[test]
fn repeat_checks_all_score_bits() {
    let scores = || Distributions {
        meta: quench6k_engine::oracle::DistributionMeta {
            engine: "test".into(),
            format: "oracle.distributions/1".into(),
            positions: 1,
            prompt_len: 1,
            top_k: 2,
            extra: Default::default(),
        },
        lse: vec![2.0],
        target: vec![-1.0],
        top_ids: vec![2, 3],
        top_logits: vec![1.0, 0.0],
    };
    let a = scores();
    check_repeat(&a, &scores()).unwrap();
    let mut b = scores();
    b.target[0] = -1.5;
    assert!(check_repeat(&a, &b).is_err());
    let mut b = scores();
    b.top_ids[1] = 4;
    assert!(check_repeat(&a, &b).is_err());
    let mut b = scores();
    b.top_logits[1] = -0.0;
    assert!(check_repeat(&a, &b).is_err());
}
