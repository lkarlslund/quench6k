//! Commands for Mistral 5 Nano (the consolidated NemoChonk checkpoint).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use quench6k_cuda::kernels as k;
use quench6k_engine::checkpoint::Checkpoint;
use quench6k_engine::mistral5::forward::{State, TOP_K, Workspace};
use quench6k_engine::mistral5::vision::{self as m5v, ImageRows, Vision};
use quench6k_engine::mistral5::{self as m5e, Config, Model};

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
    },
}

pub fn run(cmd: Mistral5Cmd) -> Result<()> {
    match cmd {
        Mistral5Cmd::Plan { model, device_gib, ctx } => plan(&model, device_gib, ctx),
        Mistral5Cmd::CheckWeights { model, out, mxfp8, mxfp4 } => check_weights(&model, &out, &mxfp8, mxfp4.as_deref()),
        Mistral5Cmd::Score { model, fixture, out, suffix, chunk, limit, dump, repeat, image_embeds } => {
            let (m, s) = load(&model)?;
            let vision = if image_embeds.is_none() && fixture.iter().any(|f| f.join("image-0.npy").exists()) { Some(Vision::load(&model, &s)?) } else { None };
            for f in &fixture {
                let name = f.file_name().context("fixture name")?.to_string_lossy().to_string();
                let path = out.join(format!("{name}{suffix}"));
                let first = score(&m, vision.as_ref(), image_embeds.as_deref(), &s, f, &path, chunk, limit, dump.as_deref())?;
                for r in 1..repeat {
                    let again = score(&m, vision.as_ref(), image_embeds.as_deref(), &s, f, &out.join(format!("{name}{suffix}-repeat")), chunk, limit, None)?;
                    let differ: Vec<usize> = (0..first.lse.len())
                        .filter(|&p| {
                            first.lse[p].to_bits() != again.lse[p].to_bits()
                                || first.top_logits[p * TOP_K..(p + 1) * TOP_K] != again.top_logits[p * TOP_K..(p + 1) * TOP_K]
                        })
                        .collect();
                    println!("{name}: repeat {r}: {} of {} positions differ from the first run {:?}", differ.len(), first.lse.len(), &differ[..differ.len().min(12)]);
                }
            }
            Ok(())
        }
        Mistral5Cmd::Vision { model, fixture, image, out, preprocess_only, layers, repeat } => {
            vision(model.as_deref(), fixture.as_deref(), &image, &out, preprocess_only, layers, repeat)
        }
        Mistral5Cmd::Generate { model, ids, ids_file, fixture, n, chunk, stop, out } => {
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
            let (m, s) = load(&model)?;
            let images = match &fixture {
                Some(f) => m5v::fixture_images(f)?,
                None => Vec::new(),
            };
            let emb = if images.is_empty() { None } else { Some(Vision::load(&model, &s)?.encode(&s, &images, None)?) };
            generate(&m, &s, &prompt, emb, n, chunk, &stop, out.as_deref())
        }
    }
}

fn load(dir: &Path) -> Result<(Model, quench6k_cuda::Stream)> {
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
    let seq: serde_json::Value = serde_json::from_slice(
        &std::fs::read(fixture.join("sequence.json")).with_context(|| format!("{}/sequence.json", fixture.display()))?,
    )?;
    let tokens: Vec<i32> = seq["tokens"].as_array().context("sequence.json: tokens")?.iter().map(|v| v.as_i64().unwrap_or(0) as i32).collect();
    let pl = (seq["prompt_len"].as_u64().unwrap_or(0) as usize).min(tokens.len());
    Ok((tokens, pl))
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
) -> Result<quench6k_engine::oracle::Distributions> {
    let (mut tokens, prompt_len) = sequence(fixture)?;
    if limit > 0 {
        tokens.truncate(limit);
    }
    ensure!(tokens.len() >= 2, "{}: fewer than two tokens", fixture.display());
    let vocab = model.cfg.vocab;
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
    let t0 = Instant::now();
    let mut at = 0;
    while at < p {
        let n = chunk.min(tokens.len() - at);
        model.forward(&mut st, &ws, s, &tokens[at..at + n])?;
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
    let d = quench6k_engine::oracle::Distributions {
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
    d.save(out)?;
    let nll: f64 = d.logprob().iter().map(|v| -v).sum::<f64>() / p as f64;
    println!("{}: {p} positions in {secs:.1}s ({:.0} tok/s), mean NLL {nll:.4}", fixture.display(), tokens.len() as f64 / secs);
    Ok(d)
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
) -> Result<()> {
    let cap = prompt.len() + n + 8;
    let ws = Workspace::new(model, chunk, 1, cap)?;
    let mut st = State::new(model, cap, s)?;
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
    let mut next = model.argmax(&ws, s, 1)?[0];
    s.synchronize()?;
    let prefill = t0.elapsed().as_secs_f64();
    let mut completion = vec![next];
    if quench6k_engine::mistral5::forward::prof::on() {
        eprint!("prefill {}", quench6k_engine::mistral5::forward::prof::report());
    }
    quench6k_engine::mistral5::forward::prof::reset();
    let t1 = Instant::now();
    while completion.len() < n && !stop.contains(&next) {
        model.forward(&mut st, &ws, s, &[next])?;
        model.logits(&ws, s, 0, 1)?;
        next = model.argmax(&ws, s, 1)?[0];
        completion.push(next);
    }
    let decode = t1.elapsed().as_secs_f64();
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
