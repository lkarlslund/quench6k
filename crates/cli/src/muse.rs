//! Commands for Meta Muse Glimmer 1.5 (the ModelOpt NVFP4 package): text, and image input through the vision
//! encoder (`--image`, or a fixture's reference pixel arrays).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use quench6k_cuda::kernels as k;
use quench6k_cuda::muse as mk;
use quench6k_engine::checkpoint::{Checkpoint, DType};
use quench6k_engine::flint::modelopt::{self, QuantConfig};
use quench6k_engine::muse::forward::{State, TOP_K, Workspace};
use quench6k_engine::muse::image::{self as mimg, Pixels as MusePixels};
use quench6k_engine::muse::vision as mv;
use quench6k_engine::muse::{self as me, Config, LoadOptions, MlpAct, Model};
use quench6k_engine::oracle::{DistributionMeta, Distributions};

#[derive(Subcommand)]
pub enum MuseCmd {
    /// Tensor coverage, stored formats checked against the quantization config, and device memory by part (no
    /// GPU). With --drafter, the DFlash2 drafter's checkpoint is checked as well.
    Plan {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        drafter: Option<PathBuf>,
        /// Context per sequence.
        #[arg(long, default_value_t = 131072)]
        ctx: usize,
        /// Prefill step (rows of the workspace and of the sliding layers' rings).
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
    },
    /// Load-time checks of the device weights against the checkpoint: every stacked matrix's bytes (checksums and
    /// both ends compared), and columns of every matrix dequantized by the W4A16 kernel from one-hot inputs,
    /// bitwise against the CPU dequantization of the stored bytes.
    CheckWeights {
        #[arg(long)]
        model: PathBuf,
        /// Only the first N blocks.
        #[arg(long)]
        layers: Option<usize>,
        /// The BF16 release: the first rows of every matrix dequantized on the CPU are compared with it (the
        /// relative error of NVFP4, about 0.1, against about 1.4 with a wrong nibble or scale layout).
        #[arg(long)]
        bf16: Option<PathBuf>,
    },
    /// Teacher-forced distributions of fixtures' sequences (oracle.distributions/1).
    Score {
        #[arg(long)]
        model: PathBuf,
        /// Fixture directories with sequence.json ({tokens, prompt_len}).
        #[arg(long, num_args = 1..)]
        fixture: Vec<PathBuf>,
        /// Output directory: writes <fixture><suffix>.{json,bin}.
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "", allow_hyphen_values = true)]
        suffix: String,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
        /// Score only the first N tokens.
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Score each fixture this many times in the process and check that every run is bit-identical.
        #[arg(long, default_value_t = 1)]
        repeat: usize,
        /// MLP activations: static (vLLM's calibrated scales), dynamic (per token, as trained) or bf16 (W4A16).
        #[arg(long)]
        mlp: Option<String>,
        /// Only the first N blocks (for quick checks; the scores are then meaningless).
        #[arg(long)]
        layers: Option<usize>,
        /// Residual dumps after every block (h-NN.f32, FP32 [T, D]) under <dir>/<fixture>.
        #[arg(long)]
        dump: Option<PathBuf>,
        #[command(flatten)]
        img: ImageArgs,
    },
    /// Greedy generation from token ids; prints the ids and, with the model's tokenizer.json, the text.
    Generate {
        #[arg(long)]
        model: PathBuf,
        /// Prompt ids, comma-separated.
        #[arg(long, value_delimiter = ',')]
        ids: Vec<i32>,
        /// Or prompt ids from a file (separated by commas or white space).
        #[arg(long)]
        ids_file: Option<PathBuf>,
        /// Or a fixture: its sequence.json prompt (the first prompt_len tokens) or prompt.json `prompt_ids`.
        #[arg(long)]
        fixture: Option<PathBuf>,
        #[arg(long, default_value_t = 256)]
        n: usize,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
        /// Stop ids (default: the generation config's end-of-turn ids).
        #[arg(long, value_delimiter = ',')]
        stop: Vec<i32>,
        /// Write {"prompt": [...], "completion": [...]} here.
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        mlp: Option<String>,
        #[arg(long)]
        layers: Option<usize>,
        #[command(flatten)]
        img: ImageArgs,
    },
    /// Image rows of the vision encoder for image files (preprocessed here) or reference pixel arrays
    /// (`--reference` directories with pixel_values.npy and grid_thw.npy). With both, the preprocessing is checked
    /// bitwise against the reference's pixels; with a reference's embeds.npy, the rows are compared (cosine and
    /// relative RMS per image).
    Vision {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, num_args = 1..)]
        image: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        reference: Vec<PathBuf>,
        /// Activations into the MXFP8 projections: bf16 (default) or mxfp8.
        #[arg(long)]
        act: Option<String>,
        /// Writes rows-N.npy (FP32 [tokens, 6656]) per image here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Writes the first image group's stages (vision-*.npy, grid order) here.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Only preprocess (no GPU).
        #[arg(long)]
        preprocess_only: bool,
        /// Encode this many times: checks that the rows are bit-identical and prints the median time.
        #[arg(long, default_value_t = 1)]
        repeat: usize,
    },
}

/// Images of a prompt, in order: files, or the fixture's reference pixel arrays (`image-N-pixel_values.npy`).
#[derive(clap::Args, Clone, Debug, Default)]
pub struct ImageArgs {
    /// Image files, one per `<|patch|>` placeholder of a collapsed prompt or per image run of an expanded one.
    #[arg(long, num_args = 1..)]
    image: Vec<PathBuf>,
    /// Activations into the vision tower's MXFP8 projections: bf16 (default) or mxfp8.
    #[arg(long)]
    vision_act: Option<String>,
    /// Use the fixture's reference image rows (image-N-embeds.npy) instead of the encoder's.
    #[arg(long)]
    reference_rows: bool,
}

pub fn run(cmd: MuseCmd) -> Result<()> {
    match cmd {
        MuseCmd::Plan {
            model,
            drafter,
            ctx,
            chunk,
        } => plan(&model, drafter.as_deref(), ctx, chunk),
        MuseCmd::CheckWeights {
            model,
            layers,
            bf16,
        } => check_weights(&model, layers, bf16.as_deref()),
        MuseCmd::Score {
            model,
            fixture,
            out,
            suffix,
            chunk,
            limit,
            repeat,
            mlp,
            layers,
            dump,
            img,
        } => {
            ensure!(
                repeat > 0 && !fixture.is_empty(),
                "score needs at least one fixture and a positive repeat count"
            );
            let (m, s) = load(&model, mlp.as_deref(), layers)?;
            let mut vision = None;
            for f in &fixture {
                let name = f
                    .file_name()
                    .context("fixture name")?
                    .to_string_lossy()
                    .to_string();
                let dump_dir = dump.as_ref().map(|d| d.join(&name));
                if let Some(d) = &dump_dir {
                    let _ = std::fs::remove_dir_all(d);
                }
                let images = fixture_images(&model, &s, f, &img, &mut vision, &sequence(f)?.0)?;
                let first = score(
                    &m,
                    &s,
                    f,
                    &out.join(format!("{name}{suffix}")),
                    chunk,
                    limit,
                    dump_dir,
                    images.as_ref(),
                )?;
                for r in 1..repeat {
                    let again = score(
                        &m,
                        &s,
                        f,
                        &out.join(format!("{name}{suffix}-repeat")),
                        chunk,
                        limit,
                        None,
                        images.as_ref(),
                    )?;
                    check_repeat(&first, &again).with_context(|| format!("{name}: repeat {r}"))?;
                    println!("{name}: repeat {r}: identical");
                }
            }
            Ok(())
        }
        MuseCmd::Generate {
            model,
            ids,
            ids_file,
            fixture,
            n,
            chunk,
            stop,
            out,
            mlp,
            layers,
            img,
        } => {
            let prompt = match (&fixture, ids_file) {
                (Some(f), _) => prompt_of(f)?,
                (None, Some(p)) => std::fs::read_to_string(&p)?
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|w| !w.is_empty())
                    .map(|w| w.parse::<i32>())
                    .collect::<Result<Vec<_>, _>>()?,
                (None, None) => ids,
            };
            ensure!(!prompt.is_empty(), "no prompt ids");
            let (m, s) = load(&model, mlp.as_deref(), layers)?;
            let stop = if stop.is_empty() {
                m.cfg.stop.clone()
            } else {
                stop
            };
            let mut img = img;
            if img.image.is_empty()
                && let Some(f) = &fixture
            {
                img.image = request_images(f)?;
            }
            let mut vision = None;
            let (prompt, images) = match &fixture {
                Some(f) if img.image.is_empty() => {
                    let im = fixture_images(&model, &s, f, &img, &mut vision, &prompt)?;
                    (prompt, im)
                }
                _ if img.image.is_empty() => (prompt, None),
                _ => {
                    let px = load_images(&img.image)?;
                    let prompt = mv::expand_prompt(&prompt, &px.iter().map(|p| p.tokens()).collect::<Vec<_>>())?;
                    let v = vision_model(&model, &s, &img, &mut vision)?;
                    let t0 = Instant::now();
                    let e = v.encode(&s, &px, None)?;
                    eprintln!("{} images: {} rows in {:.3}s", px.len(), e.rows, t0.elapsed().as_secs_f64());
                    let r = mv::ImageRows::new(e, &prompt)?;
                    (prompt, Some(r))
                }
            };
            generate(&m, &s, &model, &prompt, n, chunk, &stop, out.as_deref(), images.as_ref())
        }
        MuseCmd::Vision {
            model,
            image,
            reference,
            act,
            out,
            dump,
            preprocess_only,
            repeat,
        } => vision_cmd(model.as_deref(), &image, &reference, act.as_deref(), out.as_deref(), dump.as_deref(), preprocess_only, repeat),
    }
}

/// Image files named by a fixture's request.json (`{"type": "image", "file": ...}` parts, in `<fixture>/../images`).
fn request_images(fixture: &Path) -> Result<Vec<PathBuf>> {
    let p = fixture.join("request.json");
    if !p.exists() {
        return Ok(Vec::new());
    }
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p)?)?;
    let dir = fixture.parent().unwrap_or(Path::new(".")).join("images");
    let mut out = Vec::new();
    for m in v["messages"].as_array().into_iter().flatten() {
        for part in m["content"].as_array().into_iter().flatten() {
            if part["type"].as_str() == Some("image")
                && let Some(f) = part["file"].as_str()
            {
                out.push(dir.join(f));
            }
        }
    }
    Ok(out)
}

fn load_images(files: &[PathBuf]) -> Result<Vec<MusePixels>> {
    files
        .iter()
        .map(|f| {
            let b = std::fs::read(f).with_context(|| f.display().to_string())?;
            mimg::preprocess(&b, 1 << 28).with_context(|| f.display().to_string())
        })
        .collect()
}

fn vision_model<'a>(dir: &Path, s: &quench6k_cuda::Stream, img: &ImageArgs, slot: &'a mut Option<mv::Vision>) -> Result<&'a mv::Vision> {
    if slot.is_none() {
        let act = match &img.vision_act {
            Some(a) => mv::VisionAct::parse(a)?,
            None => mv::VisionAct::from_env()?,
        };
        let t0 = Instant::now();
        let v = mv::Vision::load(dir, s, act)?;
        eprintln!("vision encoder: {:.2} GiB in {:.1}s, activations {}", gib(v.device_bytes), t0.elapsed().as_secs_f64(), act.name());
        *slot = Some(v);
    }
    Ok(slot.as_ref().unwrap())
}

/// The image rows of a fixture's sequence `tokens`: its images from `--image` files, else its reference pixel
/// arrays (image-N-pixel_values.npy); the reference's rows with `--reference-rows`. None without images.
fn fixture_images(
    dir: &Path,
    s: &quench6k_cuda::Stream,
    fixture: &Path,
    img: &ImageArgs,
    vision: &mut Option<mv::Vision>,
    tokens: &[i32],
) -> Result<Option<mv::ImageRows>> {
    if !tokens.contains(&mv::IMAGE_TOKEN) {
        return Ok(None);
    }
    let px = if img.image.is_empty() { mv::fixture_pixels(fixture)? } else { load_images(&img.image)? };
    ensure!(!px.is_empty(), "{}: image tokens but no images (--image or image-N-pixel_values.npy)", fixture.display());
    let per: Vec<usize> = px.iter().map(|p| p.tokens()).collect();
    mv::expand_prompt(tokens, &per).context("the sequence's image tokens")?;
    let t0 = Instant::now();
    let e = if img.reference_rows {
        let mut all = Vec::new();
        for i in 0..px.len() {
            let (shape, v) = mv::read_npy_f32(&fixture.join(format!("image-{i}-embeds.npy")))?;
            ensure!(shape == [per[i], mv::D], "image-{i}-embeds.npy: shape {shape:?}");
            all.extend(v);
        }
        mv::Embeddings::from_host(s, &all, per)?
    } else {
        vision_model(dir, s, img, vision)?.encode(s, &px, None)?
    };
    eprintln!(
        "{}: {} images, {} rows ({}) in {:.3}s",
        fixture.display(),
        px.len(),
        e.rows,
        if img.reference_rows { "reference" } else { "encoder" },
        t0.elapsed().as_secs_f64()
    );
    Ok(Some(mv::ImageRows::new(e, tokens)?))
}

/// Cosine similarity and relative RMS difference (|a - b| / |b|) of two equal-length vectors, in f64.
fn agreement(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut ab, mut aa, mut bb, mut dd) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
        dd += (x - y) * (x - y);
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-300), (dd / bb.max(1e-300)).sqrt())
}

#[allow(clippy::too_many_arguments)]
fn vision_cmd(
    model: Option<&Path>,
    image: &[PathBuf],
    reference: &[PathBuf],
    act: Option<&str>,
    out: Option<&Path>,
    dump: Option<&Path>,
    preprocess_only: bool,
    repeat: usize,
) -> Result<()> {
    ensure!(!image.is_empty() || !reference.is_empty(), "no images (--image or --reference)");
    ensure!(image.is_empty() || reference.is_empty() || image.len() == reference.len(), "--image and --reference pair up: give as many of each");
    let mut px = Vec::new();
    let n = image.len().max(reference.len());
    for i in 0..n {
        let t0 = Instant::now();
        let mine = image.get(i).map(|f| load_images(std::slice::from_ref(f)).map(|mut v| v.remove(0))).transpose()?;
        let secs = t0.elapsed().as_secs_f64();
        let theirs = reference.get(i).map(|d| mv::read_pixels(d, "")).transpose()?;
        match (mine, theirs) {
            (Some(m), Some(r)) => {
                ensure!((m.gh, m.gw) == (r.gh, r.gw), "image {i}: grid {} x {}, the reference's {} x {}", m.gh, m.gw, r.gh, r.gw);
                let diff = m.data.iter().zip(&r.data).filter(|(a, b)| a != b).count();
                println!(
                    "image {i}: grid {} x {} patches ({} tokens), preprocessed in {secs:.3}s: {} of {} values differ from the reference",
                    m.gh,
                    m.gw,
                    m.tokens(),
                    diff,
                    m.data.len()
                );
                ensure!(diff == 0, "image {i}: preprocessing differs from the reference");
                px.push(m);
            }
            (Some(m), None) => {
                println!("image {i}: grid {} x {} patches ({} tokens), preprocessed in {secs:.3}s", m.gh, m.gw, m.tokens());
                px.push(m);
            }
            (None, Some(r)) => px.push(r),
            (None, None) => unreachable!(),
        }
    }
    if preprocess_only {
        return Ok(());
    }
    let model = model.context("--model")?;
    quench6k_cuda::set_device(0)?;
    let s = quench6k_cuda::Stream::new()?;
    let args = ImageArgs { vision_act: act.map(str::to_string), ..Default::default() };
    let mut slot = None;
    let v = vision_model(model, &s, &args, &mut slot)?;
    let mut times = Vec::new();
    let mut first: Option<Vec<f32>> = None;
    let mut e = None;
    for r in 0..repeat.max(1) {
        s.synchronize()?;
        let t0 = Instant::now();
        let enc = v.encode(&s, &px, if r == 0 { dump } else { None })?;
        times.push(t0.elapsed().as_secs_f64());
        let host = enc.download(&s)?;
        if let Some(f) = &first {
            ensure!(f.iter().zip(&host).all(|(a, b)| a.to_bits() == b.to_bits()), "repeat {r}: rows differ");
        } else {
            first = Some(host);
        }
        e = Some(enc);
    }
    let e = e.unwrap();
    times.sort_by(f64::total_cmp);
    println!(
        "{} images, {} rows {:?}: {:.1} ms (median of {}{})",
        px.len(),
        e.rows,
        e.per_image,
        times[times.len() / 2] * 1e3,
        times.len(),
        if times.len() > 1 { ", bit-identical" } else { "" }
    );
    let rows = first.unwrap();
    let mut r0 = 0;
    for (i, &cnt) in e.per_image.iter().enumerate() {
        let mine = &rows[r0 * mv::D..(r0 + cnt) * mv::D];
        if let Some(o) = out {
            std::fs::create_dir_all(o)?;
            mv::write_npy(&o.join(format!("rows-{i}.npy")), mine, &[cnt, mv::D])?;
        }
        if let Some(d) = reference.get(i)
            && d.join("embeds.npy").exists()
        {
            let (shape, theirs) = mv::read_npy_f32(&d.join("embeds.npy"))?;
            ensure!(shape == [cnt, mv::D], "{}: embeds shape {shape:?}", d.display());
            let (cos, rel) = agreement(mine, &theirs);
            let worst = (0..cnt)
                .map(|t| agreement(&mine[t * mv::D..(t + 1) * mv::D], &theirs[t * mv::D..(t + 1) * mv::D]).0)
                .fold(1.0f64, f64::min);
            println!("image {i}: rows vs reference: cosine {cos:.6} (lowest row {worst:.6}), relative RMS {rel:.5}");
        }
        r0 += cnt;
    }
    Ok(())
}

fn gib(b: usize) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn load(
    dir: &Path,
    mlp: Option<&str>,
    layers: Option<usize>,
) -> Result<(Model, quench6k_cuda::Stream)> {
    quench6k_cuda::set_device(0)?;
    let s = quench6k_cuda::Stream::new()?;
    let opts = LoadOptions {
        layers,
        mlp: mlp.map(MlpAct::parse).transpose()?,
    };
    let t0 = Instant::now();
    let m = Model::load(dir, &s, &opts)?;
    eprintln!(
        "loaded {} blocks in {:.1}s, MLP activations {}",
        m.layers.len(),
        t0.elapsed().as_secs_f64(),
        m.mlp.name()
    );
    for (part, bytes) in &m.parts {
        eprintln!("  {part:12} {:8.2} GiB", gib(*bytes));
    }
    Ok((m, s))
}

fn plan(dir: &Path, drafter: Option<&Path>, ctx: usize, chunk: usize) -> Result<()> {
    let cfg = Config::load(dir)?;
    let qc = QuantConfig::read(dir)?;
    let ck = Checkpoint::open(dir)?;
    let cov = me::coverage(&ck, &cfg, &qc)?;
    println!("{} tensors by part: {:?}", cov.total, cov.by_part);
    println!(
        "modules by stored format (each as the quantization config names it): {:?}",
        cov.formats
    );
    println!(
        "text: {} tensors expected, {} missing or of another format, {} not read",
        me::text_tensors(&cfg).len(),
        cov.bad.len(),
        cov.unused.len()
    );
    for n in cov.bad.iter().chain(&cov.unused).take(10) {
        println!("  {n}");
    }
    let mut total = cov.total;
    if let Some(d) = drafter {
        let qd = QuantConfig::read(d)?;
        let cd = Checkpoint::open(d)?;
        let f = modelopt::check_formats(&cd, &qd)?;
        println!(
            "drafter: {} tensors, modules by stored format: {f:?}",
            cd.tensors.len()
        );
        total += cd.tensors.len();
    }
    println!("{total} tensors checked");
    println!(
        "{} blocks: {} sliding (window {}, RoPE base {}), {} global; vocab {}; stop ids {:?}",
        cfg.layers,
        cfg.sliding.iter().filter(|&&s| s).count(),
        cfg.window,
        cfg.theta,
        cfg.sliding.iter().filter(|&&s| !s).count(),
        cfg.vocab,
        cfg.stop
    );
    let p = me::Plan::new(&cfg);
    for (part, b) in &p.parts {
        println!("  {part:12} {:8.3} GiB", gib(*b));
    }
    println!("  {:12} {:8.3} GiB", "weights", gib(p.weights()));
    let ring = cfg.window + chunk;
    let kv = p.global_kv_per_pos * ctx + p.sliding_kv_per_slot * ring.min(ctx);
    println!(
        "KV (BF16): {} bytes per position in the global layers, {} per ring slot ({} slots) in the sliding ones: {:.3} GiB at {ctx} positions",
        p.global_kv_per_pos,
        p.sliding_kv_per_slot,
        ring,
        gib(kv)
    );
    // The workspace of Workspace::new for steps of `chunk` rows and 64 logit rows.
    let ws = chunk
        * (me::D * 4 * 4
            + me::FF * 2
            + me::QKVG * 4
            + mk::QW * 4
            + 3 * me::FF * 4
            + me::FF / 2
            + me::FF / 16)
        + 64 * cfg.vocab * 4;
    println!("workspace for steps of {chunk}: {:.2} GiB", gib(ws));
    Ok(())
}

fn check_weights(dir: &Path, layers: Option<usize>, bf16: Option<&Path>) -> Result<()> {
    let (m, s) = load(dir, None, layers)?;
    let ck = Checkpoint::open(dir)?;
    let ref_ck = bf16.map(Checkpoint::open).transpose()?;
    let mut worst = (0f64, String::new());
    let mut checked = 0usize;
    for (label, w, parts) in m.matrices() {
        let k = w.k;
        // Bytes: checksums of each part, and both ends of each part compared exactly.
        let mut r0 = 0;
        let mut host_codes = Vec::new();
        let mut host_scales = Vec::new();
        let mut ws2s = Vec::new();
        for (base, n) in &parts {
            let c = ck.read(&format!("{base}.weight"))?;
            let sc = ck.read(&format!("{base}.weight_scale"))?;
            let w2 = f32::from_le_bytes(
                ck.read(&format!("{base}.weight_scale_2"))?[..4]
                    .try_into()
                    .unwrap(),
            );
            for (dev, host) in [
                (w.codes + (r0 * k / 2) as u64, &c),
                (w.scales + (r0 * k / 16) as u64, &sc),
            ] {
                ensure!(
                    quench6k_cuda::device_checksum(dev, host.len(), &s)?
                        == quench6k_cuda::host_checksum(host),
                    "{label}: {base}: device bytes differ (checksum)"
                );
                let e = 65536.min(host.len());
                ensure!(
                    s.download::<u8>(dev, e)? == host[..e],
                    "{label}: {base}: first bytes differ"
                );
                ensure!(
                    s.download::<u8>(dev + (host.len() - e) as u64, e)? == host[host.len() - e..],
                    "{label}: {base}: last bytes differ"
                );
            }
            ensure!(
                w2.to_bits() == w.ws2.to_bits(),
                "{label}: {base}: weight_scale_2 {w2}, device {}",
                w.ws2
            );
            if let Some(rc) = &ref_ck {
                // The first 4 rows against the BF16 release.
                let rows = 4.min(*n);
                let info = rc.get(&format!("{base}.weight"))?;
                ensure!(
                    info.dtype == DType::BF16 && info.shape == [*n, k],
                    "{base}: BF16 release {:?} {:?}",
                    info.dtype,
                    info.shape
                );
                let mut bytes = vec![0u8; rows * k * 2];
                quench6k_engine::fileio::read_exact_at(
                    &rc.files[info.file].file,
                    &mut bytes,
                    info.offset,
                )?;
                let (mut num, mut den) = (0f64, 0f64);
                for r in 0..rows {
                    for i in 0..k {
                        let b = u16::from_le_bytes([
                            bytes[(r * k + i) * 2],
                            bytes[(r * k + i) * 2 + 1],
                        ]);
                        let want = f32::from_bits((b as u32) << 16) as f64;
                        let got = me::nvfp4_value(&c, &sc, w2, k, r, i) as f64;
                        num += (got - want).powi(2);
                        den += want * want;
                    }
                }
                let rel = (num / den).sqrt();
                ensure!(
                    rel < 0.3,
                    "{base}: NVFP4 rows differ from the BF16 release by {rel:.3} (relative RMS)"
                );
                if rel > worst.0 {
                    worst = (rel, base.clone());
                }
            }
            host_codes.extend(c);
            host_scales.extend(sc);
            ws2s.push(w2);
            r0 += n;
        }
        ensure!(r0 == w.n, "{label}: {} rows, parts {r0}", w.n);
        // Dequantization by the kernel: one-hot BF16 rows select columns.
        let cols = [0, 1, 15, 16, k / 2 + 7, k - 1];
        let mut a = vec![0u16; cols.len() * k];
        for (r, &c) in cols.iter().enumerate() {
            a[r * k + c] = 0x3f80;
        }
        let ab = quench6k_cuda::DeviceBuffer::new(a.len() * 2)?;
        s.upload(&ab, &a)?;
        let y = quench6k_cuda::DeviceBuffer::new(cols.len() * w.n * 4)?;
        mk::w4a16(
            &s,
            ab.addr(),
            k,
            &w,
            y.addr(),
            w.n,
            cols.len(),
            mk::CFG_AUTO,
        )?;
        let got = s.download::<f32>(y.addr(), cols.len() * w.n)?;
        for (r, &c) in cols.iter().enumerate() {
            for n in 0..w.n {
                let want = me::nvfp4_value(&host_codes, &host_scales, w.ws2, k, n, c);
                let g = got[r * w.n + n];
                // +0 and -0 (code 8) both dequantize to zero; the MMA's sum of zeros is +0.
                ensure!(
                    g == want && (want != 0.0 || g.to_bits() == 0),
                    "{label}: W[{n}, {c}] = {g} from the kernel, {want} from the stored bytes"
                );
            }
        }
        checked += 1;
        if checked.is_multiple_of(20) || label == "head" {
            eprintln!("checked {checked} matrices ({label})");
        }
    }
    println!(
        "check-weights: {checked} matrices: stored bytes identical; 6 columns each dequantized bitwise as the CPU does"
    );
    if ref_ck.is_some() {
        println!(
            "against the BF16 release (first 4 rows): largest relative RMS difference {:.4} ({})",
            worst.0, worst.1
        );
    }
    Ok(())
}

/// A fixture's tokens and prompt length: sequence.json, or prompt.json's prompt_ids (prompt only).
fn sequence(fixture: &Path) -> Result<(Vec<i32>, usize)> {
    #[derive(serde::Deserialize)]
    struct Sequence {
        tokens: Vec<i32>,
        prompt_len: usize,
    }
    let path = fixture.join("sequence.json");
    if path.exists() {
        let Sequence { tokens, prompt_len } = serde_json::from_slice(&std::fs::read(&path)?)
            .with_context(|| format!("invalid {}", path.display()))?;
        ensure!(
            (1..=tokens.len()).contains(&prompt_len),
            "sequence.json: prompt_len {prompt_len} for {} tokens",
            tokens.len()
        );
        return Ok((tokens, prompt_len));
    }
    let path = fixture.join("prompt.json");
    let v: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path)
            .with_context(|| format!("{}: no sequence.json or prompt.json", fixture.display()))?,
    )?;
    let ids: Vec<i32> = serde_json::from_value(v["prompt_ids"].clone())
        .with_context(|| format!("{}: prompt_ids", path.display()))?;
    let n = ids.len();
    Ok((ids, n))
}

fn prompt_of(fixture: &Path) -> Result<Vec<i32>> {
    let (tokens, pl) = sequence(fixture)?;
    Ok(tokens[..pl].to_vec())
}

/// Compare every stored score, including the target even when it falls outside the top K.
fn check_repeat(a: &Distributions, b: &Distributions) -> Result<()> {
    ensure!(
        a.meta.positions == b.meta.positions && a.meta.top_k == b.meta.top_k,
        "different score dimensions"
    );
    let k = a.meta.top_k;
    for i in 0..a.meta.positions {
        let rank = i * k..(i + 1) * k;
        ensure!(
            a.lse[i].to_bits() == b.lse[i].to_bits()
                && a.target[i].to_bits() == b.target[i].to_bits()
                && a.top_ids[rank.clone()] == b.top_ids[rank.clone()]
                && a.top_logits[rank.clone()]
                    .iter()
                    .zip(&b.top_logits[rank])
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
            "scores differ at position {i}"
        );
    }
    Ok(())
}

fn score(
    model: &Model,
    s: &quench6k_cuda::Stream,
    fixture: &Path,
    out: &Path,
    chunk: usize,
    limit: usize,
    dump: Option<PathBuf>,
    images: Option<&mv::ImageRows>,
) -> Result<Distributions> {
    let (mut tokens, prompt_len) = sequence(fixture)?;
    if limit > 0 {
        tokens.truncate(limit);
    }
    ensure!(
        tokens.len() >= 2,
        "{}: fewer than two tokens",
        fixture.display()
    );
    let prompt_len = prompt_len.min(tokens.len());
    let vocab = model.cfg.vocab;
    let head_rows = 64;
    let mut ws = Workspace::new(model, chunk, head_rows)?;
    ws.dump = dump;
    if let Some(r) = images {
        ws.image_rows = r.emb.addr();
    }
    let mut st = State::new(model, tokens.len() + 8, chunk)?;
    let p = tokens.len() - 1;
    let (mut lse, mut target, mut top_ids, mut top_logits) = (vec![], vec![], vec![], vec![]);
    let t0 = Instant::now();
    let mut at = 0;
    while at < p {
        let n = chunk.min(tokens.len() - at);
        let ids = match images {
            Some(r) => r.tokens(&tokens[at..at + n], at),
            None => tokens[at..at + n].to_vec(),
        };
        model.forward(&mut st, &ws, s, &ids)?;
        let rows = n.min(p - at);
        for r0 in (0..rows).step_by(head_rows) {
            let rr = head_rows.min(rows - r0);
            model.logits(&ws, s, r0, rr)?;
            s.upload_to(ws.targets, &tokens[at + r0 + 1..at + r0 + 1 + rr])?;
            k::row_lse(
                s, ws.logits, rr, vocab, vocab, ws.targets, ws.lse, ws.target,
            )?;
            k::topk(
                s, ws.logits, rr, vocab, vocab, TOP_K, false, ws.top_idx, ws.top_val,
            )?;
            lse.extend(s.download::<f32>(ws.lse, rr)?);
            target.extend(s.download::<f32>(ws.target, rr)?);
            top_ids.extend(s.download::<i32>(ws.top_idx, rr * TOP_K)?);
            top_logits.extend(s.download::<f32>(ws.top_val, rr * TOP_K)?);
        }
        at += n;
        eprint!(
            "\rscored {at}/{} ({:.0} tok/s)",
            tokens.len(),
            at as f64 / t0.elapsed().as_secs_f64()
        );
    }
    eprintln!();
    let secs = t0.elapsed().as_secs_f64();
    let mut extra = serde_json::Map::new();
    extra.insert("mode".into(), "teacher_forced".into());
    extra.insert("chunk".into(), chunk.into());
    extra.insert("mlp".into(), model.mlp.name().into());
    extra.insert("seconds".into(), ((secs * 10.0).round() / 10.0).into());
    let d = Distributions {
        meta: DistributionMeta {
            engine: "quench6k-muse".into(),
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
    let lp = d.logprob();
    let nll: f64 = lp.iter().map(|v| -v).sum::<f64>() / p as f64;
    let tail = prompt_len.saturating_sub(1)..p;
    let nll_c = if tail.is_empty() {
        f64::NAN
    } else {
        lp[tail.clone()].iter().map(|v| -v).sum::<f64>() / tail.len() as f64
    };
    let top1 = (0..p)
        .filter(|&q| d.top_ids[q * TOP_K] == tokens[q + 1])
        .count() as f64
        / p as f64;
    println!(
        "{}: {p} positions in {secs:.1}s ({:.0} tok/s), mean NLL {nll:.4} (completion {nll_c:.4}, ppl {:.3}), top-1 {top1:.3}",
        fixture.display(),
        tokens.len() as f64 / secs,
        nll.exp()
    );
    Ok(d)
}

fn decode_text(dir: &Path, ids: &[i32]) -> Option<String> {
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).ok()?;
    let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    tok.decode(&ids, false).ok()
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &Model,
    s: &quench6k_cuda::Stream,
    dir: &Path,
    prompt: &[i32],
    n: usize,
    chunk: usize,
    stop: &[i32],
    out: Option<&Path>,
    images: Option<&mv::ImageRows>,
) -> Result<()> {
    let mut ws = Workspace::new(model, chunk, 1)?;
    if let Some(r) = images {
        ws.image_rows = r.emb.addr();
    }
    let mut st = State::new(model, prompt.len() + n + 8, chunk)?;
    let t0 = Instant::now();
    let mut at = 0;
    let mut last = 0;
    while at < prompt.len() {
        let m = chunk.min(prompt.len() - at);
        let ids = match images {
            Some(r) => r.tokens(&prompt[at..at + m], at),
            None => prompt[at..at + m].to_vec(),
        };
        model.forward(&mut st, &ws, s, &ids)?;
        at += m;
        last = m - 1;
    }
    model.logits(&ws, s, last, 1)?;
    let mut next = model.argmax(&ws, s, 1)?[0];
    s.synchronize()?;
    let prefill = t0.elapsed().as_secs_f64();
    let mut completion = vec![next];
    let t1 = Instant::now();
    while completion.len() < n && !stop.contains(&next) {
        model.forward(&mut st, &ws, s, &[next])?;
        model.logits(&ws, s, 0, 1)?;
        next = model.argmax(&ws, s, 1)?[0];
        completion.push(next);
    }
    let decode = t1.elapsed().as_secs_f64();
    eprintln!(
        "prefill {} tokens in {prefill:.2}s ({:.0} tok/s); decode {} tokens in {decode:.2}s ({:.1} tok/s)",
        prompt.len(),
        prompt.len() as f64 / prefill,
        completion.len() - 1,
        (completion.len() - 1) as f64 / decode.max(1e-9)
    );
    println!("{}", serde_json::to_string(&completion)?);
    if let Some(text) = decode_text(dir, &completion) {
        println!("{text}");
    }
    if let Some(o) = out {
        std::fs::write(
            o,
            serde_json::to_vec(&serde_json::json!({"prompt": prompt, "completion": completion}))?,
        )?;
    }
    Ok(())
}
