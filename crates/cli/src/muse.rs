//! Commands for Meta Muse Glimmer 1.5 (the ModelOpt NVFP4 package): text, and image input through the vision
//! encoder (`--image`, or a fixture's reference pixel arrays).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use quench6k_cuda::kernels as k;
use quench6k_cuda::muse as mk;
use quench6k_engine::checkpoint::{Checkpoint, DType};
use quench6k_engine::flint::modelopt::{self, QuantConfig};
use quench6k_engine::muse::forward::{self as mf, MAX_STEP, State, TOP_K, Workspace};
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
        /// An abliteration edit file (or its directory), applied at run time (QUENCH6K_ADAPTER_SCALE: its
        /// scale, default 1; 0 runs the base model with the edit loaded).
        #[arg(long)]
        adapter: Option<PathBuf>,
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
        /// An abliteration edit file (or its directory), as for score.
        #[arg(long)]
        adapter: Option<PathBuf>,
        #[command(flatten)]
        img: ImageArgs,
    },
    /// Invariance checks of the serving API, bitwise: per prompt greedy decoding alone, then all prompts in
    /// batched steps, then verification-style steps of --rows rows with truncation after a random number of
    /// kept rows (alone and batched), then a teacher-forced prefill of prompt + completion (canonical chunks of
    /// --chunk), then a rewind to the prompt's snapshot after the rings have moved on: every token, every logit
    /// row and the caches must be identical.
    BatchCheck {
        #[arg(long)]
        model: PathBuf,
        /// Fixture directories (their sequence.json / prompt.json prompt).
        #[arg(long, num_args = 1..)]
        fixture: Vec<PathBuf>,
        #[arg(long, default_value_t = 128)]
        n: usize,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
        /// Rows of the verification-style steps.
        #[arg(long, default_value_t = 16)]
        rows: usize,
        #[arg(long)]
        mlp: Option<String>,
        #[arg(long)]
        layers: Option<usize>,
        /// An abliteration edit file (or its directory): the odd sequences run adapted (scale 1), mixed with
        /// base ones in the batched steps.
        #[arg(long)]
        adapter: Option<PathBuf>,
    },
    /// Speed: prefill of a prompt of --ctx tokens (from a fixture's prompt, repeated) in steps of --chunk, then
    /// --n greedy decode steps; one line per context with the GPU's clock, temperature and power.
    Bench {
        #[arg(long)]
        model: PathBuf,
        /// Token source (a fixture directory); its prompt is repeated to the context wanted.
        #[arg(long)]
        source: PathBuf,
        /// Contexts (prompt tokens).
        #[arg(long, value_delimiter = ',', default_values_t = [128usize, 8192])]
        ctx: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        n: usize,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
        /// Sequences decoding together (the same prompt in each).
        #[arg(long, default_value_t = 1)]
        seqs: usize,
        #[arg(long)]
        mlp: Option<String>,
        /// Print the first decoded tokens as text (a sanity check of the output).
        #[arg(long)]
        show: bool,
        /// Per-op GPU times of prefill and decode (needs QUENCH6K_MUSE_PROF=1: eager steps).
        #[arg(long)]
        prof: bool,
        /// An abliteration edit file (or its directory): every sequence adapted (QUENCH6K_ADAPTER_SCALE as for
        /// score).
        #[arg(long)]
        adapter: Option<PathBuf>,
    },
    /// Speculative decoding with the DFlash2 drafter checked against plain greedy decoding: per fixture (and with
    /// --batch all fixtures decoding together) the drafted output must equal the plain output token for token.
    /// Reports tokens per verification beside vLLM's DFlash run of the same prompt (the fixture's
    /// chat-dflash.json, whose prompt and completion length are used when present).
    SpecCheck {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        drafter: PathBuf,
        #[arg(long, num_args = 1..)]
        fixture: Vec<PathBuf>,
        /// Tokens per fixture (0: the vLLM run's completion length, else 256).
        #[arg(long, default_value_t = 0)]
        n: usize,
        /// Drafts verified per round: counts 1..15 or p<cutoff> (drafts while the product of their probabilities
        /// stays at or above the cutoff).
        #[arg(long, value_delimiter = ',', default_values_t = [String::from("15")])]
        width: Vec<String>,
        /// An abliteration edit, run at scale 1 (QUENCH6K_ADAPTER_SCALE): spec-check on the even fixtures (the odd
        /// ones base, mixed in batched steps), spec-bench on every sequence.
        #[arg(long)]
        adapter: Option<PathBuf>,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
        #[arg(long)]
        batch: bool,
        #[arg(long)]
        mlp: Option<String>,
    },
    /// Decoding speed with and without the DFlash2 drafter at given contexts (each source's prompt after filler
    /// tokens), outputs checked identical.
    SpecBench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        drafter: PathBuf,
        #[arg(long, num_args = 1..)]
        source: Vec<PathBuf>,
        /// A fixture whose (long) prompt fills the context before each source's prompt.
        #[arg(long)]
        filler: PathBuf,
        #[arg(long, value_delimiter = ',', default_values_t = [0usize, 4096])]
        ctx: Vec<usize>,
        #[arg(long, default_value_t = 256)]
        n: usize,
        #[arg(long, value_delimiter = ',', default_values_t = [String::from("15")])]
        width: Vec<String>,
        /// An abliteration edit, run at scale 1 (QUENCH6K_ADAPTER_SCALE): spec-check on the even fixtures (the odd
        /// ones base, mixed in batched steps), spec-bench on every sequence.
        #[arg(long)]
        adapter: Option<PathBuf>,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
    },
    /// The drafter's inputs and outputs at cut points of fixtures' sequences, for the FP32 reference
    /// (tools/ref/muse_dflash_ref.py).
    DraftDump {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        drafter: PathBuf,
        #[arg(long, num_args = 1..)]
        fixture: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4)]
        cuts: usize,
        #[arg(long, default_value_t = 37)]
        step: usize,
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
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
            adapter,
            img,
        } => {
            ensure!(
                repeat > 0 && !fixture.is_empty(),
                "score needs at least one fixture and a positive repeat count"
            );
            let (m, s) = load_with(&model, mlp.as_deref(), layers, adapter.as_deref())?;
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
        MuseCmd::BatchCheck {
            model,
            fixture,
            n,
            chunk,
            rows,
            mlp,
            layers,
            adapter,
        } => {
            ensure!((1..=8).contains(&fixture.len()), "1 to 8 fixtures");
            ensure!((2..=MAX_STEP).contains(&rows), "--rows 2 to {MAX_STEP}");
            let (m, s) = load_with(&model, mlp.as_deref(), layers, adapter.as_deref())?;
            let prompts = fixture
                .iter()
                .map(|f| {
                    Ok((
                        f.file_name()
                            .map(|x| x.to_string_lossy().to_string())
                            .unwrap_or_default(),
                        prompt_of(f)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let ok = batch_check(&m, &s, &prompts, n, chunk, rows)?;
            println!(
                "{}",
                if ok {
                    "batch-check: all identical"
                } else {
                    "batch-check: DIFFERENCES"
                }
            );
            ensure!(ok, "batch-check found differences");
            Ok(())
        }
        MuseCmd::Bench {
            model,
            source,
            ctx,
            n,
            chunk,
            seqs,
            mlp,
            show,
            prof,
            adapter,
        } => {
            let (m, s) = load_with(&model, mlp.as_deref(), None, adapter.as_deref())?;
            let src = prompt_of(&source)?;
            bench(&m, &s, &model, &src, &ctx, n, chunk, seqs, show, prof)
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
            adapter,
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
            let (m, s) = load_with(&model, mlp.as_deref(), layers, adapter.as_deref())?;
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
                    (prompt, Some(Arc::new(r)))
                }
            };
            generate(&m, &s, &model, &prompt, n, chunk, &stop, out.as_deref(), images.as_ref())
        }
        MuseCmd::SpecCheck {
            model,
            drafter,
            fixture,
            n,
            width,
            adapter,
            chunk,
            batch,
            mlp,
        } => {
            let widths = width.iter().map(|w| super::muse_spec::Width::parse(w)).collect::<Result<Vec<_>>>()?;
            super::muse_spec::spec_check(&model, &drafter, &fixture, n, &widths, chunk, batch, mlp.as_deref(), adapter.as_deref())
        }
        MuseCmd::SpecBench {
            model,
            drafter,
            source,
            filler,
            ctx,
            n,
            width,
            adapter,
            chunk,
        } => {
            let widths = width.iter().map(|w| super::muse_spec::Width::parse(w)).collect::<Result<Vec<_>>>()?;
            super::muse_spec::spec_bench(&model, &drafter, &source, &filler, &ctx, n, &widths, chunk, adapter.as_deref())
        }
        MuseCmd::DraftDump {
            model,
            drafter,
            fixture,
            out,
            cuts,
            step,
            chunk,
        } => super::muse_spec::draft_dump(&model, &drafter, &fixture, &out, cuts, step, chunk),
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
pub(crate) fn fixture_images(
    dir: &Path,
    s: &quench6k_cuda::Stream,
    fixture: &Path,
    img: &ImageArgs,
    vision: &mut Option<mv::Vision>,
    tokens: &[i32],
) -> Result<Option<Arc<mv::ImageRows>>> {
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
    Ok(Some(Arc::new(mv::ImageRows::new(e, tokens)?)))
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

pub(crate) fn load(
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

/// The model for the server (MLP activations from QUENCH6K_MUSE_MLP or the default), with an abliteration
/// edit file as its overlay.
pub(crate) fn load_serve(dir: &Path, adapter: Option<&Path>) -> Result<(Model, quench6k_cuda::Stream)> {
    load_with(dir, None, None, adapter)
}

pub(crate) fn load_with(dir: &Path, mlp: Option<&str>, layers: Option<usize>, adapter: Option<&Path>) -> Result<(Model, quench6k_cuda::Stream)> {
    let (mut m, s) = load(dir, mlp, layers)?;
    if let Some(a) = adapter {
        let o = quench6k_engine::muse::overlay::Overlay::load(a, &m, &s)?;
        let e = o.edited();
        eprintln!(
            "adapter {}: projection overlay on {} writers ({} attention, {} MLP; layers {}-{})",
            a.display(),
            e.len(),
            e.iter().filter(|w| !w.1).count(),
            e.iter().filter(|w| w.1).count(),
            e.first().map_or(0, |w| w.0),
            e.last().map_or(0, |w| w.0)
        );
        m.overlay = Some(o);
    }
    Ok((m, s))
}

/// The overlay scale of the commands' sequences: 1 with an overlay loaded (QUENCH6K_ADAPTER_SCALE: another
/// scale, e.g. 0 for the base model with it loaded), else 0.
pub(crate) fn overlay_scale(m: &Model) -> f32 {
    let set = std::env::var("QUENCH6K_ADAPTER_SCALE").ok().and_then(|v| v.parse().ok());
    if m.overlay.is_some() { set.unwrap_or(1.0) } else { 0.0 }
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
    let ring = cfg.window + MAX_STEP + mf::RING_MARGIN;
    let kv = p.global_kv_per_pos * ctx + p.sliding_kv_per_slot * ring;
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
pub(crate) fn sequence(fixture: &Path) -> Result<(Vec<i32>, usize)> {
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

pub(crate) fn prompt_of(fixture: &Path) -> Result<Vec<i32>> {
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

#[allow(clippy::too_many_arguments)]
fn score(
    model: &Model,
    s: &quench6k_cuda::Stream,
    fixture: &Path,
    out: &Path,
    chunk: usize,
    limit: usize,
    dump: Option<PathBuf>,
    images: Option<&Arc<mv::ImageRows>>,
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
    let mut st = State::new(model, tokens.len() + 8, s)?;
    st.set_overlay_scale(overlay_scale(model), s)?;
    st.images = images.map(|r| r.clone() as Arc<dyn mf::ImageRows>);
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
    images: Option<&Arc<mv::ImageRows>>,
) -> Result<()> {
    let ws = Workspace::new(model, chunk, 1)?;
    let mut st = State::new(model, prompt.len() + n + 8, s)?;
    st.set_overlay_scale(overlay_scale(model), s)?;
    st.images = images.map(|r| r.clone() as Arc<dyn mf::ImageRows>);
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

/// Checksums of logit rows row0 .. row0 + rows.
fn logit_sums(
    m: &Model,
    ws: &Workspace,
    s: &quench6k_cuda::Stream,
    rows: usize,
) -> Result<Vec<u64>> {
    let v = m.cfg.vocab;
    (0..rows)
        .map(|r| quench6k_cuda::device_checksum(ws.logits + (r * v * 4) as u64, v * 4, s))
        .collect()
}

/// A prompt prefilled in steps of `chunk`; the logits of its last row.
fn prefill(
    m: &Model,
    ws: &Workspace,
    s: &quench6k_cuda::Stream,
    st: &mut State,
    prompt: &[i32],
    chunk: usize,
) -> Result<()> {
    let mut at = 0;
    let mut last = 0;
    while at < prompt.len() {
        let c = chunk.min(ws.chunk).min(prompt.len() - at);
        m.forward(st, ws, s, &prompt[at..at + c])?;
        at += c;
        last = c - 1;
    }
    m.logits(ws, s, last, 1)
}

/// A small deterministic generator for the kept-row counts.
fn lcg(x: &mut u64) -> u64 {
    *x = x
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *x >> 33
}

fn batch_check(
    m: &Model,
    s: &quench6k_cuda::Stream,
    prompts: &[(String, Vec<i32>)],
    n: usize,
    chunk: usize,
    rows: usize,
) -> Result<bool> {
    let k = prompts.len();
    let cap = prompts.iter().map(|p| p.1.len()).max().unwrap_or(0) + n + 2 * MAX_STEP + 8;
    let ws = Workspace::with_seqs(m, chunk.max(k * MAX_STEP), k * MAX_STEP, k)?;
    let mut ok = true;
    let mut states = Vec::with_capacity(k);
    let mut saved = Vec::with_capacity(k);
    let mut firsts = Vec::with_capacity(k);
    // With an overlay, the odd sequences run adapted.
    let scale_of = |i: usize| if m.overlay.is_some() && i % 2 == 1 { 1.0 } else { 0.0 };
    for (i, (name, prompt)) in prompts.iter().enumerate() {
        let mut st = State::growable(m, cap, s)?;
        st.set_overlay_scale(scale_of(i), s)?;
        prefill(m, &ws, s, &mut st, prompt, chunk)?;
        firsts.push(m.argmax(&ws, s, 1)?[0]);
        saved.push(st.save(s)?);
        states.push(st);
        println!("{name}: prompt {} tokens{}", prompt.len(), if scale_of(i) != 0.0 { " (adapted)" } else { "" });
    }
    // Alone: n greedy tokens per sequence, a checksum of every logit row.
    let mut alone: Vec<(Vec<i32>, Vec<u64>)> = Vec::with_capacity(k);
    let t0 = Instant::now();
    for (i, st) in states.iter_mut().enumerate() {
        st.restore(&saved[i], s)?;
        let mut out = vec![firsts[i]];
        let mut sums = Vec::new();
        while out.len() < n {
            m.forward(st, &ws, s, &[*out.last().unwrap()])?;
            m.logits(&ws, s, 0, 1)?;
            sums.extend(logit_sums(m, &ws, s, 1)?);
            out.push(m.argmax(&ws, s, 1)?[0]);
        }
        alone.push((out, sums));
    }
    let alone_secs = t0.elapsed().as_secs_f64();
    let caches: Vec<Vec<u64>> = states
        .iter()
        .map(|st| st.checksums(s))
        .collect::<Result<_>>()?;
    // Together: one batched step per token.
    for (i, st) in states.iter_mut().enumerate() {
        st.restore(&saved[i], s)?;
    }
    let t1 = Instant::now();
    let mut outs: Vec<Vec<i32>> = firsts.iter().map(|&f| vec![f]).collect();
    for step in 0..n - 1 {
        let feeds: Vec<[i32; 1]> = outs.iter().map(|o| [*o.last().unwrap()]).collect();
        let refs: Vec<&[i32]> = feeds.iter().map(|f| &f[..]).collect();
        let mut sts: Vec<&mut State> = states.iter_mut().collect();
        m.step(&mut sts, &ws, s, &refs)?;
        m.logits(&ws, s, 0, k)?;
        let sums = logit_sums(m, &ws, s, k)?;
        let picks = m.argmax(&ws, s, k)?;
        for i in 0..k {
            if sums[i] != alone[i].1[step] || picks[i] != alone[i].0[step + 1] {
                if ok {
                    println!("{}: batched step {step} differs from alone", prompts[i].0);
                }
                ok = false;
            }
            outs[i].push(picks[i]);
        }
    }
    let together_secs = t1.elapsed().as_secs_f64();
    for (i, st) in states.iter().enumerate() {
        if st.checksums(s)? != caches[i] {
            println!("{}: caches after batched steps differ", prompts[i].0);
            ok = false;
        }
    }
    println!(
        "alone {:.1} tok/s, {k} together {:.1} tok/s: {}",
        (k * (n - 1)) as f64 / alone_secs,
        (k * (n - 1)) as f64 / together_secs,
        if ok { "identical" } else { "DIFFERENT" }
    );
    // Verification-style steps: [pending, the next rows - 1 tokens of the alone run], keep a random 1 ..= rows,
    // truncate; every row's logits as alone. Alone (one sequence per step) and batched.
    for batched in [false, true] {
        for (i, st) in states.iter_mut().enumerate() {
            st.restore(&saved[i], s)?;
        }
        let mut done = vec![0usize; k]; // tokens of the alone run consumed (the pending one is alone[i].0[done])
        let mut rng = 0x1234_5678u64;
        let mut steps = 0;
        let mut good = true;
        while done.iter().any(|&d| d + 1 < n) {
            let act: Vec<usize> = (0..k).filter(|&i| done[i] + 1 < n).collect();
            let feeds: Vec<Vec<i32>> = act
                .iter()
                .map(|&i| {
                    let r = rows.min(n - 1 - done[i]);
                    alone[i].0[done[i]..done[i] + r].to_vec()
                })
                .collect();
            let groups: Vec<Vec<usize>> = if batched {
                vec![(0..act.len()).collect()]
            } else {
                (0..act.len()).map(|j| vec![j]).collect()
            };
            for g in groups {
                let refs: Vec<&[i32]> = g.iter().map(|&j| feeds[j].as_slice()).collect();
                let total: usize = refs.iter().map(|r| r.len()).sum();
                {
                    let mut sts: Vec<&mut State> = Vec::new();
                    for (i, st) in states.iter_mut().enumerate() {
                        if g.iter().any(|&j| act[j] == i) {
                            sts.push(st);
                        }
                    }
                    m.step(&mut sts, &ws, s, &refs)?;
                }
                m.logits(&ws, s, 0, total)?;
                let sums = logit_sums(m, &ws, s, total)?;
                let mut row = 0;
                for &j in &g {
                    let i = act[j];
                    let r = feeds[j].len();
                    for q in 0..r {
                        if sums[row + q] != alone[i].1[done[i] + q] {
                            good = false;
                        }
                    }
                    row += r;
                    let keep = 1 + (lcg(&mut rng) as usize) % r;
                    let st = &mut states[i];
                    let back = st.pos - (r - keep);
                    st.truncate(back)?;
                    done[i] += keep;
                }
            }
            steps += 1;
        }
        println!(
            "verification steps of up to {rows} rows ({}): {steps} steps, {}",
            if batched { "batched" } else { "alone" },
            if good { "identical" } else { "DIFFERENT" }
        );
        ok &= good;
    }
    // Canonical prefill: prompt + completion teacher-forced in steps of `chunk`; the completion rows' logits
    // and argmax as decoded.
    for (i, (name, prompt)) in prompts.iter().enumerate() {
        let mut st = State::growable(m, cap, s)?;
        st.set_overlay_scale(scale_of(i), s)?;
        let mut seq = prompt.clone();
        seq.extend_from_slice(&alone[i].0[..n - 1]);
        let mut at = 0;
        let mut good = true;
        while at < seq.len() {
            let c = chunk.min(seq.len() - at);
            m.forward(&mut st, &ws, s, &seq[at..at + c])?;
            // Rows at positions >= prompt.len(): logits of completion token q + 1 (q = position - prompt.len()).
            let lo = prompt.len().max(at);
            let mut p = lo;
            while p < at + c {
                let rr = (at + c - p).min(ws.head_rows);
                m.logits(&ws, s, p - at, rr)?;
                let sums = logit_sums(m, &ws, s, rr)?;
                let picks = m.argmax(&ws, s, rr)?;
                for q in 0..rr {
                    let c_idx = p + q - prompt.len();
                    if sums[q] != alone[i].1[c_idx] || picks[q] != alone[i].0[c_idx + 1] {
                        good = false;
                    }
                }
                p += rr;
            }
            at += c;
        }
        println!(
            "{name}: prefill of prompt + completion in steps of {chunk}: {}",
            if good { "identical" } else { "DIFFERENT" }
        );
        ok &= good;
    }
    // Rewind after the rings moved on: a snapshot at the prompt's end, the completion, then the prompt plus
    // its first token again (reuses the prompt from the snapshot) and the decode once more. With an overlay,
    // also for the first adapted sequence.
    for i in 0..k.min(if m.overlay.is_some() { 2 } else { 1 }) {
        let (name, prompt) = &prompts[i];
        let st = &mut states[i];
        st.restore(&saved[i], s)?;
        st.snapshot(s)?;
        let mut out = vec![firsts[i]];
        while out.len() < n {
            m.forward(st, &ws, s, &[*out.last().unwrap()])?;
            m.logits(&ws, s, 0, 1)?;
            out.push(m.argmax(&ws, s, 1)?[0]);
        }
        let mut again = prompt.clone();
        again.push(firsts[i]);
        let b = st.rewind(&again, &[], s)?;
        let mut good = b == prompt.len();
        let mut out2 = vec![firsts[i]];
        let mut sums = Vec::new();
        if good {
            while out2.len() < n {
                m.forward(st, &ws, s, &[*out2.last().unwrap()])?;
                m.logits(&ws, s, 0, 1)?;
                sums.extend(logit_sums(m, &ws, s, 1)?);
                out2.push(m.argmax(&ws, s, 1)?[0]);
            }
            good = out2 == alone[i].0 && sums == alone[i].1;
        }
        println!(
            "{name}: rewind to {b} of {} (snapshots {:?}) after {} decoded positions: {}",
            again.len(),
            st.snapshots(),
            n - 1,
            if good { "identical" } else { "DIFFERENT" }
        );
        ok &= good;
    }
    Ok(ok)
}

pub(crate) fn gpu_line() -> String {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=clocks.sm,temperature.gpu,power.draw,power.limit,clocks_throttle_reasons.active", "--format=csv,noheader"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn bench(
    m: &Model,
    s: &quench6k_cuda::Stream,
    dir: &Path,
    src: &[i32],
    ctxs: &[usize],
    n: usize,
    chunk: usize,
    seqs: usize,
    show: bool,
    prof: bool,
) -> Result<()> {
    use quench6k_engine::muse::forward::prof as pf;
    ensure!(!src.is_empty() && seqs >= 1, "empty token source");
    let ws = Workspace::with_seqs(m, chunk.max(seqs), seqs.max(1) * MAX_STEP, seqs)?;
    for &ctx in ctxs {
        let prompt: Vec<i32> = src.iter().copied().cycle().take(ctx.max(1)).collect();
        let mut states = Vec::with_capacity(seqs);
        let mut first = 0;
        let mut pre = 0.0;
        for j in 0..seqs {
            let mut st = State::growable(m, prompt.len() + n + 8, s)?;
            st.set_overlay_scale(overlay_scale(m), s)?;
            st.reserve(prompt.len() + n + 8)?;
            s.synchronize()?;
            let t0 = Instant::now();
            prefill(m, &ws, s, &mut st, &prompt, chunk)?;
            first = m.argmax(&ws, s, 1)?[0];
            if j == 0 {
                pre = t0.elapsed().as_secs_f64();
            }
            states.push(st);
        }
        if prof {
            println!("prefill ops:\n{}", pf::report());
            pf::reset();
        }
        let g0 = gpu_line();
        let mut outs: Vec<Vec<i32>> = vec![vec![first]; seqs];
        let t1 = Instant::now();
        for _ in 0..n {
            let feeds: Vec<[i32; 1]> = outs.iter().map(|o| [*o.last().unwrap()]).collect();
            let refs: Vec<&[i32]> = feeds.iter().map(|f| &f[..]).collect();
            if seqs == 1 {
                m.forward(&mut states[0], &ws, s, refs[0])?;
            } else {
                let mut sts: Vec<&mut State> = states.iter_mut().collect();
                m.step(&mut sts, &ws, s, &refs)?;
            }
            m.logits(&ws, s, 0, seqs)?;
            let picks = m.argmax(&ws, s, seqs)?;
            for (o, p) in outs.iter_mut().zip(picks) {
                o.push(p);
            }
        }
        let dec = t1.elapsed().as_secs_f64();
        let g1 = gpu_line();
        println!(
            "ctx {ctx:>7}: prefill {:.0} tok/s ({pre:.2} s); decode {seqs} x {n}: {:.1} tok/s per sequence, {:.1} total | gpu before [{g0}] after [{g1}]",
            prompt.len() as f64 / pre,
            n as f64 / dec,
            (seqs * n) as f64 / dec
        );
        if prof {
            println!("decode ops:\n{}", pf::report());
            pf::reset();
        }
        if show && let Some(t) = decode_text(dir, &outs[0][..outs[0].len().min(48)]) {
            println!("  text: {:?}", t);
        }
    }
    Ok(())
}
