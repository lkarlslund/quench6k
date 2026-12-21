//! Commands for Meta Muse Glimmer 1.5 (the ModelOpt NVFP4 package; text only so far).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use quench6k_cuda::kernels as k;
use quench6k_cuda::muse as mk;
use quench6k_engine::checkpoint::{Checkpoint, DType};
use quench6k_engine::flint::modelopt::{self, QuantConfig};
use quench6k_engine::muse::forward::{State, TOP_K, Workspace};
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
    },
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
        } => {
            ensure!(
                repeat > 0 && !fixture.is_empty(),
                "score needs at least one fixture and a positive repeat count"
            );
            let (m, s) = load(&model, mlp.as_deref(), layers)?;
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
                let first = score(
                    &m,
                    &s,
                    f,
                    &out.join(format!("{name}{suffix}")),
                    chunk,
                    limit,
                    dump_dir,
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
            generate(&m, &s, &model, &prompt, n, chunk, &stop, out.as_deref())
        }
    }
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
    let mut st = State::new(model, tokens.len() + 8, chunk)?;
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
) -> Result<()> {
    let ws = Workspace::new(model, chunk, 1)?;
    let mut st = State::new(model, prompt.len() + n + 8, chunk)?;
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
