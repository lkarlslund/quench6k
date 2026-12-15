//! Oracle distributions (`oracle.distributions/1`) and the correctness gate of dev/GOAL.md §1.
//!
//! A distribution file pair `<stem>.json` + `<stem>.bin` describes, for each of `positions` P
//! teacher-forced positions, the log-sum-exp of the logits, the logit of the sequence's next token,
//! and the top-K token IDs and logits. Position `p` predicts token `p + 1` of the fixture sequence.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DistributionMeta {
    pub engine: String,
    pub format: String,
    pub positions: usize,
    pub prompt_len: usize,
    pub top_k: usize,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

pub struct Distributions {
    pub meta: DistributionMeta,
    pub lse: Vec<f32>,
    pub target: Vec<f32>,
    pub top_ids: Vec<i32>,
    pub top_logits: Vec<f32>,
}

impl Distributions {
    pub fn load(stem: &Path) -> Result<Self> {
        let meta: DistributionMeta = serde_json::from_slice(
            &std::fs::read(stem.with_extension("json"))
                .with_context(|| format!("reading {}.json", stem.display()))?,
        )?;
        ensure!(
            meta.format == "oracle.distributions/1",
            "{}: unsupported format {}",
            stem.display(),
            meta.format
        );
        let raw = std::fs::read(stem.with_extension("bin"))
            .with_context(|| format!("reading {}.bin", stem.display()))?;
        let (p, k) = (meta.positions, meta.top_k);
        ensure!(p > 0 && k > 0, "{}: empty distribution", stem.display());
        let expected = k
            .checked_add(1)
            .and_then(|n| n.checked_mul(p))
            .and_then(|n| n.checked_mul(8))
            .context("distribution dimensions overflow")?;
        ensure!(
            raw.len() == expected,
            "{}.bin has {} bytes, expected {expected}",
            stem.display(),
            raw.len()
        );
        let words: Vec<[u8; 4]> = raw.chunks_exact(4).map(|c| c.try_into().unwrap()).collect();
        let f = |r: std::ops::Range<usize>| {
            words[r]
                .iter()
                .map(|w| f32::from_le_bytes(*w))
                .collect::<Vec<_>>()
        };
        let top_ids = words[2 * p..2 * p + p * k]
            .iter()
            .map(|w| i32::from_le_bytes(*w))
            .collect();
        Ok(Self {
            lse: f(0..p),
            target: f(p..2 * p),
            top_ids,
            top_logits: f(2 * p + p * k..2 * p + 2 * p * k),
            meta,
        })
    }

    /// Validate the stored rankings against the same logits used for teacher forcing.
    pub fn validate(&self, tokens: &[i32], prompt_len: usize) -> Result<()> {
        let (p, k) = (self.meta.positions, self.meta.top_k);
        ensure!(
            p > 0 && k > 0 && tokens.len().checked_sub(1) == Some(p),
            "invalid distribution dimensions"
        );
        ensure!(
            (1..=tokens.len()).contains(&prompt_len) && self.meta.prompt_len == prompt_len,
            "prompt length {} differs from fixture {prompt_len} or is invalid",
            self.meta.prompt_len
        );
        ensure!(
            self.lse.len() == p
                && self.target.len() == p
                && p.checked_mul(k) == Some(self.top_ids.len())
                && self.top_logits.len() == self.top_ids.len(),
            "incomplete distribution"
        );
        let mut sorted = Vec::with_capacity(k);
        for (i, &token) in tokens[1..].iter().enumerate() {
            let ids = &self.top_ids[i * k..(i + 1) * k];
            let logits = &self.top_logits[i * k..(i + 1) * k];
            let (lse, target) = (self.lse[i], self.target[i]);
            ensure!(
                lse.is_finite() && target.is_finite() && logits.iter().all(|v| v.is_finite()),
                "non-finite score at position {i}"
            );
            sorted.clear();
            sorted.extend_from_slice(ids);
            sorted.sort_unstable();
            ensure!(
                token >= 0 && sorted[0] >= 0 && sorted.windows(2).all(|w| w[0] != w[1]),
                "invalid token IDs at position {i}"
            );
            ensure!(
                logits[0] <= lse && logits.windows(2).all(|w| w[0] >= w[1]),
                "inconsistent top logits at position {i}"
            );
            // A missing target may tie the last ranked token.
            let consistent = match ids.iter().position(|&id| id == token) {
                Some(j) => logits[j] == target,
                None => target <= logits[k - 1],
            };
            ensure!(
                consistent,
                "target logit disagrees with ranking at position {i}"
            );
        }
        Ok(())
    }

    pub fn save(&self, stem: &Path) -> Result<()> {
        let mut bytes = Vec::with_capacity(4 * (self.lse.len() * 2 + self.top_ids.len() * 2));
        for v in self.lse.iter().chain(&self.target) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.top_ids {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.top_logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(stem.with_extension("bin"), bytes)?;
        std::fs::write(
            stem.with_extension("json"),
            serde_json::to_string_pretty(&self.meta)? + "\n",
        )?;
        Ok(())
    }

    /// Log-probability of the sequence token at each position.
    pub fn logprob(&self) -> Vec<f64> {
        self.target
            .iter()
            .zip(&self.lse)
            .map(|(t, l)| (*t as f64) - (*l as f64))
            .collect()
    }

    pub fn top1(&self, position: usize) -> i32 {
        self.top_ids[position * self.meta.top_k]
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Spread {
    pub mean: f64,
    pub p99: f64,
    pub max: f64,
}

/// Distribution of |a - b| over paired values.
pub fn spread(a: &[f64], b: &[f64]) -> Spread {
    let mut d: Vec<f64> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect();
    if d.is_empty() {
        return Spread::default();
    }
    d.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    // Linear interpolation between order statistics, as numpy's default percentile.
    let rank = 0.99 * (d.len() - 1) as f64;
    let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
    let p99 = d[lo] + (d[hi] - d[lo]) * (rank - lo as f64);
    Spread {
        mean,
        p99,
        max: *d.last().unwrap(),
    }
}

#[derive(Debug, Serialize)]
pub struct RegionVerdict {
    pub region: &'static str,
    pub positions: usize,
    pub floor: Spread,
    pub vs_a: Spread,
    pub vs_b: Spread,
    pub bound_mean: f64,
    pub bound_p99: f64,
    pub top1_agree_a: f64,
    pub pass: bool,
}

#[derive(Debug, Serialize)]
pub struct FixtureVerdict {
    pub fixture: String,
    pub regions: Vec<RegionVerdict>,
    pub pass: bool,
}

/// Applies the dev/GOAL.md gate to a teacher-forced candidate against fixture references A and B.
pub fn gate(fixture: &Path, candidate: &Distributions) -> Result<FixtureVerdict> {
    gate_with(fixture, candidate, "llama-w4a4", "llama-q8")
}

/// [`gate`] against references A and B stored as `<fixture>/<ref_a>` and `<fixture>/<ref_b>`.
pub fn gate_with(
    fixture: &Path,
    candidate: &Distributions,
    ref_a: &str,
    ref_b: &str,
) -> Result<FixtureVerdict> {
    #[derive(Deserialize)]
    struct Sequence {
        tokens: Vec<i32>,
        prompt_len: usize,
    }
    let seq: Sequence = serde_json::from_slice(&std::fs::read(fixture.join("sequence.json"))?)?;
    let a = Distributions::load(&fixture.join(ref_a))?;
    let b = Distributions::load(&fixture.join(ref_b))?;
    for (name, dist) in [(ref_a, &a), (ref_b, &b), ("candidate", candidate)] {
        dist.validate(&seq.tokens, seq.prompt_len)
            .with_context(|| format!("{}: {name}", fixture.display()))?;
    }
    let p = a.meta.positions;
    let (la, lb, lc) = (a.logprob(), b.logprob(), candidate.logprob());
    let split = seq.prompt_len - 1;
    let mut regions = Vec::new();
    for (region, range) in [("prompt", 0..split), ("completion", split..p)] {
        if range.is_empty() {
            continue;
        }
        let r = range.clone();
        let floor = spread(&la[r.clone()], &lb[r.clone()]);
        let vs_a = spread(&lc[r.clone()], &la[r.clone()]);
        let vs_b = spread(&lc[r.clone()], &lb[r.clone()]);
        let bound_mean = (2.0 * floor.mean).max(0.01);
        let bound_p99 = (2.0 * floor.p99).max(0.05);
        let pass = vs_a.mean.min(vs_b.mean) <= bound_mean && vs_a.p99.min(vs_b.p99) <= bound_p99;
        let agree = r
            .clone()
            .filter(|&i| candidate.top1(i) == a.top1(i))
            .count() as f64
            / r.len() as f64;
        regions.push(RegionVerdict {
            region,
            positions: r.len(),
            floor,
            vs_a,
            vs_b,
            bound_mean,
            bound_p99,
            top1_agree_a: agree,
            pass,
        });
    }
    let pass = regions.iter().all(|r| r.pass);
    Ok(FixtureVerdict {
        fixture: fixture.file_name().unwrap().to_string_lossy().into_owned(),
        regions,
        pass,
    })
}

/// The fixture directories under `root` (each with a `sequence.json`).
pub fn fixtures(root: &Path) -> Result<Vec<PathBuf>> {
    let mut dirs = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let dir = entry?.path();
        if dir.metadata()?.is_dir() && dir.join("sequence.json").try_exists()? {
            dirs.push(dir);
        }
    }
    dirs.sort();
    Ok(dirs)
}
