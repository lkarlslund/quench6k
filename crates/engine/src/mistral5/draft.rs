//! The draft head: the output head the MTP layer drafts with. Verification always uses the full head, so the
//! draft head changes only which drafts are proposed (how many are accepted), never the output.
//!
//! - `full`: the model's head (BF16, every token).
//! - `bf16`: the rows of the draft vocabulary only, BF16 as stored. A draft is then always a token of that
//!   vocabulary, and its stated probability is the softmax over those rows.
//! - `mx`: those rows quantized to MXFP8 (E4M3 codes with an E8M0 scale per 32 values; rounded to nearest),
//!   about half the bytes again.
//!
//! The draft vocabulary (`draft-vocab.bin`, written by `tools/mistral5_draft_vocab.py`) lists token ids by
//! how often they occur in public code, documentation, JSON and English and Danish text. It is stored in
//! tiers: the first `rows` of it are the special ids (every id below 1000) and the most frequent others.

use anyhow::{Context, Result, bail, ensure};

use super::{bf16_to_f32, e4m3_code};

static VOCAB: &[u8] = include_bytes!("draft-vocab.bin");

/// The draft head's rows unless QUENCH6K_M5_DRAFT_VOCAB says otherwise.
pub const ROWS: usize = 65536;
/// The draft head's format unless QUENCH6K_M5_DRAFT_HEAD says otherwise.
pub const FORMAT: Format = Format::Mx;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bf16,
    Mx,
}

/// The draft heads to load, from the environment: (format, rows; None: the vocabulary's every row). Empty: the
/// model's own head.
/// - `QUENCH6K_M5_DRAFT_HEAD` = `full` | `bf16` | `mx` (default [`FORMAT`]);
/// - `QUENCH6K_M5_DRAFT_VOCAB` = a tier's size (see [`tiers`]) or `all` (default [`ROWS`]).
///
/// For A/B timing, `QUENCH6K_M5_DRAFT_HEAD` may list several heads, each `FORMAT[:ROWS]` (e.g.
/// `bf16:32768,mx:all`); drafts use the first unless `Model::draft_sel` picks another.
pub fn from_env() -> Result<Vec<(Format, Option<usize>)>> {
    let rows = |v: &str| -> Result<Option<usize>> {
        match v {
            "all" => Ok(None),
            v => Ok(Some(v.parse::<usize>().with_context(|| format!("draft head rows {v}"))?)),
        }
    };
    let default_rows = match std::env::var("QUENCH6K_M5_DRAFT_VOCAB") {
        Err(_) => Some(ROWS),
        Ok(v) => rows(&v)?,
    };
    let spec = std::env::var("QUENCH6K_M5_DRAFT_HEAD").unwrap_or_else(|_| match FORMAT {
        Format::Bf16 => "bf16".into(),
        Format::Mx => "mx".into(),
    });
    let mut out = Vec::new();
    for item in spec.split(',') {
        let (f, r) = match item.split_once(':') {
            Some((f, r)) => (f, rows(r)?),
            None => (item, default_rows),
        };
        let format = match f {
            "full" => continue,
            "bf16" => Format::Bf16,
            "mx" => Format::Mx,
            v => bail!("QUENCH6K_M5_DRAFT_HEAD={v}: full, bf16 or mx"),
        };
        // The whole vocabulary in BF16 is the model's head.
        if format == Format::Bf16 && r.is_none() {
            continue;
        }
        out.push((format, r));
    }
    Ok(out)
}

fn u32_at(b: &[u8], at: &mut usize) -> Result<u32> {
    let v = b.get(*at..*at + 4).context("draft vocabulary: truncated")?;
    *at += 4;
    Ok(u32::from_le_bytes(v.try_into().unwrap()))
}

fn varint(b: &[u8], at: &mut usize) -> Result<u32> {
    let mut v = 0u32;
    for shift in (0..35).step_by(7) {
        let c = *b.get(*at).context("draft vocabulary: truncated")?;
        *at += 1;
        v |= ((c & 0x7f) as u32) << shift;
        if c & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("draft vocabulary: bad varint")
}

/// The tiers of the draft vocabulary: (vocabulary size, special ids, each tier's ids ascending). The file:
/// "M5DV", u32 vocabulary, u32 specials, u32 tiers, then per tier u32 count and the ids as LEB128 deltas.
fn parse(b: &[u8]) -> Result<(usize, usize, Vec<Vec<i32>>)> {
    ensure!(b.get(..4) == Some(b"M5DV"), "draft vocabulary: bad magic");
    let mut at = 4;
    let vocab = u32_at(b, &mut at)? as usize;
    let specials = u32_at(b, &mut at)? as usize;
    let n = u32_at(b, &mut at)? as usize;
    let mut tiers = Vec::with_capacity(n);
    for _ in 0..n {
        let count = u32_at(b, &mut at)? as usize;
        let mut ids = Vec::with_capacity(count);
        let mut prev = 0u32;
        for _ in 0..count {
            prev += varint(b, &mut at)?;
            ensure!((prev as usize) < vocab && prev as usize >= specials, "draft vocabulary: id {prev}");
            ids.push(prev as i32);
        }
        tiers.push(ids);
    }
    ensure!(at == b.len(), "draft vocabulary: trailing bytes");
    Ok((vocab, specials, tiers))
}

/// The sizes the draft vocabulary can be cut at (specials plus whole tiers).
pub fn tiers() -> Result<Vec<usize>> {
    let (_, specials, tiers) = parse(VOCAB)?;
    let mut n = specials;
    Ok(tiers.iter().map(|t| {
        n += t.len();
        n
    }).collect())
}

/// The draft vocabulary's first `rows` ids (a tier size), ascending, for a model of `vocab` tokens.
pub fn vocab(rows: usize, vocab: usize) -> Result<Vec<i32>> {
    let (v, specials, tiers) = parse(VOCAB)?;
    ensure!(v == vocab, "the draft vocabulary is for {v} tokens, the model has {vocab}");
    let mut ids: Vec<i32> = (0..specials as i32).collect();
    for t in &tiers {
        if ids.len() == rows {
            break;
        }
        ids.extend_from_slice(t);
    }
    ensure!(ids.len() == rows, "QUENCH6K_M5_DRAFT_VOCAB={rows}: one of {:?} or all", self::tiers()?);
    ids.sort_unstable();
    ids.dedup();
    ensure!(ids.len() == rows, "draft vocabulary: repeated ids");
    Ok(ids)
}

/// MXFP8 of BF16 rows [n, k] (k % 32 == 0): per 32 values the E8M0 exponent of the smallest power-of-two scale
/// that keeps the largest magnitude within E4M3's 448, and the values / scale as E4M3 (nearest, ties even).
/// Returns (codes [n, k], exponents [n, k / 32]).
pub fn mxfp8_quantize(w: &[u16], k: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(k.is_multiple_of(32) && w.len().is_multiple_of(k));
    let groups = w.len() / 32;
    let mut codes = vec![0u8; w.len()];
    let mut exps = vec![0u8; groups];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let per = groups.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for ((c, e), src) in codes.chunks_mut(per * 32).zip(exps.chunks_mut(per)).zip(w.chunks(per * 32)) {
            sc.spawn(move || {
                for ((cg, eg), sg) in c.chunks_mut(32).zip(e.iter_mut()).zip(src.chunks(32)) {
                    let amax = sg.iter().map(|&b| bf16_to_f32(b).abs()).fold(0.0f32, f32::max);
                    // Scale 2^x with amax / 2^x <= 448; E8M0 holds 2^-127 ..= 2^127.
                    let mut x = if amax > 0.0 { (amax / 448.0).log2().ceil() as i32 } else { -127 };
                    x = x.clamp(-127, 127);
                    if amax > 0.0 && amax / 2f32.powi(x) > 448.0 {
                        x = (x + 1).min(127);
                    }
                    *eg = (x + 127) as u8;
                    let inv = 2f32.powi(-x);
                    for (d, &b) in cg.iter_mut().zip(sg) {
                        *d = e4m3_code(bf16_to_f32(b) * inv);
                    }
                }
            });
        }
    });
    (codes, exps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mistral5::e4m3_value;

    #[test]
    fn vocabulary_tiers() {
        let t = tiers().unwrap();
        assert!(t.windows(2).all(|w| w[0] < w[1]));
        assert!(t.iter().all(|n| n.is_multiple_of(256)), "tier sizes {t:?}");
        for &n in &t {
            let ids = vocab(n, 262144).unwrap();
            assert_eq!(ids.len(), n);
            assert!(ids[..1000].iter().enumerate().all(|(i, &x)| x == i as i32));
        }
        assert!(vocab(t[0] + 1, 262144).is_err());
    }

    #[test]
    fn mxfp8_round_trip() {
        let k = 64;
        let vals: Vec<f32> = (0..2 * k).map(|i| ((i as f32) * 0.37).sin() * if i < k { 3.0 } else { 1e-3 }).collect();
        let w: Vec<u16> = vals.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let (c, e) = mxfp8_quantize(&w, k);
        for (i, &b) in w.iter().enumerate() {
            let s = 2f32.powi(e[i / 32] as i32 - 127);
            let v = bf16_to_f32(b);
            let q = e4m3_value(c[i]) * s;
            assert!((q - v).abs() <= v.abs() / 16.0 + s / 512.0, "{v} -> {q}");
        }
    }
}
