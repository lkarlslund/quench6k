//! Nano has a single matched prompt and separate mixed batches. Keep these out of the Qwen context curves.
use std::collections::BTreeMap;
use std::fmt::Write;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

fn median(values: &Value) -> Result<f64> {
    let mut samples: Vec<f64> = serde_json::from_value(values.clone())?;
    ensure!(
        !samples.is_empty() && samples.iter().all(|x| *x > 0.0),
        "invalid decode samples"
    );
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    Ok((samples[(samples.len() - 1) / 2] + samples[mid]) / 2.0)
}

pub fn render(data: &str) -> Result<(String, String)> {
    let mut rates = BTreeMap::new();
    for line in data.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line)?;
        let engine = v["engine"].as_str().context("missing engine")?.to_owned();
        let n = v["seqs"].as_u64().context("missing seqs")?;
        let d = v["drafts"].as_u64().context("missing drafts")?;
        ensure!(v["power_limit_w"] == 600, "expected 600 W");
        if n == 1 {
            ensure!(
                v["ctx"] == 4077 && v["generate"] == 256,
                "wrong single-request workload"
            );
        } else {
            for field in ["ctx", "generate"] {
                ensure!(
                    v[field].as_array().is_some_and(|a| a.len() == n as usize),
                    "wrong batch size"
                );
            }
        }
        let samples = median(&v["decode_tok_s"])?;
        ensure!(rates.insert((engine, n, d), samples).is_none(), "duplicate workload");
    }
    let rate = |e: &str, n, d| {
        rates
            .get(&(e.to_string(), n, d))
            .copied()
            .with_context(|| format!("missing {e}, {n} sequences, {d} drafts"))
    };
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="880" height="286" viewBox="0 0 880 286" font-family="Arial, Helvetica, sans-serif" fill="#192d3e" font-size="13">
<title>Mistral 5 Nano greedy decode on RTX PRO 6000 at 600 W, tokens per second</title>
<rect width="880" height="286" fill="#fff"/>
<text x="24" y="29" font-size="18" font-weight="bold">Mistral 5 Nano · Decode</text>
<text x="856" y="28" text-anchor="end" fill="#455e73">RTX PRO 6000 · 600 W · tokens/s</text>
<path d="M24 44H856M452 60V264" stroke="#d7e1e9"/>
<g font-size="15" font-weight="bold">
<text x="24" y="72">One request</text><text x="478" y="72">Mixed batches · quench6k</text></g>
<g fill="#455e73"><text x="24" y="92">4,077 prompt tokens · 256 generated</text>
<text x="478" y="92">Up to two drafts · up to 80 tokens per request</text></g>
"##,
    );
    let mut md =
        String::from("| Draft limit | quench6k (tok/s) | NInfer (tok/s) |\n|---|---:|---:|\n");
    let mut bar = |x: i32, y: i32, v: f64, scale: f64, color: &str| {
        let w = v * scale;
        let _ = writeln!(
            svg,
            r#"<rect x="{x}" y="{y}" width="{w:.1}" height="18" rx="3" fill="{color}"/><text x="{:.1}" y="{}" font-weight="bold">{v:.2}</text>"#,
            x as f64 + w + 7.0,
            y + 14
        );
    };
    let max_one = rate("quench6k", 1, 0)?
        .max(rate("ninfer", 1, 0)?)
        .max(rate("quench6k", 1, 2)?)
        .max(rate("ninfer", 1, 2)?);
    for (i, d) in [0, 2].into_iter().enumerate() {
        let y = 110 + 57 * i as i32;
        bar(100, y, rate("quench6k", 1, d)?, 255.0 / max_one, "#1669ad");
        bar(
            100,
            y + 22,
            rate("ninfer", 1, d)?,
            255.0 / max_one,
            "#77899b",
        );
    }
    let batches = [
        rate("quench6k", 2, 2)?,
        rate("quench6k", 4, 2)?,
        rate("quench6k", 8, 2)?,
    ];
    let max_batch = batches.into_iter().fold(0.0, f64::max);
    for (i, v) in batches.iter().enumerate() {
        bar(564, 114 + i as i32 * 38, *v, 224.0 / max_batch, "#087e72");
    }
    svg.push_str(r##"<text x="24" y="135">Plain</text><text x="24" y="192">2 drafts</text>
<text x="478" y="128">2 requests</text><text x="478" y="166">4 requests</text><text x="478" y="204">8 requests</text>
<rect x="100" y="240" width="12" height="12" rx="2" fill="#1669ad"/><text x="119" y="251">quench6k</text>
<rect x="216" y="240" width="12" height="12" rx="2" fill="#77899b"/><text x="235" y="251">NInfer</text>
<text x="478" y="251" fill="#455e73">Total rate · prompt mix changes with batch size</text>
</svg>
"##);
    for (d, label) in ["Plain", "1", "2", "3"].iter().enumerate() {
        let other = if d == 0 || d == 2 {
            format!("{:.2}", rate("ninfer", 1, d as u64)?)
        } else {
            "–".to_owned()
        };
        writeln!(
            md,
            "| {label} | {:.2} | {other} |",
            rate("quench6k", 1, d as u64)?
        )?;
    }
    Ok((svg, md))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_samples() {
        assert_eq!(median(&serde_json::json!([193.7, 193.4])).unwrap(), 193.55);
        assert!(median(&serde_json::json!([])).is_err());
        assert!(render("").is_err());
    }
}
