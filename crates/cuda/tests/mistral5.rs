//! Mistral 5 kernel tests against CPU implementations: the exact top-k selection (ties to the lower index),
//! the GDP recurrence (FP64 CPU), chunk invariance of the recurrence, and the W4A8 expert path.

use quench6k_cuda::mistral5 as m5;
use quench6k_cuda::{DeviceBuffer, Stream};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn upload<T: Copy>(s: &Stream, v: &[T]) -> DeviceBuffer {
    let b = DeviceBuffer::new(std::mem::size_of_val(v).max(16)).unwrap();
    s.upload(&b, v).unwrap();
    b
}

fn zeroed(bytes: usize) -> DeviceBuffer {
    DeviceBuffer::zeroed(bytes.max(16)).unwrap()
}

#[test]
fn gdp_prefetch_prefix() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(1234);
    let words: Vec<_> = (0..m5::PREFETCH_BYTES / 4).map(|_| rng.next().to_bits()).collect();
    let weights = upload(&s, &words);
    let sink = zeroed(m5::PREFETCH_SINK_WORDS * 4);
    m5::prefetch_gdp(&s, weights.addr(), sink.addr()).unwrap();
    let mut expected = vec![0u32; m5::PREFETCH_SINK_WORDS];
    for (i, chunk) in words.chunks_exact(4).enumerate() {
        expected[i % m5::PREFETCH_SINK_WORDS] ^= chunk.iter().fold(0, |a, b| a ^ b);
    }
    assert_eq!(s.download::<u32>(sink.addr(), expected.len()).unwrap(), expected);
    assert!(s.download::<u32>(weights.addr(), words.len()).unwrap() == words);
}

/// One select call (t rows from pos0, row stride ld) checked against a CPU stable sort.
fn check_select(s: &Stream, scores: &[f32], ld: usize, pos0: usize, t: usize, k: usize, what: &str) {
    let ds = upload(s, scores);
    let sel = zeroed(t * k * 4);
    let cnt = zeroed(t * 4);
    m5::select(s, ds.addr(), ld, pos0, 0, t, k, sel.addr(), cnt.addr()).unwrap();
    let got = s.download::<i32>(sel.addr(), t * k).unwrap();
    let count = s.download::<i32>(cnt.addr(), t).unwrap();
    for r in 0..t {
        let n = pos0 + r + 1;
        if n <= k {
            assert_eq!(count[r] as usize, n, "{what} row {r}");
            assert!((0..n).all(|i| got[r * k + i] == i as i32), "{what} row {r}");
            continue;
        }
        let mut idx: Vec<usize> = (0..n).collect();
        // Higher score first, then the lower index (a stable sort of the negated scores).
        idx.sort_by(|&a, &b| scores[r * ld + b].partial_cmp(&scores[r * ld + a]).unwrap().then(a.cmp(&b)));
        let mut want: Vec<i32> = idx[..k].iter().map(|&i| i as i32).collect();
        want.sort();
        assert_eq!(count[r] as usize, k, "{what} row {r}");
        assert_eq!(&got[r * k..(r + 1) * k], &want[..], "{what} row {r}");
    }
}

/// Exact top-k with ties at the k-th value, on both select paths (a cluster per row for few rows, a block per
/// row for many), short and long rows (n just above k, n not a multiple of the cluster, 256K keys).
#[test]
fn select_is_exact_with_ties() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let k = 2048;
    for &(pos0, t, ld, coarse) in &[
        (3000usize, 5usize, 9000usize, 8.0f32),
        (3000, 40, 9000, 8.0),
        (2040, 20, 2070, 8.0),
        (262_140, 3, 262_150, 8.0),
        (262_140, 3, 262_150, 4096.0),
        (100_003, 2, 100_010, 1.0),
    ] {
        // Coarse values: many exact ties, including at the k-th value; one row shifted negative.
        let mut scores = vec![f32::NAN; t * ld];
        for r in 0..t {
            let n = pos0 + r + 1;
            for c in 0..n {
                scores[r * ld + c] = (rng.next() * 5.0 * coarse).round() / coarse - if r == 2 { 100.0 } else { 0.0 };
            }
        }
        check_select(&s, &scores, ld, pos0, t, k, &format!("pos0 {pos0} t {t} coarse {coarse}"));
    }
    // Rows with at most k keys select all of them.
    let scores = vec![1.0f32; 2 * 200];
    check_select(&s, &scores, 200, 100, 2, k, "short rows");
    // A row where every key ties.
    let scores = vec![0.5f32; 70_000];
    check_select(&s, &scores, 70_000, 69_999, 1, k, "all equal");
}

/// CPU GDP (conv + recurrence) in FP64 from the fused projection rows; returns o [t, GH * GV].
fn gdp_cpu(proj: &[f32], t: usize, w: &[f32], a_log: &[f32], dt_bias: &[f32]) -> Vec<f64> {
    let ld = m5::G_PROJ;
    let c = m5::GCONV;
    let mut conv = vec![0f64; t * c];
    for ch in 0..c {
        for tt in 0..t {
            let mut y = 0f64;
            for j in 0..4 {
                let src = tt as isize + j as isize - 3;
                if src >= 0 {
                    y += w[ch * 4 + j] as f64 * proj[src as usize * ld + ch] as f64;
                }
            }
            conv[tt * c + ch] = y / (1.0 + (-y).exp());
        }
    }
    let (h, kk, v, nh) = (m5::GH, m5::GK, m5::GV, m5::GNH);
    let mut out = vec![0f64; t * h * v];
    for hh in 0..h {
        let mut st = vec![0f64; v * kk];
        for tt in 0..t {
            let row = &conv[tt * c..(tt + 1) * c];
            let norm = |x: &[f64]| {
                let ss: f64 = x.iter().map(|a| a * a).sum();
                x.iter().map(|a| a / (ss + 1e-6).sqrt()).collect::<Vec<f64>>()
            };
            let q = norm(&row[hh * kk..(hh + 1) * kk]);
            let x = proj[tt * ld + m5::G_DECAY_COL + hh] as f64 + dt_bias[hh] as f64;
            let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
            let eg = (-(a_log[hh] as f64).exp() * sp).exp();
            st.iter_mut().for_each(|a| *a *= eg);
            for j in 0..nh {
                let kj = norm(&row[m5::GQ + (hh * nh + j) * kk..m5::GQ + (hh * nh + j + 1) * kk]);
                let vj = &row[m5::GQ + m5::GKW + (hh * nh + j) * v..m5::GQ + m5::GKW + (hh * nh + j + 1) * v];
                let b = 1.0 / (1.0 + (-(proj[tt * ld + m5::G_BETA_COL + hh * nh + j] as f64)).exp());
                for vi in 0..v {
                    let d: f64 = (0..kk).map(|i| st[vi * kk + i] * kj[i]).sum();
                    let delta = b * (vj[vi] - d);
                    for i in 0..kk {
                        st[vi * kk + i] += delta * kj[i];
                    }
                }
            }
            for vi in 0..v {
                let o: f64 = (0..kk).map(|i| st[vi * kk + i] * q[i]).sum();
                out[tt * h * v + hh * v + vi] = o / (kk as f64).sqrt();
            }
        }
    }
    out
}

/// FP64 GDP outputs [t, GH GV] of the heads `heads` only (zeros elsewhere), one thread per head; as gdp_cpu.
fn gdp_cpu_heads(proj: &[f32], t: usize, w: &[f32], a_log: &[f32], dt_bias: &[f32], heads: &[usize]) -> Vec<f64> {
    let (ld, h, kk, v, nh) = (m5::G_PROJ, m5::GH, m5::GK, m5::GV, m5::GNH);
    let outs: Vec<(usize, Vec<f64>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = heads
            .iter()
            .map(|&hh| {
                sc.spawn(move || {
                    // This head's conv channels: q, then its nh keys, then its nh values.
                    let mut chans: Vec<usize> = (hh * kk..(hh + 1) * kk).collect();
                    chans.extend(m5::GQ + hh * nh * kk..m5::GQ + (hh + 1) * nh * kk);
                    chans.extend(m5::GQ + m5::GKW + hh * nh * v..m5::GQ + m5::GKW + (hh + 1) * nh * v);
                    let conv = |tt: usize, ch: usize| -> f64 {
                        let mut y = 0f64;
                        for j in 0..4 {
                            let src = tt as isize + j as isize - 3;
                            if src >= 0 {
                                y += w[ch * 4 + j] as f64 * proj[src as usize * ld + ch] as f64;
                            }
                        }
                        y / (1.0 + (-y).exp())
                    };
                    let norm = |x: Vec<f64>| {
                        let ss: f64 = x.iter().map(|a| a * a).sum();
                        x.iter().map(|a| a / (ss + 1e-6).sqrt()).collect::<Vec<f64>>()
                    };
                    let mut st = vec![0f64; v * kk];
                    let mut out = vec![0f64; t * v];
                    for tt in 0..t {
                        let row: Vec<f64> = chans.iter().map(|&ch| conv(tt, ch)).collect();
                        let q = norm(row[..kk].to_vec());
                        let x = proj[tt * ld + m5::G_DECAY_COL + hh] as f64 + dt_bias[hh] as f64;
                        let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                        let eg = (-(a_log[hh] as f64).exp() * sp).exp();
                        st.iter_mut().for_each(|a| *a *= eg);
                        for j in 0..nh {
                            let kj = norm(row[kk + j * kk..kk + (j + 1) * kk].to_vec());
                            let vj = &row[kk + nh * kk + j * v..kk + nh * kk + (j + 1) * v];
                            let b = 1.0 / (1.0 + (-(proj[tt * ld + m5::G_BETA_COL + hh * nh + j] as f64)).exp());
                            for vi in 0..v {
                                let d: f64 = (0..kk).map(|i| st[vi * kk + i] * kj[i]).sum();
                                let delta = b * (vj[vi] - d);
                                for i in 0..kk {
                                    st[vi * kk + i] += delta * kj[i];
                                }
                            }
                        }
                        for vi in 0..v {
                            let o: f64 = (0..kk).map(|i| st[vi * kk + i] * q[i]).sum();
                            out[tt * v + vi] = o / (kk as f64).sqrt();
                        }
                    }
                    (hh, out)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = vec![0f64; t * h * v];
    for (hh, o) in outs {
        for tt in 0..t {
            out[tt * h * v + hh * v..tt * h * v + (hh + 1) * v].copy_from_slice(&o[tt * v..(tt + 1) * v]);
        }
    }
    out
}

/// The long-step GDP kernels against FP64 on real projection rows dumped by the engine (QUENCH6K_M5_DUMP_GDP):
/// QUENCH6K_M5_GDP_DUMP=PREFIX (PREFIX.proj, PREFIX.params), at most QUENCH6K_M5_GDP_T tokens, steps of
/// QUENCH6K_M5_GDP_STEP (default 8192); the error of each band of positions relative to the outputs' RMS, and
/// the decays seen (per head: smallest per-token decay, longest run of decays above 0.999).
#[test]
#[ignore]
fn gdp_real_long() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let prefix = std::env::var("QUENCH6K_M5_GDP_DUMP").expect("QUENCH6K_M5_GDP_DUMP");
    let f32s = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    let ld = m5::G_PROJ;
    let raw = std::fs::read(format!("{prefix}.proj")).unwrap();
    let cap: usize = std::env::var("QUENCH6K_M5_GDP_T").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let t = (raw.len() / (ld * 4)).min(cap);
    let proj = f32s(&raw[..t * ld * 4]);
    drop(raw);
    let par = f32s(&std::fs::read(format!("{prefix}.params")).unwrap());
    let (w, a_log, dt_bias) = (&par[..m5::GCONV * 4], &par[m5::GCONV * 4..m5::GCONV * 4 + m5::GH], &par[m5::GCONV * 4 + m5::GH..]);
    let step: usize = std::env::var("QUENCH6K_M5_GDP_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let (dw, da, db) = (upload(&s, w), upload(&s, a_log), upload(&s, dt_bias));
    let ws = zeroed(m5::gdp_chunk_bytes(step));
    let scan = |chunked: bool| -> Vec<f32> {
        let dp = upload(&s, &proj);
        let state = zeroed(m5::GH * m5::GV * m5::GK * 4);
        let conv_state = zeroed(3 * m5::GCONV * 4);
        let conv = zeroed(step * m5::GCONV * 4);
        let out = zeroed(t * m5::GZ * 4);
        let mut at = 0;
        while at < t {
            let n = step.min(t - at);
            let p = dp.addr() + (at * ld * 4) as u64;
            m5::gdp_conv(&s, p, ld, n, dw.addr(), conv_state.addr(), conv.addr()).unwrap();
            let o = out.addr() + (at * m5::GZ * 4) as u64;
            if chunked {
                m5::gdp_scan_chunked(&s, conv.addr(), p, ld, da.addr(), db.addr(), state.addr(), n, o, m5::GZ, at, ws.addr()).unwrap();
            } else {
                m5::gdp_scan(&s, conv.addr(), p, ld, da.addr(), db.addr(), state.addr(), n, o, m5::GZ).unwrap();
            }
            at += n;
        }
        s.download::<f32>(out.addr(), t * m5::GZ).unwrap()
    };
    let got = scan(false);
    let chk = scan(true);
    let heads: Vec<usize> = (0..m5::GH).collect();
    let want = gdp_cpu_heads(&proj, t, w, a_log, dt_bias, &heads);
    let v = m5::GV;
    let mut fails = Vec::new();
    for &hh in &heads {
        let mut mind = 1f64;
        let (mut run, mut best) = (0usize, 0usize);
        for tt in 0..t {
            let x = proj[tt * ld + m5::G_DECAY_COL + hh] as f64 + dt_bias[hh] as f64;
            let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
            let eg = (-(a_log[hh] as f64).exp() * sp).exp();
            mind = mind.min(eg);
            run = if eg > 0.999 { run + 1 } else { 0 };
            best = best.max(run);
        }
        let rms = ((0..t).flat_map(|tt| (0..v).map(move |vi| tt * m5::GZ + hh * v + vi)).map(|i| want[i] * want[i]).sum::<f64>() / (t * v) as f64).sqrt();
        let band = 4096.min(t);
        // Per band: (worst, RMS) error / output RMS of the sequential and the chunked scan.
        let stats = |o: &[f32]| -> Vec<(f64, f64)> {
            (0..t.div_ceil(band))
                .map(|b| {
                    let (mut e, mut e2, mut n) = (0f64, 0f64, 0usize);
                    for tt in b * band..((b + 1) * band).min(t) {
                        for vi in 0..v {
                            let i = tt * m5::GZ + hh * v + vi;
                            let d = (o[i] as f64 - want[i]).abs();
                            e = e.max(d);
                            e2 += d * d;
                            n += 1;
                        }
                    }
                    (e / rms.max(1e-30), (e2 / n as f64).sqrt() / rms.max(1e-30))
                })
                .collect()
        };
        let (a, b) = (stats(&got), stats(&chk));
        let fmt = |x: &[(f64, f64)], k: usize| x.iter().map(|p| format!("{:.1e}", if k == 0 { p.0 } else { p.1 })).collect::<Vec<_>>().join(" ");
        println!("head {hh:2}: min decay {mind:.2e}, longest run > 0.999: {best:5}, out RMS {rms:.2e}; per {band}, error / RMS:");
        println!("    sequential worst {}  RMS {}", fmt(&a, 0), fmt(&a, 1));
        println!("    chunked    worst {}  RMS {}", fmt(&b, 0), fmt(&b, 1));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            if y.0 > x.0 * 1.25 || y.1 > x.1 * 1.05 {
                fails.push(format!("head {hh} band {i}: worst {:.2e} vs {:.2e}, RMS {:.2e} vs {:.2e}", y.0, x.0, y.1, x.1));
            }
        }
    }
    println!("chunked vs sequential (worst <= 1.25x, RMS <= 1.05x per head and band): {}", if fails.is_empty() { "PASS".to_string() } else { format!("FAIL\n  {}", fails.join("\n  ")) });
}

/// The chunked GDP scan of long steps against FP64 (no less precise than the sequential kernel), at several
/// alignments of the step, and the same bits for any split at absolute multiples of 16 positions.
#[test]
fn gdp_chunked_matches_cpu() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x2468_ace0_1357_9bdf);
    let t = 400;
    let ld = m5::G_PROJ;
    let proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 2.0).collect();
    let w: Vec<f32> = rng.vec(m5::GCONV * 4).iter().map(|x| x * 0.8).collect();
    // Decays from very fast to none: a_log from -9 (slow) to 2 (fast) across heads.
    let a_log: Vec<f32> = (0..m5::GH).map(|h| -9.0 + 11.0 * h as f32 / (m5::GH - 1) as f32).collect();
    let dt_bias: Vec<f32> = rng.vec(m5::GH);
    let want = gdp_cpu(&proj, t, &w, &a_log, &dt_bias);
    let (dw, da, db) = (upload(&s, &w), upload(&s, &a_log), upload(&s, &dt_bias));
    let ws = zeroed(m5::gdp_chunk_bytes(t));
    // pieces: (rows, chunked); pos0: the first row's absolute position.
    let run = |pos0: usize, pieces: &[(usize, bool)]| -> Vec<f32> {
        let dp = upload(&s, &proj);
        let state = zeroed(m5::GH * m5::GV * m5::GK * 4);
        let conv_state = zeroed(3 * m5::GCONV * 4);
        let conv = zeroed(t * m5::GCONV * 4);
        let out = zeroed(t * m5::GZ * 4);
        let mut at = 0;
        for &(n, chunked) in pieces {
            let p = dp.addr() + (at * ld * 4) as u64;
            m5::gdp_conv(&s, p, ld, n, dw.addr(), conv_state.addr(), conv.addr()).unwrap();
            let o = out.addr() + (at * m5::GZ * 4) as u64;
            if chunked {
                m5::gdp_scan_chunked(&s, conv.addr(), p, ld, da.addr(), db.addr(), state.addr(), n, o, m5::GZ, pos0 + at, ws.addr()).unwrap();
            } else {
                m5::gdp_scan(&s, conv.addr(), p, ld, da.addr(), db.addr(), state.addr(), n, o, m5::GZ).unwrap();
            }
            at += n;
        }
        s.download::<f32>(out.addr(), t * m5::GZ).unwrap()
    };
    let err = |got: &[f32]| -> (f64, f64) {
        let rms = (want.iter().map(|x| x * x).sum::<f64>() / want.len() as f64).sqrt();
        let worst = got.iter().zip(&want).fold(0f64, |m, (&g, &w)| m.max((g as f64 - w).abs()));
        let mean = got.iter().zip(&want).map(|(&g, &w)| (g as f64 - w).powi(2)).sum::<f64>() / want.len() as f64;
        (worst / rms, mean.sqrt() / rms)
    };
    let seq = run(0, &[(t, false)]);
    let (ws_, rs_) = err(&seq);
    for pos0 in [0usize, 5, 16, 31] {
        let whole = run(pos0, &[(t, true)]);
        let (wc, rc) = err(&whole);
        println!("pos0 {pos0}: chunked worst {wc:.2e} RMS {rc:.2e}; sequential worst {ws_:.2e} RMS {rs_:.2e}");
        assert!(wc <= ws_ * 1.5 && rc <= rs_ * 1.25, "chunked scan less precise at pos0 {pos0}");
        // Splits at absolute multiples of 16: the same bits.
        let cut = 96 + (16 - pos0 % 16) % 16;
        let pieces = run(pos0, &[(cut, true), (t - cut, true)]);
        assert!(pieces.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()), "pos0 {pos0}: split at {cut} changes the bits");
    }
}

#[test]
fn gdp_matches_cpu_and_is_chunk_invariant() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    // Long enough that the whole run takes the long-chunk kernels and the pieces the few-token one (and both).
    let t = 200;
    let ld = m5::G_PROJ;
    let proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 2.0).collect();
    let w: Vec<f32> = rng.vec(m5::GCONV * 4).iter().map(|x| x * 0.8).collect();
    let a_log: Vec<f32> = rng.vec(m5::GH).iter().map(|x| x * 0.5).collect();
    let dt_bias: Vec<f32> = rng.vec(m5::GH);
    let want = gdp_cpu(&proj, t, &w, &a_log, &dt_bias);
    let (dw, da, db) = (upload(&s, &w), upload(&s, &a_log), upload(&s, &dt_bias));
    let run = |splits: &[usize]| -> Vec<f32> {
        // Long chunks rewrite their gate columns in place: a fresh copy per run.
        let dp = upload(&s, &proj);
        let state = zeroed(m5::GH * m5::GV * m5::GK * 4);
        let conv_state = zeroed(3 * m5::GCONV * 4);
        let conv = zeroed(t * m5::GCONV * 4);
        let out = zeroed(t * m5::GZ * 4);
        let mut at = 0;
        for &n in splits {
            let p = dp.addr() + (at * ld * 4) as u64;
            m5::gdp_conv(&s, p, ld, n, dw.addr(), conv_state.addr(), conv.addr()).unwrap();
            m5::gdp_scan(&s, conv.addr(), p, ld, da.addr(), db.addr(), state.addr(), n, out.addr() + (at * m5::GZ * 4) as u64, m5::GZ)
                .unwrap();
            at += n;
        }
        s.download::<f32>(out.addr(), t * m5::GZ).unwrap()
    };
    let whole = run(&[t]);
    for splits in [&[1usize, 7, 13, 1, 18, 60, 64, 36][..], &[65, 1, 134]] {
        let pieces = run(splits);
        assert!(whole.iter().zip(&pieces).all(|(a, b)| a.to_bits() == b.to_bits()), "chunking {splits:?} changes the result");
    }
    let mut worst = 0f64;
    let scale = want.iter().fold(0f64, |m, x| m.max(x.abs()));
    for (g, w) in whole.iter().zip(&want) {
        worst = worst.max((*g as f64 - w).abs() / scale);
    }
    assert!(worst < 1e-5, "GDP vs FP64: max error {worst:e} of the largest output");
}

fn e2m1(c: u8) -> f32 {
    let a = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
    if c & 8 != 0 { -a } else { a }
}

fn e4m3_round(x: f32) -> f32 {
    // Round to E4M3 (RTNE, saturating) through exhaustive search over the codes.
    let vals: Vec<f32> = (0u8..=0x7e).map(quench6k_cuda::nemotron::reference::e4m3_value).collect();
    let code = quench6k_cuda::nemotron::reference::e4m3_encode(x);
    let v = vals[(code & 0x7f) as usize];
    if code & 0x80 != 0 { -v } else { v }
}

fn mxfp8_cpu(x: &[f32]) -> Vec<f32> {
    x.chunks(32)
        .flat_map(|g| {
            let amax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
            let r = amax / 448.0;
            let s = if r > 0.0 { f32::from_bits((r.to_bits() + 0x7FFFFF) & 0x7F800000) } else { 0.0 };
            g.iter().map(move |&v| if s > 0.0 { e4m3_round(v * (1.0 / s)) * s } else { 0.0 }).collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn experts_match_cpu() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x5555_aaaa_1234_4321);
    let t = 6;
    let (lat, eh, ne, ke) = (m5::LAT, m5::EH, m5::NE, m5::KE);
    // Router: token t picks experts from a small set so that experts are shared between tokens.
    let mut ids = vec![0i32; t * ke];
    for tt in 0..t {
        for j in 0..ke {
            ids[tt * ke + j] = ((tt * 3 + j * 7) % 23 + if j % 2 == 0 { 0 } else { 480 }) as i32;
        }
    }
    let wts: Vec<f32> = rng.vec(t * ke).iter().map(|x| x.abs() + 0.1).collect();
    let x: Vec<f32> = mxfp8_cpu(&rng.vec(t * lat).iter().map(|v| v * 3.0).collect::<Vec<_>>());
    // Only the experts used get random weights (the rest stay zero).
    let used: std::collections::BTreeSet<usize> = ids.iter().map(|&e| e as usize).collect();
    let mut w1c = vec![0u8; ne * eh * lat / 2];
    let mut w1s = vec![127u8; ne * eh * lat / 32];
    let mut w2c = vec![0u8; ne * lat * eh / 2];
    let mut w2s = vec![127u8; ne * lat * eh / 32];
    let mut bits = 0x1234_5678u32;
    let mut rb = || {
        bits ^= bits << 13;
        bits ^= bits >> 17;
        bits ^= bits << 5;
        bits
    };
    for &e in &used {
        for b in &mut w1c[e * eh * lat / 2..(e + 1) * eh * lat / 2] {
            *b = rb() as u8;
        }
        for b in &mut w1s[e * eh * lat / 32..(e + 1) * eh * lat / 32] {
            *b = 118 + (rb() % 6) as u8;
        }
        for b in &mut w2c[e * lat * eh / 2..(e + 1) * lat * eh / 2] {
            *b = rb() as u8;
        }
        for b in &mut w2s[e * lat * eh / 32..(e + 1) * lat * eh / 32] {
            *b = 116 + (rb() % 6) as u8;
        }
    }
    let wv = |c: &[u8], sc: &[u8], e: usize, n: usize, k: usize, r: usize, i: usize| -> f32 {
        let base = e * n * k;
        let byte = c[(base + r * k + i) / 2];
        let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
        e2m1(code) * f32::from_bits((sc[(base + r * k + i) / 32] as u32) << 23)
    };
    // CPU: per (token, slot): fc1 in f64, rounded to BF16, clamp-square, MXFP8, fc2; weighted sum in slot order.
    let clamp = 16f32;
    let mut want = vec![0f64; t * lat];
    for tt in 0..t {
        for j in 0..ke {
            let e = ids[tt * ke + j] as usize;
            let mut h = vec![0f32; eh];
            for (r, hv) in h.iter_mut().enumerate() {
                let acc: f64 = (0..lat).map(|i| wv(&w1c, &w1s, e, eh, lat, r, i) as f64 * x[tt * lat + i] as f64).sum();
                let y = quench6k_cuda::bf16::to_f32(quench6k_cuda::bf16::from_f32(acc as f32));
                let a = (clamp * (y / clamp).tanh()).max(0.0);
                *hv = a * a;
            }
            let hq = mxfp8_cpu(&h);
            for r in 0..lat {
                let acc: f64 = (0..eh).map(|i| wv(&w2c, &w2s, e, lat, eh, r, i) as f64 * hq[i] as f64).sum();
                want[tt * lat + r] += wts[tt * ke + j] as f64 * acc;
            }
        }
    }
    let (dids, dwts, dx) = (upload(&s, &ids), upload(&s, &wts), upload(&s, &x));
    let (d1c, d1s, d2c, d2s) = (upload(&s, &w1c), upload(&s, &w1s), upload(&s, &w2c), upload(&s, &w2s));
    let offsets = zeroed(m5::plan_len(t) * 4);
    let pair_tok = zeroed(t * ke * 4);
    let pair_of = zeroed(t * ke * 4);
    let h = zeroed(t * ke * eh * 4);
    let y = zeroed(t * ke * lat * 4);
    let acc = zeroed(t * lat * 4);
    m5::moe_plan(&s, dids.addr(), t, offsets.addr(), pair_tok.addr(), pair_of.addr()).unwrap();
    let pairs = t * ke;
    m5::expert_gemm(&s, true, dx.addr(), lat, pair_tok.addr(), offsets.addr(), pairs, d1c.addr(), d1s.addr(), eh, lat, clamp, h.addr(), eh).unwrap();
    m5::mxfp8_rows(&s, h.addr(), eh, t * ke, eh, h.addr(), eh).unwrap();
    m5::expert_gemm(&s, false, h.addr(), eh, 0, offsets.addr(), pairs, d2c.addr(), d2s.addr(), lat, eh, clamp, y.addr(), lat).unwrap();
    // The decode kernels give the same bits.
    {
        let h2 = zeroed(t * ke * eh * 4);
        let y2 = zeroed(t * ke * lat * 4);
        m5::expert_gemv(&s, true, dx.addr(), lat, pair_tok.addr(), offsets.addr(), t * ke, d1c.addr(), d1s.addr(), eh, lat, clamp, h2.addr(), eh).unwrap();
        m5::mxfp8_rows(&s, h2.addr(), eh, t * ke, eh, h2.addr(), eh).unwrap();
        m5::expert_gemv(&s, false, h.addr(), eh, 0, offsets.addr(), t * ke, d2c.addr(), d2s.addr(), lat, eh, clamp, y2.addr(), lat).unwrap();
        assert_eq!(s.download::<u32>(h.addr(), t * ke * eh).unwrap(), s.download::<u32>(h2.addr(), t * ke * eh).unwrap(), "fc1");
        assert_eq!(s.download::<u32>(y.addr(), t * ke * lat).unwrap(), s.download::<u32>(y2.addr(), t * ke * lat).unwrap(), "fc2");
    }
    m5::moe_combine(&s, y.addr(), lat, pair_of.addr(), dwts.addr(), t, acc.addr(), lat).unwrap();
    let got = s.download::<f32>(acc.addr(), t * lat).unwrap();
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let mut worst = 0f64;
    for (g, w) in got.iter().zip(&want) {
        worst = worst.max((*g as f64 - w).abs() / scale);
    }
    // fc1 sums differ from f64 only by FP32 rounding, which can flip a BF16 rounding or an MXFP8 code.
    assert!(worst < 2e-3, "experts vs CPU: max error {worst:e} of the largest output");
    let mean: f64 = got.iter().zip(&want).map(|(g, w)| (*g as f64 - w).abs()).sum::<f64>() / want.len() as f64 / scale;
    assert!(mean < 1e-4, "experts vs CPU: mean error {mean:e}");
}

#[test]
fn index_scores_stay_in_their_rows() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x7777_1234_abcd_0001);
    let (iw, ih, id) = (m5::IH * m5::ID, m5::IH, m5::ID);
    let (pos0, t, topk) = (2100usize, 6usize, 2048usize);
    let nmax = pos0 + t;
    // Row stride exactly the longest row: the last key tile reaches past it.
    let lds = nmax;
    let qc: Vec<u8> = (0..t * iw).map(|_| (rng.next() * 100.0) as i8 as u8 & 0x77).collect();
    let qs: Vec<f32> = (0..t * ih).map(|_| 2f32.powi((rng.next() * 4.0) as i32 - 6)).collect();
    let ld = m5::A_PROJ;
    let mut proj = vec![0f32; t * ld];
    for r in 0..t {
        for h in 0..ih {
            proj[r * ld + m5::A_IW_COL + h] = rng.next();
        }
    }
    let kc: Vec<u8> = (0..nmax * id).map(|_| (rng.next() * 100.0) as i8 as u8 & 0x77).collect();
    let ks: Vec<f32> = (0..nmax).map(|_| 2f32.powi((rng.next() * 4.0) as i32 - 6)).collect();
    let sentinel = 12345.0f32;
    let scores = vec![sentinel; t * lds + 64];
    let (dqc, dqs, dp, dkc, dks, dsc) = (upload(&s, &qc), upload(&s, &qs), upload(&s, &proj), upload(&s, &kc), upload(&s, &ks), upload(&s, &scores));
    m5::index_scores(&s, dqc.addr(), dqs.addr(), dp.addr(), ld, dkc.addr(), dks.addr(), pos0, 0, pos0 + t, t, topk, dsc.addr(), lds).unwrap();
    let got = s.download::<f32>(dsc.addr(), t * lds + 64).unwrap();
    let v = |c: u8| quench6k_cuda::nemotron::reference::e4m3_value(c);
    for r in 0..t {
        let n = pos0 + r + 1;
        for c in 0..lds {
            let g = got[r * lds + c];
            if c >= n {
                assert_eq!(g, sentinel, "row {r} wrote column {c} beyond its {n} keys");
                continue;
            }
            let mut want = 0f64;
            for h in 0..ih {
                let d: f64 = (0..id).map(|i| v(qc[r * iw + h * id + i]) as f64 * v(kc[c * id + i]) as f64).sum();
                let w = proj[r * ld + m5::A_IW_COL + h] as f64 * qs[r * ih + h] as f64 / (id as f64).sqrt() * 0.5;
                want += w * (d * ks[c] as f64).max(0.0);
            }
            assert!((g as f64 - want).abs() <= 1e-4 * want.abs().max(1e-3), "row {r} key {c}: {g} vs {want}");
        }
    }
    assert!(got[t * lds..].iter().all(|&x| x == sentinel), "wrote past the buffer");
}

/// The skinny decode GEMM gives the bits of the prefill path: two BF16 GEMMs (hi, then lo accumulated).
#[test]
fn skinny_matches_split_gemm_bitwise() {
    use quench6k_cuda::kernels::{self as k, WeightFormat};
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for &(m, n, kk) in &[(1usize, 8usize, 64usize), (1, 37, 128), (2, 200, 3072), (3, 768, 1536), (5, 129, 4096), (8, 64, 12288), (9, 333, 768), (16, 520, 3072)] {
        // Activations with a wide spread of magnitudes; weights BF16.
        let x: Vec<f32> = (0..m * kk).map(|_| rng.next() * (2f32).powi((rng.next() * 12.0) as i32)).collect();
        let w: Vec<u16> = (0..n * kk).map(|_| half_bits(rng.next() * 0.05)).collect();
        let dx = upload(&s, &x);
        let dw = upload(&s, &w);
        let hi = zeroed(m * kk * 2);
        let lo = zeroed(m * kk * 2);
        let want = zeroed(m * n * 4);
        let got = zeroed(m * n * 4);
        for split in [true] {
            m5::split(&s, dx.addr(), kk, m, kk, hi.addr(), if split { lo.addr() } else { 0 }, kk).unwrap();
            k::gemm_f32(&s, hi.addr(), kk, WeightFormat::Bf16, dw.addr(), kk, 0, want.addr(), n, m, n, kk, 1.0, false).unwrap();
            if split {
                k::gemm_f32(&s, lo.addr(), kk, WeightFormat::Bf16, dw.addr(), kk, 0, want.addr(), n, m, n, kk, 1.0, true).unwrap();
            }
            m5::skinny(&s, dx.addr(), kk, dw.addr(), n, kk, got.addr(), n, m, split).unwrap();
            let a = s.download::<u32>(want.addr(), m * n).unwrap();
            let b = s.download::<u32>(got.addr(), m * n).unwrap();
            let bad = (0..m * n).filter(|&i| a[i] != b[i]).count();
            assert_eq!(bad, 0, "m {m} n {n} k {kk} split {split}: {bad} of {} differ", m * n);
        }
    }
}

/// The MXFP8 skinny GEMM gives the bits of the BF16 skinny GEMM on the BF16 matrix its codes stand for.
#[test]
fn skinny8_matches_bf16_bitwise() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x7a3d_19c4_55e2_0b81);
    // The last six: X over 52 KB (all of it in shared memory up to 70 KB, else staged with W per step: 6, 3 and
    // 2 stages for up to 4, 8 and 16 rows).
    let cases = [
        (1usize, 8usize, 128usize),
        (1, 64, 3072),
        (2, 200, 3072),
        (3, 136, 4096),
        (9, 336, 768),
        (4, 512, 3072),
        (4, 136, 4096),
        (4, 64, 12288),
        (3, 8, 12288),
        (6, 72, 6144),
        (12, 40, 6144),
        (16, 8, 3072),
    ];
    for &(m, n, kk) in &cases {
        let x: Vec<f32> = (0..m * kk).map(|_| rng.next() * (2f32).powi((rng.next() * 12.0) as i32)).collect();
        // E4M3 codes without NaN (0x7f / 0xff); exponents 2^-14 .. 2^-4.
        let codes: Vec<u8> = (0..n * kk).map(|_| ((rng.next().abs() * 127.0) as u8).min(0x7e) | if rng.next() < 0.0 { 0x80 } else { 0 }).collect();
        let exps: Vec<u8> = (0..n * kk / 32).map(|_| (113.0 + rng.next().abs() * 10.0) as u8).collect();
        let w: Vec<u16> = (0..n * kk)
            .map(|i| {
                let v = e4m3(codes[i]) * f32::from_bits((exps[i / 32] as u32) << 23);
                assert_eq!(v.to_bits() & 0xffff, 0);
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let (dx, dw, dpw, dpe) = (upload(&s, &x), upload(&s, &w), upload(&s, &codes), upload(&s, &exps));
        let want = zeroed(m * n * 4);
        let got = zeroed(m * n * 4);
        for split in [true, false] {
            m5::skinny(&s, dx.addr(), kk, dw.addr(), n, kk, want.addr(), n, m, split).unwrap();
            m5::skinny8(&s, dx.addr(), kk, dpw.addr(), dpe.addr(), n, kk, got.addr(), n, m, split).unwrap();
            let a = s.download::<u32>(want.addr(), m * n).unwrap();
            let b = s.download::<u32>(got.addr(), m * n).unwrap();
            let bad = (0..m * n).filter(|&i| a[i] != b[i]).count();
            assert_eq!(bad, 0, "m {m} n {n} k {kk} split {split}: {bad} of {} differ", m * n);
        }
    }
}

/// BF16 bits of an f32 (round to nearest even).
fn half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Timing of the skinny GEMM on the model's shapes (M = 1), weights rotated through 4 copies (past L2).
#[test]
#[ignore]
fn skinny_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let shapes = [(18528usize, 3072usize), (3072, 1536), (768, 3072), (3072, 768), (3072, 4096), (4096, 3072), (3072, 12288), (12288, 3072)];
    for &(n, kk) in &shapes {
        // At least 600 MB of rotated copies (4 x L2) unless one copy is that big.
        let copies = (600usize << 20).div_ceil(n * kk * 2).max(1);
        let ws: Vec<DeviceBuffer> = (0..copies).map(|_| zeroed(n * kk * 2)).collect();
        let x = zeroed(16 * kk * 4);
        let y = zeroed(16 * n * 4);
        for split in [true] {
            for _ in 0..3 {
                m5::skinny(&s, x.addr(), kk, ws[0].addr(), n, kk, y.addr(), n, 1, split).unwrap();
            }
            s.synchronize().unwrap();
            let iters = if n > 100000 { 200 } else { 400 };
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                m5::skinny(&s, x.addr(), kk, ws[i % copies].addr(), n, kk, y.addr(), n, 1, split).unwrap();
            }
            s.synchronize().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("n {n:6} k {kk:5} split {split}: {us:8.1} us  {:6.0} GB/s", (n * kk * 2) as f64 / us / 1e3);
        }
        if n % 8 == 0 && n * kk < 100 << 20 {
            // MXFP8 form: codes + exponents (zero exponents are fine for timing).
            let w8: Vec<DeviceBuffer> = (0..copies).map(|_| zeroed(n * kk)).collect();
            let e8: Vec<DeviceBuffer> = (0..copies).map(|_| zeroed(n * kk / 32)).collect();
            let iters = 400;
            s.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                m5::skinny8(&s, x.addr(), kk, w8[i % copies].addr(), e8[i % copies].addr(), n, kk, y.addr(), n, 1, true).unwrap();
            }
            s.synchronize().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("n {n:6} k {kk:5} mxfp8     : {us:8.1} us  {:6.0} GB/s", (n * kk + n * kk / 32) as f64 / us / 1e3);
        }
    }
}

/// Timing of the decode expert kernels for one token (10 experts), weights of all 512 experts.
#[test]
#[ignore]
fn expert_gemv_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let (lat, eh, ne, ke) = (m5::LAT, m5::EH, m5::NE, m5::KE);
    let w1c = zeroed(ne * eh * lat / 2);
    let w1s = zeroed(ne * eh * lat / 32);
    let w2c = zeroed(ne * lat * eh / 2);
    let w2s = zeroed(ne * lat * eh / 32);
    let x = zeroed(16 * eh * 4);
    let h = zeroed(16 * ke * eh * 4);
    let y = zeroed(16 * ke * lat * 4);
    for t in [1usize, 4, 16] {
        // 16 plans over different experts (rotated: the weights do not stay in L2).
        let plans: Vec<_> = (0..16)
            .map(|p| {
                let ids: Vec<i32> = (0..t * ke).map(|j| ((p * 32 + j * 37 + 11) % ne) as i32).collect();
                let d = upload(&s, &ids);
                let (pl, pt, po) = (zeroed(m5::plan_len(t) * 4), zeroed(16 * ke * 4), zeroed(16 * ke * 4));
                m5::moe_plan(&s, d.addr(), t, pl.addr(), pt.addr(), po.addr()).unwrap();
                s.synchronize().unwrap();
                (pl, pt, po)
            })
            .collect();
        let iters = 2000;
        let mut tm = [0f64; 2];
        for round in 0..2 {
            for (f, slot) in tm.iter_mut().enumerate() {
                s.synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for i in 0..iters {
                    let (pl, pt, _) = &plans[i % plans.len()];
                    if f == 0 {
                        m5::expert_gemv(&s, true, x.addr(), lat, pt.addr(), pl.addr(), t * ke, w1c.addr(), w1s.addr(), eh, lat, 16.0, h.addr(), eh).unwrap();
                    } else {
                        m5::expert_gemv(&s, false, h.addr(), eh, 0, pl.addr(), t * ke, w2c.addr(), w2s.addr(), lat, eh, 16.0, y.addr(), lat).unwrap();
                    }
                }
                s.synchronize().unwrap();
                if round == 1 {
                    *slot = t0.elapsed().as_secs_f64() / iters as f64;
                }
            }
        }
        // Weights bytes per call: KE x t experts (codes + scales), at most NE.
        let ex = (t * ke).min(ne) as f64;
        let gb = |n: usize, k: usize| ex * (n * k / 2 + n * k / 32) as f64 / 1e9;
        println!(
            "T {t}: fc1 {:.1} us ({:.0} GB/s), fc2 {:.1} us ({:.0} GB/s) back to back",
            tm[0] * 1e6,
            gb(eh, lat) / tm[0],
            tm[1] * 1e6,
            gb(lat, eh) / tm[1]
        );
    }
}

/// The attention's decode path (chunks in parallel, then folded) gives the bits of the per-row path, and both
/// match an f64 CPU attention.
#[test]
fn attention_split_matches_rows() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0dd5_eed5_1234_9876);
    let (ah, ad, k) = (m5::AH, m5::AD, 2048usize);
    let nkeys = 5000usize;
    let ld = m5::A_PROJ;
    let counts = [1usize, 31, 33, 700, 2048, 32, 63, 64, 1023, 1024, 1025, 2047];
    let t = counts.len();
    let mut proj = vec![0f32; t * ld];
    for v in proj.iter_mut() {
        *v = rng.next() * 4.0;
    }
    // E4M3 codes without the NaN pattern (0x7f / 0xff).
    let kv: Vec<u8> = (0..nkeys * 2 * ad).map(|_| ((rng.next().abs() * 126.0) as u8).min(0x7e) | if rng.next() < 0.0 { 0x80 } else { 0 }).collect();
    let kvs: Vec<f32> = (0..nkeys * 4).map(|_| 2f32.powi((rng.next() * 3.0) as i32 - 5)).collect();
    let mut sel = vec![0i32; t * k];
    for (r, &c) in counts.iter().enumerate() {
        let mut picked: Vec<i32> = (0..nkeys as i32).filter(|_| rng.next() > 0.0).take(c).collect();
        while picked.len() < c {
            picked.push(picked.len() as i32);
        }
        picked.sort();
        picked.dedup();
        assert_eq!(picked.len(), c);
        sel[r * k..r * k + c].copy_from_slice(&picked);
    }
    let cnt: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
    let (dp, dkv, dks, dsel, dcnt) = (upload(&s, &proj), upload(&s, &kv), upload(&s, &kvs), upload(&s, &sel), upload(&s, &cnt));
    let part = zeroed(m5::attention_part_bytes(k));
    let a = zeroed(t * ah * ad * 4);
    let b = zeroed(t * ah * ad * 4);
    m5::attention(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, a.addr(), ah * ad, 0).unwrap();
    m5::attention(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, b.addr(), ah * ad, part.addr()).unwrap();
    let ga = s.download::<u32>(a.addr(), t * ah * ad).unwrap();
    let gb = s.download::<u32>(b.addr(), t * ah * ad).unwrap();
    assert_eq!(ga, gb, "split vs per-row bits");
    // Row 2 has 33 selected keys. A packed 33-key stride must work even though the decode
    // kernel's shared-memory ring and whole-tile reads require padding.
    let r = 2;
    m5::attention(
        &s, dp.addr() + (r * ld * 4) as u64, ld, dkv.addr(), dks.addr(), dsel.addr() + (r * k * 4) as u64,
        dcnt.addr() + (r * 4) as u64, counts[r], 1, b.addr(), ah * ad, part.addr(),
    ).unwrap();
    assert_eq!(s.download::<u32>(b.addr(), ah * ad).unwrap(), ga[r * ah * ad..(r + 1) * ah * ad]);
    // Odd numbers of complete tiles still need an aligned V ring. Exercise both cache
    // formats, including a tail that crosses the boundary between the two warps.
    let kv16: Vec<u16> = (0..nkeys * 2 * ad).map(|_| (rng.next().to_bits() >> 16) as u16).collect();
    let dkv16 = upload(&s, &kv16);
    for (stride, count) in [(32, 32), (96, 95), (1056, 1025), (2048, 2048)] {
        let dc = upload(&s, &[count as i32]);
        let ids = dsel.addr() + (4 * k * 4) as u64; // The full 2048-key row.
        for bf16 in [false, true] {
            for (dst, scratch) in [(a.addr(), 0), (b.addr(), part.addr())] {
                if bf16 {
                    m5::attention16(&s, dp.addr(), ld, dkv16.addr(), ids, dc.addr(), stride, 1, dst, ah * ad, scratch).unwrap();
                } else {
                    m5::attention(&s, dp.addr(), ld, dkv.addr(), dks.addr(), ids, dc.addr(), stride, 1, dst, ah * ad, scratch).unwrap();
                }
            }
            assert_eq!(s.download::<u32>(a.addr(), ah * ad).unwrap(), s.download::<u32>(b.addr(), ah * ad).unwrap(),
                       "stride {stride}, count {count}, bf16 {bf16}");
        }
    }
    // CPU f64.
    let e4 = |c: u8| -> f64 { e4m3(c) as f64 };
    let mut worst = 0f64;
    for r in 0..t {
        for h in 0..ah {
            let q: Vec<f64> = (0..ad).map(|d| proj[r * ld + h * ad + d] as f64 / 16.0).collect();
            let keys = &sel[r * k..r * k + counts[r]];
            let sc: Vec<f64> = keys
                .iter()
                .map(|&s| {
                    let s = s as usize;
                    (0..ad).map(|d| q[d] * e4(kv[s * 2 * ad + d]) * kvs[s * 4 + d / 128] as f64).sum()
                })
                .collect();
            let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
            let l: f64 = p.iter().sum();
            let o: Vec<f64> = (0..ad)
                .map(|d| {
                    keys.iter()
                        .zip(&p)
                        .map(|(&s, &pp)| pp * e4(kv[s as usize * 2 * ad + ad + d]) * kvs[s as usize * 4 + 2 + d / 128] as f64)
                        .sum::<f64>()
                        / l
                })
                .collect();
            let big = o.iter().fold(0f64, |a, v| a.max(v.abs()));
            for d in 0..ad {
                let g = f32::from_bits(ga[r * ah * ad + h * ad + d]) as f64;
                worst = worst.max((g - o[d]).abs() / big);
            }
        }
    }
    assert!(worst < 1e-4, "attention vs CPU: worst error {worst:e} of the largest output");
}

/// E4M3 code to its value (no NaN codes expected).
fn e4m3(c: u8) -> f32 {
    let (sgn, e, m) = (c >> 7, (c >> 3) & 15, c & 7);
    let v = if e == 0 { m as f32 * 2f32.powi(-9) } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) };
    if sgn == 1 { -v } else { v }
}

/// Decode attention timing: one row over 2048 of 65536 cached keys (several caches rotated so L2 is cold).
#[test]
#[ignore]
fn attention_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x5eed_a77e_0000_0001);
    let (ah, ad, k) = (m5::AH, m5::AD, 2048usize);
    let nkeys = 65536usize;
    let ld = m5::A_PROJ;
    let proj: Vec<f32> = (0..ld).map(|_| rng.next() * 4.0).collect();
    let kv: Vec<u8> = (0..nkeys * 2 * ad).map(|_| ((rng.next().abs() * 126.0) as u8).min(0x7e)).collect();
    let kvs: Vec<f32> = (0..nkeys * 4).map(|_| 2f32.powi((rng.next() * 3.0) as i32 - 5)).collect();
    let mut sel: Vec<i32> = (0..nkeys as i32).step_by(nkeys / k).collect();
    sel.truncate(k);
    let cnt = vec![k as i32];
    let caches: Vec<_> = (0..6).map(|_| upload(&s, &kv)).collect();
    let (dp, dks, dsel, dcnt) = (upload(&s, &proj), upload(&s, &kvs), upload(&s, &sel), upload(&s, &cnt));
    let part = zeroed(m5::attention_part_bytes(k));
    let o = zeroed(ah * ad * 4);
    let reps = 3000;
    for round in 0..3 {
        s.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for i in 0..reps {
            m5::attention(&s, dp.addr(), ld, caches[i % caches.len()].addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, 1, o.addr(), ah * ad, part.addr())
                .unwrap();
        }
        s.synchronize().unwrap();
        if round > 0 {
            println!("decode attention k {k}: {:.1} us", t0.elapsed().as_secs_f64() / reps as f64 * 1e6);
        }
    }
}

/// The tiled prefill expert GEMM gives the bits of the decode GEMV (both: one sequential FP32 chain per
/// output) on many tokens with uneven expert loads.
#[test]
fn expert_gemm_matches_gemv_bitwise() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0e0e_7a11_0d00_5eed);
    let t = 300usize;
    let (lat, eh, ne, ke) = (m5::LAT, m5::EH, m5::NE, m5::KE);
    // Tokens pick from 60 experts with a skew (some experts get many pairs, some one).
    let mut ids = vec![0i32; t * ke];
    for tt in 0..t {
        let mut picked = Vec::new();
        while picked.len() < ke {
            let r = rng.next().abs();
            let e = ((r * r * 60.0) as usize).min(59) * 8 + 3;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        for (j, &e) in picked.iter().enumerate() {
            ids[tt * ke + j] = e as i32;
        }
    }
    let mut bits = 0x9e37_79b9u32;
    let mut rb = || {
        bits ^= bits << 13;
        bits ^= bits >> 17;
        bits ^= bits << 5;
        bits
    };
    let w1c: Vec<u8> = (0..ne * eh * lat / 2).map(|_| rb() as u8).collect();
    let w1s: Vec<u8> = (0..ne * eh * lat / 32).map(|_| 118 + (rb() % 6) as u8).collect();
    let w2c: Vec<u8> = (0..ne * lat * eh / 2).map(|_| rb() as u8).collect();
    let w2s: Vec<u8> = (0..ne * lat * eh / 32).map(|_| 116 + (rb() % 6) as u8).collect();
    let x: Vec<f32> = rng.vec(t * lat).iter().map(|v| v * 3.0).collect();
    let (dids, dx) = (upload(&s, &ids), upload(&s, &x));
    let (d1c, d1s, d2c, d2s) = (upload(&s, &w1c), upload(&s, &w1s), upload(&s, &w2c), upload(&s, &w2s));
    let plan = zeroed(m5::plan_len(t) * 4);
    let (pt, po) = (zeroed(t * ke * 4), zeroed(t * ke * 4));
    m5::moe_plan(&s, dids.addr(), t, plan.addr(), pt.addr(), po.addr()).unwrap();
    let pairs = t * ke;
    let (ha, hb) = (zeroed(pairs * eh * 4), zeroed(pairs * eh * 4));
    let (ya, yb) = (zeroed(pairs * lat * 4), zeroed(pairs * lat * 4));
    m5::expert_gemv(&s, true, dx.addr(), lat, pt.addr(), plan.addr(), pairs, d1c.addr(), d1s.addr(), eh, lat, 16.0, ha.addr(), eh).unwrap();
    m5::expert_gemm(&s, true, dx.addr(), lat, pt.addr(), plan.addr(), pairs, d1c.addr(), d1s.addr(), eh, lat, 16.0, hb.addr(), eh).unwrap();
    let a = s.download::<u32>(ha.addr(), pairs * eh).unwrap();
    let b = s.download::<u32>(hb.addr(), pairs * eh).unwrap();
    assert_eq!((0..a.len()).filter(|&i| a[i] != b[i]).count(), 0, "fc1 bits");
    m5::expert_gemv(&s, false, ha.addr(), eh, 0, plan.addr(), pairs, d2c.addr(), d2s.addr(), lat, eh, 16.0, ya.addr(), lat).unwrap();
    m5::expert_gemm(&s, false, ha.addr(), eh, 0, plan.addr(), pairs, d2c.addr(), d2s.addr(), lat, eh, 16.0, yb.addr(), lat).unwrap();
    let a = s.download::<u32>(ya.addr(), pairs * lat).unwrap();
    let b = s.download::<u32>(yb.addr(), pairs * lat).unwrap();
    assert_eq!((0..a.len()).filter(|&i| a[i] != b[i]).count(), 0, "fc2 bits");
    assert!(a.iter().any(|&v| v != 0));
}

/// One token takes the single-warp fc2 path. Also exercise multiple input rows in one
/// expert's plan, so a change to the staging loop cannot silently drop a pair.
#[test]
fn expert_fc2_single_token_matches_gemm() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let (n, k, pairs) = (m5::LAT, m5::EH, m5::KE);
    let mut rng = Rng(0xd247_1afa_37cb_9f18);
    let x = upload(&s, &rng.vec(pairs * k));
    // Both plans address only the first KE experts.
    let codes = upload(&s, &(0..pairs * n * k / 2).map(|_| (rng.next() * 128.0) as i8 as u8).collect::<Vec<_>>());
    let scales = upload(&s, &(0..pairs * n * k / 32).map(|_| 120 + (rng.next() * 5.0).abs() as u8).collect::<Vec<_>>());
    for distinct in [pairs, 3] {
        let ids = upload(&s, &(0..pairs).rev().map(|j| (j % distinct) as i32).collect::<Vec<_>>());
        let plan = zeroed(m5::plan_len(1) * 4);
        let (pt, po) = (zeroed(pairs * 4), zeroed(pairs * 4));
        m5::moe_plan(&s, ids.addr(), 1, plan.addr(), pt.addr(), po.addr()).unwrap();
        let (a, b) = (zeroed(pairs * n * 4), zeroed(pairs * n * 4));
        m5::expert_gemv(&s, false, x.addr(), k, 0, plan.addr(), pairs, codes.addr(), scales.addr(), n, k, 16.0, a.addr(), n).unwrap();
        m5::expert_gemm(&s, false, x.addr(), k, 0, plan.addr(), pairs, codes.addr(), scales.addr(), n, k, 16.0, b.addr(), n).unwrap();
        let got = s.download::<u32>(a.addr(), pairs * n).unwrap();
        assert_eq!(got, s.download::<u32>(b.addr(), pairs * n).unwrap(), "{distinct} active experts");
        assert!(got.chunks_exact(n).all(|row| row.iter().any(|&v| v != 0)));
    }
}

/// Prefill expert GEMM timing: 2048 tokens (one canonical chunk), uniform random experts.
#[test]
#[ignore]
fn expert_gemm_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let t = 2048usize;
    let (lat, eh, ne, ke) = (m5::LAT, m5::EH, m5::NE, m5::KE);
    let mut st = 0x1357_9bdfu32;
    let mut ids = vec![0i32; t * ke];
    for tt in 0..t {
        let mut picked: Vec<i32> = Vec::new();
        while picked.len() < ke {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            let e = (st % ne as u32) as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        ids[tt * ke..(tt + 1) * ke].copy_from_slice(&picked);
    }
    let dids = upload(&s, &ids);
    let (w1c, w1s, w2c, w2s) = (zeroed(ne * eh * lat / 2), zeroed(ne * eh * lat / 32), zeroed(ne * lat * eh / 2), zeroed(ne * lat * eh / 32));
    let x = zeroed(t * lat * 4);
    let pairs = t * ke;
    let (h, y) = (zeroed(pairs * eh * 4), zeroed(pairs * lat * 4));
    let plan = zeroed(m5::plan_len(t) * 4);
    let (pt, po) = (zeroed(pairs * 4), zeroed(pairs * 4));
    m5::moe_plan(&s, dids.addr(), t, plan.addr(), pt.addr(), po.addr()).unwrap();
    for round in 0..2 {
        let mut tm = [0f64; 2];
        for _ in 0..5 {
            s.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            m5::expert_gemm(&s, true, x.addr(), lat, pt.addr(), plan.addr(), pairs, w1c.addr(), w1s.addr(), eh, lat, 16.0, h.addr(), eh).unwrap();
            s.synchronize().unwrap();
            let t1 = std::time::Instant::now();
            m5::expert_gemm(&s, false, h.addr(), eh, 0, plan.addr(), pairs, w2c.addr(), w2s.addr(), lat, eh, 16.0, y.addr(), lat).unwrap();
            s.synchronize().unwrap();
            tm[0] += (t1 - t0).as_secs_f64() / 5.0;
            tm[1] += t1.elapsed().as_secs_f64() / 5.0;
        }
        if round == 1 {
            let fl = 2.0 * pairs as f64 * eh as f64 * lat as f64;
            println!("T {t}: fc1 {:.2} ms ({:.1} TFLOPS), fc2 {:.2} ms ({:.1} TFLOPS)", tm[0] * 1e3, fl / tm[0] / 1e12, tm[1] * 1e3, fl / tm[1] / 1e12);
        }
    }
}

/// The shared prefill GEMM's MXFP8 format (codes [n, k], UE8M0 bytes [n, k / 32]) gives the bits of its BF16
/// format on the BF16 matrix the codes stand for.
#[test]
fn gemm_mxfp8_matches_bf16_bitwise() {
    use quench6k_cuda::kernels::{self as k, WeightFormat};
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x3c6e_f372_fe94_f82b);
    for &(m, n, kk) in &[(37usize, 256usize, 3072usize), (300, 768, 4096), (2048, 512, 3072), (8192, 4096, 3072)] {
        let x: Vec<u16> = (0..m * kk).map(|_| half_bits(rng.next() * (2f32).powi((rng.next() * 8.0) as i32))).collect();
        let codes: Vec<u8> = (0..n * kk).map(|_| ((rng.next().abs() * 127.0) as u8).min(0x7e) | if rng.next() < 0.0 { 0x80 } else { 0 }).collect();
        let exps: Vec<u8> = (0..n * kk / 32).map(|_| (113.0 + rng.next().abs() * 10.0) as u8).collect();
        let w: Vec<u16> = (0..n * kk).map(|i| ((e4m3(codes[i]) * f32::from_bits((exps[i / 32] as u32) << 23)).to_bits() >> 16) as u16).collect();
        let (dx, dw, dc, de) = (upload(&s, &x), upload(&s, &w), upload(&s, &codes), upload(&s, &exps));
        let (ya, yb) = (zeroed(m * n * 4), zeroed(m * n * 4));
        k::gemm_f32(&s, dx.addr(), kk, WeightFormat::Bf16, dw.addr(), kk, 0, ya.addr(), n, m, n, kk, 1.0, false).unwrap();
        k::gemm_f32(&s, dx.addr(), kk, WeightFormat::Mxfp8, dc.addr(), kk, de.addr(), yb.addr(), n, m, n, kk, 1.0, false).unwrap();
        let a = s.download::<u32>(ya.addr(), m * n).unwrap();
        let b = s.download::<u32>(yb.addr(), m * n).unwrap();
        let bad = (0..m * n).filter(|&i| a[i] != b[i]).count();
        assert_eq!(bad, 0, "m {m} n {n} k {kk}: {bad} of {} differ", m * n);
    }
}

/// The MoE plan against a CPU grouping (stable: tokens ascending within an expert), with its pair tiles.
#[test]
fn moe_plan_matches_cpu() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let (ne, ke) = (m5::NE, m5::KE);
    let mut st = 0x2468_ace1u32;
    for &t in &[1usize, 3, 25, 300, 2048] {
        let mut ids = vec![0i32; t * ke];
        for tt in 0..t {
            let mut picked: Vec<i32> = Vec::new();
            while picked.len() < ke {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                // Skewed: half the picks from 12 experts.
                let e = if st & 1 == 0 { (st >> 1) % 12 } else { (st >> 1) % ne as u32 } as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            ids[tt * ke..(tt + 1) * ke].copy_from_slice(&picked);
        }
        let d = upload(&s, &ids);
        let (pl, pt, po) = (zeroed(m5::plan_len(t) * 4), zeroed(t * ke * 4), zeroed(t * ke * 4));
        m5::moe_plan(&s, d.addr(), t, pl.addr(), pt.addr(), po.addr()).unwrap();
        let plan = s.download::<i32>(pl.addr(), 5 * ne + 3).unwrap();
        let pair_tok = s.download::<i32>(pt.addr(), t * ke).unwrap();
        let pair_of = s.download::<i32>(po.addr(), t * ke).unwrap();
        let mut want_tok = Vec::new();
        let mut want_of = vec![0i32; t * ke];
        let (mut active, mut tiles) = (Vec::new(), 0usize);
        for e in 0..ne {
            assert_eq!(plan[e] as usize, want_tok.len(), "t {t} offset {e}");
            let p0 = want_tok.len();
            for (i, &x) in ids.iter().enumerate() {
                if x as usize == e {
                    want_of[i] = want_tok.len() as i32;
                    want_tok.push((i / ke) as i32);
                }
            }
            let np = want_tok.len() - p0;
            if np > 0 {
                let j = active.len();
                assert_eq!(plan[ne + 2 + j] as usize, e, "t {t} active {j}");
                assert_eq!((plan[2 * ne + 2 + 2 * j] as usize, plan[2 * ne + 3 + 2 * j] as usize), (p0, np), "t {t} range {j}");
                assert_eq!(plan[4 * ne + 2 + j] as usize, tiles, "t {t} tile start {j}");
                tiles += np.div_ceil(32);
                active.push(e);
            }
        }
        assert_eq!(plan[ne] as usize, t * ke);
        assert_eq!(plan[ne + 1] as usize, active.len());
        assert_eq!(plan[4 * ne + 2 + active.len()] as usize, tiles, "t {t} tiles");
        assert_eq!(pair_tok, want_tok, "t {t} pair_tok");
        assert_eq!(pair_of, want_of, "t {t} pair_of");
    }
}

/// The token-tiled router (32 to 64 tokens) gives the bits of the per-token one (few tokens).
#[test]
fn router_tiled_matches_per_token() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x7777_1111_2222_3333);
    let (ne, ke, d) = (m5::NE, m5::KE, 3072usize);
    let t = 64usize;
    let ldu = d + 64;
    let u: Vec<f32> = rng.vec(t * ldu);
    let gate: Vec<u16> = (0..ne * d).map(|_| half_bits(rng.next() * 0.05)).collect();
    let bias: Vec<f32> = rng.vec(ne).iter().map(|x| x * 0.01).collect();
    let (du, dg, db) = (upload(&s, &u), upload(&s, &gate), upload(&s, &bias));
    let run = |pieces: &[usize]| {
        let (ids, wts, sk) = (zeroed(t * ke * 4), zeroed(t * ke * 4), zeroed(m5::router_scratch_bytes(t)));
        let mut at = 0;
        for &n in pieces {
            let o = (at * ke * 4) as u64;
            m5::router(&s, du.addr() + (at * ldu * 4) as u64, ldu, dg.addr(), db.addr(), 2.5, n, ids.addr() + o, wts.addr() + o, sk.addr()).unwrap();
            at += n;
        }
        (s.download::<i32>(ids.addr(), t * ke).unwrap(), s.download::<u32>(wts.addr(), t * ke).unwrap())
    };
    let whole = run(&[t]);
    let pieces = run(&[1, 30, 2, 31]);
    assert_eq!(whole.0, pieces.0, "ids");
    assert_eq!(whole.1, pieces.1, "weights");
}

/// The multi-row indexer scores give the bits of the one-row kernel and write only each row's own keys.
#[test]
fn index_scores_rows_match_single() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0bad_cafe_5555_0002);
    let (iw, ih, id) = (m5::IH * m5::ID, m5::IH, m5::ID);
    // Rows 0..7 have at most topk keys (skipped); the last row group is partial.
    let (pos0, t, topk) = (2040usize, 21usize, 2048usize);
    let nmax = pos0 + t;
    let lds = nmax + 5;
    let qc: Vec<u8> = (0..t * iw).map(|_| (rng.next() * 100.0) as i8 as u8 & 0x77).collect();
    let qs: Vec<f32> = (0..t * ih).map(|_| 2f32.powi((rng.next() * 4.0) as i32 - 6)).collect();
    let ld = m5::A_PROJ;
    let proj: Vec<f32> = rng.vec(t * ld);
    let kc: Vec<u8> = (0..nmax * id).map(|_| (rng.next() * 100.0) as i8 as u8 & 0x77).collect();
    let ks: Vec<f32> = (0..nmax).map(|_| 2f32.powi((rng.next() * 4.0) as i32 - 6)).collect();
    let sentinel = vec![12345.0f32; t * lds];
    let (dqc, dqs, dp, dkc, dks) = (upload(&s, &qc), upload(&s, &qs), upload(&s, &proj), upload(&s, &kc), upload(&s, &ks));
    let (da, db) = (upload(&s, &sentinel), upload(&s, &sentinel));
    m5::index_scores(&s, dqc.addr(), dqs.addr(), dp.addr(), ld, dkc.addr(), dks.addr(), pos0, 0, nmax, t, topk, da.addr(), lds).unwrap();
    for r in 0..t {
        m5::index_scores(
            &s,
            dqc.addr() + (r * iw) as u64,
            dqs.addr() + (r * ih * 4) as u64,
            dp.addr() + (r * ld * 4) as u64,
            ld,
            dkc.addr(),
            dks.addr(),
            pos0 + r,
            0,
            pos0 + r + 1,
            1,
            topk,
            db.addr() + (r * lds * 4) as u64,
            lds,
        )
        .unwrap();
    }
    let a = s.download::<u32>(da.addr(), t * lds).unwrap();
    let b = s.download::<u32>(db.addr(), t * lds).unwrap();
    for r in 0..t {
        assert_eq!(a[r * lds..(r + 1) * lds], b[r * lds..(r + 1) * lds], "row {r}");
    }
    assert!(a[8 * lds..].iter().any(|&x| x != 12345.0f32.to_bits()));
}

/// Prefill attention timing: 2048 rows of 2048 selected keys, per-row kernel vs the tiled one.
#[test]
#[ignore]
fn attention_prefill_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let (ah, ad, k) = (m5::AH, m5::AD, 2048usize);
    let (t, nkeys) = (2048usize, 8192usize);
    let ld = m5::A_PROJ;
    let mut rng = Rng(0x1111_2222_3333_4444);
    let proj: Vec<f32> = rng.vec(t * ld);
    let kv: Vec<u8> = (0..nkeys * 2 * ad).map(|_| ((rng.next().abs() * 126.0) as u8).min(0x7e)).collect();
    let kvs: Vec<f32> = vec![0.01; nkeys * 4];
    let sel: Vec<i32> = (0..t * k).map(|i| ((i % k) * 3 + (i / k)) as i32 % nkeys as i32).collect();
    let cnt = vec![k as i32; t];
    let (dp, dkv, dks, dsel, dcnt) = (upload(&s, &proj), upload(&s, &kv), upload(&s, &kvs), upload(&s, &sel), upload(&s, &cnt));
    let part = zeroed(m5::attention_part_bytes(k));
    let o = zeroed(t * ah * ad * 4);
    for &p in &[0u64, part.addr(), 1, 0, part.addr(), 1] {
        s.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            if p == 1 {
                m5::attention_tc(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, o.addr(), ah * ad).unwrap();
            } else {
                m5::attention(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, o.addr(), ah * ad, p).unwrap();
            }
        }
        s.synchronize().unwrap();
        println!("{}: {:.2} ms", match p { 0 => "per-row", 1 => "tensor cores", _ => "tiled" }, t0.elapsed().as_secs_f64() * 1e3 / 3.0);
    }
}

/// The tiled prefill attention gives the bits of the per-row kernel.
#[test]
fn attention_tile_matches_rows() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x1357_2468_9abc_def0);
    let (ah, ad, k) = (m5::AH, m5::AD, 2048usize);
    let nkeys = 6000usize;
    let ld = m5::A_PROJ;
    let t = 45usize;
    let counts: Vec<usize> = (0..t).map(|r| [1, 2, 15, 16, 17, 33, 700, 2047, 2048][r % 9]).collect();
    let proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 4.0).collect();
    let kv: Vec<u8> = (0..nkeys * 2 * ad).map(|_| ((rng.next().abs() * 126.0) as u8).min(0x7e) | if rng.next() < 0.0 { 0x80 } else { 0 }).collect();
    let kvs: Vec<f32> = (0..nkeys * 4).map(|_| 2f32.powi((rng.next() * 3.0) as i32 - 5) * (1.0 + rng.next().abs())).collect();
    let mut sel = vec![0i32; t * k];
    for (r, &c) in counts.iter().enumerate() {
        // Distinct keys in a scrambled order (selection order is the chain order).
        let start = (r * 97) % (nkeys - k);
        for i in 0..c {
            sel[r * k + i] = (start + (i * 1031) % c) as i32;
        }
    }
    let cnt: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
    let (dp, dkv, dks, dsel, dcnt) = (upload(&s, &proj), upload(&s, &kv), upload(&s, &kvs), upload(&s, &sel), upload(&s, &cnt));
    let part = zeroed(m5::attention_part_bytes(k));
    let a = zeroed(t * ah * ad * 4);
    let b = zeroed(t * ah * ad * 4);
    m5::attention(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, a.addr(), ah * ad, 0).unwrap();
    m5::attention(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, b.addr(), ah * ad, part.addr()).unwrap();
    let ga = s.download::<u32>(a.addr(), t * ah * ad).unwrap();
    let gb = s.download::<u32>(b.addr(), t * ah * ad).unwrap();
    let bad = (0..ga.len()).filter(|&i| ga[i] != gb[i]).count();
    assert_eq!(bad, 0, "{bad} of {} outputs differ", ga.len());
}

/// Decode DSA timing: one query row over n cached keys: indexer scores (key caches rotated, cold) and the top-k
/// select (scores hot in L2, as in decode where the indexer has just written them).
#[test]
#[ignore]
fn dsa_decode_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0xd5a0_dec0_0000_0003);
    let (iw, ih, id, k) = (m5::IH * m5::ID, m5::IH, m5::ID, 2048usize);
    let ld = m5::A_PROJ;
    for &n in &[8192usize, 65536, 262144] {
        let pos0 = n - 1;
        let qc: Vec<u8> = (0..iw).map(|_| (rng.next() * 100.0) as i8 as u8 & 0x77).collect();
        let qs: Vec<f32> = (0..ih).map(|_| 2f32.powi((rng.next() * 4.0) as i32 - 6)).collect();
        let proj: Vec<f32> = rng.vec(ld);
        let kc: Vec<u8> = (0..n * id).map(|_| (rng.next() * 100.0) as i8 as u8 & 0x77).collect();
        let ks: Vec<f32> = (0..n).map(|_| 2f32.powi((rng.next() * 4.0) as i32 - 6)).collect();
        let copies = (512 << 20) / (n * id) + 1;
        let caches: Vec<_> = (0..copies).map(|_| upload(&s, &kc)).collect();
        let (dqc, dqs, dp, dks) = (upload(&s, &qc), upload(&s, &qs), upload(&s, &proj), upload(&s, &ks));
        let sc = zeroed(n * 4);
        let (sel, cnt) = (zeroed(k * 4), zeroed(4));
        let reps = (2_000_000_000 / (n * id)).clamp(200, 5000);
        for round in 0..3 {
            s.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..reps {
                m5::index_scores(&s, dqc.addr(), dqs.addr(), dp.addr(), ld, caches[i % copies].addr(), dks.addr(), pos0, 0, n, 1, k, sc.addr(), n)
                    .unwrap();
            }
            s.synchronize().unwrap();
            let ti = t0.elapsed().as_secs_f64() / reps as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                m5::select(&s, sc.addr(), n, pos0, 0, 1, k, sel.addr(), cnt.addr()).unwrap();
            }
            s.synchronize().unwrap();
            let ts = t0.elapsed().as_secs_f64() / reps as f64;
            if round > 0 {
                println!(
                    "n {n:7}: index_scores {:7.1} us ({:.0} GB/s keys), select {:7.1} us",
                    ti * 1e6,
                    (n * (id + 4)) as f64 / ti / 1e9,
                    ts * 1e6
                );
            }
        }
    }
}

/// The fused decode kernels give the bits of the separate ones: write + reads, router + plan, combine + norm,
/// the activation epilogue of the skinny GEMMs and the MXFP8 fc1 expert kernel.
#[test]
fn fused_kernels_match_separate() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0xf00d_f00d_1234_5678);
    let d = 3072usize;
    let dl = |b: &DeviceBuffer, n: usize| s.download::<u32>(b.addr(), n).unwrap();

    // write + up to two reads.
    for &(t, reads) in &[(1usize, 1usize), (3, 2), (5, 1)] {
        let streams: Vec<f32> = rng.vec(t * 3 * d).iter().map(|v| v * 4.0).collect();
        let (u1, u2) = (rng.vec(t * d), rng.vec(t * d));
        let (na, nb) = (rng.vec(d), rng.vec(d));
        let (ret, wr, fa, fb) = ([0.9f32, 1.1, 0.7], [0.3f32, -0.2, 0.5], [0.5f32, 0.25, -1.5], [1.25f32, -0.5, 0.75]);
        let (sa, sb) = (upload(&s, &streams), upload(&s, &streams));
        let (du1, du2, dna, dnb) = (upload(&s, &u1), upload(&s, &u2), upload(&s, &na), upload(&s, &nb));
        let (oa, ob, pa, pb) = (zeroed(t * d * 4), zeroed(t * d * 4), zeroed(t * d * 4), zeroed(t * d * 4));
        m5::write(&s, sa.addr(), t, &ret, &wr, du1.addr(), du2.addr(), d).unwrap();
        m5::read(&s, sa.addr(), t, &fa, dna.addr(), 1e-5, 0, oa.addr()).unwrap();
        if reads > 1 {
            m5::read(&s, sa.addr(), t, &fb, dnb.addr(), 1e-5, 0, ob.addr()).unwrap();
        }
        let mut rt = vec![m5::ReadTo { fac: &fa, norm: dna.addr(), out_f: pa.addr() }];
        if reads > 1 {
            rt.push(m5::ReadTo { fac: &fb, norm: dnb.addr(), out_f: pb.addr() });
        }
        m5::write_read(&s, sb.addr(), t, &ret, &wr, du1.addr(), du2.addr(), d, &rt, 1e-5).unwrap();
        assert_eq!(dl(&sa, t * 3 * d), dl(&sb, t * 3 * d), "streams t {t}");
        assert_eq!(dl(&oa, t * d), dl(&pa, t * d), "read a t {t}");
        assert_eq!(dl(&ob, t * d), dl(&pb, t * d), "read b t {t}");
    }

    // Router + plan (fused for up to 16 tokens; 20 takes the separate kernels).
    let (ne, ke) = (m5::NE, m5::KE);
    let gate: Vec<u16> = (0..ne * d).map(|_| half_bits(rng.next() * 0.05)).collect();
    let bias: Vec<f32> = rng.vec(ne).iter().map(|x| x * 0.01).collect();
    let (dg, db) = (upload(&s, &gate), upload(&s, &bias));
    for &t in &[1usize, 2, 7, 16, 20] {
        let u = rng.vec(t * d);
        let du = upload(&s, &u);
        let pl = m5::plan_len(t);
        let run = |fused: bool| {
            let (ids, wts, sk) = (zeroed(t * ke * 4), zeroed(t * ke * 4), zeroed(m5::router_scratch_bytes(t)));
            let (plan, pt, po) = (zeroed(pl * 4), zeroed(t * ke * 4), zeroed(t * ke * 4));
            if fused {
                m5::router_plan(&s, du.addr(), d, dg.addr(), db.addr(), 2.5, t, ids.addr(), wts.addr(), sk.addr(), plan.addr(), pt.addr(), po.addr()).unwrap();
            } else {
                m5::router(&s, du.addr(), d, dg.addr(), db.addr(), 2.5, t, ids.addr(), wts.addr(), sk.addr()).unwrap();
                m5::moe_plan(&s, ids.addr(), t, plan.addr(), pt.addr(), po.addr()).unwrap();
            }
            (dl(&ids, t * ke), dl(&wts, t * ke), dl(&plan, pl), dl(&pt, t * ke), dl(&po, t * ke))
        };
        let (a, b) = (run(false), run(true));
        assert_eq!(a.0, b.0, "ids t {t}");
        assert_eq!(a.1, b.1, "weights t {t}");
        assert_eq!(a.2, b.2, "plan t {t}");
        assert_eq!(a.3, b.3, "pair_tok t {t}");
        assert_eq!(a.4, b.4, "pair_of t {t}");
    }

    // Combine + norm.
    let lat = m5::LAT;
    for &t in &[1usize, 4] {
        let pairs = t * ke;
        let y: Vec<f32> = rng.vec(pairs * lat).iter().map(|v| v * 3.0).collect();
        let mut po: Vec<i32> = (0..pairs as i32).collect();
        po.reverse();
        let wts: Vec<f32> = rng.vec(pairs).iter().map(|v| v.abs()).collect();
        let nw = rng.vec(lat);
        let (dy, dpo, dw, dn) = (upload(&s, &y), upload(&s, &po), upload(&s, &wts), upload(&s, &nw));
        let (acc, oa, ob) = (zeroed(t * lat * 4), zeroed(t * lat * 4), zeroed(t * lat * 4));
        m5::moe_combine(&s, dy.addr(), lat, dpo.addr(), dw.addr(), t, acc.addr(), lat).unwrap();
        m5::rmsnorm(&s, acc.addr(), lat, t, lat, dn.addr(), 1e-5, 0, lat, oa.addr()).unwrap();
        m5::combine_norm(&s, dy.addr(), lat, dpo.addr(), dw.addr(), t, dn.addr(), 1e-5, ob.addr(), lat).unwrap();
        assert_eq!(dl(&oa, t * lat), dl(&ob, t * lat), "combine_norm t {t}");
    }

    // Skinny GEMMs with the activation epilogue (BF16 and MXFP8 weights).
    let (n, kk) = (4096usize, 3072usize);
    let w: Vec<u16> = (0..n * kk).map(|_| half_bits(rng.next() * 0.05)).collect();
    let w8: Vec<u8> = (0..n * kk).map(|_| (rng.next() * 100.0) as i8 as u8 & 0x77).collect();
    let e8: Vec<u8> = (0..n * kk / 32).map(|_| 118 + (rng.next().abs() * 6.0) as u8).collect();
    let (dw, dw8, de8) = (upload(&s, &w), upload(&s, &w8), upload(&s, &e8));
    for &m in &[1usize, 3] {
        let x: Vec<f32> = rng.vec(m * kk).iter().map(|v| v * 2.0).collect();
        let dx = upload(&s, &x);
        let (ya, yb) = (zeroed(m * n * 4), zeroed(m * n * 4));
        m5::skinny(&s, dx.addr(), kk, dw.addr(), n, kk, ya.addr(), n, m, true).unwrap();
        m5::act(&s, ya.addr(), n, m, n, 16.0, 0, n, ya.addr()).unwrap();
        m5::skinny_act(&s, dx.addr(), kk, dw.addr(), n, kk, yb.addr(), n, m, true, 16.0).unwrap();
        assert_eq!(dl(&ya, m * n), dl(&yb, m * n), "skinny_act m {m}");
        m5::skinny8(&s, dx.addr(), kk, dw8.addr(), de8.addr(), n, kk, ya.addr(), n, m, true).unwrap();
        m5::act(&s, ya.addr(), n, m, n, 16.0, 0, n, ya.addr()).unwrap();
        m5::skinny8_act(&s, dx.addr(), kk, dw8.addr(), de8.addr(), n, kk, yb.addr(), n, m, true, 16.0).unwrap();
        let a = dl(&ya, m * n);
        assert_eq!(a, dl(&yb, m * n), "skinny8_act m {m}");
        assert!(a.iter().any(|&v| v != 0));
    }

    // fc1 with MXFP8 of input and output rows vs mxfp8_rows -> expert_gemv -> mxfp8_rows.
    let eh = m5::EH;
    let mut bits = 0x1357_9bdfu32;
    let mut rb = || {
        bits ^= bits << 13;
        bits ^= bits >> 17;
        bits ^= bits << 5;
        bits
    };
    let w1c: Vec<u8> = (0..ne * eh * lat / 2).map(|_| rb() as u8).collect();
    let w1s: Vec<u8> = (0..ne * eh * lat / 32).map(|_| 118 + (rb() % 6) as u8).collect();
    let (d1c, d1s) = (upload(&s, &w1c), upload(&s, &w1s));
    for &t in &[1usize, 3] {
        let mut ids = Vec::new();
        for tt in 0..t {
            for j in 0..ke {
                ids.push(((tt * 7 + j * 37) % ne) as i32);
            }
        }
        let x: Vec<f32> = rng.vec(t * lat).iter().map(|v| v * 3.0).collect();
        let (dids, dx, dx2) = (upload(&s, &ids), upload(&s, &x), upload(&s, &x));
        let plan = zeroed(m5::plan_len(t) * 4);
        let (pt, po) = (zeroed(t * ke * 4), zeroed(t * ke * 4));
        m5::moe_plan(&s, dids.addr(), t, plan.addr(), pt.addr(), po.addr()).unwrap();
        let pairs = t * ke;
        let (ha, hb) = (zeroed(pairs * eh * 4), zeroed(pairs * eh * 4));
        m5::mxfp8_rows(&s, dx.addr(), lat, t, lat, dx.addr(), lat).unwrap();
        m5::expert_gemv(&s, true, dx.addr(), lat, pt.addr(), plan.addr(), pairs, d1c.addr(), d1s.addr(), eh, lat, 16.0, ha.addr(), eh).unwrap();
        m5::mxfp8_rows(&s, ha.addr(), eh, pairs, eh, ha.addr(), eh).unwrap();
        m5::expert_gemv_fc1_mx(&s, dx2.addr(), lat, pt.addr(), plan.addr(), pairs, d1c.addr(), d1s.addr(), eh, lat, 16.0, hb.addr(), eh).unwrap();
        let a = dl(&ha, pairs * eh);
        assert_eq!(a, dl(&hb, pairs * eh), "fc1 mx t {t}");
        assert!(a.iter().any(|&v| v != 0));
        // The input rows are left as they were.
        assert_eq!(dl(&dx2, t * lat), x.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}

/// The MTP layer's kernels: attention over a BF16 KV cache (the per-row, split and tiled paths give the same
/// bits, and match an FP64 CPU attention), the GDP state records of a verification step (each the state a
/// sequence of one-row steps reaches, bit for bit), token / image-row embedding, BF16 row stores and the
/// three-way add.
#[test]
fn mtp_kernels_match_cpu_and_decode() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x2468_ace0_1357_9bdf);
    let bf = |b: u16| f32::from_bits((b as u32) << 16);

    // BF16 attention.
    let (ah, ad, k) = (m5::AH, m5::AD, 2048usize);
    let nkeys = 6000usize;
    let ld = m5::A_PROJ;
    let t = 45usize;
    let counts: Vec<usize> = (0..t).map(|r| [1, 2, 15, 16, 17, 33, 700, 2047, 2048][r % 9]).collect();
    let proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 4.0).collect();
    let kv: Vec<u16> = (0..nkeys * 2 * ad).map(|_| half_bits(rng.next() * 3.0)).collect();
    let mut sel = vec![0i32; t * k];
    for (r, &c) in counts.iter().enumerate() {
        let start = (r * 97) % (nkeys - k);
        for i in 0..c {
            sel[r * k + i] = (start + (i * 1031) % c) as i32;
        }
    }
    let cnt: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
    let (dp, dkv, dsel, dcnt) = (upload(&s, &proj), upload(&s, &kv), upload(&s, &sel), upload(&s, &cnt));
    let part = zeroed(m5::attention_part_bytes(k));
    let run = |rows: usize, part: u64| -> Vec<u32> {
        let o = zeroed(rows * ah * ad * 4);
        m5::attention16(&s, dp.addr(), ld, dkv.addr(), dsel.addr(), dcnt.addr(), k, rows, o.addr(), ah * ad, part).unwrap();
        s.download::<u32>(o.addr(), rows * ah * ad).unwrap()
    };
    let rows_path = run(t, 0);
    let tiled = run(t, part.addr());
    assert_eq!(rows_path, tiled, "BF16 attention: tiled vs per-row bits");
    let few = m5::ATT_PART_ROWS;
    assert_eq!(&rows_path[..few * ah * ad], &run(few, part.addr())[..], "BF16 attention: split vs per-row bits");
    let mut worst = 0f64;
    for r in 0..t {
        let keys = &sel[r * k..r * k + counts[r]];
        for h in 0..ah {
            let q: Vec<f64> = (0..ad).map(|d| proj[r * ld + h * ad + d] as f64 / 16.0).collect();
            let sc: Vec<f64> = keys.iter().map(|&j| (0..ad).map(|d| q[d] * bf(kv[j as usize * 2 * ad + d]) as f64).sum()).collect();
            let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
            let l: f64 = p.iter().sum();
            let o: Vec<f64> =
                (0..ad).map(|d| keys.iter().zip(&p).map(|(&j, &pp)| pp * bf(kv[j as usize * 2 * ad + ad + d]) as f64).sum::<f64>() / l).collect();
            let big = o.iter().fold(0f64, |a, v| a.max(v.abs()));
            for d in 0..ad {
                worst = worst.max((f32::from_bits(rows_path[r * ah * ad + h * ad + d]) as f64 - o[d]).abs() / big);
            }
        }
    }
    assert!(worst < 1e-4, "BF16 attention vs CPU: worst error {worst:e} of the largest output");

    // GDP records: a 4-row step from a warmed-up state records the states after rows 0, 1, 2; one-row steps
    // from the same state reach them.
    let gl = m5::G_PROJ;
    let (sb, cb) = (m5::GH * m5::GV * m5::GK, 3 * m5::GCONV);
    let w: Vec<f32> = rng.vec(m5::GCONV * 4).iter().map(|x| x * 0.8).collect();
    let a_log: Vec<f32> = rng.vec(m5::GH).iter().map(|x| x * 0.5).collect();
    let dt_bias: Vec<f32> = rng.vec(m5::GH);
    let (dw, da, db) = (upload(&s, &w), upload(&s, &a_log), upload(&s, &dt_bias));
    let warm: Vec<f32> = rng.vec(9 * gl).iter().map(|x| x * 2.0).collect();
    let step: Vec<f32> = rng.vec(4 * gl).iter().map(|x| x * 2.0).collect();
    let state = zeroed(sb * 4);
    let conv_state = zeroed(cb * 4);
    let conv = zeroed(9 * m5::GCONV * 4);
    let out = zeroed(9 * m5::GZ * 4);
    let dwarm = upload(&s, &warm);
    m5::gdp_conv(&s, dwarm.addr(), gl, 9, dw.addr(), conv_state.addr(), conv.addr()).unwrap();
    m5::gdp_scan(&s, conv.addr(), dwarm.addr(), gl, da.addr(), db.addr(), state.addr(), 9, out.addr(), m5::GZ).unwrap();
    let s0 = s.download::<f32>(state.addr(), sb).unwrap();
    let c0 = s.download::<f32>(conv_state.addr(), cb).unwrap();
    // The step with records (row stride: one state + one conv state).
    let rec_ld = sb + cb;
    let rec = zeroed(3 * rec_ld * 4);
    let dstep = upload(&s, &step);
    let (st4, cs4) = (upload(&s, &s0), upload(&s, &c0));
    m5::gdp_conv_rec(&s, dstep.addr(), gl, 4, dw.addr(), cs4.addr(), conv.addr(), rec.addr() + (sb * 4) as u64, rec_ld).unwrap();
    m5::gdp_scan_rec(&s, conv.addr(), dstep.addr(), gl, da.addr(), db.addr(), st4.addr(), 4, out.addr(), m5::GZ, rec.addr(), rec_ld).unwrap();
    let recs = s.download::<u32>(rec.addr(), 3 * rec_ld).unwrap();
    let out4 = s.download::<u32>(out.addr(), 4 * m5::GZ).unwrap();
    let final4 = s.download::<u32>(st4.addr(), sb).unwrap();
    // One row at a time.
    let (st1, cs1) = (upload(&s, &s0), upload(&s, &c0));
    let dstep1 = upload(&s, &step);
    for r in 0..4 {
        let p = dstep1.addr() + (r * gl * 4) as u64;
        m5::gdp_conv(&s, p, gl, 1, dw.addr(), cs1.addr(), conv.addr()).unwrap();
        m5::gdp_scan(&s, conv.addr(), p, gl, da.addr(), db.addr(), st1.addr(), 1, out.addr(), m5::GZ).unwrap();
        assert_eq!(s.download::<u32>(out.addr(), m5::GZ).unwrap(), &out4[r * m5::GZ..(r + 1) * m5::GZ], "GDP output row {r}");
        let st = s.download::<u32>(st1.addr(), sb).unwrap();
        let cs = s.download::<u32>(cs1.addr(), cb).unwrap();
        if r < 3 {
            assert_eq!(&recs[r * rec_ld..r * rec_ld + sb], &st[..], "GDP state record {r}");
            assert_eq!(&recs[r * rec_ld + sb..(r + 1) * rec_ld], &cs[..], "GDP conv record {r}");
        } else {
            assert_eq!(st, final4, "GDP state after the step");
        }
    }

    // Embedding rows (row 1 and 3 from the image embeddings).
    let (vocab, d) = (50usize, m5::D);
    let table: Vec<u16> = (0..vocab * d).map(|_| half_bits(rng.next())).collect();
    let emb = rng.vec(4 * d);
    let tokens = [7i32, 10, 49, 10, 0];
    let img = [-1i32, 2, -1, 0, -1];
    let (dt, dtab, dimg, demb) = (upload(&s, &tokens), upload(&s, &table), upload(&s, &img), upload(&s, &emb));
    let e = zeroed(5 * d * 4);
    m5::embed_rows(&s, dt.addr(), 5, dtab.addr(), dimg.addr(), demb.addr(), e.addr()).unwrap();
    let got = s.download::<f32>(e.addr(), 5 * d).unwrap();
    for r in 0..5 {
        let want: Vec<f32> =
            if img[r] >= 0 { emb[img[r] as usize * d..(img[r] as usize + 1) * d].to_vec() } else { table[tokens[r] as usize * d..(tokens[r] as usize + 1) * d].iter().map(|&b| bf(b)).collect() };
        assert_eq!(&got[r * d..(r + 1) * d], &want[..], "embed row {r}");
    }

    // BF16 rows at a device row offset.
    let (rows, n, ldx, ldo) = (3usize, 512usize, 600usize, 520usize);
    let x: Vec<f32> = rng.vec(rows * ldx).iter().map(|v| v * 1e3).collect();
    let (dx, doff) = (upload(&s, &x), upload(&s, &[5i32]));
    let o = zeroed((5 + rows) * ldo * 2);
    m5::bf16_rows(&s, dx.addr(), ldx, rows, n, o.addr(), ldo, doff.addr()).unwrap();
    let got = s.download::<u16>(o.addr(), (5 + rows) * ldo).unwrap();
    for r in 0..rows {
        for c in 0..n {
            assert_eq!(got[(5 + r) * ldo + c], half_bits(x[r * ldx + c]), "bf16_rows ({r}, {c})");
        }
    }

    // (a + b) + c and a + b.
    let cnt = 10_000usize;
    let (a, b, c) = (rng.vec(cnt), rng.vec(cnt), rng.vec(cnt));
    let (da_, db_, dc_) = (upload(&s, &a), upload(&s, &b), upload(&s, &c));
    let o = zeroed(cnt * 4);
    m5::add3(&s, da_.addr(), db_.addr(), dc_.addr(), o.addr(), cnt).unwrap();
    let got = s.download::<f32>(o.addr(), cnt).unwrap();
    assert!((0..cnt).all(|i| got[i].to_bits() == ((a[i] + b[i]) + c[i]).to_bits()), "add3");
    m5::add3(&s, da_.addr(), db_.addr(), 0, o.addr(), cnt).unwrap();
    let got = s.download::<f32>(o.addr(), cnt).unwrap();
    assert!((0..cnt).all(|i| got[i].to_bits() == (a[i] + b[i]).to_bits()), "add (no c)");
}

/// MXFP8 codes + exponents (mx8q) stand for the values of mxfp8_rows, bit for bit.
#[test]
fn mx8q_matches_mxfp8_rows() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x7a7a_0101_cafe_f00d);
    let (rows, n, ld) = (77usize, 768usize, 800usize);
    let mut x: Vec<f32> = (0..rows * ld).map(|_| rng.next() * 2f32.powi((rng.next() * 20.0) as i32)).collect();
    for v in &mut x[3 * ld..3 * ld + 32] {
        *v = 0.0; // an all-zero group
    }
    x[5 * ld + 40] = 1e30;
    x[6 * ld + 70] = 1e-40; // subnormal
    let dx = upload(&s, &x);
    let (want, codes, exps) = (zeroed(rows * n * 4), zeroed(rows * n), zeroed(rows * n / 32));
    m5::mxfp8_rows(&s, dx.addr(), ld, rows, n, want.addr(), n).unwrap();
    m5::mx8q(&s, dx.addr(), ld, rows, n, codes.addr(), n, exps.addr(), n / 32).unwrap();
    let want = s.download::<f32>(want.addr(), rows * n).unwrap();
    let c = s.download::<u8>(codes.addr(), rows * n).unwrap();
    let e = s.download::<u8>(exps.addr(), rows * n / 32).unwrap();
    for i in 0..rows * n {
        let v = e4m3(c[i]) as f64 * 2f64.powi(e[i / 32] as i32 - 127);
        assert_eq!((v as f32).to_bits(), want[i].to_bits(), "element {i}: {v} vs {}", want[i]);
    }
}

/// Random MXFP4 weights for `used` experts of a stacked [NE, n, k] matrix (others zero), scales from `lo`.
fn mxfp4_experts(used: &std::collections::BTreeSet<usize>, n: usize, k: usize, lo: u8, seed: u32) -> (Vec<u8>, Vec<u8>) {
    let mut bits = seed;
    let mut rb = || {
        bits ^= bits << 13;
        bits ^= bits >> 17;
        bits ^= bits << 5;
        bits
    };
    let ne = m5::NE;
    let (mut c, mut sc) = (vec![0u8; ne * n * k / 2], vec![127u8; ne * n * k / 32]);
    for &e in used {
        for b in &mut c[e * n * k / 2..(e + 1) * n * k / 2] {
            *b = rb() as u8;
        }
        for b in &mut sc[e * n * k / 32..(e + 1) * n * k / 32] {
            *b = lo + (rb() % 6) as u8;
        }
    }
    (c, sc)
}

/// The tensor-core expert GEMMs against an FP64 CPU reference on the same operands (MXFP8 x MXFP4), against the
/// FP32 kernels (expert_gemm), and row-invariant: a token's results do not depend on the other tokens of the call.
#[test]
fn expert_mma_matches_cpu_and_is_row_invariant() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0bad_cafe_1234_9876);
    let (lat, eh, ke) = (m5::LAT, m5::EH, m5::KE);
    let t = 300usize;
    // Skewed routing over 40 experts: some get many pairs (several tiles), some few.
    let mut ids = vec![0i32; t * ke];
    for tt in 0..t {
        let mut picked = Vec::new();
        while picked.len() < ke {
            let r = rng.next().abs();
            let e = ((r * r * 40.0) as usize).min(39) * 12 + 5;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        for (j, &e) in picked.iter().enumerate() {
            ids[tt * ke + j] = e as i32;
        }
    }
    let used: std::collections::BTreeSet<usize> = ids.iter().map(|&e| e as usize).collect();
    let (w1c, w1s) = mxfp4_experts(&used, eh, lat, 118, 0x2468_ace1);
    let (w2c, w2s) = mxfp4_experts(&used, lat, eh, 116, 0x1357_9bdf);
    let x: Vec<f32> = rng.vec(t * lat).iter().map(|v| v * 3.0).collect();
    let (d1c, d1s, d2c, d2s) = (upload(&s, &w1c), upload(&s, &w1s), upload(&s, &w2c), upload(&s, &w2s));
    let clamp = 16f32;
    // One run over the first `tt` tokens: (fc1 codes, fc1 exponents, fc2 FP32) per pair, in pair order, and the plan's pair_of.
    type Run = (Vec<u8>, Vec<u8>, Vec<f32>, Vec<i32>, Vec<i32>);
    let run = |tt: usize| -> Run {
        let dids = upload(&s, &ids[..tt * ke]);
        let dx = upload(&s, &x[..tt * lat]);
        let pairs = tt * ke;
        let plan = zeroed(m5::plan_len(tt) * 4);
        let (pt, po) = (zeroed(pairs * 4), zeroed(pairs * 4));
        m5::moe_plan(&s, dids.addr(), tt, plan.addr(), pt.addr(), po.addr()).unwrap();
        let tiles = zeroed(m5::em_tiles_len(pairs) * 4);
        let (xc, xe) = (zeroed(tt * lat), zeroed(tt * lat / 32));
        let (hc, he, y) = (zeroed(pairs * eh), zeroed(pairs * eh / 32), zeroed(pairs * lat * 4));
        m5::mx8q(&s, dx.addr(), lat, tt, lat, xc.addr(), lat, xe.addr(), lat / 32).unwrap();
        m5::em_tiles(&s, plan.addr(), tiles.addr()).unwrap();
        m5::expert_mma(&s, true, xc.addr(), xe.addr(), pt.addr(), tiles.addr(), pairs, d1c.addr(), d1s.addr(), eh, lat, clamp, 0, 0, hc.addr(), he.addr()).unwrap();
        m5::expert_mma(&s, false, hc.addr(), he.addr(), 0, tiles.addr(), pairs, d2c.addr(), d2s.addr(), lat, eh, clamp, y.addr(), lat, 0, 0).unwrap();
        (
            s.download::<u8>(hc.addr(), pairs * eh).unwrap(),
            s.download::<u8>(he.addr(), pairs * eh / 32).unwrap(),
            s.download::<f32>(y.addr(), pairs * lat).unwrap(),
            s.download::<i32>(po.addr(), pairs).unwrap(),
            s.download::<i32>(pt.addr(), pairs).unwrap(),
        )
    };
    let (hc, he, y, pair_of, pair_tok) = run(t);
    let xq = mxfp8_cpu(&x);
    let wv = |c: &[u8], sc: &[u8], e: usize, n: usize, k: usize, r: usize, i: usize| -> f64 {
        let base = e * n * k;
        let byte = c[(base + r * k + i) / 2];
        let code = if i.is_multiple_of(2) { byte & 15 } else { byte >> 4 };
        e2m1(code) as f64 * 2f64.powi(sc[(base + r * k + i) / 32] as i32 - 127)
    };
    let deq = |c: &[u8], e: &[u8], i: usize| e4m3(c[i]) as f64 * 2f64.powi(e[i / 32] as i32 - 127);
    // fc1: FP64 sum of the same operands, BF16, clamp-square, MXFP8; the GPU's codes may differ where the FP32
    // tensor-core sum rounds across a BF16 or E4M3 boundary.
    // Every 6th token (the CPU sums are slow), in parallel.
    let check = |tt: usize| -> (usize, f64, f64) {
        let (mut fc1_diff, mut fc1_worst, mut fc2_worst) = (0usize, 0f64, 0f64);
        for j in 0..ke {
            let e = ids[tt * ke + j] as usize;
            let p = pair_of[tt * ke + j] as usize;
            assert_eq!(pair_tok[p] as usize, tt);
            let mut h = vec![0f32; eh];
            for (r, hv) in h.iter_mut().enumerate() {
                let a: f64 = (0..lat).map(|i| wv(&w1c, &w1s, e, eh, lat, r, i) * xq[tt * lat + i] as f64).sum();
                let yb = quench6k_cuda::bf16::to_f32(quench6k_cuda::bf16::from_f32(a as f32));
                let v = (clamp * (yb / clamp).tanh()).max(0.0);
                *hv = v * v;
            }
            let hq = mxfp8_cpu(&h);
            let hmax = hq.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            for (r, &want) in hq.iter().enumerate() {
                let g = deq(&hc, &he, p * eh + r);
                if g != want as f64 {
                    fc1_diff += 1;
                    fc1_worst = fc1_worst.max((g - hq[r] as f64).abs() / hmax.max(1e-30));
                }
            }
            // fc2 on the GPU's own fc1 values: only the summation differs from FP64.
            let mut ymax = 0f64;
            let want: Vec<f64> = (0..lat)
                .map(|r| {
                    let a: f64 = (0..eh).map(|i| wv(&w2c, &w2s, e, lat, eh, r, i) * deq(&hc, &he, p * eh + i)).sum();
                    ymax = ymax.max(a.abs());
                    a
                })
                .collect();
            for r in 0..lat {
                fc2_worst = fc2_worst.max((y[p * lat + r] as f64 - want[r]).abs() / ymax.max(1e-30));
            }
        }
        (fc1_diff, fc1_worst, fc2_worst)
    };
    let sampled: Vec<usize> = (0..t).step_by(6).collect();
    let res: Vec<(usize, f64, f64)> = std::thread::scope(|sc| {
        let hs: Vec<_> = sampled.chunks(4).map(|c| sc.spawn(|| c.iter().map(|&tt| check(tt)).collect::<Vec<_>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let fc1_diff: usize = res.iter().map(|r| r.0).sum();
    let fc1_worst = res.iter().fold(0f64, |m, r| m.max(r.1));
    let fc2_worst = res.iter().fold(0f64, |m, r| m.max(r.2));
    let total = sampled.len() * ke * eh;
    println!("fc1: {fc1_diff} of {total} values differ from FP64 (worst {fc1_worst:e} of the row max); fc2 worst {fc2_worst:e}");
    assert!(fc1_diff * 200 < total, "fc1: {fc1_diff} of {total} values differ");
    assert!(fc1_worst < 0.07, "fc1 worst {fc1_worst:e}");
    assert!(fc2_worst < 1e-5, "fc2 worst {fc2_worst:e}");
    // Row invariance: the first 97 tokens alone give their bits of the full run (tiles differ).
    let tt = 97;
    let (hc2, he2, y2, pair_of2, _) = run(tt);
    for i in 0..tt * ke {
        let (pa, pb) = (pair_of[i] as usize, pair_of2[i] as usize);
        assert_eq!(hc[pa * eh..(pa + 1) * eh], hc2[pb * eh..(pb + 1) * eh], "fc1 codes of pair {i}");
        assert_eq!(he[pa * eh / 32..(pa + 1) * eh / 32], he2[pb * eh / 32..(pb + 1) * eh / 32], "fc1 exponents of pair {i}");
        let (a, b): (Vec<u32>, Vec<u32>) = ((0..lat).map(|r| y[pa * lat + r].to_bits()).collect(), (0..lat).map(|r| y2[pb * lat + r].to_bits()).collect());
        assert_eq!(a, b, "fc2 of pair {i}");
    }
    // Against the FP32 kernels: the same values up to the summation (FP32 fc1 -> mxfp8_rows).
    let dids = upload(&s, &ids);
    let dx = upload(&s, &xq);
    let pairs = t * ke;
    let plan = zeroed(m5::plan_len(t) * 4);
    let (pt, po) = (zeroed(pairs * 4), zeroed(pairs * 4));
    m5::moe_plan(&s, dids.addr(), t, plan.addr(), pt.addr(), po.addr()).unwrap();
    let h32 = zeroed(pairs * eh * 4);
    m5::expert_gemm(&s, true, dx.addr(), lat, pt.addr(), plan.addr(), pairs, d1c.addr(), d1s.addr(), eh, lat, clamp, h32.addr(), eh).unwrap();
    m5::mxfp8_rows(&s, h32.addr(), eh, pairs, eh, h32.addr(), eh).unwrap();
    let h32 = s.download::<f32>(h32.addr(), pairs * eh).unwrap();
    let same = (0..pairs * eh).filter(|&i| deq(&hc, &he, i) as f32 == h32[i]).count();
    println!("fc1 TC vs FP32 kernels: {same} of {} values equal", pairs * eh);
    assert!(same * 100 > pairs * eh * 99, "fc1 TC vs FP32: {same} of {} equal", pairs * eh);
}

/// Prefill tensor-core expert GEMM timing: 2048 tokens (one canonical chunk), uniform random experts, weights
/// rotated over copies (cold L2).
#[test]
#[ignore]
fn expert_mma_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let t: usize = std::env::var("EM_T").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let (lat, eh, ne, ke) = (m5::LAT, m5::EH, m5::NE, m5::KE);
    let mut st = 0x1357_9bdfu32;
    let mut ids = vec![0i32; t * ke];
    for tt in 0..t {
        let mut picked: Vec<i32> = Vec::new();
        while picked.len() < ke {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            let e = (st % ne as u32) as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        ids[tt * ke..(tt + 1) * ke].copy_from_slice(&picked);
    }
    let dids = upload(&s, &ids);
    const COPIES: usize = 3; // 3 x 1.6 GB of expert weights
    let w: Vec<_> = (0..COPIES).map(|_| (zeroed(ne * eh * lat / 2), zeroed(ne * eh * lat / 32), zeroed(ne * lat * eh / 2), zeroed(ne * lat * eh / 32))).collect();
    let pairs = t * ke;
    let (xc, xe) = (zeroed(t * lat), zeroed(t * lat / 32));
    let (hc, he, y) = (zeroed(pairs * eh), zeroed(pairs * eh / 32), zeroed(pairs * lat * 4));
    let plan = zeroed(m5::plan_len(t) * 4);
    let (pt, po) = (zeroed(pairs * 4), zeroed(pairs * 4));
    let tiles = zeroed(m5::em_tiles_len(pairs) * 4);
    m5::moe_plan(&s, dids.addr(), t, plan.addr(), pt.addr(), po.addr()).unwrap();
    m5::em_tiles(&s, plan.addr(), tiles.addr()).unwrap();
    let ev: Vec<_> = (0..4).map(|_| quench6k_cuda::Event::timing().unwrap()).collect();
    let (mut t1, mut t2) = (Vec::new(), Vec::new());
    for it in 0..24 {
        let (w1c, w1s, w2c, w2s) = &w[it % COPIES];
        ev[0].record(&s).unwrap();
        m5::expert_mma(&s, true, xc.addr(), xe.addr(), pt.addr(), tiles.addr(), pairs, w1c.addr(), w1s.addr(), eh, lat, 16.0, 0, 0, hc.addr(), he.addr()).unwrap();
        ev[1].record(&s).unwrap();
        m5::expert_mma(&s, false, hc.addr(), he.addr(), 0, tiles.addr(), pairs, w2c.addr(), w2s.addr(), lat, eh, 16.0, y.addr(), lat, 0, 0).unwrap();
        ev[2].record(&s).unwrap();
        s.synchronize().unwrap();
        if it >= 4 {
            t1.push(quench6k_cuda::Event::elapsed_ms(&ev[0], &ev[1]).unwrap());
            t2.push(quench6k_cuda::Event::elapsed_ms(&ev[1], &ev[2]).unwrap());
        }
    }
    t1.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t2.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let fl = 2.0 * pairs as f64 * eh as f64 * lat as f64;
    let (m1, m2) = (t1[t1.len() / 2] as f64, t2[t2.len() / 2] as f64);
    println!("T {t}: fc1 {m1:.3} ms ({:.0} TFLOPS, {:.0} GB/s weights), fc2 {m2:.3} ms ({:.0} TFLOPS, {:.0} GB/s weights)",
        fl / m1 / 1e9, (ne * eh * lat / 2) as f64 / m1 / 1e6, fl / m2 / 1e9, (ne * eh * lat / 2) as f64 / m2 / 1e6);
}

/// Random MXFP8 operands: codes (no NaN) and E8M0 exponents around `e0`.
fn mx8_rand(rng: &mut Rng, rows: usize, k: usize, e0: f32) -> (Vec<u8>, Vec<u8>) {
    let codes: Vec<u8> = (0..rows * k).map(|_| ((rng.next().abs() * 127.0) as u8).min(0x7e) | if rng.next() < 0.0 { 0x80 } else { 0 }).collect();
    let exps: Vec<u8> = (0..rows * k / 32).map(|_| (e0 + rng.next() * 4.0) as u8).collect();
    (codes, exps)
}

/// The dense MXFP8 tensor-core GEMM against FP64 on the same operands (odd M and N, N not a multiple of 8).
#[test]
fn mx8_gemm_matches_cpu() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0dd5_eed5_c0ff_ee11);
    for &(m, n, kk) in &[(37usize, 260usize, 3072usize), (300, 4740, 3072), (130, 3072, 12288)] {
        let (xc, xe) = mx8_rand(&mut rng, m, kk, 120.0);
        let (wc, we) = mx8_rand(&mut rng, n, kk, 115.0);
        let ldy = n + 6;
        let (dxc, dxe, dwc, dwe) = (upload(&s, &xc), upload(&s, &xe), upload(&s, &wc), upload(&s, &we));
        let y = zeroed(m * ldy * 4);
        m5::mx8_gemm(&s, dxc.addr(), dxe.addr(), dwc.addr(), dwe.addr(), y.addr(), ldy, m, n, kk).unwrap();
        let got = s.download::<f32>(y.addr(), m * ldy).unwrap();
        let deq = |c: &[u8], e: &[u8], i: usize| e4m3(c[i]) as f64 * 2f64.powi(e[i / 32] as i32 - 127);
        let wd: Vec<f64> = (0..n * kk).map(|i| deq(&wc, &we, i)).collect();
        let rows: Vec<usize> = (0..m).step_by(7).chain([m - 1]).collect();
        let res: Vec<(f64, f64)> = std::thread::scope(|sc| {
            let hs: Vec<_> = rows
                .chunks(4)
                .map(|c| {
                    let (wd, xc, xe, got) = (&wd, &xc, &xe, &got);
                    sc.spawn(move || {
                        let (mut worst, mut mean) = (0f64, 0f64);
                        for &r in c {
                            let x: Vec<f64> = (0..kk).map(|i| deq(xc, xe, r * kk + i)).collect();
                            for col in 0..n {
                                let (mut a, mut mag) = (0f64, 0f64);
                                for i in 0..kk {
                                    a += x[i] * wd[col * kk + i];
                                    mag += (x[i] * wd[col * kk + i]).abs();
                                }
                                let e = (got[r * ldy + col] as f64 - a).abs() / mag.max(1e-300);
                                worst = worst.max(e);
                                mean += e;
                            }
                        }
                        (worst, mean / (c.len() * n) as f64)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let worst = res.iter().fold(0f64, |a, r| a.max(r.0));
        let mean = res.iter().map(|r| r.1).sum::<f64>() / res.len() as f64;
        println!("mx8_gemm {m}x{n}x{kk}: error / sum|products| worst {worst:e}, mean {mean:e}");
        // FP32 sums of 32-value block partials: a few ulps of the magnitude.
        assert!(worst < 2e-6, "worst {worst:e}");
        // Columns past n untouched.
        assert!((0..m).all(|r| (n..ldy).all(|c| got[r * ldy + c] == 0.0)));
    }
}

/// Dense prefill GEMMs at 2048 rows: MXFP8 tensor cores vs the shared GEMM (hi + lo BF16, MXFP8 weights).
#[test]
#[ignore]
fn mx8_gemm_bench() {
    use quench6k_cuda::kernels::{self as k, WeightFormat};
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let m = 2048usize;
    let ev: Vec<_> = (0..3).map(|_| quench6k_cuda::Event::timing().unwrap()).collect();
    for &(n, kk) in &[(4096usize, 3072usize), (3072, 4096), (12288, 3072), (3072, 12288), (4740, 3072), (18528, 3072)] {
        let (xc, xe) = (zeroed(m * kk), zeroed(m * kk / 32));
        let (xh, xl) = (zeroed(m * kk * 2), zeroed(m * kk * 2));
        let (wc, we) = (zeroed(n * kk), zeroed(n * kk / 32));
        let wb = zeroed(n * kk * 2);
        let y = zeroed(m * n * 4);
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        for it in 0..12 {
            ev[0].record(&s).unwrap();
            m5::mx8_gemm(&s, xc.addr(), xe.addr(), wc.addr(), we.addr(), y.addr(), n, m, n, kk).unwrap();
            ev[1].record(&s).unwrap();
            k::gemm_f32(&s, xh.addr(), kk, WeightFormat::Mxfp8, wc.addr(), kk, we.addr(), y.addr(), n, m, n, kk, 1.0, false).unwrap();
            k::gemm_f32(&s, xl.addr(), kk, WeightFormat::Mxfp8, wc.addr(), kk, we.addr(), y.addr(), n, m, n, kk, 1.0, true).unwrap();
            ev[2].record(&s).unwrap();
            s.synchronize().unwrap();
            let t0 = quench6k_cuda::Event::elapsed_ms(&ev[0], &ev[1]).unwrap();
            let t1 = quench6k_cuda::Event::elapsed_ms(&ev[1], &ev[2]).unwrap();
            ev[0].record(&s).unwrap();
            k::gemm_f32(&s, xh.addr(), kk, WeightFormat::Bf16, wb.addr(), kk, 0, y.addr(), n, m, n, kk, 1.0, false).unwrap();
            ev[1].record(&s).unwrap();
            s.synchronize().unwrap();
            if it >= 2 {
                a.push(t0);
                b.push(t1);
                c.push(quench6k_cuda::Event::elapsed_ms(&ev[0], &ev[1]).unwrap());
            }
        }
        for v in [&mut a, &mut b, &mut c] {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        }
        let fl = 2.0 * (m * n * kk) as f64;
        let (ta, tb, tc) = (a[a.len() / 2] as f64, b[b.len() / 2] as f64, c[c.len() / 2] as f64);
        println!("{m}x{n}x{kk}: mx8 {ta:.3} ms ({:.0} TFLOPS) | hi+lo mxfp8 {tb:.3} ms | bf16 one pass {tc:.3} ms ({:.0} TFLOPS)", fl / ta / 1e9, fl / tc / 1e9);
    }
}

/// The fused-update GDP scan (long chunks) against the FP64 recurrence, and chunk-invariant among long chunks.
#[test]
fn gdp_fused_matches_cpu() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0fed_cba9_8765_4321);
    let t = 400;
    let ld = m5::G_PROJ;
    let proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 2.0).collect();
    let w: Vec<f32> = rng.vec(m5::GCONV * 4).iter().map(|x| x * 0.8).collect();
    let a_log: Vec<f32> = rng.vec(m5::GH).iter().map(|x| x * 0.5).collect();
    let dt_bias: Vec<f32> = rng.vec(m5::GH);
    let want = gdp_cpu(&proj, t, &w, &a_log, &dt_bias);
    let (dw, da, db) = (upload(&s, &w), upload(&s, &a_log), upload(&s, &dt_bias));
    let run = |splits: &[usize], fused: bool| -> Vec<f32> {
        let dp = upload(&s, &proj);
        let state = zeroed(m5::GH * m5::GV * m5::GK * 4);
        let conv_state = zeroed(3 * m5::GCONV * 4);
        let conv = zeroed(t * m5::GCONV * 4);
        let gk = zeroed(t * m5::GH * m5::GK_ROW * 4);
        let out = zeroed(t * m5::GZ * 4);
        let mut at = 0;
        for &n in splits {
            let p = dp.addr() + (at * ld * 4) as u64;
            m5::gdp_conv(&s, p, ld, n, dw.addr(), conv_state.addr(), conv.addr()).unwrap();
            let o = out.addr() + (at * m5::GZ * 4) as u64;
            if fused {
                m5::gdp_scan_fused(&s, conv.addr(), p, ld, da.addr(), db.addr(), gk.addr(), state.addr(), n, o, m5::GZ).unwrap();
            } else {
                m5::gdp_scan(&s, conv.addr(), p, ld, da.addr(), db.addr(), state.addr(), n, o, m5::GZ).unwrap();
            }
            at += n;
        }
        s.download::<f32>(out.addr(), t * m5::GZ).unwrap()
    };
    let scale = want.iter().fold(0f64, |m, x| m.max(x.abs()));
    let err = |got: &[f32]| -> (f64, f64) {
        let mut worst = 0f64;
        let mut sum = 0f64;
        for (g, w) in got.iter().zip(&want) {
            let e = (*g as f64 - w).abs() / scale;
            worst = worst.max(e);
            sum += e;
        }
        (worst, sum / want.len() as f64)
    };
    let fused = run(&[t], true);
    let step = run(&[t], false);
    let (fw, fm) = err(&fused);
    let (sw, sm) = err(&step);
    println!("GDP vs FP64 (of the largest output): fused worst {fw:e} mean {fm:e}; step-by-step worst {sw:e} mean {sm:e}");
    assert!(fw < 1e-5 && fm < 2.0 * sm.max(1e-9), "fused scan error worst {fw:e} mean {fm:e} (step-by-step {sw:e} / {sm:e})");
    let pieces = run(&[65, 200, 135], true);
    assert!(fused.iter().zip(&pieces).all(|(a, b)| a.to_bits() == b.to_bits()), "long chunking changes the fused scan");
}

/// The router for long chunks (tensor cores, exact three-term split of u): sigmoid scores against FP64, and the
/// same bits for any split into chunks of more than 64 tokens.
#[test]
fn router_tc_matches_cpu() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x7777_1111_2222_4444);
    let (ne, ke, d) = (m5::NE, m5::KE, 3072usize);
    let t = 300usize;
    let ldu = d + 64;
    // u with a wide exponent range (as the residual stream has), gate BF16.
    let u: Vec<f32> = rng.vec(t * ldu).iter().map(|x| x * 2f32.powi(((x * 1e4).abs() as i32 % 9) - 4)).collect();
    let gate: Vec<u16> = (0..ne * d).map(|_| half_bits(rng.next() * 0.05)).collect();
    let bias: Vec<f32> = rng.vec(ne).iter().map(|x| x * 0.01).collect();
    let (du, dg, db) = (upload(&s, &u), upload(&s, &gate), upload(&s, &bias));
    let run = |pieces: &[usize]| {
        let (ids, wts, sk) = (zeroed(t * ke * 4), zeroed(t * ke * 4), zeroed(m5::router_scratch_bytes(t)));
        let mut sc = vec![0f32; t * ne];
        let mut at = 0;
        for &n in pieces {
            let o = (at * ke * 4) as u64;
            m5::router(&s, du.addr() + (at * ldu * 4) as u64, ldu, dg.addr(), db.addr(), 2.5, n, ids.addr() + o, wts.addr() + o, sk.addr()).unwrap();
            let k = s.download::<f32>(sk.addr(), n * 2 * ne).unwrap();
            for r in 0..n {
                sc[(at + r) * ne..(at + r + 1) * ne].copy_from_slice(&k[r * 2 * ne..r * 2 * ne + ne]);
            }
            at += n;
        }
        (s.download::<i32>(ids.addr(), t * ke).unwrap(), s.download::<u32>(wts.addr(), t * ke).unwrap(), sc)
    };
    let whole = run(&[t]);
    let gf: Vec<f64> = gate.iter().map(|&b| f32::from_bits((b as u32) << 16) as f64).collect();
    let (mut worst, mut worst_old) = (0f64, 0f64);
    let old = run(&[50, 50, 50, 50, 50, 50]);  // the FP32 kernels (64 tokens or fewer)
    for r in 0..t {
        for e in 0..ne {
            let z: f64 = (0..d).map(|k| u[r * ldu + k] as f64 * gf[e * d + k]).sum();
            let want = 1.0 / (1.0 + (-z).exp());
            worst = worst.max((whole.2[r * ne + e] as f64 - want).abs());
            worst_old = worst_old.max((old.2[r * ne + e] as f64 - want).abs());
        }
    }
    println!("router scores vs FP64: tensor cores worst {worst:e}, FP32 kernels worst {worst_old:e}");
    assert!(worst <= worst_old * 1.5, "router scores off by {worst:e} (FP32 kernels {worst_old:e})");
    let pieces = run(&[65, 170, 65]);
    assert_eq!(whole.0, pieces.0, "ids");
    assert_eq!(whole.1, pieces.1, "weights");
}

/// Bench (ignored): the GDP scan step by step and fused, GDP_T tokens (default 2048).
#[test]
#[ignore]
fn gdp_scan_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0fed_cba9_8765_4322);
    let t: usize = std::env::var("GDP_T").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let ld = m5::G_PROJ;
    let proj: Vec<f32> = rng.vec(t * ld);
    let w: Vec<f32> = rng.vec(m5::GCONV * 4).iter().map(|x| x * 0.8).collect();
    let a_log: Vec<f32> = rng.vec(m5::GH).iter().map(|x| x * 0.5).collect();
    let dt_bias: Vec<f32> = rng.vec(m5::GH);
    let (dp, dw, da, db) = (upload(&s, &proj), upload(&s, &w), upload(&s, &a_log), upload(&s, &dt_bias));
    let state = zeroed(m5::GH * m5::GV * m5::GK * 4);
    let conv_state = zeroed(3 * m5::GCONV * 4);
    let conv = zeroed(t * m5::GCONV * 4);
    let gk = zeroed(t * m5::GH * m5::GK_ROW * 4);
    let out = zeroed(t * m5::GZ * 4);
    let ev: Vec<_> = (0..4).map(|_| quench6k_cuda::Event::timing().unwrap()).collect();
    let (mut t0, mut t1, mut t2) = (Vec::new(), Vec::new(), Vec::new());
    for it in 0..12 {
        ev[0].record(&s).unwrap();
        m5::gdp_conv(&s, dp.addr(), ld, t, dw.addr(), conv_state.addr(), conv.addr()).unwrap();
        ev[1].record(&s).unwrap();
        m5::gdp_scan(&s, conv.addr(), dp.addr(), ld, da.addr(), db.addr(), state.addr(), t, out.addr(), m5::GZ).unwrap();
        ev[2].record(&s).unwrap();
        m5::gdp_scan_fused(&s, conv.addr(), dp.addr(), ld, da.addr(), db.addr(), gk.addr(), state.addr(), t, out.addr(), m5::GZ).unwrap();
        ev[3].record(&s).unwrap();
        s.synchronize().unwrap();
        if it >= 2 {
            t0.push(quench6k_cuda::Event::elapsed_ms(&ev[0], &ev[1]).unwrap());
            t1.push(quench6k_cuda::Event::elapsed_ms(&ev[1], &ev[2]).unwrap());
            t2.push(quench6k_cuda::Event::elapsed_ms(&ev[2], &ev[3]).unwrap());
        }
    }
    for v in [&mut t0, &mut t1, &mut t2] {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    println!("T {t}: conv {:.3} ms, scan step by step {:.3} ms, fused {:.3} ms", t0[t0.len() / 2], t1[t1.len() / 2], t2[t2.len() / 2]);
}

/// Long sequences with slow decays (ignored; GDP_LONG_T tokens, default 4096, in chunks of 512): the error of the
/// step-by-step and the fused scan against FP64, per window of 512 tokens, to see whether either grows.
#[test]
#[ignore]
fn gdp_long_error_growth() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0fed_cba9_8765_4323);
    let t: usize = std::env::var("GDP_LONG_T").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let ld = m5::G_PROJ;
    let mut proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 2.0).collect();
    // Slow decays (a_log from -4.5 to -9 by head) and betas near 1 for a third of the steps.
    for r in 0..t {
        for h in 0..m5::GH {
            proj[r * ld + m5::G_DECAY_COL + h] *= 0.5;
        }
        for j in (0..m5::GH * m5::GNH).step_by(3) {
            proj[r * ld + m5::G_BETA_COL + j] += 4.0;
        }
    }
    let w: Vec<f32> = rng.vec(m5::GCONV * 4).iter().map(|x| x * 0.8).collect();
    let a_log: Vec<f32> = (0..m5::GH).map(|h| -4.5 - 4.5 * h as f32 / m5::GH as f32).collect();
    let dt_bias: Vec<f32> = rng.vec(m5::GH);
    let want = gdp_cpu(&proj, t, &w, &a_log, &dt_bias);
    let (dw, da, db) = (upload(&s, &w), upload(&s, &a_log), upload(&s, &dt_bias));
    let run = |fused: bool| -> Vec<f32> {
        let dp = upload(&s, &proj);
        let state = zeroed(m5::GH * m5::GV * m5::GK * 4);
        let conv_state = zeroed(3 * m5::GCONV * 4);
        let conv = zeroed(512 * m5::GCONV * 4);
        let gk = zeroed(512 * m5::GH * m5::GK_ROW * 4);
        let out = zeroed(t * m5::GZ * 4);
        for at in (0..t).step_by(512) {
            let n = 512.min(t - at);
            let p = dp.addr() + (at * ld * 4) as u64;
            m5::gdp_conv(&s, p, ld, n, dw.addr(), conv_state.addr(), conv.addr()).unwrap();
            let o = out.addr() + (at * m5::GZ * 4) as u64;
            if fused {
                m5::gdp_scan_fused(&s, conv.addr(), p, ld, da.addr(), db.addr(), gk.addr(), state.addr(), n, o, m5::GZ).unwrap();
            } else {
                m5::gdp_scan(&s, conv.addr(), p, ld, da.addr(), db.addr(), state.addr(), n, o, m5::GZ).unwrap();
            }
        }
        s.download::<f32>(out.addr(), t * m5::GZ).unwrap()
    };
    let (fused, step) = (run(true), run(false));
    let row = m5::GZ;
    for at in (0..t).step_by(512) {
        let r = at * row..(at + 512).min(t) * row;
        let rms = (want[r.clone()].iter().map(|x| x * x).sum::<f64>() / r.len() as f64).sqrt();
        let err = |got: &[f32]| (got[r.clone()].iter().zip(&want[r.clone()]).map(|(g, w)| (*g as f64 - w).powi(2)).sum::<f64>() / r.len() as f64).sqrt() / rms;
        println!("tokens {at:6}..: rms error / rms: step-by-step {:.3e}, fused {:.3e}", err(&step), err(&fused));
    }
}

/// The BF16 tensor-core GEMM (long steps) against FP64 and no less precise than the generic BF16 GEMM.
#[test]
fn bf_gemm_matches_cpu() {
    use quench6k_cuda::kernels::{self as k, WeightFormat};
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0dd5_eed5_c0ff_ee12);
    let bf = |v: u16| f32::from_bits((v as u32) << 16) as f64;
    for &(m, n, kk) in &[(37usize, 260usize, 3072usize), (300, 4740, 3072), (130, 3072, 1536)] {
        let ldx = kk + 8;
        let x: Vec<u16> = (0..m * ldx).map(|i| half_bits(rng.next() * 2f32.powi((i % 7) as i32 - 3))).collect();
        let w: Vec<u16> = (0..n * kk).map(|_| half_bits(rng.next() * 0.05)).collect();
        let ldy = n + 6;
        let (dx, dw) = (upload(&s, &x), upload(&s, &w));
        let (y, y0) = (zeroed(m * ldy * 4), zeroed(m * ldy * 4));
        m5::bf_gemm(&s, dx.addr(), ldx, dw.addr(), y.addr(), ldy, m, n, kk).unwrap();
        k::gemm_f32(&s, dx.addr(), ldx, WeightFormat::Bf16, dw.addr(), kk, 0, y0.addr(), ldy, m, n, kk, 1.0, false).unwrap();
        let got = s.download::<f32>(y.addr(), m * ldy).unwrap();
        let old = s.download::<f32>(y0.addr(), m * ldy).unwrap();
        let (mut worst, mut mean, mut worst0, mut mean0, mut cnt) = (0f64, 0f64, 0f64, 0f64, 0usize);
        for r in (0..m).step_by(7).chain([m - 1]) {
            for col in (0..n).step_by(3) {
                let (mut a, mut mag) = (0f64, 0f64);
                for i in 0..kk {
                    let p = bf(x[r * ldx + i]) * bf(w[col * kk + i]);
                    a += p;
                    mag += p.abs();
                }
                let e = (got[r * ldy + col] as f64 - a).abs() / mag.max(1e-300);
                let e0 = (old[r * ldy + col] as f64 - a).abs() / mag.max(1e-300);
                worst = worst.max(e);
                worst0 = worst0.max(e0);
                mean += e;
                mean0 += e0;
                cnt += 1;
            }
        }
        let (mean, mean0) = (mean / cnt as f64, mean0 / cnt as f64);
        println!("bf_gemm {m}x{n}x{kk}: error / sum|products| worst {worst:e} mean {mean:e}; generic GEMM worst {worst0:e} mean {mean0:e}");
        assert!(worst < 2e-6 && mean <= mean0 * 1.05, "bf_gemm worst {worst:e} mean {mean:e} (generic {worst0:e} / {mean0:e})");
        assert!((0..m).all(|r| (n..ldy).all(|c| got[r * ldy + c] == 0.0)));
    }
}

/// Bench (ignored): the BF16 tensor-core GEMM against the generic BF16 GEMM, 2048 rows.
#[test]
#[ignore]
fn bf_gemm_bench() {
    use quench6k_cuda::kernels::{self as k, WeightFormat};
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let m = 2048usize;
    let ev: Vec<_> = (0..3).map(|_| quench6k_cuda::Event::timing().unwrap()).collect();
    {
        // Clocks up first.
        let (x, w, y) = (zeroed(m * 3072 * 2), zeroed(4096 * 3072 * 2), zeroed(m * 4096 * 4));
        for _ in 0..3000 {
            m5::bf_gemm(&s, x.addr(), 3072, w.addr(), y.addr(), 4096, m, 4096, 3072).unwrap();
        }
        s.synchronize().unwrap();
    }
    for &(n, kk) in &[(3072usize, 1536usize), (4096, 3072), (3072, 4096), (12288, 3072), (3072, 12288), (18528, 3072), (18432, 3072)] {
        let x = zeroed(m * kk * 2);
        let w = zeroed(n * kk * 2);
        let y = zeroed(m * n * 4);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for it in 0..14 {
            ev[0].record(&s).unwrap();
            m5::bf_gemm(&s, x.addr(), kk, w.addr(), y.addr(), n, m, n, kk).unwrap();
            ev[1].record(&s).unwrap();
            k::gemm_f32(&s, x.addr(), kk, WeightFormat::Bf16, w.addr(), kk, 0, y.addr(), n, m, n, kk, 1.0, false).unwrap();
            ev[2].record(&s).unwrap();
            s.synchronize().unwrap();
            if it >= 4 {
                a.push(quench6k_cuda::Event::elapsed_ms(&ev[0], &ev[1]).unwrap());
                b.push(quench6k_cuda::Event::elapsed_ms(&ev[1], &ev[2]).unwrap());
            }
        }
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        b.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let fl = 2.0 * (m * n * kk) as f64;
        let (ta, tb) = (a[a.len() / 2] as f64, b[b.len() / 2] as f64);
        println!("{m}x{n}x{kk}: bf_gemm {ta:.3} ms ({:.0} TFLOPS) | generic {tb:.3} ms ({:.0} TFLOPS)", fl / ta / 1e9, fl / tb / 1e9);
    }
}

/// Per row of `rows`: (worst, mean) over the row's outputs of |out - FP64| / (sum |p v| / l) for `a` then `b`
/// (attention outputs [t, AH AD]), and (a, b) per-head relative L2 errors summed over the heads.
#[allow(clippy::too_many_arguments)]
fn attention_errors(proj: &[f32], ld: usize, kv: &[u8], kvs: &[f32], sel: &[i32], counts: &[usize], k: usize, rows: &[usize], a: &[f32], b: &[f32]) -> Vec<(f64, f64, f64, f64, f64, f64)> {
    let (ah, ad) = (m5::AH, m5::AD);
    let aw = ah * ad;
    std::thread::scope(|sc| {
        let hs: Vec<_> = rows
            .chunks(rows.len().div_ceil(32).max(1))
            .map(|rs| {
                sc.spawn(move || {
                    rs.iter()
                        .map(|&r| {
                            let (mut wa, mut ma, mut wb, mut mb, mut la, mut lb) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
                            for h in 0..ah {
                                let q: Vec<f64> = (0..ad).map(|d| proj[r * ld + h * ad + d] as f64 / 16.0).collect();
                                let keys = &sel[r * k..r * k + counts[r]];
                                let sc: Vec<f64> = keys
                                    .iter()
                                    .map(|&s| (0..ad).map(|d| q[d] * e4m3(kv[s as usize * 2 * ad + d]) as f64 * kvs[s as usize * 4 + d / 128] as f64).sum())
                                    .collect();
                                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                                let p: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
                                let l: f64 = p.iter().sum();
                                let (mut na, mut nb, mut nw) = (0f64, 0f64, 0f64);
                                for d in 0..ad {
                                    let mut want = 0f64;
                                    let mut mag = 0f64;
                                    for (i, &s) in keys.iter().enumerate() {
                                        let v = e4m3(kv[s as usize * 2 * ad + ad + d]) as f64 * kvs[s as usize * 4 + 2 + d / 128] as f64;
                                        want += p[i] * v;
                                        mag += (p[i] * v).abs();
                                    }
                                    want /= l;
                                    mag = (mag / l).max(1e-30);
                                    let (da, db) = (a[r * aw + h * ad + d] as f64 - want, b[r * aw + h * ad + d] as f64 - want);
                                    wa = wa.max(da.abs() / mag);
                                    wb = wb.max(db.abs() / mag);
                                    ma += da.abs() / mag;
                                    mb += db.abs() / mag;
                                    na += da * da;
                                    nb += db * db;
                                    nw += want * want;
                                }
                                la += (na / nw.max(1e-300)).sqrt();
                                lb += (nb / nw.max(1e-300)).sqrt();
                            }
                            (wa, ma / aw as f64, wb, mb / aw as f64, la, lb)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// The two long-step attention kernels against FP64 on real inputs dumped by the engine (QUENCH6K_M5_DUMP_ATT):
/// QUENCH6K_M5_ATT_FILES=a.att,b.att (every QUENCH6K_M5_ATT_STRIDE-th row, default 4).
#[test]
#[ignore]
fn attention_real_rows() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let stride: usize = std::env::var("QUENCH6K_M5_ATT_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let aw = m5::AH * m5::AD;
    for f in std::env::var("QUENCH6K_M5_ATT_FILES").expect("QUENCH6K_M5_ATT_FILES").split(',') {
        let raw = std::fs::read(f).unwrap();
        let u = |i: usize| u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()) as usize;
        let (t, k, nk) = (u(0), u(1), u(2));
        let mut off = 24;
        let mut take = |n: usize| {
            let x = &raw[off..off + n];
            off += n;
            x
        };
        let f32s = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let i32s = |b: &[u8]| b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let q = f32s(take(t * aw * 4));
        let sel = i32s(take(t * k * 4));
        let cnt = i32s(take(t * 4));
        let kv = take(nk * m5::KV_ROW).to_vec();
        let kvs = f32s(take(nk * m5::KV_SCALES * 4));
        let counts: Vec<usize> = cnt.iter().map(|&c| c as usize).collect();
        let (dq, dkv, dks, dsel, dcnt) = (upload(&s, &q), upload(&s, &kv), upload(&s, &kvs), upload(&s, &sel), upload(&s, &cnt));
        let (a, b) = (zeroed(t * aw * 4), zeroed(t * aw * 4));
        m5::attention(&s, dq.addr(), aw, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, a.addr(), aw, 0).unwrap();
        m5::attention_tc(&s, dq.addr(), aw, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, b.addr(), aw).unwrap();
        let old = s.download::<f32>(a.addr(), t * aw).unwrap();
        let tc = s.download::<f32>(b.addr(), t * aw).unwrap();
        let rows: Vec<usize> = (0..t).step_by(stride).chain(std::iter::once(t - 1)).collect();
        let res = attention_errors(&q, aw, &kv, &kvs, &sel, &counts, k, &rows, &tc, &old);
        let n = res.len() as f64;
        let wt = res.iter().fold(0f64, |a, r| a.max(r.0));
        let wo = res.iter().fold(0f64, |a, r| a.max(r.2));
        let mt = res.iter().map(|r| r.1).sum::<f64>() / n;
        let mo = res.iter().map(|r| r.3).sum::<f64>() / n;
        let lt = res.iter().map(|r| r.4).sum::<f64>() / (n * m5::AH as f64);
        let lo = res.iter().map(|r| r.5).sum::<f64>() / (n * m5::AH as f64);
        let qmax = q.iter().fold(0f32, |m, x| m.max(x.abs()));
        let smax = kvs.iter().fold(0f32, |m, x| m.max(*x));
        println!(
            "{f}: {t} rows ({} checked), keys {nk}, |q| max {qmax:.1}, scale max {smax:e}\n  tensor cores: worst {wt:.3e} mean {mt:.3e} rel L2 {lt:.3e}\n  FP32 kernel:  worst {wo:.3e} mean {mo:.3e} rel L2 {lo:.3e}",
            rows.len()
        );
    }
}

/// The tensor-core sparse attention (long steps) against FP64, no less precise than the FP32 kernel, and each row's
/// bits independent of the other rows.
#[test]
fn attention_tc_matches_cpu() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x1357_2468_9abc_def1);
    let (ah, ad, k) = (m5::AH, m5::AD, 2048usize);
    let nkeys = 6000usize;
    let ld = m5::A_PROJ;
    let t = 45usize;
    let counts: Vec<usize> = (0..t).map(|r| [1, 2, 15, 16, 17, 33, 700, 2047, 2048][r % 9]).collect();
    let proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 4.0).collect();
    let kv: Vec<u8> = (0..nkeys * 2 * ad).map(|_| ((rng.next().abs() * 126.0) as u8).min(0x7e) | if rng.next() < 0.0 { 0x80 } else { 0 }).collect();
    // Power-of-two scales, as the cache writes them.
    let kvs: Vec<f32> = (0..nkeys * 4).map(|_| 2f32.powi((rng.next() * 3.0) as i32 - 6)).collect();
    let mut sel = vec![0i32; t * k];
    for (r, &c) in counts.iter().enumerate() {
        let start = (r * 97) % (nkeys - k);
        for i in 0..c {
            sel[r * k + i] = (start + (i * 1031) % c) as i32;
        }
    }
    let cnt: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
    let (dp, dkv, dks, dsel, dcnt) = (upload(&s, &proj), upload(&s, &kv), upload(&s, &kvs), upload(&s, &sel), upload(&s, &cnt));
    let aw = ah * ad;
    let (a, b) = (zeroed(t * aw * 4), zeroed(t * aw * 4));
    m5::attention(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, a.addr(), aw, 0).unwrap();
    m5::attention_tc(&s, dp.addr(), ld, dkv.addr(), dks.addr(), dsel.addr(), dcnt.addr(), k, t, b.addr(), aw).unwrap();
    let old = s.download::<f32>(a.addr(), t * aw).unwrap();
    let tc = s.download::<f32>(b.addr(), t * aw).unwrap();
    // Rows 10 .. 31 alone: the same bits.
    let c = zeroed(t * aw * 4);
    m5::attention_tc(&s, dp.addr() + (10 * ld * 4) as u64, ld, dkv.addr(), dks.addr(), dsel.addr() + (10 * k * 4) as u64, dcnt.addr() + 40, k, 21, c.addr(), aw).unwrap();
    let part = s.download::<u32>(c.addr(), 21 * aw).unwrap();
    assert!((0..21 * aw).all(|i| part[i] == tc[10 * aw + i].to_bits()), "rows depend on the other rows");
    let rows: Vec<usize> = (0..t).collect();
    let res = attention_errors(&proj, ld, &kv, &kvs, &sel, &counts, k, &rows, &tc, &old);
    let wt = res.iter().fold(0f64, |a, r| a.max(r.0));
    let wo = res.iter().fold(0f64, |a, r| a.max(r.2));
    let mt = res.iter().map(|r| r.1).sum::<f64>() / t as f64;
    let mo = res.iter().map(|r| r.3).sum::<f64>() / t as f64;
    println!("attention vs FP64 (of sum |p v| / l): tensor cores worst {wt:e} mean {mt:e}; FP32 kernel worst {wo:e} mean {mo:e}");
    assert!(mt <= mo * 1.5 && wt <= wo * 2.0, "tensor-core attention less precise: worst {wt:e} mean {mt:e} vs {wo:e} / {mo:e}");
}

/// The value (k within the record) at position q of half h of a B12 record (kernels/b12.cuh).
fn b12_k(h: usize, q: usize) -> usize {
    128 * h + ((q >> 2) & 7) * 16 + ((q >> 5) & 3) * 2 + (q & 1) + ((q >> 1) & 1) * 8
}

/// CPU decoder of B12 records as kernels/b12.cuh describes them (independent of the kernels' decoding).
fn b12_cpu(rec: &[u8], side: &[u16], rows: usize, k: usize) -> Vec<u16> {
    let nb = k / m5::B12_BLOCK;
    let mut out = vec![0u16; rows * k];
    for r in 0..rows {
        for b in 0..nb {
            let rp = &rec[(r * nb + b) * m5::B12_REC..][..m5::B12_REC];
            let t = &rp[0..16];
            for h in 0..2 {
                let half = &rp[16 + 192 * h..][..192];
                for q in 0..128 {
                    let kk = b12_k(h, q);
                    out[r * k + b * 256 + kk] = if t[15] == 0xff {
                        side[u32::from_le_bytes([t[0], t[1], t[2], t[3]]) as usize * 256 + kk]
                    } else {
                        let code = (half[128 + q / 2] >> (4 * (q & 1))) & 15;
                        ((t[code as usize] as u16) << 8) | half[q] as u16
                    };
                }
            }
        }
    }
    out
}

/// BF16 test matrices for B12: mostly weight-like values (a few hundredths, nonzero), with some records of more
/// than 16 distinct high bytes and, if `ff`, one value with the high byte 0xFF (exception records).
fn b12_matrix(rng: &mut Rng, rows: usize, k: usize, ff: bool) -> Vec<u16> {
    let mut w: Vec<u16> = (0..rows * k).map(|_| half_bits(rng.next() * 0.05 + 1e-6)).collect();
    for r in (0..rows).step_by(7) {
        let b = r % (k / 256);
        for i in 0..40 {
            w[r * k + b * 256 + i * 6] = half_bits(rng.next() * (2f32).powi(-(i as i32)));
        }
    }
    if ff {
        w[k + 300.min(k - 1)] = 0xff00 | 0x12;
    }
    w
}

/// B12 records decode exactly to the BF16 matrix they encode (CPU decoder and the kernels' check), with exception
/// records where more than 16 high bytes (or 0xFF) occur.
#[test]
fn b12_round_trips_exactly() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x51ab_93e2_0c47_d6f1);
    for &(rows, k, ff) in &[(1usize, 256usize, false), (9, 1536, true), (64, 3072, true), (520, 3072, false)] {
        let w = b12_matrix(&mut rng, rows, k, ff);
        // Exception records on the CPU: more than 16 distinct high bytes, or 0xFF.
        let mut want_exc = 0;
        for r in 0..rows {
            for b in 0..k / 256 {
                let set: std::collections::BTreeSet<u16> = w[r * k + b * 256..][..256].iter().map(|v| v >> 8).collect();
                want_exc += (set.len() > 16 || set.contains(&0xff)) as i32;
            }
        }
        let cap = 512;
        let (dw, rec, side, ctr) = (upload(&s, &w), zeroed(m5::b12_bytes(rows, k)), zeroed(cap * 512), zeroed(8));
        m5::b12_encode(&s, dw.addr(), rows, k, rec.addr(), side.addr(), cap, ctr.addr()).unwrap();
        m5::b12_check(&s, rec.addr(), side.addr(), cap, dw.addr(), rows, k, ctr.addr() + 4).unwrap();
        let c = s.download::<i32>(ctr.addr(), 2).unwrap();
        assert_eq!(c, vec![want_exc, 0], "rows {rows} k {k}: exceptions, values decoded differently");
        assert!(want_exc > 0 || rows < 7, "the test matrix should have exception records");
        let got = b12_cpu(&s.download::<u8>(rec.addr(), m5::b12_bytes(rows, k)).unwrap(), &s.download::<u16>(side.addr(), cap * 256).unwrap(), rows, k);
        assert!(got == w, "rows {rows} k {k}: the CPU decoder differs");
    }
}

/// The B12 GEMMs (skinny for up to 16 rows, the shared GEMM's B12 format beyond) give the bits of the same GEMMs on
/// the BF16 matrix, exception records included.
#[test]
fn b12_gemms_match_bf16_bitwise() {
    use quench6k_cuda::kernels::{self as k, WeightFormat};
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0d1e_57a9_c3b8_2f64);
    let cases = [(1usize, 8usize, 256usize), (1, 72, 3072), (2, 200, 1536), (3, 136, 3072), (4, 64, 12288), (6, 520, 3072), (9, 336, 1536), (16, 64, 3072), (20, 136, 3072), (64, 200, 1536), (300, 264, 3072)];
    for &(m, n, kk) in &cases {
        let x: Vec<f32> = (0..m * kk).map(|_| rng.next() * (2f32).powi((rng.next() * 12.0) as i32)).collect();
        let w = b12_matrix(&mut rng, n, kk, false);
        let cap = 512;
        let (dx, dw, rec, side, ctr) = (upload(&s, &x), upload(&s, &w), zeroed(m5::b12_bytes(n, kk)), zeroed(cap * 512), zeroed(8));
        m5::b12_encode(&s, dw.addr(), n, kk, rec.addr(), side.addr(), cap, ctr.addr()).unwrap();
        assert!(s.download::<i32>(ctr.addr(), 1).unwrap()[0] > 0 || n < 7);
        let want = zeroed(m * n * 4);
        let got = zeroed(m * n * 4);
        for split in [true, false] {
            if m <= 16 {
                m5::skinny(&s, dx.addr(), kk, dw.addr(), n, kk, want.addr(), n, m, split).unwrap();
                m5::skinny12(&s, dx.addr(), kk, rec.addr(), side.addr(), n, kk, got.addr(), n, m, split).unwrap();
            } else {
                // Many rows: the matrix decoded to BF16, then the BF16 GEMMs.
                let ldd = kk;
                let dec = zeroed(n * ldd * 2);
                m5::b12_decode(&s, rec.addr(), side.addr(), n, kk, dec.addr(), ldd).unwrap();
                let dd = s.download::<u16>(dec.addr(), n * ldd).unwrap();
                let bad = (0..n * kk).filter(|&i| dd[i / kk * ldd + i % kk] != w[i]).count();
                assert_eq!(bad, 0, "n {n} k {kk}: {bad} decoded values differ");
                let (hi, lo) = (zeroed(m * kk * 2), zeroed(m * kk * 2));
                m5::split(&s, dx.addr(), kk, m, kk, hi.addr(), if split { lo.addr() } else { 0 }, kk).unwrap();
                for (wa, ldw, y) in [(dw.addr(), kk, want.addr()), (dec.addr(), ldd, got.addr())] {
                    k::gemm_f32(&s, hi.addr(), kk, WeightFormat::Bf16, wa, ldw, 0, y, n, m, n, kk, 1.0, false).unwrap();
                    if split {
                        k::gemm_f32(&s, lo.addr(), kk, WeightFormat::Bf16, wa, ldw, 0, y, n, m, n, kk, 1.0, true).unwrap();
                    }
                }
            }
            let a = s.download::<u32>(want.addr(), m * n).unwrap();
            let b = s.download::<u32>(got.addr(), m * n).unwrap();
            let bad = (0..m * n).filter(|&i| a[i] != b[i]).count();
            assert_eq!(bad, 0, "m {m} n {n} k {kk} split {split}: {bad} of {} differ", m * n);
        }
    }
}

/// Timing of the skinny GEMM on BF16 and B12 weights of the model's BF16 shapes (GDP projections, GDP output,
/// head) for 1 and 4 rows, interleaved (A B B A), weights rotated through copies past L2. B12=1 alone: env.
#[test]
#[ignore]
fn b12_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    for &(n, kk) in &[(18528usize, 3072usize), (3072, 1536), (262144, 3072)] {
        let copies = (600usize << 20).div_ceil(n * kk * 2).max(2);
        let wb: Vec<DeviceBuffer> = (0..copies).map(|_| zeroed(n * kk * 2)).collect();
        let w12: Vec<DeviceBuffer> = (0..copies).map(|_| zeroed(m5::b12_bytes(n, kk))).collect();
        let x = zeroed(16 * kk * 4);
        let y = zeroed(16 * n * 4);
        for m in [1usize, 4] {
            let iters = if n > 100000 { 50 } else { 300 };
            let run = |b12: bool| {
                s.synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for i in 0..iters {
                    if b12 {
                        m5::skinny12(&s, x.addr(), kk, w12[i % copies].addr(), 0, n, kk, y.addr(), n, m, true).unwrap();
                    } else {
                        m5::skinny(&s, x.addr(), kk, wb[i % copies].addr(), n, kk, y.addr(), n, m, true).unwrap();
                    }
                }
                s.synchronize().unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            run(false);
            run(true);
            let (a0, b0, b1, a1) = (run(false), run(true), run(true), run(false));
            let (a, b) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
            println!(
                "n {n:6} k {kk:5} m {m:2}: bf16 {a:8.1} us ({:5.0} GB/s)  b12 {b:8.1} us ({:5.0} GB/s)  ratio {:.3}  (spread bf16 {:.1}% b12 {:.1}%)",
                (n * kk * 2) as f64 / a / 1e3,
                m5::b12_bytes(n, kk) as f64 / b / 1e3,
                b / a,
                100.0 * (a0 - a1).abs() / a,
                100.0 * (b0 - b1).abs() / b
            );
        }
    }
}

/// One skinny call on BF16 then on B12 weights (for ncu): shape from B12_N, B12_K (default the head), rows B12_M.
#[test]
#[ignore]
fn b12_once() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, kk, m) = (env("B12_N", 262144), env("B12_K", 3072), env("B12_M", 1));
    let (wb, w12) = (zeroed(n * kk * 2), zeroed(m5::b12_bytes(n, kk)));
    let (x, y) = (zeroed(16 * kk * 4), zeroed(16 * n * 4));
    m5::skinny(&s, x.addr(), kk, wb.addr(), n, kk, y.addr(), n, m, true).unwrap();
    m5::skinny12(&s, x.addr(), kk, w12.addr(), 0, n, kk, y.addr(), n, m, true).unwrap();
    s.synchronize().unwrap();
}

/// Timing of b12_decode for the model's B12 shapes (GDP projections, GDP output, head), copies rotated past L2.
#[test]
#[ignore]
fn b12_decode_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    for &(n, kk) in &[(18528usize, 3072usize), (3072, 1536)] {
        let copies = (600usize << 20).div_ceil(m5::b12_bytes(n, kk)).max(2);
        let w12: Vec<DeviceBuffer> = (0..copies).map(|_| zeroed(m5::b12_bytes(n, kk))).collect();
        let out = zeroed(n * kk * 2);
        let iters = 50;
        let run = || {
            s.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                m5::b12_decode(&s, w12[i % copies].addr(), 0, n, kk, out.addr(), kk).unwrap();
            }
            s.synchronize().unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        };
        run();
        let t = (run() + run()) / 2.0;
        println!("decode n {n} k {kk}: {t:.1} us ({:.0} GB/s read + write)", (m5::b12_bytes(n, kk) + n * kk * 2) as f64 / t / 1e3);
    }
}

/// The narrow GEMV (BF16, MXFP8 and B12 weights) against an FP64 oracle on the hi + lo inputs; a row's bits do not
/// depend on the launch's rows (1-11, in groups of 8) or on the other parts of the launch; the activation epilogue
/// gives the bits of the separate activation kernel and the router's its sigmoid and bias.
#[test]
fn nv_matches_fp64_and_is_batch_invariant() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x3c91_5e07_a2d4_86bb);
    let bf = |v: f32| f32::from_bits((half_bits(v) as u32) << 16);
    let mmax = 11usize;
    // (n, k): the model's narrow shapes and odd ones (a partial row block, few chunks for the K slices).
    for &(n, kk) in &[(512usize, 3072usize), (768, 3072), (3072, 1536), (3072, 4096), (4740 - 4728, 768), (100, 256), (4096, 3072)] {
        let x: Vec<f32> = (0..mmax * kk).map(|_| rng.next() * (2f32).powi((rng.next() * 8.0) as i32)).collect();
        let dx = upload(&s, &x);
        for fmt in [m5::NV_BF16, m5::NV_MX8, m5::NV_B12] {
            // The matrix's values (BF16 bits) and its device form.
            let (w, dw, dwe): (Vec<u16>, DeviceBuffer, DeviceBuffer) = match fmt {
                m5::NV_MX8 => {
                    let codes: Vec<u8> = (0..n * kk).map(|_| ((rng.next().abs() * 127.0) as u8).min(0x7e) | if rng.next() < 0.0 { 0x80 } else { 0 }).collect();
                    let exps: Vec<u8> = (0..n * kk / 32).map(|_| (113.0 + rng.next().abs() * 10.0) as u8).collect();
                    let w = (0..n * kk).map(|i| ((e4m3(codes[i]) * f32::from_bits((exps[i / 32] as u32) << 23)).to_bits() >> 16) as u16).collect();
                    (w, upload(&s, &codes), upload(&s, &exps))
                }
                m5::NV_B12 => {
                    let w = b12_matrix(&mut rng, n, kk, false);
                    let cap = 1024;
                    let (src, rec, side, ctr) = (upload(&s, &w), zeroed(m5::b12_bytes(n, kk)), zeroed(cap * 512), zeroed(8));
                    m5::b12_encode(&s, src.addr(), n, kk, rec.addr(), side.addr(), cap, ctr.addr()).unwrap();
                    assert!(s.download::<i32>(ctr.addr(), 1).unwrap()[0] > 0);
                    (w, rec, side)
                }
                _ => {
                    let w: Vec<u16> = (0..n * kk).map(|_| half_bits(rng.next() * 0.1)).collect();
                    let d = upload(&s, &w);
                    (w, d, zeroed(16))
                }
            };
            let wf = |i: usize| f32::from_bits((w[i] as u32) << 16) as f64;
            for split in [true, false] {
                let part = |y: u64| m5::NvPart::new(dw.addr(), dwe.addr(), fmt, n, y, n);
                let y = zeroed(mmax * n * 4);
                m5::nv(&s, dx.addr(), kk, kk, mmax, split, &[part(y.addr())]).unwrap();
                let got = s.download::<f32>(y.addr(), mmax * n).unwrap();
                // FP64 oracle; bound: about the FMA chain's length in units of rounding times sum |w x|.
                let mut worst = 0f64;
                for t in 0..mmax {
                    for r in 0..n {
                        let (mut sum, mut mag) = (0f64, 0f64);
                        for j in 0..kk {
                            let xv = x[t * kk + j];
                            let h = bf(xv);
                            let xe = if split { h as f64 + bf(xv - h) as f64 } else { h as f64 };
                            sum += wf(r * kk + j) * xe;
                            mag += (wf(r * kk + j) * xe).abs();
                        }
                        let e = (got[t * n + r] as f64 - sum).abs() / (mag + 1e-30);
                        worst = worst.max(e);
                    }
                }
                assert!(worst < 4e-6, "n {n} k {kk} fmt {fmt} split {split}: error {worst:.2e} of sum |w x|");
                // Each row alone, and with fewer rows: the same bits.
                for m in [1usize, 2, 3, 4, 8] {
                    for t0 in [0usize, mmax - m] {
                        let y1 = zeroed(m * n * 4);
                        m5::nv(&s, dx.addr() + (t0 * kk * 4) as u64, kk, kk, m, split, &[part(y1.addr())]).unwrap();
                        let g1 = s.download::<f32>(y1.addr(), m * n).unwrap();
                        let bad = (0..m * n).filter(|&i| g1[i].to_bits() != got[t0 * n + i].to_bits()).count();
                        assert_eq!(bad, 0, "n {n} k {kk} fmt {fmt} split {split}: rows {t0}..+{m} alone differ in {bad}");
                    }
                }
                if !split || n % 8 != 0 {
                    continue;
                }
                // With other parts in the launch (and the activation epilogue): the same bits.
                let (ya, yb) = (zeroed(mmax * n * 4), zeroed(mmax * n * 4));
                let mut act = part(yb.addr());
                act.epi = m5::NV_ACT;
                act.c = 7.5;
                m5::nv(&s, dx.addr(), kk, kk, mmax, split, &[part(ya.addr()), act]).unwrap();
                assert_eq!(s.download::<u32>(ya.addr(), mmax * n).unwrap(), got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "two parts");
                let yc = zeroed(mmax * n * 4);
                m5::act(&s, y.addr(), n, mmax, n, 7.5, 0, n, yc.addr()).unwrap();
                assert_eq!(s.download::<u32>(yb.addr(), mmax * n).unwrap(), s.download::<u32>(yc.addr(), mmax * n).unwrap(), "act epilogue");
            }
        }
    }
    // The router epilogue: s = sigmoid(y) and s + bias.
    let (n, kk, m) = (m5::NE, m5::D, 3usize);
    let w: Vec<u16> = (0..n * kk).map(|_| half_bits(rng.next() * 0.05)).collect();
    let x: Vec<f32> = rng.vec(m * kk);
    let bias: Vec<f32> = rng.vec(n);
    let (dw, dx, db) = (upload(&s, &w), upload(&s, &x), upload(&s, &bias));
    let (y, sk) = (zeroed(m * n * 4), zeroed(m * 2 * n * 4));
    // The router part takes X as it is (raw): its plain twin's sums, checked against FP64 on the FP32 inputs.
    let mut plain = m5::NvPart::new(dw.addr(), 0, m5::NV_BF16, n, y.addr(), n);
    plain.raw = 1;
    m5::nv(&s, dx.addr(), kk, kk, m, true, &[plain]).unwrap();
    let mut rp = m5::NvPart::new(dw.addr(), 0, m5::NV_BF16, n, sk.addr(), 2 * n);
    rp.epi = m5::NV_ROUTER;
    rp.raw = 1;
    rp.bias = db.addr();
    m5::nv(&s, dx.addr(), kk, kk, m, true, &[rp]).unwrap();
    let (yv, skv) = (s.download::<f32>(y.addr(), m * n).unwrap(), s.download::<f32>(sk.addr(), m * 2 * n).unwrap());
    for t in 0..m {
        for e in 0..n {
            let (mut sum, mut mag) = (0f64, 0f64);
            for j in 0..kk {
                let p = f32::from_bits((w[e * kk + j] as u32) << 16) as f64 * x[t * kk + j] as f64;
                sum += p;
                mag += p.abs();
            }
            assert!((yv[t * n + e] as f64 - sum).abs() <= 4e-6 * mag, "router logit vs FP64");
            let sg = skv[t * 2 * n + e];
            assert!((sg as f64 - 1.0 / (1.0 + (-(yv[t * n + e] as f64)).exp())).abs() < 1e-6, "router sigmoid");
            assert_eq!((sg + bias[e]).to_bits(), skv[t * 2 * n + n + e].to_bits(), "router bias");
        }
    }
}

/// Timing of the narrow GEMV against the skinny GEMM on the model's narrow MXFP8 shapes (and the GDP output, B12),
/// 1 and 3 rows, interleaved (A B B A), weights rotated past L2.
#[test]
#[ignore]
fn nv_bench() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    for &(n, kk, fmt) in &[(768usize, 3072usize, m5::NV_MX8), (512, 3072, m5::NV_MX8), (4096, 3072, m5::NV_MX8), (3072, 4096, m5::NV_MX8), (3072, 768, m5::NV_MX8), (12288, 3072, m5::NV_MX8), (3072, 12288, m5::NV_MX8), (3072, 1536, m5::NV_B12), (18528, 3072, m5::NV_B12), (512, 3072, m5::NV_BF16)] {
        let bytes = match fmt { m5::NV_MX8 => n * kk + n * kk / 32, m5::NV_B12 => m5::b12_bytes(n, kk), _ => n * kk * 2 };
        let copies = (600usize << 20).div_ceil(bytes).max(2);
        let ws: Vec<(DeviceBuffer, DeviceBuffer)> = (0..copies).map(|_| (zeroed(bytes), zeroed(n * kk / 32 + 16))).collect();
        let x = zeroed(16 * kk * 4);
        let y = zeroed(16 * n * 4);
        for m in [1usize, 3] {
            let iters = 200;
            let run = |new: bool| {
                s.synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for i in 0..iters {
                    let (w, e) = (&ws[i % copies].0, &ws[i % copies].1);
                    if new {
                        m5::nv(&s, x.addr(), kk, kk, m, true, &[m5::NvPart::new(w.addr(), e.addr(), fmt, n, y.addr(), n)]).unwrap();
                    } else if fmt == m5::NV_MX8 {
                        m5::skinny8(&s, x.addr(), kk, w.addr(), e.addr(), n, kk, y.addr(), n, m, true).unwrap();
                    } else if fmt == m5::NV_B12 {
                        m5::skinny12(&s, x.addr(), kk, w.addr(), 0, n, kk, y.addr(), n, m, true).unwrap();
                    } else {
                        m5::skinny(&s, x.addr(), kk, w.addr(), n, kk, y.addr(), n, m, true).unwrap();
                    }
                }
                s.synchronize().unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            run(false);
            run(true);
            let (a0, b0, b1, a1) = (run(false), run(true), run(true), run(false));
            let (a, b) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
            println!(
                "n {n:6} k {kk:5} fmt {fmt} m {m}: skinny {a:7.1} us  nv {b:7.1} us ({:5.0} GB/s, ks {})  ratio {:.3}",
                bytes as f64 / b / 1e3,
                m5::nv_ks(n, kk),
                b / a
            );
        }
    }
}
