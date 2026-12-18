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
fn select_is_exact_with_ties() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let k = 2048;
    let (pos0, t, ld) = (3000usize, 5usize, 9000usize);
    // Coarse values: many exact ties, including at the k-th value.
    let mut scores = vec![f32::NAN; t * ld];
    for r in 0..t {
        let n = pos0 + r + 1;
        for c in 0..n {
            scores[r * ld + c] = (rng.next() * 40.0).round() / 8.0 - if r == 2 { 100.0 } else { 0.0 };
        }
    }
    let ds = upload(&s, &scores);
    let sel = zeroed(t * k * 4);
    let cnt = zeroed(t * 4);
    m5::select(&s, ds.addr(), ld, pos0, t, k, sel.addr(), cnt.addr()).unwrap();
    let got = s.download::<i32>(sel.addr(), t * k).unwrap();
    let count = s.download::<i32>(cnt.addr(), t).unwrap();
    for r in 0..t {
        let n = pos0 + r + 1;
        let mut idx: Vec<usize> = (0..n).collect();
        // Higher score first, then the lower index (a stable sort of the negated scores).
        idx.sort_by(|&a, &b| scores[r * ld + b].partial_cmp(&scores[r * ld + a]).unwrap().then(a.cmp(&b)));
        let mut want: Vec<i32> = idx[..k].iter().map(|&i| i as i32).collect();
        want.sort();
        assert_eq!(count[r] as usize, k);
        assert_eq!(&got[r * k..(r + 1) * k], &want[..], "row {r}");
    }
    // Rows with at most k keys select all of them.
    m5::select(&s, ds.addr(), ld, 100, 2, k, sel.addr(), cnt.addr()).unwrap();
    let got = s.download::<i32>(sel.addr(), 2 * k).unwrap();
    let count = s.download::<i32>(cnt.addr(), 2).unwrap();
    assert_eq!(count, vec![101, 102]);
    assert!((0..101).all(|i| got[i] == i as i32));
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

#[test]
fn gdp_matches_cpu_and_is_chunk_invariant() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let t = 40;
    let ld = m5::G_PROJ;
    let proj: Vec<f32> = rng.vec(t * ld).iter().map(|x| x * 2.0).collect();
    let w: Vec<f32> = rng.vec(m5::GCONV * 4).iter().map(|x| x * 0.8).collect();
    let a_log: Vec<f32> = rng.vec(m5::GH).iter().map(|x| x * 0.5).collect();
    let dt_bias: Vec<f32> = rng.vec(m5::GH);
    let want = gdp_cpu(&proj, t, &w, &a_log, &dt_bias);
    let (dp, dw, da, db) = (upload(&s, &proj), upload(&s, &w), upload(&s, &a_log), upload(&s, &dt_bias));
    let run = |splits: &[usize]| -> Vec<f32> {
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
    let pieces = run(&[1, 7, 13, 1, 18]);
    assert!(whole.iter().zip(&pieces).all(|(a, b)| a.to_bits() == b.to_bits()), "chunking changes the result");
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
    let offsets = zeroed((ne + 1) * 4);
    let pair_tok = zeroed(t * ke * 4);
    let pair_of = zeroed(t * ke * 4);
    let h = zeroed(t * ke * eh * 4);
    let y = zeroed(t * ke * lat * 4);
    let acc = zeroed(t * lat * 4);
    m5::moe_plan(&s, dids.addr(), t, offsets.addr(), pair_tok.addr(), pair_of.addr()).unwrap();
    m5::expert_gemm(&s, true, dx.addr(), lat, pair_tok.addr(), offsets.addr(), d1c.addr(), d1s.addr(), eh, lat, clamp, h.addr(), eh).unwrap();
    m5::mxfp8_rows(&s, h.addr(), eh, t * ke, eh, h.addr(), eh).unwrap();
    m5::expert_gemm(&s, false, h.addr(), eh, 0, offsets.addr(), d2c.addr(), d2s.addr(), lat, eh, clamp, y.addr(), lat).unwrap();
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
    m5::index_scores(&s, dqc.addr(), dqs.addr(), dp.addr(), ld, dkc.addr(), dks.addr(), pos0, t, topk, dsc.addr(), lds).unwrap();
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
