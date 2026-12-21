//! Muse Glimmer kernels on the GPU against CPU references (ignored by default; needs the GPU):
//! `cargo test --release -p quench6k-cuda --test muse -- --ignored --nocapture --test-threads=1`.
//!
//! The activation quantizer is checked bitwise against its CPU model; the GEMMs, norms and attention against
//! FP64 with the inputs the kernels see; and the invariances bitwise on the GPU alone: a row's results must not
//! depend on the number of rows in a launch, the tile configuration, the chunking of a sequence or the cache
//! layout (ring or linear).

mod common;
use common::finite_max;

use quench6k_cuda::bf16;
use quench6k_cuda::muse::reference::*;
use quench6k_cuda::muse::*;
use quench6k_cuda::{DeviceBuffer, Stream};

fn up<T: Copy>(s: &Stream, v: &[T]) -> DeviceBuffer {
    let b = DeviceBuffer::new(std::mem::size_of_val(v).max(256)).unwrap();
    s.upload(&b, v).unwrap();
    b
}

fn zeros(bytes: usize) -> DeviceBuffer {
    DeviceBuffer::zeroed(bytes.max(256)).unwrap()
}

fn f32s(s: &Stream, addr: u64, n: usize) -> Vec<f32> {
    s.download::<f32>(addr, n).unwrap()
}

fn bf16s(s: &Stream, addr: u64, n: usize) -> Vec<f32> {
    s.download::<u16>(addr, n)
        .unwrap()
        .into_iter()
        .map(bf16::to_f32)
        .collect()
}

/// Largest |a - b| over max |b|.
fn rel_err(a: &[f32], b: &[f64]) -> f64 {
    let scale = b
        .iter()
        .fold(0.0f64, |m, v| finite_max(m, v.abs()))
        .max(1e-30);
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| finite_max(m, (*x as f64 - y).abs()))
        / scale
}

/// A random NVFP4 matrix [n, k] with block scales in a realistic range; host codes, scales and the FP32 values.
struct RandNv {
    codes: Vec<u8>,
    scales: Vec<u8>,
    ws2: f32,
    vals: Vec<f32>,
}

fn rand_nv(rng: &mut Rng, n: usize, k: usize) -> RandNv {
    let codes = rng.bytes(n * k / 2);
    // E4M3 codes 0x18 .. 0x5f: 2^-4 .. 240 (the checkpoint's are 1.25 .. 448 for the embedding, 4 .. 208 for MLPs).
    let scales: Vec<u8> = (0..n * k / 16)
        .map(|_| 0x18 + (rng.next_u64() % 0x48) as u8)
        .collect();
    let ws2 = 7.7747165e-5;
    let vals = nvfp4_dequant(&codes, &scales, ws2, k);
    RandNv {
        codes,
        scales,
        ws2,
        vals,
    }
}

fn nv_dev(s: &Stream, w: &RandNv, n: usize, k: usize) -> (Nvfp4, Vec<DeviceBuffer>) {
    let (c, sc) = (up(s, &w.codes), up(s, &w.scales));
    (
        Nvfp4 {
            codes: c.addr(),
            scales: sc.addr(),
            ws2: w.ws2,
            n,
            k,
        },
        vec![c, sc],
    )
}

/// x W^T with a sequential FP32 sum per output (the baseline for the tensor cores' accumulation).
fn matmul_f32_seq(x: &[f64], w: &[f32], k: usize) -> Vec<f32> {
    let nn = w.len() / k;
    (0..nn)
        .map(|c| (0..k).fold(0.0f32, |a, i| a + x[i] as f32 * w[c * k + i]))
        .collect()
}

#[test]
#[ignore]
fn quantize_bitexact() {
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(7);
    let k = 6656;
    let rows = 9;
    let mut x = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let scale = [1.0f32, 0.01, 300.0, 1e-6, 50.0, 0.0, 2.0, 1e3, 0.3][r];
        for i in 0..k {
            let mut v = rng.uniform(-1.0, 1.0) * scale;
            // Some zero and tiny blocks, some outliers.
            if (i / 16) % 37 == 3 {
                v = 0.0;
            } else if (i / 16) % 41 == 5 {
                v *= 1e-4;
            } else if i % 997 == 11 {
                v *= 40.0;
            }
            x.push(v);
        }
    }
    let xb = up(&s, &x);
    let (codes, scales, alpha) = (zeros(rows * k / 2), zeros(rows * k / 16), zeros(rows * 4));
    for s_in in [0.0f32, 0.04557292, 0.19494048, 0.0193] {
        quantize(
            &s,
            xb.addr(),
            k,
            rows,
            k,
            s_in,
            codes.addr(),
            scales.addr(),
            alpha.addr(),
        )
        .unwrap();
        let gc: Vec<u8> = s.download(codes.addr(), rows * k / 2).unwrap();
        let gs: Vec<u8> = s.download(scales.addr(), rows * k / 16).unwrap();
        let ga = f32s(&s, alpha.addr(), rows);
        let mut clipped = 0;
        for r in 0..rows {
            let (wc, ws, wa) = quantize_row(&x[r * k..(r + 1) * k], s_in);
            assert_eq!(ga[r].to_bits(), wa.to_bits(), "s_in {s_in} row {r}: alpha");
            assert_eq!(
                &gs[r * k / 16..(r + 1) * k / 16],
                &ws[..],
                "s_in {s_in} row {r}: scales"
            );
            assert_eq!(
                &gc[r * k / 2..(r + 1) * k / 2],
                &wc[..],
                "s_in {s_in} row {r}: codes"
            );
            clipped += ws.iter().filter(|&&c| c == 0x7e).count();
        }
        eprintln!("quantize s_in {s_in}: bitwise equal ({clipped} saturated block scales)");
    }
    // The dynamic rule's error: per-row relative RMS error of the dequantized values.
    for r in [0, 2, 6] {
        let (c, sc, a) = quantize_row(&x[r * k..(r + 1) * k], 0.0);
        let d = act_dequant(&c, &sc, a);
        let (mut e2, mut n2) = (0.0, 0.0);
        for i in 0..k {
            e2 += (d[i] - x[r * k + i] as f64).powi(2);
            n2 += (x[r * k + i] as f64).powi(2);
        }
        let rel = (e2 / n2).sqrt();
        eprintln!("dynamic row {r}: relative RMS error {rel:.4}");
        assert!(rel < 0.12, "dynamic quantization error {rel}");
    }
}

/// W4A16 against FP64, and bitwise sameness across row counts and tile configurations.
#[test]
#[ignore]
fn w4a16_vs_f64_and_invariant() {
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(11);
    for &(n, k) in &[(8704usize, 6656usize), (6656, 4096), (200, 6656)] {
        let w = rand_nv(&mut rng, n, k);
        let (wd, _keep) = nv_dev(&s, &w, n, k);
        let mmax = 150;
        let a16: Vec<u16> = rng
            .vec(mmax * k, -2.0, 2.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let ab = up(&s, &a16);
        let y = zeros(mmax * n * 4);
        let ldy = n;
        // Reference rows.
        let check_rows = [0usize, 1, 17, 63, 149];
        let mut full: Option<Vec<f32>> = None;
        let (mut worst, mut seq) = (0.0f64, 0.0f64);
        for &(m, cfg) in &[
            (mmax, CFG_LARGE),
            (mmax, CFG_SMALL),
            (37, CFG_AUTO),
            (1, CFG_AUTO),
            (1, CFG_LARGE),
            (130, CFG_AUTO),
        ] {
            s.memset(y.addr(), 0, mmax * n * 4).unwrap();
            w4a16(&s, ab.addr(), k, &wd, y.addr(), ldy, m, cfg).unwrap();
            let got = f32s(&s, y.addr(), m * n);
            match &full {
                None => {
                    for &r in &check_rows {
                        let xr: Vec<f64> = a16[r * k..(r + 1) * k]
                            .iter()
                            .map(|&v| bf16::to_f32(v) as f64)
                            .collect();
                        let want = matmul_f64(&xr, &w.vals, k);
                        let e = rel_err(&got[r * n..(r + 1) * n], &want);
                        worst = worst.max(e);
                        seq = seq.max(rel_err(&matmul_f32_seq(&xr, &w.vals, k), &want));
                        assert!(e < 2e-5, "w4a16 [{n}, {k}] row {r}: relative error {e:e}");
                    }
                    full = Some(got);
                }
                Some(f) => {
                    let same = (0..m * n).all(|i| f[i].to_bits() == got[i].to_bits());
                    assert!(
                        same,
                        "w4a16 [{n}, {k}]: rows of a launch of {m} (cfg {cfg}) differ from the launch of {mmax}"
                    );
                }
            }
        }
        eprintln!(
            "w4a16 [{n}, {k}]: error {worst:.2e} of max |y| (sequential FP32 sum: {seq:.2e}); identical over row counts 1 .. {mmax} and tile configurations"
        );
    }
}

/// W4A4 (quantized activations) against FP64 of the dequantized activations, and invariance.
#[test]
#[ignore]
fn w4a4_vs_f64_and_invariant() {
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(13);
    for &(n, k, s_in) in &[
        (39936usize, 6656usize, 0.0f32),
        (6656, 19968, 0.0),
        (300, 6656, 0.04557292),
    ] {
        let w = rand_nv(&mut rng, n, k);
        let (wd, _keep) = nv_dev(&s, &w, n, k);
        let mmax = 140;
        let x = rng.vec(mmax * k, -3.0, 3.0);
        let xb = up(&s, &x);
        let (codes, scales, alpha) = (zeros(mmax * k / 2), zeros(mmax * k / 16), zeros(mmax * 4));
        quantize(
            &s,
            xb.addr(),
            k,
            mmax,
            k,
            s_in,
            codes.addr(),
            scales.addr(),
            alpha.addr(),
        )
        .unwrap();
        let y = zeros(mmax * n * 4);
        let mut full: Option<Vec<f32>> = None;
        let (mut worst, mut seq) = (0.0f64, 0.0f64);
        for &(m, cfg) in &[
            (mmax, CFG_LARGE),
            (mmax, CFG_SMALL),
            (1, CFG_AUTO),
            (33, CFG_AUTO),
            (129, CFG_LARGE),
        ] {
            s.memset(y.addr(), 0, mmax * n * 4).unwrap();
            w4a4(
                &s,
                codes.addr(),
                scales.addr(),
                alpha.addr(),
                &wd,
                y.addr(),
                n,
                m,
                cfg,
            )
            .unwrap();
            let got = f32s(&s, y.addr(), m * n);
            match &full {
                None => {
                    for &r in &[0usize, 5, 77, 139] {
                        let (c, sc, a) = quantize_row(&x[r * k..(r + 1) * k], s_in);
                        let xr = act_dequant(&c, &sc, a);
                        let want = matmul_f64(&xr, &w.vals, k);
                        let e = rel_err(&got[r * n..(r + 1) * n], &want);
                        worst = worst.max(e);
                        seq = seq.max(rel_err(&matmul_f32_seq(&xr, &w.vals, k), &want));
                        assert!(e < 2e-5, "w4a4 [{n}, {k}] row {r}: relative error {e:e}");
                    }
                    full = Some(got);
                }
                Some(f) => {
                    let same = (0..m * n).all(|i| f[i].to_bits() == got[i].to_bits());
                    assert!(
                        same,
                        "w4a4 [{n}, {k}]: rows of a launch of {m} (cfg {cfg}) differ"
                    );
                }
            }
        }
        eprintln!(
            "w4a4 [{n}, {k}] s_in {s_in}: error {worst:.2e} of max |y| (sequential FP32 sum: {seq:.2e}); identical over row counts and tile configurations"
        );
    }
}

#[test]
#[ignore]
fn embed_norms_swiglu_softcap() {
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(17);
    // Embedding.
    let vocab = 64;
    let t = rand_nv(&mut rng, vocab, D);
    let (td, _keep) = nv_dev(&s, &t, vocab, D);
    let tokens = [3i32, 0, 63, -1, 17];
    let tb = up(&s, &tokens);
    let out = up(&s, &vec![7.0f32; tokens.len() * D]);
    embed(&s, tb.addr(), tokens.len(), &td, 1e-5, out.addr()).unwrap();
    let got = f32s(&s, out.addr(), tokens.len() * D);
    for (r, &tok) in tokens.iter().enumerate() {
        let row = &got[r * D..(r + 1) * D];
        if tok < 0 {
            assert!(
                row.iter().all(|&v| v == 7.0),
                "row of a negative id was written"
            );
            continue;
        }
        let e = &t.vals[tok as usize * D..(tok as usize + 1) * D];
        let want = rmsnorm_f64(e, &vec![1.0; D], 1e-5);
        let err = rel_err(row, &want);
        assert!(err < 1e-6, "embed row {r}: {err:e}");
    }
    // RMSNorm (both outputs) and norm-add.
    let rows = 5;
    let ldx = D + 64;
    let x = rng.vec(rows * ldx, -4.0, 4.0);
    let gain = rng.vec(D, 0.2, 2.0);
    let (xb, gb) = (up(&s, &x), up(&s, &gain));
    let (o16, o32) = (zeros(rows * D * 2), zeros(rows * D * 4));
    rmsnorm(
        &s,
        xb.addr(),
        ldx,
        rows,
        D,
        gb.addr(),
        1e-5,
        o16.addr(),
        D,
        o32.addr(),
        D,
    )
    .unwrap();
    let (g16, g32) = (
        bf16s(&s, o16.addr(), rows * D),
        f32s(&s, o32.addr(), rows * D),
    );
    for r in 0..rows {
        let want = rmsnorm_f64(&x[r * ldx..r * ldx + D], &gain, 1e-5);
        assert!(
            rel_err(&g32[r * D..(r + 1) * D], &want) < 1e-6,
            "rmsnorm row {r}"
        );
        for i in 0..D {
            assert_eq!(
                g16[r * D + i],
                rb(g32[r * D + i]),
                "rmsnorm BF16 = rounded FP32"
            );
        }
    }
    let h0 = rng.vec(rows * D, -10.0, 10.0);
    let hb = up(&s, &h0);
    norm_add(&s, hb.addr(), xb.addr(), ldx, rows, D, gb.addr(), 1e-8).unwrap();
    let h = f32s(&s, hb.addr(), rows * D);
    for r in 0..rows {
        let n = rmsnorm_f64(&x[r * ldx..r * ldx + D], &gain, 1e-8);
        let want: Vec<f64> = (0..D).map(|i| h0[r * D + i] as f64 + n[i]).collect();
        assert!(
            rel_err(&h[r * D..(r + 1) * D], &want) < 1e-6,
            "norm_add row {r}"
        );
    }
    // SwiGLU.
    let ff = 1000;
    let gu = rng.vec(rows * 2 * ff, -8.0, 8.0);
    let gub = up(&s, &gu);
    let (af, ab) = (zeros(rows * ff * 4), zeros(rows * ff * 2));
    swiglu(&s, gub.addr(), rows, ff, af.addr(), ab.addr()).unwrap();
    let (a32, a16) = (
        f32s(&s, af.addr(), rows * ff),
        bf16s(&s, ab.addr(), rows * ff),
    );
    for r in 0..rows {
        for i in 0..ff {
            let (g, u) = (gu[r * 2 * ff + i] as f64, gu[r * 2 * ff + ff + i] as f64);
            let want = g / (1.0 + (-g).exp()) * u;
            let got = a32[r * ff + i] as f64;
            assert!(
                (got - want).abs() <= 4e-7 * want.abs().max(1e-3),
                "swiglu {got} {want}"
            );
            assert_eq!(a16[r * ff + i], rb(a32[r * ff + i]));
        }
    }
    // Soft cap.
    let z = rng.vec(3 * 100, -400.0, 400.0);
    let zb = up(&s, &z);
    softcap(&s, zb.addr(), 3, 100, 100, 0.19611613513818404, 20.0).unwrap();
    let c = f32s(&s, zb.addr(), 300);
    for i in 0..300 {
        let want = 20.0 * (z[i] as f64 * 0.19611613513818404 / 20.0).tanh();
        assert!((c[i] as f64 - want).abs() < 4e-6, "softcap {} {want}", c[i]);
    }
    eprintln!("embed, rmsnorm, norm_add, swiglu, softcap: within FP32 rounding of FP64");
}

/// The attention path (prep and attention) of one sequence: prep against FP64, attention against FP64 with the
/// BF16 queries, keys and values the kernels use; bitwise the same for any chunking and for ring or linear
/// caches.
#[test]
#[ignore]
fn attention_vs_f64_and_chunking() {
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(23);
    let t = 2300;
    let qkvg = rng.vec(t * QKVG, -2.0, 2.0);
    let qb = up(&s, &qkvg);
    let theta = 5e5;
    let run = |chunks: &[usize],
               window: usize,
               ring: usize,
               rope: bool|
     -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let slots = if ring > 0 { ring } else { t };
        let cache = zeros(slots * KV_ROW * 2);
        let q = zeros(t * QW * 2);
        let out = zeros(t * QW * 2);
        let tab = zeros(t * ROPE_HALF * 8);
        let mut at = 0;
        let mut kv_lin = vec![0f32; 0];
        for &c in chunks.iter().cycle() {
            if at >= t {
                break;
            }
            let c = c.min(t - at);
            let row = |r: usize| qb.addr() + (r * QKVG * 4) as u64;
            if rope {
                rope_table(&s, at, c, theta, tab.addr()).unwrap();
            }
            let qrow = q.addr() + (at * QW * 2) as u64;
            attn_prep(
                &s,
                row(at),
                QKVG,
                c,
                at,
                if rope { tab.addr() } else { 0 },
                1e-5,
                3.87,
                qrow,
                cache.addr(),
                ring,
            )
            .unwrap();
            attention(
                &s,
                qrow,
                row(at) + (GCOL * 4) as u64,
                QKVG,
                c,
                at,
                cache.addr(),
                ring,
                window,
                0,
                out.addr() + (at * QW * 2) as u64,
            )
            .unwrap();
            at += c;
        }
        if ring == 0 {
            kv_lin = bf16s(&s, cache.addr(), t * KV_ROW);
        }
        (
            bf16s(&s, q.addr(), t * QW),
            kv_lin,
            bf16s(&s, out.addr(), t * QW),
        )
    };
    for &(window, rope) in &[(0usize, false), (1500, true), (100, true)] {
        let (q, kv, out) = run(&[t], window, 0, rope);
        // Prep against FP64 (BF16 outputs: within one BF16 rounding of the FP64 value).
        for &r in &[0usize, 1, 999, 2299] {
            for h in 0..QH + KVH {
                let src = if h < QH {
                    &qkvg[r * QKVG + h * HD..][..HD]
                } else {
                    &qkvg[r * QKVG + KCOL + (h - QH) * HD..][..HD]
                };
                let mut y = rmsnorm_f64(src, &[1.0; HD], 1e-5);
                if h < QH {
                    y.iter_mut().for_each(|v| *v *= 3.87);
                }
                if rope {
                    rope_f64(&mut y, r, theta);
                }
                let got = if h < QH {
                    &q[r * QW + h * HD..][..HD]
                } else {
                    &kv[r * KV_ROW + (h - QH) * HD..][..HD]
                };
                for d in 0..HD {
                    assert!(
                        (got[d] as f64 - y[d]).abs() <= y[d].abs() * 2f64.powi(-8) + 1e-6,
                        "prep row {r} head {h} dim {d}: {} vs {}",
                        got[d],
                        y[d]
                    );
                }
            }
        }
        // Attention against FP64 with the kernels' BF16 inputs.
        let mut worst = 0.0f64;
        for &r in &[0usize, 5, 63, 64, 1023, 1024, 1500, 2299] {
            let lo = if window > 0 {
                (r + 1).saturating_sub(window)
            } else {
                0
            };
            for g in 0..KVH {
                let keys: Vec<Vec<f64>> = (lo..=r)
                    .map(|j| {
                        kv[j * KV_ROW + g * HD..][..HD]
                            .iter()
                            .map(|&v| v as f64)
                            .collect()
                    })
                    .collect();
                let vals: Vec<Vec<f64>> = (lo..=r)
                    .map(|j| {
                        kv[j * KV_ROW + KVH * HD + g * HD..][..HD]
                            .iter()
                            .map(|&v| v as f64)
                            .collect()
                    })
                    .collect();
                for hh in 0..16 {
                    let h = g * 16 + hh;
                    let qq: Vec<f64> = q[r * QW + h * HD..][..HD]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let o = attend_f64(&qq, &keys, &vals);
                    for d in 0..HD {
                        let gv = qkvg[r * QKVG + GCOL + h * HD + d] as f64;
                        let want = o[d] / (1.0 + (-gv).exp());
                        let e = (out[r * QW + h * HD + d] as f64 - want).abs();
                        worst = worst.max(e);
                        assert!(
                            e < 4e-3 + want.abs() * 2f64.powi(-8),
                            "attention row {r} head {h} dim {d}: {} vs {want}",
                            out[r * QW + h * HD + d]
                        );
                    }
                }
            }
        }
        // Chunkings and the ring.
        let ring = if window > 0 { window + 64 + 7 } else { 0 };
        for chunks in [&[1usize][..], &[7, 64, 1], &[1024, 1, 3]] {
            let (_, _, o2) = run(chunks, window, 0, rope);
            assert!(
                o2.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()),
                "window {window}: chunks {chunks:?} differ"
            );
            if ring > 0 && chunks.iter().all(|&c| c <= 64) {
                let (_, _, o3) = run(chunks, window, ring, rope);
                assert!(
                    o3.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "window {window}: ring of {ring}, chunks {chunks:?} differ"
                );
            }
        }
        eprintln!(
            "attention window {window} rope {rope}: prep within BF16 rounding, output within {worst:.2e} of FP64; chunkings and ring identical"
        );
    }
}
