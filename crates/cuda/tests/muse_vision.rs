//! Muse Glimmer vision kernels on the GPU against FP64 CPU references (ignored by default; needs the GPU):
//! `cargo test --release -p quench6k-cuda --test muse_vision -- --ignored --nocapture --test-threads=1`.
//!
//! The FP64 references take the inputs the kernels see (BF16 operands as rounded, MXFP8 values as quantized), so
//! the bounds measure the kernels' own arithmetic: FP32 accumulation and, in attention, the BF16 rounding of P.

mod common;
use common::finite_max;

use quench6k_cuda::bf16;
use quench6k_cuda::kernels::{self as k, WeightFormat};
use quench6k_cuda::muse::reference::{Rng, e4m3_code, e4m3_value};
use quench6k_cuda::muse_vision::{self as v, ROT, VD, VH, VHD};
use quench6k_cuda::{DeviceBuffer, Stream};

fn up<T: Copy>(s: &Stream, x: &[T]) -> DeviceBuffer {
    let b = DeviceBuffer::new(std::mem::size_of_val(x).max(256)).unwrap();
    s.upload(&b, x).unwrap();
    b
}

fn zeros(bytes: usize) -> DeviceBuffer {
    DeviceBuffer::zeroed(bytes.max(256)).unwrap()
}

fn bf16s(s: &Stream, addr: u64, n: usize) -> Vec<f32> {
    s.download::<u16>(addr, n).unwrap().into_iter().map(bf16::to_f32).collect()
}

fn round_bf16(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&a| bf16::round(a)).collect()
}

/// Largest |a - b| over max |b|.
fn rel_err(a: &[f32], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, x| finite_max(m, x.abs())).max(1e-30);
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| finite_max(m, (*x as f64 - y).abs())) / scale
}

fn setup() -> Stream {
    quench6k_cuda::set_device(0).unwrap();
    Stream::new().unwrap()
}

#[test]
#[ignore]
fn layernorm_fp64() {
    let s = setup();
    let mut rng = Rng::new(1);
    let rows = 37;
    let x: Vec<f32> = (0..rows * VD).map(|i| rng.uniform(-3.0, 3.0) + (i % VD) as f32 * 1e-3 + 5.0).collect();
    let w = rng.vec(VD, 0.5, 1.5);
    let b = rng.vec(VD, -0.2, 0.2);
    let (xd, wd, bd) = (up(&s, &x), up(&s, &w), up(&s, &b));
    let of = zeros(rows * VD * 4);
    let ob = zeros(rows * VD * 2);
    v::layernorm(&s, xd.addr(), VD, rows, VD, wd.addr(), bd.addr(), 1e-5, of.addr(), VD, ob.addr(), VD).unwrap();
    let got = s.download::<f32>(of.addr(), rows * VD).unwrap();
    let gb = bf16s(&s, ob.addr(), rows * VD);
    let mut want = vec![0f64; rows * VD];
    for r in 0..rows {
        let row = &x[r * VD..(r + 1) * VD];
        let mean = row.iter().map(|&a| a as f64).sum::<f64>() / VD as f64;
        let var = row.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / VD as f64;
        for i in 0..VD {
            want[r * VD + i] = (row[i] as f64 - mean) / (var + 1e-5).sqrt() * w[i] as f64 + b[i] as f64;
        }
    }
    let e = rel_err(&got, &want);
    println!("layernorm: max error {e:.2e} of max |y|");
    assert!(e < 2e-6);
    assert!(gb.iter().zip(&got).all(|(a, b)| *a == bf16::round(*b)), "BF16 output is the FP32 output rounded");
}

#[test]
#[ignore]
fn qkv_rope_fp64() {
    let s = setup();
    let mut rng = Rng::new(2);
    let rows = 19;
    let y = rng.vec(rows * 3 * VD, -4.0, 4.0);
    let bias = rng.vec(3 * VD, -1.0, 1.0);
    // Angles of 1-based grid positions up to 128 (rows and columns of a 4096-token image).
    let mut ang = vec![0f64; rows * ROT];
    let mut cs = Vec::with_capacity(rows * ROT * 2);
    for r in 0..rows {
        let (row, col) = ((r * 7 % 128 + 1) as f64, (r * 13 % 128 + 1) as f64);
        for j in 0..ROT {
            let f = 10000f64.powf(-((2 * (j % 24)) as f64) / 48.0);
            ang[r * ROT + j] = if j < 24 { col * f } else { row * f };
            cs.extend([ang[r * ROT + j].cos() as f32, ang[r * ROT + j].sin() as f32]);
        }
    }
    let (yd, bd, cd) = (up(&s, &y), up(&s, &bias), up(&s, &cs));
    let out = zeros(rows * 3 * VD * 2);
    v::qkv_rope(&s, yd.addr(), bd.addr(), cd.addr(), rows, out.addr()).unwrap();
    let got = bf16s(&s, out.addr(), rows * 3 * VD);
    let mut want = vec![0f64; rows * 3 * VD];
    for r in 0..rows {
        for part in 0..3 {
            for h in 0..VH {
                for j in 0..ROT {
                    let c = part * VD + h * VHD + j;
                    let a = y[r * 3 * VD + c] as f64 + bias[c] as f64;
                    let b = y[r * 3 * VD + c + ROT] as f64 + bias[c + ROT] as f64;
                    let (o1, o2) = if part < 2 {
                        let t = ang[r * ROT + j];
                        (a * t.cos() - b * t.sin(), b * t.cos() + a * t.sin())
                    } else {
                        (a, b)
                    };
                    want[r * 3 * VD + c] = o1;
                    want[r * 3 * VD + c + ROT] = o2;
                }
            }
        }
    }
    // BF16 output: half an ulp of BF16 (2^-9 relative) plus FP32 noise.
    let worst = got.iter().zip(&want).map(|(g, w)| (*g as f64 - w).abs() / w.abs().max(1e-3)).fold(0.0, f64::max);
    println!("qkv_rope: max relative error {worst:.2e}");
    assert!(worst < 2f64.powi(-8));
}

/// FP64 attention within segments of BF16 q, k, v (qkv [rows, 3 VD]).
fn attention_ref(qkv: &[f32], segs: &[(usize, usize)]) -> Vec<f64> {
    let rows = qkv.len() / (3 * VD);
    let mut out = vec![0f64; rows * VD];
    let scale = 1.0 / (VHD as f64).sqrt();
    for &(b, e) in segs {
        for h in 0..VH {
            for q in b..e {
                let sc: Vec<f64> = (b..e)
                    .map(|j| (0..VHD).map(|d| qkv[q * 3 * VD + h * VHD + d] as f64 * qkv[j * 3 * VD + VD + h * VHD + d] as f64).sum::<f64>() * scale)
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                let l: f64 = p.iter().sum();
                for d in 0..VHD {
                    out[q * VD + h * VHD + d] = (b..e).map(|j| p[j - b] * qkv[j * 3 * VD + 2 * VD + h * VHD + d] as f64).sum::<f64>() / l;
                }
            }
        }
    }
    out
}

#[test]
#[ignore]
fn attention_segments_fp64() {
    let s = setup();
    let mut rng = Rng::new(3);
    // Segments as a 34 x 46 grid's window tiles (1024, 448, 64, 28) plus odd sizes, and one whole image.
    let sizes = [1024usize, 448, 64, 28, 1, 65, 200];
    let rows: usize = sizes.iter().sum();
    let mut qkv = rng.vec(rows * 3 * VD, -1.0, 1.0);
    // Sharper scores on some heads: queries scaled up.
    for r in 0..rows {
        for d in 0..4 * VHD {
            qkv[r * 3 * VD + d] *= 4.0;
        }
    }
    let qkv = round_bf16(&qkv);
    let qb: Vec<u16> = qkv.iter().map(|&x| bf16::from_f32(x)).collect();
    let qd = up(&s, &qb);
    let run = |segs: &[(usize, usize)]| -> Vec<f32> {
        let mut work = Vec::new();
        let mut sg = Vec::new();
        for (i, &(b, e)) in segs.iter().enumerate() {
            sg.extend([b as i32, e as i32]);
            for q0 in (b..e).step_by(v::ATT_ROWS) {
                work.extend([q0 as i32, i as i32]);
            }
        }
        let (wd, sd) = (up(&s, &work), up(&s, &sg));
        let out = zeros(rows * VD * 2);
        v::attention(&s, qd.addr(), wd.addr(), work.len() / 2, sd.addr(), out.addr()).unwrap();
        bf16s(&s, out.addr(), rows * VD)
    };
    let mut segs = Vec::new();
    let mut b = 0;
    for &n in &sizes {
        segs.push((b, b + n));
        b += n;
    }
    let got = run(&segs);
    let want = attention_ref(&qkv, &segs);
    let e = rel_err(&got, &want);
    println!("attention, {} segments: max error {e:.2e} of max |o|", segs.len());
    assert!(e < 1.5e-2);
    // One segment over everything (a full-attention block of one image).
    let all = [(0, rows)];
    let got = run(&all);
    let want = attention_ref(&qkv, &all);
    let e2 = rel_err(&got, &want);
    let rms = (got.iter().zip(&want).map(|(g, w)| (*g as f64 - w).powi(2)).sum::<f64>() / want.iter().map(|w| w * w).sum::<f64>()).sqrt();
    println!("attention, one segment of {rows}: max error {e2:.2e}, relative RMS {rms:.2e}");
    assert!(e2 < 1.5e-2 && rms < 5e-3);
}

/// MXFP8 rows of BF16 values as the activation quantizer computes them: scale 2^ceil(log2(amax / 448)) per 32,
/// codes e4m3(x / scale) saturating. Returns (codes, scale bytes).
fn mxfp8_cpu(x: &[f32], cols: usize) -> (Vec<u8>, Vec<u8>) {
    let mut codes = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / 32);
    for blk in x.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let e = if amax > 0.0 { (amax / 448.0).log2().ceil() as i32 } else { 0 };
        scales.push((e + 127) as u8);
        let sc = 2f32.powi(e);
        codes.extend(blk.iter().map(|&a| e4m3_code(a / sc)));
    }
    assert_eq!(codes.len() % cols, 0);
    (codes, scales)
}

fn mx_value(c: u8, sb: u8) -> f64 {
    e4m3_value(c) as f64 * 2f64.powi(sb as i32 - 127)
}

#[test]
#[ignore]
fn mxfp8_gemm_fp64() {
    let s = setup();
    let mut rng = Rng::new(4);
    for (m, n, kk) in [(77usize, VD, VD), (300, VD, 8960), (5, 3 * VD, VD)] {
        // Weights: random E4M3 codes (no NaN) and scale bytes 112..118, as the checkpoint's.
        let wc: Vec<u8> = rng.bytes(n * kk).into_iter().map(|b| if b & 0x7f == 0x7f { b & 0xfe } else { b }).collect();
        let ws: Vec<u8> = (0..n * kk / 32).map(|_| 112 + (rng.next_u64() % 7) as u8).collect();
        let a = round_bf16(&rng.vec(m * kk, -3.0, 3.0));
        let ab: Vec<u16> = a.iter().map(|&x| bf16::from_f32(x)).collect();
        let (ad, wcd, wsd) = (up(&s, &ab), up(&s, &wc), up(&s, &ws));
        let w: Vec<f64> = (0..n * kk).map(|i| mx_value(wc[i], ws[i / 32])).collect();
        // BF16 activations (W8A16).
        let y = zeros(m * n * 4);
        k::gemm_f32(&s, ad.addr(), kk, WeightFormat::Mxfp8, wcd.addr(), kk, wsd.addr(), y.addr(), n, m, n, kk, 1.0, false).unwrap();
        let got = s.download::<f32>(y.addr(), m * n).unwrap();
        let mut want = vec![0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                want[r * n + c] = (0..kk).map(|i| a[r * kk + i] as f64 * w[c * kk + i]).sum();
            }
        }
        let e1 = rel_err(&got, &want);
        // MXFP8 activations (W8A8): the quantizer bitwise against its CPU model, the GEMM against FP64.
        let qc = zeros(m * kk);
        let qs = zeros(m * kk / 32);
        k::mxfp8_rows(&s, ad.addr(), m, kk, kk, qc.addr(), qs.addr()).unwrap();
        let (cc, cs) = mxfp8_cpu(&a, kk);
        assert_eq!(s.download::<u8>(qc.addr(), m * kk).unwrap(), cc, "MXFP8 activation codes");
        assert_eq!(s.download::<u8>(qs.addr(), m * kk / 32).unwrap(), cs, "MXFP8 activation scales");
        k::gemm_mx8(&s, qc.addr(), qs.addr(), wcd.addr(), wsd.addr(), y.addr(), n, m, n, kk).unwrap();
        let got8 = s.download::<f32>(y.addr(), m * n).unwrap();
        let mut want8 = vec![0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                want8[r * n + c] = (0..kk).map(|i| mx_value(cc[r * kk + i], cs[(r * kk + i) / 32]) * w[c * kk + i]).sum();
            }
        }
        let e2 = rel_err(&got8, &want8);
        // What MXFP8 activations cost against BF16 ones (information).
        let q = rel_err(&got8, &want);
        println!("MXFP8 GEMM {m} x {n} x {kk}: BF16 activations {e1:.2e}, MXFP8 activations {e2:.2e} (vs BF16-activation FP64: {q:.2e})");
        // FP32 accumulation over K: about 1e-6 of max |y| per 1536 of K (the MMA's accumulator truncates).
        let bound = 2e-6 * (kk as f64 / 1536.0) * 2.0;
        assert!(e1 < bound && e2 < bound, "bound {bound:.1e}");
    }
}

#[test]
#[ignore]
fn embed_pos_shuffle_splice_exact() {
    let s = setup();
    let mut rng = Rng::new(5);
    let n = 40;
    let y = rng.vec(n * VD, -1.0, 1.0);
    let table: Vec<u16> = rng.vec(1024 * VD, -1.0, 1.0).into_iter().map(bf16::from_f32).collect();
    let perm: Vec<i32> = (0..n as i32).rev().collect();
    let pi: Vec<i32> = (0..n * 4).map(|i| (i * 37 % 1024) as i32).collect();
    let pw = rng.vec(n * 4, 0.0, 1.0);
    let (yd, td, pd, pid, pwd) = (up(&s, &y), up(&s, &table), up(&s, &perm), up(&s, &pi), up(&s, &pw));
    let out = zeros(n * VD * 4);
    v::embed_pos(&s, yd.addr(), pd.addr(), pid.addr(), pwd.addr(), td.addr(), n, out.addr()).unwrap();
    let got = s.download::<f32>(out.addr(), n * VD).unwrap();
    for w in 0..n {
        let i = perm[w] as usize;
        for c in 0..VD {
            let t = |q: usize| bf16::to_f32(table[pi[i * 4 + q] as usize * VD + c]);
            let mut p = pw[i * 4] * t(0);
            for q in 1..4 {
                p = pw[i * 4 + q].mul_add(t(q), p);
            }
            assert_eq!(got[w * VD + c].to_bits(), (y[i * VD + c] + p).to_bits(), "embed_pos [{w}, {c}]");
        }
    }
    // Shuffle: token t, column c * 4 + q from row src[4 t + q].
    let src: Vec<i32> = (0..n as i32).map(|i| (i * 7) % n as i32).collect();
    let sd = up(&s, &src);
    let sh = zeros(n / 4 * 4 * VD * 2);
    v::shuffle(&s, yd.addr(), sd.addr(), n / 4, sh.addr()).unwrap();
    let gs = bf16s(&s, sh.addr(), n * VD);
    for t in 0..n / 4 {
        for c in 0..VD {
            for q in 0..4 {
                assert_eq!(gs[t * 4 * VD + c * 4 + q], bf16::round(y[src[t * 4 + q] as usize * VD + c]));
            }
        }
    }
    // Splice: negative ids take image rows, the others stay.
    let d = 64;
    let h0 = rng.vec(5 * d, -1.0, 1.0);
    let img = rng.vec(3 * d, -1.0, 1.0);
    let toks = [7, -3, 9, -1, -2];
    let (hd, id, kd) = (up(&s, &h0), up(&s, &img), up(&s, &toks));
    v::splice(&s, hd.addr(), 5, d, kd.addr(), id.addr()).unwrap();
    let gh = s.download::<f32>(hd.addr(), 5 * d).unwrap();
    for (r, &t) in toks.iter().enumerate() {
        let want = if t < 0 { &img[(-1 - t) as usize * d..(-t) as usize * d] } else { &h0[r * d..(r + 1) * d] };
        assert_eq!(&gh[r * d..(r + 1) * d], want, "splice row {r}");
    }
    println!("embed_pos, shuffle, splice: bitwise");
}
