//! Mistral 5 vision kernel tests against CPU implementations: per-image attention (FP64), the patch layout, the
//! 2x2 merge layout, RoPE pairs, the three-part split and the splice into the residual streams.

use quench6k_cuda::mistral5_vision::{self as v, HD, PK, PS, VD};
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
fn attention_matches_fp64_per_image() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    // Two images of 70 and 33 patches (not multiples of the tiles), attended separately.
    let sizes = [70usize, 33];
    let n: usize = sizes.iter().sum();
    let qkv: Vec<f32> = rng.vec(n * 3 * VD).iter().map(|x| x * 3.0).collect();
    let dq = upload(&s, &qkv);
    let out = zeroed(n * VD * 4);
    let mut r0 = 0;
    for &m in &sizes {
        v::attention(&s, dq.addr() + (r0 * 3 * VD * 4) as u64, m, out.addr() + (r0 * VD * 4) as u64).unwrap();
        r0 += m;
    }
    let got = s.download::<f32>(out.addr(), n * VD).unwrap();
    let mut r0 = 0;
    let mut worst = 0.0f64;
    for &m in &sizes {
        for q in r0..r0 + m {
            for h in 0..VD / HD {
                let qv = |d: usize| qkv[q * 3 * VD + h * HD + d] as f64;
                let lg: Vec<f64> = (r0..r0 + m)
                    .map(|k| (0..HD).map(|d| qv(d) * qkv[k * 3 * VD + VD + h * HD + d] as f64).sum::<f64>() / (HD as f64).sqrt())
                    .collect();
                let mx = lg.iter().cloned().fold(f64::MIN, f64::max);
                let w: Vec<f64> = lg.iter().map(|x| (x - mx).exp()).collect();
                let z: f64 = w.iter().sum();
                for d in 0..HD {
                    let want: f64 = (r0..r0 + m).zip(&w).map(|(k, wk)| wk * qkv[k * 3 * VD + 2 * VD + h * HD + d] as f64).sum::<f64>() / z;
                    let g = got[q * VD + h * HD + d] as f64;
                    worst = worst.max((g - want).abs());
                }
            }
        }
        r0 += m;
    }
    assert!(worst < 2e-5, "max abs error {worst:e}");
}

#[test]
fn layouts_split_and_splice() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // Patches: [gh * gw, ldo], column c * 196 + ky * 14 + kx, zero past 588.
    let (gh, gw, ldo) = (2usize, 4usize, 608usize);
    let img = rng.vec(3 * gh * PS * gw * PS);
    let di = upload(&s, &img);
    let dp = zeroed(gh * gw * ldo * 4);
    v::patchify(&s, di.addr(), gh, gw, dp.addr(), ldo).unwrap();
    let p = s.download::<f32>(dp.addr(), gh * gw * ldo).unwrap();
    for r in 0..gh * gw {
        for c in 0..ldo {
            let want = if c < PK {
                let (ch, ky, kx) = (c / (PS * PS), (c / PS) % PS, c % PS);
                img[(ch * gh * PS + (r / gw) * PS + ky) * gw * PS + (r % gw) * PS + kx]
            } else {
                0.0
            };
            assert_eq!(p[r * ldo + c], want, "patch {r} col {c}");
        }
    }

    // 2x2 merge: out[a * (gw / 2) + b, d * 4 + 2 i + j] = x[(2 a + i) * gw + 2 b + j, d].
    let x = rng.vec(gh * gw * VD);
    let dx = upload(&s, &x);
    let dm = zeroed(gh * gw * VD * 4);
    v::merge(&s, dx.addr(), gh, gw, dm.addr()).unwrap();
    let m = s.download::<f32>(dm.addr(), gh * gw * VD).unwrap();
    for a in 0..gh / 2 {
        for b in 0..gw / 2 {
            for d in 0..VD {
                for i in 0..2 {
                    for j in 0..2 {
                        assert_eq!(m[(a * (gw / 2) + b) * 4 * VD + d * 4 + 2 * i + j], x[((2 * a + i) * gw + 2 * b + j) * VD + d]);
                    }
                }
            }
        }
    }

    // RoPE: pair i of every head of q and k turned by (cos, sin)[t, i]; v untouched.
    let rows = 3;
    let qkv = rng.vec(rows * 3 * VD);
    let cs = rng.vec(rows * HD / 2);
    let sn = rng.vec(rows * HD / 2);
    let (dq, dc, ds) = (upload(&s, &qkv), upload(&s, &cs), upload(&s, &sn));
    v::rope(&s, dq.addr(), rows, dc.addr(), ds.addr()).unwrap();
    let r = s.download::<f32>(dq.addr(), rows * 3 * VD).unwrap();
    for t in 0..rows {
        for c in 0..3 * VD {
            let want = if c >= 2 * VD {
                qkv[t * 3 * VD + c]
            } else {
                let i = (c % HD) / 2;
                let (co, si) = (cs[t * HD / 2 + i], sn[t * HD / 2 + i]);
                let (re, im) = (qkv[t * 3 * VD + c / 2 * 2], qkv[t * 3 * VD + c / 2 * 2 + 1]);
                if c % 2 == 0 { re * co - im * si } else { re * si + im * co }
            };
            // The device contracts to fused multiply-adds: within an ulp or two.
            assert!((r[t * 3 * VD + c] - want).abs() <= 1e-6, "row {t} col {c}: {} vs {want}", r[t * 3 * VD + c]);
        }
    }

    // Three-part split: hi + mid + lo == x for normal values.
    let xs: Vec<f32> = rng.vec(4096).iter().map(|v| v * 1e3).collect();
    let dxs = upload(&s, &xs);
    let (hi, mid, lo) = (zeroed(4096 * 2), zeroed(4096 * 2), zeroed(4096 * 2));
    v::split(&s, dxs.addr(), 4096, 1, 4096, hi.addr(), mid.addr(), lo.addr(), 4096).unwrap();
    let bf = |b: &DeviceBuffer| -> Vec<f32> { s.download::<u16>(b.addr(), 4096).unwrap().iter().map(|&u| f32::from_bits((u as u32) << 16)).collect() };
    let (h, md, l) = (bf(&hi), bf(&mid), bf(&lo));
    for k in 0..4096 {
        assert_eq!(h[k] as f64 + md[k] as f64 + l[k] as f64, xs[k] as f64, "value {k}");
    }

    // Splice: tokens with a row index get that embedding row in all three streams; the others keep theirs.
    let (t, d) = (5usize, 3072usize);
    let streams = rng.vec(t * 3 * d);
    let emb = rng.vec(2 * d);
    let idx = [-1i32, 1, -1, 0, -1];
    let (dst, de, dr) = (upload(&s, &streams), upload(&s, &emb), upload(&s, &idx));
    v::splice(&s, dst.addr(), t, d, dr.addr(), de.addr()).unwrap();
    let got = s.download::<f32>(dst.addr(), t * 3 * d).unwrap();
    for (i, &r) in idx.iter().enumerate() {
        for c in 0..3 * d {
            let want = if r < 0 { streams[i * 3 * d + c] } else { emb[r as usize * d + c % d] };
            assert_eq!(got[i * 3 * d + c], want, "token {i} col {c}");
        }
    }
}
