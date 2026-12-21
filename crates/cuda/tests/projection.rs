//! The projection overlay kernel (kernels/projection.cu) against an FP64 CPU projection: rows at scale 1
//! become y - B diag(s) B^T (y + y2) + 0 (y2 only read), rows at scale 0 keep their bits.

use quench6k_cuda::kernels::{project_rows, project_rows_seq};
use quench6k_cuda::{DeviceBuffer, Stream};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn upload<T: Copy>(s: &Stream, v: &[T]) -> DeviceBuffer {
    let b = DeviceBuffer::new(std::mem::size_of_val(v).max(16)).unwrap();
    s.upload(&b, v).unwrap();
    b
}

/// An orthonormal basis [d, r] (Gram-Schmidt in FP64), row-major.
fn basis(rng: &mut Rng, d: usize, r: usize) -> Vec<f64> {
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for _ in 0..r {
        let mut c: Vec<f64> = (0..d).map(|_| rng.next()).collect();
        for p in &cols {
            let dot: f64 = c.iter().zip(p).map(|(a, b)| a * b).sum();
            c.iter_mut().zip(p).for_each(|(a, b)| *a -= dot * b);
        }
        let n = c.iter().map(|x| x * x).sum::<f64>().sqrt();
        c.iter_mut().for_each(|x| *x /= n);
        cols.push(c);
    }
    (0..d).flat_map(|i| cols.iter().map(move |c| c[i])).collect()
}

/// How the kernel takes the rows' scales: segments, or per-row tables (row -> sequence -> scale).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Segs,
    Tables,
}

fn check(d: usize, r: usize, ld: usize, with_y2: bool, segs: &[(usize, f32)]) {
    check_mode(d, r, ld, with_y2, segs, Mode::Segs);
}

fn check_mode(d: usize, r: usize, ld: usize, with_y2: bool, segs: &[(usize, f32)], mode: Mode) {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(0x9e37_79b9 ^ (d * 31 + r) as u64);
    let t: usize = segs.iter().map(|g| g.0).sum();
    let b = basis(&mut rng, d, r);
    let st: Vec<f64> = (0..r).map(|j| 0.75 + 0.25 * j as f64).collect();
    // A writer's output with a large component in the basis, as a refusal direction has.
    let y: Vec<f32> = (0..t * ld).map(|i| (rng.next() * 3.0 + if i % ld < d { 5.0 * b[(i % ld) * r] } else { 0.0 }) as f32).collect();
    let y2: Vec<f32> = (0..t * ld).map(|_| rng.next() as f32).collect();
    let u: Vec<f32> = (0..r).flat_map(|j| (0..d).map(|i| (-st[j] * b[i * r + j]) as f32).collect::<Vec<_>>()).collect();
    let v: Vec<f32> = (0..r).flat_map(|j| (0..d).map(|i| b[i * r + j] as f32).collect::<Vec<_>>()).collect();
    let (dy, dy2, du, dv) = (upload(&s, &y), upload(&s, &y2), upload(&s, &u), upload(&s, &v));
    let scales: Vec<DeviceBuffer> = segs.iter().map(|g| upload(&s, &[g.1])).collect();
    let rows: Vec<(usize, u64)> = segs.iter().zip(&scales).map(|(g, b)| (g.0, b.addr())).collect();
    let dy2a = if with_y2 { dy2.addr() } else { 0 };
    match mode {
        Mode::Segs => project_rows(&s, dy.addr(), dy2a, ld, d, du.addr(), dv.addr(), r, &rows).unwrap(),
        Mode::Tables => {
            let row_seq: Vec<i32> = segs.iter().enumerate().flat_map(|(j, g)| std::iter::repeat_n(j as i32, g.0)).collect();
            let seq_scale: Vec<f32> = segs.iter().map(|g| g.1).collect();
            let (drs, dss) = (upload(&s, &row_seq), upload(&s, &seq_scale));
            project_rows_seq(&s, dy.addr(), dy2a, ld, d, t, du.addr(), dv.addr(), r, drs.addr(), dss.addr()).unwrap();
        }
    }
    let got: Vec<f32> = s.download(dy.addr(), t * ld).unwrap();
    assert_eq!(s.download::<f32>(dy2.addr(), t * ld).unwrap(), y2, "y2 is only read");
    let mut row = 0;
    for &(n, scale) in segs {
        for r0 in row..row + n {
            let yr = &y[r0 * ld..(r0 + 1) * ld];
            let gr = &got[r0 * ld..(r0 + 1) * ld];
            if scale == 0.0 {
                assert!(yr.iter().zip(gr).all(|(a, b)| a.to_bits() == b.to_bits()), "row {r0} at scale 0 changed");
                continue;
            }
            let sum: Vec<f64> = (0..d).map(|i| yr[i] as f64 + if with_y2 { y2[r0 * ld + i] as f64 } else { 0.0 }).collect();
            let mut want: Vec<f64> = yr[..d].iter().map(|&x| x as f64).collect();
            for j in 0..r {
                let dot: f64 = (0..d).map(|i| b[i * r + j] * sum[i]).sum();
                for i in 0..d {
                    want[i] -= scale as f64 * st[j] * dot * b[i * r + j];
                }
            }
            let norm = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
            let err = (0..d).map(|i| (gr[i] as f64 - want[i]).abs()).fold(0.0, f64::max);
            assert!(err <= 2e-6 * norm, "row {r0}: max error {err:.3e} (|y| {norm:.3e})");
            // The edited row has (1 - s_j) of its component along each basis vector.
            for j in 0..r {
                let before: f64 = (0..d).map(|i| b[i * r + j] * sum[i]).sum();
                let after: f64 = (0..d).map(|i| b[i * r + j] * (gr[i] as f64 + if with_y2 { y2[r0 * ld + i] as f64 } else { 0.0 })).sum();
                assert!((after - (1.0 - scale as f64 * st[j]) * before).abs() <= 1e-5 * norm, "row {r0}: component {j}");
            }
            assert!(gr[d..].iter().zip(&yr[d..]).all(|(a, b)| a.to_bits() == b.to_bits()), "row {r0}: columns past d changed");
        }
        row += n;
    }
}

#[test]
fn projection_rank3_two_writers_mixed_scales() {
    check(3072, 3, 3072, true, &[(3, 1.0), (1, 0.0), (5, 1.0), (2, 0.0)]);
}

#[test]
fn projection_one_writer_and_widths() {
    check(3072, 3, 3072, false, &[(64, 1.0)]);
    check(2048, 1, 2048, false, &[(4, 1.0), (4, 0.0)]);
    check(6144, 4, 6144, true, &[(2, 1.0)]);
    check(2560, 2, 2688, true, &[(3, 0.0), (3, 1.0)]);
}

/// Muse Glimmer's width (rank 1, one writer) in both modes; the per-row tables with mixed sequences.
#[test]
fn projection_muse_width_and_row_tables() {
    check(6656, 1, 6656, false, &[(2, 1.0), (1, 0.0)]);
    check_mode(6656, 1, 6656, false, &[(1, 1.0), (3, 0.0), (16, 1.0), (1, 0.0), (2, 1.0)], Mode::Tables);
    check_mode(3072, 3, 3072, true, &[(3, 0.0), (5, 1.0)], Mode::Tables);
}

#[test]
fn projection_rejects_bad_arguments() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let y = DeviceBuffer::zeroed(4 * 3072).unwrap();
    let sc = upload(&s, &[1.0f32]);
    // Unsupported width, rank 5, and ld below d.
    assert!(project_rows(&s, y.addr(), 0, 3000, 3000, y.addr(), y.addr(), 1, &[(1, sc.addr())]).is_err());
    assert!(project_rows(&s, y.addr(), 0, 3072, 3072, y.addr(), y.addr(), 5, &[(1, sc.addr())]).is_err());
    assert!(project_rows(&s, y.addr(), 0, 2048, 3072, y.addr(), y.addr(), 1, &[(1, sc.addr())]).is_err());
}
