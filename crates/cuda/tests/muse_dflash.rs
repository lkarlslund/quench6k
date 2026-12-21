//! Kernels of Muse Glimmer's speculative decoding on the GPU (ignored by default; needs the GPU):
//! `cargo test --release -p quench6k-cuda --test muse_dflash -- --ignored --nocapture --test-threads=1`.
//!
//! - The verification attention (`attn_verify`: rows of a sequence sharing key tiles) bitwise against the decode
//!   attention (`attn_decode`: a row per CTA), on linear caches and rings, at group boundaries, for chunks of 2 and
//!   4 rows and with several sequences in a step.
//! - The drafter's BF16 GEMV against FP64.

use quench6k_cuda::bf16;
use quench6k_cuda::muse::reference::Rng;
use quench6k_cuda::muse::*;
use quench6k_cuda::muse_dflash as dk;
use quench6k_cuda::{DeviceBuffer, Stream};

fn up<T: Copy>(s: &Stream, v: &[T]) -> DeviceBuffer {
    let b = DeviceBuffer::new(std::mem::size_of_val(v).max(256)).unwrap();
    s.upload(&b, v).unwrap();
    b
}

fn zeros(bytes: usize) -> DeviceBuffer {
    DeviceBuffer::zeroed(bytes.max(256)).unwrap()
}

#[test]
#[ignore]
fn attn_verify_bitwise() {
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(31);
    let t = 4224;
    let qkvg = rng.vec(t * QKVG, -2.0, 2.0);
    let qb = up(&s, &qkvg);
    // Steps whose rows are checked (16 rows each): the start, across the group boundaries at 1024 and 2048, past
    // the window, the end.
    let checked = [0usize, 1016, 2040, 2048, 3072 - 8, 4208];
    for &(window, ring) in &[(0usize, 0usize), (2048, 0), (2048, 2128)] {
        let slots = if ring > 0 { ring } else { t };
        let cache = zeros(slots * KV_ROW * 2);
        let q = zeros(t * QW * 2);
        let tab = zeros(16 * ROPE_HALF * 8);
        let caches = up(&s, &[cache.addr(), cache.addr()]);
        let (mut n, mut at) = (0, 0);
        while at < t {
            let c = 16.min(t - at);
            let row = |r: usize| qb.addr() + (r * QKVG * 4) as u64;
            rope_table(&s, at, c, 5e5, tab.addr()).unwrap();
            attn_prep(&s, row(at), QKVG, c, at, tab.addr(), 1e-5, 3.87, q.addr() + (at * QW * 2) as u64, cache.addr(), ring).unwrap();
            if checked.contains(&at) {
                // The step's rows as one sequence, and as two (5 rows, then the rest; the same cache).
                for split in [0usize, 5] {
                    let pos: Vec<i32> = (at..at + c).map(|p| p as i32).collect();
                    let seq: Vec<i32> = (0..c).map(|i| (split > 0 && i >= split) as i32).collect();
                    let (rp, rs) = (up(&s, &pos), up(&s, &seq));
                    let map = RowMap { rpos: rp.addr(), rseq: rs.addr(), caches: caches.addr(), ring, ..Default::default() };
                    let gmax = attn_groups(window, at + c);
                    let part = zeros(attn_part_bytes(c, gmax));
                    let qs = q.addr() + (at * QW * 2) as u64;
                    let gate = row(at) + (GCOL * 4) as u64;
                    let out = zeros(c * QW * 2);
                    attn_decode(&s, qs, gate, QKVG, c, &map, window, gmax, part.addr(), out.addr()).unwrap();
                    let want: Vec<u16> = s.download::<u16>(out.addr(), c * QW).unwrap();
                    for rpc in [2usize, 4] {
                        let out = zeros(c * QW * 2);
                        attn_verify(&s, qs, gate, QKVG, c, &map, window, gmax, rpc, part.addr(), out.addr()).unwrap();
                        let got: Vec<u16> = s.download::<u16>(out.addr(), c * QW).unwrap();
                        for r in 0..c {
                            assert!(
                                got[r * QW..(r + 1) * QW] == want[r * QW..(r + 1) * QW],
                                "window {window} ring {ring}: position {} (sequences split at {split}, {rpc} rows per CTA) differs",
                                at + r
                            );
                        }
                        n += c;
                    }
                }
            }
            at += c;
        }
        eprintln!("attn_verify window {window} ring {ring}: {n} rows identical to attn_decode");
    }
}

#[test]
#[ignore]
fn bf16_gemv_vs_f64() {
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(37);
    for &(n, k) in &[(1664usize, 6656usize), (256, 6656), (100, 384)] {
        let w: Vec<u16> = rng.vec(n * k, -1.0, 1.0).into_iter().map(bf16::from_f32).collect();
        let wd = up(&s, &w);
        for &m in &[1usize, 5, 16, 37] {
            let ldx = k + 8;
            let x: Vec<u16> = rng.vec(m * ldx, -2.0, 2.0).into_iter().map(bf16::from_f32).collect();
            let xd = up(&s, &x);
            let ldy = n + 4;
            let y = zeros(m * ldy * 4);
            dk::bf16_gemv(&s, xd.addr(), ldx, wd.addr(), y.addr(), ldy, m, n, k).unwrap();
            let got: Vec<f32> = s.download::<f32>(y.addr(), m * ldy).unwrap();
            let mut worst = 0f64;
            let mut scale = 0f64;
            for r in 0..m {
                for c in 0..n {
                    let want: f64 = (0..k).map(|i| bf16::to_f32(x[r * ldx + i]) as f64 * bf16::to_f32(w[c * k + i]) as f64).sum();
                    worst = worst.max((got[r * ldy + c] as f64 - want).abs());
                    scale = scale.max(want.abs());
                }
            }
            let rel = worst / scale;
            eprintln!("bf16_gemv m {m} n {n} k {k}: max |err| / max |y| = {rel:.2e}");
            assert!(rel < 1e-5, "m {m} n {n} k {k}: {rel}");
        }
    }
}
