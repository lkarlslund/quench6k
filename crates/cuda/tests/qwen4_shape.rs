//! Qwen kernels at Qwen4-35B-A3B's shape (256 experts, 8 per token, 16 query heads, 32 GDN value heads):
//! the code paths only that shape takes. Every test of this binary sets the shape, so they may run
//! concurrently; the Flash-Next shape is covered by `kernels.rs`.

mod common;
use common::finite_max;

use quench6k_cuda::kernels::QwenShape;
use quench6k_cuda::{DeviceBuffer, Stream, kernels, variants};

const E: usize = 256;
const TOPK: usize = 8;
const QH: usize = 16;
const KVH: usize = 2;
const HD: usize = 256;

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
    let b = DeviceBuffer::new(std::mem::size_of_val(v)).unwrap();
    s.upload(&b, v).unwrap();
    b
}

fn setup() -> Stream {
    quench6k_cuda::set_device(0).unwrap();
    kernels::set_qwen_shape(QwenShape::Qwen4A3B).unwrap();
    Stream::new().unwrap()
}

/// The small-batch router (one block for routing and grouping, fewer experts than threads) chooses
/// exactly what the general router chooses, with the same weights, and groups the pairs consistently.
#[test]
fn route_small_matches_route() {
    let s = setup();
    let mut rng = Rng(0x5eed_0256);
    let ld = 300;
    for t in [1usize, 3, 8, 13, 16] {
        let logits: Vec<f32> = rng.vec(t * ld).iter().map(|v| 4.0 * v).collect();
        let dl = upload(&s, &logits);
        let alloc = |n: usize| DeviceBuffer::zeroed(n * 4).unwrap();
        let (ti, tw) = (alloc(t * TOPK), alloc(t * TOPK));
        kernels::moe_route(&s, dl.addr(), ld, t, ti.addr(), tw.addr()).unwrap();
        let (ti2, tw2, offsets, pair_row, row_token, active, num_active) = (
            alloc(t * TOPK),
            alloc(t * TOPK),
            alloc(E + 1),
            alloc(t * TOPK),
            alloc(16 * TOPK),
            alloc(512),
            alloc(1),
        );
        kernels::moe_route_small(
            &s,
            dl.addr(),
            ld,
            t,
            ti2.addr(),
            tw2.addr(),
            offsets.addr(),
            pair_row.addr(),
            row_token.addr(),
            active.addr(),
            num_active.addr(),
        )
        .unwrap();
        let top_i: Vec<i32> = s.download(ti.addr(), t * TOPK).unwrap();
        let top_w: Vec<u32> = s.download(tw.addr(), t * TOPK).unwrap();
        assert_eq!(top_i, s.download::<i32>(ti2.addr(), t * TOPK).unwrap(), "T={t}: experts");
        assert_eq!(top_w, s.download::<u32>(tw2.addr(), t * TOPK).unwrap(), "T={t}: weights");
        // The CPU's choice: the TOPK largest logits of each row (the softmax is monotone).
        for r in 0..t {
            let row = &logits[r * ld..r * ld + E];
            let mut idx: Vec<usize> = (0..E).collect();
            idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
            let want: Vec<i32> = idx[..TOPK].iter().map(|&i| i as i32).collect();
            assert_eq!(&top_i[r * TOPK..(r + 1) * TOPK], &want[..], "T={t} row {r}");
        }
        // Grouping: offsets are the per-expert counts' prefix sums, the active list the used experts in
        // order, and every pair's row lies in its expert's range and maps back to its token.
        let offs: Vec<i32> = s.download(offsets.addr(), E + 1).unwrap();
        let mut counts = vec![0i32; E];
        top_i.iter().for_each(|&e| counts[e as usize] += 1);
        let mut acc = 0;
        for e in 0..E {
            assert_eq!(offs[e], acc, "T={t}: offset of expert {e}");
            acc += counts[e];
        }
        assert_eq!(offs[E], acc);
        let used: Vec<i32> = (0..E as i32).filter(|&e| counts[e as usize] > 0).collect();
        let n_active = s.download::<i32>(num_active.addr(), 1).unwrap()[0] as usize;
        assert_eq!(n_active, used.len());
        assert_eq!(s.download::<i32>(active.addr(), n_active).unwrap(), used);
        let rows: Vec<i32> = s.download(pair_row.addr(), t * TOPK).unwrap();
        let tokens: Vec<i32> = s.download(row_token.addr(), t * TOPK).unwrap();
        for (p, &row) in rows.iter().enumerate() {
            let e = top_i[p] as usize;
            assert!(row >= offs[e] && row < offs[e + 1], "T={t}: pair {p} row {row}");
            assert_eq!(tokens[row as usize], (p / TOPK) as i32);
        }
    }
}

/// The chunked GDN recurrences (CUDA cores and tensor cores) match the token-sequential kernel with 32
/// value heads, two per key head.
#[test]
fn gdn_chunked_matches_sequential() {
    let s = setup();
    let mut rng = Rng(0x6d6e_0032_abcd);
    const KH: usize = 16;
    const VH: usize = 32;
    const DK: usize = 128;
    const C: usize = 2 * KH * DK + VH * DK;
    for &t in &[64usize, 100, 333] {
        let mut qkv = rng.vec(t * C);
        for r in 0..t {
            for h in 0..2 * KH {
                let row = &mut qkv[r * C + h * DK..r * C + (h + 1) * DK];
                let n = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                let sc = if h < KH { 1.0 / (n * (DK as f32).sqrt()) } else { 1.0 / n };
                row.iter_mut().for_each(|v| *v *= sc);
            }
        }
        let beta: Vec<f32> = (0..t * VH).map(|_| 0.5 + 0.49 * rng.next()).collect();
        let g: Vec<f32> = (0..t * VH).map(|_| -0.3 * (1.0 + rng.next())).collect();
        let state0: Vec<f32> = rng.vec(VH * DK * DK).iter().map(|v| v * 0.3).collect();
        let (dq, db, dg) = (upload(&s, &qkv), upload(&s, &beta), upload(&s, &g));
        let run = |mode: u8| -> (Vec<f32>, Vec<f32>) {
            let st = upload(&s, &state0);
            let out = DeviceBuffer::new(t * VH * DK * 4).unwrap();
            let scratch = DeviceBuffer::new(
                kernels::gdn_chunk_scratch_floats(t).max(kernels::gdn_tc_scratch_floats(t)) * 4,
            )
            .unwrap();
            if mode == 2 {
                kernels::gdn_chunked_tc(&s, dq.addr(), db.addr(), dg.addr(), st.addr(), out.addr(), t, scratch.addr())
                    .unwrap();
            } else {
                let sc = if mode == 0 { 0 } else { scratch.addr() };
                kernels::gdn_recurrent(&s, dq.addr(), db.addr(), dg.addr(), st.addr(), out.addr(), t, sc).unwrap();
            }
            (
                s.download(out.addr(), t * VH * DK).unwrap(),
                s.download(st.addr(), VH * DK * DK).unwrap(),
            )
        };
        let (o0, s0) = run(0);
        let err = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            let scale = a.iter().map(|v| v.abs()).fold(0f32, finite_max).max(1e-6);
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, finite_max) / scale
        };
        for mode in [1, 2] {
            let (o, st) = run(mode);
            let (eo, es) = (err(&o0, &o), err(&s0, &st));
            println!("T={t} mode {mode}: output error {eo:.2e}, state error {es:.2e}");
            assert!(eo < 1e-4 && es < 1e-4, "T={t} mode {mode}: output {eo}, state {es}");
        }
        // The tensor-core state walk gives the same bits with every column slab count.
        variants::set("gdn.slabs", 3);
        let three = run(2);
        for slabs in [4, 5, 6] {
            variants::set("gdn.slabs", slabs);
            assert!(run(2) == three, "T={t}: {slabs} state slabs change the tensor-core GDN's bits");
        }
        variants::clear();
    }
}

/// Attention with 8 query heads per KV head: the FP8 key-split kernel that stages raw codes gives the
/// BF16-staging kernel's bits, and the prefill kernels (multi-query, and single-query with
/// QUENCH6K_ATT_SINGLE) agree with the key-split result to BF16 accuracy.
#[test]
fn attention_paths_agree() {
    let s = setup();
    let mut rng = Rng(0xa77e_0016);
    let ld = QH * 2 * HD + 2 * KVH * HD; // per token: q and gate per head, then K, then V
    let ctx = 1200; // dense: fewer complete groups than the selection keeps
    let t = 4;
    let proj = rng.vec(ctx * ld);
    let dproj = upload(&s, &proj);
    let norm: Vec<u16> = vec![0; HD]; // (1 + w) norms with w = 0
    let dnorm = upload(&s, &norm);
    let pos3: Vec<i32> = (0..ctx as i32).flat_map(|p| [p, p, p]).collect();
    let dpos = upload(&s, &pos3);
    let zero = upload(&s, &[0i32]);
    let start = upload(&s, &[(ctx - t) as i32]);
    let sel = DeviceBuffer::zeroed(t * 512 * 4).unwrap();
    let q = DeviceBuffer::new(ctx * QH * HD * 4).unwrap();
    for fp8 in [true, false] {
        let row = if fp8 { HD + 16 } else { 2 * HD };
        let kc = DeviceBuffer::zeroed(ctx * KVH * row).unwrap();
        let vc = DeviceBuffer::zeroed(ctx * KVH * row).unwrap();
        kernels::qsa_qkv_prep(
            &s,
            dproj.addr(),
            dproj.addr() + (QH * 2 * HD * 4) as u64,
            ld,
            dnorm.addr(),
            dnorm.addr(),
            q.addr(),
            kc.addr(),
            vc.addr(),
            dpos.addr(),
            zero.addr(),
            ctx,
            fp8,
        )
        .unwrap();
        // The last t positions' queries and gates.
        let (qt, qgt) = (
            q.addr() + ((ctx - t) * QH * HD * 4) as u64,
            dproj.addr() + ((ctx - t) * ld * 4) as u64,
        );
        let out_bits = |out: &DeviceBuffer| s.download::<u16>(out.addr(), t * QH * HD).unwrap();
        let split = |raw8: i32| {
            variants::set("qsa.raw8", raw8);
            let part = DeviceBuffer::new(kernels::qsa_split_floats(t) * 4).unwrap();
            let out = DeviceBuffer::new(t * QH * HD * 2).unwrap();
            kernels::qsa_attention_split(
                &s, qt, qgt, ld, kc.addr(), vc.addr(), sel.addr(), start.addr(), t, fp8, part.addr(), out.addr(),
            )
            .unwrap();
            out_bits(&out)
        };
        let base = split(0);
        if fp8 {
            assert_eq!(split(1), base, "raw FP8 staging changes the key-split attention's bits");
        }
        variants::clear();
        let prefill = |single: bool| {
            // The launcher reads QUENCH6K_ATT_SINGLE at each launch.
            unsafe {
                if single {
                    std::env::set_var("QUENCH6K_ATT_SINGLE", "1");
                } else {
                    std::env::remove_var("QUENCH6K_ATT_SINGLE");
                }
            }
            let out = DeviceBuffer::new(t * QH * HD * 2).unwrap();
            kernels::qsa_attention(&s, qt, qgt, ld, kc.addr(), vc.addr(), sel.addr(), start.addr(), t, fp8, out.addr())
                .unwrap();
            out_bits(&out)
        };
        let f = |b: u16| f32::from_bits((b as u32) << 16);
        for (name, got) in [("multi-query", prefill(false)), ("single-query", prefill(true))] {
            let (mut max_err, mut max_ref) = (0f32, 0f32);
            for (&a, &b) in got.iter().zip(&base) {
                max_err = finite_max(max_err, (f(a) - f(b)).abs());
                max_ref = finite_max(max_ref, f(b).abs());
            }
            println!("fp8 {fp8} {name}: max |err| {max_err:.3e} of max |out| {max_ref:.3e}");
            assert!(max_err <= 0.02 * max_ref, "fp8 {fp8} {name}: {max_err} vs {max_ref}");
        }
        unsafe { std::env::remove_var("QUENCH6K_ATT_SINGLE") };
    }
}
