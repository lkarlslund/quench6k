//! Isolate the process-wide gemv.rows override from other kernel tests.
use quench6k_cuda::{
    DeviceBuffer, Stream,
    kernels::{self, WeightFormat::Bf16},
    variants,
};

#[test]
fn four_rows_per_warp_write_every_valid_column() {
    quench6k_cuda::set_device(0).unwrap();
    let s = Stream::new().unwrap();
    variants::set("gemv.rows", 4);
    let k = 1024;
    for n in 5..=8 {
        for (m, grouped, splits) in [(1, false, 1), (4, false, 2), (4, true, 1), (11, true, 1)] {
            let ones = |count| {
                let b = DeviceBuffer::new(count * 2).unwrap();
                s.upload(&b, &vec![0x3f80u16; count]).unwrap();
                b
            };
            let (x, w) = (ones(m * k), ones(n * k));
            let ldy = n + 4;
            let y = DeviceBuffer::zeroed(m * ldy * 4).unwrap();
            let partial = DeviceBuffer::zeroed(splits * m * n * 4).unwrap();
            if grouped {
                kernels::gemv_grouped(
                    &s,
                    m,
                    8,
                    4,
                    x.addr(),
                    k,
                    Bf16,
                    w.addr(),
                    0,
                    y.addr(),
                    ldy,
                    n,
                    k,
                )
                .unwrap();
            } else {
                kernels::gemv(
                    &s,
                    m,
                    x.addr(),
                    k,
                    Bf16,
                    w.addr(),
                    0,
                    y.addr(),
                    ldy,
                    partial.addr(),
                    n,
                    k,
                    splits,
                    1.0,
                    false,
                )
                .unwrap();
            }
            let out = s.download::<f32>(y.addr(), m * ldy).unwrap();
            for row in out.chunks_exact(ldy) {
                assert_eq!(
                    &row[..n],
                    vec![k as f32; n],
                    "m={m} n={n} grouped={grouped}"
                );
                assert_eq!(&row[n..], &[0.0; 4]);
            }
        }
    }
}
