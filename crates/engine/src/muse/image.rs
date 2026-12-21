//! Image preprocessing for the Muse Glimmer vision tower, bit for bit as the reference server's processor does it
//! (the release's image processor on its torchvision backend, on the CPU):
//!
//! 1. RGB (images with alpha blended over white, as [`crate::mistral5::image::to_rgb`]);
//! 2. the patch grid: whole 28 px cells (patch 14 x merge 2) closest to the image's aspect ratio with at most
//!    `max_image_tokens` (4096) cells, small images scaled up ([`grid`]);
//! 3. an antialiased Lanczos (a = 3) resize of the 8-bit image to the grid: torchvision's native uint8 kernel,
//!    reimplemented in its integer arithmetic (horizontal pass, then vertical, each skipped when its size is
//!    unchanged; filter weights normalized in f64, then scaled to int16 with the largest precision that fits,
//!    rounded half away from zero; a pass's sum starts at half an output unit and is shifted and clamped to
//!    0..255; [`resize_lanczos`]);
//! 4. (x - 127.5) / 127.5 in FP32, rounded to BF16 (the tower's input dtype);
//! 5. patches of 14 x 14 in row-major grid order, each flattened (temporal 2, channel 3, y 14, x 14) with the
//!    image as both temporal frames: 1176 values per patch.
//!
//! The configuration names PIL's LANCZOS; PIL's own resize rounds its 22-bit weights differently and differs
//! by one 8-bit level in a few pixels, so the torchvision arithmetic is the one followed here.

use anyhow::{Context, Result, ensure};

pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
/// One image token covers a cell of 28 x 28 px (2 x 2 patches).
pub const CELL: usize = PATCH * MERGE;
pub const TEMPORAL: usize = 2;
/// Values per patch: temporal 2 x RGB x 14 x 14.
pub const PATCH_VALUES: usize = TEMPORAL * 3 * PATCH * PATCH;
/// The processor's `max_image_tokens`.
pub const MAX_TOKENS: usize = 4096;

/// The grid in cells (rows, cols) for an image of `height` x `width` px: the integer grid closest in aspect
/// ratio to the image among floor / ceil of the ideal (scaled down to `max_tokens` cells when larger), with
/// at most `max_tokens` cells. Ties keep the first of (floor, floor), (floor, ceil), (ceil, floor), (ceil, ceil).
pub fn grid(height: usize, width: usize, max_tokens: usize) -> (usize, usize) {
    let (h, w) = (height as f64, width as f64);
    let c = CELL as f64;
    let (mut ih, mut iw) = (h / c, w / c);
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).powf(0.5);
        iw = ih * ratio;
    }
    let mut cands: Vec<(usize, usize)> = Vec::with_capacity(4);
    for a in [ih.floor(), ih.ceil()] {
        for b in [iw.floor(), iw.ceil()] {
            let (a, b) = (a as usize, b as usize);
            if a >= 1 && b >= 1 && a * b <= max_tokens && !cands.contains(&(a, b)) {
                cands.push((a, b));
            }
        }
    }
    if cands.is_empty() {
        // Python's round (half to even).
        cands.push(((ih.round_ties_even() as usize).max(1), (iw.round_ties_even() as usize).max(1)));
    }
    let target = h / w;
    let mut best = cands[0];
    for &cand in &cands[1..] {
        if (cand.0 as f64 / cand.1 as f64 - target).abs() < (best.0 as f64 / best.1 as f64 - target).abs() {
            best = cand;
        }
    }
    best
}

/// A preprocessed image: BF16 patches [gh * gw, 1176] of a grid of gh x gw patches (row-major).
#[derive(Clone, Debug)]
pub struct Pixels {
    pub gh: usize,
    pub gw: usize,
    pub data: Vec<u16>,
}

impl Pixels {
    pub fn patches(&self) -> usize {
        self.gh * self.gw
    }
    /// Image tokens (2 x 2 patches each).
    pub fn tokens(&self) -> usize {
        self.patches() / (MERGE * MERGE)
    }

    /// From patches given as FP32 [gh * gw, 1176] (e.g. the reference's `pixel_values.npy`); every value must be
    /// a BF16 number.
    pub fn from_f32(gh: usize, gw: usize, v: &[f32]) -> Result<Self> {
        ensure!(gh > 0 && gw > 0 && gh.is_multiple_of(MERGE) && gw.is_multiple_of(MERGE), "grid {gh} x {gw}: not whole cells");
        ensure!(v.len() == gh * gw * PATCH_VALUES, "{} values for a grid of {gh} x {gw} patches", v.len());
        let data: Vec<u16> = v.iter().map(|&x| (x.to_bits() >> 16) as u16).collect();
        ensure!(v.iter().all(|x| x.to_bits() & 0xffff == 0), "pixel values that are not BF16 numbers");
        Ok(Self { gh, gw, data })
    }

    pub fn to_f32(&self) -> Vec<f32> {
        self.data.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
    }
}

/// Decodes an encoded image (PNG, JPEG, WebP, GIF, BMP) to interleaved RGB8: (width, height, pixels).
pub fn decode_rgb(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let img = image::load_from_memory(bytes).context("decoding the image")?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    ensure!(w > 0 && h > 0, "empty image");
    Ok((w, h, crate::mistral5::image::to_rgb(&img)))
}

/// [`decode_rgb`] and [`preprocess_rgb8`]; refuses images above `max_pixels` (from the header, before decoding).
pub fn preprocess(bytes: &[u8], max_pixels: usize) -> Result<Pixels> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().context("reading the image")?;
    let (w, h) = reader.into_dimensions().context("reading the image size")?;
    ensure!(w > 0 && h > 0, "empty image");
    ensure!((w as usize) * (h as usize) <= max_pixels, "image of {w} x {h} pixels exceeds the limit of {max_pixels} pixels");
    let (w, h, rgb) = decode_rgb(bytes)?;
    Ok(preprocess_rgb8(w, h, &rgb, MAX_TOKENS))
}

/// Interleaved RGB8 [h, w, 3] -> patches.
pub fn preprocess_rgb8(w: usize, h: usize, rgb: &[u8], max_tokens: usize) -> Pixels {
    assert_eq!(rgb.len(), w * h * 3);
    let (ch, cw) = grid(h, w, max_tokens);
    let (dh, dw) = (ch * CELL, cw * CELL);
    let mut planes: Vec<Vec<u8>> = (0..3).map(|c| (0..w * h).map(|p| rgb[p * 3 + c]).collect()).collect();
    for p in planes.iter_mut() {
        *p = resize_lanczos(p, h, w, dh, dw);
    }
    // (x - 127.5) / 127.5 for the 256 levels.
    let lut: Vec<u16> = (0..256).map(|v| quench6k_cuda::bf16::from_f32((v as f32 - 127.5f32) / 127.5f32)).collect();
    let (gh, gw) = (dh / PATCH, dw / PATCH);
    let mut data = vec![0u16; gh * gw * PATCH_VALUES];
    let frame = 3 * PATCH * PATCH;
    for py in 0..gh {
        for px in 0..gw {
            let o = &mut data[(py * gw + px) * PATCH_VALUES..(py * gw + px + 1) * PATCH_VALUES];
            for c in 0..3 {
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let v = lut[planes[c][(py * PATCH + y) * dw + px * PATCH + x] as usize];
                        let i = (c * PATCH + y) * PATCH + x;
                        o[i] = v;
                        o[frame + i] = v;
                    }
                }
            }
        }
    }
    Pixels { gh, gw, data }
}

/// Lanczos (a = 3) filter: sinc(x) sinc(x / 3) on [-3, 3).
fn lanczos(x: f64) -> f64 {
    let sinc = |v: f64| {
        if v == 0.0 {
            1.0
        } else {
            let v = v * std::f64::consts::PI;
            v.sin() / v
        }
    };
    if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

/// Integer weights of one resize pass: per output, the first input and the int16 weights; and their precision
/// (bits).
fn pass_weights(insz: usize, outsz: usize) -> (Vec<(usize, Vec<i32>)>, u32) {
    let scale = insz as f64 / outsz as f64;
    let (support, invscale) = if scale >= 1.0 { (3.0 * scale, 1.0 / scale) } else { (3.0, 1.0) };
    let mut out = Vec::with_capacity(outsz);
    let mut wmax = 0.0f64;
    for i in 0..outsz {
        let center = scale * (i as f64 + 0.5);
        // Truncations toward zero, as C casts.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(insz as i64);
        let n = (xmax - xmin as i64).max(0) as usize;
        let mut ws: Vec<f64> = (0..n).map(|j| lanczos(((j + xmin) as f64 - center + 0.5) * invscale)).collect();
        let total: f64 = ws.iter().fold(0.0, |a, &w| a + w);
        if total != 0.0 {
            for w in ws.iter_mut() {
                *w /= total;
                wmax = wmax.max(*w);
            }
        }
        out.push((xmin, ws));
    }
    let mut prec = 0u32;
    while prec < 22 {
        if (0.5 + wmax * (1u64 << (prec + 1)) as f64) as i64 >= 1 << 15 {
            break;
        }
        prec += 1;
    }
    let f = (1u64 << prec) as f64;
    let iw = out
        .into_iter()
        .map(|(xmin, ws)| {
            let q = ws.iter().map(|&w| {
                let v = w * f;
                (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32
            });
            (xmin, q.collect())
        })
        .collect();
    (iw, prec)
}

/// One plane [h, w] of 8-bit values resized to [dh, dw] (see the module documentation).
pub fn resize_lanczos(src: &[u8], h: usize, w: usize, dh: usize, dw: usize) -> Vec<u8> {
    assert_eq!(src.len(), h * w);
    let mut cur = src.to_vec();
    let run = |acc: i64, prec: u32| (acc >> prec).clamp(0, 255) as u8;
    if dw != w {
        let (ws, prec) = pass_weights(w, dw);
        let mut out = vec![0u8; h * dw];
        for y in 0..h {
            let row = &cur[y * w..(y + 1) * w];
            for (x, (x0, k)) in ws.iter().enumerate() {
                let mut acc = 1i64 << (prec - 1);
                for (j, &c) in k.iter().enumerate() {
                    acc += c as i64 * row[x0 + j] as i64;
                }
                out[y * dw + x] = run(acc, prec);
            }
        }
        cur = out;
    }
    if dh != h {
        let (ws, prec) = pass_weights(h, dh);
        let mut out = vec![0u8; dh * dw];
        for (y, (y0, k)) in ws.iter().enumerate() {
            for x in 0..dw {
                let mut acc = 1i64 << (prec - 1);
                for (j, &c) in k.iter().enumerate() {
                    acc += c as i64 * cur[(y0 + j) * dw + x] as i64;
                }
                out[y * dw + x] = run(acc, prec);
            }
        }
        cur = out;
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids() {
        // (height, width) -> cells (rows, cols), worked out by hand from the rule.
        assert_eq!(grid(480, 640, MAX_TOKENS), (17, 23)); // 17.14 x 22.86: ratio 0.7391 vs 0.75
        assert_eq!(grid(120, 180, MAX_TOKENS), (4, 6));
        assert_eq!(grid(1036, 1540, MAX_TOKENS), (37, 55));
        assert_eq!(grid(2400, 700, MAX_TOKENS), (86, 25)); // 85.71 x 25: ceil rows
        assert_eq!(grid(10, 10, MAX_TOKENS), (1, 1));
        // Above the cap: 4000 x 4000 -> 64 x 64.
        assert_eq!(grid(4000, 4000, MAX_TOKENS), (64, 64));
        let (r, c) = grid(1000, 9000, MAX_TOKENS);
        assert!(r * c <= MAX_TOKENS && r >= 1);
    }

    #[test]
    fn resize_identity_and_constant() {
        let src: Vec<u8> = (0..12 * 9).map(|i| (i * 7 % 256) as u8).collect();
        assert_eq!(resize_lanczos(&src, 12, 9, 12, 9), src);
        // A constant plane stays constant either way (the weights of a pass sum to about 2^prec).
        let flat = vec![200u8; 30 * 20];
        assert!(resize_lanczos(&flat, 30, 20, 56, 28).iter().all(|&v| v == 200));
        assert!(resize_lanczos(&flat, 30, 20, 14, 14).iter().all(|&v| v == 200));
    }

    #[test]
    fn weight_precision() {
        // Downscale by 2: 12 taps, the largest weight about 0.26 -> 2^16 * 0.26 > 2^15 at precision 16.
        let (ws, prec) = pass_weights(100, 50);
        assert!(prec <= 22 && prec >= 14);
        for (_, k) in &ws {
            let s: i32 = k.iter().sum();
            assert!((s - (1 << prec)).abs() <= k.len() as i32, "weights sum {s} at precision {prec}");
        }
    }

    #[test]
    fn patch_layout() {
        // A 28 x 28 image: one cell, 2 x 2 patches; both temporal frames equal.
        let rgb: Vec<u8> = (0..28 * 28 * 3).map(|i| (i % 251) as u8).collect();
        let p = preprocess_rgb8(28, 28, &rgb, MAX_TOKENS);
        assert_eq!((p.gh, p.gw, p.tokens()), (2, 2, 1));
        let f = p.to_f32();
        // Patch 1 (row 0, col 1), channel 2, y 3, x 5 = pixel (3, 19).
        let want = quench6k_cuda::bf16::round((rgb[(3 * 28 + 19) * 3 + 2] as f32 - 127.5) / 127.5);
        let i = PATCH_VALUES + (2 * PATCH + 3) * PATCH + 5;
        assert_eq!(f[i], want);
        assert_eq!(f[i + 3 * PATCH * PATCH], want);
    }
}
