//! Image preprocessing for the Mistral 5 Nano vision tower, as `mistral_common` 2.0 does it: the token grid
//! (scale down to at most 1540 px a side, then whole 28 px cells, rounding up), conversion to RGB over a
//! white background, an area-interpolated resize to the grid's size (OpenCV's `INTER_AREA` on FP32 pixels,
//! reimplemented in the same arithmetic order), then x / 255 - mean, / std per channel, as FP32 CHW.
//!
//! The resize follows OpenCV's three cases: the same size is a copy; a downscale in both directions by whole
//! factors averages blocks; any other downscale in both directions weights each source pixel by its overlap
//! (area table); anything else uses OpenCV's bilinear-like `INTER_AREA` coefficients.
//!
//! Decoding differs from PIL in places: 16-bit images are taken at their high byte, and JPEG decoders may
//! round differently from libjpeg-turbo. PNG, the common case, decodes identically.

use anyhow::{Context, Result, ensure};

/// Patch size times the 2x2 merge: one image token covers a 28 x 28 cell.
pub const CELL: usize = 28;
/// Longest side after the scale-down.
pub const MAX_SIZE: usize = 1540;
#[allow(clippy::excessive_precision)] // the published CLIP values, as written
pub const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
#[allow(clippy::excessive_precision)]
pub const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Token grid (columns, rows) of an image of `width` x `height`: scaled down (aspect kept, sides rounded half
/// to even, at least 1) when a side exceeds [`MAX_SIZE`], then whole cells, rounding up.
pub fn grid(width: usize, height: usize) -> (usize, usize) {
    let (mut w, mut h) = (width as f64, height as f64);
    let max = MAX_SIZE as f64;
    let ratio = (h / max).max(w / max);
    if ratio > 1.0 {
        w = (w / ratio).round_ties_even().max(1.0);
        h = (h / ratio).round_ties_even().max(1.0);
    }
    let cols = ((w as usize).max(1) - 1) / CELL + 1;
    let rows = ((h as usize).max(1) - 1) / CELL + 1;
    (cols, rows)
}

/// A preprocessed image: FP32 CHW [3, rows * 28, cols * 28].
#[derive(Clone, Debug)]
pub struct Pixels {
    pub cols: usize,
    pub rows: usize,
    pub data: Vec<f32>,
}

impl Pixels {
    pub fn height(&self) -> usize {
        self.rows * CELL
    }
    pub fn width(&self) -> usize {
        self.cols * CELL
    }

    /// From an FP32 CHW array whose sides are multiples of 28 (e.g. a fixture's `image-N.npy`).
    pub fn from_chw(height: usize, width: usize, data: Vec<f32>) -> Result<Self> {
        ensure!(height.is_multiple_of(CELL) && width.is_multiple_of(CELL) && height > 0 && width > 0, "image {height} x {width}: not whole 28 px cells");
        ensure!(data.len() == 3 * height * width, "image {height} x {width}: {} values", data.len());
        Ok(Self { cols: width / CELL, rows: height / CELL, data })
    }
}

/// Decodes an encoded image (PNG, JPEG, WebP, GIF, BMP) and preprocesses it.
pub fn preprocess(bytes: &[u8]) -> Result<Pixels> {
    let img = image::load_from_memory(bytes).context("decoding the image")?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    ensure!(w > 0 && h > 0, "empty image");
    Ok(preprocess_rgb8(w, h, &to_rgb(&img)))
}

/// [`preprocess`] for untrusted input: the image's size is read from its header first and anything above
/// `max_pixels` (width x height before any resize) is refused before decoding. Returns the size as loaded
/// (width, height) and the pixels.
pub fn preprocess_checked(bytes: &[u8], max_pixels: usize) -> Result<(usize, usize, Pixels)> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().context("reading the image")?;
    let (w, h) = reader.into_dimensions().context("reading the image size")?;
    ensure!(w > 0 && h > 0, "empty image");
    ensure!((w as usize) * (h as usize) <= max_pixels, "image of {w} x {h} pixels exceeds the limit of {max_pixels} pixels");
    let px = preprocess(bytes)?;
    Ok((w as usize, h as usize, px))
}

/// Interleaved RGB8 [h, w, 3] as PIL's `_convert_to_rgb` gives it: RGB as is, anything with alpha blended
/// over white with PIL's rounding (c * a + 255 * (255 - a)) / 255.
pub fn to_rgb(img: &image::DynamicImage) -> Vec<u8> {
    use image::DynamicImage as D;
    match img {
        D::ImageRgb8(b) => b.as_raw().clone(),
        D::ImageRgb16(b) => b.as_raw().iter().map(|&v| (v >> 8) as u8).collect(),
        D::ImageLuma8(b) => b.as_raw().iter().flat_map(|&v| [v, v, v]).collect(),
        D::ImageLuma16(b) => b.as_raw().iter().flat_map(|&v| [(v >> 8) as u8; 3]).collect(),
        _ => {
            let rgba: Vec<u8> = match img {
                D::ImageRgba16(b) => b.as_raw().iter().map(|&v| (v >> 8) as u8).collect(),
                D::ImageLumaA16(b) => b.as_raw().chunks_exact(2).flat_map(|p| {
                    let (l, a) = ((p[0] >> 8) as u8, (p[1] >> 8) as u8);
                    [l, l, l, a]
                }).collect(),
                other => other.to_rgba8().into_raw(),
            };
            rgba.chunks_exact(4)
                .flat_map(|p| {
                    let a = p[3] as u32;
                    let blend = |c: u8| {
                        let t = 255 * (255 - a) + c as u32 * a + 128;
                        (((t >> 8) + t) >> 8) as u8
                    };
                    [blend(p[0]), blend(p[1]), blend(p[2])]
                })
                .collect()
        }
    }
}

/// Resize and normalization of interleaved RGB8 [h, w, 3].
pub fn preprocess_rgb8(w: usize, h: usize, rgb: &[u8]) -> Pixels {
    let (cols, rows) = grid(w, h);
    let src: Vec<f32> = rgb.iter().map(|&v| v as f32).collect();
    let (dw, dh) = (cols * CELL, rows * CELL);
    let r = resize_area(&src, w, h, dw, dh, 3);
    let mut data = vec![0.0f32; 3 * dw * dh];
    for c in 0..3 {
        for p in 0..dw * dh {
            let v = r[p * 3 + c] / 255.0f32;
            data[c * dw * dh + p] = (v - MEAN[c]) / STD[c];
        }
    }
    Pixels { cols, rows, data }
}

/// OpenCV `resize(..., INTER_AREA)` of an interleaved FP32 image [sh, sw, cn] to [dh, dw, cn].
pub fn resize_area(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize, cn: usize) -> Vec<f32> {
    assert_eq!(src.len(), sw * sh * cn);
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let inv_x = dw as f64 / sw as f64;
    let inv_y = dh as f64 / sh as f64;
    let (scale_x, scale_y) = (1.0 / inv_x, 1.0 / inv_y);
    if scale_x >= 1.0 && scale_y >= 1.0 {
        let (ix, iy) = (scale_x.round() as usize, scale_y.round() as usize);
        if (scale_x - ix as f64).abs() < f64::EPSILON && (scale_y - iy as f64).abs() < f64::EPSILON {
            return area_fast(src, sw, dw, dh, cn, ix, iy);
        }
        return area(src, sw, sh, dw, dh, cn, scale_x, scale_y);
    }
    linear_area(src, sw, sh, dw, dh, cn, scale_x, scale_y, inv_x, inv_y)
}

/// Whole-factor downscale: block means (the sums of 8-bit values are exact in FP32, so their order is free).
fn area_fast(src: &[f32], sw: usize, dw: usize, dh: usize, cn: usize, ix: usize, iy: usize) -> Vec<f32> {
    let scale = 1.0f32 / (ix * iy) as f32;
    let mut out = vec![0.0f32; dw * dh * cn];
    for dy in 0..dh {
        for dx in 0..dw {
            for c in 0..cn {
                let mut sum = 0.0f32;
                for sy in dy * iy..(dy + 1) * iy {
                    for sx in dx * ix..(dx + 1) * ix {
                        sum += src[(sy * sw + sx) * cn + c];
                    }
                }
                out[(dy * dw + dx) * cn + c] = sum * scale;
            }
        }
    }
    out
}

/// One axis of the area table: (destination, source, weight) entries in OpenCV's order.
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut tab = Vec::with_capacity(ssize * 2);
    for d in 0..dsize {
        let f1 = d as f64 * scale;
        let f2 = f1 + scale;
        let cell = scale.min(ssize as f64 - f1);
        let mut s1 = f1.ceil() as i64;
        let s2 = (f2.floor() as i64).min(ssize as i64 - 1);
        s1 = s1.min(s2);
        if s1 as f64 - f1 > 1e-3 {
            tab.push((d, (s1 - 1) as usize, ((s1 as f64 - f1) / cell) as f32));
        }
        for s in s1..s2 {
            tab.push((d, s as usize, (1.0 / cell) as f32));
        }
        if f2 - s2 as f64 > 1e-3 {
            tab.push((d, s2 as usize, ((f2 - s2 as f64).min(1.0).min(cell) / cell) as f32));
        }
    }
    tab
}

/// Fractional downscale: each output is the overlap-weighted sum of its source pixels, accumulated per
/// source row along x, then over the rows.
#[allow(clippy::too_many_arguments)]
fn area(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize, cn: usize, scale_x: f64, scale_y: f64) -> Vec<f32> {
    let xtab = area_tab(sw, dw, scale_x);
    let ytab = area_tab(sh, dh, scale_y);
    let width = dw * cn;
    let mut out = vec![0.0f32; dh * width];
    let mut buf = vec![0.0f32; width];
    let mut sum = vec![0.0f32; width];
    let mut prev = ytab[0].0;
    for &(dy, sy, beta) in &ytab {
        buf.iter_mut().for_each(|v| *v = 0.0);
        let row = &src[sy * sw * cn..(sy + 1) * sw * cn];
        for &(dx, sx, alpha) in &xtab {
            for c in 0..cn {
                buf[dx * cn + c] += row[sx * cn + c] * alpha;
            }
        }
        if dy != prev {
            out[prev * width..(prev + 1) * width].copy_from_slice(&sum);
            for x in 0..width {
                sum[x] = beta * buf[x];
            }
            prev = dy;
        } else {
            for x in 0..width {
                sum[x] += beta * buf[x];
            }
        }
    }
    out[prev * width..(prev + 1) * width].copy_from_slice(&sum);
    out
}

/// OpenCV's `INTER_AREA` when not downscaling in both directions: two taps per axis with the area-mode
/// coefficients, horizontal pass per source row, then the vertical blend.
#[allow(clippy::too_many_arguments)]
fn linear_area(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize, cn: usize, scale_x: f64, scale_y: f64, inv_x: f64, inv_y: f64) -> Vec<f32> {
    // (source index, weight of it, weight of the next); `two` is false where OpenCV reads one tap only.
    let taps = |d: usize, scale: f64, inv: f64, ssize: usize| -> (usize, f32, f32, bool) {
        let mut s = (d as f64 * scale).floor() as i64;
        let mut f = ((d + 1) as f64 - (s + 1) as f64 * inv) as f32;
        f = if f <= 0.0 { 0.0 } else { f - f.floor() };
        let mut two = true;
        if s + 1 >= ssize as i64 {
            two = false;
            if s >= ssize as i64 - 1 {
                f = 0.0;
                s = ssize as i64 - 1;
            }
        }
        (s.max(0) as usize, 1.0 - f, f, two)
    };
    let xs: Vec<_> = (0..dw).map(|d| taps(d, scale_x, inv_x, sw)).collect();
    let hrow = |sy: usize| -> Vec<f32> {
        let row = &src[sy * sw * cn..(sy + 1) * sw * cn];
        let mut o = vec![0.0f32; dw * cn];
        for (dx, &(sx, a0, a1, two)) in xs.iter().enumerate() {
            for c in 0..cn {
                o[dx * cn + c] = if two { row[sx * cn + c] * a0 + row[(sx + 1) * cn + c] * a1 } else { row[sx * cn + c] * a0 };
            }
        }
        o
    };
    let mut out = vec![0.0f32; dh * dw * cn];
    let mut cache: Option<(usize, Vec<f32>, usize, Vec<f32>)> = None;
    for dy in 0..dh {
        let (sy, b0, b1, _) = taps(dy, scale_y, inv_y, sh);
        let sy1 = (sy + 1).min(sh - 1);
        let rows = match cache.take() {
            Some((a, ra, b, rb)) if a == sy && b == sy1 => (a, ra, b, rb),
            Some((_, _, b, rb)) if b == sy => (sy, rb, sy1, hrow(sy1)),
            _ => (sy, hrow(sy), sy1, hrow(sy1)),
        };
        let o = &mut out[dy * dw * cn..(dy + 1) * dw * cn];
        for (x, ox) in o.iter_mut().enumerate() {
            *ox = rows.1[x] * b0 + rows.3[x] * b1;
        }
        cache = Some(rows);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_rule() {
        assert_eq!(grid(640, 480), (23, 18));
        assert_eq!(grid(180, 120), (7, 5));
        assert_eq!(grid(700, 2400), (17, 55));
        assert_eq!(grid(1540, 1036), (55, 37));
        assert_eq!(grid(1, 1), (1, 1));
        assert_eq!(grid(100000, 10), (55, 1));
    }

    #[test]
    fn same_size_is_a_copy() {
        let v: Vec<f32> = (0..2 * 3 * 3).map(|i| i as f32).collect();
        assert_eq!(resize_area(&v, 3, 2, 3, 2, 3), v);
    }

    #[test]
    fn whole_factor_is_block_mean() {
        let v: Vec<f32> = vec![0.0, 2.0, 4.0, 6.0];
        assert_eq!(resize_area(&v, 2, 2, 1, 1, 1), vec![3.0]);
    }
}

/// Checks against OpenCV: `QUENCH6K_RESIZE_CASES=<dir>` of `case-NNN.bin` files (u32 sw, sh, dw, dh; RGB8
/// source; FP32 `cv2.resize(src.astype(float32), (dw, dh), interpolation=INTER_AREA)`).
#[cfg(test)]
mod opencv {
    use super::*;

    #[test]
    #[ignore]
    fn matches_opencv_cases() {
        let Ok(dir) = std::env::var("QUENCH6K_RESIZE_CASES") else { return };
        let mut paths: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        let mut bad = 0;
        for p in &paths {
            let b = std::fs::read(p).unwrap();
            let u = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
            let (sw, sh, dw, dh) = (u(0), u(1), u(2), u(3));
            let src: Vec<f32> = b[16..16 + sw * sh * 3].iter().map(|&v| v as f32).collect();
            let want: Vec<f32> = b[16 + sw * sh * 3..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let got = resize_area(&src, sw, sh, dw, dh, 3);
            let diff = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("{sw}x{sh} -> {dw}x{dh}: {diff} of {} differ, max {max:e}", want.len());
            if diff > 0 {
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "{bad} of {} cases differ", paths.len());
    }
}
