//! Strict foreground validity, independent of the training image's alpha.
//!
//! Only views with actual ignored pixels allocate this data. The CPU prepares
//! the two validity bits once per cached image resolution so the loss kernels
//! do not need extra SSIM neighborhood passes or read back pixel counts.

use burn::tensor::TensorData;
use image::GrayImage;

/// Must match the 11-tap SSIM window in brush-loss.
const SSIM_RADIUS: usize = 5;

#[derive(Clone, Debug)]
pub struct ForegroundValidity {
    /// [H, W] i32: 0 = ignored; 1 = RGB/alpha only; 3 = also valid SSIM center.
    pub codes: TensorData,
    pub valid_count: usize,
    pub ssim_count: usize,
}

impl ForegroundValidity {
    /// Prepare validity after the image has reached its actual training size.
    /// The input is a nonempty binary 0/255 mask. Out-of-image SSIM padding
    /// keeps the existing kernel semantics; only in-image ignored pixels
    /// invalidate a window.
    pub(crate) fn from_mask(mask: &GrayImage) -> Self {
        let (w, h) = (mask.width() as usize, mask.height() as usize);
        let raw = mask.as_raw();
        let mut horizontal = vec![false; w * h];
        for (source, row) in raw.chunks_exact(w).zip(horizontal.chunks_exact_mut(w)) {
            let mut invalid = source[..(SSIM_RADIUS + 1).min(w)]
                .iter()
                .filter(|&&pixel| pixel == 0)
                .count();
            for (x, out) in row.iter_mut().enumerate() {
                *out = invalid != 0;
                if x >= SSIM_RADIUS {
                    invalid -= usize::from(source[x - SSIM_RADIUS] == 0);
                }
                if x + SSIM_RADIUS + 1 < w {
                    invalid += usize::from(source[x + SSIM_RADIUS + 1] == 0);
                }
            }
        }

        let mut invalid = vec![0usize; w];
        for row in horizontal.chunks_exact(w).take(SSIM_RADIUS + 1) {
            for (count, &blocked) in invalid.iter_mut().zip(row) {
                *count += usize::from(blocked);
            }
        }
        let mut codes = vec![0i32; w * h];
        let mut valid_count = 0;
        let mut ssim_count = 0;
        for (y, row) in codes.chunks_exact_mut(w).enumerate() {
            for (x, (code, &blocked)) in row.iter_mut().zip(&invalid).enumerate() {
                if raw[y * w + x] != 0 {
                    valid_count += 1;
                    *code = if blocked == 0 {
                        ssim_count += 1;
                        3
                    } else {
                        1
                    };
                }
            }
            if y >= SSIM_RADIUS {
                let offset = (y - SSIM_RADIUS) * w;
                for (count, &blocked) in invalid.iter_mut().zip(&horizontal[offset..offset + w]) {
                    *count -= usize::from(blocked);
                }
            }
            if y + SSIM_RADIUS + 1 < h {
                let offset = (y + SSIM_RADIUS + 1) * w;
                for (count, &blocked) in invalid.iter_mut().zip(&horizontal[offset..offset + w]) {
                    *count += usize::from(blocked);
                }
            }
        }
        Self {
            codes: TensorData::new(codes, [h, w]),
            valid_count,
            ssim_count,
        }
    }

    pub(crate) fn valid_at(&self, x: usize, y: usize) -> bool {
        let w = self.codes.shape[1];
        self.codes
            .as_slice::<i32>()
            .expect("foreground codes are i32")[y * w + x]
            != 0
    }
}

/// Full (conservative) support of image 0.25's Lanczos3 separable sampler.
/// Match its f32 coordinates and clamping. Include even zero-weight taps;
/// validity must not depend on cancellation or negative filter weights.
fn lanczos_support(source: u32, dest: u32) -> Vec<(usize, usize)> {
    let ratio = source as f32 / dest as f32;
    let support = 3.0 * ratio.max(1.0);
    (0..dest)
        .map(|out| {
            let center = (out as f32 + 0.5) * ratio;
            let left = ((center - support).floor() as i64).clamp(0, i64::from(source) - 1);
            let right = ((center + support).ceil() as i64).clamp(left + 1, i64::from(source));
            (left as usize, right as usize)
        })
        .collect()
}

/// A resized pixel is valid only if every source pixel contributing to its
/// Lanczos3 footprint was valid. Do not interpolate the binary mask itself.
pub(crate) fn resize_validity(mask: GrayImage, w: u32, h: u32) -> GrayImage {
    if mask.dimensions() == (w, h) {
        return mask;
    }
    let (src_w, src_h) = mask.dimensions();
    let xs = lanczos_support(src_w, w);
    let ys = lanczos_support(src_h, h);
    let src_w = src_w as usize;
    // Same separable rectangular footprint as the image resizer. Iterate
    // source rows contiguously to keep work linear in the sampled pixels.
    let mut vertical = vec![255u8; src_w * h as usize];
    for (row, (first, last)) in vertical.chunks_exact_mut(src_w).zip(ys) {
        for source in mask.as_raw()[first * src_w..last * src_w].chunks_exact(src_w) {
            for (out, &value) in row.iter_mut().zip(source) {
                *out &= value;
            }
        }
    }
    let mut output = Vec::with_capacity(w as usize * h as usize);
    for row in vertical.chunks_exact(src_w) {
        output.extend(xs.iter().map(|&(first, last)| {
            if row[first..last].contains(&0) {
                0
            } else {
                255
            }
        }));
    }
    GrayImage::from_raw(w, h, output).expect("one byte per validity pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn ssim_codes_match_all_in_image_samples_at_edges_and_interior() {
        for (w, h) in [(1, 1), (4, 8), (19, 17), (53, 37)] {
            let mask = GrayImage::from_fn(w, h, |x, y| {
                Luma([if (x == 0 && y == 0) || (x == w / 2 && y == h / 2) {
                    0
                } else {
                    255
                }])
            });
            let foreground = ForegroundValidity::from_mask(&mask);
            let codes = foreground.codes.as_slice::<i32>().unwrap();
            let mut expected = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let valid = mask.get_pixel(x, y)[0] == 255;
                    let window = (y.saturating_sub(5)..=(y + 5).min(h - 1)).all(|sy| {
                        (x.saturating_sub(5)..=(x + 5).min(w - 1))
                            .all(|sx| mask.get_pixel(sx, sy)[0] == 255)
                    });
                    expected.push(if window { 3 } else { i32::from(valid) });
                }
            }
            assert_eq!(codes, expected);
            assert_eq!(
                foreground.valid_count,
                codes.iter().filter(|&&v| v != 0).count()
            );
            assert_eq!(
                foreground.ssim_count,
                codes.iter().filter(|&&v| v == 3).count()
            );
        }
    }

    #[test]
    fn no_resampling_does_not_erode_l1_validity() {
        let mask = GrayImage::from_raw(2, 2, vec![255, 0, 255, 255]).unwrap();
        assert_eq!(resize_validity(mask.clone(), 2, 2), mask);
        let white = GrayImage::from_pixel(13, 23, Luma([255]));
        assert!(
            resize_validity(white, 4, 7)
                .as_raw()
                .iter()
                .all(|&v| v == 255)
        );
    }
}
