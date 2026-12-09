use brush_render::AlphaMode;
use brush_vfs::BrushVfs;
use image::{DynamicImage, GrayImage, ImageBuffer};
use std::{
    io::{self, Cursor},
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::io::AsyncReadExt;

use crate::foreground::{ForegroundValidity, resize_validity};

#[path = "geometry_sidecar.rs"]
mod geometry_sidecar;

#[derive(Clone, Debug)]
pub struct LoadImage {
    vfs: Arc<BrushVfs>,
    path: PathBuf,
    mask_path: Option<PathBuf>,
    foreground_path: Option<PathBuf>,
    geometry_paths: [Option<PathBuf>; 3],
    pub depth_calibration: Option<crate::scene::DepthCalibration>,
    max_resolution: u32,
    alpha_mode: AlphaMode,
    invert_mask: bool,
    scale: f32,
}

impl PartialEq for LoadImage {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
            && self.mask_path == other.mask_path
            && self.foreground_path == other.foreground_path
            && self.invert_mask == other.invert_mask
            && self.max_resolution == other.max_resolution
            && self.scale == other.scale
            && self.geometry_paths == other.geometry_paths
            && self.depth_calibration == other.depth_calibration
    }
}

impl LoadImage {
    pub fn new(
        vfs: Arc<BrushVfs>,
        path: PathBuf,
        mask_path: Option<PathBuf>,
        max_resolution: u32,
        override_alpha_mode: Option<AlphaMode>,
        invert_mask: bool,
    ) -> Self {
        let alpha_mode = override_alpha_mode.unwrap_or_else(|| {
            if mask_path.is_some() {
                AlphaMode::Masked
            } else {
                AlphaMode::Transparent
            }
        });

        Self {
            vfs,
            path,
            mask_path,
            foreground_path: None,
            geometry_paths: Default::default(),
            depth_calibration: None,
            max_resolution,
            alpha_mode,
            invert_mask,
            scale: 1.0,
        }
    }

    /// Validate an independent foreground sidecar at dataset load time, even
    /// for views which may later be subsampled or assigned to the eval split.
    /// A pure white sidecar is a no-op. It must never replace source alpha.
    pub(crate) async fn with_foreground_mask(mut self, path: PathBuf) -> image::ImageResult<Self> {
        if self.mask_path.is_some() || self.alpha_mode == AlphaMode::Masked {
            return Err(foreground_error(
                &path,
                "cannot combine strict foreground with legacy masks/ or Masked alpha mode on the same view",
            ));
        }
        let (w, h) = self.dimensions().await?;
        let mask = self.read_foreground_mask(&path, (w, h)).await?;
        if mask.as_raw().contains(&0) {
            let (new_w, new_h) = self.output_dimensions(w, h);
            if !resize_validity(mask, new_w, new_h).as_raw().contains(&255) {
                return Err(foreground_error(
                    &path,
                    "no valid pixels at the training resolution",
                ));
            }
            self.foreground_path = Some(path);
        }
        Ok(self)
    }

    pub fn has_foreground_mask(&self) -> bool {
        self.foreground_path.is_some()
    }

    /// Training, LOD scoring and evaluation must all consume the same actual
    /// validity footprint. Unmasked views use the original fast decoder.
    pub async fn load_for_training(
        &self,
    ) -> image::ImageResult<(DynamicImage, Option<ForegroundValidity>)> {
        let Some(path) = &self.foreground_path else {
            return Ok((self.load().await?, None));
        };
        let mut bytes = Vec::new();
        self.vfs
            .reader_at_path(&self.path)
            .await?
            .read_to_end(&mut bytes)
            .await?;
        // Scaled JPEG IDCT mixes source pixels before a mask can be applied.
        // Decode at native resolution for strict views only.
        let mut img = image::load_from_memory(&bytes)?;
        drop(bytes);
        let mask = self
            .read_foreground_mask(path, (img.width(), img.height()))
            .await?;
        if !mask.as_raw().contains(&0) {
            return Err(foreground_error(
                path,
                "foreground mask changed to all-valid after loading the dataset",
            ));
        }
        let (w, h) = self.output_dimensions(img.width(), img.height());
        let mask = resize_validity(mask, w, h);
        if !mask.as_raw().contains(&255) {
            return Err(foreground_error(
                path,
                "no valid pixels at the training resolution",
            ));
        }
        if (w, h) != (img.width(), img.height()) {
            img = img.resize_exact(w, h, image::imageops::FilterType::Lanczos3);
        }
        // Any valid output sample was computed exclusively from valid source
        // pixels. Preserve the original image color type/alpha semantics.
        Ok((img, Some(ForegroundValidity::from_mask(&mask))))
    }

    async fn read_foreground_mask(
        &self,
        path: &Path,
        dimensions: (u32, u32),
    ) -> image::ImageResult<GrayImage> {
        let mut bytes = Vec::new();
        self.vfs
            .reader_at_path(path)
            .await
            .map_err(|e| foreground_error(path, e))?
            .read_to_end(&mut bytes)
            .await
            .map_err(|e| foreground_error(path, e))?;
        // The PNG decoder expands sub-byte grayscale and tRNS. Check the
        // original IHDR bit depth/color type as well as the decoded type.
        if !bytes.starts_with(b"\x89PNG\r\n\x1a\n")
            || bytes.get(12..16) != Some(b"IHDR".as_slice())
            || bytes.get(24..26) != Some([8, 0].as_slice())
        {
            return Err(foreground_error(
                path,
                "expected an 8-bit single-channel grayscale PNG",
            ));
        }
        // Reject a wrong-sized mask before allocating its decoded pixels.
        // The IHDR check above guarantees the width/height bytes exist; the
        // decoder below still verifies the full PNG.
        let header_dimensions = (
            u32::from_be_bytes(bytes[16..20].try_into().expect("PNG width")),
            u32::from_be_bytes(bytes[20..24].try_into().expect("PNG height")),
        );
        if header_dimensions != dimensions {
            return Err(foreground_error(
                path,
                format!(
                    "dimensions {header_dimensions:?} do not match source image {dimensions:?}"
                ),
            ));
        }
        let img = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .map_err(|e| foreground_error(path, e))?;
        let DynamicImage::ImageLuma8(mask) = img else {
            return Err(foreground_error(
                path,
                "expected an 8-bit single-channel grayscale PNG without alpha",
            ));
        };
        if mask.dimensions() != dimensions {
            return Err(foreground_error(
                path,
                format!(
                    "dimensions {:?} do not match source image {:?}",
                    mask.dimensions(),
                    dimensions
                ),
            ));
        }
        if mask.as_raw().iter().any(|&v| v != 0 && v != 255) {
            return Err(foreground_error(path, "expected binary pixels (0 or 255)"));
        }
        if !mask.as_raw().contains(&255) {
            return Err(foreground_error(path, "no valid source pixels"));
        }
        Ok(mask)
    }

    pub async fn load(&self) -> image::ImageResult<DynamicImage> {
        let mut img_bytes = vec![];
        self.vfs
            .reader_at_path(&self.path)
            .await?
            .read_to_end(&mut img_bytes)
            .await?;
        let mut img = decode_with_cap(&img_bytes, &self.path, self.max_resolution)?;

        // Copy over mask.
        if let Some(mask_path) = &self.mask_path {
            // Add in alpha channel if needed to the image to copy the mask into.
            let mut masked_img = img.into_rgba8();
            let mut mask_bytes = vec![];
            self.vfs
                .reader_at_path(mask_path)
                .await?
                .read_to_end(&mut mask_bytes)
                .await?;
            let mask_img = image::load_from_memory(&mask_bytes)?;

            // Only one channel of the mask ever reaches the alpha channel, so
            // reduce it to 8bpp before doing any work on it. A grayscale mask
            // (the usual case) then costs no conversion at all, and the resize
            // below runs over one channel instead of three or four.
            let mut mask = if mask_img.color().has_alpha() {
                let rgba = mask_img.into_rgba8();
                let (w, h) = rgba.dimensions();
                let alpha = rgba.pixels().map(|p| p[3]).collect();
                GrayImage::from_raw(w, h, alpha).expect("one byte per pixel")
            } else {
                mask_img.into_luma8()
            };

            // Resize mask image if needed. This is allowed to squash the mask.
            if mask.dimensions() != masked_img.dimensions() {
                mask = image::imageops::resize(
                    &mask,
                    masked_img.width(),
                    masked_img.height(),
                    image::imageops::FilterType::Triangle,
                );
            }

            for (pixel, mask_pixel) in masked_img.pixels_mut().zip(mask.pixels()) {
                pixel[3] = if self.invert_mask {
                    255 - mask_pixel[0]
                } else {
                    mask_pixel[0]
                };
            }

            img = masked_img.into();
        }

        let scale = self.output_scale(img.width(), img.height());
        if scale < 1.0 {
            let new_w = (img.width() as f32 * scale).max(1.0) as u32;
            let new_h = (img.height() as f32 * scale).max(1.0) as u32;
            Ok(img.resize_exact(new_w, new_h, image::imageops::FilterType::Lanczos3))
        } else {
            Ok(img)
        }
    }

    /// Factor `load()` applies to a source of size `w`x`h`: the long edge is
    /// capped to `max_resolution` and multiplied by `scale`.
    fn output_scale(&self, w: u32, h: u32) -> f32 {
        let max = self.max_resolution;
        let cap = max as f32 / w.max(h).max(max) as f32;
        (cap * self.scale).min(1.0)
    }

    fn output_dimensions(&self, w: u32, h: u32) -> (u32, u32) {
        let scale = self.output_scale(w, h);
        if scale < 1.0 {
            (
                (w as f32 * scale).max(1.0) as u32,
                (h as f32 * scale).max(1.0) as u32,
            )
        } else {
            (w, h)
        }
    }

    /// Read just the image dimensions from the file header, without decoding
    /// the pixels. Much cheaper than `load()` when only the size is needed
    /// (e.g. formats that carry intrinsics but not image dimensions).
    ///
    /// Reads the file in chunks and stops as soon as the header parses, so for
    /// typical formats only the first chunk is fetched rather than the whole
    /// (potentially many-MB) file. A truncated prefix only ever fails to parse
    /// (the dimension fields are reported once fully present), so a partial
    /// buffer can't yield wrong dimensions.
    pub async fn dimensions(&self) -> image::ImageResult<(u32, u32)> {
        let mut reader = self.vfs.reader_at_path(&self.path).await?;
        let dims = brush_vfs::read_until_parsed(&mut reader, 64 * 1024, |bytes| {
            image::ImageReader::new(Cursor::new(bytes))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.into_dimensions().ok())
        })
        .await?;
        dims.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("could not determine image dimensions for {:?}", self.path),
            )
            .into()
        })
    }

    pub fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }

    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    pub fn with_max_resolution(mut self, max_resolution: u32) -> Self {
        self.max_resolution = max_resolution;
        self
    }

    pub fn img_name(&self) -> String {
        Path::new(&self.path)
            .file_name()
            .expect("No file name for eval view.")
            .to_string_lossy()
            .to_string()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn foreground_error(path: &Path, message: impl std::fmt::Display) -> image::ImageError {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Foreground mask {}: {message}", path.display()),
    )
    .into()
}

/// Decode `bytes`, hinting `jpeg-decoder`'s IDCT scaler to land at or just
/// above `max_resolution` on the long edge for JPEG inputs — that cuts decode
/// cost by ~4-16× on oversized source images. Falls back to `image` for
/// non-JPEG files and for JPEG pixel formats we don't unpack directly.
fn decode_with_cap(
    bytes: &[u8],
    path: &Path,
    max_resolution: u32,
) -> image::ImageResult<DynamicImage> {
    let is_jpeg = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"));
    if is_jpeg && let Some(img) = decode_jpeg_scaled(bytes, max_resolution) {
        return Ok(img);
    }
    image::load_from_memory(bytes)
}

fn decode_jpeg_scaled(bytes: &[u8], max_resolution: u32) -> Option<DynamicImage> {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    let target = max_resolution.min(u16::MAX as u32) as u16;
    decoder.scale(target, target).ok()?;
    let pixels = decoder.decode().ok()?;
    let info = decoder.info()?;
    let w = info.width as u32;
    let h = info.height as u32;
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageRgb8)
        }
        jpeg_decoder::PixelFormat::L8 => {
            ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageLuma8)
        }
        // CMYK32 / L16 are rare in photogrammetry data; fall back to image crate.
        _ => None,
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::LoadImage;
    use crate::scene::view_to_packed_data;
    use brush_render::AlphaMode;
    use brush_vfs::BrushVfs;
    use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
    use std::sync::Arc;

    /// Write an image + mask pair to a temp dir and load them back.
    async fn load_with_mask(mask: DynamicImage, invert: bool) -> RgbaImage {
        let dir = tempfile::tempdir().expect("temp dir");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(dir.path().join("img.png"))
            .expect("save image");
        mask.save(dir.path().join("mask.png")).expect("save mask");

        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        LoadImage::new(
            vfs,
            "img.png".into(),
            Some("mask.png".into()),
            1920,
            None,
            invert,
        )
        .load()
        .await
        .expect("load image")
        .into_rgba8()
    }

    #[tokio::test]
    async fn mask_becomes_alpha() {
        let mask = GrayImage::from_raw(4, 2, (0..8).map(|i| i * 30).collect()).expect("mask");
        let img = load_with_mask(mask.into(), false).await;
        let alpha: Vec<u8> = img.pixels().map(|p| p[3]).collect();
        assert_eq!(alpha, (0..8).map(|i| i * 30).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn inverted_mask_flips_alpha() {
        let mask = GrayImage::from_raw(4, 2, (0..8).map(|i| i * 30).collect()).expect("mask");
        let img = load_with_mask(mask.into(), true).await;
        let alpha: Vec<u8> = img.pixels().map(|p| p[3]).collect();
        assert_eq!(alpha, (0..8).map(|i| 255 - i * 30).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn strict_resize_preserves_rgb_and_real_alpha_on_every_valid_pixel() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (96, 72);
        let mask = GrayImage::from_fn(w, h, |x, y| {
            Luma([if x < 19 || (x == 42 && y == 31) {
                0
            } else {
                255
            }])
        });
        mask.save(dir.path().join("valid.png")).unwrap();
        for (name, ignored) in [
            ("a.png", Rgba([0, 255, 30, 0])),
            ("b.png", Rgba([255, 0, 210, 255])),
        ] {
            RgbaImage::from_fn(w, h, |x, y| {
                if mask.get_pixel(x, y)[0] == 0 {
                    ignored
                } else {
                    Rgba([
                        (x * 3 % 251) as u8,
                        (y * 7 % 251) as u8,
                        80,
                        (x * 2 % 255) as u8,
                    ])
                }
            })
            .save(dir.path().join(name))
            .unwrap();
        }
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.unwrap());
        let load = async |name: &str, cap, scale| {
            LoadImage::new(vfs.clone(), name.into(), None, cap, None, false)
                .with_foreground_mask("valid.png".into())
                .await
                .unwrap()
                .with_scale(scale)
                .load_for_training()
                .await
                .unwrap()
        };
        for (cap, scale, expected) in [
            (96, 1.0, (96, 72)),
            (48, 1.0, (48, 36)),
            (48, 0.5, (24, 18)),
        ] {
            let (a, af) = load("a.png", cap, scale).await;
            let (b, bf) = load("b.png", cap, scale).await;
            assert_eq!((a.width(), a.height()), expected);
            assert_eq!((b.width(), b.height()), expected);
            let (af, bf) = (af.unwrap(), bf.unwrap());
            assert_eq!(af.codes, bf.codes);
            assert_eq!(af.valid_count, bf.valid_count);
            assert!(
                af.valid_count > 0 && af.valid_count < expected.0 as usize * expected.1 as usize
            );
            let (a, a_alpha) = view_to_packed_data(a, AlphaMode::Transparent);
            let (b, b_alpha) = view_to_packed_data(b, AlphaMode::Transparent);
            assert!(a_alpha && b_alpha, "real background alpha retained");
            for (i, &code) in af.codes.as_slice::<i32>().unwrap().iter().enumerate() {
                if code != 0 {
                    assert_eq!(
                        a.as_slice::<i32>().unwrap()[i],
                        b.as_slice::<i32>().unwrap()[i],
                        "valid pixel {i} leaked ignored RGB/alpha"
                    );
                }
            }
            if expected == (96, 72) {
                // A valid fractional background alpha is not replaced by the
                // binary foreground flag, including when alpha is zero.
                let packed = a.as_slice::<i32>().unwrap();
                assert_eq!((packed[30] as u32) >> 24, 60);
            }
        }
    }

    #[tokio::test]
    async fn strict_jpeg_uses_full_native_decode_and_does_not_create_alpha() {
        let dir = tempfile::tempdir().unwrap();
        let img = RgbImage::from_fn(128, 96, |x, y| {
            Rgb([(x * 19 % 251) as u8, (y * 13 % 251) as u8, 31])
        });
        img.save(dir.path().join("image.jpg")).unwrap();
        GrayImage::from_fn(128, 96, |x, _| Luma([if x < 24 { 0 } else { 255 }]))
            .save(dir.path().join("valid.png"))
            .unwrap();
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.unwrap());
        let loaded = LoadImage::new(vfs, "image.jpg".into(), None, 31, None, false)
            .with_foreground_mask("valid.png".into())
            .await
            .unwrap();
        let (actual, validity) = loaded.load_for_training().await.unwrap();
        let native = image::open(dir.path().join("image.jpg")).unwrap();
        let expected = native.resize_exact(31, 23, image::imageops::FilterType::Lanczos3);
        assert_eq!(actual.to_rgb8(), expected.to_rgb8());
        assert!(validity.unwrap().valid_count > 0);
        assert!(!view_to_packed_data(actual, loaded.alpha_mode()).1);
    }

    #[tokio::test]
    async fn strict_mask_validation_and_disappearance_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        RgbImage::new(16, 12).save(root.join("image.png")).unwrap();
        GrayImage::new(16, 12).save(root.join("black.png")).unwrap();
        GrayImage::from_pixel(16, 12, Luma([255]))
            .save(root.join("white.png"))
            .unwrap();
        GrayImage::from_pixel(16, 12, Luma([127]))
            .save(root.join("gray.png"))
            .unwrap();
        GrayImage::from_pixel(15, 12, Luma([255]))
            .save(root.join("size.png"))
            .unwrap();
        RgbImage::new(16, 12).save(root.join("rgb.png")).unwrap();
        image::ImageBuffer::from_pixel(16, 12, Luma([65535u16]))
            .save(root.join("16bit.png"))
            .unwrap();
        GrayImage::from_fn(16, 12, |x, _| Luma([if x == 0 { 0 } else { 255 }]))
            .save(root.join("valid.png"))
            .unwrap();
        let vfs = Arc::new(BrushVfs::from_path(root).await.unwrap());
        let view = LoadImage::new(vfs, "image.png".into(), None, 16, None, false);
        for name in [
            "black.png",
            "gray.png",
            "size.png",
            "rgb.png",
            "16bit.png",
            "absent.png",
        ] {
            assert!(
                view.clone()
                    .with_foreground_mask(name.into())
                    .await
                    .is_err(),
                "accepted {name}"
            );
        }
        let white = view
            .clone()
            .with_foreground_mask("white.png".into())
            .await
            .unwrap();
        assert!(!white.has_foreground_mask());
        assert!(white.load_for_training().await.unwrap().1.is_none());
        let strict = view.with_foreground_mask("valid.png".into()).await.unwrap();
        assert!(
            strict
                .clone()
                .with_max_resolution(1)
                .load_for_training()
                .await
                .is_err(),
            "empty conservative resize must fail"
        );
        std::fs::remove_file(root.join("valid.png")).unwrap();
        assert!(strict.load_for_training().await.is_err());
    }
}
