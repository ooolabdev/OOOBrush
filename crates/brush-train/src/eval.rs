#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use anyhow::Result;
use brush_dataset::foreground::ForegroundValidity;
use brush_dataset::scene::view_to_packed_data;
use brush_loss::{ImageLossConfig, image_loss_eval, image_loss_foreground_eval, psnr_from_mse};
use brush_render::camera::Camera;
use brush_render::gaussian_splats::Splats;
use brush_render::{AlphaMode, RenderAux, TextureMode, render_splats};
use burn::tensor::{Device, Int, Tensor, s};
use glam::Vec3;
use image::DynamicImage;

pub struct EvalSample {
    pub gt_img: DynamicImage,
    pub rendered: Tensor<3>,
    pub psnr: Tensor<1>,
    /// Undefined when a strict foreground view has no fully valid SSIM window.
    pub ssim: Option<Tensor<1>>,
    pub render_aux: RenderAux,
}

pub async fn eval_stats(
    splats: Splats,
    gt_cam: &Camera,
    gt_img: DynamicImage,
    alpha_mode: AlphaMode,
    foreground: Option<ForegroundValidity>,
    device: &Device,
) -> Result<EvalSample> {
    let res = glam::uvec2(gt_img.width(), gt_img.height());

    let (gt_packed_data, _has_alpha) = view_to_packed_data(gt_img.clone(), alpha_mode);
    let gt_packed: Tensor<2, Int> = Tensor::from_data(gt_packed_data, device);

    // Render on reference black background.
    let (img, render_aux) =
        render_splats(splats, gt_cam, res, Vec3::ZERO, None, TextureMode::Float).await;
    let render_rgb = img.slice(s![.., .., 0..3]);

    // Simulate an 8-bit roundtrip for fair comparison.
    let render_rgb = (render_rgb * 255.0).round() / 255.0;

    let (psnr, ssim) = eval_metrics(render_rgb.clone(), gt_packed, foreground, device);

    Ok(EvalSample {
        gt_img,
        psnr,
        ssim,
        rendered: render_rgb,
        render_aux,
    })
}

fn eval_metrics(
    render_rgb: Tensor<3>,
    gt_packed: Tensor<2, Int>,
    foreground: Option<ForegroundValidity>,
    device: &Device,
) -> (Tensor<1>, Option<Tensor<1>>) {
    let cfg = |l1, ssim| ImageLossConfig {
        l1_weight: l1,
        ssim_weight: ssim,
        composite_bg: None,
        mask: false,
        alpha_weight: 0.0,
    };
    // MSE = mean(L1^2) since |a - b|^2 == (a - b)^2.
    if let Some(foreground) = foreground {
        let codes = Tensor::from_data(foreground.codes, device);
        let mse = image_loss_foreground_eval(
            render_rgb.clone(),
            gt_packed.clone(),
            codes.clone(),
            foreground.valid_count,
            cfg(1.0, 0.0),
        )
        .powi_scalar(2)
        .sum()
            / (3 * foreground.valid_count) as f32;
        let ssim = (foreground.ssim_count > 0).then(|| {
            image_loss_foreground_eval(
                render_rgb,
                gt_packed,
                codes,
                foreground.valid_count,
                cfg(0.0, 1.0),
            )
            .sum()
                / (3 * foreground.ssim_count) as f32
        });
        (psnr_from_mse(mse), ssim)
    } else {
        let mse = image_loss_eval(render_rgb.clone(), gt_packed.clone(), cfg(1.0, 0.0))
            .powi_scalar(2)
            .mean();
        let ssim = image_loss_eval(render_rgb, gt_packed, cfg(0.0, 1.0)).mean();
        (psnr_from_mse(mse), Some(ssim))
    }
}

impl EvalSample {
    #[cfg(not(target_family = "wasm"))]
    pub async fn save_to_disk(&self, path: &Path) -> anyhow::Result<()> {
        use image::Rgb32FImage;
        log::info!("Saving eval image to disk.");
        let img = self.rendered.clone();
        let [h, w, _] = [img.dims()[0], img.dims()[1], img.dims()[2]];
        let data = img.clone().into_data_async().await?.try_into_vec::<f32>()?;
        let img: image::DynamicImage = Rgb32FImage::from_raw(w as u32, h as u32, data)
            .expect("Failed to create image from tensor")
            .into();
        let img: image::DynamicImage = img.into_rgb8().into();
        let parent = path.parent().expect("Eval must have a filename");
        tokio::fs::create_dir_all(parent).await?;
        log::info!("Saving eval view to {path:?}");
        img.save(path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[tokio::test]
    async fn strict_eval_excludes_ignored_rgb_and_only_averages_complete_ssim_windows() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        let (h, w) = (19, 23);
        let codes: Vec<i32> = (0..h * w)
            .map(|i| match i % w {
                0..=2 => 0,
                3..=7 => 1,
                _ => 3,
            })
            .collect();
        let validity = ForegroundValidity {
            codes: TensorData::new(codes.clone(), [h, w]),
            valid_count: h * (w - 3),
            ssim_count: h * (w - 8),
        };
        let run = async |ignored: u8| {
            let bytes: Vec<i32> = codes
                .iter()
                .map(|&code| {
                    if code == 0 {
                        i32::from_le_bytes([ignored, 255 - ignored, ignored, ignored])
                    } else {
                        i32::from_le_bytes([51, 102, 153, 255])
                    }
                })
                .collect();
            let gt = Tensor::<2, Int>::from_data(TensorData::new(bytes, [h, w]), &device);
            let pred: Vec<f32> = codes
                .iter()
                .flat_map(|&code| {
                    if code == 0 {
                        [ignored as f32 / 255.; 3]
                    } else {
                        [0.3, 0.5, 0.7]
                    }
                })
                .collect();
            let pred = Tensor::<1>::from_floats(pred.as_slice(), &device).reshape([h, w, 3]);
            let (psnr, ssim) = eval_metrics(pred, gt, Some(validity.clone()), &device);
            (
                psnr.into_scalar_async::<f32>().await.unwrap(),
                ssim.unwrap().into_scalar_async::<f32>().await.unwrap(),
            )
        };
        let a = run(0).await;
        let b = run(255).await;
        assert!((a.0 - 20.).abs() < 1e-3, "valid MSE is 0.01: {a:?}");
        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);
        assert!(a.1.is_finite() && a.1 > 0.0 && a.1 <= 1.0);

        // Explicitly undefined SSIM, not a zero/one/NaN metric.
        let codes = ForegroundValidity {
            codes: TensorData::new(vec![0i32, 1, 1, 0], [2, 2]),
            valid_count: 2,
            ssim_count: 0,
        };
        let gt = Tensor::<2, Int>::from_data(TensorData::new(vec![0i32; 4], [2, 2]), &device);
        let (psnr, ssim) =
            eval_metrics(Tensor::zeros([2, 2, 3], &device), gt, Some(codes), &device);
        assert!(ssim.is_none());
        assert!((psnr.into_scalar_async::<f32>().await.unwrap() - 100.).abs() < 1e-3);
    }
}
