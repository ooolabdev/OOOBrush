//! Score an exported SH3 PLY against registered images with Brush's training evaluator.
//! Run with `cargo run --release -p brush-process --example eval_ply -- --help`.

#[cfg(not(target_family = "wasm"))]
mod native {
    use std::{io::Write as _, num::NonZeroUsize, path::PathBuf, sync::Arc};

    use anyhow::{Context, Result, ensure};
    use brush_dataset::load_camera_dataset;
    use brush_process::config::TrainStreamConfig;
    use brush_render::gaussian_splats::SplatRenderMode;
    use brush_train::eval::eval_stats;
    use brush_vfs::BrushVfs;
    use clap::Parser;
    use serde_json::json;

    #[derive(Parser)]
    #[command(about = "Evaluate an exported SH3 PLY in dataset coordinates")]
    struct Args {
        #[arg(long)]
        ply: PathBuf,
        /// Local dataset with registered cameras and source images.
        #[arg(long)]
        dataset: PathBuf,
        /// Maximum long edge of the reference image and render, in pixels.
        #[arg(long, default_value_t = 1920, value_parser = clap::value_parser!(u32).range(1..))]
        max_resolution: u32,
        /// Evaluate the loader's held-out split (same setting as Brush training).
        /// Omit to evaluate all registered views.
        #[arg(long)]
        eval_split_every: Option<NonZeroUsize>,
        /// Evaluate only the first N selected views in image-path order.
        #[arg(long)]
        view_limit: Option<NonZeroUsize>,
    }

    pub async fn run() -> Result<()> {
        let args = Args::parse();
        let mut options = TrainStreamConfig::default().load_config;
        options.max_resolution = args.max_resolution;
        options.eval_split_every = args.eval_split_every.map(NonZeroUsize::get);
        let vfs = Arc::new(
            BrushVfs::from_path(&args.dataset)
                .await
                .context("Opening dataset")?,
        );
        let loaded = load_camera_dataset(vfs, &options)
            .await
            .context("Loading registered views")?;
        for warning in loaded.warnings {
            writeln!(std::io::stderr().lock(), "Dataset warning: {warning}")?;
        }
        let scene = loaded.dataset;
        let mut views = Vec::new();
        if args.eval_split_every.is_none() {
            views.extend(scene.train.views.iter());
        }
        if let Some(eval) = &scene.eval {
            views.extend(eval.views.iter());
        }
        views.sort_by(|a, b| a.image.path().cmp(b.image.path()));
        if let Some(limit) = args.view_limit {
            views.truncate(limit.get());
        }
        ensure!(
            !views.is_empty(),
            "No registered views in requested selection"
        );

        let reader = tokio::io::BufReader::new(
            tokio::fs::File::open(&args.ply)
                .await
                .context("Opening Gaussian PLY")?,
        );
        let model = brush_serde::load_splat_from_ply(reader, None)
            .await
            .context("Reading Gaussian PLY")?;
        let count = model.data.num_splats();
        ensure!(
            count > 0
                && count == model.meta.total_splats as usize
                && model.data.log_scales.is_some()
                && model.data.rotations.is_some()
                && model.data.raw_opacities.is_some()
                && model
                    .data
                    .sh_coeffs
                    .as_ref()
                    .is_some_and(|sh| sh.len() == count * 48),
            "Expected a complete trained SH3 PLY with scales, rotations and opacities"
        );
        let device = brush_process::burn_init_setup().await;
        let splats = model.data.into_splats(
            &device,
            model.meta.render_mode.unwrap_or(SplatRenderMode::Default),
        );
        let n = views.len();
        let mut psnr_sum = 0.0f32;
        let mut ssim_sum = 0.0f32;
        let mut ssim_views = 0usize;
        for (index, view) in views.into_iter().enumerate() {
            let path = view.image.path();
            let (image, foreground) = view
                .image
                .load_for_training()
                .await
                .with_context(|| format!("Loading {}", path.display()))?;
            let (width, height) = (image.width(), image.height());
            let sample = eval_stats(
                splats.clone(),
                &view.camera,
                image,
                view.image.alpha_mode(),
                foreground,
                &device,
            )
            .await
            .with_context(|| format!("Evaluating {}", path.display()))?;
            let psnr = sample.psnr.into_scalar_async::<f32>().await?;
            let ssim = if let Some(s) = sample.ssim {
                let value = s.into_scalar_async::<f32>().await?;
                ensure!(value.is_finite(), "Non-finite SSIM for {}", path.display());
                ssim_sum += value;
                ssim_views += 1;
                Some(value)
            } else {
                None
            };
            ensure!(psnr.is_finite(), "Non-finite PSNR for {}", path.display());
            psnr_sum += psnr;
            println!(
                "{}",
                json!({"view": index + 1, "image": path, "width": width, "height": height, "psnr_db": psnr, "ssim": ssim})
            );
        }
        println!(
            "{}",
            json!({
                "views": n, "splats": splats.num_splats(), "sh_degree": splats.sh_degree(),
                "max_resolution": args.max_resolution, "eval_split_every": options.eval_split_every,
                "mean_psnr_db": psnr_sum / n as f32, "ssim_views": ssim_views,
                "mean_ssim": (ssim_views > 0).then(|| ssim_sum / ssim_views as f32)
            })
        );
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
fn main() -> anyhow::Result<()> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(native::run())
}

#[cfg(target_family = "wasm")]
fn main() {}
