use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use brush_dataset::{load_camera_dataset, scene::SceneView};
use brush_render::{
    camera::{Camera, focal_to_fov},
    gaussian_splats::{SplatRenderMode, Splats, TextureMode, render_splats},
    kernels::camera_model::CameraModel,
};
use brush_vfs::BrushVfs;
use glam::{Mat4, UVec2, Vec3};
use serde_json::{Value, json};

#[derive(clap::Args)]
pub struct DepthExport {
    /// Trained Gaussian PLY in the dataset coordinate system.
    #[arg(long)]
    pub ply: PathBuf,
    /// Local dataset containing registered cameras and source images.
    #[arg(long)]
    pub dataset: PathBuf,
    /// New or empty directory for depth, alpha and manifest.json.
    #[arg(long)]
    pub output: PathBuf,
    /// Maximum long edge of a rendered view, in pixels.
    #[arg(long, default_value_t = 1920, value_parser = clap::value_parser!(u32).range(1..))]
    pub max_resolution: u32,
}

impl DepthExport {
    pub async fn run(&self) -> Result<()> {
        fs::create_dir_all(&self.output).context("Creating depth output directory")?;
        ensure!(
            fs::read_dir(&self.output)?.next().transpose()?.is_none(),
            "Depth output directory must be empty"
        );
        let options = crate::config::TrainStreamConfig::default().load_config;
        let vfs = Arc::new(
            BrushVfs::from_path(&self.dataset)
                .await
                .context("Opening camera dataset")?,
        );
        let loaded = load_camera_dataset(vfs, &options)
            .await
            .context("Loading registered views")?;
        for warning in loaded.warnings {
            log::warn!("{warning}");
        }
        let scene = loaded.dataset;
        let mut views: Vec<_> = scene
            .train
            .views
            .iter()
            .chain(scene.eval.iter().flat_map(|s| s.views.iter()))
            .collect();
        views.sort_by(|a, b| a.image.path().cmp(b.image.path()));
        views.dedup_by(|a, b| a.image.path() == b.image.path() && a.camera == b.camera);
        ensure!(!views.is_empty(), "No registered views for depth export");

        let reader = tokio::io::BufReader::new(
            tokio::fs::File::open(&self.ply)
                .await
                .context("Opening Gaussian PLY")?,
        );
        let model = brush_serde::load_splat_from_ply(reader, None)
            .await
            .context("Reading Gaussian PLY")?;
        ensure!(
            model.data.num_splats() > 0
                && model.data.log_scales.is_some()
                && model.data.rotations.is_some()
                && model.data.raw_opacities.is_some(),
            "Expected a trained Gaussian PLY with scales, rotations and opacity"
        );
        let device = crate::burn_init_setup().await;
        let splats = model.data.into_splats(
            &device,
            model.meta.render_mode.unwrap_or(SplatRenderMode::Default),
        );

        // Exclusive creation also prevents simultaneous exports into the same directory.
        fs::create_dir(self.output.join("depth"))?;
        fs::create_dir(self.output.join("alpha"))?;
        let mut frames = Vec::with_capacity(views.len());
        for (index, view) in views.into_iter().enumerate() {
            let frame = self
                .write_view(index + 1, view, &splats)
                .await
                .with_context(|| {
                    format!(
                        "Exporting depth view {} ({})",
                        index + 1,
                        view.image.path().display()
                    )
                })?;
            frames.push(frame);
        }
        let manifest = json!({
            "version": 1, "depth_type": "expected_camera_z", "units": "dataset",
            "camera_model": "pinhole", "camera_axes": "x right, y down, z forward",
            "pixel_center_offset": 0.5, "frames": frames
        });
        let temp = self.output.join("manifest.json.tmp");
        fs::write(&temp, serde_json::to_vec_pretty(&manifest)?)?;
        fs::rename(temp, self.output.join("manifest.json"))?;
        log::info!("Exported {} depth views", frames.len());
        Ok(())
    }

    async fn write_view(&self, id: usize, view: &SceneView, splats: &Splats) -> Result<Value> {
        let (w, h) = view
            .image
            .dimensions()
            .await
            .context("Reading image dimensions")?;
        ensure!(w > 0 && h > 0, "Empty image");
        let size = UVec2::new(w, h);
        let scale =
            f64::from(self.max_resolution.min(size.max_element())) / f64::from(size.max_element());
        let size = UVec2::new(
            (f64::from(w) * scale).round() as u32,
            (f64::from(h) * scale).round() as u32,
        )
        .max(UVec2::ONE);
        // Keep the source lens' focal lengths when creating a rectilinear view,
        // including for fisheyes whose original field of view exceeds 180 degrees.
        let focal = view.camera.focal(size);
        ensure!(
            view.camera.is_valid() && focal.is_finite() && focal.min_element() > 0.,
            "Invalid camera intrinsics or pose"
        );
        let camera = Camera {
            fov_x: focal_to_fov(focal.x.into(), size.x, &CameraModel::Pinhole),
            fov_y: focal_to_fov(focal.y.into(), size.y, &CameraModel::Pinhole),
            ..view.camera.with_pinhole()
        };
        let (image, _) = render_splats(
            splats.clone(),
            &camera,
            size,
            Vec3::ZERO,
            None,
            TextureMode::FloatDepth,
        )
        .await;
        let data = image
            .into_data_async()
            .await
            .context("Reading rendered depth")?;
        let pixels = data
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("Reading float pixels: {e:?}"))?;
        ensure!(
            pixels.len() == size.x as usize * size.y as usize * 5,
            "Unexpected RGB, alpha and depth shape"
        );
        let depth_file = format!("depth/{id:06}.npy");
        let alpha_file = format!("alpha/{id:06}.npy");
        write_npy(
            File::create_new(self.output.join(&depth_file)).context("Creating depth array")?,
            size,
            pixels.chunks_exact(5).map(|p| {
                if p[3] > 0. && p[4].is_finite() && p[4] > 0. {
                    p[4]
                } else {
                    0.
                }
            }),
        )?;
        write_npy(
            File::create_new(self.output.join(&alpha_file)).context("Creating alpha array")?,
            size,
            pixels.chunks_exact(5).map(|p| p[3]),
        )?;
        let k = camera.build_pinhole_params(size);
        let w2c = Mat4::from(camera.world_to_local())
            .transpose()
            .to_cols_array_2d();
        Ok(json!({
            "source_image": view.image.path().to_string_lossy().replace('\\', "/"),
            "depth": depth_file, "alpha": alpha_file, "width": size.x, "height": size.y,
            "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "world_to_camera": w2c
        }))
    }
}

/// NPY v1.0, little-endian f32, C-contiguous [height, width].
fn write_npy(output: impl Write, size: UVec2, values: impl Iterator<Item = f32>) -> Result<()> {
    let mut out = BufWriter::new(output);
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}",
        size.y, size.x
    );
    let padding = (10 + header.len() + 1).next_multiple_of(64) - (10 + header.len() + 1);
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');
    out.write_all(b"\x93NUMPY\x01\x00")?;
    out.write_all(&u16::try_from(header.len())?.to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_keeps_float_values_and_propagates_partial_write_errors() {
        let size = UVec2::new(2, 1);
        let values = [1.25f32, 0.0];
        let mut bytes = Vec::new();
        write_npy(&mut bytes, size, values.into_iter()).unwrap();
        let header_end = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        assert_eq!(header_end % 64, 0);
        assert!(bytes[..header_end].ends_with(b"\n"));
        assert_eq!(
            bytes[header_end..],
            [1.25f32.to_le_bytes(), 0f32.to_le_bytes()].concat()
        );
        let mut truncated = vec![0u8; header_end + 4];
        assert!(write_npy(&mut truncated[..], size, values.into_iter()).is_err());
    }
}
