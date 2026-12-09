//! Exact path binding for the strict foreground protocol. Suffix guessing
//! and case-folded collisions are unsafe for independent validity masks.

use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::Arc,
};

use brush_vfs::BrushVfs;

use crate::{
    config::LoadDatasetConfig,
    formats::{FormatError, find_mask_in},
    scene::LoadImage,
};

pub(super) struct StrictColmapFiles {
    files: HashMap<String, PathBuf>,
}

fn relative_name(name: &str) -> Result<String, FormatError> {
    let relative = name.replace('\\', "/");
    let windows_drive = relative
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphabetic)
        && relative.as_bytes().get(1) == Some(&b':');
    if windows_drive
        || relative
            .split('/')
            .any(|part| matches!(part, "" | "." | ".."))
    {
        return Err(invalid(format!("invalid relative file name '{name}'")));
    }
    Ok(relative)
}

fn invalid(message: impl std::fmt::Display) -> FormatError {
    FormatError::InvalidFormat(format!("Strict foreground: {message}"))
}

impl StrictColmapFiles {
    pub(super) fn new(vfs: &BrushVfs) -> Result<Self, FormatError> {
        let mut files = HashMap::new();
        let mut folded = HashSet::new();
        for path in vfs.raw_file_paths() {
            let name = relative_name(
                path.to_str()
                    .ok_or_else(|| invalid("non-UTF-8 dataset path"))?,
            )?;
            let key = name.to_lowercase();
            if ["images/", "foreground_masks/", "sparse/0/"]
                .iter()
                .any(|prefix| key.starts_with(prefix))
            {
                if !folded.insert(key) {
                    return Err(invalid(format!(
                        "duplicate or case-colliding path '{name}'"
                    )));
                }
                files.insert(name, path.clone());
            }
        }
        Ok(Self { files })
    }

    pub(super) fn model_paths(&self) -> Result<(PathBuf, PathBuf), FormatError> {
        for extension in ["bin", "txt"] {
            let cameras = self.files.get(&format!("sparse/0/cameras.{extension}"));
            let images = self.files.get(&format!("sparse/0/images.{extension}"));
            if let (Some(cameras), Some(images)) = (cameras, images) {
                return Ok((cameras.clone(), images.clone()));
            }
        }
        Err(invalid(
            "--foreground-masks requires a COLMAP model at sparse/0 and images/",
        ))
    }

    /// Check the complete registered set, not just the selected training
    /// subset. `OOOSplat` additionally seals the expected sidecar set and file
    /// identities; an absent, unpromised sidecar means the view is all valid.
    pub(super) async fn prepare_views(
        &self,
        vfs: &Arc<BrushVfs>,
        infos: &[colmap_reader::Image],
        config: &LoadDatasetConfig,
    ) -> Result<HashMap<String, LoadImage>, FormatError> {
        let mut registered = HashSet::new();
        let mut expected_sidecars = HashSet::new();
        let mut views = HashMap::new();
        let mut strict_count = 0usize;
        // A prepared dataset's legacy masks/ is a sibling of images/.
        // Don't mistake a subdirectory named masks inside a registered image
        // name (or a strict sidecar) for a legacy mask directory. Keep the
        // original legacy matching order and semantics within masks/.
        let legacy_masks: Vec<_> = vfs
            .iter_files()
            .filter(|candidate| {
                candidate
                    .iter()
                    .next()
                    .is_some_and(|dir| dir.eq_ignore_ascii_case("masks"))
            })
            .collect();
        for info in infos {
            let relative = relative_name(&info.name)?;
            if !registered.insert(relative.to_lowercase()) {
                return Err(invalid(format!("duplicate registered image '{relative}'")));
            }
            let image_name = format!("images/{relative}");
            let path = self
                .files
                .get(&image_name)
                .ok_or_else(|| invalid(format!("missing registered image '{image_name}'")))?;
            let mut image = LoadImage::new(
                vfs.clone(),
                path.clone(),
                find_mask_in(legacy_masks.iter().copied(), path).map(ToOwned::to_owned),
                config.max_resolution,
                config.alpha_mode,
                config.invert_masks,
            );
            let sidecar = format!("foreground_masks/{relative}.png");
            if let Some(path) = self.files.get(&sidecar) {
                image = image.with_foreground_mask(path.clone()).await?;
                strict_count += usize::from(image.has_foreground_mask());
            }
            expected_sidecars.insert(sidecar);
            views.insert(info.name.clone(), image);
        }
        if let Some(name) = self
            .files
            .keys()
            .filter(|name| {
                name.to_lowercase().starts_with("foreground_masks/")
                    && !expected_sidecars.contains(*name)
            })
            .min()
        {
            return Err(invalid(format!(
                "unknown foreground mask '{name}' (expected full registered image name plus .png)"
            )));
        }
        log::info!(
            "Strict foreground: {strict_count}/{} registered views have ignored pixels",
            infos.len()
        );
        Ok(views)
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use brush_render::AlphaMode;
    use image::{GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
    use std::path::Path;

    fn config(enabled: bool) -> LoadDatasetConfig {
        LoadDatasetConfig {
            max_frames: None,
            max_resolution: 32,
            eval_split_every: None,
            subsample_frames: None,
            subsample_points: None,
            alpha_mode: None,
            invert_masks: false,
            foreground_masks: enabled,
            units_per_meter: 1.0,
            max_scene_batch_cache_size: 0,
        }
    }

    fn fixture(root: &Path) {
        for dir in [
            "sparse/0",
            "sparse/1",
            "images/sub",
            "foreground_masks/sub",
            "masks",
        ] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        for dir in ["sparse/0", "sparse/1"] {
            std::fs::write(
                root.join(dir).join("cameras.txt"),
                "1 PINHOLE 32 24 30 30 16 12\n",
            )
            .unwrap();
        }
        let mut model = String::new();
        for (i, name) in [
            "a.jpg",
            "sub/a.jpg",
            "sub/a.png",
            "alpha.png",
            "legacy.png",
            "plain.png",
        ]
        .into_iter()
        .enumerate()
        {
            use std::fmt::Write;
            writeln!(model, "{} 1 0 0 0 {} 0 0 1 {name}\n", i + 1, i as f32 * 0.1).unwrap();
            let path = root.join("images").join(name);
            if ["sub/a.png", "alpha.png"].contains(&name) {
                RgbaImage::from_pixel(32, 24, Rgba([100, 80, 60, 64]))
                    .save(path)
                    .unwrap();
            } else {
                RgbImage::from_pixel(32, 24, Rgb([10, 20, 30]))
                    .save(path)
                    .unwrap();
            }
        }
        std::fs::write(root.join("sparse/0/images.txt"), model).unwrap();
        // Strict mode must not silently select an unrelated reconstruction.
        std::fs::write(
            root.join("sparse/1/images.txt"),
            (0..9)
                .map(|i| format!("{} 1 0 0 0 0 0 0 1 unrelated{i}.jpg\n\n", i + 1))
                .collect::<String>(),
        )
        .unwrap();
        for (name, cutoff) in [("sub/a.jpg.png", 4), ("sub/a.png.png", 8)] {
            GrayImage::from_fn(32, 24, |x, _| Luma([if x < cutoff { 0 } else { 255 }]))
                .save(root.join("foreground_masks").join(name))
                .unwrap();
        }
        GrayImage::from_pixel(32, 24, Luma([255]))
            .save(root.join("foreground_masks/plain.png.png"))
            .unwrap();
        GrayImage::from_pixel(32, 24, Luma([127]))
            .save(root.join("masks/legacy.png"))
            .unwrap();
    }

    async fn read(
        root: &Path,
        config: &LoadDatasetConfig,
    ) -> Result<crate::DatasetLoadResult, crate::formats::DatasetError> {
        crate::load_camera_dataset(Arc::new(BrushVfs::from_path(root).await.unwrap()), config).await
    }

    #[tokio::test]
    async fn strict_paths_mixed_views_preserve_roles_and_true_rgb() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path());
        let result = read(dir.path(), &config(true)).await.unwrap();
        assert_eq!(result.dataset.train.views.len(), 6);
        for view in result.dataset.train.views.iter() {
            let name = view.image.path().to_str().unwrap().replace('\\', "/");
            let (image, foreground) = view.image.load_for_training().await.unwrap();
            let has_alpha = image.color().has_alpha();
            match name.as_str() {
                "images/sub/a.jpg" => {
                    assert!(!has_alpha && foreground.is_some());
                    assert_eq!(foreground.unwrap().valid_count, 28 * 24);
                    assert_eq!(view.image.alpha_mode(), AlphaMode::Transparent);
                }
                "images/sub/a.png" => {
                    assert!(has_alpha && foreground.is_some());
                    assert_eq!(foreground.unwrap().valid_count, 24 * 24);
                    assert_eq!(image.to_rgba8().get_pixel(10, 0)[3], 64);
                    assert_eq!(view.image.alpha_mode(), AlphaMode::Transparent);
                }
                "images/alpha.png" => {
                    assert!(has_alpha && foreground.is_none());
                    assert_eq!(image.to_rgba8().get_pixel(0, 0)[3], 64);
                    assert_eq!(view.image.alpha_mode(), AlphaMode::Transparent);
                }
                "images/legacy.png" => {
                    assert!(has_alpha && foreground.is_none());
                    assert_eq!(image.to_rgba8().get_pixel(0, 0)[3], 127);
                    assert_eq!(view.image.alpha_mode(), AlphaMode::Masked);
                }
                "images/a.jpg" | "images/plain.png" => assert!(!has_alpha && foreground.is_none()),
                _ => panic!("unexpected image {name}"),
            }
        }
        // A no-flag dataset with these sidecars must not load them, or
        // accidentally treat their names as image or legacy-mask candidates.
        std::fs::remove_file(dir.path().join("sparse/1/cameras.txt")).unwrap();
        let old = read(dir.path(), &config(false)).await.unwrap();
        assert_eq!(old.dataset.train.views.len(), 6);
        assert!(
            old.dataset
                .train
                .views
                .iter()
                .all(|v| !v.image.has_foreground_mask())
        );
    }

    #[tokio::test]
    async fn unknown_sidecars_and_unselected_bad_masks_do_not_get_skipped() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path());
        let mut cfg = config(true);
        cfg.max_frames = Some(1);
        let unknown = dir.path().join("foreground_masks/orphan");
        std::fs::write(&unknown, b"unknown file").unwrap();
        let err = read(dir.path(), &cfg).await.err().unwrap().to_string();
        assert!(err.contains("unknown foreground mask"), "{err}");
        std::fs::remove_file(unknown).unwrap();
        let wrong = dir.path().join("foreground_masks/sub/a.png.png");
        GrayImage::from_pixel(31, 24, Luma([255]))
            .save(wrong)
            .unwrap();
        let err = read(dir.path(), &cfg).await.err().unwrap().to_string();
        assert!(err.contains("dimensions"), "{err}");
    }

    #[tokio::test]
    async fn strict_conflicts_and_missing_registered_images_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path());
        let root = dir.path();
        std::fs::create_dir(root.join("masks/sub")).unwrap();
        let conflict = root.join("masks/sub/a.png");
        GrayImage::from_pixel(32, 24, Luma([255]))
            .save(&conflict)
            .unwrap();
        let mut cfg = config(true);
        let err = read(root, &cfg).await.err().unwrap().to_string();
        assert!(err.contains("legacy masks/"), "{err}");
        std::fs::remove_file(conflict).unwrap();
        cfg.alpha_mode = Some(AlphaMode::Masked);
        let err = read(root, &cfg).await.err().unwrap().to_string();
        assert!(err.contains("Masked alpha mode"), "{err}");
        cfg.alpha_mode = None;
        std::fs::remove_file(root.join("images/sub/a.jpg")).unwrap();
        let err = read(root, &cfg).await.err().unwrap().to_string();
        assert!(err.contains("missing registered image"), "{err}");
    }

    #[tokio::test]
    async fn nested_registered_name_masks_is_not_a_legacy_mask_directory() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for dir in ["images/masks", "foreground_masks/masks", "sparse/0"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        std::fs::write(
            root.join("sparse/0/cameras.txt"),
            "1 PINHOLE 32 24 30 30 16 12\n",
        )
        .unwrap();
        std::fs::write(
            root.join("sparse/0/images.txt"),
            "1 1 0 0 0 0 0 0 1 masks/view.png\n\n",
        )
        .unwrap();
        RgbaImage::from_pixel(32, 24, Rgba([100, 80, 60, 64]))
            .save(root.join("images/masks/view.png"))
            .unwrap();
        GrayImage::from_fn(32, 24, |x, _| Luma([if x < 4 { 0 } else { 255 }]))
            .save(root.join("foreground_masks/masks/view.png.png"))
            .unwrap();
        let result = read(root, &config(true)).await.unwrap();
        let view = &result.dataset.train.views[0];
        assert_eq!(view.image.alpha_mode(), AlphaMode::Transparent);
        let (image, foreground) = view.image.load_for_training().await.unwrap();
        assert!(foreground.is_some());
        assert_eq!(image.to_rgba8().get_pixel(10, 0)[3], 64);
    }

    #[test]
    fn detects_duplicates_before_case_insensitive_vfs_collapses_them() {
        for second in [
            "foreground_masks/sub/one.jpg.png",
            "Foreground_Masks/Sub/ONE.JPG.PNG",
        ] {
            let vfs = BrushVfs::create_test_vfs(vec![
                "foreground_masks/sub/one.jpg.png".into(),
                second.into(),
            ]);
            assert_eq!(vfs.file_count(), 1);
            assert!(StrictColmapFiles::new(&vfs).is_err());
        }
        let vfs = BrushVfs::create_test_vfs(vec!["transforms.json".into()]);
        assert!(StrictColmapFiles::new(&vfs).unwrap().model_paths().is_err());
    }
}
