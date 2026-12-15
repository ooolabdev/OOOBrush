use std::sync::Arc;

use brush_async::Actor;
use burn::tensor::TensorData;
use rand::{SeedableRng, seq::SliceRandom};
use tokio::sync::{Mutex, Semaphore, mpsc};

use crate::{
    config::LoadDatasetConfig,
    scene::{Scene, SceneBatch, view_to_packed_data},
};

/// Shared cache of GPU-ready scene batches. Each slot holds at most one
/// batch; once the running total passes `budget_bytes`, new batches bypass
/// the cache and just get re-decoded + re-packed on every visit.
///
/// Caching the packed batch (instead of the decoded `DynamicImage`) skips
/// the per-hit decode → premultiply → repack work. Cached buffers are put
/// behind a refcount first (see `share_packed`), so a hit doesn't copy the
/// pixels either: it hands out a view of the same allocation.
struct BatchCache {
    slots: Vec<Option<Arc<SceneBatch>>>,
    used_bytes: u64,
    budget_bytes: u64,
}

impl BatchCache {
    fn new(n_views: usize, budget_bytes: u64) -> Self {
        Self {
            slots: vec![None; n_views],
            used_bytes: 0,
            budget_bytes,
        }
    }

    fn get(&self, index: usize) -> Option<Arc<SceneBatch>> {
        self.slots[index].clone()
    }

    /// Whether `insert` would take this batch: nothing cached for the view
    /// yet, and it still fits the budget. Checked before caching so the
    /// packed bytes only get shared when they're actually going to be kept.
    ///
    /// Tracks exact bytes: rounding to whole MB let sub-MB images slip in
    /// for free and bypass the budget entirely.
    fn admits(&self, index: usize, batch: &SceneBatch) -> bool {
        self.slots[index].is_none() && self.used_bytes + batch.packed_bytes() < self.budget_bytes
    }

    fn insert(&mut self, index: usize, batch: Arc<SceneBatch>) {
        if !self.admits(index, &batch) {
            return;
        }
        self.used_bytes += batch.packed_bytes();
        self.slots[index] = Some(batch);
    }
}

pub struct SceneLoader {
    rx: mpsc::Receiver<std::io::Result<SceneBatch>>,
    // Owns the loader actor threads. Dropping cancels them; their
    // senders then drop, the channel closes, and `next_batch` returns.
    _actors: Vec<Actor>,
}

impl SceneLoader {
    pub fn new(scene: &Scene, seed: u64, config: &LoadDatasetConfig) -> Self {
        // Prefetch buffer: at most 4 batches ahead of the trainer.
        // Two tasks per actor share this buffer so one task's I/O can
        // overlap with the other's decode + GPU upload.
        let (tx, rx) = mpsc::channel(4);

        // Fan out only as many loaders as we have real parallelism.
        // Wasm shares one JS event loop, so extra actors just add
        // contention without overlapping I/O.
        // For matched GPU benchmarks, one producer replays the same seeded
        // view order independently of I/O timings and native thread count.
        let replay = std::env::var("BRUSH_VRAM_SERIAL_LOADER").as_deref() == Ok("1");
        let n_actors = if replay || cfg!(target_family = "wasm") {
            1
        } else {
            std::thread::available_parallelism().map_or(8, |p| p.get())
        };
        let tasks_per_actor = if replay { 1 } else { 2 };

        let views = scene.views.clone();
        // Strict JPEGs need a complete native decode (rather than scaled
        // IDCT). Bound concurrent strict decodes without throttling the
        // ordinary fast path or changing its batch cache.
        let foreground_limit = views
            .iter()
            .any(|v| v.image.has_foreground_mask())
            .then(|| Arc::new(Semaphore::new(2)));
        let cache = Arc::new(Mutex::new(BatchCache::new(
            views.len(),
            config.max_scene_batch_cache_size,
        )));

        let mut task_idx: u64 = 0;
        let actors: Vec<Actor> = (0..n_actors)
            .map(|i| {
                let actor = Actor::new(&format!("dataloader-{i}"));
                for _ in 0..tasks_per_actor {
                    let views = views.clone();
                    let cache = cache.clone();
                    let tx = tx.clone();
                    let foreground_limit = foreground_limit.clone();
                    let task_seed = seed.wrapping_add(task_idx);
                    task_idx += 1;
                    actor
                        .run(move || run_loader(views, cache, tx, task_seed, foreground_limit))
                        .detach();
                }
                actor
            })
            .collect();

        Self {
            rx,
            _actors: actors,
        }
    }

    pub async fn next_batch(&mut self) -> std::io::Result<SceneBatch> {
        self.rx
            .recv()
            .await
            .ok_or_else(|| std::io::Error::other("Scene loader channel closed unexpectedly"))?
    }
}

async fn run_loader(
    views: Arc<Vec<crate::scene::SceneView>>,
    cache: Arc<Mutex<BatchCache>>,
    tx: mpsc::Sender<std::io::Result<SceneBatch>>,
    seed: u64,
    foreground_limit: Option<Arc<Semaphore>>,
) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut shuffled: Vec<usize> = Vec::new();

    loop {
        if shuffled.is_empty() {
            shuffled = (0..views.len()).collect();
            shuffled.shuffle(&mut rng);
        }
        let index = shuffled.pop().expect("Need at least one view in dataset");
        let view = &views[index];

        let cached = cache.lock().await.get(index);

        let batch = if let Some(batch) = cached {
            // The cached buffer is refcounted, so this is a pointer bump
            // rather than a copy of the whole image.
            batch.as_ref().clone()
        } else {
            let permit = if let Some(limit) = &foreground_limit
                && view.image.has_foreground_mask()
            {
                Some(
                    limit
                        .acquire()
                        .await
                        .expect("strict decode semaphore is never closed"),
                )
            } else {
                None
            };
            let (raw, foreground) = match view.image.load_for_training().await {
                Ok(data) => data,
                Err(error) => {
                    let _ = tx
                        .send(Err(std::io::Error::other(format!(
                            "Failed to load training image {}: {error}",
                            view.image.path().display()
                        ))))
                        .await;
                    return;
                }
            };
            let geometry = match view
                .image
                .load_geometry_with_foreground(raw.width(), raw.height(), foreground.as_ref())
                .await
            {
                Ok(maps) => maps,
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
            };
            let (img_packed, has_alpha) = view_to_packed_data(raw, view.image.alpha_mode());
            let mut batch = SceneBatch {
                img_packed,
                foreground,
                geometry,
                has_alpha,
                alpha_mode: view.image.alpha_mode(),
                camera: view.camera,
            };
            drop(permit);

            let mut cache = cache.lock().await;
            if cache.admits(index, &batch) {
                // Share the pixels before caching: this hand-off and every
                // later hit then costs a refcount instead of a full copy.
                batch.img_packed = share_packed(batch.img_packed);
                batch.foreground = batch.foreground.map(|mut foreground| {
                    foreground.codes = share_packed(foreground.codes);
                    foreground
                });
                batch.geometry.depth = batch.geometry.depth.map(share_packed);
                batch.geometry.normals = batch.geometry.normals.map(share_packed);
                batch.geometry.free_space = batch
                    .geometry
                    .free_space
                    .map(|(planes, channels)| (planes, share_packed(channels)));
                cache.insert(index, Arc::new(batch.clone()));
            }
            batch
        };

        if tx.send(Ok(batch)).await.is_err() {
            break;
        }
        brush_async::yield_now().await;
    }
}

/// Move the packed pixels behind a refcount, so cloning the batch out of the
/// cache doesn't copy them. Uploading to the GPU is unaffected: that copies
/// into a staging buffer either way.
fn share_packed(data: TensorData) -> TensorData {
    TensorData::from_bytes(data.bytes.shared(), data.shape, data.dtype)
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::scene::{LoadImage, SceneView};
    use brush_render::camera::Camera;
    use brush_vfs::BrushVfs;
    use image::{GrayImage, Luma, Rgb, RgbImage};

    #[tokio::test]
    async fn strict_validity_is_cached_counted_and_load_errors_reach_the_trainer() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        RgbImage::from_pixel(16, 12, Rgb([90, 100, 120]))
            .save(root.join("image.png"))
            .unwrap();
        let sidecar = root.join("valid.png");
        GrayImage::from_fn(16, 12, |x, _| Luma([if x < 2 { 0 } else { 255 }]))
            .save(&sidecar)
            .unwrap();
        let vfs = Arc::new(BrushVfs::from_path(root).await.unwrap());
        let image = LoadImage::new(vfs, "image.png".into(), None, 16, None, false)
            .with_foreground_mask("valid.png".into())
            .await
            .unwrap();
        let views = Arc::new(vec![SceneView {
            image,
            camera: Camera::default(),
        }]);
        let cache = Arc::new(Mutex::new(BatchCache::new(1, 1 << 20)));
        let (tx, mut rx) = mpsc::channel(1);
        let loader = tokio::spawn(run_loader(
            views.clone(),
            cache.clone(),
            tx,
            7,
            Some(Arc::new(Semaphore::new(2))),
        ));
        let first = rx.recv().await.unwrap().unwrap();
        let second = rx.recv().await.unwrap().unwrap();
        assert!(!first.has_alpha);
        assert_eq!(first.img_size(), [12, 16]);
        assert_eq!(first.packed_bytes(), 16 * 12 * 8);
        let first = first.foreground.unwrap();
        let second = second.foreground.unwrap();
        assert_eq!(first.codes, second.codes);
        assert_eq!(first.valid_count, 14 * 12);
        assert_eq!(cache.lock().await.used_bytes, 16 * 12 * 8);
        drop(rx);
        loader.await.unwrap();

        // A previously matched sidecar disappearing during a load must
        // propagate a real error instead of becoming an all-valid view.
        std::fs::remove_file(sidecar).unwrap();
        let (tx, mut rx) = mpsc::channel(1);
        let cache = Arc::new(Mutex::new(BatchCache::new(1, 0)));
        run_loader(views, cache, tx, 7, Some(Arc::new(Semaphore::new(2)))).await;
        let error = rx.recv().await.unwrap().unwrap_err();
        assert!(error.to_string().contains("Foreground mask"), "{error}");
    }
}
