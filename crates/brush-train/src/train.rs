use std::f32::consts::FRAC_1_SQRT_2;

use crate::{
    adam_scaled::{AdamScaled, AdamState},
    compact_sh::CompactShGrad,
    config::{GeometryLossWeights, TrainConfig},
    geometry::GeometryStep,
    msg::{RefineStats, TrainStepStats},
    multinomial::multinomial_sample,
    quat_vec::quaternion_vec_multiply,
    splat_init::bounds_from_pos,
    stats::RefineRecord,
};
use brush_dataset::scene::SceneBatch;
use brush_loss::{ImageLossConfig, image_loss, image_loss_foreground};
use brush_render::bwd::render_splats_for_training;
use brush_render::gaussian_splats::Splats;
use brush_render::{AlphaMode, bounding_box::BoundingBox, sh::sh_coeffs_for_degree};
use burn::{
    module::Param,
    tensor::{
        Bool, Device, Distribution, Gradients, IndexingUpdateOp::Assign, Int, Tensor, TensorData,
        activation::sigmoid, s,
    },
};

use hashbrown::HashSet;
use rand::SeedableRng;
use tracing::{Instrument, trace_span};

pub const BOUND_PERCENTILE: f32 = 0.8;

const MIN_OPACITY: f32 = 1.0 / 255.0;

/// Fraction of training after which the Mip-Splatting 3D-filter floor stops
/// being recomputed and is held frozen (still applied), so splats settle
/// against a fixed target instead of chasing a moving floor.
const MIN_SCALE_FREEZE_FRAC: f32 = 0.9;

/// The three per-parameter Adam states of a [`Splats`] module, owned directly
/// so the trainer can update LR scaling every step and surgically edit the
/// momentum tensors during refine — all GPU-side, no record round-trips.
struct SplatOptim {
    adam: AdamScaled,
    transforms: AdamState<2>,
    sh_coeffs: AdamState<3>,
    opacities: AdamState<1>,
}

/// Step one parameter: pull its gradient, run Adam on the inner
/// (autodiff-free) tensor, and re-wrap tracking. Parameters without a
/// gradient this step are left untouched.
fn step_param<const D: usize>(
    adam: &AdamScaled,
    lr: f64,
    param: Param<Tensor<D>>,
    state: &mut AdamState<D>,
    grads: &mut Gradients,
    grad_sq_mean: Option<Tensor<D>>,
) -> Param<Tensor<D>> {
    param.map(|t| {
        let Some(grad) = t.grad_remove(grads) else {
            return t;
        };
        let stepped = adam.step(lr, t.inner(), &grad, grad_sq_mean, state);
        Tensor::from_inner(stepped).require_grad()
    })
}

pub struct SplatTrainer {
    config: TrainConfig,
    geometry_weights: Option<GeometryLossWeights>,
    /// Per-step multiplier of the exponential mean-LR schedule:
    /// `lr(n) = lr_mean * decay^(n-1)`.
    lr_mean_decay: f64,
    /// Per-column LR scales for `transforms` (`means(3) + rotations(4) +
    /// log_scales(3)`) with the mean columns zeroed, and a mask of those
    /// columns: the scheduled mean LR is mixed in on the device each step so
    /// the optimizer never waits on a host upload.
    lr_scaling_fixed: Tensor<2>,
    lr_mean_columns: Tensor<2>,
    refine_record: Option<RefineRecord>,
    optim: Option<SplatOptim>,
    ssim_enabled: bool,
    bounds: BoundingBox,
    step_count: u32,
    max_sh_degree: u32,
    rng: rand::rngs::StdRng,
    /// Per-train-view (world center, focal in px at native res) for the
    /// Mip-Splatting 3D filter. Empty disables it. The floor itself lives on
    /// the splats (recomputed at each refine), not here.
    view_cams: Vec<(glam::Vec3, f32)>,
    #[cfg(not(target_family = "wasm"))]
    lpips: Option<lpips::LpipsModel>,
}

fn inv_sigmoid(x: Tensor<1>) -> Tensor<1> {
    (x.clone() / (1.0f32 - x)).log()
}

/// Per-splat world-space scale floor for the Mip-Splatting 3D filter:
/// `f_i = sqrt(factor) · min_v(||mean_i - cam_v|| / focal_px_v)`. `means` and
/// the result are on the inner (non-autodiff) backend; `f` is a frozen
/// constant. Returns `None` if disabled or there are no cameras.
fn compute_min_scale(
    means: &Tensor<2>,
    view_cams: &[(glam::Vec3, f32)],
    factor: f32,
) -> Option<Tensor<1>> {
    if factor <= 0.0 || view_cams.is_empty() {
        return None;
    }
    let device = means.device();
    let n = means.dims()[0] as i32;

    let mut min_ratio: Option<Tensor<1>> = None;
    for (center, focal) in view_cams {
        let c = Tensor::<1>::from_floats([center.x, center.y, center.z], &device).reshape([1, 3]);
        let diff = means.clone() - c;
        let dist = diff.clone().mul(diff).sum_dim(1).sqrt().reshape([n]);
        let ratio = dist.div_scalar(focal.max(1e-6));
        min_ratio = Some(match min_ratio {
            Some(m) => m.min_pair(ratio),
            None => ratio,
        });
    }
    min_ratio.map(|r| r.mul_scalar(factor.sqrt()))
}

pub async fn get_splat_bounds(splats: Splats, percentile: f32) -> BoundingBox {
    let means: Vec<f32> = splats
        .means()
        .into_data_async()
        .await
        .expect("Failed to fetch splat data")
        .try_to_vec()
        .expect("Failed to get means");
    bounds_from_pos(percentile, &means)
}

impl SplatTrainer {
    pub fn new(config: &TrainConfig, device: &Device, bounds: BoundingBox) -> Self {
        Self::new_seeded(config, device, bounds, 42)
    }

    pub fn new_seeded(
        config: &TrainConfig,
        device: &Device,
        bounds: BoundingBox,
        seed: u64,
    ) -> Self {
        // The per-step decay reaching lr_mean_end at the last iteration. With
        // one iteration or fewer there is nothing to decay over (and the
        // exponent 1/iters would be undefined), so hold the LR.
        let decay = if config.total_train_iters > 1 {
            (config.lr_mean_end / config.lr_mean).powf(1.0 / config.total_train_iters as f64)
        } else {
            1.0
        };

        let ssim_enabled = config.ssim_weight > 0.0;

        // Optimizer state lives on the inner device.
        let opt_device = device.clone().inner();
        let (rot, scale) = (config.lr_rotation as f32, config.lr_scale as f32);
        let lr_scaling_fixed = Tensor::<1>::from_floats(
            [0.0, 0.0, 0.0, rot, rot, rot, rot, scale, scale, scale],
            &opt_device,
        )
        .reshape([1, 10]);
        let lr_mean_columns = Tensor::<1>::from_floats(
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &opt_device,
        )
        .reshape([1, 10]);

        // Growth is gated on the global iter. LOD phases run past
        // total_train_iters but their refines should never grow — clamp
        // here so growth_stop is never effectively past end-of-training,
        // and growth_start never past growth_stop.
        let mut config = config.clone();
        config.growth_stop_iter = config.growth_stop_iter.min(config.total_train_iters);
        config.growth_start_iter = config.growth_start_iter.min(config.growth_stop_iter);

        #[cfg(not(target_family = "wasm"))]
        let lpips = (config.lpips_loss_weight > 0.0).then(|| lpips::load_vgg_lpips(device));

        Self {
            config,
            geometry_weights: None,
            lr_mean_decay: decay,
            lr_scaling_fixed,
            lr_mean_columns,
            optim: None,
            refine_record: None,
            ssim_enabled,
            bounds,
            step_count: 0,
            max_sh_degree: 0,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            view_cams: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            lpips,
        }
    }

    /// Percentile bounding box of the splats, refreshed on each refine.
    pub fn bounds(&self) -> BoundingBox {
        self.bounds
    }

    /// Supply per-train-view (world center, focal-px at native res) to enable
    /// the Mip-Splatting 3D filter (gated on `config.min_scale_factor > 0`).
    pub fn set_view_cams(&mut self, view_cams: Vec<(glam::Vec3, f32)>) {
        self.view_cams = view_cams;
    }

    /// The process resolves switches once for the actual dataset, and supplies
    /// the same effective weights to every training/LOD phase. Low-level
    /// callers which do not supply weights retain the old map-driven default.
    pub fn with_geometry_weights(mut self, weights: GeometryLossWeights) -> Self {
        self.geometry_weights = Some(weights);
        self
    }

    pub async fn step(&mut self, batch: SceneBatch, splats: Splats) -> (Splats, TrainStepStats) {
        let update_sh = splats.sh_coeffs.val().is_require_grad();
        let mut splats = if !update_sh {
            splats
        } else if self.config.sh_storage.use_compact() {
            splats.with_packed_sh()
        } else {
            splats.with_unpacked_sh()
        };

        // Track max SH degree from the first splats we see.
        if self.step_count == 0 {
            self.max_sh_degree = splats.sh_degree();
        }
        self.step_count += 1;

        let [img_h, img_w] = batch.img_size();
        let camera = batch.camera;

        let device = splats.device();
        let has_alpha = batch.has_alpha;
        // GT lives on the GPU as packed `[H, W]` u32 (RGBA u8). All mixing
        // (bg compositing, alpha matching, mask) is folded into the loss
        // kernels; no f32 GT image is ever materialised here.
        // GT is pure data — never differentiated. Build it on the inner
        // backend so it doesn't inherit the autodiff device's residual
        // checkpointing flag (the LPIPS `unpack_gt_rgb` path, via
        // `unwrap_wgpu_int`, expects a clean Wgpu tensor).
        let gt_packed: Tensor<2, Int> =
            Tensor::from_data(batch.img_packed, &device.clone().inner());
        let foreground = batch.foreground.map(|foreground| {
            (
                Tensor::<2, Int>::from_data(foreground.codes, &device.clone().inner()),
                foreground.valid_count,
            )
        });
        assert!(
            foreground.is_none() || self.config.lpips_loss_weight <= 0.0,
            "LPIPS is not supported with strict foreground validity"
        );
        let img_size = glam::uvec2(img_w as u32, img_h as u32);
        let base = &self.config.background_color;
        let base_bg = glam::Vec3::new(base[0], base[1], base[2]);
        let background = sample_background_color(
            base_bg,
            self.config.background_noise_strength,
            &mut self.rng,
        );

        let median_scale = self.bounds.median_size();

        let lr_mean = self.config.lr_mean
            * self.lr_mean_decay.powi(self.step_count as i32 - 1)
            * median_scale as f64;
        let masked_alpha = batch.alpha_mode == AlphaMode::Masked;
        let do_alpha_match = has_alpha && !masked_alpha && self.config.match_alpha_weight > 0.0;

        // The optimizer runs with base LR 1 and these per-column scales.
        let lr_scaling =
            self.lr_scaling_fixed.clone() + self.lr_mean_columns.clone() * lr_mean as f32;

        let (
            mut grads,
            visible,
            opacities,
            num_visible,
            loss_inner,
            refine_weight,
            max_radius,
            coeffs_grad_sq,
            compact_sh,
        ) = {
            // The splats already carry their 3D-filter floor (set at refine);
            // the render path folds it in. Optimizer/refine work on raw params.
            let render_input = splats.clone();
            let geometry =
                GeometryStep::new(self.geometry_weights, self.step_count, &batch.geometry);
            let diff_out = render_splats_for_training(
                render_input,
                &camera,
                img_size,
                background,
                geometry.raster_pass(),
                self.config.compact_sh_gradients || self.config.sh_storage.use_compact(),
            )
            .instrument(trace_span!("Forward"))
            .await;

            let (pred_image, geometry_image) = geometry.split_render(diff_out.img);
            let refine_weight_holder = diff_out.refine_weight_holder;
            let visible = diff_out.visible;
            let max_radius = diff_out.max_radius;
            let opacities = diff_out.opacities;

            // RGB loss is `(1 - w) * L1 + (-w) * SSIM` per pixel. Bg
            // compositing always runs in the kernel; for synthesised opaque
            // alpha or zero bg it's a no-op. Mask multiplies the loss-map
            // by `gt.a`; for synthesised opaque alpha that's a no-op too.
            // Alpha matching needs a real alpha source (synthesised
            // a = 1 would pull predicted alpha to fully opaque); we feed
            // `pred` with 4 channels and the kernel's `c == 3` workgroup
            // emits `|pred.a - gt.a|` into the alpha channel.
            let (l1_w, ssim_w) = if self.ssim_enabled {
                (1.0 - self.config.ssim_weight, -self.config.ssim_weight)
            } else {
                (1.0, 0.0)
            };
            // Only composite when there's a real alpha channel and a non-zero
            // bg to mix in; the kernel skips the per-pixel `(1-a)*bg` math
            // entirely when this is None.
            let composite_bg = (has_alpha && background != glam::Vec3::ZERO).then_some(background);
            let cfg = ImageLossConfig {
                l1_weight: l1_w,
                ssim_weight: ssim_w,
                composite_bg,
                mask: masked_alpha,
                alpha_weight: if do_alpha_match {
                    self.config.match_alpha_weight
                } else {
                    0.0
                },
            };
            let rgb_loss = if let Some((codes, valid_count)) = &foreground {
                image_loss_foreground(
                    pred_image.clone(),
                    gt_packed.clone(),
                    codes.clone(),
                    *valid_count,
                    cfg,
                )
            } else {
                image_loss(pred_image.clone(), gt_packed.clone(), cfg)
            };
            // The kernel takes the RGBA image as rendered.
            // `loss` is only reassigned by the LPIPS path below, which is
            // compiled out on wasm — so `mut` is unused there.
            #[cfg_attr(target_family = "wasm", allow(unused_mut))]
            let mut loss = geometry
                .add_losses(
                    rgb_loss,
                    &splats,
                    &camera,
                    img_size,
                    geometry_image,
                    batch.geometry,
                    foreground.as_ref(),
                )
                .await;

            // LPIPS still needs an f32 RGB tensor for VGG. Materialising it
            // here costs ~99 MB at 4K, only when LPIPS is enabled.
            #[cfg(not(target_family = "wasm"))]
            if let Some(lpips) = &self.lpips {
                let gt_rgb = brush_loss::unpack_gt_rgb(gt_packed.clone(), composite_bg);
                let gt_rgb_diff: Tensor<3> = Tensor::from_inner(gt_rgb);
                loss = loss
                    + lpips.lpips(
                        pred_image.clone().slice(s![.., .., 0..3]).unsqueeze_dim(0),
                        gt_rgb_diff.unsqueeze_dim(0),
                    ) * self.config.lpips_loss_weight;
            }

            // Strip the autodiff graph off the loss so consumers can read the
            // scalar later without keeping the backward pass alive.
            let loss_inner = loss.clone().inner();
            if crate::vram_profile::enabled(self.step_count) {
                log::info!(
                    "Training projection: iteration={} splats={} visible={} intersections={}",
                    self.step_count,
                    splats.num_splats(),
                    diff_out.num_visible,
                    diff_out.num_intersections
                );
            }
            crate::vram_profile::sample(
                &device,
                self.step_count,
                "before-backward",
                splats.num_splats(),
            );
            let mut grads = splats.bwd_validate(loss).await;
            crate::vram_profile::sample(
                &device,
                self.step_count,
                "after-backward",
                splats.num_splats(),
            );

            let refine_weight = refine_weight_holder
                .grad_remove(&mut grads)
                .expect("XY gradients need to be calculated.")
                .without_autodiff();
            // Reduced in the backward off the compact rows, so the dense SH
            // gradient never gets squared just to be summed away.
            let (coeffs_grad_sq, compact_sh) = if let Some((holder, compact_from_global)) =
                diff_out.compact_sh_grad
            {
                let rows = holder
                    .grad_remove(&mut grads)
                    .expect("compact SH gradient missing from primary backward")
                    .without_autodiff();
                #[cfg(any(test, feature = "debug-validation"))]
                if brush_render::validation::enabled() {
                    brush_render::validation::validate_gradient(rows.clone(), "compact_sh_coeffs")
                        .await;
                }
                (
                    None,
                    Some(CompactShGrad {
                        rows,
                        compact_from_global,
                    }),
                )
            } else {
                (
                    diff_out
                        .coeffs_grad_sq_holder
                        .grad_remove(&mut grads)
                        .map(Tensor::without_autodiff),
                    None,
                )
            };

            (
                grads,
                visible,
                opacities,
                diff_out.num_visible,
                loss_inner,
                refine_weight,
                max_radius,
                coeffs_grad_sq,
                compact_sh,
            )
        };

        // The optimizer strips autodiff before stepping, so optimizer state
        // (scaling, momentum) lives on the inner device.
        let opt_device = device.clone().inner();
        let optimizer =
            self.optim.get_or_insert_with(|| {
                let sh_degree = splats.sh_degree();
                let num_coeffs = sh_coeffs_for_degree(sh_degree) as usize;

                // DC (band 0) uses full LR; bands 1+ are scaled down.
                let mut scales = vec![1.0f32; num_coeffs];
                let rest_scale = 1.0 / self.config.lr_coeffs_sh_scale;
                for s in &mut scales[1..] {
                    *s = rest_scale;
                }
                let sh_lr_scales = Tensor::<1>::from_floats(scales.as_slice(), &opt_device)
                    .reshape([1, num_coeffs as i32, 1]);

                SplatOptim {
                    adam: AdamScaled::new(1e-15),
                    transforms: AdamState::new(None, false),
                    sh_coeffs: AdamState::new(Some(sh_lr_scales), true),
                    opacities: AdamState::new(None, false),
                }
            });

        optimizer.transforms.scaling = Some(lr_scaling);

        crate::vram_profile::sample(&device, self.step_count, "before-adam", splats.num_splats());
        splats = trace_span!("Optimizer step").in_scope(|| {
            splats.transforms = trace_span!("Transforms step").in_scope(|| {
                step_param(
                    &optimizer.adam,
                    1.0,
                    splats.transforms,
                    &mut optimizer.transforms,
                    &mut grads,
                    None,
                )
            });
            splats.sh_coeffs = trace_span!("SH Coeffs step").in_scope(|| {
                if let Some(compact) = compact_sh {
                    if !update_sh {
                        return splats.sh_coeffs;
                    }
                    return splats.sh_coeffs.map(|t| {
                        let extra = t.grad_remove(&mut grads).map(Tensor::without_autodiff);
                        let values = compact.step(
                            &optimizer.adam,
                            self.config.lr_coeffs_dc,
                            t.inner(),
                            extra.as_ref(),
                            &mut optimizer.sh_coeffs,
                            self.config.sh_storage.quantize_momentum(),
                        );
                        Tensor::from_inner(values).require_grad()
                    });
                }
                step_param(
                    &optimizer.adam,
                    self.config.lr_coeffs_dc,
                    splats.sh_coeffs,
                    &mut optimizer.sh_coeffs,
                    &mut grads,
                    coeffs_grad_sq,
                )
            });
            splats.raw_opacities = trace_span!("Opacity step").in_scope(|| {
                step_param(
                    &optimizer.adam,
                    self.config.lr_opac,
                    splats.raw_opacities,
                    &mut optimizer.opacities,
                    &mut grads,
                    None,
                )
            });
            splats
        });
        crate::vram_profile::sample(&device, self.step_count, "after-adam", splats.num_splats());

        trace_span!("Housekeeping").in_scope(|| {
            // Refine state accumulates on the inner (non-autodiff) device.
            // Kept after the optimizer so it doesn't sit between the
            // backward's gradient gathers and the step that consumes them.
            let device = splats.device().inner();
            let record = self
                .refine_record
                .get_or_insert_with(|| RefineRecord::new(splats.num_splats(), &device));
            record.gather_stats(refine_weight, visible.clone(), max_radius);
        });

        // Noise uses the forward's floored opacities, without building an autodiff graph.
        let samples = Tensor::random(
            [splats.num_splats() as usize, 3],
            Distribution::Normal(0.0, 1.0),
            &splats.device().inner(),
        );

        splats.transforms = splats.transforms.map(|t| {
            let inner = t.inner();
            // Resolve random generation and views before the arithmetic so the
            // gate through means addition can fuse as one rank-2 expression.
            let means = inner.clone().slice(s![.., 0..3]);
            let opacities = opacities.unsqueeze_dim::<2>(1);
            let visible = visible.unsqueeze_dim::<2>(1);
            let inv_opac: Tensor<2> = 1.0 - opacities;
            let noise_weight = inv_opac.powi_scalar(150.0).clamp(0.0, 1.0) * visible;
            let noise_weight_means =
                noise_weight * (lr_mean as f32 * self.config.mean_noise_weight);
            let noise_m = (samples * noise_weight_means).clamp(-median_scale, median_scale);
            let noised_means = means + noise_m;
            let out = inner.slice_assign(s![.., 0..3], noised_means);
            Tensor::from_inner(out).require_grad()
        });

        let stats = TrainStepStats {
            num_visible,
            lr_mean,
            lr_rotation: self.config.lr_rotation,
            lr_scale: self.config.lr_scale,
            lr_coeffs: self.config.lr_coeffs_dc,
            lr_opac: self.config.lr_opac,
            loss: loss_inner,
        };

        (splats, stats)
    }

    pub async fn refine(&mut self, iter: u32, splats: Splats) -> (Splats, RefineStats) {
        self.refine_with_counts(iter, splats, |_, _| {}).await
    }

    /// Report each completed topology change and the size of an upcoming split.
    pub async fn refine_with_counts(
        &mut self,
        iter: u32,
        splats: Splats,
        mut report: impl FnMut(u32, Option<u32>),
    ) -> (Splats, RefineStats) {
        let progress = iter as f32 / self.config.total_train_iters.max(1) as f32;
        let compact = self.config.compact_sh_gradients || self.config.sh_storage.use_compact();
        if compact {
            // A high-visibility backward can leave several GiB of idle sort
            // and gradient pages. Refinement needs different allocation sizes.
            let device = splats.device();
            device.memory_cleanup();
            crate::vram_profile::event(&device, iter + 1, "refine-cleanup", splats.num_splats());
        }
        // Refine manipulates the canonical (un-floored) params, so bake the
        // current 3D-filter floor into them first — split/clone/prune then see
        // the splat's true scales with no double-apply. A freshly recomputed
        // floor is attached at the end (below), once positions/count are known.
        let splats = splats.bake_min_scale();
        let device = splats.device();

        let refiner = self
            .refine_record
            .take()
            .expect("Can only refine if refine stats are initialized");

        let max_allowed_bounds = self.bounds.extent.max_element() * 100.0;

        // If not refining, update splat to step with gradients applied.
        // Prune dead splats. This ALWAYS happen even if we're not "refining" anymore.
        let mut optim = self
            .optim
            .take()
            .expect("Can only refine after optimizer is initialized");
        let before_prune = TopologyRows::for_rows(
            &device,
            &splats,
            &optim,
            compact,
            splats.num_splats() as usize,
        );
        let alpha_mask = splats.opacities().lower_elem(MIN_OPACITY);
        let scales = splats.scales();

        // Note: we do NOT cull on a minimum scale. A genuinely flat splat
        // (a thin "pancake" representing a surface) legitimately has a tiny
        // smallest axis, so there's no correct min-scale threshold — the
        // non-finite check below still removes actually-degenerate splats.
        let scale_big = scales
            .greater_elem(max_allowed_bounds)
            .any_dim(1)
            .squeeze_dim(1);

        // Remove splats that are way out of bounds.
        let center = self.bounds.center;
        let bound_center =
            Tensor::<1>::from_floats([center.x, center.y, center.z], &device).reshape([1, 3]);
        let splat_dists = (splats.means() - bound_center).abs();
        let bound_mask = splat_dists
            .greater_elem(max_allowed_bounds)
            .any_dim(1)
            .squeeze_dim(1);

        // Prune parameter that's NaN.
        fn row_non_finite(t: &Tensor<2>) -> Tensor<1, Bool> {
            t.clone().is_finite().bool_not().any_dim(1).squeeze_dim(1)
        }
        let non_finite_mask =
            if self.config.compact_sh_gradients || self.config.sh_storage.use_compact() {
                brush_render::refine_mask::non_finite_rows(&splats)
            } else {
                let transforms_bad = row_non_finite(&splats.transforms.val());
                let sh_bad = row_non_finite(&splats.sh_coeffs.val().flatten(1, 2));
                let opac_bad = row_non_finite(&splats.raw_opacities.val().unsqueeze_dim(1));
                transforms_bad.bool_or(sh_bad).bool_or(opac_bad)
            };
        let num_pruned_non_finite = non_finite_mask
            .clone()
            .int()
            .sum()
            .into_scalar_async::<i32>()
            .await
            .expect("Failed to count non-finite splats") as u32;

        let prune_mask = alpha_mask
            .bool_or(scale_big)
            .bool_or(bound_mask)
            .bool_or(non_finite_mask);

        let (mut splats, refiner, pruned_count) = prune_points(
            splats,
            &mut optim,
            refiner,
            prune_mask,
            compact,
            before_prune,
        )
        .await;
        crate::vram_profile::event(&device, iter + 1, "after-prune", splats.num_splats());
        if pruned_count > 0 {
            report(splats.num_splats(), None);
        }
        let mut split_inds = HashSet::new();

        // Always replace dead gaussians, so that the pruned budget is reused.
        if pruned_count > 0 {
            // Replacement weighting: opacity × visibility.
            let vis_f = refiner.vis_mask().float();
            let resampled_weights = splats.opacities() * vis_f.clone();
            let resampled_weights = resampled_weights
                .into_data_async()
                .await
                .expect("Failed to get weights")
                .try_into_vec::<f32>()
                .expect("Failed to read weights");
            let resampled_inds =
                multinomial_sample(&mut self.rng, &resampled_weights, pruned_count);
            split_inds.extend(resampled_inds);
        }

        // Force-split splats that are too big on screen (every refine). Rather
        // than killing them (the old `kill_at_screen_size`), we split them and
        // shrink the children down to `split_at_screen_size` on screen — see
        // `refine_splats`. Capped by the remaining `max_splats` budget.
        let pre_oversized = split_inds.len();
        let room_after_replacements = self
            .config
            .max_splats
            .saturating_sub(splats.num_splats().saturating_add(split_inds.len() as u32));
        if self.config.split_at_screen_size > 0.0 && room_after_replacements > 0 && compact {
            collect_oversized_rows(
                &refiner,
                self.config.split_at_screen_size,
                &mut split_inds,
                room_after_replacements as usize,
            )
            .await;
        } else if self.config.split_at_screen_size > 0.0 && room_after_replacements > 0 {
            let oversized = refiner.above_screen_size(self.config.split_at_screen_size);
            let oversized_inds = oversized.argwhere_async().await;
            if oversized_inds.dims()[0] > 0 {
                let oversized_inds = oversized_inds
                    .squeeze_dim::<1>(1)
                    .into_data_async()
                    .await
                    .expect("Failed to get oversized indices")
                    .try_into_vec::<i32>()
                    .expect("Failed to read oversized indices");
                let mut budget = room_after_replacements;
                for ind in oversized_inds {
                    if budget == 0 {
                        break;
                    }
                    if split_inds.insert(ind) {
                        budget -= 1;
                    }
                }
            }
        }
        let num_split_oversized = (split_inds.len() - pre_oversized) as u32;

        let pre_high_grad = split_inds.len();
        let headroom = self
            .config
            .max_splats
            .saturating_sub(splats.num_splats().saturating_add(split_inds.len() as u32));
        if headroom > 0
            && iter >= self.config.growth_start_iter
            && iter < self.config.growth_stop_iter
        {
            let above_threshold = refiner.above_threshold(self.config.growth_grad_threshold);

            let threshold_count = above_threshold
                .clone()
                .int()
                .sum()
                .into_scalar_async::<i32>()
                .await
                .expect("Failed to get threshold") as u32;

            let grow_count =
                (threshold_count as f32 * self.config.growth_select_fraction).round() as u32;

            let sample_high_grad = grow_count.saturating_sub(pruned_count);

            // Saturating — cur_splats can exceed max_splats if the scene
            // was loaded above cap, and the u32 underflow would request
            // ~4B new splats.
            let grow_count = sample_high_grad.min(headroom);

            // If still growing, sample from indices which are over the threshold.
            if grow_count > 0 {
                let weights = above_threshold.float() * refiner.refine_weight_norm.clone();
                let weights = weights
                    .into_data_async()
                    .await
                    .expect("Failed to get weights")
                    .try_into_vec::<f32>()
                    .expect("Failed to read weights");
                let growth_inds = multinomial_sample(&mut self.rng, &weights, grow_count);
                split_inds.extend(growth_inds);
            }
        }

        let num_split_high_grad = (split_inds.len() - pre_high_grad) as u32;
        let refine_count = split_inds.len();
        let topology = TopologyRows::for_rows(
            &device,
            &splats,
            &optim,
            compact,
            splats.num_splats() as usize + refine_count,
        );
        // Per-splat max on-screen extent, used by `refine_splats` to cap the
        // split shrink so oversized splats' children land at `split_at_screen_size`.
        let screen_sizes = refiner.max_screen_size;
        drop((refiner.vis_weight, refiner.refine_weight_norm));
        if refine_count > 0 {
            let current = splats.num_splats();
            if topology.0.is_some() {
                topology.finish();
                crate::vram_profile::event(&device, iter + 1, "before-topology-split", current);
            }
            report(current, Some(current + refine_count as u32));
        }
        splats = self.refine_splats(
            &device,
            optim,
            splats,
            split_inds,
            screen_sizes,
            iter,
            topology,
        );
        if refine_count > 0 {
            // The split's temporary parent/child tensors have dropped. Release
            // their pages before the bounds readback requests a staging buffer.
            topology.finish();
        }
        crate::vram_profile::event(&device, iter + 1, "after-split", splats.num_splats());
        if refine_count > 0 {
            report(splats.num_splats(), None);
        }

        // Update current bounds based on the splats.
        self.bounds = get_splat_bounds(splats.clone(), BOUND_PERCENTILE).await;
        device.memory_cleanup();

        // Recompute the per-splat 3D-filter floor against the new positions/
        // count and attach it — the floor is part of the splat from here until
        // the next refine. Past the freeze fraction we stop refreshing and leave
        // it baked in, so the tail settles against fixed params.
        if progress < MIN_SCALE_FREEZE_FRAC {
            // `splats` is already on the inner backend here, so `means()` is too.
            // No-op when there are no view cameras (e.g. unit tests).
            let means = splats.means();
            if let Some(f) =
                compute_min_scale(&means, &self.view_cams, self.config.min_scale_factor)
            {
                splats = splats.with_min_scale(f);
            }
        }

        let splat_count = splats.num_splats();

        (
            splats,
            RefineStats {
                num_added: refine_count as u32,
                num_split_oversized,
                num_split_high_grad,
                num_pruned: pruned_count,
                num_pruned_non_finite,
                total_splats: splat_count,
            },
        )
    }

    fn refine_splats(
        &mut self,
        device: &Device,
        mut optim: SplatOptim,
        mut splats: Splats,
        split_inds: HashSet<i32>,
        screen_sizes: Tensor<1>,
        iter: u32,
        topology: TopologyRows<'_>,
    ) -> Splats {
        let refine_count = split_inds.len();

        if refine_count > 0 {
            let refine_inds = Tensor::from_data(
                TensorData::new(split_inds.into_iter().collect::<Vec<_>>(), [refine_count]),
                device,
            );

            let cur_transforms = splats.transforms.val().select(0, refine_inds.clone());
            let cur_means = cur_transforms.clone().slice(s![.., 0..3]);
            let cur_rots_raw = cur_transforms.clone().slice(s![.., 3..7]);
            let magnitudes = Tensor::clamp_min(
                Tensor::sum_dim(cur_rots_raw.clone().powi_scalar(2), 1).sqrt(),
                1e-32,
            );
            let cur_rots = cur_rots_raw.clone() / magnitudes;
            let cur_log_scale = cur_transforms.slice(s![.., 7..10]);
            let cur_sh_coeffs = splats.sh_coeffs.val().select(0, refine_inds.clone());
            let cur_raw_opac = splats.raw_opacities.val().select(0, refine_inds.clone());

            let cur_scales = cur_log_scale.clone().exp();

            let cur_opac = sigmoid(cur_raw_opac);
            let inv_opac: Tensor<1> = 1.0 - cur_opac;
            // Post-split child opacity as a power law in transmittance,
            // p = 0.5 would keep the transmittance for cloning splats but as we offset them
            // choose a higher p.
            let new_opac: Tensor<1> = 1.0 - inv_opac.powf_scalar(FRAC_1_SQRT_2);
            let new_raw_opac = inv_sigmoid(new_opac.clamp(MIN_OPACITY, 1.0 - MIN_OPACITY));

            // Smooth covariance-aware split. Per-axis shrink + mass-conserving
            // deterministic offset (one child at +offset, the other at -offset).
            // Children inherit the
            // parent's rotation; the split is the scale shrink + ±offset.
            let cur_scales_sq = cur_scales.clone().powi_scalar(2);
            let max_scale_sq = cur_scales_sq.clone().max_dim(1).clamp_min(1e-30);
            let ratio = cur_scales_sq / max_scale_sq;
            // Max-axis shrink factor `k` (per splat). The standard split uses
            // 1/√2 (mass-conserving). When `split_at_screen_size` is set, splats
            // that are too big on screen shrink harder so their children land at
            // (at most) the cap: `k = min(1/√2, split_at_screen_size / screen)`.
            // Splats already within √2× of the cap are unaffected (min → 1/√2).
            let k_per_axis: Tensor<2> = if self.config.split_at_screen_size > 0.0 {
                let k_max = screen_sizes
                    .select(0, refine_inds.clone())
                    .unsqueeze_dim(1)
                    .clamp_min(1e-6)
                    .recip()
                    .mul_scalar(self.config.split_at_screen_size)
                    .clamp_max(FRAC_1_SQRT_2);
                -(ratio * (-k_max + 1.0)) + 1.0
            } else {
                -(ratio * (1.0_f32 - FRAC_1_SQRT_2)) + 1.0
            };
            let offset_factor = (-k_per_axis.clone().powi_scalar(2) + 1.0)
                .clamp_min(0.0)
                .sqrt();
            let offset_local = offset_factor * cur_scales;
            let samples = quaternion_vec_multiply(cur_rots.clone(), offset_local);
            let new_log_scales = cur_log_scale + k_per_axis.log();
            let child_rots = cur_rots;

            let parent_transforms = Tensor::cat(
                vec![
                    cur_means.clone() - samples.clone(),
                    cur_rots_raw,
                    new_log_scales.clone(),
                ],
                1,
            );
            splats.transforms = splats
                .transforms
                .map(|t| t.select_assign(0, refine_inds.clone(), parent_transforms, Assign));
            splats.raw_opacities = splats
                .raw_opacities
                .map(|m| m.select_assign(0, refine_inds.clone(), new_raw_opac.clone(), Assign));
            topology.finish();

            // Child sits at parent_mean + samples (parent moves to
            // parent_mean - samples) — anti-correlated, centroid-preserving.
            // Build new transforms row: means(3) + rotations(4) + log_scales(3)
            let new_transforms =
                Tensor::cat(vec![cur_means + samples, child_rots, new_log_scales], 1);

            // Optimizer state lives on the inner (non-autodiff) device.
            let opt_device = device.clone().inner();
            let opt_inds = refine_inds.to_device(&opt_device);

            splats = map_splats_and_opt(
                splats,
                &mut optim,
                |x| topology.append(x, new_transforms),
                |x| topology.append(x, cur_sh_coeffs),
                |x| topology.append(x, new_raw_opac),
                |x| topology.append_reset_momentum(x, &opt_inds),
                |x| topology.append_reset_momentum(x, &opt_inds),
                |x| topology.append_reset_momentum(x, &opt_inds),
            );
        }

        let train_t = (iter as f32 / self.config.total_train_iters.max(1) as f32).clamp(0.0, 1.0);
        let t_shrink_strength = 1.0 - train_t;
        let minus_opac = self.config.opac_decay * t_shrink_strength;

        // Lower opacity slowly over time.
        splats.raw_opacities = splats.raw_opacities.map(|f| {
            let new_opac = sigmoid(f) - minus_opac;
            inv_sigmoid(new_opac.clamp(1e-12, 1.0 - 1e-12))
        });
        if refine_count > 0 && topology.0.is_some() {
            // A failed kernel is attached to its destination in CubeCL. A
            // device-wide sync alone would allow the count to advance even
            // when this last, lazy opacity update had failed.
            brush_render::row_copy::check(&splats.raw_opacities.val());
        }

        self.optim = Some(optim);
        splats
    }
}

/// For large native compact models, the largest old and new row buffers must
/// overlap briefly. Complete each replacement before another tensor competes
/// for its obsolete allocation. Small and ordinary runs keep their fused ops.
#[derive(Clone, Copy)]
struct TopologyRows<'a>(Option<&'a Device>);

impl<'a> TopologyRows<'a> {
    fn for_rows(
        device: &'a Device,
        splats: &Splats,
        optim: &SplatOptim,
        compact: bool,
        rows: usize,
    ) -> Self {
        if !compact || cfg!(target_family = "wasm") {
            return Self(None);
        }
        // SH3 quant16 has 27 physical f32 words per row (~512 MiB at 5M
        // rows). Quant16 with an FP32 first moment hits this threshold sooner.
        const SERIAL_BYTES: usize = 512 * 1024 * 1024;
        let sh_words = splats.sh_coeffs.dims()[1..].iter().product::<usize>();
        let transform_words = splats.transforms.dims()[1];
        let moment_words = optim
            .sh_coeffs
            .momentum
            .as_ref()
            .map_or(0, |m| m.moment_1.dims()[1..].iter().product::<usize>());
        let bytes = sh_words
            .max(transform_words)
            .max(moment_words)
            .saturating_mul(rows)
            .saturating_mul(size_of::<f32>());
        Self((bytes >= SERIAL_BYTES).then_some(device))
    }

    fn finish(self) {
        if let Some(device) = self.0 {
            device
                .sync()
                .expect("Completing a large topology replacement");
            device.memory_cleanup();
        }
    }

    fn select<const D: usize>(self, source: Tensor<D>, indices: &Tensor<1, Int>) -> Tensor<D> {
        let Some(device) = self.0 else {
            return source.select(0, indices.clone());
        };
        let next = brush_render::row_copy::select(source, indices.clone());
        device.memory_cleanup();
        next
    }

    fn append<const D: usize>(self, source: Tensor<D>, tail: Tensor<D>) -> Tensor<D> {
        let Some(device) = self.0 else {
            return Tensor::cat(vec![source, tail], 0);
        };
        let next = brush_render::row_copy::append(source, tail);
        device.memory_cleanup();
        next
    }

    fn append_reset_momentum<const D: usize>(
        self,
        source: Tensor<D>,
        parents: &Tensor<1, Int>,
    ) -> Tensor<D> {
        let Some(device) = self.0 else {
            let mut shape = source.dims();
            shape[0] = parents.dims()[0];
            let zeros = Tensor::zeros(shape, &source.device());
            let updated = source.select_assign(0, parents.clone(), zeros.clone(), Assign);
            return Tensor::cat(vec![updated, zeros], 0);
        };
        let next = brush_render::row_copy::append_with_parent_reset(source, parents.clone());
        device.memory_cleanup();
        next
    }
}

fn map_splats_and_opt(
    mut splats: Splats,
    optim: &mut SplatOptim,
    map_transforms: impl FnOnce(Tensor<2>) -> Tensor<2>,
    map_sh_coeffs: impl FnOnce(Tensor<3>) -> Tensor<3>,
    map_opac: impl FnOnce(Tensor<1>) -> Tensor<1>,

    map_opt_transforms: impl Fn(Tensor<2>) -> Tensor<2>,
    map_opt_sh_coeffs: impl Fn(Tensor<3>) -> Tensor<3>,
    map_opt_opac: impl Fn(Tensor<1>) -> Tensor<1>,
) -> Splats {
    splats.transforms = splats.transforms.map(map_transforms);
    optim.transforms.map_momentum(map_opt_transforms);
    splats.sh_coeffs = splats.sh_coeffs.map(map_sh_coeffs);
    optim.sh_coeffs.map_momentum(map_opt_sh_coeffs);
    splats.raw_opacities = splats.raw_opacities.map(map_opac);
    optim.opacities.map_momentum(map_opt_opac);
    splats
}

fn collect_mask_hits(
    selected: &mut HashSet<i32>,
    flags: &TensorData,
    offset: usize,
    target: usize,
) {
    for (i, hit) in flags.iter::<bool>().enumerate() {
        if selected.len() == target {
            break;
        }
        if hit {
            selected.insert((offset + i) as i32);
        }
    }
}

async fn collect_oversized_rows(
    record: &RefineRecord,
    threshold: f32,
    selected: &mut HashSet<i32>,
    budget: usize,
) {
    // The original argwhere returns row indices in ascending order. Stop as
    // soon as that same prefix fills the budget, including preselected rows.
    const ROWS: usize = 256 * 1024;
    let n = record.max_screen_size.dims()[0];
    let target = selected.len() + budget;
    for start in (0..n).step_by(ROWS) {
        if selected.len() == target {
            break;
        }
        let end = (start + ROWS).min(n);
        let size = record.max_screen_size.clone().slice(s![start..end]);
        let vis = record.vis_weight.clone().slice(s![start..end]);
        let flags = size.greater_elem(threshold).bool_and(vis.greater_elem(0.0));
        let data = flags
            .into_data_async()
            .await
            .expect("Failed to read oversized mask");
        collect_mask_hits(selected, &data, start, target);
    }
}

/// None means no topology change. Only allocate the keep indices when a row
/// actually gets pruned; GPU argwhere on WGPU otherwise round-trips all N
/// kept row indices via the generic Burn host fallback.
fn compact_keep_indices(mask: &TensorData, n: usize) -> Option<Vec<i32>> {
    let removed = mask.iter::<bool>().filter(|prune| *prune).count();
    if removed == 0 {
        return None;
    }
    let mut keep = Vec::with_capacity(n - removed);
    keep.extend(
        mask.iter::<bool>()
            .enumerate()
            .filter_map(|(i, prune)| (!prune).then_some(i as i32)),
    );
    Some(keep)
}

// Prunes points based on the given mask.
//
// Args:
//   mask: bool[n]. If True, prune this Gaussian.
async fn prune_points(
    mut splats: Splats,
    optim: &mut SplatOptim,
    mut refiner: RefineRecord,
    prune: Tensor<1, Bool>,
    compact: bool,
    topology: TopologyRows<'_>,
) -> (Splats, RefineRecord, u32) {
    assert_eq!(
        prune.dims()[0] as u32,
        splats.num_splats(),
        "Prune mask must have same number of elements as splats"
    );

    let n = prune.dims()[0];
    if n == 0 {
        return (splats, refiner, 0);
    }

    let valid_inds: Tensor<1, Int> = if compact {
        let mask = prune
            .into_data_async()
            .await
            .expect("Failed to read prune mask");
        let Some(keep) = compact_keep_indices(&mask, n) else {
            return (splats, refiner, 0);
        };
        if keep.is_empty() {
            log::warn!("Trying to create empty splat!");
            return (splats, refiner, 0);
        }
        let len = keep.len();
        Tensor::from_data(TensorData::new(keep, [len]), &splats.device())
    } else {
        prune.bool_not().argwhere_async().await.squeeze_dim(1)
    };

    if valid_inds.dims()[0] == 0 {
        log::warn!("Trying to create empty splat!");
        return (splats, refiner, 0);
    }

    let start_splats = splats.num_splats();
    let new_points = valid_inds.dims()[0] as u32;
    if new_points < start_splats {
        let inner_valid_inds = valid_inds.clone().without_autodiff();
        splats = map_splats_and_opt(
            splats,
            optim,
            |x| topology.select(x, &valid_inds),
            |x| topology.select(x, &valid_inds),
            |x| topology.select(x, &valid_inds),
            |x| topology.select(x, &valid_inds),
            |x| topology.select(x, &valid_inds),
            |x| topology.select(x, &valid_inds),
        );
        refiner = if topology.0.is_some() {
            RefineRecord {
                refine_weight_norm: topology.select(refiner.refine_weight_norm, &inner_valid_inds),
                vis_weight: topology.select(refiner.vis_weight, &inner_valid_inds),
                max_screen_size: topology.select(refiner.max_screen_size, &inner_valid_inds),
            }
        } else {
            refiner.keep(inner_valid_inds)
        };
        topology.finish();
    }
    (splats, refiner, start_splats - new_points)
}

/// Sample a background color: base + uniform noise in [-strength, +strength], clamped to [0, 1].
fn sample_background_color<R: rand::Rng + ?Sized>(
    base: glam::Vec3,
    strength: f32,
    rng: &mut R,
) -> glam::Vec3 {
    if strength <= 0.0 {
        return base.clamp(glam::Vec3::ZERO, glam::Vec3::ONE);
    }
    use rand::RngExt as _;
    let noise = glam::Vec3::new(
        rng.random_range(-strength..strength),
        rng.random_range(-strength..strength),
        rng.random_range(-strength..strength),
    );
    (base + noise).clamp(glam::Vec3::ZERO, glam::Vec3::ONE)
}

#[cfg(test)]
mod foreground_tests {
    use super::*;
    use brush_dataset::foreground::ForegroundValidity;
    use brush_render::{camera::Camera, gaussian_splats::SplatRenderMode};
    use burn::module::Module;
    use glam::{Quat, Vec3};

    #[tokio::test]
    async fn strict_foreground_training_step_is_invariant_to_ignored_source_values() {
        let device = Device::from(brush_cube::test_helpers::test_device().await).autodiff();
        // Make rotation observable: isotropic splats have exactly zero analytic
        // rotation gradient, so Adam can amplify backend rounding near zero.
        let rotations = [
            (0.33, -0.41, 0.27),
            (-0.37, 0.25, 0.43),
            (0.46, 0.31, -0.53),
        ]
        .into_iter()
        .flat_map(|(x, y, z)| {
            let q = Quat::from_euler(glam::EulerRot::XYZ, x, y, z).normalize();
            [q.w, q.x, q.y, q.z]
        })
        .collect();
        let splats = Splats::from_raw(
            vec![-0.25, 0.05, 1.8, 0.3, 0.1, 2.2, 0.04, -0.2, 1.6],
            rotations,
            vec![-1.15, -1.8, -2.35, -1.75, -1.25, -2.05, -2.15, -1.4, -1.65],
            vec![0.1; 9],
            vec![0.; 3],
            SplatRenderMode::Default,
            &device,
        );
        let bounds = BoundingBox::from_min_max(Vec3::new(-1., -1., 1.), Vec3::new(1., 1., 3.));
        let cfg = TrainConfig {
            total_train_iters: 1,
            match_alpha_weight: 0.7,
            ssim_weight: 0.2,
            // The test compares independent optimizer steps, not random jitter
            // from the shared backend RNG. Production defaults stay unchanged.
            mean_noise_weight: 0.0,
            ..TrainConfig::default()
        };
        let (h, w) = (24, 32);
        let codes: Vec<i32> = (0..h * w)
            .map(|i| match i % w {
                0..=3 => 0,
                4..=8 => 1,
                _ => 3,
            })
            .collect();
        let batch = |has_alpha: bool, ignored: u8| {
            let pixels = codes
                .iter()
                .enumerate()
                .map(|(i, &code)| {
                    let (x, y) = (i % w, i / w);
                    let alpha = if has_alpha {
                        if code == 0 {
                            ignored
                        } else {
                            (32 + (5 * x + 9 * y + 3 * x * y) % 191) as u8
                        }
                    } else {
                        255
                    };
                    let rgb = if code == 0 {
                        [ignored, 255 - ignored, ignored]
                    } else {
                        // An asymmetric texture in both image dimensions avoids
                        // otherwise unobservable gradient directions.
                        [
                            (32 + (11 * x + 7 * y + 3 * x * y) % 177) as u8,
                            (20 + (3 * x + 13 * y + 5 * x * y) % 197) as u8,
                            (36 + (17 * x + 2 * y + x * y) % 181) as u8,
                        ]
                    };
                    i32::from_le_bytes([rgb[0], rgb[1], rgb[2], alpha])
                })
                .collect();
            SceneBatch {
                img_packed: TensorData::new(pixels, [h, w]),
                foreground: Some(ForegroundValidity {
                    codes: TensorData::new(codes.clone(), [h, w]),
                    valid_count: h * (w - 4),
                    ssim_count: h * (w - 9),
                }),
                geometry: Default::default(),
                has_alpha,
                alpha_mode: AlphaMode::Transparent,
                camera: Camera::new(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    1.,
                    1.,
                    glam::vec2(0.5, 0.5),
                    Default::default(),
                ),
            }
        };
        type StepOutput = (f32, Vec<f32>, Vec<f32>, Vec<f32>);
        async fn run(trainer: &mut SplatTrainer, batch: SceneBatch, splats: Splats) -> StepOutput {
            let (model, stats) = trainer.step(batch, splats).await;
            let model = model.with_unpacked_sh();
            let loss = stats.loss.into_scalar_async::<f32>().await.unwrap();
            let transforms = model
                .transforms
                .val()
                .into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap();
            let opacity = model
                .raw_opacities
                .val()
                .into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap();
            let sh = model
                .sh_coeffs
                .val()
                .into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap();
            (loss, transforms, opacity, sh)
        }
        fn assert_equivalent(has_alpha: bool, comparison: &str, a: &StepOutput, b: &StepOutput) {
            assert!(
                a.0.is_finite() && b.0.is_finite() && (a.0 - b.0).abs() < 1e-6,
                "strict step loss differs: has_alpha={has_alpha} comparison={comparison}: {} vs {}",
                a.0,
                b.0
            );
            for (group, aa, bb) in [
                ("transforms", &a.1, &b.1),
                ("raw_opacities", &a.2, &b.2),
                ("sh_coeffs", &a.3, &b.3),
            ] {
                assert_eq!(aa.len(), bb.len(), "group={group} parameter count");
                for (index, (&left, &right)) in aa.iter().zip(bb).enumerate() {
                    assert!(
                        left.is_finite() && right.is_finite() && (left - right).abs() < 1e-5,
                        "strict optimizer update differs: has_alpha={has_alpha} comparison={comparison} group={group} index={index}: {left} vs {right}"
                    );
                }
            }
        }
        for has_alpha in [false, true] {
            let mut a = SplatTrainer::new_seeded(&cfg, &device, bounds, 73);
            let mut repeat = SplatTrainer::new_seeded(&cfg, &device, bounds, 73);
            let mut b = SplatTrainer::new_seeded(&cfg, &device, bounds, 73);
            let a = run(&mut a, batch(has_alpha, 0), splats.clone()).await;
            let repeat = run(&mut repeat, batch(has_alpha, 0), splats.clone()).await;
            assert_equivalent(has_alpha, "same ignored source", &a, &repeat);
            let b = run(&mut b, batch(has_alpha, 255), splats.clone()).await;
            assert_equivalent(has_alpha, "changed ignored source", &a, &b);
        }

        // Exercise the compact optimization with all three geometric terms
        // already active and with independent RGBA/foreground supervision.
        let degree_three = splats.valid().with_sh_degree(3).train();
        assert!(
            degree_three.sh_coeffs.val().is_require_grad(),
            "fixture should train SH after the degree change"
        );
        use crate::config::ShStorage;
        let mut dense = None;
        for sh_storage in [ShStorage::Fp32, ShStorage::Quant16, ShStorage::Quant16M8] {
            let mut reference = None;
            for (compact_sh_gradients, ignored) in [(false, 0), (true, 0), (true, 255)] {
                if sh_storage.use_compact() && !compact_sh_gradients {
                    continue;
                }
                let config = TrainConfig {
                    compact_sh_gradients,
                    sh_storage,
                    ..cfg.clone()
                };
                let mut trainer = SplatTrainer::new_seeded(&config, &device, bounds, 73);
                trainer.step_count = 1000;
                let mut input = batch(true, ignored);
                let gh = h / brush_dataset::scene::GEOMETRY_STRIDE;
                let gw = w / brush_dataset::scene::GEOMETRY_STRIDE;
                input.geometry = brush_dataset::scene::GeometryMaps {
                    depth: Some(TensorData::new(vec![2f32; gh * gw], [gh, gw])),
                    normals: Some(TensorData::new(
                        [0f32, 0., -1.].repeat(gh * gw),
                        [gh, gw, 3],
                    )),
                    free_space: Some((
                        [1., 1.7, 2.4],
                        TensorData::new(vec![2f32; gh * gw], [gh, gw]),
                    )),
                };
                let actual = run(&mut trainer, input, degree_three.clone()).await;
                if !compact_sh_gradients {
                    assert!(
                        actual.3.chunks_exact(48).any(|s| (s[0] - 0.1).abs() > 1e-6),
                        "the reference optimizer should update a visible DC coefficient"
                    );
                    dense = Some(actual);
                } else {
                    if sh_storage == ShStorage::Fp32 {
                        assert_equivalent(
                            true,
                            "compact SH3 versus dense",
                            dense.as_ref().unwrap(),
                            &actual,
                        );
                    }
                    if let Some(reference) = &reference {
                        assert_equivalent(
                            true,
                            "active geometry changed ignored source",
                            reference,
                            &actual,
                        );
                    } else {
                        reference = Some(actual);
                    }
                }
            }
            let config = TrainConfig {
                compact_sh_gradients: true,
                sh_storage,
                ..cfg.clone()
            };
            let mut trainer = SplatTrainer::new_seeded(&config, &device, bounds, 73);
            let (mut model, _) = trainer.step(batch(true, 0), degree_three.clone()).await;
            let old_sh = model.sh_coeffs.val().into_data_async().await.unwrap();
            async fn sh_state(trainer: &SplatTrainer) -> (usize, TensorData, TensorData) {
                let m = trainer
                    .optim
                    .as_ref()
                    .unwrap()
                    .sh_coeffs
                    .momentum
                    .as_ref()
                    .unwrap();
                (
                    m.time,
                    m.moment_1.clone().into_data_async().await.unwrap(),
                    m.moment_2.clone().into_data_async().await.unwrap(),
                )
            }
            let old_state = sh_state(&trainer).await;
            model.sh_coeffs = model.sh_coeffs.set_require_grad(false);
            let (model, _) = trainer.step(batch(true, 0), model.valid().train()).await;
            assert_eq!(
                old_state,
                sh_state(&trainer).await,
                "frozen SH must preserve both moments and Adam's clock"
            );
            assert_eq!(
                old_sh,
                model.sh_coeffs.val().into_data_async().await.unwrap(),
                "frozen SH storage must be unchanged"
            );
            assert!(
                !model
                    .with_unpacked_sh()
                    .valid()
                    .train()
                    .sh_coeffs
                    .val()
                    .is_require_grad(),
                "conversion and the next training step must preserve the frozen setting"
            );
        }
    }
}

#[cfg(test)]
mod refine_selection_tests {
    use super::*;

    #[test]
    fn compact_prune_keeps_order_and_skips_identity_indices() {
        let keep = |mask: [bool; 4]| compact_keep_indices(&TensorData::from(mask), mask.len());
        assert_eq!(keep([false; 4]), None);
        assert_eq!(keep([true; 4]), Some(vec![]));
        assert_eq!(keep([true, false, true, false]), Some(vec![1, 3]));
    }

    #[test]
    fn oversized_rows_fill_budget_in_order_across_chunks_with_duplicates() {
        let mut selected = HashSet::new();
        selected.insert(1);
        selected.insert(3);
        collect_mask_hits(&mut selected, &TensorData::from([false, true, true]), 0, 4);
        collect_mask_hits(
            &mut selected,
            &TensorData::from([true, false, true, true]),
            3,
            4,
        );
        collect_mask_hits(&mut selected, &TensorData::from([true]), 7, 4);
        assert_eq!(selected, [1, 2, 3, 5].into_iter().collect());
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn serial_topology_matches_two_prunes_and_splits_with_packed_moments() {
        use crate::adam_scaled::MomentumState;
        use brush_render::gaussian_splats::SplatRenderMode;
        use burn::module::Module;
        use glam::Vec3;

        fn state<const D: usize>(
            device: &Device,
            first: [usize; D],
            second: [usize; D],
        ) -> AdamState<D> {
            let numbered = |shape: [usize; D]| {
                let v = (1..=shape.iter().product::<usize>())
                    .map(|i| i as f32)
                    .collect();
                Tensor::from_data(TensorData::new(v, shape), device)
            };
            let mut state = AdamState::new(None, first != second);
            state.momentum = Some(MomentumState {
                moment_1: numbered(first),
                moment_2: numbered(second),
                time: 7,
            });
            state
        }

        async fn check_state<const D: usize>(state: AdamState<D>) {
            let m = state.momentum.unwrap();
            assert_eq!(m.time, 7);
            for tensor in [m.moment_1, m.moment_2] {
                let dims = tensor.dims();
                assert_eq!(dims[0], 5);
                let width = dims[1..].iter().product::<usize>();
                // After both rounds, original rows 2 and 4 survive unchanged
                // in slots 1 and 2. Other rows are split parents or children.
                let expected = [None, Some(2), Some(4), None, None]
                    .into_iter()
                    .flat_map(|row| {
                        (0..width)
                            .map(move |lane| row.map_or(0.0, |i| (i * width + lane + 1) as f32))
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    tensor
                        .into_data_async()
                        .await
                        .unwrap()
                        .try_into_vec::<f32>()
                        .unwrap(),
                    expected
                );
            }
        }

        let device = Device::from(brush_cube::test_helpers::test_device().await);
        let mut original = Splats::from_raw(
            (0..15).map(|k| k as f32 / 8.).collect(),
            [1., 0., 0., 0.].repeat(5),
            [-1., -2., -3.].repeat(5),
            (1..=240).map(|k| k as f32 / 256.).collect(),
            vec![0.1; 5],
            SplatRenderMode::Default,
            &device,
        )
        .with_packed_sh_degree(3);
        original.sh_coeffs = original.sh_coeffs.set_require_grad(false);
        let mut results = Vec::new();
        for serial in [false, true] {
            let topology = TopologyRows(serial.then_some(&device));
            let mut splats = original.clone();
            let mut optim = SplatOptim {
                adam: AdamScaled::new(1e-15),
                transforms: state(&device, [5, 10], [5, 10]),
                sh_coeffs: state(&device, [5, 16, 1], [5, 1, 1]),
                opacities: state(&device, [5], [5]),
            };
            let bounds = BoundingBox::from_min_max(Vec3::ZERO, Vec3::splat(2.0));
            let mut trainer = SplatTrainer::new(&TrainConfig::default(), &device, bounds);
            for (drop_row, parent) in [(1, 2), (2, 0)] {
                let mut mask = [false; 5];
                mask[drop_row] = true;
                let record = RefineRecord::new(5, &device);
                let (pruned, record, removed) = prune_points(
                    splats,
                    &mut optim,
                    record,
                    Tensor::from_data(TensorData::from(mask), &device),
                    serial,
                    topology,
                )
                .await;
                assert_eq!(removed, 1);
                splats = trainer.refine_splats(
                    &device,
                    optim,
                    pruned,
                    std::iter::once(parent).collect(),
                    record.max_screen_size,
                    2,
                    topology,
                );
                optim = trainer.optim.take().unwrap();
            }
            assert_eq!(splats.sh_coeffs.id, original.sh_coeffs.id);
            assert!(!splats.clone().train().sh_coeffs.val().is_require_grad());
            check_state(optim.transforms).await;
            check_state(optim.sh_coeffs).await;
            check_state(optim.opacities).await;
            results.push((
                splats.transforms.val().into_data_async().await.unwrap(),
                splats.raw_opacities.val().into_data_async().await.unwrap(),
                splats.sh_coeffs.val().into_data_async().await.unwrap(),
            ));
        }
        let (new_t, new_o, new_sh) = results.pop().unwrap();
        let (old_t, old_o, old_sh) = results.pop().unwrap();
        assert_eq!(new_sh, old_sh, "physical SH words");
        for (actual, expected) in [(new_t, old_t), (new_o, old_o)] {
            assert_eq!(actual.shape, expected.shape);
            for (a, b) in actual.iter::<f32>().zip(expected.iter::<f32>()) {
                assert!((a - b).abs() < 1e-6, "changed split parameter {a} vs {b}");
            }
        }
    }
}
