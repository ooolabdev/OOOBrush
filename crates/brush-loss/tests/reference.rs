//! Smoke + invariant tests for the loss kernels.
//!
//! GT lives as `[H, W]` u32 packing `[r g b a]` u8. We feed deterministic u8
//! data through `image_loss` and check structural properties (`SSIM(x, x) ≈ 1`,
//! output range, backward produces finite gradients). Bit-exact reference
//! matching is covered by the integration training tests in `brush-bench-test`.

use brush_loss::{
    ImageLossConfig, TILE_SIZE, image_loss, image_loss_eval, image_loss_foreground_eval,
    image_loss_foreground_partials, image_loss_partials, psnr, psnr_from_mse,
};
use burn::tensor::{Device, Int, Tensor, TensorData};
use wasm_bindgen_test::wasm_bindgen_test;

#[cfg(target_family = "wasm")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

fn pack_rgba(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|p| {
            u32::from(p[0]) | u32::from(p[1]) << 8 | u32::from(p[2]) << 16 | u32::from(p[3]) << 24
        })
        .collect()
}

/// Deterministic u8 pattern (avoids RNG so the test is reproducible across
/// machines). Returns `H*W*4` RGBA bytes.
fn make_pattern(h: usize, w: usize, scale: u32, offset: u32) -> Vec<u8> {
    (0..h * w * 4)
        .map(|i| ((i as u32 * scale + offset) % 251) as u8)
        .collect()
}

fn pred_from_bytes(bytes: &[u8], h: usize, w: usize, device: &Device) -> Tensor<3> {
    let rgb: Vec<f32> = bytes
        .chunks_exact(4)
        .flat_map(|p| [p[0], p[1], p[2]].map(|b| b as f32 / 255.0))
        .collect();
    Tensor::<1>::from_floats(rgb.as_slice(), device).reshape([h, w, 3])
}

fn gt_packed_from_bytes(bytes: &[u8], h: usize, w: usize, device: &Device) -> Tensor<2, Int> {
    // Bit-reinterpret the u32 packing as i32 so the dispatch int_from_data
    // path doesn't reject magnitudes > i32::MAX.
    let packed: Vec<i32> = pack_rgba(bytes).into_iter().map(|x| x as i32).collect();
    Tensor::from_data(TensorData::new(packed, [h, w]), device)
}

/// Read a tensor back as a flat `f32` vec.
async fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data_async()
        .await
        .expect("readback")
        .try_to_vec()
        .expect("vec")
}

fn ssim_only_cfg() -> ImageLossConfig {
    ImageLossConfig {
        l1_weight: 0.0,
        ssim_weight: 1.0,
        composite_bg: None,
        mask: false,
        alpha_weight: 0.0,
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn ssim_identical_inputs_is_one() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (40, 56);
    let bytes = make_pattern(h, w, 11, 13);
    let pred = pred_from_bytes(&bytes, h, w, &device);
    let gt = gt_packed_from_bytes(&bytes, h, w, &device);

    let map = to_vec(image_loss_eval(pred, gt, ssim_only_cfg())).await;
    let mean: f32 = map.iter().sum::<f32>() / (h * w * 3) as f32;
    // Identical inputs SSIM saturates at 1; allow a sub-ULP roundoff.
    assert!(
        (mean - 1.0).abs() < 1e-4,
        "SSIM(x, x) should be 1, got {mean}"
    );
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn ssim_in_clamp_range() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (40, 56);
    let bytes_a = make_pattern(h, w, 7, 19);
    let bytes_b = make_pattern(h, w, 13, 7);
    let pred = pred_from_bytes(&bytes_a, h, w, &device);
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);

    let data = to_vec(image_loss_eval(pred, gt, ssim_only_cfg())).await;
    let min = data.iter().copied().fold(f32::INFINITY, f32::min);
    let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (-1.0..=1.0).contains(&min) && (-1.0..=1.0).contains(&max),
        "SSIM out of [-1, 1]: min={min} max={max}"
    );
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn image_loss_backward_runs() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (32, 48);
    let bytes_a = make_pattern(h, w, 5, 1);
    let bytes_b = make_pattern(h, w, 7, 11);
    let pred = pred_from_bytes(&bytes_a, h, w, &device).require_grad();
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);

    let loss = image_loss(
        pred.clone(),
        gt,
        ImageLossConfig {
            l1_weight: 0.8,
            ssim_weight: -0.2,
            composite_bg: None,
            mask: false,
            alpha_weight: 0.0,
        },
    );
    let grads = loss.backward();
    let data = to_vec(pred.grad(&grads).expect("pred should have a gradient")).await;
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(
        max_abs > 0.0,
        "backward should produce non-zero gradients, got all zeros"
    );
    assert!(
        data.iter().all(|v| v.is_finite()),
        "gradients should be finite"
    );
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn alpha_match_via_4ch_pred() {
    // Feeding 4-channel `pred` makes the kernel emit `|pred.a - gt.a|`
    // into the alpha channel of the loss map.
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (16, 24);
    let bytes = make_pattern(h, w, 17, 5);
    let rgba: Vec<f32> = bytes.iter().map(|b| *b as f32 / 255.0).collect();
    let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device)
        .reshape([h, w, 4])
        .require_grad();
    let gt = gt_packed_from_bytes(&bytes, h, w, &device);

    let cfg = ImageLossConfig {
        l1_weight: 1.0,
        ssim_weight: 0.0,
        composite_bg: None,
        mask: false,
        alpha_weight: 1.0,
    };
    let map = image_loss_eval(pred.clone(), gt.clone(), cfg);
    assert_eq!(map.dims(), [h, w, 4]);
    let partials = image_loss_partials(pred, gt, cfg);
    assert_eq!(partials.dims()[0], 4);
    let _grads = partials.sum().backward();
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn psnr_matches_known_values() {
    let device = Device::from(brush_cube::test_helpers::test_device().await);
    let scalar = async |t: Tensor<1>| t.into_scalar_async::<f32>().await.expect("readback");

    // Plain formula: MSE 0.01 -> 20 dB, MSE 1 -> 0 dB.
    let db = scalar(psnr_from_mse(Tensor::from_floats([0.01], &device))).await;
    assert!((db - 20.0).abs() < 1e-3, "got {db}");
    let db = scalar(psnr_from_mse(Tensor::from_floats([1.0], &device))).await;
    assert!(db.abs() < 1e-3, "got {db}");

    // Identical images floor at 100 dB instead of going infinite.
    let db = scalar(psnr_from_mse(Tensor::from_floats([0.0], &device))).await;
    assert!((db - 100.0).abs() < 1e-3, "got {db}");

    // Image wrapper: a constant 0.1 offset on every channel is MSE 0.01.
    let a = Tensor::<3>::zeros([4, 6, 3], &device);
    let b = Tensor::<3>::full([4, 6, 3], 0.1, &device);
    let db = scalar(psnr(a.clone(), b)).await;
    assert!((db - 20.0).abs() < 1e-3, "got {db}");
    let db = scalar(psnr(a.clone(), a)).await;
    assert!((db - 100.0).abs() < 1e-3, "got {db}");
}

/// The weighted per-tile partial sums must agree with the per-pixel map's
/// channel means.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn partials_match_map_sums() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (37, 53); // not a multiple of the 16x16 tile
    let bytes = make_pattern(h, w, 17, 5);
    let bytes_b = make_pattern(h, w, 3, 9);
    let rgba: Vec<f32> = bytes.iter().map(|b| *b as f32 / 255.0).collect();
    let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device).reshape([h, w, 4]);
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);
    let cfg = ImageLossConfig {
        l1_weight: 0.7,
        ssim_weight: 0.3,
        composite_bg: None,
        mask: false,
        alpha_weight: 1.0,
    };
    let map = image_loss_eval(pred.clone(), gt.clone(), cfg);
    let map_sums = to_vec(map.sum_dims(&[0, 1]).reshape([4])).await;
    let partial_sums = to_vec(image_loss_partials(pred, gt, cfg).sum_dim(1).reshape([4])).await;
    let pixels = (h * w) as f32;
    for c in 0..4 {
        let weight = if c < 3 {
            1.0 / (3.0 * pixels)
        } else {
            cfg.alpha_weight / pixels
        };
        let (a, b) = (map_sums[c] * weight, partial_sums[c]);
        assert!(
            (a - b).abs() <= 1e-3 * a.abs().max(1e-3),
            "channel {c}: weighted map sum {a} vs partial sum {b}"
        );
    }
}

/// Finite-difference check of the loss gradient through the tile partials.
/// Each probe weights only its own channel, and gives every tile a slightly
/// different weight so the backward's per-tile upstream gradient path has
/// something non-uniform to pick up. Keeping it to one channel also keeps the
/// summed loss small enough for f32 finite differences to resolve (weighting
/// all four quantises them to ~0.03).
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn partials_gradient_matches_finite_difference() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (24, 40);
    let bytes = make_pattern(h, w, 5, 1);
    let bytes_b = make_pattern(h, w, 7, 11);
    let mut rgba: Vec<f32> = bytes.iter().map(|b| *b as f32 / 255.0).collect();
    // Keep pred away from exact equality with gt so the L1 sign is defined.
    for (i, v) in rgba.iter_mut().enumerate() {
        *v = (*v + 0.013 * ((i % 7) as f32 + 1.0)).min(0.97);
    }
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);
    let cfg = ImageLossConfig {
        l1_weight: 0.6,
        ssim_weight: 0.4,
        composite_bg: None,
        mask: false,
        alpha_weight: 1.0,
    };
    let tiles = w.div_ceil(TILE_SIZE) * h.div_ceil(TILE_SIZE);

    // A few pixels: interior, tile edges, and the alpha channel.
    let probes = [(5, 7, 0), (15, 16, 1), (16, 33, 2), (23, 39, 0), (9, 20, 3)];
    let eps = 2e-3_f32;
    let mut failed = Vec::new();
    for (y, x, c) in probes {
        let mut wts = vec![0.0f32; 4 * tiles];
        for (tile, wt) in wts[c * tiles..(c + 1) * tiles].iter_mut().enumerate() {
            *wt = 1.0 + tile as f32 / tiles as f32;
        }
        let weights = Tensor::<1>::from_floats(wts.as_slice(), &device).reshape([4, tiles]);
        let loss_of = |data: &[f32]| {
            let pred = Tensor::<1>::from_floats(data, &device).reshape([h, w, 4]);
            (image_loss_partials(pred, gt.clone(), cfg) * weights.clone()).sum()
        };

        let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device)
            .reshape([h, w, 4])
            .require_grad();
        let loss = (image_loss_partials(pred.clone(), gt.clone(), cfg) * weights.clone()).sum();
        let grads = loss.backward();
        let grad = to_vec(pred.grad(&grads).expect("grad")).await;

        let i = (y * w + x) * 4 + c;
        let mut plus = rgba.clone();
        plus[i] += eps;
        let mut minus = rgba.clone();
        minus[i] -= eps;
        let lp = loss_of(&plus).into_scalar_async::<f32>().await.expect("rb");
        let lm = loss_of(&minus)
            .into_scalar_async::<f32>()
            .await
            .expect("rb");
        let numerical = (lp - lm) / (2.0 * eps);
        let analytical = grad[i];
        let tol = 5e-3 + 0.02 * numerical.abs().max(analytical.abs());
        if (numerical - analytical).abs() > tol {
            failed.push(format!(
                "pixel ({y},{x}) channel {c}: numerical {numerical:.4} vs analytical {analytical:.4}"
            ));
        }
    }
    assert!(
        failed.is_empty(),
        "loss gradient mismatches:\n  {}",
        failed.join("\n  ")
    );
}

/// Independent direct 11x11 reference for the CPU-prepared validity codes.
fn foreground_codes(h: usize, w: usize, valid: impl Fn(usize, usize) -> bool) -> Vec<i32> {
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| {
            if !valid(y, x) {
                0
            } else if (y.saturating_sub(5)..=(y + 5).min(h - 1))
                .all(|sy| (x.saturating_sub(5)..=(x + 5).min(w - 1)).all(|sx| valid(sy, sx)))
            {
                3
            } else {
                1
            }
        })
        .collect()
}

fn code_tensor(codes: &[i32], h: usize, w: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(codes.to_vec(), [h, w]), device)
}

async fn strict_partials_and_gradient(
    rgba: &[f32],
    gt_bytes: &[u8],
    codes: &[i32],
    h: usize,
    w: usize,
    cfg: ImageLossConfig,
    device: &Device,
) -> (Vec<f32>, Vec<f32>) {
    let pred = Tensor::<1>::from_floats(rgba, device)
        .reshape([h, w, 4])
        .require_grad();
    let gt = gt_packed_from_bytes(gt_bytes, h, w, device);
    let count = codes.iter().filter(|&&code| code != 0).count();
    let partials = image_loss_foreground_partials(
        pred.clone(),
        gt,
        code_tensor(codes, h, w, device),
        count,
        cfg,
    );
    let grads = partials.clone().sum().backward();
    (
        to_vec(partials).await,
        to_vec(pred.grad(&grads).expect("strict gradient")).await,
    )
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn strict_foreground_ignored_rgb_alpha_cannot_change_loss_or_gradient() {
    let device = Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (37, 53); // holes cross 16x16 forward and 8x8 backward tile boundaries
    let codes = foreground_codes(h, w, |y, x| {
        !((7..=11).contains(&y) && (14..=19).contains(&x)
            || (y == 16 && x == 32)
            || (x == 0 && y == 0))
    });
    assert!(codes.contains(&0) && codes.contains(&1) && codes.contains(&3));
    let mut gt = make_pattern(h, w, 13, 11);
    let valid_background = (20 * w + 25) * 4;
    gt[valid_background..valid_background + 4].fill(0);
    let mut pred: Vec<f32> = make_pattern(h, w, 7, 19)
        .into_iter()
        .map(|v| v as f32 / 255.0)
        .collect();
    pred[valid_background + 3] = 0.35;
    let mut changed_gt = gt.clone();
    let mut changed_pred = pred.clone();
    for (i, &code) in codes.iter().enumerate() {
        if code == 0 {
            for c in 0..4 {
                changed_gt[i * 4 + c] = 255 - gt[i * 4 + c];
                changed_pred[i * 4 + c] = 3.0 - pred[i * 4 + c];
            }
        }
    }
    for (l1, ssim, alpha) in [(1., 0., 0.), (0., 0., 0.7), (0., -1., 0.), (0.8, -0.2, 0.7)] {
        let cfg = ImageLossConfig {
            l1_weight: l1,
            ssim_weight: ssim,
            composite_bg: Some(glam::vec3(0.17, 0.29, 0.41)),
            mask: false,
            alpha_weight: alpha,
        };
        let (a, ga) = strict_partials_and_gradient(&pred, &gt, &codes, h, w, cfg, &device).await;
        let (b, gb) =
            strict_partials_and_gradient(&changed_pred, &changed_gt, &codes, h, w, cfg, &device)
                .await;
        for (&a, &b) in a.iter().zip(&b) {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() < 1e-7,
                "ignored value leaked into loss for {cfg:?}: {a} vs {b}"
            );
        }
        for (i, (&a, &b)) in ga.iter().zip(&gb).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() < 1e-7,
                "ignored value leaked into gradient at {i} for {cfg:?}: {a} vs {b}"
            );
            if codes[i / 4] == 0 || (i % 4 == 3 && alpha == 0.) {
                assert_eq!((a, b), (0., 0.));
            }
        }
        assert!(
            ga.iter().any(|&g| g.abs() > 1e-7),
            "valid supervision disappeared"
        );
        if alpha > 0. {
            assert!(
                ga[valid_background + 3] > 0.,
                "a real valid background must still train transparency"
            );
        }
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn strict_foreground_full_windows_match_original_and_other_centers_use_l1() {
    let device = Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (29, 43);
    let codes = foreground_codes(h, w, |y, x| {
        !((12..=16).contains(&y) && (15..=17).contains(&x))
    });
    let count = codes.iter().filter(|&&c| c != 0).count();
    let pixels = code_tensor(&codes, h, w, &device);
    let bytes = make_pattern(h, w, 19, 29);
    let rgba: Vec<f32> = bytes.iter().map(|&b| b as f32 / 255.).collect();
    let gt = gt_packed_from_bytes(&make_pattern(h, w, 7, 13), h, w, &device);
    let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device).reshape([h, w, 4]);
    let cfg = ImageLossConfig {
        l1_weight: 0.8,
        ssim_weight: -0.2,
        composite_bg: Some(glam::vec3(0.1, 0.2, 0.3)),
        mask: false,
        alpha_weight: 0.7,
    };
    let mixed = to_vec(image_loss_eval(pred.clone(), gt.clone(), cfg)).await;
    let l1 = to_vec(image_loss_eval(
        pred.clone(),
        gt.clone(),
        ImageLossConfig {
            l1_weight: 1.,
            ssim_weight: 0.,
            ..cfg
        },
    ))
    .await;
    let strict_tensor =
        image_loss_foreground_eval(pred.clone(), gt.clone(), pixels.clone(), count, cfg);
    let strict = to_vec(strict_tensor.clone()).await;
    for (i, &code) in codes.iter().enumerate() {
        for c in 0..4 {
            let at = i * 4 + c;
            let expected = if code == 0 {
                0.
            } else if code == 3 || c == 3 {
                mixed[at]
            } else {
                l1[at]
            };
            assert!(
                (strict[at] - expected).abs() < 2e-6,
                "pixel {i}, code {code}, channel {c}: {} vs {expected}",
                strict[at]
            );
        }
    }
    let channel_sums = to_vec(strict_tensor.sum_dims(&[0, 1]).reshape([4])).await;
    let partial_sums = to_vec(
        image_loss_foreground_partials(pred.clone(), gt.clone(), pixels, count, cfg)
            .sum_dim(1)
            .reshape([4]),
    )
    .await;
    for c in 0..4 {
        let weight = if c == 3 {
            cfg.alpha_weight / count as f32
        } else {
            1. / (3. * count as f32)
        };
        assert!((channel_sums[c] * weight - partial_sums[c]).abs() < 2e-6);
    }

    // An all-valid mask has the same objective and VJP as the original path.
    let all = vec![3; h * w];
    let (strict_p, strict_g) =
        strict_partials_and_gradient(&rgba, &make_pattern(h, w, 7, 13), &all, h, w, cfg, &device)
            .await;
    let pred = pred.require_grad();
    let base_p = image_loss_partials(pred.clone(), gt, cfg);
    let base_g = to_vec(pred.grad(&base_p.clone().sum().backward()).unwrap()).await;
    for (&a, &b) in strict_p.iter().zip(&to_vec(base_p).await) {
        assert!((a - b).abs() < 1e-7);
    }
    for (&a, &b) in strict_g.iter().zip(&base_g) {
        assert!((a - b).abs() < 1e-7);
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn strict_foreground_no_ssim_windows_is_l1_and_has_no_ssim_metric() {
    let device = Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (12, 16);
    let codes = foreground_codes(h, w, |y, x| (x + y) % 2 == 0);
    assert!(!codes.contains(&3));
    let gt = make_pattern(h, w, 3, 7);
    let pred: Vec<f32> = make_pattern(h, w, 11, 19)
        .into_iter()
        .map(|x| x as f32 / 255.)
        .collect();
    let cfg = ImageLossConfig {
        l1_weight: 1.,
        ssim_weight: 0.,
        composite_bg: None,
        mask: false,
        alpha_weight: 0.5,
    };
    let (l1, g_l1) = strict_partials_and_gradient(&pred, &gt, &codes, h, w, cfg, &device).await;
    let (fallback, g_fallback) = strict_partials_and_gradient(
        &pred,
        &gt,
        &codes,
        h,
        w,
        ImageLossConfig {
            l1_weight: 0.,
            ssim_weight: -1.,
            ..cfg
        },
        &device,
    )
    .await;
    assert_eq!(l1, fallback);
    for (&a, &b) in g_l1.iter().zip(&g_fallback) {
        assert!((a - b).abs() < 1e-7);
    }
    let pred = Tensor::<1>::from_floats(pred.as_slice(), &device).reshape([h, w, 4]);
    let map = image_loss_foreground_eval(
        pred,
        gt_packed_from_bytes(&gt, h, w, &device),
        code_tensor(&codes, h, w, &device),
        h * w / 2,
        ssim_only_cfg(),
    );
    assert!(to_vec(map).await.iter().all(|&v| v == 0.));
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn strict_foreground_partial_vjp_matches_finite_differences_across_mask_boundary() {
    let device = Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (25, 37);
    let codes = foreground_codes(h, w, |y, x| {
        !((8..=11).contains(&y) && (14..=17).contains(&x))
    });
    let count = codes.iter().filter(|&&c| c != 0).count();
    let pixels = code_tensor(&codes, h, w, &device);
    let gt = gt_packed_from_bytes(&make_pattern(h, w, 11, 23), h, w, &device);
    let rgba: Vec<f32> = make_pattern(h, w, 5, 7)
        .into_iter()
        .enumerate()
        .map(|(i, b)| (b as f32 / 255. + 0.013 * ((i % 7) as f32 + 1.)).min(0.97))
        .collect();
    let cfg = ImageLossConfig {
        l1_weight: 0.8,
        ssim_weight: -0.2,
        composite_bg: None,
        mask: false,
        alpha_weight: 0.7,
    };
    let tiles = w.div_ceil(TILE_SIZE) * h.div_ceil(TILE_SIZE);
    // Includes ignored, L1-only centers that receive nearby valid SSIM
    // gradients, a fully valid window, a border, and real alpha matching.
    for (y, x, c) in [
        (9, 15, 0),
        (9, 18, 1),
        (16, 16, 2),
        (20, 30, 0),
        (0, 0, 1),
        (9, 18, 3),
    ] {
        let mut weights = vec![0.; 4 * tiles];
        for (tile, v) in weights[c * tiles..(c + 1) * tiles].iter_mut().enumerate() {
            *v = 1. + tile as f32 / tiles as f32;
        }
        let weights = Tensor::<1>::from_floats(weights.as_slice(), &device).reshape([4, tiles]);
        let loss_of = |data: &[f32]| {
            let pred = Tensor::<1>::from_floats(data, &device).reshape([h, w, 4]);
            (image_loss_foreground_partials(pred, gt.clone(), pixels.clone(), count, cfg)
                * weights.clone())
            .sum()
        };
        let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device)
            .reshape([h, w, 4])
            .require_grad();
        let loss =
            (image_loss_foreground_partials(pred.clone(), gt.clone(), pixels.clone(), count, cfg)
                * weights.clone())
            .sum();
        let grad = to_vec(pred.grad(&loss.backward()).unwrap()).await;
        let index = (y * w + x) * 4 + c;
        let eps = 0.002;
        let mut plus = rgba.clone();
        plus[index] += eps;
        let mut minus = rgba.clone();
        minus[index] -= eps;
        let numerical = (loss_of(&plus).into_scalar_async::<f32>().await.unwrap()
            - loss_of(&minus).into_scalar_async::<f32>().await.unwrap())
            / (2. * eps);
        let analytical = grad[index];
        let tolerance = 2e-5 + 0.05 * numerical.abs().max(analytical.abs());
        assert!(
            (numerical - analytical).abs() <= tolerance,
            "pixel ({y},{x}) c={c} code={} numerical {numerical} analytical {analytical}",
            codes[y * w + x]
        );
    }
}
