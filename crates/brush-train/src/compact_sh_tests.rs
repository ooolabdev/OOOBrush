use crate::adam_scaled::{AdamScaled, AdamState};
use crate::compact_sh::CompactShGrad;
use burn::tensor::{Device, Int, Tensor, TensorData};

async fn compare(expected: &Tensor<3>, actual: &Tensor<3>, label: &str) {
    assert_eq!(expected.dims(), actual.dims(), "{label} shape");
    let read = async |tensor: Tensor<3>| {
        tensor
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap()
    };
    let left = read(expected.clone()).await;
    let right = read(actual.clone()).await;
    for (i, (a, b)) in left.into_iter().zip(right).enumerate() {
        assert!((a - b).abs() < 1e-6, "{label}[{i}] dense={a} compact={b}");
    }
}

#[tokio::test]
async fn compact_sh_matches_multi_step_dense_adam() {
    let device = Device::from(brush_cube::test_helpers::test_device().await);
    let adam = AdamScaled::new(1e-15);
    let n = 5;
    for coeffs in [1, 16] {
        let channels = coeffs * 3;
        let scales = (0..coeffs)
            .map(|j| if j == 0 { 1f32 } else { 0.1 })
            .collect();
        let scale = Tensor::from_data(TensorData::new(scales, [1, coeffs, 1]), &device);
        let mut baseline = AdamState::new(Some(scale), true);
        let mut compact = baseline.clone();
        let mut direct = baseline.clone();
        let mut v0 = Tensor::zeros([n, coeffs, 3], &device);
        let mut v1 = v0.clone();
        let mut v2 = v0.clone();
        // First step builds nonzero momentum; second culls every splat.
        // The third step has an independent, dense gradient contribution.
        for (i, ids) in [[1, 2, 0, 1, 0], [0; 5], [0, 1, 0, 2, 1]]
            .into_iter()
            .enumerate()
        {
            let ids = Tensor::<1, Int>::from_data(TensorData::new(ids.to_vec(), [n]), &device);
            let mut visible_rows = vec![0f32; channels];
            visible_rows.extend((0..channels * 2).map(|c| (c as f32 % 7. - 3.) * 0.017));
            let rows = Tensor::from_data(TensorData::new(visible_rows, [3, coeffs, 3]), &device);
            let extra = (i == 2).then(|| Tensor::full([n, coeffs, 3], 0.011, &device));
            let grad = rows.clone().select(0, ids.clone());
            let grad = if let Some(extra) = &extra {
                grad + extra.clone()
            } else {
                grad
            };
            v0 = adam.step(0.002, v0, &grad, None, &mut baseline);
            let previous_v = v2.clone();
            let previous_m = direct.momentum.clone();
            // Materialize a separate expected snapshot, including on steps
            // where another owner retains model and momentum storage.
            let expected_v = previous_v.clone().into_data_async().await.unwrap();
            let expected_m = if let Some(previous) = &previous_m {
                Some((
                    previous.moment_1.clone().into_data_async().await.unwrap(),
                    previous.moment_2.clone().into_data_async().await.unwrap(),
                ))
            } else {
                None
            };
            v2 = CompactShGrad {
                rows: rows.clone(),
                compact_from_global: ids.clone(),
            }
            .step(&adam, 0.002, v2, extra.as_ref(), &mut direct, false);
            compare(
                &Tensor::from_data(expected_v, &device),
                &previous_v,
                "shared model before step",
            )
            .await;
            if let (Some(previous), Some((m1, m2))) = (previous_m, expected_m) {
                compare(
                    &Tensor::from_data(m1, &device),
                    &previous.moment_1,
                    "shared first moment before step",
                )
                .await;
                compare(
                    &Tensor::from_data(m2, &device),
                    &previous.moment_2,
                    "shared second moment before step",
                )
                .await;
            }
            v1 = CompactShGrad {
                rows,
                compact_from_global: ids,
            }
            .step_blocks(&adam, 0.002, &v1, extra.as_ref(), &mut compact, 2, false);
            compare(&v0, &v1, "SH parameter").await;
            let a = baseline.momentum.as_ref().unwrap();
            let b = compact.momentum.as_ref().unwrap();
            let d = direct.momentum.as_ref().unwrap();
            compare(&v0, &v2, "direct SH parameter").await;
            compare(&a.moment_1, &d.moment_1, "direct first moment").await;
            compare(&a.moment_2, &d.moment_2, "direct second moment").await;
            assert_eq!(a.time, d.time, "direct bias-correction step");
            assert_eq!(a.time, b.time, "bias-correction step");
            compare(&a.moment_1, &b.moment_1, "first moment").await;
            compare(&a.moment_2, &b.moment_2, "second moment").await;
        }
    }
}

#[tokio::test]
async fn packed_sh_direct_adam_matches_block_update() {
    use brush_render::packed_sh::{decode, encode};
    let device = Device::from(brush_cube::test_helpers::test_device().await);
    let adam = AdamScaled::new(1e-15);
    let (n, k) = (5, 16);
    let initial = (0..n * k * 3)
        .map(|i| (i as f32 % 13. - 6.) * 0.018)
        .collect();
    let values = encode(
        Tensor::from_data(TensorData::new(initial, [n, k, 3]), &device),
        16,
    );
    for packed_first in [false, true] {
        let mut direct_v = values.clone();
        let mut ref_v = values.clone();
        let mut direct_state = AdamState::new(None, true);
        let mut ref_state = direct_state.clone();
        for ids in [[1, 2, 0, 1, 0], [0; 5], [0, 2, 1, 0, 1]] {
            let inv = Tensor::<1, Int>::from_data(TensorData::new(ids.to_vec(), [n]), &device);
            let mut data = vec![0f32; k * 3];
            data.extend((0..k * 6).map(|i| (i as f32 % 9. - 4.) * 0.033));
            let grad = Tensor::from_data(TensorData::new(data, [3, k, 3]), &device);
            direct_v = CompactShGrad {
                rows: grad.clone(),
                compact_from_global: inv.clone(),
            }
            .step(
                &adam,
                0.002,
                direct_v,
                None,
                &mut direct_state,
                packed_first,
            );
            ref_v = CompactShGrad {
                rows: grad,
                compact_from_global: inv,
            }
            .step_blocks(&adam, 0.002, &ref_v, None, &mut ref_state, 2, packed_first);
            compare(
                &decode(ref_v.clone(), k, 16),
                &decode(direct_v.clone(), k, 16),
                "packed model",
            )
            .await;
            let a = ref_state.momentum.as_ref().unwrap();
            let b = direct_state.momentum.as_ref().unwrap();
            compare(
                &decode(a.moment_1.clone(), k, 8),
                &decode(b.moment_1.clone(), k, 8),
                "packed first moment",
            )
            .await;
            compare(&a.moment_2, &b.moment_2, "packed second moment").await;
        }
    }
}
