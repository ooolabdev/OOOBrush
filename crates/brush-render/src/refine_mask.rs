//! Row-wise non-finite flags for low-memory refinement.
use crate::{Splats, burn_glue::unwrap_wgpu_float, fusion::bind};
use brush_cube::{MainBackend, create_tensor};
use burn::{
    backend::{BackendTensor, DispatchKindConversion, DispatchTensor},
    cubecl::{CubeDim, calculate_cube_count_elemwise},
    tensor::{Bool, BoolDType, Tensor},
};
use burn_cubecl::CubeBackend;

/// Check the same raw parameter elements as the dense refine path. A packed
/// colour row includes its DC, quantization scale and physical payload words.
/// The codec marks a non-finite high band by storing a NaN scale.
pub fn non_finite_rows(splats: &Splats) -> Tensor<1, Bool> {
    let device = splats.device();
    let n = splats.num_splats() as usize;
    if n == 0 {
        return Tensor::empty([0], &device);
    }
    let transforms = unwrap_wgpu_float(splats.transforms.val().without_autodiff());
    let fusion = transforms.client.clone();
    let transforms = fusion.resolve_tensor_float::<CubeBackend>(transforms);
    let sh = fusion.resolve_tensor_float::<CubeBackend>(unwrap_wgpu_float(
        splats.sh_coeffs.val().without_autodiff(),
    ));
    let opacity = fusion.resolve_tensor_float::<CubeBackend>(unwrap_wgpu_float(
        splats.raw_opacities.val().without_autodiff(),
    ));
    let bool_dtype = device.settings().bool_dtype;
    let flags = create_tensor([n], &transforms.device, bool_dtype.into());
    let launch = match bool_dtype {
        BoolDType::U8 => kernels::check_rows::launch::<u8>,
        BoolDType::U32 => kernels::check_rows::launch::<u32>,
        BoolDType::Native => unreachable!("Cube backends use integer storage for boolean flags"),
    };
    let client = transforms.client.clone();
    let dim = CubeDim::new_1d(128);
    launch(
        &client,
        calculate_cube_count_elemwise(&client, n, dim),
        dim,
        transforms.into_tensor_arg(),
        sh.into_tensor_arg(),
        opacity.into_tensor_arg(),
        flags.clone().into_tensor_arg(),
    );
    let mask = Tensor::from_dispatch(
        <DispatchTensor as DispatchKindConversion<MainBackend>>::from_backend(BackendTensor::Bool(
            bind(&fusion, flags),
        )),
    );
    if device.is_autodiff() {
        mask.autodiff()
    } else {
        mask
    }
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    #[cube(launch)]
    pub fn check_rows<Flag: Int>(
        transforms: &Tensor<f32>,
        sh: &Tensor<f32>,
        opacity: &Tensor<f32>,
        flags: &mut Tensor<Flag>,
    ) {
        let row = ABSOLUTE_POS;
        if row >= flags.len() {
            terminate!();
        }
        // Use tensor strides directly so a non-contiguous parameter view
        // never requires a second full-size copy just to perform this check.
        let tbase = row * transforms.stride(0);
        let sbase = row * sh.stride(0);
        let mut finite = brush_cube::is_finite_f32(opacity[row * opacity.stride(0)]);
        for t in 0..transforms.shape(1) {
            finite =
                finite && brush_cube::is_finite_f32(transforms[tbase + t * transforms.stride(1)]);
        }
        for k in 0..sh.shape(1) {
            for c in 0..sh.shape(2) {
                finite = finite
                    && brush_cube::is_finite_f32(sh[sbase + k * sh.stride(1) + c * sh.stride(2)]);
            }
        }
        flags[row] = Flag::cast_from(select(finite, 0u32, 1u32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_splats::SplatRenderMode;
    use burn::tensor::{Device, TensorData};
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn non_finite_rows_match_physical_refine_masks() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        let n = 131;
        for k in [1, 16] {
            let mut values = vec![-0.0f32; n * k * 3];
            values[2 * k * 3] = f32::NAN;
            values[4 * k * 3 - 1] = f32::NEG_INFINITY;
            values[6 * k * 3 - 1] = f32::MAX;
            let mut model = Splats::from_raw(
                vec![0.; n * 3],
                [1., 0., 0., 0.].repeat(n),
                vec![0.; n * 3],
                values,
                vec![0.; n],
                SplatRenderMode::Default,
                &device,
            );
            // Use a real strided transform tensor with bad values in the
            // first and final rows; exercise the final partial workgroup.
            let mut transforms = vec![0.0; n * 10];
            transforms[9 * n] = f32::INFINITY;
            transforms[n - 1] = f32::NAN;
            let t =
                Tensor::<2>::from_data(TensorData::new(transforms, [10, n]), &device).transpose();
            let mut opacity = vec![0.0; n];
            opacity[1] = f32::NEG_INFINITY;
            model.transforms = model.transforms.map(|_| t);
            model.raw_opacities = model
                .raw_opacities
                .map(|_| Tensor::from_data(TensorData::new(opacity, [n]), &device));
            for mut candidate in [model.clone(), model.with_packed_sh()] {
                if candidate.sh_coeffs.dims()[2] == 1 {
                    // Corrupt one packed payload word as well as the NaN
                    // scale injected above; prune must check the physical row.
                    candidate.sh_coeffs = candidate.sh_coeffs.map(|v| {
                        v.slice_assign(
                            burn::tensor::s![6..7, 4..5, ..],
                            Tensor::from_data(
                                TensorData::new(vec![f32::INFINITY], [1, 1, 1]),
                                &device,
                            ),
                        )
                    });
                }
                let dense_mask = candidate
                    .transforms
                    .val()
                    .is_finite()
                    .bool_not()
                    .any_dim(1)
                    .squeeze_dim::<1>(1)
                    .bool_or(
                        candidate
                            .sh_coeffs
                            .val()
                            .flatten::<2>(1, 2)
                            .is_finite()
                            .bool_not()
                            .any_dim(1)
                            .squeeze_dim(1),
                    )
                    .bool_or(candidate.raw_opacities.val().is_finite().bool_not());
                let expected = dense_mask
                    .int()
                    .into_data_async()
                    .await
                    .unwrap()
                    .try_into_vec::<i32>()
                    .unwrap();
                let actual = non_finite_rows(&candidate)
                    .int()
                    .into_data_async()
                    .await
                    .unwrap()
                    .try_into_vec::<i32>()
                    .unwrap();
                assert_eq!(
                    actual,
                    expected,
                    "native refine mask differs for physical SH shape {:?}",
                    candidate.sh_coeffs.dims()
                );
                assert_eq!(
                    (
                        actual[0],
                        actual[1],
                        actual[2],
                        actual[3],
                        actual[5],
                        actual[n - 1]
                    ),
                    (1, 1, 1, 1, 0, 1),
                    "finite extremes, NaNs and infinities must remain distinguishable"
                );
            }
        }
    }
}
