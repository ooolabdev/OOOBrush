//! Reduced-second-moment Adam directly from the primary render's visible SH rows.
use crate::{
    burn_glue::{unwrap_wgpu_float, unwrap_wgpu_int},
    fusion::bind,
    packed_sh::{kernels::adam_packed_rows, storage_width},
};
use brush_cube::{MainBackend, create_tensor};
use burn::{
    backend::{BackendTensor, DispatchKindConversion, DispatchTensor},
    cubecl::{CubeDim, calculate_cube_count_elemwise},
    tensor::{DType, Int, Tensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};

/// Preserve value semantics if a viewer, checkpoint, or another optimizer
/// still holds the old storage. Exclusively owned, contiguous rows are updated
/// in place, including their first and second moments.
fn writable(t: CubeTensor) -> CubeTensor {
    let t = into_contiguous(t);
    if t.can_mut() && t.is_nonoverlapping() {
        t
    } else {
        t.copy()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step(
    values: Tensor<3>,
    previous: Option<(Tensor<3>, Tensor<3>)>,
    gradients: Tensor<3>,
    compact_from_global: Tensor<1, Int>,
    scales: Tensor<3>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    corr1: f32,
    corr2: f32,
    eps: f32,
    packed_first: bool,
) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
    let [n, width, channels] = values.dims();
    let coeffs = gradients.dims()[1];
    let packed = channels == 1;
    let packed_first = packed_first && coeffs > 1;
    assert_eq!(
        compact_from_global.dims(),
        [n],
        "one gradient index per model row"
    );
    assert_eq!(
        scales.dims(),
        [1, coeffs, 1],
        "one learning rate per SH coefficient"
    );
    assert_eq!(
        gradients.dims()[2],
        3,
        "each coefficient gradient has three colour channels"
    );
    assert_eq!(
        width,
        if packed {
            storage_width(coeffs, 16)
        } else {
            coeffs
        },
        "SH values and gradients must have the same logical degree"
    );
    assert!(
        packed || !packed_first,
        "quantized momentum requires packed SH values"
    );
    let first_shape = if packed_first {
        [n, storage_width(coeffs, 8), 1]
    } else {
        [n, coeffs, 3]
    };
    let initialized = previous.is_some();
    let v = unwrap_wgpu_float(values);
    let fusion = v.client.clone();
    let float =
        |t| into_contiguous(fusion.resolve_tensor_float::<CubeBackend>(unwrap_wgpu_float(t)));
    let gradients = float(gradients);
    let inv = into_contiguous(
        fusion.resolve_tensor_int::<CubeBackend>(unwrap_wgpu_int(compact_from_global)),
    );
    let scales = float(scales);
    let v = writable(fusion.resolve_tensor_float::<CubeBackend>(v));
    let (m, s) = if let Some((m, s)) = previous {
        assert_eq!(
            m.dims(),
            first_shape,
            "first momentum must match the selected SH storage"
        );
        assert_eq!(s.dims(), [n, 1, 1], "one shared SH variance per splat");
        (writable(float(m)), writable(float(s)))
    } else {
        (
            create_tensor(first_shape, &v.device, DType::F32),
            create_tensor([n, 1, 1], &v.device, DType::F32),
        )
    };
    if n > 0 {
        let client = v.client.clone();
        let dim = CubeDim::new_1d(128);
        let count = calculate_cube_count_elemwise(&client, n, dim);
        if packed {
            adam_packed_rows::launch(
                &client,
                count,
                dim,
                v.clone().into_tensor_arg(),
                m.clone().into_tensor_arg(),
                s.clone().into_tensor_arg(),
                gradients.into_tensor_arg(),
                inv.into_tensor_arg(),
                scales.into_tensor_arg(),
                lr,
                beta1,
                beta2,
                corr1,
                corr2,
                eps,
                coeffs as u32,
                initialized,
                packed_first,
            );
        } else {
            kernels::adam_rows::launch(
                &client,
                count,
                dim,
                v.clone().into_tensor_arg(),
                m.clone().into_tensor_arg(),
                s.clone().into_tensor_arg(),
                gradients.into_tensor_arg(),
                inv.into_tensor_arg(),
                scales.into_tensor_arg(),
                lr,
                beta1,
                beta2,
                corr1,
                corr2,
                eps,
                coeffs as u32,
                initialized,
            );
        }
    }
    let wrap = |t| {
        Tensor::from_dispatch(
            <DispatchTensor as DispatchKindConversion<MainBackend>>::from_backend(
                BackendTensor::Float(bind(&fusion, t)),
            ),
        )
    };
    (wrap(v), wrap(m), wrap(s))
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    #[allow(clippy::too_many_arguments)]
    #[cube(launch)]
    pub fn adam_rows(
        values: &mut Tensor<f32>,
        first: &mut Tensor<f32>,
        second: &mut Tensor<f32>,
        gradients: &Tensor<f32>,
        compact_from_global: &Tensor<u32>,
        scales: &Tensor<f32>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        corr1: f32,
        corr2: f32,
        eps: f32,
        #[comptime] coeffs: u32,
        #[comptime] initialized: bool,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row as usize >= values.shape(0) {
            terminate!();
        }
        let channels = comptime![coeffs * 3];
        let dst = row * channels;
        let src = compact_from_global[row as usize] * channels;
        let mut sq = 0.0f32;
        for c in 0u32..channels {
            let g = gradients[(src + c) as usize];
            sq += g * g;
        }
        let mut variance = (sq / comptime![channels as f32]) * (1.0f32 - beta2);
        if comptime![initialized] {
            variance += second[row as usize] * beta2;
        }
        second[row as usize] = variance;
        let denom = f32::sqrt(variance * corr2) + eps;
        for c in 0u32..channels {
            let mut moment = gradients[(src + c) as usize] * (1.0f32 - beta1);
            if comptime![initialized] {
                moment += first[(dst + c) as usize] * beta1;
            }
            first[(dst + c) as usize] = moment;
            let step = (moment * corr1) / denom;
            values[(dst + c) as usize] -= step * (scales[(c / 3u32) as usize] * lr);
        }
    }
}
