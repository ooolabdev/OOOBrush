//! Reduced-second-moment Adam directly from the primary render's visible SH rows.
use crate::{
    burn_glue::{unwrap_wgpu_float, unwrap_wgpu_int},
    fusion::bind,
    packed_sh::{coeffs_in_value_row, kernels::adam_packed_rows, storage_width},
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
    let coeffs = coeffs_in_value_row(width, channels);
    // Two triplets are a color cotangent + direction; no valid SH degree
    // has two coefficients. SH0 keeps its original three-float gradient.
    let factorized = gradients.dims()[1] == 2;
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
    assert!(
        if factorized {
            coeffs > 1
        } else {
            gradients.dims()[1] == coeffs
        },
        "SH values and gradient layout must agree"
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
                factorized,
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
                factorized,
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

/// Materialize already gathered rows for a bounded extra-gradient block,
/// or for a caller that explicitly requests the logical coefficient VJP.
pub fn expand_rows(rows: Tensor<3>, coeffs: usize) -> Tensor<3> {
    let [n, width, channels] = rows.dims();
    assert_eq!(channels, 3, "SH VJP storage consists of RGB triplets");
    if width != 2 {
        assert_eq!(width, coeffs, "expanded SH VJP has the wrong degree");
        return rows;
    }
    assert!(
        matches!(coeffs, 4 | 9 | 16 | 25),
        "factorized SH VJP requires degree 1 through 4"
    );
    let rows = unwrap_wgpu_float(rows);
    let fusion = rows.client.clone();
    let rows = into_contiguous(fusion.resolve_tensor_float::<CubeBackend>(rows));
    let out = create_tensor([n, coeffs, 3], &rows.device, DType::F32);
    if n > 0 {
        let client = rows.client.clone();
        let dim = CubeDim::new_1d(128);
        kernels::expand::launch(
            &client,
            calculate_cube_count_elemwise(&client, n, dim),
            dim,
            rows.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            coeffs as u32,
        );
    }
    Tensor::from_dispatch(
        <DispatchTensor as DispatchKindConversion<MainBackend>>::from_backend(
            BackendTensor::Float(bind(&fusion, out)),
        ),
    )
}

pub(crate) mod kernels {
    use crate::kernels::{sh::sh_basis, types::Vec3A};
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    /// Keep only K basis values and the RGB cotangent live in the factorized
    /// case. Both Adam passes use the same channel order as the dense VJP.
    #[cube]
    pub fn gradient_row(
        data: &Tensor<f32>,
        row: u32,
        #[comptime] coeffs: u32,
        #[comptime] factorized: bool,
    ) -> Array<f32> {
        let mut local = Array::<f32>::new(comptime![
            (if factorized { coeffs + 3 } else { coeffs * 3 }) as usize
        ]);
        if comptime![factorized] {
            let base = (row * 6u32) as usize;
            let v = Vec3A::new(data[base + 3], data[base + 4], data[base + 5]);
            sh_basis(&mut local, comptime![coeffs.isqrt() - 1], v);
            local[coeffs as usize] = data[base];
            local[(coeffs + 1u32) as usize] = data[base + 1];
            local[(coeffs + 2u32) as usize] = data[base + 2];
        } else {
            let base = row * comptime![coeffs * 3];
            for c in 0u32..comptime![coeffs * 3] {
                local[c as usize] = data[(base + c) as usize];
            }
        }
        local
    }

    #[cube]
    pub fn gradient_at(
        local: &Array<f32>,
        channel: u32,
        #[comptime] coeffs: u32,
        #[comptime] factorized: bool,
    ) -> f32 {
        if comptime![factorized] {
            local[(coeffs + channel % 3u32) as usize] * local[(channel / 3u32) as usize]
        } else {
            local[channel as usize]
        }
    }

    #[cube(launch)]
    pub fn expand(data: &Tensor<f32>, out: &mut Tensor<f32>, #[comptime] coeffs: u32) {
        let row = ABSOLUTE_POS as u32;
        if row as usize >= out.shape(0) {
            terminate!();
        }
        let local = gradient_row(data, row, coeffs, true);
        let channels = comptime![3 * coeffs];
        for c in 0u32..channels {
            out[(row * channels + c) as usize] = gradient_at(&local, c, coeffs, true);
        }
    }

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
        #[comptime] factorized: bool,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row as usize >= values.shape(0) {
            terminate!();
        }
        let channels = comptime![coeffs * 3];
        let dst = row * channels;
        let source = gradient_row(
            gradients,
            compact_from_global[row as usize],
            coeffs,
            factorized,
        );
        let mut sq = 0.0f32;
        for c in 0u32..channels {
            let g = gradient_at(&source, c, coeffs, factorized);
            sq += g * g;
        }
        let mut variance = (sq / comptime![channels as f32]) * (1.0f32 - beta2);
        if comptime![initialized] {
            variance += second[row as usize] * beta2;
        }
        second[row as usize] = variance;
        let denom = f32::sqrt(variance * corr2) + eps;
        for c in 0u32..channels {
            let mut moment = gradient_at(&source, c, coeffs, factorized) * (1.0f32 - beta1);
            if comptime![initialized] {
                moment += first[(dst + c) as usize] * beta1;
            }
            first[(dst + c) as usize] = moment;
            let step = (moment * corr1) / denom;
            values[(dst + c) as usize] -= step * (scales[(c / 3u32) as usize] * lr);
        }
    }
}
