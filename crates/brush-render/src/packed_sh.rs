//! GPU storage for experimental high-order SH coefficients and first moments.
//!
//! A physical row is [DC.r, DC.g, DC.b, amplitude, packed words...]. Row
//! independence lets refinement gather, copy, or zero a row without recoding
//! its neighbours. Packing into finite, *normal* f32 bit patterns lets the
//! existing float parameter, gather and checkpoint plumbing move rows without
//! NaN canonicalization or flushing subnormals. The payload words are never
//! operands in floating point arithmetic.

use crate::{burn_glue::unwrap_wgpu_float, fusion::bind};
use brush_cube::{MainBackend, create_tensor};
use burn::{
    Tensor,
    backend::{BackendTensor, DispatchKindConversion, DispatchTensor},
    tensor::DType,
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous};

pub fn storage_width(coeffs: usize, bits: u32) -> usize {
    assert!(
        matches!(bits, 8 | 16),
        "unsupported packed SH code width: {bits} bits"
    );
    4 + ((coeffs - 1) * 3).div_ceil(32 / bits as usize)
}

pub fn coeffs_in_value_row(width: usize, channels: usize) -> usize {
    if channels == 3 {
        return width;
    }
    assert_eq!(channels, 1, "packed SH tensors must have one word per lane");
    [4, 9, 16, 25]
        .into_iter()
        .find(|&k| storage_width(k, 16) == width)
        .expect("invalid packed SH value row")
}

/// Encode finite input blocks on the inner backend. SH0 has no high bands.
pub fn encode(dense: Tensor<3>, bits: u32) -> Tensor<3> {
    let [_, coeffs, channels] = dense.dims();
    assert_eq!(
        channels, 3,
        "dense SH input must contain an RGB triplet per coefficient"
    );
    if coeffs == 1 {
        return dense;
    }
    transcode(dense, coeffs, bits, true)
}

/// Resize and pack in one dispatch so SH0 initialization never needs an
/// intermediate full-size dense model. Missing high-order terms are zero.
pub(crate) fn encode_at_degree(dense: Tensor<3>, coeffs: usize) -> Tensor<3> {
    assert!(
        coeffs > 1,
        "packing a destination with only DC would lose its dense SH0 layout"
    );
    assert_eq!(
        dense.dims()[2],
        3,
        "initial SH input must contain RGB coefficients"
    );
    transcode(dense, coeffs, 16, true)
}

/// Decode a slice of packed rows on the inner backend.
pub fn decode(packed: Tensor<3>, coeffs: usize, bits: u32) -> Tensor<3> {
    if packed.dims()[2] == 3 {
        return packed;
    }
    assert_eq!(
        packed.dims()[1],
        storage_width(coeffs, bits),
        "physical SH row width does not match {coeffs} coefficients at {bits} bits"
    );
    transcode(packed, coeffs, bits, false)
}

fn transcode(source: Tensor<3>, coeffs: usize, bits: u32, encode: bool) -> Tensor<3> {
    use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};

    let [n, source_width, _] = source.dims();
    let shape = if encode {
        [n, storage_width(coeffs, bits), 1]
    } else {
        [n, coeffs, 3]
    };
    let source = unwrap_wgpu_float(source);
    let fusion = source.client.clone();
    let source = into_contiguous(fusion.resolve_tensor_float::<CubeBackend>(source));
    let out = create_tensor(shape, &source.device, DType::F32);
    if n != 0 {
        let client = source.client.clone();
        let dim = CubeDim::new_1d(128);
        kernels::transcode_rows::launch(
            &client,
            calculate_cube_count_elemwise(&client, n, dim),
            dim,
            source.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            coeffs as u32,
            if encode {
                source_width as u32
            } else {
                coeffs as u32
            },
            bits,
            encode,
        );
    }
    Tensor::from_dispatch(
        <DispatchTensor as DispatchKindConversion<MainBackend>>::from_backend(
            BackendTensor::Float(bind(&fusion, out)),
        ),
    )
}

#[doc(hidden)]
pub mod kernels {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    // Reserve top-byte codes so the packed f32 word has a normal exponent.
    // The remaining signed range is symmetric, including exact zero.
    #[cube]
    pub fn limit(#[comptime] bits: u32) -> comptime_type!(u32) {
        comptime![if bits == 16 { 32000u32 } else { 125u32 }]
    }

    #[cube]
    pub fn read_value(data: &Tensor<f32>, base: u32, index: u32, #[comptime] bits: u32) -> f32 {
        if index < 3u32 {
            data[(base + index) as usize]
        } else {
            let scale = data[(base + 3u32) as usize];
            let lane = index - 3u32;
            let lanes = comptime![32u32 / bits];
            let raw = u32::reinterpret(data[(base + 4u32 + lane / lanes) as usize]);
            decode_lane(raw, lane, scale, bits)
        }
    }

    // CubeCL uses distinct expanded types for immutable and mutable tensor
    // references, so the in-place Adam kernel loads its own storage words.
    #[allow(clippy::needless_pass_by_ref_mut)] // CubeCL cannot reborrow a mutable tensor binding as immutable.
    #[cube]
    fn read_in_place(data: &mut Tensor<f32>, base: u32, index: u32, #[comptime] bits: u32) -> f32 {
        if index < 3u32 {
            data[(base + index) as usize]
        } else {
            let lane = index - 3u32;
            let lanes = comptime![32u32 / bits];
            let raw = u32::reinterpret(data[(base + 4u32 + lane / lanes) as usize]);
            decode_lane(raw, lane, data[(base + 3u32) as usize], bits)
        }
    }

    #[cube]
    fn decode_lane(raw: u32, lane: u32, scale: f32, #[comptime] bits: u32) -> f32 {
        let lanes = comptime![32u32 / bits];
        let bias = select((raw >> 24u32) >= 129u32, 3u32, 1u32);
        let word = raw - (bias << 24u32);
        let code = (word >> ((lane % lanes) * bits)) & comptime![(1u32 << bits) - 1u32];
        (code as f32 - comptime![limit(bits) as f32]) * scale
    }

    #[cube]
    pub fn code(value: f32, max_abs: f32, #[comptime] bits: u32) -> u32 {
        let q = if max_abs > 0.0f32 && brush_cube::is_finite_f32(value) {
            f32::round(value / max_abs * comptime![limit(bits) as f32])
        } else {
            0.0f32
        };
        (q + comptime![limit(bits) as f32]) as u32
    }

    #[cube]
    pub fn word_to_float(payload: u32) -> f32 {
        let bias = select((payload >> 24u32) >= 126u32, 3u32, 1u32);
        f32::reinterpret(payload + (bias << 24u32))
    }

    #[cube]
    fn scale(max_abs: f32, finite: bool, #[comptime] bits: u32) -> f32 {
        select(
            finite,
            max_abs / comptime![limit(bits) as f32],
            f32::reinterpret(0x7fc00000u32),
        )
    }

    /// Write a thread-local row after measuring the amplitude of its high bands.
    #[cube]
    fn store_row(
        source: &Array<f32>,
        out: &mut Tensor<f32>,
        base: u32,
        max_abs: f32,
        finite: bool,
        #[comptime] channels: u32,
        #[comptime] bits: u32,
    ) {
        let lanes = comptime![32u32 / bits];
        let words = comptime![(channels - 3).div_ceil(lanes)];
        for dc in 0u32..3u32 {
            out[(base + dc) as usize] = source[dc as usize];
        }
        out[(base + 3u32) as usize] = scale(max_abs, finite, bits);
        for word in 0u32..words {
            let mut payload = 0u32;
            #[unroll]
            for j in 0u32..lanes {
                let index = 3u32 + word * lanes + j;
                let mut value = 0.0f32;
                if index < channels && finite {
                    value = source[index as usize];
                }
                payload |= code(value, max_abs, bits) << (j * bits);
            }
            out[(base + 4u32 + word) as usize] = word_to_float(payload);
        }
    }

    /// Each invocation owns one complete parameter/state row. No global dense
    /// master, dense gradient gather or full-model staging buffers are needed.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch)]
    pub fn adam_packed_rows(
        values: &mut Tensor<f32>,
        m1: &mut Tensor<f32>,
        m2: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        inv: &Tensor<u32>,
        scales: &Tensor<f32>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        corr1: f32,
        corr2: f32,
        eps: f32,
        #[comptime] coeffs: u32,
        #[comptime] initialized: bool,
        #[comptime] packed_m1: bool,
        #[comptime] factorized: bool,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row as usize >= values.shape(0) {
            terminate!();
        }
        let channels = comptime![3 * coeffs];
        let base = row * comptime![4 + (channels - 3).div_ceil(2)];
        let mbase = row
            * comptime![if packed_m1 {
                4 + (channels - 3).div_ceil(4)
            } else {
                channels
            }];
        let source = crate::bwd::compact_adam::kernels::gradient_row(
            grad,
            inv[row as usize],
            coeffs,
            factorized,
        );
        let mut square_sum = 0.0f32;
        for c in 0u32..channels {
            let g = crate::bwd::compact_adam::kernels::gradient_at(&source, c, coeffs, factorized);
            square_sum += g * g;
        }
        let mut prev_v = 0.0f32;
        if comptime![initialized] {
            prev_v = m2[row as usize];
        }
        let v = prev_v * beta2 + (square_sum / channels as f32) * (1.0f32 - beta2);
        m2[row as usize] = v;
        let denom = f32::sqrt(v * corr2) + eps;

        let mut new_values = Array::<f32>::new(comptime![channels as usize]);
        let mut new_m = Array::<f32>::new(comptime![if packed_m1 { channels as usize } else { 1 }]);
        let mut max_value = 0.0f32;
        let mut max_m = 0.0f32;
        let mut finite_value = true;
        let mut finite_m = true;
        for c in 0u32..channels {
            let mut prev_m = 0.0f32;
            if comptime![initialized] {
                if comptime![packed_m1] {
                    prev_m = read_in_place(m1, mbase, c, 8u32);
                } else {
                    prev_m = m1[(mbase + c) as usize];
                }
            }
            let g = crate::bwd::compact_adam::kernels::gradient_at(&source, c, coeffs, factorized);
            let m = prev_m * beta1 + g * (1.0f32 - beta1);
            let update = (m * corr1) / denom * (scales[(c / 3u32) as usize] * lr);
            let value = read_in_place(values, base, c, 16u32) - update;
            new_values[c as usize] = value;
            if comptime![packed_m1] {
                new_m[c as usize] = m;
            } else {
                m1[(mbase + c) as usize] = m;
            }
            if c >= 3u32 {
                max_value = f32::max(max_value, f32::abs(value));
                finite_value = finite_value && brush_cube::is_finite_f32(value);
                if comptime![packed_m1] {
                    max_m = f32::max(max_m, f32::abs(m));
                    finite_m = finite_m && brush_cube::is_finite_f32(m);
                }
            }
        }
        store_row(
            &new_values,
            values,
            base,
            max_value,
            finite_value,
            channels,
            16u32,
        );
        if comptime![packed_m1] {
            store_row(&new_m, m1, mbase, max_m, finite_m, channels, 8u32);
        }
    }

    #[cube(launch)]
    pub fn transcode_rows(
        source: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] coeffs: u32,
        #[comptime] source_coeffs: u32,
        #[comptime] bits: u32,
        #[comptime] encode: bool,
    ) {
        let row = ABSOLUTE_POS as u32;
        if row as usize >= source.shape(0) {
            terminate!();
        }
        let channels = comptime![3 * coeffs];
        let source_channels = comptime![3 * source_coeffs];
        let kept_channels = comptime![source_channels.min(channels)];
        let lanes = comptime![32u32 / bits];
        let words = comptime![(channels - 3).div_ceil(lanes)];
        let dense = row * source_channels;
        let store = row * (words + 4u32);
        if comptime![encode] {
            let mut max_abs = 0.0f32;
            let mut finite = true;
            for i in 3u32..kept_channels {
                let v = source[(dense + i) as usize];
                max_abs = f32::max(max_abs, f32::abs(v));
                finite = finite && brush_cube::is_finite_f32(v);
            }
            for i in 0u32..3u32 {
                out[(store + i) as usize] = source[(dense + i) as usize];
            }
            // Preserve non-finite rows for the existing refine/validation path.
            out[(store + 3u32) as usize] = scale(max_abs, finite, bits);
            for word in 0u32..words {
                let mut payload = 0u32;
                #[unroll]
                for j in 0u32..lanes {
                    let idx = 3u32 + word * lanes + j;
                    let mut value = 0.0f32;
                    if idx < kept_channels && finite {
                        value = source[(dense + idx) as usize];
                    }
                    payload |= code(value, max_abs, bits) << (j * bits);
                }
                out[(store + 4u32 + word) as usize] = word_to_float(payload);
            }
        } else {
            for i in 0u32..channels {
                out[(dense + i) as usize] = read_value(source, store, i, bits);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        camera::Camera,
        gaussian_splats::{SplatRenderMode, Splats, TextureMode, render_splats},
        kernels::camera_model::CameraModel,
    };
    use burn::tensor::{Device, Int, TensorData};
    use glam::{Quat, Vec2, Vec3};
    use wasm_bindgen_test::wasm_bindgen_test;

    async fn read(t: Tensor<3>) -> Vec<f32> {
        t.into_data_async().await.unwrap().try_into_vec().unwrap()
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn packed_sh_gpu_codec_preserves_dc_zero_tail_and_row_identity() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        for coeffs in [1, 4, 9, 16, 25] {
            let len = coeffs * 3;
            let mut data = vec![0f32; 3 * len];
            for (i, value) in data[len..].iter_mut().enumerate() {
                *value = ((i as i32 * 33 % 89) - 44) as f32 * 0.019;
            }
            let dense = Tensor::from_data(TensorData::new(data.clone(), [3, coeffs, 3]), &device);
            for bits in [8, 16] {
                let packed = encode(dense.clone(), bits);
                if coeffs == 1 {
                    assert_eq!(
                        packed.dims(),
                        [3, 1, 3],
                        "packing DC must retain the native triplet"
                    );
                } else {
                    let width = storage_width(coeffs, bits);
                    assert_eq!(
                        packed.dims(),
                        [3, width, 1],
                        "wrong physical width for {bits}-bit SH"
                    );
                    for row in read(packed.clone()).await.chunks_exact(width) {
                        assert!(
                            row[4..].iter().all(|word| word.is_normal()),
                            "a {bits}-bit payload word could be flushed or classified non-finite"
                        );
                    }
                }
                // Refine duplicates surviving colour rows and resets new
                // momentum rows by writing physical zero rows.
                let indices =
                    Tensor::<1, Int>::from_data(TensorData::new(vec![2i32, 0, 2, 1], [4]), &device);
                let reordered = packed.select(0, indices);
                let mut shape = reordered.dims();
                shape[0] = 1;
                let reordered = Tensor::cat(vec![reordered, Tensor::zeros(shape, &device)], 0);
                let actual = read(decode(reordered, coeffs, bits)).await;
                let limit = if bits == 8 { 125. } else { 32000. };
                for (row, expected_id) in [2, 0, 2, 1, 0].into_iter().enumerate() {
                    let expected = &data[expected_id * len..(expected_id + 1) * len];
                    let amplitude = expected[3..].iter().map(|x| x.abs()).fold(0f32, f32::max);
                    for (i, &v) in expected.iter().enumerate() {
                        let got = actual[row * len + i];
                        if i < 3 || v == 0. {
                            assert_eq!(
                                v, got,
                                "DC or zero changed in {bits}-bit row {row} channel {i}"
                            );
                        } else {
                            assert!(
                                (got - v).abs() <= amplitude / (2. * limit) + 2e-7,
                                "{bits}-bit quantization exceeds half a level in row {row} channel {i}: {v} vs {got}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn packed_sh_invalid_values_remain_visible_to_existing_refine_checks() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        let mut values = vec![0.25; 24];
        values[7] = f32::INFINITY;
        values[12] = f32::NAN;
        let dense = Tensor::from_data(TensorData::new(values, [2, 4, 3]), &device);
        for bits in [8, 16] {
            let width = storage_width(4, bits);
            let packed = read(encode(dense.clone(), bits)).await;
            assert!(
                packed[3].is_nan(),
                "non-finite high band marks the row scale"
            );
            assert!(packed[width].is_nan(), "DC remains unchanged");
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn packed_sh_initialization_preserves_source_bands_and_zero_fills_new_bands() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        for (from, to) in [(1, 16), (4, 16), (25, 4)] {
            let len = from * 3;
            let data = (0..2 * len)
                .map(|i| (i as f32 - 15.0) * 0.013)
                .collect::<Vec<_>>();
            let dense = Tensor::from_data(TensorData::new(data.clone(), [2, from, 3]), &device);
            let packed = encode_at_degree(dense, to);
            assert_eq!(
                packed.dims(),
                [2, storage_width(to, 16), 1],
                "initialization did not allocate the requested {to} coefficients"
            );
            let decoded = read(decode(packed, to, 16)).await;
            for row in 0..2 {
                for i in 0..3 * to {
                    let expected = if i < len { data[row * len + i] } else { 0.0 };
                    let actual = decoded[row * 3 * to + i];
                    if i < 3 || i >= len {
                        assert_eq!(
                            actual, expected,
                            "DC or new high band changed at row {row} channel {i}"
                        );
                    } else {
                        assert!(
                            (actual - expected).abs() <= 0.00004,
                            "retained band mismatch ({from} to {to} coefficients) at row {row} channel {i}"
                        );
                    }
                }
            }
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn packed_sh_renderer_matches_the_same_decoded_model() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        let dense = Splats::from_raw(
            vec![0.05, -0.03, 1.5, 0.1, 0.1, 1.8],
            vec![1., 0., 0., 0., 1., 0., 0., 0.],
            vec![-1.75; 6],
            (0..96).map(|i| (i as f32 % 9. - 4.) * 0.11).collect(),
            vec![0.6, 0.8],
            SplatRenderMode::Default,
            &device,
        );
        let packed = dense.with_packed_sh();
        assert_eq!(
            packed.sh_degree(),
            3,
            "packed rows must retain logical SH degree 3"
        );
        let unpacked = packed.clone().with_unpacked_sh();
        let camera = Camera::new(
            Vec3::ZERO,
            Quat::IDENTITY,
            0.8,
            0.8,
            Vec2::splat(0.5),
            CameraModel::Pinhole,
        );
        let render = async |model| {
            let (image, aux) = render_splats(
                model,
                &camera,
                glam::uvec2(33, 25),
                Vec3::ZERO,
                None,
                TextureMode::FloatDepthNormal,
            )
            .await;
            assert_eq!(
                aux.num_visible, 2,
                "both test splats must contribute to the renderer comparison"
            );
            read(image).await
        };
        let a = render(packed).await;
        let b = render(unpacked).await;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 1e-6, "render mismatch at {i}: {x} vs {y}");
        }
    }
}
