//! Eager row copies at the refinement boundary. Each operation consumes physical
//! f32 rows (including opaque packed SH words) and returns a detached model or
//! momentum buffer. Ordinary tensor views retain their strides.
use crate::{
    burn_glue::{unwrap_wgpu_float, unwrap_wgpu_int},
    fusion::bind,
};
use brush_cube::{MainBackend, create_tensor};
use burn::{
    backend::{BackendTensor, DispatchKindConversion, DispatchTensor},
    cubecl::{CubeDim, calculate_cube_count_elemwise},
    tensor::{DType, Int, Tensor},
};
use burn_cubecl::{CubeBackend, kernel::untile};

/// Gather physical rows in exactly the given order. Duplicate indices copy
/// the same row. The caller supplies valid, nonnegative 32-bit indices.
pub fn select<const D: usize>(source: Tensor<D>, indices: Tensor<1, Int>) -> Tensor<D> {
    copy(source, Rows::Select(indices))
}

/// Append new physical rows into one contiguous destination.
pub fn append<const D: usize>(source: Tensor<D>, tail: Tensor<D>) -> Tensor<D> {
    copy(source, Rows::Append(tail))
}

/// Append zero rows, including the all-zero physical encoding of a packed moment.
pub fn append_zeros<const D: usize>(source: Tensor<D>, count: usize) -> Tensor<D> {
    copy(source, Rows::Zero { count, reset: None })
}

/// Reset the moments of split parents and append one zero row per child.
/// The second dispatch touches only the listed parents; repeated IDs are safe.
pub fn append_with_parent_reset<const D: usize>(
    source: Tensor<D>,
    parents: Tensor<1, Int>,
) -> Tensor<D> {
    copy(
        source,
        Rows::Zero {
            count: parents.dims()[0],
            reset: Some(parents),
        },
    )
}

enum Rows<const D: usize> {
    Select(Tensor<1, Int>),
    Append(Tensor<D>),
    Zero {
        count: usize,
        reset: Option<Tensor<1, Int>>,
    },
}

/// Confirm a final native topology result (including pending fusion work)
/// before publishing the new model count, without transferring its contents.
#[cfg(not(target_family = "wasm"))]
pub fn check<const D: usize>(result: &Tensor<D>) {
    let t = crate::burn_glue::resolve_to_cube_float(result.clone().without_autodiff());
    burn::cubecl::future::block_on(t.client.sync_buffers([&t.handle]))
        .expect("completing the final refined GPU parameter");
}

#[cfg(target_family = "wasm")]
pub fn check<const D: usize>(_result: &Tensor<D>) {
    // The native serial-compaction path is never selected by the web trainer.
}

fn copy<const D: usize>(source: Tensor<D>, rows: Rows<D>) -> Tensor<D> {
    assert!(D > 0, "a refinement tensor needs a leading splat dimension");
    let mut shape = source.dims();
    let old_rows = shape[0];
    let index_tensor = match &rows {
        Rows::Select(ids)
        | Rows::Zero {
            reset: Some(ids), ..
        } => Some(ids),
        _ => None,
    };
    let device = source.device().inner();
    assert_eq!(
        source.dtype(),
        DType::F32,
        "refinement parameters and moments must have f32 storage"
    );
    if let Some(ids) = index_tensor {
        assert!(
            matches!(ids.dtype(), DType::I32 | DType::U32),
            "refinement row IDs require 32-bit integer storage"
        );
        assert_eq!(
            ids.device().inner(),
            device,
            "refinement indices and parameters must share a device"
        );
        assert!(
            old_rows > 0 || ids.dims()[0] == 0,
            "an empty model has no selectable rows"
        );
    }
    let add = |n| {
        old_rows
            .checked_add(n)
            .expect("refined splat count overflow")
    };
    shape[0] = match &rows {
        Rows::Select(ids) => ids.dims()[0],
        Rows::Append(tail) => {
            assert_eq!(
                tail.dims()[1..],
                shape[1..],
                "appended rows must have the same physical width"
            );
            assert_eq!(
                tail.dtype(),
                source.dtype(),
                "appended rows must have the same storage type"
            );
            assert_eq!(
                tail.device().inner(),
                device,
                "appended rows must be on the same device"
            );
            add(tail.dims()[0])
        }
        Rows::Zero { count, .. } => add(*count),
    };
    if shape[0] == old_rows && !matches!(&rows, Rows::Select(_)) {
        return source;
    }
    let autodiff = source.is_autodiff();
    let tracked = source.is_require_grad();
    let restore = |x: Tensor<D>| {
        if autodiff {
            x.autodiff().set_require_grad(tracked)
        } else {
            x
        }
    };
    if shape.contains(&0) {
        return restore(Tensor::<D>::empty(shape, &device));
    }
    if old_rows == 0 {
        return match rows {
            Rows::Append(tail) => restore(tail.without_autodiff()),
            Rows::Zero { .. } => restore(Tensor::<D>::zeros(shape, &device)),
            Rows::Select(_) => unreachable!("validated nonempty selection from an empty source"),
        };
    }
    let width = shape[1..].iter().copied().product::<usize>();
    let elems = shape[0]
        .checked_mul(width)
        .expect("refined tensor size overflow");
    let source = unwrap_wgpu_float(source.without_autodiff());
    let fusion = source.client.clone();
    let source = untile(fusion.resolve_tensor_float::<CubeBackend>(source));
    let source_contiguous = source.is_contiguous();
    let client = source.client.clone();
    let dim = CubeDim::new_1d(256);
    let groups = |n| calculate_cube_count_elemwise(&client, n, dim);
    let out = create_tensor(shape, &source.device, DType::F32);
    let indices = |ids: Tensor<1, Int>| {
        untile(fusion.resolve_tensor_int::<CubeBackend>(unwrap_wgpu_int(ids.without_autodiff())))
    };
    let width_u32 = u32::try_from(width).expect("physical row exceeds 32-bit GPU indexing");
    match rows {
        Rows::Select(ids) => {
            kernels::gather::launch(
                &client,
                groups(elems),
                dim,
                source.into_tensor_arg(),
                indices(ids).into_tensor_arg(),
                out.clone().into_tensor_arg(),
                width_u32,
                D,
                source_contiguous,
            );
        }
        Rows::Append(tail) => {
            let tail = untile(
                fusion.resolve_tensor_float::<CubeBackend>(unwrap_wgpu_float(
                    tail.without_autodiff(),
                )),
            );
            let tail_contiguous = tail.is_contiguous();
            kernels::concat::launch(
                &client,
                groups(elems),
                dim,
                source.into_tensor_arg(),
                tail.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                width_u32,
                D,
                source_contiguous,
                tail_contiguous,
            );
        }
        Rows::Zero { count, reset } => {
            kernels::extend_zeros::launch(
                &client,
                groups(elems),
                dim,
                source.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                width_u32,
                D,
                source_contiguous,
            );
            if let Some(ids) = reset {
                kernels::reset::launch(
                    &client,
                    groups(count * width),
                    dim,
                    indices(ids).into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    width_u32,
                );
            }
        }
    }
    // On the large native refinement path this confirms the actual destination
    // before the model count advances. A device-wide sync alone cannot report
    // a kernel failure attached only to the output. No readback is needed.
    #[cfg(not(target_family = "wasm"))]
    burn::cubecl::future::block_on(client.sync_buffers([&out.handle]))
        .expect("completing the refined GPU row buffer");
    restore(Tensor::from_dispatch(
        <DispatchTensor as DispatchKindConversion<MainBackend>>::from_backend(
            BackendTensor::Float(bind(&fusion, out)),
        ),
    ))
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    /// Physical strides are in elements, including for slices and broadcasts.
    #[cube]
    fn offset(
        source: &Tensor<u32>,
        row: usize,
        col: usize,
        width: usize,
        #[comptime] rank: usize,
        #[comptime] contiguous: bool,
    ) -> usize {
        if comptime![contiguous] {
            row * width + col
        } else {
            let mut pos = row * source.stride(0usize);
            let mut rem = col;
            #[unroll]
            for i in 1usize..rank {
                let d = rank - i;
                let n = source.shape(d);
                pos += (rem % n) * source.stride(d);
                rem /= n;
            }
            pos
        }
    }

    #[cube(launch)]
    pub fn gather(
        source: &Tensor<u32>,
        ids: &Tensor<u32>,
        out: &mut Tensor<u32>,
        width: u32,
        #[comptime] rank: usize,
        #[comptime] contiguous: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i >= out.len() {
            terminate!();
        }
        let w = width as usize;
        let row = ids[(i / w) * ids.stride(0usize)] as usize;
        out[i] = source[offset(source, row, i % w, w, rank, contiguous)];
    }

    #[cube(launch)]
    pub fn concat(
        source: &Tensor<u32>,
        tail: &Tensor<u32>,
        out: &mut Tensor<u32>,
        width: u32,
        #[comptime] rank: usize,
        #[comptime] contiguous: bool,
        #[comptime] tail_contiguous: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i >= out.len() {
            terminate!();
        }
        let w = width as usize;
        let row = i / w;
        if row < source.shape(0usize) {
            out[i] = source[offset(source, row, i % w, w, rank, contiguous)];
        } else {
            out[i] = tail[offset(
                tail,
                row - source.shape(0usize),
                i % w,
                w,
                rank,
                tail_contiguous,
            )];
        }
    }

    #[cube(launch)]
    pub fn extend_zeros(
        source: &Tensor<u32>,
        out: &mut Tensor<u32>,
        width: u32,
        #[comptime] rank: usize,
        #[comptime] contiguous: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i >= out.len() {
            terminate!();
        }
        let w = width as usize;
        let row = i / w;
        let mut word = 0u32;
        if row < source.shape(0usize) {
            word = source[offset(source, row, i % w, w, rank, contiguous)];
        }
        out[i] = word;
    }

    #[allow(clippy::needless_pass_by_ref_mut)]
    #[cube(launch)]
    pub fn reset(ids: &Tensor<u32>, out: &mut Tensor<Atomic<u32>>, width: u32) {
        let i = ABSOLUTE_POS;
        let w = width as usize;
        let row = i / w;
        if row >= ids.shape(0usize) {
            terminate!();
        }
        let parent = ids[row * ids.stride(0usize)] as usize;
        Atomic::store(&out[parent * w + i % w], 0u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData, s};
    use wasm_bindgen_test::wasm_bindgen_test;

    async fn bits<const D: usize>(t: Tensor<D>) -> Vec<u32> {
        t.into_data_async()
            .await
            .expect("row copy readback")
            .try_into_vec::<f32>()
            .expect("f32 storage")
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }
    fn ids(device: &Device, values: &[i32]) -> Tensor<1, Int> {
        Tensor::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
    }
    fn tensor<const D: usize>(words: &[u32], shape: [usize; D], device: &Device) -> Tensor<D> {
        Tensor::from_data(
            TensorData::new(
                words.iter().map(|word| f32::from_bits(*word)).collect(),
                shape,
            ),
            device,
        )
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn row_copy_gathers_reordered_repeated_rows_and_appends_strided_tails() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        let words: Vec<u32> = (0..15).map(|i| 0x3f000000 + i).collect();
        let source = tensor(&words, [3, 5], &device).transpose();
        let strided_ids = Tensor::<2, Int>::from_data(
            TensorData::new(vec![4i32, -99, 1, -99, 4, -99], [3, 2]),
            &device,
        )
        .slice(s![.., 0..1])
        .squeeze_dim(1);
        let cpu = |order: &[usize]| {
            order
                .iter()
                .flat_map(|row| [words[*row], words[5 + *row], words[10 + *row]])
                .collect::<Vec<_>>()
        };
        let reordered = select(source.clone(), strided_ids);
        assert_eq!(
            bits(reordered).await,
            cpu(&[4, 1, 4]),
            "strided rows and rank-one index view must preserve order"
        );
        let tail = source.clone().slice(s![2..4, ..]);
        assert_eq!(
            bits(append(source, tail)).await,
            cpu(&[0, 1, 2, 3, 4, 2, 3]),
            "strided append must copy logical rows"
        );

        let words: Vec<u32> = (0..24).map(|i| 0x3e00_0000 + i).collect();
        let source = tensor(&words, [2, 3, 4], &device).swap_dims(0, 2);
        let mut expected = Vec::new();
        for row in [3, 0] {
            for j in 0..3 {
                for k in 0..2 {
                    expected.push(words[(k * 3 + j) * 4 + row]);
                }
            }
        }
        assert_eq!(
            bits(select(source, ids(&device, &[3, 0]))).await,
            expected,
            "transposed rank-three row columns must use both trailing strides"
        );
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn row_copy_preserves_opaque_appearance_and_resets_only_parent_moments() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        // SH16 and its optional packed first moment are both float parameters
        // with opaque words. The reduced second moment has width one.
        for width in [
            crate::packed_sh::storage_width(16, 16),
            crate::packed_sh::storage_width(16, 8),
            1,
        ] {
            let mut original: Vec<u32> = (0..4 * width).map(|i| 0xbf000001 + i as u32).collect();
            original[0] = 0x80000000; // negative zero
            original[width] = 0x7fc12345; // an existing diagnostic NaN payload
            let source = tensor(&original, [4, width, 1], &device);
            let alias = source.clone();
            let copied = select(source.clone(), ids(&device, &[1, 3, 2, 0]));
            let expect: Vec<u32> = [1, 3, 2, 0]
                .iter()
                .flat_map(|r| original[r * width..(r + 1) * width].iter().copied())
                .collect();
            assert_eq!(
                bits(copied).await,
                expect,
                "physical SH or moment bits changed in row gather"
            );
            let mut expected = original.clone();
            expected.resize(6 * width, 0);
            assert_eq!(
                bits(append_zeros(source.clone(), 2)).await,
                expected,
                "zero-tail append must keep previous moments"
            );
            let reset = append_with_parent_reset(source, ids(&device, &[3, 0, 3]));
            let mut expected = original.clone();
            expected[..width].fill(0);
            expected[3 * width..].fill(0);
            expected.resize(7 * width, 0);
            assert_eq!(
                bits(reset).await,
                expected,
                "reset must zero parents and exactly their child count"
            );
            assert_eq!(
                bits(alias).await,
                original,
                "refinement cannot overwrite a retained model or optimizer state"
            );
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn row_copy_keeps_empty_cases_and_autodiff_leaf_state() {
        let device = Device::from(brush_cube::test_helpers::test_device().await);
        let empty = Tensor::<1>::empty([0], &device);
        let empty_ids = Tensor::<1, Int>::empty([0], &device);
        let words = [0x80000000, 0x40000000];
        let source = tensor(&words, [2], &device);
        assert_eq!(
            select(source.clone(), empty_ids.clone()).dims(),
            [0],
            "empty selection shape"
        );
        assert_eq!(
            bits(append(empty.clone(), source.clone())).await,
            words,
            "empty source with nonempty tail"
        );
        assert_eq!(
            bits(append_zeros(empty.clone(), 2)).await,
            [0u32; 2],
            "zero-only model"
        );
        assert_eq!(
            bits(append(source.clone(), empty)).await,
            words,
            "empty tail is a no-op"
        );
        assert_eq!(
            bits(append_with_parent_reset(source.clone(), empty_ids)).await,
            words,
            "empty split leaves moments unchanged"
        );
        let tracked = select(
            source.clone().autodiff().require_grad(),
            ids(&device, &[1, 0]),
        );
        assert!(
            tracked.is_require_grad(),
            "a tracked source remains a trainable leaf"
        );
        assert_eq!(
            bits(tracked).await,
            [words[1], words[0]],
            "rank-one opacity order"
        );
        let frozen = append_zeros(source.autodiff(), 1);
        assert!(
            frozen.is_autodiff() && !frozen.is_require_grad(),
            "a frozen source remains frozen on the autodiff device"
        );
    }
}
