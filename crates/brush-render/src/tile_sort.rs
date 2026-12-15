//! Budgeted stable tile sorting. Keep the original per-splat integer tile
//! footprints, and reconstruct the payload (the splat's compact depth rank)
//! only for the current band. No second floating-point intersection test.

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use brush_cube::{CubeTensor, MainBackendBase, create_tensor, create_tensor_from_slice};
use brush_scan::{WG, prefix_sum};
use brush_sort::{radix_argsort, radix_workspace_bytes};
use burn::backend::ops::IntTensorOps;
use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
use burn::tensor::{DType, IntDType};
use glam::UVec2;

use crate::get_tile_offset::{CHECKS_PER_ITER, get_tile_offsets};
use crate::kernels::{map_gaussians, tile_bands};

#[cfg(test)]
tokio::task_local! { pub(crate) static TEST_BUDGET: (u64, std::cell::Cell<bool>); }

pub(crate) fn configured_budget() -> u64 {
    #[cfg(test)]
    if let Ok(budget) = TEST_BUDGET.try_with(|b| b.0) {
        return budget;
    }
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let Ok(value) = std::env::var("BRUSH_TILE_SORT_BUDGET_MIB") else {
            return 0;
        };
        value
            .parse::<u64>()
            .expect("BRUSH_TILE_SORT_BUDGET_MIB requires a nonnegative integer")
            .checked_mul(1 << 20)
            .expect("tile sort budget exceeds u64")
    })
}

#[derive(Debug)]
struct Band {
    tiles: Range<u32>,
    pairs: u32,
}

fn push_span(bands: &mut Vec<Band>, tiles: Range<u32>, pairs: u32, limit: u32) {
    if pairs == 0 {
        return;
    }
    if let Some(last) = bands.last_mut()
        && u64::from(last.pairs) + u64::from(pairs) <= u64::from(limit)
    {
        last.tiles.end = tiles.end;
        last.pairs += pairs;
    } else {
        bands.push(Band { tiles, pairs });
    }
}

/// Rows are indivisible unless a single row exceeds the budget. A single
/// oversized tile can always be emitted in depth order without a radix sort.
fn plan_bands(counts: &[u32], width: u32, limit: u32) -> Vec<Band> {
    let mut bands = Vec::new();
    let valid_tiles = counts.len() - 1;
    for (row, cells) in counts[..valid_tiles]
        .chunks_exact(width as usize)
        .enumerate()
    {
        let first = (row as u32) * width;
        let total: u32 = cells.iter().sum();
        if total <= limit {
            push_span(&mut bands, first..first + width, total, limit);
        } else {
            for (column, &count) in cells.iter().enumerate() {
                let tile = first + column as u32;
                push_span(&mut bands, tile..tile + 1, count, limit);
            }
        }
    }
    // Preserve even the unreferenced padding IDs at the end of the final list.
    let sentinel = valid_tiles as u32;
    if counts[valid_tiles] > 0 {
        bands.push(Band {
            tiles: sentinel..sentinel + 1,
            pairs: counts[valid_tiles],
        });
    }
    bands
}

fn pair_limit(budget: u64, max_allocation: u64, pairs: u32) -> u32 {
    let mut lo = 0u32;
    let mut hi = u64::from(pairs).min(max_allocation / 4) as u32;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if radix_workspace_bytes(mid) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn sort_tiles(
    projected: &CubeTensor,
    splat_ends: CubeTensor,
    tiles: UVec2,
    total_splats: u32,
    visible: u32,
    pairs: u32,
    budget: u64,
) -> (CubeTensor, CubeTensor) {
    let device = &projected.device;
    let client = &projected.client;
    let t = tiles.x * tiles.y;
    let len = (pairs as usize).max(1);
    let max_allocation = client.properties().memory.max_page_size;
    let banded = budget > 0 && pairs > 0 && radix_workspace_bytes(pairs) > budget;
    if budget > 0 {
        assert!(
            u64::from(pairs) * 4 <= max_allocation,
            "tile intersection ID list exceeds the device's single allocation limit: pairs={pairs} limit_bytes={max_allocation}"
        );
    }
    let keys = create_tensor([len], device, DType::U32);
    let gids = create_tensor([if banded { 1 } else { len }], device, DType::U32);
    let dim = CubeDim::new_1d(map_gaussians::WG_SIZE);
    tracing::trace_span!("MapGaussiansToIntersect").in_scope(|| {
        map_gaussians::map_gaussians_to_intersect_kernel::launch(
            client,
            calculate_cube_count_elemwise(client, visible as usize, dim),
            dim,
            projected.clone().into_tensor_arg(),
            splat_ends.clone().into_tensor_arg(),
            keys.clone().into_tensor_arg(),
            gids.clone().into_tensor_arg(),
            tiles.x,
            tiles.y,
            visible,
            !banded,
        );
    });
    if banded {
        #[cfg(test)]
        let _ = TEST_BUDGET.try_with(|b| b.1.set(true));
        // When the unbanded sort only just crosses the requested threshold,
        // using the entire budget alongside two full-length ID arrays could
        // *raise* the peak. Reserve those arrays and the workgroup scan before
        // sizing each band's radix pass against the baseline.
        let retained = u64::from(pairs) * 8 + u64::from(visible.div_ceil(WG)) * 16;
        let radix_budget = budget.min(radix_workspace_bytes(pairs).saturating_sub(retained));
        let limit = pair_limit(radix_budget, max_allocation, pairs);
        return sort_bands(keys, splat_ends, tiles, total_splats, visible, pairs, limit).await;
    }
    let bits = u32::BITS - t.leading_zeros();
    let (keys, gids) =
        tracing::trace_span!("Tile sort").in_scope(|| radix_argsort(keys, gids, bits));
    let offsets = MainBackendBase::int_zeros(
        [tiles.y as usize, tiles.x as usize, 2].into(),
        device,
        IntDType::U32,
    );
    tracing::trace_span!("GetTileOffsets").in_scope(|| {
        get_tile_offsets::launch(
            client,
            calculate_cube_count_elemwise(
                client,
                pairs as usize,
                CubeDim::new_1d(dim.x * CHECKS_PER_ITER),
            ),
            dim,
            pairs,
            t,
            keys.into_tensor_arg(),
            offsets.clone().into_tensor_arg(),
        );
    });
    (gids, offsets)
}

async fn sort_bands(
    keys: CubeTensor,
    splat_ends: CubeTensor,
    tiles: UVec2,
    total_splats: u32,
    visible: u32,
    pairs: u32,
    limit: u32,
) -> (CubeTensor, CubeTensor) {
    let device = &keys.device;
    let client = &keys.client;
    let t = (tiles.x * tiles.y) as usize;
    let dim = CubeDim::new_1d(WG);
    let hist = MainBackendBase::int_zeros([t + 1].into(), device, IntDType::U32);
    tile_bands::tile_histogram::launch(
        client,
        calculate_cube_count_elemwise(client, pairs as usize, dim),
        dim,
        keys.clone().into_tensor_arg(),
        hist.clone().into_tensor_arg(),
        pairs,
    );
    let counts = MainBackendBase::int_into_data(hist)
        .await
        .expect("read tile band histogram")
        .try_into_vec::<u32>()
        .expect("u32 tile histogram");
    assert_eq!(
        counts.iter().map(|&n| u64::from(n)).sum::<u64>(),
        u64::from(pairs),
        "tile histogram must include every projected intersection"
    );

    // Empty tiles have [0,0], as in get_tile_offsets. These ranges depend
    // only on the histogram, including when the last valid tile precedes padding.
    let mut starts = Vec::with_capacity(t * 2);
    let mut base = 0u32;
    for &count in &counts[..t] {
        starts.extend(if count == 0 {
            [0, 0]
        } else {
            [base, base + count]
        });
        base += count;
    }
    let offsets = MainBackendBase::int_reshape(
        create_tensor_from_slice(&starts, device, DType::U32),
        [tiles.y as usize, tiles.x as usize, 2].into(),
    );
    let bands = plan_bands(&counts, tiles.x, limit);
    report_workspace(total_splats, visible, pairs, &bands);
    let final_gids = create_tensor([pairs as usize], device, DType::U32);
    let dummy = create_tensor([1], device, DType::U32);
    let groups = visible.div_ceil(WG);
    let dispatch = calculate_cube_count_elemwise(client, visible as usize, dim);
    let mut output_offset = 0;
    for band in bands {
        let single = band.tiles.end - band.tiles.start == 1;
        let partial = create_tensor([groups as usize], device, DType::U32);
        tile_bands::count_band::launch(
            client,
            dispatch.clone(),
            dim,
            keys.clone().into_tensor_arg(),
            splat_ends.clone().into_tensor_arg(),
            partial.clone().into_tensor_arg(),
            band.tiles.start,
            band.tiles.end,
            visible,
        );
        let group_ends = prefix_sum(partial);
        let (band_keys, band_gids) = if single {
            (dummy.clone(), final_gids.clone())
        } else {
            (
                create_tensor([band.pairs as usize], device, DType::U32),
                create_tensor([band.pairs as usize], device, DType::U32),
            )
        };
        tile_bands::emit_band::launch(
            client,
            dispatch.clone(),
            dim,
            keys.clone().into_tensor_arg(),
            splat_ends.clone().into_tensor_arg(),
            group_ends.into_tensor_arg(),
            band_keys.clone().into_tensor_arg(),
            band_gids.clone().into_tensor_arg(),
            band.tiles.start,
            band.tiles.end,
            if single { output_offset } else { 0 },
            visible,
            single,
        );
        if !single {
            let bits = u32::BITS - (band.tiles.end - band.tiles.start - 1).leading_zeros();
            let (_, sorted) = radix_argsort(band_keys, band_gids, bits);
            tile_bands::store_sorted_band::launch(
                client,
                calculate_cube_count_elemwise(client, band.pairs as usize, dim),
                dim,
                sorted.into_tensor_arg(),
                final_gids.clone().into_tensor_arg(),
                output_offset,
                band.pairs,
            );
        }
        output_offset += band.pairs;
    }
    debug_assert_eq!(
        output_offset, pairs,
        "band output must cover all intersections"
    );
    (final_gids, offsets)
}

fn report_workspace(total: u32, visible: u32, pairs: u32, bands: &[Band]) {
    static PROFILE: OnceLock<bool> = OnceLock::new();
    static HIGH_WATER: AtomicU32 = AtomicU32::new(0);
    if !*PROFILE.get_or_init(|| {
        std::env::var("BRUSH_VRAM_PROFILE_EVERY")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .is_some_and(|v| v > 0)
    }) {
        return;
    }
    let bucket = pairs.ilog2() + 1;
    if HIGH_WATER.fetch_max(bucket, Ordering::Relaxed) >= bucket {
        return;
    }
    let max_sorted = bands
        .iter()
        .filter(|b| b.tiles.end - b.tiles.start > 1)
        .map(|b| b.pairs)
        .max();
    log::info!(
        "Tile sort: total={total} visible={visible} intersections={pairs} bands={} footprint_bytes={} output_bytes={} largest_band_radix_bytes={}",
        bands.len(),
        u64::from(pairs) * 4,
        u64::from(pairs) * 4,
        max_sorted.map_or(0, radix_workspace_bytes)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use brush_cube::CubeDevice;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[test]
    fn overloaded_tile_is_emitted_without_sorting() {
        let counts = [5, 0, 0, 0, 0, 66, 2, 7, 0, 0, 0, 0, 13];
        let bands = plan_bands(&counts, 4, 10);
        assert_eq!(bands.iter().map(|b| b.pairs).sum::<u32>(), 93);
        assert!(bands.iter().all(|b| b.pairs <= 10 || b.tiles.len() == 1));
        assert_eq!(bands.iter().find(|b| b.pairs == 66).unwrap().tiles, 5..6);
        assert_eq!(bands.last().unwrap().tiles, 12..13);
    }

    async fn values(tensor: CubeTensor) -> Vec<u32> {
        MainBackendBase::int_into_data(tensor)
            .await
            .unwrap()
            .try_into_vec()
            .unwrap()
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn sentinel_closes_last_tile_range() {
        let device = CubeDevice::Wgpu(brush_cube::test_helpers::test_device().await);
        // Two valid tiles, one empty tile, then PF padding (tile ID 3).
        let keys = create_tensor_from_slice(&[0u32, 2, 2, 3], &device, DType::U32);
        let offsets = MainBackendBase::int_zeros([3, 2].into(), &device, IntDType::U32);
        let client = keys.client.clone();
        let dim = CubeDim::new_1d(256);
        get_tile_offsets::launch(
            &client,
            calculate_cube_count_elemwise(&client, 4, dim),
            dim,
            4,
            3,
            keys.into_tensor_arg(),
            offsets.clone().into_tensor_arg(),
        );
        assert_eq!(values(offsets).await, [0, 1, 0, 0, 1, 3]);
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn banded_sort_preserves_every_tile_range_and_depth_rank() {
        // Compact IDs are already in depth order. More than two workgroups,
        // a large splat crossing every band, one over-budget tile, zero-count
        // splats, a deliberately overestimated PF count and a partial workgroup.
        let device = CubeDevice::Wgpu(brush_cube::test_helpers::test_device().await);
        let tiles = UVec2::new(6, 8);
        let visible = 521u32;
        let mut projected = Vec::new();
        let mut ends = Vec::new();
        let mut pairs = 0;
        let mut expected = vec![Vec::<u32>::new(); 49];
        for gid in 0..visible {
            let tile = if gid % 2 == 0 { 13 } else { gid % 48 };
            let x = (tile % 6 * 16 + 8) as f32;
            let y = (tile / 6 * 16 + 8) as f32;
            let conic = if gid == 7 { 0.000001 } else { 8.0 };
            projected.extend([x, y, conic, 0., conic, 1., 0.25, 0.5, 0.75]);
            if gid == 7 {
                for row in &mut expected[..48] {
                    row.push(gid);
                }
                pairs += 48;
            } else if gid % 31 != 0 {
                expected[tile as usize].push(gid);
                pairs += 1;
            }
            if gid == 5 {
                expected[48].extend([gid, gid]);
                pairs += 2;
            }
            ends.push(pairs);
        }
        let projected = create_tensor_from_slice(&projected, &device, DType::F32);
        let ends = create_tensor_from_slice(&ends, &device, DType::U32);
        let expected_ids: Vec<u32> = expected.iter().flatten().copied().collect();
        let mut expected_offsets = Vec::new();
        let mut start = 0;
        for row in &expected[..48] {
            let end = start + row.len() as u32;
            expected_offsets.extend(if start == end { [0, 0] } else { [start, end] });
            start = end;
        }
        for budget in [0, radix_workspace_bytes(65), radix_workspace_bytes(8)] {
            let (ids, offsets) = sort_tiles(
                &projected,
                ends.clone(),
                tiles,
                visible,
                visible,
                pairs,
                budget,
            )
            .await;
            assert_eq!(values(ids).await, expected_ids, "budget={budget}");
            assert_eq!(values(offsets).await, expected_offsets, "budget={budget}");
        }
    }
}
