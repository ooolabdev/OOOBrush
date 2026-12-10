//! Stable selection of a tile band from the depth-ordered splat footprints.

use brush_scan::cube_exclusive_sum;
use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

// CubeCL derives storage write access from the argument's mutability.
#[allow(clippy::needless_pass_by_ref_mut)]
#[cube(launch)]
pub fn tile_histogram(keys: &Tensor<u32>, counts: &mut Tensor<Atomic<u32>>, len: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < len {
        Atomic::fetch_add(&counts[keys[i as usize] as usize], 1u32);
    }
}

// The map kernel writes each splat's tiles in ascending row-major order,
// including its padding sentinel. Integer searches reuse that exact footprint.
#[cube]
fn lower_bound(keys: &Tensor<u32>, first: u32, last: u32, key: u32) -> u32 {
    let mut lo = first;
    let mut hi = last;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u32;
        if keys[mid as usize] < key {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
    }
    lo
}

#[cube]
fn previous_sum(inclusive: &Tensor<u32>, gid: u32) -> u32 {
    select(
        gid == 0u32,
        0u32,
        inclusive[(max(gid, 1u32) - 1u32) as usize],
    )
}

#[cube(launch)]
pub fn count_band(
    keys: &Tensor<u32>,
    splat_ends: &Tensor<u32>,
    counts: &mut Tensor<u32>,
    first_tile: u32,
    end_tile: u32,
    visible: u32,
) {
    let gid = ABSOLUTE_POS as u32;
    let mut count = 0u32;
    if gid < visible {
        let end = splat_ends[gid as usize];
        let a = lower_bound(keys, previous_sum(splat_ends, gid), end, first_tile);
        count = lower_bound(keys, a, end, end_tile) - a;
    }
    let (_, total) = cube_exclusive_sum(count);
    if gid < visible && UNIT_POS == 0u32 {
        counts[CUBE_POS] = total;
    }
}

#[cube(launch)]
pub fn emit_band(
    keys: &Tensor<u32>,
    splat_ends: &Tensor<u32>,
    group_ends: &Tensor<u32>,
    out_keys: &mut Tensor<u32>,
    out_gids: &mut Tensor<u32>,
    first_tile: u32,
    end_tile: u32,
    output_offset: u32,
    visible: u32,
    #[comptime] single_tile: bool,
) {
    let gid = ABSOLUTE_POS as u32;
    let mut a = 0u32;
    let mut count = 0u32;
    if gid < visible {
        let end = splat_ends[gid as usize];
        a = lower_bound(keys, previous_sum(splat_ends, gid), end, first_tile);
        count = lower_bound(keys, a, end, end_tile) - a;
    }
    let (local, _) = cube_exclusive_sum(count);
    if count > 0u32 {
        let base = previous_sum(group_ends, CUBE_POS as u32) + local;
        if single_tile {
            // Already ordered by depth, even for the padding sentinel.
            for j in 0u32..count {
                out_gids[(output_offset + base + j) as usize] = gid;
            }
        } else {
            for j in 0u32..count {
                out_keys[(base + j) as usize] = keys[(a + j) as usize] - first_tile;
                out_gids[(base + j) as usize] = gid;
            }
        }
    }
}

#[cube(launch)]
pub fn store_sorted_band(sorted: &Tensor<u32>, gids: &mut Tensor<u32>, offset: u32, count: u32) {
    let i = ABSOLUTE_POS as u32;
    if i < count {
        gids[(offset + i) as usize] = sorted[i as usize];
    }
}
