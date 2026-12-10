//! Opt-in allocator observations at selected training steps. The query can
//! wait for queued GPU work, so it is never issued in an ordinary run.
use burn::tensor::Device;
use std::sync::OnceLock;

fn interval() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("BRUSH_VRAM_PROFILE_EVERY")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    })
}

pub fn enabled(iteration: u32) -> bool {
    let every = interval();
    every != 0 && (iteration == 1 || iteration.is_multiple_of(every))
}

pub fn sample(device: &Device, iteration: u32, stage: &str, splats: u32) {
    if enabled(iteration) {
        record(device, iteration, stage, splats);
    }
}

/// Refinement and export don't necessarily coincide with a sampled training step.
pub fn event(device: &Device, iteration: u32, stage: &str, splats: u32) {
    if interval() != 0 {
        record(device, iteration, stage, splats);
    }
}

fn record(device: &Device, iteration: u32, stage: &str, splats: u32) {
    if let Some(pool) = device.memory_pool_usage() {
        log::info!(
            "VRAM sample: iteration={iteration} stage={stage} splats={splats} pool_used_bytes={} pool_reserved_bytes={} pool_allocations={}",
            pool.bytes_in_use,
            pool.bytes_reserved,
            pool.number_allocs
        );
    } else {
        log::info!("VRAM sample: iteration={iteration} stage={stage} splats={splats} pool=unknown");
    }
}
