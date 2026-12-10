#![recursion_limit = "256"]

pub mod config;
pub mod eval;
pub mod lod;
pub mod msg;
pub mod train;
pub mod vram_profile;

mod adam_scaled;
mod compact_sh;
#[cfg(test)]
mod compact_sh_tests;
mod geometry;
mod multinomial;
mod quat_vec;
mod stats;

mod splat_init;

pub use splat_init::{RandomSplatsConfig, create_random_splats, to_init_splats};
