// SPDX-License-Identifier: MIT
//! MTP's original resident CPU-planar S2 expert ABI. Activations have
//! Q8_0 blocks AND a separate FP32 scale plane. No native GGUF/Q8_1 Expert
//! entry can substitute for these original kernels.
mod execute;
pub use execute::{Buffers, ScratchLayout};

pub const RESIDENT_KEY: u32 = 288;
pub const QUANTIZE_KEY: u32 = 289;
pub const GU_KEY: u32 = 290;
pub const SWIGLU_KEY: u32 = 291;
pub const DOWN_KEY: u32 = 292;

// Compiled geometry in the unchanged cpu/expert.hpp and grouped kernels.
pub const EMBEDDING: u32 = 2560;
pub const FF: u32 = 640;
pub const EXPERTS: u32 = 512;
pub const BLOB_BYTES: u64 = 1_382_400;

#[cfg(test)]
#[path = "native_mtp_experts_lowering_tests.rs"]
mod lowering_tests;
