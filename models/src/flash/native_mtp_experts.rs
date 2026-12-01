// SPDX-License-Identifier: MIT
//! MTP's original resident CPU-planar S2 expert ABI. Activations have
//! Q8_0 blocks AND a separate FP32 scale plane. No native GGUF/Q8_1 Expert
//! entry can substitute for these original kernels.
use super::program::ArgumentBytes;
mod execute;
pub use execute::{Buffers, ScratchLayout};

pub const RESIDENT_KEY: &str = "21group_resident_kernelEPKiiiPKhxPyPiS7_S7_S7_";
pub const QUANTIZE_KEY: &str = "27quantize_q8_0_scaled_kernelEPKfPhPfx";
pub const GU_KEY: &str = "19gu_grouped_t_kernelEPKyPKiS5_S5_PKhPKfPfi";
pub const SWIGLU_KEY: &str = "34swiglu_quantize_q8_0_scaled_kernelEPfxPhS2_";
pub const DOWN_KEY: &str = "21down_grouped_t_kernelEPKyPKiS5_S5_PKhPKfPf";

// Compiled geometry in the unchanged cpu/expert.hpp and grouped kernels.
pub const EMBEDDING: u32 = 2560;
pub const FF: u32 = 640;
pub const EXPERTS: u32 = 512;
pub const BLOB_BYTES: u64 = 1_382_400;

use crate::flash::program::Parameters;

/// Device router IDs enter the original resident grouping kernel. The
/// caller retains the whole immutable planar pool and every output table.
crate::flash::program::wire_args! {
    #[derive(Clone, Copy, Default)]
    pub struct Resident => Parameters<72>, ArgumentBytes {
        u64: [ids],
        u32: [hits, top_k],
        u64: [pool, blob_bytes, pointers, starts, counts, destinations, tokens],
    }
}

/// `blocks` is n_elements / 32, as passed by quantize_q8_0_scaled, not the
/// element count accepted by its host wrapper. Scales are FP32, not FP16.
crate::flash::program::wire_args! {
    #[derive(Clone, Copy, Default)]
    pub struct QuantizeScaled => Parameters<32>, ArgumentBytes {
        u64: [input, blocks_out, scales, blocks],
    }
}

/// Planar interleaved gate/up codes and their separate weight-scale planes
/// are interpreted only by the original gu_grouped_t kernel.
crate::flash::program::wire_args! {
    #[derive(Clone, Copy, Default)]
    pub struct GateUp => Parameters<60>, ArgumentBytes {
        u64: [pointers, starts, counts, tokens, input, scales, output],
        u32: [capacity],
    }
}

/// The original fused kernel also writes the activated gate values back to
/// `gate_up`. The intermediate has its own Q8_0 blocks and FP32 scales.
crate::flash::program::wire_args! {
    #[derive(Clone, Copy, Default)]
    pub struct SwiGluScaled => Parameters<32>, ArgumentBytes {
        u64: [gate_up, pairs, blocks_out, scales],
    }
}

/// Each grouped entry returns to its router hit destination. Combining the
/// hits and shared Expert remains a separate existing original operation.
crate::flash::program::wire_args! {
    #[derive(Clone, Copy, Default)]
    pub struct Down => Parameters<56>, ArgumentBytes {
        u64: [pointers, starts, counts, destinations, input, scales, output],
    }
}

#[cfg(test)]
#[path = "native_mtp_experts_lowering_tests.rs"]
mod lowering_tests;
#[cfg(test)]
#[path = "native_mtp_experts_tests.rs"]
mod tests;
