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

pub struct Parameters<const N: usize>(ArgumentBytes<N>);
impl<const N: usize> Parameters<N> {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

/// Device router IDs enter the original resident grouping kernel. The
/// caller retains the whole immutable planar pool and every output table.
#[derive(Clone, Copy, Default)]
pub struct Resident {
    pub ids: u64,
    pub hits: u32,
    pub top_k: u32,
    pub pool: u64,
    pub blob_bytes: u64,
    pub pointers: u64,
    pub starts: u64,
    pub counts: u64,
    pub destinations: u64,
    pub tokens: u64,
}
impl Resident {
    pub fn parameters(&self) -> Parameters<72> {
        let mut a = ArgumentBytes::new();
        a.wide(self.ids);
        a.word(self.hits);
        a.word(self.top_k);
        for v in [
            self.pool,
            self.blob_bytes,
            self.pointers,
            self.starts,
            self.counts,
            self.destinations,
            self.tokens,
        ] {
            a.wide(v);
        }
        Parameters(a)
    }
}

/// `blocks` is n_elements / 32, as passed by quantize_q8_0_scaled, not the
/// element count accepted by its host wrapper. Scales are FP32, not FP16.
#[derive(Clone, Copy, Default)]
pub struct QuantizeScaled {
    pub input: u64,
    pub blocks_out: u64,
    pub scales: u64,
    pub blocks: u64,
}
impl QuantizeScaled {
    pub fn parameters(&self) -> Parameters<32> {
        let mut a = ArgumentBytes::new();
        for v in [self.input, self.blocks_out, self.scales, self.blocks] {
            a.wide(v);
        }
        Parameters(a)
    }
}

/// Planar interleaved gate/up codes and their separate weight-scale planes
/// are interpreted only by the original gu_grouped_t kernel.
#[derive(Clone, Copy, Default)]
pub struct GateUp {
    pub pointers: u64,
    pub starts: u64,
    pub counts: u64,
    pub tokens: u64,
    pub input: u64,
    pub scales: u64,
    pub output: u64,
    pub capacity: u32,
}
impl GateUp {
    pub fn parameters(&self) -> Parameters<60> {
        let mut a = ArgumentBytes::new();
        for v in [
            self.pointers,
            self.starts,
            self.counts,
            self.tokens,
            self.input,
            self.scales,
            self.output,
        ] {
            a.wide(v);
        }
        a.word(self.capacity);
        Parameters(a)
    }
}

/// The original fused kernel also writes the activated gate values back to
/// `gate_up`. The intermediate has its own Q8_0 blocks and FP32 scales.
#[derive(Clone, Copy, Default)]
pub struct SwiGluScaled {
    pub gate_up: u64,
    pub pairs: u64,
    pub blocks_out: u64,
    pub scales: u64,
}
impl SwiGluScaled {
    pub fn parameters(&self) -> Parameters<32> {
        let mut a = ArgumentBytes::new();
        for v in [self.gate_up, self.pairs, self.blocks_out, self.scales] {
            a.wide(v);
        }
        Parameters(a)
    }
}

/// Each grouped entry returns to its router hit destination. Combining the
/// hits and shared Expert remains a separate existing original operation.
#[derive(Clone, Copy, Default)]
pub struct Down {
    pub pointers: u64,
    pub starts: u64,
    pub counts: u64,
    pub destinations: u64,
    pub input: u64,
    pub scales: u64,
    pub output: u64,
}
impl Down {
    pub fn parameters(&self) -> Parameters<56> {
        let mut a = ArgumentBytes::new();
        for v in [
            self.pointers,
            self.starts,
            self.counts,
            self.destinations,
            self.input,
            self.scales,
            self.output,
        ] {
            a.wide(v);
        }
        Parameters(a)
    }
}

#[cfg(test)]
#[path = "native_mtp_experts_lowering_tests.rs"]
mod lowering_tests;
#[cfg(test)]
#[path = "native_mtp_experts_tests.rs"]
mod tests;
