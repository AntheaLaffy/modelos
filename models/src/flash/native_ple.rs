// SPDX-License-Identifier: MIT
//! Original native PLE parameter data. Source I/O, layer-0 residual writes,
//! per-row history snapshots and state Commit remain with the round owner.
use super::program::Arguments;

pub const NORM_KEY: &str = "17weighted_rms_normILi1024EEEvPKfS4_Pfif";
pub const GATE_KEY: &str = "11gate_kernelEPKfS3_Pff";
pub const BROADCAST_KEY: &str = "16broadcast_kernelEPKfS3_Pf";
pub const CONV_KEY: &str = "20conv_residual_kernelEPKfS3_PKtS3_S3_PfS6_";
pub const ADVANCE_KEY: &str = "22history_advance_kernelEPfPKf";
use crate::flash::program::Parameters;

crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Norm => Parameters, Arguments {
        u64: [input, gamma, output],
        u32: [columns, epsilon],
    }
}

crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Gate => Parameters, Arguments {
        u64: [key, query, output],
        u32: [scale],
    }
}

crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Broadcast => Parameters, Arguments {
        u64: [value, gate, output],
    }
}

crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ConvResidual => Parameters, Arguments {
        u64: [history, normalized, weights, hidden, gated, conv, result],
    }
}

crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Advance => Parameters, Arguments {
        u64: [history, normalized],
    }
}

#[path = "native_ple_calls.rs"]
mod mapped;
pub use mapped::Buffers;
#[cfg(test)]
#[path = "native_ple_tests.rs"]
mod tests;
