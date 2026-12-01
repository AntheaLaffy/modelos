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

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Norm {
    pub input: u64,
    pub gamma: u64,
    pub output: u64,
    pub columns: u32,
    pub epsilon: u32,
}
impl Norm {
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.input);
        bytes.wide(self.gamma);
        bytes.wide(self.output);
        bytes.word(self.columns);
        bytes.word(self.epsilon);
        Parameters(bytes)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gate {
    pub key: u64,
    pub query: u64,
    pub output: u64,
    pub scale: u32,
}
impl Gate {
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.key);
        bytes.wide(self.query);
        bytes.wide(self.output);
        bytes.word(self.scale);
        Parameters(bytes)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Broadcast {
    pub value: u64,
    pub gate: u64,
    pub output: u64,
}
impl Broadcast {
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.value);
        bytes.wide(self.gate);
        bytes.wide(self.output);
        Parameters(bytes)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ConvResidual {
    pub history: u64,
    pub normalized: u64,
    pub weights: u64,
    pub hidden: u64,
    pub gated: u64,
    pub conv: u64,
    pub result: u64,
}
impl ConvResidual {
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.history);
        bytes.wide(self.normalized);
        bytes.wide(self.weights);
        bytes.wide(self.hidden);
        bytes.wide(self.gated);
        bytes.wide(self.conv);
        bytes.wide(self.result);
        Parameters(bytes)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Advance {
    pub history: u64,
    pub normalized: u64,
}
impl Advance {
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.history);
        bytes.wide(self.normalized);
        Parameters(bytes)
    }
}

#[path = "native_ple_calls.rs"]
mod mapped;
pub use mapped::Buffers;
#[cfg(test)]
#[path = "native_ple_tests.rs"]
mod tests;
