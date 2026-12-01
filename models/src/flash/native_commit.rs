// SPDX-License-Identifier: MIT
//! Original accepted-prefix Commit argument data. The Step owner supplies
//! retained layer views and its verdict; these types publish no state version.
use super::{
    native_qsa::{RopeTable, Scaling},
    program::ArgumentBytes,
};

pub const CONV_KEY: &str = "29gdn_conv_commit_layers_kernelEPfxPKfxiPKi";
pub const STEP_KEY: &str = "29gdn_step_commit_layers_kernelEPfxPKfxiS4_S4_xiiPKi";
pub const COPY_KEY: &str = "19copy_indexed_kernelEPfPKflPKil";
pub const CONV_BYTES: usize = 48;
pub const STEP_BYTES: usize = 80;
pub const INDEX_BYTES: usize = 872;
pub const COPY_BYTES: usize = 40;
pub const MAX_INDEX_LAYERS: usize = 16;

pub fn index_key(table: bool) -> &'static str {
    if table {
        "13append_layersILb1EEEvPKfxPKiiiifNS0_16QsaIndexerLayersEiffffffS6_NS0_7RopeTabE"
    } else {
        "13append_layersILb0EEEvPKfxPKiiiifNS0_16QsaIndexerLayersEiffffffS6_NS0_7RopeTabE"
    }
}
use crate::flash::program::Parameters;

crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ConvLayers => Parameters<CONV_BYTES>, ArgumentBytes {
        u64: [history, history_stride, qkv, qkv_stride],
        u32: [channels],
        u64: [keep],
    }
}

crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct StepLayers => Parameters<STEP_BYTES>, ArgumentBytes {
        u64: [state, state_stride, convolved, convolved_stride],
        u32: [channels],
        u64: [gate, beta, gate_beta_stride],
        u32: [key_heads, value_heads],
        u64: [keep],
    }
}

/// Original QsaIndexerLayers, including every supplied snapshot source.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IndexLayers {
    pub gamma: [u64; MAX_INDEX_LAYERS],
    pub tail_source: [u64; MAX_INDEX_LAYERS],
    pub tail: [u64; MAX_INDEX_LAYERS],
    pub dead: [u64; MAX_INDEX_LAYERS],
    pub pooled: [u64; MAX_INDEX_LAYERS],
    pub block_positions: [u64; MAX_INDEX_LAYERS],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IndexAppendLayers {
    pub input: u64,
    pub input_stride: u64,
    pub positions: u64,
    pub position_stride: u32,
    pub steps: u32,
    pub first: u32,
    pub epsilon: u32,
    pub layers: IndexLayers,
    pub max_cells: u32,
    pub scaling: Scaling,
    pub mrope: u64,
    pub table: RopeTable,
}
impl IndexAppendLayers {
    pub fn parameters(&self) -> Parameters<INDEX_BYTES> {
        let mut p = ArgumentBytes::new();
        for v in [self.input, self.input_stride, self.positions] {
            p.wide(v);
        }
        for v in [self.position_stride, self.steps, self.first, self.epsilon] {
            p.word(v);
        }
        for table in [
            &self.layers.gamma,
            &self.layers.tail_source,
            &self.layers.tail,
            &self.layers.dead,
            &self.layers.pooled,
            &self.layers.block_positions,
        ] {
            for &v in table {
                p.wide(v);
            }
        }
        p.word(self.max_cells);
        for v in [
            self.scaling.theta,
            self.scaling.frequency,
            self.scaling.corr_low,
            self.scaling.corr_high,
            self.scaling.extrapolation,
            self.scaling.magnitude,
        ] {
            p.word(v);
        }
        p.wide(self.mrope);
        p.wide(self.table.cos);
        p.wide(self.table.sin);
        p.word(self.table.max_pos);
        p.word(0);
        Parameters(p)
    }
}
/// The original indexed copy selects a retained PLE history with keep - 1.
crate::flash::program::wire_args! {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct CopyIndexed => Parameters<COPY_BYTES>, ArgumentBytes {
        u64: [output, input, elements, index, stride],
    }
}

#[cfg(test)]
#[path = "native_commit_tests.rs"]
mod tests;

#[path = "native_commit_calls.rs"]
mod calls;
pub(in crate::flash) use calls::{GdnInput, IndexInput, PleInput};
