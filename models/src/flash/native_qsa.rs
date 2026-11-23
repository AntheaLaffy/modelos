// SPDX-License-Identifier: MIT
//! Original native QSA kernel argument data. Mapping ownership, state
//! versions and launch geometry are supplied by the retained graph operands.
use super::program::Arguments;
use modelos_core::gpu::{Error, Result};

pub const FWHT_KEY: &str = "14fwht256_kernelEPKfPflf";
pub const SCORES_KEY: &str = "25block_scores_multi_kernelEPKfS3_S3_PKiilPfbNS0_12QsaScoreRowsE";
pub const TOPK_KEY: &str = "25block_topk_cluster_kernelEPKfPKillPi";
pub const MERGE_KEY: &str = "20attn_merge_v2_kernelILi16EEEvPKfS4_S4_iPKiPfx";
pub const GATE_KEY: &str = "4gateEPKfS3_Pfii";
pub fn norm_rope_key(table: bool) -> &'static str {
    if table {
        "16norm_rope_kernelILb1EEEvPKfiS4_PfiifffffffPKiS7_NS0_7RopeTabE"
    } else {
        "16norm_rope_kernelILb0EEEvPKfiS4_PfiifffffffPKiS7_NS0_7RopeTabE"
    }
}
pub fn index_append_key(table: bool) -> &'static str {
    if table {
        "6appendILb1EEEvPKfPKiiiiS4_fPfS7_S7_PiiffffffS6_NS0_7RopeTabE"
    } else {
        "6appendILb0EEEvPKfPKiiiiS4_fPfS7_S7_PiiffffffS6_NS0_7RopeTabE"
    }
}
pub fn kv_append_key(multiple: bool) -> &'static str {
    if multiple {
        "19kv_append_q8_kernelILb1EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEii"
    } else {
        "19kv_append_q8_kernelILb0EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEii"
    }
}
pub fn chunks_key(mode: u32) -> Result<&'static str> {
    Ok(match mode {
        0 => "23attn_chunk_kernel_pre75ILi0ELi2ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
        1 => "23attn_chunk_kernel_pre75ILi1ELi2ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
        2 => "23attn_chunk_kernel_pre75ILi2ELi2ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
        3 => "23attn_chunk_kernel_pre75ILi3ELi2ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
        _ => return Err(Error::Unsupported),
    })
}

pub struct Parameters(Arguments);
impl Parameters {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}
/// Original RopeTab, separate from the mRoPE position-table operand.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RopeTable {
    pub cos: u64,
    pub sin: u64,
    pub max_pos: u32,
}
impl RopeTable {
    fn write(&self, p: &mut Arguments) {
        p.wide(self.cos);
        p.wide(self.sin);
        p.word(self.max_pos);
        p.word(0);
    }
}
/// The original process scaling, carried as its exact FP32 argument bits.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Scaling {
    pub theta: u32,
    pub frequency: u32,
    pub corr_low: u32,
    pub corr_high: u32,
    pub extrapolation: u32,
    pub magnitude: u32,
}
impl Scaling {
    fn write(&self, p: &mut Arguments) {
        for v in [
            self.theta,
            self.frequency,
            self.corr_low,
            self.corr_high,
            self.extrapolation,
            self.magnitude,
        ] {
            p.word(v);
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NormRope {
    pub input: u64,
    pub input_stride: u32,
    pub gamma: u64,
    pub output: u64,
    pub columns: u32,
    pub rotated: u32,
    pub epsilon: u32,
    pub scaling: Scaling,
    pub positions: u64,
    pub mrope: u64,
    pub table: RopeTable,
}
impl NormRope {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        p.wide(self.input);
        p.word(self.input_stride);
        p.wide(self.gamma);
        p.wide(self.output);
        for v in [self.columns, self.rotated, self.epsilon] {
            p.word(v);
        }
        self.scaling.write(&mut p);
        p.wide(self.positions);
        p.wide(self.mrope);
        self.table.write(&mut p);
        Parameters(p)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IndexAppend {
    pub input: u64,
    pub positions: u64,
    pub position_stride: u32,
    pub steps: u32,
    pub first: u32,
    pub gamma: u64,
    pub epsilon: u32,
    pub tail: u64,
    pub dead: u64,
    pub pooled: u64,
    pub block_positions: u64,
    pub max_cells: u32,
    pub scaling: Scaling,
    pub mrope: u64,
    pub table: RopeTable,
}
impl IndexAppend {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        p.wide(self.input);
        p.wide(self.positions);
        for v in [self.position_stride, self.steps, self.first] {
            p.word(v);
        }
        p.wide(self.gamma);
        p.word(self.epsilon);
        for v in [self.tail, self.dead, self.pooled, self.block_positions] {
            p.wide(v);
        }
        p.word(self.max_cells);
        self.scaling.write(&mut p);
        p.wide(self.mrope);
        self.table.write(&mut p);
        Parameters(p)
    }
}
/// Original QsaScoreRows, passed by value including the one-sequence case.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ScoreRows {
    pub pooled: [u64; 8],
    pub dead: [u64; 8],
    pub count: i32,
}
impl ScoreRows {
    fn write(&self, p: &mut Arguments) {
        for v in self.pooled.into_iter().chain(self.dead) {
            p.wide(v);
        }
        p.word(self.count as u32);
        p.word(0);
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Scores {
    pub pooled: u64,
    pub dead: u64,
    pub query: u64,
    pub steps: u64,
    pub rows: u32,
    pub max_blocks: u64,
    pub output: u64,
    pub early_exit: bool,
    pub slots: ScoreRows,
}
impl Scores {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        for v in [self.pooled, self.dead, self.query, self.steps] {
            p.wide(v);
        }
        p.word(self.rows);
        p.wide(self.max_blocks);
        p.wide(self.output);
        p.byte(u8::from(self.early_exit));
        // A by-value QsaScoreRows begins on an eight-byte boundary.
        self.slots.write(&mut p);
        Parameters(p)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TopK {
    pub scores: u64,
    pub steps: u64,
    pub max_blocks: u64,
    pub capacity: u64,
    pub output: u64,
}
impl TopK {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        for v in [
            self.scores,
            self.steps,
            self.max_blocks,
            self.capacity,
            self.output,
        ] {
            p.wide(v);
        }
        Parameters(p)
    }
}
/// Original KvHostPools: null operands mean a fully resident cache.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HostPools {
    pub key_f16: u64,
    pub value_f16: u64,
    pub key_q8: u64,
    pub value_q8: u64,
    pub key_scale: u64,
    pub value_scale: u64,
    pub key_q4: u64,
    pub value_q4: u64,
}
impl HostPools {
    fn write(&self, p: &mut Arguments) {
        for v in [
            self.key_f16,
            self.value_f16,
            self.key_q8,
            self.value_q8,
            self.key_scale,
            self.value_scale,
            self.key_q4,
            self.value_q4,
        ] {
            p.wide(v);
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Pools {
    pub storage: HostPools,
    pub page_table: u64,
}
impl Pools {
    fn write(&self, p: &mut Arguments) {
        self.storage.write(p);
        p.wide(self.page_table);
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KvAppend {
    pub key: u64,
    pub value: u64,
    pub key_scale: u64,
    pub value_scale: u64,
    pub page_table: u64,
    pub steps: u64,
    pub current_key: u64,
    pub current_value: u64,
    pub heads: u32,
    pub dimension: u32,
    pub page_size: u32,
    pub host: HostPools,
    pub step_stride: u32,
    pub current_stride: u32,
}
impl KvAppend {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        for v in [
            self.key,
            self.value,
            self.key_scale,
            self.value_scale,
            self.page_table,
            self.steps,
            self.current_key,
            self.current_value,
        ] {
            p.wide(v);
        }
        for v in [self.heads, self.dimension, self.page_size] {
            p.word(v);
        }
        self.host.write(&mut p);
        p.word(self.step_stride);
        p.word(self.current_stride);
        Parameters(p)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Chunks {
    pub query: u64,
    pub pools: Pools,
    pub ids: u64,
    pub steps: u64,
    pub kv_heads: u32,
    pub page_size: u32,
    pub scale: u32,
    pub accumulators: u64,
    pub maxima: u64,
    pub sums: u64,
    pub chunks: u32,
    pub capacity: u32,
    pub scratch_stride: u64,
}
impl Chunks {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        p.wide(self.query);
        self.pools.write(&mut p);
        p.wide(self.ids);
        p.wide(self.steps);
        for v in [self.kv_heads, self.page_size, self.scale] {
            p.word(v);
        }
        for v in [self.accumulators, self.maxima, self.sums] {
            p.wide(v);
        }
        p.word(self.chunks);
        p.word(self.capacity);
        p.wide(self.scratch_stride);
        Parameters(p)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Merge {
    pub accumulators: u64,
    pub maxima: u64,
    pub sums: u64,
    pub chunks: u32,
    pub steps: u64,
    pub output: u64,
    pub scratch_stride: u64,
}
impl Merge {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        for v in [self.accumulators, self.maxima, self.sums] {
            p.wide(v);
        }
        p.word(self.chunks);
        p.wide(self.steps);
        p.wide(self.output);
        p.wide(self.scratch_stride);
        Parameters(p)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gate {
    pub attention: u64,
    pub query_gate: u64,
    pub output: u64,
    pub heads: u32,
    pub dimension: u32,
}
impl Gate {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        for v in [self.attention, self.query_gate, self.output] {
            p.wide(v);
        }
        p.word(self.heads);
        p.word(self.dimension);
        Parameters(p)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Fwht {
    pub input: u64,
    pub output: u64,
    pub rows: u64,
    pub scale: u32,
}
impl Fwht {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        p.wide(self.input);
        p.wide(self.output);
        p.wide(self.rows);
        p.word(self.scale);
        Parameters(p)
    }
}

#[cfg(test)]
#[path = "native_qsa_tests.rs"]
mod tests;
