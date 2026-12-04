// SPDX-License-Identifier: MIT
//! Original accepted-prefix Commit argument data and launches over retained
//! native window and selected-bank views. The Step owner supplies the layer
//! views and its verdict; these types publish no state version.
use crate::flash::program::Command;
use modelos_core::gpu::program::{Launch, Recipe};
/// Original RopeTab, separate from the mRoPE position-table operand.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RopeTable {
    pub cos: u64,
    pub sin: u64,
    pub max_pos: u32,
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

pub const CONV_KEY: u32 = 280;
pub const STEP_KEY: u32 = 281;
pub const COPY_KEY: u32 = 282;
pub const CONV_BYTES: usize = 48;
pub const STEP_BYTES: usize = 80;
pub const INDEX_BYTES: usize = 872;
pub const COPY_BYTES: usize = 40;
pub const MAX_INDEX_LAYERS: usize = 16;

pub fn index_key(table: bool) -> u32 {
    283 + u32::from(table)
}
use crate::flash::{
    program,
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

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
    pub fn parameters(&self) -> Launch<INDEX_BYTES> {
        Recipe::arguments([
            (8, self.input), (8, self.input_stride), (8, self.positions),
            (4, (self.position_stride) as u64), (4, (self.steps) as u64), (4, (self.first) as u64),
            (4, (self.epsilon) as u64),
        ].into_iter()
            .chain([&self.layers.gamma, &self.layers.tail_source, &self.layers.tail, &self.layers.dead,
                &self.layers.pooled, &self.layers.block_positions].into_iter().flatten().map(|&v| (8, v)))
            .chain([
            (4, (self.max_cells) as u64), (4, (self.scaling.theta) as u64), (4, (self.scaling.frequency) as u64),
            (4, (self.scaling.corr_low) as u64), (4, (self.scaling.corr_high) as u64), (4, (self.scaling.extrapolation) as u64),
            (4, (self.scaling.magnitude) as u64), (8, self.mrope), (8, self.table.cos),
            (8, self.table.sin), (4, (self.table.max_pos) as u64), (4, (0) as u64),
        ]))
    }
}
/// The original indexed copy selects a retained PLE history with keep - 1.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CopyIndexed {
    pub output: u64,
    pub input: u64,
    pub stride: u64,
    pub index: u64,
    pub elements: u64,
}
impl CopyIndexed {
    pub fn parameters(&self) -> Launch<COPY_BYTES> {
        Recipe::arguments::<COPY_BYTES>([
            (8, self.output), (8, self.input), (8, self.stride), (8, self.index), (8, self.elements),
        ])
    }
}

pub(in crate::flash) struct GdnInput<'a> {
    pub layer: u32,
    pub records: MappedRange<'a>,
    pub qkv: MappedRange<'a>,
    pub convolved: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub beta: MappedRange<'a>,
}
pub(in crate::flash) struct IndexInput<'a> {
    pub layer: u32,
    pub records: MappedRange<'a>,
    pub key: MappedRange<'a>,
    pub snapshot: MappedRange<'a>,
}
pub(in crate::flash) struct PleInput<'a> {
    pub records: MappedRange<'a>,
    pub snapshots: MappedRange<'a>,
}
fn records(r: MappedRange<'_>, rows: u32) -> MappedRange<'_> {
    r.sub(0, (u64::from(rows) + 2) * 4)
}
impl Model<'_> {
    pub(in crate::flash) fn native_gdn_banked_commit_calls(
        &self,
        p: &GdnInput<'_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        roles: [&crate::flash::program::Entry<'_>; 2],
        sink: &mut dyn FnMut(program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let channels = g.channels().ok_or(Error::Bounds)?;
        for group in groups.commit_rows() {
            let records = records(groups.commit_record(&group, p.records), group.rows);
            let w = self.prompt().weights();
            let (canonical, bytes) = self.state().map_err(|_| Error::Invalid)?.gdn_layer(p.layer - p.layer / g.attention_interval);
            let state = group.bank.range(canonical, bytes).map_err(|_| Error::Invalid)?;
            let offset = w.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
            let recurrent = u64::from(g.hv) * u64::from(g.s) * u64::from(g.s) * 4;
            let history_bytes = u64::from(channels) * u64::from(g.conv - 1) * 4;
            let history = state.sub(offset, history_bytes);
            let recurrence = state.sub(0, recurrent);
            let qkv = group.slice(p.qkv, u64::from(channels) * 4);
            let h = group.slice(p.convolved, u64::from(channels) * 4);
            let gate = group.slice(p.gate, u64::from(g.hv) * 4);
            let beta = group.slice(p.beta, u64::from(g.hv) * 4);

            // One retained layer per launch: unused layer strides are zero,
            // independent of the Request partition and other layer arenas.
            let conv = Recipe::arguments::<CONV_BYTES>([
                (8, history.address()), (8, 0), (8, qkv.address()), (8, 0),
                (4, u64::from(channels)), (8, records.address()),
            ]);
            let step = Recipe::arguments::<STEP_BYTES>([
                (8, recurrence.address()), (8, 0), (8, h.address()), (8, 0),
                (4, u64::from(channels)), (8, gate.address()), (8, beta.address()), (8, 0),
                (4, u64::from(g.hk)), (4, u64::from(g.hv)), (8, records.address()),
            ]);
            sink(
                Command::Kernel { role: (roles[0], None, &[(group.bank, group.first, 0, &[0])], &[]), parameters: conv.bytes(), grid: [channels.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 },
            )?;
            sink(Command::Kernel { role: (roles[1], None, &[(group.bank, group.first, 0, &[0])], &[]), parameters: step.bytes(), grid: [g.hv, 4, 1], block: [32, 4, 1], shared: 0 })?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_banked_commit_calls(
        &self,
        p: &IndexInput<'_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        role: &crate::flash::program::Entry<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let w = self.prompt().weights();
        let g = w.geometry();
        let s = self.state().map_err(|_| Error::Invalid)?.qsa_layer(p.layer / g.attention_interval);
        let width = u64::from(g.idx_dim);
        let tail_bytes = u64::from(s.index_block - 1) * width * 4;
        let t = w.tensor(p.layer, 25).map_err(|_| Error::Invalid)?;
        let gamma = modelos_core::image::retained_range(operands, t.data, width * 4)?;
        let rot = self.rotary().map_err(|_| Error::Invalid)?;
        let table_bytes = u64::from(rot.max_pos) * u64::from(g.rope_dims / 2) * 4;
        let cos = modelos_core::image::retained_range(operands, rot.cos, table_bytes)?;
        let sin = modelos_core::image::retained_range(operands, rot.sin, table_bytes)?;
        let mut args = IndexAppendLayers {
            position_stride: 1,
            epsilon: g.eps.to_bits(),
            max_cells: s.running.max_cells,
            scaling: Scaling {
                theta: rot.theta_scale,
                frequency: rot.freq_scale,
                corr_low: rot.corr_low,
                corr_high: rot.corr_high,
                extrapolation: rot.ext_factor,
                magnitude: rot.attn_factor,
            },
            table: RopeTable { cos: cos.address(), sin: sin.address(), max_pos: rot.max_pos },
            ..Default::default()
        };
        args.layers.gamma[0] = gamma.address();
        for group in groups.commit_rows() {
            let records = records(groups.commit_record(&group, p.records), group.rows);
            let tail = group.bank.range(s.running.tail, tail_bytes).map_err(|_| Error::Invalid)?;
            let dead = group.bank.range(s.running.dead, width * 4).map_err(|_| Error::Invalid)?;
            let pooled = group.bank.range(s.running.pooled, u64::from(s.running.pooled_rows) * width * 4)
                .map_err(|_| Error::Invalid)?;
            let block_positions = group.bank.range(s.running.block_position, 4).map_err(|_| Error::Invalid)?;
            let key = group.slice(p.key, width * 4);
            let snapshot = p.snapshot.sub(u64::from(group.first) * tail_bytes, tail_bytes);
            args.layers.tail_source[0] = if group.rows != 0 { snapshot.address() } else { 0 };
            args.layers.tail[0] = tail.address();
            args.layers.dead[0] = dead.address();
            args.layers.pooled[0] = pooled.address();
            args.layers.block_positions[0] = block_positions.address();
            args.input = key.address();
            args.positions = records.address() + 8;
            args.steps = group.rows;
            let parameters = args.parameters();
            use super::program::{RowPatch, RowValue};
            let patches = [
                RowPatch { offset: 28, row: group.first, value: RowValue::ActiveRows, scale: 1 },
                RowPatch { offset: 168, row: group.first, value: RowValue::Active, scale: snapshot.address() },
            ];
            sink(Command::Kernel { role: (role, None, &[(group.bank, group.first, 0, &[296, 424, 552, 680])], &patches), parameters: parameters.bytes(), grid: [1, 1, 1], block: [256, 1, 1], shared: 0 })?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_ple_banked_commit_calls(
        &self,
        p: &PleInput<'_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        role: &crate::flash::program::Entry<'_>,
        sink: &mut dyn FnMut(program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        for group in groups.commit_rows() {
            let records = records(groups.commit_record(&group, p.records), group.rows);
            let (canonical, bytes) = self.state().map_err(|_| Error::Invalid)?.ple_history();
            let history = group.bank.range(canonical, bytes).map_err(|_| Error::Invalid)?;
            let snapshots = group.slice(p.snapshots, bytes);

            let args = CopyIndexed {
                output: history.address(),
                input: snapshots.address(),
                elements: bytes / 4,
                index: records.address() + 4,
                stride: bytes / 4,
            }
            .parameters();
            sink(Command::Kernel { role: (role, None, &[(group.bank, group.first, 0, &[0])], &[]), parameters: args.bytes(), grid: [(bytes / 4).div_ceil(256).min(64) as u32, 1, 1], block: [256, 1, 1], shared: 0 })?;
        }
        Ok(())
    }


}

#[cfg(test)]
#[path = "native_commit_tests.rs"]
mod tests;
