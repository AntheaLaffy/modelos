// SPDX-License-Identifier: MIT
//! Original accepted-prefix Commit argument data and launches over retained
//! native window and selected-bank views. The Step owner supplies the layer
//! views and its verdict; these types publish no state version.
use super::{
    arch::segment,
    native_qsa::{RopeTable, Scaling},
    program::ArgumentBytes,
    vocabulary as V,
};
use modelos_core::model::graph::{Operand, Writer};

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
use crate::flash::{
    program::{self, Parameters},
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    image::BankBinding,
    memory::state::transfer::MappedRange,
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ConvLayers {
    pub history: u64,
    pub history_stride: u64,
    pub qkv: u64,
    pub qkv_stride: u64,
    pub channels: u32,
    pub keep: u64,
}
impl ConvLayers {
    pub fn parameters(&self) -> Parameters<CONV_BYTES> {
        let mut bytes = ArgumentBytes::new();
        bytes.wide(self.history);
        bytes.wide(self.history_stride);
        bytes.wide(self.qkv);
        bytes.wide(self.qkv_stride);
        bytes.word(self.channels);
        bytes.wide(self.keep);
        Parameters(bytes)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct StepLayers {
    pub state: u64,
    pub state_stride: u64,
    pub convolved: u64,
    pub convolved_stride: u64,
    pub channels: u32,
    pub gate: u64,
    pub beta: u64,
    pub gate_beta_stride: u64,
    pub key_heads: u32,
    pub value_heads: u32,
    pub keep: u64,
}
impl StepLayers {
    pub fn parameters(&self) -> Parameters<STEP_BYTES> {
        let mut bytes = ArgumentBytes::new();
        bytes.wide(self.state);
        bytes.wide(self.state_stride);
        bytes.wide(self.convolved);
        bytes.wide(self.convolved_stride);
        bytes.word(self.channels);
        bytes.wide(self.gate);
        bytes.wide(self.beta);
        bytes.wide(self.gate_beta_stride);
        bytes.word(self.key_heads);
        bytes.word(self.value_heads);
        bytes.wide(self.keep);
        Parameters(bytes)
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
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CopyIndexed {
    pub output: u64,
    pub input: u64,
    pub elements: u64,
    pub index: u64,
    pub stride: u64,
}
impl CopyIndexed {
    pub fn parameters(&self) -> Parameters<COPY_BYTES> {
        let mut bytes = ArgumentBytes::new();
        bytes.wide(self.output);
        bytes.wide(self.input);
        bytes.wide(self.elements);
        bytes.wide(self.index);
        bytes.wide(self.stride);
        Parameters(bytes)
    }
}

pub(in crate::flash) struct GdnInput<'a, 'b> {
    pub layer: u32,
    pub rows: u32,
    pub bank: &'b BankBinding<'a>,
    pub records: MappedRange<'a>,
    pub qkv: MappedRange<'a>,
    pub convolved: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub beta: MappedRange<'a>,
}
pub(in crate::flash) struct IndexInput<'a, 'b> {
    pub layer: u32,
    pub rows: u32,
    pub bank: &'b BankBinding<'a>,
    pub records: MappedRange<'a>,
    pub key: MappedRange<'a>,
    pub snapshot: MappedRange<'a>,
}
pub(in crate::flash) struct PleInput<'a, 'b> {
    pub rows: u32,
    pub bank: &'b BankBinding<'a>,
    pub records: MappedRange<'a>,
    pub snapshots: MappedRange<'a>,
}
fn records(r: MappedRange<'_>, rows: u32) -> Result<MappedRange<'_>> {
    r.sub(0, (u64::from(rows) + 2) * 4)
}
impl Model<'_> {
    pub(in crate::flash) fn native_gdn_banked_commit_calls(
        &self,
        p: &GdnInput<'_, '_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        roles: [u32; 2],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.geometry();
        let channels = g.channels().ok_or(Error::Bounds)?;
        for group in groups.groups() {
            self.native_gdn_commit_calls(
                &GdnInput {
                    layer: p.layer,
                    rows: group.rows,
                    bank: group.bank,
                    records: groups.commit_record(group, p.records)?,
                    qkv: group.slice(p.qkv, u64::from(channels) * 4)?,
                    convolved: group.slice(p.convolved, u64::from(channels) * 4)?,
                    gate: group.slice(p.gate, u64::from(g.hv) * 4)?,
                    beta: group.slice(p.beta, u64::from(g.hv) * 4)?,
                },
                roles,
                sink,
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_banked_commit_calls(
        &self,
        p: &IndexInput<'_, '_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        role: u32,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.geometry();
        let ordinal = p
            .layer
            .checked_div(g.attention_interval)
            .ok_or(Error::Invalid)?;
        let (block, width, _) = self.index_shape(ordinal).map_err(|_| Error::Invalid)?;
        let tail = u64::from(block.checked_sub(1).ok_or(Error::Bounds)?) * u64::from(width) * 4;
        for group in groups.groups() {
            self.native_qsa_commit_calls(
                &IndexInput {
                    layer: p.layer,
                    rows: group.rows,
                    bank: group.bank,
                    records: groups.commit_record(group, p.records)?,
                    key: group.slice(p.key, u64::from(g.idx_dim) * 4)?,
                    snapshot: group.slice(p.snapshot, tail)?,
                },
                role,
                operands,
                sink,
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_ple_banked_commit_calls(
        &self,
        p: &PleInput<'_, '_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        role: u32,
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let (_, history) =
            crate::flash::state::ple_history(self.state().map_err(|_| Error::Invalid)?)
                .map_err(|_| Error::Invalid)?;
        for group in groups.groups() {
            self.native_ple_commit_calls(
                &PleInput {
                    rows: group.rows,
                    bank: group.bank,
                    records: groups.commit_record(group, p.records)?,
                    snapshots: group.slice(p.snapshots, history)?,
                },
                role,
                sink,
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_gdn_commit_calls(
        &self,
        p: &GdnInput<'_, '_>,
        roles: [u32; 2],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let records = records(p.records, p.rows)?;
        let w = self.prompt().weights();
        let g = self.geometry();
        let channels = g.channels().ok_or(Error::Bounds)?;
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let (canonical, bytes) =
            crate::flash::state::gdn_layer(raw, p.layer - p.layer / g.attention_interval)
                .map_err(|_| Error::Invalid)?;
        let state = self.bank_operand(p.bank, canonical, bytes)?;
        let offset = w.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
        let recurrent = u64::from(g.hv) * u64::from(g.s) * u64::from(g.s) * 4;
        let history_bytes = u64::from(channels) * u64::from(g.conv - 1) * 4;
        let history = state.sub(offset, history_bytes)?;
        let recurrence = state.sub(0, recurrent)?;
        let qkv = p.qkv.sub(0, u64::from(p.rows) * u64::from(channels) * 4)?;
        let h = p.convolved.sub(0, qkv.bytes())?;
        let gate = p.gate.sub(0, u64::from(p.rows) * u64::from(g.hv) * 4)?;
        let beta = p.beta.sub(0, gate.bytes())?;

        // One actual retained layer per launch. A stride never asserts that
        // other independently charged layer arenas are contiguous with this one.
        let conv = ConvLayers {
            history: history.address(),
            history_stride: bytes / 4,
            qkv: qkv.address(),
            qkv_stride: qkv.bytes() / 4,
            channels,
            keep: records.address(),
        }
        .parameters();
        let step = StepLayers {
            state: recurrence.address(),
            state_stride: bytes / 4,
            convolved: h.address(),
            convolved_stride: h.bytes() / 4,
            channels,
            gate: gate.address(),
            beta: beta.address(),
            gate_beta_stride: gate.bytes() / 4,
            key_heads: g.hk,
            value_heads: g.hv,
            keep: records.address(),
        }
        .parameters();
        sink(
            conv.0
                .call_with(roles[0], [channels.div_ceil(256), 1, 1], [256, 1, 1], 0),
        )?;
        sink(step.0.call_with(roles[1], [g.hv, 4, 1], [32, 4, 1], 0))
    }
    pub(in crate::flash) fn native_qsa_commit_calls(
        &self,
        p: &IndexInput<'_, '_>,
        role: u32,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let records = records(p.records, p.rows)?;
        let w = self.prompt().weights();
        let g = self.geometry();
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let s = crate::flash::state::qsa_layer(raw, p.layer / g.attention_interval)
            .map_err(|_| Error::Invalid)?;
        let width = u64::from(g.idx_dim);
        let tail_bytes = u64::from(s.index_block - 1) * width * 4;
        let tail = self.bank_operand(p.bank, s.running.tail, tail_bytes)?;
        let dead = self.bank_operand(p.bank, s.running.dead, width * 4)?;
        let pooled = self.bank_operand(
            p.bank,
            s.running.pooled,
            u64::from(s.running.pooled_rows) * width * 4,
        )?;
        let block_positions = self.bank_operand(p.bank, s.running.block_position, 4)?;
        let key = p.key.sub(0, u64::from(p.rows) * width * 4)?;
        let snapshot = p.snapshot.sub(0, tail_bytes)?;
        let t = w.tensor(p.layer, 25).map_err(|_| Error::Invalid)?;
        let gamma = program::locate(operands, t.data, width * 4)?;
        let rot = self.rotary().map_err(|_| Error::Invalid)?;
        let table_bytes = u64::from(rot.max_pos) * u64::from(g.rope_dims / 2) * 4;
        let cos = program::locate(operands, rot.cos, table_bytes)?;
        let sin = program::locate(operands, rot.sin, table_bytes)?;

        let mut layers = IndexLayers::default();
        layers.gamma[0] = gamma.address();
        layers.tail_source[0] = snapshot.address();
        layers.tail[0] = tail.address();
        layers.dead[0] = dead.address();
        layers.pooled[0] = pooled.address();
        layers.block_positions[0] = block_positions.address();
        let args = IndexAppendLayers {
            input: key.address(),
            input_stride: key.bytes() / 4,
            positions: records.address() + 8,
            position_stride: 1,
            steps: p.rows,
            first: 0,
            epsilon: g.eps.to_bits(),
            layers,
            max_cells: s.running.max_cells,
            scaling: Scaling {
                theta: rot.theta_scale,
                frequency: rot.freq_scale,
                corr_low: rot.corr_low,
                corr_high: rot.corr_high,
                extrapolation: rot.ext_factor,
                magnitude: rot.attn_factor,
            },
            mrope: 0,
            table: RopeTable {
                cos: cos.address(),
                sin: sin.address(),
                max_pos: rot.max_pos,
            },
        }
        .parameters();
        sink(args.0.call_with(role, [1, 1, 1], [256, 1, 1], 0))
    }
    pub(in crate::flash) fn native_ple_commit_calls(
        &self,
        p: &PleInput<'_, '_>,
        role: u32,
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let records = records(p.records, p.rows)?;
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let (canonical, bytes) =
            crate::flash::state::ple_history(raw).map_err(|_| Error::Invalid)?;
        let history = self.bank_operand(p.bank, canonical, bytes)?;
        let snapshots = p.snapshots.sub(0, u64::from(p.rows) * bytes)?;

        let args = CopyIndexed {
            output: history.address(),
            input: snapshots.address(),
            elements: bytes / 4,
            index: records.address() + 4,
            stride: bytes / 4,
        }
        .parameters();
        sink(args.0.call_with(
            role,
            [(bytes / 4).div_ceil(256).min(64) as u32, 1, 1],
            [256, 1, 1],
            0,
        ))
    }
}

#[cfg(test)]
#[path = "native_commit_tests.rs"]
mod tests;

/// The accepted-prefix graph: the owner fences every body/MTP producer before
/// recording this suffix and publishes Versions only after it drains.
pub fn decode_commit(model: &Model<'_>, out: &mut [u8]) -> modelos_core::Result<usize> {
    let g = model.geometry();
    let mut w = Writer::<0, 0, 50, 2048>::new([]);
    w.once(
        "mapped_i32",
        0,
        segment::COMMIT,
        &[
            Operand::live(V::NATIVE_COMMIT_HOST),
            Operand::live(V::NATIVE_COMMIT_RECORDS),
        ],
    )?;
    for layer in 0..g.layers {
        if g.is_qsa(layer) {
            w.once(
                "native_qsa_commit",
                layer,
                segment::COMMIT,
                &[
                    Operand::live(V::NATIVE_COMMIT_RECORDS),
                    Operand::live(V::NATIVE_COMMIT_INDEX),
                    Operand::live(V::NATIVE_COMMIT_SNAPSHOT),
                ],
            )?;
        } else {
            w.once(
                "native_gdn_commit",
                layer,
                segment::COMMIT,
                &[
                    Operand::live(V::NATIVE_COMMIT_RECORDS),
                    Operand::live(V::NATIVE_COMMIT_QKV),
                    Operand::live(V::NATIVE_COMMIT_CONVOLVED),
                    Operand::live(V::NATIVE_COMMIT_GATE),
                    Operand::live(V::NATIVE_COMMIT_BETA),
                ],
            )?;
        }
    }
    w.once(
        "native_ple_commit",
        g.layers - 1,
        segment::COMMIT,
        &[
            Operand::live(V::NATIVE_COMMIT_RECORDS),
            Operand::live(V::NATIVE_COMMIT_PLE),
        ],
    )?;
    w.finish(out)
}
