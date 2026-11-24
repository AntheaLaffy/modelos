// SPDX-License-Identifier: MIT
//! Original Commit launches over retained native window and selected-bank views.
use super::*;
use crate::flash::{mmq, program, Model};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    image::BankBinding,
    memory::state::transfer::MappedRange,
};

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
fn view<'a>(r: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if offset > r.bytes() || bytes > r.bytes() - offset {
        return Err(Error::Bounds);
    }
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address() + offset,
        bytes,
    )
}
fn records(r: MappedRange<'_>, rows: u32) -> Result<MappedRange<'_>> {
    if !(1..=8).contains(&rows) {
        return Err(Error::Invalid);
    }
    view(r, 0, (u64::from(rows) + 2) * 4)
}
impl Model<'_> {
    pub(in crate::flash) fn native_gdn_banked_commit_calls(
        &self,
        p: &GdnInput<'_, '_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        roles: [u32; 2],
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if groups.rows() != p.rows {
            return Err(Error::Invalid);
        }
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let channels =
            g.hk.checked_mul(g.s)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_add(g.zv))
                .ok_or(Error::Bounds)?;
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
                private,
                operands,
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
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if groups.rows() != p.rows {
            return Err(Error::Invalid);
        }
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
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
                private,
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
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if groups.rows() != p.rows {
            return Err(Error::Invalid);
        }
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
                private,
                operands,
                sink,
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_gdn_commit_calls(
        &self,
        p: &GdnInput<'_, '_>,
        roles: [u32; 2],
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let records = records(p.records, p.rows)?;
        let w = self.prompt().weights();
        let g = w.geometry().map_err(|_| Error::Invalid)?;
        let channels =
            g.hk.checked_mul(g.s)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_add(g.zv))
                .ok_or(Error::Bounds)?;
        if (g.hk, g.hv, g.s, g.conv, channels) != (16, 48, 128, 4, 10240)
            || p.layer >= g.layers
            || g.attention_interval < 2
            || p.layer % g.attention_interval == g.attention_interval - 1
        {
            return Err(Error::Unsupported);
        }
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let (canonical, bytes) =
            crate::flash::state::gdn_layer(raw, p.layer - p.layer / g.attention_interval)
                .map_err(|_| Error::Invalid)?;
        let state = self.bank_operand(p.bank, canonical, bytes)?;
        let offset = w.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
        let recurrent = u64::from(g.hv) * u64::from(g.s) * u64::from(g.s) * 4;
        let history_bytes = u64::from(channels) * u64::from(g.conv - 1) * 4;
        if offset < recurrent || bytes & 3 != 0 {
            return Err(Error::Bounds);
        }
        let history = view(state, offset, history_bytes)?;
        let recurrence = view(state, 0, recurrent)?;
        let qkv = view(p.qkv, 0, u64::from(p.rows) * u64::from(channels) * 4)?;
        let h = view(p.convolved, 0, qkv.bytes())?;
        let gate = view(p.gate, 0, u64::from(p.rows) * u64::from(g.hv) * 4)?;
        let beta = view(p.beta, 0, gate.bytes())?;
        mmq::aliases(
            &[records, qkv, h, gate, beta],
            &[history, recurrence],
            private,
            operands,
        )?;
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
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let records = records(p.records, p.rows)?;
        let w = self.prompt().weights();
        let g = w.geometry().map_err(|_| Error::Invalid)?;
        if (g.idx_dim, g.rope_dims) != (128, 64)
            || p.layer >= g.layers
            || g.attention_interval < 2
            || p.layer % g.attention_interval != g.attention_interval - 1
        {
            return Err(Error::Unsupported);
        }
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let s = crate::flash::state::qsa_layer(raw, p.layer / g.attention_interval)
            .map_err(|_| Error::Invalid)?;
        if (s.index_width, s.index_block) != (g.idx_dim, 4) {
            return Err(Error::Unsupported);
        }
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
        let key = view(p.key, 0, u64::from(p.rows) * width * 4)?;
        let snapshot = view(p.snapshot, 0, tail_bytes)?;
        let t = w.tensor(p.layer, 25).map_err(|_| Error::Invalid)?;
        if (t.kind, t.ne0, t.ne1.max(1)) != (0, g.idx_dim, 1) {
            return Err(Error::Invalid);
        }
        let gamma = program::locate(operands, t.data, width * 4)?;
        let rot = self.rotary().map_err(|_| Error::Invalid)?;
        if rot.mrope != 0 || rot.cos == 0 || rot.sin == 0 || rot.max_pos == 0 {
            return Err(Error::Unsupported);
        }
        let table_bytes = u64::from(rot.max_pos) * u64::from(g.rope_dims / 2) * 4;
        let cos = program::locate(operands, rot.cos, table_bytes)?;
        let sin = program::locate(operands, rot.sin, table_bytes)?;
        mmq::aliases(
            &[records, key, snapshot, gamma, cos, sin],
            &[tail, dead, pooled, block_positions],
            private,
            operands,
        )?;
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
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let records = records(p.records, p.rows)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let (canonical, bytes) =
            crate::flash::state::ple_history(raw).map_err(|_| Error::Invalid)?;
        if bytes != 9 * u64::from(g.n) * u64::from(g.hc) * 4 {
            return Err(Error::Unsupported);
        }
        let history = self.bank_operand(p.bank, canonical, bytes)?;
        let snapshots = view(p.snapshots, 0, u64::from(p.rows) * bytes)?;
        mmq::aliases(&[records, snapshots], &[history], private, operands)?;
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
