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
pub const SNAPSHOT_KEY: &str = "23copy_from_mapped_kernelEP6float4PVKS1_l";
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
    pub(in crate::flash) fn call_with(
        &self,
        role: u32,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> super::program::Call<'_> {
        self.0.call_with(role, grid, block, shared)
    }
}
/// Original float4 copy, used before the first speculative index append.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Snapshot {
    pub output: u64,
    pub input: u64,
    pub vectors: u64,
}
impl Snapshot {
    pub fn parameters(&self) -> Parameters {
        let mut p = Arguments::new();
        p.wide(self.output);
        p.wide(self.input);
        p.wide(self.vectors);
        Parameters(p)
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

/// Retained index products for one sequence. Raw keys and the pre-append tail
/// snapshot stay owned until Commit restores/re-appends the accepted prefix.
/// Query normalization is in place, as in the original verifier.
pub(in crate::flash) struct IndexInput<'a, 'b> {
    pub layer: u32,
    pub rows: u32,
    pub bank: &'b modelos_core::image::BankBinding<'a>,
    pub key: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub query: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub steps: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub positions: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub snapshot: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub scores: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub ids: modelos_core::memory::state::transfer::MappedRange<'a>,
}
fn view<'a>(
    r: modelos_core::memory::state::transfer::MappedRange<'a>,
    bytes: u64,
) -> Result<modelos_core::memory::state::transfer::MappedRange<'a>> {
    if bytes > r.bytes() {
        return Err(Error::Bounds);
    }
    modelos_core::memory::state::transfer::MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        bytes,
    )
}
impl super::Model<'_> {
    /// The original per-slot index recipe, retaining each group's first tail
    /// snapshot separately until that bank's accepted-prefix Commit.
    pub(in crate::flash) fn native_qsa_banked_index_calls(
        &self,
        p: &IndexInput<'_, '_>,
        groups: super::vocabulary::BankGroups<'_, '_>,
        roles: [u32; 5],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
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
        let (block, width, pooled) = self.index_shape(ordinal).map_err(|_| Error::Invalid)?;
        let tail = u64::from(block.checked_sub(1).ok_or(Error::Bounds)?) * u64::from(width) * 4;
        for group in groups.groups() {
            self.native_qsa_index_calls(
                &IndexInput {
                    layer: p.layer,
                    rows: group.rows,
                    bank: group.bank,
                    key: group.slice(p.key, u64::from(g.idx_dim) * 4)?,
                    query: group
                        .slice(p.query, u64::from(g.idx_heads) * u64::from(g.idx_dim) * 4)?,
                    steps: group.slice(p.steps, 16)?,
                    positions: group.slice(p.positions, u64::from(g.idx_heads) * 4)?,
                    snapshot: group.slice(p.snapshot, tail)?,
                    scores: group.slice(p.scores, u64::from(pooled) * 4)?,
                    ids: group.slice(
                        p.ids,
                        u64::from(g.idx_top_k.checked_add(3).ok_or(Error::Bounds)?) * 4,
                    )?,
                },
                roles,
                private,
                operands,
                sink,
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_index_calls(
        &self,
        p: &IndexInput<'_, '_>,
        roles: [u32; 5],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| Error::Invalid)?;
        if !(1..=8).contains(&p.rows)
            || p.layer >= g.layers
            || g.attention_interval < 2
            || p.layer % g.attention_interval != g.attention_interval - 1
        {
            return Err(Error::Invalid);
        }
        // These are the dimensions compiled into the original native indexer.
        if (g.idx_dim, g.idx_heads, g.rope_dims) != (128, 4, 64) {
            return Err(Error::Unsupported);
        }
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let state = super::state::qsa_layer(raw, p.layer / g.attention_interval)
            .map_err(|_| Error::Invalid)?;
        if (state.index_width, state.index_block) != (g.idx_dim, 4) {
            return Err(Error::Unsupported);
        }
        let r = state.running;
        let rows = u64::from(p.rows);
        let width = u64::from(g.idx_dim);
        let blocks = u64::from(r.pooled_rows);
        let capacity = u64::from(g.idx_top_k.checked_add(3).ok_or(Error::Bounds)?);
        let tail_bytes = u64::from(state.index_block - 1) * width * 4;
        let tail = self.bank_operand(p.bank, r.tail, tail_bytes)?;
        let dead = self.bank_operand(p.bank, r.dead, width * 4)?;
        let pooled = self.bank_operand(p.bank, r.pooled, blocks * width * 4)?;
        let block_positions = self.bank_operand(p.bank, r.block_position, 4)?;
        let key = view(p.key, rows * width * 4)?;
        let query = view(p.query, rows * u64::from(g.idx_heads) * width * 4)?;
        let steps = view(p.steps, rows * 4 * 4)?;
        let positions = view(p.positions, rows * u64::from(g.idx_heads) * 4)?;
        let snapshot = view(p.snapshot, tail_bytes)?;
        let scores = view(p.scores, rows * blocks * 4)?;
        let ids = view(p.ids, rows * capacity * 4)?;
        if (tail.address() | snapshot.address() | tail_bytes) & 15 != 0 {
            return Err(Error::Invalid);
        }
        let gamma = |role| {
            let w = weights.tensor(p.layer, role).map_err(|_| Error::Invalid)?;
            if (w.kind, w.ne0, w.ne1.max(1)) != (0, g.idx_dim, 1) {
                return Err(Error::Invalid);
            }
            super::program::locate(operands, w.data, width * 4)
        };
        let key_gamma = gamma(25)?;
        let query_gamma = gamma(26)?;
        let rot = self.rotary().map_err(|_| Error::Invalid)?;
        // This slice is the text verifier. mRoPE's separate position table is
        // not interchangeable with the cos/sin lookup tables.
        if rot.mrope != 0 || rot.cos == 0 || rot.sin == 0 || rot.max_pos == 0 {
            return Err(Error::Unsupported);
        }
        let table_bytes = u64::from(rot.max_pos) * u64::from(g.rope_dims / 2) * 4;
        let cos = super::program::locate(operands, rot.cos, table_bytes)?;
        let sin = super::program::locate(operands, rot.sin, table_bytes)?;
        // In-place state and query are listed once as writes. Every operand
        // must still belong to a retained Mapping and exclude recorder storage.
        super::mmq::aliases(
            &[key, steps, positions, key_gamma, query_gamma, cos, sin],
            &[
                query,
                tail,
                dead,
                pooled,
                block_positions,
                snapshot,
                scores,
                ids,
            ],
            private,
            operands,
        )?;
        let scaling = Scaling {
            theta: rot.theta_scale,
            frequency: rot.freq_scale,
            corr_low: rot.corr_low,
            corr_high: rot.corr_high,
            extrapolation: rot.ext_factor,
            magnitude: rot.attn_factor,
        };
        let table = RopeTable {
            cos: cos.address(),
            sin: sin.address(),
            max_pos: rot.max_pos,
        };
        let copy = Snapshot {
            output: snapshot.address(),
            input: tail.address(),
            vectors: tail_bytes / 16,
        }
        .parameters();
        sink(copy.0.call_with(
            roles[0],
            [(tail_bytes / 16).div_ceil(256).min(64) as u32, 1, 1],
            [256, 1, 1],
            0,
        ))?;
        let append = IndexAppend {
            input: key.address(),
            positions: steps.address(),
            position_stride: 4,
            steps: p.rows,
            first: 0,
            gamma: key_gamma.address(),
            epsilon: g.eps.to_bits(),
            tail: tail.address(),
            dead: dead.address(),
            pooled: pooled.address(),
            block_positions: block_positions.address(),
            max_cells: r.max_cells,
            scaling,
            mrope: 0,
            table,
        }
        .parameters();
        sink(append.0.call_with(roles[1], [1, 1, 1], [256, 1, 1], 0))?;
        let norm = NormRope {
            input: query.address(),
            input_stride: g.idx_dim,
            gamma: query_gamma.address(),
            output: query.address(),
            columns: g.idx_dim,
            rotated: g.rope_dims,
            epsilon: g.eps.to_bits(),
            scaling,
            positions: positions.address(),
            mrope: 0,
            table,
        }
        .parameters();
        sink(
            norm.0
                .call_with(roles[2], [p.rows * g.idx_heads, 1, 1], [256, 1, 1], 0),
        )?;
        let score = Scores {
            pooled: pooled.address(),
            dead: dead.address(),
            query: query.address(),
            steps: steps.address(),
            rows: p.rows,
            max_blocks: blocks,
            output: scores.address(),
            early_exit: true,
            slots: ScoreRows::default(),
        }
        .parameters();
        sink(score.0.call_with(roles[3], [256, 1, 1], [256, 1, 1], 0))?;
        let top = TopK {
            scores: scores.address(),
            steps: steps.address(),
            max_blocks: blocks,
            capacity,
            output: ids.address(),
        }
        .parameters();
        let mut call = top.0.call_with(roles[4], [8, p.rows, 1], [1024, 1, 1], 0);
        call.shared = u32::try_from(blocks.div_ceil(8) * 4).map_err(|_| Error::Bounds)?;
        call.cluster = Some(modelos_core::gpu::launch::Cluster {
            dimensions: [8, 1, 1],
        });
        sink(call)
    }
}

pub(in crate::flash) struct KvInput<'a, 'b> {
    pub layer: u32,
    pub rows: u32,
    pub bank: &'b modelos_core::image::BankBinding<'a>,
    pub key: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub value: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub steps: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub positions: modelos_core::memory::state::transfer::MappedRange<'a>,
}
pub(in crate::flash) struct QueryInput<'a> {
    pub layer: u32,
    pub rows: u32,
    pub query_gate: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub positions: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub output: modelos_core::memory::state::transfer::MappedRange<'a>,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_qsa_banked_kv_calls(
        &self,
        p: &KvInput<'_, '_>,
        groups: super::vocabulary::BankGroups<'_, '_>,
        roles: [u32; 3],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if groups.rows() != p.rows {
            return Err(Error::Invalid);
        }
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let width = u64::from(g.kv_heads) * u64::from(g.head_dim) * 4;
        for group in groups.groups() {
            self.native_qsa_kv_calls(
                &KvInput {
                    layer: p.layer,
                    rows: group.rows,
                    bank: group.bank,
                    key: group.slice(p.key, width)?,
                    value: group.slice(p.value, width)?,
                    steps: group.slice(p.steps, 16)?,
                    positions: group.slice(p.positions, u64::from(g.kv_heads) * 4)?,
                },
                roles,
                private,
                operands,
                sink,
            )?;
        }
        Ok(())
    }
    /// Retained typed gamma and rotary inputs for the original text RoPE ABI.
    fn native_qsa_norm<'a>(
        &self,
        layer: u32,
        rows: u32,
        role: u32,
        operands: &[&'a modelos_core::gpu::page_tables::Mapping],
    ) -> Result<(
        modelos_core::memory::state::transfer::MappedRange<'a>,
        [modelos_core::memory::state::transfer::MappedRange<'a>; 2],
        Scaling,
        RopeTable,
    )> {
        let w = self.prompt().weights();
        let g = w.geometry().map_err(|_| Error::Invalid)?;
        if !(1..=8).contains(&rows)
            || layer >= g.layers
            || g.attention_interval < 2
            || layer % g.attention_interval != g.attention_interval - 1
        {
            return Err(Error::Invalid);
        }
        if (g.head_dim, g.rope_dims) != (256, 64) {
            return Err(Error::Unsupported);
        }
        let gamma = w.tensor(layer, role).map_err(|_| Error::Invalid)?;
        if (gamma.kind, gamma.ne0, gamma.ne1.max(1)) != (0, g.head_dim, 1) {
            return Err(Error::Invalid);
        }
        let gamma = super::program::locate(operands, gamma.data, u64::from(g.head_dim) * 4)?;
        let r = self.rotary().map_err(|_| Error::Invalid)?;
        if r.mrope != 0 || r.cos == 0 || r.sin == 0 || r.max_pos == 0 {
            return Err(Error::Unsupported);
        }
        let bytes = u64::from(r.max_pos) * u64::from(g.rope_dims / 2) * 4;
        let tables = [
            super::program::locate(operands, r.cos, bytes)?,
            super::program::locate(operands, r.sin, bytes)?,
        ];
        Ok((
            gamma,
            tables,
            Scaling {
                theta: r.theta_scale,
                frequency: r.freq_scale,
                corr_low: r.corr_low,
                corr_high: r.corr_high,
                extrapolation: r.ext_factor,
                magnitude: r.attn_factor,
            },
            RopeTable {
                cos: r.cos,
                sin: r.sin,
                max_pos: r.max_pos,
            },
        ))
    }
    pub(in crate::flash) fn native_qsa_kv_calls(
        &self,
        p: &KvInput<'_, '_>,
        roles: [u32; 3],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let (gamma, tables, scaling, table) =
            self.native_qsa_norm(p.layer, p.rows, 22, operands)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let state = super::state::qsa_layer(raw, p.layer / g.attention_interval)
            .map_err(|_| Error::Invalid)?;
        let pool = state.pool;
        if (pool.head_dim, pool.kv_heads) != (g.head_dim, g.kv_heads) {
            return Err(Error::Invalid);
        }
        let width = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Bounds)?;
        let bytes = u64::from(pool.physical_slots) * u64::from(pool.page_size) * u64::from(width);
        let key_pool = self.bank_operand(p.bank, pool.key, bytes)?;
        let value_pool = self.bank_operand(p.bank, pool.value, bytes)?;
        let key_scale = self.bank_operand(p.bank, pool.key_scale, bytes / 32)?;
        let value_scale = self.bank_operand(p.bank, pool.value_scale, bytes / 32)?;
        let pages = self.bank_operand(
            p.bank,
            pool.page_table_va,
            u64::from(pool.logical_pages) * 4,
        )?;
        let key = view(p.key, u64::from(p.rows) * u64::from(width) * 4)?;
        let value = view(p.value, key.bytes())?;
        let positions = view(p.positions, u64::from(p.rows) * u64::from(g.kv_heads) * 4)?;
        let steps = view(p.steps, u64::from(p.rows) * 16)?;
        super::mmq::aliases(
            &[gamma, tables[0], tables[1], pages, positions, steps],
            &[key, value, key_pool, value_pool, key_scale, value_scale],
            private,
            operands,
        )?;
        let norm = NormRope {
            input: key.address(),
            input_stride: g.head_dim,
            gamma: gamma.address(),
            output: key.address(),
            columns: g.head_dim,
            rotated: g.rope_dims,
            epsilon: g.eps.to_bits(),
            scaling,
            positions: positions.address(),
            mrope: 0,
            table,
        }
        .parameters();
        sink(
            norm.0
                .call_with(roles[0], [p.rows * g.kv_heads, 1, 1], [256, 1, 1], 0),
        )?;
        for r in [key, value] {
            let fwht = Fwht {
                input: r.address(),
                output: r.address(),
                rows: u64::from(p.rows) * u64::from(g.kv_heads),
                scale: 0x3d800000,
            }
            .parameters();
            sink(fwht.0.call_with(
                roles[1],
                [(p.rows * g.kv_heads).div_ceil(4), 1, 1],
                [32, 4, 1],
                0,
            ))?;
        }
        let append = KvAppend {
            key: key_pool.address(),
            value: value_pool.address(),
            key_scale: key_scale.address(),
            value_scale: value_scale.address(),
            page_table: pages.address(),
            steps: steps.address(),
            current_key: key.address(),
            current_value: value.address(),
            heads: g.kv_heads,
            dimension: g.head_dim,
            page_size: pool.page_size,
            host: HostPools::default(),
            step_stride: 4,
            current_stride: width,
        }
        .parameters();
        sink(append.0.call_with(
            roles[2],
            [g.kv_heads, g.head_dim / 64, 2 * p.rows],
            [64, 1, 1],
            0,
        ))
    }
    pub(in crate::flash) fn native_qsa_query_calls(
        &self,
        p: &QueryInput<'_>,
        roles: [u32; 2],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let (gamma, tables, scaling, table) =
            self.native_qsa_norm(p.layer, p.rows, 21, operands)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let vectors = p.rows.checked_mul(g.heads).ok_or(Error::Bounds)?;
        let n = u64::from(vectors) * u64::from(g.head_dim) * 4;
        let qg = view(p.query_gate, n * 2)?;
        let positions = view(p.positions, u64::from(vectors) * 4)?;
        let query = view(p.output, n)?;
        super::mmq::aliases(
            &[qg, positions, gamma, tables[0], tables[1]],
            &[query],
            private,
            operands,
        )?;
        let norm = NormRope {
            input: qg.address(),
            input_stride: 2 * g.head_dim,
            gamma: gamma.address(),
            output: query.address(),
            columns: g.head_dim,
            rotated: g.rope_dims,
            epsilon: g.eps.to_bits(),
            scaling,
            positions: positions.address(),
            mrope: 0,
            table,
        }
        .parameters();
        sink(norm.0.call_with(roles[0], [vectors, 1, 1], [256, 1, 1], 0))?;
        let fwht = Fwht {
            input: query.address(),
            output: query.address(),
            rows: u64::from(vectors),
            scale: 0x3d800000,
        }
        .parameters();
        sink(
            fwht.0
                .call_with(roles[1], [vectors.div_ceil(4), 1, 1], [32, 4, 1], 0),
        )
    }
}

/// The original scratch contract, in FP32 elements per query row.
/// Each chunk has one 256-value accumulator and two scalars per head.
pub(in crate::flash) fn attention_scratch_floats(
    heads: u32,
    dimension: u32,
    capacity: u32,
) -> Result<u64> {
    if heads == 0 || dimension != 256 || capacity == 0 {
        return Err(Error::Unsupported);
    }
    u64::from(capacity.div_ceil(64))
        .checked_mul(u64::from(heads))
        .and_then(|n| n.checked_mul(u64::from(dimension) + 2))
        .and_then(|n| n.checked_add(64))
        .ok_or(Error::Bounds)
}
pub(in crate::flash) struct AttentionInput<'a, 'b> {
    pub layer: u32,
    pub rows: u32,
    pub bank: &'b modelos_core::image::BankBinding<'a>,
    pub query: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub query_gate: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub steps: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub ids: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub scratch: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub attention: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub output: modelos_core::memory::state::transfer::MappedRange<'a>,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_qsa_banked_attention_calls(
        &self,
        p: &AttentionInput<'_, '_>,
        groups: super::vocabulary::BankGroups<'_, '_>,
        roles: [u32; 4],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if groups.rows() != p.rows {
            return Err(Error::Invalid);
        }
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let capacity = g.idx_top_k.checked_add(3).ok_or(Error::Bounds)?;
        let width = u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let scratch = attention_scratch_floats(g.heads, g.head_dim, capacity)?
            .checked_mul(4)
            .ok_or(Error::Bounds)?;
        for group in groups.groups() {
            self.native_qsa_attention_calls(
                &AttentionInput {
                    layer: p.layer,
                    rows: group.rows,
                    bank: group.bank,
                    query: group.slice(p.query, width)?,
                    query_gate: group.slice(p.query_gate, width * 2)?,
                    steps: group.slice(p.steps, 16)?,
                    ids: group.slice(p.ids, u64::from(capacity) * 4)?,
                    scratch: group.slice(p.scratch, scratch)?,
                    attention: group.slice(p.attention, width)?,
                    output: group.slice(p.output, width)?,
                },
                roles,
                private,
                operands,
                sink,
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_attention_calls(
        &self,
        p: &AttentionInput<'_, '_>,
        roles: [u32; 4],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        if !(1..=8).contains(&p.rows)
            || p.layer >= g.layers
            || g.attention_interval < 2
            || p.layer % g.attention_interval != g.attention_interval - 1
        {
            return Err(Error::Invalid);
        }
        // The original attention entry is compiled for HD256/G12.
        if g.head_dim != 256 || g.kv_heads.checked_mul(12) != Some(g.heads) {
            return Err(Error::Unsupported);
        }
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let s = super::state::qsa_layer(raw, p.layer / g.attention_interval)
            .map_err(|_| Error::Invalid)?
            .pool;
        if (s.kv_heads, s.head_dim) != (g.kv_heads, g.head_dim) {
            return Err(Error::Invalid);
        }
        let pool_bytes = u64::from(s.physical_slots)
            * u64::from(s.page_size)
            * u64::from(s.kv_heads)
            * u64::from(s.head_dim);
        let key = self.bank_operand(p.bank, s.key, pool_bytes)?;
        let value = self.bank_operand(p.bank, s.value, pool_bytes)?;
        let key_scale = self.bank_operand(p.bank, s.key_scale, pool_bytes / 32)?;
        let value_scale = self.bank_operand(p.bank, s.value_scale, pool_bytes / 32)?;
        let pages = self.bank_operand(p.bank, s.page_table_va, u64::from(s.logical_pages) * 4)?;
        let capacity = g.idx_top_k.checked_add(3).ok_or(Error::Bounds)?;
        let chunks = capacity.div_ceil(64);
        let stride = attention_scratch_floats(g.heads, g.head_dim, capacity)?;
        let n = u64::from(p.rows) * u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let query = view(p.query, n)?;
        let query_gate = view(p.query_gate, n * 2)?;
        let steps = view(p.steps, u64::from(p.rows) * 16)?;
        let ids = view(p.ids, u64::from(p.rows) * u64::from(capacity) * 4)?;
        let scratch_bytes = stride
            .checked_mul(u64::from(p.rows))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Bounds)?;
        let scratch = view(p.scratch, scratch_bytes)?;
        let attention = view(p.attention, n)?;
        let output = view(p.output, n)?;
        super::mmq::aliases(
            &[
                key,
                value,
                key_scale,
                value_scale,
                pages,
                query,
                query_gate,
                steps,
                ids,
            ],
            &[scratch, attention, output],
            private,
            operands,
        )?;
        let accumulators = scratch.address();
        let maxima =
            accumulators + u64::from(chunks) * u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let sums = maxima + u64::from(chunks) * u64::from(g.heads) * 4;
        let part = Chunks {
            query: query.address(),
            pools: Pools {
                storage: HostPools {
                    key_q8: key.address(),
                    value_q8: value.address(),
                    key_scale: key_scale.address(),
                    value_scale: value_scale.address(),
                    ..HostPools::default()
                },
                page_table: pages.address(),
            },
            ids: ids.address(),
            steps: steps.address(),
            kv_heads: g.kv_heads,
            page_size: s.page_size,
            scale: 0x3d800000,
            accumulators,
            maxima,
            sums,
            chunks,
            capacity,
            scratch_stride: stride,
        }
        .parameters();
        sink(
            part.0
                .call_with(roles[0], [chunks, g.kv_heads, p.rows], [256, 1, 1], 0),
        )?;
        let merge = Merge {
            accumulators,
            maxima,
            sums,
            chunks,
            steps: steps.address(),
            output: attention.address(),
            scratch_stride: stride,
        }
        .parameters();
        sink(
            merge
                .0
                .call_with(roles[1], [g.heads, p.rows, 1], [256, 1, 1], 0),
        )?;
        let vectors = p.rows.checked_mul(g.heads).ok_or(Error::Bounds)?;
        let fwht = Fwht {
            input: attention.address(),
            output: attention.address(),
            rows: u64::from(vectors),
            scale: 0x3d800000,
        }
        .parameters();
        sink(
            fwht.0
                .call_with(roles[2], [vectors.div_ceil(4), 1, 1], [32, 4, 1], 0),
        )?;
        let gate = Gate {
            attention: attention.address(),
            query_gate: query_gate.address(),
            output: output.address(),
            heads: vectors,
            dimension: g.head_dim,
        }
        .parameters();
        sink(gate.0.call_with(roles[3], [vectors, 1, 1], [256, 1, 1], 0))
    }
}

pub use super::native_mmvf::{key as index_projection_key, Projection as IndexProjection};
pub(in crate::flash) struct IndexProjectionInput<'a> {
    pub layer: u32,
    pub role: u32,
    pub rows: u32,
    pub input: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub output: modelos_core::memory::state::transfer::MappedRange<'a>,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_qsa_index_projection_calls(
        &self,
        p: &IndexProjectionInput<'_>,
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let w = self.prompt().weights();
        let g = w.geometry().map_err(|_| Error::Invalid)?;
        if g.n != 2560 {
            return Err(Error::Unsupported);
        }
        if p.layer >= g.layers
            || g.attention_interval < 2
            || p.layer % g.attention_interval != g.attention_interval - 1
        {
            return Err(Error::Invalid);
        }
        let columns = match p.role {
            23 => g.idx_dim,
            24 => g.idx_dim.checked_mul(g.idx_heads).ok_or(Error::Bounds)?,
            _ => return Err(Error::Invalid),
        };
        let weight = w.tensor(p.layer, p.role).map_err(|_| Error::Invalid)?;
        if (weight.kind, weight.ne0, weight.ne1) != (30, g.n, columns) {
            return Err(Error::Invalid);
        }
        self.native_mmvf_calls(
            &super::native_mmvf::Read {
                weight: super::linear::WeightId::Layer {
                    layer: p.layer,
                    role: p.role,
                },
                rows: p.rows,
                input: p.input,
                output: p.output,
            },
            private,
            operands,
            sink,
        )
    }
}
