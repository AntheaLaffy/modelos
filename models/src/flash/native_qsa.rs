// SPDX-License-Identifier: MIT
//! Original native QSA kernel argument data. Mapping ownership, state
//! versions and launch geometry are supplied by the retained graph operands.
use crate::flash::program::Call;
use modelos_core::gpu::program::{Launch, Recipe};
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

/// Original float4 copy, used before the first speculative index append.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Snapshot {
    pub output: u64,
    pub input: u64,
    pub vectors: u64,
}
impl Snapshot {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.output), (8, self.input), (8, self.vectors)])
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.input), (4, (self.input_stride) as u64), (8, self.gamma),
            (8, self.output), (4, (self.columns) as u64), (4, (self.rotated) as u64),
            (4, (self.epsilon) as u64), (4, (self.scaling.theta) as u64), (4, (self.scaling.frequency) as u64),
            (4, (self.scaling.corr_low) as u64), (4, (self.scaling.corr_high) as u64), (4, (self.scaling.extrapolation) as u64),
            (4, (self.scaling.magnitude) as u64), (8, self.positions), (8, self.mrope),
            (8, self.table.cos), (8, self.table.sin), (4, (self.table.max_pos) as u64),
            (4, (0) as u64),
        ])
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.input), (8, self.positions), (4, (self.position_stride) as u64),
            (4, (self.steps) as u64), (4, (self.first) as u64), (8, self.gamma),
            (4, (self.epsilon) as u64), (8, self.tail), (8, self.dead),
            (8, self.pooled), (8, self.block_positions), (4, (self.max_cells) as u64),
            (4, (self.scaling.theta) as u64), (4, (self.scaling.frequency) as u64), (4, (self.scaling.corr_low) as u64),
            (4, (self.scaling.corr_high) as u64), (4, (self.scaling.extrapolation) as u64), (4, (self.scaling.magnitude) as u64),
            (8, self.mrope), (8, self.table.cos), (8, self.table.sin),
            (4, (self.table.max_pos) as u64), (4, (0) as u64),
        ])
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments([
            (8, self.pooled), (8, self.dead), (8, self.query), (8, self.steps),
            (4, u64::from(self.rows)), (8, self.max_blocks), (8, self.output),
            (1, u64::from(self.early_exit)),
        ].into_iter()
            .chain(self.slots.pooled.into_iter().chain(self.slots.dead).map(|v| (8, v)))
            .chain([(4, u64::from(self.slots.count as u32)), (4, 0)]))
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.scores), (8, self.steps), (8, self.max_blocks), (8, self.capacity), (8, self.output),
        ])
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Pools {
    pub storage: HostPools,
    pub page_table: u64,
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.key), (8, self.value), (8, self.key_scale),
            (8, self.value_scale), (8, self.page_table), (8, self.steps),
            (8, self.current_key), (8, self.current_value), (4, (self.heads) as u64),
            (4, (self.dimension) as u64), (4, (self.page_size) as u64), (8, self.host.key_f16),
            (8, self.host.value_f16), (8, self.host.key_q8), (8, self.host.value_q8),
            (8, self.host.key_scale), (8, self.host.value_scale), (8, self.host.key_q4),
            (8, self.host.value_q4), (4, (self.step_stride) as u64), (4, (self.current_stride) as u64),
        ])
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.query), (8, self.pools.storage.key_f16), (8, self.pools.storage.value_f16),
            (8, self.pools.storage.key_q8), (8, self.pools.storage.value_q8), (8, self.pools.storage.key_scale),
            (8, self.pools.storage.value_scale), (8, self.pools.storage.key_q4), (8, self.pools.storage.value_q4),
            (8, self.pools.page_table), (8, self.ids), (8, self.steps),
            (4, (self.kv_heads) as u64), (4, (self.page_size) as u64), (4, (self.scale) as u64),
            (8, self.accumulators), (8, self.maxima), (8, self.sums),
            (4, (self.chunks) as u64), (4, (self.capacity) as u64), (8, self.scratch_stride),
        ])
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.accumulators), (8, self.maxima), (8, self.sums), (4, (self.chunks) as u64),
            (8, self.steps), (8, self.output), (8, self.scratch_stride),
        ])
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.attention), (8, self.query_gate), (8, self.output), (4, (self.heads) as u64),
            (4, (self.dimension) as u64),
        ])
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
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.input), (8, self.output), (8, self.rows), (4, (self.scale) as u64)])
    }
}

#[cfg(test)]
#[path = "native_qsa_tests.rs"]
mod tests;

/// Retained index products for the Step's rows. Raw keys and pre-append tail
/// snapshot stay owned until Commit restores/re-appends the accepted prefix.
/// Query normalization is in place, as in the original verifier.
pub(in crate::flash) struct IndexInput<'a> {
    pub layer: u32,
    pub rows: u32,
    pub key: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub query: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub steps: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub positions: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub snapshot: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub scores: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub ids: modelos_core::memory::state::transfer::MappedRange<'a>,
}
impl super::Model<'_> {
    /// The original per-slot index recipe, retaining each group's first tail
    /// snapshot separately until that bank's accepted-prefix Commit.
    pub(in crate::flash) fn native_qsa_banked_index_calls(
        &self,
        p: &IndexInput<'_>,
        groups: super::vocabulary::BankGroups<'_, '_>,
        roles: [&crate::flash::program::Entry<'_>; 5],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let ordinal = p.layer / g.attention_interval;
        let capacity = u64::from(g.index_capacity().ok_or(Error::Bounds)?);
        self.native_qsa_index_prefix(p, &groups.iter_rows().collect::<heapless::Vec<_, 8>>(),
            [roles[0], roles[1], roles[2]], operands, sink)?;
        // Every bank's complete append precedes every row's score. The original
        // ScoreRows ABI selects that row's pooled/dead state in one fixed grid.
        use super::program::{RowPatch, RowValue::State};
        let state = self.state()?.qsa_layer(ordinal).running;
        let blocks = u64::from(state.pooled_rows);
        let mut slots = ScoreRows { count: p.rows as i32, ..ScoreRows::default() };
        let mut patches = [RowPatch { offset: 0, row: 0, value: State, scale: 1 }; 16];
        for row in 0..p.rows as usize {
            let bank = groups.row(row as u32).bank;
            slots.pooled[row] = bank.range(state.pooled, blocks * u64::from(g.idx_dim) * 4).map_err(|_| Error::Invalid)?.address();
            slots.dead[row] = bank.range(state.dead, u64::from(g.idx_dim) * 4).map_err(|_| Error::Invalid)?.address();
            for (i, offset) in [64 + row * 8, 128 + row * 8].into_iter().enumerate() {
                patches[2 * row + i] = RowPatch { offset, row: row as u32, value: State, scale: 1 };
            }
        }
        let score = Scores {
            query: p.query.address(), steps: p.steps.address(), rows: p.rows,
            max_blocks: blocks, output: p.scores.address(), early_exit: true, slots,
            ..Scores::default()
        }.parameters();
        sink(Call::with(&score, roles[3], [256, 1, 1], [256, 1, 1], 0).patch(&patches[..2 * p.rows as usize]))?;
        let top = TopK { scores: p.scores.address(), steps: p.steps.address(), max_blocks: blocks,
            capacity, output: p.ids.address() }.parameters();
        let mut call = Call::with(&top, roles[4], [8, p.rows, 1], [1024, 1, 1], 0);
        call.shared = u32::try_from(blocks.div_ceil(8) * 4).map_err(|_| Error::Bounds)?;
        call.cluster = Some(modelos_core::gpu::launch::Cluster { dimensions: [8, 1, 1] });
        sink(call)?;
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_index_prefix(
        &self,
        p: &IndexInput<'_>,
        groups: &[super::vocabulary::BankGroup<'_>],
        roles: [&crate::flash::program::Entry<'_>; 3],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        // These are the dimensions compiled into the original native indexer.
        let state = self.state().map_err(|_| Error::Invalid)?.qsa_layer(p.layer / g.attention_interval);
        let r = state.running;
        let width = u64::from(g.idx_dim);
        let blocks = u64::from(r.pooled_rows);
        let tail_bytes = u64::from(state.index_block - 1) * width * 4;
        let gamma = |role| {
            let w = weights.tensor(p.layer, role).map_err(|_| Error::Invalid)?;
            modelos_core::image::retained_range(operands, w.data, width * 4)
        };
        let key_gamma = gamma(25)?;
        let query_gamma = gamma(26)?;
        let rot = self.rotary().map_err(|_| Error::Invalid)?;
        // This slice is the text verifier. mRoPE's separate position table is
        // not interchangeable with the cos/sin lookup tables.
        let table_bytes = u64::from(rot.max_pos) * u64::from(g.rope_dims / 2) * 4;
        let cos = modelos_core::image::retained_range(operands, rot.cos, table_bytes)?;
        let sin = modelos_core::image::retained_range(operands, rot.sin, table_bytes)?;
        // In-place state and query are listed once as writes. Every operand
        // must still belong to a retained Mapping and exclude recorder storage.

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
        for group in groups {
            let tail = group
                .bank
                .range(r.tail, tail_bytes)
                .map_err(|_| Error::Invalid)?;
            let dead = group
                .bank
                .range(r.dead, width * 4)
                .map_err(|_| Error::Invalid)?;
            let pooled = group
                .bank
                .range(r.pooled, blocks * width * 4)
                .map_err(|_| Error::Invalid)?;
            let block_positions = group
                .bank
                .range(r.block_position, 4)
                .map_err(|_| Error::Invalid)?;
            let copy = Snapshot {
                output: group.slice(p.snapshot, tail_bytes).address(),
                input: tail.address(),
                vectors: tail_bytes / 16,
            }
            .parameters();
            sink(
                Call::with(&copy,
                    roles[0],
                    [(tail_bytes / 16).div_ceil(256).min(64) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                )
                .state(group.bank, &[8])
                .row(group.first),
            )?;
            let append = IndexAppend {
                input: group.slice(p.key, width * 4).address(),
                positions: group.slice(p.steps, 16).address(),
                position_stride: 4,
                steps: group.rows,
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
            sink(
                Call::with(&append, roles[1], [1, 1, 1], [256, 1, 1], 0)
                    .state(group.bank, &[48, 56, 64, 72])
                    .row(group.first),
            )?;
        }
        let norm = NormRope {
            input: p.query.address(),
            input_stride: g.idx_dim,
            gamma: query_gamma.address(),
            output: p.query.address(),
            columns: g.idx_dim,
            rotated: g.rope_dims,
            epsilon: g.eps.to_bits(),
            scaling,
            positions: p.positions.address(),
            mrope: 0,
            table,
        }
        .parameters();
        sink(
            Call::with(&norm, roles[2], [p.rows * g.idx_heads, 1, 1], [256, 1, 1], 0),
        )?;
        Ok(())
    }

}

pub(in crate::flash) struct KvInput<'a> {
    pub layer: u32,
    pub rows: u32,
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
    /// Retained typed gamma and rotary inputs for the original text RoPE ABI.
    fn native_qsa_norm<'a>(
        &self,
        layer: u32,
        role: u32,
        operands: &'a [&'a modelos_core::gpu::page_tables::Mapping],
    ) -> Result<(
        modelos_core::memory::state::transfer::MappedRange<'a>,
        Scaling,
        RopeTable,
    )> {
        let w = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        let gamma = w.tensor(layer, role).map_err(|_| Error::Invalid)?;
        let gamma = modelos_core::image::retained_range(operands, gamma.data, u64::from(g.head_dim) * 4)?;
        let r = self.rotary().map_err(|_| Error::Invalid)?;

        Ok((
            gamma,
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
        p: &KvInput<'_>,
        groups: &[super::vocabulary::BankGroup<'_>],
        roles: [&crate::flash::program::Entry<'_>; 3],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let (gamma, scaling, table) = self.native_qsa_norm(p.layer, 22, operands)?;
        let g = self.prompt().weights().geometry();
        let state = self.state().map_err(|_| Error::Invalid)?.qsa_layer(p.layer / g.attention_interval);
        let pool = state.pool;
        let width = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Bounds)?;
        let bytes = u64::from(pool.physical_slots) * u64::from(pool.page_size) * u64::from(width);
        let norm = NormRope {
            input: p.key.address(),
            input_stride: g.head_dim,
            gamma: gamma.address(),
            output: p.key.address(),
            columns: g.head_dim,
            rotated: g.rope_dims,
            epsilon: g.eps.to_bits(),
            scaling,
            positions: p.positions.address(),
            mrope: 0,
            table,
        }
        .parameters();
        sink(
            Call::with(&norm, roles[0], [p.rows * g.kv_heads, 1, 1], [256, 1, 1], 0),
        )?;
        for r in [p.key, p.value] {
            let fwht = Fwht {
                input: r.address(),
                output: r.address(),
                rows: u64::from(p.rows) * u64::from(g.kv_heads),
                scale: 0x3d800000,
            }
            .parameters();
            sink(Call::with(&fwht,
                roles[1],
                [(p.rows * g.kv_heads).div_ceil(4), 1, 1],
                [32, 4, 1],
                0,
            ))?;
        }
        for group in groups {
            let key_pool = group
                .bank
                .range(pool.key, bytes)
                .map_err(|_| Error::Invalid)?;
            let value_pool = group
                .bank
                .range(pool.value, bytes)
                .map_err(|_| Error::Invalid)?;
            let key_scale = group
                .bank
                .range(pool.key_scale, bytes / 32)
                .map_err(|_| Error::Invalid)?;
            let value_scale = group
                .bank
                .range(pool.value_scale, bytes / 32)
                .map_err(|_| Error::Invalid)?;
            let pages = group
                .bank
                .range(pool.page_table_va, u64::from(pool.logical_pages) * 4)
                .map_err(|_| Error::Invalid)?;

            let append = KvAppend {
                key: key_pool.address(),
                value: value_pool.address(),
                key_scale: key_scale.address(),
                value_scale: value_scale.address(),
                page_table: pages.address(),
                steps: group.slice(p.steps, 16).address(),
                current_key: group.slice(p.key, u64::from(width) * 4).address(),
                current_value: group.slice(p.value, u64::from(width) * 4).address(),
                heads: g.kv_heads,
                dimension: g.head_dim,
                page_size: pool.page_size,
                host: HostPools::default(),
                step_stride: 4,
                current_stride: width,
            }
            .parameters();
            sink(
                Call::with(&append,
                        roles[2],
                        [g.kv_heads, g.head_dim / 64, 2 * group.rows],
                        [64, 1, 1],
                        0,
                    )
                    .state(group.bank, &[0, 8, 16, 24, 32])
                    .row(group.first),
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_query_calls(
        &self,
        p: &QueryInput<'_>,
        roles: [&crate::flash::program::Entry<'_>; 2],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let (gamma, scaling, table) = self.native_qsa_norm(p.layer, 21, operands)?;
        let g = self.prompt().weights().geometry();
        let vectors = p.rows.checked_mul(g.heads).ok_or(Error::Bounds)?;
        let n = u64::from(vectors) * u64::from(g.head_dim) * 4;
        let qg = p.query_gate.head(n * 2);
        let positions = p.positions.head(u64::from(vectors) * 4);
        let query = p.output.head(n);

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
        sink(Call::with(&norm, roles[0], [vectors, 1, 1], [256, 1, 1], 0))?;
        let fwht = Fwht {
            input: query.address(),
            output: query.address(),
            rows: u64::from(vectors),
            scale: 0x3d800000,
        }
        .parameters();
        sink(
            Call::with(&fwht, roles[1], [vectors.div_ceil(4), 1, 1], [32, 4, 1], 0),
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
        roles: [&crate::flash::program::Entry<'_>; 4],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let capacity = g.index_capacity().ok_or(Error::Bounds)?;
        let width = u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let scratch = attention_scratch_floats(g.heads, g.head_dim, capacity)?
            .checked_mul(4)
            .ok_or(Error::Bounds)?;
        for group in groups.iter_rows() {
            let p = AttentionInput {
                layer: p.layer,
                rows: group.rows,
                bank: group.bank,
                query: group.slice(p.query, width),
                query_gate: group.slice(p.query_gate, width * 2),
                steps: group.slice(p.steps, 16),
                ids: group.slice(p.ids, u64::from(capacity) * 4),
                scratch: group.slice(p.scratch, scratch),
                attention: group.slice(p.attention, width),
                output: group.slice(p.output, width),
            };
            // The original attention entry is compiled for HD256/G12.
            let raw = self.state().map_err(|_| Error::Invalid)?;
            let s = raw.qsa_layer(p.layer / g.attention_interval)
                .pool;
            let pool_bytes = u64::from(s.physical_slots)
                * u64::from(s.page_size)
                * u64::from(s.kv_heads)
                * u64::from(s.head_dim);
            let key = p.bank.range(s.key, pool_bytes).map_err(|_| Error::Invalid)?;
            let value = p.bank.range(s.value, pool_bytes).map_err(|_| Error::Invalid)?;
            let key_scale = p.bank.range(s.key_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
            let value_scale = p.bank.range(s.value_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
            let pages = p.bank.range(s.page_table_va, u64::from(s.logical_pages) * 4).map_err(|_| Error::Invalid)?;
            let chunks = capacity.div_ceil(64);

            let stride = scratch / 4;
            let accumulators = p.scratch.address();
            let maxima =
                accumulators + u64::from(chunks) * u64::from(g.heads) * u64::from(g.head_dim) * 4;
            let sums = maxima + u64::from(chunks) * u64::from(g.heads) * 4;
            let part = Chunks {
                query: p.query.address(),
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
                ids: p.ids.address(),
                steps: p.steps.address(),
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
                Call::with(&part, roles[0], [chunks, g.kv_heads, p.rows], [256, 1, 1], 0).state(p.bank, &[24, 32, 40, 48, 72]).row(group.first),
            )?;
            let merge = Merge {
                accumulators,
                maxima,
                sums,
                chunks,
                steps: p.steps.address(),
                output: p.attention.address(),
                scratch_stride: stride,
            }
            .parameters();
            sink(
                Call::with(&merge, roles[1], [g.heads, p.rows, 1], [256, 1, 1], 0),
            )?;
            let vectors = p.rows.checked_mul(g.heads).ok_or(Error::Bounds)?;
            let fwht = Fwht {
                input: p.attention.address(),
                output: p.attention.address(),
                rows: u64::from(vectors),
                scale: 0x3d800000,
            }
            .parameters();
            sink(
                Call::with(&fwht, roles[2], [vectors.div_ceil(4), 1, 1], [32, 4, 1], 0),
            )?;
            let gate = Gate {
                attention: p.attention.address(),
                query_gate: p.query_gate.address(),
                output: p.output.address(),
                heads: vectors,
                dimension: g.head_dim,
            }
            .parameters();
            sink(Call::with(&gate, roles[3], [vectors, 1, 1], [256, 1, 1], 0))?;
        }
        Ok(())
    }

}
