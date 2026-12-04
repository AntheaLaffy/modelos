// SPDX-License-Identifier: MIT
//! Native QSA source and bank bindings over Image-declared launch frames.
//! The common Recipe supplies parameters and fixed launch geometry.
use crate::flash::program::Command;
use modelos_core::gpu::program::Launch;
use modelos_core::gpu::{Error, Result};

pub const FWHT_KEY: u32 = 31;
pub const SCORES_KEY: u32 = 253;
pub const TOPK_KEY: u32 = 254;
pub const MERGE_KEY: u32 = 252;
pub const GATE_KEY: u32 = 255;
pub const SNAPSHOT_KEY: u32 = 256;
pub fn norm_rope_key(table: bool) -> u32 {
    242 + u32::from(table)
}
pub fn index_append_key(table: bool) -> u32 {
    244 + u32::from(table)
}
pub fn kv_append_key(multiple: bool) -> u32 {
    246 + u32::from(multiple)
}
pub fn chunks_key(mode: u32) -> Result<u32> {
    Ok(match mode {
        0 => 248,
        1 => 249,
        2 => 250,
        3 => 251,
        _ => return Err(Error::Unsupported),
    })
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
        sink: &mut dyn FnMut(super::program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let ordinal = p.layer / g.attention_interval;
        let capacity = u64::from(g.index_capacity().ok_or(Error::Bounds)?);
        self.native_qsa_index_prefix(p, &groups.iter_rows().collect::<heapless::Vec<_, 8>>(),
            [roles[0], roles[1], roles[2]], operands, sink)?;
        // Every bank's complete append precedes every row's score. The original
        // ScoreRows ABI selects that row's pooled/dead state in one fixed grid.
        let state = self.state()?.qsa_layer(ordinal).running;
        let blocks = u64::from(state.pooled_rows);
        let mut addresses = [0; 21];
        addresses[2..5].copy_from_slice(&[p.query.address(), p.steps.address(), p.scores.address()]);
        let offsets: [_; 8] = core::array::from_fn(|row| [64 + row * 8, 128 + row * 8]);
        let bindings: heapless::Vec<_, 8> = (0..p.rows).map(|row|
            (groups.row(row).bank, row, 0, &offsets[row as usize][..])).collect();
        for row in 0..p.rows as usize {
            let bank = groups.row(row as u32).bank;
            addresses[5 + row] = bank.range(state.pooled, blocks * u64::from(g.idx_dim) * 4).map_err(|_| Error::Invalid)?.address();
            addresses[13 + row] = bank.range(state.dead, u64::from(g.idx_dim) * 4).map_err(|_| Error::Invalid)?.address();
        }
        let score = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_scores")?,
            &[i64::from(p.rows), blocks as i64, 1, i64::from(p.rows)], &addresses)?;
        sink(Command::Kernel { role: (roles[3], None, &bindings, &[]), parameters: score.bytes(), grid: score.grid, block: score.block, shared: score.shared })?;
        let top = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_topk")?,
            &[i64::from(p.rows), blocks as i64, capacity as i64],
            &[p.scores.address(), p.steps.address(), p.ids.address()])?;
        sink(Command::Kernel { role: (roles[4], Some(modelos_core::gpu::launch::Cluster { dimensions: [8, 1, 1] }), &[], &[]),
            parameters: top.bytes(), grid: top.grid, block: top.block, shared: top.shared })?;
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_index_prefix(
        &self,
        p: &IndexInput<'_>,
        groups: &[super::vocabulary::BankGroup<'_>],
        roles: [&crate::flash::program::Entry<'_>; 3],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Command<'_>) -> Result<()>,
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
            let copy = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_snapshot")?,
                &[(tail_bytes / 16) as i64],
                &[group.slice(p.snapshot, tail_bytes).address(), tail.address()])?;
            sink(Command::Kernel { role: (roles[0], None, &[(group.bank, group.first, 0, &[8])], &[]), parameters: copy.bytes(), grid: copy.grid, block: copy.block, shared: copy.shared })?;
            let append = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_index")?,
                &[group.rows, r.max_cells, rot.theta_scale, rot.freq_scale, rot.corr_low, rot.corr_high,
                    rot.ext_factor, rot.attn_factor, rot.max_pos].map(i64::from),
                &[group.slice(p.key, width * 4).address(), group.slice(p.steps, 16).address(), key_gamma.address(),
                    tail.address(), dead.address(), pooled.address(), block_positions.address(), cos.address(), sin.address()])?;
            sink(Command::Kernel { role: (roles[1], None, &[(group.bank, group.first, 0, &[48, 56, 64, 72])], &[]), parameters: append.bytes(), grid: append.grid, block: append.block, shared: append.shared })?;
        }
        let norm = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_norm")?,
            &[p.rows * g.idx_heads, g.idx_dim, g.idx_dim, rot.theta_scale, rot.freq_scale, rot.corr_low,
                rot.corr_high, rot.ext_factor, rot.attn_factor, rot.max_pos].map(i64::from),
            &[p.query.address(), query_gamma.address(), p.query.address(), p.positions.address(), cos.address(), sin.address()])?;
        sink(Command::Kernel { role: (roles[2], None, &[], &[]), parameters: norm.bytes(), grid: norm.grid, block: norm.block, shared: norm.shared })?;
        Ok(())
    }

}

pub(in crate::flash) struct KvInput<'a> {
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
    /// Resolve the retained normalization source before evaluating its Image frame.
    pub(in crate::flash) fn native_qsa_norm(
        &self,
        gamma: u64,
        vectors: u32,
        stride: u32,
        addresses: [u64; 3],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
    ) -> Result<Launch<256>> {
        let g = self.prompt().weights().geometry();
        let gamma = modelos_core::image::retained_range(operands, gamma, u64::from(g.head_dim) * 4)?;
        let r = self.rotary().map_err(|_| Error::Invalid)?;
        self.recipe.launch_frame(self.recipe.entry(b"qsa_norm")?,
            &[vectors, stride, g.head_dim, r.theta_scale, r.freq_scale, r.corr_low,
                r.corr_high, r.ext_factor, r.attn_factor, r.max_pos].map(i64::from),
            &[addresses[0], gamma.address(), addresses[1], addresses[2], r.cos, r.sin])
    }
    pub(in crate::flash) fn native_qsa_attention_calls<'a>(
        &self,
        pool: super::state::Q8,
        groups: impl IntoIterator<Item = super::vocabulary::BankGroup<'a>>,
        capacity: u32,
        ranges: [modelos_core::memory::state::transfer::MappedRange<'_>; 7],
        roles: [&crate::flash::program::Entry<'_>; 3],
        rotate: Option<&crate::flash::program::Entry<'_>>,
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let [query, query_gate, steps, ids, scratch_range, attention, output] = ranges;
        let g = self.prompt().weights().geometry();
        let width = u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let scratch = attention_scratch_floats(g.heads, g.head_dim, capacity)?
            .checked_mul(4)
            .ok_or(Error::Bounds)?;
        for group in groups {
            let query = group.slice(query, width);
            let query_gate = group.slice(query_gate, width * 2);
            let steps = group.slice(steps, 16);
            let ids = group.slice(ids, u64::from(capacity) * 4);
            let row_scratch = group.slice(scratch_range, scratch);
            let attention = group.slice(attention, width);
            let output = group.slice(output, width);
            let pool_bytes = u64::from(pool.physical_slots)
                * u64::from(pool.page_size)
                * u64::from(pool.kv_heads)
                * u64::from(pool.head_dim);
            let key = group.bank.range(pool.key, pool_bytes).map_err(|_| Error::Invalid)?;
            let value = group.bank.range(pool.value, pool_bytes).map_err(|_| Error::Invalid)?;
            let key_scale = group.bank.range(pool.key_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
            let value_scale = group.bank.range(pool.value_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
            let pages = group.bank.range(pool.page_table_va, u64::from(pool.logical_pages) * 4).map_err(|_| Error::Invalid)?;
            let chunks = capacity.div_ceil(64);

            let stride = scratch / 4;
            let accumulators = row_scratch.address();
            let maxima =
                accumulators + u64::from(chunks) * u64::from(g.heads) * u64::from(g.head_dim) * 4;
            let sums = maxima + u64::from(chunks) * u64::from(g.heads) * 4;
            let part = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_chunks")?,
                &[i64::from(group.rows), i64::from(pool.page_size), i64::from(chunks), i64::from(capacity), stride as i64],
                &[query.address(), key.address(), value.address(), key_scale.address(), value_scale.address(),
                    pages.address(), ids.address(), steps.address(), accumulators, maxima, sums])?;
            sink(Command::Kernel { role: (roles[0], None, &[(group.bank, group.first, 0, &[24, 32, 40, 48]), (group.bank, group.first, 1, &[72])], &[]), parameters: part.bytes(), grid: part.grid, block: part.block, shared: part.shared })?;
            let merge = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_merge")?,
                &[i64::from(group.rows), i64::from(chunks), stride as i64],
                &[accumulators, maxima, sums, steps.address(), attention.address()])?;
            sink(Command::Kernel { role: (roles[1], None, &[], &[]), parameters: merge.bytes(), grid: merge.grid, block: merge.block, shared: merge.shared })?;
            let vectors = group.rows * g.heads;
            if let Some(role) = rotate {
                let fwht = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_fwht")?,
                    &[i64::from(vectors)], &[attention.address(), attention.address()])?;
                sink(Command::Kernel { role: (role, None, &[], &[]), parameters: fwht.bytes(), grid: fwht.grid, block: fwht.block, shared: fwht.shared })?;
            }
            let gate = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_gate")?,
                &[i64::from(vectors)], &[attention.address(), query_gate.address(), output.address()])?;
            sink(Command::Kernel { role: (roles[2], None, &[], &[]), parameters: gate.bytes(), grid: gate.grid, block: gate.block, shared: gate.shared })?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_kv_calls(
        &self,
        p: &KvInput<'_>,
        pool: super::state::Q8,
        gamma: u64,
        groups: &[super::vocabulary::BankGroup<'_>],
        roles: [&crate::flash::program::Entry<'_>; 2],
        rotate: Option<&crate::flash::program::Entry<'_>>,
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let width = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Bounds)?;
        let bytes = u64::from(pool.physical_slots) * u64::from(pool.page_size) * u64::from(width);
        let norm = self.native_qsa_norm(gamma, p.rows * g.kv_heads, g.head_dim,
            [p.key.address(), p.key.address(), p.positions.address()], operands)?;
        sink(Command::Kernel { role: (roles[0], None, &[], &[]), parameters: norm.bytes(), grid: norm.grid, block: norm.block, shared: norm.shared })?;
        if let Some(role) = rotate {
            for r in [p.key, p.value] {
                let fwht = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_fwht")?,
                    &[i64::from(p.rows * g.kv_heads)], &[r.address(), r.address()])?;
                sink(Command::Kernel { role: (role, None, &[], &[]), parameters: fwht.bytes(), grid: fwht.grid, block: fwht.block, shared: fwht.shared })?;
            }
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

            let append = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_kv")?,
                &[i64::from(group.rows), i64::from(pool.page_size)],
                &[key_pool.address(), value_pool.address(), key_scale.address(), value_scale.address(),
                    pages.address(), group.slice(p.steps, 16).address(),
                    group.slice(p.key, u64::from(width) * 4).address(), group.slice(p.value, u64::from(width) * 4).address()])?;
            sink(Command::Kernel { role: (roles[1], None, &[(group.bank, group.first, 0, &[0, 8, 16, 24]), (group.bank, group.first, 1, &[32])], &[]), parameters: append.bytes(), grid: append.grid, block: append.block, shared: append.shared })?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_qsa_query_calls(
        &self,
        p: &QueryInput<'_>,
        roles: [&crate::flash::program::Entry<'_>; 2],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let gamma = self.prompt().weights().tensor(p.layer, 21).map_err(|_| Error::Invalid)?.data;
        let g = self.prompt().weights().geometry();
        let vectors = p.rows.checked_mul(g.heads).ok_or(Error::Bounds)?;
        let n = u64::from(vectors) * u64::from(g.head_dim) * 4;
        let qg = p.query_gate.head(n * 2);
        let positions = p.positions.head(u64::from(vectors) * 4);
        let query = p.output.head(n);

        let norm = self.native_qsa_norm(gamma, vectors, 2 * g.head_dim,
            [qg.address(), query.address(), positions.address()], operands)?;
        sink(Command::Kernel { role: (roles[0], None, &[], &[]), parameters: norm.bytes(), grid: norm.grid, block: norm.block, shared: norm.shared })?;
        let fwht = self.recipe.launch_frame::<256>(self.recipe.entry(b"qsa_fwht")?,
            &[i64::from(vectors)], &[query.address(), query.address()])?;
        sink(Command::Kernel { role: (roles[1], None, &[], &[]), parameters: fwht.bytes(), grid: fwht.grid, block: fwht.block, shared: fwht.shared })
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
