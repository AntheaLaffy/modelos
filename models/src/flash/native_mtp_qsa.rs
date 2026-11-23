// SPDX-License-Identifier: MIT
//! The original one-row MTP query/dense-attention sequence over its own KV.
use super::{
    native_qsa::{self, Chunks, Fwht, Gate, HostPools, Merge, NormRope, Pools, RopeTable, Scaling},
    program::{self, Call, Program, Registry},
    Model,
};
use modelos_core::{
    gpu::{execution::Key, page_tables::Mapping, program::Storage, Error, Result},
    image::{BankBinding, Part},
    memory::state::transfer::MappedRange,
    Work,
};

/// MtpDrafter::record_rest runs one query. The owner publishes the original
/// step and identity/window ID row, after its accepted/catch-up KV writes.
/// `capacity` is that ID row's original capacity in cells, not sparse top-k
/// or the number of KV pages. All mappings remain retained through the Step.
#[derive(Clone, Copy)]
pub struct Buffers<'a, 'b> {
    pub capacity: u32,
    pub bank: &'b BankBinding<'a>,
    pub query_gate: MappedRange<'a>,
    pub positions: MappedRange<'a>,
    pub query: MappedRange<'a>,
    pub steps: MappedRange<'a>,
    pub ids: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
    pub attention: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
impl<'image> Model<'image> {
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_mtp_attention<'a>(
        &'a self,
        p: &Buffers<'a, '_>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if self.validate_work(batch)? != 1 {
            return Err(Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.native_mtp_attention_calls(p, &private, operands, sink)
        })
    }

    pub(in crate::flash) fn native_mtp_attention_calls(
        &self,
        p: &Buffers<'_, '_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let w = self.prompt().weights();
        let g = w.geometry().map_err(|_| Error::Invalid)?;
        let options = w.draft_options().ok_or(Error::Missing)?;
        if (g.head_dim, g.rope_dims) != (256, 64) || g.kv_heads.checked_mul(12) != Some(g.heads) {
            return Err(Error::Unsupported);
        }
        if p.capacity == 0 || p.capacity > i32::MAX as u32 {
            return Err(Error::Invalid);
        }
        let r = w.state().map_err(|_| Error::Invalid)?.rotary;
        if r.mrope != 0 || r.cos == 0 || r.sin == 0 || r.max_pos == 0 {
            return Err(Error::Unsupported);
        }
        let gamma = w
            .draft_tensor(super::mtp::tensor::QUERY_NORM)
            .map_err(|_| Error::Invalid)?;
        let gamma = program::locate(operands, gamma.data, u64::from(g.head_dim) * 4)?;
        let table_bytes = u64::from(r.max_pos) * u64::from(g.rope_dims / 2) * 4;
        let cos = program::locate(operands, r.cos, table_bytes)?;
        let sin = program::locate(operands, r.sin, table_bytes)?;
        let raw = self
            .image()
            .part(Part::State)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let s = super::state::draft_pool(raw).map_err(|_| Error::Invalid)?;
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
        let view = super::mtp::view;
        let n = u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let query_gate = view(p.query_gate, n * 2)?;
        let positions = view(p.positions, u64::from(g.heads) * 4)?;
        let query = view(p.query, n)?;
        let steps = view(p.steps, 16)?;
        let ids = view(p.ids, u64::from(p.capacity) * 4)?;
        let chunks = p.capacity.div_ceil(64);
        let stride = native_qsa::attention_scratch_floats(g.heads, g.head_dim, p.capacity)?;
        let scratch = view(p.scratch, stride.checked_mul(4).ok_or(Error::Bounds)?)?;
        let attention = view(p.attention, n)?;
        let output = view(p.output, n)?;
        super::mmq::aliases(
            &[
                gamma,
                cos,
                sin,
                key,
                value,
                key_scale,
                value_scale,
                pages,
                query_gate,
                positions,
                steps,
                ids,
            ],
            &[query, scratch, attention, output],
            private,
            operands,
        )?;
        let role = |k| {
            self.prompt()
                .kernel_role(k)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)
        };
        // Every entry is resolved before any descriptor is emitted.
        let norm_role = role(native_qsa::norm_rope_key(true))?;
        let chunk_role = role(native_qsa::chunks_key(1)?)?;
        let merge_role = role(native_qsa::MERGE_KEY)?;
        let gate_role = role(native_qsa::GATE_KEY)?;
        let fwht_role = if options.rotate_cache {
            Some(role(native_qsa::FWHT_KEY)?)
        } else {
            None
        };
        let norm = NormRope {
            input: query_gate.address(),
            input_stride: 2 * g.head_dim,
            gamma: gamma.address(),
            output: query.address(),
            columns: g.head_dim,
            rotated: g.rope_dims,
            epsilon: g.eps.to_bits(),
            scaling: Scaling {
                theta: r.theta_scale,
                frequency: r.freq_scale,
                corr_low: r.corr_low,
                corr_high: r.corr_high,
                extrapolation: r.ext_factor,
                magnitude: r.attn_factor,
            },
            positions: positions.address(),
            mrope: 0,
            table: RopeTable {
                cos: r.cos,
                sin: r.sin,
                max_pos: r.max_pos,
            },
        }
        .parameters();
        sink(norm.call_with(norm_role, [g.heads, 1, 1], [256, 1, 1], 0))?;
        if let Some(role) = fwht_role {
            let a = Fwht {
                input: query.address(),
                output: query.address(),
                rows: u64::from(g.heads),
                scale: 0x3d800000,
            }
            .parameters();
            sink(a.call_with(role, [g.heads.div_ceil(4), 1, 1], [32, 4, 1], 0))?;
        }
        let accumulators = scratch.address();
        let maxima =
            accumulators + u64::from(chunks) * u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let sums = maxima + u64::from(chunks) * u64::from(g.heads) * 4;
        let a = Chunks {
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
            capacity: p.capacity,
            scratch_stride: stride,
        }
        .parameters();
        sink(a.call_with(chunk_role, [chunks, g.kv_heads, 1], [256, 1, 1], 0))?;
        let a = Merge {
            accumulators,
            maxima,
            sums,
            chunks,
            steps: steps.address(),
            output: attention.address(),
            scratch_stride: stride,
        }
        .parameters();
        sink(a.call_with(merge_role, [g.heads, 1, 1], [256, 1, 1], 0))?;
        if let Some(role) = fwht_role {
            let a = Fwht {
                input: attention.address(),
                output: attention.address(),
                rows: u64::from(g.heads),
                scale: 0x3d800000,
            }
            .parameters();
            sink(a.call_with(role, [g.heads.div_ceil(4), 1, 1], [32, 4, 1], 0))?;
        }
        let a = Gate {
            attention: attention.address(),
            query_gate: query_gate.address(),
            output: output.address(),
            heads: g.heads,
            dimension: g.head_dim,
        }
        .parameters();
        sink(a.call_with(gate_role, [g.heads, 1, 1], [256, 1, 1], 0))
    }
}
#[cfg(test)]
#[path = "native_mtp_qsa_tests.rs"]
mod tests;
