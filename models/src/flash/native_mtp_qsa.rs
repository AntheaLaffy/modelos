// SPDX-License-Identifier: MIT
//! The original one-row MTP query/dense-attention sequence over its own KV.
use modelos_core::gpu::program::Launch;
use super::{
    native_qsa::{self, Chunks, Fwht, Gate, HostPools, Merge, NormRope, Pools, RopeTable, Scaling},
    program::Call,
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    image::BankBinding,
    memory::state::transfer::MappedRange,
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
pub(in crate::flash) struct Cache<'a, 'b> {
    pub rows: u32,
    pub bank: &'b BankBinding<'a>,
    pub key: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub positions: MappedRange<'a>,
    pub steps: MappedRange<'a>,
}
impl<'image> Model<'image> {
    fn mtp_norm(
        &self, tensor: u32, input: MappedRange<'_>, output: MappedRange<'_>,
        input_stride: u32, positions: MappedRange<'_>, operands: &[&Mapping],
    ) -> Result<Launch<256>> {
        let g = self.prompt().weights().geometry();
        let r = self.rotary().map_err(|_| Error::Invalid)?;
        let weight = self.prompt().weights().draft_tensor(tensor).map_err(|_| Error::Invalid)?;
        let gamma = modelos_core::image::retained_range(operands, weight.data, u64::from(g.head_dim) * 4)?;
        Ok(NormRope {
            input: input.address(), input_stride, gamma: gamma.address(), output: output.address(),
            columns: g.head_dim, rotated: g.rope_dims, epsilon: g.eps.to_bits(),
            scaling: Scaling {
                theta: r.theta_scale, frequency: r.freq_scale, corr_low: r.corr_low,
                corr_high: r.corr_high, extrapolation: r.ext_factor, magnitude: r.attn_factor,
            },
            positions: positions.address(), mrope: 0,
            table: RopeTable { cos: r.cos, sin: r.sin, max_pos: r.max_pos },
        }.parameters())
    }
    pub(in crate::flash) fn native_mtp_cache_calls(
        &self,
        registry: crate::flash::program::Registry<'_>, p: &Cache<'_, '_>, operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let options = self.prompt().weights().draft_options().ok_or(Error::Missing)?;
        let width = g.kv_heads * g.head_dim;
        let key = p.key.head(u64::from(p.rows) * u64::from(width) * 4);
        let value = p.value.head(key.bytes());
        let positions = p.positions.head(u64::from(p.rows) * u64::from(g.kv_heads) * 4);
        let steps = p.steps.head(u64::from(p.rows) * 16);
        let pool = self.state().map_err(|_| Error::Invalid)?.draft_pool();
        let bytes = [pool.physical_slots, pool.page_size, pool.kv_heads, pool.head_dim]
            .into_iter().try_fold(1u64, |v, n| v.checked_mul(u64::from(n)).ok_or(Error::Bounds))?;
        let keys = p.bank.range(pool.key, bytes).map_err(|_| Error::Invalid)?;
        let values = p.bank.range(pool.value, bytes).map_err(|_| Error::Invalid)?;
        let key_scale = p.bank.range(pool.key_scale, bytes / 32).map_err(|_| Error::Invalid)?;
        let value_scale = p.bank.range(pool.value_scale, bytes / 32).map_err(|_| Error::Invalid)?;
        let pages = p.bank.range(pool.page_table_va, u64::from(pool.logical_pages) * 4).map_err(|_| Error::Invalid)?;
        let role = |key| self.entry(registry, key);
        let norm_role = role(native_qsa::norm_rope_key(true))?;
        let fwht_role = if options.rotate_cache { Some(role(native_qsa::FWHT_KEY)?) } else { None };
        let append_role = role(native_qsa::kv_append_key(true))?;
        let norm = self.mtp_norm(super::mtp::tensor::KEY_NORM, key, key, g.head_dim, positions, operands)?;
        sink(Call::with(&norm, norm_role, [p.rows * g.kv_heads, 1, 1], [256, 1, 1], 0))?;
        if let Some(role) = fwht_role {
            for range in [key, value] {
                let fwht = Fwht {
                    input: range.address(), output: range.address(), rows: u64::from(p.rows) * u64::from(g.kv_heads), scale: 0x3d800000,
                }.parameters();
                sink(Call::with(&fwht, role, [(p.rows * g.kv_heads).div_ceil(4), 1, 1], [32, 4, 1], 0))?;
            }
        }
        let append = native_qsa::KvAppend {
            key: keys.address(), value: values.address(), key_scale: key_scale.address(), value_scale: value_scale.address(),
            page_table: pages.address(), steps: steps.address(), current_key: key.address(), current_value: value.address(),
            heads: g.kv_heads, dimension: g.head_dim, page_size: pool.page_size, host: HostPools::default(),
            step_stride: 4, current_stride: width,
        }.parameters();
        sink(Call::with(&append, append_role, [g.kv_heads, g.head_dim / 64, 2 * p.rows], [64, 1, 1], 0).state(&[(p.bank, 0, &[0, 8, 16, 24, 32])]))
    }

    pub(in crate::flash) fn native_mtp_attention_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Buffers<'_, '_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let w = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        let options = w.draft_options().ok_or(Error::Missing)?;
        let s = self.state().map_err(|_| Error::Invalid)?.draft_pool();
        let pool_bytes = u64::from(s.physical_slots)
            * u64::from(s.page_size)
            * u64::from(s.kv_heads)
            * u64::from(s.head_dim);
        let key = p.bank.range(s.key, pool_bytes).map_err(|_| Error::Invalid)?;
        let value = p.bank.range(s.value, pool_bytes).map_err(|_| Error::Invalid)?;
        let key_scale = p.bank.range(s.key_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
        let value_scale = p.bank.range(s.value_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
        let pages = p.bank.range(s.page_table_va, u64::from(s.logical_pages) * 4).map_err(|_| Error::Invalid)?;
        let n = u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let query_gate = p.query_gate.head(n * 2);
        let positions = p.positions.head(u64::from(g.heads) * 4);
        let query = p.query.head(n);
        let steps = p.steps.head(16);
        let ids = p.ids.head(u64::from(p.capacity) * 4);
        let chunks = p.capacity.div_ceil(64);
        let stride = native_qsa::attention_scratch_floats(g.heads, g.head_dim, p.capacity)?;
        let scratch = p
            .scratch
            .head(stride.checked_mul(4).ok_or(Error::Bounds)?);
        let attention = p.attention.head(n);
        let output = p.output.head(n);

        let role = |k| {
            self.entry(registry, k)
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
        let norm = self.mtp_norm(
            super::mtp::tensor::QUERY_NORM, query_gate, query, 2 * g.head_dim, positions, operands,
        )?;
        sink(Call::with(&norm, norm_role, [g.heads, 1, 1], [256, 1, 1], 0))?;
        if let Some(role) = fwht_role {
            let a = Fwht {
                input: query.address(),
                output: query.address(),
                rows: u64::from(g.heads),
                scale: 0x3d800000,
            }
            .parameters();
            sink(Call::with(&a, role, [g.heads.div_ceil(4), 1, 1], [32, 4, 1], 0))?;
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
        sink(Call::with(&a, chunk_role, [chunks, g.kv_heads, 1], [256, 1, 1], 0).state(&[(p.bank, 0, &[24, 32, 40, 48, 72])]))?;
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
        sink(Call::with(&a, merge_role, [g.heads, 1, 1], [256, 1, 1], 0))?;
        if let Some(role) = fwht_role {
            let a = Fwht {
                input: attention.address(),
                output: attention.address(),
                rows: u64::from(g.heads),
                scale: 0x3d800000,
            }
            .parameters();
            sink(Call::with(&a, role, [g.heads.div_ceil(4), 1, 1], [32, 4, 1], 0))?;
        }
        let a = Gate {
            attention: attention.address(),
            query_gate: query_gate.address(),
            output: output.address(),
            heads: g.heads,
            dimension: g.head_dim,
        }
        .parameters();
        sink(Call::with(&a, gate_role, [g.heads, 1, 1], [256, 1, 1], 0))
    }
}
#[cfg(test)]
#[path = "native_mtp_qsa_tests.rs"]
mod tests;
