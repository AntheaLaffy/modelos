// SPDX-License-Identifier: MIT
//! The original one-row MTP query/dense-attention sequence over its own KV.
use super::{
    native_qsa::{self, Fwht, NormRope, RopeTable, Scaling},
    program::Command,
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
impl<'image> Model<'image> {
    pub(in crate::flash) fn native_mtp_attention_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Buffers<'_, '_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let w = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        let options = w.draft_options().ok_or(Error::Missing)?;
        let s = self.state().map_err(|_| Error::Invalid)?.draft_pool();
        let n = u64::from(g.heads) * u64::from(g.head_dim) * 4;
        let query_gate = p.query_gate.head(n * 2);
        let positions = p.positions.head(u64::from(g.heads) * 4);
        let query = p.query.head(n);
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
        let r = self.rotary().map_err(|_| Error::Invalid)?;
        let weight = w.draft_tensor(super::mtp::tensor::QUERY_NORM).map_err(|_| Error::Invalid)?;
        let gamma = modelos_core::image::retained_range(operands, weight.data, u64::from(g.head_dim) * 4)?;
        let norm = NormRope {
            input: query_gate.address(), input_stride: 2 * g.head_dim,
            gamma: gamma.address(), output: query.address(),
            columns: g.head_dim, rotated: g.rope_dims, epsilon: g.eps.to_bits(),
            scaling: Scaling {
                theta: r.theta_scale, frequency: r.freq_scale, corr_low: r.corr_low,
                corr_high: r.corr_high, extrapolation: r.ext_factor, magnitude: r.attn_factor,
            },
            positions: positions.address(), mrope: 0,
            table: RopeTable { cos: r.cos, sin: r.sin, max_pos: r.max_pos },
        }.parameters();
        sink(Command::Kernel { role: (norm_role, None, &[], &[]), parameters: norm.bytes(), grid: [g.heads, 1, 1], block: [256, 1, 1], shared: 0 })?;
        if let Some(role) = fwht_role {
            let a = Fwht {
                input: query.address(),
                output: query.address(),
                rows: u64::from(g.heads),
                scale: 0x3d800000,
            }
            .parameters();
            sink(Command::Kernel { role: (role, None, &[], &[]), parameters: a.bytes(), grid: [g.heads.div_ceil(4), 1, 1], block: [32, 4, 1], shared: 0 })?;
        }
        self.native_qsa_attention_calls(
            s, [super::vocabulary::BankGroup { bank: p.bank, first: 0, rows: 1 }], p.capacity,
            [query, query_gate, p.steps, p.ids, p.scratch, p.attention, p.output],
            [chunk_role, merge_role, gate_role], fwht_role, sink,
        )
    }
}
#[cfg(test)]
#[path = "native_mtp_qsa_tests.rs"]
mod tests;
