// SPDX-License-Identifier: MIT
//! Original per-row PLE history chain over caller-retained mapped operands.
use super::*;
use crate::flash::{
    linear::WeightId,
    native_mmvf,
    program::{self, Call, Program, Registry},
    Model,
};
use modelos_core::{
    gpu::{execution::Key, page_tables::Mapping, program::Storage, Error, Result},
    image::BankBinding,
    memory::state::transfer::MappedRange,
    Work,
};

#[derive(Clone, Copy)]
pub struct Buffers<'a, 'b> {
    pub rows: u32,
    pub bank: &'b BankBinding<'a>,
    /// Lookup and its input copy must precede the original projections.
    pub input: MappedRange<'a>,
    /// Layer 0's residual write precedes this chain; exact in-place result.
    pub residual: MappedRange<'a>,
    pub key: MappedRange<'a>,
    pub value: MappedRange<'a>,
    /// One row's scratch, reused only after its ordered consumers finish.
    pub key_norm: MappedRange<'a>,
    /// Original query/normalized exact alias: query norm, then gated norm.
    pub normalized: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub gated: MappedRange<'a>,
    pub conv: MappedRange<'a>,
    /// One post-advance history per row; retained through state Commit.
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
impl<'image> Model<'image> {
    pub(in crate::flash) fn native_ple_banked_calls(
        &self,
        p: &Buffers<'_, '_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if groups.rows() != p.rows {
            return Err(Error::Invalid);
        }
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let n = u64::from(g.n) * 4;
        let d = n * u64::from(g.hc);
        let (_, history) =
            crate::flash::state::ple_history(self.state().map_err(|_| Error::Invalid)?)
                .map_err(|_| Error::Invalid)?;
        // Original PLE history is per slot; its one-row scratch is reused only
        // after the preceding group's ordered consumers have completed.
        for group in groups.groups() {
            self.native_ple_calls(
                &Buffers {
                    rows: group.rows,
                    bank: group.bank,
                    input: group.slice(p.input, n)?,
                    residual: group.slice(p.residual, d)?,
                    key: group.slice(p.key, d)?,
                    value: group.slice(p.value, n)?,
                    snapshots: group.slice(p.snapshots, history)?,
                    ..*p
                },
                private,
                operands,
                sink,
            )?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_ple<'a>(
        &'a self,
        p: &Buffers<'a, '_>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if self.validate_work(batch)? != p.rows {
            return Err(Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.native_ple_calls(p, &private, operands, sink)
        })
    }
    pub(in crate::flash) fn native_ple_calls(
        &self,
        p: &Buffers<'_, '_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let projection_key = native_mmvf::key(p.rows)?;
        let w = self.prompt().weights();
        let g = w.geometry().map_err(|_| Error::Invalid)?;
        if (g.n, g.hc) != (2560, 4) || g.layers < 2 {
            return Err(Error::Unsupported);
        }
        let n = u64::from(g.n);
        let d = n * u64::from(g.hc);
        let rows = u64::from(p.rows);
        let tensor = |role, columns, kind| {
            let t = w.tensor(1, role).map_err(|_| Error::Invalid)?;
            if (u64::from(t.ne0), u64::from(t.ne1.max(1)), t.kind) != (n, columns, kind) {
                return Err(Error::Invalid);
            }
            program::locate(operands, t.data, n * columns * 2)
        };
        let key_weight = tensor(32, d, 30)?;
        let value_weight = tensor(33, n, 30)?;
        let norm = |role| {
            let t = w.tensor(1, role).map_err(|_| Error::Invalid)?;
            if (u64::from(t.ne0), t.ne1.max(1), t.kind) != (d, 1, 0) {
                return Err(Error::Invalid);
            }
            program::locate(operands, t.data, d * 4)
        };
        let norms = [norm(34)?, norm(35)?, norm(36)?];
        let conv_weight = program::locate(
            operands,
            w.state().map_err(|_| Error::Invalid)?.ple_conv,
            d * 4 * 2,
        )?;
        let schema = self.state().map_err(|_| Error::Invalid)?;
        let (canonical, history_bytes) =
            crate::flash::state::ple_history(schema).map_err(|_| Error::Invalid)?;
        if history_bytes != 9 * d * 4 {
            return Err(Error::Unsupported);
        }
        let history = self.bank_operand(p.bank, canonical, history_bytes)?;
        let input = view(p.input, 0, rows * n * 4)?;
        let residual = view(p.residual, 0, rows * d * 4)?;
        let key = view(p.key, 0, rows * d * 4)?;
        let value = view(p.value, 0, rows * n * 4)?;
        let key_norm = view(p.key_norm, 0, d * 4)?;
        let normalized = view(p.normalized, 0, d * 4)?;
        let gate = view(p.gate, 0, u64::from(g.hc) * 4)?;
        let gated = view(p.gated, 0, d * 4)?;
        let conv = view(p.conv, 0, d * 4)?;
        let snapshots = view(p.snapshots, 0, rows * history_bytes)?;
        let reads = [
            input,
            key_weight,
            value_weight,
            norms[0],
            norms[1],
            norms[2],
            conv_weight,
        ];
        let writes = [
            history, residual, key, value, key_norm, normalized, gate, gated, conv, snapshots,
        ];
        if input.address() & 7 != 0 || reads.iter().chain(&writes).any(|r| r.address() & 3 != 0) {
            return Err(Error::Invalid);
        }
        // State and residual are in-place writes. The one normalized scratch
        // appears once; the original chain first writes query, then gated norm.
        crate::flash::mmq::aliases(&reads, &writes, private, operands)?;
        let role = |key| {
            self.prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)
        };
        let roles = [
            role(NORM_KEY)?,
            role(GATE_KEY)?,
            role(BROADCAST_KEY)?,
            role(CONV_KEY)?,
            role(ADVANCE_KEY)?,
            role(crate::flash::native_qsa::SNAPSHOT_KEY)?,
        ];
        // Resolve the shared projection entry before any descriptor is emitted.
        role(projection_key)?;
        for (weight, output) in [(32, key), (33, value)] {
            self.native_mmvf_calls(
                &native_mmvf::Read {
                    weight: WeightId::Layer {
                        layer: 1,
                        role: weight,
                    },
                    rows: p.rows,
                    input,
                    output,
                },
                private,
                operands,
                sink,
            )?;
        }
        let emit_norm =
            |input: u64, gamma: u64, output: u64, sink: &mut dyn FnMut(Call<'_>) -> Result<()>| {
                let a = Norm {
                    input,
                    gamma,
                    output,
                    columns: g.n,
                    epsilon: g.eps.to_bits(),
                }
                .parameters();
                sink(a.0.call_with(roles[0], [g.hc, 1, 1], [1024, 1, 1], 0))
            };
        for row in 0..rows {
            let hidden = residual.address() + row * d * 4;
            emit_norm(
                key.address() + row * d * 4,
                norms[0].address(),
                key_norm.address(),
                sink,
            )?;
            emit_norm(hidden, norms[1].address(), normalized.address(), sink)?;
            let a = Gate {
                key: key_norm.address(),
                query: normalized.address(),
                output: gate.address(),
                scale: g.ple_scale,
            }
            .parameters();
            sink(a.0.call_with(roles[1], [g.hc, 1, 1], [512, 1, 1], 0))?;
            let a = Broadcast {
                value: value.address() + row * n * 4,
                gate: gate.address(),
                output: gated.address(),
            }
            .parameters();
            sink(a.0.call_with(roles[2], [(d / 256) as u32, 1, 1], [256, 1, 1], 0))?;
            emit_norm(
                gated.address(),
                norms[2].address(),
                normalized.address(),
                sink,
            )?;
            let a = ConvResidual {
                history: history.address(),
                normalized: normalized.address(),
                weights: conv_weight.address(),
                hidden,
                gated: gated.address(),
                conv: conv.address(),
                result: hidden,
            }
            .parameters();
            sink(a.0.call_with(roles[3], [(d / 256) as u32, 1, 1], [256, 1, 1], 0))?;
            let a = Advance {
                history: history.address(),
                normalized: normalized.address(),
            }
            .parameters();
            sink(a.0.call_with(roles[4], [(d / 256) as u32, 1, 1], [256, 1, 1], 0))?;
            let a = crate::flash::native_qsa::Snapshot {
                output: snapshots.address() + row * history_bytes,
                input: history.address(),
                vectors: history_bytes / 16,
            }
            .parameters();
            sink(a.call_with(
                roles[5],
                [(history_bytes / 16).div_ceil(256).min(64) as u32, 1, 1],
                [256, 1, 1],
                0,
            ))?;
        }
        Ok(())
    }
}
#[cfg(test)]
#[path = "native_ple_mapped_tests.rs"]
mod tests;
