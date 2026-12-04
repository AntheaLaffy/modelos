// SPDX-License-Identifier: MIT
//! Native PLE bank and row bindings for the Image launch recipe. Source I/O,
//! layer-0 residual writes, history snapshots and state Commit remain with the owner.
//! The per-row history chain runs over caller-retained mapped operands.

pub const NORM_KEY: u32 = 293;
pub const GATE_KEY: u32 = 294;
pub const BROADCAST_KEY: u32 = 295;
pub const CONV_KEY: u32 = 296;
pub const ADVANCE_KEY: u32 = 297;
use modelos_core::gpu::program::Step;
use crate::flash::{program::Command, Model};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

#[derive(Clone, Copy)]
pub struct Buffers<'a> {
    pub rows: u32,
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
impl<'image> Model<'image> {
    pub(in crate::flash) fn native_ple_banked_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Buffers<'_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let w = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        let n = u64::from(g.n);
        let d = n * u64::from(g.hc);
        let rows = u64::from(p.rows);
        let norm = |role| {
            let t = w.tensor(1, role).map_err(|_| Error::Invalid)?;
            modelos_core::image::retained_range(operands, t.data, d * 4)
        };
        let norms = [norm(34)?, norm(35)?, norm(36)?];
        let conv_weight = modelos_core::image::retained_range(
            operands,
            w.state().map_err(|_| Error::Invalid)?.ple_conv,
            d * 4 * 2,
        )?;
        let (canonical, history_bytes) = self.state().map_err(|_| Error::Invalid)?.ple_history();
        let projections = [32, 33].map(|role| {
            let t = w.tensor(1, role).map_err(|_| Error::Invalid)?;
            modelos_core::image::retained_range(operands, t.data,
                u64::from(t.ne0) * u64::from(t.ne1.max(1)) * 2)
        });
        let projection_weights = [projections[0]?, projections[1]?];
        for row in 0..rows {
            let bank = groups.row(row as u32).bank;
            let history = bank.range(canonical, history_bytes).map_err(|_| Error::Invalid)?;
            self.recipe.stage(b"native_ple", 0, |name| Ok(match name {
                b"rows" => i64::from(p.rows), b"row" => row as i64,
                _ => return Err(Error::Missing),
            }), &[
                p.key.address() + row * d * 4, p.residual.address() + row * d * 4,
                p.value.address() + row * n * 4, p.key_norm.address(),
                p.normalized.address(), p.gate.address(), p.gated.address(), p.conv.address(),
                p.snapshots.address() + row * history_bytes,
                norms[0].address(), norms[1].address(), norms[2].address(),
                conv_weight.address(), history.address(), p.input.address(),
                projection_weights[0].address(), projection_weights[1].address(),
                p.key.address(), p.value.address(),
            ], &mut |step, _| {
                let Step::Kernel { role, parameters, grid, block, shared } = step
                    else { return Err(Error::Invalid) };
                let index = u32::from_le_bytes(role[..4].try_into().unwrap());
                let state = u32::from_le_bytes(role[4..].try_into().unwrap());
                let offset = [state.wrapping_sub(1) as usize];
                let bindings = [(bank, row as u32, 0, &offset[..])];
                sink(Command::Kernel { role: (self.entry(registry, index)?, None,
                    &bindings[..usize::from(state != 0)], &[]), parameters, grid, block, shared })
            })?;
        }
        Ok(())
    }
}
#[cfg(test)]
#[path = "native_ple_mapped_tests.rs"]
mod mapped_tests;
#[cfg(test)]
#[path = "native_ple_tests.rs"]
mod tests;

/// PLE between the layer-0 boundary write and layer-1 attention. Snapshots
/// remain live through state Commit.
pub mod decode_ple_buffer {
    pub const INPUT: u32 = 0;
    pub const KEY: u32 = 1;
    pub const VALUE: u32 = 2;
    pub const KEY_NORM: u32 = 3;
    pub const NORMALIZED: u32 = 4;
    pub const GATE: u32 = 5;
    pub const GATED: u32 = 6;
    pub const CONV: u32 = 7;
    pub const SNAPSHOTS: u32 = 8;
}
