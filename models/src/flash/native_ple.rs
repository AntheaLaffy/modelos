// SPDX-License-Identifier: MIT
//! Original native PLE parameter data. Source I/O, layer-0 residual writes,
//! per-row history snapshots and state Commit remain with the round owner.
//! The per-row history chain runs over caller-retained mapped operands.

pub const NORM_KEY: u32 = 293;
pub const GATE_KEY: u32 = 294;
pub const BROADCAST_KEY: u32 = 295;
pub const CONV_KEY: u32 = 296;
pub const ADVANCE_KEY: u32 = 297;
use modelos_core::gpu::program::{Launch, Recipe};
use crate::flash::{
    linear::WeightId,
    native_mmvf,
    program::Command,
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
        memory::state::transfer::MappedRange,
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Norm {
    pub input: u64,
    pub gamma: u64,
    pub output: u64,
    pub columns: u32,
    pub epsilon: u32,
}
impl Norm {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.input), (8, self.gamma), (8, self.output), (4, (self.columns) as u64),
            (4, (self.epsilon) as u64),
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gate {
    pub key: u64,
    pub query: u64,
    pub output: u64,
    pub scale: u32,
}
impl Gate {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.key), (8, self.query), (8, self.output), (4, (self.scale) as u64)])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Broadcast {
    pub value: u64,
    pub gate: u64,
    pub output: u64,
}
impl Broadcast {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.value), (8, self.gate), (8, self.output)])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ConvResidual {
    pub history: u64,
    pub normalized: u64,
    pub weights: u64,
    pub hidden: u64,
    pub gated: u64,
    pub conv: u64,
    pub result: u64,
}
impl ConvResidual {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.history), (8, self.normalized), (8, self.weights), (8, self.hidden), (8, self.gated),
            (8, self.conv), (8, self.result),
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Advance {
    pub history: u64,
    pub normalized: u64,
}
impl Advance {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.history), (8, self.normalized)])
    }
}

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
        let role = |key| {
            self.entry(registry, key)
        };
        let roles = [
            role(NORM_KEY)?,
            role(GATE_KEY)?,
            role(BROADCAST_KEY)?,
            role(CONV_KEY)?,
            role(ADVANCE_KEY)?,
            role(crate::flash::native_qsa::SNAPSHOT_KEY)?,
        ];
        for (weight, output) in [(32, p.key), (33, p.value)] {
            self.native_mmvf_calls(registry,
                &native_mmvf::Read {
                    weight: WeightId::Layer {
                        layer: 1,
                        role: weight,
                    },
                    rows: p.rows,
                    input: p.input,
                    output,
                },
                operands,
                sink,
            )?;
        }
        let emit_norm =
            |input: u64, gamma: u64, output: u64, sink: &mut dyn FnMut(Command<'_>) -> Result<()>| {
                let a = Norm {
                    input,
                    gamma,
                    output,
                    columns: g.n,
                    epsilon: g.eps.to_bits(),
                }
                .parameters();
                sink(Command::Kernel { role: (roles[0], None, &[], &[]), parameters: a.bytes(), grid: [g.hc, 1, 1], block: [1024, 1, 1], shared: 0 })
            };
        for row in 0..rows {
            let bank = groups.row(row as u32).bank;
            let history = bank.range(canonical, history_bytes).map_err(|_| Error::Invalid)?;
            let hidden = p.residual.address() + row * d * 4;
            emit_norm(
                p.key.address() + row * d * 4,
                norms[0].address(),
                p.key_norm.address(),
                sink,
            )?;
            emit_norm(hidden, norms[1].address(), p.normalized.address(), sink)?;
            let a = Gate {
                key: p.key_norm.address(),
                query: p.normalized.address(),
                output: p.gate.address(),
                scale: g.ple_scale,
            }
            .parameters();
            sink(Command::Kernel { role: (roles[1], None, &[], &[]), parameters: a.bytes(), grid: [g.hc, 1, 1], block: [512, 1, 1], shared: 0 })?;
            let a = Broadcast {
                value: p.value.address() + row * n * 4,
                gate: p.gate.address(),
                output: p.gated.address(),
            }
            .parameters();
            sink(Command::Kernel { role: (roles[2], None, &[], &[]), parameters: a.bytes(), grid: [(d / 256) as u32, 1, 1], block: [256, 1, 1], shared: 0 })?;
            emit_norm(
                p.gated.address(),
                norms[2].address(),
                p.normalized.address(),
                sink,
            )?;
            let a = ConvResidual {
                history: history.address(),
                normalized: p.normalized.address(),
                weights: conv_weight.address(),
                hidden,
                gated: p.gated.address(),
                conv: p.conv.address(),
                result: hidden,
            }
            .parameters();
            sink(Command::Kernel { role: (roles[3], None, &[(bank, row as u32, 0, &[0])], &[]), parameters: a.bytes(), grid: [(d / 256) as u32, 1, 1], block: [256, 1, 1], shared: 0 })?;
            let a = Advance {
                history: history.address(),
                normalized: p.normalized.address(),
            }
            .parameters();
            sink(Command::Kernel { role: (roles[4], None, &[(bank, row as u32, 0, &[0])], &[]), parameters: a.bytes(), grid: [(d / 256) as u32, 1, 1], block: [256, 1, 1], shared: 0 })?;
            let a = crate::flash::native_qsa::Snapshot {
                output: p.snapshots.address() + row * history_bytes,
                input: history.address(),
                vectors: history_bytes / 16,
            }
            .parameters();
            sink(Command::Kernel { role: (roles[5], None, &[(bank, row as u32, 0, &[8])], &[]), parameters: a.bytes(), grid: [(history_bytes / 16).div_ceil(256).min(64) as u32, 1, 1], block: [256, 1, 1], shared: 0 })?;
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
