// SPDX-License-Identifier: MIT
//! Original native PLE parameter data. Source I/O, layer-0 residual writes,
//! per-row history snapshots and state Commit remain with the round owner.
//! The per-row history chain runs over caller-retained mapped operands.
use super::{
    arch::{b, segment},
    program::Arguments,
    vocabulary as V,
};
use modelos_core::model::graph::{Operand, Term, Writer};

pub const NORM_KEY: &str = "17weighted_rms_normILi1024EEEvPKfS4_Pfif";
pub const GATE_KEY: &str = "11gate_kernelEPKfS3_Pff";
pub const BROADCAST_KEY: &str = "16broadcast_kernelEPKfS3_Pf";
pub const CONV_KEY: &str = "20conv_residual_kernelEPKfS3_PKtS3_S3_PfS6_";
pub const ADVANCE_KEY: &str = "22history_advance_kernelEPfPKf";
use crate::flash::{
    linear::WeightId,
    native_mmvf,
    program::{self, Call, Parameters},
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    image::BankBinding,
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
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.input);
        bytes.wide(self.gamma);
        bytes.wide(self.output);
        bytes.word(self.columns);
        bytes.word(self.epsilon);
        Parameters(bytes)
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
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.key);
        bytes.wide(self.query);
        bytes.wide(self.output);
        bytes.word(self.scale);
        Parameters(bytes)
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
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.value);
        bytes.wide(self.gate);
        bytes.wide(self.output);
        Parameters(bytes)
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
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.history);
        bytes.wide(self.normalized);
        bytes.wide(self.weights);
        bytes.wide(self.hidden);
        bytes.wide(self.gated);
        bytes.wide(self.conv);
        bytes.wide(self.result);
        Parameters(bytes)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Advance {
    pub history: u64,
    pub normalized: u64,
}
impl Advance {
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.history);
        bytes.wide(self.normalized);
        Parameters(bytes)
    }
}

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
impl<'image> Model<'image> {
    pub(in crate::flash) fn native_ple_banked_calls(
        &self,
        p: &Buffers<'_, '_>,
        groups: crate::flash::vocabulary::BankGroups<'_, '_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.geometry();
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
                operands,
                sink,
            )?;
        }
        Ok(())
    }
    pub(in crate::flash) fn native_ple_calls(
        &self,
        p: &Buffers<'_, '_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let projection_key = native_mmvf::key(p.rows)?;
        let w = self.prompt().weights();
        let g = self.geometry();
        let n = u64::from(g.n);
        let d = n * u64::from(g.hc);
        let rows = u64::from(p.rows);
        let norm = |role| {
            let t = w.tensor(1, role).map_err(|_| Error::Invalid)?;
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
        let history = self.bank_operand(p.bank, canonical, history_bytes)?;
        let input = p.input.sub(0, rows * n * 4)?;
        let residual = p.residual.sub(0, rows * d * 4)?;
        let key = p.key.sub(0, rows * d * 4)?;
        let value = p.value.sub(0, rows * n * 4)?;
        let key_norm = p.key_norm.sub(0, d * 4)?;
        let normalized = p.normalized.sub(0, d * 4)?;
        let gate = p.gate.sub(0, u64::from(g.hc) * 4)?;
        let gated = p.gated.sub(0, d * 4)?;
        let conv = p.conv.sub(0, d * 4)?;
        let snapshots = p.snapshots.sub(0, rows * history_bytes)?;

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
pub fn decode_ple(model: &Model<'_>, out: &mut [u8]) -> modelos_core::Result<usize> {
    use decode_ple_buffer::*;
    let g = model.geometry();
    let d = g.n.checked_mul(g.hc).ok_or(modelos_core::Error::Capacity)?;
    let history = d.checked_mul(9).ok_or(modelos_core::Error::Capacity)?;
    let mut w = Writer::<4, 9, 2, 256>::new([g.n, d, g.hc, history]);
    let one = Term::constant(1);
    for (index, name, rows, columns) in [
        (INPUT, "ple_input", Term::rows(), 0),
        (KEY, "ple_key", Term::rows(), 1),
        (VALUE, "ple_value", Term::rows(), 0),
        (KEY_NORM, "ple_key_norm", one, 1),
        (NORMALIZED, "ple_normalized", one, 1),
        (GATE, "ple_gate", one, 2),
        (GATED, "ple_gated", one, 1),
        (CONV, "ple_conv", one, 1),
        (SNAPSHOTS, "ple_history_snapshots", Term::rows(), 3),
    ] {
        w.buffer(index, name, 4, [rows, Term::fact(columns), one])?;
    }

    for (op, segment, operands) in [
        (
            "mapped_i32",
            segment::ATTENTION,
            &[Operand::live(V::PLE_INPUT), b(INPUT)] as &[_],
        ),
        (
            "native_ple",
            segment::ATTENTION,
            &[
                b(INPUT),
                Operand::live(V::NATIVE_RESIDUAL),
                b(KEY),
                b(VALUE),
                b(KEY_NORM),
                b(NORMALIZED),
                b(GATE),
                b(GATED),
                b(CONV),
                b(SNAPSHOTS),
            ],
        ),
    ] {
        w.once(op, 1, segment, operands)?;
    }
    w.finish(out)
}
