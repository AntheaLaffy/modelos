// SPDX-License-Identifier: MIT
//! Parallel GDN layer recipe, lowered to the SAME common native recorder.
//! No allocation, scheduling, state ownership, upload or execution loop.
use modelos_core::gpu::program::Step;
use crate::qwen::binding::{Model, Hybrid};
use super::{
    Op,
    binding::GatedDelta,
    layers::Scratch,
    prefill::Shape,
    workspace::Buffer as B,

};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub struct Tables<'a> {
    pub indices: MappedRange<'a>,
    pub has_initial: MappedRange<'a>,
    pub indptr: MappedRange<'a>,
    pub chunk_indices: MappedRange<'a>,
    pub chunk_offsets: MappedRange<'a>,
}
pub struct Gdn<'m, 'a> {
    pub model: &'m Model<'a, Hybrid<'a>>,
    pub scratch: &'m Scratch<'a>,
    pub weights: &'m GatedDelta<'a>,
    pub state: [MappedRange<'a>; 2],
    pub tables: Tables<'a>,
    pub shape: Shape,
}
pub(super) fn clear(
    destination: u64,
    bytes: u64,
    zeros: MappedRange<'_>,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let mut cleared = bytes.min(zeros.bytes()).min(u32::MAX as u64);
    sink(Step::Copy {
        source: zeros.address(),
        destination,
        bytes: cleared as u32,
    })?;
    while cleared < bytes {
        let n = cleared.min(bytes - cleared).min(u32::MAX as u64);
        sink(Step::Copy {
            source: destination,
            destination: destination + cleared,
            bytes: n as u32,
        })?;
        cleared += n;
    }
    Ok(())
}
/// Gather each live sequence tail after final normalization. These are
/// ordinary ordered CE copies before the existing1/16-row head, not a new
/// kernel or Request. The owner keeps source/target/zero views through that
/// same Step; argument construction alone grants no data visibility.
pub fn gather_head(
    model: &Model<'_, Hybrid<'_>>,
    scratch: &Scratch<'_>,
    [source, target]: [MappedRange<'_>; 2],
    tails: impl ExactSizeIterator<Item = u32>,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    let layout = scratch.layout();
    let sequences = tails.len() as u64;
    let row = (model.schema().facts().hidden as u64) * 2;
    for (i, tail) in tails.enumerate() {
        sink(Step::Copy {
            source: source.address() + u64::from(tail) * row,
            destination: target.address() + i as u64 * row,
            bytes: row as u32,
        })?;
    }
    clear(
        target.address() + sequences * row,
        (u64::from(layout.sample_rows()) - sequences) * row,
        scratch.get(B::Zeros)?,
        sink,
    )
}
impl Gdn<'_, '_> {
    /// The publisher lowered the original parallel GDN calls and clears into
    /// the Image stage. These inputs are this round's retained views and plan.
    pub fn build(&self, sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>) -> Result<()> {
        let w = self.weights;
        let input = |name: &[u8]| -> Result<i64> {
            if let Some(b) = B::ALL.into_iter().find(|b| b.name().as_bytes() == name) {
                return Ok(self.scratch.get(b)?.address() as i64);
            }
            let name = core::str::from_utf8(name).map_err(|_| Error::Invalid)?;
            if let Some(field) = name.strip_prefix("prompt.") {
                return Ok(match field {
                    "tokens" => self.shape.tokens.into(), "sequences" => self.shape.sequences.into(),
                    "chunks" => self.shape.chunks.into(), "maximum" => self.shape.maximum.into(),
                    "indices" => self.tables.indices.address() as i64,
                    "has_initial" => self.tables.has_initial.address() as i64,
                    "indptr" => self.tables.indptr.address() as i64,
                    "chunk_indices" => self.tables.chunk_indices.address() as i64,
                    "chunk_offsets" => self.tables.chunk_offsets.address() as i64,
                    _ => return Err(Error::Invalid),
                });
            }
            if let Some((group,field)) = name.split_once('.') {
                let p = match group { "mix" => &w.qkvz, "out" => &w.output, _ => return Err(Error::Invalid) };
                let v = match field { "weight" => p.weight, "scale" => p.input_scale, "alpha" => p.alpha, "weight_scale" => p.weight_scale, _ => return Err(Error::Invalid) };
                return Ok(v.range().address() as i64);
            }
            Ok(match name {
                "ba" => w.ba.range().address() as i64,
                "conv_state" => self.state[0].address() as i64,
                "recurrent_state" => self.state[1].address() as i64,
                "conv_weight" => w.convolution.range().address() as i64,
                "a_log" => w.a_log.range().address() as i64,
                "dt_bias" => w.dt_bias.range().address() as i64,
                "gdn_norm" => w.norm.range().address() as i64,
                "zero_bytes" => self.scratch.get(B::Zeros)?.bytes() as i64,
                _ => return Err(Error::Invalid),
            })
        };
        let mut operands = [0; 13];
        for (at, b) in operands.iter_mut().zip([B::Hidden,B::Packed,B::GateBa,B::Qkv,B::Value,B::Normalized]) { *at = self.scratch.get(b)?.address(); }
        operands[7] = self.scratch.get(B::Zeros)?.address();
        for (at, v) in operands[8..].iter_mut().zip([self.tables.indices,self.tables.has_initial,self.tables.indptr,self.tables.chunk_indices,self.tables.chunk_offsets]) { *at = v.address(); }
        super::commands::stage(&self.model.schema().recipe()?, b"gdn_prompt", self.scratch.rows(), 0, input, &operands, sink)
    }
}
