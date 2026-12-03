// SPDX-License-Identifier: MIT
//! Prompt tables and ordered head gathers for the common native recorder.
//! No allocation, scheduling, state ownership, upload or execution loop.
use modelos_core::gpu::program::Step;
use crate::qwen::binding::{Model, Hybrid};
use super::{
    Op,
    layers::Scratch,
    workspace::Buffer as B,
};
use modelos_core::gpu::Result;
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub struct Tables<'a> {
    pub indices: MappedRange<'a>,
    pub has_initial: MappedRange<'a>,
    pub indptr: MappedRange<'a>,
    pub chunk_indices: MappedRange<'a>,
    pub chunk_offsets: MappedRange<'a>,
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
        scratch.get(B::Zeros),
        sink,
    )
}
