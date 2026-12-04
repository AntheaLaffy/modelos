// SPDX-License-Identifier: MIT
//! Original MTP head postprocessing. Probabilities are computed before
//! subset IDs become token IDs; selection carries the raw HC residual.
use modelos_core::gpu::program::Recipe;
use super::{
    program::Command,
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

pub const PROBABILITY_KEY: u32 = 298;
pub const MAP_KEY: u32 = 299;
pub const SELECT_KEY: u32 = 300;

// verify_kernels.cu::TopRow. The original arena is zeroed before its first
// reader. Its kernel resets counter after every completed row.
#[repr(C)]
struct TopRow {
    counter: u32,
    pad: [u32; 3],
    parts: [f32; 32],
}
pub const TOP_ROW_BYTES: u64 = core::mem::size_of::<TopRow>() as u64;

/// Tail of the original greedy subset-head path. The preceding greedy
/// picker produced subset IDs. `row` is the owner's device selection in
/// 0..rows; output arrays have a slot for `draft`. The owner initializes the
/// scratch counters through the common zero initialization before first use
/// and retains all aliases through drainage, including mapped host outputs.
#[derive(Clone, Copy)]
pub struct Tail<'a> {
    pub rows: u32,
    pub draft: u32,
    pub logits: MappedRange<'a>,
    pub ids: MappedRange<'a>,
    pub probabilities: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
    pub residual: MappedRange<'a>,
    pub row: MappedRange<'a>,
    pub next_residual: MappedRange<'a>,
    pub next_token: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub output_probability: MappedRange<'a>,
}

impl<'image> Model<'image> {
    pub(in crate::flash) fn native_mtp_head_tail_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Tail<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        // map_ids_kernel uses only threadIdx.x, with 64 threads and no loop.
        let weights = self.prompt().weights();
        let g = weights.geometry();
        let vocab = weights
            .global(6 + super::mtp::tensor::FRONT_COUNT * u32::from(weights.draft_options().is_some()))
            .map_err(|_| Error::Invalid)?;
        if vocab.ne0 == 0 || vocab.ne1 == 0 {
            return Err(Error::Invalid);
        }
        let vocabulary = modelos_core::image::retained_range(operands, vocab.data, u64::from(vocab.ne0) * 4)?;
        let stride = u64::from(g.n) * u64::from(g.hc);

        let roles = [
            self.entry(registry, PROBABILITY_KEY)?,
            self.entry(registry, MAP_KEY)?,
            self.entry(registry, SELECT_KEY)?,
        ];
        let probability = Recipe::arguments::<40>([
            (8, p.logits.address()), (4, u64::from(vocab.ne0)), (8, p.ids.address()),
            (8, p.probabilities.address()), (8, p.scratch.address()),
        ]);
        let map = Recipe::arguments::<20>([
            (8, p.ids.address()), (8, vocabulary.address()), (4, u64::from(p.rows)),
        ]);
        let select = Recipe::arguments::<80>([
            (8, p.residual.address()), (8, stride), (8, p.ids.address()), (8, p.row.address()),
            (8, p.next_residual.address()), (8, p.next_token.address()), (8, p.output.address()),
            (4, u64::from(p.draft)), (8, p.probabilities.address()), (8, p.output_probability.address()),
        ]);
        sink(
            Command::Kernel { role: (roles[0], None, &[], &[]), parameters: probability.bytes(), grid: [8, p.rows, 1], block: [128, 1, 1], shared: 0 },
        )?;
        sink(Command::Kernel { role: (roles[1], None, &[], &[]), parameters: map.bytes(), grid: [1, 1, 1], block: [64, 1, 1], shared: 0 })?;
        sink(Command::Kernel { role: (roles[2], None, &[], &[]), parameters: select.bytes(), grid: [1, 1, 1], block: [256, 1, 1], shared: 0 })
    }
}

#[cfg(test)]
#[path = "native_mtp_head_tests.rs"]
mod tests;
