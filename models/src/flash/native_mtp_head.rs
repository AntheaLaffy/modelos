// SPDX-License-Identifier: MIT
//! Original MTP head postprocessing. Probabilities are computed before
//! subset IDs become token IDs; selection carries the raw HC residual.
use modelos_core::gpu::program::{Launch, Recipe};
use super::{
    program::Call,
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

pub const PROBABILITY_KEY: &str = "25row_top_prob_split_kernelEPKfiPKiPfPNS1_6TopRowE";
pub const MAP_KEY: &str = "14map_ids_kernelEPiPKii";
pub const SELECT_KEY: &str = "17mtp_select_kernelEPKflPKiS5_PfPiS7_iS3_S6_";

// verify_kernels.cu::TopRow. The original arena is zeroed before its first
// reader. Its kernel resets counter after every completed row.
#[repr(C)]
struct TopRow {
    counter: u32,
    pad: [u32; 3],
    parts: [f32; 32],
}
pub const TOP_ROW_BYTES: u64 = core::mem::size_of::<TopRow>() as u64;

#[derive(Clone, Copy, Default)]
pub struct TopProbability {
    pub logits: u64,
    pub vocabulary: u32,
    pub ids: u64,
    pub probabilities: u64,
    pub scratch: u64,
}
impl TopProbability {
    pub fn parameters(&self) -> Launch<40> {
        Recipe::arguments::<40>([
            (8, self.logits), (4, (self.vocabulary) as u64), (8, self.ids), (8, self.probabilities),
            (8, self.scratch),
        ])
    }
}

#[derive(Clone, Copy, Default)]
pub struct MapIds {
    pub ids: u64,
    pub vocabulary: u64,
    pub rows: u32,
}
impl MapIds {
    pub fn parameters(&self) -> Launch<20> {
        Recipe::arguments::<20>([(8, self.ids), (8, self.vocabulary), (4, (self.rows) as u64)])
    }
}

#[derive(Clone, Copy, Default)]
pub struct Select {
    pub residual: u64,
    pub stride: u64,
    pub ids: u64,
    pub row: u64,
    pub next_residual: u64,
    pub next_token: u64,
    pub output: u64,
    pub draft: u32,
    pub probabilities: u64,
    pub output_probability: u64,
}
impl Select {
    pub fn parameters(&self) -> Launch<80> {
        Recipe::arguments::<80>([
            (8, self.residual), (8, self.stride), (8, self.ids), (8, self.row), (8, self.next_residual),
            (8, self.next_token), (8, self.output), (4, (self.draft) as u64), (8, self.probabilities),
            (8, self.output_probability),
        ])
    }
}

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
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        // map_ids_kernel uses only threadIdx.x, with 64 threads and no loop.
        let weights = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        let vocab = weights
            .head_tensor(super::native_head::Tensor::Vocabulary)
            .map_err(|_| Error::Invalid)?;
        let vocabulary = modelos_core::image::retained_range(operands, vocab.data, u64::from(vocab.ne0) * 4)?;
        let rows = u64::from(p.rows);
        let stride = u64::from(g.n) * u64::from(g.hc);
        let logits = p.logits.head(rows * u64::from(vocab.ne0) * 4);
        let ids = p.ids.head(rows * 4);
        let probabilities = p.probabilities.head(rows * 4);
        let scratch = p.scratch.head(rows * TOP_ROW_BYTES);
        let residual = p.residual.head(rows * stride * 4);
        let row = p.row.head(4);
        let next_residual = p.next_residual.head(stride * 4);
        let next_token = p.next_token.head(4);
        let output_bytes = (u64::from(p.draft) + 1) * 4;
        let output = p.output.head(output_bytes);
        let output_probability = p.output_probability.head(output_bytes);

        let roles = [
            self.entry_role(registry, PROBABILITY_KEY)?,
            self.entry_role(registry, MAP_KEY)?,
            self.entry_role(registry, SELECT_KEY)?,
        ];
        let probability = TopProbability {
            logits: logits.address(),
            vocabulary: vocab.ne0,
            ids: ids.address(),
            probabilities: probabilities.address(),
            scratch: scratch.address(),
        }
        .parameters();
        let map = MapIds {
            ids: ids.address(),
            vocabulary: vocabulary.address(),
            rows: p.rows,
        }
        .parameters();
        let select = Select {
            residual: residual.address(),
            stride,
            ids: ids.address(),
            row: row.address(),
            next_residual: next_residual.address(),
            next_token: next_token.address(),
            output: output.address(),
            draft: p.draft,
            probabilities: probabilities.address(),
            output_probability: output_probability.address(),
        }
        .parameters();
        sink(
            Call::with(&probability, roles[0], [8, p.rows, 1], [128, 1, 1], 0),
        )?;
        sink(Call::with(&map, roles[1], [1, 1, 1], [64, 1, 1], 0))?;
        sink(Call::new(&select, roles[2], [1, 1, 1]))
    }
}

#[cfg(test)]
#[path = "native_mtp_head_tests.rs"]
mod tests;
