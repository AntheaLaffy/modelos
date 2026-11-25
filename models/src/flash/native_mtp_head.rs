// SPDX-License-Identifier: MIT
//! Original MTP head postprocessing. Probabilities are computed before
//! subset IDs become token IDs; selection carries the raw HC residual.
use super::{
    program::{ArgumentBytes, Call, Program, Registry},
    Model,
};
use modelos_core::{
    gpu::{execution::Key, page_tables::Mapping, program::Storage, Error, Result},
    memory::state::transfer::MappedRange,
    Work,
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

pub struct Parameters<const N: usize>(ArgumentBytes<N>);
impl<const N: usize> Parameters<N> {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

#[derive(Clone, Copy, Default)]
pub struct TopProbability {
    pub logits: u64,
    pub vocabulary: u32,
    pub ids: u64,
    pub probabilities: u64,
    pub scratch: u64,
}
impl TopProbability {
    pub fn parameters(&self) -> Parameters<40> {
        let mut a = ArgumentBytes::new();
        a.wide(self.logits);
        a.word(self.vocabulary);
        a.wide(self.ids);
        a.wide(self.probabilities);
        a.wide(self.scratch);
        Parameters(a)
    }
}

#[derive(Clone, Copy, Default)]
pub struct MapIds {
    pub ids: u64,
    pub vocabulary: u64,
    pub rows: u32,
}
impl MapIds {
    pub fn parameters(&self) -> Parameters<20> {
        let mut a = ArgumentBytes::new();
        a.wide(self.ids);
        a.wide(self.vocabulary);
        a.word(self.rows);
        Parameters(a)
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
    pub fn parameters(&self) -> Parameters<80> {
        let mut a = ArgumentBytes::new();
        for v in [
            self.residual,
            self.stride,
            self.ids,
            self.row,
            self.next_residual,
            self.next_token,
            self.output,
        ] {
            a.wide(v);
        }
        a.word(self.draft);
        a.wide(self.probabilities);
        a.wide(self.output_probability);
        Parameters(a)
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
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_mtp_head_tail<'a>(
        &'a self,
        p: &Tail<'a>,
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
            self.native_mtp_head_tail_calls(p, &private, operands, sink)
        })
    }

    pub(in crate::flash) fn native_mtp_head_tail_calls(
        &self,
        p: &Tail<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        // map_ids_kernel uses only threadIdx.x, with 64 threads and no loop.
        if p.rows == 0 || p.rows > 64 || p.draft > i32::MAX as u32 {
            return Err(Error::Invalid);
        }
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| Error::Invalid)?;
        if (g.n, g.hc) != (2560, 4) {
            return Err(Error::Unsupported);
        }
        let vocab = weights
            .head_tensor(super::native_head::Tensor::Vocabulary)
            .map_err(|_| Error::Invalid)?;
        if vocab.ne0 > i32::MAX as u32 {
            return Err(Error::Invalid);
        }
        let vocabulary = super::program::locate(operands, vocab.data, u64::from(vocab.ne0) * 4)?;
        let rows = u64::from(p.rows);
        let stride = u64::from(g.n) * u64::from(g.hc);
        let view = super::program::view;
        let logits = view(p.logits, rows * u64::from(vocab.ne0) * 4)?;
        let ids = view(p.ids, rows * 4)?;
        let probabilities = view(p.probabilities, rows * 4)?;
        let scratch = view(p.scratch, rows * TOP_ROW_BYTES)?;
        let residual = view(p.residual, rows * stride * 4)?;
        let row = view(p.row, 4)?;
        let next_residual = view(p.next_residual, stride * 4)?;
        let next_token = view(p.next_token, 4)?;
        let output_bytes = (u64::from(p.draft) + 1) * 4;
        let output = view(p.output, output_bytes)?;
        let output_probability = view(p.output_probability, output_bytes)?;
        let reads = [vocabulary, logits, residual, row];
        let writes = [
            ids,
            probabilities,
            scratch,
            next_residual,
            next_token,
            output,
            output_probability,
        ];
        if reads.iter().chain(&writes).any(|r| r.address() & 3 != 0) {
            return Err(Error::Invalid);
        }
        super::mmq::aliases(&reads, &writes, private, operands)?;
        let mut roles = [0; 3];
        for (role, key) in roles.iter_mut().zip([PROBABILITY_KEY, MAP_KEY, SELECT_KEY]) {
            *role = self
                .prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)?;
        }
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
            probability
                .0
                .call_with(roles[0], [8, p.rows, 1], [128, 1, 1], 0),
        )?;
        sink(map.0.call_with(roles[1], [1, 1, 1], [64, 1, 1], 0))?;
        sink(select.0.call(roles[2], [1, 1, 1]))
    }
}

#[cfg(test)]
#[path = "native_mtp_head_tests.rs"]
mod tests;
