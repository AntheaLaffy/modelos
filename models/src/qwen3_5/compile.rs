// SPDX-License-Identifier: MIT
//! Hybrid recipes produce the same retained native Program/Submission/Step.
//! No channel, queue, Memory owner, execution loop or GPU kernel is added.
use modelos_core::gpu::program::Step;
use crate::qwen::arch;
use crate::qwen::binding::{Model, Hybrid};
use super::{Op, forward::{Round, Wave}, workspace::Buffer};
use crate::qwen3::program::InputUpload;
use core::mem::MaybeUninit;
use modelos_core::{
    gpu::{
        program::{CopySlot, Sequence, StagingLayout},
        Error, Result,
    },
    image::modules::Registry,
    model::graph::compose,
    Work,
};
fn clear_copies(n: u64) -> Result<usize> {
    let mut covered = n.min(4096);
    let mut count = 1usize;
    while covered < n {
        covered = (covered + covered.min(n - covered).min(u32::MAX as u64));
        count += 1;
    }
    Ok(count)
}
impl Model<'_, Hybrid<'_>> {
    /// Cover decode and full prompt recipes, including bounded matrix/head
    /// padding and conservative cold-state clears for every retained row.
    pub(crate) fn staging_layout_for_bank(&self, bank: usize) -> Result<StagingLayout> {
        let f = self.schema().facts();
        let state = super::state::Layout::for_tokens(self.schema(), 1)?;
        let counts = state.layer_counts();
        let kernels = ((counts[1] as usize * 20 + ((counts[0] as usize) * 24)) + 6);
        let [conv, recurrent] = state.cell_bytes();
        let clears = (((clear_copies(conv)? + clear_copies(recurrent)?) * counts[0] as usize)
            * f.batch as usize);
        let [_, vh, _, vd, _] = self.schema().linear_geometry()?;
        let chunk = self.compiled()?.prefill(self.schema())?.1.chunk;
        let matrix = (((u64::from(f.rows.min(super::workspace::PROMPT_WAVE_ROWS))
            * u64::from(vh))
            * u64::from(chunk))
            * 2);
        let resets = (clear_copies(matrix)? * counts[0] as usize);
        let columns = (f.query_heads as u64 * f.head_dim as u64).max(vh as u64 * vd as u64);
        let tails =
            (clear_copies(f.rows.min(super::workspace::PROMPT_WAVE_ROWS) as u64 * columns * 2)?
                * f.layers as usize);
        let copies = ((((((clears + resets)
            + (counts[0] as usize + counts[1] as usize) * 2)
            + tails)
            + f.batch as usize)
            + clear_copies(f.batch as u64 * f.hidden as u64 * 2)?)
            + 2
            + f.batch as usize);
        StagingLayout::for_launches(bank, kernels, kernels, copies)
    }

    /// One target and each Request's original prime/second calls share one
    /// retained Program. Charge their actual source-derived launch bounds.
    pub(crate) fn mtp_program_staging_layout_for_bank(&self, bank: usize) -> Result<StagingLayout> {
        let target = self.staging_layout_for_bank(bank)?;
        let descriptor = self.schema().mtp()?.ok_or(Error::Missing)?;
        let mut projections = 0;
        for weight in super::mtp::Weight::ALL {
            let mut maximum = 0;
            for rows in [1, 16, super::workspace::PROMPT_WAVE_ROWS] {
                let p = descriptor.projection(weight, rows)?;
                maximum = maximum.max(if matches!(p.mode, 2 | 3) { 2 } else { 1 });
            }
            projections += maximum;
        }
        // Original fixed calls: input; three norms; rope; SiLU; seven
        // attention calls; quantize/head/logits/sample. Only the five MTP
        // projections can add their original split-K reduction calls.
        let kernels = 17 + projections;
        // Each projection may clear a semaphore plane, and attention may
        // clear its padded tail. Each plane is inside this actual workspace.
        // The other COPYs are metadata, last-hidden gather and sampler reset.
        let clears = clear_copies(super::workspace::Layout::maximum(self.schema())?.bytes())?;
        let copies = ((clears * 6) + 3);
        let draft = StagingLayout::for_launches(bank, kernels, kernels, copies)?;
        let count = ((self.schema().facts().batch as usize) * 2);
        let selects = (2 * super::state::Layout::for_tokens(self.schema(), 1)?.layer_counts()[0] as usize + 8)
            * self.schema().facts().batch as usize + 1;
        let selection = StagingLayout::for_launches(bank, selects, selects, count)?;
        Ok(StagingLayout {
            descriptors: (target.descriptors + (draft.descriptors * count) + selection.descriptors),
            push_words: (target.push_words + (draft.push_words * count) + selection.push_words),
            kernels: (target.kernels + (draft.kernels * count) + selection.kernels),
        })
    }
}
impl<'image> Model<'image, Hybrid<'image>> {
    /// Append the original model primitives to the caller's single recorder.
    /// The caller controls only declared pass boundaries; there is no second
    /// lowerer, submission path or post-fence graph construction.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_recipe<'a, 's>(
        &self,
        wave: &Wave<'_, 'a>,
        registry: Registry<'a>,
        sequence: &mut Sequence<'s>,
        work: &[Work],
        sample: bool,
        upload: Option<InputUpload<'_>>,
        readback: modelos_core::memory::state::transfer::MappedRange<'a>,
        copies: &mut [MaybeUninit<CopySlot>],
    ) -> Result<usize> {
        let mut copy_count = 0;
        if let Some(data) = upload {
            let copy = sequence.copy(
                data.source.address(),
                data.destination.address(),
                data.bytes,
                None,
            )?;
            if let Some(port) = copies.first_mut() {
                port.write(copy);
                copy_count = 1;
            }
        }
        let histories = if !wave.state_layout.has_mtp() || copies.is_empty() {
            None
        } else {
            Some(wave.scratch.get(Buffer::MtpTarget)?)
        };
        let history_count = if histories.is_none() { 0 } else if wave.inputs.verification.is_some() {
            work.iter().map(|w| w.count as usize).sum()
        } else {
            work.len()
        };
        let patch_state = !copies.is_empty() && wave.inputs.verification.is_some();
        let mut state_copies = 0;
        let mut convolution = 0;
        let mut clear_count = 0;
        let mut head_copies = 0;
        let mut record = |sequence: &mut Sequence<'s>, command: Step<'_, (u32, Op)>, op: &str| -> Result<()> {
            let history = if let Step::Copy { source, .. } = command {
                histories.is_some_and(|range| range.address() <= source && source - range.address() < range.bytes())
            } else {
                false
            };
            let copied = super::commands::record(&command, *self.binding.directory(), registry, sequence)?;
            if history || (op == "embedding" && copied.is_some() && !copies.is_empty()) {
                copies[copy_count].write(copied.unwrap());
                copy_count += 1;
                clear_count += usize::from(!history);
            } else if patch_state && op == "gated_delta" && matches!(command, Step::Copy { source, destination, .. }
                if [source, destination].into_iter().all(|address|
                    address >= wave.state.address() && address - wave.state.address() < wave.state.bytes())) {
                copies[1 + clear_count + history_count + state_copies].write(copied.unwrap());
                state_copies += 1;
            }
            if op == "sample" && !copies.is_empty() && matches!(command, Step::Copy { source, .. }
                if wave.scratch.get(Buffer::Hidden)?.address() <= source
                    && source - wave.scratch.get(Buffer::Hidden)?.address() < wave.scratch.get(Buffer::Hidden)?.bytes()) {
                copies[copy_count + state_copies + head_copies].write(copied.unwrap());
                head_copies += 1;
            }
            if let Step::Kernel { role: (_, op), .. } = command {
                if patch_state && op == super::Op::Convolution {
                    let index = convolution % history_count;
                    let request = work.iter().scan(0, |end, w| { *end += w.count as usize; Some(*end) })
                        .position(|end| index < end).unwrap();
                    sequence.argument(64, (1 + crate::qwen3::execution::mtp::ARGUMENTS * work.len() + index) as u16,
                        wave.inputs.gdn_indices.address() + request as u64 * 4)?;
                    convolution += 1;
                }
                if op == super::Op::ArgMax {
                    sequence.argument(crate::qwen3::native::model::ARGMAX_OUTPUT_OFFSET, 0, readback.address())?;
                }
            }
            Ok(())
        };
        let mask = match wave.round {
            Round::Draft { .. } => arch::draft_mask(sample),
            _ => arch::mask(wave.scratch.layout().is_prompt(), wave.model.schema().mtp()?.is_some(), sample),
        };
        let layout = wave.scratch.layout();
        let facts = arch::hybrid_facts(&layout);
        let graph = wave.model.architecture().with_facts(&facts).map_err(|_| Error::Invalid)?;
        let layers = 0..wave.model.schema().facts().layers;
        sequence.append(|sequence| {
            compose(&graph, wave, layers, mask, layout.rows(), wave.scratch.arena(), Error::from, |op, layer, _, o| {
                wave.lower(op, layer, o, &mut |command| record(sequence, command, op))
            })
        })?;
        Ok(copy_count + state_copies + head_copies)
    }
}
