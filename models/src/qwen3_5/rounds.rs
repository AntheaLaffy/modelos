// SPDX-License-Identifier: MIT
//! Hybrid live operands for the existing native compiler. No execution owner.
use crate::qwen::binding::Model;
use super::{
    binding::Layer, forward::{Round, Wave}, image::Schema, layers::Scratch, metadata::Port, sampling, state,
    workspace,
};
use crate::qwen3::native::metadata::Metadata;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::Result,
    Work,
};
#[derive(Clone, Copy)]
pub struct Rounds<'a> {
    pub(crate) model: &'a Model<'a, Schema<'a>>,
    pub(crate) workspace: MappedRange<'a>,
    pub(crate) state: MappedRange<'a>,
    pub(crate) metadata: &'a Port<'a>,
    layers: &'a [Layer],
    pub(crate) layout: state::Layout,
    device: sampling::Device,
}
impl<'a> Rounds<'a> {
    /// # Safety
    /// All mappings/aliases and original code/data are initialized/fenced.
    /// Layers and metadata live in the one pinned argument frame. Each leased
    /// slot supplies private CPU rows; GPU scratch is written only after seal.
    /// State is the exact Memory pool with exclusive Request row-slot leases.
    pub unsafe fn after_mapping(
        model: &'a Model<'a, Schema<'a>>,
        layers: &'a [Layer],
        workspace: MappedRange<'a>,
        state: MappedRange<'a>,
        metadata: &'a Port<'a>,
        kv_slots: u32,
        device: sampling::Device,
    ) -> Self {
        Self {
            model,
            layers,
            workspace,
            state,
            metadata,
            layout: state::Layout::for_tokens(model.schema(), kv_slots - 1),
            device,
        }
    }
    /// Target, verification and shifted draft rows use the same retained
    /// metadata and Wave. A draft keeps its recorded shape as live rows shrink.
    pub(crate) unsafe fn prepare(
        &self,
        work: &[Work],
        prompt_words: &[u32],
        reservations: &[&modelos_core::memory::KvReservation],
        decode_rows: u32,
        output: MappedRange<'a>,
        verification: Option<super::metadata::Verification<'_>>,
        draft: Option<super::metadata::Draft<'_>>,
        cpu: &'a [core::cell::UnsafeCell<u8>],
        scratch_layout: impl FnOnce(u32, Option<(u32, u32)>) -> Result<workspace::Layout>,
    ) -> Result<(Wave<'a, 'a>, super::metadata::Written)> {
        let f = self.model.schema().facts();
        let verifying = verification.is_some();
        let common = Metadata {
            work,
            decode_rows: if verifying || draft.is_some() {
                0
            } else {
                decode_rows
            },
            prompt_words,
            prompt_stride: f.sequence,
            reservations,
            kv: self.metadata.kv,
        };
        // Large prompt primes keep EXTEND; target and short draft windows
        // share the original split-KV planner and merge.
        let window = draft.is_some_and(|d| d.rows <= 16);
        let tile = self.metadata.layout.attention_tiles[usize::from(verifying || draft.is_some())];
        let chunk = |physical_rows| if !window && (draft.is_some() || (decode_rows as usize) < work.len()) {
            None
        } else {
            let rows = if verifying || window {
                // Causal windows have no padded sink Requests.
                work.len() as u32
            } else {
                physical_rows
            };
            // Metadata stages the same reserved sink page for each padded
            // row. Include those one-token requests in the original CTA sum.
            let lengths = work
                .iter()
                .map(|w| w.position as u64 + w.count as u64)
                .chain(core::iter::repeat_n(1, rows as usize - work.len()));
            let chunk = super::plan::decode_chunk_size(
                lengths,
                f.query_heads,
                f.kv_heads,
                tile,
                self.device.compute_units,
            );
            // One chunk writes final attention directly, without a merge.
            // Draft snapshots keep one geometry across accepted prefixes.
            (window || work.iter().any(|w| w.position + w.count > chunk)).then_some(chunk)
        };
        let b = self.metadata.prepare(&self.model.schema().recipe, cpu, common, chunk, verification, draft)?;
        let prompt = if draft.is_some() {
            // One next token uses the draft's selected tail, including padded decode.
            (b.written.physical_rows > 1).then_some((1, 1))
        } else {
            b.prompt.as_ref().map(|(p, _)| (p.shape().sequences, p.shape().chunks))
        };
        let scratch = Scratch::bind(scratch_layout(b.written.physical_rows, prompt)?, self.workspace, self.metadata.zeros, output);
        let round = match (draft, b.prompt) {
            (Some(_), _) => Round::Draft { ids: b.draft_ids, hidden: scratch.get(workspace::Buffer::Hidden) },
            (_, Some((plan, tables))) => Round::Prompt(plan, tables),
            _ => Round::Decode,
        };
        let mut wave = Wave {
            model: self.model,
            layers: self.layers,
            scratch,
            state_layout: self.layout,
            state: self.state,
            inputs: b.inputs,
            device: self.device,
            initialize_slots: if draft.is_some() { &[] } else { b.initial_slots },
            round,
        };
        if draft.is_some() { wave.inputs.summary.rows = wave.scratch.layout.rows(); }
        wave.inputs.summary.blocks = b.written.launch_blocks;
        Ok((wave, b.written))
    }
}
