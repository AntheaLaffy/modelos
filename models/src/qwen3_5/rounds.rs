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
    ) -> Result<Self> {
        let layout = state::Layout::for_tokens(model.schema(), kv_slots - 1)?;

        Ok(Self {
            model,
            layers,
            workspace,
            state,
            metadata,
            layout,
            device,
        })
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
        // Prompt retains the original direct EXTEND recipe. Generated Decode
        // uses the original graph planner's split-KV and merge, including its
        // single-chunk case; direct full-context reduction rounds differently.
        let chunk = |physical_rows| if draft.is_some() || (decode_rows as usize) < work.len() {
            None
        } else {
            let tile = self.metadata.layout.attention_tiles[usize::from(verifying)];
            let requests = work.len() as u32;
            let rows = if verifying {
                // Multi-query verification has one query table per live
                // Request; its padded matrix rows have no sink Request.
                requests
            } else {
                physical_rows
            };
            // Metadata stages the same reserved sink page for each padded
            // row. Include those one-token requests in the original CTA sum.
            let lengths = work
                .iter()
                .map(|w| w.position as u64 + w.count as u64)
                .chain(core::iter::repeat_n(1, rows as usize - work.len()));
            Some(super::plan::decode_chunk_size(
                lengths,
                f.query_heads,
                f.kv_heads,
                tile,
                self.device.compute_units,
            ))
        };
        let b = self.metadata.prepare(cpu, common, chunk, verification, draft)?;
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
        // Drafts retain their allocated shape across device-selected keep counts.
        // Target split-K launches use a cached capacity for the staged blocks.
        if draft.is_some() {
            let tile = self.metadata.layout.attention_tiles[1];
            // The retained draft shape is padded once. Query tables and
            // sink StoreKV indices still contain only the accepted live rows.
            wave.inputs.summary.rows = wave.scratch.layout.rows();
            wave.inputs.summary.blocks =
                (wave.scratch.layout.rows() * (f.query_heads / f.kv_heads)).div_ceil(tile);
        } else if wave.inputs.summary.partition {
            let tile = self.metadata.layout.attention_tiles[usize::from(wave.inputs.verification.is_some())];
            let capacity = wave.scratch.layout.rows() * f.attention_maximum * (f.query_heads / f.kv_heads).div_ceil(tile);
            wave.inputs.summary.blocks = wave.inputs.summary.blocks.next_power_of_two().min(capacity);
        }
        Ok((wave, b.written))
    }
}
