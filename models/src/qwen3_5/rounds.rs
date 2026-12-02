// SPDX-License-Identifier: MIT
//! Hybrid live operands for the existing native compiler. No execution owner.
use crate::qwen::binding::{Model, Hybrid};
use super::{
    binding::Layer, forward::{Round, Wave}, layers::Scratch, metadata::Port, sampling, state,
    workspace,
};
use crate::qwen3::native::metadata::{KvAssignment, Metadata};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{Error, Result},
    Work,
};
#[derive(Clone, Copy)]
pub struct Rounds<'a> {
    pub(crate) model: &'a Model<'a, Hybrid<'a>>,
    pub(crate) workspace: MappedRange<'a>,
    pub(crate) state: MappedRange<'a>,
    pub(crate) metadata: &'a Port<'a>,
    layers: &'a [Layer<'a>],
    layout: state::Layout,
    device: sampling::Device,
}
impl<'a> Rounds<'a> {
    /// # Safety
    /// All mappings/aliases and original code/data are initialized/fenced.
    /// Layers and metadata live in the one pinned argument frame. Only the
    /// existing idle compiler may write metadata/scratch between drained Steps.
    /// State is the exact Memory pool with exclusive Request row-slot leases.
    pub unsafe fn after_mapping(
        model: &'a Model<'a, Hybrid<'a>>,
        layers: &'a [Layer<'a>],
        workspace: MappedRange<'a>,
        state: MappedRange<'a>,
        metadata: &'a Port<'a>,
        kv_slots: u32,
        device: sampling::Device,
    ) -> Result<Self> {
        let layout = state::Layout::for_tokens(model.schema(), kv_slots - 1)?;

        workspace::Layout::maximum(model.schema())?.view(workspace, workspace::Buffer::Zeros)?;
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
    pub(crate) fn geometry(&self) -> state::Layout {
        self.layout
    }
    /// Target, verification and shifted draft rows use the same retained
    /// metadata and Wave. A draft keeps its recorded shape as live rows shrink.
    pub(crate) unsafe fn prepare(
        &self,
        work: &[Work],
        prompt_words: &[u32],
        assignments: &[KvAssignment<'a>],
        decode_rows: u32,
        output: MappedRange<'a>,
        verification: Option<super::metadata::Verification<'_>>,
        draft: Option<(&[u32], u32)>,
        cpu: &'a [core::cell::UnsafeCell<u8>],
    ) -> Result<Wave<'a, 'a>> {
        let f = self.model.schema().facts();
        let common = Metadata {
            work,
            decode_rows: if verification.is_some() || draft.is_some() {
                0
            } else {
                decode_rows
            },
            prompt_words,
            prompt_stride: f.sequence,
            assignments,
        };
        // Prompt retains the original direct EXTEND recipe. Generated Decode
        // uses the original graph planner's split-KV and merge, including its
        // single-chunk case; direct full-context reduction rounds differently.
        let chunk = if draft.is_some() || (decode_rows as usize) < work.len() {
            None
        } else {
            let tile = self.model.compiled()?.attention(verification.is_some())?.1;
            let requests = work.len() as u32;
            let rows = if verification.is_some() {
                // Multi-query verification has one query table per live
                // Request; its padded matrix rows have no sink Request.
                requests
            } else {
                workspace::padded_rows(requests)?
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
        let b = self.metadata.prepare(cpu, common, chunk, verification, draft.map(|d| d.0))?;
        let (rows, prompt) = if let Some((_, rows)) = draft {
            if rows > 16 {
                (workspace::prompt_rows(rows)?, Some((1, 1)))
            } else {
                (workspace::padded_rows(rows)?, None)
            }
        } else {
            (b.physical_rows, b.prompt.as_ref().map(|p| (p.plan.shape().sequences, p.plan.shape().chunks)))
        };
        let scratch = match prompt {
            Some((sequences, chunks)) => Scratch::bind_prompt(self.model, rows, sequences, chunks, self.workspace)?,
            None => Scratch::bind(self.model, rows, self.workspace)?,
        }
        .with_auxiliary(b.zeros, output);
        let round = match (draft, b.prompt) {
            (Some(_), _) => Round::Draft { ids: b.draft_ids, hidden: scratch.get(workspace::Buffer::Hidden)? },
            (_, Some(p)) => Round::Prompt(p.plan, p.tables),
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
        // One retained launch bound; the original valid/total_rows and chunk
        // tables select this Step's live split-K work without patching QMDs.
        if draft.is_some() {
            let tile = self.model.compiled()?.attention(true)?.1;
            // The retained draft shape is padded once. Query tables and
            // sink StoreKV indices still contain only the accepted live rows.
            wave.inputs.summary.rows = wave.scratch.rows();
            wave.inputs.summary.blocks =
                (wave.scratch.rows() * (f.query_heads / f.kv_heads)).div_ceil(tile);
        } else if wave.inputs.summary.partition {
            let tile = self
                .model
                .compiled()?
                .attention(wave.inputs.verification.is_some())?
                .1;
            let partials = wave.scratch.rows() * f.attention_maximum;
            let blocks = partials * (f.query_heads / f.kv_heads).div_ceil(tile);

            wave.inputs.summary.partial_rows = partials;
            wave.inputs.summary.blocks = blocks;
        }
        Ok(wave)
    }
}
