// SPDX-License-Identifier: MIT
//! Hybrid live operands for the existing native compiler. No execution owner.
use super::{
    binding::Layer, forward::Wave, layers::Scratch, metadata::Port, prompt, sampling, state,
    workspace, Model,
};
use crate::qwen3::{
    native::metadata::{KvAssignment, Metadata},
    program::InputUpload,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{Error, Result},
    Work,
};
#[derive(Clone, Copy)]
pub struct Rounds<'a> {
    pub(crate) model: &'a Model<'a>,
    pub(crate) workspace: MappedRange<'a>,
    pub(crate) state: MappedRange<'a>,
    pub(crate) metadata: &'a Port<'a>,
    layers: &'a [Layer<'a>],
    layout: state::Layout,
    device: sampling::Device,
}
pub(crate) enum Recipe<'a> {
    Decode(Wave<'a, 'a>),
    Prompt(prompt::Wave<'a, 'a>),
}
pub(crate) struct Prepared<'a> {
    pub wave: Recipe<'a>,
    pub upload: Option<InputUpload<'a>>,
}
impl<'a> Rounds<'a> {
    /// # Safety
    /// All mappings/aliases and original code/data are initialized/fenced.
    /// Layers and metadata live in the one pinned argument frame. Only the
    /// existing idle compiler may write metadata/scratch between drained Steps.
    /// State is the exact Memory pool with exclusive Request row-slot leases.
    pub unsafe fn after_mapping(
        model: &'a Model<'a>,
        layers: &'a [Layer<'a>],
        workspace: MappedRange<'a>,
        state: MappedRange<'a>,
        metadata: &'a Port<'a>,
        kv_slots: u32,
        device: sampling::Device,
    ) -> Result<Self> {
        let layout = state::Layout::for_tokens(
            model.schema(),
            kv_slots.checked_sub(1).ok_or(Error::Bounds)?,
        )?;
        if layers.len() != model.facts().layers as usize
            || state.bytes() < layout.bytes()
            || !metadata
                .kv()
                .head(state.bytes())
                .is_ok_and(|kv| state.same_bytes(kv))
            || metadata.tokens() != layout.kv_tokens()
            || device.compute_units == 0
            || device.max_threads_per_sm == 0
        {
            return Err(Error::Invalid);
        }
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
    /// The KV's one range over every extent, which each assignment binds.
    pub(crate) fn kv(&self) -> MappedRange<'a> {
        self.metadata.kv()
    }
    pub(crate) fn geometry(&self) -> state::Layout {
        self.layout
    }
    /// # Safety
    /// Same idle-owner and exact reservation retention contract as Port::prepare.
    /// This creates argument bytes only; no writer, Version or fence is created.
    pub(crate) unsafe fn prepare(
        &self,
        work: &[Work],
        prompt_words: &[u32],
        assignments: &[KvAssignment<'a>],
        decode_rows: u32,
        output: MappedRange<'a>,
    ) -> Result<Prepared<'a>> {
        self.prepare_target(
            work,
            prompt_words,
            assignments,
            decode_rows,
            output,
            None,
            None,
        )
    }
    /// Full verifier occupancy has no proposal rows and no drafting passes.
    /// Pad the original split-attention launch to its declared table capacity;
    /// the original valid mask excludes unused CTAs. Current indptr, indices,
    /// chunk size and valid entries remain per-Step metadata.
    pub(crate) unsafe fn prepare_full_target(
        &self,
        work: &[Work],
        prompt_words: &[u32],
        assignments: &[KvAssignment<'a>],
        output: MappedRange<'a>,
    ) -> Result<Prepared<'a>> {
        if work.len() != super::arch::MTP_TARGET_ROWS as usize
            || self.model.facts().batch != super::arch::MTP_TARGET_ROWS
            || work.iter().enumerate().any(|(slot, w)| {
                w.handle.slot as usize != slot || w.count != 1 || w.position == 0
            })
        {
            return Err(Error::Unsupported);
        }
        let mut prepared = self.prepare(
            work, prompt_words, assignments, work.len() as u32, output,
        )?;
        let Recipe::Decode(wave) = &mut prepared.wave else {
            return Err(Error::Invalid);
        };
        let f = self.model.facts();
        let tile = self.model.compiled()?.attention(false)?.1;
        let tiles = (f.query_heads / f.kv_heads).div_ceil(tile);
        // The original binary-search planner fits two CTAs per SM across KV
        // heads, unless the mandatory one-chunk-per-request floor is wider.
        // Retain that bound, rather than launching the full context ceiling.
        let scheduled = self.device.compute_units.checked_mul(2).ok_or(Error::Bounds)?
            / f.kv_heads / tiles;
        let partials = f.batch.checked_mul(f.attention_maximum).ok_or(Error::Bounds)?
            .min(scheduled.max(f.batch));
        let blocks = partials.checked_mul(tiles).ok_or(Error::Bounds)?;
        if !wave.inputs.summary.partition
            || wave.inputs.summary.blocks > blocks
            || wave.inputs.summary.partial_rows > partials
            || wave.inputs.tables.valid.bytes() < u64::from(blocks)
        {
            return Err(Error::Bounds);
        }
        wave.inputs.summary.blocks = blocks;
        wave.inputs.summary.partial_rows = partials;
        Ok(prepared)
    }
    /// Same retained owner as prepare; verification IDs are already known
    /// proposals for these exact reservations, not another Work/Step owner.
    pub(crate) unsafe fn prepare_target(
        &self,
        work: &[Work],
        prompt_words: &[u32],
        assignments: &[KvAssignment<'a>],
        decode_rows: u32,
        output: MappedRange<'a>,
        verification: Option<super::metadata::Verification<'_>>,
        step: Option<u64>,
    ) -> Result<Prepared<'a>> {
        let f = self.model.facts();
        let common = Metadata {
            work,
            decode_rows: if verification.is_some() {
                0
            } else {
                decode_rows
            },
            vocabulary: f.vocab,
            context: f.sequence,
            kv_slots: self.layout.kv_tokens() as u64 + 1,
            prompt_words,
            prompt_stride: f.sequence,
            assignments,
        };
        // Prompt retains the original direct EXTEND recipe. Generated Decode
        // uses the original graph planner's split-KV and merge, including its
        // single-chunk case; direct full-context reduction rounds differently.
        let chunk = if (decode_rows as usize) < work.len() {
            None
        } else {
            let tile = self.model.compiled()?.attention(verification.is_some())?.1;
            let requests = u32::try_from(work.len()).map_err(|_| Error::Bounds)?;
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
            )?)
        };
        let prepared = match verification {
            Some(v) => self.metadata.prepare_verification(common, v, chunk)?,
            None => match step {
                Some(step) => self.metadata.prepare_for_step(common, step)?,
                None => self.metadata.prepare(common, chunk)?,
            },
        };
        let b = prepared.bound;
        let scratch = match b.prompt.as_ref() {
            Some(p) => Scratch::bind_prompt(
                self.model,
                b.physical_rows,
                p.plan.shape().sequences,
                p.plan.shape().chunks,
                self.workspace,
            )?,
            None => Scratch::bind(self.model, b.physical_rows, self.workspace)?,
        }
        .with_auxiliary(b.zeros, output)?;
        let upload = prepared.publication.map(|_| InputUpload {
            source: self.metadata.source(),
            destination: self.metadata.destination(),
            bytes: prepared.bytes as u32,
        });
        let wave = Wave {
            model: self.model,
            layers: self.layers,
            scratch,
            state_layout: self.layout,
            state: self.state,
            inputs: b.inputs,
            device: self.device,
            initialize_slots: b.initial_slots,
        };
        let wave = match b.prompt {
            Some(p) => Recipe::Prompt(prompt::Wave {
                wave,
                plan: p.plan,
                tables: p.tables,
            }),
            None => Recipe::Decode(wave),
        };
        Ok(Prepared { wave, upload })
    }
    /// Shifted MTP inputs between successful fences of the existing Step.
    pub(crate) unsafe fn prepare_draft(
        &self,
        work: Work,
        assignment: &[KvAssignment<'a>],
        tokens: &[u32],
        serial: u64,
        output: MappedRange<'a>,
    ) -> Result<(super::mtp::Draft<'a, 'a>, Option<InputUpload<'a>>)> {
        let f = self.model.facts();
        let common = Metadata {
            work: core::slice::from_ref(&work),
            decode_rows: 0,
            vocabulary: f.vocab,
            context: f.sequence,
            kv_slots: self.layout.kv_tokens() as u64 + 1,
            prompt_words: &[],
            prompt_stride: f.sequence,
            assignments: assignment,
        };
        let prepared = self.metadata.prepare_draft(
            common,
            super::metadata::Draft {
                tokens,
                step: serial,
            },
        )?;
        let b = prepared.bound;
        let scratch = if b.physical_rows > 16 {
            Scratch::bind_prompt(self.model, b.physical_rows, 1, 1, self.workspace)?
        } else {
            Scratch::bind(self.model, b.physical_rows, self.workspace)?
        }
        .with_auxiliary(b.zeros, output)?;
        let hidden = scratch.get(workspace::Buffer::Hidden)?;
        let wave = Wave {
            model: self.model,
            layers: self.layers,
            scratch,
            state_layout: self.layout,
            state: self.state,
            inputs: b.inputs,
            device: self.device,
            initialize_slots: &[],
        };
        let upload = prepared.publication.map(|_| InputUpload {
            source: self.metadata.source(),
            destination: self.metadata.destination(),
            bytes: prepared.bytes as u32,
        });
        Ok((
            super::mtp::Draft {
                wave,
                ids: b.draft_ids,
                hidden,
            },
            upload,
        ))
    }
}

/// Shared greedy accepted-prefix mechanism; retained at this public path.
pub use crate::verify::accepted_prefix;

#[cfg(test)]
mod tests {
    use super::accepted_prefix;

    #[test]
    fn greedy_verification_retains_the_matching_prefix_and_one_target_sample() {
        assert_eq!(accepted_prefix(&[11, 12], &[99, 12, 13]), Ok(1));
        assert_eq!(accepted_prefix(&[11, 12], &[11, 99, 13]), Ok(2));
        assert_eq!(accepted_prefix(&[11, 12], &[11, 12, 13]), Ok(3));
        // A later match cannot bridge an earlier rejection.
        assert_eq!(accepted_prefix(&[11, 11], &[99, 11, 13]), Ok(1));
        assert_eq!(accepted_prefix(&[], &[13]), Ok(1));
        assert!(accepted_prefix(&[11, 12], &[11, 12]).is_err());
    }
}
