// SPDX-License-Identifier: MIT
//! Hybrid recipes produce the same retained native Program/Submission/Step.
//! No channel, queue, Memory owner, execution loop or GPU kernel is added.
use super::{commands::Command, forward::Wave, prompt, workspace::Buffer, Model};
use crate::qwen3::program::{retained_range, Compiled, Idle, InputUpload, Product, Source};
use core::mem::MaybeUninit;
use modelos_core::{
    gpu::{
        execution::Key,
        page_tables::Mapping,
        program::{CopySlot, RecordedProgram, RelocationSlot, Sequence, StagingLayout, Storage},
        Error, Result,
    },
    image::modules::Registry,
    Work,
};
#[derive(Clone, Copy)]
enum Recipe<'w, 'm, 'a> {
    Decode(&'w Wave<'m, 'a>),
    Prompt(&'w prompt::Wave<'m, 'a>),
    Draft(
        &'w super::mtp::Draft<'m, 'a>,
        &'w [(u32, u32)],
        Option<modelos_core::memory::state::transfer::MappedRange<'a>>,
    ),
}
impl<'w, 'm, 'a> Recipe<'w, 'm, 'a> {
    fn wave(self) -> &'w Wave<'m, 'a> {
        match self {
            Self::Decode(w) => w,
            Self::Prompt(p) => &p.wave,
            Self::Draft(d, _, _) => &d.wave,
        }
    }
    fn prompt(self) -> Option<&'w prompt::Wave<'m, 'a>> {
        match self {
            Self::Decode(_) | Self::Draft(_, _, _) => None,
            Self::Prompt(p) => Some(p),
        }
    }
    fn draft(self) -> Option<&'w super::mtp::Draft<'m, 'a>> {
        match self {
            Self::Draft(d, _, _) => Some(d),
            _ => None,
        }
    }
}
impl Model<'_> {
    pub fn validate_registry(&self, registry: Registry<'_>) -> Result<()> {
        let d = self.directory();
        if registry.entries.len() + registry.functions.len() != d.metadata().program_count as usize
        {
            return Err(Error::Missing);
        }
        for p in d.programs() {
            let p = p.map_err(|_| Error::Invalid)?;
            let count = if p.function_only {
                registry
                    .functions
                    .iter()
                    .filter(|f| f.source() == p)
                    .count()
            } else {
                registry.entries.iter().filter(|e| e.source() == p).count()
            };
            if count != 1 {
                return Err(Error::Missing);
            }
        }
        for f in registry.functions {
            if registry.functions.iter().any(|other| {
                other.source().entry == f.source().entry && other.address() != f.address()
            }) {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
    /// Cover decode and full prompt recipes, including bounded matrix/head
    /// padding and conservative cold-state clears for every retained row.
    pub fn staging_layout(&self, registry: Registry<'_>) -> Result<StagingLayout> {
        self.validate_registry(registry)?;
        let bank = registry
            .entries
            .iter()
            .map(|e| e.resources().constant0_bytes)
            .max()
            .ok_or(Error::Missing)?;
        self.staging_layout_for_bank(bank)
    }

    pub(crate) fn staging_layout_for_bank(&self, bank: usize) -> Result<StagingLayout> {
        let f = self.facts();
        let counts = super::state::Layout::for_tokens(self.schema(), 1)?.layer_counts();
        let kernels = (counts[0] as usize)
            .checked_mul(24)
            .and_then(|n| (counts[1] as usize).checked_mul(20)?.checked_add(n))
            .and_then(|n| n.checked_add(6))
            .ok_or(Error::Bounds)?;
        let [conv, recurrent] = super::state::Layout::for_tokens(self.schema(), 1)?.cell_bytes();
        let copies_for = |n: u64| -> Result<usize> {
            let mut covered = n.min(4096);
            let mut count = 1usize;
            while covered < n {
                covered = covered
                    .checked_add(covered.min(n - covered).min(u32::MAX as u64))
                    .ok_or(Error::Bounds)?;
                count += 1;
            }
            Ok(count)
        };
        let clears = copies_for(conv)?
            .checked_add(copies_for(recurrent)?)
            .and_then(|n| n.checked_mul(counts[0] as usize))
            .and_then(|n| n.checked_mul(f.batch as usize))
            .ok_or(Error::Bounds)?;
        let [_, vh, _, vd, _] = self.schema().linear_geometry()?;
        let chunk = self.compiled()?.prefill(self.schema())?.1.chunk;
        let matrix = u64::from(f.rows.min(super::workspace::PROMPT_WAVE_ROWS))
            .checked_mul(u64::from(vh))
            .and_then(|n| n.checked_mul(u64::from(chunk)))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)?;
        let resets = copies_for(matrix)?
            .checked_mul(counts[0] as usize)
            .ok_or(Error::Bounds)?;
        let columns = (f.query_heads as u64 * f.head_dim as u64).max(vh as u64 * vd as u64);
        let tails =
            copies_for(f.rows.min(super::workspace::PROMPT_WAVE_ROWS) as u64 * columns * 2)?
                .checked_mul(f.layers as usize)
                .ok_or(Error::Bounds)?;
        let copies = clears
            .checked_add(resets)
            .and_then(|n| n.checked_add((counts[0] as usize + counts[1] as usize).checked_mul(2)?))
            .and_then(|n| n.checked_add(tails))
            .and_then(|n| n.checked_add(f.batch as usize))
            .and_then(|n| n.checked_add(copies_for(f.batch as u64 * f.hidden as u64 * 2).ok()?))
            .and_then(|n| n.checked_add(2 + f.batch as usize))
            .ok_or(Error::Bounds)?;
        #[cfg(modelos_observe_stages)]
        let copies = copies
            .checked_add(super::observation::Geometry::of(self.schema())?.count())
            .and_then(|n| n.checked_add(super::observation::PREFILL_VIEWS * 2))
            .ok_or(Error::Bounds)?;
        StagingLayout::for_launches(bank, kernels, kernels, copies)
    }

    /// Target, prime and second are retained in one MTP Program. Each source
    /// pass may consume the original recorder's full bounded arena.
    pub(crate) fn mtp_program_staging_layout(
        &self,
        registry: Registry<'_>,
    ) -> Result<StagingLayout> {
        let pass = self.staging_layout(registry)?;
        Self::three_pass_staging(pass)
    }

    pub(crate) fn mtp_program_staging_layout_for_bank(&self, bank: usize) -> Result<StagingLayout> {
        let pass = self.staging_layout_for_bank(bank)?;
        Self::three_pass_staging(pass)
    }

    fn three_pass_staging(pass: StagingLayout) -> Result<StagingLayout> {
        Ok(StagingLayout {
            descriptors: pass.descriptors.checked_mul(3).ok_or(Error::Bounds)?,
            push_words: pass.push_words.checked_mul(3).ok_or(Error::Bounds)?,
            kernels: pass.kernels.checked_mul(3).ok_or(Error::Bounds)?,
        })
    }
}
impl<'image> Model<'image> {
    /// Reuse the same fenced Step's recorder for shifted MTP inputs. The
    /// optional gather preserves true/preceding hidden rows across shapes;
    /// selected state copies precede drafting and the final Memory Commit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_draft<'a>(
        &'a self,
        draft: &super::mtp::Draft<'_, 'a>,
        registry: Registry<'a>,
        idle: Idle<'a, 'image>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        upload: Option<InputUpload<'a>>,
        promote: &[(u32, u32)],
        gather: modelos_core::memory::state::transfer::MappedRange<'a>,
        sample: bool,
    ) -> Result<Compiled<'a, 'image>> {
        self.compile_mode(
            Recipe::Draft(draft, promote, Some(gather)),
            registry,
            idle.into_storage(),
            key,
            batch,
            batch,
            operands,
            sample,
            upload,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_wave<'a>(
        &'a self,
        wave: &Wave<'_, 'a>,
        registry: Registry<'a>,
        idle: Idle<'a, 'image>,
        key: Key,
        batch: &'a [Work],
        work: &[Work],
        operands: &'a [&'a Mapping],
        sample: bool,
        upload: Option<InputUpload<'a>>,
    ) -> Result<Compiled<'a, 'image>> {
        self.compile_mode(
            Recipe::Decode(wave),
            registry,
            idle.into_storage(),
            key,
            batch,
            work,
            operands,
            sample,
            upload,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_prompt<'a>(
        &'a self,
        wave: &prompt::Wave<'_, 'a>,
        registry: Registry<'a>,
        idle: Idle<'a, 'image>,
        key: Key,
        batch: &'a [Work],
        work: &[Work],
        operands: &'a [&'a Mapping],
        sample: bool,
        upload: Option<InputUpload<'a>>,
    ) -> Result<Compiled<'a, 'image>> {
        self.compile_mode(
            Recipe::Prompt(wave),
            registry,
            idle.into_storage(),
            key,
            batch,
            work,
            operands,
            sample,
            upload,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn compile_mode<'a>(
        &'a self,
        recipe: Recipe<'_, '_, 'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        work: &[Work],
        operands: &'a [&'a Mapping],
        sample: bool,
        upload: Option<InputUpload<'a>>,
    ) -> Result<Compiled<'a, 'image>> {
        if key.program != self.facts().key { return Err(Error::Invalid); }
        let mut storage = storage;
        let (done, product, _) = self.encode_sequence(
            recipe, registry, &mut storage, batch, work, operands,
            sample, upload, None, &mut [], Sequence::finish,
        )?;
        Ok(Compiled::from_recording(
            Source::Hybrid(self), registry, storage, key, batch, operands, done, product,
        ))
    }

    /// Record the complete target with the same validated original encoder.
    /// The retained slot owns all mutable commands; metadata and readback are
    /// the only per-Step data ports.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_target_relocatable<'s, 'a>(
        &self,
        wave: &Wave<'_, 'a>,
        registry: Registry<'a>,
        storage: &'s mut Storage<'_>,
        batch: &[Work],
        operands: &[&Mapping],
        upload: InputUpload<'_>,
        relocations: &'s mut [RelocationSlot],
        copies: &mut [MaybeUninit<CopySlot>],
    ) -> Result<(RecordedProgram<'s>, usize)> {
        if copies.len() < batch.len() + 1 { return Err(Error::Bounds); }
        let (recorded, _, count) = self.encode_sequence(
            Recipe::Decode(wave), registry, storage, batch, batch,
            operands, true, Some(upload), Some(relocations), copies, Sequence::finish_template,
        )?;
        if count != batch.len() + 1 { return Err(Error::Invalid); }
        Ok((recorded, count))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_sequence<'s, 'a, T>(
        &self,
        recipe: Recipe<'_, '_, 'a>,
        registry: Registry<'a>,
        storage: &'s mut Storage<'_>,
        batch: &[Work],
        work: &[Work],
        operands: &[&Mapping],
        sample: bool,
        upload: Option<InputUpload<'_>>,
        relocations: Option<&'s mut [RelocationSlot]>,
        copies: &mut [MaybeUninit<CopySlot>],
        finish: impl FnOnce(Sequence<'s>) -> Result<T>,
    ) -> Result<(T, Product, usize)> {
        let wave = recipe.wave();
        let prompt = recipe.prompt();
        let draft = recipe.draft();
        let (promote, gather) = match recipe {
            Recipe::Draft(_, promote, gather) => (promote, gather),
            _ => (&[][..], None),
        };
        if let Some(p) = prompt {
            if p.plan.shape().sequences as usize != work.len() {
                return Err(Error::Invalid);
            }
            for (i, w) in work.iter().enumerate() {
                let row = p.plan.request(i as u32)?;
                if row.slot != wave.state_layout.canonical_slot(w.handle.slot)?
                    || row.tokens != w.count
                    || row.has_initial != (w.position != 0)
                {
                    return Err(Error::Invalid);
                }
            }
        } else {
            // The retained engine batch can also contain already verified
            // outputs; only current query rows occupy the GPU matrix.
            let logical = wave.inputs.summary.rows;
            let physical = if draft.is_some() && logical > 16 {
                super::workspace::prompt_rows(logical)?
            } else {
                super::workspace::padded_rows(logical)?
            };
            if physical != wave.scratch.rows()
                || (draft.is_none()
                    && wave.inputs.verification.is_none()
                    && work.iter().any(|w| w.count != 1))
            {
                return Err(Error::Invalid);
            }
        }
        if !core::ptr::eq(self, wave.model)
            || work.iter().any(|w| {
                !batch
                    .iter()
                    .any(|parent| parent.handle == w.handle && parent.request == w.request)
            })
            || work.iter().any(|w| {
                w.count == 0
                    || w.handle.generation == 0
                    || w.request == 0
                    || w.position
                        .checked_add(w.count)
                        .is_none_or(|end| end > self.facts().sequence)
            })
            || (draft.is_none()
                && (wave.initialize_slots.len() != work.iter().filter(|w| w.position == 0).count()
                    || work
                        .iter()
                        .filter(|w| w.position == 0)
                        .any(|w| !wave.initialize_slots.contains(&w.handle.slot))))
        {
            return Err(Error::Invalid);
        }
        if draft.is_some() && !wave.initialize_slots.is_empty() {
            return Err(Error::Invalid);
        }
        self.validate_registry(registry)?;
        storage.validate()?;
        for required in self
            .mappings()
            .chain([
                wave.state.mapping(),
                wave.scratch.range().mapping(),
                wave.scratch.get(Buffer::Zeros)?.mapping(),
                wave.scratch.get(Buffer::Tokens)?.mapping(),
                wave.inputs.ids.mapping(),
                wave.inputs.positions.mapping(),
                wave.inputs.gdn_indices.mapping(),
                wave.inputs.store_indices.mapping(),
                wave.inputs.expert_mask.mapping(),
                wave.inputs.tables.query_indptr.mapping(),
                wave.inputs.tables.kv_indptr.mapping(),
                wave.inputs.tables.indices.mapping(),
                wave.inputs.tables.last_page.mapping(),
                wave.inputs.tables.requests.mapping(),
                wave.inputs.tables.query_tiles.mapping(),
                wave.inputs.tables.kv_tiles.mapping(),
                wave.inputs.tables.merge_indptr.mapping(),
                wave.inputs.tables.output_indptr.mapping(),
                wave.inputs.tables.valid.mapping(),
                wave.inputs.tables.chunk_size.mapping(),
                wave.inputs.tables.total_rows.mapping(),
            ])
            .chain(prompt.into_iter().flat_map(|p| {
                [
                    p.tables.indices.mapping(),
                    p.tables.has_initial.mapping(),
                    p.tables.indptr.mapping(),
                    p.tables.chunk_indices.mapping(),
                    p.tables.chunk_offsets.mapping(),
                ]
            }))
            .chain(wave.inputs.verification.into_iter().flat_map(|v| {
                [
                    v.state_indices.mapping(),
                    v.cu_seqlens.mapping(),
                    v.accepted.mapping(),
                ]
            }))
            .chain(gather.into_iter().map(|v| v.mapping()))
            .chain(
                draft
                    .into_iter()
                    .flat_map(|d| [d.ids.mapping(), d.hidden.mapping()]),
            )
        {
            if !operands.iter().any(|m| core::ptr::eq(*m, required)) {
                return Err(Error::Missing);
            }
        }
        if let Some(data) = &upload {
            data.validate(storage, operands)?;
        }
        let descriptors = storage.descriptors;
        let push = storage.push;
        let signal = storage.signal;
        let descriptor_source = storage.descriptor_source;
        let timing = storage.timing.map(|timing| timing.range());
        let mut sequence = Sequence::new(
            &mut *storage.descriptor_bytes,
            descriptors.address(),
            &mut *storage.push_words,
            &storage.windows,
            &storage.local,
            signal.address(),
            storage.value,
            storage.initialize_context,
        )?;

        let retained = relocations.is_some();
        if let Some(relocations) = relocations {
            sequence = sequence.with_relocations(relocations);
        }
        if let Some(source) = descriptor_source {
            sequence.upload_descriptors(source.address())?;
        }
        if let Some(timing) = timing {
            sequence.time_interval(timing.address())?;
        }
        let mut copy_count = 0;
        if let Some(data) = upload {
            let copy = sequence.copy(
                data.source.address(), data.destination.address(), data.bytes, None,
            )?;
            if let Some(port) = copies.first_mut() {
                port.write(copy);
                copy_count = 1;
            }
        }
        let histories = if copies.is_empty() { None } else { Some(wave.scratch.get(Buffer::MtpTarget)?) };
        let hidden_bytes = wave.state_layout.hidden_row_bytes();
        let mut sink = |command: Command<'_>| -> Result<()> {
            if let Command::Copy {
                source,
                destination,
                bytes,
            } = command
            {
                let a = retained_range(operands, source, bytes as u64)?;
                let b = retained_range(operands, destination, bytes as u64)?;
                if a.overlaps(b)
                    || [descriptors, push, signal]
                        .into_iter()
                        .chain(descriptor_source)
                        .chain(timing)
                        .any(|p| a.overlaps(p) || b.overlaps(p))
                {
                    return Err(Error::Invalid);
                }
            }
            let copied = command.record(self.directory(), registry, &mut sequence)?;
            if let Command::Copy { source, destination, bytes } = command {
                if histories.is_some_and(|range| {
                    destination >= wave.state.address()
                        && destination.checked_add(u64::from(bytes)).is_some_and(|end| end <= wave.state.address() + wave.state.bytes())
                        && source >= range.address()
                        && source.checked_add(u64::from(bytes)).is_some_and(|end| end <= range.address() + range.bytes())
                        && u64::from(bytes) == hidden_bytes
                }) {
                    copies.get_mut(copy_count).ok_or(Error::Bounds)?
                        .write(copied.ok_or(Error::Invalid)?);
                    copy_count += 1;
                }
            }
            if let Command::Kernel(kernel) = command {
                if retained && kernel.op == super::Op::ArgMax {
                    let output = wave.scratch.get(Buffer::Tokens)?;
                    sequence.readback_argument(
                        crate::qwen3::native::tensor::ARGMAX_OUTPUT_OFFSET,
                        output,
                        u64::from(wave.scratch.rows()) * 8,
                    )?;
                }
            }
            Ok(())
        };
        if let Some(d) = draft {
            wave.state_layout
                .promote_mtp(self.schema(), wave.state, promote, &mut sink)?;
            if let Some(source) = gather {
                if source.address() != d.hidden.address() {
                    sink(Command::Copy {
                        source: source.address(),
                        destination: d.hidden.address(),
                        bytes: u32::try_from(source.bytes()).map_err(|_| Error::Bounds)?,
                    })?;
                }
            }
            if sample {
                d.build(&mut sink)?;
            } else {
                d.build_hidden(&mut sink)?;
            }
        } else if let Some(p) = prompt {
            if sample {
                p.build(&mut sink)?;
            } else {
                p.build_hidden(&mut sink)?;
            }
        } else if sample {
            wave.build(&mut sink)?;
        } else {
            wave.build_hidden(&mut sink)?;
        }
        let done = finish(sequence)?;
        let product = if sample {
            Product::Tokens(wave.scratch.get(Buffer::Tokens)?.address())
        } else {
            Product::Hidden(wave.scratch.get(Buffer::Hidden)?.address())
        };
        Ok((done, product, copy_count))
    }
}
