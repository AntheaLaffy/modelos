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
        program::{CopySlot, RelocationSlot, Sequence, StagingLayout, Storage},
        Error, Result,
    },
    image::modules::Registry,
    Work,
};
#[derive(Clone, Copy)]
pub(crate) enum Recipe<'w, 'm, 'a> {
    Decode(&'w Wave<'m, 'a>),
    Prompt(&'w prompt::Wave<'m, 'a>),
    Draft(&'w super::mtp::Draft<'m, 'a>),
}
impl<'w, 'm, 'a> Recipe<'w, 'm, 'a> {
    fn wave(self) -> &'w Wave<'m, 'a> {
        match self {
            Self::Decode(w) => w,
            Self::Prompt(p) => &p.wave,
            Self::Draft(d) => &d.wave,
        }
    }
    fn prompt(self) -> Option<&'w prompt::Wave<'m, 'a>> {
        match self {
            Self::Decode(_) | Self::Draft(_) => None,
            Self::Prompt(p) => Some(p),
        }
    }
    fn draft(self) -> Option<&'w super::mtp::Draft<'m, 'a>> {
        match self {
            Self::Draft(d) => Some(d),
            _ => None,
        }
    }
}
fn clear_copies(n: u64) -> Result<usize> {
    let mut covered = n.min(4096);
    let mut count = 1usize;
    while covered < n {
        covered = covered
            .checked_add(covered.min(n - covered).min(u32::MAX as u64))
            .ok_or(Error::Bounds)?;
        count += 1;
    }
    Ok(count)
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
        let bank = registry.largest_constant_bank().ok_or(Error::Missing)?;
        self.staging_layout_for_bank(bank)
    }

    pub(crate) fn staging_layout_for_bank(&self, bank: usize) -> Result<StagingLayout> {
        let f = self.facts();
        let state = super::state::Layout::for_tokens(self.schema(), 1)?;
        let counts = state.layer_counts();
        let kernels = (counts[0] as usize)
            .checked_mul(24)
            .and_then(|n| (counts[1] as usize).checked_mul(20)?.checked_add(n))
            .and_then(|n| n.checked_add(6))
            .ok_or(Error::Bounds)?;
        let [conv, recurrent] = state.cell_bytes();
        let clears = clear_copies(conv)?
            .checked_add(clear_copies(recurrent)?)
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
        let resets = clear_copies(matrix)?
            .checked_mul(counts[0] as usize)
            .ok_or(Error::Bounds)?;
        let columns = (f.query_heads as u64 * f.head_dim as u64).max(vh as u64 * vd as u64);
        let tails =
            clear_copies(f.rows.min(super::workspace::PROMPT_WAVE_ROWS) as u64 * columns * 2)?
                .checked_mul(f.layers as usize)
                .ok_or(Error::Bounds)?;
        let copies = clears
            .checked_add(resets)
            .and_then(|n| n.checked_add((counts[0] as usize + counts[1] as usize).checked_mul(2)?))
            .and_then(|n| n.checked_add(tails))
            .and_then(|n| n.checked_add(f.batch as usize))
            .and_then(|n| n.checked_add(clear_copies(f.batch as u64 * f.hidden as u64 * 2).ok()?))
            .and_then(|n| n.checked_add(2 + f.batch as usize))
            .ok_or(Error::Bounds)?;
        #[cfg(modelos_observe_stages)]
        let copies = copies
            .checked_add(super::observation::Geometry::of(self.schema())?.count())
            .and_then(|n| n.checked_add(super::observation::PREFILL_VIEWS * 2))
            .ok_or(Error::Bounds)?;
        StagingLayout::for_launches(bank, kernels, kernels, copies)
    }

    /// One target and each Request's original prime/second calls share one
    /// retained Program. Charge their actual source-derived launch bounds.
    pub(crate) fn mtp_program_staging_layout(
        &self,
        registry: Registry<'_>,
    ) -> Result<StagingLayout> {
        let pass = self.staging_layout(registry)?;
        let bank = registry.largest_constant_bank().ok_or(Error::Missing)?;
        self.mtp_staging(pass, bank)
    }

    pub(crate) fn mtp_program_staging_layout_for_bank(&self, bank: usize) -> Result<StagingLayout> {
        let pass = self.staging_layout_for_bank(bank)?;
        self.mtp_staging(pass, bank)
    }

    fn mtp_staging(&self, target: StagingLayout, bank: usize) -> Result<StagingLayout> {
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
        let copies = clears
            .checked_mul(6)
            .and_then(|n| n.checked_add(3))
            .ok_or(Error::Bounds)?;
        let draft = StagingLayout::for_launches(bank, kernels, kernels, copies)?;
        let count = (self.facts().batch as usize)
            .checked_mul(2)
            .ok_or(Error::Bounds)?;
        Ok(StagingLayout {
            descriptors: draft
                .descriptors
                .checked_mul(count)
                .and_then(|n| target.descriptors.checked_add(n))
                .ok_or(Error::Bounds)?,
            push_words: draft
                .push_words
                .checked_mul(count)
                .and_then(|n| target.push_words.checked_add(n))
                .ok_or(Error::Bounds)?,
            kernels: draft
                .kernels
                .checked_mul(count)
                .and_then(|n| target.kernels.checked_add(n))
                .ok_or(Error::Bounds)?,
        })
    }
}
impl<'image> Model<'image> {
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
        if key.program != self.facts().key {
            return Err(Error::Invalid);
        }
        let mut storage = storage;
        let (done, product, _) = self.encode_sequence(
            recipe,
            registry,
            &mut storage,
            batch,
            work,
            operands,
            sample,
            upload,
            None,
            &mut [],
            Sequence::finish,
        )?;
        Ok(Compiled::from_recording(
            Source::Hybrid(self),
            registry,
            storage,
            key,
            batch,
            operands,
            done,
            product,
        ))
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
        storage.validate()?;
        let protected = storage.ranges();
        let timing = storage.timing.map(|timing| timing.range());
        let retained = relocations.is_some();
        let mut sequence = storage.record(relocations)?;
        if let Some(timing) = timing {
            sequence.time_interval(timing.address())?;
        }
        let readback = recipe.wave().scratch.get(Buffer::Tokens)?;
        let (product, count) = self.append_recipe(
            recipe,
            registry,
            &mut sequence,
            batch,
            work,
            operands,
            sample,
            upload,
            retained,
            protected,
            readback,
            copies,
            None,
        )?;
        Ok((finish(sequence)?, product, count))
    }

    /// Append the original model primitives to the caller's single recorder.
    /// The caller controls only declared pass boundaries; there is no second
    /// lowerer, submission path or post-fence graph construction.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_recipe<'a>(
        &self,
        recipe: Recipe<'_, '_, 'a>,
        registry: Registry<'a>,
        sequence: &mut Sequence<'_>,
        batch: &[Work],
        work: &[Work],
        operands: &[&Mapping],
        sample: bool,
        upload: Option<InputUpload<'_>>,
        retained: bool,
        protected: impl Iterator<Item = modelos_core::memory::state::transfer::MappedRange<'a>> + Clone,
        readback: modelos_core::memory::state::transfer::MappedRange<'a>,
        copies: &mut [MaybeUninit<CopySlot>],
        tail: Option<&modelos_core::gpu::program::CoherentFlag<'_>>,
    ) -> Result<(Product, usize)> {
        let wave = recipe.wave();
        let prompt = recipe.prompt();
        let draft = recipe.draft();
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
            if data.bytes == 0
                || u64::from(data.bytes) > data.source.bytes()
                || u64::from(data.bytes) > data.destination.bytes()
                || data.source.overlaps(data.destination)
                || [data.source, data.destination].iter().any(|data| {
                    !operands.iter().any(|m| core::ptr::eq(*m, data.mapping()))
                        || protected.clone().any(|private| data.overlaps(private))
                })
            {
                return Err(Error::Invalid);
            }
        }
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
        let histories = if copies.is_empty() {
            None
        } else {
            Some(wave.scratch.get(Buffer::MtpTarget)?)
        };
        let hidden_bytes = wave.state_layout.hidden_row_bytes();
        let history_count = if wave.inputs.verification.is_some() {
            work.iter().map(|w| w.count as usize).sum()
        } else {
            work.len()
        };
        let mut sink = |command: Command<'_>| -> Result<()> {
            if let Command::Copy {
                source,
                destination,
                bytes,
            } = command
            {
                let a = retained_range(operands, source, bytes as u64)?;
                let b = retained_range(operands, destination, bytes as u64)?;
                if a.overlaps(b) || protected.clone().any(|p| a.overlaps(p) || b.overlaps(p)) {
                    return Err(Error::Invalid);
                }
            }
            let history = if let Command::Copy {
                source,
                destination,
                bytes,
            } = command
            {
                histories.is_some_and(|range| {
                    destination >= wave.state.address()
                        && destination
                            .checked_add(u64::from(bytes))
                            .is_some_and(|end| end <= wave.state.address() + wave.state.bytes())
                        && source >= range.address()
                        && source
                            .checked_add(u64::from(bytes))
                            .is_some_and(|end| end <= range.address() + range.bytes())
                        && u64::from(bytes) == hidden_bytes
                })
            } else {
                false
            };
            // A hidden-only target ends in COPY. Its H must come from the
            // final transfer, not from the earlier final-normalization QMD.
            let copied = if history && copy_count == history_count && tail.is_some() {
                let Command::Copy {
                    source,
                    destination,
                    bytes,
                } = command
                else {
                    unreachable!()
                };
                Some(sequence.copy(source, destination, bytes, tail)?)
            } else {
                command.record(self.directory(), registry, sequence)?
            };
            if history {
                copies
                    .get_mut(copy_count)
                    .ok_or(Error::Bounds)?
                    .write(copied.ok_or(Error::Invalid)?);
                copy_count += 1;
            }
            if let Command::Kernel(kernel) = command {
                if retained && kernel.op == super::Op::ArgMax {
                    sequence.readback_argument(
                        crate::qwen3::native::tensor::ARGMAX_OUTPUT_OFFSET,
                        readback,
                        u64::from(if wave.scratch.layout().is_prompt() {
                            wave.scratch.sample()?.rows()
                        } else {
                            wave.scratch.rows()
                        }) * 8,
                    )?;
                }
            }
            Ok(())
        };
        if let Some(d) = draft {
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
        let product = if sample {
            Product::Tokens(wave.scratch.get(Buffer::Tokens)?.address())
        } else {
            Product::Hidden(wave.scratch.get(Buffer::Hidden)?.address())
        };
        Ok((product, copy_count))
    }
}
