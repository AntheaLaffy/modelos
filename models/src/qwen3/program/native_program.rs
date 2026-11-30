// SPDX-License-Identifier: MIT
//! Original SGLang Qwen calls and copies, one prepared channel Program.
//! Engine still owns placement, upload, readback, cancellation and Commit.
use super::{
    native, overlap, retained_range as range, Compiled, Encoding, Idle, InputUpload, Model,
    Product, Registry, Result, Source, Storage,
};
use modelos_core::{
    gpu::{
        self,
        execution::Key,
        page_tables::Mapping,
        program::{
            CopyOperands, CopySlot, RecordedProgram, RecordedRelocations, RelocationSlot, Sequence,
        },
    },
    Work,
};

// Decode retains its original rule. Automatic single-output prefill uses
// one immutable activation-owned layer table and its canonical last row;
// queued/manual rounds never acquire this additional reuse permission.
fn reusable_shape(
    f: &native::model::ForwardConfig,
    last_rows: &[u32],
    fixed_prefill: bool,
) -> bool {
    f.phase == 1
        || (fixed_prefill
            && f.phase == 0
            && f.outputs == 1
            && f.rows != 0
            && last_rows == [f.rows - 1])
}

impl<'image> Model<'image> {
    /// Compile the original backend's entire forward, gather and sampling plan.
    /// Copy operands use actual Mapping identity and remain borrowed along with
    /// code, staging, Image and the exact original Work. No CE/compute boundary
    /// returns to the CPU, posts a second Op, or produces an intermediate Commit.
    /// All input metadata contents and full kernel operands must be prepared and
    /// owned before the unsafe Submission admission, through the same original Program lifetime.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native<'a>(
        &'a self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Compiled<'a, 'image>> {
        self.compile_native_mode(
            plan, last_rows, registry, storage, key, batch, operands, true, None, false,
        )
    }
    /// Same complete native forward without sampling for a continuation chunk.
    /// This returns the hidden address, never an invented generated token.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_forward<'a>(
        &'a self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Compiled<'a, 'image>> {
        self.compile_native_mode(
            plan, last_rows, registry, storage, key, batch, operands, false, None, false,
        )
    }
    // Retaining an encoding never retains earlier Work or bypasses current
    // Work/geometry/weight validation. Registry/Mapping identities are the
    // same immutable owners as the successfully compiled recipe.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_native<'a>(
        &'a self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'a>,
        idle: Idle<'a, 'image>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        sample: bool,
        upload: Option<InputUpload<'a>>,
        fixed_prefill: bool,
    ) -> Result<Compiled<'a, 'image>> {
        let Idle {
            mut storage,
            encoding,
        } = idle;
        if let Some(input) = &upload {
            input.validate(&storage, operands)?;
        }
        if let Some(encoding) = encoding.filter(|e| {
            sample
                && !storage.initialize_context
                && reusable_shape(&plan.config, last_rows, fixed_prefill)
                && e.signature.as_ref() == Some(&plan.config)
                && e.input.is_some() == upload.is_some()
                && e.timing == storage.timing.map(|t| t.range().address())
                && e._model.same_qwen(self)
                && core::ptr::eq(e.registry.entries, registry.entries)
                && core::ptr::eq(e.registry.functions, registry.functions)
                && core::ptr::eq(e.operands, operands)
        }) {
            self.validate_native_plan(plan, last_rows, batch)?;
            storage.validate()?;
            if let (Some(slot), Some(input)) = (encoding.input, upload) {
                slot.patch(
                    CopyOperands {
                        source: input.source.address(),
                        destination: input.destination.address(),
                        bytes: input.bytes,
                    },
                    storage.push_words,
                )?;
            }
            return Ok(Compiled {
                encoding,
                storage,
                key,
                batch,
                reused: true,
            });
        }
        self.compile_native_mode(
            plan,
            last_rows,
            registry,
            storage,
            key,
            batch,
            operands,
            sample,
            upload,
            fixed_prefill,
        )
    }
    fn validate_native_plan(
        &self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        batch: &[Work],
    ) -> Result<()> {
        let facts = self.facts();
        let f = &plan.config;
        if facts.family != 0 {
            return Err(gpu::Error::Unsupported);
        }
        if batch.is_empty()
            || batch.len() > facts.batch as usize
            || f.outputs as usize != batch.len()
            || last_rows.len() != batch.len()
            || f.layer_count != facts.layers
            || plan.layers.len() != facts.layers as usize
            || [
                f.hidden_size,
                f.intermediate_size,
                f.query_heads,
                f.kv_heads,
                f.head_dim,
                f.vocab_size,
                f.epsilon_bits,
            ] != [
                facts.hidden,
                facts.intermediate,
                facts.query_heads,
                facts.kv_heads,
                facts.head_dim,
                facts.vocab,
                facts.epsilon_bits,
            ]
            || f.rows > facts.rows
            || f.max_sequences > facts.rows
            || f.kv_slots > facts.kv_slots as u64
            || f.attention_maximum > facts.attention_maximum
            || f.embedding != self.embedding().map_err(|_| gpu::Error::Invalid)?.address
            || f.rope != self.rotary().map_err(|_| gpu::Error::Invalid)?.address
            || f.final_norm != self.final_norm().map_err(|_| gpu::Error::Invalid)?.address
            || f.head != self.head().map_err(|_| gpu::Error::Invalid)?.address
        {
            return Err(gpu::Error::Invalid);
        }
        let mut rows = 0u32;
        for (i, work) in batch.iter().enumerate() {
            if work.count == 0
                || work.token >= facts.vocab
                || work
                    .position
                    .checked_add(work.count)
                    .is_none_or(|end| end > facts.sequence)
                || batch[..i]
                    .iter()
                    .any(|old| old.handle == work.handle || old.request == work.request)
            {
                return Err(gpu::Error::Invalid);
            }
            rows = rows.checked_add(work.count).ok_or(gpu::Error::Bounds)?;
            if last_rows[i] != rows - 1
                || ((f.phase == 1 || i < f.decode_rows as usize) && work.count != 1)
            {
                return Err(gpu::Error::Invalid);
            }
        }
        if f.phase == 0
            && (f.decode_rows as usize >= batch.len()
                || batch
                    .iter()
                    .skip(f.decode_rows as usize)
                    .map(|w| w.count)
                    .max()
                    != Some(f.max_extend))
        {
            return Err(gpu::Error::Invalid);
        }
        if rows != f.rows {
            return Err(gpu::Error::Invalid);
        }
        for (i, layer) in plan.layers.iter().enumerate() {
            let actual = self.layer(i as u32).map_err(|_| gpu::Error::Invalid)?;
            if [
                layer.input_norm,
                layer.qkv_weight,
                layer.q_norm,
                layer.k_norm,
                layer.output_weight,
                layer.post_norm,
                layer.gate_up_weight,
                layer.down_weight,
            ] != [
                actual.input_norm.address,
                actual.qkv.address,
                actual.query_norm.address,
                actual.key_norm.address,
                actual.output.address,
                actual.output_norm.address,
                actual.gate_up.address,
                actual.down.address,
            ] {
                return Err(gpu::Error::Invalid);
            }
        }
        Ok(())
    }

    /// Record the same complete sampled native command walk into one
    /// relocatable, caller-charged slot. C3 still owns retention, installation,
    /// binding, launch and drain.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_native_relocatable<'s>(
        &self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'_>,
        storage: &'s mut Storage<'_>,
        batch: &[Work],
        operands: &[&Mapping],
        upload: InputUpload<'_>,
        relocations: &'s mut [RelocationSlot],
    ) -> Result<(RecordedProgram<'s>, RecordedRelocations<'s>, CopySlot)> {
        let ((recorded, relocation), input) = self.encode_native_sequence(
            plan,
            last_rows,
            registry,
            storage,
            batch,
            operands,
            true,
            Some(upload),
            Some(relocations),
            Sequence::finish_relocatable,
        )?;
        Ok((
            recorded,
            relocation.ok_or(gpu::Error::Unsupported)?,
            input.ok_or(gpu::Error::Invalid)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_native_sequence<'s, T>(
        &self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'_>,
        storage: &'s mut Storage<'_>,
        batch: &[Work],
        operands: &[&Mapping],
        sample: bool,
        upload: Option<InputUpload<'_>>,
        relocations: Option<&'s mut [RelocationSlot]>,
        finish: impl FnOnce(Sequence<'s>) -> Result<T>,
    ) -> Result<(T, Option<CopySlot>)> {
        self.validate_native_plan(plan, last_rows, batch)?;
        self.validate_registry(registry)?;
        storage.validate()?;
        if let Some(input) = &upload {
            input.validate(storage, operands)?;
        }
        let descriptors = storage.descriptors;
        let push = storage.push;
        let signal = storage.signal;
        let descriptor_source = storage.descriptor_source;
        let timing = storage.timing;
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
        if let Some(relocations) = relocations {
            sequence = sequence.with_relocations(relocations);
        }
        if let Some(source) = descriptor_source {
            sequence.upload_descriptors(source.address())?;
        }
        if let Some(timing) = timing {
            sequence.time_interval(timing.range().address())?;
        }
        let input = upload
            .map(|data| {
                sequence.copy_slot(
                    data.source.address(),
                    data.destination.address(),
                    data.bytes,
                )
            })
            .transpose()?;
        let mut sink = |op: native::model::Op<'_>| match op {
            native::model::Op::Kernel(call) => {
                let mut found = registry
                    .entries
                    .iter()
                    .filter(|e| e.source().role == call.role.name().as_bytes());
                let entry = found.next().ok_or(gpu::Error::Missing)?;
                // A model-shaped original kernel declares its launch resource
                // requirement in the Image. The legacy factory's byte count
                // only describes its earlier instantiation, not a cap on this
                // kernel. Older records omit the hint (0) and retain that
                // original recipe. ELF, argument and hardware checks stay in
                // the same encoder; no model-size dispatch or new math.
                if found.next().is_some()
                    || entry.resources().parameter_bytes as usize != call.parameters.len()
                {
                    return Err(gpu::Error::Arguments);
                }
                let shared = if entry.source().dynamic_shared != 0 {
                    entry.source().dynamic_shared
                } else {
                    call.shared
                };
                sequence.kernel(
                    &entry.resources(),
                    entry.template(),
                    call.parameters,
                    call.grid,
                    call.block,
                    shared,
                )
            }
            native::model::Op::Copy {
                source,
                destination,
                bytes,
            } => {
                let a = range(operands, source, bytes as u64)?;
                let b = range(operands, destination, bytes as u64)?;
                if overlap(a, b)
                    || [descriptors, push, signal]
                        .into_iter()
                        .chain(timing.map(|t| t.range()))
                        .chain(descriptor_source)
                        .any(|private| overlap(a, private) || overlap(b, private))
                {
                    return Err(gpu::Error::Invalid);
                }
                sequence.copy(source, destination, bytes)
            }
            // No current inference builder emits host writes. They cannot be silently
            // discarded, moved before their dependencies or replaced by device code.
            native::model::Op::Write { .. } => Err(gpu::Error::Unsupported),
        };
        if sample {
            plan.build(last_rows, &mut sink)?;
        } else {
            plan.build_hidden(last_rows, &mut sink)?;
        }
        Ok((finish(sequence)?, input))
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_native_mode<'a>(
        &'a self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        sample: bool,
        upload: Option<InputUpload<'a>>,
        fixed_prefill: bool,
    ) -> Result<Compiled<'a, 'image>> {
        let f = &plan.config;
        let mut storage = storage;
        let (done, input) = self.encode_native_sequence(
            plan,
            last_rows,
            registry,
            &mut storage,
            batch,
            operands,
            sample,
            upload,
            None,
            Sequence::finish,
        )?;
        // A separate immutable CPU source is essential: hardware may write
        // its destination QMD. Every reuse still restores that destination by
        // the original CE prefix, so no device-immutability premise is needed.
        let signature = (sample
            && reusable_shape(f, last_rows, fixed_prefill)
            && !storage.initialize_context
            && storage.descriptor_source.is_some())
        .then_some(*f);
        Ok(Compiled {
            encoding: Encoding {
                _model: Source::Qwen(self),
                registry,
                signature,
                root: done.first_root,
                used: done.bytes,
                words: done.words,
                kernels: done.kernels,
                product: if sample {
                    Product::Tokens(f.tokens)
                } else {
                    Product::Hidden(f.hidden)
                },
                operands,
                roots: done.roots,
                copies: done.copies,
                input,
                timing: storage.timing.map(|t| t.range().address()),
            },
            storage,
            key,
            batch,
            reused: false,
        })
    }
}
