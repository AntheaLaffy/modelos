// SPDX-License-Identifier: MIT
//! Retained model compiler resources on the ONE Engine/Step/GpuDevice path.
//! No allocator, IO loop, fake activation or model-specific GPU implementation.
use crate::{
    gpu::{
        channel::Channel,
        checkpoint::MappedRange,
        execution::{Flight, GpuDevice, Key},
        page_tables::Mapping,
        program::{overlap, Storage},
    },
    models::qwen3::{
        self,
        native::{model, vllm_forward, vllm_output},
        program::{Compiled, Product, Registry},
    },
    ActivationState, ActivationStep, Error, Image, Phase, Result, Work,
};
use core::cell::UnsafeCell;
mod inputs;
pub use inputs::{Inputs, InputsLayout};
mod native_inputs;
pub use native_inputs::NativeInputs;
mod native_rounds;
pub use native_rounds::NativeRounds;
mod vllm_inputs;
pub use vllm_inputs::{VllmInputLayout, VllmInputs};

/// Original architecture data for ONE current round. The owner prepares actual
/// operands and KV reservations; native token/causal payload is written from
/// owned prompts on submit. Other variants require their fenced metadata.
/// The compiler rechecks exact normalized Work.
/// These descriptors are not cached Steps, precompiled shapes or callbacks.
#[derive(Clone, Copy)]
pub enum Plan<'a> {
    Native {
        forward: &'a model::Forward<'a>,
        last_rows: &'a [u32],
        sample: bool,
        /// Actual coherent input buffer and Memory-reserved KV tokens.
        inputs: &'a NativeInputs<'a>,
    },
    Vllm {
        forward: &'a vllm_forward::Forward<'a>,
        greedy: Option<&'a vllm_output::Greedy>,
        packed: Option<u32>,
        /// Charged frame for the existing paged serializer and frozen layer views.
        inputs: &'a VllmInputs<'a>,
    },
}
#[derive(Clone, Copy)]
/// Immutable arguments for one normalized model round, not scheduler prompts.
pub struct Round<'a> {
    /// Model phase after separating prefill from decode-only work.
    pub phase: Phase,
    /// Each count is this round's actual row count. Scheduler full prompt
    /// counts are converted in its retained Task arena before exact matching.
    pub work: &'a [Work],
    /// Original model operands prepared and fenced by the owner.
    pub plan: Plan<'a>,
}

/// GPU writes token i64 cells directly into a retained coherent RAM Object.
/// Reading after the native final release needs no unaccounted GPU download.
pub struct Readback<'a> {
    range: MappedRange<'a>,
    cpu: &'a [UnsafeCell<i64>],
}
impl<'a> Readback<'a> {
    /// # Safety
    /// cpu aliases exactly range in SYS-coherent RAM after its MMU fence.
    /// Retain the Object/assignment and exclude unrelated writers through every
    /// accepted Step's drainage, even on cancellation/error/quarantine/drop.
    pub unsafe fn after_mapping(
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<i64>],
    ) -> Result<Self> {
        if cpu.is_empty()
            || range.address() & 7 != 0
            || cpu
                .len()
                .checked_mul(8)
                .is_none_or(|n| n as u64 > range.bytes())
        {
            return Err(Error::Invalid);
        }
        Ok(Self { range, cpu })
    }
    fn cells(&self, address: u64, count: usize) -> Result<&[UnsafeCell<i64>]> {
        let offset = address
            .checked_sub(self.range.address())
            .ok_or(Error::Invalid)?;
        if offset & 7 != 0 {
            return Err(Error::Invalid);
        }
        let first = usize::try_from(offset / 8).map_err(|_| Error::Invalid)?;
        self.cpu
            .get(first..first.checked_add(count).ok_or(Error::Capacity)?)
            .ok_or(Error::Invalid)
    }
    fn validate(&self, address: u64, count: usize, vocab: u32) -> Result<()> {
        for cell in self.cells(address, count)? {
            let value = unsafe { core::ptr::read_volatile(cell.get()) };
            if value < 0 || value >= i64::from(vocab) {
                return Err(Error::Engine);
            }
        }
        Ok(())
    }
    // Whole-batch validate already succeeded before Commit. The unsafe frame
    // contract excludes any other writer until this accepted Step retires.
    fn read_validated(&self, address: u64, out: &mut [u32]) {
        let cells = self
            .cells(address, out.len())
            .expect("same validated readback range");
        for (value, cell) in out.iter_mut().zip(cells) {
            *value = unsafe { core::ptr::read_volatile(cell.get()) } as u32;
        }
    }
}
/// A real fenced model binding. Missing resources cannot be replaced by an
/// envelope or a non-null context. Flash's incomplete whole-forward builder
/// does not enter this native Qwen binding as if a stage were a whole model.
pub struct Binding<'a> {
    activation_id: u64,
    queue_id: u32,
    device: GpuDevice<'a, 'a>,
    compiler: Compiler<'a>,
}
struct Compiler<'a> {
    model: &'a qwen3::Model<'a>,
    registry: Registry<'a>,
    storage: Option<Storage<'a>>,
    mappings: &'a [&'a Mapping],
    readback: Readback<'a>,
    queued: Option<Round<'a>>,
    automatic: Option<NativeRounds<'a>>,
    inputs: Inputs<'a>,
}
pub(crate) struct Native<'a> {
    pub(crate) queue_id: u32,
    pub(crate) device: GpuDevice<'a, 'a>,
    compiler: Compiler<'a>,
    current: Option<Compiled<'a, 'a>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Construction diagnostics, never a physical execution receipt.
pub struct ProgramInfo {
    /// Model identity, phase and non-reused round serial.
    pub key: Key,
    /// Number of original kernel calls.
    pub kernels: u32,
    /// Number of dependent compute roots in the one pushbuffer.
    pub roots: u32,
    /// Number of encoded copy packets.
    pub copies: u32,
}
impl<'a> Binding<'a> {
    /// # Safety
    /// activation initialized THESE exact code/weights/state/local/input and
    /// channel resources, including actual device/MMU fences. queue_id is
    /// THIS Channel's actual OS/runlist ID, never a model ordinal or doorbell
    /// token inferred from metadata. Model, registry,
    /// mappings and all backing allocations remain pinned through retirement.
    /// queue_id is this Channel's actual OS/runlist ID, not a guessed ordinal
    /// or its doorbell token; the activation owner retains that association.
    /// descriptor_bytes/push_words/signal_cpu are the actual coherent RAM CPU
    /// aliases of Storage's mappings. CPU publication precedes post; no upload
    /// or data initialization is inferred from this constructor. Keep every
    /// resource through accepted work/recovery, including dropping the adapter.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_activation(
        activation: &(impl ActivationStep + ?Sized),
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: &'a qwen3::Model<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        readback: Readback<'a>,
        inputs: Inputs<'a>,
    ) -> core::result::Result<Self, (Error, Channel<'a>)> {
        let admitted = (|| {
            if queue_id > i32::MAX as u32 || model.facts().vocab > i32::MAX as u32 {
                return Err(Error::Invalid);
            }
            if channel.engine() != crate::gpu::channel::Engine::Compute {
                return Err(Error::Invalid);
            }
            if activation.activation_id() == 0
                || !activation.activation_batch_empty()
                || activation.activation_state() != ActivationState::Complete
            {
                return Err(Error::State);
            }
            storage.validate().map_err(|_| Error::Invalid)?;
            model
                .validate_registry(registry)
                .map_err(|_| Error::Invalid)?;
            if !matches!(model.facts().family, 0 | 1) {
                return Err(Error::Invalid);
            }
            for required in [
                storage.descriptors.mapping(),
                storage.push.mapping(),
                storage.signal.mapping(),
                readback.range.mapping(),
                inputs.mapping(),
            ]
            .into_iter()
            .chain(model.mappings())
            .chain(registry.entries.iter().map(|e| e.code()))
            .chain(registry.functions.iter().map(|f| f.code()))
            {
                if !mappings.iter().any(|m| core::ptr::eq(*m, required)) {
                    return Err(Error::Invalid);
                }
            }
            if inputs.sequence() != model.facts().sequence as usize {
                return Err(Error::Invalid);
            }
            let private = [
                storage.descriptors,
                storage.push,
                storage.signal,
                readback.range,
                inputs.range(),
            ];
            for (i, &writer) in private.iter().enumerate() {
                if private[..i].iter().any(|&old| overlap(old, writer))
                    || model
                        .mappings()
                        .chain(registry.entries.iter().map(|e| e.code()))
                        .chain(registry.functions.iter().map(|f| f.code()))
                        .any(|m| overlap(writer, MappedRange::new(m, 0, m.bytes()).unwrap()))
                {
                    return Err(Error::Invalid);
                }
            }
            // The local pool is a real retained mapping, not a launch constant.
            if !mappings.iter().any(|m| {
                storage.local.address >= m.virtual_address()
                    && storage.local.address - m.virtual_address() < m.bytes()
                    && storage.local.bytes
                        <= m.bytes() - (storage.local.address - m.virtual_address())
            }) {
                return Err(Error::Invalid);
            }
            Ok(())
        })();
        if let Err(error) = admitted {
            return Err((error, channel));
        }
        let device = GpuDevice::new(channel, &[], flights)?;
        Ok(Self {
            activation_id: activation.activation_id(),
            queue_id,
            device,
            compiler: Compiler {
                model,
                registry,
                storage: Some(storage),
                mappings,
                readback,
                queued: None,
                automatic: None,
                inputs,
            },
        })
    }
    pub(crate) fn load(self, image: &Image) -> core::result::Result<Native<'a>, (Error, Self)> {
        let valid = self.compiler.validate_image(image);
        if let Err(error) = valid {
            return Err((error, self));
        }
        Ok(Native {
            queue_id: self.queue_id,
            device: self.device,
            compiler: self.compiler,
            current: None,
        })
    }
}
impl Compiler<'_> {
    fn validate_input_range(&self, range: MappedRange<'_>) -> Result<()> {
        let c = self;
        if !c
            .mappings
            .iter()
            .any(|m| core::ptr::eq(*m, range.mapping()))
        {
            return Err(Error::Invalid);
        }
        for &m in c.mappings {
            if !core::ptr::eq(m, range.mapping())
                && overlap(
                    range,
                    MappedRange::new(m, 0, m.bytes()).map_err(|_| Error::Invalid)?,
                )
            {
                return Err(Error::Invalid);
            }
        }
        let storage = c.storage.as_ref().ok_or(Error::State)?;
        for private in [
            storage.descriptors,
            storage.push,
            storage.signal,
            c.readback.range,
            c.inputs.range(),
        ] {
            if overlap(range, private) {
                return Err(Error::Invalid);
            }
        }
        for m in c
            .model
            .mappings()
            .chain(c.registry.entries.iter().map(|entry| entry.code()))
            .chain(c.registry.functions.iter().map(|function| function.code()))
        {
            if overlap(
                range,
                MappedRange::new(m, 0, m.bytes()).map_err(|_| Error::Invalid)?,
            ) {
                return Err(Error::Invalid);
            }
        }
        let first = range.address();
        let stop = first.checked_add(range.bytes()).ok_or(Error::Capacity)?;
        if first
            < storage
                .local
                .address
                .checked_add(storage.local.bytes)
                .ok_or(Error::Capacity)?
            && storage.local.address < stop
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    fn validate_image(&self, image: &Image) -> Result<()> {
        (|| {
            let facts = self.model.envelope().map_err(|_| Error::Invalid)?;
            let expected = Image::native(&facts, image.bounds().weights_device)?
                .named(self.model.name().map_err(|_| Error::Invalid)?)?;
            if self.inputs.capacity() < image.bounds().max_batch
                || self.readback.cpu.len() < image.bounds().max_batch
            {
                return Err(Error::Invalid);
            }
            if expected.identity() != image.identity()
                || image.format() != crate::image::ImageFormat::Native
                || expected.name() != image.name()
            {
                return Err(Error::Invalid);
            }
            Ok(())
        })()
    }
}
impl<'a> Native<'a> {
    pub(crate) fn validate_image(&self, image: &Image) -> Result<()> {
        self.compiler.validate_image(image)
    }
    pub(crate) fn reserve(&mut self, w: Work, prompt: &[u32], budget: u32) -> Result<()> {
        self.compiler
            .inputs
            .reserve(w, prompt, budget, self.compiler.model.facts().vocab)
    }
    pub(crate) fn prompt(&self, w: Work) -> Result<&[u32]> {
        self.compiler.inputs.prompt(w)
    }
    pub(crate) fn release(&mut self, w: Work) -> Result<()> {
        if self
            .current
            .as_ref()
            .is_some_and(|p| p.work().iter().any(|old| old.handle == w.handle))
            || self
                .compiler
                .queued
                .as_ref()
                .is_some_and(|p| p.work.iter().any(|old| old.handle == w.handle))
        {
            return Err(Error::State);
        }
        self.compiler.inputs.release(w)
    }

    pub(crate) fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        // Validate the whole scheduler batch before changing even private rows.
        for w in batch.iter() {
            self.compiler.inputs.round_rows(*w, quantum)?;
        }
        for w in batch {
            w.count = self.compiler.inputs.round_rows(*w, quantum)?;
        }
        Ok(())
    }
    pub(crate) fn mixed(&self) -> bool {
        self.compiler.model.facts().family == 0
    }
    /// # Safety
    /// All model operands, KV reservations and existing KV state are real,
    /// initialized and fenced. NativeInputs prepares native token/causal bytes
    /// on submit; VllmInputs uses the existing paged serializer for its payload.
    /// No writer/move may invalidate any target through accepted round drainage.
    /// This queues data only; original builders remain the Program emitters.
    pub(crate) unsafe fn queue(&mut self, round: Round<'a>) -> Result<()> {
        if self.current.is_some() || self.device.in_flight() != 0 || self.compiler.queued.is_some()
        {
            return Err(Error::State);
        }
        if round.work.is_empty() {
            return Err(Error::Invalid);
        }
        let sampled = match round.plan {
            Plan::Native { sample, .. } => sample,
            Plan::Vllm { greedy, .. } => greedy.is_some(),
        };
        let mut prefill = false;
        for work in round.work {
            self.compiler.inputs.validate_work(*work)?;
            let prompt = self.compiler.inputs.prompt(*work)?;
            let is_prefill = (work.position as usize) < prompt.len();
            prefill |= is_prefill;
            if (!is_prefill && work.token >= self.compiler.model.facts().vocab)
                || (!sampled && self.compiler.inputs.needs_sample(*work)?)
            {
                return Err(Error::Invalid);
            }
        }
        if (round.phase == Phase::Prefill) != prefill {
            return Err(Error::Invalid);
        }
        self.compiler.queued = Some(round);
        Ok(())
    }
    pub(crate) fn prepare(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
    ) -> Result<crate::step::Node<'static>> {
        let result = self.prepare_inner(phase, batch, serial);
        #[cfg(all(feature = "kernel", target_os = "none"))]
        unsafe {
            use crate::platform::envelope::{write_str,role_hex};
            write_str(if result.is_ok(){c"ROLE_NATIVE_ROUND prepared serial=".as_ptr().cast()}else{c"ROLE_NATIVE_ROUND prepare_error serial=".as_ptr().cast()});
            role_hex(serial);write_str(c" phase=".as_ptr().cast());role_hex(phase as u64);
            if let Some(info)=self.info(){write_str(c" kernels=".as_ptr().cast());role_hex(info.kernels as u64);}
            if let Err(e)=result {write_str(c" code=".as_ptr().cast());role_hex(e as u64);}
            write_str(c"; completion_pending\n".as_ptr().cast());
        }
        if result.is_err()
            && self.current.is_none()
            && self.device.in_flight() == 0
            && !self.device.channel().in_flight()
        {
            unsafe { self.compiler.inputs.clear_assignments() };
        }
        result
    }
    fn prepare_inner(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
    ) -> Result<crate::step::Node<'static>> {
        if self.current.is_some() || self.device.in_flight() != 0 {
            return Err(Error::State);
        }
        let round = match self.compiler.queued.take() {
            Some(round) => round,
            None => {
                let rounds = self.compiler.automatic.ok_or(Error::State)?;
                unsafe { rounds.prepare(&self.compiler, phase, batch)? }
            }
        };
        if phase != round.phase || round.work != batch {
            return Err(Error::Invalid);
        }
        let plan_phase = match &round.plan {
            Plan::Native { forward, .. } => {
                if forward.config.phase == 0 {
                    Phase::Prefill
                } else {
                    Phase::Decode
                }
            }
            Plan::Vllm { forward, .. } => {
                if matches!(
                    forward
                        .layers
                        .first()
                        .ok_or(Error::Invalid)?
                        .attention
                        .shape,
                    qwen3::native::vllm_attention::Shape::Decode { .. }
                ) {
                    Phase::Decode
                } else {
                    Phase::Prefill
                }
            }
        };
        if phase != plan_phase {
            return Err(Error::Invalid);
        }
        let key = Key {
            program: self.compiler.model.facts().key,
            segment: phase as u32,
            bindings: serial,
        };
        let pool = match round.plan {
            Plan::Native { inputs, .. } => inputs.pool(),
            Plan::Vllm { inputs, .. } => inputs.pool(),
        };
        let assignments = unsafe { self.compiler.inputs.prepare_assignments(batch, pool) }?;
        let bound_native = match round.plan {
            Plan::Native {
                forward, inputs, ..
            } => Some(inputs.prepare(&self.compiler, forward, batch, assignments)?),
            _ => None,
        };
        let bound_vllm = match round.plan {
            Plan::Vllm {
                forward, inputs, ..
            } => Some(inputs.prepare(&self.compiler, forward, batch, assignments)?),
            _ => None,
        };
        let storage = self.compiler.storage.take().ok_or(Error::State)?;
        let c = &self.compiler;
        let compiled = match round.plan {
            Plan::Native {
                forward,
                last_rows,
                sample,
                inputs: _,
            } => {
                let bound = model::Forward {
                    config: bound_native.unwrap(),
                    layers: forward.layers,
                };
                let forward = &bound;
                if sample {
                    c.model.compile_native(
                        forward, last_rows, c.registry, storage, key, batch, c.mappings,
                    )
                } else {
                    c.model.compile_native_forward(
                        forward, last_rows, c.registry, storage, key, batch, c.mappings,
                    )
                }
            }
            Plan::Vllm {
                forward: _,
                greedy: Some(greedy),
                packed: None,
                inputs: _,
            } => c.model.compile_greedy(
                &vllm_output::Step {
                    forward: bound_vllm.as_ref().unwrap(),
                    output: greedy,
                },
                c.registry,
                storage,
                key,
                batch,
            ),
            Plan::Vllm {
                forward: _,
                greedy: Some(greedy),
                packed: Some(tokens_per_sequence),
                inputs: _,
            } => c.model.compile_greedy(
                &vllm_output::PackedStep {
                    forward: bound_vllm.as_ref().unwrap(),
                    output: greedy,
                    tokens_per_sequence,
                },
                c.registry,
                storage,
                key,
                batch,
            ),
            Plan::Vllm {
                forward: _,
                greedy: None,
                packed: None,
                inputs: _,
            } => c.model.compile_forward(
                bound_vllm.as_ref().unwrap(),
                c.registry,
                storage,
                key,
                batch,
            ),
            _ => return Err(Error::Invalid),
        }
        .map_err(|_| Error::Invalid)?;
        if let Product::Tokens(address) = compiled.product() {
            // Device result must be this retained coherent output, before post.
            let first = address
                .checked_sub(c.readback.range.address())
                .ok_or(Error::Invalid)?;
            if usize::try_from(first / 8)
                .ok()
                .and_then(|n| n.checked_add(batch.len()))
                .is_none_or(|n| n > c.readback.cpu.len())
            {
                return Err(Error::Invalid);
            }
            if first & 7 != 0
                || first > c.readback.range.bytes()
                || batch.len() as u64 * 8 > c.readback.range.bytes() - first
            {
                return Err(Error::Invalid);
            }
        }
        // Both views refer only to stable external Objects. Keep Compiled in
        // current until Device/Step completion, then clear its view before reuse.
        let submission = unsafe { compiled.owner_submission(c.mappings) }?;
        for (w, a) in batch.iter().zip(assignments) {
            a.reservation()
                .check_begin(serial, w.position, w.count)
                .map_err(kv_error)?;
        }
        for (w, a) in batch.iter().zip(assignments) {
            a.reservation()
                .begin_write(serial, w.position, w.count)
                .expect("exclusive prevalidated writer");
        }
        self.current = Some(compiled);
        if let Err(error) = self.device.prepare(submission) {
            for a in assignments {
                unsafe { a.reservation().abort_after_fence(serial) }.expect("no Op was posted");
            }
            let compiled = self.current.take().unwrap();
            self.compiler.storage = Some(unsafe { compiled.into_storage() });
            return Err(error);
        }
        Ok(crate::step::Node {
            device: 0,
            op: crate::step::Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: &[],
        })
    }
    pub(crate) fn retire(
        &mut self,
        step: &crate::step::Step<'_, 1>,
        out: &mut [u32],
        publish: bool,
    ) -> Result<()> {
        if !step.is_drained() || self.device.in_flight() != 0 || self.device.channel().in_flight() {
            return Err(Error::State);
        }
        let current = self.current.as_ref().ok_or(Error::State)?;
        if current.key().bindings != step.id()
            || current.work() != step.batch()
            || out.len() != step.batch().len()
        {
            return Err(Error::Stale);
        }
        let validation = if publish {
            match current.product() {
                Product::Hidden(_) => Ok(()),
                Product::Tokens(address) => self.compiler.readback.validate(
                    address,
                    out.len(),
                    self.compiler.model.facts().vocab,
                ),
            }
        } else {
            Err(Error::State)
        };
        let state = if validation.is_ok() {
            unsafe { self.compiler.inputs.commit(step) }
        } else {
            self.compiler
                .inputs
                .assignments()
                .iter()
                .try_for_each(|a| unsafe { abort_kv_for_step(step, a.reservation()) })
        };
        // An unknown publication/abort failure retains Compiled, its actual
        // immutable Step and all pins for recovery; it cannot become idle.
        state?;
        let result = match (validation, Ok::<(), Error>(())) {
            (Ok(()), Ok(())) => match current.product() {
                Product::Hidden(_) => {
                    out.fill(0);
                    Ok(())
                }
                Product::Tokens(address) => {
                    self.compiler.readback.read_validated(address, out);
                    Ok(())
                }
            },
            (Err(error), _) | (_, Err(error)) => Err(error),
        };
        self.device.clear_prepared()?;
        let current = self.current.take().unwrap();
        let mut storage = unsafe { current.into_storage() };
        storage.initialize_context = false;
        self.compiler.storage = Some(storage);
        unsafe { self.compiler.inputs.clear_assignments() };
        #[cfg(all(feature = "kernel", target_os = "none"))]
        unsafe {
            use crate::platform::envelope::{write_str,role_hex};
            write_str(c"ROLE_NATIVE_ROUND fenced serial=".as_ptr().cast());role_hex(step.id());
            write_str(c" published=".as_ptr().cast());role_hex(u64::from(result.is_ok() && publish));
            write_str(c"; original_commit_and_readback\n".as_ptr().cast());
        }
        result
    }
    pub(crate) unsafe fn restore(
        &self,
        work: Work,
        version: &crate::memory::state::Version,
        step: &dyn ActivationStep,
    ) -> Result<()> {
        if !self.is_idle()
            || self.compiler.queued.is_some()
            || step.activation_id() == 0
            || !step.activation_batch_empty()
            || step.activation_state() != ActivationState::Complete
        {
            return Err(Error::State);
        }
        self.compiler.inputs.restore(work, version)
    }
    pub(crate) fn version(&self, work: Work) -> Result<crate::memory::state::Version> {
        Ok(self.compiler.inputs.reservation(work)?.version())
    }
    pub(crate) fn info(&self) -> Option<ProgramInfo> {
        self.current.as_ref().map(|p| ProgramInfo {
            key: p.key(),
            kernels: p.kernel_count(),
            roots: p.root_count(),
            copies: p.copy_count(),
        })
    }
    pub(crate) fn descriptors(&self) -> Option<&[u8]> {
        self.current.as_ref().map(|p| p.descriptor_bytes())
    }
    pub(crate) fn is_idle(&self) -> bool {
        self.current.is_none() && self.device.in_flight() == 0 && !self.device.channel().in_flight()
    }
}

/// Serialized owner data port over the existing Instance and native compiler.
impl<'a> crate::Instance<crate::engine::ModelGpu<'a>> {
    /// Deliver actual fenced model resources to THIS registered Image Instance.
    /// Readiness follows the exact same activation Step used to admit Binding;
    /// parsing/registering metadata alone cannot reach this boundary. Failure
    /// returns the original resource owner so its recovery remains reachable.
    pub fn bind_model_activation(
        &mut self,
        binding: Binding<'a>,
        step: &dyn ActivationStep,
    ) -> core::result::Result<(), (Error, Binding<'a>)> {
        if self.state() != crate::InstanceState::Activating
            || self.step_in_flight()
            || !self.engine.can_bind_model()
            || step.activation_id() != binding.activation_id
            || !step.activation_batch_empty()
            || step.activation_state() != ActivationState::Complete
        {
            return Err((Error::State, binding));
        }
        let activation_id = binding.activation_id;
        let native = match binding.load(self.image()) {
            Ok(native) => native,
            Err(pair) => return Err(pair),
        };
        if let Err(error) = self.complete_activation(step) {
            // Binding::load creates a fresh Device and no current Program;
            // it has submitted no Op and is safe to return without a fence.
            let Native {
                queue_id,
                device,
                compiler,
                current,
            } = native;
            debug_assert!(current.is_none());
            return Err((
                error,
                Binding {
                    activation_id,
                    queue_id,
                    device,
                    compiler,
                },
            ));
        }
        self.engine.mixed = native.mixed();
        self.engine.native = Some(native);
        Ok(())
    }

    /// Queue original model arguments for the next scheduler-selected Step.
    /// The adapter compares exact normalized Work before publishing a Program.
    /// # Safety
    /// Same initialized operands and retain-through-drain contract as
    /// ModelGpu::queue_round. This is called by the one owner between Steps.
    pub unsafe fn queue_model_round(&mut self, round: Round<'a>) -> Result<()> {
        if self.step_in_flight() {
            return Err(Error::State);
        }
        self.engine.queue_round(round)
    }
}

fn kv_error(error: crate::memory::Error) -> Error {
    match error {
        crate::memory::Error::Stale => Error::Stale,
        crate::memory::Error::Invalid => Error::Invalid,
        crate::memory::Error::Capacity | crate::memory::Error::NoSpace => Error::Capacity,
        crate::memory::Error::Busy => Error::State,
        crate::memory::Error::Uncertain => Error::Quarantined,
    }
}
fn kv_work<const N: usize, const B: usize>(
    step: &crate::step::Step<'_, N, B>,
    reservation: &crate::memory::state::kv::KvReservation,
) -> Result<Work> {
    if reservation.writer() != Some(step.id()) {
        return Err(Error::Stale);
    }
    let mut matches = step.batch().iter().filter(|work| {
        work.handle == reservation.handle() && work.request == reservation.request()
    });
    let work = *matches.next().ok_or(Error::Stale)?;
    if matches.next().is_some() {
        return Err(Error::Invalid);
    }
    Ok(work)
}
/// Publish private KV only at the SAME completed Step and exact immutable Work.
/// Pending/failed/cancelled/quarantined Steps cannot publish a Version.
/// # Safety
/// Every actual KV producer/reader/visibility dependency is represented by this
/// Step and its Device tickets; tokens are its CONSUMED known inputs. Resource,
/// initialization and actual device-completion contracts still hold. Passing a
/// pending Step is permitted: this function refuses it before touching Memory.
pub unsafe fn commit_kv_for_step<const N: usize, const B: usize>(
    step: &crate::step::Step<'_, N, B>,
    reservation: &crate::memory::state::kv::KvReservation,
    tokens: &[i32],
    keep: u32,
) -> Result<()> {
    match step.status() {
        crate::step::Status::Complete => {}
        crate::step::Status::Quarantined => return Err(Error::Quarantined),
        _ => return Err(Error::State),
    }
    let work = kv_work(step, reservation)?;
    if work.position as u64 != reservation.version().position || work.count as usize != tokens.len()
    {
        return Err(Error::Invalid);
    }
    reservation
        .commit_after_fence(step.id(), tokens, keep)
        .map_err(kv_error)
}
/// Drain an append without publication after a cancelled/failed/successful
/// Step has actually retired every accepted Op. Unknown ownership stays pinned.
/// # Safety
/// Same actual producer/reader/visibility scope and initialized resource proof
/// as commit_kv_for_step. A pending Step is refused, never treated as a fence.
pub unsafe fn abort_kv_for_step<const N: usize, const B: usize>(
    step: &crate::step::Step<'_, N, B>,
    reservation: &crate::memory::state::kv::KvReservation,
) -> Result<()> {
    if !step.is_drained() {
        return Err(if step.status() == crate::step::Status::Quarantined {
            Error::Quarantined
        } else {
            Error::State
        });
    }
    kv_work(step, reservation)?;
    reservation.abort_after_fence(step.id()).map_err(kv_error)
}
