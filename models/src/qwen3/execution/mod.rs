// SPDX-License-Identifier: MIT
//! Qwen3 compiler resources on the one Engine/Step/GpuDevice path.
//! No allocator, IO loop, fake activation or model-specific GPU implementation.
use crate::qwen3::{
    self,
    native::model,
    program::{Compiled, Idle, Product, Source},
};
use core::cell::UnsafeCell;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::ProgramInfo;
use modelos_core::{
    gpu::{
        channel::Channel,
        execution::{Flight, GpuDevice, Key},
        page_tables::Mapping,
        program::Storage,
    },
    image::modules::Registry,
    ActivationState, ActivationStep, Error, Image, Phase, Result, Work,
};
pub(crate) mod mtp;
pub mod preparation;
mod runtime;
pub use runtime::RuntimeSlot;
/// Model requirements and argument initialization for the single Image activation.
pub mod activation;
mod inputs;
pub use inputs::{Inputs, InputsLayout};
mod native_inputs;
pub use native_inputs::NativeInputs;
mod native_rounds;
pub use native_rounds::NativeRounds;
/// Original architecture data for ONE current round. The owner prepares actual
/// operands and KV reservations; native token/causal payload is written from
/// owned prompts on submit from the same fenced metadata.
/// The compiler rechecks exact normalized Work.
/// These descriptors are not cached Steps, precompiled shapes or callbacks.
#[derive(Clone, Copy)]
pub struct Plan<'a> {
    pub forward: &'a model::Forward<'a>,
    pub last_rows: &'a [u32],
    pub sample: bool,
    /// Actual coherent input buffer and Memory-reserved KV tokens.
    pub inputs: &'a NativeInputs<'a>,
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
    fn cells(&self, address: u64, count: usize) -> Result<&'a [UnsafeCell<i64>]> {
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
    fn validate_cells(cells: &[UnsafeCell<i64>], vocab: u32) -> Result<()> {
        for cell in cells {
            let value = unsafe { core::ptr::read_volatile(cell.get()) };
            if value < 0 || value >= i64::from(vocab) {
                return Err(Error::Engine);
            }
        }
        Ok(())
    }
    pub(crate) fn validate(&self, address: u64, count: usize, vocab: u32) -> Result<()> {
        Self::validate_cells(self.cells(address, count)?, vocab)
    }
    // Whole-batch validate already succeeded before Commit. The unsafe frame
    // contract excludes any other writer until this accepted Step retires.
    fn read_cells(cells: &[UnsafeCell<i64>], out: &mut [u32]) {
        for (value, cell) in out.iter_mut().zip(cells) {
            *value = unsafe { core::ptr::read_volatile(cell.get()) } as u32;
        }
    }
    pub(crate) fn read_validated(&self, address: u64, out: &mut [u32]) {
        let cells = self
            .cells(address, out.len())
            .expect("same validated readback range");
        Self::read_cells(cells, out);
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
    model: Source<'a, 'a>,
    registry: Registry<'a>,
    idle: Option<Idle<'a, 'a>>,
    mappings: &'a [&'a Mapping],
    readback: Readback<'a>,
    queued: Option<Round<'a>>,
    automatic: Option<NativeRounds<'a>>,
    hybrid: Option<crate::qwen3_5::rounds::Rounds<'a>>,
    hybrid_backing: &'a [MappedRange<'a>],
    stable_preparation: Option<&'a preparation::ProgramPreparation<'a>>,
    mtp_worker: Option<&'a mtp::MtpWorker<'a>>,
    inputs: Inputs<'a>,
}
pub(crate) struct Native<'a> {
    pub(crate) queue_id: u32,
    pub(crate) device: GpuDevice<'a, 'a>,
    compiler: Compiler<'a>,
    current: Option<Compiled<'a, 'a>>,
    retained: Option<RetainedRound<'a>>,
    mtp: Option<mtp::MtpRound<'a>>,
    /// First MTP serial and whether its first target was collected. Diagnostic
    /// only, reset with this binding; later rounds keep the deferred log path.
    first_mtp: Option<(u64, bool)>,
    fenced_peak: (u32, u64, u64),
    /// Last peak actually accepted by the diagnostic ring, not a Request.
    reported_peak: Option<(u32, u64, u64)>,
    in_place_failed: bool,
}
struct RetainedRound<'a> {
    id: u64,
    batch: &'a [Work],
    product: Product,
    output: &'a [UnsafeCell<i64>],
}
impl<'a> Binding<'a> {
    /// Bind the complete hybrid model and its live round data before load.
    /// Refusal returns the original Channel; no partial Binding escapes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn after_hybrid_activation(
        activation: &(impl ActivationStep + ?Sized),
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: &'a crate::qwen3_5::Model<'a>,
        rounds: crate::qwen3_5::rounds::Rounds<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        readback: Readback<'a>,
        inputs: Inputs<'a>,
        preparation: Option<&'a preparation::ProgramPreparation<'a>>,
        backing: &'a [MappedRange<'a>],
    ) -> core::result::Result<Self, (Error, Channel<'a>)> {
        let mut binding = Self::after_model_activation(
            activation,
            channel,
            queue_id,
            flights,
            Source::Hybrid(model),
            registry,
            storage,
            mappings,
            readback,
            inputs,
        )?;
        let result = (|| {
            if binding.compiler.automatic.is_some()
                || binding.compiler.hybrid.is_some()
                || !core::ptr::eq(model, rounds.model)
            {
                return Err(Error::State);
            }
            for range in [
                rounds.workspace,
                rounds.state,
                rounds.metadata.source(),
                rounds.metadata.destination(),
            ] {
                binding.compiler.validate_input_range(range)?;
            }
            for other in [
                rounds.state,
                rounds.metadata.source(),
                rounds.metadata.destination(),
            ] {
                if rounds.workspace.overlaps(other) {
                    return Err(Error::Invalid);
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            let channel = binding
                .device
                .into_channel()
                .unwrap_or_else(|_| unreachable!("new hybrid device has no accepted work"));
            return Err((e, channel));
        }
        binding.compiler.stable_preparation = preparation;
        binding.compiler.hybrid_backing = backing;
        binding.compiler.hybrid = Some(rounds);
        Ok(binding)
    }
    /// The exact completed activation Step retained with this binding.
    pub(crate) fn activation_id(&self) -> u64 {
        self.activation_id
    }

    /// # Safety
    /// activation initialized THESE exact code/weights/state/local and channel
    /// resources, including actual device/MMU fences. Per-round metadata is
    /// initialized by its same-Program publication before the first reader. queue_id is
    /// THIS Channel's actual OS/runlist ID, never a model ordinal or doorbell
    /// token inferred from metadata. Model, registry,
    /// mappings and all backing allocations remain pinned through retirement.
    /// queue_id is this Channel's actual OS/runlist ID, not a guessed ordinal
    /// or its doorbell token; the activation owner retains that association.
    /// descriptor_bytes is the actual coherent source alias when Storage names
    /// a descriptor upload, otherwise the descriptor Mapping's CPU alias.
    /// push_words/signal_cpu are the actual coherent command aliases.
    /// CPU publication precedes post; no upload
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
        preparation: &'a preparation::ProgramPreparation<'a>,
        rounds: NativeRounds<'a>,
    ) -> core::result::Result<Self, (Error, Channel<'a>)> {
        let mut binding = Self::after_model_activation(
            activation,
            channel,
            queue_id,
            flights,
            Source::Qwen(model),
            registry,
            storage,
            mappings,
            readback,
            inputs,
        )?;
        let result = (|| {
            if binding.compiler.hybrid.is_some()
                || !binding.compiler.model.same_qwen(rounds.model)
            {
                return Err(Error::State);
            }
            binding.compiler.validate_input_range(rounds.workspace)?;
            binding.compiler.validate_input_range(rounds.inputs.range())?;
            binding
                .compiler
                .validate_input_range(rounds.inputs.source_range())?;
            Ok(())
        })();
        if let Err(error) = result {
            let channel = binding
                .device
                .into_channel()
                .unwrap_or_else(|_| unreachable!("new native device has no accepted work"));
            return Err((error, channel));
        }
        binding.compiler.stable_preparation = Some(preparation);
        binding.compiler.automatic = Some(rounds);
        Ok(binding)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn after_model_activation(
        activation: &(impl ActivationStep + ?Sized),
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: Source<'a, 'a>,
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
            if channel.engine() != modelos_core::gpu::channel::Engine::Compute {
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
            .chain(storage.descriptor_source.map(|source| source.mapping()))
            .chain(storage.timing.map(|t| t.range().mapping()))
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
            let private = private
                .into_iter()
                .chain(storage.descriptor_source)
                .chain(storage.timing.map(|t| t.range()));
            for (i, writer) in private.clone().enumerate() {
                if private.clone().take(i).any(|old| old.overlaps(writer))
                    || model
                        .mappings()
                        .chain(registry.entries.iter().map(|e| e.code()))
                        .chain(registry.functions.iter().map(|f| f.code()))
                        .any(|m| writer.overlaps(MappedRange::new(m, 0, m.bytes()).unwrap()))
                {
                    return Err(Error::Invalid);
                }
            }
            // The local pool is real retained memory, not a launch constant:
            // retained Mappings cover all of it (`covered`).
            if !covered(
                mappings.iter().map(|m| (m.virtual_address(), m.bytes())),
                storage.local.address,
                storage.local.bytes,
            ) {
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
                idle: Some(Idle::new(storage)),
                mappings,
                readback,
                queued: None,
                automatic: None,
                hybrid: None,
                hybrid_backing: &[],
                stable_preparation: None,
                mtp_worker: None,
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
            retained: None,
            mtp: None,
            first_mtp: None,
            fenced_peak: (0, 0, 0),
            reported_peak: None,
            in_place_failed: false,
        })
    }
}
/// A binding input over the retained Mappings `mappings`: every Mapping the
/// range runs through is retained, and no other retained Mapping overlaps
/// it. A KV in several extents runs through several Mappings back to back.
/// Before, only its first counted as its own, so its other extents were
/// "other" Mappings that overlap it, and a 27B KV grown into RAM pieces
/// never bound (agentx-27b-modelos on e0afe4191: bind_error code=0 after
/// growths to 71,785 and 88,141 tokens).
/// Whether retained Mapping spans (`virtual_address`, `bytes`) cover
/// `[address, address + bytes)` without a gap: one Mapping, or the aligned
/// extents an Instance's shader-local storage is placed in under one VA range
/// when VRAM is fragmented (`ROLE_NATIVE_LOCAL placed ... extents=3`). The
/// shader reads the pool by its VA alone (`Sequence::new`). A zero-size range
/// must still lie in a Mapping.
fn covered(spans: impl Iterator<Item = (u64, u64)> + Clone, address: u64, bytes: u64) -> bool {
    let Some(end) = address.checked_add(bytes) else {
        return false;
    };
    let mut at = address;
    loop {
        let Some((start, size)) = spans
            .clone()
            .find(|&(start, size)| at >= start && at - start < size)
        else {
            return false;
        };
        let Some(stop) = start.checked_add(size) else {
            return false;
        };
        if stop >= end {
            return true;
        }
        at = stop;
    }
}
fn retained_alone(mappings: &[&Mapping], range: MappedRange<'_>) -> Result<()> {
    if !range.is_retained_by(mappings) {
        return Err(Error::Invalid);
    }
    for &m in mappings {
        if !range.mappings().any(|own| core::ptr::eq(own, m))
            && range.overlaps(MappedRange::new(m, 0, m.bytes()).map_err(|_| Error::Invalid)?)
        {
            return Err(Error::Invalid);
        }
    }
    Ok(())
}
impl Compiler<'_> {
    fn validate_input_range(&self, range: MappedRange<'_>) -> Result<()> {
        let c = self;
        retained_alone(c.mappings, range)?;
        let storage = &c.idle.as_ref().ok_or(Error::State)?.storage;
        for private in [
            storage.descriptors,
            storage.push,
            storage.signal,
            c.readback.range,
            c.inputs.range(),
        ]
        .into_iter()
        .chain(storage.descriptor_source)
        .chain(storage.timing.map(|t| t.range()))
        {
            if range.overlaps(private) {
                return Err(Error::Invalid);
            }
        }
        for m in c
            .model
            .mappings()
            .chain(c.registry.entries.iter().map(|entry| entry.code()))
            .chain(c.registry.functions.iter().map(|function| function.code()))
        {
            if range.overlaps(MappedRange::new(m, 0, m.bytes()).map_err(|_| Error::Invalid)?) {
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
        if self.model.hybrid() && self.hybrid.is_none() {
            return Err(Error::State);
        }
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
                || !image.publishes_prefix()
                || expected.name() != image.name()
            {
                return Err(Error::Invalid);
            }
            Ok(())
        })()
    }
}
impl<'a> Native<'a> {
    fn detach(self) -> core::result::Result<Channel<'a>, (Error, Self)> {
        if !self.is_idle() {
            return Err((Error::State, self));
        }
        let Native {
            queue_id,
            device,
            compiler,
            current,
            retained,
            mtp,
            first_mtp,
            fenced_peak,
            reported_peak,
            in_place_failed,
        } = self;
        match device.into_channel() {
            Ok(channel) => {
                drop(compiler);
                Ok(channel)
            }
            Err(device) => Err((
                Error::Quarantined,
                Native {
                    queue_id,
                    device,
                    compiler,
                    current,
                    retained,
                    mtp,
                    first_mtp,
                    fenced_peak,
                    reported_peak,
                    in_place_failed,
                },
            )),
        }
    }

    /// Recover the original binding if Instance admission refuses a fresh load.
    /// This path has not prepared or submitted any model Program.
    pub(crate) fn into_binding(self, activation_id: u64) -> Binding<'a> {
        debug_assert!(self.current.is_none());
        Binding {
            activation_id,
            queue_id: self.queue_id,
            device: self.device,
            compiler: self.compiler,
        }
    }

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
            .mtp
            .as_ref()
            .is_some_and(|round| round.retains(w.handle))
            || self
                .current
                .as_ref()
                .is_some_and(|p| p.work().iter().any(|old| old.handle == w.handle))
            || self
                .retained
                .as_ref()
                .is_some_and(|p| p.batch.iter().any(|old| old.handle == w.handle))
            || self
                .compiler
                .queued
                .as_ref()
                .is_some_and(|p| p.work.iter().any(|old| old.handle == w.handle))
        {
            return Err(Error::State);
        }
        self.compiler.inputs.release(w)?;
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            // Keep the already-fenced peak if the per-round ring overflowed,
            // but identical Request releases contain no new peak observation.
            // Retry a full ring rather than marking an unrecorded line sent.
            if self.fenced_peak.0 == 0 || self.reported_peak == Some(self.fenced_peak) {
                return Ok(());
            }
            use modelos_core::log::{put, put_hex, ring};
            let mut line = [0u8; 224];
            let mut at = put(&mut line, 0, b"ROLE_NATIVE_SHAPE fenced_peak key=");
            for (name, value) in [
                (b"" as &[u8], self.compiler.model.facts().key),
                (b" serial=", self.fenced_peak.2),
                (b" requests=", u64::from(self.fenced_peak.0)),
                (b" logical_rows=", self.fenced_peak.1),
            ] {
                at = put(&mut line, at, name);
                at = put_hex(&mut line, at, value);
            }
            at = put(&mut line, at, b"; actual_published_step\n");
            if ring::try_record(&line[..at]) {
                self.reported_peak = Some(self.fenced_peak);
            }
        }
        Ok(())
    }

    pub(crate) fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        // Validate the whole scheduler batch before changing even private rows.
        let mut rows = 0u32;
        for w in batch.iter() {
            rows = rows
                .checked_add(self.compiler.inputs.round_rows(*w, quantum)?)
                .ok_or(Error::Capacity)?;
        }
        if self.compiler.model.hybrid() && rows > self.compiler.model.facts().rows {
            return Err(Error::Capacity);
        }
        for w in batch {
            w.count = self.compiler.inputs.round_rows(*w, quantum)?;
        }
        Ok(())
    }
    pub(crate) fn mixed(&self) -> bool {
        self.compiler.model.facts().family == 0 || self.compiler.model.hybrid()
    }
    pub(crate) fn prompt_rows(&self) -> u32 {
        if self.compiler.model.hybrid() {
            self.compiler.model.facts().rows
        } else {
            u32::MAX
        }
    }
    pub(crate) fn preferred_prefix_tokens(
        &self,
        position: u32,
        maximum: u32,
    ) -> Result<Option<u32>> {
        if let Some(rounds) = self.compiler.hybrid.as_ref() {
            let chunk = rounds
                .model
                .compiled()
                .and_then(|table| table.prefill(rounds.model.schema()))
                .map_err(|_| Error::Invalid)?
                .1
                .chunk;
            crate::qwen3_5::prefill::preferred_prefix_tokens(position, maximum, chunk)
                .map_err(|_| Error::Invalid)
        } else {
            // Append-only KV can project an earlier committed prefix with
            // SavePrefix. Finish this prompt in its ordinary row budget;
            // the Store still saves prompt_len - 1 for identical-prompt hits.
            Ok(None)
        }
    }
    /// # Safety
    /// All model operands, KV reservations and existing KV state are real,
    /// initialized and fenced. NativeInputs prepares native token/causal bytes
    /// on submit through the same serializer for either model size.
    /// No writer/move may invalidate any target through accepted round drainage.
    /// This queues data only; original builders remain the Program emitters.
    pub(crate) unsafe fn queue(&mut self, round: Round<'a>) -> Result<()> {
        if self.current.is_some() || self.device.in_flight() != 0 || self.compiler.queued.is_some()
        {
            return Err(Error::State);
        }
        if self.compiler.model.hybrid() || round.work.is_empty() {
            return Err(Error::Invalid);
        }
        let sampled = round.plan.sample;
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
    ) -> Result<modelos_core::step::Node<'static>> {
        #[cfg(all(feature = "kernel", target_os = "none"))]
        let cpu_started = modelos_core::platform::envelope::now_ns();
        let result = self.prepare_inner(phase, batch, serial);
        #[cfg(all(feature = "kernel", target_os = "none"))]
        let cpu_elapsed = modelos_core::platform::envelope::now_ns().saturating_sub(cpu_started);
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            // A round happens per token, and a serial line costs about 225
            // bytes at two port exits each, so the line goes to the memory
            // ring and reaches COM1 at the request's end or failure.
            use modelos_core::log::{put, put_hex, ring};
            let mut line = [0u8; 384];
            let mut at = 0;
            at = put(
                &mut line,
                at,
                if result.is_ok() {
                    b"ROLE_NATIVE_ROUND prepared serial="
                } else {
                    b"ROLE_NATIVE_ROUND prepare_error serial="
                },
            );
            at = put_hex(&mut line, at, serial);
            at = put(&mut line, at, b" phase=");
            at = put_hex(&mut line, at, phase as u64);
            at = put(&mut line, at, b" requests=");
            at = put_hex(&mut line, at, batch.len() as u64);
            at = put(&mut line, at, b" logical_rows=");
            at = put_hex(
                &mut line,
                at,
                batch
                    .iter()
                    .fold(0u64, |n, w| n.saturating_add(w.count as u64)),
            );
            if let Some(info) = self.info() {
                at = put(&mut line, at, b" kernels=");
                at = put_hex(&mut line, at, info.kernels as u64);
            }
            if serial <= 3 {
                if let Some(p) = &self.current {
                    at = put(&mut line, at, b" reused=");
                    at = put_hex(&mut line, at, u64::from(p.encoding_reused()));
                    at = put(&mut line, at, b" roots=");
                    at = put_hex(&mut line, at, p.root_count() as u64);
                    at = put(&mut line, at, b" copies=");
                    at = put_hex(&mut line, at, p.copy_count() as u64);
                    at = put(&mut line, at, b" descriptor_upload_bytes=");
                    at = put_hex(&mut line, at, p.descriptor_upload_bytes() as u64);
                }
            }
            if let Err(e) = result {
                at = put(&mut line, at, b" code=");
                at = put_hex(&mut line, at, e as u64);
            }
            at = put(&mut line, at, b" cpu_ns=");
            at = put_hex(&mut line, at, cpu_elapsed);
            at = put(&mut line, at, b"; completion_pending\n");
            ring::record(&line[..at]);
            // A refused prepare cannot reach normal Request retirement. Keep
            // its preceding shape records with the original failure evidence.
            if result.is_err() {
                // Native prepare is serialized on the serving owner core.
                unsafe {
                    ring::flush();
                }
            }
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

    pub(crate) fn prepare_program_step(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: modelos_core::model::program::StepId,
        plan: (
            modelos_core::engine::policy::batch::PendingStep<'_>,
            modelos_core::model::program::SlotLease<'a, 'a>,
        ),
    ) -> Result<modelos_core::model::program::PreparedProgramStep<'a>> {
        let preparation = self.compiler.stable_preparation.ok_or(Error::State)?;
        let (pending, slot) = plan;
        if pending.slot() != slot.identity()
            || pending.intent().entries.len() != batch.len()
            || pending
                .intent()
                .entries
                .iter()
                .zip(batch)
                .any(|(entry, work)| {
                    entry.request.slot != work.handle.slot
                        || entry.request.generation != work.handle.generation
                        || entry.request.request != work.request
                })
        {
            return Err(Error::Stale);
        }
        if self.compiler.model.hybrid() {
            return self.prepare_full_target_step(phase, batch, id, slot);
        }
        if batch.is_empty()
            || self.compiler.model.hybrid()
            || self.current.is_some()
            || self.retained.is_some()
            || self.mtp.is_some()
            || self.device.in_flight() != 0
        {
            return Err(Error::Invalid);
        }
        let rounds = self.compiler.automatic.ok_or(Error::State)?;
        let round = unsafe { rounds.prepare(&self.compiler, phase, batch)? };
        if round.phase != phase || round.work != batch || !round.plan.sample {
            return Err(Error::Invalid);
        }
        let plan = round.plan;
        let assignments = unsafe {
            self.compiler
                .inputs
                .prepare_assignments(batch, plan.inputs.kv())
        }?;
        let mut prepared = match (|| unsafe {
            let (source, cpu) = preparation.slot_rows(&slot)?;
            plan.inputs.prepare_in(
                &self.compiler,
                plan.forward,
                batch,
                assignments,
                source,
                cpu,
            )
        })() {
            Ok(prepared) => prepared,
            Err(error) => {
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
        };
        let (output_range, output) = match unsafe { preparation.slot_readback(&slot) } {
            Ok(output) => output,
            Err(error) => {
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
        };
        if output.len() < batch.len() {
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(Error::Capacity);
        }
        prepared.config.tokens = output_range.address();
        let rows = batch
            .iter()
            .try_fold(0u32, |rows, work| rows.checked_add(work.count))
            .ok_or(Error::Capacity)?;
        if prepared.config.phase != u32::from(phase == Phase::Decode)
            || prepared.config.rows != rows
            || prepared.config.outputs as usize != batch.len()
            || (phase == Phase::Prefill && batch.len() != 1)
            || (phase == Phase::Decode && batch.iter().any(|work| work.count != 1))
        {
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(Error::Invalid);
        }
        let upload = match prepared.upload {
            Some(upload) => upload,
            None => {
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(Error::Invalid);
            }
        };
        let Source::Qwen(model) = self.compiler.model else {
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(Error::Invalid);
        };
        let Some(idle) = self.compiler.idle.as_ref() else {
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(Error::State);
        };
        let shared = idle.storage.windows.shared;
        let local_window = idle.storage.windows.local;
        let local = idle.storage.local;
        let program = match (|| {
            Ok(match preparation.dense_program(phase, prepared.config.rows)? {
                Some(program) => program,
                None => {
                    let mut architecture = [0; qwen3::arch::GRAPH_BYTES];
                    let used = qwen3::arch::forward(
                        &prepared.config,
                        prepared.config.outputs,
                        &mut architecture,
                    )?;
                    let graph = modelos_core::model::graph::Graph::parse(&architecture[..used])?
                        .with_shape_classes(
                            qwen3::arch::dense_shapes(),
                            qwen3::arch::DENSE_GRAPH_VERSION,
                            qwen3::arch::DENSE_VOCABULARY_ABI,
                        )?;
                    let forward = model::Forward {
                        config: prepared.config,
                        layers: plan.forward.layers,
                    };
                    unsafe {
                        preparation.record_dense(
                            model,
                            &graph,
                            qwen3::arch::DENSE_SAMPLE_CLASS,
                            &forward,
                            plan.last_rows,
                            self.compiler.registry,
                            &slot,
                            batch,
                            self.compiler.mappings,
                            upload.source,
                            upload.destination,
                            upload.bytes,
                            modelos_core::gpu::entry::DriverWindows {
                                shared,
                                local: local_window,
                            },
                            local,
                            self.device.channel().views() > 1,
                        )
                    }?
                }
            })
        })() {
            Ok(program) => program,
            Err(error) => {
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
        };
        self.bind_sample_step(preparation, program, slot, upload, batch, id, output_range, output, shared, local_window, local)
    }

    /// Same slot, writer and device preparation for every retained sampled Program.
    #[allow(clippy::too_many_arguments)]
    fn bind_sample_step(
        &mut self,
        preparation: &'a preparation::ProgramPreparation<'a>,
        program: modelos_core::model::program::ProgramRef,
        slot: modelos_core::model::program::SlotLease<'a, 'a>,
        upload: qwen3::program::InputUpload<'a>,
        batch: &'a [Work],
        id: modelos_core::model::program::StepId,
        output_range: MappedRange<'a>,
        output: &'a [UnsafeCell<i64>],
        shared: u64,
        local_window: u64,
        local: modelos_core::gpu::launch::LocalStorage,
    ) -> Result<modelos_core::model::program::PreparedProgramStep<'a>> {
        let metadata = modelos_core::gpu::program::CopyOperands {
            source: slot.storage().rows.address(), destination: upload.destination.address(), bytes: upload.bytes,
        };
        let mut copies = [metadata; crate::qwen3_5::arch::MTP_TARGET_ROWS as usize + 1];
        let copy_count = if let Some(rounds) = self.compiler.hybrid {
            let layout = crate::qwen3_5::workspace::Layout::for_rows(rounds.model.schema(), batch.len() as u32)
                .map_err(|_| Error::Invalid)?;
            let target = layout.view(rounds.workspace, crate::qwen3_5::workspace::Buffer::MtpTarget)
                .map_err(|_| Error::Invalid)?;
            let geometry = rounds.geometry();
            let bytes = u32::try_from(geometry.hidden_row_bytes()).map_err(|_| Error::Capacity)?;
            for (index, work) in batch.iter().enumerate() {
                let destination = geometry.mtp_row(
                    rounds.model.schema(), rounds.state, work.handle.slot, 0,
                    crate::qwen3_5::state::MtpField::TargetHidden,
                ).map_err(|_| Error::Invalid)?;
                copies[index + 1] = modelos_core::gpu::program::CopyOperands {
                    source: target.address() + index as u64 * u64::from(bytes),
                    destination: destination.address(), bytes,
                };
            }
            batch.len() + 1
        } else { 1 };
        let bound = match unsafe {
            preparation.bind_dense(
                program,
                slot,
                upload.destination,
                &copies[..copy_count],
                modelos_core::gpu::entry::DriverWindows {
                    shared,
                    local: local_window,
                },
                local,
                self.device.channel().views() > 1,
            )
        } {
            Ok(bound) => bound,
            Err(error) => {
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
        };
        let product = Product::Tokens(output_range.address());
        let output = &output[..batch.len()];
        let assignments = self.compiler.inputs.assignments();
        let submission = match unsafe { bound.submission(self.compiler.mappings) } {
            Ok(submission) => submission,
            Err(error) => {
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
        };
        let serial = id.get();
        let key = bound.key();
        let compute = modelos_core::step::Node {
            device: 0,
            op: modelos_core::step::Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: &[],
        };
        let mut nodes = [compute, compute];
        let count = if let Some(worker) = self.compiler.mtp_worker {
            let mut accept = unsafe {
                bound.cpu_peer(
                    1,
                    serial,
                    modelos_core::step::Rows {
                        first: 0,
                        count: batch.len() as u32,
                    },
                    None,
                    None,
                )
            }?;
            // This target-only shape has no later GPU reader. The actual
            // collected compute ticket is the CPU descriptor's predecessor.
            if let Err(error) =
                unsafe { worker.prepare_target(&self.compiler.inputs, batch, serial, output) }
            {
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
            accept.after = &[0];
            nodes[1] = accept;
            2
        } else {
            1
        };
        for (work, assignment) in batch.iter().zip(assignments) {
            if let Err(error) = assignment
                .reservation()
                .check_begin(serial, work.position, work.count)
                .map_err(kv_error)
            {
                if let Some(worker) = self.compiler.mtp_worker {
                    unsafe { worker.clear() };
                }
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
        }
        for (work, assignment) in batch.iter().zip(assignments) {
            assignment
                .reservation()
                .begin_write(serial, work.position, work.count)
                .expect("exclusive prevalidated writer");
        }
        if let Err(error) = self.device.prepare(submission) {
            for assignment in assignments {
                unsafe { assignment.reservation().release_writer_after_fence(serial) }
                    .expect("no Op was posted");
            }
            if let Some(worker) = self.compiler.mtp_worker {
                unsafe { worker.clear() };
            }
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(error);
        }
        let ports = [Some(&self.device), None];
        let prepared_step: modelos_core::model::program::PreparedProgramStep<'a> = match unsafe {
            bound.prepare_step(
                id,
                &nodes[..count],
                batch,
                &ports[..count],
                (),
                Some(output),
            )
        } {
            Ok(step) => step,
            Err((error, _, bound, _)) => {
                self.device.clear_prepared()?;
                for assignment in assignments {
                    unsafe { assignment.reservation().release_writer_after_fence(serial) }
                        .map_err(kv_error)?;
                }
                drop(bound);
                if let Some(worker) = self.compiler.mtp_worker {
                    unsafe { worker.clear() };
                }
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(error);
            }
        };
        self.retained = Some(RetainedRound {
            id: serial,
            batch,
            product,
            output,
        });
        Ok(prepared_step)
    }

    pub(super) fn full_target_shape(&self, phase: Phase, batch: &[Work]) -> Result<bool> {
        if phase != Phase::Decode || !self.uses_mtp()
            || self.compiler.mtp_worker.is_none()
            || batch.len() != crate::qwen3_5::arch::MTP_TARGET_ROWS as usize
            || self.compiler.model.facts().batch != crate::qwen3_5::arch::MTP_TARGET_ROWS
        {
            return Ok(false);
        }
        for &input in batch {
            if input.position == 0
                || (input.position as usize) < self.compiler.inputs.prompt(input)?.len()
            {
                return Ok(false);
            }
            // Planner facts precede normalize: the engine still carries the
            // original prompt length in count. This action consumes one row.
            let work = Work { count: 1, ..input };
            self.compiler.inputs.validate_work(work)?;
            if self.compiler.inputs.cached(work)?.is_some() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn prepare_full_target_step(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: modelos_core::model::program::StepId,
        slot: modelos_core::model::program::SlotLease<'a, 'a>,
    ) -> Result<modelos_core::model::program::PreparedProgramStep<'a>> {
        if !self.full_target_shape(phase, batch)? || !self.is_idle() {
            return Err(Error::State);
        }
        let result = (|| {
            let preparation = self.compiler.stable_preparation.ok_or(Error::State)?;
            let rounds = self.compiler.hybrid.ok_or(Error::State)?;
            let assignments = unsafe { self.compiler.inputs.prepare_assignments(batch, rounds.kv()) }?;
            let (output_range, output) = unsafe { preparation.slot_readback(&slot) }?;
            if output.len() < batch.len() { return Err(Error::Capacity); }
            let prepared = unsafe { rounds.prepare_full_target(
                batch, self.compiler.inputs.words(), assignments, output_range,
            ) }.map_err(|_| Error::Invalid)?;
            let crate::qwen3_5::rounds::Recipe::Decode(wave) = prepared.wave else { return Err(Error::Invalid); };
            let bytes = prepared.upload.ok_or(Error::State)?.bytes;
            let (source, cpu) = unsafe { preparation.slot_rows(&slot) }?;
            let upload = unsafe { rounds.metadata.copy_source_into(source, cpu, bytes) }
                .map_err(|_| Error::Invalid)?;
            let idle = self.compiler.idle.as_ref().ok_or(Error::State)?;
            let windows = modelos_core::gpu::entry::DriverWindows {
                shared: idle.storage.windows.shared, local: idle.storage.windows.local,
            };
            let local = idle.storage.local;
            let program = match preparation.dense_program(Phase::Decode, batch.len() as u32)? {
                Some(program) => program,
                None => unsafe { preparation.record_hybrid_target(
                    rounds.model, &wave, self.compiler.registry, &slot, batch,
                    self.compiler.mappings, qwen3::program::InputUpload {
                        source: upload.source, destination: upload.destination, bytes: upload.bytes,
                    }, self.compiler.hybrid_backing, modelos_core::gpu::entry::DriverWindows { shared: windows.shared, local: windows.local }, local,
                    self.device.channel().views() > 1,
                ) }?,
            };
            self.bind_sample_step(
                preparation, program, slot, upload, batch, id, output_range, output,
                windows.shared, windows.local, local,
            )
        })();
        if result.is_err() && self.device.in_flight() == 0 && self.retained.is_none() {
            unsafe { self.compiler.inputs.clear_assignments() };
        }
        result
    }

    fn prepare_inner(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
    ) -> Result<modelos_core::step::Node<'static>> {
        if self.current.is_some() || self.device.in_flight() != 0 {
            return Err(Error::State);
        }
        let key = Key {
            program: self.compiler.model.facts().key,
            segment: phase as u32,
            bindings: serial,
        };
        let (compiled, assignments) = if let Some(rounds) = self.compiler.hybrid {
            let mut decode_rows = 0;
            let mut extend = false;
            let mut sample = false;
            for w in batch {
                self.compiler.inputs.validate_work(*w)?;
                if (w.position as usize) < self.compiler.inputs.prompt(*w)?.len() {
                    extend = true;
                } else {
                    if extend {
                        return Err(Error::Invalid);
                    }
                    decode_rows += 1;
                }
                sample |= self.compiler.inputs.needs_sample(*w)?;
            }
            if (phase == Phase::Prefill) != extend {
                return Err(Error::Invalid);
            }
            let assignments =
                unsafe { self.compiler.inputs.prepare_assignments(batch, rounds.kv()) }?;
            let prepared = unsafe {
                rounds.prepare(
                    batch,
                    self.compiler.inputs.words(),
                    assignments,
                    decode_rows,
                    self.compiler.readback.range,
                )
            }
            .map_err(|_| Error::Invalid)?;
            let mut idle = self.compiler.idle.take().ok_or(Error::State)?;
            if self.device.channel().views() > 1 {
                idle.storage.initialize_context = true;
            }
            let c = &self.compiler;
            use crate::qwen3_5::rounds::Recipe;
            let compiled = match &prepared.wave {
                Recipe::Decode(wave) => rounds.model.prepare_wave(
                    wave,
                    c.registry,
                    idle,
                    key,
                    batch,
                    batch,
                    c.mappings,
                    sample,
                    prepared.upload,
                ),
                Recipe::Prompt(wave) => rounds.model.prepare_prompt(
                    wave,
                    c.registry,
                    idle,
                    key,
                    batch,
                    batch,
                    c.mappings,
                    sample,
                    prepared.upload,
                ),
            }
            .map_err(|_| Error::Invalid)?;
            (compiled, assignments)
        } else {
            // Only the automatic owner retains this same immutable layer/KV
            // table for the binding's lifetime. Queued rounds keep the
            // original decode-only encoding reuse rule.
            let fixed_prefill = self.compiler.queued.is_none();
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
            let plan_phase = if round.plan.forward.config.phase == 0 {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            if phase != plan_phase {
                return Err(Error::Invalid);
            }
            let plan = round.plan;
            let assignments = unsafe {
                self.compiler
                    .inputs
                    .prepare_assignments(batch, plan.inputs.kv())
            }?;
            let prepared = plan
                .inputs
                .prepare(&self.compiler, plan.forward, batch, assignments)?;
            let mut idle = self.compiler.idle.take().ok_or(Error::State)?;
            // Another Instance's view of this channel may have set the context's
            // local memory and windows since this one's last round.
            if self.device.channel().views() > 1 {
                idle.storage.initialize_context = true;
            }
            let c = &self.compiler;
            let forward = model::Forward {
                config: prepared.config,
                layers: plan.forward.layers,
            };
            let Source::Qwen(model) = c.model else {
                return Err(Error::Invalid);
            };
            let compiled = model
                .prepare_native(
                    &forward,
                    plan.last_rows,
                    c.registry,
                    idle,
                    key,
                    batch,
                    c.mappings,
                    plan.sample,
                    prepared.upload,
                    fixed_prefill,
                )
                .map_err(|_| Error::Invalid)?;
            (compiled, assignments)
        };
        let c = &self.compiler;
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
                unsafe { a.reservation().release_writer_after_fence(serial) }.expect("no Op was posted");
            }
            let compiled = self.current.take().unwrap();
            self.compiler.idle = Some(unsafe { compiled.into_idle() });
            return Err(error);
        }
        Ok(modelos_core::step::Node {
            device: 0,
            op: modelos_core::step::Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: &[],
        })
    }
    pub(crate) fn retire(
        &mut self,
        proof: modelos_core::model::program::RetiredStep<'_>,
        out: &mut [u32],
    ) -> Result<()> {
        #[cfg(all(feature = "kernel", target_os = "none"))]
        let cpu_started = modelos_core::platform::envelope::now_ns();
        if self.device.in_flight() != 0 || self.device.channel().in_flight() {
            return Err(Error::State);
        }
        if self.mtp.is_some() {
            return self.retire_mtp(proof, out);
        }
        let (id, batch, product, retained_output) =
            match (self.current.as_ref(), self.retained.as_ref()) {
                (Some(current), None) => (
                    current.key().bindings,
                    current.work(),
                    current.product(),
                    None,
                ),
                (None, Some(current)) => (
                    current.id,
                    current.batch,
                    current.product,
                    Some(current.output),
                ),
                _ => return Err(Error::State),
            };
        let (step_id, step_batch) = match &proof {
            Ok(done) => (done.id(), done.batch()),
            Err(drained) => (drained.id(), drained.batch()),
        };
        if id != step_id || batch != step_batch || out.len() != step_batch.len() {
            return Err(Error::Stale);
        }
        let publish = proof.is_ok();
        let withdrawn = match &proof {
            Err(drained) => !drained.was_accepted(),
            Ok(_) => false,
        };
        let validation = if publish {
            match product {
                Product::Hidden(_) => Ok(()),
                Product::Tokens(address) => match retained_output {
                    Some(cells) => Readback::validate_cells(cells, self.compiler.model.facts().vocab)
                        .and_then(|()| {
                            self.compiler.mtp_worker.map_or(Ok(()), |worker| {
                                unsafe { worker.completed(step_id, batch) }.map(|_| ())
                            })
                        }),
                    None => self.compiler.readback.validate(
                        address,
                        out.len(),
                        self.compiler.model.facts().vocab,
                    ),
                },
            }
        } else {
            Err(Error::State)
        };
        // GDN mutates its committed row in place. Append-only KV abort cannot
        // roll that row back. Keep the same Program/writer/pins for recovery;
        // do not expose the preceding Version or let a new round reuse it.
        // A withdrawn preparation accepted no Op and changed no GDN bytes.
        if self.compiler.model.hybrid() && !withdrawn && validation.is_err() {
            self.in_place_failed = true;
            return Err(Error::Quarantined);
        }
        let proof = match (proof, validation) {
            (Ok(done), Err(error)) => Err(done.reject(error)),
            (proof, _) => proof,
        };
        let state = match proof {
            Ok(done) => unsafe { self.compiler.inputs.commit_work(&done, done.batch(), &[]) },
            Err(drained) => self
                .compiler
                .inputs
                .assignments()
                .iter()
                .try_for_each(|a| unsafe { abort_kv_for_step(&drained, a.reservation()) }),
        };
        // An unknown publication/abort failure retains Compiled, its actual
        // immutable Step and all pins for recovery; it cannot become idle.
        if let Err(error) = state {
            if self.compiler.model.hybrid() {
                self.in_place_failed = true;
            }
            return Err(error);
        }
        if publish && self.compiler.model.hybrid() && retained_output.is_some() {
            let states = unsafe {
                self.compiler
                    .mtp_worker
                    .ok_or(Error::State)?
                    .completed(step_id, batch)
            }?;
            for (&work, &speculation) in batch.iter().zip(states) {
                self.compiler.inputs.set_speculation(work, speculation)?;
            }
        }
        let result = match (validation, Ok::<(), Error>(())) {
            (Ok(()), Ok(())) => match product {
                Product::Hidden(_) => {
                    out.fill(0);
                    Ok(())
                }
                Product::Tokens(address) => {
                    match retained_output {
                        Some(cells) => Readback::read_cells(cells, out),
                        None => self.compiler.readback.read_validated(address, out),
                    }
                    Ok(())
                }
            },
            (Err(error), _) | (_, Err(error)) => Err(error),
        };
        if publish && result.is_ok() && batch.len() as u32 > self.fenced_peak.0 {
            self.fenced_peak = (
                batch.len() as u32,
                batch.iter().map(|w| u64::from(w.count)).sum(),
                step_id,
            );
        }
        #[cfg(all(feature = "kernel", target_os = "none"))]
        if publish && result.is_ok() && retained_output.is_some() && self.compiler.model.hybrid() {
            // The same StepId is emitted by ROLE_ENGINE_PROGRAM after this
            // retirement succeeds. Widths describe the actual retained target,
            // not an inferred MTP verifier or future draft budget.
            let rows = batch.iter().map(|work| u64::from(work.count)).sum();
            modelos_core::log::note(b"ROLE_NATIVE_MTP", &[
                (b" serial=", step_id),
                (b" verify=", 0),
                (b" accepted_inputs=", rows),
                (b" requests=", batch.len() as u64),
                (b" target_rows=", rows),
                (b" proposal_rows=", 0),
                (b" prime_rows=", 0),
                (b" draft_rows=", 0),
                (b" owner_round_trips=", 0),
                (b" compute_submissions=", 1),
                (b" cpu_peers=", 1),
            ]);
        }
        self.device.clear_prepared()?;
        if let Some(current) = self.current.take() {
            let mut idle = unsafe { current.into_idle() };
            if !withdrawn {
                idle.storage.initialize_context = false;
            }
            self.compiler.idle = Some(idle);
        } else {
            self.retained.take().ok_or(Error::State)?;
        }
        if let Some(worker) = self.compiler.mtp_worker {
            unsafe { worker.clear() };
        }
        unsafe { self.compiler.inputs.clear_assignments() };
        #[cfg(all(feature = "kernel", target_os = "none"))]
        let cpu_elapsed = modelos_core::platform::envelope::now_ns().saturating_sub(cpu_started);
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            use modelos_core::log::{put, put_hex, ring};
            // Keep the device-clock field and original readback suffix intact
            // at maximum-width serials; record to RAM, never per-token COM1.
            let mut line = [0u8; 192];
            let mut at = 0;
            at = put(&mut line, at, b"ROLE_NATIVE_ROUND fenced serial=");
            at = put_hex(&mut line, at, step_id);
            at = put(&mut line, at, b" published=");
            at = put_hex(&mut line, at, u64::from(result.is_ok() && publish));
            at = put(&mut line, at, b" gpu_ns=");
            at = put_hex(
                &mut line,
                at,
                self.device.last_duration_ns().unwrap_or(0),
            );
            at = put(&mut line, at, b" cpu_ns=");
            at = put_hex(&mut line, at, cpu_elapsed);
            at = put(&mut line, at, b"; original_commit_and_readback\n");
            ring::record(&line[..at]);
            // No flush here: a round happens per token, and the line waits in
            // the ring until the server releases the request (or it fails).
        }
        result
    }
    pub(crate) unsafe fn restore(
        &self,
        work: Work,
        version: &modelos_core::memory::Version,
        done: &modelos_core::model::program::CompletedStep<'_>,
    ) -> Result<()> {
        if !self.is_idle() || self.compiler.queued.is_some() {
            return Err(Error::State);
        }
        self.compiler.inputs.restore(work, version, done)
    }
    pub(crate) fn version(&self, work: Work) -> Result<modelos_core::memory::Version> {
        if self.in_place_failed {
            return Err(Error::Quarantined);
        }
        Ok(self.compiler.inputs.reservation(work)?.version())
    }
    fn checkpoint_view(
        &self,
        w: Work,
        copy: modelos_core::model::runtime::StateCopy,
    ) -> Result<qwen3::checkpoint::KvCheckpoint<'_>> {
        if !self.is_idle() || self.compiler.queued.is_some() {
            return Err(Error::State);
        }
        let reservation = self.compiler.inputs.reservation(w)?;
        let prompt = match copy {
            modelos_core::model::runtime::StateCopy::Restore(_) => {
                self.compiler.inputs.prompt(w)?
            }
            _ => self.compiler.inputs.consumed(w)?,
        };
        self.compiler
            .automatic
            .as_ref()
            .ok_or(Error::State)?
            .checkpoint(reservation, self.compiler.mappings, copy, prompt)
    }
    pub(crate) fn checkpoint_layout(
        &self,
        w: Work,
        copy: modelos_core::model::runtime::StateCopy,
    ) -> Result<Option<modelos_core::model::runtime::CheckpointLayout>> {
        if self.compiler.model.hybrid() {
            return Ok(self.hybrid_checkpoint(w, copy)?.map(|v| v.layout()));
        }
        Ok(Some(self.checkpoint_view(w, copy)?.layout()))
    }
    pub(crate) fn checkpoint(
        &self,
        w: Work,
        copy: modelos_core::model::runtime::StateCopy,
        schema: &mut [u8],
        regions: &mut [modelos_core::memory::Region],
    ) -> Result<modelos_core::model::runtime::CheckpointLayout> {
        if self.compiler.model.hybrid() {
            return self
                .hybrid_checkpoint(w, copy)?
                .ok_or(Error::State)?
                .encode(schema, regions);
        }
        self.checkpoint_view(w, copy)?.encode(schema, regions)
    }
    fn hybrid_checkpoint(
        &self,
        w: Work,
        copy: modelos_core::model::runtime::StateCopy,
    ) -> Result<Option<crate::qwen3_5::checkpoint::Checkpoint<'_, 'a>>> {
        if !self.is_idle() || self.compiler.queued.is_some() {
            return Err(Error::State);
        }
        self.compiler
            .hybrid
            .as_ref()
            .ok_or(Error::State)?
            .checkpoint(
                self.compiler.inputs.reservation(w)?,
                self.compiler.mappings,
                copy,
                match copy {
                    modelos_core::model::runtime::StateCopy::Restore(_) => {
                        self.compiler.inputs.prompt(w)?
                    }
                    _ => self.compiler.inputs.consumed(w)?,
                },
            )
    }
    pub(crate) fn info(&self) -> Option<ProgramInfo> {
        self.current.as_ref().map(|p| ProgramInfo {
            key: p.key(),
            kernels: p.kernel_count(),
            roots: p.root_count(),
            copies: p.copy_count(),
            encoding_reused: p.encoding_reused(),
        })
    }
    pub(crate) fn descriptors(&self) -> Option<&[u8]> {
        self.current.as_ref().map(|p| p.descriptor_bytes())
    }
    pub(crate) fn is_idle(&self) -> bool {
        self.current.is_none()
            && self.retained.is_none()
            && self.mtp.is_none()
            && !self.in_place_failed
            && self.device.in_flight() == 0
            && !self.device.channel().in_flight()
    }
}

fn kv_error(error: modelos_core::memory::Error) -> Error {
    match error {
        modelos_core::memory::Error::Stale => Error::Stale,
        modelos_core::memory::Error::Invalid => Error::Invalid,
        modelos_core::memory::Error::Capacity | modelos_core::memory::Error::NoSpace => {
            Error::Capacity
        }
        modelos_core::memory::Error::Busy => Error::State,
        modelos_core::memory::Error::Uncertain => Error::Quarantined,
    }
}
/// Return an append writer only after the original Step has drained.
/// # Safety
/// The prepared Step covers the actual producers, readers and visibility
/// fences for this private append. Its prior committed bytes remain intact.
unsafe fn abort_kv_for_step(
    drained: &modelos_core::model::program::DrainedProof<'_>,
    reservation: &modelos_core::memory::KvReservation,
) -> Result<()> {
    if reservation.writer() != Some(drained.id()) {
        return Err(Error::Stale);
    }
    let mut matches = drained.batch().iter().filter(|work| {
        work.handle == reservation.handle() && work.request == reservation.request()
    });
    matches.next().ok_or(Error::Stale)?;
    if matches.next().is_some() {
        return Err(Error::Invalid);
    }
    reservation
        .release_writer_after_fence(drained.id())
        .map_err(kv_error)
}

#[cfg(test)]
mod input_range_tests;
