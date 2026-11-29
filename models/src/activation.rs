// SPDX-License-Identifier: MIT
//! Image-selected model activation ports. Native Images currently carry the
//! Qwen tensor schema with one native Program implementation; Graph/Flash has a
//! distinct schema and must supply a complete binding before it can join here.
//! Selection uses the checked Image ABI and tensor contract, never its name,
//! disk ordinal, a captured address or a compiled model configuration.
use super::{
    flash,
    qwen3::execution::Binding,
    qwen3::{self, execution as qwen},
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        channel::Channel,
        execution::Flight,
        page_tables::Mapping,
        program::{StagingLayout, Storage},
    },
    image::{modules::Registry, Header, NativeBinding, NativeDirectory},
    memory::ReservationSource,
    ActivationState, ActivationStep, Error, Result,
};

/// The words a round's push stream spends besides its own packets: the local
/// pushbuffer and first context setup, one gather copy a bank (17 CAB5 words
/// and 6 acquire words, the same 23 `StagingLayout::for_launches` allows), one
/// root, and the device timer. A prefill round carries far more packet words
/// than a window does launches, so it adds these to its replay instead.
fn push_tail_words(max_copies: usize) -> usize {
    (max_copies + 2) * 23 + 13 + 4096
}

/// Qwen's checked tensor view for typed Program producers. The factory retains
/// its private initialized serializers beside this view in Image-owned storage.
pub struct Qwen<'a> {
    model: qwen3::Model<'a>,
}
struct Context<'a> {
    qwen: UnsafeCell<Option<Qwen<'a>>>,
    facts: Header,
    architecture: [u8; qwen3::arch::GRAPH_BYTES],
    architecture_bytes: usize,
    inputs: UnsafeCell<Option<Inputs<'a>>>,
    metadata: UnsafeCell<Option<Metadata<'a>>>,
    output: UnsafeCell<Option<Output<'a>>>,
    arguments: UnsafeCell<Option<Arguments<'a>>>,
    preparation: UnsafeCell<Option<qwen::preparation::ProgramPreparation<'a>>>,
}

const fn dense_state_contract() -> modelos_core::model::StateContract {
    modelos_core::model::StateContract::Versioned {
        recurrent: modelos_core::model::HistoryWrites::Absent,
        draft: modelos_core::model::HistoryWrites::Absent,
    }
}
impl<'a> Qwen<'a> {
    pub fn validate_native(directory: &NativeDirectory<'_>) -> Result<()> {
        if directory.metadata().family != 0 {
            return Err(Error::Invalid);
        }
        qwen3::validate(directory).map_err(|_| Error::Invalid)
    }
    pub fn bind(binding: NativeBinding<'a>) -> Result<Self> {
        Self::validate_native(binding.directory())?;
        Ok(Self {
            model: qwen3::Model::bind(binding).map_err(|_| Error::Invalid)?,
        })
    }
    /// Original immutable tensor view for typed Program producers.
    pub fn model(&self) -> &qwen3::Model<'a> {
        &self.model
    }
    pub fn facts(&self) -> Header {
        self.model.facts()
    }
    pub fn validate_registry(&self, registry: Registry<'_>) -> modelos_core::gpu::Result<()> {
        self.model.validate_registry(registry)
    }
    pub fn state_layout(&self) -> Result<StateLayout> {
        qwen::activation::StateLayout::for_model(&self.model)
    }
    /// Model-owned geometry for a capacity selected and charged by the owner.
    pub fn state_layout_for_tokens(&self, tokens: u32) -> Result<StateLayout> {
        qwen::activation::StateLayout::for_tokens(&self.model, tokens)
    }
    pub fn execution_layout(&self, registry: Registry<'_>) -> Result<ExecutionLayout> {
        qwen::activation::ExecutionLayout::for_model(&self.model, registry)
            .map(ExecutionLayout::Qwen3)
    }
    /// # Safety
    /// Same exact coherent alias, exclusion and retention contract as the OS port.
    pub unsafe fn initialize_inputs(
        &self,
        range: MappedRange<'a>,
        words: &'a mut [u64],
        source: &'a mut dyn ReservationSource,
    ) -> Result<Inputs<'a>> {
        let f = self.facts();
        qwen::Inputs::after_mapping(range, words, f.sequence, f.batch as usize, source)
            .map(Inputs::Qwen3)
    }
    /// # Safety
    /// Same exact coherent alias, exclusion and retention contract as the OS port.
    pub unsafe fn initialize_metadata(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<Metadata<'a>> {
        qwen::NativeInputs::after_mapping(range, cpu, destination, kv).map(Metadata::Qwen3)
    }
    /// # Safety
    /// Same exact coherent alias, exclusion and retention contract as the OS port.
    pub unsafe fn initialize_output(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<i64>],
    ) -> Result<Output<'a>> {
        qwen::Readback::after_mapping(range, cpu).map(Output::Qwen3)
    }
    /// # Safety
    /// Original complete activation, mapping/command aliases and backing are
    /// retained through drainage as required by Binding::after_activation.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_execution(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        output: Output<'a>,
        inputs: Inputs<'a>,
    ) -> core::result::Result<Binding<'a>, (Error, Channel<'a>)> {
        let Output::Qwen3(o) = output;
        let Inputs::Qwen3(i) = inputs;
        qwen::Binding::after_activation(
            activation,
            channel,
            queue_id,
            flights,
            &self.model,
            registry,
            storage,
            mappings,
            o,
            i,
        )
    }
}
/// Same original model state recipe; it carries no model selection tag.
pub use qwen::activation::StateLayout;

/// Private architecture-owned prompt/Version views in the Image's charged arena.
pub enum Inputs<'a> {
    Qwen3(qwen::Inputs<'a>),
}
/// Model serializer views over the same original coherent input storage.
pub enum Metadata<'a> {
    Qwen3(qwen::NativeInputs<'a>),
}
/// Original sampled-output cells, retained until whole-Step Commit/readback.
pub enum Output<'a> {
    Qwen3(qwen::Readback<'a>),
}
/// Model argument ABI, device scratch and descriptor/push capacity requirements.
#[derive(Clone, Copy)]
pub enum ExecutionLayout {
    Qwen3(qwen::activation::ExecutionLayout),
    /// A Flash graph round's own wire counts, read from the Image's
    /// templates. No QMD or push is built here; the counts are what the
    /// templates already declare.
    Flash {
        staging: StagingLayout,
        frame: Layout,
        workspace_bytes: u64,
    },
}
impl ExecutionLayout {
    pub fn staging(&self) -> StagingLayout {
        match self {
            Self::Qwen3(p) => p.staging,
            Self::Flash { staging, .. } => *staging,
        }
    }
    pub fn frame(&self) -> Layout {
        match self {
            Self::Qwen3(p) => p.frame,
            Self::Flash { frame, .. } => *frame,
        }
    }
    pub fn workspace_bytes(&self) -> u64 {
        match self {
            Self::Qwen3(p) => p.workspace_bytes,
            Self::Flash {
                workspace_bytes, ..
            } => *workspace_bytes,
        }
    }
    /// Initialize only model arguments in the owner's original charged frame.
    /// # Safety
    /// Same exact pinned CPU alias/MMU/exclusion contract as the model's
    /// ExecutionLayout::initialize. This is neither an allocator nor a fence.
    pub unsafe fn initialize<'a>(
        &self,
        model: &Qwen<'_>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<Arguments<'a>> {
        match (self, model) {
            (Self::Flash { .. }, _) => Err(Error::Invalid),
            (Self::Qwen3(p), Qwen { model: m, .. }) => {
                p.initialize(m, frame, kv, stride).map(Arguments::Qwen3)
            }
        }
    }
}
/// Pinned live argument views, changed only by the existing idle model owner.
pub enum Arguments<'a> {
    Qwen3(qwen::activation::Arguments<'a>),
}
impl<'a> Arguments<'a> {
    /// Attach real mapped scratch and the original metadata serializer.
    /// # Safety
    /// No accepted reader exists; all original operand Objects/mappings and
    /// CPU records stay live/exclusive through round drainage and recovery.
    pub unsafe fn rounds(
        self,
        model: &'a Qwen<'a>,
        registry: Registry<'a>,
        scratch: MappedRange<'a>,
        metadata: &'a Metadata<'a>,
        kv_slots: u32,
        compute_units: u32,
    ) -> Result<Automatic<'a>> {
        match (self, model, metadata) {
            (Self::Qwen3(a), Qwen { model: m, .. }, Metadata::Qwen3(i)) => {
                let slot = a.runtime;
                a.rounds(m, registry, scratch, i, kv_slots, compute_units)
                    .map(|r| Automatic { rounds: r, slot })
            }
        }
    }
}
/// One model's initialized live-data provider plus its exact retained runtime slot.
pub struct Automatic<'a> {
    rounds: qwen::NativeRounds<'a>,
    slot: *mut Option<qwen::RuntimeSlot<'a>>,
}
impl<'a> Binding<'a> {
    /// Attach live data and transfer the original binding into the charged slot.
    /// The returned OS handle never moves its model/device/compiler backing.
    /// Failure returns the same retained binding, so recovery owns the channel.
    pub fn with_automatic(
        self,
        arguments: Automatic<'a>,
    ) -> core::result::Result<
        modelos_core::model::Binding<'a>,
        (Error, modelos_core::model::Binding<'a>),
    > {
        let result = self.with_native_rounds(arguments.rounds);
        let (binding, error) = match result {
            Ok(b) => (b, None),
            Err((e, b)) => (b, Some(e)),
        };
        // Arguments is linear and was created only from a fresh private frame.
        // No accepted reader exists. Its original activation owner retains the
        // frame, and all maps/operands, for the complete returned handle borrow.
        let slot: &'a mut Option<qwen::RuntimeSlot<'a>> = unsafe { &mut *arguments.slot };
        debug_assert!(slot.is_none());
        *slot = Some(qwen::RuntimeSlot::new(binding));
        let retained = slot
            .as_mut()
            .unwrap()
            .binding()
            .expect("initial runtime binding");
        match error {
            None => Ok(retained),
            Some(e) => Err((e, retained)),
        }
    }
}

/// Flash's checked model in the same charged metadata frame.
///
/// It holds the parsed graph Image, which owns the checked prompt, Live,
/// Experts and catalogue views. `facts` answers from the Image: the key and
/// vocabulary are the directory's, the row count is the Live port's, and the
/// shapes are the prompt weights' geometry. Activation owns the command,
/// scratch and coherent argument Objects; this context keeps their typed
/// views and the architecture data for the runtime.
pub struct FlashContext<'a> {
    pub model: flash::Model<'a>,
    architecture: [u8; flash::arch::GRAPH_BYTES],
    architecture_bytes: usize,
    composition_layout: core::cell::Cell<Option<flash::runtime::NativeExecutionLayout>>,
    composition_frame: UnsafeCell<Option<flash::runtime::NativeExecutionArguments<'a>>>,
    state_banks:
        UnsafeCell<[Option<modelos_core::image::BankBinding<'a>>; flash::runtime::MAX_REQUESTS]>,
    pool_mappings: core::cell::Cell<&'a [&'a Mapping]>,
    /// The OS's sampled-output cells, bound before the runtime is handed
    /// over, exactly as the native context binds its readback.
    output: UnsafeCell<Option<qwen::Readback<'a>>>,
    /// The runtime this context hands the OS at activation. It lives in the
    /// same charged frame as the model, so one parse of the Image serves
    /// both, and the OS handle never points at storage this context loses.
    slot: UnsafeCell<Option<flash::runtime::FlashSlot<'a>>>,
    /// The slot's CPU ring, its walk and their AP registration, in the same
    /// charged frame: the AP borrows all three until the Assignment stops.
    queue: UnsafeCell<modelos_core::engine::CpuQueue<1>>,
    walk: UnsafeCell<Option<flash::walk::Walk>>,
    assignment: UnsafeCell<Option<modelos_core::engine::cpu::dispatch::Assignment<'a, 'a>>>,
    /// The helpers' rings, walks and registrations, one a further AP, and
    /// their scratch: they compute the CPU share with the walk.
    helper_queues: [UnsafeCell<modelos_core::engine::CpuQueue<1>>; flash::walk::MAX_HELPERS],
    helper_walks: [UnsafeCell<Option<flash::walk::Walk>>; flash::walk::MAX_HELPERS],
    helper_assignments: [UnsafeCell<
        Option<modelos_core::engine::cpu::dispatch::Assignment<'a, 'a>>,
    >; flash::walk::MAX_HELPERS],
    helper_scratch: UnsafeCell<Option<modelos_core::platform::objects::RamBuffer>>,
    helper_devices:
        UnsafeCell<[Option<modelos_core::engine::CpuDevice<'a, 1>>; flash::walk::MAX_HELPERS]>,
    /// `layer * experts + expert` per cache slot the residency table names,
    /// how many it names, and how many the activation filled.
    cache_index: UnsafeCell<[u32; MAX_CACHE_SLOTS]>,
    cache_named: core::cell::Cell<u32>,
    cache_va: core::cell::Cell<u64>,
    cache_offsets: UnsafeCell<[u64; MAX_CACHE_SLOTS]>,
    cache_chunks: UnsafeCell<[modelos_core::model::CacheChunk; MAX_CACHE_CHUNKS]>,
    cache_chunks_count: core::cell::Cell<usize>,
    cache_filled: core::cell::Cell<u32>,
    /// The weight source disk and the missed-Expert pool the walk waits on,
    /// and the walk's CPU kernel scratch.
    filler: flash::walk::Filler,
    scratch: UnsafeCell<core::mem::MaybeUninit<flash::walk::Scratch>>,
}
/// The cache slots a Flash context can name (the shipped Image names 12,317).
pub const MAX_CACHE_SLOTS: usize = 16384;
pub use modelos_core::model::MAX_CACHE_CHUNKS;
impl<'a> FlashContext<'a> {
    /// Bind the walk over the Live ports, give it a CPU ring and register the
    /// ring on AP 1, then wake it; the helpers take the other APs.
    unsafe fn start_walks(
        &'a self,
        mappings: &'a [&'a modelos_core::gpu::page_tables::Mapping],
        join: flash::walk::WindowJoin,
    ) -> Result<modelos_core::engine::CpuDevice<'a, 1>> {
        if (*self.assignment.get()).is_some() {
            return Err(Error::State);
        }
        let core = modelos_core::engine::cpu::dispatch::online_workers() as u32;
        if core == 0 {
            return Err(Error::Capacity);
        }
        let walk = (*self.walk.get()).insert(flash::walk::Walk::bind(
            &self.model,
            mappings,
            self.cache_filled.get(),
            &(&*self.cache_offsets.get())[..self.cache_named.get() as usize],
            &self.filler,
            (*self.scratch.get()).as_mut_ptr(),
            join,
        )?);
        // The walk runs on AP 1, the first core after the owner (a P-core in
        // both guest profiles of docs/osdi/plan.md), and every other AP takes
        // the CPU share with it: a helper walk on a
        // ring of its own, with its own scratch (the "every stage on every
        // core" rule, and the design's CPU workers).
        let helpers = (core as usize - 1).min(flash::walk::MAX_HELPERS);
        let scratch_bytes = core::mem::size_of::<flash::walk::Scratch>() as u64;
        if helpers != 0 && (*self.helper_scratch.get()).is_none() {
            if let Ok(buffer) = modelos_core::platform::objects::RamBuffer::allocate(
                2,
                scratch_bytes * helpers as u64,
                4096,
            ) {
                core::ptr::write_bytes(
                    buffer.pointer(),
                    0,
                    (scratch_bytes * helpers as u64) as usize,
                );
                *self.helper_scratch.get() = Some(buffer);
            }
        }
        let mut started = 0usize;
        if let Some(buffer) = (*self.helper_scratch.get()).as_ref() {
            for h in 0..helpers {
                let scratch = buffer
                    .pointer()
                    .add(h * scratch_bytes as usize)
                    .cast::<flash::walk::Scratch>();
                let helper = (*self.helper_walks[h].get()).insert(walk.helper(scratch));
                let Ok((device, assignment)) =
                    modelos_core::engine::cpu::dispatch::Assignment::with_kernels(
                        &mut *self.helper_queues[h].get(),
                        helper,
                    )
                else {
                    break;
                };
                let assignment = (*self.helper_assignments[h].get()).insert(assignment);
                if assignment.publish(h as u32 + 2).is_err() {
                    *self.helper_assignments[h].get() = None;
                    break;
                }
                #[cfg(all(feature = "kernel", target_os = "none"))]
                if modelos_core::platform::processor::wake(h as u32 + 2).is_err() {
                    break;
                }
                (*self.helper_devices.get())[h] = Some(device);
                started += 1;
            }
        }
        walk.set_helpers(started as u32);
        let (device, assignment) = modelos_core::engine::cpu::dispatch::Assignment::with_kernels(
            &mut *self.queue.get(),
            walk,
        )?;
        let assignment = (*self.assignment.get()).insert(assignment);
        assignment.publish(1)?;
        #[cfg(all(feature = "kernel", target_os = "none"))]
        modelos_core::platform::processor::wake(1).map_err(|_| Error::Engine)?;
        Ok(device)
    }
}
impl<'a> modelos_core::model::Model<'a> for FlashContext<'a> {
    fn facts(&self) -> Header {
        self.model.facts()
    }
    unsafe fn bind_tensors(&self, binding: modelos_core::image::TensorBinding<'a>) -> Result<()> {
        self.model.prompt().weights().bind(binding)
    }
    /// The windows the graph was captured with: every captured constant bank
    /// 0 holds them (0x2f0 shared, 0x2f8 local; checked on the shipped Image,
    /// local 0x7eff41000000, shared 0x7f0000000000), and its kernels form
    /// generic addresses from them.
    /// The resident Expert cache the residency table names: its slots at
    /// `plan.cache_base`, packed by each slot's own Expert format.
    fn cache(&self) -> Option<modelos_core::model::Cache> {
        let plan = &self.model.live().plan;
        (self.cache_named.get() != 0).then(|| modelos_core::model::Cache {
            va: self.cache_va.get(),
            blob: plan.cache_blob,
            slots: self.cache_named.get(),
        })
    }
    fn cache_ram(&self) -> bool {
        !self.model.experts().disk_initialization()
    }
    fn bind_cache(&self, va: u64, chunks: &[modelos_core::model::CacheChunk]) -> Result<()> {
        if !self.model.experts().disk_initialization() || self.cache_va.get() != 0 || va == 0 {
            return Err(Error::State);
        }
        // Only the placed prefix is live. Keep the unplaced profile tail for
        // ordinary misses, with its immutable source keys and slot formats.
        unsafe {
            let old = &mut *self.cache_chunks.get();
            let offsets = &mut *self.cache_offsets.get();
            for (before, after) in old.iter().zip(chunks) {
                if (before.first, before.slots, before.bytes)
                    != (after.first, after.slots, after.bytes)
                {
                    return Err(Error::Invalid);
                }
            }
            for (before, after) in old.iter_mut().zip(chunks) {
                for slot in before.first..before.first + before.slots {
                    offsets[slot as usize] = offsets[slot as usize]
                        .checked_sub(before.offset)
                        .and_then(|at| at.checked_add(after.offset))
                        .ok_or(Error::Capacity)?;
                }
                *before = *after;
            }
        }
        self.cache_va.set(va);
        Ok(())
    }
    fn cache_chunk(&self, index: usize) -> Result<Option<modelos_core::model::CacheChunk>> {
        Ok((index < self.cache_chunks_count.get())
            .then(|| unsafe { (*self.cache_chunks.get())[index] }))
    }
    fn cache_slot_offset(&self, slot: u32) -> Result<u64> {
        if slot >= self.cache_named.get() {
            return Err(Error::Invalid);
        }
        Ok(unsafe { (*self.cache_offsets.get())[slot as usize] })
    }
    fn cache_parts(
        &self,
        slot: u32,
        out: &mut [modelos_core::model::CachePart; 3],
    ) -> Result<usize> {
        if slot >= self.cache_named.get() {
            return Err(Error::Invalid);
        }
        let entry = unsafe { (*self.cache_index.get())[slot as usize] };
        let experts = self.model.live().residency.experts;
        if entry == u32::MAX || experts == 0 {
            return Err(Error::Invalid);
        }
        let parts = self
            .model
            .expert_parts(entry / experts, entry % experts)
            .map_err(|_| Error::Invalid)?;
        for (cell, part) in out.iter_mut().zip(parts) {
            *cell = modelos_core::model::CachePart {
                logical: part.logical,
                bytes: part.bytes,
                destination: part.destination,
            };
        }
        Ok(3)
    }
    fn cache_filled(&self, filled: u32) {
        self.cache_filled.set(filled.min(self.cache_named.get()));
    }
    fn initial_content(&self, mappings: &[&modelos_core::gpu::page_tables::Mapping]) -> Result<()> {
        // Fresh ports are charged with arguments, bound after these transfers.
        // Their table is built from the actual filled prefix at execution bind.
        if self.model.image().graphs.count() == 0 {
            return Ok(());
        }
        flash::walk::mark_misses(&self.model, mappings, self.cache_filled.get())
    }
    /// Keep the weight source disk: the walk's missed Experts are read
    /// through it into the pool.
    #[cfg(feature = "kernel")]
    fn adopt_weights(
        &self,
        reader: modelos_core::image::activation::body::WeightReader,
        table: modelos_core::engine::policy::Placement,
    ) -> Option<modelos_core::image::activation::body::WeightReader> {
        unsafe {
            self.filler
                .adopt(
                    &self.model,
                    reader,
                    &(&*self.cache_index.get())[..self.cache_filled.get() as usize],
                    table.ram_keep,
                )
                .err()
        }
    }
    #[cfg(feature = "kernel")]
    fn poll_weights(&self) -> Result<bool> {
        unsafe { self.filler.poll_weights(&self.model) }
    }
    #[cfg(feature = "kernel")]
    fn drain_weights(&self) -> Result<bool> {
        unsafe { self.filler.drain_weights() }
    }
    #[cfg(feature = "kernel")]
    fn release_weights(&self) -> Result<Option<modelos_core::WeightReader>> {
        unsafe { self.filler.release_reader() }
    }
    #[cfg(feature = "kernel")]
    fn ram_tier_chunk(&self, index: usize) -> Option<(modelos_core::memory::ObjectId, u64)> {
        self.filler.chunk(index)
    }
    #[cfg(feature = "kernel")]
    fn set_ram_tier_gpu(&self, index: usize, va: u64) {
        self.filler.set_gpu_chunk(index, va)
    }
    #[cfg(feature = "kernel")]
    unsafe fn set_ram_tier_mappings(&self, mappings: &'a [&'a Mapping]) {
        self.pool_mappings.set(mappings);
    }
    #[cfg(feature = "kernel")]
    fn ram_tier_surplus(&self) -> Option<usize> {
        self.filler.ram_tier_surplus()
    }
    #[cfg(feature = "kernel")]
    unsafe fn detach_ram_tier(&self, keep: usize) -> bool {
        unsafe { self.filler.detach_chunks(keep) }
    }
    #[cfg(feature = "kernel")]
    unsafe fn give_back_ram_tier(&self, index: usize) -> Result<()> {
        unsafe { self.filler.give_back_chunk(index) }
    }
    fn driver_windows(&self) -> Option<modelos_core::gpu::entry::DriverWindows> {
        let context = self.model.image().graphs.context().ok()?;
        Some(modelos_core::gpu::entry::DriverWindows {
            local: context.local_window,
            shared: context.shared_window,
        })
    }
    /// The largest low plus high local size any captured QMD asks for
    /// (word 37; 16-byte units). On the shipped Image every one asks for a
    /// high size of 0x72, 1,824 bytes a thread: the captured stack.
    fn local_bytes_per_thread(&self) -> u32 {
        let graphs = &self.model.image().graphs;
        let mut most = 0u32;
        for index in 0..graphs.count() {
            let Ok(template) = graphs.get(index) else {
                continue;
            };
            for q in 0..template.qmds() {
                if let Ok(qmd) = template.qmd(q) {
                    let words = qmd.words[37];
                    most = most.max(((words & 0xffff) + (words >> 16)).saturating_mul(16));
                }
            }
        }
        most
    }
    /// Every kernel this Image names must be exactly one admitted entry.
    ///
    /// The graph Image names kernels by their original mangled entry symbol,
    /// which is what an admitted `Entry` binds, so the match is the symbol
    /// itself — not a name, ordinal or a caller's configuration. A symbol
    /// with no entry, or with two (an ambiguous choice), is refused; more
    /// admitted entries than the Image needs are the image's own banks.
    /// The prompt names each kernel's own program bank and its original
    /// mangled symbol; that pair is what an admitted `Entry` binds, so the
    /// pairs are the prompt's, in the prompt's order.
    fn kernel_bindings(
        &self,
        mut out: Option<&mut [modelos_core::image::KernelBinding<'a>]>,
    ) -> modelos_core::Result<usize> {
        let prompt = self.model.prompt();
        let mut count = 0;
        let mut append = |binding| -> Result<()> {
            if let Some(out) = out.as_deref_mut() {
                *out.get_mut(count).ok_or(Error::Capacity)? = binding;
            }
            count += 1;
            Ok(())
        };
        // The prompt names only dispatchable kernels, so each binds as an
        // `Entry`; its slots are the prompt's, in the prompt's order.
        for index in 0..prompt.kernels() {
            let Some(binding) = self.model.kernel_binding(index)? else {
                continue;
            };
            // Several operation roles can name the same original entry. The
            // registry admits that source once; role indices stay in Prompt.
            let seen = (0..index).try_fold(false, |seen, previous| -> Result<bool> {
                Ok(seen || self.model.kernel_binding(previous)? == Some(binding))
            })?;
            if seen {
                continue;
            }
            append(binding)?;
        }
        // The prompt header names the two modules that define the Image's
        // undefined imports: `vprintf` and `__assertfail` in the first,
        // `__cuda_syscall_asmFuncs` in the second. 9 of the 24 modules call
        // them (196 of the 269 kernels). They bind as callable-only programs,
        // so the one module loader resolves each import to its definition,
        // as it does for a native Image's callable modules.
        let (printf_module, asm_module) = prompt.symbol_modules();
        for (module, name) in [
            (printf_module, "vprintf"),
            (printf_module, "__assertfail"),
            (asm_module, "__cuda_syscall_asmFuncs"),
        ] {
            append(self.model.import_binding(module, name)?)?;
        }
        Ok(count)
    }
    fn validate_registry(&self, registry: Registry<'_>) -> modelos_core::gpu::Result<()> {
        use modelos_core::gpu::Error as GpuError;
        let prompt = self.model.prompt();
        for index in 0..prompt.kernels() {
            let Some(kernel) = prompt.kernel(index).map_err(|_| GpuError::Invalid)? else {
                continue;
            };
            let symbol = kernel.name.as_bytes();
            let mut matched = registry
                .entries
                .iter()
                .filter(|e| e.source().entry == symbol);
            if matched.next().is_none() {
                return Err(GpuError::Missing);
            }
            if matched.next().is_some() {
                return Err(GpuError::Invalid);
            }
        }
        Ok(())
    }
    /// Flash's session state is the Image's own slot banks (`slot_schema`):
    /// the window reads and writes them at their captured VAs, and
    /// `bind_execution` takes no state range. The OS's state pool therefore
    /// only carries the Live port's token count, one byte a token (`KvPool`
    /// needs at least that). It was the Image's `State` schema over those
    /// tokens, 3.65 GiB of VRAM that nothing read, which left Flash's own
    /// VRAM-tier banks no room beside 0.6B and 8B (`graph-native-route-r76`).
    fn state_layout(&self) -> Result<modelos_core::model::StateLayout> {
        if self.model.image().graphs.count() == 0 {
            let layout = flash::state::allocation::StateLayout::for_model(&self.model)?;
            return Ok(modelos_core::model::StateLayout {
                kv_tokens: layout
                    .context
                    .checked_mul(layout.banks)
                    .ok_or(Error::Capacity)?,
                kv_stride: 1,
                kv_bytes: layout.device.size() as u64,
                input_bytes: 0,
                metadata_bytes: layout.metadata.size() as u64,
                page_tokens: 1,
            });
        }
        let kv_tokens = self.model.live().max_tokens;
        Ok(modelos_core::model::StateLayout {
            kv_tokens,
            kv_stride: 1,
            kv_bytes: u64::from(kv_tokens),
            input_bytes: 0,
            metadata_bytes: 0,
            page_tokens: 1,
        })
    }
    /// One Flash round's capacity in the one recorder's wire (`Sequence`,
    /// which `flash::program` records into): every template's launches keep a
    /// resident descriptor, at the stride of the largest admitted constant
    /// bank; one Program runs one template, so the largest template bounds
    /// its pushes. The templates' own captured QMD and push words are checked
    /// here as admission, and their counts are what the recorder replays.
    fn execution_layout(
        &self,
        registry: Registry<'_>,
    ) -> Result<modelos_core::model::ExecutionLayout> {
        let graphs = &self.model.image().graphs;
        if graphs.count() == 0 {
            // Generic planning uses one unit; the device entry below replaces
            // it with the actual hardware geometry before binding storage.
            return self.execution_layout_for_device(registry, 1);
        }
        let (mut kernels, mut round, mut replay, mut packets) = (0usize, 0usize, 0usize, 0usize);
        for index in 0..graphs.count() {
            let template = graphs.get(index).map_err(|_| Error::Invalid)?;
            let qmds = template.qmds() as usize;
            let pushes = template.pushes() as usize;
            if qmds == 0 || pushes == 0 {
                return Err(Error::Invalid);
            }
            for q in 0..template.qmds() {
                template.qmd(q).map_err(|_| Error::Invalid)?;
            }
            for p in 0..template.pushes() {
                template.push(p).map_err(|_| Error::Invalid)?;
            }
            // A round's launches are the template's captured packets, not
            // its QMDs: the prefill template publishes one packet per
            // publication (6,897) and carries 165,528 resident descriptors,
            // so sizing the push stream by the QMD count overstates it 24×
            // and crosses the recorder's 2²¹-word bound.
            //
            // Only a template this build can run sizes the arena: a prefill
            // once a policy lets the owner pick it for a Step
            // (`Policy::any_prefill`). The
            // prefill's own figures are large — 6,804 packets are 8.4 MB of
            // push and 163,296 QMDs are 601 MB of descriptors — and sizing
            // for them took the VRAM the RAM tier's slots live in: 0x400
            // slots instead of 0x300, and the window rounds' second round
            // named a tier slot past them (`tier=0x1b00`, `PASS_ERROR
            // code=5`). A window round's arena is what a window round needs.
            let runs = template.kind() != modelos_core::image::TEMPLATE_PREFILL
                || modelos_core::engine::Policy::any_prefill();
            if !runs {
                continue;
            }
            round = round.max(pushes);
            // A prefill round replays the packets of the publications that
            // deliver its own rows, so its push words follow the widest round
            // the runtime runs, not the template's full height.
            if template.kind() == modelos_core::image::TEMPLATE_PREFILL {
                // One run's packets: the largest prefix a submission takes.
                // The runtime's own budget, so the arena and the run it
                // sizes are the same width: a run also spends its frame
                // (context setup, root, root acquire, release) outside the
                // packets, and an arena sized by a wider run refuses the
                // narrower one with `Bounds`.
                let run = flash::program::packet_run(&template, flash::runtime::packet_budget())
                    .map_err(|_| Error::Capacity)?;
                replay = replay.max(
                    flash::program::replay_words(&template, (0, run))
                        .map_err(|_| Error::Capacity)?,
                );
                packets = packets.max(run as usize);
                // One descriptor a launch, and a prefill publication launches
                // eight of its twenty-four QMDs (all of them for a window).
                // A run replays `run` publications and nothing wider, so the
                // staging holds what one run launches: the template's whole
                // 163,296 QMDs are 631 MB of descriptors, and charging them
                // beside the native model left the Flash Instance's own
                // acceptance with no room (`prepare_error code=2`, Capacity).
                kernels = kernels
                    .checked_add((run as usize).checked_mul(8).ok_or(Error::Capacity)?)
                    .ok_or(Error::Capacity)?;
            } else {
                // A window launches every QMD, so its staging follows the
                // template's own count.
                kernels = kernels.checked_add(qmds).ok_or(Error::Capacity)?;
            }
        }
        let bank = registry
            .entries
            .iter()
            .map(|e| e.resources().constant0_bytes)
            .max()
            .ok_or(Error::Invalid)?;
        // A prefill round's push stream is its replayed packets plus the
        // recorder's own tail (the local pushbuffer, each run's root, the
        // descriptor publication and the timer). `for_launches` sizes a
        // window's at 14 words a launch; a replayed packet is far larger, so
        // the arena is the larger of the two rules.
        let staging = StagingLayout::for_launches(bank, kernels, round, flash::runtime::MAX_COPIES)
            .map_err(|_| Error::Capacity)?;
        let staging = StagingLayout {
            push_words: staging
                .push_words
                .max(
                    // Each replayed packet is rooted and flushed on its own
                    // (`Sequence::packet`), so the run spends one frame a
                    // packet, not one a run: rooting only the first packet
                    // left the rest unpublished, and reserving one frame
                    // overflowed the arena at packet 4,968
                    // (`PACKET_REFUSE step=packet code=2`).
                    replay
                        .checked_add(push_tail_words(flash::runtime::MAX_COPIES))
                        .and_then(|n| {
                            n.checked_add(flash::runtime::packet_frame().checked_mul(packets)?)
                        })
                        .ok_or(Error::Capacity)?,
                )
                .min((1 << 21) - 1),
            ..staging
        };
        flash::runtime::layout_note(
            b"ROLE_GRAPH_LAYOUT push=",
            &[
                (b"", staging.push_words as u64),
                (b" replay=", replay as u64),
                (b" launch_rule=", 0),
                (b" round=", round as u64),
                (b" kernels=", kernels as u64),
                (b" desc=", staging.descriptors as u64),
            ],
        );
        Ok(modelos_core::model::ExecutionLayout {
            // A round's copies: the activation's upload of every VRAM-tier
            // bank, or a Request's slot state (`FlashSlot::round_copies`).
            staging,
            // Flash's argument views are the Live port's own declared
            // arrays: `plan.arrays[n]` names each one's virtual address and
            // `plan.sizes[n]` its bytes, and the ledger already proves every
            // one of them lies inside the `plan` role without overlap. The
            // frame therefore charges nothing of its own; what the device
            // scratch needs is the plan's own declared staging capacity.
            frame: Layout::new::<()>(),
            workspace_bytes: u64::from(self.model.live().plan.staging_cap),
        })
    }
    fn execution_layout_for_device(
        &self,
        registry: Registry<'_>,
        units: u32,
    ) -> Result<modelos_core::model::ExecutionLayout> {
        let captured = if self.model.image().graphs.count() != 0 {
            Some(self.execution_layout(registry)?)
        } else {
            None
        };
        let graph = modelos_core::model::graph::Graph::parse(
            &self.architecture[..self.architecture_bytes],
        )?;
        let bank = registry
            .entries
            .iter()
            .map(|e| e.resources().constant0_bytes)
            .max()
            .ok_or(Error::Invalid)?;
        let composition = flash::runtime::CompositionLayout::new(&self.model, &graph, units, bank)?;
        let native = flash::runtime::NativeExecutionLayout::new(&self.model, composition)?;
        let mut execution = captured.unwrap_or(modelos_core::model::ExecutionLayout {
            staging: composition.staging,
            frame: native.frame,
            workspace_bytes: native.workspace.size() as u64,
        });
        execution.frame = native.frame;
        execution.workspace_bytes = native.workspace.size() as u64;
        execution.staging.descriptors = execution
            .staging
            .descriptors
            .max(composition.staging.descriptors);
        execution.staging.push_words = execution
            .staging
            .push_words
            .max(composition.staging.push_words);
        execution.staging.kernels = execution.staging.kernels.max(composition.staging.kernels);
        self.composition_layout.set(Some(native));
        Ok(execution)
    }
    fn execution_layout_before_code(
        &self,
        bank: usize,
        units: u32,
    ) -> Result<Option<modelos_core::model::ExecutionLayout>> {
        // A captured layout is the registry's own; only the native one is
        // known before Code, and it is the one `execution_layout_for_device`
        // returns for the same bank and units.
        if self.model.image().graphs.count() != 0 {
            return Ok(None);
        }
        let graph = modelos_core::model::graph::Graph::parse(
            &self.architecture[..self.architecture_bytes],
        )?;
        let composition = flash::runtime::CompositionLayout::new(&self.model, &graph, units, bank)?;
        let native = flash::runtime::NativeExecutionLayout::new(&self.model, composition)?;
        Ok(Some(modelos_core::model::ExecutionLayout {
            staging: composition.staging,
            frame: native.frame,
            workspace_bytes: native.workspace.size() as u64,
        }))
    }
    unsafe fn initialize_inputs(
        &self,
        _: MappedRange<'a>,
        _: &'a mut [u64],
        _: &'a mut dyn ReservationSource,
    ) -> Result<()> {
        Err(Error::Invalid)
    }
    unsafe fn initialize_metadata(
        &self,
        source: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<()> {
        if self.model.image().graphs.count() != 0 {
            return Err(Error::Invalid);
        }
        if self.model.native_state().is_some() {
            return Err(Error::State);
        }
        let layout = flash::state::allocation::StateLayout::for_model(&self.model)?;
        // The native state spans the KV's one VA range, over every extent.
        let kv = kv
            .head(layout.device.size() as u64)
            .map_err(|_| Error::Invalid)?;
        self.model.bind_native_state(layout.bind_with_rotary(
            source,
            cpu,
            destination,
            kv,
            self.model.prompt().weights().rotary_table().unwrap_or(&[]),
        )?)
    }
    /// The graph's `out` role writes one sampled token per row; the OS
    /// retains the coherent Object at `range`, and these are its cells.
    unsafe fn initialize_output(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<i64>],
    ) -> Result<()> {
        let slot = &mut *self.output.get();
        if slot.is_some() {
            return Err(Error::State);
        }
        *slot = Some(qwen::Readback::after_mapping(range, cpu)?);
        Ok(())
    }
    unsafe fn initialize_arguments(
        &self,
        _: Registry<'a>,
        frame: &'a mut [u8],
        _: MappedRange<'a>,
        _: u64,
    ) -> Result<()> {
        let layout = self.composition_layout.get().ok_or(Error::State)?;
        *self.composition_frame.get() = Some(flash::runtime::NativeExecutionArguments::initialize(
            layout, frame,
        )?);
        Ok(())
    }
    unsafe fn bind_argument_mapping(&self, range: MappedRange<'a>) -> Result<()> {
        (*self.composition_frame.get())
            .as_mut()
            .ok_or(Error::State)?
            .bind_mapping(range)
    }
    /// Park: the walks' AP gives its ring back before the ring, the walk and
    /// the slot are cleared, so a re-activation registers them again.
    unsafe fn retire(&self) {
        if let Some(assignment) = (*self.assignment.get()).as_ref() {
            if assignment.stop().is_ok() {
                let mut spins = 0u64;
                while !assignment.is_stopped() && spins < 1_000_000_000 {
                    spins += 1;
                    core::hint::spin_loop();
                }
            }
        }
        for h in 0..flash::walk::MAX_HELPERS {
            if let Some(assignment) = (*self.helper_assignments[h].get()).as_ref() {
                if assignment.stop().is_ok() {
                    let mut spins = 0u64;
                    while !assignment.is_stopped() && spins < 1_000_000_000 {
                        spins += 1;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        if let Some(native) = (&*self.slot.get())
            .as_ref()
            .and_then(|s| s.native_execution())
        {
            let _ = native.retain_cache_entries(
                &self.model,
                &mut (&mut *self.cache_index.get())[..self.cache_named.get() as usize],
            );
        }
        *self.slot.get() = None;
        *self.state_banks.get() = [const { None }; flash::runtime::MAX_REQUESTS];
        *self.assignment.get() = None;
        *self.walk.get() = None;
        *self.queue.get() = modelos_core::engine::CpuQueue::new();
        for h in 0..flash::walk::MAX_HELPERS {
            (*self.helper_devices.get())[h] = None;
            *self.helper_assignments[h].get() = None;
            *self.helper_walks[h].get() = None;
            *self.helper_queues[h].get() = modelos_core::engine::CpuQueue::new();
        }
        self.model.release_native_live();
        self.model.prompt().weights().release();
        *self.composition_frame.get() = None;
        self.pool_mappings.set(&[]);
        *self.output.get() = None;
        self.model.release_native_state();
    }
    /// The graph device is the one the activation already took: same channel,
    /// same queue, same flights. Flash's programs are the Image's own, so no
    /// operand view beyond the channel and its flights is bound here.
    unsafe fn bind_execution(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        workspace: MappedRange<'a>,
        _: u32,
        units: u32,
    ) -> core::result::Result<modelos_core::model::Binding<'a>, modelos_core::model::BindFailure<'a>>
    {
        use modelos_core::model::BindFailure;
        let admitted = (|| {
            if queue_id > i32::MAX as u32
                || channel.engine() != modelos_core::gpu::channel::Engine::Compute
                || activation.activation_id() == 0
                || !activation.activation_batch_empty()
                || activation.activation_state() != ActivationState::Complete
            {
                return Err(Error::State);
            }
            storage.validate().map_err(|_| Error::Invalid)?;
            self.validate_registry(registry)
                .map_err(|_| Error::Invalid)?;
            // Every mapping the admitted registry names must be a mapping the
            // activation retained, exactly as the native path checks. The
            // Image's own banks are the registry's entries; `flash::Model`
            // adds no mapping of its own beyond them.
            let _ = mappings;
            for required in registry
                .entries
                .iter()
                .map(|e| e.code())
                .chain(registry.functions.iter().map(|f| f.code()))
            {
                if !mappings.iter().any(|m| core::ptr::eq(*m, required)) {
                    return Err(Error::Invalid);
                }
            }
            let frame = (*self.composition_frame.get()).ok_or(Error::State)?;
            if self
                .composition_layout
                .get()
                .ok_or(Error::State)?
                .composition
                .units
                != units
            {
                return Err(Error::Invalid);
            }
            let graph = modelos_core::model::graph::Graph::parse(
                &self.architecture[..self.architecture_bytes],
            )?;
            let (composition, native) = frame.finish(graph, workspace)?;
            let original = &self.model.live().plan;
            native.bind_window_ports(
                &self.model,
                &composition,
                modelos_core::model::Cache {
                    va: self.cache_va.get(),
                    blob: original.cache_blob,
                    slots: self.cache_named.get(),
                },
                self.cache_filled.get(),
                &(&*self.cache_index.get())[..self.cache_named.get() as usize],
            )?;
            let role = self.model.live().residency;
            let pointer = match native.port_host(flash::Role {
                va: role.va,
                bytes: role.bytes,
            })? {
                Some(pointer) => pointer,
                None => flash::runtime::host_view(&self.model, mappings, role.va, role.bytes)?,
            };
            let table = core::slice::from_raw_parts(
                pointer.cast::<UnsafeCell<i32>>(),
                usize::try_from(role.bytes / 4).map_err(|_| Error::Capacity)?,
            );
            let resident = flash::runtime::ResidentSources::after_activation(
                &self.model,
                table,
                &(&*self.cache_offsets.get())[..self.cache_named.get() as usize],
                self.cache_filled.get(),
                mappings,
            )?;
            Ok((composition, resident, native))
        })();
        let (composition, resident, native) = match admitted {
            Ok(views) => views,
            Err(error) => return Err(BindFailure::Channel(error, channel)),
        };
        // A second bind without a detach is a state error, and the channel
        // goes back untouched because no device has been built from it yet.
        let slot: &'a mut Option<flash::runtime::FlashSlot<'a>> = &mut *self.slot.get();
        if slot.is_some() {
            return Err(BindFailure::Channel(Error::State, channel));
        }
        // Composition borrows the actual state assignment the activation
        // retained, including Mapping's own Object-generation lease. Captured
        // Images without a complete mapped schema keep their existing path.
        let banks: &'a mut [Option<modelos_core::image::BankBinding<'a>>;
                    flash::runtime::MAX_REQUESTS] = &mut *self.state_banks.get();
        for (index, bank) in banks.iter_mut().enumerate() {
            *bank = self
                .model
                .slot_schema(index as u32)
                .ok()
                .and_then(|schema| {
                    modelos_core::image::BankBinding::after_activation(schema, mappings).ok()
                });
        }
        // The graph's output cells are bound before this runtime exists; a
        // bind without them could never publish a token.
        let output = match (&mut *self.output.get()).take() {
            Some(output) => output,
            None => return Err(BindFailure::Channel(Error::State, channel)),
        };
        // The per-layer walks run on the last AP, on a ring this context
        // owns, published and woken before the round can post to it.
        let join = match (|| {
            let role = self.model.live().roles.ids;
            let keys = match native.port_host(role)? {
                Some(pointer) => pointer,
                None => flash::runtime::host_view(
                    &self.model,
                    mappings,
                    role.va,
                    u64::from(self.model.live().plan.cap) * 4,
                )?,
            };
            composition.window_join(&self.model, mappings, keys.cast())
        })() {
            Ok(join) => join,
            Err(error) => {
                *(&mut *self.output.get()) = Some(output);
                return Err(BindFailure::Channel(error, channel));
            }
        };
        let cpu = match self.start_walks(mappings, join) {
            Ok(cpu) => cpu,
            Err(error) => {
                *(&mut *self.output.get()) = Some(output);
                return Err(BindFailure::Channel(error, channel));
            }
        };
        let device = match modelos_core::gpu::execution::GpuDevice::new(channel, &[], flights) {
            Ok(device) => device,
            Err((error, channel)) => {
                *(&mut *self.output.get()) = Some(output);
                return Err(BindFailure::Channel(error, channel));
            }
        };
        // `flash::program` records into coherent staging only: the descriptors
        // are written where the GPU reads them, so the CPU-visible source
        // stands as the descriptor range and nothing is uploaded.
        let storage = Storage {
            descriptors: storage.descriptor_source.unwrap_or(storage.descriptors),
            descriptor_source: None,
            ..storage
        };
        *slot = Some(flash::runtime::FlashSlot::new(
            activation.activation_id(),
            &self.model,
            device,
            output,
            registry,
            storage,
            mappings,
            Some(cpu),
            Some(&self.filler),
        ));
        if let Some(bound) = slot.as_mut() {
            bound.bind_pool_mappings(&self.pool_mappings);
            bound.bind_state_banks(core::array::from_fn(|i| banks[i].as_ref()));
            bound.bind_composition(composition);
            bound.bind_native_execution(native);
            bound.bind_resident_sources(resident);
            bound.bind_join_writer(modelos_core::engine::policy::join_split);
            for device in (*self.helper_devices.get()).iter_mut() {
                if let Some(device) = device.take() {
                    if bound.add_helper(device).is_err() {
                        break;
                    }
                }
            }
        }
        // The activation id was checked nonzero above, so the binding
        // constructor cannot refuse.
        Ok(slot
            .as_mut()
            .expect("a just-bound Flash slot")
            .binding()
            .expect("a nonzero activation id"))
    }
}

/// Executable-supplied factory. No OS architecture registry or name lookup.
pub struct Models;
/// The one factory supplied by the executable composition root.
pub static FACTORY: Models = Models;
impl modelos_core::model::Factory for Models {
    fn native_layout(&self, directory: &NativeDirectory<'_>) -> Result<Layout> {
        if matches!(
            directory.tensor_inline_named(b"modelos.qwen3_5"),
            Ok(Some(_))
        ) {
            return modelos_core::model::Factory::native_layout(
                &crate::qwen3_5::activation::FACTORY,
                directory,
            );
        }
        Qwen::validate_native(directory)?;
        Ok(Layout::new::<Context<'static>>())
    }
    /// A graph Image is Flash's. `flash::Model::parse` is the schema check;
    /// it refuses any directory whose parts disagree, so a Qwen Image that
    /// reached here would be refused rather than misread.
    fn graph_layout(&self, directory: &modelos_core::image::Directory<'_>) -> Result<Layout> {
        flash::Model::parse(directory.input()).map_err(|_| Error::Invalid)?;
        Ok(Layout::new::<FlashContext<'static>>())
    }
    /// Bind the Flash model into the charged context frame.
    ///
    /// # Safety
    /// `storage` is exclusive, aligned to `graph_layout` for this directory,
    /// and stays pinned with the Image bytes through every returned user.
    unsafe fn bind_graph<'a>(
        &self,
        directory: &modelos_core::image::Directory<'a>,
        storage: &'a mut [u8],
    ) -> Result<&'a dyn modelos_core::model::Model<'a>> {
        let layout = <Self as modelos_core::model::Factory>::graph_layout(self, directory)?;
        if storage.len() != layout.size() || storage.as_ptr() as usize % layout.align() != 0 {
            return Err(Error::Invalid);
        }
        let context = storage.as_mut_ptr().cast::<FlashContext<'a>>();
        context.write(FlashContext {
            model: flash::Model::parse(directory.input()).map_err(|_| Error::Invalid)?,
            architecture: [0; flash::arch::GRAPH_BYTES],
            architecture_bytes: 0,
            composition_layout: core::cell::Cell::new(None),
            composition_frame: UnsafeCell::new(None),
            state_banks: UnsafeCell::new([const { None }; flash::runtime::MAX_REQUESTS]),
            pool_mappings: core::cell::Cell::new(&[]),
            output: UnsafeCell::new(None),
            slot: UnsafeCell::new(None),
            queue: UnsafeCell::new(modelos_core::engine::CpuQueue::new()),
            walk: UnsafeCell::new(None),
            assignment: UnsafeCell::new(None),
            helper_queues: [const { UnsafeCell::new(modelos_core::engine::CpuQueue::new()) };
                flash::walk::MAX_HELPERS],
            helper_walks: [const { UnsafeCell::new(None) }; flash::walk::MAX_HELPERS],
            helper_assignments: [const { UnsafeCell::new(None) }; flash::walk::MAX_HELPERS],
            helper_scratch: UnsafeCell::new(None),
            helper_devices: UnsafeCell::new([const { None }; flash::walk::MAX_HELPERS]),
            cache_index: UnsafeCell::new([u32::MAX; MAX_CACHE_SLOTS]),
            cache_named: core::cell::Cell::new(0),
            cache_va: core::cell::Cell::new(0),
            cache_offsets: UnsafeCell::new([0; MAX_CACHE_SLOTS]),
            cache_chunks: UnsafeCell::new(
                [modelos_core::model::CacheChunk::EMPTY; MAX_CACHE_CHUNKS],
            ),
            cache_chunks_count: core::cell::Cell::new(0),
            cache_filled: core::cell::Cell::new(0),
            filler: flash::walk::Filler::new(),
            scratch: UnsafeCell::new(core::mem::MaybeUninit::uninit()),
        });
        (*context).architecture_bytes =
            flash::arch::prompt_pass(&(*context).model, &mut (*context).architecture)?;
        core::ptr::write_bytes((*(*context).scratch.get()).as_mut_ptr(), 0, 1);
        let named = (*context)
            .model
            .cache_slots(&mut *(*context).cache_index.get())?;
        let named = named.min(MAX_CACHE_SLOTS as u32);
        (*context).cache_named.set(named);
        if !(*context).model.experts().disk_initialization() {
            (*context)
                .cache_va
                .set((*context).model.live().plan.cache_base);
        }
        let chunks = (*context).model.pack_cache(
            &(&*(*context).cache_index.get())[..named as usize],
            &mut *(*context).cache_offsets.get(),
            &mut *(*context).cache_chunks.get(),
        )?;
        (*context).cache_chunks_count.set(chunks);
        Ok(&*context)
    }
    unsafe fn bind_native<'a>(
        &self,
        binding: NativeBinding<'a>,
        storage: &'a mut [u8],
    ) -> Result<&'a dyn modelos_core::model::Model<'a>> {
        if matches!(
            binding.directory().tensor_inline_named(b"modelos.qwen3_5"),
            Ok(Some(_))
        ) {
            return modelos_core::model::Factory::bind_native(
                &crate::qwen3_5::activation::FACTORY,
                binding,
                storage,
            );
        }
        let layout =
            <Self as modelos_core::model::Factory>::native_layout(self, binding.directory())?;
        if storage.len() != layout.size() || storage.as_ptr() as usize % layout.align() != 0 {
            return Err(Error::Invalid);
        }
        let context = storage.as_mut_ptr().cast::<Context<'a>>();
        let qwen = Qwen::bind(binding)?;
        let facts = qwen.facts();
        context.write(Context {
            qwen: UnsafeCell::new(Some(qwen)),
            facts,
            architecture: [0; qwen3::arch::GRAPH_BYTES],
            architecture_bytes: 0,
            inputs: UnsafeCell::new(None),
            metadata: UnsafeCell::new(None),
            output: UnsafeCell::new(None),
            arguments: UnsafeCell::new(None),
            preparation: UnsafeCell::new(None),
        });
        (*context).architecture_bytes = qwen3::arch::dense_decode(
            facts.layers,
            facts.hidden,
            facts.intermediate,
            facts.query_heads,
            facts.kv_heads,
            facts.head_dim,
            &mut (*context).architecture,
        )?;
        Ok(&*context)
    }
}
impl<'a> Context<'a> {
    fn live(&self) -> Result<&Qwen<'a>> {
        unsafe { (&*self.qwen.get()).as_ref().ok_or(Error::State) }
    }
}
impl<'a> modelos_core::model::Model<'a> for Context<'a> {
    fn facts(&self) -> Header {
        self.facts
    }
    fn execution_graph(
        &self,
        shape: modelos_core::model::graph::ShapeClassId,
    ) -> modelos_core::gpu::Result<modelos_core::model::ModelGraphBinding<'_>> {
        let graph =
            modelos_core::model::graph::Graph::parse(&self.architecture[..self.architecture_bytes])
                .and_then(|graph| graph.with_shape_classes(qwen3::arch::dense_shapes()))
                .and_then(|graph| {
                    graph.with_template_revision(
                        qwen3::arch::DENSE_GRAPH_VERSION,
                        qwen3::arch::DENSE_VOCABULARY_ABI,
                    )
                })
                .map_err(|_| modelos_core::gpu::Error::Invalid)?;
        modelos_core::model::ModelGraphBinding::new(graph, shape)
    }
    fn state_contract(&self) -> modelos_core::model::StateContract {
        dense_state_contract()
    }
    fn validate_registry(&self, registry: Registry<'_>) -> modelos_core::gpu::Result<()> {
        self.live()
            .map_err(|_| modelos_core::gpu::Error::Invalid)?
            .validate_registry(registry)
    }
    fn state_layout(&self) -> Result<modelos_core::model::StateLayout> {
        self.state_layout_for_tokens(self.facts.sequence)
    }
    fn state_layout_for_tokens(&self, tokens: u32) -> Result<modelos_core::model::StateLayout> {
        let s = self.live()?.state_layout_for_tokens(tokens)?;
        Ok(modelos_core::model::StateLayout {
            kv_tokens: s.kv_tokens,
            kv_stride: s.kv_stride,
            kv_bytes: s.kv_bytes,
            input_bytes: s.input_bytes,
            metadata_bytes: s.metadata_bytes,
            page_tokens: s.page_tokens,
        })
    }
    fn execution_layout(
        &self,
        registry: Registry<'_>,
    ) -> Result<modelos_core::model::ExecutionLayout> {
        let p = self.live()?.execution_layout(registry)?;
        Ok(modelos_core::model::ExecutionLayout {
            staging: p.staging(),
            frame: p.frame(),
            workspace_bytes: p.workspace_bytes(),
        })
    }
    fn preparation_layout(
        &self,
        shape: modelos_core::model::graph::ShapeClassId,
        registry: Registry<'_>,
        state: modelos_core::model::StateLayout,
        compute_units: u32,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        if shape != qwen3::arch::DENSE_DECODE_CLASS {
            return Ok(None);
        }
        let layout =
            modelos_core::model::Model::execution_layout_for_device(self, registry, compute_units)?;
        qwen::activation::dense_preparation_layout(layout.staging, state.metadata_bytes).map(Some)
    }
    fn preparation_layout_before_code(
        &self,
        shape: modelos_core::model::graph::ShapeClassId,
        state: modelos_core::model::StateLayout,
        bank: usize,
        _compute_units: u32,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        if shape != qwen3::arch::DENSE_DECODE_CLASS {
            return Ok(None);
        }
        let staging = self
            .live()?
            .model()
            .native_staging_layout_for_bank(bank)
            .map_err(|_| Error::Invalid)?;
        qwen::activation::dense_preparation_layout(staging, state.metadata_bytes).map(Some)
    }
    fn eager_preparation_shape(&self) -> Option<modelos_core::model::graph::ShapeClassId> {
        Some(qwen3::arch::DENSE_DECODE_CLASS)
    }
    unsafe fn initialize_inputs(
        &self,
        range: MappedRange<'a>,
        words: &'a mut [u64],
        source: &'a mut dyn ReservationSource,
    ) -> Result<()> {
        if (*self.inputs.get()).is_some() {
            return Err(Error::State);
        }
        *self.inputs.get() = Some(self.live()?.initialize_inputs(range, words, source)?);
        Ok(())
    }
    unsafe fn initialize_metadata(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<()> {
        if (*self.metadata.get()).is_some() {
            return Err(Error::State);
        }
        *self.metadata.get() =
            Some(
                self.live()?
                    .initialize_metadata(range, cpu, destination, kv)?,
            );
        Ok(())
    }
    unsafe fn initialize_output(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<i64>],
    ) -> Result<()> {
        if (*self.output.get()).is_some() {
            return Err(Error::State);
        }
        *self.output.get() = Some(self.live()?.initialize_output(range, cpu)?);
        Ok(())
    }
    unsafe fn initialize_arguments(
        &self,
        registry: Registry<'a>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<()> {
        if (*self.arguments.get()).is_some() {
            return Err(Error::State);
        }
        *self.arguments.get() = Some(self.live()?.execution_layout(registry)?.initialize(
            self.live()?,
            frame,
            kv,
            stride,
        )?);
        Ok(())
    }
    unsafe fn retire(&self) {
        // Runtime::detach ended all compiler/round borrows. Clear these views
        // before any original CPU frame, Mapping or backing may be retired.
        *self.preparation.get() = None;
        *self.arguments.get() = None;
        *self.inputs.get() = None;
        *self.metadata.get() = None;
        *self.output.get() = None;
        *self.qwen.get() = None;
    }
    unsafe fn bind_execution(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        scratch: MappedRange<'a>,
        kv_slots: u32,
        compute_units: u32,
    ) -> core::result::Result<modelos_core::model::Binding<'a>, modelos_core::model::BindFailure<'a>>
    {
        self.bind_execution_with_preparation(
            activation,
            channel,
            queue_id,
            flights,
            registry,
            storage,
            mappings,
            scratch,
            kv_slots,
            compute_units,
            None,
        )
    }
    unsafe fn bind_execution_with_preparation(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        scratch: MappedRange<'a>,
        kv_slots: u32,
        compute_units: u32,
        preparation: Option<modelos_core::model::PreparationHandoff<'a>>,
    ) -> core::result::Result<modelos_core::model::Binding<'a>, modelos_core::model::BindFailure<'a>>
    {
        self.bind_execution_prepared(
            activation,
            channel,
            queue_id,
            flights,
            registry,
            storage,
            mappings,
            scratch,
            kv_slots,
            compute_units,
            preparation,
            None,
        )
    }
    unsafe fn bind_execution_with_program_preparation(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        scratch: MappedRange<'a>,
        kv_slots: u32,
        compute_units: u32,
        preparation: Option<modelos_core::model::PreparationBinding<'a>>,
    ) -> core::result::Result<modelos_core::model::Binding<'a>, modelos_core::model::BindFailure<'a>>
    {
        self.bind_execution_prepared(
            activation,
            channel,
            queue_id,
            flights,
            registry,
            storage,
            mappings,
            scratch,
            kv_slots,
            compute_units,
            None,
            preparation,
        )
    }
}

impl<'a> Context<'a> {
    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_execution_prepared(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        scratch: MappedRange<'a>,
        kv_slots: u32,
        compute_units: u32,
        preparation: Option<modelos_core::model::PreparationHandoff<'a>>,
        program_preparation: Option<modelos_core::model::PreparationBinding<'a>>,
    ) -> core::result::Result<modelos_core::model::Binding<'a>, modelos_core::model::BindFailure<'a>>
    {
        use modelos_core::model::BindFailure;
        let qwen = match self.live() {
            Ok(q) => q,
            Err(e) => return Err(BindFailure::Channel(e, channel)),
        };
        let rounds = (|| {
            let metadata = (&*self.metadata.get()).as_ref().ok_or(Error::State)?;
            (&mut *self.arguments.get())
                .take()
                .ok_or(Error::State)?
                .rounds(
                    self.live()?,
                    registry,
                    scratch,
                    metadata,
                    kv_slots,
                    compute_units,
                )
        })();
        let rounds = match rounds {
            Ok(r) => r,
            Err(e) => return Err(BindFailure::Channel(e, channel)),
        };
        let pair = match (
            (&mut *self.inputs.get()).take(),
            (&mut *self.output.get()).take(),
        ) {
            (Some(i), Some(o)) => (i, o),
            _ => return Err(BindFailure::Channel(Error::State, channel)),
        };
        let binding = qwen
            .bind_execution(
                activation, channel, queue_id, flights, registry, storage, mappings, pair.1, pair.0,
            )
            .map_err(|(e, c)| BindFailure::Channel(e, c))?;
        let (binding, mut preparation_error) = match binding.with_preparation(preparation) {
            Ok(binding) => (binding, None),
            Err((error, binding)) => (binding, Some(error)),
        };
        let binding = if let Some(program_preparation) = program_preparation {
            if preparation_error.is_some() || (&*self.preparation.get()).is_some() {
                preparation_error.get_or_insert(Error::State);
                binding
            } else {
                match qwen::preparation::ProgramPreparation::new(
                    activation.activation_id(),
                    program_preparation,
                ) {
                    Ok(preparation) => {
                        *self.preparation.get() = Some(preparation);
                        let preparation = (&*self.preparation.get())
                            .as_ref()
                            .expect("a just-retained Program preparation");
                        match binding.with_stable_preparation(preparation) {
                            Ok(binding) => binding,
                            Err((error, binding)) => {
                                preparation_error = Some(error);
                                binding
                            }
                        }
                    }
                    Err(error) => {
                        preparation_error = Some(error);
                        binding
                    }
                }
            }
        } else {
            binding
        };
        match binding.with_automatic(rounds) {
            Ok(binding) => match preparation_error {
                Some(error) => Err(BindFailure::Binding(error, binding)),
                None => Ok(binding),
            },
            Err((error, binding)) => Err(BindFailure::Binding(
                preparation_error.unwrap_or(error),
                binding,
            )),
        }
    }
}

#[cfg(test)]
mod state_contract_tests {
    #[test]
    fn dense_qwen_declares_only_versioned_kv() {
        assert_eq!(
            super::dense_state_contract(),
            modelos_core::model::StateContract::Versioned {
                recurrent: modelos_core::model::HistoryWrites::Absent,
                draft: modelos_core::model::HistoryWrites::Absent,
            }
        );
    }
}
