// SPDX-License-Identifier: MIT
//! Image-selected model activation ports: one Context for every native Image
//! (Qwen3 dense and Qwen3.5 hybrid) and Flash's for graph Images. Selection
//! uses the checked Image ABI and tensor contract, never its name, disk
//! ordinal, a captured address or a compiled model configuration.
use crate::qwen as common;
use crate::{
    flash,
    qwen3::{self, execution as qwen},
    qwen3_5,
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        channel::Channel,
        page_tables::Mapping,
    },
    image::{modules::Registry, Header, MappedPart, NativeBinding, NativeDirectory, Program, TensorBinding},
    memory::{KvPool, ObjectMemory},
    platform::objects,
    model::{
        graph::{Graph, ShapeClass, ShapeClassId},
        HistoryWrites, StateContract,
    },
    Error, Result,
};

/// A native Image's model: Qwen3 dense, or Qwen3.5 hybrid when the Image
/// carries the inline `modelos.qwen3_5` schema. Both run on the one native
/// compiler and runtime; only their recipes differ.
enum Live<'a> {
    Dense {
        model: common::binding::Model<'a>,
        metadata: Option<qwen::NativeInputs<'a>>,
        arguments: Option<qwen::activation::Arguments<'a>>,
    },
    Hybrid {
        model: common::binding::Model<'a, qwen3_5::image::Schema<'a>>,
        views: Option<(MappedRange<'a>, MappedRange<'a>, MappedRange<'a>)>,
        metadata: Option<qwen3_5::metadata::Port<'a>>,
        arguments: Option<qwen3_5::activation::Arguments<'a>>,
    },
}
/// The one native model context. What differs between models is the
/// Image's: its facts, graph, shapes and state contract.
struct Context<'a> {
    model: UnsafeCell<Live<'a>>,
    directory: NativeDirectory<'a>,
    /// The weights and rotary banks as the model's tensors resolve them,
    /// written by `bind_tensors` once residency mapped the banks.
    parts: UnsafeCell<Option<[MappedPart<'a>; 2]>>,
    facts: Header,
    state_contract: StateContract,
    inputs: UnsafeCell<Option<qwen::Inputs<'a>>>,
    preparation: UnsafeCell<
        Option<crate::activation::preparation::Preparation<'a>>,
    >,
}

/// Recurrent state is written in place; a declared draft writes shadowed.
const fn state_contract(recurrent: bool, draft: bool) -> StateContract {
    StateContract {
        recurrent: if recurrent {
            HistoryWrites::InPlace
        } else {
            HistoryWrites::Absent
        },
        draft: if draft {
            HistoryWrites::Shadowed
        } else {
            HistoryWrites::Absent
        },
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
    state_contract: modelos_core::model::StateContract,
    composition_layout: UnsafeCell<Option<flash::runtime::NativeExecutionLayout<'a>>>,
    composition_frame: UnsafeCell<Option<flash::runtime::NativeExecutionArguments<'a>>>,
    preparation: UnsafeCell<Option<crate::activation::preparation::Preparation<'a>>>,
    // Shared views stay beside the mutable runtime, at the charged owner's
    // stable address until every accepted reader and AP registration drains.
    execution: UnsafeCell<
        Option<(flash::runtime::Composition<'a>, flash::runtime::NativeExecutionFrame<'a>)>,
    >,
    state_banks:
        UnsafeCell<[Option<modelos_core::image::BankBinding<'a>>; flash::runtime::MAX_REQUESTS]>,
    state_range: UnsafeCell<Option<MappedRange<'a>>>,
    ngram: core::cell::Cell<Option<MappedRange<'a>>>,
    pool_mappings: core::cell::Cell<&'a [&'a Mapping]>,
    /// The runtime this context hands the OS at activation. It lives in the
    /// same charged frame as the model, so one parse of the Image serves
    /// both, and the OS handle never points at storage this context loses.
    slot: UnsafeCell<Option<flash::runtime::FlashSlot<'a>>>,
    /// The walk at index zero and its helpers share one charged owner bank.
    /// Each AP retains its queue, Walk and pinned registration until stop.
    queues: [UnsafeCell<modelos_core::engine::CpuQueue<1>>; 1 + flash::walk::MAX_HELPERS],
    walks: [UnsafeCell<Option<flash::walk::Walk<'a>>>; 1 + flash::walk::MAX_HELPERS],
    assignments: [
        UnsafeCell<Option<modelos_core::engine::cpu::dispatch::Assignment<'a>>>;
        1 + flash::walk::MAX_HELPERS
    ],
    helper_scratch: UnsafeCell<Option<modelos_core::memory::MemoryRegion<modelos_core::memory::CoherentRam>>>,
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
        composition: &'a flash::runtime::Composition<'a>,
        native: &flash::runtime::NativeExecutionFrame<'a>,
        resident: modelos_core::model::experts::resident::ResidentSources<'a>,
    ) -> Result<flash::runtime::CpuRings<'a>> {
        let core = modelos_core::engine::cpu::dispatch::online_workers() as u32;
        if core == 0 {
            return Err(Error::Capacity);
        }
        let walk = (*self.walks[0].get()).insert(flash::walk::Walk::bind(
            &self.model,
            mappings,
            resident,
            &self.filler,
            (*self.scratch.get()).as_mut_ptr(),
            composition,
            native,
        )?);
        // The walk runs on AP 1, the first core after the owner (a P-core in
        // both guest profiles of docs/osdi/plan.md), and every other AP takes
        // the CPU share with it: a helper walk on a
        // ring of its own, with its own scratch (the "every stage on every
        // core" rule, and the design's CPU workers).
        let helpers = (core as usize - 1).min(flash::walk::MAX_HELPERS);
        let scratch_bytes = core::mem::size_of::<flash::walk::Scratch>() as u64;
        if helpers != 0 && (*self.helper_scratch.get()).is_none() {
            if let Ok(buffer) = modelos_core::memory::MemoryRegion::allocate(
                modelos_core::memory::Kind::Expert,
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
        let mut devices = [const { None }; flash::walk::MAX_HELPERS];
        if let Some(buffer) = (*self.helper_scratch.get()).as_ref() {
            for h in 0..helpers {
                let scratch = buffer
                    .pointer()
                    .add(h * scratch_bytes as usize)
                    .cast::<flash::walk::Scratch>();
                let helper = (*self.walks[h + 1].get()).insert(walk.helper(scratch));
                let Ok((device, assignment)) =
                    modelos_core::engine::cpu::dispatch::Assignment::with_kernels(
                        &mut *self.queues[h + 1].get(),
                        helper,
                    )
                else {
                    break;
                };
                let assignment = (*self.assignments[h + 1].get()).insert(assignment);
                if assignment.publish(h as u32 + 2).is_err() {
                    *self.assignments[h + 1].get() = None;
                    break;
                }
                #[cfg(all(feature = "kernel", target_os = "none"))]
                if modelos_core::platform::processor::wake(h as u32 + 2).is_err() {
                    break;
                }
                devices[h] = Some(device);
            }
        }
        let (device, assignment) = modelos_core::engine::cpu::dispatch::Assignment::with_kernels(
            &mut *self.queues[0].get(),
            walk,
        )?;
        let assignment = (*self.assignments[0].get()).insert(assignment);
        if let Err(error) = assignment.publish(1) {
            *self.assignments[0].get() = None;
            return Err(error);
        }
        #[cfg(all(feature = "kernel", target_os = "none"))]
        modelos_core::platform::processor::wake(1).map_err(|_| Error::Engine)?;
        Ok(flash::runtime::CpuRings::new(device, devices, &self.filler, &self.model))
    }
    /// Request every registration's stop; refusal retains all borrowed storage.
    /// # Safety
    /// No further posts; every accepted Step completion was consumed.
    pub(crate) unsafe fn stop_walks(&self) -> Result<()> {
        let mut result = Ok(());
        for slot in &self.assignments {
            if let Some(assignment) = (&*slot.get()).as_ref() {
                result = assignment.stop().and(result);
            }
        }
        result
    }
}
impl<'a> modelos_core::model::Model<'a> for FlashContext<'a> {
    fn facts(&self) -> Header {
        self.model.facts()
    }
    fn state_contract(&self) -> modelos_core::model::StateContract {
        self.state_contract
    }
    unsafe fn bind_tensors(&self, binding: modelos_core::image::TensorBinding<'a>) -> Result<()> {
        self.model.prompt().weights().bind(binding.mappings())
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
    fn expert_requirements(&self, room: u64) -> Result<Option<modelos_core::model::experts::ExpertRequirements>> {
        self.model.pool_sizing().ok().map(|sizing|
            modelos_core::model::experts::ExpertRequirements::new(
                self.model.live().plan.staging_cap, &sizing, room, Some(&self.filler.fills.source.tier))).transpose()
    }
    fn cache_ram(&self) -> bool {
        !self.model.experts().disk_initialization()
    }
    fn bind_cache(&self, va: u64, chunks: &[modelos_core::model::CacheChunk]) -> Result<()> {
        // Only the placed prefix is live. Keep the unplaced profile tail for
        // ordinary misses, with its immutable source keys and slot formats.
        unsafe {
            let old = &mut *self.cache_chunks.get();
            let offsets = &mut *self.cache_offsets.get();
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
        Ok(unsafe { (*self.cache_offsets.get())[slot as usize] })
    }
    fn cache_parts(
        &self,
        slot: u32,
        out: &mut [modelos_core::model::CachePart; 3],
    ) -> Result<usize> {
        let entry = unsafe { (*self.cache_index.get())[slot as usize] };
        let experts = self.model.live().residency.experts;
        if entry == u32::MAX || experts == 0 {
            return Err(Error::Invalid);
        }
        *out = self
            .model
            .expert_parts(entry / experts, entry % experts)
            .map_err(|_| Error::Invalid)?;
        Ok(3)
    }
    fn cache_filled(&self, filled: u32) {
        self.cache_filled.set(filled.min(self.cache_named.get()));
    }
    fn initial_content(&self, mappings: &[&modelos_core::gpu::page_tables::Mapping]) -> Result<()> {
        // Fresh ports are charged with arguments, bound after these transfers.
        // Their table is built from the actual filled prefix at execution bind.
        if self.model.live().roles.seq.bytes == 0 {
            return Ok(());
        }
        flash::walk::mark_misses(&self.model, mappings, self.cache_filled.get())
    }
    /// Keep the weight source disk: the walk's missed Experts are read
    /// through it into the pool.
    fn adopt_weights(
        &self,
        reader: modelos_core::WeightReader,
        table: modelos_core::engine::policy::abi::Placement,
        grant: &modelos_core::model::experts::ExpertRequirements,
        granted: &mut [Option<modelos_core::memory::MemoryRegion<modelos_core::memory::CoherentRam>>],
    ) -> Option<modelos_core::WeightReader> {
        unsafe {
            self.filler
                .adopt(
                    &self.model,
                    reader,
                    &(&*self.cache_index.get())[..self.cache_filled.get() as usize],
                    table.keep(), grant, granted,
                )
                .err()
        }
    }
    fn poll_weights(&self) -> Result<bool> {
        unsafe { self.filler.fills.source.poll_weights(|layer, expert| self.model.expert_parts(layer, expert)) }
    }
    fn drain_weights(&self) -> Result<bool> {
        unsafe { self.filler.fills.source.drain_weights() }
    }
    fn release_weights(&self) -> Result<Option<modelos_core::WeightReader>> {
        unsafe { self.filler.release_reader() }
    }
    fn ram_tier(&self) -> Option<&modelos_core::memory::tier::RamTier> {
        Some(&self.filler.fills.source.tier)
    }
    unsafe fn set_ram_tier_mappings(&self, mappings: &'a [&'a Mapping]) {
        self.pool_mappings.set(mappings);
        if let Some(slot) = (*self.slot.get()).as_ref() {
            let composition = &(*self.execution.get()).as_ref().unwrap().0;
            composition.publish_mappings(slot.mappings, mappings);
        }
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
        mut out: Option<&mut [modelos_core::image::Program<'a>]>,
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
    /// Both Program producers charge the Image's declared state storage.
    fn state_layout(&self) -> Result<modelos_core::model::StateLayout> {
        let layout = flash::state::allocation::StateLayout::for_model(&self.model)?;
        let kv_tokens = layout.context.checked_mul(layout.banks).ok_or(Error::Capacity)?;
        Ok(modelos_core::model::StateLayout {
            kv_tokens,
            kv_stride: 1, kv_prefix: 0,
            kv_bytes: (layout.device.size() as u64).max(u64::from(kv_tokens)),
            input_bytes: 0,
            metadata_bytes: layout.metadata_device_bytes,
            metadata_source_bytes: layout.metadata.size() as u64,
            page_tokens: 1,
        })
    }
    fn state_tail(&self) -> Result<Option<modelos_core::gpu::page_tables::demand::KvTail>> {
        Ok(flash::state::allocation::StateLayout::for_model(&self.model)?.demand_tail(&self.model))
    }
    fn execution_layout(
        &self,
        bank: usize,
        units: u32,
    ) -> Result<modelos_core::model::ExecutionLayout> {
        let layout = self.composition_layout.get();
        unsafe {
            if (*layout).is_none() {
                let composition = flash::runtime::CompositionLayout::new(&self.model, &self.model.graph, units, bank)?;
                *layout = Some(flash::runtime::NativeExecutionLayout::new(&self.model, composition)?);
            }
            let native = (&*layout).as_ref().unwrap();
            Ok(modelos_core::model::ExecutionLayout {
                frame: native.frame,
                workspace_bytes: native.workspace.size() as u64,
            })
        }
    }
    fn execution_graph(&self, class: ShapeClassId) -> Option<(Graph<'a>, ShapeClass<'a>)> {
        self.model.graph.shape_class(class).map(|shape| (self.model.graph, shape))
    }
    fn eager_preparation_shape(&self) -> Option<ShapeClassId> {
        self.model.graph.shape_classes().next().map(|shape| shape.id)
    }
    fn preparation_layout(
        &self, shape: ShapeClassId, _: modelos_core::model::StateLayout, bank: usize,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        let Some((_, shape)) = self.execution_graph(shape) else { return Ok(None); };
        flash::runtime::NativeExecutionLayout::preparation_layout(
            shape.staging_layout(bank),
        ).map(Some)
    }
    unsafe fn initialize_program_preparation(
        &self, _: u64, image: modelos_core::memory::ObjectId,
        preparation: modelos_core::model::PreparationHandoff<'a>,
    ) -> Result<()> {
        *self.preparation.get() = Some(crate::activation::preparation::Preparation::new(image, preparation)?);
        Ok(())
    }
    unsafe fn initialize_metadata(
        &self,
        source: Option<(MappedRange<'a>, &'a [UnsafeCell<u8>])>,
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<()> {
        let (source, cpu) = source.ok_or(Error::Invalid)?;
        let layout = flash::state::allocation::StateLayout::for_model(&self.model)?;
        // The native state spans the KV's one VA range, over every extent.
        let kv = kv
            .head(layout.device.size() as u64);
        *self.state_range.get() = Some(kv);
        self.model.bind_native_state(layout.bind_with_rotary(
            &self.model, source,
            cpu,
            destination,
            kv,
            self.model.prompt().weights().rotary_table().unwrap_or(&[]),
        )?);
        Ok(())
    }
    unsafe fn initialize_arguments(
        &self,
        _: Registry<'a>,
        frame: &'a mut [u8],
        _: MappedRange<'a>,
        _: u64,
    ) -> Result<()> {
        let layout = (&*self.composition_layout.get()).as_ref().ok_or(Error::State)?;
        *self.composition_frame.get() = Some(flash::runtime::NativeExecutionArguments::initialize(
            layout, &self.model, frame,
        )?);
        Ok(())
    }
    unsafe fn bind_argument_mapping(&self, range: MappedRange<'a>) -> Result<()> {
        (*self.composition_frame.get())
            .as_mut()
            .ok_or(Error::State)?
            .bind_mapping(&self.model, range)
    }
    fn argument_demand(&self) -> Option<modelos_core::memory::Range> {
        if self.model.live().roles.seq.bytes != 0 { return None; }
        let layout = unsafe { (&*self.composition_layout.get()).as_ref()? };
        let input = layout.composition.inputs.ple;
        Some(modelos_core::memory::Range {
            address: layout.composition.input_host.offset + input.offset, bytes: input.bytes,
        })
    }
    unsafe fn bind_argument_demand(&self, range: MappedRange<'a>) { self.ngram.set(Some(range)); }
    /// Detach has acknowledged every AP before its borrowed views are cleared.
    unsafe fn retire(&self) {
        assert!(self.assignments.iter().all(|slot| {
            (&*slot.get()).as_ref().is_none_or(|assignment| assignment.stop().is_ok())
        }), "Flash AP registrations still own their buffers");
        if let Some((_, native)) = (&*self.execution.get()).as_ref() {
            native.retain_cache_entries(
                &self.model,
                &mut (&mut *self.cache_index.get())[..self.cache_named.get() as usize],
            );
        }
        *self.slot.get() = None;
        self.filler.fills.resident_view.set(None);
        *self.execution.get() = None;
        if let Some(preparation) = (&*self.preparation.get()).as_ref() { (&mut *preparation.template.cache.get()).clear(); }
        *self.preparation.get() = None;
        *self.state_banks.get() = [const { None }; flash::runtime::MAX_REQUESTS];
        *self.state_range.get() = None;
        self.ngram.set(None);
        for i in 0..self.assignments.len() {
            *self.assignments[i].get() = None;
            *self.walks[i].get() = None;
            *self.queues[i].get() = modelos_core::engine::CpuQueue::new();
        }
        self.model.release_native_live();
        self.model.prompt().weights().release();
        *self.composition_frame.get() = None;
        self.pool_mappings.set(&[]);
        self.model.release_native_state();
    }
    /// The graph device is the one the activation already took: same channel,
    /// same queue and pending table. Flash's programs are the Image's own.
    unsafe fn bind_execution(
        &'a self,
        channel: Channel<'a>,
        queue_id: u32,
        registry: Registry<'a>,
        windows: modelos_core::gpu::entry::DriverWindows,
        local: modelos_core::gpu::launch::LocalStorage,
        mappings: &'a [&'a Mapping],
        workspace: MappedRange<'a>,
        _: u32,
        _: u32,
    ) -> core::result::Result<&'a mut dyn modelos_core::model::Runtime<'a>, modelos_core::model::BindFailure<'a>>
    {
        use modelos_core::model::BindFailure;
        let (composition, resident, native) = match self.prepare_execution(mappings, workspace) {
            Ok(views) => views,
            Err(error) => return Err(BindFailure::Channel(error, channel)),
        };
        let (binding, refused) = self.bind_slot(Some(modelos_core::gpu::execution::GpuDevice::new(channel)),
            queue_id, registry, windows, local, mappings, (composition, resident, native));
        match refused {
            Some(error) => Err(BindFailure::Runtime(error, binding)),
            None => Ok(binding),
        }
    }
}

/// Executable-supplied factory. No OS architecture registry or name lookup.
pub struct Models;
/// The one factory supplied by the executable composition root.
pub static FACTORY: Models = Models;
impl modelos_core::model::Factory for Models {
    fn native_layout(&self, directory: &NativeDirectory<'_>) -> Result<Layout> {
        if !matches!(directory.tensor_inline_named(b"modelos.qwen3_5"), Ok(Some(_)))
            && directory.metadata().family != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Layout::new::<Context<'static>>())
    }
    /// Select the context type; binding parses the model into that context.
    fn graph_layout(&self, directory: &modelos_core::image::Directory<'_>) -> Result<Layout> {
        if directory.native().map_err(|_| Error::Invalid)?.is_some() {
            return Ok(Layout::new::<Context<'static>>());
        }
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
        // A native model's own directory rides in the Live part; its banks
        // attach in `bind_tensors`, once residency mapped them.
        if let Some(native) = directory.native().map_err(|_| Error::Invalid)? {
            return bind_context(NativeBinding::new(native, &[]), storage);
        }
        let model = flash::Model::from_directory(*directory).map_err(|_| Error::Invalid)?;
        let state_contract = state_contract(true, model.composed_draft_declared()?);
        let context = storage.as_mut_ptr().cast::<FlashContext<'a>>();
        context.write(FlashContext {
            model,
            state_contract,
            composition_layout: UnsafeCell::new(None),
            composition_frame: UnsafeCell::new(None),
            preparation: UnsafeCell::new(None),
            execution: UnsafeCell::new(None),
            state_banks: UnsafeCell::new([const { None }; flash::runtime::MAX_REQUESTS]),
            state_range: UnsafeCell::new(None),
            ngram: core::cell::Cell::new(None),
            pool_mappings: core::cell::Cell::new(&[]),
            slot: UnsafeCell::new(None),
            queues: [const { UnsafeCell::new(modelos_core::engine::CpuQueue::new()) };
                1 + flash::walk::MAX_HELPERS],
            walks: [const { UnsafeCell::new(None) }; 1 + flash::walk::MAX_HELPERS],
            assignments: [const { UnsafeCell::new(None) }; 1 + flash::walk::MAX_HELPERS],
            helper_scratch: UnsafeCell::new(None),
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
        core::ptr::write_bytes((*(*context).scratch.get()).as_mut_ptr(), 0, 1);
        let named = (*context)
            .model
            .experts()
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
    /// `native_layout` selected this Context and sized `storage` for it.
    unsafe fn bind_native<'a>(
        &self,
        binding: NativeBinding<'a>,
        storage: &'a mut [u8],
    ) -> Result<&'a dyn modelos_core::model::Model<'a>> {
        bind_context(binding, storage)
    }
}
/// The one native Context over `binding`, in the charged `storage`.
unsafe fn bind_context<'a>(
    binding: NativeBinding<'a>,
    storage: &'a mut [u8],
) -> Result<&'a dyn modelos_core::model::Model<'a>> {
    {
        let directory = *binding.directory();
        let (model, facts, contract) = if let Ok(Some(bytes)) = directory.tensor_inline_named(b"modelos.qwen3_5") {
            let m = common::binding::Model::bind_hybrid(binding, bytes).map_err(|_| Error::Invalid)?;
            let facts = m.schema().facts();
            (
                Live::Hybrid { model: m, views: None, metadata: None, arguments: None },
                facts,
                state_contract(true, true),
            )
        } else {
            let m = common::binding::Model::bind_dense(binding).map_err(|_| Error::Invalid)?;
            let facts = m.binding.directory().metadata();
            (
                Live::Dense { model: m, metadata: None, arguments: None },
                facts,
                state_contract(false, false),
            )
        };
        let context = storage.as_mut_ptr().cast::<Context<'a>>();
        context.write(Context {
            model: UnsafeCell::new(model),
            directory,
            parts: UnsafeCell::new(None),
            facts,
            state_contract: contract,
            inputs: UnsafeCell::new(None),
            preparation: UnsafeCell::new(None),
        });
        Ok(&*context)
    }
}
impl<'a> modelos_core::model::Model<'a> for Context<'a> {
    fn facts(&self) -> Header {
        self.facts
    }
    fn state_contract(&self) -> StateContract {
        self.state_contract
    }
    /// Dense and speculative state start at one prompt Step; the owner grows
    /// the pool from actual Request demand, up to the Image's ceiling.
    fn state_layout(&self) -> Result<modelos_core::model::StateLayout> {
        let f = self.facts;
        self.state_layout_for_tokens(match self.state_contract {
            StateContract { recurrent: HistoryWrites::InPlace, draft: HistoryWrites::Absent } => {
                f.kv_slots.saturating_sub(1)
            }
            StateContract { recurrent: HistoryWrites::InPlace, .. } => f.sequence.min(f.rows),
            _ => f.sequence,
        })
    }
    fn state_layout_for_tokens(&self, tokens: u32) -> Result<modelos_core::model::StateLayout> {
        match unsafe { &*self.model.get() } {
            Live::Dense { model: m, .. } => m.state_layout(tokens),
            Live::Hybrid { model: m, .. } => m.state_layout(tokens),
        }
    }
    fn execution_layout(
        &self,
        _bank: usize,
        _compute_units: u32,
    ) -> Result<modelos_core::model::ExecutionLayout> {
        let p = match unsafe { &*self.model.get() } {
            Live::Hybrid { model: m, .. } => return m.execution_layout(),
            Live::Dense { model: m, .. } => qwen::activation::ExecutionLayout::for_model(m)?,
        };
        Ok(modelos_core::model::ExecutionLayout {
            frame: p.frame,
            workspace_bytes: p.workspace_bytes,
        })
    }
    fn execution_graph(&self, class: ShapeClassId) -> Option<(Graph<'a>, ShapeClass<'a>)> {
        let graph = match unsafe { &*self.model.get() } {
            Live::Dense { model, .. } => model.architecture(), Live::Hybrid { model, .. } => model.architecture(),
        };
        graph.shape_class(class).map(|shape| (graph, shape))
    }
    fn preparation_layout(
        &self,
        shape: ShapeClassId,
        state: modelos_core::model::StateLayout,
        bank: usize,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        let Some((_, shape)) = self.execution_graph(shape) else { return Ok(None); };
        match unsafe { &*self.model.get() } {
            Live::Hybrid { model: m, .. } => m.preparation_layout(shape, state, bank).map(Some),
            Live::Dense { .. } => crate::activation::preparation::preparation_layout(
                modelos_core::gpu::program::StagingLayout {
                    push_words: shape.staging_layout(bank).push_words + self.facts.batch as usize * modelos_core::gpu::program::CopySlot::WORDS,
                    ..shape.staging_layout(bank)
                },
                state.metadata_bytes,
                self.facts.batch,
                (crate::activation::preparation::StepStorage::new::<qwen3::native::model::ForwardConfig>().bytes
                    + (2 * self.facts.batch as usize + 1) * (core::mem::size_of::<modelos_core::gpu::program::CopyOperands>()
                        + core::mem::size_of::<modelos_core::gpu::program::CopySlot>())) as u64,
                9,
            )
            .map(Some),
        }
    }
    fn eager_preparation_shape(&self) -> Option<ShapeClassId> {
        match unsafe { &*self.model.get() } {
            Live::Dense { model, .. } => model.architecture(), Live::Hybrid { model, .. } => model.architecture(),
        }.shape_classes().next().map(|shape| shape.id)
    }
    unsafe fn initialize_inputs(
        &self,
        range: MappedRange<'a>,
        words: &'a mut [u64],
        pool: *mut KvPool<{ objects::RANGES }>,
        memory: *mut ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>,
    ) -> Result<()> {
        *self.inputs.get() = Some(qwen::Inputs::after_mapping(
            range,
            words,
            self.facts.sequence,
            self.facts.batch as usize,
            pool, memory,
        )?);
        Ok(())
    }
    /// The hybrid keeps its views until the owner's KV stride gives the
    /// serializer its token count, in `initialize_arguments`.
    unsafe fn initialize_metadata(
        &self,
        source: Option<(MappedRange<'a>, &'a [UnsafeCell<u8>])>,
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<()> {
        match &mut *self.model.get() {
            Live::Dense { metadata, .. } => *metadata = Some(qwen::NativeInputs::new(destination, kv, source.unwrap().0)),
            Live::Hybrid { views, metadata, .. } => {
                *metadata = None;
                *views = Some((destination, kv, source.unwrap().0));
            }
        }
        Ok(())
    }
    unsafe fn initialize_arguments(
        &self,
        _registry: Registry<'a>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<()> {
        match &mut *self.model.get() {
            Live::Dense { model, arguments, .. } => {
                *arguments = Some(qwen::activation::ExecutionLayout::for_model(model)?
                    .initialize(model, frame, kv, stride)?);
            }
            Live::Hybrid { model, views, metadata, arguments } => {
                let (a, tokens) = model.initialize_arguments(frame, kv, stride)?;
                let (destination, kv, zeros) = views.ok_or(Error::State)?;
                let layout = qwen3_5::metadata::Layout::for_model(model.schema(), tokens)
                    .map_err(|_| Error::Invalid)?;
                *views = None;
                *metadata = Some(qwen3_5::metadata::Port::new(layout, destination, kv, zeros));
                *arguments = Some(a);
            }
        }
        Ok(())
    }
    unsafe fn retire(&self) {
        // Runtime::detach ended all compiler/round borrows. Clear these views
        // before any original CPU frame, Mapping or backing may be retired.
        // The model itself stays: a retained wake binds new banks to it.
        let preparation = (&mut *self.preparation.get()).take();
        match &mut *self.model.get() {
            Live::Dense { model, metadata, arguments } => {
                *arguments = None;
                *metadata = None;
                model.attach(&[]);
            }
            Live::Hybrid { model, views, metadata, arguments } => {
                if let Some(preparation) = preparation.as_ref() { (&mut *preparation.template.cache.get()).clear(); }
                *arguments = None;
                *metadata = None;
                *views = None;
                model.attach(&[]);
            }
        }
        *self.inputs.get() = None;
        *self.parts.get() = None;
    }
    unsafe fn bind_tensors(&self, binding: TensorBinding<'a>) -> Result<()> {
        let tensors = binding.tensors();
        let part = |bank: u32| -> Result<MappedPart<'a>> {
            Ok(MappedPart {
                source: tensors.extent(bank).map_err(|_| Error::Invalid)?,
                mapping: binding.mappings().get(bank as usize).ok_or(Error::Invalid)?,
                more: &[],
            })
        };
        let slot = &mut *self.parts.get();
        let parts: &'a [MappedPart<'a>] = &*(slot.insert([part(0)?, part(1)?]) as *const [MappedPart<'a>]);
        match unsafe { &*self.model.get() } {
            Live::Dense { model: m, .. } => m.attach(parts),
            Live::Hybrid { model: m, .. } => m.attach(parts),
        }
        Ok(())
    }
    /// The native directory's own Program per module, in Image order.
    fn kernel_bindings(&self, out: Option<&mut [Program<'a>]>) -> Result<usize> {
        if let Some(out) = out {
            for (slot, program) in out.iter_mut().zip(self.directory.programs()) {
                *slot = program.map_err(|_| Error::Invalid)?;
            }
        }
        Ok(self.directory.metadata().program_count as usize)
    }
    unsafe fn initialize_program_preparation(
        &self,
        _owner: u64,
        image: modelos_core::memory::ObjectId,
        preparation: modelos_core::model::PreparationHandoff<'a>,
    ) -> Result<()> {
        *self.preparation.get() = Some(crate::activation::preparation::Preparation::new(image, preparation)?);
        Ok(())
    }
    unsafe fn bind_execution(
        &'a self,
        channel: Channel<'a>,
        queue_id: u32,
        registry: Registry<'a>,
        windows: modelos_core::gpu::entry::DriverWindows,
        local: modelos_core::gpu::launch::LocalStorage,
        mappings: &'a [&'a Mapping],
        scratch: MappedRange<'a>,
        kv_slots: u32,
        compute_units: u32,
    ) -> core::result::Result<&'a mut dyn modelos_core::model::Runtime<'a>, modelos_core::model::BindFailure<'a>>
    {
        use modelos_core::model::BindFailure;
        let prepared = (|| {
            let preparation = (&*self.preparation.get()).as_ref().ok_or(Error::State)?;
            Ok(match &mut *self.model.get() {
                Live::Dense { model: m, arguments, metadata } => {
                    let a = arguments.take().ok_or(Error::State)?;
                    let inputs = (&mut *self.inputs.get()).take().ok_or(Error::State)?;
                    let metadata = metadata.as_ref().ok_or(Error::State)?;
                    let slot = a.runtime;
                    let rounds = qwen::NativeRounds::after_mapping(
                        m, registry, scratch, a.layers, metadata, kv_slots, compute_units,
                    )?;
                    (slot, qwen::Source::Qwen(rounds), preparation, inputs)
                }
                Live::Hybrid { model: m, arguments, metadata, .. } => {
                    let a = arguments.take().ok_or(Error::State)?;
                    let inputs = (&mut *self.inputs.get()).take().ok_or(Error::State)?;
                    let metadata = metadata.as_ref().ok_or(Error::State)?;
                    // One 512-thread CTA per SM is the sampler's scheduling
                    // budget, as in the dense path, not a physical device limit.
                    let rounds = qwen3_5::rounds::Rounds::after_mapping(
                        m,
                        a.layers,
                        scratch,
                        a.state,
                        metadata,
                        kv_slots,
                        qwen3_5::sampling::Device {
                            compute_units,
                            max_threads_per_sm: 512,
                        },
                    )
                    .map_err(|_| Error::Invalid)?;
                    (a.runtime, qwen::Source::Hybrid(rounds), preparation, inputs)
                }
            })
        })();
        let (slot, model, preparation, inputs) = match prepared {
            Ok(p) => p,
            Err(e) => return Err(BindFailure::Channel(e, channel)),
        };
        let binding = qwen::Binding::after_model_activation(
            channel, queue_id, model, registry, windows, local, mappings, inputs,
            preparation,
        );
        // Qwen3 and Qwen3.5 share this runtime slot type and owner path.
        let slot: &'a mut Option<qwen::Binding<'a>> = &mut *slot;
        let runtime = slot.insert(binding);
        Ok(runtime)
    }
}
#[cfg(test)]
mod state_contract_tests {
    use modelos_core::model::{HistoryWrites, StateContract};

    #[test]
    fn dense_writes_only_kv_and_recurrent_models_shadow_only_real_drafts() {
        let contract = |recurrent, draft| StateContract { recurrent, draft };
        assert_eq!(
            super::state_contract(false, false),
            contract(HistoryWrites::Absent, HistoryWrites::Absent)
        );
        assert_eq!(
            super::state_contract(true, false),
            contract(HistoryWrites::InPlace, HistoryWrites::Absent)
        );
        assert_eq!(
            super::state_contract(true, true),
            contract(HistoryWrites::InPlace, HistoryWrites::Shadowed)
        );
    }
}

impl<'a> FlashContext<'a> {
    unsafe fn prepare_execution(&'a self, mappings: &'a [&'a Mapping], workspace: MappedRange<'a>)
        -> Result<(flash::runtime::Composition<'a>, modelos_core::model::experts::resident::ResidentSources<'a>, flash::runtime::NativeExecutionFrame<'a>)> {
        // A second bind without a detach is a state error, and the channel
        // goes back untouched because no device has been built from it yet.
        let slot: &'a mut Option<flash::runtime::FlashSlot<'a>> = &mut *self.slot.get();
        if slot.is_some() || (*self.execution.get()).is_some() {
            return Err(Error::State);
        }
        let frame = (*self.composition_frame.get()).ok_or(Error::State)?;
        let graph = self.model.graph;
        let preparation = (&*self.preparation.get()).as_ref().ok_or(Error::State)?;
        let (composition, native) = frame.finish(graph, workspace, preparation)?;
        if let Some(range) = self.ngram.get() { composition.inputs.bind_ple_alias(range); }
        composition.publish_mappings(mappings, self.pool_mappings.get());
        let original = &self.model.live().plan;
        native.bind_window_ports(
            &self.model,
            &composition,
            mappings,
            modelos_core::model::Cache {
                va: self.cache_va.get(),
                blob: original.cache_blob,
                slots: self.cache_named.get(),
            },
            self.cache_filled.get(),
            &(&*self.cache_index.get())[..self.cache_named.get() as usize],
        )?;
        let role = self.model.live().residency;
        let pointer = native.readbacks.get()[2];
        let table = core::slice::from_raw_parts(
            pointer.cast::<UnsafeCell<i32>>(),
            usize::try_from(role.bytes / 4).map_err(|_| Error::Capacity)?,
        );
        let resident = modelos_core::model::experts::resident::ResidentSources::after_activation(
            self.model.live().plan.cache_base, self.model.experts().experts(),
            table,
            &(&*self.cache_offsets.get())[..self.cache_named.get() as usize],
            self.cache_filled.get(),
        );

        // Composition borrows the actual state assignment the activation
        // retained. Captured Images without a bank schema keep
        // their existing path.
        let banks: &'a mut [Option<modelos_core::image::BankBinding<'a>>;
                    flash::runtime::MAX_REQUESTS] = &mut *self.state_banks.get();
        for (index, bank) in banks.iter_mut().enumerate().take(self.model.live().slots.count as usize) {
            *bank = Some(modelos_core::image::BankBinding::after_activation(
                self.model.slot_schema(index as u32), mappings, *self.state_range.get()));
        }
        Ok((composition, resident, native))
    }
    unsafe fn bind_slot(&'a self, device: Option<modelos_core::gpu::execution::GpuDevice<'a, 'a>>,
        queue_id: u32, registry: Registry<'a>, windows: modelos_core::gpu::entry::DriverWindows,
        local: modelos_core::gpu::launch::LocalStorage, mappings: &'a [&'a Mapping],
        views: (flash::runtime::Composition<'a>, modelos_core::model::experts::resident::ResidentSources<'a>, flash::runtime::NativeExecutionFrame<'a>),
    ) -> (&'a mut flash::runtime::FlashSlot<'a>, Option<Error>) {
        let (composition, resident, native) = views;
        let slot = &mut *self.slot.get();
        let banks = &*self.state_banks.get();
        let execution: &'a mut Option<(
            flash::runtime::Composition<'a>,
            flash::runtime::NativeExecutionFrame<'a>,
        )> = &mut *self.execution.get();
        let (composition, native) = &*execution.insert((composition, native));
        let (cpu, refused) = match self.start_walks(mappings, composition, native, resident) {
            Ok(cpu) => (Some(cpu), None),
            Err(error) => (None, Some(error)),
        };
        *slot = Some(flash::runtime::FlashSlot::new(
            &self.model,
            device,
            queue_id,
            registry,
            windows,
            local,
            mappings,
            cpu,
            self,
            &self.filler,
            composition,
            native,
            resident,
            core::array::from_fn(|i| banks[i].as_ref()),
        ));
        (slot.as_mut().expect("a just-bound Flash slot"), refused)

    }
    #[cfg(target_os = "linux")]
    pub(crate) unsafe fn bind_vendor(&'a self, registry: Registry<'a>, mappings: &'a [&'a Mapping],
        workspace: MappedRange<'a>, driver: &'a crate::linux::Driver,
    ) -> Result<&'a mut dyn modelos_core::model::Runtime<'a>> {
        let views = self.prepare_execution(mappings, workspace)?;
        let (binding, refused) = self.bind_slot(None, 0, registry,
            modelos_core::gpu::entry::DriverWindows { shared: 0, local: 0 },
            modelos_core::gpu::launch::LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 },
            mappings, views);
        binding.bind_vendor(driver);
        if let Some(error) = refused { return Err(error); }
        Ok(binding)
    }
}
