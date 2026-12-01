// SPDX-License-Identifier: MIT
//! Image-selected model activation ports: one Context for every native Image
//! (Qwen3 dense and Qwen3.5 hybrid) and Flash's for graph Images. Selection
//! uses the checked Image ABI and tensor contract, never its name, disk
//! ordinal, a captured address or a compiled model configuration.
use crate::{
    flash,
    qwen3::{self, execution as qwen},
    qwen3_5,
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        channel::{Channel, PUSH_WORD_LIMIT},
        execution::Flight,
        page_tables::Mapping,
        program::{StagingLayout, Storage},
    },
    image::{modules::Registry, Header, NativeBinding, NativeDirectory},
    memory::PoolSource,
    model::{
        graph::{ShapeClass, ShapeClassId},
        HistoryWrites, StateContract,
    },
    Error, Result,
};

/// A native Image's model: Qwen3 dense, or Qwen3.5 hybrid when the Image
/// carries the inline `modelos.qwen3_5` schema. Both run on the one native
/// compiler and runtime; only their recipes differ.
enum Live<'a> {
    Dense(qwen3::Model<'a>),
    Hybrid(qwen3_5::Model<'a>),
}
enum Arguments<'a> {
    Dense(qwen::activation::Arguments<'a>),
    Hybrid(qwen3_5::activation::Arguments<'a>),
}
enum Metadata<'a> {
    Dense(qwen::NativeInputs<'a>),
    /// The hybrid views, until the owner's KV stride gives the token count.
    Views(MappedRange<'a>, &'a [UnsafeCell<u8>], MappedRange<'a>, MappedRange<'a>),
    Hybrid(qwen3_5::metadata::Port<'a>),
}
/// The one native model context. What differs between models is the
/// Image's: its facts, graph, shapes and state contract.
struct Context<'a> {
    model: UnsafeCell<Option<Live<'a>>>,
    facts: Header,
    state_contract: StateContract,
    architecture: &'a [u8],
    shapes: &'static [ShapeClass<'static>],
    eager: ShapeClassId,
    inputs: UnsafeCell<Option<qwen::Inputs<'a>>>,
    metadata: UnsafeCell<Option<Metadata<'a>>>,
    arguments: UnsafeCell<Option<Arguments<'a>>>,
    preparation: UnsafeCell<
        Option<crate::activation::preparation::Preparation<'a, qwen::preparation::Geometry>>,
    >,
    mtp_worker: qwen::mtp::MtpWorker<'a>,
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
    architecture: [u8; flash::arch::GRAPH_BYTES],
    architecture_bytes: usize,
    execution_pass: modelos_core::model::graph::PassShape,
    execution_shape: modelos_core::model::graph::ShapeClass<'a>,
    composition_layout: core::cell::Cell<Option<flash::runtime::NativeExecutionLayout>>,
    composition_frame: UnsafeCell<Option<flash::runtime::NativeExecutionArguments<'a>>>,
    // Shared views stay beside the mutable runtime, at the charged owner's
    // stable address until every accepted reader and AP registration drains.
    execution: UnsafeCell<
        Option<(flash::runtime::Composition<'a>, flash::runtime::NativeExecutionFrame<'a>)>,
    >,
    state_banks:
        UnsafeCell<[Option<modelos_core::image::BankBinding<'a>>; flash::runtime::MAX_REQUESTS]>,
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
        UnsafeCell<Option<modelos_core::engine::cpu::dispatch::Assignment<'a, 'a>>>;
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
    /// The pool this Image's Expert grid sizes, published to C7 as the
    /// activation's expert demand before any slot is assigned. Its slices
    /// borrow this charged frame for the grant's life.
    pool_geometry: modelos_core::model::experts::PoolGeometry,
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
        join: modelos_core::model::join::Bank<'a>,
    ) -> Result<flash::runtime::CpuRings<'a>> {
        if (*self.assignments[0].get()).is_some() {
            return Err(Error::State);
        }
        let core = modelos_core::engine::cpu::dispatch::online_workers() as u32;
        if core == 0 {
            return Err(Error::Capacity);
        }
        let walk = (*self.walks[0].get()).insert(flash::walk::Walk::bind(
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
            if let Ok(buffer) = modelos_core::memory::MemoryRegion::allocate(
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
        let mut devices = [const { None }; flash::walk::MAX_HELPERS];
        let mut started = 0usize;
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
                started += 1;
            }
        }
        walk.set_helpers(started as u32);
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
        let mut stopped = true;
        for slot in self.assignments.iter() {
            if let Some(assignment) = (&*slot.get()).as_ref() {
                let _ = assignment.stop();
                stopped &= assignment.is_stopped();
            }
        }
        if stopped {
            Ok(())
        } else {
            Err(Error::State)
        }
    }
}
impl<'a> modelos_core::model::Model<'a> for FlashContext<'a> {
    fn facts(&self) -> Header {
        self.model.facts()
    }
    fn execution_graph(
        &self,
        shape: modelos_core::model::graph::ShapeClassId,
    ) -> modelos_core::gpu::Result<modelos_core::model::ModelGraphBinding<'_>> {
        let graph =
            modelos_core::model::graph::Graph::parse(&self.architecture[..self.architecture_bytes])
                .map(|graph| graph.with_shape_classes(core::slice::from_ref(&self.execution_shape)))
                .map_err(|_| modelos_core::gpu::Error::Invalid)?;
        modelos_core::model::ModelGraphBinding::new(graph, shape)
    }
    fn state_contract(&self) -> modelos_core::model::StateContract {
        self.state_contract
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
    /// The pool's geometry, charged at activation:
    /// C7 seals the grant at this identity and C6 keeps slots, victims and
    /// I/O. No slot is reserved by answering.
    fn expert_requirements(
        &'a self,
    ) -> Result<Option<modelos_core::model::experts::ExpertRequirements<'a>>> {
        Ok(self
            .pool_geometry
            .is_pooled()
            .then(|| self.pool_geometry.requirements()))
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
        reader: modelos_core::WeightReader,
        table: modelos_core::engine::policy::Placement,
    ) -> Option<modelos_core::WeightReader> {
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
                metadata_source_bytes: layout.metadata.size() as u64,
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
            metadata_source_bytes: 0,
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
                let run = flash::program::packet_run(&template, flash::runtime::PACKET_BUDGET)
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
        let bank = registry.largest_constant_bank().ok_or(Error::Invalid)?;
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
                        .checked_add(flash::runtime::PACKET_TAIL)
                        .and_then(|n| {
                            n.checked_add(flash::runtime::PACKET_FRAME.checked_mul(packets)?)
                        })
                        .ok_or(Error::Capacity)?,
                )
                .min(PUSH_WORD_LIMIT as usize - 1),
            ..staging
        };
        flash::runtime::note(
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
        let bank = registry.largest_constant_bank().ok_or(Error::Invalid)?;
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
    fn preparation_layout(
        &self,
        _: modelos_core::model::graph::ShapeClassId,
        _: Registry<'_>,
        _: modelos_core::model::StateLayout,
        _: u32,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        Ok(None)
    }
    fn preparation_layout_before_code(
        &self,
        _: modelos_core::model::graph::ShapeClassId,
        _: modelos_core::model::StateLayout,
        _: usize,
        _: u32,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        Ok(None)
    }
    fn eager_preparation_shape(&self) -> Option<modelos_core::model::graph::ShapeClassId> {
        None
    }
    unsafe fn initialize_inputs(
        &self,
        _: MappedRange<'a>,
        _: &'a mut [u64],
        _: &'a mut PoolSource,
    ) -> Result<()> {
        Err(Error::Invalid)
    }
    unsafe fn initialize_metadata(
        &self,
        source: Option<(MappedRange<'a>, &'a [UnsafeCell<u8>])>,
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<()> {
        if self.model.image().graphs.count() != 0 {
            return Err(Error::Invalid);
        }
        if self.model.native_state().is_some() {
            return Err(Error::State);
        }
        let (source, cpu) = source.ok_or(Error::Invalid)?;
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
    unsafe fn initialize_arguments(
        &self,
        _: Registry<'a>,
        frame: &'a mut [u8],
        _: MappedRange<'a>,
        _: u64,
    ) -> Result<()> {
        let layout = self.composition_layout.get().ok_or(Error::State)?;
        *self.composition_frame.get() = Some(flash::runtime::NativeExecutionArguments::initialize(
            layout, &self.model, frame,
        )?);
        Ok(())
    }
    unsafe fn bind_argument_mapping(&self, range: MappedRange<'a>) -> Result<()> {
        (*self.composition_frame.get())
            .as_mut()
            .ok_or(Error::State)?
            .bind_mapping(range)
    }
    /// Detach has acknowledged every AP before its borrowed views are cleared.
    unsafe fn retire(&self) {
        assert!(self.assignments.iter().all(|slot| {
            (&*slot.get()).as_ref().is_none_or(|assignment| assignment.is_stopped())
        }), "Flash AP registrations still own their buffers");
        if let Some((_, native)) = (&*self.execution.get()).as_ref() {
            let _ = native.retain_cache_entries(
                &self.model,
                &mut (&mut *self.cache_index.get())[..self.cache_named.get() as usize],
            );
        }
        *self.slot.get() = None;
        *self.execution.get() = None;
        *self.state_banks.get() = [const { None }; flash::runtime::MAX_REQUESTS];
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
    /// same queue, same flights. Flash's programs are the Image's own, so no
    /// operand view beyond the channel and its flights is bound here.
    unsafe fn initialize_program_preparation(
        &self,
        _: u64,
        _: modelos_core::memory::ObjectId,
        _: modelos_core::model::PreparationHandoff<'a>,
    ) -> Result<()> {
        Err(Error::Invalid)
    }
    unsafe fn bind_execution(
        &'a self,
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
            {
                return Err(Error::State);
            }
            self.validate_registry(registry)
                .map_err(|_| Error::Invalid)?;
            // Every mapping the admitted registry names must be a mapping the
            // activation retained, exactly as the native path checks. The
            // Image's own banks are the registry's entries; `flash::Model`
            // adds no mapping of its own beyond them.
            for required in registry.code_mappings() {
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
            let cache_chunks = &(&*self.cache_chunks.get())[..self.cache_chunks_count.get()];
            let active_chunks = cache_chunks
                .iter()
                .take_while(|chunk| chunk.first < self.cache_filled.get())
                .count();
            let resident = flash::runtime::ResidentSources::after_activation(
                &self.model,
                table,
                &(&*self.cache_offsets.get())[..self.cache_named.get() as usize],
                self.cache_filled.get(),
                &cache_chunks[..active_chunks],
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
        if slot.is_some() || (*self.execution.get()).is_some() {
            return Err(BindFailure::Channel(Error::State, channel));
        }
        // Composition borrows the actual state assignment the activation
        // retained. Captured Images without a complete mapped schema keep
        // their existing path.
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
        // The per-layer walks run on the last AP, on a ring this context
        // owns, published and woken before the round can post to it.
        let join = composition.join_bank();
        let device = modelos_core::gpu::execution::GpuDevice::new(channel, &[], flights);
        let execution: &'a mut Option<(
            flash::runtime::Composition<'a>,
            flash::runtime::NativeExecutionFrame<'a>,
        )> = &mut *self.execution.get();
        let (composition, native) = &*execution.insert((composition, native));
        let (cpu, refused) = match self.start_walks(mappings, join) {
            Ok(cpu) => (Some(cpu), None),
            Err(error) => (None, Some(error)),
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
            &self.model,
            device,
            registry,
            storage,
            mappings,
            cpu,
            self,
            Some(&self.filler),
            composition,
            native,
            resident,
            &self.pool_mappings,
            core::array::from_fn(|i| banks[i].as_ref()),
        ));
        let binding = slot.as_mut().expect("a just-bound Flash slot").binding();
        match refused {
            Some(error) => {
                Err(BindFailure::Binding(error, binding))
            }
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
        if !qwen3_5::activation::validate(directory)? {
            if directory.metadata().family != 0 {
                return Err(Error::Invalid);
            }
            qwen3::validate(directory).map_err(|_| Error::Invalid)?;
        }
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
        let model = flash::Model::parse(directory.input()).map_err(|_| Error::Invalid)?;
        let state_contract = state_contract(true, model.composed_draft_declared()?);
        let execution_rows = model.execution_rows();
        // The pool this Image's Expert grid sizes, at the floor `adopt` never
        // goes below: one RAM chunk Object per `POOL_CHUNK` slots and the
        // tables' own Object, the shape adoption holds. Room above the floor
        // comes from the Instance's own share; C7 charges this floor. A
        // captured Image that names no residency grid keeps the empty value.
        let pool_geometry = match model.pool_sizing() {
            Ok(sizing) => modelos_core::model::experts::PoolGeometry::new(
                model.live().plan.staging_cap,
                &sizing,
                0,
            )?,
            Err(_) => modelos_core::model::experts::PoolGeometry::NONE,
        };
        let context = storage.as_mut_ptr().cast::<FlashContext<'a>>();
        context.write(FlashContext {
            model,
            state_contract,
            architecture: [0; flash::arch::GRAPH_BYTES],
            architecture_bytes: 0,
            execution_pass: modelos_core::model::graph::PassShape {
                id: 0,
                rows: execution_rows,
                segments: flash::arch::EXECUTION_SEGMENTS,
            },
            execution_shape: modelos_core::model::graph::ShapeClass {
                id: flash::arch::EXECUTION_CLASS,
                passes: &[],
            },
            composition_layout: core::cell::Cell::new(None),
            composition_frame: UnsafeCell::new(None),
            execution: UnsafeCell::new(None),
            state_banks: UnsafeCell::new([const { None }; flash::runtime::MAX_REQUESTS]),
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
            pool_geometry,
        });
        // The context is pinned in its charged owner frame for `'a`. Point
        // the Image's one shape at the pass stored in that same frame.
        let pass: &'a modelos_core::model::graph::PassShape = &(*context).execution_pass;
        (*context).execution_shape.passes = core::slice::from_ref(pass);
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
    /// `native_layout` admitted this directory and sized `storage` for it.
    unsafe fn bind_native<'a>(
        &self,
        binding: NativeBinding<'a>,
        storage: &'a mut [u8],
    ) -> Result<&'a dyn modelos_core::model::Model<'a>> {
        let layout = Layout::new::<Context<'a>>();
        if storage.len() != layout.size() || storage.as_ptr() as usize % layout.align() != 0 {
            return Err(Error::Invalid);
        }
        let hybrid = matches!(
            binding.directory().tensor_inline_named(b"modelos.qwen3_5"),
            Ok(Some(_))
        );
        let (model, facts, contract, architecture, shapes, eager) = if hybrid {
            let m = qwen3_5::Model::bind_inline(binding).map_err(|_| Error::Invalid)?;
            let mtp = m.schema().mtp().map_err(|_| Error::Invalid)?.is_some();
            let architecture = m.architecture().map_err(|_| Error::Invalid)?;
            let facts = m.facts();
            (
                Live::Hybrid(m),
                facts,
                state_contract(true, mtp),
                architecture,
                qwen3_5::arch::hybrid_shapes(mtp),
                qwen3_5::arch::HYBRID_DECODE_CLASS,
            )
        } else {
            let m = qwen3::Model::bind(binding).map_err(|_| Error::Invalid)?;
            let architecture = m.architecture().map_err(|_| Error::Invalid)?;
            let facts = m.facts();
            (
                Live::Dense(m),
                facts,
                state_contract(false, false),
                architecture,
                qwen3::arch::dense_shapes(),
                qwen3::arch::DENSE_SAMPLE_CLASS,
            )
        };
        let context = storage.as_mut_ptr().cast::<Context<'a>>();
        context.write(Context {
            model: UnsafeCell::new(Some(model)),
            facts,
            state_contract: contract,
            architecture,
            shapes,
            eager,
            inputs: UnsafeCell::new(None),
            metadata: UnsafeCell::new(None),
            arguments: UnsafeCell::new(None),
            preparation: UnsafeCell::new(None),
            mtp_worker: qwen::mtp::MtpWorker::new(),
        });
        Ok(&*context)
    }
}
impl<'a> Context<'a> {
    fn live(&self) -> Result<&Live<'a>> {
        unsafe { (&*self.model.get()).as_ref().ok_or(Error::State) }
    }
}
impl<'a> modelos_core::model::Model<'a> for Context<'a> {
    fn facts(&self) -> Header {
        self.facts
    }
    fn execution_graph(
        &self,
        shape: ShapeClassId,
    ) -> modelos_core::gpu::Result<modelos_core::model::ModelGraphBinding<'_>> {
        let graph = modelos_core::model::graph::Graph::parse(self.architecture)
            .map(|graph| graph.with_shape_classes(self.shapes))
            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
        modelos_core::model::ModelGraphBinding::new(graph, shape)
    }
    fn state_contract(&self) -> StateContract {
        self.state_contract
    }
    fn validate_registry(&self, registry: Registry<'_>) -> modelos_core::gpu::Result<()> {
        match self.live().map_err(|_| modelos_core::gpu::Error::Invalid)? {
            Live::Dense(m) => m.validate_registry(registry),
            Live::Hybrid(m) => m.validate_registry(registry),
        }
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
        let s = match self.live()? {
            Live::Hybrid(m) => return m.state_layout_for(tokens),
            Live::Dense(m) => qwen::activation::StateLayout::for_tokens(m, tokens)?,
        };
        Ok(modelos_core::model::StateLayout {
            kv_tokens: s.kv_tokens,
            kv_stride: s.kv_stride,
            kv_bytes: s.kv_bytes,
            input_bytes: s.input_bytes,
            metadata_bytes: s.metadata_bytes,
            metadata_source_bytes: 0,
            page_tokens: s.page_tokens,
        })
    }
    fn execution_layout(
        &self,
        registry: Registry<'_>,
    ) -> Result<modelos_core::model::ExecutionLayout> {
        let p = match self.live()? {
            Live::Hybrid(m) => return m.execution_layout(registry),
            Live::Dense(m) => qwen::activation::ExecutionLayout::for_model(m, registry)?,
        };
        Ok(modelos_core::model::ExecutionLayout {
            staging: p.staging,
            frame: p.frame,
            workspace_bytes: p.workspace_bytes,
        })
    }
    fn preparation_layout(
        &self,
        shape: ShapeClassId,
        registry: Registry<'_>,
        state: modelos_core::model::StateLayout,
        compute_units: u32,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        match self.live()? {
            Live::Hybrid(m) => m.preparation_layout(shape, state, |m, mtp| {
                if mtp {
                    m.mtp_program_staging_layout(registry)
                } else {
                    m.staging_layout(registry)
                }
            }),
            Live::Dense(_) if shape != qwen3::arch::DENSE_SAMPLE_CLASS => Ok(None),
            Live::Dense(_) => {
                let layout = modelos_core::model::Model::execution_layout_for_device(
                    self,
                    registry,
                    compute_units,
                )?;
                self.dense_preparation(layout.staging, state)
            }
        }
    }
    fn preparation_layout_before_code(
        &self,
        shape: ShapeClassId,
        state: modelos_core::model::StateLayout,
        bank: usize,
        _compute_units: u32,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        match self.live()? {
            Live::Hybrid(m) => m.preparation_layout(shape, state, |m, mtp| {
                if mtp {
                    m.mtp_program_staging_layout_for_bank(bank)
                } else {
                    m.staging_layout_for_bank(bank)
                }
            }),
            Live::Dense(_) if shape != qwen3::arch::DENSE_SAMPLE_CLASS => Ok(None),
            Live::Dense(m) => self.dense_preparation(
                m.native_staging_layout_for_bank(bank)
                    .map_err(|_| Error::Invalid)?,
                state,
            ),
        }
    }
    fn eager_preparation_shape(&self) -> Option<ShapeClassId> {
        Some(self.eager)
    }
    unsafe fn initialize_inputs(
        &self,
        range: MappedRange<'a>,
        words: &'a mut [u64],
        source: &'a mut PoolSource,
    ) -> Result<()> {
        if (*self.inputs.get()).is_some() {
            return Err(Error::State);
        }
        *self.inputs.get() = Some(qwen::Inputs::after_mapping(
            range,
            words,
            self.facts.sequence,
            self.facts.batch as usize,
            source,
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
        if (*self.metadata.get()).is_some() {
            return Err(Error::State);
        }
        *self.metadata.get() = Some(match (self.live()?, source) {
            (Live::Dense(_), _) => Metadata::Dense(qwen::NativeInputs::new(destination, kv)),
            (Live::Hybrid(_), Some((source, cpu))) => Metadata::Views(source, cpu, destination, kv),
            (Live::Hybrid(_), None) => return Err(Error::Invalid),
        });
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
        let arguments = match self.live()? {
            Live::Dense(m) => Arguments::Dense(
                qwen::activation::ExecutionLayout::for_model(m, registry)?
                    .initialize(m, frame, kv, stride)?,
            ),
            Live::Hybrid(m) => {
                let (arguments, tokens) = m.initialize_arguments(frame, kv, stride)?;
                let metadata = &mut *self.metadata.get();
                let Some(Metadata::Views(source, cpu, destination, kv)) = *metadata else {
                    return Err(Error::State);
                };
                let layout = qwen3_5::metadata::Layout::for_model(m.schema(), tokens)
                    .map_err(|_| Error::Invalid)?;
                *metadata = Some(Metadata::Hybrid(
                    qwen3_5::metadata::Port::after_mapping(layout, source, cpu, destination, kv)
                        .map_err(|_| Error::Invalid)?,
                ));
                Arguments::Hybrid(arguments)
            }
        };
        *self.arguments.get() = Some(arguments);
        Ok(())
    }
    unsafe fn retire(&self) {
        // Runtime::detach ended all compiler/round borrows. Clear these views
        // before any original CPU frame, Mapping or backing may be retired.
        *self.preparation.get() = None;
        *self.arguments.get() = None;
        *self.inputs.get() = None;
        *self.metadata.get() = None;
        *self.model.get() = None;
    }
    unsafe fn initialize_program_preparation(
        &self,
        _owner: u64,
        image: modelos_core::memory::ObjectId,
        preparation: modelos_core::model::PreparationHandoff<'a>,
    ) -> Result<()> {
        let retained = &mut *self.preparation.get();
        if retained.is_some() {
            return Err(Error::State);
        }
        *retained = Some(crate::activation::preparation::Preparation::new(image, preparation)?);
        Ok(())
    }
    unsafe fn bind_execution(
        &'a self,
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
        use modelos_core::model::BindFailure;
        let prepared = (|| {
            let preparation = (&*self.preparation.get()).as_ref().ok_or(Error::State)?;
            let arguments = (&mut *self.arguments.get()).take().ok_or(Error::State)?;
            let inputs = (&mut *self.inputs.get()).take().ok_or(Error::State)?;
            Ok(match (self.live()?, arguments, (&*self.metadata.get()).as_ref()) {
                (Live::Dense(m), Arguments::Dense(a), Some(Metadata::Dense(metadata))) => {
                    let slot = a.runtime;
                    let rounds =
                        a.rounds(m, registry, scratch, metadata, kv_slots, compute_units)?;
                    (slot, Ok((m, rounds, preparation, inputs)))
                }
                (Live::Hybrid(m), Arguments::Hybrid(a), Some(Metadata::Hybrid(metadata))) => {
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
                    (a.runtime, Err((m, rounds, preparation, inputs)))
                }
                _ => return Err(Error::State),
            })
        })();
        let (slot, prepared) = match prepared {
            Ok(p) => p,
            Err(e) => return Err(BindFailure::Channel(e, channel)),
        };
        let binding = match prepared {
            Ok((m, rounds, preparation, inputs)) => qwen::Binding::after_activation(
                channel, queue_id, flights, m, registry, storage, mappings, inputs, preparation,
                rounds,
            ),
            Err((m, rounds, preparation, inputs)) => qwen::Binding::after_hybrid_activation(
                channel, queue_id, flights, m, rounds, registry, storage, mappings, inputs,
                preparation,
            ),
        }
        .map_err(|(e, c)| BindFailure::Channel(e, c))?;
        // Qwen3 and Qwen3.5 share this runtime slot type and owner path.
        let slot: &'a mut Option<qwen::RuntimeSlot<'a>> = &mut *slot;
        let runtime = slot.insert(qwen::RuntimeSlot::new(binding));
        if matches!(self.state_contract.draft, HistoryWrites::Shadowed) {
            // Publish only after the returned Binding owns the device and
            // worker reference. Even wake refusal keeps that same Binding.
            let worker = &self.mtp_worker;
            let published = worker.bind().and_then(|cpu| {
                runtime.attach_mtp_worker(worker, cpu);
                worker.publish()
            });
            if let Err(error) = published {
                let binding = runtime.binding().expect("retained binding");
                return Err(BindFailure::Binding(error, binding));
            }
        }
        Ok(runtime.binding().expect("initial runtime binding"))
    }
}
impl Context<'_> {
    fn dense_preparation(
        &self,
        staging: modelos_core::gpu::program::StagingLayout,
        state: modelos_core::model::StateLayout,
    ) -> Result<Option<modelos_core::model::PreparationLayout>> {
        qwen::activation::preparation_layout(
            staging,
            state.metadata_bytes,
            self.facts.batch,
            modelos_core::gpu::program::Timing::BYTES,
        )
        .map(Some)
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
