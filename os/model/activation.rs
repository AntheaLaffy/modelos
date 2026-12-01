// SPDX-License-Identifier: MIT
//! Architecture-independent activation ports over the Image owner's charged
//! storage. A factory is supplied by the executable's composition root; the OS
//! neither selects an architecture by name nor allocates model-private views.
use super::runtime::Binding;
use crate::memory::state::transfer::MappedRange;
use crate::{
    gpu::{
        channel::Channel,
        execution::Flight,
        page_tables::Mapping,
        program::{StagingLayout, Storage},
    },
    image::{modules::Registry, Header, NativeBinding, NativeDirectory},
    memory::PoolSource,
    Error, Result,
};
use core::{alloc::Layout, cell::UnsafeCell};

/// Original source-staging and command aliases beside admitted modules.
pub const CODE_STAGING_MAPS: usize = 2;
/// Original private state/local/input aliases beside code and tensor views.
pub const RESOURCE_MAPS: usize = 8;
/// The most Mappings `Resources::mappings` lists after code and tensor
/// views: its format roles, then a KV's extents after its first, which map
/// one after another in the KV's one VA range.
pub const LOCAL_EXTENTS: usize = crate::memory::state::kv::KV_EXTENTS;
pub const RESOURCE_MAPPINGS: usize =
    RESOURCE_MAPS + crate::memory::state::kv::KV_EXTENTS - 1 + LOCAL_EXTENTS - 1;
/// Original descriptor, command, workspace and argument aliases at binding.
pub const ACCEPTANCE_MAPS: usize = 5;
/// A recorded Program may prepare its current and next known binding without
/// sharing writable command storage between them.
pub const PREPARATION_SLOTS: usize = 2;

/// Required state extents. The Image owner applies its real device granules.
#[derive(Clone, Copy)]
pub struct StateLayout {
    pub kv_tokens: u32,
    pub kv_stride: u64,
    pub kv_bytes: u64,
    pub input_bytes: usize,
    /// Device metadata destination; it survives independent of the publisher.
    pub metadata_bytes: u64,
    /// Architecture-owned coherent publisher, zero when preparation slots own it.
    pub metadata_source_bytes: u64,
    pub page_tokens: u32,
}
/// Opaque model arguments and device resource requirements, without an ABI tag.
#[derive(Clone, Copy)]
pub struct ExecutionLayout {
    pub staging: StagingLayout,
    pub frame: Layout,
    pub workspace_bytes: u64,
}
/// Writable storage for one known Program preparation. Relocation records are
/// retained apart from command bytes so a later slot cannot rewrite the
/// manifest that describes the installed template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparationSlotLayout {
    pub rows: Layout,
    pub descriptor_source: Layout,
    pub descriptors: Layout,
    pub push: Layout,
    pub readback: Layout,
    pub signal: Layout,
    pub relocations: Layout,
    pub extra: Layout,
}
/// Immutable Program sources and the supported writable preparation slots for
/// one shape. The resource owner translates this value into charged backing;
/// the model neither chooses physical objects nor advances activation state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparationLayout {
    pub template_descriptors: Layout,
    pub template_push: Layout,
    pub template_relocations: Layout,
    pub slots: [Option<PreparationSlotLayout>; PREPARATION_SLOTS],
    /// Peak selected transfers in one CPU peer batch. A nonzero count
    /// uses one exclusive copy channel shared by the shape's successive peers.
    pub worker_copy_max: usize,
}
impl PreparationLayout {
    /// Command bytes and one coherent completion word in the existing extra
    /// slot. The model lays out its flags and any alignment padding separately.
    pub fn worker_copy_bytes(copies: usize) -> Result<u64> {
        if copies == 0 {
            return Ok(0);
        }
        let words = crate::gpu::dma::batch_words(copies).map_err(|_| Error::Capacity)?;
        words.checked_add(1)
            .and_then(|words| words.checked_mul(core::mem::size_of::<u32>()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(Error::Capacity)
    }

    pub fn validate_worker_copy(&self) -> Result<()> {
        let bytes = Self::worker_copy_bytes(self.worker_copy_max)?;
        if bytes != 0
            && (self.slots[0].is_none()
                || self.slots.iter().flatten().any(|slot| (slot.extra.size() as u64) < bytes))
        {
            return Err(Error::Capacity);
        }
        Ok(())
    }
}
/// A resident cache filled from the weight source disk. `blob` is the largest
/// slot; a model may supply packed chunks and per-slot offsets. A zero `va`
/// asks the common residency owner to place and bind actual mapped chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache {
    pub va: u64,
    pub blob: u64,
    pub slots: u32,
}
pub use crate::memory::tier::resident::{CacheChunk, CachePart, MAX_CACHE_CHUNKS};
impl Cache {
    /// Original fixed-stride placement, retained as the port's default.
    pub fn chunk(self, index: usize) -> Result<Option<CacheChunk>> {
        if self.blob == 0 {
            return Err(Error::Invalid);
        }
        let (mut a, mut b) = (self.blob, 2 << 20);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let per = (2 << 20) / a;
        let first = u64::try_from(index)
            .ok()
            .and_then(|i| i.checked_mul(per))
            .ok_or(Error::Capacity)?;
        if first >= u64::from(self.slots) {
            return Ok(None);
        }
        let slots = (u64::from(self.slots) - first).min(per);
        Ok(Some(CacheChunk {
            first: u32::try_from(first).map_err(|_| Error::Capacity)?,
            slots: u32::try_from(slots).map_err(|_| Error::Capacity)?,
            offset: first.checked_mul(self.blob).ok_or(Error::Capacity)?,
            bytes: slots.checked_mul(self.blob).ok_or(Error::Capacity)?,
        }))
    }
}
/// A refusal retains the same actual Channel or already constructed Binding.
/// Neither variant grants completion, retirement or permission to free backing.
pub enum BindFailure<'a> {
    /// Compiler construction refused; retain its original channel.
    Channel(Error, Channel<'a>),
    /// Live data attachment refused; retain the original constructed binding.
    Binding(Error, Binding<'a>),
}

/// Models implement this port using their original checked Image schema.
pub trait Factory {
    /// Validate the actual directory and report exact private context storage.
    fn native_layout(&self, directory: &NativeDirectory<'_>) -> Result<Layout>;
    /// Construct the model in the same stable charged Image metadata frame.
    /// # Safety
    /// `storage` is exclusive, aligned to native_layout, and remains pinned with
    /// the original Image bytes/mappings through all returned users and recovery.
    unsafe fn bind_native<'a>(
        &self,
        binding: NativeBinding<'a>,
        storage: &'a mut [u8],
    ) -> Result<&'a dyn Model<'a>>;
    /// Whether this factory selects the model a graph Image declares, and the
    /// private storage its context needs. The default refuses: a factory that
    /// serves only native Images (Qwen's does) answers no here.
    ///
    /// `directory` is the parsed graph Image; a graph Image's own parts are
    /// the schema, so the factory validates them rather than a name.
    fn graph_layout(&self, _directory: &crate::Directory<'_>) -> Result<Layout> {
        Err(Error::Invalid)
    }
    /// Construct the graph model in the same charged metadata frame.
    ///
    /// # Safety
    /// `storage` is exclusive, aligned to `graph_layout`, and remains pinned
    /// with the Image bytes and mappings through every returned user.
    unsafe fn bind_graph<'a>(
        &self,
        _directory: &crate::Directory<'a>,
        _storage: &'a mut [u8],
    ) -> Result<&'a dyn Model<'a>> {
        Err(Error::Invalid)
    }
}

/// The model owns typed serializers and argument views. Resource owners retain
/// their backing and expose only these layout/initialization/binding operations.
/// All unsafe calls are serialized by one activation owner, before accepted
/// readers, and each initialization is performed exactly once.
pub trait Model<'a> {
    /// Immutable facts from the admitted Image.
    fn facts(&self) -> Header;
    /// Resolve one Image-declared execution shape for the shared compiler.
    fn execution_graph(
        &self,
        shape: crate::model::graph::ShapeClassId,
    ) -> crate::gpu::Result<crate::model::ModelGraphBinding<'_>>;
    /// Declare which state groups a prepared Step may write.
    /// Every model states its actual KV and history ownership; there is no
    /// implicit recovery contract.
    fn state_contract(&self) -> crate::model::StateContract;
    /// Bind this Image's immutable Tensor aliases after their MMU fences.
    /// # Safety
    /// Same activation assignment; retain the exact mapping reference slice
    /// and backing through all Steps, then retire the model before unmapping.
    unsafe fn bind_tensors(&self, _binding: crate::image::TensorBinding<'a>) -> Result<()> {
        Ok(())
    }
    /// Expert pool and staging demand retained by this admitted Model.
    /// Backing and region records borrow the same Image owner as the
    /// Model, through admission and the lifetime of the resulting grant.
    /// The query allocates nothing and grants no source readiness.
    fn expert_requirements(&'a self) -> Result<Option<super::experts::ExpertRequirements<'a>>> {
        Ok(None)
    }
    /// State extent requests, without allocating or reserving a Request.
    fn state_layout(&self) -> Result<StateLayout>;
    /// Layout for an owner-selected token capacity, bounded by this Image.
    /// Fixed-state models retain their declared layout; this is only a query,
    /// never allocation, readiness or permission to replace live state.
    fn state_layout_for_tokens(&self, tokens: u32) -> Result<StateLayout> {
        let layout = self.state_layout()?;
        if tokens > layout.kv_tokens {
            return Err(Error::Capacity);
        }
        Ok(layout)
    }
    /// Exact argument and device staging requirements at this Image envelope.
    /// Device-shaped scratch uses the actual compute-unit count.
    fn execution_layout(&self, registry: Registry<'_>, compute_units: u32)
        -> Result<ExecutionLayout>;
    /// The same layout before Code binds a registry, from the largest
    /// constant bank 0 among the Image's entries and the device's compute
    /// units. Graph residency counts its workspace and descriptors in the
    /// reserve it keeps after the cache. `None`: only the registry can say.
    fn execution_layout_before_code(
        &self,
        _bank: usize,
        _compute_units: u32,
    ) -> Result<Option<ExecutionLayout>> {
        Ok(None)
    }
    /// Shape-specific immutable-template and writable-slot geometry. The
    /// supplied state is the owner's already selected logical capacity; this
    /// query cannot allocate it or publish readiness. `None` means this model
    /// has no fixed Program preparation for the shape.
    fn preparation_layout(
        &self,
        _shape: crate::model::graph::ShapeClassId,
        _registry: Registry<'_>,
        _state: StateLayout,
        _compute_units: u32,
    ) -> Result<Option<PreparationLayout>> {
        Ok(None)
    }
    /// The same preparation geometry before Code can expose a Registry. The
    /// caller supplies the largest admitted constant bank from Code's actual
    /// entries. Implementations must share their staging formula with
    /// `preparation_layout`; `None` means there is no fixed preparation.
    fn preparation_layout_before_code(
        &self,
        _shape: crate::model::graph::ShapeClassId,
        _state: StateLayout,
        _bank: usize,
        _compute_units: u32,
    ) -> Result<Option<PreparationLayout>> {
        Ok(None)
    }
    /// One fixed shape this admitted model chooses to prepare before its first
    /// binding becomes Ready. This is a model/graph declaration, not a C7
    /// inference from a name or from the scheduler's unrelated capacity
    /// summary. `None` declares that this model has no eager fixed shape. Selecting
    /// among several shapes from queued work requires a later pre-activation
    /// C4 intent rather than reusing the post-Ready Step plan.
    fn eager_preparation_shape(&self) -> Option<crate::model::graph::ShapeClassId> {
        None
    }
    /// # Safety
    /// `words` is the exact exclusive coherent alias of the fenced `range`;
    /// retain it and the original reservation source through every reader.
    /// A model without host inputs (Flash) refuses.
    unsafe fn initialize_inputs(
        &self,
        _range: MappedRange<'a>,
        _words: &'a mut [u64],
        _source: &'a mut PoolSource,
    ) -> Result<()> {
        Err(Error::Invalid)
    }
    /// # Safety
    /// A declared coherent publisher supplies its fenced Mapping and CPU alias;
    /// otherwise the preparation slots own the publisher. `kv` is the one VA
    /// range over every extent. Retain all supplied views through drainage.
    /// The same Program publishes
    /// current metadata to the destination before its GPU reader; mapping
    /// alone initializes no data.
    unsafe fn initialize_metadata(
        &self,
        source: Option<(MappedRange<'a>, &'a [UnsafeCell<u8>])>,
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<()>;
    /// # Safety
    /// `frame` is the exact exclusive charged argument layout; KV is initialized
    /// and fenced. This context and all aliases stay pinned through recovery.
    unsafe fn initialize_arguments(
        &self,
        registry: Registry<'a>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<()>;
    /// Retain the GPU view of the same charged argument frame initialized
    /// above. This lets model-owned coherent tables be read/written by Ops
    /// without another allocator or an inferred GPU address.
    /// # Safety
    /// The frame's original RAM Object and MMU map are fenced, `range` aliases
    /// exactly the bytes passed to initialize_arguments, and all CPU/device
    /// users remain retained until the model detaches and its Steps drain.
    /// The model orders writes to its shared fields through its Step's fences.
    unsafe fn bind_argument_mapping(&self, _range: MappedRange<'a>) -> Result<()> {
        Ok(())
    }
    /// Drop private serializer/model views before their original backing retires.
    /// # Safety
    /// Runtime detached its real idle Channel, every Request/output drained,
    /// and no other typed view or accepted user will access this context again.
    unsafe fn retire(&self);
    /// The (program bank, kernel symbol) pairs this Image dispatches, in the
    /// model's own order.
    ///
    /// A native Image's directory names a `Program` per module, so its entry
    /// list comes from the Image. A graph Image's directory names banks and
    /// the model's own prompt names which kernel inside which bank, so the
    /// model supplies this list and `os` parses no prompt format. Fills
    /// `out` in the model's own order and returns how many it wrote. `None`
    /// queries that immutable count before the owner charges its storage; a model
    /// whose Image directory already names its entries writes none.
    fn kernel_bindings(&self, out: Option<&mut [crate::KernelBinding<'a>]>) -> Result<usize> {
        let _ = out;
        Ok(0)
    }
    /// The driver windows this Image's code was captured with, if any. A
    /// graph Image's constant banks hold the windows its kernels form
    /// generic local and shared addresses from (constant bank 0 at 0x2f8 and
    /// 0x2f0), so the context must set the same ones. `None`: any windows the
    /// activation leases, which it writes into the constants it builds.
    fn driver_windows(&self) -> Option<crate::gpu::DriverWindows> {
        None
    }
    /// Local memory each thread of this Image's own captured launches needs,
    /// beyond what its modules' entries declare: a captured QMD asks for its
    /// low and high local sizes itself (`SHADER_LOCAL_MEMORY_{LOW,HIGH}_SIZE`),
    /// and the context's local pool must hold them. 0 for a model whose
    /// launches the OS encodes from its entries.
    fn local_bytes_per_thread(&self) -> u32 {
        0
    }
    /// The resident cache this model's code reads in place, if any.
    fn cache(&self) -> Option<Cache> {
        None
    }
    /// Whether unplaced cache chunks may reside in RAM and be read in place.
    /// GPU-only caches leave their misses to the model's ordinary RAM tier.
    fn cache_ram(&self) -> bool {
        true
    }
    /// A cache with no declared VA is placed by the common broker. Publish
    /// the fenced chunks before filling or exposing any resident slot.
    fn bind_cache(&self, va: u64, chunks: &[CacheChunk]) -> Result<()> {
        let _ = (va, chunks);
        Err(Error::Invalid)
    }
    /// Mapping geometry and slot addresses describe the SAME resident
    /// cache. Defaults retain the original largest-blob stride.
    fn cache_chunk(&self, index: usize) -> Result<Option<CacheChunk>> {
        self.cache()
            .map(|cache| cache.chunk(index))
            .unwrap_or(Ok(None))
    }
    fn cache_slot_offset(&self, slot: u32) -> Result<u64> {
        let cache = self.cache().ok_or(Error::Invalid)?;
        if slot >= cache.slots {
            return Err(Error::Invalid);
        }
        u64::from(slot)
            .checked_mul(cache.blob)
            .ok_or(Error::Capacity)
    }
    /// Slot `slot`'s parts on the weight source disk; returns how many of
    /// `out` it wrote.
    fn cache_parts(&self, slot: u32, out: &mut [CachePart; 3]) -> Result<usize> {
        let _ = (slot, out);
        Err(Error::Invalid)
    }
    /// The activation filled slots `0..filled` of the cache; the model treats
    /// the rest as absent.
    fn cache_filled(&self, filled: u32) {
        let _ = filled;
    }
    /// The activation is about to copy the Image's VRAM-tier banks up from
    /// their RAM staging, which `mappings` maps (design.md: "Activating a
    /// model is itself a Step of disk and DMA Ops"). A model writes what its
    /// first round reads into those RAM copies now; Flash marks the walk's
    /// residency table past the cache's filled slots as misses.
    fn initial_content(&self, mappings: &[&crate::gpu::page_tables::Mapping]) -> Result<()> {
        let _ = mappings;
        Ok(())
    }
    /// The weight source disk after the activation's own loads, for a model
    /// that reads its own logical ranges later (Flash's missed Experts). A
    /// model that keeps none hands it back. `table` is the Instance's
    /// placement table, which those reads follow (Flash's ranked RAM seed
    /// keeps the share it names, `Placement::ram_keep`).
    #[cfg(feature = "kernel")]
    fn adopt_weights(
        &self,
        reader: crate::WeightReader,
        table: crate::engine::policy::abi::Placement,
    ) -> Option<crate::WeightReader> {
        let _ = table;
        Some(reader)
    }
    /// Progress preparation through an adopted weight reader before the
    /// execution binding is created. True means those source reads fenced;
    /// it is not a model/GPU Ready publication. Retain every accepted owner
    /// on error. Once complete, remain complete until drainage/retirement.
    fn poll_weights(&self) -> Result<bool> {
        Ok(true)
    }
    /// Stop preparation and drain its accepted source reads before returning
    /// the weight reader or freeing its targets. False retains all owners
    /// for the next existing activation-owner pass, without a new I/O loop.
    fn drain_weights(&self) -> Result<bool> {
        Ok(true)
    }
    /// The RAM tier's chunk `index`, which the model allocated when it
    /// adopted the weights: its Object and bytes, for the activation to map
    /// for the GPU in place. `None` past the last, or for a model with none.
    #[cfg(feature = "kernel")]
    fn ram_tier_chunk(&self, index: usize) -> Option<(crate::memory::ObjectId, u64)> {
        let _ = index;
        None
    }
    /// Chunk `index`'s GPU address once its map fenced, and 0 before that
    /// map retires.
    #[cfg(feature = "kernel")]
    fn set_ram_tier_gpu(&self, index: usize, va: u64) {
        let _ = (index, va);
    }
    /// Exact fenced RAM-tier mappings, published with their aliases; empty
    /// before retirement. A compiler may snapshot these references for a Step.
    /// # Safety
    /// Same model/Space assignment as ram_tier_chunk. Retain the mappings,
    /// their reference slice and backing through every accepted reader. Clear
    /// only after all Steps drain, before unmapping or freeing the pool.
    #[cfg(feature = "kernel")]
    unsafe fn set_ram_tier_mappings(&self, mappings: &'a [&'a Mapping]) {
        let _ = mappings;
    }
    /// The leading RAM tier chunks to keep when the pool holds more than its
    /// share of RAM now (`RamTier::surplus`); `None` with nothing to give.
    #[cfg(feature = "kernel")]
    fn ram_tier_surplus(&self) -> Option<usize> {
        None
    }
    /// Stop naming RAM tier chunks `keep..` (`RamTier::detach`): no Step
    /// compiled after this reads them. False detaches none.
    /// # Safety
    /// The owner, with no Step of this Instance in flight.
    #[cfg(feature = "kernel")]
    unsafe fn detach_ram_tier(&self, keep: usize) -> bool {
        let _ = keep;
        false
    }
    /// Free detached RAM tier chunk `index` (`RamTier::give_back`).
    /// # Safety
    /// Its GPU mapping, if it had one, was retired and fenced.
    #[cfg(feature = "kernel")]
    unsafe fn give_back_ram_tier(&self, index: usize) -> Result<()> {
        let _ = index;
        Err(Error::Invalid)
    }
    /// Return the model's original idle weight reader before pressure retires
    /// its RAM frame. All Requests, CPU workers and device users have drained.
    #[cfg(feature = "kernel")]
    fn release_weights(&self) -> Result<Option<crate::WeightReader>> {
        Ok(None)
    }
    /// Retain the charged Program preparation before execution binds. Models
    /// that do not declare fixed preparation reject this operation.
    /// A second initialization is a state error; a refused bind reuses the
    /// preparation already retained by the model.
    /// # Safety
    /// The handoff aliases the activation owner's fenced preparation storage.
    /// The Image and the preparation backings remain live through retire.
    unsafe fn initialize_program_preparation(
        &self,
        _owner: u64,
        _image: crate::memory::ObjectId,
        _preparation: crate::model::PreparationHandoff<'a>,
    ) -> Result<()> {
        Err(Error::Invalid)
    }
    /// Transfer the execution binding after retaining fixed Program preparation.
    /// # Safety
    /// This activation owns the actual backings through the returned Binding.
    #[allow(clippy::too_many_arguments)]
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
    ) -> core::result::Result<Binding<'a>, BindFailure<'a>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 8).unwrap()
    }
    fn slot(extra: usize) -> PreparationSlotLayout {
        PreparationSlotLayout {
            rows: layout(8),
            descriptor_source: layout(8),
            descriptors: layout(8),
            push: layout(8),
            readback: layout(8),
            signal: layout(8),
            relocations: layout(8),
            extra: layout(extra),
        }
    }
    fn preparation(copies: usize, slots: [Option<PreparationSlotLayout>; PREPARATION_SLOTS]) -> PreparationLayout {
        PreparationLayout {
            template_descriptors: layout(8),
            template_push: layout(8),
            template_relocations: layout(8),
            slots,
            worker_copy_max: copies,
        }
    }

    #[test]
    fn worker_copy_bytes_is_zero_without_copies_and_counts_the_batch_plus_a_completion_word() {
        assert_eq!(PreparationLayout::worker_copy_bytes(0), Ok(0));
        let words = crate::gpu::dma::batch_words(3).unwrap() + 1;
        assert_eq!(PreparationLayout::worker_copy_bytes(3), Ok((words * 4) as u64));
    }

    #[test]
    fn worker_copy_bytes_refuses_a_batch_the_copy_engine_cannot_hold() {
        assert_eq!(PreparationLayout::worker_copy_bytes(usize::MAX), Err(Error::Capacity));
    }

    #[test]
    fn worker_copy_validation_needs_every_slot_to_hold_the_batch() {
        let bytes = PreparationLayout::worker_copy_bytes(2).unwrap() as usize;
        assert_eq!(preparation(2, [Some(slot(bytes)), Some(slot(bytes + 64))]).validate_worker_copy(), Ok(()));
        assert_eq!(
            preparation(2, [Some(slot(bytes)), Some(slot(bytes - 1))]).validate_worker_copy(),
            Err(Error::Capacity)
        );
        assert_eq!(
            preparation(2, [Some(slot(bytes - 1)), None]).validate_worker_copy(),
            Err(Error::Capacity)
        );
    }

    #[test]
    fn worker_copy_validation_needs_the_first_slot() {
        let bytes = PreparationLayout::worker_copy_bytes(1).unwrap() as usize;
        assert_eq!(preparation(1, [None, Some(slot(bytes))]).validate_worker_copy(), Err(Error::Capacity));
    }

    #[test]
    fn worker_copy_validation_accepts_no_copies_with_no_slots() {
        assert_eq!(preparation(0, [None, None]).validate_worker_copy(), Ok(()));
    }

    #[test]
    fn cache_chunk_rejects_a_zero_blob() {
        let cache = Cache { va: 0, blob: 0, slots: 4 };
        assert_eq!(cache.chunk(0), Err(Error::Invalid));
    }

    #[test]
    fn cache_chunk_packs_whole_slots_into_two_megabyte_chunks() {
        // 512 KiB blobs: four slots fill one 2 MiB chunk.
        let cache = Cache { va: 0, blob: 512 << 10, slots: 10 };
        assert_eq!(
            cache.chunk(0),
            Ok(Some(CacheChunk { first: 0, slots: 4, offset: 0, bytes: 2 << 20 }))
        );
        assert_eq!(
            cache.chunk(1),
            Ok(Some(CacheChunk { first: 4, slots: 4, offset: 4 * (512 << 10), bytes: 2 << 20 }))
        );
        // The last chunk holds only the remaining slots.
        assert_eq!(
            cache.chunk(2),
            Ok(Some(CacheChunk { first: 8, slots: 2, offset: 8 * (512 << 10), bytes: 2 * (512 << 10) }))
        );
        assert_eq!(cache.chunk(3), Ok(None));
    }

    #[test]
    fn cache_chunk_uses_the_gcd_when_the_blob_does_not_divide_a_chunk() {
        // 768 KiB and 2 MiB share 256 KiB, so a chunk holds 8 slots per 2 MiB / 256 KiB.
        let blob = 768u64 << 10;
        let cache = Cache { va: 0, blob, slots: 5 };
        let per = (2u64 << 20) / (256 << 10);
        assert_eq!(per, 8);
        assert_eq!(
            cache.chunk(0),
            Ok(Some(CacheChunk { first: 0, slots: 5, offset: 0, bytes: 5 * blob }))
        );
        assert_eq!(cache.chunk(1), Ok(None));
    }

    #[test]
    fn cache_chunk_with_a_blob_larger_than_a_chunk_places_one_slot_each() {
        let blob = 4u64 << 20;
        let cache = Cache { va: 0, blob, slots: 3 };
        assert_eq!(
            cache.chunk(2),
            Ok(Some(CacheChunk { first: 2, slots: 1, offset: 2 * blob, bytes: blob }))
        );
        assert_eq!(cache.chunk(3), Ok(None));
    }

    #[test]
    fn cache_chunk_reports_an_index_that_overflows_the_placement() {
        let cache = Cache { va: 0, blob: 512 << 10, slots: 3 };
        assert_eq!(cache.chunk(usize::MAX), Err(Error::Capacity));
    }
}
