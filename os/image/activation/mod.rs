// SPDX-License-Identifier: MIT
//! One selected Native Image, read by the original virtio BlockQueue through
//! the existing DiskDevice/Move/Step. Header-derived directory storage and all
//! source/target pins remain owned through failure; metadata is not model Ready.
use crate::{
    disk::{virtio_blk::ModelDisk, weights::SourceDisk, Reader},
    engine::{Device, Node, Op, Status, Step},
    image::{FileRange, ModelSource, NativeDirectory, NativeHeader},
    memory::{Lease, Move, ObjectId},
    platform::objects::{self, RamBuffer},
    resources::SourceExtent,
    Error, Result,
};
use core::{
    mem::{align_of, size_of},
    ptr,
};
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Header,
    Directory,
    Done,
    Taken,
}
use body::{one_read, staged, Read};
struct State {
    disk: Option<SourceDisk>,
    /// Source access stays available after the original port went to Body.
    /// A later activation forks a port, never reopens this physical device.
    reader: Option<Reader<ModelDisk>>,
    source_id: Option<ObjectId>,
    source_pin: Option<Lease>,
    header_buffer: Option<RamBuffer>,
    directory_buffer: Option<RamBuffer>,
    header: Option<NativeHeader>,
    directory: Option<NativeDirectory<'static>>,
    /// A graph Image's root, when this activation opened one. Native and
    /// graph Images are told apart by which of the two is set, and every
    /// reader below asks that rather than re-parsing the header.
    graph: Option<crate::image::Directory<'static>>,
    graph_model: Option<&'static dyn crate::model::Model<'static>>,
    graph_storage: Option<RamBuffer>,
    /// Independent pins on borrowed immutable metadata. Private activation
    /// state and every later Body/Resources remain this Instance's own.
    shared_metadata: alloc::vec::Vec<Lease>,
    /// The part's extent on its disk, for a graph Image: its directory is
    /// located relative to the part, not to the disk.
    part: Option<crate::image::FileRange>,
    /// The catalogue's placement of this source, kept for the body's plan.
    segment: Option<ModelSource>,
    phase: Phase,
    next: u64,
    instance: Option<u64>,
    read_live: bool,
    failed: Option<Error>,
    started: u64,
}
/// Retained original reader, exact source namespace and pinned header/directory.
/// No allocator/cache/transport or synchronous payload loop is duplicated here.
#[must_use = "Retain selected Image and every accepted DMA owner through recovery"]
pub struct Activation {
    metadata: RamBuffer,
    factory: &'static dyn crate::model::activation::Factory,
    state: *mut State,
    extent: *mut SourceExtent,
    read: *mut Read,
    step: Option<Step<'static, 1>>,
}
/// The SAME namespace/reader after metadata admission, handed off exactly once
/// to the actual weights/program activation. These pins and views remain in
/// the original retained Image frame, without automatic retirement on drop.
pub struct Parts {
    pub disk: SourceDisk,
    pub source: &'static Lease,
    /// The Image's own layout: a native header names three extents, a graph
    /// directory names banks that alias. One bag carries either, so the body
    /// above it reads one plan whichever the Image is.
    pub directory: ParsedParts,
    /// A graph Image's own handoff: the catalogue placement the plan
    /// re-checks, the admitted metadata extent that bounds it, the
    /// initializer part, and the model its factory retained. `None` for a
    /// native Image, whose header names all of it.
    pub graph: Option<GraphHandoff>,
    pub next_step: u64,
    /// Same logical registry owner; metadata alone grants no admission.
    pub instance: u64,
}
/// What a graph Image's activation hands its body beside the shared bag.
#[derive(Clone, Copy)]
pub struct GraphHandoff {
    pub segment: ModelSource,
    pub disk_object: ObjectId,
    pub part: FileRange,
    pub model: &'static dyn crate::model::Model<'static>,
}
/// An Image's parsed layout, as the activation's header or directory names it.
#[derive(Clone, Copy)]
pub enum ParsedParts {
    Native(NativeHeader, NativeDirectory<'static>),
    Graph(crate::image::Directory<'static>),
}
impl ParsedParts {
    /// The native header, which only a native Image has.
    pub fn header(self) -> Option<(NativeHeader, NativeDirectory<'static>)> {
        match self {
            Self::Native(header, directory) => Some((header, directory)),
            Self::Graph(_) => None,
        }
    }
    /// The graph directory, which only a graph Image has.
    pub fn graph(self) -> Option<crate::image::Directory<'static>> {
        match self {
            Self::Graph(directory) => Some(directory),
            Self::Native(..) => None,
        }
    }
}
fn align(n: usize, a: usize) -> Result<usize> {
    n.checked_add(a - 1)
        .map(|n| n & !(a - 1))
        .ok_or(Error::Capacity)
}
impl Activation {
    /// Open only the selected catalogue source; its device ordinal names the
    /// existing frozen attachment. The first selected Native source is the
    /// current 0.6B bring-up, never a path/name/compiled model table.
    /// # Safety
    /// Serialized activation owner after actual Memory/direct-map setup. This
    /// is the sole opener/reader of the selected PCI function. Keep all source,
    /// frame and target objects live through actual DMA or reset. Step IDs are
    /// this owner's unique non-reused activation IDs. Failure never grants drain.
    pub unsafe fn open(
        source: ModelSource,
        first_step: u64,
        now: u64,
        factory: &'static dyn crate::model::activation::Factory,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let mut owner = Self::frame(first_step, now, factory)?;
        match owner.prepare(source) {
            Ok(()) => Ok(owner),
            Err(e) => {
                (*owner.state).failed = Some(e);
                Err((e, Some(owner)))
            }
        }
    }
    pub(crate) unsafe fn frame(
        first_step: u64,
        now: u64,
        factory: &'static dyn crate::model::activation::Factory,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        if first_step == 0 || first_step.checked_add(2).is_none() {
            return Err((Error::Invalid, None));
        }
        let extent_at =
            align(size_of::<State>(), align_of::<SourceExtent>()).map_err(|e| (e, None))?;
        let read_at = align(extent_at + size_of::<SourceExtent>(), align_of::<Read>())
            .map_err(|e| (e, None))?;
        let bytes = read_at
            .checked_add(size_of::<Read>())
            .ok_or((Error::Capacity, None))?;
        let metadata = RamBuffer::allocate(
            4,
            bytes as u64,
            align_of::<State>().max(align_of::<Read>()) as u64,
        )
        .map_err(|_| (Error::Capacity, None))?;
        let base = metadata.pointer();
        let state = base.cast::<State>();
        state.write(State {
            disk: None,
            reader: None,
            source_id: None,
            source_pin: None,
            header_buffer: None,
            directory_buffer: None,
            header: None,
            directory: None,
            graph: None,
            graph_model: None,
            graph_storage: None,
            shared_metadata: alloc::vec::Vec::new(),
            part: None,
            segment: None,
            phase: Phase::Header,
            next: first_step,
            instance: None,
            read_live: false,
            failed: None,
            started: now,
        });
        Ok(Self {
            metadata,
            factory,
            state,
            extent: base.add(extent_at).cast(),
            read: base.add(read_at).cast(),
            step: None,
        })
    }
    /// A fresh activation over this already admitted Image. Only immutable
    /// metadata and the existing read-only transport are shared. No Instance,
    /// Body, mapping, channel, compiler or binding owner is cloned.
    /// # Safety
    /// Same serialized owner as open; retain either returned owner on failure.
    pub unsafe fn fork(
        &self,
        first_step: u64,
        now: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let parent = &*self.state;
        if parent.failed.is_some() || !matches!(parent.phase, Phase::Done | Phase::Taken) {
            return Err((Error::State, None));
        }
        let owner = Self::frame(first_step, now, self.factory)?;
        let prepare = (|| -> Result<()> {
            let state = &mut *owner.state;
            state
                .shared_metadata
                .try_reserve(
                    4usize
                        .checked_add(parent.shared_metadata.len())
                        .ok_or(Error::Capacity)?,
                )
                .map_err(|_| Error::Capacity)?;
            // Pin each actual metadata backing, not merely its parent handle.
            for id in [
                Some(self.metadata.object()),
                parent.header_buffer.as_ref().map(RamBuffer::object),
                parent.directory_buffer.as_ref().map(RamBuffer::object),
            ]
            .into_iter()
            .flatten()
            .chain(parent.shared_metadata.iter().map(Lease::object))
            {
                state
                    .shared_metadata
                    .push(objects::with_memory(|m| m.pin(id)).map_err(|_| Error::State)?);
            }
            let id = parent.source_id.ok_or(Error::State)?;
            state.source_id = Some(id);
            state.source_pin = Some(objects::with_memory(|m| m.pin(id)).map_err(|_| Error::State)?);
            state.reader = Some(parent.reader.as_ref().ok_or(Error::State)?.fork()?);
            owner.extent.write(*self.extent);
            let extents = core::slice::from_raw_parts(owner.extent, 1);
            state.disk = Some(SourceDisk::whole(
                state.reader.as_ref().unwrap(),
                extents,
                (*owner.extent).bytes,
            )?);
            state.header = parent.header;
            state.directory = parent.directory;
            state.graph = parent.graph;
            // The directory is immutable Image data; the model frame holds
            // private mutable cache and binding state and is built below by
            // graph_model() through this Instance's original factory.
            state.part = parent.part;
            state.segment = parent.segment;
            state.phase = Phase::Done;
            Ok(())
        })();
        match prepare {
            Ok(()) => Ok(owner),
            Err(e) => {
                (*owner.state).failed = Some(e);
                Err((e, Some(owner)))
            }
        }
    }
    unsafe fn prepare(&mut self, source: ModelSource) -> Result<()> {
        if (*self.state).next == 0 || (*self.state).next.checked_add(2).is_none() {
            return Err(Error::Invalid);
        }
        // A graph Image sits on one disk exactly as a native one does: the
        // catalogue names the device for whichever variant it produced, and
        // everything below opens that disk and reads its header. Which parts
        // the Image has is the Image's own question, asked after the header.
        // A graph Image's directory sits at the start of its initializer part,
        // not at the start of the disk: the part is one span of a metadata
        // disk the build published, and the descriptor names that span. A
        // native Image owns the whole disk, so its part starts at zero.
        let (device, bytes, part_sector, graph) = match source {
            ModelSource::Native { image } => (image.device, image.bytes, 0, false),
            ModelSource::Graph { initializer, .. } => (
                initializer.device,
                initializer.bytes,
                initializer.sector,
                true,
            ),
        };
        let ordinal = device.checked_sub(1).ok_or(Error::Invalid)?;
        let index = u16::try_from(ordinal).map_err(|_| Error::Capacity)?;
        let port = ModelDisk::source(index)?;
        let capacity = port.bytes;
        let logical = port.logical;
        (*self.state).reader = Some(port.reader);
        let part_base = part_sector.checked_mul(512).ok_or(Error::Invalid)?;
        if part_base
            .checked_add(bytes)
            .filter(|end| *end <= capacity)
            .is_none()
        {
            return Err(Error::Invalid);
        }
        (*self.state).source_id = Some(port.object);
        (*self.state).source_pin =
            Some(objects::with_memory(|m| m.pin(port.object)).map_err(|_| Error::State)?);
        self.extent.write(SourceExtent {
            logical,
            physical: 0,
            bytes: capacity,
        });
        // Immutable extent and current Move live OUTSIDE State, so advancing
        // State never creates a mutable alias over a borrowed Step/extent.
        let extents: &'static [SourceExtent] = core::slice::from_raw_parts(self.extent, 1);
        // The one source disk type, over this identity extent: the header
        // and directory read on its lane 0, and the body that takes it reads
        // through the same lanes a weight disk has.
        let reader = (*self.state).reader.as_ref().ok_or(Error::State)?;
        (*self.state).disk = Some(SourceDisk::whole(reader, extents, capacity)?);
        // A native Image's header is one page at the part's start and names
        // its directory. A graph Image is a `MOSFLS01` container whose
        // directory is located from the END of the part, so the whole part is
        // what its parser admits; the part extent is kept for that phase.
        if graph {
            (*self.state).part = Some(FileRange {
                offset: part_base,
                bytes,
            });
        }
        (*self.state).segment = Some(source);
        self.start_read(FileRange {
            offset: part_base,
            bytes: if graph { bytes } else { 4096 },
        })
    }
    unsafe fn start_read(&mut self, source: FileRange) -> Result<()> {
        let state = &mut *self.state;
        if state.read_live || self.step.is_some() || source.bytes == 0 {
            return Err(Error::State);
        }
        let first = source.offset & !511;
        let leading = (source.offset - first) as usize;
        let total = source
            .bytes
            .checked_add(leading as u64)
            .and_then(|n| n.checked_add(511))
            .map(|n| n & !511)
            .filter(|n| *n <= isize::MAX as u64)
            .ok_or(Error::Capacity)?;
        let logical = usize::try_from(source.bytes).map_err(|_| Error::Capacity)?;
        let buffer = RamBuffer::allocate(4, total, 4096).map_err(|_| Error::Capacity)?;
        let id = state.next;
        state.next = state.next.checked_add(1).ok_or(Error::Capacity)?;
        self.read
            .write(unsafe { one_read(buffer, leading, logical, total, id) });
        state.read_live = true;
        let current = &mut *self.read;
        let held = current
            .buffer
            .as_ref()
            .ok_or(Error::State)?
            .lease()
            .map_err(|_| Error::State)?;
        let plan = objects::with_memory(|m| {
            m.copy_range(state.source_pin.as_ref().unwrap(), held, first, 0, total)
        })
        .map_err(|_| Error::Invalid)?;
        current.plan.write(plan);
        let plan: &'static Move = &*current.plan.as_ptr();
        self.step = Some(Step::new(
            id,
            &[Node {
                device: 0,
                op: Op::Move { plan },
                after: &[],
            }],
            &[],
        )?);
        Ok(())
    }
    /// One bounded original disk/Step action per existing owner pass. Only the
    /// exact complete nonempty Step grants CPU parsing; timeout retains every
    /// accepted DMA owner and is never a reset, placement commit or Ready proof.
    pub fn poll(&mut self, now: u64) -> Result<bool> {
        let state = unsafe { &mut *self.state };
        if let Some(e) = state.failed {
            return Err(e);
        }
        if state.phase == Phase::Done || state.phase == Phase::Taken {
            return Ok(true);
        }
        if now.saturating_sub(state.started) > 10_000_000_000 {
            state.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let result = unsafe { self.advance() };
        if let Err(e) = result {
            unsafe { (*self.state).failed = Some(e) };
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        result
    }
    unsafe fn advance(&mut self) -> Result<bool> {
        let state = &mut *self.state;
        let step = self.step.as_mut().ok_or(Error::State)?;
        let disk = state.disk.as_mut().ok_or(Error::State)?.lane(0)?;
        if let Some(completion) = disk.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [disk])?;
            return Ok(false);
        }
        let current = &*self.read;
        let plan = current.plan.assume_init_ref();
        let node = step.drained_node(0)?;
        if step.id() != current.step
            || !step.batch().is_empty()
            || node.device != 0
            || !matches!(node.op,Op::Move{plan:p}if ptr::eq(p,plan))
        {
            return Err(Error::Stale);
        }
        staged(current)?;
        let buffer = current.buffer.as_ref().ok_or(Error::State)?;
        let bytes: &'static [u8] =
            core::slice::from_raw_parts(buffer.pointer().add(current.leading), current.logical);
        self.step = None; // release the exact Move borrow before moving its backing holder.
        let read = ptr::read(self.read);
        state.read_live = false;
        match state.phase {
            Phase::Header => {
                let capacity = objects::with_memory(|m| m.get(state.source_id.unwrap()))
                    .map_err(|_| Error::Stale)?
                    .bytes;
                state.header_buffer = read.buffer;
                if let Some(part) = state.part {
                    if read.logical != part.bytes as usize {
                        return Err(Error::Invalid);
                    }
                    let directory =
                        crate::image::Directory::parse(bytes).map_err(|_| Error::Invalid)?;
                    self.factory.graph_layout(&directory)?;
                    state.graph = Some(directory);
                    state.phase = Phase::Done;
                    return Ok(true);
                }
                let header = NativeHeader::parse(bytes, capacity).map_err(|_| Error::Invalid)?;
                let directory = header.directory();
                state.header = Some(header);
                state.phase = Phase::Directory;
                self.start_read(directory)?;
                Ok(false)
            }
            Phase::Directory => {
                // `bytes` points into this buffer: bind from it before the
                // buffer moves into the retained owner.
                let directory = state
                    .header
                    .unwrap()
                    .bind(bytes)
                    .map_err(|_| Error::Invalid)?;
                self.factory.native_layout(&directory)?;
                state.directory_buffer = read.buffer;
                state.directory = Some(directory);
                state.phase = Phase::Done;
                Ok(true)
            }
            _ => Err(Error::State),
        }
    }
    /// Metadata only after both original read Steps. No Instance/Ready flag,
    /// weight/code bytes, mapped tensors or device completion is manufactured.
    pub fn directory(&self) -> Result<NativeDirectory<'static>> {
        let state = unsafe { &*self.state };
        if state.failed.is_some() || !matches!(state.phase, Phase::Done | Phase::Taken) {
            return Err(Error::State);
        }
        state.directory.ok_or(Error::State)
    }

    /// Resume the original Image's Step namespace after a later placement
    /// ticket. Its returned reader supplies Body's next_step, not the common
    /// pipeline's cursor. Refused RAM wakes may have advanced the ticket while
    /// this Image stayed evicted; no completed/pending Step is renumbered.
    pub(crate) fn resume_steps(&mut self, first: u64) -> Result<u64> {
        if first == 0 || first.checked_add(2).is_none() {
            return Err(Error::Capacity);
        }
        let state = unsafe { &mut *self.state };
        if state.failed.is_some()
            || state.read_live
            || self.step.is_some()
            || !matches!(state.phase, Phase::Done | Phase::Taken)
        {
            return Err(Error::State);
        }
        state.next = state.next.max(first);
        Ok(state.next)
    }
    /// Return the original fenced Body reader for a later activation. Retain the
    /// exact header/source pin and logical Instance; never reopen the device.
    pub(crate) fn return_parts(
        &mut self,
        parts: Parts,
    ) -> core::result::Result<(), (Error, Parts)> {
        let state = unsafe { &mut *self.state };
        if state.phase != Phase::Taken
            || state.disk.is_some()
            || state.instance != Some(parts.instance)
            || match parts.directory {
                ParsedParts::Native(_, d) => state
                    .directory
                    .is_none_or(|own| own.metadata().key != d.metadata().key),
                ParsedParts::Graph(d) => state
                    .graph
                    .as_ref()
                    .is_none_or(|own| own.description().key != d.description().key),
            }
        {
            return Err((Error::State, parts));
        }
        state.disk = Some(parts.disk);
        state.next = parts.next_step;
        state.phase = Phase::Done;
        Ok(())
    }
    /// Pressure returned the original drained Body reader and removed every
    /// typed model view. A later activation constructs a fresh private frame.
    pub(crate) unsafe fn retire_graph_context(&mut self) -> Result<()> {
        let state = &mut *self.state;
        if state.phase != Phase::Done || state.graph.is_none() {
            return Err(Error::State);
        }
        if let Some(model) = state.graph_model.take() {
            // The model returned its idle transport and every stage/view has
            // retired; run concrete destructors before releasing its frame.
            core::ptr::drop_in_place(
                model as *const dyn crate::model::Model<'static>
                    as *mut dyn crate::model::Model<'static>,
            );
        }
        retirement::buffer(&mut state.graph_storage)
    }
    /// Which check of the disk below this activation quarantined it, as
    /// `(device site, its class, the queue's site)`. A poll error names only
    /// "quarantined"; the device and then the queue know why.
    pub fn progress(&self) -> (u64, usize) {
        match unsafe { (*self.state).disk.as_ref() } {
            Some(disk) => disk.progress(),
            None => (0, 0),
        }
    }
    pub fn refusal(&self) -> (u8, u8, u8) {
        match unsafe { (*self.state).disk.as_ref() } {
            Some(disk) => disk.refusal(),
            None => (0, 0, 0),
        }
    }
    /// Current metadata action for a failure diagnostic, not a readiness flag.
    pub fn phase(&self) -> &'static str {
        match unsafe { (*self.state).phase } {
            Phase::Header => "header",
            Phase::Directory => "directory",
            Phase::Done => "admitted",
            Phase::Taken => "body_handoff",
        }
    }
    /// Same admitted header, retained for exact source ranges and footprints.
    pub fn header(&self) -> Result<NativeHeader> {
        self.directory()?;
        unsafe { (*self.state).header.ok_or(Error::State) }
    }
    /// The graph Image this activation admitted, when it admitted one.
    ///
    /// `None` is a native Image, which is the whole discriminator: the two
    /// containers have different directories and a boot asks which it has
    /// rather than re-parsing a header.
    pub fn graph(&self) -> Option<&crate::image::Directory<'static>> {
        let state = unsafe { &*self.state };
        if state.failed.is_some() || !matches!(state.phase, Phase::Done | Phase::Taken) {
            return None;
        }
        state.graph.as_ref()
    }
    /// Logical Instance associated by the caller, never registered by Image.
    pub fn instance(&self) -> Option<u64> {
        unsafe { (*self.state).instance }
    }

    /// Bytes of this admitted graph part; the planner retains the same source.
    pub fn graph_bytes(&self) -> Result<u64> {
        self.graph().ok_or(Error::State)?;
        unsafe { (*self.state).part.map(|p| p.bytes).ok_or(Error::State) }
    }

    /// Prepare the graph model in one charged retained frame. The caller uses
    /// its admitted facts; this allocates no registry entry and initializes no
    /// tokenizer. A refused context retains its original buffer for recovery.
    pub fn graph_model(&mut self) -> Result<&'static dyn crate::model::Model<'static>> {
        self.graph().ok_or(Error::State)?;
        let state = unsafe { &mut *self.state };
        if let Some(model) = state.graph_model {
            return Ok(model);
        }
        let directory = state.graph.as_ref().ok_or(Error::State)?;
        let layout = self.factory.graph_layout(directory)?;
        let storage =
            unsafe { RamBuffer::allocate(4, layout.size() as u64, layout.align() as u64) }
                .map_err(|_| Error::Capacity)?;
        let base = storage.pointer();
        state.graph_storage = Some(storage);
        let model = unsafe {
            self.factory.bind_graph(
                directory,
                core::slice::from_raw_parts_mut(base, layout.size()),
            )
        };
        match model {
            Ok(model) => {
                state.graph_model = Some(model);
                Ok(model)
            }
            Err(error) => {
                state.failed = Some(error);
                Err(error)
            }
        }
    }

    /// Transfer the same admitted graph reader after the caller registers its
    /// Instance. Context, source and mappings remain in their original owners.
    pub fn take_graph(&mut self, instance: u64) -> Result<crate::image::activation::Parts> {
        let model = self.graph_model()?;
        let state = unsafe { &mut *self.state };
        if state.phase != Phase::Done || self.step.is_some() || instance == 0 {
            return Err(Error::State);
        }
        if state.instance.is_some_and(|id| id != instance) {
            return Err(Error::Stale);
        }
        let segment = state.segment.ok_or(Error::State)?;
        let disk_object = state.source_id.ok_or(Error::State)?;
        let source: &'static Lease =
            unsafe { (&*self.state).source_pin.as_ref().ok_or(Error::State)? };
        if state.disk.is_none() {
            return Err(Error::State);
        }
        let directory = state.graph.ok_or(Error::State)?;
        let disk = state.disk.take().unwrap();
        state.instance = Some(instance);
        state.phase = Phase::Taken;
        let part = state.part.ok_or(Error::State)?;
        Ok(Parts {
            disk,
            source,
            directory: ParsedParts::Graph(directory),
            graph: Some(GraphHandoff {
                segment,
                disk_object,
                part,
                model,
            }),
            next_step: state.next,
            instance,
        })
    }

    /// Transfer the original native reader for this same caller-owned Instance.
    /// A reactivation reuses its old identity and performs no text work.
    pub fn take_parts(&mut self, instance: u64) -> Result<Parts> {
        self.directory()?;
        let state = unsafe { &mut *self.state };
        if state.phase != Phase::Done || self.step.is_some() || instance == 0 {
            return Err(Error::State);
        }
        if state.instance.is_some_and(|id| id != instance) {
            return Err(Error::Stale);
        }
        let header = state.header.ok_or(Error::State)?;
        let directory = state.directory.ok_or(Error::State)?;
        let source: &'static Lease =
            unsafe { (&*self.state).source_pin.as_ref().ok_or(Error::State)? };
        let disk = state.disk.take().ok_or(Error::State)?;
        state.instance = Some(instance);
        state.phase = Phase::Taken;
        Ok(Parts {
            disk,
            source,
            directory: ParsedParts::Native(header, directory),
            graph: None,
            next_step: state.next,
            instance,
        })
    }

    /// Canonical charged metadata identity, for accounting only.
    pub fn metadata_object(&self) -> ObjectId {
        self.metadata.object()
    }
}

/// Original logical parts loaded through this SAME retained reader and Step.
pub(crate) mod body;

/// RAM-tier parts mapped for the GPU in place.
pub mod residency;

/// Real mapped tensor upload on the original GPU transport.
pub mod upload;

/// Original module relocation and actual code-upload fence.
pub mod code;

/// Actual entry templates and initialized shader-local backing.
pub mod resources;

/// Fenced coherent command storage and same-Instance native binding.
pub(crate) mod acceptance;

pub(crate) mod registration;

pub(crate) mod retirement;
pub(crate) mod timing;
#[cfg(test)]
impl Activation {
    /// A framed activation that has read its Image and names Instance
    /// `instance`, for the engine owner's park and wake tests.
    pub(crate) unsafe fn done_fixture(&self, instance: u64) {
        (*self.state).instance = Some(instance);
        (*self.state).phase = Phase::Done;
    }
}

#[cfg(test)]
pub(crate) mod joined_acceptance_tests;
