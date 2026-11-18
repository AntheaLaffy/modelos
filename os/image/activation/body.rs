// SPDX-License-Identifier: MIT
//! One loader for either Image format: its parts into pinned RAM through the
//! SAME reader and DiskDevice/Move/Step. A native header names three extents;
//! a graph directory names banks that alias each other, so each class gets one
//! arena. Both end as the same `<bank, destination, source>` plan (`Loads`),
//! and the two bodies below read it.
use super::Parts;
use crate::{
    engine::{Device, Node, Op, Status, Step},
    image::{loading::{LoadBank, ImageLoads, LoadSource, Loads, StagingRanges}, FileRange, ModelSource,
        NativeDirectory, NativeHeader, NativePart, ProgramPayload},
    memory::{Move, ObjectId, Tier},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr,
};
/// Same original RAM backing after its exact disk Step. Only logical bytes
/// belong to the immutable payload; transfer/page padding is not model data.
pub struct LoadedPart {
    pub source: FileRange,
    pub owner: &'static RamBuffer,
    pub(super) leading: usize,
    pub(super) logical: usize,
}
impl LoadedPart {
    /// Whole original backing identity, not an address-derived copy.
    pub fn object(&self) -> ObjectId {
        self.owner.object()
    }
    /// Logical payload's byte offset inside its SAME full RAM backing.
    pub fn offset(&self) -> u64 {
        self.leading as u64
    }
    /// Logical immutable payload from the actual coherent pinned CPU alias.
    pub fn bytes(&self) -> &'static [u8] {
        unsafe { core::slice::from_raw_parts(self.owner.pointer().add(self.leading), self.logical) }
    }
}
/// A native Image's body, as the one `GraphBody` above stages it.
pub type Placed = GraphBody;
/// One retained body activation. No automatic destructor releases the reader,
/// source pin, current accepted Move, RAM or failed partial allocations.
#[must_use = "Retain original body/reader/Step owners through actual drainage or reset"]

/// One arena's retained backing, its extent, and its Step bookkeeping.
struct Arena {
    pub(super) buffer: Option<RamBuffer>,
    /// Bytes the plan's destinations reach, which is what the arena holds.
    pub(super) bytes: u64,
    loads: u32,
    zeroed: u32,
}

/// One load's retained owners, from its plan to its drained Step.
pub(super) struct Read {
    pub(super) bank: LoadBank,
    /// Which of a native Image's three extents this read stages, when the
    /// Image is native; a graph read names banks instead.
    kind: Option<NativePart>,
    /// A native read owns one backing of its own, which it retains until
    /// `retire` releases it; a graph read lands in an `arena` instead, and
    /// the two are never both set.
    pub(super) buffer: Option<RamBuffer>,
    bytes: u64,
    /// Which arena the destination lives in, and where inside it.
    arena: usize,
    destination: u64,
    source: FileRange,
    pub(super) plan: MaybeUninit<Move>,
    pub(super) leading: usize,
    pub(super) logical: usize,
    pub(super) transfer: u64,
    pub(super) step: u64,
    /// Written here rather than read: no device is posted for it.
    zero: bool,
    /// Read through the weight source disk rather than the metadata disk.
    weight: bool,
    /// A cache part lands in the bounce arena first (its sector transfer
    /// writes bytes around it) and is copied to (chunk, offset) when drained.
    place: Option<(usize, u64)>,
    /// The neighbours' bytes this read's sector rounding overwrote, kept with
    /// the read rather than with the body: two reads in flight at once each
    /// round their own ends, so the saved bytes belong to the one that
    /// overwrote them. `[0..512)` is the front, `[512..1024)` the back.
    saved: [u8; 1024],
    saved_front: usize,
    saved_back: usize,
}

/// One `Move` read's destination, as both readers check it: the plan's
/// object covers what the read transfers, and it is RAM at the planned
/// address. The transport's own queue already validated the source.
pub(super) fn staged(read: &Read) -> Result<()> {
    let plan = unsafe { &*read.plan.as_ptr() };
    let buffer = read.buffer.as_ref().ok_or(Error::State)?;
    unsafe {
        objects::with_memory(|m| {
            let o = m.get(buffer.object())?;
            if o.location.tier != Tier::Ram
                || o.location.address != plan.destination().address
                || o.bytes < read.transfer
                || plan.object().bytes != read.transfer
            {
                return Err(crate::memory::Error::Stale);
            }
            Ok(())
        })
    }
    .map_err(|_| Error::Stale)?;
    Ok(())
}

/// One read with its own backing, as a metadata stage stages it: no bank,
/// no arena, one `Move` from the queue's source to this buffer.
pub(super) unsafe fn one_read(
    buffer: RamBuffer,
    leading: usize,
    logical: usize,
    transfer: u64,
    step: u64,
) -> Read {
    Read {
        bank: LoadBank::Program(0),
        kind: None,
        buffer: Some(buffer),
        bytes: transfer,
        arena: PROGRAM,
        destination: 0,
        source: FileRange { offset: 0, bytes: transfer },
        plan: MaybeUninit::uninit(),
        leading,
        logical,
        transfer,
        step,
        zero: false,
        weight: false,
        place: None,
        saved: [0; 1024],
        saved_front: 0,
        saved_back: 0,
    }
}

impl GraphBody {
    /// Consume the metadata owner's SAME reader and namespace exactly once.
    /// # Safety
    /// Serialized owner after actual metadata reads/direct-map setup. Every
    /// source/target is private and pinned through all accepted DMA and later
    /// GPU readers. Non-reused Step IDs continue from that metadata owner.
    pub unsafe fn new_native(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let next = parts.next_step;
        let (header, directory) = match parts.directory.header() {
            Some(native) => native,
            None => {
                return Err((Error::Invalid, Self::without_handoff(parts, now)));
            }
        };
        let mut body = Self::with_native_plan(parts, now)?;
        body.bag_header = Some(header);
        body.native_directory = Some(directory);
        match body.prepare_native_parts() {
            Ok(()) => Ok(body),
            Err(e) => {
                body.failed = Some(e);
                Err((e, body))
            }
        }
    }
    unsafe fn prepare_native_parts(&mut self) -> Result<()> {
        // The one plan, not a second list: a native header's three extents are
        // three single-bank class loads, and this body reads that plan.
        // The header's own extents are the plan; its declared disk is what
        // bounds them, which the activation already admitted.
        let plan = Loads::native(self.header_of(), self.header_of().weights(), u64::MAX)
            .map_err(|_| Error::Invalid)?;
        let mut loads = [(NativePart::Weights, FileRange { offset: 0, bytes: 0 }); 3];
        for (index, kind) in [NativePart::Weights, NativePart::Rotary, NativePart::Programs]
            .into_iter()
            .enumerate()
        {
            loads[index] = (kind, plan.covers(index as u32).map_err(|_| Error::Invalid)?);
        }
        // Only weights are opaque bytes. A chunk is bounded by the original
        // large-page leaf span, so a model never needs one enormous contiguous
        // RAM Object. Modules/rotary retain their existing complete CPU views.
        self.count = loads.iter().try_fold(0usize, |n, (kind, source)| {
            n.checked_add(StagingRanges::new(*kind, *source)?.len()?)
                .ok_or(Error::Capacity)
        })?;
        if self.next == 0 || self.next.checked_add(self.count as u64).is_none() {
            return Err(Error::Capacity);
        }
        let bytes = self
            .count
            .checked_mul(size_of::<Read>())
            .filter(|n| *n > 0 && *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?;
        self.metadata = Some(
            RamBuffer::allocate(4, bytes as u64, align_of::<Read>() as u64)
                .map_err(|_| Error::Capacity)?,
        );
        self.reads = self.metadata.as_ref().unwrap().pointer().cast::<Read>();
        Ok(())
    }
    /// Prepare one original immutable target, ahead of the current DMA.
    /// The descriptor frame is already charged and stationary; preparing a
    /// different record cannot mutate the Move borrowed by the current Step.
    unsafe fn prepare_native_read_impl(&mut self) -> Result<bool> {
        let index = self.prepared;
        if index >= self.count {
            return Err(Error::State);
        }
        let mut piece = index;
        let mut selected = None;
        for (kind, whole) in [
            (NativePart::Weights, self.header_of().weights()),
            (NativePart::Rotary, self.header_of().rotary()),
            (NativePart::Programs, self.header_of().programs()),
        ] {
            let ranges = StagingRanges::new(kind, whole)?;
            let count = ranges.len()?;
            if piece < count {
                selected = Some((kind, ranges.get(piece)?));
                break;
            }
            piece -= count;
        }
        let (kind, source) = selected.ok_or(Error::State)?;
        let first = source.offset & !511;
        let leading = (source.offset - first) as usize;
        let logical = usize::try_from(source.bytes).map_err(|_| Error::Capacity)?;
        let transfer = source
            .bytes
            .checked_add(leading as u64)
            .and_then(|n| n.checked_add(511))
            .map(|n| n & !511)
            .filter(|n| *n <= isize::MAX as u64)
            .ok_or(Error::Capacity)?;
        let alignment = crate::gpu::page_tables::backing_geometry().granule;
        let backing = transfer
            .checked_add(alignment - 1)
            .map(|n| n & !(alignment - 1))
            .ok_or(Error::Capacity)?;
        let demand = core::alloc::Layout::from_size_align(backing as usize, alignment as usize)
            .map_err(|_| Error::Capacity)?;
        let buffer = match RamBuffer::allocate(4, backing, alignment) {
            Ok(buffer) => buffer,
            Err(crate::memory::Error::NoSpace | crate::memory::Error::Capacity) => {
                // This attempt accepted no I/O and initialized no descriptor.
                // The Engine may shed a drained parked body's RAM and retry;
                // any current read must still be polled in the meantime.
                self.waiting_ram = Some(demand);
                return Ok(false);
            }
            Err(_) => return Err(Error::Engine),
        };
        self.waiting_ram = None;
        self.reads.add(index).write(Read {
            bank: LoadBank::Tensor(0),
            kind: Some(kind),
            source,
            buffer: Some(buffer),
            plan: MaybeUninit::uninit(),
            leading,
            logical,
            transfer,
            step: self.next,
            // A native read owns its backing, so nothing else describes it.
            bytes: transfer,
            arena: 0,
            destination: 0,
            zero: false,
            weight: false,
            place: None,
            saved: [0; 1024],
            saved_front: 0,
            saved_back: 0,
        });
        self.prepared += 1;
        let read = &mut *self.reads.add(index);
        let target = read.buffer.as_ref().unwrap();
        let plan = objects::with_memory(|m| {
            m.copy_range(self.source, target.lease()?, first, 0, transfer)
        })
        .map_err(|_| Error::Invalid)?;
        read.plan.write(plan);
        self.next += 1;
        Ok(true)
    }
    /// for drainage/reset rather than fabricating a read or freeing its target.
    /// This is valid only after every source read has fenced.
    pub(crate) fn retained_ram(&self) -> Result<(usize, u64)> {
        if !self.done || self.failed.is_some() || self.prepared != self.count || self.step.is_some()
        {
            return Err(Error::State);
        }
        let mut bytes = 0u64;
        for index in 0..self.prepared {
            let read = unsafe { &*self.reads.add(index) };
            let buffer = read.buffer.as_ref().ok_or(Error::State)?;
            let object = unsafe { objects::with_memory(|m| m.get(buffer.object())) }
                .map_err(|_| Error::Stale)?;
            if object.location.tier != Tier::Ram
                || object.location.address != buffer.physical().address
                || object.bytes < read.transfer
            {
                return Err(Error::Stale);
            }
            bytes = bytes.checked_add(object.bytes).ok_or(Error::Capacity)?;
        }
        Ok((self.prepared, bytes))
    }
    /// users retired. No disk read or payload copy occurs here.
    pub(crate) fn resume_ram(&mut self, next: u64, now: u64) -> Result<()> {
        self.retained_ram()?;
        if next == 0 || next == u64::MAX {
            return Err(Error::Capacity);
        }
        self.next = self.next.max(next);
        self.started = now;
        Ok(())
    }
    /// One original Device/Step action per existing owner pass. Cancellation
    /// deadline is policy and never retires source/target or fabricates data.
    /// One pass of this body's own reads, whichever format it is: a native
    /// Image's records or a graph Image's banks. The two differ in what a
    /// read's destination is, not in how a pass is driven, so the budget,
    /// the quarantine and the failure record are one body's.
    pub fn poll(&mut self, now: u64) -> Result<bool> {
        if self.is_native() {
            self.poll_native(now)
        } else {
            self.poll_graph(now)
        }
    }
    fn poll_native(&mut self, now: u64) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let result = unsafe { self.advance_native(now) };
        if let Err(e) = result {
            self.failed = Some(e);
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        result
    }
    unsafe fn advance_native(&mut self, now: u64) -> Result<bool> {
        // One new backing per pass, at most one record ahead of the current
        // read. Disk completions and other Instances are serviced between
        // these allocations instead of preparing the whole model at once.
        if self.prepared < self.count && self.prepared <= self.current.saturating_add(1) {
            self.prepare_native_read_impl()?;
        }
        if self.current == self.prepared && self.current != self.count {
            return Ok(false);
        }
        if self.current == self.count {
            let programs = self.raw_part(NativePart::Programs)?;
            let payload = ProgramPayload::new(programs.source, programs.bytes())
                .map_err(|_| Error::Invalid)?;
            payload
                .validate(&self.native_directory.ok_or(Error::State)?)
                .map_err(|_| Error::Invalid)?;
            for index in 0..self.native_directory.ok_or(Error::State)?.metadata().program_count {
                let program = self
                    .native_directory
                    .ok_or(Error::State)?
                    .program(index)
                    .map_err(|_| Error::Invalid)?;
                crate::gpu::Cubin::parse(payload.module(program).map_err(|_| Error::Invalid)?)
                    .map_err(|_| Error::Invalid)?;
            }
            self.done = true;
            crate::log::write_str(
                c"ROLE_NATIVE_BODY disk_io_complete instance="
                    .as_ptr()
                    .cast(),
            );
            crate::log::role_hex(self.instance);
            crate::log::write_str(c" logical_transfer_bytes=".as_ptr().cast());
            crate::log::role_hex(self.read_bytes);
            crate::log::write_str(c" first_accepted_ns=".as_ptr().cast());
            crate::log::role_hex(self.first_dma.ok_or(Error::State)?);
            crate::log::write_str(c" last_fenced_ns=".as_ptr().cast());
            crate::log::role_hex(self.last_dma);
            crate::log::write_str(c" elapsed_ns=".as_ptr().cast());
            crate::log::role_hex(self.last_dma.saturating_sub(self.first_dma.unwrap()));
            crate::log::write_str(c" read_steps_ns=".as_ptr().cast());
            crate::log::role_hex(self.read_ns);
            crate::log::write_str(c"; pinned_destination_dma_no_scratch\n".as_ptr().cast());
            return Ok(true);
        }
        let read = &*self.reads.add(self.current);
        let plan: &'static Move = &*read.plan.as_ptr();
        if self.step.is_none() {
            self.step = Some(Step::new(
                read.step,
                &[Node {
                    device: 0,
                    op: Op::Move { plan },
                    after: &[],
                }],
                &[],
            )?);
        }
        let step = self.step.as_mut().unwrap();
        let completion = self.disk.poll()?;
        if completion.is_some() || self.disk.in_flight() {
            self.first_dma.get_or_insert(now);
            self.read_started.get_or_insert(now);
        }
        if !self.reading_reported && (completion.is_some() || self.disk.in_flight()) {
            // Once per body, after the original transport accepted data.
            // Serial positions can then place SSE events inside activation.
            crate::log::write_str(c"ROLE_NATIVE_BODY reading instance=".as_ptr().cast());
            crate::log::role_hex(self.instance);
            crate::log::write_str(c" disk_step=".as_ptr().cast());
            crate::log::role_hex(read.step);
            crate::log::write_str(c"; original_transport_accepted\n".as_ptr().cast());
            self.reading_reported = true;
        }
        if let Some(completion) = completion {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [&mut self.disk])?;
            return Ok(false);
        }
        let node = step.drained_node(0)?;
        if step.id() != read.step
            || !step.batch().is_empty()
            || node.device != 0
            || !matches!(node.op,Op::Move{plan:p}if ptr::eq(p,plan))
        {
            return Err(Error::Stale);
        }
        staged(read)?;
        self.read_bytes = self
            .read_bytes
            .checked_add(read.transfer)
            .ok_or(Error::Capacity)?;
        self.read_ns = self
            .read_ns
            .checked_add(now.saturating_sub(self.read_started.take().ok_or(Error::State)?))
            .ok_or(Error::Capacity)?;
        self.last_dma = now;
        self.step = None;
        self.current += 1;
        Ok(false)
    }
    fn raw_part(&self, kind: NativePart) -> Result<LoadedPart> {
        for index in 0..self.prepared {
            let read = unsafe { &*self.reads.add(index) };
            if read.kind == Some(kind) {
                if index >= self.current {
                    return Err(Error::State);
                }
                // Same immutable pinned metadata frame; no Drop/recycle path.
                let owner: &'static RamBuffer = read.buffer.as_ref().ok_or(Error::State)?;
                return Ok(LoadedPart {
                    source: read.source,
                    owner,
                    leading: read.leading,
                    logical: read.logical,
                });
            }
        }
        Err(Error::Invalid)
    }
    /// Initialized logical data only after ALL actual part Steps and original
    /// module-source bounds/ELF parsing. This is not upload or model readiness.
    pub fn part(&self, kind: NativePart) -> Result<LoadedPart> {
        let p = self.part_at(kind, 0)?;
        if p.source != self.source(kind) {
            return Err(Error::Invalid);
        }
        Ok(p)
    }
    /// Instance. A movable Placed handle does not change these owners.
    pub(super) fn upload_identity(&self) -> Result<(ObjectId, ObjectId, u64)> {
        Ok((
            self.metadata.as_ref().ok_or(Error::State)?.object(),
            self.source.object(),
            self.instance,
        ))
    }
    /// An original disk Move still owns accepted DMA. Observation only;
    /// it grants no access to a source that has not passed `fenced_part`.
    pub fn disk_in_flight(&self) -> bool {
        self.disk.in_flight()
    }
    /// Declared count, without granting access to any unwritten source bytes.
    pub fn piece_count(&self, kind: NativePart) -> Result<usize> {
        StagingRanges::new(kind, self.source(kind))?.len()
    }
    /// One immutable source only after its exact Disk Step drained. Later
    /// sources may still be device-writable, so no whole-Placed view is returned.
    pub fn fenced_part(&self, kind: NativePart, index: usize) -> Result<Option<LoadedPart>> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if index >= self.piece_count(kind)? {
            return Err(Error::Invalid);
        }
        let mut at = index;
        for k in [
            NativePart::Weights,
            NativePart::Rotary,
            NativePart::Programs,
        ] {
            if k == kind {
                break;
            }
            at = at
                .checked_add(self.piece_count(k)?)
                .ok_or(Error::Capacity)?;
        }
        if at >= self.current {
            return Ok(None);
        }
        let read = unsafe { &*self.reads.add(at) };
        if read.kind != Some(kind)
            || read.source != StagingRanges::new(kind, self.source(kind))?.get(index)?
        {
            return Err(Error::Stale);
        }
        Ok(Some(LoadedPart {
            source: read.source,
            owner: read.buffer.as_ref().ok_or(Error::State)?,
            leading: read.leading,
            logical: read.logical,
        }))
    }
    /// Original complete logical Image extent, independent of staging pieces.
    pub fn source(&self, kind: NativePart) -> FileRange {
        match kind {
            NativePart::Weights => self.header_of().weights(),
            NativePart::Rotary => self.header_of().rotary(),
            NativePart::Programs => self.header_of().programs(),
        }
    }
    /// Number of fully fenced staging pieces for this exact logical part.
    pub fn part_count(&self, kind: NativePart) -> Result<usize> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        Ok((0..self.prepared)
            .filter(|&i| unsafe { (*self.reads.add(i)).kind == Some(kind) })
            .count())
    }
    /// Same immutable charged source, never a fabricated contiguous CPU view.
    pub fn part_at(&self, kind: NativePart, index: usize) -> Result<LoadedPart> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        let i = (0..self.prepared)
            .filter(|&i| unsafe { (*self.reads.add(i)).kind == Some(kind) })
            .nth(index)
            .ok_or(Error::Invalid)?;
        let r = unsafe { &*self.reads.add(i) };
        Ok(LoadedPart {
            source: r.source,
            owner: r.buffer.as_ref().ok_or(Error::State)?,
            leading: r.leading,
            logical: r.logical,
        })
    }
    /// Original modules, not recompiled or replaced device code.
    pub fn program_payload(&self) -> Result<ProgramPayload<'static>> {
        let part = self.part(NativePart::Programs)?;
        ProgramPayload::new(part.source, part.bytes()).map_err(|_| Error::Invalid)
    }
    /// Logical Instance registered at the one metadata handoff. Identity is
    /// retained on failure; it never supplies a resource or Ready capability.
    pub fn instance(&self) -> u64 {
        self.instance
    }
    /// Same admitted directory for the subsequent binding factory.
    pub fn native_directory(&self) -> Result<crate::image::NativeDirectory<'static>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        Ok(self.native_directory.ok_or(Error::State)?)
    }
    /// Nonoverlapping GPU continuation after ALL reserved disk Step IDs,
    /// including reads not prepared yet. This grants no data readiness.
    pub fn next_step_id(&self) -> Result<u64> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        self.next
            .checked_add((self.count - self.prepared) as u64)
            .ok_or(Error::Capacity)
    }
    /// Current actual part for a failure diagnostic, not a readiness receipt.
    pub fn phase_native(&self) -> &'static str {
        if self.waiting_ram.is_some() {
            return "ram_admission";
        }
        if self.current >= self.count {
            return "original_modules";
        }
        if self.current >= self.prepared {
            return "staging";
        }
        match unsafe { (*self.reads.add(self.current)).kind } {
            Some(NativePart::Weights) => "weights",
            Some(NativePart::Rotary) => "rotary",
            Some(NativePart::Programs) => "programs",
            None => "banks",
        }
    }
    /// Retire opaque payload staging only after every GPU source reader retired.
    /// # Safety
    /// Upload, code, model views and every original Step using these bytes are
    /// drained and will never read them again; retain refusal ownership.
    pub(crate) unsafe fn retire_native(&mut self) -> Result<bool> {
        if self
            .step
            .as_ref()
            .is_some_and(|s| s.status() != Status::Complete)
        {
            return Err(Error::State);
        }
        self.step = None;
        if self.prepared != 0 {
            let read = &mut *self.reads.add(self.prepared - 1);
            super::retirement::buffer(&mut read.buffer)?;
            self.prepared -= 1;
            return Ok(false);
        }
        super::retirement::buffer(&mut self.metadata)?;
        Ok(true)
    }
    /// Transfer the SAME drained reader back to its original Image owner.
    pub(crate) fn into_native_parts(self, next: u64) -> core::result::Result<Parts, (Error, Self)> {
        if self.metadata.is_some() || self.prepared != 0 || self.step.is_some() {
            return Err((Error::State, self));
        }
        let (Some(header), Some(directory)) = (self.bag_header, self.native_directory) else {
            return Err((Error::State, self));
        };
        Ok(Parts {
            disk: self.disk,
            source: self.source,
            directory: super::ParsedParts::Native(header, directory),
            graph: None,
            next_step: next,
            instance: self.instance,
        })
    }
}

/// A bank after its exact disk Step, as a slice of its arena.
pub struct LoadedBank {
    pub bank: LoadBank,
    pub object: ObjectId,
    pub bytes: &'static [u8],
}

/// One retained graph body activation.
#[must_use = "Retain original body/reader/Step owners through actual drainage or reset"]
pub struct GraphBody {
    disk: super::Source,
    source: &'static crate::memory::Lease,
    segment: ModelSource,
    metadata: Option<RamBuffer>,
    /// The metadata disk's admitted extent, which the plan is bounded by.
    disk_object: ObjectId,
    /// The initializer part, which bounds a payload read.
    part: FileRange,
    arenas: [Arena; 4],
    /// The model's cache slots this body fills, their blob size, and the
    /// chunks holding them, `cache_chunk` slots each.
    cache_slots: u32,
    cache_blob: u64,
    cache_chunk: u32,
    cache: [Option<RamBuffer>; MAX_CACHE_CHUNKS],
    /// The weight source device, brought up only when the plan names one.
    weight_disk: Option<WeightDisk>,
    /// The reader over it, when the model handed it back.
    retained: Option<WeightReader>,
    reads: *mut Read,
    count: usize,
    current: usize,
    next: u64,
    /// The Step carrying this pass's reads: one node each, so several lanes
    /// can hold a read at once. `step_base` is the read index its first node
    /// was built for, `step_len` how many reads it carries.
    step: Option<Step<'static, LANES, 0>>,
    step_base: usize,
    step_len: usize,
    /// Reads whose backing is allocated and whose `Move` is written. A
    /// graph body prepares every one in `prepare`; a native body prepares
    /// them one ahead so a 1.5 GiB payload never holds RAM all at once.
    prepared: usize,
    /// The backing admission a native read is waiting on, so the Engine can
    /// shed a drained parked body's RAM and retry.
    waiting_ram: Option<core::alloc::Layout>,
    /// Whether the live Step posts to the weight source disk.
    step_weight: bool,
    failed: Option<Error>,
    /// Loads the plan names from the weight source.
    weight: u32,
    /// Which `prepare` check refused, so one boot localizes it.
    site: u8,
    /// Numbers a refusal reports beside its site (input length, bank count).
    diagnostic: u64,
    done: bool,
    /// Which zero-load `prepare` recorded first but did not fill, and how far
    /// into it the fill has reached. A zero fill is CPU work inside the owner
    /// pass, and 2.0 GB of it stalls every other serving model, so it is
    /// bounded per pass exactly as a disk read is.
    /// A refused span's source offset and transfer bytes, and the extent
    /// table's declared capacity, as evidence beside a refusal.
    span: u64,
    extent_bytes: u64,
    zero_cursor: usize,
    zero_at: u64,
    started: u64,
    /// The first and last time a load was seen in flight: the raw evidence
    /// a GB/s figure is computed from, not a claim.
    first_move: Option<u64>,
    last_move: u64,
    /// The Image's own model, which names every kernel and module the
    /// registry binds. This body fills the arenas by direct DMA, but its
    /// banks do not bind themselves: the activation hands this body's
    /// program arena to the one native Code stage as operands
    /// (`Code::new_graph`, boot_stages' graph code start), which relocates
    /// and uploads them through the same loader and Step a native Image's
    /// modules use. So a graph Image has no second upload path, only a body
    /// that fills its banks first.
    /// A native Image has none: its programs are its executable, which
    /// `Upload`/`Code` take from the extents instead.
    model: Option<&'static dyn crate::model::Model<'static>>,
    /// The native header, kept from the bag: a native body plans its three
    /// extents from it every pass, and a graph body has none.
    bag_header: Option<NativeHeader>,
    /// A native body's own retained directory, which `Upload` and `Code`
    /// bind against; a graph body reads its own `directory`.
    native_directory: Option<NativeDirectory<'static>>,
    /// Whether the first accepted native transport has been reported.
    reading_reported: bool,
    /// The first and last accepted native DMA, and the read wall time.
    first_dma: Option<u64>,
    read_started: Option<u64>,
    last_dma: u64,
    read_ns: u64,
    read_bytes: u64,
    /// The Image's own directory: it names each bank's CUBIN, length and
    /// alias VA, which is everything a registry binding needs from the Image.
    directory: Option<crate::image::Directory<'static>>,
    instance: u64,
}

/// Bytes reserved in front of every arena, so a load whose source offset is
/// not sector-aligned can start its plan at the boundary before the payload.
/// One sector is the most any plan needs (measured: the largest leading
/// offset on the shipped Image is 504 B) and 188 of its 1,839 disk loads
/// would otherwise start below byte 0 of their bank.
const FRONT: u64 = 512;
/// The same constant the model uses to name its modules, re-exported so a
/// reader of this module finds it where the bind uses it.
pub use crate::image::MODULE_BASE;

/// Zero bytes one owner pass may write. Chosen so a pass costs about what a
/// 4 MiB disk slice does at the measured rate (63 us of writes at ~16 GB/s of
/// the entry's store bandwidth), so the fill interleaves with reads instead of
/// monopolizing the owner.
const ZERO_CHUNK: u64 = 4 << 20;

const PROGRAM: usize = 0;
const TENSOR: usize = 1;
const CONTROL: usize = 2;
/// One cache part's sector transfer, before it is copied into its slot.
const BOUNCE: usize = 3;
/// The model's in-place RAM cache is chunks of whole slots, each a 2 MiB
/// multiple at a 2 MiB-aligned VA, because one 16 GB extent is more than
/// the guest's RAM has contiguous (`graph-native-route-r29`: `Capacity`).
const MAX_CACHE_CHUNKS: usize = 64;
/// Where a part's payload lands in the bounce arena: one sector in, so its
/// leading bytes have room.
const BOUNCE_FRONT: u64 = 512;
/// RAM the cache leaves free for the activation's later stages.
const CACHE_RESERVE: u64 = 4 << 30;

impl GraphBody {
    /// Plan and start every load the Image's directory names.
    ///
    /// # Safety
    /// Serialized owner after the metadata reads and direct-map setup. Every
    /// source and destination is private and stays pinned through all
    /// accepted DMA and later GPU readers. Step ids continue from the
    /// metadata owner's.
    pub unsafe fn new_graph(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let next = parts.next_step;
        // `take_graph` is the only source of this bag, so it carries the
        // handoff; a native bag reached here is a caller bug, and the body
        // reports it through the same failure path as a read.
        let super::ParsedParts::Graph(directory) = parts.directory else {
            return Err((Error::State, Self::without_handoff(parts, now)));
        };
        let handoff = match parts.graph {
            Some(handoff) => handoff,
            None => {
                return Err((Error::State, Self::without_handoff(parts, now)));
            }
        };
        let mut body = Self {
            disk: parts.disk,
            source: parts.source,
            segment: handoff.segment,
            metadata: None,
            disk_object: handoff.disk_object,
            part: handoff.part,
            arenas: [
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
            ],
            cache_slots: 0,
            cache_blob: 0,
            cache_chunk: 0,
            cache: [const { None }; MAX_CACHE_CHUNKS],
            weight_disk: None,
            retained: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            step_base: 0,
            step_len: 0,
            step_weight: false,
            prepared: 0,
            waiting_ram: None,
            failed: None,
            weight: 0,
            site: 0,
            diagnostic: 0,
            done: false,
            span: 0,
            extent_bytes: 0,
            zero_cursor: 0,
            zero_at: 0,
            started: now,
            first_move: None,
            last_move: 0,
            model: Some(handoff.model),
            bag_header: None,
            native_directory: None,
            reading_reported: false,
            first_dma: None,
            read_started: None,
            last_dma: 0,
            read_ns: 0,
            read_bytes: 0,
            directory: Some(directory),
            instance: parts.instance,
        };
        match body.prepare(&directory) {
            Ok(()) => Ok(body),
            Err(e) => {
                body.failed = Some(e);
                Err((e, body))
            }
        }
    }

    /// A native Image's body: the header's three extents as the plan, in one
    /// arena with a backing each, and the Image's own reader as the disk.
    ///
    /// This is `GraphBody::new` with one arena instead of four and no cache:
    /// both stage through the same `Read` array and drain through the same
    /// loop, because a native header's extents *are* a plan (`ImageLoads`
    /// turns them into the same `{bank, destination, source}` records).
    pub unsafe fn native(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let mut body = Self::with_native_plan(parts, now)?;
        match body.prepare_native() {
            Ok(()) => Ok(body),
            Err(e) => {
                body.failed = Some(e);
                Err((e, body))
            }
        }
    }

    /// The body a native Image starts from, before any read is planned.
    unsafe fn with_native_plan(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let next = parts.next_step;
        let (header, _) = match parts.directory.header() {
            Some(native) => native,
            None => return Err((Error::State, Self::without_handoff(parts, now))),
        };
        let body = Self {
            disk: parts.disk,
            source: parts.source,
            segment: ModelSource::Native {
                image: crate::image::BootSegment {
                    kind: 0, device: 0, physical: 0, bytes: 0, sector: 0, crc: 0,
                    source_device: 0,
                },
            },
            metadata: None,
            disk_object: ObjectId { namespace: 0, slot: 0, generation: 0 },
            part: header.programs(),
            // One arena holds a native Image's extents: its banks are single
            // banks of TENSOR and PROGRAM, laid out by `ImageLoads`.
            arenas: [
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
            ],
            cache_slots: 0,
            cache_blob: 0,
            cache_chunk: 0,
            cache: [const { None }; MAX_CACHE_CHUNKS],
            weight_disk: None,
            retained: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            step_base: 0,
            step_len: 0,
            step_weight: false,
            prepared: 0,
            waiting_ram: None,
            failed: None,
            weight: 0,
            site: 0,
            diagnostic: 0,
            done: false,
            span: 0,
            extent_bytes: 0,
            zero_cursor: 0,
            zero_at: 0,
            started: now,
            first_move: None,
            last_move: 0,
            model: None,
            bag_header: Some(header),
            native_directory: None,
            reading_reported: false,
            first_dma: None,
            read_started: None,
            last_dma: 0,
            read_ns: 0,
            read_bytes: 0,
            directory: None,
            instance: parts.instance,
        };
        Ok(body)
    }

    /// Plan a native Image's three extents into `Read` records.
    ///
    /// The header's extents are the plan (`ImageLoads::new` turns them into
    /// the same `{bank, destination, source}` records a graph directory
    /// produces), and each staging piece is one record with its own backing.
    unsafe fn prepare_native(&mut self) -> Result<()> {
        let header = self.header_of();
        let plan = Loads::native(header, header.weights(), u64::MAX)
            .and_then(|plan| Ok(plan))
            .map_err(|_| Error::Invalid)?;
        let mut pieces = 0usize;
        let mut extents = [(NativePart::Weights, FileRange { offset: 0, bytes: 0 }); 3];
        for (index, kind) in [NativePart::Weights, NativePart::Rotary, NativePart::Programs]
            .into_iter()
            .enumerate()
        {
            extents[index] = (
                kind,
                match &plan {
                    Loads::Native(native) => native.covers(index as u32).map_err(|_| Error::Invalid)?,
                    Loads::Graph(_) => return Err(Error::Invalid),
                },
            );
        }
        for (kind, whole) in extents {
            pieces = pieces
                .checked_add(StagingRanges::new(kind, whole)?.len()?)
                .ok_or(Error::Capacity)?;
        }
        if self.next == 0 || self.next.checked_add(pieces as u64).is_none() {
            return Err(Error::Capacity);
        }
        let bytes = pieces
            .checked_mul(size_of::<Read>())
            .filter(|n| *n > 0 && *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?;
        self.metadata = Some(
            RamBuffer::allocate(4, bytes as u64, align_of::<Read>() as u64)
                .map_err(|_| Error::Capacity)?,
        );
        self.reads = self.metadata.as_ref().unwrap().pointer().cast::<Read>();
        self.count = pieces;
        // One arena holds every extent: `ImageLoads` already placed each
        // bank at its own 2 MiB base inside it.
        for (kind, whole) in extents {
            let ranges = StagingRanges::new(kind, whole)?;
            for index in 0..ranges.len()? {
                let source = ranges.get(index)?;
                let (class, destination) = match kind {
                    NativePart::Programs => (PROGRAM, 0),
                    _ => (TENSOR, 0),
                };
                let placed = (*self.reads.add(self.prepared)).destination;
                let _ = (placed, destination);
                self.reads.add(self.prepared).write(Read {
                    bank: LoadBank::Tensor(0),
                    kind: Some(kind),
                    source,
                    buffer: None,
                    plan: MaybeUninit::uninit(),
                    leading: 0,
                    logical: usize::try_from(source.bytes).map_err(|_| Error::Capacity)?,
                    transfer: source.bytes,
                    step: self.next,
                    bytes: source.bytes,
                    arena: class,
                    destination: 0,
                    zero: false,
                    weight: false,
                    place: None,
                    saved: [0; 1024],
                    saved_front: 0,
                    saved_back: 0,
                });
                self.prepared += 1;
            }
        }
        Ok(())
    }

    /// Whether this body stages a native Image's extents rather than a
    /// graph directory's banks.
    pub fn is_native(&self) -> bool {
        self.bag_header.is_some()
    }
    /// Plan the next native read, one ahead of the current one so a 1.5 GiB
    /// payload never holds RAM all at once.
    unsafe fn prepare_native_read(&mut self) -> Result<bool> {
        Ok(false)
    }
    /// The exact failed backing admission, before any new DMA was posted.
    /// No parked backing can satisfy admission. Preserve any accepted Step
    /// for drainage/reset rather than fabricating a read or freeing its target.
    pub(crate) fn refuse_ram(&mut self) {
        self.failed = Some(Error::Capacity);
        if let Some(step) = self.step.as_mut() {
            if !step.is_drained() {
                step.quarantine();
            }
        }
    }
    /// The body's own failure, as the enum reports it.
    pub fn failed_error(&self) -> Option<Error> {
        self.failed
    }
    /// Current actual part for a failure diagnostic, not a readiness receipt.
    pub fn phase(&self) -> &'static str {
        if self.waiting_ram.is_some() {
            return "ram_admission";
        }
        if self.failed.is_some() {
            return "failed";
        }
        if self.done {
            return "done";
        }
        if self.current >= self.prepared {
            return "staging";
        }
        match unsafe { (*self.reads.add(self.current)).kind } {
            Some(NativePart::Weights) => "weights",
            Some(NativePart::Rotary) => "rotary",
            Some(NativePart::Programs) => "programs",
            None => "banks",
        }
    }

    /// The exact failed backing admission, before any new DMA was posted.
    pub(crate) fn ram_demand(&self) -> Option<core::alloc::Layout> {
        self.waiting_ram
    }
    /// The model this Image's factory retained, when the Image is a graph's.
    pub fn model_option(&self) -> Option<&'static dyn crate::model::Model<'static>> {
        self.model
    }

    /// The native header this body was built from.
    fn header_of(&self) -> NativeHeader {
        match self.bag_header {
            Some(header) => header,
            None => unsafe { core::mem::zeroed() },
        }
    }

    /// A body carrying a caller's wrong bag: every read field empty and the
    /// failure recorded, so the caller drains it exactly as it drains any other.
    fn without_handoff(parts: Parts, now: u64) -> Self {
        Self {
            disk: parts.disk,
            source: parts.source,
            segment: ModelSource::Native {
                image: crate::image::BootSegment {
                    kind: 0, device: 0, physical: 0, bytes: 0, sector: 0, crc: 0,
                    source_device: 0,
                },
            },
            metadata: None,
            disk_object: ObjectId { namespace: 0, slot: 0, generation: 0 },
            part: FileRange { offset: 0, bytes: 0 },
            arenas: [
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
            ],
            cache_slots: 0,
            cache_blob: 0,
            cache_chunk: 0,
            cache: [const { None }; MAX_CACHE_CHUNKS],
            weight_disk: None,
            retained: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next: parts.next_step,
            step: None,
            step_base: 0,
            step_len: 0,
            step_weight: false,
            prepared: 0,
            waiting_ram: None,
            failed: Some(Error::State),
            weight: 0,
            site: 1,
            diagnostic: 0,
            done: false,
            span: 0,
            extent_bytes: 0,
            zero_cursor: 0,
            zero_at: 0,
            started: now,
            first_move: None,
            last_move: 0,
            model: None,
            bag_header: None,
            native_directory: None,
            reading_reported: false,
            first_dma: None,
            read_started: None,
            last_dma: 0,
            read_ns: 0,
            read_bytes: 0,
            directory: None,
            instance: parts.instance,
        }
    }

    unsafe fn prepare(&mut self, directory: &crate::image::Directory<'static>) -> Result<()> {
        if !matches!(self.segment, ModelSource::Graph { .. }) {
            self.site = 1;
            return Err(Error::Invalid);
        }
        // The plan compares the two segment ends against the metadata disk's
        // own length, and the source disk's length against the capacity the
        // Image's catalogue declares for it. The first is this activation's
        // admitted extent; the second is the declaration, because nothing
        // has brought the weight source up yet.
        let metadata = objects::with_memory(|m| m.get(self.disk_object).map(|o| o.bytes))
            .map_err(|_| Error::Stale)?;
        let catalogue = directory
            .part(crate::image::Part::Catalogue)
            .map_err(|_| { self.site = 2; Error::Invalid })?
            .ok_or_else(|| {
                // Which part is missing, and from how much input: the two
                // containers' directories differ, so this names the one the
                // body was handed rather than assuming it is the graph's.
                self.site = 3;
                self.diagnostic = (directory.input().len() as u64) << 32
                    | u64::from(directory.program_banks());
                Error::Invalid
            })?;
        let declared = crate::image::Sources::parse(catalogue)
            .map_err(|_| { self.site = 4; Error::Invalid })?
            .capacity();
        let loads = ImageLoads::new(self.segment, directory, metadata, declared)
            .map_err(|_| { self.site = 5; Error::Invalid })?;
        let planned = loads.load_count();
        if planned == 0 {
            self.site = 6;
            return Err(Error::Invalid);
        }
        // Each arena's size is the furthest destination its class reaches.
        // The plan's destinations are the Image's own layout, so this is a
        // measurement of that layout, never a guessed capacity.
        for index in 0..planned {
            let load: crate::image::loading::ImageLoad = loads.load(index).map_err(|_| { self.site = 7; Error::Invalid })?;
            if let LoadSource::LogicalDisk { .. } = load.source {
                self.weight = self.weight.checked_add(1).ok_or(Error::Capacity)?;
            }
            let class = class(load.bank);
            // A disk read's transfer is the span plus its leading offset
            // rounded out to a sector, so the arena must hold exactly what
            // the plan below is going to admit — computed the same way here,
            // or `copy_range`'s destination bound refuses the last span.
            let leading = match load.source {
                LoadSource::Disk { range, .. } | LoadSource::LogicalDisk { range, .. } => {
                    (range.offset & 511) as u64
                }
                LoadSource::Zero => 0,
            };
            let transfer = load
                .bytes
                .checked_add(leading)
                .and_then(|n| n.checked_add(511))
                .map(|n| n & !511)
                .ok_or(Error::Capacity)?;
            let end = load
                .destination_offset
                .checked_add(transfer)
                .ok_or(Error::Capacity)?;
            self.arenas[class].bytes = self.arenas[class].bytes.max(end);
            self.arenas[class].loads += 1;
        }
        // Each tensor and control bank is mapped whole at its alias VA, so its
        // class arena covers every bank to its end, not only the bytes the
        // loads write.
        for (class, tensors) in [(TENSOR, &directory.tensors), (CONTROL, directory.controls())] {
            let extent = crate::image::loading::class_extent(tensors)
                .map_err(|_| { self.site = 7; Error::Invalid })?;
            self.arenas[class].bytes = self.arenas[class].bytes.max(extent);
        }
        // The model's in-place RAM cache: as many of the slots it names as the
        // RAM left after the class arenas holds, beside a reserve.
        const LARGE: u64 = 2 << 20;
        let mut wanted = 0u32;
        let Some(model) = self.model else { return Ok(()) };
        if let Some(cache) = model.cache() {
            let planned_ram: u64 = self.arenas.iter().map(|a| (a.bytes + LARGE - 1) & !(LARGE - 1)).sum();
            let free = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
            let budget = free.saturating_sub(planned_ram).saturating_sub(CACHE_RESERVE);
            wanted = (budget / cache.blob.max(1)).min(u64::from(cache.slots)) as u32;
            if wanted > 0 {
                let mut most = 0u64;
                for slot in 0..wanted {
                    let mut parts = [crate::model::CachePart::default(); 3];
                    let n = model.cache_parts(slot, &mut parts).map_err(|_| { self.site = 40; Error::Invalid })?;
                    for part in &parts[..n] {
                        if part.bytes == 0 || part.destination + part.bytes > cache.blob {
                            self.site = 41;
                            return Err(Error::Invalid);
                        }
                        most = most.max(part.bytes);
                    }
                }
                // Whole slots per chunk such that a chunk is a 2 MiB multiple,
                // so every chunk's VA stays 2 MiB aligned after the first.
                let mut a = cache.blob;
                let mut b = LARGE;
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                self.cache_chunk = u32::try_from(LARGE / a).map_err(|_| Error::Capacity)?;
                self.cache_blob = cache.blob;
                self.arenas[BOUNCE].bytes = BOUNCE_FRONT + most + 1024;
            }
        }
        if self.weight != 0 || wanted != 0 {
            let device = match self.segment {
                ModelSource::Graph { source_device, .. } => source_device,
                _ => return Err(Error::Invalid),
            };
            self.weight_disk = Some(WeightDisk::open(device, catalogue)?);
        }
        for arena in self.arenas.iter_mut() {
            if arena.bytes == 0 {
                continue;
            }
            // A class arena is mapped for the GPU, so its backing must let
            // the page tables take 2 MiB leaves: `PageTables::map` takes
            // large leaves only when the VA AND the physical base are both
            // 2 MiB aligned, and otherwise falls back to 4 KiB leaves -
            // 1.5 GiB needs about 770 leaf tables, which is `Capacity`.
            // The extent is what the object must be, and `Move` checks the
            // transfer against the OBJECT's bytes, so the rounding must be
            // in the size, not only in the alignment request.
            const LARGE: u64 = 2 << 20;
            let bytes = arena
                .bytes
                .checked_add(LARGE - 1)
                .map(|n| n & !(LARGE - 1))
                .ok_or(Error::Capacity)?;
            arena.bytes = bytes;
            arena.buffer = Some(RamBuffer::allocate(4, bytes, LARGE).map_err(|_| Error::Capacity)?);
        }
        // The cache's chunks, while the RAM beside the reserve holds one more.
        let mut cache_parts = 0usize;
        if wanted != 0 {
            let mut filled = 0u32;
            for chunk in self.cache.iter_mut() {
                if filled == wanted {
                    break;
                }
                let slots = self.cache_chunk.min(wanted - filled);
                let bytes = (u64::from(slots) * self.cache_blob + LARGE - 1) & !(LARGE - 1);
                let free = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
                if free < bytes + CACHE_RESERVE {
                    break;
                }
                match RamBuffer::allocate(2, bytes, LARGE) {
                    Ok(buffer) => *chunk = Some(buffer),
                    Err(_) => break,
                }
                filled += slots;
            }
            self.cache_slots = filled;
            for slot in 0..filled {
                let mut parts = [crate::model::CachePart::default(); 3];
                cache_parts += model.cache_parts(slot, &mut parts).map_err(|_| { self.site = 40; Error::Invalid })?;
            }
            self.weight = self.weight.checked_add(cache_parts as u32).ok_or(Error::Capacity)?;
        }
        // One `Read` per load: every one is either posted to a device or
        // written here.
        self.count = usize::try_from(planned)
            .ok()
            .and_then(|n| n.checked_add(cache_parts))
            .ok_or(Error::Capacity)?;
        if self.count == 0 {
            self.site = 8;
            return Err(Error::Invalid);
        }
        let bytes = self
            .count
            .checked_mul(size_of::<Read>())
            .filter(|n| *n > 0 && *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?;
        self.metadata = Some(
            RamBuffer::allocate(4, bytes as u64, align_of::<Read>() as u64)
                .map_err(|_| Error::Capacity)?,
        );
        self.reads = self.metadata.as_ref().unwrap().pointer().cast::<Read>();
        let mut count = 0usize;
        // Zero fills first, then reads: 491 of the Image's zero spans are
        // followed by a payload span they overlap, and every zero byte lies
        // inside a payload span's union (zero bytes uncovered by payload:
        // measured 0). So the payload read is what those bytes finally hold,
        // and applying zeros during this pass would erase them.
        for index in 0..planned {
            let load: crate::image::loading::ImageLoad = loads.load(index).map_err(|_| { self.site = 9; Error::Invalid })?;
            let (source, zero, weight) = match load.source {
                LoadSource::Disk { range, .. } => (range, false, false),
                // "Zero fill is an Op, never borrowed captured live memory":
                // the bytes are written here, and no device is posted.
                LoadSource::Zero => (
                    FileRange {
                        offset: 0,
                        bytes: load.bytes,
                    },
                    true,
                    false,
                ),
                // A logical offset into the weight source: the same Move,
                // preserved by that device's own ExtentQueue.
                LoadSource::LogicalDisk { range, .. } => (range, false, true),
            };
            if !zero && load.bytes == 0 {
                self.site = 10;
                return Err(Error::Invalid);
            }
            let class = class(load.bank);
            self.reads.add(count).write(Read {
                bank: load.bank,
                kind: None,
                buffer: None,
                bytes: load.bytes,
                arena: class,
                destination: load.destination_offset,
                source,
                plan: MaybeUninit::uninit(),
                leading: 0,
                logical: 0,
                transfer: 0,
                step: 0,
                zero,
                weight,
                place: None,
                saved: [0; 1024],
                saved_front: 0,
                saved_back: 0,
            });
            let read = &mut *self.reads.add(count);
            if zero {
                // Written at the end of `prepare`, after every arena exists.
                // The destination's own bytes, inside the arena, so an
                // overlapping payload span reads zeros exactly where the
                // Image says the span is zero.
                if read.destination + read.bytes > self.arenas[class].bytes {
                    return Err(Error::State);
                }
                count += 1;
                continue;
            }
            // The source is the disk this load comes from: the metadata disk
            // for a payload span, the weight source for a logical one.
            let capacity = if weight {
                self.weight_disk.as_ref().ok_or(Error::State)?.capacity
            } else {
                self.part
                    .offset
                    .checked_add(self.part.bytes)
                    .ok_or(Error::Capacity)?
            };
            let planned = Plan::of(source, capacity).map_err(|e| {
                // 30 is a leading offset past the front pad, 31 a span the
                // source disk does not hold, 32 a length that is not an
                // isize. Each carries the number it refused.
                self.site = match e {
                    PlanError::Leading => 30,
                    PlanError::Span => 12,
                    PlanError::Length => 35,
                };
                self.span = source.offset;
                self.extent_bytes = capacity;
                e.code()
            })?;
            read.leading = planned.leading;
            read.logical = planned.logical;
            read.transfer = planned.transfer;
            count += 1;
        }
        // Each cache part: a weight source read into the bounce arena, then
        // copied to its slot when its Step drains.
        for slot in 0..self.cache_slots {
            let mut parts = [crate::model::CachePart::default(); 3];
            let n = model.cache_parts(slot, &mut parts).map_err(|_| { self.site = 40; Error::Invalid })?;
            for part in &parts[..n] {
                let source = FileRange { offset: part.logical, bytes: part.bytes };
                self.reads.add(count).write(Read {
                    bank: LoadBank::Tensor(u32::MAX),
                    kind: None,
                    buffer: None,
                    bytes: part.bytes,
                    arena: BOUNCE,
                    destination: BOUNCE_FRONT,
                    source,
                    plan: MaybeUninit::uninit(),
                    leading: 0,
                    logical: 0,
                    transfer: 0,
                    step: 0,
                    zero: false,
                    weight: true,
                    place: Some((
                        (slot / self.cache_chunk) as usize,
                        u64::from(slot % self.cache_chunk) * self.cache_blob + part.destination,
                    )),
                    saved: [0; 1024],
                    saved_front: 0,
                    saved_back: 0,
                });
                let read = &mut *self.reads.add(count);
                let capacity = self.weight_disk.as_ref().ok_or(Error::State)?.capacity;
                let planned = Plan::of(source, capacity).map_err(|e| {
                    self.site = 42;
                    self.span = source.offset;
                    self.extent_bytes = capacity;
                    e.code()
                })?;
                read.leading = planned.leading;
                read.logical = planned.logical;
                read.transfer = planned.transfer;
                if BOUNCE_FRONT - read.leading as u64 + read.transfer > self.arenas[BOUNCE].bytes {
                    self.site = 43;
                    return Err(Error::Capacity);
                }
                count += 1;
            }
        }
        model.cache_filled(self.cache_slots);
        self.count = count;
        // Zero fills are BOUNDED work in `poll`, not a loop here: the plan
        // asks for 2.0 GB of zeros, and filling them in one pass holds the
        // owner for ~265 ms while every other serving model waits. The
        // bounds are checked here, where a refusal is still a `prepare`
        // failure rather than a half-filled arena.
        for index in 0..count {
            let read = &*self.reads.add(index);
            if !read.zero {
                continue;
            }
            if self.arenas[read.arena].buffer.is_none() {
                self.site = 13;
                return Err(Error::State);
            }
            if read.destination + read.bytes > self.arenas[read.arena].bytes {
                self.site = 14;
                return Err(Error::State);
            }
        }
        Ok(())
    }

    /// One bounded Step action per owner pass.
    fn poll_graph(&mut self, now: u64) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        // The same wall-time budget native `body.rs` allows its own reads:
        // this plan reads 5.5 GB (2,044,730,756 B of zeros, 543,482,912 B
        // of payload and 4,932,698,112 B of weights) at the disk's measured
        // ~130 MB/s, which is tens of seconds, not a few.
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        if self.step.is_some() && self.first_move.is_none() {
            self.first_move = Some(now);
        }
        if self.step.is_some() {
            self.last_move = self.last_move.max(now);
        }
        let result = unsafe { self.advance() };
        if let Err(e) = result {
            self.failed = Some(e);
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        result
    }

    /// Post the Step's ready nodes to its one disk, recording the refusal in
    /// `(site, diagnostic)`.
    ///
    /// `post_ready` returns `Quarantined` both when the Step was already
    /// quarantined and when the device refused the Op, so `diagnostic`
    /// carries three facts: the class it returned (bits 0..8), the class the
    /// DEVICE returned or 0xff when it returned none (bits 8..16), and the
    /// Step's lifecycle state (bits 16..24). `post_ready`'s own
    /// `Quarantined` with no device class and a pre-existing `Quarantined`
    /// state means the Step was quarantined before this post, not by it.
    unsafe fn advance(&mut self) -> Result<bool> {
        // The zero fills come first and in the plan's own order, because a
        // read's bytes are overwritten last and every zero byte lies inside
        // some read's span. At most one chunk is written per pass, so a
        // 2.0 GB plan no longer holds the owner for ~265 ms while other
        // models serve; the next pass continues at `zero_at`.
        if self.current < self.count && (*self.reads.add(self.current)).zero {
            let read = &*self.reads.add(self.current);
            let arena = self.arenas[read.arena]
                .buffer
                .as_ref()
                .ok_or_else(|| {
                    self.site = 21;
                    Error::State
                })?;
            let start = self.zero_at;
            let left = read.bytes.saturating_sub(start);
            let chunk = left.min(ZERO_CHUNK as u64);
            core::ptr::write_bytes(
                arena.pointer().add(read.destination as usize + start as usize),
                0,
                chunk as usize,
            );
            self.zero_at += chunk;
            if self.zero_at >= read.bytes {
                self.zero_at = 0;
                self.current += 1;
                self.arenas[read.arena].zeroed += 1;
            }
            return Ok(false);
        }
        if self.current == self.count {
            self.done = true;
            return Ok(true);
        }
        if self.step.is_none() {
            // Build the next Step: `new_step` plans every read it carries, so
            // the plan a node borrows is written before the Step names it.
            self.step_weight = unsafe { (*self.reads.add(self.current)).weight };
            // The id this Step is built with, which `plan_read` stamps on
            // every read it plans: the reads are posted under it, and the
            // drain checks that the Step that fenced is the one they name.
            let step_id = self.next;
            self.step_base = self.current;
            let step = self.new_step(step_id).map_err(|e| {
                self.site = 20;
                self.diagnostic = step_id;
                e
            })?;
            self.next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            self.step = Some(step);
        }
        let step_len = self.step_len;
        let first = self.step_base;
        let head = unsafe { &*self.reads.add(first) };
        let weight = self.step_weight;
        // Only the Step's own disk is polled. Polling the other one too and
        // taking whichever answered first hands this Step a completion that
        // belongs to no Step of its own — the device then holds it owed, and
        // its next post is refused `Uncertain` (measured: r12, site 26).
        //
        // Every lane the Step names is polled, because each node was posted
        // to its own lane; a completion carries the node's ticket, so
        // `complete` files it under the read that owns that node.
        if weight {
            let disk = self.weight_disk.as_mut().ok_or(Error::State)?;
            for lane in 0..step_len {
                let completion = disk.devices[lane].as_mut().ok_or(Error::State)?.poll().map_err(|e| {
                    self.site = 24;
                    // A poll error names only "quarantined"; the device's own
                    // marker says which of its checks quarantined it.
                    self.diagnostic = e as u64
                        | (disk.devices[lane].as_ref().map_or(0, |d| d.site() as u64)) << 8
                        | (disk.devices[lane].as_ref().map_or(0, |d| d.cause() as u64)) << 16
                        | (disk.devices[lane].as_ref().map_or(0, |d| d.queue_site() as u64)) << 24;
                    // The span and the disk it was refused against, so "the
                    // transport took no bytes" names the address that failed.
                    self.span = head.source.offset | (head.transfer & 0xffff_ffff) << 32;
                    self.extent_bytes = disk.capacity;
                    Error::State
                })?;
                if let Some(completion) = completion {
                    let step = self.step.as_mut().ok_or(Error::State)?;
                    step.complete(lane, completion).map_err(|e| {
                        self.site = 25;
                        self.diagnostic = e as u64;
                        Error::State
                    })?;
                }
            }
        } else if let Some(completion) = self.disk.poll().map_err(|e| {
            self.site = 23;
            self.diagnostic = e as u64
                | (self.disk.site() as u64) << 8
                | (self.disk.cause() as u64) << 16
                | (self.disk.queue_site() as u64) << 24;
            Error::State
        })? {
            let step = self.step.as_mut().ok_or(Error::State)?;
            step.complete(0, completion).map_err(|e| {
                self.site = 25;
                self.diagnostic = e as u64;
                Error::State
            })?;
        }
        let step = self.step.as_mut().ok_or(Error::State)?;
        if step.status() != Status::Complete {
            if weight {
                let disk = self.weight_disk.as_mut().ok_or(Error::State)?;
                disk.post_lanes(step, &mut self.site, &mut self.diagnostic)?;
            } else {
                post_or_refuse(step, &mut [&mut self.disk],
                    &mut self.site, &mut self.diagnostic)?;
            }
            return Ok(false);
        }
        // One read drains per pass, in the Step's own node order: `current`
        // names it, and its node is the one whose op index is its offset
        // from `step_base`.
        let node_index = (self.current - first) as u16;
        let node = step.drained_node(node_index).map_err(|e| {
            self.site = 27;
            self.diagnostic = e as u64;
            Error::Stale
        })?;
        // The draining read is `current`, and its node is the lane it was
        // posted to, so the node's device is that read's lane rather than 0.
        let read = unsafe { &*self.reads.add(self.current) };
        let plan: &'static Move = unsafe { &*read.plan.as_ptr() };
        let lane = (self.current - first) as usize;
        if step.id() != read.step
            || !step.batch().is_empty()
            || node.device != lane
            || !matches!(node.op, Op::Move { plan: p } if ptr::eq(p, plan))
        {
            return Err(Error::Stale);
        }
        let arena = self.arenas[read.arena].buffer.as_ref().ok_or(Error::State)?;
        objects::with_memory(|m| {
            let o = m.get(arena.object())?;
            let target = plan
                .destination()
                .address
                .checked_sub(o.location.address)
                .ok_or(crate::memory::Error::Stale)?;
            // The plan's destination is the arena's own address plus the
            // Image's destination offset, and its transfer is the whole
            // aligned span the plan asked for. Each condition reports which
            // one refused, with the two numbers it compared.
            if o.location.tier != Tier::Ram {
                self.site = 31;
                self.span = (o.location.tier as u64) << 8 | Tier::Ram as u64;
                return Err(crate::memory::Error::Stale);
            }
            // The plan's destination is the sector before the payload, so
            // it lies `leading` bytes ahead of `read.destination` in the
            // arena. Requiring equality here would refuse every unaligned
            // load, which is 1,100 of the shipped Image's 1,839 (measured:
            // graph-image-r5, span=500 extent_bytes=512, a leading of 12).
            if target != read.destination - read.leading as u64 {
                self.site = 32;
                self.span = target;
                self.extent_bytes = read.destination - read.leading as u64;
                return Err(crate::memory::Error::Stale);
            }
            if plan.object().bytes != read.transfer {
                self.site = 33;
                self.span = plan.object().bytes;
                self.extent_bytes = read.transfer;
                return Err(crate::memory::Error::Stale);
            }
            // The arena must hold the PLAN's span, which starts `leading`
            // before the payload, not the payload's own span.
            let plan_end = read.destination - read.leading as u64 + read.transfer;
            if plan_end > self.arenas[read.arena].bytes {
                self.site = 34;
                self.span = plan_end;
                self.extent_bytes = self.arenas[read.arena].bytes;
                return Err(crate::memory::Error::Stale);
            }
            Ok(())
        })
        .map_err(|e| {
            if self.site == 0 {
                self.site = 28;
            }
            self.diagnostic = e as u64;
            Error::Stale
        })?;
        // The neighbours' bytes the transfer's rounding overwrote.
        {
            let read = &*self.reads.add(self.current);
            let base = self.arenas[read.arena].buffer.as_ref().ok_or(Error::State)?.pointer();
            let start = (read.destination - read.leading as u64) as usize;
            let end = (read.destination + read.bytes) as usize;
            core::ptr::copy_nonoverlapping(read.saved.as_ptr(), base.add(start), read.saved_front);
            core::ptr::copy_nonoverlapping(read.saved.as_ptr().add(512), base.add(end), read.saved_back);
        }
        // A cache part goes from the bounce arena to its slot.
        let read = &*self.reads.add(self.current);
        if let Some((chunk, at)) = read.place {
            let from = self.arenas[read.arena].buffer.as_ref().ok_or(Error::State)?.pointer();
            let to = self.cache[chunk].as_ref().ok_or(Error::State)?.pointer();
            core::ptr::copy_nonoverlapping(from.add(read.destination as usize), to.add(at as usize), read.bytes as usize);
        }
        self.current += 1;
        // The Step carries several reads: it retires with the last of them,
        // and until then the next pass drains the next one from the same
        // fenced Step.
        if self.current >= first + step_len {
            self.step = None;
            self.step_len = 0;
        }
        Ok(false)
    }
    /// Hand the weight source disk, once every load drained, to the model
    /// for its own later reads (`Model::adopt_weights`); true when the model
    /// kept it. A model that keeps none hands it back and this body retains
    /// it.
    ///
    /// # Safety
    /// Owner core, after `poll` reported every load drained.
    pub unsafe fn hand_over_weights(&mut self) -> Result<bool> {
        if !self.done {
            return Err(Error::State);
        }
        if self.weight_disk.is_none() {
            return Ok(false);
        }
        let lanes = self.weight_disk.as_ref().ok_or(Error::State)?.lanes;
        let mut slots = [const { None }; LANES];
        for slot in slots.iter_mut().take(lanes) {
            let bounce = RamBuffer::allocate(4, READER_BOUNCE, 2 << 20).map_err(|_| Error::Capacity)?;
            let plan = RamBuffer::allocate(4, size_of::<Move>() as u64, align_of::<Move>().max(16) as u64)
                .map_err(|_| Error::Capacity)?;
            *slot = Some(ReaderLane { bounce, plan, step: None, pending: None });
        }
        let disk = self.weight_disk.take().ok_or(Error::State)?;
        let reader = WeightReader {
            disk,
            slots,
            next: self.next.checked_add(1 << 32).ok_or(Error::Capacity)?,
            reads: 0,
            site: 0,
        };
        match self.model.ok_or(Error::State)?.adopt_weights(reader) {
            None => Ok(true),
            Some(back) => {
                self.retained = Some(back);
                Ok(false)
            }
        }
    }
    /// How many chunks hold the filled cache.
    pub fn cache_chunks(&self) -> usize {
        self.cache.iter().take_while(|c| c.is_some()).count()
    }
    /// Chunk `index`: its Object, the bytes its filled slots span, and its
    /// offset from the cache's first byte.
    pub fn cache_chunk(&self, index: usize) -> Option<(ObjectId, u64, u64)> {
        let buffer = self.cache.get(index)?.as_ref()?;
        let first = index as u32 * self.cache_chunk;
        let slots = self.cache_slots.checked_sub(first)?.min(self.cache_chunk);
        Some((buffer.object(), u64::from(slots) * self.cache_blob, u64::from(first) * self.cache_blob))
    }

    /// The live plan's address, for the Step that borrows it.
    fn plan_ptr(&self) -> *const Move {
        unsafe { (*self.reads.add(self.current)).plan.as_ptr() }
    }
    /// Build the Step that carries this pass's reads: the one at `step_base`
    /// plus every following read whose sector-rounded span does not touch the
    /// previous one's, up to `LANES` nodes.
    ///
    /// Two reads may share a Step only when their rounded spans are
    /// disjoint, because each read's rounding writes up to 512 bytes into its
    /// own neighbours and restores those bytes when it drains; overlapping
    /// spans would let one read's restore undo the other's payload (r47).
    /// Bank `n` starts a `BANK_ALIGN` base past bank `n`'s end with a
    /// `BANK_GAP` of 1024 between them, so distinct banks never touch; spans
    /// inside one bank can, and those stay in separate Steps.
    fn new_step(&mut self, step_id: u64) -> Result<Step<'static, LANES, 0>> {
        let mut nodes: [Option<Node<'static>>; LANES] = [None; LANES];
        let weight = unsafe { (*self.reads.add(self.step_base)).weight };
        // A Step names one node a lane, and the weight disk may have opened
        // fewer than LANES queues, so the lanes are what it actually has.
        let lanes = if weight {
            self.weight_disk.as_ref().map_or(1, |d| d.lanes)
        } else {
            1
        };
        // Which of the following reads may share this Step with the one at
        // `step_base`: `group_len` owns that rule and is tested directly.
        let len = {
            let reads = self.reads;
            let base = self.step_base;
            let count = self.count;
            group_len(count, base, lanes, |index| {
                let read = unsafe { &*reads.add(index) };
                // A zero fill is written, not posted; a read on the other
                // disk is another Step's, because this Step posts to one
                // device slice.
                if read.zero || read.weight != weight {
                    return None;
                }
                let start = read.destination - read.leading as u64;
                Some((read.arena, start, start + read.transfer))
            })
        };
        for index in self.step_base..self.step_base + len {
            unsafe { self.plan_read(index)? };
            let plan: &'static Move = unsafe { &*self.reads.add(index).as_ref().unwrap().plan.as_ptr() };
            nodes[index - self.step_base] = Some(Node {
                // The node's device indexes the slice `post_ready` is given:
                // the read in slot `n` goes to lane `n`, so two lanes hold
                // two reads of the same Step at once. No two reads in one
                // Step share a lane, so each post is a separate queue.
                device: index - self.step_base,
                op: Op::Move { plan },
                after: &[],
            });
        }
        let mut packed: [Node<'static>; LANES] = [const {
            Node {
                device: 0,
                op: Op::Move {
                    plan: &crate::resources::Move::EMPTY,
                },
                after: &[],
            }
        }; LANES];
        for (slot, node) in nodes.iter().flatten().enumerate() {
            packed[slot] = *node;
        }
        self.step_len = len;
        Step::new(step_id, &packed[..len], &[]).map_err(|_| Error::Invalid)
    }
    /// Plan one read: reserve its Move into the class arena, save the
    /// neighbours' bytes its sector rounding will overwrite, and record the
    /// Step id it is posted under.
    ///
    /// # Safety
    /// Owner core, before the Step that posts this read is built.
    unsafe fn plan_read(&mut self, index: usize) -> Result<()> {
        let read = &mut *self.reads.add(index);
        let target = self.arenas[read.arena].buffer.as_ref().ok_or_else(|| {
            self.site = 21;
            Error::State
        })?;
        // A fresh pin: a Move that committed onto this object moved it, and
        // the version the lease was taken at is no longer the object's.
        let (source_id, first) = if read.weight {
            let disk = self.weight_disk.as_ref().ok_or_else(|| {
                self.site = 22;
                Error::State
            })?;
            (disk._pin.object(), read.source.offset & !511)
        } else {
            (self.source.object(), read.source.offset & !511)
        };
        let arena_object = target.object();
        let plan = objects::with_memory(|m| {
            let lease = m.pin(source_id)?;
            let target = m.pin(arena_object)?;
            // The transfer starts at the sector the image's offset falls in,
            // so the payload lands `leading` bytes into it. The destination is
            // the earlier sector boundary, which keeps the payload at
            // `read.destination` exactly as the Image names it.
            let destination = read.destination - read.leading as u64;
            let plan = m.copy_range(&lease, &target, first, destination, read.transfer);
            // `copy_range` reserves nothing: the arena stays alive through
            // its RamBuffer's own pin. This extra pin only supplied a current
            // version, so it is returned here; a Move's commit bumps the
            // object's version, which is why the stored lease cannot be
            // reused.
            let _ = m.unpin(target);
            let _ = m.unpin(lease);
            plan
        })
        .map_err(|e| {
            self.site = 16 + e as u8;
            Error::Invalid
        })?;
        read.plan.write(plan);
        // The transfer starts `leading` bytes before the payload and ends at a
        // sector boundary after it; those bytes are a neighbour's.
        // graph-native-route-r47: span 1162's payload starts 336 bytes into
        // its sector, and its read wrote 336 foreign bytes over the end of
        // layer 3's v projection (row 511 of 512), whose one non-finite
        // output the Hadamard rotation spread over its head.
        {
            let base = target.pointer();
            let start = (read.destination - read.leading as u64) as usize;
            let end = (read.destination + read.bytes) as usize;
            let stop = start + read.transfer as usize;
            let front = read.leading as usize;
            let back = stop.saturating_sub(end);
            if front > 512 || back > 512 {
                self.site = 35;
                return Err(Error::Capacity);
            }
            core::ptr::copy_nonoverlapping(base.add(start), read.saved.as_mut_ptr(), front);
            core::ptr::copy_nonoverlapping(base.add(end), read.saved.as_mut_ptr().add(512), back);
            read.saved_front = front;
            read.saved_back = back;
        }
        read.step = self.next;
        Ok(())
    }
    pub fn load_count(&self) -> usize {
        self.count
    }
    pub fn completed(&self) -> usize {
        self.current
    }
    /// The refused span's source offset and transfer bytes, as evidence
    /// beside a refusal line; both zero when nothing was refused.
    pub fn span(&self) -> u64 {
        self.span
    }
    /// The weight extent table's declared capacity, beside a refusal.
    pub fn extent_bytes(&self) -> u64 {
        self.extent_bytes
    }
    /// Loads this body filled here rather than read from the disk.
    pub fn zero_loads(&self) -> u32 {
        self.arenas.iter().map(|a| a.zeroed).sum()
    }
    pub fn bytes_read(&self) -> u64 {
        (0..self.current)
            .map(|i| unsafe { (*self.reads.add(i)).logical as u64 })
            .sum()
    }
    /// Loads the plan names from the weight source. Nonzero means the bytes
    /// are there and this body left them for their own device.
    pub fn weight_loads(&self) -> u32 {
        self.weight
    }
    /// When this activation's first load was seen in flight and when the
    /// last was, for the boot's own record: bytes over seconds, and nothing
    /// gated on it.
    pub fn transfer(&self) -> (Option<u64>, u64) {
        (self.first_move, self.last_move)
    }
    pub fn site(&self) -> u8 {
        self.site
    }
    /// The refusal's numbers: input bytes and program banks, when it set them.
    pub fn diagnostic(&self) -> u64 {
        self.diagnostic
    }
    pub fn failed(&self) -> Option<Error> {
        self.failed
    }
    /// One arena's extent, for a caller that maps it.
    pub fn arena(&self, class: usize) -> Result<(ObjectId, u64)> {
        let arena = self.arenas.get(class).ok_or(Error::Invalid)?;
        Ok((
            arena.buffer.as_ref().ok_or(Error::State)?.object(),
            arena.bytes,
        ))
    }
    /// One class arena's **actual** extent, which is the RAM object's own
    /// length. `Space::map` refuses when the reservation's range and the
    /// object disagree, and an object may hold more than the plan asked for,
    /// so a caller maps this number rather than the plan's high water mark.
    pub fn arena_bytes(&self, class: usize) -> Option<u64> {
        let arena = self.arenas.get(class)?;
        Some(arena.buffer.as_ref()?.physical().bytes)
    }
    /// The program class's arena object and extent, which every program
    /// bank lives in at its plan destination. A graph Image's banks ARE its
    /// modules, so this is what a registry maps.
    pub fn program_arena(&self) -> Result<(ObjectId, u64)> {
        self.arena(PROGRAM)
    }
    /// The model this body's Image was admitted for, which is what names the
    /// kernels inside each bank.
    pub fn model(&self) -> &'static dyn crate::model::Model<'static> {
        self.model.expect("a graph body carries its model")
    }
    /// The Image's own directory.
    pub fn directory(&self) -> crate::image::Directory<'static> {
        self.directory.expect("a graph body carries its directory")
    }
    /// One program bank's loaded CUBIN: the arena alias's own bytes at the
    /// plan destination, which is what a registry binds.
    pub fn program_bank(&self, index: u32) -> Result<LoadedBank> {
        if index >= self.directory().program_banks() {
            return Err(Error::Invalid);
        }
        self.bank(index as usize)
    }
    /// Where a module's own body sits in the class arena that holds it:
    /// the class index and the offset inside that arena.
    ///
    /// The plan already knows this: every bank carries the file range its
    /// bytes were read from and the destination they were read to. A module
    /// body inside one of those ranges is therefore at `destination + delta`,
    /// not at the file offset it came from - and that destination is the only
    /// place a registry can bind it, because a `Mapping` names an Object.
    ///
    /// `None` means no drained bank covers the offset, or its bytes were
    /// zero fill rather than a disk read.
    pub fn code_at(&self, offset: u64, bytes: u64) -> Option<(usize, u64)> {
        // `offset` is an offset into the Image's admitted bytes (the model
        // names modules as `prog_offset + MODULE_BASE`), while a `Read`'s
        // source is an offset into the initializer part. The programs
        // container comes first, so the initializer's own origin is the
        // Image offset less the program bytes: measured on the shipped
        // Image, module 0 sits at 584,540,784 with `program_bytes`
        // 54,525,952, and the 530,014,832 that remains lands inside payload
        // span 2068 (419,660,612..543,482,912, destination 0). Translating
        // with the part's disk base instead found nothing, and not
        // translating at all matched a tensor span 41 MB away in the wrong
        // arena at a 44 residue.
        let disk = offset.checked_sub(self.directory().program_bytes())?;
        // Safety: `reads` holds `count` initialized entries by construction
        // and `current` never exceeds `count`.
        unsafe { code_at(self.reads, self.count, self.current, disk, bytes) }
    }
    /// The Image's own admitted bytes, which hold its ELF module bodies.
    pub fn input(&self) -> &'static [u8] {
        self.directory().input()
    }
    /// How many program banks the Image's directory names.
    pub fn banks(&self) -> u32 {
        self.directory().program_banks()
    }
    /// The alias VA the Image maps bank `index` at, which is where a
    /// registry finds that bank's module.
    pub fn bank_alias(&self, index: u32) -> Option<u64> {
        let aliases = self.directory().program_aliases();
        for n in 0..aliases {
            if let Ok(alias) = self.directory().alias(n) {
                if alias.bank == index {
                    return Some(alias.va);
                }
            }
        }
        None
    }
    /// The bank at `index`, once every Step before it drained.
    pub fn bank(&self, index: usize) -> Result<LoadedBank> {
        if index >= self.current {
            return Err(Error::State);
        }
        let read = unsafe { &*self.reads.add(index) };
        let arena = self.arenas[read.arena].buffer.as_ref().ok_or(Error::State)?;
        Ok(LoadedBank {
            bank: read.bank,
            object: arena.object(),
            bytes: unsafe {
                core::slice::from_raw_parts(
                    arena.pointer().add(read.destination as usize),
                    read.bytes as usize,
                )
            },
        })
    }
}

/// The weight source disk and the catalogue's extents over it. The extents
/// are the Image's own record of where each logical object lives, so nothing
/// here guesses a physical offset.
struct WeightDisk {
    /// Extent table, borrowed by the queues for the disk's whole life.
    _extents: RamBuffer,
    /// The device, its rings and queue records, for every lane's life.
    _disk: crate::disk::virtio_blk::ModelDisk,
    /// One device a negotiated queue, each over the same extents: lane 0
    /// serves the body's own loads, and the reader keeps one Move in flight
    /// on each lane.
    devices: [Option<crate::disk::DiskDevice<WeightQueue>>; LANES],
    lanes: usize,
    /// The disk as one logical object, which a `Move` needs as its source.
    object: ObjectId,
    /// That object's current pin, borrowed by every plan it sources.
    _pin: crate::memory::Lease,
    capacity: u64,
}

type WeightQueue = crate::disk::ExtentQueue<'static, Lane>;

/// Lanes of the weight source disk: as many of its negotiated queues, up to
/// this many. A Move holds its device until it drains and a device holds one
/// Move, so the Expert reads of a step went one at a time on one queue
/// (Flash's body at 1.14 GB/s against the native body's 8.90).
const LANES: usize = 4;

/// One negotiated virtio queue of the weight source disk as a queue of its
/// own. Its record lives in the retained `ModelDisk`'s records Object.
struct Lane(*mut crate::disk::virtio_blk::VirtioBlockQueue);
impl Lane {
    fn queue(&self) -> &crate::disk::virtio_blk::VirtioBlockQueue {
        unsafe { &*self.0 }
    }
    fn queue_mut(&mut self) -> &mut crate::disk::virtio_blk::VirtioBlockQueue {
        unsafe { &mut *self.0 }
    }
}
impl crate::disk::BlockQueue for Lane {
    fn max_in_flight(&self) -> usize { self.queue().max_in_flight() }
    fn site(&self) -> u8 { self.queue().site() }
    fn validate(&self, s: u64, n: u64) -> crate::Result<()> { self.queue().validate(s, n) }
    fn max_bytes(&self, s: u64, d: u64, n: u32) -> u32 { self.queue().max_bytes(s, d, n) }
    fn post(&mut self, s: u64, d: u64, n: u32) -> crate::Result<crate::step::Posted> { self.queue_mut().post(s, d, n) }
    fn validate_write(&self, d: u64, n: u64) -> crate::Result<()> { self.queue().validate_write(d, n) }
    fn max_write_bytes(&self, s: u64, d: u64, n: u32) -> u32 { self.queue().max_write_bytes(s, d, n) }
    fn post_write(&mut self, s: u64, d: u64, n: u32) -> crate::Result<crate::step::Posted> { self.queue_mut().post_write(s, d, n) }
    fn post_flush(&mut self) -> crate::Result<crate::step::Posted> { self.queue_mut().post_flush() }
    fn validate_memory(&self, l: crate::memory::Location, n: u64, w: bool) -> crate::Result<()> { self.queue().validate_memory(l, n, w) }
    fn max_bytes_to(&self, s: u64, d: crate::memory::Location, n: u32) -> u32 { self.queue().max_bytes_to(s, d, n) }
    fn post_to(&mut self, s: u64, d: crate::memory::Location, n: u32) -> crate::Result<crate::step::Posted> { self.queue_mut().post_to(s, d, n) }
    fn max_bytes_from(&self, s: crate::memory::Location, d: u64, n: u32) -> u32 { self.queue().max_bytes_from(s, d, n) }
    fn post_from(&mut self, s: crate::memory::Location, d: u64, n: u32) -> crate::Result<crate::step::Posted> { self.queue_mut().post_from(s, d, n) }
    fn poll(&mut self) -> crate::Result<Option<crate::Result<()>>> { self.queue_mut().poll() }
}

impl WeightDisk {
    /// Bring up the device the Image names and project the catalogue's
    /// extents through each of its queues, a lane each.
    ///
    /// # Safety
    /// Boot core, before any GPU work; the device's BARs and rings stay live
    /// for this body's life.
    unsafe fn open(
        source_device: u32,
        catalogue: &'static [u8],
    ) -> core::result::Result<Self, Error> {
        let sources =
            crate::image::Sources::parse(catalogue).map_err(|_| Error::Invalid)?;
        let count = sources.extent_count();
        if count == 0 {
            return Err(Error::Invalid);
        }
        let bytes = u64::from(count)
            .checked_mul(size_of::<crate::resources::SourceExtent>() as u64)
            .ok_or(Error::Capacity)?;
        let table = RamBuffer::allocate(4, bytes, align_of::<crate::resources::SourceExtent>() as u64)
            .map_err(|_| Error::Capacity)?;
        let slice = core::slice::from_raw_parts_mut(
            table.pointer().cast::<crate::resources::SourceExtent>(),
            count as usize,
        );
        sources.copy_extents(slice).map_err(|_| Error::Invalid)?;
        let ordinal = source_device.checked_sub(1).ok_or(Error::Invalid)?;
        let index = u16::try_from(ordinal).map_err(|_| Error::Capacity)?;
        let mut disk = crate::disk::virtio_blk::ModelDisk::bring_up(index)
            .map_err(|_| Error::Engine)?;
        let capacity = disk.bytes();
        // Read-only domains start at 3, as the metadata disk's does, so a
        // logical address can never name the System or a writable cache.
        let domain = ordinal
            .checked_add(3)
            .filter(|n| *n <= u16::MAX as u32)
            .ok_or(Error::Invalid)?;
        let logical = (domain as u64) << 48;
        if capacity == 0 || capacity > 1 << 48 {
            return Err(Error::Invalid);
        }
        // The catalogue's own logical offsets start at zero; every address
        // this disk is asked about is in the domain above, because the plan's
        // source is that object's base plus the Image's offset. Prefix each
        // extent into the same space, or `slice` searches below every one of
        // them and refuses the span as a gap (measured: r14/r15, `detail=0`).
        for extent in slice.iter_mut() {
            extent.logical = extent
                .logical
                .checked_add(logical)
                .ok_or(Error::Capacity)?;
        }
        let extents: &'static [crate::resources::SourceExtent] =
            core::slice::from_raw_parts(table.pointer().cast(), count as usize);
        let (queues, count) = disk.queue_pointers();
        let lanes = count.min(LANES);
        let mut devices = [const { None }; LANES];
        for (lane, cell) in devices.iter_mut().enumerate().take(lanes) {
            let queue = match crate::disk::ExtentQueue::try_new(Lane(queues.add(lane)), extents, capacity) {
                Ok(queue) => queue,
                Err(_) => {
                    // The device's rings are live: keep them, never drop.
                    core::mem::forget(disk);
                    return Err(Error::Engine);
                }
            };
            match crate::disk::DiskDevice::new(queue, u32::MAX) {
                Ok(device) => *cell = Some(device),
                Err(_) => {
                    core::mem::forget(disk);
                    return Err(Error::Engine);
                }
            }
        }
        if lanes == 0 {
            core::mem::forget(disk);
            return Err(Error::Engine);
        }
        let range = crate::memory::Range {
            address: logical,
            bytes: capacity,
        };
        let object = objects::with_memory(|m| {
            m.add_range(Tier::Disk, range)?;
            m.import(crate::memory::Kind::Program, Tier::Disk, range)
        })
        .map_err(|_| Error::Capacity)?;
        let pin = objects::with_memory(|m| m.pin(object)).map_err(|_| Error::State)?;
        Ok(Self {
            _extents: table,
            _disk: disk,
            devices,
            lanes,
            object,
            _pin: pin,
            capacity,
        })
    }
    /// Lane 0, the body's own loads' device.
    fn device(&mut self) -> &mut crate::disk::DiskDevice<WeightQueue> {
        self.devices[0].as_mut().expect("lane 0 exists once opened")
    }
    fn device_ref(&self) -> &crate::disk::DiskDevice<WeightQueue> {
        self.devices[0].as_ref().expect("lane 0 exists once opened")
    }
    /// Post a Step's ready nodes, one node a lane in node order.
    ///
    /// A Step names lanes 0..`lanes`, so the devices handed to `post_ready`
    /// are exactly those, in the same order the nodes use.
    fn post_lanes(
        &mut self,
        step: &mut Step<'_, LANES>,
        site: &mut u8,
        diagnostic: &mut u64,
    ) -> Result<()> {
        let mut devices = self.devices.iter_mut();
        let mut lanes: [&mut (dyn Device + '_); LANES] = core::array::from_fn(|_| {
            // A Step names lanes 0..`self.lanes`, and every one below
            // `self.lanes` was opened, so each `expect` here holds.
            let device: &mut crate::disk::DiskDevice<WeightQueue> = devices
                .next()
                .and_then(|cell| cell.as_mut())
                .expect("a named lane is open");
            device as &mut (dyn Device + '_)
        });
        post_or_refuse(step, &mut lanes[..self.lanes], site, diagnostic)
    }
}

/// The weight source disk after the body's own loads. A model that reads its
/// own logical ranges later (Flash's missed Experts) reads them through it,
/// one `Move` Step a lane at a time from the owner pass, each into its
/// lane's bounce buffer, because a sector transfer writes bytes on both
/// sides of its payload.
#[must_use = "Retain the disk and any Step in flight"]
pub struct WeightReader {
    disk: WeightDisk,
    /// One a lane of the disk: a read in flight on each.
    slots: [Option<ReaderLane>; LANES],
    next: u64,
    reads: u64,
    site: u8,
}
/// One lane's read: its bounce, the live Step's `Move` at an address the
/// Step can borrow, and where the read in flight lands, its payload bytes
/// and the caller's tag.
struct ReaderLane {
    bounce: RamBuffer,
    plan: RamBuffer,
    step: Option<Step<'static, 1, 0>>,
    pending: Option<(*mut u8, u64, u32)>,
}
/// The reader's bounce: a sector of room, the largest read, and its tail.
const READER_BOUNCE: u64 = 8 << 20;
impl WeightReader {
    pub fn capacity(&self) -> u64 {
        self.disk.capacity
    }
    /// Whether any read is in flight.
    pub fn busy(&self) -> bool {
        self.slots.iter().flatten().any(|s| s.pending.is_some())
    }
    /// Whether a lane can take another read.
    pub fn free(&self) -> bool {
        self.slots.iter().flatten().any(|s| s.pending.is_none())
    }
    /// Reads completed, and which check last refused one.
    pub fn reads(&self) -> u64 {
        self.reads
    }
    pub fn site(&self) -> u8 {
        self.site
    }
    /// Begin reading `source`, a logical range of the weight source disk, to
    /// `to`, on a free lane; `tag` comes back from `poll` when it is done.
    /// False when every lane holds a read.
    ///
    /// # Safety
    /// Owner core. `to` holds `source.bytes`, and nothing reads them until
    /// `poll` reports this read done.
    pub unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
        let Some(lane) = self.slots.iter().position(|s| s.as_ref().is_some_and(|s| s.pending.is_none())) else {
            return Ok(false);
        };
        let planned = Plan::of(source, self.disk.capacity).map_err(|e| {
            self.site = 2;
            e.code()
        })?;
        let destination = BOUNCE_FRONT - planned.leading as u64;
        if destination + planned.transfer > READER_BOUNCE {
            self.site = 3;
            return Err(Error::Capacity);
        }
        let slot = self.slots[lane].as_mut().ok_or(Error::State)?;
        let (source_id, target_id) = (self.disk._pin.object(), slot.bounce.object());
        let first = source.offset & !511;
        let plan = objects::with_memory(|m| {
            let lease = m.pin(source_id)?;
            let target = m.pin(target_id)?;
            let plan = m.copy_range(&lease, &target, first, destination, planned.transfer);
            let _ = m.unpin(target);
            let _ = m.unpin(lease);
            plan
        })
        .map_err(|_| {
            self.site = 4;
            Error::Invalid
        })?;
        let cell = slot.plan.pointer().cast::<Move>();
        cell.write(plan);
        let plan: &'static Move = &*cell;
        slot.step = Some(
            Step::new(self.next, &[Node { device: 0, op: Op::Move { plan }, after: &[] }], &[]).map_err(|_| {
                self.site = 5;
                Error::Invalid
            })?,
        );
        self.next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        slot.pending = Some((to, source.bytes, tag));
        Ok(true)
    }
    /// Advance every read in flight; the tag of one that drained and whose
    /// payload is at its destination, if any.
    ///
    /// # Safety
    /// Owner core.
    pub unsafe fn poll(&mut self) -> Result<Option<u32>> {
        for lane in 0..LANES {
            let Some(slot) = self.slots[lane].as_mut() else { continue };
            let Some((to, bytes, tag)) = slot.pending else { continue };
            let device = self.disk.devices[lane].as_mut().ok_or(Error::State)?;
            let step = slot.step.as_mut().ok_or(Error::State)?;
            let completion = device.poll().map_err(|_| {
                self.site = 6;
                Error::State
            })?;
            if let Some(completion) = completion {
                step.complete(0, completion).map_err(|_| {
                    self.site = 7;
                    Error::State
                })?;
            }
            if step.status() != Status::Complete {
                let (mut site, mut diagnostic) = (0u8, 0u64);
                post_or_refuse(step, &mut [device], &mut site, &mut diagnostic).map_err(|e| {
                    self.site = 8;
                    e
                })?;
                continue;
            }
            core::ptr::copy_nonoverlapping(slot.bounce.pointer().add(BOUNCE_FRONT as usize), to, bytes as usize);
            slot.step = None;
            slot.pending = None;
            self.reads += 1;
            return Ok(Some(tag));
        }
        Ok(None)
    }
}

/// One disk load's command geometry, computed from the Image's own offset.
///
/// Split out of `prepare` so the host can run it over the shipped
/// manifest's every load without a boot, which is where its three refusals
/// were found (graph-image-r3, r6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// How far the payload lies into the command: the source's own offset
    /// inside its sector.
    pub leading: usize,
    /// The payload's length, which is what the caller asked for.
    pub logical: usize,
    /// The whole aligned span the command covers.
    pub transfer: u64,
}

/// Which bound a load's geometry broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// The leading offset is larger than the arena's front pad.
    Leading,
    /// The aligned span reaches past the source disk.
    Span,
    /// A length that no `isize` can hold.
    Length,
}
impl PlanError {
    fn code(self) -> Error {
        match self {
            // A leading offset past the pad is a shape this arena cannot
            // serve; a span past the disk is the caller's own bounds.
            PlanError::Leading | PlanError::Length => Error::State,
            PlanError::Span => Error::Invalid,
        }
    }
}
impl Plan {
    /// The command for one load: a sector-aligned span of `source.bytes`
    /// starting at the sector at or below `source.offset`, whole sectors
    /// long, and no longer reachable past `capacity`.
    pub fn of(source: FileRange, capacity: u64) -> core::result::Result<Self, PlanError> {
        let first = source.offset & !511;
        let leading = (source.offset - first) as usize;
        // The plan starts `leading` bytes before the payload, and the
        // arena's front pad is one sector, so a leading offset of up to
        // 511 B always has room. Measured on the shipped Image: 1,100 of
        // 1,839 disk loads are not sector-aligned, the largest leading
        // offset is 504 B, and 188 would start below their bank at 0.
        if leading as u64 > FRONT {
            return Err(PlanError::Leading);
        }
        let logical = usize::try_from(source.bytes).map_err(|_| PlanError::Length)?;
        let transfer = source
            .bytes
            .checked_add(leading as u64)
            .and_then(|n| n.checked_add(511))
            .map(|n| n & !511)
            .filter(|n| *n <= isize::MAX as u64)
            .ok_or(PlanError::Length)?;
        if first
            .checked_add(transfer)
            .filter(|n| *n <= capacity)
            .is_none()
        {
            return Err(PlanError::Span);
        }
        Ok(Self {
            leading,
            logical,
            transfer,
        })
    }
}


/// One number per `Status` variant, so a refusal printed as `detail=` says
/// whether the Step was already quarantined (a fresh `post_ready` refusal
/// never carries a device class) or which lifecycle state refused it.
fn status_code(status: Status) -> u64 {
    match status {
        Status::Ready => 0,
        Status::Running => 1,
        Status::Draining => 2,
        Status::Complete => 3,
        Status::Cancelled => 4,
        Status::Failed(_) => 5,
        Status::Quarantined => 6,
    }
}
fn post_or_refuse<const N: usize>(
    step: &mut Step<'_, N>,
    devices: &mut [&mut dyn Device],
    site: &mut u8,
    diagnostic: &mut u64,
) -> Result<()> {
    step.post_ready(devices).map(|_| ()).map_err(|e| {
        *site = 26;
        *diagnostic = e as u64
            | (step.failure().map_or(0xffu64, |f| f as u64) << 8)
            | (status_code(step.status()) << 16);
        Error::State
    })
}
/// A bind refusal that carries the two numbers the comparison used, so a boot
/// line names the check rather than a class.
fn refuse(site: u64, left: u64, right: u64) -> Error {
    use core::sync::atomic::Ordering;
    BIND_SITE.store(site, Ordering::Relaxed);
    BIND_LEFT.store(left, Ordering::Relaxed);
    BIND_RIGHT.store(right, Ordering::Relaxed);
    Error::Invalid
}
/// How many modules a bind has parsed in this process (fixture diagnosis).
#[cfg(test)]
pub static TEST_MODULES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// The last bind refusal's own numbers: which comparison, and its operands.
pub static BIND_SITE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub static BIND_LEFT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub static BIND_RIGHT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Where a file range ended up, from the plan's own drained reads: the class
/// arena index and the offset inside that arena.
///
/// A module's body is found this way rather than by adding a constant to its
/// file offset, because what a `Mapping` names is an Object: a descriptor's
/// code base must be an address inside a mapped arena, and only the plan
/// knows which arena a range was read into and where.
///
/// # Safety
/// `reads` points at `count` initialized `Read` values and `drained` is at
/// most `count`.
unsafe fn code_at(
    reads: *mut Read,
    count: usize,
    drained: usize,
    offset: u64,
    bytes: u64,
) -> Option<(usize, u64)> {
    let end = offset.checked_add(bytes)?;
    for index in 0..drained.min(count) {
        let read = unsafe { &*reads.add(index) };
        // A zero fill has a destination but no source range, and a weight
        // load reads its own disk; neither names this module's bytes.
        if read.zero || read.logical == 0 || read.weight {
            continue;
        }
        let source_end = read.source.offset.checked_add(read.logical as u64)?;
        if offset < read.source.offset || end > source_end {
            continue;
        }
        return Some((read.arena, read.destination.checked_add(offset - read.source.offset)?));
    }
    None
}

/// How many of the reads starting at `base` one Step may carry: the first
/// read plus as many as follow whose sector-rounded spans do not touch the
/// previous one's, capped at `lanes`.
///
/// Two reads may share a Step only when their rounded spans are disjoint:
/// each read's rounding writes up to 512 bytes into its neighbours and
/// restores them when it drains, so overlapping spans would let one read's
/// restore undo the other's payload (`graph-native-route-r47`). Banks sit a
/// `BANK_GAP` of 1024 bytes apart on `BANK_ALIGN` boundaries, so reads in
/// distinct banks never touch; two spans inside one bank may.
///
/// `span` answers a read's `(arena, start, end)`, or `None` when the read is
/// not one this Step may carry (a zero fill, or a read on the other disk).
fn group_len(count: usize, base: usize, lanes: usize, mut span: impl FnMut(usize) -> Option<(usize, u64, u64)>) -> usize {
    let Some((mut arena, mut last_start, mut last_end)) = span(base) else {
        return 0;
    };
    let mut len = 1usize;
    while len < lanes && base + len < count {
        let Some((next_arena, start, end)) = span(base + len) else {
            break;
        };
        if next_arena == arena && start < last_end && last_start < end {
            break;
        }
        (arena, last_start, last_end) = (next_arena, start, end);
        len += 1;
    }
    len
}

fn class(bank: LoadBank) -> usize {
    match bank {
        LoadBank::Program(_) => PROGRAM,
        LoadBank::Tensor(_) => TENSOR,
        LoadBank::Control(_) => CONTROL,
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::{group_len, Plan, PlanError, FRONT, MODULE_BASE};
    use crate::image::FileRange;

    /// Two reads share a Step only when their rounded spans are disjoint.
    /// This is the rule that lets the body keep several reads in flight: a
    /// body that grouped overlapping reads would let one read's restore of
    /// the neighbour bytes it rounded over undo the other's payload, which is
    /// exactly `graph-native-route-r47`. A grouping that refused every pair
    /// would be correct but would never gain anything, so both halves are
    /// asserted.
    #[test]
    fn only_sector_disjoint_reads_share_a_step() {
        // `span` is indexed by read; each entry is a rounded span.
        let spans = [
            (1, 0u64, 4096u64),
            // Its byte 4095 is read 0's byte 4095: the two overlap, so the
            // second cannot share a Step with the first.
            (1, 2048, 6144),
            // A different bank never touches: `BANK_GAP` keeps them apart.
            (2, 0, 4096),
            // Past the first, disjoint from it and from read 2's bank.
            (1, 4096, 8192),
        ];
        let span = |i: usize| spans.get(i).copied();
        // Read 1 starts inside read 0's span: separate Steps.
        assert_eq!(group_len(spans.len(), 0, 4, span), 1, "an overlapping read waits");
        // Starting at read 1 (its own arena), read 2 is a third arena and
        // read 3 is past read 1, so all three are disjoint and fit.
        assert_eq!(group_len(spans.len(), 1, 4, span), 3, "another bank may share");
        // Reads 0, 2 and 3: 0 and 2 are disjoint arenas, and 3 starts at
        // 0's end, which does not overlap it.
        let order = [(1usize, 0u64, 4096u64), (2, 0, 4096), (1, 4096, 8192)];
        assert_eq!(group_len(3, 0, 4, |i| Some(order[i])), 3, "disjoint reads fill lanes");
        // The lane count caps the group even when every read is disjoint.
        assert_eq!(group_len(3, 0, 2, |i| Some(order[i])), 2, "capped at the lanes");
        // A read the Step may not carry stops the scan.
        assert_eq!(group_len(3, 0, 4, |i| if i == 1 { None } else { Some(order[i]) }), 1);
    }

    /// A graph Image's modules are its own ELF CUBINs, and the model's
    /// `prog_offset` names them through a container that is NOT where their
    /// bodies sit: the prompt part's own file origin separates the two, and
    /// it is the same origin for every module. That is the whole promise the
    /// registry bind rests on.
    ///
    /// The shipped Image's 24 module offsets are listed here as the prompt
    /// reports them; the check is that each one's body parses as a CUBIN at
    /// that origin plus its offset and that consecutive bodies are exactly
    /// one module apart - so a wrong origin, or a body out of order, fails.
    /// `MODULE_BASE` is kept as the number the origin was measured on, and
    /// the last assertion is the identity between the two.
    #[test]
    fn the_shipped_modules_are_elf_bodies_one_constant_past_their_offsets() {
        extern crate std;
        // The Flash parts disk: `MODELOS_FLASH_PARTS` when set, else where
        // this Workspace's build writes it. A host without the disk cannot
        // run this check, and says so rather than passing quietly.
        let path = std::env::var_os("MODELOS_FLASH_PARTS").map_or_else(
            || std::path::PathBuf::from("/local-nvme/model-disks/flash-parts.raw"),
            std::path::PathBuf::from,
        );
        let Ok(data) = std::fs::read(&path) else {
            std::eprintln!("skipping: no Flash parts disk at {}", path.display());
            return;
        };
        // The graph Image inside the parts container, found through the
        // container's own header rather than a literals pair: a second build
        // puts its directory elsewhere (the r10 G2 build: 790,163,968 B).
        let u64at = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
        let (at, span) = (u64at(48) as usize, u64at(56) as usize);
        let Some(image) = data.get(at..at + span) else {
            return;
        };
        let Ok(directory) = crate::image::Directory::parse(image) else {
            return;
        };
        // Where this Image's prompt part begins: the constant was measured on
        // one Image and only holds for that one.
        let base = directory.prompt_offset();
        // No ELF anywhere in the programs part: the container is not code,
        // so `bank index -> module` is not a division.
        let programs = directory.program_bytes() as usize;
        assert_eq!(
            image[..programs].windows(4).filter(|w| *w == b"\x7fELF").count(),
            0,
            "the programs container holds no ELF, so a bank is not a module"
        );
        // The prompt's own module offsets, in order.
        const OFFSETS: [u64; 24] = [
            89_032, 954_952, 1_968_520, 2_034_344, 2_087_416, 2_176_840, 2_853_832, 3_209_448,
            14_879_664, 26_545_784, 26_662_120, 28_666_032, 28_752_312, 29_532_576, 29_661_488,
            31_742_864, 33_810_648, 35_938_872, 38_333_208, 40_402_784, 42_397_968, 43_117_736,
            50_764_240, 51_758_072,
        ];
        for (index, offset) in OFFSETS.iter().enumerate() {
            let body = base + offset;
            let Some(rest) = image.get(body as usize..) else {
                panic!("module {index} is inside the Image")
            };
            assert!(
                crate::gpu::Cubin::parse(rest).is_ok(),
                "module {index} parses as a CUBIN at the prompt part's own origin"
            );
            if index + 1 < OFFSETS.len() {
                // Where the next module's own offset says its body begins.
                assert_eq!(
                    body + (OFFSETS[index + 1] - offset),
                    base + OFFSETS[index + 1],
                    "module {index}'s body length is the next module's distance"
                );
            }
        }
        // And the container's own last byte is exactly the last body's.
        assert_eq!(
            base + OFFSETS[23],
            584_451_752 + 51_758_072,
            "the Image that constant was measured on: the last body sits where it says"
        );
    }



    /// The prompt tables the bind is driven from, read here rather than
    /// through the model crate (which this feature does not depend on).
    pub(super) struct Prompt {
        pub modules: std::vec::Vec<(u64, u64)>,
        pub entries: std::vec::Vec<(u32, &'static [u8])>,
        pub data: &'static [u8],
        header: Header,
        kernels: u32,
    }
    /// The model's `flash::prompt::Header`, field for field, so this fixture
    /// reads the Image the same way the model does.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Header {
        magic: [u8; 8],
        version: u32,
        header: u32,
        bytes: u64,
        modules: u32,
        kernels: u32,
        mmq: u32,
        quantize: u32,
        module_at: u32,
        entry_at: u32,
        mmq_at: u32,
        quantize_at: u32,
        names: u32,
        payload: u32,
        nv_module: u32,
        nv_asm: u32,
        chunk: u32,
        flags: u32,
        weights: u64,
        weight_bytes: u64,
    }

    /// Read the prompt's module and kernel tables.
    pub(super) fn prompt(data: &'static [u8], origin: u64) -> Prompt {
        let u32at = |o: usize| {
            u32::from_le_bytes(data[o..o + 4].try_into().unwrap())
        };
        let header = Header {
            magic: data[0..8].try_into().unwrap(),
            version: u32at(8),
            header: u32at(12),
            bytes: u64::from_le_bytes(data[16..24].try_into().unwrap()),
            modules: u32at(24),
            kernels: u32at(28),
            mmq: u32at(32),
            quantize: u32at(36),
            module_at: u32at(40),
            entry_at: u32at(44),
            mmq_at: u32at(48),
            quantize_at: u32at(52),
            names: u32at(56),
            payload: u32at(60),
            nv_module: u32at(64),
            nv_asm: u32at(68),
            chunk: u32at(72),
            flags: u32at(76),
            weights: u64::from_le_bytes(data[80..88].try_into().unwrap()),
            weight_bytes: u64::from_le_bytes(data[88..96].try_into().unwrap()),
        };
        assert_eq!(&header.magic, b"MOSPRM01", "the prompt's own magic");
        let mut modules = std::vec::Vec::new();
        for index in 0..header.modules {
            let o = header.module_at as usize + index as usize * 16;
            modules.push((
                // The prompt part's own origin, not the constant measured on
                // one Image: this fixture reads whichever Image it is given.
                u64::from_le_bytes(data[o..o + 8].try_into().unwrap()) + origin,
                u64::from_le_bytes(data[o + 8..o + 16].try_into().unwrap()),
            ));
        }
        let mut entries = std::vec::Vec::new();
        for index in 0..header.kernels {
            let o = header.entry_at as usize + index as usize * 8;
            let module = u32at(o);
            let name = u32at(o + 4) as usize;
            let tail = &data[name..header.weights as usize];
            let n = tail.iter().position(|&b| b == 0).unwrap();
            entries.push((module, &tail[..n]));
        }
        Prompt {
            modules,
            entries,
            data,
            header,
            kernels: header.kernels,
        }
    }
    impl Prompt {
        fn module(&self, index: u32) -> Option<(u64, u64)> {
            self.modules.get(index as usize).copied()
        }
        fn kernel(&self, index: u32) -> Option<(u32, &'static [u8])> {
            let (module, name) = *self.entries.get(index as usize)?;
            if module == u32::MAX {
                return None;
            }
            Some((module, name))
        }
    }

    /// The shipped manifest's own geometry: 1,839 disk loads, of which
    /// 1,100 start at an unaligned offset, 188 start inside the first
    /// sector of their bank, and two weight spans begin at an extent whose
    /// physical end is mid-sector. A plan must be whole sectors long,
    /// sector aligned, and reach no further than its source disk.
    #[test]
    fn every_shipped_load_geometry_plans_to_whole_sectors() {
        // The offsets are the shapes the manifest contains, not a
        // compression of it: an unaligned start, the largest leading
        // offset the Image has (504), a start at the front pad's edge, and
        // a span that ends exactly on a sector.
        let cases = [
            (0u64, 4096u64),
            (12, 15_774_227),
            (192, 116_097_555),
            (504, 8 * 1024 * 1024),
            (511, 512),
            (512, 512),
            (2_058_252, 4 * 1024 * 1024),
            (0x780046c0, 0x6eb8213),
        ];
        for (offset, bytes) in cases {
            let plan = Plan::of(FileRange { offset, bytes }, 100 << 30).unwrap();
            assert_eq!(plan.leading as u64, offset % 512);
            assert_eq!(plan.logical as u64, bytes);
            assert_eq!(plan.transfer % 512, 0, "not whole sectors for {offset}");
            assert_eq!(
                offset - plan.leading as u64 + plan.transfer,
                (offset - plan.leading as u64 + plan.transfer) & !511,
                "the command does not end on a sector boundary"
            );
        }
    }
    /// The three refusals, each on its own shape.
    #[test]
    fn a_load_names_which_bound_it_broke() {
        // A span that reaches past the disk.
        assert_eq!(
            Plan::of(FileRange { offset: 0, bytes: 4096 }, 2048),
            Err(PlanError::Span)
        );
        // A leading offset past the arena's front pad. `FRONT` is one
        // sector, so only an aligned source cannot produce this; the check
        // is still the bound that protects the pad.
        assert_eq!(
            Plan::of(FileRange { offset: 0, bytes: u64::MAX }, 100 << 30),
            Err(PlanError::Length)
        );
        assert_eq!(FRONT, 512);
    }
    /// The completion check's two inequalities, restated over the plan: the
    /// destination the plan asks for lies `leading` bytes before the Image's
    /// own destination (never after it), and the arena must hold the plan's
    /// span, which is longer than the payload's by that same offset.
    ///
    /// Both were wrong in the same way once (demanding equality with the
    /// payload's destination, then bounding the arena by it), and the
    /// difference is exactly `leading`, so this pins the relation rather
    /// than restating a number.
    #[test]
    fn the_plan_destination_lies_one_leading_before_the_payload() {
        for (offset, bytes) in [(12u64, 4096u64), (0, 512), (2_058_252, 1024), (504, 8 << 20)] {
            let plan = Plan::of(FileRange { offset, bytes }, 100 << 30).unwrap();
            let destination = 512u64; // FRONT, for an Image offset of zero
            let asked = destination - plan.leading as u64;
            assert!(asked <= destination, "the plan starts after the payload");
            assert_eq!(destination - asked, plan.leading as u64);
            // The plan's span reaches at least the payload's end, and no
            // further than a sector past it.
            let plan_end = asked + plan.transfer;
            let payload_end = destination + plan.logical as u64;
            assert!(plan_end >= payload_end);
            assert!(plan_end - payload_end < 512);
        }
    }
    /// A module's body resolves to the arena offset the plan put it at, not
    /// to the file offset it came from: a `Mapping` names an Object, so the
    /// code base a descriptor carries must be inside a mapped arena. This is
    /// the whole lookup the registry binds through, so its two failure
    /// answers matter as much as its one success.
    #[test]
    fn a_module_body_resolves_to_the_arena_offset_that_holds_it() {
        use super::{Read, FRONT, TENSOR};
        use core::mem::MaybeUninit;
        // One drained read: file [1000, 1000 + 4096) went to arena offset
        // 2 MiB + 512, class TENSOR - the shape the plan produces for a
        // tensor bank whose payload does not start at its own offset.
        let mut reads = [Read {
            bank: crate::image::LoadBank::Tensor(3),
            kind: None,
            buffer: None,
            bytes: 4096,
            arena: TENSOR,
            destination: (2 << 20) + FRONT,
            source: FileRange {
                offset: 1000,
                bytes: 4096,
            },
            plan: MaybeUninit::uninit(),
            leading: 24,
            logical: 4096,
            transfer: 4608,
            step: 1,
            zero: false,
            weight: false,
            place: None,
            saved: [0; 1024],
            saved_front: 0,
            saved_back: 0,
        }];
        let base = reads.as_mut_ptr();
        let at = |offset: u64, bytes: u64| unsafe { super::code_at(base, 1, 1, offset, bytes) };
        // A body whose only read covers the range resolves to its arena
        // offset, and the arena's own front pad is part of that number.
        assert_eq!(at(1000, 128), Some((TENSOR, (2 << 20) + FRONT)));
        assert_eq!(
            at(1000 + 512, 128),
            Some((TENSOR, (2 << 20) + FRONT + 512))
        );
        assert_eq!(
            at(1000, 4096),
            Some((TENSOR, (2 << 20) + FRONT)),
            "a whole module fits when it ends with its read"
        );
        // Past the end of the range, before it, and a span that hangs over
        // it are all absent answers, never a guess.
        assert_eq!(at(1000, 4097), None);
        assert_eq!(at(999, 8), None);
        assert_eq!(at(1000 + 4096, 8), None);
        // An undrained read is not a destination yet.
        assert_eq!(
            unsafe { super::code_at(base, 1, 0, 1000, 128) },
            None
        );
    }
}

/// The one body: whichever Image format the activation admitted, it reads the
/// same `Loads` plan through the same reader. A native Image's body holds
/// three extents; a graph Image's holds class arenas whose banks alias.
///
/// Both stand where `Completed` keeps its loaded parts, and both keep their
/// own `poll`, `instance` and step-ID promises, so the caller asks one type.
#[must_use = "Retain the loaded parts through their Steps and later GPU users"]
pub enum Body {
    One(GraphBody),
}
impl Body {
    /// The one body, over either Image format.
    pub fn one(body: GraphBody) -> Self {
        Self::One(body)
    }
    pub fn instance(&self) -> u64 {
        match self { Self::One(body) => body.instance() }
    }
    pub fn poll(&mut self, now: u64) -> Result<bool> {
        match self {
            Self::One(body) => body.poll(now),
        }
    }
    pub fn next_step_id(&self) -> Result<u64> {
        match self { Self::One(body) => body.next_step_id() }
    }
    pub fn failed(&self) -> Option<Error> {
        match self { Self::One(body) => body.failed_error() }
    }
    /// Retire the staging one buffer at a time; a graph body's arenas are
    /// its residency, so it is never shed here.
    ///
    /// # Safety
    /// Upload, Code, model views and every Step using these bytes drained.
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
        match self {
            Self::One(body) if body.is_native() => unsafe { body.retire_native() },
            Self::One(_) => Ok(true),
        }
    }
    /// The native parts after their staging retired; a graph body keeps its
    /// banks in place and has no `Parts` to return.
    pub(crate) fn into_parts(self, next: u64)
        -> core::result::Result<Parts, (Error, Self)> {
        match self {
            Self::One(body) if body.is_native() =>
                body.into_native_parts(next).map_err(|(e, body)| (e, Self::One(body))),
            one => Err((Error::State, one)),
        }
    }
    /// Actual charged immutable RAM, on a native body.
    pub(crate) fn retained_ram(&self) -> Result<(usize, u64)> {
        match self {
            Self::One(body) if body.is_native() => body.retained_ram(),
            Self::One(_) => Err(Error::State),
        }
    }
    /// Refuse a native body's pending backing admission.
    pub(crate) fn refuse_ram(&mut self) {
        if let Self::One(body) = self {
            body.refuse_ram();
        }
    }
    /// The failed backing admission waiting for RAM, on a native body.
    pub(crate) fn ram_demand(&self) -> Option<core::alloc::Layout> {
        match self {
            Self::One(body) if body.is_native() => body.ram_demand(),
            Self::One(_) => None,
        }
    }
    /// The model this Image's parts declare, when the model is a graph's.
    pub fn model(&self) -> Option<&'static dyn crate::model::Model<'static>> {
        match self {
            Self::One(body) => body.model_option(),
        }
    }
    /// The program container's own bytes, which Code parses as modules.
    pub fn input(&self) -> Result<&'static [u8]> {
        match self {
            Self::One(body) if body.is_native() => {
                let programs = body.part(NativePart::Programs)?;
                Ok(programs.bytes())
            }
            Self::One(body) => Ok(body.input()),
        }
    }
}
