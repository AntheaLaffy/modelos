// SPDX-License-Identifier: MIT
//! Original Native Image parts -> pinned RAM through the SAME reader and
//! DiskDevice/Move/Step. No new disk owner, copy protocol or polling loop.
use super::Parts;
use crate::{
    engine::{Device, Node, Op, Status, Step},
    image::{loading::{Loads, StagingRanges}, FileRange, NativePart, ProgramPayload},
    memory::{Move, ObjectId, Tier},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr,
};
struct Read {
    kind: NativePart,
    source: FileRange,
    buffer: Option<RamBuffer>,
    plan: MaybeUninit<Move>,
    leading: usize,
    logical: usize,
    transfer: u64,
    step: u64,
}
/// Same original RAM backing after its exact disk Step. Only logical bytes
/// belong to the immutable payload; transfer/page padding is not model data.
pub struct LoadedPart {
    pub source: FileRange,
    pub owner: &'static RamBuffer,
    leading: usize,
    logical: usize,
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
/// One retained body activation. No automatic destructor releases the reader,
/// source pin, current accepted Move, RAM or failed partial allocations.
#[must_use = "Retain original body/reader/Step owners through actual drainage or reset"]
pub struct Body {
    parts: Parts,
    metadata: Option<RamBuffer>,
    reads: *mut Read,
    count: usize,
    prepared: usize,
    current: usize,
    next: u64,
    step: Option<Step<'static, 1, 0>>,
    failed: Option<Error>,
    done: bool,
    started: u64,
    waiting_ram: Option<core::alloc::Layout>,
    reading_reported: bool,
    first_dma: Option<u64>,
    read_started: Option<u64>,
    last_dma: u64,
    read_ns: u64,
    read_bytes: u64,
}
impl Body {
    /// Consume the metadata owner's SAME reader and namespace exactly once.
    /// # Safety
    /// Serialized owner after actual metadata reads/direct-map setup. Every
    /// source/target is private and pinned through all accepted DMA and later
    /// GPU readers. Non-reused Step IDs continue from that metadata owner.
    pub unsafe fn new(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let next = parts.next_step;
        let mut body = Self {
            parts,
            metadata: None,
            reads: ptr::null_mut(),
            count: 0,
            prepared: 0,
            current: 0,
            next,
            step: None,
            failed: None,
            done: false,
            started: now,
            waiting_ram: None,
            reading_reported: false,
            first_dma: None,
            read_started: None,
            last_dma: 0,
            read_ns: 0,
            read_bytes: 0,
        };
        match body.prepare() {
            Ok(()) => Ok(body),
            Err(e) => {
                body.failed = Some(e);
                Err((e, body))
            }
        }
    }
    unsafe fn prepare(&mut self) -> Result<()> {
        // The one plan, not a second list: a native header's three extents are
        // three single-bank class loads, and this body reads that plan.
        let plan = Loads::native(self.parts.header, self.parts.source, u64::MAX)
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
    unsafe fn prepare_read(&mut self) -> Result<bool> {
        let index = self.prepared;
        if index >= self.count {
            return Err(Error::State);
        }
        let mut piece = index;
        let mut selected = None;
        for (kind, whole) in [
            (NativePart::Weights, self.parts.header.weights()),
            (NativePart::Rotary, self.parts.header.rotary()),
            (NativePart::Programs, self.parts.header.programs()),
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
            kind,
            source,
            buffer: Some(buffer),
            plan: MaybeUninit::uninit(),
            leading,
            logical,
            transfer,
            step: self.next,
        });
        self.prepared += 1;
        let read = &mut *self.reads.add(index);
        let target = read.buffer.as_ref().unwrap();
        let plan = objects::with_memory(|m| {
            m.copy_range(self.parts.source, target.lease()?, first, 0, transfer)
        })
        .map_err(|_| Error::Invalid)?;
        read.plan.write(plan);
        self.next += 1;
        Ok(true)
    }
    /// The exact failed backing admission, before any new DMA was posted.
    pub(crate) fn ram_demand(&self) -> Option<core::alloc::Layout> {
        self.waiting_ram
    }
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
    /// Actual charged immutable RAM bytes and current Object generations.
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
    /// Continue from the same pinned immutable Objects after all old GPU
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
    pub fn poll(&mut self, now: u64) -> Result<bool> {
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
        let result = unsafe { self.advance(now) };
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
    unsafe fn advance(&mut self, now: u64) -> Result<bool> {
        // One new backing per pass, at most one record ahead of the current
        // read. Disk completions and other Instances are serviced between
        // these allocations instead of preparing the whole model at once.
        if self.prepared < self.count && self.prepared <= self.current.saturating_add(1) {
            self.prepare_read()?;
        }
        if self.current == self.prepared && self.current != self.count {
            return Ok(false);
        }
        if self.current == self.count {
            let programs = self.raw_part(NativePart::Programs)?;
            let payload = ProgramPayload::new(programs.source, programs.bytes())
                .map_err(|_| Error::Invalid)?;
            payload
                .validate(&self.parts.directory)
                .map_err(|_| Error::Invalid)?;
            for index in 0..self.parts.directory.metadata().program_count {
                let program = self
                    .parts
                    .directory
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
            crate::log::role_hex(self.parts.instance);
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
        let completion = self.parts.disk.poll()?;
        if completion.is_some() || self.parts.disk.in_flight() {
            self.first_dma.get_or_insert(now);
            self.read_started.get_or_insert(now);
        }
        if !self.reading_reported && (completion.is_some() || self.parts.disk.in_flight()) {
            // Once per body, after the original transport accepted data.
            // Serial positions can then place SSE events inside activation.
            crate::log::write_str(c"ROLE_NATIVE_BODY reading instance=".as_ptr().cast());
            crate::log::role_hex(self.parts.instance);
            crate::log::write_str(c" disk_step=".as_ptr().cast());
            crate::log::role_hex(read.step);
            crate::log::write_str(c"; original_transport_accepted\n".as_ptr().cast());
            self.reading_reported = true;
        }
        if let Some(completion) = completion {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [&mut self.parts.disk])?;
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
        let buffer = read.buffer.as_ref().ok_or(Error::State)?;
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
        .map_err(|_| Error::Stale)?;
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
            if read.kind == kind {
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
    /// Identity of the stationary read records, pinned Image and registered
    /// Instance. A movable Body handle does not change these owners.
    pub(super) fn upload_identity(&self) -> Result<(ObjectId, ObjectId, u64)> {
        Ok((
            self.metadata.as_ref().ok_or(Error::State)?.object(),
            self.parts.source.object(),
            self.parts.instance,
        ))
    }
    /// An original disk Move still owns accepted DMA. Observation only;
    /// it grants no access to a source that has not passed `fenced_part`.
    pub fn disk_in_flight(&self) -> bool {
        self.parts.disk.in_flight()
    }
    /// Declared count, without granting access to any unwritten source bytes.
    pub fn piece_count(&self, kind: NativePart) -> Result<usize> {
        StagingRanges::new(kind, self.source(kind))?.len()
    }
    /// One immutable source only after its exact Disk Step drained. Later
    /// sources may still be device-writable, so no whole-Body view is returned.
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
        if read.kind != kind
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
            NativePart::Weights => self.parts.header.weights(),
            NativePart::Rotary => self.parts.header.rotary(),
            NativePart::Programs => self.parts.header.programs(),
        }
    }
    /// Number of fully fenced staging pieces for this exact logical part.
    pub fn part_count(&self, kind: NativePart) -> Result<usize> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        Ok((0..self.prepared)
            .filter(|&i| unsafe { (*self.reads.add(i)).kind == kind })
            .count())
    }
    /// Same immutable charged source, never a fabricated contiguous CPU view.
    pub fn part_at(&self, kind: NativePart, index: usize) -> Result<LoadedPart> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        let i = (0..self.prepared)
            .filter(|&i| unsafe { (*self.reads.add(i)).kind == kind })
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
        self.parts.instance
    }
    /// Same admitted directory for the subsequent binding factory.
    pub fn directory(&self) -> Result<crate::image::NativeDirectory<'static>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        Ok(self.parts.directory)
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
    pub fn phase(&self) -> &'static str {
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
            NativePart::Weights => "weights",
            NativePart::Rotary => "rotary",
            NativePart::Programs => "programs",
        }
    }
    /// Retire opaque payload staging only after every GPU source reader retired.
    /// # Safety
    /// Upload, code, model views and every original Step using these bytes are
    /// drained and will never read them again; retain refusal ownership.
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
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
    pub(crate) fn into_parts(self, next: u64) -> core::result::Result<Parts, (Error, Self)> {
        if self.metadata.is_some() || self.prepared != 0 || self.step.is_some() {
            return Err((Error::State, self));
        }
        let mut parts = self.parts;
        parts.next_step = next;
        Ok(parts)
    }
}
