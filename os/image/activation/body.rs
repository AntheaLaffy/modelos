// SPDX-License-Identifier: MIT
//! One loader for either Image format: its parts into pinned RAM through the
//! SAME reader and DiskDevice/Move/Step. A native header names three extents;
//! a graph directory names banks that alias each other, so each class gets one
//! arena. Both end as the same `<bank, destination, source>` plan (`Loads`),
//! and one bounded transfer lifecycle reads every projected record.
use super::Parts;
use crate::{
    engine::{Device, Node, Op, Status, Step},
    image::{
        loading::{ImageLoads, LoadBank, LoadSource, Loads, StagingRanges},
        FileRange, ModelSource, NativeDirectory, NativeHeader, NativePart, ProgramPayload,
    },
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
/// A native Image's body, as the one `Body` above stages it.
pub type Placed = Body;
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
    /// The neighbours' bytes this read's sector rounding overwrote, kept with
    /// the read rather than with the body: two reads in flight at once each
    /// round their own ends, so the saved bytes belong to the one that
    /// overwrote them. `[0..512)` is the front, `[512..1024)` the back.
    saved: [u8; 1024],
    saved_front: usize,
    saved_back: usize,
    /// This load's node in the body's Step, `NO_NODE` until it is appended.
    node: u16,
    /// Its node fenced and its neighbours' bytes are restored.
    finished: bool,
}

impl Read {
    /// A private piece's transfer starts at its backing origin; an aliased
    /// arena transfer starts at the sector before its logical payload.
    fn target_offset(&self) -> Result<u64> {
        if self.buffer.is_some() {
            Ok(0)
        } else {
            self.destination
                .checked_sub(self.leading as u64)
                .ok_or(Error::Invalid)
        }
    }

    /// Only the exact drained node permits inspection/restoration of bytes
    /// rounded outside this payload. An accepted or unrelated fence cannot
    /// release those neighbours for the next alias read.
    unsafe fn finish(
        &self,
        step: &Step<'_, BODY_NODES>,
        target_buffer: &RamBuffer,
        site: &mut u8,
        diagnostic: &mut u64,
        span: &mut u64,
        extent_bytes: &mut u64,
    ) -> Result<()> {
        let read = self;
        // This load's own node, once its Op fenced; the rest of the Step may
        // still be in flight.
        let node = step.completed_node(read.node).map_err(|e| {
            *site = 27;
            *diagnostic = e as u64;
            Error::Stale
        })?;
        let plan: &'static Move = unsafe { &*read.plan.as_ptr() };
        if step.id() != read.step
            || !step.batch().is_empty()
            || !matches!(node.op, Op::Move { plan: p } if ptr::eq(p, plan))
        {
            return Err(Error::Stale);
        }
        let expected_offset = read.target_offset()?;
        objects::with_memory(|m| {
            let object = m.get(target_buffer.object())?;
            if object.location.tier != Tier::Ram {
                *site = 31;
                return Err(crate::memory::Error::Stale);
            }
            let target = plan
                .destination()
                .address
                .checked_sub(object.location.address)
                .ok_or(crate::memory::Error::Stale)?;
            if target != expected_offset {
                *site = 32;
                *span = target;
                *extent_bytes = expected_offset;
                return Err(crate::memory::Error::Stale);
            }
            if plan.object().bytes != read.transfer {
                *site = 33;
                *span = plan.object().bytes;
                *extent_bytes = read.transfer;
                return Err(crate::memory::Error::Stale);
            }
            if expected_offset
                .checked_add(read.transfer)
                .is_none_or(|end| end > object.bytes)
            {
                *site = 34;
                *span = read.transfer;
                *extent_bytes = object.bytes;
                return Err(crate::memory::Error::Stale);
            }
            Ok(())
        })
        .map_err(|error| {
            *diagnostic = error as u64;
            Error::Stale
        })?;
        // The neighbours' bytes the transfer's rounding overwrote.
        {
            let base = target_buffer.pointer();
            let start = expected_offset as usize;
            let end = (read.destination + read.bytes) as usize;
            core::ptr::copy_nonoverlapping(read.saved.as_ptr(), base.add(start), read.saved_front);
            core::ptr::copy_nonoverlapping(
                read.saved.as_ptr().add(512),
                base.add(end),
                read.saved_back,
            );
        }
        Ok(())
    }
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
        source: FileRange {
            offset: 0,
            bytes: transfer,
        },
        plan: MaybeUninit::uninit(),
        leading,
        logical,
        transfer,
        step,
        zero: false,
        weight: false,
        saved: [0; 1024],
        saved_front: 0,
        saved_back: 0,
        node: u16::MAX,
        finished: false,
    }
}

impl Body {
    /// Project this Image's admitted directory into the common load records.
    /// The source keeps its own model/alias geometry; every transfer is driven
    /// by this Body's one bounded Step lifecycle.
    pub unsafe fn new(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        match parts.directory {
            super::ParsedParts::Native(..) => Self::from_extents(parts, now),
            super::ParsedParts::Graph(..) => Self::from_banks(parts, now),
        }
    }
    /// Consume the metadata owner's SAME reader and namespace exactly once.
    /// # Safety
    /// Serialized owner after actual metadata reads/direct-map setup. Every
    /// source/target is private and pinned through all accepted DMA and later
    /// GPU readers. Non-reused Step IDs continue from that metadata owner.
    unsafe fn from_extents(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let _next = parts.next_step;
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
            // The read table has accepted no I/O. Like payload staging, its
            // RAM/record shortage is admission pressure, not an Image failure.
            Err(Error::Capacity) if body.waiting_ram.is_some() && body.metadata.is_none() => {
                Ok(body)
            }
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
        let mut loads = [(
            NativePart::Weights,
            FileRange {
                offset: 0,
                bytes: 0,
            },
        ); 3];
        for (index, kind) in [
            NativePart::Weights,
            NativePart::Rotary,
            NativePart::Programs,
        ]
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
        let layout = core::alloc::Layout::from_size_align(bytes, align_of::<Read>())
            .map_err(|_| Error::Capacity)?;
        self.metadata = match RamBuffer::allocate(4, bytes as u64, layout.align() as u64) {
            Ok(buffer) => Some(buffer),
            Err(error @ (crate::memory::Error::NoSpace | crate::memory::Error::Capacity)) => {
                if self.waiting_ram != Some(layout) {
                    super::retirement::refusal(c"body_read_metadata", error, None, bytes as u64);
                }
                self.waiting_ram = Some(layout);
                self.staging_refusal = Some(objects::with_memory(|memory| {
                    (
                        bytes as u64,
                        layout.align() as u64,
                        memory.stats(Tier::Ram).free_bytes,
                        memory
                            .largest_free_aligned(Tier::Ram, layout.align() as u64)
                            .unwrap_or(0),
                        memory.occupancy().1 as u64,
                        0,
                    )
                }));
                return Err(Error::Capacity);
            }
            Err(_) => return Err(Error::Engine),
        };
        self.waiting_ram = None;
        self.staging_refusal = None;
        self.reads = self.metadata.as_ref().unwrap().pointer().cast::<Read>();
        Ok(())
    }
    /// One staging piece's sector-aligned read and its RAM backing: the
    /// bytes before its first byte in its first sector, the transfer, the
    /// backing it is read into and that backing's alignment.
    fn staging(source: FileRange) -> Result<(usize, u64, u64, u64)> {
        let first = source.offset & !511;
        let leading = (source.offset - first) as usize;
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
        Ok((leading, transfer, backing, alignment))
    }
    /// The RAM a native body reads its Image into: every staging piece's
    /// backing (`staging`), as its reads allocate them. `None` for a graph
    /// body, whose arenas its directory sizes.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn ram_need(&self) -> Option<u64> {
        let header = self.bag_header?;
        let mut need = 0u64;
        for (kind, whole) in [
            (NativePart::Weights, header.weights()),
            (NativePart::Rotary, header.rotary()),
            (NativePart::Programs, header.programs()),
        ] {
            let ranges = StagingRanges::new(kind, whole).ok()?;
            for index in 0..ranges.len().ok()? {
                let (_, _, backing, _) = Self::staging(ranges.get(index).ok()?).ok()?;
                need = need.checked_add(backing)?;
            }
        }
        Some(need)
    }
    /// Reserve the original native staging geometry before accepting I/O.
    /// A byte-only hold does not protect aligned extents or Object records.
    /// On refusal, every unposted backing goes back; an existing read's
    /// targets are never replaced or released by this admission.
    pub(crate) unsafe fn reserve_native_ram(&mut self) -> Result<bool> {
        if !self.is_native()
            || self.prepared != 0
            || self.step.is_some()
            || !self.reserved_ram.is_empty()
        {
            return Ok(true);
        }
        if self.metadata.is_none() {
            match self.prepare_native_parts() {
                Ok(()) => {}
                Err(Error::Capacity) if self.waiting_ram.is_some() => return Ok(false),
                Err(error) => return Err(error),
            }
        }
        let asks = Self::native_staging_asks(self.header_of());
        Self::reserve_pieces(
            &mut self.reserved_ram,
            &mut self.waiting_ram,
            &mut self.staging_refusal,
            asks,
        )
    }
    /// Exactly the original ordered staging requests, shared by reservation
    /// and the retained queue's room check. Each RamBuffer needs one aligned
    /// extent, unlike a KV whose backing may split.
    fn native_staging_asks(header: NativeHeader) -> impl Iterator<Item = Result<(u64, u64)>> {
        [
            (NativePart::Weights, header.weights()),
            (NativePart::Rotary, header.rotary()),
            (NativePart::Programs, header.programs()),
        ]
        .into_iter()
        .flat_map(|(kind, whole)| {
            let ranges = StagingRanges::new(kind, whole);
            let count = ranges
                .as_ref()
                .map_err(|e| *e)
                .and_then(|r| r.len())
                .unwrap_or(1);
            (0..count).map(move |index| {
                let range = ranges.as_ref().map_err(|e| *e)?.get(index)?;
                Self::staging(range).map(|(_, _, bytes, alignment)| (bytes, alignment))
            })
        })
    }
    pub(crate) fn staging_room_asks(&self) -> Result<alloc::vec::Vec<(Tier, crate::memory::Ask)>> {
        if self.prepared != 0 || self.step.is_some() || !self.reserved_ram.is_empty() {
            return Err(Error::State);
        }
        if !self.is_native() {
            let requests = self.graph_ram_asks()?;
            let mut asks = alloc::vec::Vec::new();
            asks.try_reserve(4).map_err(|_| Error::Capacity)?;
            for index in graph_arena_order(&requests).into_iter().chain(core::iter::once(3)) {
                asks.push((Tier::Ram, requests[index].into()));
            }
            return Ok(asks);
        }
        let mut asks = alloc::vec::Vec::new();
        asks.try_reserve(self.count + usize::from(self.metadata.is_none()))
            .map_err(|_| Error::Capacity)?;
        if self.metadata.is_none() {
            let bytes = self
                .count
                .checked_mul(size_of::<Read>())
                .filter(|n| *n != 0)
                .ok_or(Error::Capacity)?;
            asks.push((Tier::Ram, (bytes as u64, align_of::<Read>() as u64).into()));
        }
        for ask in Self::native_staging_asks(self.header_of()) {
            asks.push((Tier::Ram, ask?.into()));
        }
        Ok(asks)
    }
    /// Mandatory graph arenas and the read table, before any target or I/O.
    fn graph_ram_asks(&self) -> Result<[(u64, u64); 4]> {
        if self.is_native()
            || self.waiting_ram.is_none()
            || self.metadata.is_some()
            || self.step.is_some()
            || self.prepared != 0
            || self.arenas.iter().any(|a| a.buffer.is_some())
        {
            return Err(Error::State);
        }
        graph_ram_requests(self.arenas.each_ref().map(|a| a.bytes), self.count)
    }
    /// Same ordered preflight the constructor uses, without accepting I/O.
    pub(crate) fn graph_ram_needs_room(&self) -> Result<bool> {
        let asks = self.graph_ram_asks()?;
        unsafe {
            objects::with_memory(|memory| {
                memory.needs_room_for_asks(
                    Tier::Ram,
                    graph_arena_order(&asks)
                        .into_iter()
                        .chain(core::iter::once(3))
                        .map(|i| Ok(asks[i].into())),
                )
            })
        }
        .map_err(|_| Error::Capacity)
    }

    unsafe fn reserve_pieces(
        held: &mut alloc::vec::Vec<Option<RamBuffer>>,
        waiting: &mut Option<core::alloc::Layout>,
        refusal: &mut Option<(u64, u64, u64, u64, u64, u64)>,
        asks: impl IntoIterator<Item = Result<(u64, u64)>>,
    ) -> Result<bool> {
        for ask in asks {
            let (bytes, alignment) = ask?;
            let layout = core::alloc::Layout::from_size_align(bytes as usize, alignment as usize)
                .map_err(|_| Error::Capacity)?;
            let allocation = if held.try_reserve(1).is_err() {
                Err(crate::memory::Error::Capacity)
            } else {
                RamBuffer::allocate(4, bytes, alignment)
            };
            match allocation {
                Ok(buffer) => held.push(Some(buffer)),
                Err(crate::memory::Error::NoSpace | crate::memory::Error::Capacity) => {
                    *waiting = Some(layout);
                    *refusal = Some(objects::with_memory(|m| {
                        (
                            bytes,
                            alignment,
                            m.stats(Tier::Ram).free_bytes,
                            m.largest_free_aligned(Tier::Ram, alignment).unwrap_or(0),
                            m.occupancy().1 as u64,
                            held.len() as u64,
                        )
                    }));
                    for buffer in held.iter_mut() {
                        super::retirement::buffer(buffer)?;
                    }
                    held.clear();
                    return Ok(false);
                }
                Err(_) => return Err(Error::Engine),
            }
        }
        *waiting = None;
        *refusal = None;
        Ok(true)
    }
    pub(crate) fn staging_refusal(&self) -> Option<(u64, u64, u64, u64, u64, u64)> {
        self.staging_refusal
    }
    /// The RAM budget admitted this body's whole need before its first read
    /// (`policy::budget::admit_ram`): its admission deadline counts from
    /// here, not from the wait before it.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn admitted(&mut self, now: u64) {
        if self.prepared == 0 && self.step.is_none() {
            self.started = now;
        }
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
        let logical = usize::try_from(source.bytes).map_err(|_| Error::Capacity)?;
        let (leading, transfer, backing, alignment) = Self::staging(source)?;
        let demand = core::alloc::Layout::from_size_align(backing as usize, alignment as usize)
            .map_err(|_| Error::Capacity)?;
        let reserved = self.reserved_ram.get_mut(index).and_then(Option::take);
        let buffer = match reserved
            .map(Ok)
            .unwrap_or_else(|| RamBuffer::allocate(4, backing, alignment))
        {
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
            saved: [0; 1024],
            saved_front: 0,
            saved_back: 0,
            node: u16::MAX,
            finished: false,
        });
        self.prepared += 1;
        self.next += 1;
        Ok(true)
    }
    /// for drainage/reset rather than fabricating a read or freeing its target.
    /// This is valid only after every source read has fenced.
    pub(crate) fn retained_ram(&self) -> Result<(usize, u64)> {
        if !self.is_native() {
            if !self.done || self.step.is_some() {
                return Err(Error::State);
            }
            let mut count = 0;
            let mut bytes = 0;
            for buffer in self
                .arenas
                .iter()
                .filter_map(|arena| arena.buffer.as_ref())
                .chain(self.resident.buffers())
                .chain(self.metadata.iter())
            {
                count += 1;
                bytes += buffer.physical().bytes;
            }
            return Ok((count, bytes));
        }
        if !self.done || self.failed.is_some() || self.prepared != self.count || self.step.is_some()
        {
            return Err(Error::State);
        }
        let mut count = 0usize;
        let mut bytes = 0u64;
        for index in 0..self.prepared {
            let read = unsafe { &*self.reads.add(index) };
            // A dropped weights' copy (`drop_copy`) holds nothing.
            let Some(buffer) = read.buffer.as_ref() else {
                if read.kind == Some(NativePart::Weights) {
                    continue;
                }
                return Err(Error::State);
            };
            let object = unsafe { objects::with_memory(|m| m.get(buffer.object())) }
                .map_err(|_| Error::Stale)?;
            if object.location.tier != Tier::Ram
                || object.location.address != buffer.physical().address
                || object.bytes < read.transfer
            {
                return Err(Error::Stale);
            }
            count += 1;
            bytes = bytes.checked_add(object.bytes).ok_or(Error::Capacity)?;
        }
        Ok((count, bytes))
    }
    /// The weights' staging this native body still holds after its reads:
    /// the copy a wake after a park uploads from instead of reading the
    /// weight disk (`Upload` copies each piece). The rotary table and the
    /// programs are not part of it: Code reads its modules from the
    /// programs. 0 for a graph body, whose arenas its model reads.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn copy_bytes(&self) -> u64 {
        if !self.is_native() || !self.done || self.failed.is_some() {
            return 0;
        }
        (0..self.prepared)
            .map(|index| unsafe { &*self.reads.add(index) })
            .filter(|read| read.kind == Some(NativePart::Weights))
            .filter_map(|read| read.buffer.as_ref())
            .map(|buffer| buffer.physical().bytes)
            .sum()
    }
    /// Whether this body dropped that copy (`drop_copy`): a wake can then
    /// read the weights only from the weight disk again.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn copy_dropped(&self) -> bool {
        self.is_native()
            && self.done
            && (0..self.prepared).any(|index| {
                let read = unsafe { &*self.reads.add(index) };
                read.kind == Some(NativePart::Weights) && read.buffer.is_none()
            })
    }
    /// Free the weights' copy (`copy_bytes`) while the Instance keeps
    /// serving from its uploaded weights. Its Upload's copy-source mappings
    /// retire first (`Upload::release_source`), and the ledger refuses a
    /// free under a live mapping (`Busy`), so nothing a GPU reader maps
    /// goes. Returns the bytes freed.
    /// # Safety
    /// No Step or CPU reader uses the weights' staging any more.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) unsafe fn drop_copy(&mut self) -> Result<u64> {
        if !self.is_native() || !self.done || self.failed.is_some() || self.step.is_some() {
            return Err(Error::State);
        }
        let mut bytes = 0u64;
        for index in 0..self.prepared {
            let read = &mut *self.reads.add(index);
            if read.kind != Some(NativePart::Weights) {
                continue;
            }
            let Some(size) = read.buffer.as_ref().map(|buffer| buffer.physical().bytes) else {
                continue;
            };
            super::retirement::buffer(&mut read.buffer)?;
            bytes = bytes.saturating_add(size);
        }
        Ok(bytes)
    }
    /// Quiet graph RAM admission for owner protocol tests. The source lease,
    /// arena asks and wait cursor are real; no graph parser, DMA or GPU is simulated.
    #[cfg(test)]
    pub(crate) fn graph_ram_fixture(parts: Parts, arenas: [u64; 3], reads: usize) -> Self {
        let mut body = Self::without_handoff(parts, 0);
        body.failed = None;
        body.count = reads;
        for (arena, bytes) in body.arenas.iter_mut().zip(arenas) {
            arena.bytes = bytes;
        }
        let asks = graph_ram_requests(arenas, reads).unwrap();
        body.waiting_ram = Some(
            core::alloc::Layout::from_size_align(asks.iter().map(|a| a.0 as usize).sum(), 2 << 20)
                .unwrap(),
        );
        body
    }

    #[cfg(test)]
    pub(crate) fn source_object_fixture(&self) -> ObjectId {
        self.source.object()
    }

    /// A drained native staging piece; only disk completion is simulated.
    #[cfg(test)]
    pub(crate) unsafe fn parked_piece_fixture(parts: Parts) -> Self {
        let mut body = Self::new(parts, 0).ok().unwrap();
        let buffer = RamBuffer::allocate(4, 4096, 4096).unwrap();
        let mut read = one_read(buffer, 0, 4096, 4096, body.next);
        read.kind = Some(NativePart::Weights);
        read.source = FileRange {
            offset: body.source(NativePart::Weights).offset,
            bytes: 4096,
        };
        body.reads.write(read);
        body.prepared = 1;
        body.count = 1;
        body.current = 1;
        body.done = true;
        body
    }
    /// Drive the real copy device while the drained disk is absent in a host test.
    #[cfg(test)]
    pub(crate) fn gpu_pass_fixture(&mut self) -> Result<()> {
        struct DrainedDisk;
        impl Device for DrainedDisk {
            fn post(
                &mut self,
                _: crate::resources::Ticket,
                _: &Op<'_>,
                _: &[crate::Work],
            ) -> Result<crate::resources::Posted> {
                Err(Error::State)
            }
            fn poll(&mut self) -> Result<Option<crate::resources::Completion>> {
                Ok(None)
            }
        }
        let step = self.step.as_mut().ok_or(Error::State)?;
        let gpu = self.gpu.as_mut().ok_or(Error::State)?;
        if let Some(completion) = gpu.poll()? {
            step.complete(1, completion)?;
        }
        step.post_ready(&mut [&mut DrainedDisk, gpu])?;
        Ok(())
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
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.done {
            return Ok(true);
        }
        // Admission has posted no read and owns no read table yet. The
        // owner reclaims/reserves via reserve_native_ram before its watchdog
        // starts (admitted resets started at that boundary).
        if self.is_native() && self.metadata.is_none() && self.waiting_ram.is_some() {
            return Ok(false);
        }
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(step) = self.step.as_mut() {
                step.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let result = (|| unsafe {
            // A directory projects aliases into arenas; an extent header
            // projects bounded private pieces. Neither owns a transfer loop.
            if self.waiting_ram.is_some() {
                if let Some(directory) = self.directory {
                    self.prepare(&directory)?;
                }
            }
            if self.step.is_some() {
                self.first_move.get_or_insert(now);
                self.last_move = self.last_move.max(now);
            }
            self.advance(now)
        })();
        if let Err(error) = result {
            self.failed = Some(error);
            if let Some(step) = self.step.as_mut() {
                if !step.is_drained() {
                    step.quarantine();
                }
            }
        }
        result
    }

    /// Final executable validation is a declared-payload property, after
    /// the common transfer loop drained every read. It posts no device work.
    unsafe fn finish_body(&mut self) -> Result<bool> {
        if self.native_directory.is_some() {
            let programs = self.raw_part(NativePart::Programs)?;
            let payload = ProgramPayload::new(programs.source, programs.bytes())
                .map_err(|_| Error::Invalid)?;
            payload
                .validate(&self.native_directory.ok_or(Error::State)?)
                .map_err(|_| Error::Invalid)?;
            for index in 0..self
                .native_directory
                .ok_or(Error::State)?
                .metadata()
                .program_count
            {
                let program = self
                    .native_directory
                    .ok_or(Error::State)?
                    .program(index)
                    .map_err(|_| Error::Invalid)?;
                crate::gpu::Cubin::parse(payload.module(program).map_err(|_| Error::Invalid)?)
                    .map_err(|_| Error::Invalid)?;
            }
            use crate::log::{role_hex, write_str};
            write_str(
                c"ROLE_NATIVE_BODY disk_io_complete instance="
                    .as_ptr()
                    .cast(),
            );
            role_hex(self.instance);
            write_str(c" logical_transfer_bytes=".as_ptr().cast());
            role_hex(self.read_bytes);
            write_str(c" first_accepted_ns=".as_ptr().cast());
            role_hex(self.first_dma.ok_or(Error::State)?);
            write_str(c" last_fenced_ns=".as_ptr().cast());
            role_hex(self.last_dma);
            write_str(c" elapsed_ns=".as_ptr().cast());
            role_hex(self.last_dma.saturating_sub(self.first_dma.unwrap()));
            write_str(c" read_steps_ns=".as_ptr().cast());
            role_hex(self.read_ns);
            write_str(c"; pinned_destination_dma_no_scratch\n".as_ptr().cast());
        }
        self.done = true;
        Ok(true)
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
    /// Retire opaque payload staging only after every GPU source reader retired.
    /// # Safety
    /// Upload, code, model views and every original Step using these bytes are
    /// drained and will never read them again; retain refusal ownership.
    pub(crate) unsafe fn retire_native(&mut self) -> Result<bool> {
        // A native Step waits open for Upload's Moves. With no copy engine
        // attached and every load finished, nothing else will join it: it
        // seals here so a body whose Upload never ran can still retire.
        if let Some(step) = self.step.as_mut() {
            if !self.sealed
                && self.gpu.is_none()
                && self.current == self.count
                && step.seal().is_ok()
            {
                self.sealed = true;
            }
        }
        if self
            .step
            .as_ref()
            .is_some_and(|s| s.status() != Status::Complete)
        {
            return Err(Error::State);
        }
        self.step = None;
        if let Some(buffer) = self.reserved_ram.iter_mut().find(|buffer| buffer.is_some()) {
            super::retirement::buffer(buffer)?;
            return Ok(false);
        }
        self.reserved_ram.clear();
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
        if self.metadata.is_some()
            || self.prepared != 0
            || self.step.is_some()
            || self.reserved_ram.iter().any(Option::is_some)
        {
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
    /// Retire one original backing per pass after Code, model views and all
    /// Graph residency aliases have drained and retired.
    ///
    /// # Safety
    /// Upload, Code, model views and every Step using these bytes drained.
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
        if self.is_native() {
            unsafe { self.retire_native() }
        } else {
            // A Step no GPU stage joined seals here, as a native one does.
            if let Some(step) = self.step.as_mut() {
                if !self.sealed
                    && self.gpu.is_none()
                    && self.current == self.count
                    && step.seal().is_ok()
                {
                    self.sealed = true;
                }
            }
            if self
                .step
                .as_ref()
                .is_some_and(|step| step.status() != Status::Complete)
            {
                return Err(Error::State);
            }
            self.step = None;
            if let Some(fill) = self.fill.as_mut() {
                if !fill.retire()? {
                    return Ok(false);
                }
                self.fill = None;
            }
            if let Some(reader) = self.retained.as_mut() {
                if !reader.retire()? {
                    return Ok(false);
                }
                self.retained = None;
            }
            if let Some(model) = self.model {
                if !model.drain_weights()? {
                    return Ok(false);
                }
                self.retained = model.release_weights()?;
                self.model = None;
                if self.retained.is_some() {
                    return Ok(false);
                }
            }
            if let Some(disk) = self.weight_disk.as_mut() {
                if !disk.retire()? {
                    return Ok(false);
                }
                self.weight_disk = None;
            }
            // No model views, source Moves or GPU aliases still borrow these
            // original class/cache buffers. Release one per owner pass.
            for arena in &mut self.arenas {
                if arena.buffer.is_some() {
                    super::retirement::buffer(&mut arena.buffer)?;
                    return Ok(false);
                }
            }
            if self.resident.retire_next()? {
                return Ok(false);
            }
            super::retirement::buffer(&mut self.metadata)?;
            self.reads = ptr::null_mut();
            self.count = 0;
            self.current = 0;
            self.prepared = 0;
            Ok(true)
        }
    }
    /// Return the same format's original reader after its backing retired.
    pub(crate) fn into_parts(self, next: u64) -> core::result::Result<Parts, (Error, Self)> {
        if self.is_native() {
            self.into_native_parts(next)
        } else {
            if self.step.is_some()
                || self.metadata.is_some()
                || self.model.is_some()
                || self.retained.is_some()
                || self.weight_disk.is_some()
                || self.fill.is_some()
                || self.arenas.iter().any(|a| a.buffer.is_some())
                || !self.resident.is_empty()
            {
                return Err((Error::State, self));
            }
            let Some(directory) = self.directory else {
                return Err((Error::State, self));
            };
            Ok(Parts {
                disk: self.disk,
                source: self.source,
                directory: super::ParsedParts::Graph(directory),
                graph: None,
                next_step: next,
                instance: self.instance,
            })
        }
    }
    /// The program container's own bytes, which Code parses as modules.
    pub fn input_bytes(&self) -> Result<&'static [u8]> {
        if self.is_native() {
            Ok(self.part(NativePart::Programs)?.bytes())
        } else {
            Ok(self.input())
        }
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
pub struct Body {
    disk: SourceDisk,
    source: &'static crate::memory::Lease,
    segment: ModelSource,
    metadata: Option<RamBuffer>,
    /// The metadata disk's admitted extent, which the plan is bounded by.
    disk_object: ObjectId,
    /// The initializer part, which bounds a payload read.
    part: FileRange,
    arenas: [Arena; 3],
    /// The resident Experts (`memory::tier::resident`): the model's in-place
    /// cache, a VRAM prefix and a RAM suffix.
    resident: crate::memory::tier::resident::Resident,
    /// The weight source device, brought up only when the plan names one.
    weight_disk: Option<SourceDisk>,
    /// The reader over it, when the model handed it back.
    retained: Option<WeightReader>,
    /// The cache fill's reads, nodes of this Step on the weight lanes.
    fill: Option<crate::disk::weights::StepReader>,
    reads: *mut Read,
    count: usize,
    current: usize,
    next: u64,
    /// The body's one Step (design: "Activating a model is itself a Step of
    /// disk and DMA Ops"): every load is a node of it, appended once it is
    /// safe to post (`append_ready`). Device 0 is the Image's own disk and
    /// the weight disk's lanes follow.
    step: Option<alloc::boxed::Box<Step<'static, BODY_NODES>>>,
    /// Loads appended to the Step, a prefix of the plan.
    appended: usize,
    /// Whether the Step was sealed after its last load.
    sealed: bool,
    /// The weight lane the next weight load goes to.
    weight_lane: usize,
    /// The channel's copy engine while Upload's Moves are nodes of this
    /// Step (device `1 + weight lanes`): a native Image's loads and its
    /// copies into VRAM are one Step of disk and DMA Ops.
    gpu: Option<crate::gpu::device::mover::Mover<'static, 'static>>,
    /// Reads whose backing is allocated and whose `Move` is written. A
    /// graph body prepares every one in `prepare`; a native body prepares
    /// them one ahead so a 1.5 GiB payload never holds RAM all at once.
    prepared: usize,
    /// The backing admission a native read is waiting on, so the Engine can
    /// shed a drained parked body's RAM and retry.
    waiting_ram: Option<core::alloc::Layout>,
    /// Original native staging backings, reserved before the first read and
    /// consumed by the existing one-ahead read cursor in source order.
    reserved_ram: alloc::vec::Vec<Option<RamBuffer>>,
    // Failed bytes/alignment, free bytes, largest aligned span, free records
    // and pieces already charged at refusal (before the unposted rollback).
    staging_refusal: Option<(u64, u64, u64, u64, u64, u64)>,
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

/// The cache fill's reads through the body's Step.
struct Fill<'r> {
    reader: &'r mut crate::disk::weights::StepReader,
    step: &'r mut BodyStep,
}
impl crate::memory::tier::resident::SlotReads for Fill<'_> {
    unsafe fn landed(&mut self) -> Result<Option<u32>> {
        self.reader.landed(self.step)
    }
    fn free(&self) -> bool {
        self.reader.free()
    }
    fn busy(&self) -> bool {
        self.reader.busy()
    }
    unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
        self.reader.read(self.step, source, to, tag)
    }
}

/// The source disk and the weight reader over it, and the pad a load plans
/// with: all four are `os`'s, re-exported where this module's users look.
#[cfg(feature = "kernel")]
pub use crate::disk::weights::{
    Plan, PlanError, ReaderLane, SourceDisk, WeightReader, FRONT, LANES, READER_BOUNCE,
};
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
use crate::model::MAX_CACHE_CHUNKS;
/// RAM the cache leaves free for the activation's later stages.
const CACHE_RESERVE: u64 = 4 << 30;
/// The most loads one body carries, each a node of its one Step: Flash's
/// shipped Image has 1,839.
/// A graph Image's cache fill adds three reads a resident slot, a copy a
/// VRAM chunk and one a VRAM bank: Flash's shipped Image needs about
/// 44,000 (2,106 loads; its fill stopped at `Capacity` a third of the way
/// through at 16,384, `bench-flash-prefill-1client-1795306916096388985`).
/// A node index is a `u16`, so this is the most one Step can hold.
pub(crate) const BODY_NODES: usize = 1 << 16;
/// The body's one activation Step.
pub(crate) type BodyStep = Step<'static, BODY_NODES>;

/// The cache's immutable layout survives a pre-I/O RAM admission wait.
/// Retry only the unadmitted suffix; replaying chunk zero into Resident's
/// consecutive-slot cursor is a malformed layout, not memory pressure.
fn graph_cache_layout(
    resident: &mut crate::memory::tier::resident::Resident,
    slots: u32,
    mut chunk: impl FnMut(usize) -> Result<Option<crate::memory::tier::resident::CacheChunk>>,
) -> Result<()> {
    for index in resident.wanted_chunks()..MAX_CACHE_CHUNKS {
        let Some(next) = chunk(index)? else { break };
        resident.admit(next, slots)?;
    }
    Ok(())
}

fn graph_ram_requests(arenas: [u64; 3], reads: usize) -> Result<[(u64, u64); 4]> {
    const LARGE: u64 = 2 << 20;
    let mut requests = [(0, LARGE); 4];
    for (request, bytes) in requests.iter_mut().zip(arenas) {
        request.0 = bytes.checked_add(LARGE - 1).ok_or(Error::Capacity)? & !(LARGE - 1);
    }
    requests[3] = (
        reads
            .checked_mul(size_of::<Read>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .filter(|bytes| *bytes > 0 && *bytes <= isize::MAX as u64)
            .ok_or(Error::Capacity)?,
        align_of::<Read>() as u64,
    );
    Ok(requests)
}

// Class identity is independent of allocation order. Admit the largest
// mandatory arena first, so a small program/control arena cannot consume the
// only gap that can hold the tensor arena while smaller gaps remain unused.
fn graph_arena_order(requests: &[(u64, u64); 4]) -> [usize; 3] {
    let mut order = [0, 1, 2];
    order.sort_unstable_by(|a, b| requests[*b].0.cmp(&requests[*a].0).then(a.cmp(b)));
    order
}

impl Body {
    /// Plan and start every load the Image's directory names.
    ///
    /// # Safety
    /// Serialized owner after the metadata reads and direct-map setup. Every
    /// source and destination is private and stays pinned through all
    /// accepted DMA and later GPU readers. Step ids continue from the
    /// metadata owner's.
    unsafe fn from_banks(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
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
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
            ],
            resident: crate::memory::tier::resident::Resident::new(),
            weight_disk: None,
            retained: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            appended: 0,
            sealed: false,
            weight_lane: 0,
            fill: None,
            gpu: None,
            prepared: 0,
            waiting_ram: None,
            reserved_ram: alloc::vec::Vec::new(),
            staging_refusal: None,
            failed: None,
            weight: 0,
            site: 0,
            diagnostic: 0,
            done: false,
            span: 0,
            extent_bytes: 0,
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

    /// The body a native Image starts from, before any read is planned.
    unsafe fn with_native_plan(
        parts: Parts,
        now: u64,
    ) -> core::result::Result<Self, (Error, Self)> {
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
                    kind: 0,
                    device: 0,
                    physical: 0,
                    bytes: 0,
                    sector: 0,
                    crc: 0,
                    source_device: 0,
                },
            },
            metadata: None,
            disk_object: ObjectId {
                namespace: 0,
                slot: 0,
                generation: 0,
            },
            part: header.programs(),
            // One arena holds a native Image's extents: its banks are single
            // banks of TENSOR and PROGRAM, laid out by `ImageLoads`.
            arenas: [
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
            ],
            resident: crate::memory::tier::resident::Resident::new(),
            weight_disk: None,
            retained: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            appended: 0,
            sealed: false,
            weight_lane: 0,
            fill: None,
            gpu: None,
            prepared: 0,
            waiting_ram: None,
            reserved_ram: alloc::vec::Vec::new(),
            staging_refusal: None,
            failed: None,
            weight: 0,
            site: 0,
            diagnostic: 0,
            done: false,
            span: 0,
            extent_bytes: 0,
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
    /// Whether this body stages a native Image's extents rather than a
    /// graph directory's banks.
    pub fn is_native(&self) -> bool {
        self.bag_header.is_some()
    }
    /// Waiting for another Image's captured aliases is still within the same
    /// original body admission deadline; no mapping or completion is invented.
    pub(crate) fn wait_for_aliases(&mut self, now: u64) {
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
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
                    kind: 0,
                    device: 0,
                    physical: 0,
                    bytes: 0,
                    sector: 0,
                    crc: 0,
                    source_device: 0,
                },
            },
            metadata: None,
            disk_object: ObjectId {
                namespace: 0,
                slot: 0,
                generation: 0,
            },
            part: FileRange {
                offset: 0,
                bytes: 0,
            },
            arenas: [
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
                Arena {
                    buffer: None,
                    bytes: 0,
                    loads: 0,
                    zeroed: 0,
                },
            ],
            resident: crate::memory::tier::resident::Resident::new(),
            weight_disk: None,
            retained: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next: parts.next_step,
            step: None,
            appended: 0,
            sealed: false,
            weight_lane: 0,
            fill: None,
            gpu: None,
            prepared: 0,
            waiting_ram: None,
            reserved_ram: alloc::vec::Vec::new(),
            staging_refusal: None,
            failed: Some(Error::State),
            weight: 0,
            site: 1,
            diagnostic: 0,
            done: false,
            span: 0,
            extent_bytes: 0,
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
            .map_err(|_| {
                self.site = 2;
                Error::Invalid
            })?
            .ok_or_else(|| {
                // Which part is missing, and from how much input: the two
                // containers' directories differ, so this names the one the
                // body was handed rather than assuming it is the graph's.
                self.site = 3;
                self.diagnostic =
                    (directory.input().len() as u64) << 32 | u64::from(directory.program_banks());
                Error::Invalid
            })?;
        let declared = crate::image::Sources::parse(catalogue)
            .map_err(|_| {
                self.site = 4;
                Error::Invalid
            })?
            .capacity();
        let loads = ImageLoads::new(self.segment, directory, metadata, declared).map_err(|_| {
            self.site = 5;
            Error::Invalid
        })?;
        let planned = loads.load_count();
        if planned == 0 {
            self.site = 6;
            return Err(Error::Invalid);
        }
        self.count = usize::try_from(planned).map_err(|_| Error::Capacity)?;
        // A deferred admission has not allocated any arena or posted I/O.
        // Recompute this original plan after another idle body releases RAM;
        // never accumulate load counts or weight reads across those retries.
        self.weight = 0;
        for arena in &mut self.arenas {
            debug_assert!(arena.buffer.is_none());
            arena.bytes = 0;
            arena.loads = 0;
        }
        // Each arena's size is the furthest destination its class reaches.
        // The plan's destinations are the Image's own layout, so this is a
        // measurement of that layout, never a guessed capacity.
        for index in 0..planned {
            let load: crate::image::loading::ImageLoad = loads.load(index).map_err(|_| {
                self.site = 7;
                Error::Invalid
            })?;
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
        for (class, tensors) in [
            (TENSOR, &directory.tensors),
            (CONTROL, directory.controls()),
        ] {
            let extent = crate::image::loading::class_extent(tensors).map_err(|_| {
                self.site = 7;
                Error::Invalid
            })?;
            self.arenas[class].bytes = self.arenas[class].bytes.max(extent);
        }
        // Cache backing is placed AFTER dense/program VRAM allocations. Its
        // immutable disk payload is streamed through one reused RAM chunk,
        // so retaining one RAM mirror per VRAM chunk cannot limit residency.
        const LARGE: u64 = 2 << 20;
        let Some(model) = self.model else {
            return Ok(());
        };
        if let Some(cache) = model.cache() {
            graph_cache_layout(&mut self.resident, cache.slots, |index| {
                model.cache_chunk(index)
            })?;
        }
        // Mandatory arenas precede the optional cache. Ask the original RAM
        // allocator about their actual ordered extents before opening the
        // weight port or creating a partial body. Cache chunks already leave
        // CACHE_RESERVE for descriptors and later activation stages.
        let requests =
            graph_ram_requests(self.arenas.each_ref().map(|a| a.bytes), planned as usize)?;
        let order = graph_arena_order(&requests);
        let room = objects::with_memory(|m| {
            m.needs_room_for_asks(
                Tier::Ram,
                order
                    .into_iter()
                    .chain(core::iter::once(3))
                    .map(|index| Ok(requests[index].into())),
            )
        })
        .map_err(|error| {
            self.site = 51;
            self.diagnostic = error as u64;
            Error::Capacity
        })?;
        if room {
            self.site = 50;
            let (free, largest) = objects::with_memory(|m| {
                (
                    m.stats(Tier::Ram).free_bytes,
                    m.largest_free_aligned(Tier::Ram, LARGE).unwrap_or(0),
                )
            });
            self.diagnostic = largest;
            self.span = requests.iter().map(|(bytes, _)| *bytes).max().unwrap_or(0);
            self.extent_bytes = free;
            let bytes = requests
                .iter()
                .try_fold(0u64, |sum, (bytes, _)| sum.checked_add(*bytes))
                .ok_or(Error::Capacity)?;
            self.waiting_ram = Some(
                core::alloc::Layout::from_size_align(
                    usize::try_from(bytes).map_err(|_| Error::Capacity)?,
                    LARGE as usize,
                )
                .map_err(|_| Error::Capacity)?,
            );
            return Ok(());
        }
        self.waiting_ram = None;
        for index in order {
            let arena = &mut self.arenas[index];
            let (bytes, alignment) = requests[index];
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
            arena.bytes = bytes;
            arena.buffer = Some(RamBuffer::allocate(4, bytes, alignment).map_err(|error| {
                self.site = 53 + index as u8;
                self.diagnostic = error as u64;
                self.span = bytes;
                self.extent_bytes = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
                Error::Capacity
            })?);
        }
        // Device queue records are small RAM allocations too. Open the
        // weight port only after the mandatory arenas, or its own metadata
        // could split the very gap the largest arena was admitted against.
        if self.weight != 0 || self.resident.wanted_chunks() != 0 {
            let device = match self.segment {
                ModelSource::Graph { source_device, .. } => source_device,
                _ => return Err(Error::Invalid),
            };
            self.weight_disk = Some(SourceDisk::open(device, catalogue).map_err(|error| {
                self.site = 52;
                self.diagnostic = error as u64;
                error
            })?);
        }
        // One `Read` per load: every one is either posted to a device or
        // written here.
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
            RamBuffer::allocate(4, bytes as u64, align_of::<Read>() as u64).map_err(|error| {
                self.site = 57;
                self.diagnostic = error as u64;
                self.span = bytes as u64;
                self.extent_bytes = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
                Error::Capacity
            })?,
        );
        self.reads = self.metadata.as_ref().unwrap().pointer().cast::<Read>();
        let mut count = 0usize;
        // Zero fills first, then reads: 491 of the Image's zero spans are
        // followed by a payload span they overlap, and every zero byte lies
        // inside a payload span's union (zero bytes uncovered by payload:
        // measured 0). So the payload read is what those bytes finally hold,
        // and applying zeros during this pass would erase them.
        for index in 0..planned {
            let load: crate::image::loading::ImageLoad = loads.load(index).map_err(|_| {
                self.site = 9;
                Error::Invalid
            })?;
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
                saved: [0; 1024],
                saved_front: 0,
                saved_back: 0,
                node: u16::MAX,
                finished: false,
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
        // No cache slot is visible until the deferred disk/CE stream fenced.
        model.cache_filled(0);
        self.count = count;
        self.prepared = count;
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
    unsafe fn advance(&mut self, now: u64) -> Result<bool> {
        // Bounded extent records are admitted one ahead, including while an
        // earlier Step is outstanding. Arena records already came from the
        // same declared load plan. Retry accepted I/O even if the next target
        // cannot fit; never treat a RAM query as a completion.
        if self.native_directory.is_some()
            && self.prepared < self.count
            && self.prepared <= self.current.saturating_add(1)
        {
            self.prepare_native_read_impl()?;
        }
        if self.waiting_ram.is_some() && self.directory.is_some() {
            return Ok(false);
        }
        if self.current == self.prepared && self.prepared < self.count {
            return Ok(false);
        }
        // The zero fills come first and in the plan's own order, because a
        // read's bytes are overwritten last and every zero byte lies inside
        // some read's span. At most one chunk is written per pass, so a
        // 2.0 GB plan no longer holds the owner for ~265 ms while other
        // models serve; the next pass continues at `zero_at`.
        if self.current < self.count && (*self.reads.add(self.current)).zero {
            let read = &*self.reads.add(self.current);
            let arena = self.arenas[read.arena].buffer.as_ref().ok_or_else(|| {
                self.site = 21;
                Error::State
            })?;
            let start = self.zero_at;
            let left = read.bytes.saturating_sub(start);
            let chunk = left.min(ZERO_CHUNK as u64);
            core::ptr::write_bytes(
                arena
                    .pointer()
                    .add(read.destination as usize + start as usize),
                0,
                chunk as usize,
            );
            self.zero_at += chunk;
            if self.zero_at >= read.bytes {
                self.zero_at = 0;
                (*self.reads.add(self.current)).finished = true;
                self.current += 1;
                self.arenas[read.arena].zeroed += 1;
            }
            return Ok(false);
        }
        if self.current == self.count {
            return self.finish_body();
        }
        if self.step.is_none() {
            let id = self.next;
            let step = Step::open_boxed(id, &[]).map_err(|e| {
                self.site = 20;
                self.diagnostic = id;
                e
            })?;
            self.next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            self.step = Some(step);
            self.appended = self.appended.max(self.current);
        }
        self.append_ready()?;
        let answered = self.poll_lanes()?;
        let in_flight =
            self.disk.in_flight() || self.weight_disk.as_ref().is_some_and(|d| d.in_flight());
        if answered || in_flight {
            self.first_dma.get_or_insert(now);
            self.read_started.get_or_insert(now);
            let head = &*self.reads.add(self.current);
            if !self.reading_reported && head.kind.is_some() {
                crate::log::write_str(c"ROLE_NATIVE_BODY reading instance=".as_ptr().cast());
                crate::log::role_hex(self.instance);
                crate::log::write_str(c" disk_step=".as_ptr().cast());
                crate::log::role_hex(head.step);
                crate::log::write_str(c"; original_transport_accepted\n".as_ptr().cast());
                self.reading_reported = true;
            }
        }
        self.finish_fenced(now)?;
        // The Step stays open after the last load, for either Image kind:
        // the activation's GPU stages append their reads, copies and
        // Programs to it (`attach_gpu`) and the last of them seals it.
        if self.step.as_ref().ok_or(Error::State)?.status() != Status::Complete {
            self.post_lanes()?;
            return Ok(false);
        }
        // Every load fenced and finished: the Step retires, and the next pass
        // checks what landed (`finish_body`).
        if self.current != self.count {
            self.site = 28;
            return Err(Error::State);
        }
        self.step = None;
        Ok(false)
    }
    /// Append every load that is safe to post now, in plan order, as a node
    /// of the body's Step. A load whose rounded span touches the previous
    /// load's in the same arena waits until that load finished: its rounding
    /// saves the bytes around it when it is planned and restores them when
    /// it fences, so the neighbour must have landed first (r47). A zero fill
    /// was written before any load and has no node.
    unsafe fn append_ready(&mut self) -> Result<()> {
        let step_id = self.step.as_ref().ok_or(Error::State)?.id();
        let lanes = self.weight_disk.as_ref().map_or(0, |d| d.lanes);
        while self.appended < self.prepared {
            let index = self.appended;
            let read = &*self.reads.add(index);
            if read.zero {
                self.appended += 1;
                continue;
            }
            if index > 0 {
                let previous = &*self.reads.add(index - 1);
                if !previous.finished
                    && !previous.zero
                    && previous.buffer.is_none()
                    && read.buffer.is_none()
                    && touches(rounded(previous)?, rounded(read)?)
                {
                    break;
                }
            }
            let device = if read.weight {
                if lanes == 0 {
                    self.site = 22;
                    return Err(Error::State);
                }
                let lane = self.weight_lane % lanes;
                self.weight_lane += 1;
                1 + lane
            } else {
                0
            };
            self.plan_read(index, step_id)?;
            let plan: &'static Move = &*(*self.reads.add(index)).plan.as_ptr();
            let node = self
                .step
                .as_mut()
                .ok_or(Error::State)?
                .append(Node {
                    device,
                    op: Op::Move { plan },
                    after: &[],
                })
                .map_err(|e| {
                    self.site = 20;
                    self.diagnostic = e as u64;
                    e
                })?;
            (*self.reads.add(index)).node = node;
            self.appended += 1;
        }
        Ok(())
    }
    /// Poll the Image's own disk (device 0) and each weight lane (1 on) once;
    /// a completion is filed under the node its ticket names. True when any
    /// answered. Every load of either disk is this one Step's, so no lane
    /// can answer for another Step.
    unsafe fn poll_lanes(&mut self) -> Result<bool> {
        let mut answered = false;
        let lanes = self.weight_disk.as_ref().map_or(0, |d| d.lanes);
        if let Some(gpu) = self.gpu.as_mut() {
            if let Some(completion) = gpu.poll().map_err(|e| {
                self.site = 29;
                self.diagnostic = e as u64;
                Error::State
            })? {
                answered = true;
                let step = self.step.as_mut().ok_or(Error::State)?;
                step.complete(1 + lanes, completion).map_err(|e| {
                    self.site = 25;
                    self.diagnostic = e as u64;
                    Error::State
                })?;
            }
        }
        for device in 0..=lanes {
            let disk = if device == 0 {
                &mut self.disk
            } else {
                self.weight_disk.as_mut().ok_or(Error::State)?
            };
            let capacity = disk.capacity;
            let lane = disk.lane(if device == 0 { 0 } else { device - 1 })?;
            let completion = lane.poll().map_err(|e| {
                self.site = if device == 0 { 23 } else { 24 };
                // A poll error names only "quarantined"; the device's own
                // marker says which of its checks quarantined it.
                self.diagnostic = e as u64
                    | (lane.site() as u64) << 8
                    | (lane.cause() as u64) << 16
                    | (lane.queue_site() as u64) << 24;
                self.extent_bytes = capacity;
                Error::State
            })?;
            if let Some(completion) = completion {
                answered = true;
                let step = self.step.as_mut().ok_or(Error::State)?;
                step.complete(device, completion).map_err(|e| {
                    self.site = 25;
                    self.diagnostic = e as u64;
                    Error::State
                })?;
            }
        }
        Ok(answered)
    }
    /// Post the Step's ready loads to the Image's own disk (device 0) and
    /// the weight disk's lanes (1 on), recording a refusal in `(site,
    /// diagnostic)`: the class returned, the class the device returned or
    /// 0xff, and the Step's lifecycle state.
    unsafe fn post_lanes(&mut self) -> Result<()> {
        let step = self.step.as_mut().ok_or(Error::State)?;
        let image = self.disk.lane(0)?;
        let posted = match (self.weight_disk.as_mut(), self.gpu.as_mut()) {
            (None, None) => step.post_ready(&mut [image]),
            (None, Some(gpu)) => {
                step.post_ready(&mut [image as &mut dyn Device, gpu as &mut dyn Device])
            }
            (Some(weights), Some(gpu)) => match &mut weights.devices[..weights.lanes] {
                [Some(a)] => step.post_ready(&mut [
                    image as &mut dyn Device,
                    a as &mut dyn Device,
                    gpu as &mut dyn Device,
                ]),
                [Some(a), Some(b)] => step.post_ready(&mut [
                    image as &mut dyn Device,
                    a as &mut dyn Device,
                    b as &mut dyn Device,
                    gpu as &mut dyn Device,
                ]),
                [Some(a), Some(b), Some(c)] => step.post_ready(&mut [
                    image as &mut dyn Device,
                    a as &mut dyn Device,
                    b as &mut dyn Device,
                    c as &mut dyn Device,
                    gpu as &mut dyn Device,
                ]),
                [Some(a), Some(b), Some(c), Some(d)] => step.post_ready(&mut [
                    image as &mut dyn Device,
                    a as &mut dyn Device,
                    b as &mut dyn Device,
                    c as &mut dyn Device,
                    d as &mut dyn Device,
                    gpu as &mut dyn Device,
                ]),
                _ => Err(Error::State),
            },
            (Some(weights), None) => match &mut weights.devices[..weights.lanes] {
                [Some(a)] => step.post_ready(&mut [image, a]),
                [Some(a), Some(b)] => step.post_ready(&mut [image, a, b]),
                [Some(a), Some(b), Some(c)] => step.post_ready(&mut [image, a, b, c]),
                [Some(a), Some(b), Some(c), Some(d)] => step.post_ready(&mut [image, a, b, c, d]),
                _ => Err(Error::State),
            },
        };
        if let Err(error) = posted {
            let failure = step.failure().map_or(0xffu64, |f| f as u64);
            let status = crate::disk::weights::status_code(step.status());
            self.site = 26;
            self.diagnostic = error as u64 | failure << 8 | status << 16;
            return Err(Error::State);
        }
        Ok(())
    }
    /// The channel's copy engine joins this Step for Upload's Moves. A body
    /// whose Step already retired opens a fresh one: a wake copies from the
    /// RAM the loads left and reads nothing.
    pub(crate) fn attach_gpu(
        &mut self,
        gpu: crate::gpu::device::mover::Mover<'static, 'static>,
    ) -> core::result::Result<(), crate::gpu::device::mover::Mover<'static, 'static>> {
        if self.gpu.is_some() {
            return Err(gpu);
        }
        if self.step.is_none() {
            let id = self.next;
            let Ok(step) = Step::open_boxed(id, &[]) else {
                return Err(gpu);
            };
            let Some(next) = self.next.checked_add(1) else {
                return Err(gpu);
            };
            self.next = next;
            self.step = Some(step);
            self.sealed = false;
        }
        self.gpu = Some(gpu);
        Ok(())
    }
    pub(crate) fn gpu_attached(&self) -> bool {
        self.gpu.is_some()
    }
    pub(crate) fn gpu_in_flight(&self) -> bool {
        self.gpu.as_ref().is_some_and(|gpu| gpu.in_flight())
    }
    /// The mappings Upload's Moves resolve through.
    pub(crate) fn set_gpu_live(
        &mut self,
        live: &'static [&'static crate::gpu::page_tables::Mapping],
    ) -> Result<()> {
        self.gpu.as_mut().ok_or(Error::State)?.set_live(live);
        Ok(())
    }
    /// A later stage's mappings its Moves resolve through.
    pub(crate) fn set_gpu_extra(
        &mut self,
        extra: &'static [&'static crate::gpu::page_tables::Mapping],
    ) -> Result<()> {
        self.gpu.as_mut().ok_or(Error::State)?.set_extra(extra);
        Ok(())
    }
    /// One of Upload's Moves, a node of this Step on the copy engine.
    pub(crate) fn append_gpu(&mut self, plan: &'static Move) -> Result<u16> {
        if self.gpu.is_none() || self.sealed {
            return Err(Error::State);
        }
        let device = 1 + self.weight_disk.as_ref().map_or(0, |d| d.lanes);
        self.step.as_mut().ok_or(Error::State)?.append(Node {
            device,
            op: Op::Move { plan },
            after: &[],
        })
    }
    /// Advance this Step one pass for a stage that appended to it: poll
    /// every device, file completions, post what is ready. A load's own
    /// finish stays in the body's pass (`finish_fenced`).
    pub(crate) unsafe fn step_pass(&mut self) -> Result<()> {
        if self.step.is_none() {
            return Err(Error::State);
        }
        self.poll_lanes()?;
        self.post_lanes()
    }
    /// The copy engine's device index in this Step.
    pub(crate) fn gpu_device(&self) -> usize {
        1 + self.weight_disk.as_ref().map_or(0, |d| d.lanes)
    }
    /// This Step's id, which a joined stage's Program key names.
    pub(crate) fn step_id(&self) -> Option<u64> {
        self.step.as_ref().map(|step| step.id())
    }
    /// Hold a stage's prepared Program for its node on the copy engine.
    pub(crate) fn prepare_gpu(
        &mut self,
        submission: crate::gpu::execution::Submission<'static>,
    ) -> Result<()> {
        self.gpu
            .as_mut()
            .ok_or(Error::State)?
            .prepare_gpu(submission)
    }
    /// A stage's Program as a node of this Step on the copy engine.
    pub(crate) fn append_gpu_op(&mut self, node: Node<'static>) -> Result<u16> {
        if self.gpu.is_none() || self.sealed || node.device != self.gpu_device() {
            return Err(Error::State);
        }
        self.step.as_mut().ok_or(Error::State)?.append(node)
    }
    /// Close this Step to further nodes: the joined stage's last node is in.
    pub(crate) fn seal_gpu(&mut self) -> Result<()> {
        if !self.sealed {
            self.step.as_mut().ok_or(Error::State)?.seal()?;
            self.sealed = true;
        }
        Ok(())
    }
    /// This Step, for a stage that checks its own node in it.
    pub(crate) fn activation_step(&self) -> Option<&BodyStep> {
        self.step.as_deref()
    }
    /// Once the sealed Step fenced every node and every load finished, the
    /// channel's device and the Step itself: the Step is the activation's
    /// proof, which the Instance's binding names (`Resources::completed_step`).
    pub(crate) unsafe fn take_gpu_step(
        &mut self,
    ) -> Result<
        Option<(
            crate::gpu::execution::GpuDevice<'static, 'static>,
            alloc::boxed::Box<BodyStep>,
        )>,
    > {
        let step = self.step.as_ref().ok_or(Error::State)?;
        if !self.sealed || step.status() != Status::Complete || self.current != self.count {
            return Ok(None);
        }
        let gpu = self.gpu.take().ok_or(Error::State)?;
        match gpu.into_device() {
            Ok(device) => Ok(self.step.take().map(|step| (device, step))),
            Err(gpu) => {
                self.gpu = Some(gpu);
                Ok(None)
            }
        }
    }
    /// Whether node `node` of this Step fenced.
    pub(crate) fn gpu_node_done(&self, node: u16) -> bool {
        self.step
            .as_ref()
            .is_some_and(|step| step.completed_node(node).is_ok())
    }
    /// Finish every load whose node fenced: restore the bytes its rounding
    /// overwrote around it and count it landed. `current`, the prefix of
    /// finished loads, is what a reader of the body's payload asks.
    unsafe fn finish_fenced(&mut self, now: u64) -> Result<()> {
        let step: *const Step<'static, BODY_NODES> =
            &**self.step.as_ref().ok_or(Error::State)?;
        for index in self.current..self.appended {
            let read = &mut *self.reads.add(index);
            if read.finished || read.zero || (*step).completed_node(read.node).is_err() {
                continue;
            }
            let target = read
                .buffer
                .as_ref()
                .or(self.arenas[read.arena].buffer.as_ref())
                .ok_or(Error::State)?;
            read.finish(
                &*step,
                target,
                &mut self.site,
                &mut self.diagnostic,
                &mut self.span,
                &mut self.extent_bytes,
            )?;
            read.finished = true;
            self.read_bytes = self
                .read_bytes
                .checked_add(read.transfer)
                .ok_or(Error::Capacity)?;
            if let Some(started) = self.read_started.take() {
                self.read_ns = self
                    .read_ns
                    .checked_add(now.saturating_sub(started))
                    .ok_or(Error::Capacity)?;
            }
            self.last_dma = now;
        }
        while self.current < self.count && (*self.reads.add(self.current)).finished {
            self.current += 1;
        }
        Ok(())
    }
    /// Hand the weight source disk, once every load drained, to the model
    /// for its own later reads (`Model::adopt_weights`); true when the model
    /// kept it. A model that keeps none hands it back and this body retains
    /// it. `table` is the Instance's placement table, which the model's own
    /// reads follow.
    ///
    /// # Safety
    /// Owner core, after `poll` reported every load drained.
    pub unsafe fn hand_over_weights(
        &mut self,
        table: crate::engine::policy::Placement,
    ) -> Result<bool> {
        if !self.done {
            return Err(Error::State);
        }
        if self.retained.is_none() && self.weight_disk.is_none() {
            return Ok(false);
        }
        // The weight lanes are devices of the activation's Step: the disk
        // goes to the model once that Step left the body.
        if self.step.is_some() {
            return Err(Error::State);
        }
        self.ensure_weight_reader()?;
        let reader = self.retained.take().ok_or(Error::State)?;
        if reader.busy() {
            self.retained = Some(reader);
            return Err(Error::State);
        }
        match self.model.ok_or(Error::State)?.adopt_weights(reader, table) {
            None => Ok(true),
            Some(back) => {
                self.retained = Some(back);
                Ok(false)
            }
        }
    }
    /// The model's RAM tier chunks as parts to map for the GPU in place
    /// (`Model::ram_tier_chunk`); `None` when the model keeps none.
    ///
    /// # Safety
    /// The chunks stay allocated until the Residency's maps retired, which
    /// the lifecycle does before this body releases the model's reader.
    pub(crate) unsafe fn ram_tier_residency(&self) -> Result<Option<super::residency::Residency>> {
        let Some(model) = self.model else {
            return Ok(None);
        };
        let count = (0..crate::memory::tier::POOL_CHUNKS)
            .take_while(|&index| model.ram_tier_chunk(index).is_some())
            .count();
        if count == 0 {
            return Ok(None);
        }
        let residency = unsafe {
            super::residency::Residency::new(count, |index| {
                let (object, bytes) = model.ram_tier_chunk(index).ok_or(Error::State)?;
                Ok(super::residency::Part {
                    object,
                    offset: 0,
                    bytes,
                    va: 0,
                })
            })
        }?;
        Ok(Some(residency))
    }
    /// # Safety
    /// Fenced pool Residency and its reference slice stay retained through
    /// model readers; an empty publication follows their actual drainage.
    pub(crate) unsafe fn publish_ram_tier_mappings(
        &self,
        mappings: &'static [&'static crate::gpu::page_tables::Mapping],
    ) {
        if let Some(model) = self.model {
            model.set_ram_tier_mappings(mappings);
        }
    }
    /// Give the model chunk `index`'s GPU address (0: about to unmap).
    pub(crate) fn publish_ram_tier(&self, index: usize, va: u64) {
        if let Some(model) = self.model {
            model.set_ram_tier_gpu(index, va);
        }
    }
    /// The RAM tier chunks the model still holds RAM for.
    pub(crate) fn ram_tier_chunks(&self) -> usize {
        self.model.map_or(0, |model| {
            (0..crate::memory::tier::POOL_CHUNKS)
                .take_while(|&index| model.ram_tier_chunk(index).is_some())
                .count()
        })
    }
    /// The leading chunks the model's pool keeps when it holds more than its
    /// share of RAM now (`Model::ram_tier_surplus`).
    pub(crate) fn ram_tier_surplus(&self) -> Option<usize> {
        self.model?.ram_tier_surplus()
    }
    /// # Safety
    /// No Step of this Instance in flight (`Model::detach_ram_tier`).
    pub(crate) unsafe fn detach_ram_tier(&self, keep: usize) -> bool {
        self.model
            .is_some_and(|model| unsafe { model.detach_ram_tier(keep) })
    }
    /// # Safety
    /// Chunk `index` detached, its GPU mapping retired and fenced.
    pub(crate) unsafe fn give_back_ram_tier(&self, index: usize) -> Result<()> {
        unsafe { self.model.ok_or(Error::State)?.give_back_ram_tier(index) }
    }
    pub(crate) fn cache_stream(&self, resident: bool) -> crate::memory::tier::resident::Stream {
        self.resident.stream(resident)
    }
    /// Lend the model's cache alias and the activation's retained mappings to
    /// the tier's original Memory Move planner.
    pub(crate) unsafe fn cache_movement(
        &self,
        chunk: usize,
        mappings: &[&crate::gpu::page_tables::Mapping],
    ) -> Result<crate::memory::Move> {
        self.resident.movement(
            chunk,
            self.model().cache().ok_or(Error::State)?.va,
            mappings,
        )
    }
    pub(crate) fn place_cache(
        &self,
        objects: &mut [Option<ObjectId>; MAX_CACHE_CHUNKS],
        place: impl FnMut(u64) -> Option<ObjectId>,
    ) -> Result<(usize, u64)> {
        self.resident.place(objects, place)
    }
    pub(crate) fn cache_mapping_count(&self) -> usize {
        self.resident.mapping_count()
    }
    pub(crate) fn cache_mapping(
        &self,
        index: usize,
        vram: &[Option<ObjectId>; MAX_CACHE_CHUNKS],
    ) -> Result<super::residency::Part> {
        self.resident
            .mapping(index, self.model().cache().ok_or(Error::State)?.va, vram)
    }
    pub(crate) fn cache_wanted_chunks(&self) -> usize {
        self.resident.wanted_chunks()
    }
    pub(crate) fn cache_target_chunk(&self, index: usize) -> Option<(u64, u64)> {
        self.resident.target(index)
    }
    /// Prepare the placed VRAM prefix and the model's optional RAM suffix.
    pub(crate) unsafe fn prepare_cache(&mut self, vram: usize) -> Result<()> {
        self.resident
            .prepare_with_ram(vram, CACHE_RESERVE, self.model().cache_ram())
    }
    /// Native cache parts had no Image VA. Their original MMU owner has now
    /// fenced all mappings; publish those exact addresses before any copy.
    pub(crate) fn bind_cache(
        &mut self,
        vram: &[Option<ObjectId>; MAX_CACHE_CHUNKS],
        mappings: &[&crate::gpu::page_tables::Mapping],
    ) -> Result<()> {
        if self.model().cache().is_some_and(|cache| cache.va == 0) {
            if let Some(base) = self.resident.bind_mappings(vram, mappings)? {
                self.model().bind_cache(base, self.resident.layout())?;
            }
        }
        Ok(())
    }
    pub fn cache_chunks(&self) -> usize {
        self.resident.active()
    }
    pub(crate) fn cache_vram_chunks(&self) -> usize {
        self.resident.vram()
    }
    pub(crate) unsafe fn cache_complete(&self) {
        self.model().cache_filled(self.resident.slots());
    }
    unsafe fn ensure_weight_reader(&mut self) -> Result<()> {
        if self.retained.is_none() {
            let lanes = self.weight_disk.as_ref().ok_or(Error::State)?.lanes;
            let disk = self.weight_disk.take().ok_or(Error::State)?;
            self.retained = Some(WeightReader::new(
                disk,
                self.next.checked_add(1 << 32).ok_or(Error::Capacity)?,
                lanes,
            )?);
        }
        Ok(())
    }
    /// Fill a chunk from the weight disk as nodes of this Step on the weight
    /// lanes, so the activation's reads and copies are one Step. The caller
    /// polls and posts the Step (`step_pass`) and does not reset
    /// cursor/landed, or reuse the stage, until the chunk's copy fenced.
    pub(crate) unsafe fn fill_cache_chunk(
        &mut self,
        chunk: usize,
        cursor: &mut u32,
        landed: &mut u32,
    ) -> Result<bool> {
        if !self.done || chunk >= self.cache_chunks() || self.sealed {
            return Err(Error::State);
        }
        if self.fill.is_none() {
            let disk = self.weight_disk.as_ref().ok_or(Error::State)?;
            self.fill = Some(crate::disk::weights::StepReader::new(disk, 1)?);
        }
        let model = self.model.ok_or(Error::State)?;
        let mut reads = Fill {
            reader: self.fill.as_mut().ok_or(Error::State)?,
            step: self.step.as_deref_mut().ok_or(Error::State)?,
        };
        self.resident.fill(
            chunk,
            cursor,
            landed,
            &mut reads,
            |slot, parts| model.cache_parts(slot, parts).map_err(|_| Error::Invalid),
            |slot| model.cache_slot_offset(slot),
        )
    }

    /// Plan one read: reserve its Move into the class arena, save the
    /// neighbours' bytes its sector rounding will overwrite, and record the
    /// Step id it is posted under.
    ///
    /// # Safety
    /// Owner core, before the Step that posts this read is built.
    unsafe fn plan_read(&mut self, index: usize, step_id: u64) -> Result<()> {
        let read = &mut *self.reads.add(index);
        let target = read
            .buffer
            .as_ref()
            .or(self.arenas[read.arena].buffer.as_ref())
            .ok_or_else(|| {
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
            (
                disk._pin.as_ref().ok_or(Error::State)?.object(),
                read.source.offset & !511,
            )
        } else {
            (self.source.object(), read.source.offset & !511)
        };
        let arena_object = target.object();
        let destination = read.target_offset()?;
        let plan = objects::with_memory(|m| {
            let lease = m.pin(source_id)?;
            let target = m.pin(arena_object)?;
            // The transfer starts at the sector the image's offset falls in,
            // so the payload lands `leading` bytes into it. The destination is
            // the earlier sector boundary, which keeps the payload at
            // `read.destination` exactly as the Image names it.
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
        if read.buffer.is_none() {
            let base = target.pointer();
            let start = read.target_offset()? as usize;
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
        read.step = step_id;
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
        let arena = self.arenas[read.arena]
            .buffer
            .as_ref()
            .ok_or(Error::State)?;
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

/// How many modules a bind has parsed in this process (fixture diagnosis).
#[cfg(test)]
pub static TEST_MODULES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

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
        return Some((
            read.arena,
            read.destination.checked_add(offset - read.source.offset)?,
        ));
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
/// A load's sector-rounded span in its arena.
fn rounded(read: &Read) -> Result<(usize, u64, u64)> {
    let start = read.target_offset()?;
    Ok((
        read.arena,
        start,
        start.checked_add(read.transfer).ok_or(Error::Capacity)?,
    ))
}
/// Whether two rounded spans share bytes in one arena. Bank `n` starts a
/// `BANK_ALIGN` base past bank `n`'s end with a `BANK_GAP` of 1024 between
/// them, so distinct banks never touch; spans inside one bank can.
fn touches(a: (usize, u64, u64), b: (usize, u64, u64)) -> bool {
    a.0 == b.0 && b.1 < a.2 && a.1 < b.2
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
    mod paths {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/support/paths.rs"
        ));
        extern crate std;
    }
    use super::{touches, Plan, PlanError, FRONT};
    use crate::image::FileRange;

    #[test]
    fn owned_pieces_and_alias_arenas_drain_only_their_exact_step_and_preserve_payload() {
        use super::*;
        use crate::memory::{ObjectMemory, Range};
        use crate::resources::{Completion, Posted, Ticket};
        struct Pool {
            saved: Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>,
            _backing: std::boxed::Box<[u64]>,
            _serial: std::sync::MutexGuard<'static, ()>,
        }
        impl Drop for Pool {
            fn drop(&mut self) {
                unsafe {
                    objects::with_memory(|m| *m = self.saved.take().unwrap());
                }
            }
        }
        let serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut backing = std::vec![0u64; 12288].into_boxed_slice();
        let saved = unsafe {
            objects::with_memory(|m| core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE)))
        };
        let _pool = Pool {
            saved: Some(saved),
            _serial: serial,
            _backing: {
                unsafe {
                    objects::add_ram(Range {
                        address: backing.as_mut_ptr() as u64,
                        bytes: (backing.len() * 8) as u64,
                    })
                    .unwrap();
                }
                backing
            },
        };
        struct Disk {
            ticket: Option<Ticket>,
        }
        impl Device for Disk {
            fn post(
                &mut self,
                ticket: Ticket,
                op: &Op<'_>,
                batch: &[crate::Work],
            ) -> Result<Posted> {
                assert!(batch.is_empty());
                let Op::Move { plan } = op else {
                    return Err(Error::Invalid);
                };
                unsafe {
                    ptr::copy_nonoverlapping(
                        plan.object().location.address as *const u8,
                        plan.destination().address as *mut u8,
                        plan.object().bytes as usize,
                    );
                }
                self.ticket = Some(ticket);
                Ok(Posted::Accepted)
            }
            fn poll(&mut self) -> Result<Option<Completion>> {
                Ok(self.ticket.take().map(|ticket| Completion {
                    ticket,
                    result: Ok(()),
                    busy_ns: 0,
                }))
            }
        }
        for owned in [true, false] {
            unsafe {
                let source = RamBuffer::allocate(4, 4096, 512).unwrap();
                let target = RamBuffer::allocate(4, 4096, 512).unwrap();
                for i in 0..4096 {
                    *source.pointer().add(i) = (i % 251 + 1) as u8;
                }
                ptr::write_bytes(target.pointer(), 0x5a, 4096);
                let mut read = one_read(target, 21, 700, 1024, 29);
                let mut arena = None;
                if !owned {
                    arena = read.buffer.take();
                    read.destination = 277;
                    read.bytes = 700;
                    read.saved.fill(0x5a);
                    read.saved_front = 21;
                    read.saved_back = 303;
                }
                let target = read.buffer.as_ref().or(arena.as_ref()).unwrap();
                let offset = read.target_offset().unwrap();
                let plan = objects::with_memory(|m| {
                    m.copy_range(
                        source.lease().unwrap(),
                        target.lease().unwrap(),
                        0,
                        offset,
                        read.transfer,
                    )
                })
                .unwrap();
                read.plan.write(plan);
                let plan = &*read.plan.as_ptr();
                // The load is node 0 of the body's Step; the rest may still run.
                let mut step = Step::<BODY_NODES>::open_boxed(29, &[]).unwrap();
                read.node = step
                    .append(Node {
                        device: 0,
                        op: Op::Move { plan },
                        after: &[],
                    })
                    .unwrap();
                let mut disk = Disk { ticket: None };
                step.post_ready(&mut [&mut disk]).unwrap();
                assert_eq!(step.status(), Status::Running);
                let (mut site, mut diagnostic, mut span, mut extent) = (0, 0, 0, 0);
                assert_eq!(
                    read.finish(
                        &step,
                        target,
                        &mut site,
                        &mut diagnostic,
                        &mut span,
                        &mut extent
                    ),
                    Err(Error::Stale)
                );
                if !owned {
                    assert_ne!(
                        *target.pointer().add(256),
                        0x5a,
                        "accepted data cannot restore alias neighbours before its fence"
                    );
                }
                step.complete(0, disk.poll().unwrap().unwrap()).unwrap();
                let unrelated = Step::<BODY_NODES>::open_boxed(30, &[]).unwrap();
                assert_eq!(
                    read.finish(
                        &unrelated,
                        target,
                        &mut site,
                        &mut diagnostic,
                        &mut span,
                        &mut extent
                    ),
                    Err(Error::Stale)
                );
                read.finish(
                    &step,
                    target,
                    &mut site,
                    &mut diagnostic,
                    &mut span,
                    &mut extent,
                )
                .unwrap();
                let payload = if owned { 21 } else { 277 };
                assert_eq!(
                    core::slice::from_raw_parts(target.pointer().add(payload), 700),
                    core::slice::from_raw_parts(source.pointer().add(21), 700)
                );
                if !owned {
                    assert!(core::slice::from_raw_parts(target.pointer(), 277)
                        .iter()
                        .all(|v| *v == 0x5a));
                    assert!(
                        core::slice::from_raw_parts(target.pointer().add(977), 4096 - 977)
                            .iter()
                            .all(|v| *v == 0x5a)
                    );
                }
            }
        }
    }

    #[test]
    fn graph_cache_layout_survives_fragmented_ram_admission_retries() {
        use crate::memory::tier::resident::{CacheChunk, Resident};
        use crate::memory::{Kind, ObjectMemory, Range, Tier};
        const L: u64 = 2 << 20;
        const GAP: u64 = 0xe0000000;
        const FREE: u64 = 0x2a693ad00;
        let mut memory = ObjectMemory::<32, 64>::new(75);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: L,
                    bytes: 2 * GAP + L,
                },
            )
            .unwrap();
        let left = memory.allocate(Kind::Program, Tier::Ram, GAP, L).unwrap();
        let barrier = memory.allocate(Kind::Program, Tier::Ram, L, L).unwrap();
        memory.free(left).unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 32 << 30,
                    bytes: GAP,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 48 << 30,
                    bytes: FREE - 3 * GAP,
                },
            )
            .unwrap();
        let requests = super::graph_ram_requests([0, 0x149c00000, 0], 1083).unwrap();
        assert_eq!(
            requests.iter().map(|(bytes, _)| *bytes).sum::<u64>(),
            0x149d50528
        );
        assert_eq!(memory.stats(Tier::Ram).free_bytes, FREE);
        assert_eq!(memory.largest_free_aligned(Tier::Ram, L).unwrap(), GAP);
        let mut resident = Resident::new();
        let chunk = |index: usize| -> crate::Result<Option<CacheChunk>> {
            Ok((index < 50).then_some(CacheChunk {
                first: index as u32,
                slots: 1,
                offset: index as u64 * L,
                bytes: L,
            }))
        };
        let before = memory.stats(Tier::Ram);
        for _ in 0..3 {
            // These are the two original pre-I/O parts of Body::prepare:
            // keep the same cache declaration, then ask for the same RAM arenas.
            super::graph_cache_layout(&mut resident, 50, chunk)
                .expect("a RAM retry keeps the original admitted cache layout");
            assert_eq!(resident.wanted_chunks(), 50);
            let order = super::graph_arena_order(&requests);
            assert!(memory
                .needs_room_for_asks(
                    Tier::Ram,
                    order
                        .into_iter()
                        .chain(core::iter::once(3))
                        .map(|i| Ok(requests[i].into()))
                )
                .unwrap());
            assert_eq!(
                memory.stats(Tier::Ram),
                before,
                "a wait allocates no partial targets"
            );
            for i in 0..50 {
                assert_eq!(resident.target(i), Some((L, i as u64 * L)));
            }
        }
        // Reclaim the original neighbour: coalescing creates the arena's extent.
        memory.free(barrier).unwrap();
        super::graph_cache_layout(&mut resident, 50, chunk).unwrap();
        let order = super::graph_arena_order(&requests);
        assert!(!memory
            .needs_room_for_asks(
                Tier::Ram,
                order
                    .into_iter()
                    .chain(core::iter::once(3))
                    .map(|i| Ok(requests[i].into()))
            )
            .unwrap());
        let mut targets = alloc::vec::Vec::new();
        for i in order.into_iter().chain(core::iter::once(3)) {
            let (bytes, alignment) = requests[i];
            if bytes != 0 {
                targets.push(
                    memory
                        .allocate(Kind::Program, Tier::Ram, bytes, alignment)
                        .unwrap(),
                );
            }
        }
        assert_eq!(resident.wanted_chunks(), 50);
        for target in targets {
            memory.free(target).unwrap();
        }
        assert_eq!(memory.stats(Tier::Ram).free_bytes, FREE + L);
    }

    #[test]
    fn graph_ram_admission_waits_without_allocating_then_uses_the_same_plan() {
        use crate::memory::{Error, Kind, ObjectMemory, Range, Tier};
        const G: u64 = 1 << 30;
        const L: u64 = 2 << 20;
        let mut memory = ObjectMemory::<32, 64>::new(73);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: L,
                    bytes: 12 * G,
                },
            )
            .unwrap();
        // Another idle Instance holds its immutable body. A graph copy's
        // three arena extents cannot fit until that backing retires.
        let victim = memory.allocate(Kind::Program, Tier::Ram, 8 * G, L).unwrap();
        let arenas = [104_857_601, 4 * G + 17, 31_457_281];
        let plan = super::graph_ram_requests(arenas, 2106).unwrap();
        assert_eq!(plan[0], (106_954_752, L));
        assert_eq!(plan[1], (4 * G + L, L));
        assert_eq!(plan[2], (31_457_280 + L, L));
        let before = memory.stats(Tier::Ram);
        for _ in 0..3 {
            assert!(memory
                .needs_room_for_asks(Tier::Ram, plan.into_iter().map(|request| Ok(request.into())))
                .unwrap());
            assert_eq!(
                memory.stats(Tier::Ram),
                before,
                "waiting never owns a partial arena or descriptor"
            );
        }
        assert_eq!(
            memory.allocate(Kind::Program, Tier::Ram, plan[1].0, L),
            Err(Error::NoSpace)
        );
        memory.free(victim).unwrap();
        assert!(!memory
            .needs_room_for_asks(Tier::Ram, plan.into_iter().map(|request| Ok(request.into())))
            .unwrap());
        let mut objects = alloc::vec::Vec::new();
        for (bytes, alignment) in plan {
            if bytes != 0 {
                objects.push(
                    memory
                        .allocate(Kind::Program, Tier::Ram, bytes, alignment)
                        .unwrap(),
                );
            }
        }
        for object in objects {
            memory.free(object).unwrap();
        }
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 12 * G);
        assert_eq!(
            super::graph_ram_requests([u64::MAX, 0, 0], 1),
            Err(crate::Error::Capacity)
        );
    }

    #[test]
    fn graph_small_arena_cannot_split_the_only_gap_for_its_large_arena() {
        use crate::memory::{Error, Kind, ObjectMemory, Range, Tier};
        const G: u64 = 1 << 30;
        const L: u64 = 2 << 20;
        let mut memory = ObjectMemory::<32, 64>::new(74);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: L,
                    bytes: 8 * G + G / 2,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 16 * G,
                    bytes: G / 2,
                },
            )
            .unwrap();
        let requests =
            super::graph_ram_requests([104 << 20, 8 * G + G / 2, 32 << 20], 2106).unwrap();
        // The old program-first order consumes the only tensor-sized gap,
        // although another gap can hold all of the smaller class arenas.
        assert!(memory
            .needs_room_for_asks(Tier::Ram, requests.into_iter().map(|request| Ok(request.into())))
            .unwrap());
        let program = memory
            .allocate(Kind::Program, Tier::Ram, requests[0].0, L)
            .unwrap();
        assert_eq!(
            memory.allocate(Kind::Program, Tier::Ram, requests[1].0, L),
            Err(Error::NoSpace)
        );
        memory.free(program).unwrap();
        let order = super::graph_arena_order(&requests);
        assert_eq!(order, [1, 0, 2]);
        let before = memory.stats(Tier::Ram);
        assert!(!memory
            .needs_room_for_asks(
                Tier::Ram,
                order
                    .into_iter()
                    .chain(core::iter::once(3))
                    .map(|index| Ok(requests[index].into()))
            )
            .unwrap());
        assert_eq!(memory.stats(Tier::Ram), before);
        let mut held = alloc::vec::Vec::new();
        for index in order.into_iter().chain(core::iter::once(3)) {
            let (bytes, align) = requests[index];
            if bytes != 0 {
                held.push(
                    memory
                        .allocate(Kind::Program, Tier::Ram, bytes, align)
                        .unwrap(),
                );
            }
        }
        for object in held {
            memory.free(object).unwrap();
        }
        assert_eq!(memory.stats(Tier::Ram), before);
    }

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
        // Read 1 starts inside read 0's span: it waits for read 0 to finish.
        assert!(touches(spans[0], spans[1]), "an overlapping read waits");
        // A different bank never touches, and read 3 starts past read 1's
        // own arena neighbour.
        assert!(
            !touches(spans[1], spans[2]),
            "another bank may run beside it"
        );
        assert!(!touches(spans[2], spans[3]));
        // Read 3 starts at read 0's end, which does not overlap it.
        assert!(!touches(spans[0], spans[3]), "adjacent spans run together");
    }

    /// A graph Image's modules are its own ELF CUBINs, and the model's
    /// `prog_offset` names them through a container that is NOT where their
    /// bodies sit: the prompt part's own file origin separates the two, and
    /// it is the same origin for every module. That is the whole promise the
    /// registry bind rests on.
    ///
    /// Read each module's offset and length from the prompt table. Every
    /// body parses at that origin plus its offset, consecutive bodies follow
    /// each other, and the final body ends the payload.
    #[test]
    fn the_shipped_modules_are_elf_bodies_at_the_prompt_origin() {
        extern crate std;
        // The Flash parts disk: `MODELOS_FLASH_PARTS` when set, else where
        // this Workspace's build writes it. A host without the disk cannot
        // run this check, and says so rather than passing quietly.
        let path = paths::flash_parts();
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
        // Where this Image's prompt part begins, independently of capture size.
        let base = directory.prompt_offset();
        // No ELF anywhere in the programs part: the container is not code,
        // so `bank index -> module` is not a division.
        let programs = directory.program_bytes() as usize;
        assert_eq!(
            image[..programs]
                .windows(4)
                .filter(|w| *w == b"\x7fELF")
                .count(),
            0,
            "the programs container holds no ELF, so a bank is not a module"
        );
        let prompt = directory.part(crate::image::Part::Prompt).unwrap().unwrap();
        let header: Header = crate::image::record(prompt, 0).unwrap();
        let mut end = 0;
        for index in 0..header.modules {
            let [offset, bytes]: [u64; 2] =
                crate::image::record(prompt, header.module_at as usize + index as usize * 16)
                    .unwrap();
            if index != 0 {
                assert_eq!(offset, end, "module {index} follows the preceding body");
            }
            let body = base + offset;
            let rest = image
                .get(body as usize..(body + bytes) as usize)
                .expect("the module's complete body is inside the Image");
            assert!(
                crate::gpu::Cubin::parse(rest).is_ok(),
                "module {index} parses at the prompt part's own origin"
            );
            end = (offset + bytes).next_multiple_of(8);
        }
        assert_eq!(
            end,
            prompt.len() as u64,
            "the last module ends the prompt payload"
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
        let u32at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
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
            Plan::of(
                FileRange {
                    offset: 0,
                    bytes: 4096
                },
                2048
            ),
            Err(PlanError::Span)
        );
        // A leading offset past the arena's front pad. `FRONT` is one
        // sector, so only an aligned source cannot produce this; the check
        // is still the bound that protects the pad.
        assert_eq!(
            Plan::of(
                FileRange {
                    offset: 0,
                    bytes: u64::MAX
                },
                100 << 30
            ),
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
        for (offset, bytes) in [
            (12u64, 4096u64),
            (0, 512),
            (2_058_252, 1024),
            (504, 8 << 20),
        ] {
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
            saved: [0; 1024],
            saved_front: 0,
            saved_back: 0,
            node: u16::MAX,
            finished: false,
        }];
        let base = reads.as_mut_ptr();
        let at = |offset: u64, bytes: u64| unsafe { super::code_at(base, 1, 1, offset, bytes) };
        // A body whose only read covers the range resolves to its arena
        // offset, and the arena's own front pad is part of that number.
        assert_eq!(at(1000, 128), Some((TENSOR, (2 << 20) + FRONT)));
        assert_eq!(at(1000 + 512, 128), Some((TENSOR, (2 << 20) + FRONT + 512)));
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
        assert_eq!(unsafe { super::code_at(base, 1, 0, 1000, 128) }, None);
    }
}

#[cfg(test)]
mod staging_reservation_tests {
    use super::*;
    #[test]
    fn native_staging_reserves_its_shape_or_returns_every_unposted_piece() {
        unsafe {
            const M: u64 = 1 << 20;
            let _pool = objects::HostPool::new(64 * M as usize);
            let mut a = Some(RamBuffer::allocate(4, 16 * M, 2 * M).unwrap());
            let mut b = Some(RamBuffer::allocate(4, 16 * M, 2 * M).unwrap());
            let mut c = Some(RamBuffer::allocate(4, 16 * M, 2 * M).unwrap());
            let mut d = Some(RamBuffer::allocate(4, 8 * M, 2 * M).unwrap());
            super::super::retirement::buffer(&mut a).unwrap();
            super::super::retirement::buffer(&mut c).unwrap();
            let before = objects::with_memory(|m| m.stats(Tier::Ram));
            assert!(before.free_bytes >= 40 * M);
            assert!(
                objects::with_memory(|m| m.largest_free_aligned(Tier::Ram, 2 * M)).unwrap()
                    < 24 * M
            );
            let mut held = alloc::vec::Vec::new();
            let mut waiting = None;
            let mut refusal = None;
            assert!(!Body::reserve_pieces(
                &mut held,
                &mut waiting,
                &mut refusal,
                [Ok((16 * M, 2 * M)), Ok((24 * M, 2 * M))]
            )
            .unwrap());
            assert!(held.is_empty());
            assert_eq!(waiting.unwrap().size(), (24 * M) as usize);
            let (bytes, alignment, free, largest, _, pieces) = refusal.unwrap();
            assert_eq!((bytes, alignment, pieces), (24 * M, 2 * M, 1));
            assert!(
                free >= 24 * M && largest < 24 * M,
                "the refused geometry is observed BEFORE returning its first piece"
            );
            assert_eq!(
                objects::with_memory(|m| m.stats(Tier::Ram)),
                before,
                "the first admitted piece rolls back when the second cannot fit"
            );
            super::super::retirement::buffer(&mut b).unwrap();
            assert!(Body::reserve_pieces(
                &mut held,
                &mut waiting,
                &mut refusal,
                [Ok((16 * M, 2 * M)), Ok((24 * M, 2 * M))]
            )
            .unwrap());
            assert!(waiting.is_none());
            let ids: alloc::vec::Vec<_> =
                held.iter().map(|b| b.as_ref().unwrap().object()).collect();
            assert_eq!(
                held.iter()
                    .map(|b| b.as_ref().unwrap().physical().bytes)
                    .sum::<u64>(),
                40 * M
            );
            assert!(matches!(
                objects::with_memory(|m| m.allocate(
                    crate::memory::Kind::KvBlock,
                    Tier::Ram,
                    24 * M,
                    2 * M
                )),
                Err(crate::memory::Error::NoSpace)
            ));
            for id in ids {
                assert!(objects::with_memory(|m| m.get(id)).is_ok());
            }
            // The same capabilities supply the original ordered read targets.
            let mut first = held[0].take();
            assert_eq!(first.as_ref().unwrap().physical().bytes, 16 * M);
            super::super::retirement::buffer(&mut first).unwrap();
            for b in held.iter_mut() {
                super::super::retirement::buffer(b).unwrap();
            }
            super::super::retirement::buffer(&mut d).unwrap();
        }
    }
}

#[cfg(test)]
mod metadata_admission_tests {
    extern crate std;
    use super::*;
    use std::io::{Read as _, Seek, SeekFrom};
    mod paths {
        extern crate std;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/support/paths.rs"
        ));
    }
    #[test]
    fn a_cold_body_with_no_read_table_record_keeps_its_reader_and_retries_admission() {
        unsafe {
            let _host = objects::HostPool::new(64 << 20);
            let mut file = std::fs::File::open(paths::present(paths::native_image("8b"))).unwrap();
            let disk_bytes = file.metadata().unwrap().len();
            let mut page = [0; 4096];
            file.read_exact(&mut page).unwrap();
            let header = NativeHeader::parse(&page, disk_bytes).unwrap();
            let span = header.directory();
            let mut bytes = std::vec![0;span.bytes as usize];
            file.seek(SeekFrom::Start(span.offset)).unwrap();
            file.read_exact(&mut bytes).unwrap();
            let bytes = alloc::boxed::Box::leak(bytes.into_boxed_slice());
            let directory = header.bind(bytes).unwrap();
            objects::with_memory(|memory| {
                memory.add_range(
                    Tier::Disk,
                    crate::memory::Range {
                        address: 0,
                        bytes: disk_bytes,
                    },
                )
            })
            .unwrap();
            let source_id = objects::with_memory(|memory| {
                memory.allocate(crate::memory::Kind::Tensor, Tier::Disk, disk_bytes, 512)
            })
            .unwrap();
            let pin = objects::with_memory(|memory| memory.pin(source_id)).unwrap();
            let source = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(pin));
            let mut peers = alloc::vec::Vec::new();
            loop {
                match objects::with_memory(|memory| {
                    memory.allocate(crate::memory::Kind::Tensor, Tier::Ram, 4096, 4096)
                }) {
                    Ok(id) => peers.push(id),
                    Err(crate::memory::Error::Capacity) => break,
                    Err(error) => {
                        panic!("expected records, not physical bytes, to run out: {error:?}")
                    }
                }
            }
            let before = objects::with_memory(|m| (m.stats(Tier::Ram), m.occupancy()));
            assert!(before.0.free_bytes > 32 << 20);
            let parts = Parts {
                disk: crate::disk::weights::SourceDisk::without_io_fixture(disk_bytes),
                source: &*source,
                directory: super::super::ParsedParts::Native(header, directory),
                graph: None,
                next_step: 0x13c9,
                instance: 2,
            };
            let mut body=match Body::new(parts,10) {
                Ok(body)=>body,
                Err((error,_))=>panic!("read-table Capacity must wait with the original cold Body, not fail it: {error:?}"),
            };
            assert!(body.failed_error().is_none());
            assert!(body.metadata.is_none() && body.reads.is_null());
            assert_eq!(body.prepared, 0);
            assert!(body.step.is_none());
            assert_eq!(body.source.object(), source_id);
            assert_eq!(body.instance(), 2);
            assert!(body.waiting_ram.is_some());
            assert!(!body.reserve_native_ram().unwrap());
            let asks = body.staging_room_asks().unwrap();
            assert_eq!(
                asks.len(),
                body.count + 1,
                "the missing original read table is part of admission"
            );
            assert!(asks
                .iter()
                .all(|(tier, ask)| *tier == Tier::Ram && !ask.pieces));
            assert!(objects::with_memory(
                |m| m.needs_room_for_tiered_asks(0, asks.iter().copied().map(Ok))
            )
            .unwrap());
            assert_eq!(
                objects::with_memory(|m| (m.stats(Tier::Ram), m.occupancy())),
                before
            );
            assert_eq!(
                body.poll(121_000_000_000),
                Ok(false),
                "unposted read-table admission does not quarantine device work"
            );
            assert!(body.failed_error().is_none());
            // Return only the needed original neighbour record, then reserve
            // exactly the original read table. No disk lane can accept I/O.
            let peer = peers.pop().unwrap();
            objects::with_memory(|m| m.free(peer)).unwrap();
            assert!(
                !body.reserve_native_ram().unwrap(),
                "this small host fixture still cannot stage the real 16GB model"
            );
            assert!(body.metadata.is_some());
            assert!(!body.reads.is_null());
            assert!(body.failed_error().is_none());
            assert!(body.step.is_none());
            assert_eq!(body.prepared, 0);
            let next = body.next_step_id().unwrap();
            assert!(body.retire().unwrap());
            let returned = body.into_parts(next).ok().unwrap();
            assert_eq!(returned.instance, 2);
            assert_eq!(returned.source.object(), source_id);
            assert_eq!(returned.next_step, next);
            drop(returned);
            for peer in peers {
                objects::with_memory(|m| m.free(peer)).unwrap();
            }
            let source = *alloc::boxed::Box::from_raw(source);
            objects::with_memory(|m| m.unpin(source)).unwrap();
            objects::with_memory(|m| m.free(source_id)).unwrap();
            assert_eq!(objects::with_memory(|m| m.occupancy().0), 0);
        }
    }
}

#[cfg(test)]
impl Body {
    pub(crate) unsafe fn joined_acceptance_fixture(
        parts: Parts,
        mover: crate::gpu::device::mover::Mover<'static, 'static>,
        submission: crate::gpu::execution::Submission<'static>,
        key: crate::gpu::execution::Key,
        signal: &'static core::cell::UnsafeCell<u32>,
        value: u32,
    ) -> Self {
        struct NoDisk;
        impl crate::Device for NoDisk {
            fn post(
                &mut self,
                _: crate::step::Ticket,
                _: &crate::step::Op<'_>,
                _: &[crate::Work],
            ) -> Result<crate::step::Posted> {
                panic!("no disk read is emulated by this handoff fixture")
            }
            fn poll(&mut self) -> Result<Option<crate::step::Completion>> {
                Ok(None)
            }
        }
        let mut body = Self::with_native_plan(parts, 0).ok().unwrap();
        assert!(body.is_native());
        body.attach_gpu(mover).ok().unwrap();
        body.prepare_gpu(submission).unwrap();
        body.append_gpu_op(crate::step::Node {
            device: body.gpu_device(),
            op: crate::step::Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: &[],
        })
        .unwrap();
        body.seal_gpu().unwrap();
        let step = body.step.as_mut().unwrap();
        let gpu = body.gpu.as_mut().unwrap();
        assert_eq!(step.post_ready(&mut [&mut NoDisk, gpu]), Ok(1));
        assert!(gpu.poll().unwrap().is_none());
        signal.get().write_volatile(value); // Explicit host emulation of final SYS release.
        step.complete(1, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), crate::step::Status::Complete);
        body
    }
}
