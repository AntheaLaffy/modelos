// SPDX-License-Identifier: MIT
//! The weight source disk and the reader over it: the Image's own extents,
//! one negotiated queue a lane, and a read in flight on each.
//!
//! Moved here from `os/image/activation/body.rs` with G5 (docs/todo.md:46):
//! the reader and the disk are `os`'s, not the body's. One `Move` Step a
//! lane at a time, each into that lane's bounce, because a sector transfer
//! writes bytes on both sides of its payload.
use crate::{
    engine::{Device, Node, Op, Status, Step},
    image::FileRange,
    memory::{Move, ObjectId, Tier},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{mem::{align_of, size_of}, ptr};

/// The front pad a read's arena must leave: one sector, so a payload that
/// starts part-way into its sector still has its whole command in the arena.
/// Measured on the shipped Image: 1,100 of 1,839 disk loads are not
/// sector-aligned and the largest leading offset is 504 B.
pub const FRONT: u64 = 512;
/// Where a reader lane's bounce holds its payload: the same one sector.
const BOUNCE_FRONT: u64 = FRONT;

/// The weight source disk and the catalogue's extents over it. The extents
/// are the Image's own record of where each logical object lives, so nothing
/// here guesses a physical offset.
pub struct WeightDisk {
    /// Extent table, borrowed by the queues for the disk's whole life.
    _extents: RamBuffer,
    /// The device, its rings and queue records, for every lane's life.
    _disk: crate::disk::virtio_blk::ModelDisk,
    /// One device a negotiated queue, each over the same extents: lane 0
    /// serves the body's own loads, and the reader keeps one Move in flight
    /// on each lane.
    pub(crate) devices: [Option<crate::disk::DiskDevice<WeightQueue>>; LANES],
    pub(crate) lanes: usize,
    /// The disk as one logical object, which a `Move` needs as its source.
    object: ObjectId,
    /// That object's current pin, borrowed by every plan it sources.
    pub(crate) _pin: crate::memory::Lease,
    pub(crate) capacity: u64,
}

pub type WeightQueue = crate::disk::ExtentQueue<'static, Lane>;

/// Lanes of the weight source disk: as many of its negotiated queues, up to
/// this many. A Move holds its device until it drains and a device holds one
/// Move, so the Expert reads of a step went one at a time on one queue
/// (Flash's body at 1.14 GB/s against the native body's 8.90).
pub const LANES: usize = 4;

/// One negotiated virtio queue of the weight source disk as a queue of its
/// own. Its record lives in the retained `ModelDisk`'s records Object.
pub struct Lane(*mut crate::disk::virtio_blk::VirtioBlockQueue);
impl Lane {
    pub fn queue(&self) -> &crate::disk::virtio_blk::VirtioBlockQueue {
        unsafe { &*self.0 }
    }
    pub fn queue_mut(&mut self) -> &mut crate::disk::virtio_blk::VirtioBlockQueue {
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
    pub unsafe fn open(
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
    pub(crate) fn post_lanes(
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
pub struct ReaderLane {
    bounce: RamBuffer,
    plan: RamBuffer,
    step: Option<Step<'static, 1, 0>>,
    pending: Option<(*mut u8, u64, u32)>,
}
/// The reader's bounce: a sector of room, the largest read, and its tail.
pub const READER_BOUNCE: u64 = 8 << 20;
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
    pub(crate) fn code(self) -> Error {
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
pub(crate) fn status_code(status: Status) -> u64 {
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
pub(crate) fn post_or_refuse<const N: usize>(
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
/// A lane's read state, allocated by the body that opens the disk.
impl ReaderLane {
    pub fn new(bounce: RamBuffer, plan: RamBuffer) -> Self {
        Self { bounce, plan, step: None, pending: None }
    }
}
/// The reader over an opened disk, one bounce and one plan per lane.
impl WeightReader {
    /// Take the disk and allocate each lane's bounce and plan. `first_step`
    /// is the Step ID after the body's own loads.
    ///
    /// # Safety
    /// Boot core; each lane's buffers stay live for the reader's life.
    pub unsafe fn new(disk: WeightDisk, first_step: u64, lanes: usize) -> core::result::Result<Self, Error> {
        let mut slots = [const { None }; LANES];
        for slot in slots.iter_mut().take(lanes) {
            let bounce = RamBuffer::allocate(4, READER_BOUNCE, 2 << 20).map_err(|_| Error::Capacity)?;
            let plan = RamBuffer::allocate(4, size_of::<Move>() as u64, align_of::<Move>().max(16) as u64)
                .map_err(|_| Error::Capacity)?;
            *slot = Some(ReaderLane::new(bounce, plan));
        }
        Ok(Self { disk, slots, next: first_step, reads: 0, site: 0 })
    }
}
