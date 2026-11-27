// SPDX-License-Identifier: MIT
//! A model source disk and the reader over it. Every read of a model source
//! (an Image's header and directory, a native body, a graph's metadata and
//! its weights, Flash's missed Experts) is an `Op::Move` Step posted through
//! a `SourceDisk`'s lanes.
//!
//! Moved here from `os/image/activation/body.rs` with G5 (docs/todo.md:46):
//! the reader and the disk are `os`'s, not the body's. One `Move` Step a
//! lane at a time, each into that lane's bounce, because a sector transfer
//! writes bytes on both sides of its payload.
use crate::{
    engine::{Device, Node, Op, Status, Step},
    image::FileRange,
    memory::{Move, ObjectId},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{
    mem::{align_of, size_of},
    ptr,
};

/// The front pad a read's arena must leave: one sector, so a payload that
/// starts part-way into its sector still has its whole command in the arena.
/// Measured on the shipped Image: 1,100 of 1,839 disk loads are not
/// sector-aligned and the largest leading offset is 504 B.
pub const FRONT: u64 = 512;
/// Where a reader lane's bounce holds its payload: the same one sector.
const BOUNCE_FRONT: u64 = FRONT;

/// A model source disk: a device a lane, each over the same extents. A
/// weight disk's extents are the catalogue's own record of where each
/// logical object lives; an Image's own disk maps its whole domain to the
/// device at zero. Nothing here guesses a physical offset.
pub struct SourceDisk {
    /// Extent table, borrowed by the queues for the disk's whole life.
    _extents: Option<RamBuffer>,
    /// The devices, their rings and queue records, for every lane's life:
    /// a weight disk has one a negotiated queue, so a Step's reads run one
    /// a lane at once; an Image's own disk has one over every queue, so its
    /// one read spreads its commands across all of them.
    pub(crate) devices: [Option<crate::disk::DiskDevice<SourceQueue>>; LANES],
    pub(crate) lanes: usize,
    /// That object's current pin, borrowed by every plan it sources.
    pub(crate) _pin: Option<crate::memory::Lease>,
    pub(crate) capacity: u64,
}

/// Maximum concurrent logical weight lanes; the canonical reader arbitrates
/// their access to the one physical source and preserves completion ownership.
pub const LANES: usize = 4;
pub type SourceQueue = crate::disk::ExtentQueue<
    'static,
    crate::disk::reader::Reader<crate::disk::virtio_blk::ModelDisk>,
>;
// `post_lanes` names each lane count up to four.
const _: () = assert!(LANES <= 4);
impl SourceDisk {
    /// Handoff/admission fixture only: no queue exists that could accept I/O.
    #[cfg(test)]
    pub(crate) fn without_io_fixture(capacity: u64) -> Self {
        Self {
            _extents: None,
            devices: [const { None }; LANES],
            lanes: 0,
            _pin: None,
            capacity,
        }
    }
    /// A device a port, each over the same `extents`, up to `LANES`.
    ///
    /// # Safety
    /// `extents` stay live for the disk's life.
    unsafe fn over(
        ports: impl Iterator<
            Item = Result<crate::disk::reader::Reader<crate::disk::virtio_blk::ModelDisk>>,
        >,
        extents: &'static [crate::resources::SourceExtent],
        capacity: u64,
    ) -> Result<Self> {
        let mut devices = [const { None }; LANES];
        let mut lanes = 0;
        for (cell, port) in devices.iter_mut().zip(ports) {
            let queue = crate::disk::ExtentQueue::try_new(port?, extents, capacity)
                .map_err(|(error, _)| error)?;
            *cell = Some(crate::disk::DiskDevice::new(queue, u32::MAX)?);
            lanes += 1;
        }
        if lanes == 0 {
            return Err(Error::Engine);
        }
        Ok(Self {
            _extents: None,
            devices,
            lanes,
            _pin: None,
            capacity,
        })
    }
    /// An Image's own disk, `extents` mapping its whole domain: one device
    /// on a port over every negotiated queue, so the one read a native body
    /// posts at a time (it admits its pieces one by one) spreads its
    /// commands across all of them.
    ///
    /// # Safety
    /// `extents` stay live for the disk's life; `reader` is the Image's.
    pub(crate) unsafe fn whole(
        reader: &crate::disk::reader::Reader<crate::disk::virtio_blk::ModelDisk>,
        extents: &'static [crate::resources::SourceExtent],
        capacity: u64,
    ) -> Result<Self> {
        Self::over(core::iter::once(reader.fork()), extents, capacity)
    }
    /// Lane `lane`'s device.
    pub(crate) fn lane(
        &mut self,
        lane: usize,
    ) -> Result<&mut crate::disk::DiskDevice<SourceQueue>> {
        self.devices
            .get_mut(lane)
            .and_then(Option::as_mut)
            .ok_or(Error::State)
    }
    /// Whether any lane holds an accepted read.
    pub(crate) fn in_flight(&self) -> bool {
        self.devices
            .iter()
            .flatten()
            .any(|device| device.in_flight())
    }
    /// `(remaining, in flight)` over every lane's active transfer.
    pub(crate) fn progress(&self) -> (u64, usize) {
        self.devices
            .iter()
            .flatten()
            .fold((0, 0), |(bytes, flight), device| {
                let (remaining, held) = device.progress();
                (bytes.saturating_add(remaining), flight + held)
            })
    }
    /// The first lane a check quarantined, else lane 0, as `(device site,
    /// its class, the queue's site)`.
    pub(crate) fn refusal(&self) -> (u8, u8, u8) {
        self.devices
            .iter()
            .flatten()
            .find(|device| device.site() != 0)
            .or(self.devices[0].as_ref())
            .map_or((0, 0, 0), |device| {
                (device.site(), device.cause(), device.queue_site())
            })
    }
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
        let sources = crate::image::Sources::parse(catalogue).map_err(|_| Error::Invalid)?;
        let count = sources.extent_count();
        if count == 0 {
            return Err(Error::Invalid);
        }
        let bytes = u64::from(count)
            .checked_mul(size_of::<crate::resources::SourceExtent>() as u64)
            .ok_or(Error::Capacity)?;
        let table = RamBuffer::allocate(
            4,
            bytes,
            align_of::<crate::resources::SourceExtent>() as u64,
        )
        .map_err(|_| Error::Capacity)?;
        let slice = core::slice::from_raw_parts_mut(
            table.pointer().cast::<crate::resources::SourceExtent>(),
            count as usize,
        );
        sources.copy_extents(slice).map_err(|_| Error::Invalid)?;
        let ordinal = source_device.checked_sub(1).ok_or(Error::Invalid)?;
        let index = u16::try_from(ordinal).map_err(|_| Error::Capacity)?;
        let port = crate::disk::virtio_blk::ModelDisk::source(index)?;
        let capacity = port.bytes;
        let logical = port.logical;
        // The catalogue's own logical offsets start at zero; every address
        // this disk is asked about is in the domain above, because the plan's
        // source is that object's base plus the Image's offset. Prefix each
        // extent into the same space, or `slice` searches below every one of
        // them and refuses the span as a gap (measured: r14/r15, `detail=0`).
        for extent in slice.iter_mut() {
            extent.logical = extent.logical.checked_add(logical).ok_or(Error::Capacity)?;
        }
        let extents: &'static [crate::resources::SourceExtent] =
            core::slice::from_raw_parts(table.pointer().cast(), count as usize);
        let lanes = port.queues.min(LANES);
        let mut disk = Self::over(
            (0..lanes).map(|lane| port.reader.fork_lane(lane)),
            extents,
            capacity,
        )?;
        let object = port.object;
        disk._pin = Some(objects::with_memory(|m| m.pin(object)).map_err(|_| Error::State)?);
        disk._extents = Some(table);
        Ok(disk)
    }
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
        if self.devices.iter().flatten().any(|device| !device.idle()) {
            return Err(Error::State);
        }
        for device in &mut self.devices {
            *device = None;
        }
        if let Some(pin) = self._pin.take() {
            if let Err((_, pin)) = objects::with_memory(|m| m.try_unpin(pin)) {
                self._pin = Some(pin);
                return Err(Error::State);
            }
        }
        objects::retire_buffer(&mut self._extents).map_err(|_| Error::State)?;
        Ok(true)
    }
}

/// The weight source disk after the body's own loads. A model that reads its
/// own logical ranges later (Flash's missed Experts) reads them through it,
/// one `Move` Step a lane at a time from the owner pass, each into its
/// lane's bounce buffer, because a sector transfer writes bytes on both
/// sides of its payload.
/// Device-held intervals may overlap across lanes: `busy_ns_sum` is a
/// sum of per-read latencies, never elapsed wall time or a partition of it.
#[derive(Clone, Copy, Default)]
pub struct ReadTiming {
    pub busy_ns_sum: u64,
    pub copy_ns: u64,
    pub bytes: u64,
}
#[must_use = "Retain the disk and any Step in flight"]
pub struct WeightReader {
    disk: SourceDisk,
    /// One a lane of the disk: a read in flight on each.
    slots: [Option<ReaderLane>; LANES],
    next: u64,
    reads: u64,
    timing: ReadTiming,
    site: u8,
}
/// One lane's read: its bounce, the live Step's `Move` at an address the
/// Step can borrow, and where the read in flight lands, its payload bytes
/// and the caller's tag.
pub struct ReaderLane {
    bounce: Option<RamBuffer>,
    plan: Option<RamBuffer>,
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
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
        if self.busy() || self.slots.iter().flatten().any(|slot| slot.step.is_some()) {
            return Err(Error::State);
        }
        if !ReaderLane::retire_one(&mut self.slots)? {
            return Ok(false);
        }
        self.disk.retire()
    }
    /// Reads completed, and which check last refused one.
    pub fn timing(&self) -> ReadTiming {
        self.timing
    }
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
        let Some(lane) = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|s| s.pending.is_none()))
        else {
            return Ok(false);
        };
        let from = self.disk._pin.as_ref().ok_or(Error::State)?.object();
        let slot = self.slots[lane].as_mut().ok_or(Error::State)?;
        let plan = match slot.plan(from, self.disk.capacity, source, to, tag) {
            Ok(plan) => plan,
            Err((site, error)) => {
                self.site = site;
                return Err(error);
            }
        };
        match Step::new(
            self.next,
            &[Node {
                device: 0,
                op: Op::Move { plan },
                after: &[],
            }],
            &[],
        ) {
            Ok(step) => slot.step = Some(step),
            Err(_) => {
                slot.pending = None;
                self.site = 5;
                return Err(Error::Invalid);
            }
        }
        self.next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        Ok(true)
    }
    /// Advance every read in flight; the tag of one that drained and whose
    /// payload is at its destination, if any.
    ///
    /// # Safety
    /// Owner core.
    pub unsafe fn poll(&mut self) -> Result<Option<u32>> {
        for lane in 0..LANES {
            let Some(slot) = self.slots[lane].as_mut() else {
                continue;
            };
            if !slot.busy() {
                continue;
            }
            let device = self.disk.devices[lane].as_mut().ok_or(Error::State)?;
            let step = slot.step.as_mut().ok_or(Error::State)?;
            let completion = device.poll().map_err(|_| {
                self.site = 6;
                Error::State
            })?;
            if let Some(completion) = completion {
                let busy = completion.busy_ns;
                step.complete(0, completion).map_err(|_| {
                    self.site = 7;
                    Error::State
                })?;
                self.timing.busy_ns_sum = self.timing.busy_ns_sum.saturating_add(busy);
            }
            if step.status() != Status::Complete {
                let (mut site, mut diagnostic) = (0u8, 0u64);
                post_or_refuse(step, &mut [device], &mut site, &mut diagnostic).map_err(|e| {
                    self.site = 8;
                    e
                })?;
                continue;
            }
            let start = copy_now_ns();
            let (tag, bytes) = slot.land()?;
            self.timing.copy_ns = self
                .timing
                .copy_ns
                .saturating_add(copy_now_ns().saturating_sub(start));
            self.timing.bytes = self.timing.bytes.saturating_add(bytes);
            slot.step = None;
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
        Self {
            bounce: Some(bounce),
            plan: Some(plan),
            step: None,
            pending: None,
        }
    }
    /// Plan one read of `source` from the disk object `from` into this
    /// lane's bounce, its payload at `BOUNCE_FRONT`: the `Move` a Step
    /// posts on this lane, at an address the Step can borrow. A refusal
    /// names its check (a reader's `site`).
    ///
    /// # Safety
    /// Owner core; no read is in flight on this lane.
    unsafe fn plan(
        &mut self,
        from: ObjectId,
        capacity: u64,
        source: FileRange,
        to: *mut u8,
        tag: u32,
    ) -> core::result::Result<&'static Move, (u8, Error)> {
        if self.pending.is_some() {
            return Err((1, Error::State));
        }
        let planned = Plan::of(source, capacity).map_err(|e| (2, e.code()))?;
        let destination = BOUNCE_FRONT - planned.leading as u64;
        if destination + planned.transfer > READER_BOUNCE {
            return Err((3, Error::Capacity));
        }
        let target = self.bounce.as_ref().ok_or((1, Error::State))?.object();
        let first = source.offset & !511;
        let plan = objects::with_memory(|m| {
            let lease = m.pin(from)?;
            let bounce = m.pin(target)?;
            let plan = m.copy_range(&lease, &bounce, first, destination, planned.transfer);
            let _ = m.unpin(bounce);
            let _ = m.unpin(lease);
            plan
        })
        .map_err(|_| (4, Error::Invalid))?;
        let cell = self
            .plan
            .as_ref()
            .ok_or((1, Error::State))?
            .pointer()
            .cast::<Move>();
        cell.write(plan);
        self.pending = Some((to, source.bytes, tag));
        Ok(&*cell)
    }
    /// The read in flight fenced: its payload copied from the bounce to its
    /// destination. Its tag and bytes.
    ///
    /// # Safety
    /// Owner core; the Move this lane planned last fenced.
    unsafe fn land(&mut self) -> Result<(u32, u64)> {
        let (to, bytes, tag) = self.pending.take().ok_or(Error::State)?;
        let from = self
            .bounce
            .as_ref()
            .ok_or(Error::State)?
            .pointer()
            .add(BOUNCE_FRONT as usize);
        core::ptr::copy_nonoverlapping(from, to, bytes as usize);
        Ok((tag, bytes))
    }
    /// Whether a read is planned and not landed.
    fn busy(&self) -> bool {
        self.pending.is_some()
    }
    /// A bounce and a plan cell for each of `count` lanes.
    unsafe fn allocate(count: usize) -> Result<[Option<ReaderLane>; LANES]> {
        let mut slots = [const { None }; LANES];
        for slot in slots.iter_mut().take(count) {
            let bounce =
                RamBuffer::allocate(4, READER_BOUNCE, 2 << 20).map_err(|_| Error::Capacity)?;
            let plan = RamBuffer::allocate(
                4,
                size_of::<Move>() as u64,
                align_of::<Move>().max(16) as u64,
            )
            .map_err(|_| Error::Capacity)?;
            *slot = Some(ReaderLane::new(bounce, plan));
        }
        Ok(slots)
    }
    /// Release one lane's buffers a call; true once none is left.
    unsafe fn retire_one(slots: &mut [Option<ReaderLane>; LANES]) -> Result<bool> {
        if let Some(slot) = slots.iter_mut().find(|slot| slot.is_some()) {
            let lane = slot.as_mut().ok_or(Error::State)?;
            objects::retire_buffer(&mut lane.bounce).map_err(|_| Error::State)?;
            objects::retire_buffer(&mut lane.plan).map_err(|_| Error::State)?;
            *slot = None;
            return Ok(false);
        }
        Ok(true)
    }
}
/// The reader over an opened disk, one bounce and one plan per lane.
impl WeightReader {
    /// Take the disk and allocate each lane's bounce and plan. `first_step`
    /// is the Step ID after the body's own loads.
    ///
    /// # Safety
    /// Boot core; each lane's buffers stay live for the reader's life.
    pub unsafe fn new(
        disk: SourceDisk,
        first_step: u64,
        lanes: usize,
    ) -> core::result::Result<Self, Error> {
        let slots = ReaderLane::allocate(lanes)?;
        Ok(Self {
            disk,
            slots,
            next: first_step,
            reads: 0,
            timing: ReadTiming::default(),
            site: 0,
        })
    }
}

/// Reads that are nodes of a caller's Step rather than each lane's own: the
/// activation's cache fill (`image::activation::body`), whose reads are
/// nodes of the activation's one Step. The same lanes, bounces and plans as
/// `WeightReader`; the caller posts and polls that Step with the disk's
/// devices, lane `i` its device `first + i`, and `landed` copies each
/// fenced payload out of its bounce. A lane's plan cell is rewritten only
/// after its node fenced and its payload landed.
pub struct StepReader {
    slots: [Option<ReaderLane>; LANES],
    /// The node each lane's read in flight is.
    nodes: [u16; LANES],
    /// The Step's device index of lane 0.
    first: usize,
    from: ObjectId,
    capacity: u64,
    /// Which check last refused a read (`WeightReader::site`'s numbers).
    pub site: u8,
}
impl StepReader {
    /// A bounce and a plan for each of `disk`'s lanes, whose devices are the
    /// caller's Step's `first..first + lanes`.
    ///
    /// # Safety
    /// Owner core; `disk` stays open, its pin held, for this reader's life.
    pub unsafe fn new(disk: &SourceDisk, first: usize) -> Result<Self> {
        let from = disk._pin.as_ref().ok_or(Error::State)?.object();
        let slots = ReaderLane::allocate(disk.lanes)?;
        Ok(Self {
            slots,
            nodes: [0; LANES],
            first,
            from,
            capacity: disk.capacity,
            site: 0,
        })
    }
    /// Whether any read is in flight.
    pub fn busy(&self) -> bool {
        self.slots.iter().flatten().any(ReaderLane::busy)
    }
    /// Whether a lane can take another read.
    pub fn free(&self) -> bool {
        self.slots.iter().flatten().any(|slot| !slot.busy())
    }
    /// Begin reading `source` to `to` as a node of `step` on a free lane;
    /// `tag` comes back from `landed`. False when every lane holds a read.
    ///
    /// # Safety
    /// As `WeightReader::read`; `step` is posted with this disk's devices.
    pub unsafe fn read<const N: usize, const B: usize>(
        &mut self,
        step: &mut Step<'static, N, B>,
        source: FileRange,
        to: *mut u8,
        tag: u32,
    ) -> Result<bool> {
        let Some(lane) = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|s| !s.busy()))
        else {
            return Ok(false);
        };
        let slot = self.slots[lane].as_mut().ok_or(Error::State)?;
        let plan = match slot.plan(self.from, self.capacity, source, to, tag) {
            Ok(plan) => plan,
            Err((site, error)) => {
                self.site = site;
                return Err(error);
            }
        };
        match step.append(Node {
            device: self.first + lane,
            op: Op::Move { plan },
            after: &[],
        }) {
            Ok(node) => self.nodes[lane] = node,
            Err(error) => {
                slot.pending = None;
                self.site = 5;
                return Err(error);
            }
        }
        Ok(true)
    }
    /// The tag of a read whose node fenced, its payload copied out of the
    /// bounce, if any.
    ///
    /// # Safety
    /// Owner core; `step` is the Step `read` appended to.
    pub unsafe fn landed<const N: usize, const B: usize>(
        &mut self,
        step: &Step<'static, N, B>,
    ) -> Result<Option<u32>> {
        for lane in 0..LANES {
            let Some(slot) = self.slots[lane].as_mut() else {
                continue;
            };
            if !slot.busy() {
                continue;
            }
            let Ok(node) = step.completed_node(self.nodes[lane]) else {
                continue;
            };
            let plan = slot
                .plan
                .as_ref()
                .ok_or(Error::State)?
                .pointer()
                .cast::<Move>()
                .cast_const();
            if node.device != self.first + lane
                || !matches!(node.op, Op::Move { plan: p } if ptr::eq(p, plan))
            {
                return Err(Error::Stale);
            }
            return Ok(Some(slot.land()?.0));
        }
        Ok(None)
    }
    /// Release one lane's buffers a call; true once none is left.
    ///
    /// # Safety
    /// Owner core; no read in flight.
    pub unsafe fn retire(&mut self) -> Result<bool> {
        if self.busy() {
            return Err(Error::State);
        }
        ReaderLane::retire_one(&mut self.slots)
    }
}

fn copy_now_ns() -> u64 {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        unsafe { crate::platform::envelope::role_now_ns() }
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    {
        0
    }
}
