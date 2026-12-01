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
    memory::{CoherentRam, MemoryRegion, Move},
    platform::objects,
    Error, Result,
};
use core::mem::{align_of, size_of};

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
    _extents: Option<MemoryRegion<CoherentRam>>,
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
        let sources = crate::image::Sources::parse(catalogue)?;
        let count = sources.extent_count();
        if count == 0 {
            return Err(Error::Invalid);
        }
        let bytes = u64::from(count)
            .checked_mul(size_of::<crate::resources::SourceExtent>() as u64)
            .ok_or(Error::Capacity)?;
        let table = MemoryRegion::allocate(
            4,
            bytes,
            align_of::<crate::resources::SourceExtent>() as u64,
        )?;
        let slice = core::slice::from_raw_parts_mut(
            table.pointer().cast::<crate::resources::SourceExtent>(),
            count as usize,
        );
        sources.copy_extents(slice)?;
        let ordinal = source_device.checked_sub(1).ok_or(Error::Invalid)?;
        let index = u16::try_from(ordinal)?;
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
        disk._pin = Some(objects::with_memory(|m| m.pin(object))?);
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
        MemoryRegion::retire_slot(&mut self._extents)?;
        Ok(true)
    }
}

/// Device-held intervals may overlap across lanes: `busy_ns_sum` is a
/// sum of per-read latencies, never elapsed wall time or a partition of it.
#[derive(Clone, Copy, Default)]
pub struct ReadTiming {
    pub busy_ns_sum: u64,
    pub copy_ns: u64,
    pub bytes: u64,
}
/// The weight source disk after the body's own loads. A model that reads its
/// own logical ranges later (Flash's missed Experts, the RAM seed) reads them
/// through it, one `Move` Step a lane at a time from the owner pass, each
/// into its lane's bounce buffer, because a sector transfer writes bytes on
/// both sides of its payload.
#[must_use = "Retain the disk and any Step in flight"]
pub struct WeightReader {
    disk: SourceDisk,
    lanes: ReadLanes,
    /// The Step of the read in flight on each lane.
    steps: [Option<Step<'static>>; LANES],
    next: u64,
    reads: u64,
    timing: ReadTiming,
}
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
        Ok(Self {
            disk,
            lanes: ReadLanes::new(lanes, 0)?,
            steps: [const { None }; LANES],
            next: first_step,
            reads: 0,
            timing: ReadTiming::default(),
        })
    }
    pub fn capacity(&self) -> u64 {
        self.disk.capacity
    }
    /// Whether any read is in flight.
    pub fn busy(&self) -> bool {
        self.lanes.busy()
    }
    /// Whether a lane can take another read.
    pub fn free(&self) -> bool {
        self.lanes.free()
    }
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
        if self.steps.iter().any(Option::is_some) {
            return Err(Error::State);
        }
        if !self.lanes.retire()? {
            return Ok(false);
        }
        self.disk.retire()
    }
    /// Reads completed.
    pub fn timing(&self) -> ReadTiming {
        self.timing
    }
    pub fn reads(&self) -> u64 {
        self.reads
    }
    /// Begin reading `source`, a logical range of the weight source disk, to
    /// `to`, on a free lane; `tag` comes back from `poll` when it is done.
    /// False when every lane holds a read.
    ///
    /// # Safety
    /// Owner core. `to` holds `source.bytes`, and nothing reads them until
    /// `poll` reports this read done.
    pub unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
        let Some((lane, node)) = self.lanes.plan(&self.disk, source, to, tag)? else {
            return Ok(false);
        };
        // Each lane's Step is posted with that lane's one device (`poll`).
        match Step::new(self.next, &[Node { device: 0, ..node }], &[]) {
            Ok(step) => self.steps[lane] = Some(step),
            Err(_) => {
                self.lanes.abort(lane);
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
            if !self.lanes.pending(lane) {
                continue;
            }
            let device = self.disk.devices[lane].as_mut().ok_or(Error::State)?;
            let step = self.steps[lane].as_mut().ok_or(Error::State)?;
            let completion = device.poll()?;
            if let Some(completion) = completion {
                let busy = completion.busy_ns;
                step.complete(0, completion)?;
                self.timing.busy_ns_sum = self.timing.busy_ns_sum.saturating_add(busy);
            }
            let Some(done) = step.retirement() else {
                step.post_ready(&mut [device])?;
                continue;
            };
            let status = done.status();
            let start = copy_now_ns();
            self.steps[lane] = None;
            let (tag, bytes) = self.lanes.finish(lane, status)?;
            self.timing.copy_ns = self
                .timing
                .copy_ns
                .saturating_add(copy_now_ns().saturating_sub(start));
            self.timing.bytes = self.timing.bytes.saturating_add(bytes);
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

/// One lane's bounce, the live `Move` at an address a Step can borrow, and
/// where the read in flight lands: its payload bytes and the caller's tag.
struct ReaderLane {
    bounce: Option<MemoryRegion<CoherentRam>>,
    plan: Option<MemoryRegion<CoherentRam>>,
    pending: Option<(*mut u8, u64, u32)>,
}
/// The reader's bounce: a sector of room, the largest read, and its tail.
const READER_BOUNCE: u64 = 8 << 20;
/// The lanes every read of the weight source goes through, whoever owns the
/// Step that carries it: `WeightReader` (one Step a read) or the activation's
/// cache fill (`read` and `landed`, nodes of the activation's one Step, lane
/// `i` its device `first + i`). A lane's plan cell is rewritten only after its
/// node fenced and its payload landed.
pub struct ReadLanes {
    slots: [Option<ReaderLane>; LANES],
    /// The node each lane's read in flight is, in a caller's Step.
    nodes: [u16; LANES],
    /// The Step's device index of lane 0.
    first: usize,
}
impl ReadLanes {
    /// A bounce and a plan cell for each of `count` lanes.
    ///
    /// # Safety
    /// Owner core; the buffers stay live for the lanes' life.
    pub unsafe fn new(count: usize, first: usize) -> Result<Self> {
        let mut slots = [const { None }; LANES];
        for slot in slots.iter_mut().take(count) {
            let bounce =
                MemoryRegion::allocate(4, READER_BOUNCE, 2 << 20)?;
            let plan = MemoryRegion::allocate(
                4,
                size_of::<Move>() as u64,
                align_of::<Move>().max(16) as u64,
            )?;
            *slot = Some(ReaderLane {
                bounce: Some(bounce),
                plan: Some(plan),
                pending: None,
            });
        }
        Ok(Self {
            slots,
            nodes: [0; LANES],
            first,
        })
    }
    /// Whether any read is in flight.
    pub fn busy(&self) -> bool {
        self.slots.iter().flatten().any(|s| s.pending.is_some())
    }
    /// Whether a lane can take another read.
    pub fn free(&self) -> bool {
        self.slots.iter().flatten().any(|s| s.pending.is_none())
    }
    fn pending(&self, lane: usize) -> bool {
        self.slots[lane].as_ref().is_some_and(|s| s.pending.is_some())
    }
    fn abort(&mut self, lane: usize) {
        if let Some(slot) = self.slots[lane].as_mut() {
            slot.pending = None;
        }
    }
    /// Plan one read of `source` from the disk object into a free lane's
    /// bounce, its payload at `BOUNCE_FRONT`: the lane and the `Move` node a
    /// Step posts on it, at an address the Step can borrow. `None` when every
    /// lane holds a read.
    ///
    /// # Safety
    /// Owner core. `to` holds `source.bytes`, and nothing reads them until
    /// the read landed.
    unsafe fn plan(
        &mut self,
        disk: &SourceDisk,
        source: FileRange,
        to: *mut u8,
        tag: u32,
    ) -> Result<Option<(usize, Node<'static>)>> {
        let Some(lane) = self.slots.iter().position(|s| s.as_ref().is_some_and(|s| s.pending.is_none())) else {
            return Ok(None);
        };
        let slot = self.slots[lane].as_mut().ok_or(Error::State)?;
        let planned = Plan::of(source, disk.capacity).map_err(PlanError::code)?;
        let from = disk._pin.as_ref().ok_or(Error::State)?;
        let mut target = slot
            .bounce
            .as_mut()
            .ok_or(Error::State)?
            .slice_mut(BOUNCE_FRONT - planned.leading as u64, planned.transfer)?;
        let plan = objects::with_memory(|m| {
            m.copy_range(&m.region(from, source.offset & !511, target.bytes()), &mut target)
        })?;
        let cell = slot.plan.as_ref().ok_or(Error::State)?.pointer().cast::<Move>();
        cell.write(plan);
        slot.pending = Some((to, source.bytes, tag));
        Ok(Some((
            lane,
            Node {
                device: self.first + lane,
                op: Op::Move { plan: &*cell },
                gated: false,
            },
        )))
    }
    /// The read in flight on `lane` fenced: its payload copied from the
    /// bounce to its destination. Its tag and bytes.
    ///
    /// # Safety
    /// Owner core; the Move this lane planned last fenced.
    unsafe fn land(&mut self, lane: usize) -> Result<(u32, u64)> {
        let slot = self.slots[lane].as_mut().ok_or(Error::State)?;
        let (to, bytes, tag) = slot.pending.take().ok_or(Error::State)?;
        let from = slot
            .bounce
            .as_ref()
            .ok_or(Error::State)?
            .slice(BOUNCE_FRONT, bytes)?;
        core::ptr::copy_nonoverlapping(from.cpu(), to, bytes as usize);
        Ok((tag, bytes))
    }
    /// The caller collected the original terminal record; no lane still owns the bounce.
    unsafe fn finish(&mut self, lane: usize, status: Status) -> Result<(u32, u64)> {
        if status == Status::Complete {
            return self.land(lane);
        }
        self.abort(lane);
        Err(match status {
            Status::Failed(error) => error,
            _ => Error::State,
        })
    }
    /// Begin reading `source` to `to` as a node of `step` on a free lane;
    /// `tag` comes back from `landed`. False when every lane holds a read.
    ///
    /// # Safety
    /// As `WeightReader::read`; `step` is posted with the disk's devices.
    pub unsafe fn read(
        &mut self,
        step: &mut Step<'static>,
        disk: &SourceDisk,
        source: FileRange,
        to: *mut u8,
        tag: u32,
    ) -> Result<bool> {
        let Some((lane, node)) = self.plan(disk, source, to, tag)? else {
            return Ok(false);
        };
        match step.append(node) {
            Ok(index) => self.nodes[lane] = index,
            Err(error) => {
                self.abort(lane);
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
    pub unsafe fn landed(
        &mut self,
        step: &Step<'static>,
    ) -> Result<Option<u32>> {
        for lane in 0..LANES {
            if self.pending(lane) && step.completed_node(self.nodes[lane]).is_ok() {
                return Ok(Some(self.land(lane)?.0));
            }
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
        if let Some(slot) = self.slots.iter_mut().find(|slot| slot.is_some()) {
            let lane = slot.as_mut().ok_or(Error::State)?;
            MemoryRegion::retire_slot(&mut lane.bounce)?;
            MemoryRegion::retire_slot(&mut lane.plan)?;
            *slot = None;
            return Ok(false);
        }
        Ok(true)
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

#[cfg(test)]
mod tests {
    use super::*;
    impl SourceDisk {
        /// Handoff/admission fixture only: no queue exists that could accept I/O.
        pub(crate) fn without_io_fixture(capacity: u64) -> Self {
            Self {
                _extents: None,
                devices: [const { None }; LANES],
                lanes: 0,
                _pin: None,
                capacity,
            }
        }
    }
    /// Device check 24 (c6dccbc64): Flash's RAM seed posts an Expert's three
    /// parts on three lanes, and the second lane's Step named device 1 while
    /// `poll` posts it with its lane's one device, so `post_ready` refused it
    /// Invalid and activation stopped at `bind_error` step `weights`.
    #[test]
    fn every_lane_posts_its_read_on_its_own_device() {
        use crate::engine::{Device, Posted, Ticket};
        use crate::memory::{Kind, Tier};
        struct Lane;
        impl Device for Lane {
            fn post(&mut self, _: Ticket, _: &Op<'_>, _: &[crate::Work]) -> Result<Posted> {
                Ok(Posted::Accepted)
            }
            fn poll(&mut self) -> Result<Option<crate::engine::Completion>> {
                Ok(None)
            }
        }
        let _pool = objects::HostPool::new(3 * READER_BOUNCE as usize + (8 << 20));
        unsafe {
            let object =
                objects::with_memory(|m| m.allocate(Kind::Tensor, Tier::Ram, 1 << 20, 4096)).unwrap();
            let mut disk = SourceDisk::without_io_fixture(1 << 20);
            disk._pin = Some(objects::with_memory(|m| m.pin(object)).unwrap());
            let mut reader = WeightReader::new(disk, 1, 3).unwrap();
            let mut to = [0u8; 3 * 512];
            for tag in 0..3u32 {
                let source = FileRange { offset: u64::from(tag) * 8192 + 100, bytes: 512 };
                assert!(reader.read(source, to.as_mut_ptr().add(tag as usize * 512), tag).unwrap());
            }
            for step in reader.steps.iter_mut().flatten() {
                assert_eq!(step.post_ready(&mut [&mut Lane]), Ok(1));
            }
        }
    }
}
