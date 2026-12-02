// SPDX-License-Identifier: MIT
//! A model source disk and the reader over it. Every read of a model source
//! (an Image's header and directory, a native body, a graph's metadata and
//! its weights, Flash's missed Experts) is an `Op::Move` Step posted through
//! a `SourceDisk`'s lanes.
//!
//! Moved here from `os/image/activation/body.rs` with G5 (docs/todo.md:46):
//! the reader and the disk are `os`'s, not the body's. One `Move` node a
//! lane at a time, each into that lane's bounce, because a sector transfer
//! writes bytes on both sides of its payload.
use crate::{
    engine::{step::Storage, Device, Node, Op, Step},
    image::FileRange,
    memory::{CoherentRam, MemoryRegion, Move},
    model::program::StepTicket,
    platform::objects,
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
impl SourceDisk {
    /// A device a port, each over the same `extents`, up to `LANES`.
    ///
    /// # Safety
    /// `extents` stay live for the disk's life.
    unsafe fn over(
        ports: impl Iterator<Item = crate::disk::reader::Reader<crate::disk::virtio_blk::ModelDisk>>,
        extents: &'static [crate::resources::SourceExtent],
        capacity: u64,
    ) -> Result<Self> {
        let mut devices = [const { None }; LANES];
        let mut lanes = 0;
        for (cell, port) in devices.iter_mut().zip(ports) {
            let queue = crate::disk::ExtentQueue::try_new(port, extents, capacity)
                .map_err(|(error, _)| error)?;
            *cell = Some(crate::disk::DiskDevice::new(queue, u32::MAX));
            lanes += 1;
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
        let bytes = u64::from(count) * size_of::<crate::resources::SourceExtent>() as u64;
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
/// through it, one `Move` node a lane at a time in the owner's Step, each
/// into its lane's bounce buffer, because a sector transfer writes bytes on
/// both sides of its payload.
#[must_use = "Retain the disk and any Step in flight"]
pub struct WeightReader {
    disk: SourceDisk,
    lanes: ReadLanes,
    /// All live lane reads share the owner's open Step and its retained storage.
    step: Option<StepTicket<'static, ()>>,
    spare: Storage<'static>,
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
            step: None,
            spare: Storage::default(),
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
        self.lanes.free() && self.step.as_ref().is_none_or(|step|
            step.step.node_count() <= usize::from(u16::MAX))
    }
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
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
        if !self.free() { return Ok(false); }
        if self.step.is_none() {
            self.step = Some(StepTicket::new(
                Step::open_in(self.next, &[], core::mem::take(&mut self.spare))?, (), None,
            ));
            self.next += 1;
        }
        self.lanes.read(&mut self.step.as_mut().unwrap().step, &self.disk, source, to, tag)
    }
    /// Advance every read in flight; the tag of one that drained and whose
    /// payload is at its destination, if any.
    ///
    /// # Safety
    /// Owner core.
    pub unsafe fn poll(&mut self) -> Result<Option<u32>> {
        let Some(step) = self.step.as_mut() else { return Ok(None) };
        let mut ports = [const { core::mem::MaybeUninit::<&mut dyn Device>::uninit() }; LANES];
        for (port, device) in ports.iter_mut().zip(&mut self.disk.devices[..self.disk.lanes]) {
            port.write(device.as_mut().unwrap());
        }
        let devices = core::slice::from_raw_parts_mut(ports.as_mut_ptr().cast(), self.disk.lanes);
        let before = step.busy().copy_ns;
        let result = step.poll(devices);
        self.timing.busy_ns_sum = self.timing.busy_ns_sum.saturating_add(step.busy().copy_ns - before);
        result?;
        let start = crate::platform::envelope::now_ns();
        let landed = self.lanes.landed(&step.step)?;
        if let Some((_, bytes)) = landed {
            self.timing.copy_ns = self.timing.copy_ns
                .saturating_add(crate::platform::envelope::now_ns().saturating_sub(start));
            self.timing.bytes = self.timing.bytes.saturating_add(bytes);
            self.reads += 1;
        }
        if !self.lanes.busy() {
            step.step.seal();
            self.spare = self.step.take().unwrap().into_storage();
        }
        Ok(landed.map(|(tag, _)| tag))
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

impl Plan {
    /// The command for one load: a sector-aligned span of `source.bytes`
    /// starting at the sector at or below `source.offset`, whole sectors
    /// long.
    pub fn of(source: FileRange) -> Self {
        let first = source.offset & !511;
        // A sector offset is under the arena's one-sector front pad.
        let leading = (source.offset - first) as usize;
        Self {
            leading,
            logical: source.bytes as usize,
            transfer: (source.bytes + leading as u64 + 511) & !511,
        }
    }
}

/// A sector read's completion owns either its bounce payload or the saved
/// neighbours of a direct DMA. Both are published only after the same node fences.
pub(crate) struct ReadCompletion<const PAD: usize = 1024> {
    node: u16,
    geometry: Plan,
    to: *mut u8,
    bounce: Option<*const u8>,
    padding: [u8; PAD],
}
impl<const PAD: usize> ReadCompletion<PAD> {
    /// `to` is the transfer start for direct DMA, the payload destination for
    /// a bounce. A private direct backing uses its whole transfer as payload.
    ///
    /// # Safety
    /// Owner core, before posting; both buffers stay live until completion.
    /// Direct DMA has 1024 padding bytes; bounce reads need none.
    pub(crate) unsafe fn new(
        node: u16, geometry: Plan, to: *mut u8, bounce: Option<*const u8>,
    ) -> Self {
        let mut read = Self { node, geometry, to, bounce, padding: [0; PAD] };
        if bounce.is_none() {
            let end = geometry.leading + geometry.logical;
            ptr::copy_nonoverlapping(to, read.padding.as_mut_ptr(), geometry.leading);
            ptr::copy_nonoverlapping(to.add(end), read.padding.as_mut_ptr().add(512),
                geometry.transfer as usize - end);
        }
        read
    }
    /// Finish only this read's fenced node. Its owner removes this completion
    /// before reusing either buffer or publishing its tag/payload.
    pub(crate) unsafe fn landed(&self, step: &Step<'_>) -> bool {
        if step.completed_node(self.node).is_err() { return false; }
        let Plan { leading, logical, transfer } = self.geometry;
        if let Some(from) = self.bounce {
            ptr::copy_nonoverlapping(from.add(leading), self.to, logical);
        } else {
            let end = leading + logical;
            ptr::copy_nonoverlapping(self.padding.as_ptr(), self.to, leading);
            ptr::copy_nonoverlapping(self.padding.as_ptr().add(512), self.to.add(end),
                transfer as usize - end);
        }
        true
    }
}

/// One allocation holds the bounce then the live `Move` a Step borrows, and
/// where the read in flight lands: its payload bytes and the caller's tag.
struct ReaderLane {
    bounce: Option<MemoryRegion<CoherentRam>>,
    pending: Option<(ReadCompletion<0>, u32)>,
}
/// The reader's bounce: a sector of room, the largest read, and its tail.
const READER_BOUNCE: u64 = 8 << 20;
/// The lanes every read of the weight source goes through, whoever owns the
/// Step that carries it: `WeightReader` or the activation's
/// cache fill (`read` and `landed`, nodes of the activation's one Step, lane
/// `i` its device `first + i`). A lane's plan cell is rewritten only after its
/// node fenced and its payload landed.
pub struct ReadLanes {
    slots: [Option<ReaderLane>; LANES],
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
            let bounce = MemoryRegion::allocate(
                4, READER_BOUNCE + size_of::<Move>() as u64, (2 << 20).max(align_of::<Move>() as u64),
            )?;
            *slot = Some(ReaderLane {
                bounce: Some(bounce),
                pending: None,
            });
        }
        Ok(Self {
            slots,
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
        let Some(lane) = self.slots.iter().position(|s| s.as_ref().is_some_and(|s| s.pending.is_none())) else {
            return Ok(false);
        };
        let slot = self.slots[lane].as_mut().unwrap();
        let planned = Plan::of(source);
        let from = disk._pin.as_ref().unwrap();
        let cell = slot.bounce.as_ref().unwrap().pointer().add(READER_BOUNCE as usize).cast::<Move>();
        let mut target = slot
            .bounce
            .as_mut()
            .unwrap()
            .slice_mut(BOUNCE_FRONT - planned.leading as u64, planned.transfer);
        let plan = objects::with_memory(|m| {
            m.copy_range(&m.region(from, source.offset & !511, target.bytes()), &mut target)
        })?;
        cell.write(plan);
        let node = step.append(Node {
            device: self.first + lane,
            op: Op::Move { plan: &*cell },
            after: 0,
        })?;
        slot.pending = Some((ReadCompletion::new(node, planned, to, Some(target.cpu_mut())), tag));
        Ok(true)
    }
    /// The tag and byte count of a read whose node fenced, its payload copied out of the
    /// bounce, if any.
    ///
    /// # Safety
    /// Owner core; `step` is the Step `read` appended to.
    pub unsafe fn landed(
        &mut self,
        step: &Step<'static>,
    ) -> Result<Option<(u32, u64)>> {
        if let Some(error) = step.failure() { return Err(error); }
        for slot in self.slots.iter_mut().flatten() {
            if slot.pending.as_ref().is_some_and(|(read, _)| read.landed(step)) {
                let (read, tag) = slot.pending.take().unwrap();
                return Ok(Some((tag, read.geometry.logical as u64)));
            }
        }
        Ok(None)
    }
    /// Release one lane's buffers a call; true once none is left.
    ///
    /// # Safety
    /// Owner core; no read in flight.
    pub unsafe fn retire(&mut self) -> Result<bool> {
        if let Some(slot) = self.slots.iter_mut().find(|slot| slot.is_some()) {
            let lane = slot.as_mut().unwrap();
            MemoryRegion::retire_slot(&mut lane.bounce)?;
            *slot = None;
            return Ok(false);
        }
        Ok(true)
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
    /// Device check 24 (c6dccbc64): every lane must post on its own device.
    /// Delayed and failed completions must never publish a bounce early.
    #[test]
    fn every_lane_posts_its_read_on_its_own_device() {
        use crate::engine::{Completion, Posted, Ticket};
        use crate::memory::{Kind, Tier};
        struct Lane {
            ticket: Option<Ticket>,
            ready: bool,
            result: Result<()>,
            payload: *mut u8,
            value: u8,
        }
        impl Device for Lane {
            fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[crate::Work]) -> Result<Posted> {
                if self.ticket.is_some() { return Ok(Posted::Busy); }
                self.ticket = Some(ticket);
                Ok(Posted::Accepted)
            }
            fn poll(&mut self) -> Result<Option<Completion>> {
                if !self.ready { return Ok(None); }
                Ok(self.ticket.take().map(|ticket| {
                    unsafe { core::ptr::write_bytes(self.payload, self.value, 512); }
                    Completion { ticket, result: self.result, busy_ns: 7 }
                }))
            }
        }
        let _pool = objects::HostPool::new(3 * READER_BOUNCE as usize + (8 << 20));
        unsafe {
            let object =
                objects::with_memory(|m| m.allocate(Kind::Tensor, Tier::Ram, 1 << 20, 4096)).unwrap();
            let mut disk = SourceDisk::without_io_fixture(1 << 20);
            disk._pin = Some(objects::with_memory(|m| m.pin(object)).unwrap());
            let before = objects::with_memory(|m| m.objects().count());
            let mut reader = WeightReader::new(disk, 1, 3).unwrap();
            assert_eq!(objects::with_memory(|m| m.objects().count()), before + 3);
            for lane in reader.lanes.slots.iter().flatten() {
                let region = lane.bounce.as_ref().unwrap();
                assert_eq!(region.address() % (2 << 20), 0);
                assert!(region.bytes() >= READER_BOUNCE + size_of::<Move>() as u64);
                assert_eq!((region.pointer() as usize + READER_BOUNCE as usize) % align_of::<Move>(), 0);
            }
            let mut to = [0u8; 3 * 512];
            for tag in 0..3u32 {
                let source = FileRange { offset: u64::from(tag) * 8192 + 100, bytes: 512 };
                assert!(reader.read(source, to.as_mut_ptr().add(tag as usize * 512), tag).unwrap());
            }
            let mut lanes: [Lane; 3] = core::array::from_fn(|i| Lane {
                ticket: None, ready: false, result: Ok(()), value: (i + 1) as u8,
                payload: reader.lanes.slots[i].as_ref().unwrap().bounce.as_ref().unwrap()
                    .pointer().add(BOUNCE_FRONT as usize),
            });
            let [a, b, c] = &mut lanes;
            let task = reader.step.as_mut().unwrap();
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!((a.ticket.unwrap().op, b.ticket.unwrap().op, c.ticket.unwrap().op), (0, 1, 2));
            assert_eq!(reader.lanes.landed(&task.step), Ok(None));
            assert_eq!(to, [0; 3 * 512]);
            b.ready = true;
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((1, 512))));
            assert_eq!(&to[512..1024], &[2; 512]);
            assert_eq!(&to[..512], &[0; 512]);
            assert_eq!(reader.lanes.landed(&task.step), Ok(None));
            // Reuse a completed lane while the other two still own their reads.
            assert!(reader.read(FileRange { offset: 100, bytes: 512 }, to.as_mut_ptr().add(512), 3).unwrap());
            let task = reader.step.as_mut().unwrap();
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((3, 512))));
            a.ready = true;
            c.ready = true;
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((0, 512))));
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((2, 512))));
            assert_eq!(reader.lanes.landed(&task.step), Ok(None));
            assert_eq!((&to[..512], &to[1024..]), (&[1; 512][..], &[3; 512][..]));
            assert_eq!(task.busy().copy_ns, 28);
            assert!(!reader.lanes.busy());
            task.step.seal();
            assert!(task.retirement().unwrap().succeeded());
            reader.spare = reader.step.take().unwrap().into_storage();
            // The next read reuses the drained Step storage and has a fresh ticket.
            a.result = Err(Error::Engine);
            a.value = 9;
            assert!(reader.read(FileRange { offset: 100, bytes: 512 }, to.as_mut_ptr(), 4).unwrap());
            let task = reader.step.as_mut().unwrap();
            assert_eq!(task.step.id(), 2);
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!(a.ticket, None);
            assert_eq!(reader.lanes.landed(&task.step), Err(Error::Engine));
            assert_eq!(&to[..512], &[1; 512], "failed device output stays in its bounce");
        }
    }
}
