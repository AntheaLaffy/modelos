// SPDX-License-Identifier: MIT
//! The model disks: one virtio-blk `BlockQueue` over the shared split-ring
//! transport in `pci::virtio`.
//!
//! The system Image is an NVMe disk; the model disks are virtio-blk, because
//! that is what the guest attaches and what the frozen benchmark attachments
//! name. Both reach RAM through the same `BlockQueue` trait, so the move logic
//! has one implementation and each transport supplies only its own queue.
//!
//! One request is a three-descriptor chain: a read/write header the driver
//! writes, the data buffer, and a one-byte status the device writes. The
//! status byte is what a completion means: zero is success, and the spec makes
//! every other value a device-side failure for that request alone.

use super::Refusal;
use crate::pci::virtio;
use crate::{
    disk::BlockQueue,
    memory::{Location, Tier},
    step::Posted,
    Error, Result,
};

// Per-controller budget; the negotiated ring may be smaller. Three
// descriptors per request leave up to 42 independent reads in flight.
const QUEUE_MAX: usize = 128;
// A bounded physical request avoids handing a whole model bank to one
// command; adjacent slices can occupy distinct chains at the same time.
const REQUEST_BYTES: u32 = 4 * 1024 * 1024;

/// The request header: type, reserved, and the 64-bit 512-byte sector.
pub const HEADER_BYTES: usize = 16;
/// One request's whole staging: its header, then its status byte.
pub const SLOT_BYTES: usize = 32;
/// Where in a slot the device writes the status byte.
pub const STATUS_AT: usize = HEADER_BYTES;
/// Descriptors one request's chain takes: header, data, status.
pub const CHAIN: usize = 3;

/// A read: the device writes the data buffer.
pub const TYPE_IN: u32 = 0;
/// A write: the device reads the data buffer.
pub const TYPE_OUT: u32 = 1;
/// A flush: no data, and what makes a preceding write durable.
pub const TYPE_FLUSH: u32 = 4;

/// The device's success status. Every other value is that request failing.
pub const STATUS_OK: u8 = 0;

/// The region a request's header and status live in, as both the CPU and the
/// device address them. Both are needed because the header is written by the
/// driver through the pointer and read by the device through the address.
#[derive(Clone, Copy)]
pub struct Staging {
    pub cpu: *mut u8,
    pub bus: u64,
}

/// A head the device holds until its completion is reaped.
#[derive(Clone, Copy)]
struct InFlight;

/// One virtio-blk disk: its transport queue, its request staging, and the
/// requests the device holds.
pub struct VirtioBlockQueue {
    queue: virtio::Queue,
    staging: Staging,
    slots: usize,
    /// The namespace's length in bytes.
    bytes: u64,
    /// The logical block a request must be a whole multiple of.
    block: u32,
    /// Whether this disk's namespace may be written. A model disk is read
    /// only, and says so before any DMA.
    writable: bool,
    /// The request each chain head carries, indexed by descriptor head.
    live: [Option<InFlight>; QUEUE_MAX],
    /// The used-ring index this queue has consumed to, free running.
    seen: u16,
    /// Set when a device failure left an owner uncertain, so nothing later
    /// starts on top of it.
    held: bool,
    /// Which check held it: 0 healthy, 1 a bad completion head, 2 a
    /// completion for a chain this queue does not own.
    site: u8,
}

impl VirtioBlockQueue {
    /// Bind a live transport queue and the request staging it writes into.
    ///
    /// # Safety
    /// `staging.cpu` is `slots * SLOT_BYTES` writable bytes that outlive the
    /// queue, `staging.bus` is that same region as the device sees it, and the
    /// queue's rings are the device's.
    pub unsafe fn new(
        queue: virtio::Queue,
        staging: Staging,
        slots: usize,
        bytes: u64,
        block: u32,
        writable: bool,
    ) -> Result<Self> {
        if staging.cpu.is_null() || slots == 0 || slots > QUEUE_MAX / CHAIN {
            return Err(Error::Invalid);
        }
        if block == 0 || !block.is_power_of_two() || block > 4096 {
            return Err(Error::Invalid);
        }
        // A chain needs CHAIN descriptors, so the queue must hold at least one
        // whole chain, and each request needs its own slot.
        if !queue.live() || queue.num as usize / CHAIN < slots {
            return Err(Error::Capacity);
        }
        Ok(Self {
            queue,
            staging,
            slots,
            bytes,
            block,
            writable,
            live: [None; QUEUE_MAX],
            seen: 0,
            held: false,
            site: 0,
        })
    }
    /// The namespace's length in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// The logical block size a request must be a multiple of.
    pub fn block(&self) -> u32 {
        self.block
    }
    /// Whether the device holds a request.
    pub fn busy(&self) -> bool {
        self.live.iter().any(|held| held.is_some())
    }
    /// Whether a device failure left an owner uncertain.
    pub fn uncertain(&self) -> bool {
        self.held
    }
    /// How many requests the device holds, for a boot's own count.
    pub fn active(&self) -> usize {
        self.live.iter().filter(|held| held.is_some()).count()
    }
    /// The queue's own check that made it uncertain. The device above it can
    /// only say "the transport refused"; this is where the reason is.
    fn hold(&mut self, site: u8) -> Error {
        if !self.held {
            self.held = true;
            self.site = site;
        }
        Error::Quarantined
    }
    /// Whether `source..source + bytes` is this namespace's, whole blocks
    /// only.
    fn admit(&self, source: u64, bytes: u64) -> Result<()> {
        if self.held {
            return Err(Error::Quarantined);
        }
        let block = self.block as u64;
        if bytes == 0 || source % block != 0 || bytes % block != 0 {
            return Err(Error::Invalid);
        }
        match source.checked_add(bytes) {
            Some(end) if end <= self.bytes => Ok(()),
            _ => Err(Error::Capacity),
        }
    }
    /// The descriptor head of a free chain and the slot its header uses.
    fn free_chain(&self) -> Option<(u16, usize)> {
        let chains = self.slots;
        (0..chains)
            .map(|chain| ((chain * CHAIN) as u16, chain))
            .find(|(head, _)| self.live.get(*head as usize).is_none_or(|h| h.is_none()))
    }
    /// Post one chain. Every write the device will read is complete before
    /// the transport publishes the descriptor.
    ///
    /// # Safety
    /// The staging region and the destination both stay live until the device
    /// returns this chain, and the destination is `bytes` writable bytes at
    /// its device address.
    unsafe fn post_chain(
        &mut self,
        head: u16,
        slot: usize,
        kind: u32,
        source: u64,
        destination: u64,
        bytes: u32,
        device_writes: bool,
    ) -> Result<Posted> {
        let at = self.staging.cpu.add(slot * SLOT_BYTES);
        core::ptr::write_unaligned(at.cast::<u32>(), kind);
        core::ptr::write_unaligned(at.add(4).cast::<u32>(), 0);
        // The device's sector is a 512-byte unit whatever logical block it
        // reports, which is the fixed geometry virtio-blk addresses.
        core::ptr::write_unaligned(at.add(8).cast::<u64>(), source / 512);
        let status = at.add(STATUS_AT);
        // A status the driver pre-set to anything but success cannot be
        // mistaken for the device's answer if the chain is never returned.
        core::ptr::write_volatile(status, 0xff);
        let header_bus = self.staging.bus + (slot * SLOT_BYTES) as u64;
        let status_bus = header_bus + STATUS_AT as u64;
        let data_flags = if device_writes { virtio::DESC_WRITE } else { 0 };
        let chain = [
            (header_bus, HEADER_BYTES as u32, 0u16),
            (destination, bytes, data_flags),
            (status_bus, 1u32, virtio::DESC_WRITE),
        ];
        // FLUSH has no payload descriptor. Keeping each request's reserved
        // three-slot head geometry does not put a zero-length data descriptor
        // on the device wire.
        if kind == TYPE_FLUSH {
            self.queue.submit(head, &[chain[0], chain[2]])
        } else {
            self.queue.submit(head, &chain)
        }
        .map_err(|_| Error::Invalid)?;
        Ok(Posted::Accepted)
    }
    /// The status byte of the request whose chain head is `head`.
    ///
    /// # Safety
    /// The device has returned that chain, so its status is written.
    unsafe fn status_of(&self, head: u16) -> u8 {
        let slot = (head as usize / CHAIN).min(QUEUE_MAX - 1);
        core::ptr::read_volatile(self.staging.cpu.add(slot * SLOT_BYTES + STATUS_AT))
    }
}

impl BlockQueue for VirtioBlockQueue {
    fn site(&self) -> u8 {
        self.site
    }
    fn max_in_flight(&self) -> usize {
        self.slots
    }

    fn validate(&self, source: u64, bytes: u64) -> Result<()> {
        self.admit(source, bytes)
    }
    fn max_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.max_bytes_to(
            source,
            Location {
                tier: Tier::Ram,
                address: destination,
            },
            bytes,
        )
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.post_to(
            source,
            Location {
                tier: Tier::Ram,
                address: destination,
            },
            bytes,
        )
    }
    fn validate_write(&self, destination: u64, bytes: u64) -> Result<()> {
        if !self.writable {
            return Err(Error::Invalid);
        }
        self.admit(destination, bytes)
    }
    fn max_bytes_to(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        if destination.tier != Tier::Ram || destination.address == 0 {
            return 0;
        }
        if self.admit(source, bytes as u64).is_err()
            || destination.address.checked_add(bytes as u64).is_none()
        {
            return 0;
        }
        bytes.min(REQUEST_BYTES)
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.admit(source, bytes as u64)?;
        if destination.tier != Tier::Ram || destination.address == 0 {
            return Err(Error::Invalid);
        }
        let Some((head, slot)) = self.free_chain() else {
            return Ok(Posted::Busy);
        };
        // Safety: the staging region is the queue's, the destination is live
        // and `bytes` long, and the device writes only that data and this
        // slot's status byte.
        unsafe {
            self.post_chain(
                head,
                slot,
                TYPE_IN,
                source,
                destination.address,
                bytes,
                true,
            )?;
        }
        self.live[head as usize] = Some(InFlight);
        Ok(Posted::Accepted)
    }
    fn max_write_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.max_bytes_from(
            Location {
                tier: Tier::Ram,
                address: source,
            },
            destination,
            bytes,
        )
    }
    fn max_bytes_from(&self, source: Location, destination: u64, bytes: u32) -> u32 {
        if source.tier != Tier::Ram
            || source.address == 0
            || source.address.checked_add(bytes as u64).is_none()
            || self.validate_write(destination, bytes as u64).is_err()
        {
            return 0;
        }
        bytes.min(REQUEST_BYTES)
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.post_from(
            Location {
                tier: Tier::Ram,
                address: source,
            },
            destination,
            bytes,
        )
    }
    fn post_from(&mut self, source: Location, destination: u64, bytes: u32) -> Result<Posted> {
        self.validate_write(destination, bytes as u64)?;
        if source.tier != Tier::Ram
            || source.address == 0
            || source.address.checked_add(bytes as u64).is_none()
        {
            return Err(Error::Invalid);
        }
        let Some((head, slot)) = self.free_chain() else {
            return Ok(Posted::Busy);
        };
        unsafe {
            self.post_chain(
                head,
                slot,
                TYPE_OUT,
                destination,
                source.address,
                bytes,
                false,
            )?;
        }
        self.live[head as usize] = Some(InFlight);
        Ok(Posted::Accepted)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        if self.held {
            return Err(Error::Quarantined);
        }
        if !self.writable {
            return Err(Error::Invalid);
        }
        if self.active() != 0 {
            return Ok(Posted::Busy);
        }
        let Some((head, slot)) = self.free_chain() else {
            return Ok(Posted::Busy);
        };
        unsafe {
            self.post_chain(head, slot, TYPE_FLUSH, 0, 0, 0, false)?;
        }
        self.live[head as usize] = Some(InFlight);
        Ok(Posted::Accepted)
    }
    /// One completion, if the device published one. `Ok(None)` means the
    /// device is still working; `Err(_)` means this call's ownership is
    /// uncertain and nothing else may start.
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        if self.held {
            return Err(Error::Quarantined);
        }
        if !self.queue.live() {
            return Err(Error::State);
        }
        // Safety: the queue is live and the device owns only its used ring.
        unsafe {
            let published = self.queue.used();
            if published == self.seen {
                return Ok(None);
            }
            // The entry for the completion being consumed is at the index
            // `seen`; publishing `seen + 1` is what tells the owner it exists.
            let (head, _written) = self.queue.completion(self.seen);
            self.seen = self.seen.wrapping_add(1);
            if head as usize >= self.live.len() || head as usize % CHAIN != 0 {
                return Ok(Some(Err(self.hold(1))));
            }
            // The device returns the chain's head, not the status descriptor.
            let Some(entry) = self.live[head as usize].take() else {
                // A completion for a chain this queue does not own: the ring
                // and the request table disagree, which is uncertain state.
                return Ok(Some(Err(self.hold(2))));
            };
            let status = self.status_of(head as u16);
            let _ = entry;
            if status == STATUS_OK {
                Ok(Some(Ok(())))
            } else {
                // The device failed this one request and fenced its DMA, so
                // later requests may still run; the error is the request's.
                Ok(Some(Err(Error::Engine)))
            }
        }
    }
}

/// All negotiated queues of one namespace with one admitted access mode. Each chain
/// keeps its own destination pinned; completion order across queues is free.
/// The enclosing DiskDevice still publishes only the fully drained Move.
struct Queues<'a> {
    queues: &'a mut [VirtioBlockQueue],
    post: usize,
    poll: usize,
}
impl<'a> Queues<'a> {
    fn new(queues: &'a mut [VirtioBlockQueue]) -> Result<Self> {
        let Some(first) = queues.first() else {
            return Err(Error::Invalid);
        };
        let bytes = first.bytes();
        if queues
            .iter()
            .any(|q| q.bytes() != bytes || q.writable != first.writable || q.max_in_flight() == 0)
            || queues
                .iter()
                .try_fold(0usize, |n, q| n.checked_add(q.max_in_flight()))
                .is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            queues,
            post: 0,
            poll: 0,
        })
    }
}
impl BlockQueue for Queues<'_> {
    fn site(&self) -> u8 {
        self.queues
            .iter()
            .map(BlockQueue::site)
            .find(|s| *s != 0)
            .unwrap_or(0)
    }
    fn max_in_flight(&self) -> usize {
        self.queues.iter().map(BlockQueue::max_in_flight).sum()
    }
    fn read_lanes(&self) -> usize {
        self.queues.len()
    }
    fn read_lane_capacity(&self, lane: usize) -> usize {
        self.queues.get(lane).map_or(0, BlockQueue::max_in_flight)
    }
    fn post_read_lane(
        &mut self,
        lane: usize,
        source: u64,
        destination: Location,
        bytes: u32,
    ) -> Result<Posted> {
        if self.queues.iter().any(VirtioBlockQueue::uncertain) {
            return Err(Error::Quarantined);
        }
        self.queues
            .get_mut(lane)
            .ok_or(Error::Invalid)?
            .post_to(source, destination, bytes)
    }
    fn poll_read_lane(&mut self, lane: usize) -> Result<Option<Result<()>>> {
        if self.queues.iter().any(VirtioBlockQueue::uncertain) {
            return Err(Error::Quarantined);
        }
        let queue = self.queues.get_mut(lane).ok_or(Error::Invalid)?;
        let result = queue.poll()?;
        if queue.uncertain() {
            return Err(Error::Quarantined);
        }
        Ok(result)
    }
    fn validate(&self, source: u64, bytes: u64) -> Result<()> {
        for q in self.queues.iter() {
            q.validate(source, bytes)?;
        }
        Ok(())
    }
    fn max_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.queues
            .iter()
            .map(|q| q.max_bytes(source, destination, bytes))
            .min()
            .unwrap_or(0)
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        if self.queues.iter().any(VirtioBlockQueue::uncertain) {
            return Err(Error::Quarantined);
        }
        for _ in 0..self.queues.len() {
            let index = self.post;
            self.post = (index + 1) % self.queues.len();
            match self.queues[index].post(source, destination, bytes)? {
                Posted::Accepted => return Ok(Posted::Accepted),
                Posted::Busy => {}
            }
        }
        Ok(Posted::Busy)
    }
    fn validate_write(&self, destination: u64, bytes: u64) -> Result<()> {
        for q in self.queues.iter() {
            q.validate_write(destination, bytes)?;
        }
        Ok(())
    }
    fn max_write_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.queues
            .iter()
            .map(|q| q.max_write_bytes(source, destination, bytes))
            .min()
            .unwrap_or(0)
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        if self.queues.iter().any(VirtioBlockQueue::uncertain) {
            return Err(Error::Quarantined);
        }
        self.validate_write(destination, bytes as u64)?;
        for _ in 0..self.queues.len() {
            let index = self.post;
            self.post = (index + 1) % self.queues.len();
            match self.queues[index].post_write(source, destination, bytes)? {
                Posted::Accepted => return Ok(Posted::Accepted),
                Posted::Busy => {}
            }
        }
        Ok(Posted::Busy)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        if self.queues.iter().any(VirtioBlockQueue::uncertain) {
            return Err(Error::Quarantined);
        }
        // DiskDevice normally calls this only after every data completion.
        // Enforce that ordering over ALL rings, including a direct caller.
        if self.queues.iter().any(|q| q.active() != 0) {
            return Ok(Posted::Busy);
        }
        let index = self.post;
        self.post = (index + 1) % self.queues.len();
        self.queues[index].post_flush()
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        if self.queues.iter().any(VirtioBlockQueue::uncertain) {
            return Err(Error::Quarantined);
        }
        for _ in 0..self.queues.len() {
            let index = self.poll;
            self.poll = (index + 1) % self.queues.len();
            let result = self.queues[index].poll()?;
            // A foreign head is not a fenced request on this or another ring.
            if self.queues[index].uncertain() {
                return Err(Error::Quarantined);
            }
            if result.is_some() {
                return Ok(result);
            }
        }
        Ok(None)
    }
}

/// VIRTIO_BLK_F_MQ: device configuration's num_queues is at byte34, as in
/// the original virtio-blk config layout. Without MQ only queue0 is usable.
const FEATURE_MQ: u32 = 1 << 12;
fn negotiated_queues(features: u32, config: u16, common: u16) -> Result<usize> {
    let count = if features & FEATURE_MQ != 0 {
        config
    } else {
        1
    };
    if count == 0 || count > common {
        return Err(Error::Invalid);
    }
    Ok(count as usize)
}

/// VIRTIO_BLK_F_RO: write authority is explicit, never inferred from a
/// namespace's free sectors. The same queue initializer serves both modes.
const FEATURE_RO: u32 = 1 << 5;
fn accepted_features(offered: u32, writable: bool) -> Result<u32> {
    if writable && (offered & FEATURE_RO != 0 || offered & FEATURE_FLUSH == 0) {
        return Err(Error::Invalid);
    }
    Ok((offered & FEATURE_MQ) | if writable { FEATURE_FLUSH } else { 0 })
}

/// The features the device offered, so a cleared `FEATURES_OK` is read rather
/// than guessed.
///
/// # Safety
/// The boot core owns the serial port.
#[cfg(feature = "kernel")]
unsafe fn report_features(index: u16, low: u32, high: u32) {
    use crate::platform::envelope::{role_hex, write_str};
    write_str(c"ROLE_MODEL_DISK_FEATURES index=".as_ptr().cast());
    role_hex(index as u64);
    write_str(c" low=".as_ptr().cast());
    role_hex(low as u64);
    write_str(c" high=".as_ptr().cast());
    role_hex(high as u64);
    write_str(c"\n".as_ptr().cast());
}

/// The stage a model disk's bring-up refused, so one code in the log names
/// its own cause.
///
/// # Safety
/// The boot core owns the serial port.
#[cfg(feature = "kernel")]
/// `os/pci` reports its own errno-shaped code; this device's class is what
/// the log and the caller use, and the report names the stage it failed in.
fn adopted(index: u16, stage: &str, code: i32) -> Refusal {
    let refusal = Refusal::from_code(code);
    unsafe { report_stage(index, stage, refusal) };
    refusal
}
unsafe fn report_stage(index: u16, stage: &str, code: Refusal) {
    use crate::platform::envelope::{role_hex, write_byte, write_str};
    write_str(c"ROLE_MODEL_DISK_STAGE index=".as_ptr().cast());
    role_hex(index as u64);
    write_str(c" stage=".as_ptr().cast());
    for b in stage.bytes() {
        write_byte(b);
    }
    write_str(c" code=".as_ptr().cast());
    role_hex(code.code());
    write_str(c"\n".as_ptr().cast());
}

mod discovery;
pub use discovery::{CLASS, DEVICE, DEVICE_TRANSITIONAL, VENDOR};

/// `VIRTIO_F_VERSION_1`: bit 0 of the features' high word, the only feature
/// this driver requires. A modern PCI function refuses to run without it.
pub const VERSION_1: u32 = 1;
/// `VIRTIO_BLK_F_FLUSH`: bit 9 of the low word. A read-only model disk needs
/// no durability and does not negotiate this feature; a cache must offer it.
pub const FEATURE_FLUSH: u32 = 1 << 9;

/// One block namespace, brought up with explicit access authority.
///
/// The device is claimed once and its request staging is an object, so the
/// region the device writes the status into is the same bytes the CPU reads.
#[cfg(feature = "kernel")]
/// One model's Image disk: a virtio-blk function and its queue.
///
/// Each model has exactly one Image on its own disk, so this is that disk's
/// device and all negotiated queues, with three retained RAM Objects for
/// their rings, header/status slots and stationary queue records.
pub struct ModelDisk {
    /// The mapped device windows, as `pci` found and mapped them.
    pub device: virtio::Device,
    queue: Queues<'static>,
    records: crate::memory::MemoryRegion<crate::memory::CoherentRam>,
    ring: crate::memory::MemoryRegion<crate::memory::CoherentRam>,
    staging: crate::memory::MemoryRegion<crate::memory::CoherentRam>,
    read_domain: ReadDomain,
}
#[cfg(feature = "kernel")]
struct ReadDomain {
    range_added: bool,
    object: Option<crate::memory::ObjectId>,
    pin: Option<crate::memory::Lease>,
}
#[cfg(feature = "kernel")]
pub(crate) struct SourcePort {
    pub reader: super::reader::Reader<ModelDisk>,
    pub object: crate::memory::ObjectId,
    pub logical: u64,
    pub bytes: u64,
    pub queues: usize,
}
#[cfg(feature = "kernel")]
static mut READ_SOURCES: super::reader::Sources<ModelDisk> = super::reader::Sources::new();

#[cfg(feature = "kernel")]
impl ModelDisk {
    /// One read-only physical source, shared by metadata, copies and weights.
    /// Failed domain admission retains the opened queue in the same cache.
    /// # Safety
    /// The original serialized device owner; every returned port is retained
    /// through its accepted Move. Writable cache media use their own authority.
    pub(crate) unsafe fn source(index: u16) -> Result<SourcePort> {
        let root = (&mut *core::ptr::addr_of_mut!(READ_SOURCES))
            .root(index, || Self::bring_up(index).map_err(|_| Error::Engine))?;
        let (object, logical, bytes, queues) = root.facts(|disk| {
            let domain = u32::from(index)
                .checked_add(3)
                .filter(|n| *n <= u16::MAX as u32)
                .ok_or(Error::Invalid)?;
            let logical = u64::from(domain) << 48;
            let bytes = disk.bytes();
            if bytes == 0 || bytes > 1 << 48 {
                return Err(Error::Invalid);
            }
            let range = crate::memory::Range {
                address: logical,
                bytes,
            };
            if !disk.read_domain.range_added {
                crate::platform::objects::with_memory(|m| m.add_range(Tier::Disk, range))
                    .map_err(|_| Error::Capacity)?;
                disk.read_domain.range_added = true;
            }
            if disk.read_domain.object.is_none() {
                disk.read_domain.object = Some(
                    crate::platform::objects::with_memory(|m| {
                        m.import(crate::memory::Kind::Program, Tier::Disk, range)
                    })
                    .map_err(|_| Error::Capacity)?,
                );
            }
            let object = disk.read_domain.object.unwrap();
            if disk.read_domain.pin.is_none() {
                disk.read_domain.pin = Some(
                    crate::platform::objects::with_memory(|m| m.pin(object))
                        .map_err(|_| Error::State)?,
                );
            }
            Ok((object, logical, bytes, disk.queue.queues.len()))
        })?;
        Ok(SourcePort {
            reader: root.fork()?,
            object,
            logical,
            bytes,
            queues,
        })
    }

    /// Find the virtio-blk function at `index` (in PCI enumeration order),
    /// reset it, bind every negotiated queue, and read its declared capacity.
    ///
    /// # Safety
    /// Once, on the boot core, before any other device is claimed. The RAM
    /// pool is live and the function's BARs stay mapped for its life.
    pub unsafe fn bring_up(index: u16) -> core::result::Result<Self, Refusal> {
        Self::open(index, false)
    }
    /// Claim an explicitly selected, exclusive writable cache device. It uses
    /// the same discovery/rings/Objects as an Image reader, with negotiated
    /// write/flush authority. The caller confines it through CacheQueue and
    /// retains it for every original frame Object and accepted DMA user.
    /// # Safety
    /// As bring_up; this ordinal is actual writable cache media, never an
    /// Image disk or a free-sector inference from a read-only catalogue.
    pub unsafe fn bring_up_cache(index: u16) -> Result<Self> {
        Self::open(index, true).map_err(|_| Error::Engine)
    }
    /// Inspect only the separately appended device's write/flush authority.
    /// Read-only Image devices are never reset or re-opened by this probe.
    /// # Safety
    /// The owner selects the ordinal after every catalogued model/source disk;
    /// the job owns this extra device exclusively as its cache volume.
    pub unsafe fn appended_cache(index: u16) -> Result<Option<Self>> {
        let Some(bdf) = virtio_block_function(index as usize) else {
            return Ok(None);
        };
        let mut device = virtio::Device::empty();
        virtio::map_capabilities(bdf, &mut device).map_err(|_| Error::Engine)?;
        crate::pci::command(bdf, 2, 0);
        let offered = virtio::device_features(&device, 0);
        if offered & FEATURE_RO != 0 || offered & FEATURE_FLUSH == 0 {
            return Ok(None);
        }
        Self::bring_up_cache(index).map(Some)
    }
    unsafe fn open(index: u16, writable: bool) -> core::result::Result<Self, Refusal> {
        let slots = QUEUE_MAX / CHAIN;
        let bdf = virtio_block_function(index as usize).ok_or(Refusal::Missing)?;
        // Memory and bus-master decode off while the BARs are sized and
        // mapped, then on: the device must not touch its rings yet.
        crate::pci::command(bdf, 0, 7);
        let mut device = virtio::Device::empty();
        virtio::map_capabilities(bdf, &mut device)
            .map_err(|code| adopted(index, "capabilities", code))?;
        // Mapping a BAR does not enable PCI memory decode. Common-config
        // MMIO must be live before reset/features/queue setup, with DMA off.
        crate::pci::command(bdf, 2, 0);
        if crate::pci::config_read(bdf, 4) & 7 != 2 {
            return Err(Refusal::Io);
        }
        virtio::reset(&mut device);
        if virtio::device_features(&device, 1) & 1 == 0 {
            return Err(Refusal::ReadOnly);
        }
        // Accept exactly what the device offers out of what this driver uses:
        // MQ, and FLUSH only for an explicitly writable cache, in the low
        // word; `VIRTIO_F_VERSION_1` in the high one,
        // which a modern PCI function requires and a transitional one also
        // offers. Accepting a bit the device did not offer is what makes a
        // device clear `FEATURES_OK`.
        let offered_low = virtio::device_features(&device, 0);
        let offered_high = virtio::device_features(&device, 1);
        report_features(index, offered_low, offered_high);
        let low = accepted_features(offered_low, writable).map_err(|_| {
            report_stage(index, "write_authority", Refusal::ReadOnly);
            Refusal::ReadOnly
        })?;
        virtio::set_driver_features(&device, 0, low);
        virtio::set_driver_features(&device, 1, offered_high & VERSION_1);
        virtio::features_ok(&device).map_err(|code| adopted(index, "features", code))?;
        let mut queue_config = [0u8; 2];
        if offered_low & FEATURE_MQ != 0 {
            virtio::read_config(&device, 34, &mut queue_config)
                .map_err(|code| adopted(index, "queue_config", code))?;
        }
        let count = negotiated_queues(
            offered_low,
            u16::from_le_bytes(queue_config),
            virtio::queue_count(&device),
        )
        .map_err(|_| Refusal::Invalid)?;
        // Three Objects cover every queue: disjoint ring extents, header/status
        // slots, and stationary queue records. Payload DMA never uses scratch.
        let ring_stride = (virtio::Queue::ring_bytes(QUEUE_MAX as u16) as u64 + 4095) & !4095;
        let staging_stride = (slots * SLOT_BYTES) as u64;
        let records = crate::memory::MemoryRegion::allocate(
            4,
            (count as u64)
                .checked_mul(core::mem::size_of::<VirtioBlockQueue>() as u64)
                .ok_or(Refusal::Capacity)?,
            4096,
        )
        .map_err(|_| Refusal::Capacity)?;
        let ring = crate::memory::MemoryRegion::allocate(
            4,
            ring_stride
                .checked_mul(count as u64)
                .ok_or(Refusal::Capacity)?,
            4096,
        )
        .map_err(|_| Refusal::Capacity)?;
        let staging = crate::memory::MemoryRegion::allocate(
            4,
            staging_stride
                .checked_mul(count as u64)
                .ok_or(Refusal::Capacity)?,
            4096,
        )
        .map_err(|_| Refusal::Capacity)?;
        // The capacity the device declares, in 512-byte sectors.
        let mut capacity = [0u8; 8];
        virtio::read_config(&device, 0, &mut capacity)
            .map_err(|code| adopted(index, "config", code))?;
        let sectors = u64::from_le_bytes(capacity);
        let bytes = sectors.checked_mul(512).ok_or(Refusal::Invalid)?;
        if bytes == 0 {
            return Err(Refusal::Missing);
        }
        let pointers = records.pointer().cast::<VirtioBlockQueue>();
        for index in 0..count {
            let mut queue = virtio::Queue::empty();
            virtio::bind_queue_at(
                &device,
                index as u16,
                QUEUE_MAX as u16,
                &ring,
                index as u64 * ring_stride,
                &mut queue,
            )
            .map_err(|code| adopted(index as u16, "queue_bind", code))?;
            let actual_slots = slots.min(queue.num as usize / CHAIN);
            let offset = index as u64 * staging_stride;
            let reader = VirtioBlockQueue::new(
                queue,
                Staging {
                    cpu: staging.pointer().add(offset as usize),
                    bus: staging.physical().address + offset,
                },
                actual_slots,
                bytes,
                512,
                writable,
            )
            .map_err(|_| Refusal::Invalid)?;
            pointers.add(index).write(reader);
        }
        let queue = Queues::new(core::slice::from_raw_parts_mut(pointers, count))
            .map_err(|_| Refusal::Invalid)?;
        // No request can be posted until every negotiated queue is initialized.
        virtio::driver_ok(&mut device);
        crate::pci::command(bdf, 6, 0);
        if crate::pci::config_read(bdf, 4) & 7 != 6 {
            return Err(Refusal::Io);
        }
        crate::log::write_str(c"ROLE_MODEL_DISK queues=".as_ptr().cast());
        crate::log::role_hex(count as u64);
        crate::log::write_str(c" capacity=".as_ptr().cast());
        crate::log::role_hex(queue.max_in_flight() as u64);
        crate::log::write_str(c" request_bytes=".as_ptr().cast());
        crate::log::role_hex(REQUEST_BYTES as u64);
        crate::log::write_str(c" writable=".as_ptr().cast());
        crate::log::role_hex(writable as u64);
        crate::log::write_str(c"; direct_payload_dma\n".as_ptr().cast());
        Ok(Self {
            device,
            queue,
            records,
            ring,
            staging,
            read_domain: ReadDomain {
                range_added: false,
                object: None,
                pin: None,
            },
        })
    }
    /// The namespace's length in bytes, as the device declared it.
    pub fn bytes(&self) -> u64 {
        self.queue.queues[0].bytes()
    }
    /// The three retained Objects for all rings, status slots and queue records.
    pub fn held(
        &self,
    ) -> (
        &crate::memory::MemoryRegion<crate::memory::CoherentRam>,
        &crate::memory::MemoryRegion<crate::memory::CoherentRam>,
        &crate::memory::MemoryRegion<crate::memory::CoherentRam>,
    ) {
        (&self.ring, &self.staging, &self.records)
    }
}

/// Find one model disk in PCI enumeration order and stop at its actual BDF.
/// Later buses cannot change that ordinal. Do not walk unrelated devices on
/// the serving owner's path or build a second device inventory.
///
/// # Safety
/// The owner exclusively holds PCI configuration space for this walk.
pub unsafe fn virtio_block_function(index: usize) -> Option<u32> {
    discovery::find(index, |bdf, offset| crate::pci::config_read(bdf, offset))
}

#[cfg(test)]
mod tests;

// One owned source port, preserving the very same transport, rings and pins.
// Image access remains read-only; an explicitly claimed cache uses the same
// queue's negotiated write and flush operations.
#[cfg(feature = "kernel")]
impl BlockQueue for ModelDisk {
    fn validate_write(&self, destination: u64, bytes: u64) -> Result<()> {
        self.queue.validate_write(destination, bytes)
    }
    fn max_write_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.queue.max_write_bytes(source, destination, bytes)
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.queue.post_write(source, destination, bytes)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        self.queue.post_flush()
    }
    fn site(&self) -> u8 {
        self.queue.site()
    }
    fn max_in_flight(&self) -> usize {
        self.queue.max_in_flight()
    }
    fn read_lanes(&self) -> usize {
        self.queue.read_lanes()
    }
    fn read_lane_capacity(&self, lane: usize) -> usize {
        self.queue.read_lane_capacity(lane)
    }
    fn post_read_lane(&mut self, lane: usize, s: u64, d: Location, n: u32) -> Result<Posted> {
        self.queue.post_read_lane(lane, s, d, n)
    }
    fn poll_read_lane(&mut self, lane: usize) -> Result<Option<Result<()>>> {
        self.queue.poll_read_lane(lane)
    }
    fn validate(&self, source: u64, bytes: u64) -> Result<()> {
        self.queue.validate(source, bytes)
    }
    fn max_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        self.queue.max_bytes(source, destination, bytes)
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.queue.post(source, destination, bytes)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        self.queue.poll()
    }
    fn validate_memory(&self, location: Location, bytes: u64, device_writes: bool) -> Result<()> {
        self.queue.validate_memory(location, bytes, device_writes)
    }
    fn max_bytes_to(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        self.queue.max_bytes_to(source, destination, bytes)
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.queue.post_to(source, destination, bytes)
    }
}
