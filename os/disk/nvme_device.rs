// SPDX-License-Identifier: MIT
//! The boot's own disk: PCI function to a polled NVMe queue, and that queue
//! as the `ImageSource` the `image_metadata` stage reads.
//!
//! `os/disk` owns the controller state machine, the queues and the block
//! queue; this module owns only what a boot must do before any of it exists:
//! find the function, map BAR0 and hand the controller its DMA objects.
//! Startup advances once per existing owner pass, retaining pending resources. Nothing here is a second driver: every register access
//! goes through `nvme::Mmio`, and every command through the controller.
//!
//! All storage is model objects from the one pool, so the device's addresses
//! are those objects' physical addresses and the CPU sees the same bytes
//! through the direct map.

use super::Refusal;
use crate::disk::nvme::{
    self, Access, Controller, ControllerRegisters, DmaRegion, Mmio, PrpLists, Queue,
};
use crate::disk::{BlockQueue, DmaTransfer, NvmeBlockQueue};
use crate::pci;
use crate::platform::boot::{ImageSource, PAGE_BYTES};
use crate::platform::objects;
use crate::{disk::DmaAddress, memory::Location, memory::Tier, step::Posted, Error, Result};

/// The NVMe class code: mass storage, non-volatile memory.
const CLASS: u16 = 0x0108;
/// Queue entries. Four is the smallest legal depth and enough for a boot;
/// every entry is a command and a completion the device may write.
const DEPTH: usize = 4;
/// The one namespace an Image disk exposes.
const NAMESPACE: u32 = 1;
/// Existing boot I/O cancellation policy, shared by controller startup and
/// bounded metadata reads. Expiry never proves completion or DMA drainage.
const BOOT_IO_TIMEOUT_NS: u64 = 5_000_000_000;

/// BAR0 as the controller's registers.
struct Bar {
    mmio: Mmio<'static>,
    bdf: u32,
}

impl nvme::Registers for Bar {
    fn read32(&mut self, offset: u64) -> nvme::Result<u32> {
        nvme::Registers::read32(&mut self.mmio, offset)
    }
    fn write32(&mut self, offset: u64, value: u32) -> nvme::Result<()> {
        nvme::Registers::write32(&mut self.mmio, offset, value)
    }
}

impl ControllerRegisters for Bar {
    /// Bus mastering is the command register's bit 2; the controller requires
    /// it off before its own reset and on before its queues may run.
    fn bus_master(&mut self, enabled: bool) -> nvme::Result<()> {
        unsafe {
            if enabled {
                pci::command(self.bdf, 4, 0);
            } else {
                pci::command(self.bdf, 0, 4);
            }
        }
        Ok(())
    }
    /// The device has stopped its DMA when its status register's ready bit is
    /// clear. A controller that is still ready is still the bus master, so no
    /// object it can write is freed until this answers true.
    fn dma_stopped(&mut self) -> nvme::Result<bool> {
        Ok(nvme::Registers::read32(&mut self.mmio, 0x1c)? & 1 == 0)
    }
}

/// RAM objects as the device's own addresses. Disk DMA is CPU-only, so a RAM
/// object's physical address is the whole mapping; no peer fence is involved.
struct Ram;

impl DmaAddress for Ram {
    fn bus(&self, location: Location, bytes: u64, _device_writes: bool) -> Result<u64> {
        if location.tier != Tier::Ram || location.address == 0 {
            return Err(Error::Invalid);
        }
        if location.address.checked_add(bytes).is_none() {
            return Err(Error::Invalid);
        }
        Ok(location.address)
    }
}

/// One object from the pool, held as its physical address and CPU pointer.
struct Buffer {
    held: objects::RamBuffer,
    bus: u64,
    cpu: *mut u8,
    bytes: u64,
}

impl Buffer {
    /// A zeroed object of `bytes`, aligned to `alignment`.
    unsafe fn new(bytes: u64, alignment: u64) -> Option<Self> {
        let held = objects::RamBuffer::allocate(4, bytes, alignment).ok()?;
        let (cpu, bus) = (held.pointer(), held.physical().address);
        for at in 0..bytes as usize {
            cpu.add(at).write_volatile(0);
        }
        Some(Self {
            held,
            bus,
            cpu,
            bytes,
        })
    }
    unsafe fn retire(self) -> core::result::Result<(), (crate::resources::Error, Self)> {
        let Self {
            held,
            bus,
            cpu,
            bytes,
        } = self;
        held.retire().map_err(|(e, held)| {
            (
                e,
                Self {
                    held,
                    bus,
                    cpu,
                    bytes,
                },
            )
        })
    }
    fn region<T>(&self) -> DmaRegion<T> {
        DmaRegion {
            cpu: self.cpu.cast::<T>(),
            bus: self.bus,
            entries: (self.bytes as usize) / core::mem::size_of::<T>(),
        }
    }
    fn slot<T>(&self) -> &'static mut [T] {
        unsafe {
            core::slice::from_raw_parts_mut(
                self.cpu.cast::<T>(),
                (self.bytes as usize) / core::mem::size_of::<T>(),
            )
        }
    }
}

/// The disk the boot reads its Image from: one controller, one queue.
pub struct Disk {
    queue: NvmeBlockQueue<'static, Bar, Ram>,
    /// The objects the controller's DMA regions are made of; they must outlive
    /// the queue, which is why they are retained rather than dropped after
    /// bring-up.
    _held: [Buffer; 9],
    staging: Option<Buffer>,
    namespace_bytes: u64,
    block_bytes: u32,
}

/// The SAME controller and all its original buffers while Identify/queue
/// creation are pending. A deadline/error retains every accepted DMA owner.
pub struct Startup {
    controller: Option<Controller<'static, Bar>>,
    held: Option<[Buffer; 9]>,
    started: u64,
    failed: bool,
}

impl Startup {
    /// One existing controller action per owner pass. The five-second boot
    /// deadline is cancellation policy, never a completion or a DMA drain.
    /// # Safety
    /// Same owner core and resource lifetime as Disk::begin. Retain this owner
    /// after an error; neither timeout nor controller error frees its buffers.
    pub unsafe fn poll(&mut self, now: u64) -> core::result::Result<Option<Disk>, Refusal> {
        if self.failed {
            return Err(Refusal::Io);
        }
        let c = self.controller.as_mut().ok_or(Refusal::Invalid)?;
        let phase = c.phase();
        if now.saturating_sub(self.started) >= BOOT_IO_TIMEOUT_NS {
            self.failed = true;
            report(phase, Refusal::Timeout);
            return Err(Refusal::Timeout);
        }
        match c.poll() {
            Ok(nvme::Progress::Pending) => return Ok(None),
            Ok(nvme::Progress::Ready) => {}
            Ok(nvme::Progress::Stopped) => {
                self.failed = true;
                report(phase, Refusal::Io);
                return Err(Refusal::Io);
            }
            Err(error) => {
                self.failed = true;
                let code = match error {
                    nvme::Error::Invalid => Refusal::Invalid,
                    nvme::Error::Capacity => Refusal::Capacity,
                    nvme::Error::Uncertain => Refusal::Io,
                    nvme::Error::Io(status) => Refusal::Status(status),
                };
                report(phase, code);
                return Err(code);
            }
        }
        let namespace = c.namespace().ok_or(Refusal::Io)?;
        let namespace_bytes = namespace.capacity();
        let block_bytes = namespace.alignment() as u32;
        let held = self.held.as_ref().ok_or(Refusal::Invalid)?;
        let prps =
            PrpLists::bind(held[7].region::<u64>(), c.page_bytes(), DEPTH).map_err(|_| {
                self.failed = true;
                report("prp_storage", Refusal::Invalid);
                Refusal::Invalid
            })?;
        let transfers = held[8].slot::<DmaTransfer>();
        let controller = self.controller.take().ok_or(Refusal::Invalid)?;
        let queue = match NvmeBlockQueue::new(controller, prps, Ram, transfers) {
            Ok(queue) => queue,
            Err((_, controller, _, _, _)) => {
                self.controller = Some(controller);
                self.failed = true;
                report("block_queue", Refusal::Invalid);
                return Err(Refusal::Invalid);
            }
        };
        use crate::platform::envelope::{role_hex, write_str};
        write_str(c"ROLE_NVME_READY namespace_bytes=".as_ptr().cast());
        role_hex(namespace_bytes);
        write_str(c" block_bytes=".as_ptr().cast());
        role_hex(block_bytes as u64);
        write_str(c"\n".as_ptr().cast());
        Ok(Some(Disk {
            queue,
            _held: self.held.take().unwrap(),
            staging: None,
            namespace_bytes,
            block_bytes,
        }))
    }
}
unsafe fn report(phase: &str, code: Refusal) {
    use crate::platform::envelope::{role_hex, write_byte, write_str};
    write_str(c"ROLE_NVME_ERROR phase=".as_ptr().cast());
    for b in phase.bytes() {
        write_byte(b);
    }
    write_str(c" code=".as_ptr().cast());
    role_hex(code.code());
    write_str(c" owners_retained\n".as_ptr().cast());
}

impl Disk {
    /// Find the NVMe function and construct its original asynchronous owner.
    /// It has not yet disabled, identified or enabled the I/O queue.
    ///
    /// # Safety
    /// Once, on the boot core, before any other device is claimed. The
    /// platform owns PCIe configuration space and the RAM pool.
    pub unsafe fn begin(now: u64) -> core::result::Result<Startup, Refusal> {
        let mut bdf = None;
        for function in 0..32u32 {
            let candidate = function << 3;
            if pci::config_read(candidate, 0) as u16 == 0xffff {
                continue;
            }
            // Class code: register 0x08's high half is the base class and its
            // low half the subclass; 0x01/0x08 is non-volatile memory.
            let class = (pci::config_read(candidate, 0x08) >> 16) as u16;
            if class == CLASS {
                bdf = Some(candidate);
                break;
            }
        }
        let bdf = bdf.ok_or(Refusal::Missing)?;
        // The existing firmware owner has drained before bring-up. Keep
        // memory/I/O decode and bus mastering OFF while sizing actual BARs.
        pci::command(bdf, 0, 7);
        if pci::config_read(bdf, 4) & 7 != 0 {
            report("decode_off", Refusal::Io);
            return Err(Refusal::Io);
        }
        let (base, length) = match pci::bar(bdf, 0) {
            Some(bar) => bar,
            None => {
                report("bar", Refusal::Missing);
                return Err(Refusal::Missing);
            }
        };
        if length < 0x1008 {
            report("bar_length", Refusal::Invalid);
            return Err(Refusal::Invalid);
        }
        let registers = match crate::platform::mmio::map_resource(
            base,
            length,
            crate::platform::mmio::Cache::Uncached,
        ) {
            Ok(mapped) => mapped.pointer(),
            Err(_) => {
                report("bar_map", Refusal::Invalid);
                return Err(Refusal::Invalid);
            }
        };
        // Actual shared UC mapping/cache-TLB fence completed before decode.
        pci::command(bdf, 2, 0);
        if pci::config_read(bdf, 4) & 7 != 2 {
            report("decode_on", Refusal::Io);
            return Err(Refusal::Io);
        }
        let mmio = Mmio::bind(registers, length as usize).map_err(|_| Refusal::Invalid)?;
        let mut bar = Bar { mmio, bdf };
        let cap = bar.mmio_capability().map_err(|code| {
            report("capability", code);
            code
        })?;
        // CAP.MPSMIN is the same geometry Configure will admit. Queue/data
        // DMA must already obey it before any enable or command publication.
        let page_bytes = 1u64 << (12 + ((cap >> 48) & 15));

        // Admin and I/O queue pairs, one Identify region and one PRP list
        // region: every one an object, and every one retained to the end.
        let admin_sq = Buffer::new(DEPTH as u64 * 64, page_bytes).ok_or(Refusal::Capacity)?;
        let admin_cq = Buffer::new(DEPTH as u64 * 16, page_bytes).ok_or(Refusal::Capacity)?;
        let admin_slots = Buffer::new(DEPTH as u64 * core::mem::size_of::<nvme::Slot>() as u64, 64)
            .ok_or(Refusal::Capacity)?;
        let io_sq = Buffer::new(DEPTH as u64 * 64, page_bytes).ok_or(Refusal::Capacity)?;
        let io_cq = Buffer::new(DEPTH as u64 * 16, page_bytes).ok_or(Refusal::Capacity)?;
        let io_slots = Buffer::new(DEPTH as u64 * core::mem::size_of::<nvme::Slot>() as u64, 64)
            .ok_or(Refusal::Capacity)?;
        let identify = Buffer::new(4096, page_bytes).ok_or(Refusal::Capacity)?;
        let prp_bytes = PrpLists::storage_bytes(page_bytes, DEPTH).map_err(|_| Refusal::Invalid)?;
        let prps = Buffer::new(prp_bytes, page_bytes).ok_or(Refusal::Capacity)?;

        let stride = 4u32 << ((cap >> 32) & 15);
        let admin = Queue::bind(
            0,
            DmaRegion {
                cpu: admin_sq.cpu.cast(),
                bus: admin_sq.bus,
                entries: DEPTH,
            },
            DmaRegion {
                cpu: admin_cq.cpu.cast(),
                bus: admin_cq.bus,
                entries: DEPTH,
            },
            admin_slots.slot(),
            stride,
        )
        .map_err(|_| {
            report("admin_queue", Refusal::Invalid);
            Refusal::Invalid
        })?;
        let io = Queue::bind(
            1,
            DmaRegion {
                cpu: io_sq.cpu.cast(),
                bus: io_sq.bus,
                entries: DEPTH,
            },
            DmaRegion {
                cpu: io_cq.cpu.cast(),
                bus: io_cq.bus,
                entries: DEPTH,
            },
            io_slots.slot(),
            stride,
        )
        .map_err(|_| {
            report("io_queue", Refusal::Invalid);
            Refusal::Invalid
        })?;
        let identify_region = DmaRegion {
            cpu: identify.cpu,
            bus: identify.bus,
            entries: 4096,
        };
        let controller =
            Controller::bind(bar, admin, io, identify_region, NAMESPACE, Access::ReadOnly)
                .map_err(|_| {
                    report("controller_bind", Refusal::Invalid);
                    Refusal::Invalid
                })?;
        let commands = Buffer::new(
            DEPTH as u64 * core::mem::size_of::<DmaTransfer>() as u64,
            64,
        )
        .ok_or(Refusal::Capacity)?;
        // Rust command metadata is initialized as its actual type, not by
        // assuming all-zero bytes are the Option/Result representation.
        for at in 0..DEPTH {
            commands
                .cpu
                .cast::<DmaTransfer>()
                .add(at)
                .write(DmaTransfer::empty());
        }
        Ok(Startup {
            controller: Some(controller),
            held: Some([
                admin_sq,
                admin_cq,
                admin_slots,
                io_sq,
                io_cq,
                io_slots,
                identify,
                prps,
                commands,
            ]),
            started: now,
            failed: false,
        })
    }

    /// Actual Identify namespace geometry, not the Image's 512-byte sector unit.
    pub fn block_bytes(&self) -> u32 {
        self.block_bytes
    }

    /// One read of `out.len()` bytes at `offset`, completed before it returns.
    ///
    /// Small metadata reads use the existing boot I/O elapsed-time policy.
    /// Poll count is not device latency: preemption and emulation may delay
    /// completion. Expiry retains the accepted queue and staging owner, so no
    /// later read or consumer can mistake cancellation for a DMA fence.
    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> core::result::Result<(), Refusal> {
        let bytes = out.len() as u64;
        if offset % 512 != 0 || bytes % 512 != 0 {
            return Err(Refusal::Invalid);
        }
        if self.staging.is_some() {
            return Err(Refusal::Busy);
        }
        self.staging = Some(unsafe { Buffer::new(bytes, 4096) }.ok_or(Refusal::Capacity)?);
        let location = Location {
            tier: Tier::Ram,
            address: self.staging.as_ref().unwrap().bus,
        };
        match self.queue.post_to(offset, location, bytes as u32) {
            Ok(Posted::Accepted) => {}
            Ok(Posted::Busy) => {
                let buffer = self.staging.take().unwrap();
                if let Err((_, buffer)) = unsafe { buffer.retire() } {
                    self.staging = Some(buffer);
                }
                return Err(Refusal::Busy);
            }
            Err(_) => return Err(Refusal::Io), // original staging owner retained after possible publication.
        }
        let started = unsafe { crate::platform::envelope::role_now_ns() };
        loop {
            match self.queue.poll() {
                Ok(Some(Ok(()))) => break,
                Ok(Some(Err(_))) => {
                    let buffer = self.staging.take().unwrap();
                    if let Err((_, buffer)) = unsafe { buffer.retire() } {
                        self.staging = Some(buffer);
                    }
                    return Err(Refusal::Io);
                }
                Ok(None) => {}
                Err(_) => return Err(Refusal::Io),
            }
            let elapsed =
                unsafe { crate::platform::envelope::role_now_ns() }.saturating_sub(started);
            if elapsed >= BOOT_IO_TIMEOUT_NS {
                // Accepted DMA and its original buffer remain owned on this
                // error. Diagnostics describe the failed command, not a retry.
                unsafe {
                    use crate::platform::envelope::{role_hex, write_str};
                    write_str(c"ROLE_METADATA_READ_ERROR code=".as_ptr().cast());
                    role_hex((-110i64) as u64);
                    write_str(c" offset=".as_ptr().cast());
                    role_hex(offset);
                    write_str(c" bytes=".as_ptr().cast());
                    role_hex(bytes);
                    write_str(c" elapsed_ns=".as_ptr().cast());
                    role_hex(elapsed);
                    write_str(c"; accepted_dma_retained\n".as_ptr().cast());
                }
                return Err(Refusal::Timeout);
            }
            core::hint::spin_loop();
        }
        let staging = self.staging.take().unwrap();
        unsafe {
            core::ptr::copy_nonoverlapping(staging.cpu, out.as_mut_ptr(), bytes as usize);
        }
        if let Err((_, staging)) = unsafe { staging.retire() } {
            self.staging = Some(staging);
            return Err(Refusal::Io);
        }
        Ok(())
    }
}

impl Bar {
    /// The controller's capability register, read once before the queues are
    /// bound because the doorbell stride comes from it.
    fn mmio_capability(&mut self) -> core::result::Result<u64, Refusal> {
        let low = nvme::Registers::read32(&mut self.mmio, 0).map_err(|_| {
            unsafe { report("cap_low", Refusal::Invalid) };
            Refusal::Invalid
        })? as u64;
        let high = nvme::Registers::read32(&mut self.mmio, 4).map_err(|_| {
            unsafe { report("cap_high", Refusal::Invalid) };
            Refusal::Invalid
        })? as u64;
        Ok(low | (high << 32))
    }
}

impl ImageSource for Disk {
    fn capacity(&self) -> u64 {
        self.namespace_bytes
    }
    fn read(&mut self, offset: u64, out: &mut [u8]) -> crate::Result<()> {
        // The stage only needs to know a read failed, and this keeps the
        // device's own class rather than folding every one into `Engine`.
        self.read_at(offset, out).map_err(|code| match code {
            Refusal::Invalid => crate::Error::Invalid,
            Refusal::Capacity => crate::Error::Capacity,
            _ => crate::Error::Engine,
        })
    }
}

/// The header page a boot reads first, so the stage can name the offset of the
/// directory that follows it.
pub const HEADER: usize = PAGE_BYTES;

// Own the SAME controller, queue, original nine DMA holders and any uncertain
// metadata staging through a Step. A failed metadata read prevents later DMA.
impl BlockQueue for Disk {
    fn validate(&self, source: u64, bytes: u64) -> Result<()> {
        if self.staging.is_some() {
            return Err(Error::Quarantined);
        }
        self.queue.validate(source, bytes)
    }
    fn max_bytes(&self, source: u64, destination: u64, bytes: u32) -> u32 {
        if self.staging.is_some() {
            0
        } else {
            self.queue.max_bytes(source, destination, bytes)
        }
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        if self.staging.is_some() {
            return Err(Error::Quarantined);
        }
        self.queue.post(source, destination, bytes)
    }
    fn validate_memory(&self, location: Location, bytes: u64, writes: bool) -> Result<()> {
        if self.staging.is_some() {
            return Err(Error::Quarantined);
        }
        self.queue.validate_memory(location, bytes, writes)
    }
    fn max_bytes_to(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        if self.staging.is_some() {
            0
        } else {
            self.queue.max_bytes_to(source, destination, bytes)
        }
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        if self.staging.is_some() {
            return Err(Error::Quarantined);
        }
        self.queue.post_to(source, destination, bytes)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        if self.staging.is_some() {
            return Err(Error::Quarantined);
        }
        self.queue.poll()
    }
}
