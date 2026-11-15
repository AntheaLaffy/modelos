// SPDX-License-Identifier: MIT
//! Polled NVMe PCIe queue pairs. DMA storage belongs to model Objects, never a
//! driver heap. Each controller has its own queues, CIDs and register owner.
//! A completion phase is a DMA fence; an unknown completion retains all leases.
use core::{
    marker::PhantomData,
    mem::{align_of, size_of},
    ptr,
    sync::atomic::{fence, Ordering},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Capacity,
    Uncertain,
    Io(u16),
}
pub type Result<T> = core::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Submitted {
    Accepted,
    Busy,
}
/// Registers are checked BAR offsets. A failed write may have reached hardware:
/// the queue quarantines rather than assuming rejection or releasing DMA data.
pub trait Registers {
    fn read32(&mut self, offset: u64) -> Result<u32>;
    fn write32(&mut self, offset: u64, value: u32) -> Result<()>;
}
/// Actual mapped PCI BAR, borrowed from the platform's resource owner.
/// No address discovery, allocation or unchecked process-global mapping.
pub struct Mmio<'a> {
    base: *mut u8,
    bytes: usize,
    _lease: PhantomData<&'a mut [u8]>,
}
impl<'a> Mmio<'a> {
    /// # Safety
    /// Live device BAR mapping, exclusively serialized and retained through all
    /// register accesses and outstanding queue DMA, including reset/recovery.
    pub unsafe fn bind(base: *mut u8, bytes: usize) -> Result<Self> {
        if base.is_null()
            || base as usize & 3 != 0
            || bytes < 0x1008
            || (base as usize).checked_add(bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            base,
            bytes,
            _lease: PhantomData,
        })
    }
    fn address(&self, offset: u64) -> Result<*mut u32> {
        let offset = usize::try_from(offset).map_err(|_| Error::Invalid)?;
        if offset & 3 != 0 || offset.checked_add(4).is_none_or(|end| end > self.bytes) {
            return Err(Error::Invalid);
        }
        Ok(unsafe { self.base.add(offset).cast() })
    }
}
impl Registers for Mmio<'_> {
    fn read32(&mut self, offset: u64) -> Result<u32> {
        Ok(unsafe { ptr::read_volatile(self.address(offset)?) })
    }
    fn write32(&mut self, offset: u64, value: u32) -> Result<()> {
        unsafe {
            ptr::write_volatile(self.address(offset)?, value);
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Command {
    pub opcode: u8,
    pub flags: u8,
    pub cid: u16,
    pub namespace: u32,
    pub reserved: u64,
    pub metadata: u64,
    pub prp1: u64,
    pub prp2: u64,
    pub words: [u32; 6],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Completion {
    pub result: u32,
    pub reserved: u32,
    pub sq_head: u16,
    pub sq_id: u16,
    pub cid: u16,
    pub status: u16,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Slot {
    cookie: u64,
    cid: u16,
    active: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completed {
    pub cookie: u64,
    pub result: u32,
    pub status: u16,
}
impl Completed {
    pub fn succeeded(self) -> bool {
        self.status & 0x0ffe == 0
    }
}
/// CPU and bus addresses are independent. A peer BAR DMA address must come
/// from the actual fenced peer mapping; it is never guessed from a GPU PA.
#[derive(Clone, Copy)]
pub struct DmaRegion<T> {
    pub cpu: *mut T,
    pub bus: u64,
    pub entries: usize,
}
impl<T> DmaRegion<T> {
    fn valid(&self) -> bool {
        self.entries != 0
            && !self.cpu.is_null()
            && (self.cpu as usize) % align_of::<T>() == 0
            && self.entries.checked_mul(size_of::<T>()).is_some_and(|n| {
                n <= isize::MAX as usize
                    && self.bus.checked_add(n as u64).is_some()
                    && (self.cpu as usize).checked_add(n).is_some()
            })
    }
}
/// Stable DMA SQ/CQ storage and CPU-only live-command metadata. The creator
/// holds the original Object leases until controller disable/reset is fenced.
/// There is deliberately no Drop/free after uncertain device publication.
pub struct Queue<'a> {
    sq: DmaRegion<Command>,
    cq: DmaRegion<Completion>,
    slots: &'a mut [Slot],
    depth: usize,
    qid: u16,
    next_cid: u16,
    tail: usize,
    head: usize,
    phase: u16,
    active: usize,
    sq_doorbell: u64,
    cq_doorbell: u64,
    uncertain: bool,
    _dma: PhantomData<&'a mut [Command]>,
}
impl<'a> Queue<'a> {
    /// # Safety
    /// Disabled/quiescent producer; exclusive coherent Object-backed SQ/CQ and
    /// disjoint Slot storage. DMA regions and referenced data stay pinned until
    /// their actual completions, or through reset/recovery on an unknown error.
    pub unsafe fn bind(
        qid: u16,
        sq: DmaRegion<Command>,
        cq: DmaRegion<Completion>,
        slots: &'a mut [Slot],
        stride: u32,
    ) -> Result<Self> {
        if size_of::<Command>() != 64
            || size_of::<Completion>() != 16
            || !sq.valid()
            || !cq.valid()
            || sq.bus & 4095 != 0
            || cq.bus & 4095 != 0
            || stride < 4
            || !stride.is_power_of_two()
        {
            return Err(Error::Invalid);
        }
        let depth = sq.entries.min(cq.entries).min(slots.len());
        if !(2..=65536).contains(&depth) {
            return Err(Error::Capacity);
        }
        let sq_begin = sq.cpu as usize;
        let sq_end = sq_begin + sq.entries * 64;
        let cq_begin = cq.cpu as usize;
        let cq_end = cq_begin + cq.entries * 16;
        let metadata = slots.as_ptr() as usize;
        let metadata_end = metadata + core::mem::size_of_val(slots);
        if (sq_begin < cq_end && cq_begin < sq_end)
            || (sq_begin < metadata_end && metadata < sq_end)
            || (cq_begin < metadata_end && metadata < cq_end)
        {
            return Err(Error::Invalid);
        }
        let sq_bus_end = sq.bus + sq.entries as u64 * 64;
        let cq_bus_end = cq.bus + cq.entries as u64 * 16;
        if sq.bus < cq_bus_end && cq.bus < sq_bus_end {
            return Err(Error::Invalid);
        }
        let sq_doorbell = 0x1000 + (qid as u64 * 2) * stride as u64;
        let cq_doorbell = sq_doorbell + stride as u64;
        for i in 0..depth {
            ptr::write(sq.cpu.add(i), Command::default());
            ptr::write(cq.cpu.add(i), Completion::default());
            slots[i] = Slot::default();
        }
        Ok(Self {
            sq,
            cq,
            slots,
            depth,
            qid,
            next_cid: 0,
            tail: 0,
            head: 0,
            phase: 1,
            active: 0,
            sq_doorbell,
            cq_doorbell,
            uncertain: false,
            _dma: PhantomData,
        })
    }
    pub fn depth(&self) -> usize {
        self.depth
    }
    pub fn active(&self) -> usize {
        self.active
    }
    pub fn uncertain(&self) -> bool {
        self.uncertain
    }
    pub fn submission_bus(&self) -> u64 {
        self.sq.bus
    }
    pub fn completion_bus(&self) -> u64 {
        self.cq.bus
    }
    /// prepare receives the private metadata slot, independent of the wire CID.
    /// It runs only before accepting any data DMA.
    /// It can bind that command's disjoint PRP-list Object without a second queue.
    pub fn submit(
        &mut self,
        registers: &mut impl Registers,
        cookie: u64,
        prepare: impl FnOnce(u16) -> Result<Command>,
    ) -> Result<Submitted> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        if cookie == 0 {
            return Err(Error::Invalid);
        }
        if self.active == self.depth - 1 {
            return Ok(Submitted::Busy);
        }
        if self.slots[..self.depth]
            .iter()
            .any(|s| s.active && s.cookie == cookie)
        {
            return Err(Error::Invalid);
        }
        if self.active == 0 {
            let status =
                unsafe { ptr::read_volatile(ptr::addr_of!((*self.cq.cpu.add(self.head)).status)) };
            if status & 1 == self.phase {
                self.uncertain = true;
                return Err(Error::Uncertain);
            }
        }
        let slot = self.slots[..self.depth]
            .iter()
            .position(|s| !s.active)
            .ok_or(Error::Uncertain)?;
        let mut cid = self.next_cid;
        while self.slots[..self.depth]
            .iter()
            .any(|s| s.active && s.cid == cid)
        {
            cid = cid.wrapping_add(1);
        }
        let mut command = prepare(slot as u16)?;
        command.cid = cid;
        self.next_cid = cid.wrapping_add(1);
        self.slots[slot] = Slot {
            cookie,
            cid,
            active: true,
        };
        self.active += 1;
        unsafe {
            ptr::write_volatile(self.sq.cpu.add(self.tail), command);
        }
        fence(Ordering::Release);
        self.tail = (self.tail + 1) % self.depth;
        if registers
            .write32(self.sq_doorbell, self.tail as u32)
            .is_err()
        {
            self.uncertain = true;
            return Err(Error::Uncertain);
        }
        Ok(Submitted::Accepted)
    }
    pub fn poll(&mut self, registers: &mut impl Registers) -> Result<Option<Completed>> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        if self.active == 0 {
            return Ok(None);
        }
        let at = unsafe { self.cq.cpu.add(self.head) };
        let status = unsafe { ptr::read_volatile(ptr::addr_of!((*at).status)) };
        if status & 1 != self.phase {
            return Ok(None);
        }
        fence(Ordering::Acquire);
        let event = unsafe { ptr::read_volatile(at) };
        let slot = self.slots[..self.depth]
            .iter()
            .position(|s| s.active && s.cid == event.cid);
        if event.status != status
            || event.sq_id != self.qid
            || event.sq_head as usize >= self.depth
            || slot.is_none()
        {
            self.uncertain = true;
            return Err(Error::Uncertain);
        }
        let slot = slot.unwrap();
        let cookie = self.slots[slot].cookie;
        let head = (self.head + 1) % self.depth;
        fence(Ordering::Release);
        if registers.write32(self.cq_doorbell, head as u32).is_err() {
            self.uncertain = true;
            return Err(Error::Uncertain);
        }
        self.head = head;
        if head == 0 {
            self.phase ^= 1;
        }
        self.slots[slot].active = false;
        self.active -= 1;
        Ok(Some(Completed {
            cookie,
            result: event.result,
            status: event.status,
        }))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    ReadOnly,
    ExclusiveCache,
}
#[derive(Clone, Copy, Debug)]
pub struct Namespace {
    id: u32,
    blocks: u64,
    lba_shift: u8,
    max_bytes: u32,
    access: Access,
}
impl Namespace {
    /// Values come from this explicitly selected namespace's Identify data.
    /// ExclusiveCache is granted by its owner, never inferred from free sectors.
    pub fn new(
        id: u32,
        blocks: u64,
        lba_shift: u8,
        max_bytes: u32,
        access: Access,
    ) -> Result<Self> {
        if id == 0
            || id == u32::MAX
            || blocks == 0
            || !(9..=12).contains(&lba_shift)
            || max_bytes == 0
            || blocks
                .checked_shl(lba_shift as u32)
                .is_none_or(|n| n >> lba_shift != blocks)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            id,
            blocks,
            lba_shift,
            max_bytes,
            access,
        })
    }
    pub fn capacity(&self) -> u64 {
        self.blocks << self.lba_shift
    }
    pub fn alignment(&self) -> u64 {
        1u64 << self.lba_shift
    }
    pub fn writable(&self) -> bool {
        self.access == Access::ExclusiveCache
    }
    pub fn validate(&self, offset: u64, bytes: u64, write: bool) -> Result<()> {
        if bytes == 0
            || offset >= self.capacity()
            || bytes > self.capacity() - offset
            || (offset | bytes) & (self.alignment() - 1) != 0
            || (write && !self.writable())
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    pub fn limit(&self, offset: u64, bytes: u32) -> u32 {
        if offset >= self.capacity() || offset & (self.alignment() - 1) != 0 {
            return 0;
        }
        let bound = (self.max_bytes as u64)
            .min(self.capacity() - offset)
            .min((1u64 << 16) << self.lba_shift)
            .min(bytes as u64);
        (bound & !(self.alignment() - 1)) as u32
    }
    pub fn command(&self, offset: u64, bytes: u32, prp: Prp, write: bool) -> Result<Command> {
        self.validate(offset, bytes as u64, write)?;
        if self.limit(offset, bytes) != bytes || prp.first == 0 {
            return Err(Error::Invalid);
        }
        let lba = offset >> self.lba_shift;
        let blocks = (bytes >> self.lba_shift) - 1;
        Ok(Command {
            opcode: if write { 1 } else { 2 },
            namespace: self.id,
            prp1: prp.first,
            prp2: prp.second,
            words: [lba as u32, (lba >> 32) as u32, blocks, 0, 0, 0],
            ..Command::default()
        })
    }
    pub fn flush(&self) -> Result<Command> {
        if !self.writable() {
            return Err(Error::Invalid);
        }
        Ok(Command {
            namespace: self.id,
            ..Command::default()
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prp {
    pub first: u64,
    pub second: u64,
}
/// One physical PRP-list page per live CID; list bytes are supplied by the
/// same charged DMA owner. This implements a bounded list, not chained lists.
/// The transport advertises its actual geometry instead of truncating an I/O.
pub struct PrpLists<'a> {
    region: DmaRegion<u64>,
    page: u64,
    slots: usize,
    _owner: PhantomData<&'a mut [u64]>,
}
impl<'a> PrpLists<'a> {
    /// Exact charged list storage: one controller page per live metadata slot.
    /// Used by allocation and admission so their byte geometry cannot diverge.
    pub fn storage_bytes(page: u64, slots: usize) -> Result<u64> {
        if page < 4096 || !page.is_power_of_two() || slots == 0 {
            return Err(Error::Invalid);
        }
        let count = u64::try_from(slots).map_err(|_| Error::Capacity)?;
        let bytes = page.checked_mul(count).ok_or(Error::Capacity)?;
        if bytes > isize::MAX as u64 {
            return Err(Error::Capacity);
        }
        Ok(bytes)
    }

    /// # Safety
    /// Exclusive coherent contiguous DMA list pages, disjoint from SQ/CQ/data;
    /// held through every accepted command, including uncertain completions.
    pub unsafe fn bind(region: DmaRegion<u64>, page: u64, slots: usize) -> Result<Self> {
        let bytes = Self::storage_bytes(page, slots)?;
        if !region.valid() || region.bus & (page - 1) != 0 || bytes / 8 > region.entries as u64 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            region,
            page,
            slots,
            _owner: PhantomData,
        })
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn page_bytes(&self) -> u64 {
        self.page
    }
    pub fn max_bytes(&self, bus: u64) -> u64 {
        (self.page - bus % self.page) + (self.page / 8) * self.page
    }
    pub fn prepare(&mut self, cid: u16, bus: u64, bytes: u32) -> Result<Prp> {
        if cid as usize >= self.slots
            || bus == 0
            || bus & 3 != 0
            || bytes == 0
            || bus.checked_add(bytes as u64).is_none()
            || bytes as u64 > self.max_bytes(bus)
        {
            return Err(Error::Invalid);
        }
        let first = self.page - bus % self.page;
        let remaining = (bytes as u64).saturating_sub(first);
        let next = (bus & !(self.page - 1))
            .checked_add(self.page)
            .ok_or(Error::Invalid)?;
        if remaining == 0 {
            return Ok(Prp {
                first: bus,
                second: 0,
            });
        }
        if remaining <= self.page {
            return Ok(Prp {
                first: bus,
                second: next,
            });
        }
        let entries = remaining.div_ceil(self.page);
        let start = cid as usize * (self.page / 8) as usize;
        for i in 0..entries as usize {
            unsafe {
                ptr::write_volatile(self.region.cpu.add(start + i), next + i as u64 * self.page);
            }
        }
        fence(Ordering::Release);
        Ok(Prp {
            first: bus,
            second: self.region.bus + cid as u64 * self.page,
        })
    }
}

#[path = "nvme_controller.rs"]
mod controller;
pub use controller::{Controller, ControllerRegisters, Progress};

#[cfg(test)]
#[path = "nvme_tests.rs"]
mod tests;
