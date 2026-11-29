// SPDX-License-Identifier: MIT
//! Actual retained physical aliases for bootstrap. No allocation or discovery:
//! the platform imports/pins original RAM and maps the actual PCI BARs first.
//! GSP publishes through the ONE existing Queue; VRAM shares the MMU aperture.
use super::{
    execution::{Access, Hardware, Space},
    Ram,
};
use crate::{
    gpu::{
        gsp::{Frame, Mmio, Queue, Received, Registers},
        Error, Result,
    },
    resources::Range,
};
use core::{
    cell::{RefCell, UnsafeCell},
    ptr,
    sync::atomic::{fence, Ordering},
};
fn contains(r: Range, address: u64, bytes: u64) -> bool {
    bytes != 0
        && address >= r.address
        && address.checked_add(bytes).is_some_and(|end| {
            r.address
                .checked_add(r.bytes)
                .is_some_and(|stop| end <= stop)
        })
}
fn overlaps(a: Range, b: Range) -> bool {
    a.address < b.address + b.bytes && b.address < a.address + a.bytes
}
fn cpu_range(p: (usize, usize)) -> Range {
    Range {
        address: p.0 as u64,
        bytes: p.1 as u64,
    }
}
/// The original actual PCI BAR resource and its retained uncached CPU alias.
/// It does not assert GPU bootstrap completion or grant peer/P2P access.
pub struct Bar<'a> {
    physical: Range,
    cpu: &'a [UnsafeCell<u8>],
}
impl<'a> Bar<'a> {
    /// # Safety
    /// physical and cpu are the SAME actual claimed PCI resource with strong
    /// uncached MMIO attributes. The mapping/resource owner stays alive and
    /// excludes unrelated BAR/selector/config writers through drain/reset.
    pub unsafe fn after_mapping(physical: u64, cpu: &'a [UnsafeCell<u8>]) -> Result<Self> {
        if physical == 0
            || physical & 4095 != 0
            || cpu.is_empty()
            || cpu.as_ptr() as usize & 7 != 0
            || physical.checked_add(cpu.len() as u64).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            physical: Range {
                address: physical,
                bytes: cpu.len() as u64,
            },
            cpu,
        })
    }
    /// Actual BAR range; no RAM ownership may be inferred from its integers.
    pub fn physical(&self) -> Range {
        self.physical
    }
    /// Borrow this same BAR's cells as the sole GSP/register port. RefCell at
    /// the caller serializes these shared cells across executor and Queue.
    pub fn mmio(&self) -> Result<Mmio<'_>> {
        if self.cpu.len() & 3 != 0 {
            return Err(Error::Invalid);
        }
        let words = unsafe {
            core::slice::from_raw_parts(
                self.cpu.as_ptr().cast::<UnsafeCell<u32>>(),
                self.cpu.len() / 4,
            )
        };
        unsafe { Mmio::after_mapping(words) }
    }
    fn raw(&self, address: u64, bytes: usize) -> Result<*mut u8> {
        if !contains(self.physical, address, bytes as u64) {
            return Err(Error::Bounds);
        }
        Ok(unsafe {
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .cast_mut()
                .add((address - self.physical.address) as usize)
        })
    }
    fn read(&self, address: u64, out: &mut [u8], direct: bool) -> Result<()> {
        let p = self.raw(address, out.len())?;
        if direct {
            if address & (out.len() as u64 - 1) != 0 {
                return Err(Error::Invalid);
            }
            unsafe {
                match out.len() {
                    1 => out[0] = ptr::read_volatile(p),
                    2 => out.copy_from_slice(&ptr::read_volatile(p.cast::<u16>()).to_le_bytes()),
                    4 => out.copy_from_slice(&ptr::read_volatile(p.cast::<u32>()).to_le_bytes()),
                    8 => out.copy_from_slice(&ptr::read_volatile(p.cast::<u64>()).to_le_bytes()),
                    _ => return Err(Error::Invalid),
                }
            }
        } else {
            for (i, v) in out.iter_mut().enumerate() {
                *v = unsafe { ptr::read_volatile(p.add(i)) };
            }
        }
        Ok(())
    }
    fn write(&self, address: u64, b: &[u8], direct: bool) -> Result<()> {
        let p = self.raw(address, b.len())?;
        if direct {
            if address & (b.len() as u64 - 1) != 0 {
                return Err(Error::Invalid);
            }
            unsafe {
                match b.len() {
                    1 => ptr::write_volatile(p, b[0]),
                    2 => ptr::write_volatile(
                        p.cast::<u16>(),
                        u16::from_le_bytes(b.try_into().unwrap()),
                    ),
                    4 => ptr::write_volatile(
                        p.cast::<u32>(),
                        u32::from_le_bytes(b.try_into().unwrap()),
                    ),
                    8 => ptr::write_volatile(
                        p.cast::<u64>(),
                        u64::from_le_bytes(b.try_into().unwrap()),
                    ),
                    _ => return Err(Error::Invalid),
                }
            }
        } else {
            for (i, v) in b.iter().enumerate() {
                unsafe { ptr::write_volatile(p.add(i), *v) }
            }
        }
        fence(Ordering::SeqCst);
        Ok(())
    }
}
/// Actual wall-clock provider, not boot-relative TSC elapsed or captured time.
/// # Safety
/// Return a live system real-time nanosecond sample. An unavailable/uncertain
/// clock returns an error. Retain its actual hardware/timekeeping owner.
pub unsafe trait Clock {
    fn realtime_ns(&mut self) -> Result<u64>;
}
/// Actual claimed PCI function, using its platform's ONE config mechanism.
/// # Safety
/// Metadata admission enforces actual BDF/range/width. Writes issue exact-width
/// config cycles (no read-modify-write of W1C status), bounded and serialized.
pub unsafe trait Pci {
    fn admit(&self, bdf: u64, offset: u64, width: u64) -> Result<()>;
    fn write(&mut self, bdf: u64, offset: u64, width: u64, value: u64) -> Result<()>;
}
/// Same retained serialized BAR register port used by GSP and MMU.
pub struct Shared<'a>(&'a RefCell<Mmio<'a>>);
impl Registers for Shared<'_> {
    fn read32(&mut self, a: u64) -> Result<u32> {
        self.0.try_borrow_mut().map_err(|_| Error::Busy)?.read32(a)
    }
    fn write32(&mut self, a: u64, v: u32) -> Result<()> {
        self.0
            .try_borrow_mut()
            .map_err(|_| Error::Busy)?
            .write32(a, v)
    }
}
/// One real mapped bootstrap hardware owner. RAM pins, PCI claims, BAR aliases,
/// clocks and scratch remain outside any allocator/transport duplication.
#[must_use = "Retain actual aliases and firmware DMA storage through reset/drain"]
pub struct Mapped<'a> {
    bar: &'a RefCell<Mmio<'a>>,
    bars: &'a [Bar<'a>],
    ram: &'a [Ram<'a>],
    vram: u64,
    clock: &'a mut dyn Clock,
    pci: &'a mut dyn Pci,
    queue: Option<Queue<'a, Shared<'a>>>,
    uncertain: bool,
    mmu_taken: bool,
}
impl<'a> Mapped<'a> {
    /// # Safety
    /// All inputs belong to the SAME actual GPU's current exclusive reset/
    /// bring-up owner. RAM is imported/pinned in the SAME ObjectMemory, coherent
    /// aliases are current and kernel-free. BAR0 is the same actual device BAR
    /// among bars; no concurrent selector/GSP/config submitter exists. Initial
    /// queue CPU writes precede firmware use; later CPU writes never overwrite
    /// its live ring. No resource may be freed/moved even if execution errors.
    pub unsafe fn after_resources(
        bar: &'a RefCell<Mmio<'a>>,
        bars: &'a [Bar<'a>],
        ram: &'a [Ram<'a>],
        vram: u64,
        clock: &'a mut dyn Clock,
        pci: &'a mut dyn Pci,
    ) -> Result<Self> {
        if vram == 0 || vram > 1 << 48 || ram.is_empty() {
            return Err(Error::Invalid);
        }
        let view = bar.try_borrow().map_err(|_| Error::Busy)?.cpu_range();
        if bars
            .iter()
            .filter(|b| (b.cpu.as_ptr() as usize, b.cpu.len()) == view)
            .count()
            != 1
        {
            return Err(Error::Missing);
        }
        for (i, a) in bars.iter().enumerate() {
            for b in &bars[..i] {
                if overlaps(a.physical, b.physical)
                    || overlaps(
                        cpu_range((a.cpu.as_ptr() as usize, a.cpu.len())),
                        cpu_range((b.cpu.as_ptr() as usize, b.cpu.len())),
                    )
                {
                    return Err(Error::Invalid);
                }
            }
        }
        for (i, a) in ram.iter().enumerate() {
            for b in &ram[..i] {
                if a.object() == b.object()
                    || overlaps(a.physical(), b.physical())
                    || overlaps(cpu_range(a.cpu_range()), cpu_range(b.cpu_range()))
                {
                    return Err(Error::Invalid);
                }
            }
            for b in bars {
                if overlaps(a.physical(), b.physical)
                    || overlaps(
                        cpu_range(a.cpu_range()),
                        cpu_range((b.cpu.as_ptr() as usize, b.cpu.len())),
                    )
                {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(Self {
            bar,
            bars,
            ram,
            vram,
            clock,
            pci,
            queue: None,
            uncertain: false,
            mmu_taken: false,
        })
    }
    /// Handoff one persistent MMU sequence over these SAME retained BAR/arena
    /// ports. Only the exact completed Booted owner may call this; metadata
    /// parsing alone cannot grant it. Unknown/busy refusal returns no new MMU.
    pub(crate) fn take_mmu(
        &mut self,
    ) -> Result<super::super::page_tables::mmu::Mmu<'a, ArenaRam<'a>, Shared<'a>>> {
        if self.uncertain() || self.mmu_taken {
            return Err(Error::Busy);
        }
        let mmu = super::super::page_tables::mmu::Mmu::inherit_ports(
            Shared(self.bar),
            self.vram,
            ArenaRam(self.ram),
        )
        .map_err(|(e, _, _)| match e {
            crate::memory::Error::Busy => Error::Busy,
            _ => Error::Invalid,
        })?;
        self.mmu_taken = true;
        Ok(mmu)
    }
    fn ram(&self, a: u64, n: u64) -> Result<&Ram<'a>> {
        self.ram
            .iter()
            .find(|r| contains(r.physical(), a, n))
            .ok_or(Error::Missing)
    }
    fn bar_at(&self, a: u64, n: u64) -> Result<&Bar<'a>> {
        self.bars
            .iter()
            .find(|b| contains(b.physical, a, n))
            .ok_or(Error::Missing)
    }
    fn queue(&mut self, address: u64) -> Result<&mut Queue<'a, Shared<'a>>> {
        if self.uncertain {
            return Err(Error::Busy);
        }
        if self.queue.is_none() {
            let ram = self
                .ram
                .iter()
                .find(|r| contains(r.physical(), address, crate::gpu::gsp::RING_BYTES as u64))
                .ok_or(Error::Missing)?;
            let offset = (address - ram.physical().address) as usize;
            // The original tape has initialized the complete ring and published
            // its base before the first actual TX/RX. Check the actual live host
            // cursors are still zero; a used ring is never silently reset.
            let queue =
                unsafe { Queue::after_ring_init(ram.reborrow(), Shared(self.bar), offset, 0, 0) }
                    .map_err(|(e, _, _)| e)?;
            self.queue = Some(queue);
        }
        let q = self.queue.as_mut().unwrap();
        if q.physical() != address {
            return Err(Error::Invalid);
        }
        Ok(q)
    }
    /// GSP publication uncertainty persists until an actual external reset.
    pub fn uncertain(&self) -> bool {
        self.uncertain || self.queue.as_ref().is_some_and(|q| q.uncertain())
    }
}
unsafe impl Hardware for Mapped<'_> {
    fn admit(&self, a: Access) -> Result<()> {
        match a {
            Access::Register(offset) => {
                let bar = self.bar.try_borrow().map_err(|_| Error::Busy)?;
                if offset & 3 != 0
                    || offset
                        .checked_add(4)
                        .is_none_or(|n| n > bar.cpu_range().1 as u64)
                {
                    return Err(Error::Bounds);
                }
                Ok(())
            }
            Access::Pci { bdf, offset, width } => self.pci.admit(bdf, offset, width),
            Access::Memory {
                space,
                address,
                bytes,
            } => match space {
                Space::Ram => self.ram(address, bytes).map(|_| ()),
                Space::Bar => self.bar_at(address, bytes).map(|_| ()),
                Space::PhysicalBarOrRam => self
                    .ram(address, bytes)
                    .map(|_| ())
                    .or_else(|_| self.bar_at(address, bytes).map(|_| ())),
                Space::Vram => {
                    if bytes != 0 && address.checked_add(bytes).is_some_and(|n| n <= self.vram) {
                        Ok(())
                    } else {
                        Err(Error::Bounds)
                    }
                }
            },
        }
    }
    fn read32(&mut self, a: u64) -> Result<u32> {
        Shared(self.bar).read32(a)
    }
    fn write32(&mut self, a: u64, v: u32) -> Result<()> {
        fence(Ordering::SeqCst);
        Shared(self.bar).write32(a, v)
    }
    fn read(&mut self, s: Space, a: u64, out: &mut [u8]) -> Result<()> {
        self.admit(Access::Memory {
            space: s,
            address: a,
            bytes: out.len() as u64,
        })?;
        match s {
            Space::Vram => super::super::aperture::read(&mut Shared(self.bar), self.vram, a, out),
            Space::Ram => {
                let r = self.ram(a, out.len() as u64)?;
                r.read_bytes((a - r.physical().address) as usize, out)
            }
            Space::PhysicalBarOrRam => {
                if let Ok(r) = self.ram(a, out.len() as u64) {
                    r.read_bytes((a - r.physical().address) as usize, out)
                } else {
                    self.bar_at(a, out.len() as u64)?.read(a, out, false)
                }
            }
            Space::Bar => self.bar_at(a, out.len() as u64)?.read(a, out, true),
        }
    }
    fn write(&mut self, s: Space, a: u64, b: &[u8]) -> Result<()> {
        self.admit(Access::Memory {
            space: s,
            address: a,
            bytes: b.len() as u64,
        })?;
        if self.queue.as_ref().is_some_and(|q| {
            overlaps(
                Range {
                    address: q.physical(),
                    bytes: crate::gpu::gsp::RING_BYTES as u64,
                },
                Range {
                    address: a,
                    bytes: b.len() as u64,
                },
            )
        }) && s != Space::Vram
        {
            return Err(Error::Busy);
        }
        match s {
            Space::Vram => super::super::aperture::write(&mut Shared(self.bar), self.vram, a, b),
            Space::Ram => {
                let r = self.ram(a, b.len() as u64)?;
                r.write_bytes((a - r.physical().address) as usize, b)
            }
            Space::PhysicalBarOrRam => {
                if let Ok(r) = self.ram(a, b.len() as u64) {
                    r.write_bytes((a - r.physical().address) as usize, b)?;
                    r.flush_bytes((a - r.physical().address) as usize, b.len())
                } else {
                    self.bar_at(a, b.len() as u64)?.write(a, b, false)
                }
            }
            Space::Bar => self.bar_at(a, b.len() as u64)?.write(a, b, true),
        }
    }
    fn flush(&mut self, a: u64, n: u64) -> Result<()> {
        let r = self.ram(a, n)?;
        r.flush_bytes(
            (a - r.physical().address) as usize,
            usize::try_from(n).map_err(|_| Error::Bounds)?,
        )?;
        self.read32(0)?;
        Ok(())
    }
    fn pci_write(&mut self, bdf: u64, offset: u64, width: u64, value: u64) -> Result<()> {
        self.pci.admit(bdf, offset, width)?;
        self.pci.write(bdf, offset, width, value)
    }
    fn realtime_ns(&mut self) -> Result<u64> {
        self.clock.realtime_ns()
    }
    fn gsp_post(&mut self, ring: u64, frame: Frame<'_>) -> Result<()> {
        let result = self.queue(ring)?.post(frame);
        if result.is_err() && result != Err(Error::Busy) {
            self.uncertain = true;
        }
        result
    }
    fn gsp_receive(&mut self, ring: u64, out: &mut [u8]) -> Result<Option<Received>> {
        let result = match self.queue(ring) {
            Ok(queue) => queue.receive(out),
            Err(error) => {
                crate::log::note(
                    b"ROLE_GSP_RECEIVE_QUEUE_ERROR",
                    &[(b" code=", error as u64), (b" ring=", ring)],
                );
                return Err(error);
            }
        };
        if let Err(error) = result {
            if let Some(observed) = self.queue.as_ref().and_then(Queue::receive_observation) {
                crate::log::note(
                    b"ROLE_GSP_RECEIVE_ERROR",
                    &[
                        (b" code=", error as u64),
                        (b" ring=", ring),
                        (b" head=", observed.head as u64),
                        (b" tail=", observed.tail as u64),
                        (b" header=", u64::from(observed.header.is_some())),
                    ],
                );
                if let Some(header) = observed.header {
                    crate::log::note(
                        b"ROLE_GSP_RECEIVE_HEADER",
                        &[
                            (b" magic=", header[0] as u64),
                            (b" total=", header[1] as u64),
                            (b" flags=", header[2] as u64),
                            (b" kind=", header[3] as u64),
                            (b" bytes=", header[4] as u64),
                            (b" reserved=", header[5] as u64),
                        ],
                    );
                }
            }
            self.uncertain = true;
        }
        result
    }
}

/// Only original retained boot arenas resolve RAM page-table words. Immutable
/// Program/tokenizer payloads and unrelated Kernel objects are not admitted.
pub struct ArenaRam<'a>(&'a [Ram<'a>]);
impl ArenaRam<'_> {
    fn at(&self, address: u64, words: usize) -> crate::memory::Result<(&Ram<'_>, usize)> {
        let bytes = words.checked_mul(8).ok_or(crate::memory::Error::Invalid)?;
        if address & 7 != 0 || words == 0 || words > 512 {
            return Err(crate::memory::Error::Invalid);
        }
        let r = self
            .0
            .iter()
            .find(|r| contains(r.physical(), address, bytes as u64))
            .ok_or(crate::memory::Error::Invalid)?;
        Ok((r, (address - r.physical().address) as usize))
    }
}
impl super::super::page_tables::mmu::Ram for ArenaRam<'_> {
    fn read(&mut self, address: u64, words: &mut [u64]) -> crate::memory::Result<()> {
        let (r, offset) = self.at(address, words.len())?;
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                words.as_mut_ptr().cast::<u8>(),
                core::mem::size_of_val(words),
            )
        };
        r.read_bytes(offset, bytes)
            .map_err(|_| crate::memory::Error::Uncertain)
    }
    fn write(&mut self, address: u64, words: &[u64]) -> crate::memory::Result<()> {
        let (r, offset) = self.at(address, words.len())?;
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), core::mem::size_of_val(words))
        };
        r.write_bytes(offset, bytes)
            .and_then(|_| r.flush_bytes(offset, bytes.len()))
            .map_err(|_| crate::memory::Error::Uncertain)
    }
    fn flush(&mut self) -> crate::memory::Result<()> {
        fence(Ordering::SeqCst);
        Ok(())
    }
}
