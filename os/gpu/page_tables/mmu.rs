// SPDX-License-Identifier: MIT
//! Post-boot Blackwell VER3 table access and asynchronous MMU invalidation.
//! The owner borrows the real BAR0 mapping and charged RAM access together;
//! there is no RM call, C callback, allocator, timer or polling loop here.
use super::{Error, Hardware, Location, Tier};
use crate::gpu::gsp::Registers;
use core::{
    marker::PhantomData,
    ptr::{read_volatile, write_volatile},
    sync::atomic::{fence, Ordering},
};
const WINDOW: usize = 0x700000 / 4;
const PDB_LO: usize = 0xb830a0 / 4;
const PDB_HI: usize = 0xb830a4 / 4;
const INVALIDATE: usize = 0xb830b0 / 4;
const TRIGGER: u32 = 1 << 31;
/// The platform/Memory adapter must resolve only retained table Objects,
/// check their current generation, and publish CPU cache lines in flush.
pub trait Ram {
    fn read(&mut self, address: u64, words: &mut [u64]) -> Result<(), Error>;
    fn write(&mut self, address: u64, words: &[u64]) -> Result<(), Error>;
    fn flush(&mut self) -> Result<(), Error>;
}
pub struct Mmu<'a, R, B = BarWords<'a>> {
    bar: B,
    _lifetime: PhantomData<&'a mut [u32]>,
    uncertain: bool,
    ram: R,
    vram_bytes: u64,
    next: u64,
    completed: u64,
}
impl<'a, R: Ram> Mmu<'a, R> {
    /// Borrow the actual exclusive register slice, using the SAME MMU path as
    /// retained register ports. Bring-up and prior work must already be fenced.
    pub fn inherit(bar: &'a mut [u32], vram_bytes: u64, ram: R) -> Result<Self, Error> {
        Self::inherit_ports(BarWords(bar), vram_bytes, ram).map_err(|(e, _, _)| e)
    }
}
impl<'a, R: Ram, B: Registers> Mmu<'a, R, B> {
    /// Use the same actual claimed BAR port as bootstrap/GSP without creating
    /// an exclusive mutable slice over MMIO aliases. Refusal returns both ports.
    /// No device write, allocation, root change or new invalidation is posted.
    pub fn inherit_ports(
        mut bar: B,
        vram_bytes: u64,
        ram: R,
    ) -> core::result::Result<Self, (Error, B, R)> {
        if vram_bytes == 0 || vram_bytes > 1 << 48 {
            return Err((Error::Invalid, bar, ram));
        }
        let value = match bar.read32(INVALIDATE as u64 * 4) {
            Ok(v) => v,
            Err(_) => return Err((Error::Uncertain, bar, ram)),
        };
        if value & TRIGGER != 0 {
            return Err((Error::Busy, bar, ram));
        }
        Ok(Self {
            bar,
            ram,
            _lifetime: PhantomData,
            uncertain: false,
            vram_bytes,
            next: 0,
            completed: 0,
        })
    }
    /// A possible hardware/coherence error is retained until actual reset.
    pub fn uncertain(&self) -> bool {
        self.uncertain
    }
    fn get(&mut self, at: usize) -> Result<u32, Error> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        self.bar.read32(at as u64 * 4).map_err(|_| {
            self.uncertain = true;
            Error::Uncertain
        })
    }
    fn put(&mut self, at: usize, value: u32) -> Result<(), Error> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        self.bar.write32(at as u64 * 4, value).map_err(|_| {
            self.uncertain = true;
            Error::Uncertain
        })
    }
    fn extent(&self, at: Location, count: usize) -> Result<(), Error> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        let bytes = (count as u64).checked_mul(8).ok_or(Error::Invalid)?;
        if count > 512
            || at.address & 7 != 0
            || at.tier == Tier::Disk
            || at.address.checked_add(bytes).is_none()
            || (at.tier == Tier::Vram
                && (at.address > self.vram_bytes || bytes > self.vram_bytes - at.address))
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn window_read(&mut self, address: u64, words: &mut [u64]) -> Result<(), Error> {
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                words.as_mut_ptr().cast::<u8>(),
                core::mem::size_of_val(words),
            )
        };
        super::super::aperture::read(&mut self.bar, self.vram_bytes, address, bytes).map_err(|_| {
            self.uncertain = true;
            Error::Uncertain
        })
    }
    fn window_write(&mut self, address: u64, words: &[u64]) -> Result<(), Error> {
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), core::mem::size_of_val(words))
        };
        super::super::aperture::write(&mut self.bar, self.vram_bytes, address, bytes).map_err(
            |_| {
                self.uncertain = true;
                Error::Uncertain
            },
        )
    }
    fn invalidate_request(&mut self, root: Location, replay: bool) -> Result<u64, Error> {
        if root.tier == Tier::Disk || root.address & 4095 != 0 || root.address >> 52 != 0 {
            return Err(Error::Invalid);
        }
        if self.get(INVALIDATE)? & TRIGGER != 0 {
            return Err(Error::Busy);
        }
        let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        self.completed = self.next;
        self.flush()?;
        self.put(
            PDB_LO,
            ((root.address >> 12) as u32) << 4 | if root.tier == Tier::Vram { 0 } else { 2 },
        )?;
        self.put(PDB_HI, (root.address >> 40) as u32)?;
        fence(Ordering::SeqCst);
        // ALL_VA, SYS_MEMBAR, global ACK, all caches/TLBs, TRIGGER.
        self.put(INVALIDATE, 0x800000c1 | if replay { 2 << 3 } else { 0 })?;
        fence(Ordering::SeqCst);
        self.next = next;
        Ok(next)
    }
    /// Fault service calls only after its exact Object placement and PTE writes
    /// complete. This posts replay; only completed(ticket) proves its fence.
    pub fn replay(&mut self, root: Location) -> Result<u64, Error> {
        self.invalidate_request(root, true)
    }
}
impl<R: Ram, B: Registers> Hardware for Mmu<'_, R, B> {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        let mut value = [0];
        self.read_entries(at, &mut value)?;
        Ok(value[0])
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> {
        self.write_entries(at, &[value])
    }
    fn read_entries(&mut self, at: Location, values: &mut [u64]) -> Result<(), Error> {
        self.extent(at, values.len())?;
        if at.tier == Tier::Ram {
            self.ram.read(at.address, values)
        } else {
            self.window_read(at.address, values)
        }
    }
    fn write_entries(&mut self, at: Location, values: &[u64]) -> Result<(), Error> {
        self.extent(at, values.len())?;
        if at.tier == Tier::Ram {
            self.ram.write(at.address, values)
        } else {
            self.window_write(at.address, values)
        }
    }
    fn zero_table(&mut self, at: Location) -> Result<(), Error> {
        self.write_entries(at, &[0; 512])
    }
    fn flush(&mut self) -> Result<(), Error> {
        self.ram.flush().map_err(|e| {
            self.uncertain = true;
            e
        })?;
        fence(Ordering::SeqCst);
        self.get(WINDOW)?;
        Ok(())
    }
    fn invalidate(&mut self, root: Location) -> Result<u64, Error> {
        self.invalidate_request(root, false)
    }
    fn completed(&mut self, ticket: &u64) -> Result<bool, Error> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        if *ticket == 0 || *ticket > self.next {
            return Err(Error::Stale);
        }
        if *ticket <= self.completed {
            return Ok(true);
        }
        if self.get(INVALIDATE)? & TRIGGER != 0 {
            return Ok(false);
        }
        fence(Ordering::Acquire);
        self.completed = self.next;
        Ok(true)
    }
}

// The existing borrowed MMU BAR, adapted to the one physical aperture helper.
/// Original exclusive word-slice adapter; no second register/MMU protocol.
pub struct BarWords<'a>(&'a mut [u32]);
impl<R: Ram, B: Registers> Mmu<'_, R, B> {
    /// The BAR0 port this MMU owns, lent for one action to the same
    /// domain's notification rings (`gpu::device::events`).
    pub(crate) fn registers(&mut self) -> &mut B {
        &mut self.bar
    }
}
impl super::super::gsp::Registers for BarWords<'_> {
    fn read32(&mut self, offset: u64) -> super::super::Result<u32> {
        let i = usize::try_from(offset).map_err(|_| super::super::Error::Bounds)?;
        if i & 3 != 0 {
            return Err(super::super::Error::Invalid);
        }
        let p = self.0.get(i / 4).ok_or(super::super::Error::Bounds)?;
        Ok(unsafe { read_volatile(p) })
    }
    fn write32(&mut self, offset: u64, value: u32) -> super::super::Result<()> {
        let i = usize::try_from(offset).map_err(|_| super::super::Error::Bounds)?;
        if i & 3 != 0 {
            return Err(super::super::Error::Invalid);
        }
        let p = self.0.get_mut(i / 4).ok_or(super::super::Error::Bounds)?;
        unsafe { write_volatile(p, value) };
        Ok(())
    }
}
