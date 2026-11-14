// SPDX-License-Identifier: MIT
//! Post-boot Blackwell VER3 table access and asynchronous MMU invalidation.
//! The owner borrows the real BAR0 mapping and charged RAM access together;
//! there is no RM call, C callback, allocator, timer or polling loop here.
use super::{Error, Hardware, Location, Tier};
use core::{ptr::{read_volatile, write_volatile}, sync::atomic::{fence, Ordering}};
const SELECT: usize = 0x10fd40 / 4;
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
pub struct Mmu<'a, R> {
    bar: &'a mut [u32],
    ram: R,
    vram_bytes: u64,
    next: u64,
    completed: u64,
}
impl<'a, R: Ram> Mmu<'a, R> {
    /// The caller has fenced bring-up and owns these MMIO aliases exclusively.
    /// This borrow excludes concurrent aperture selectors or invalidations.
    pub fn inherit(bar: &'a mut [u32], vram_bytes: u64, ram: R) -> Result<Self, Error> {
        if bar.len() <= INVALIDATE || vram_bytes == 0 || vram_bytes > 1 << 48 {
            return Err(Error::Invalid);
        }
        if unsafe { read_volatile(bar.as_ptr().add(INVALIDATE)) } & TRIGGER != 0 { return Err(Error::Busy); }
        Ok(Self { bar, ram, vram_bytes, next: 0, completed: 0 })
    }
    fn get(&self, at: usize) -> u32 { unsafe { read_volatile(self.bar.as_ptr().add(at)) } }
    fn put(&mut self, at: usize, value: u32) { unsafe { write_volatile(self.bar.as_mut_ptr().add(at), value) } }
    fn extent(&self, at: Location, count: usize) -> Result<(), Error> {
        let bytes = (count as u64).checked_mul(8).ok_or(Error::Invalid)?;
        if count > 512 || at.address & 7 != 0 || at.tier == Tier::Disk
            || at.address.checked_add(bytes).is_none()
            || (at.tier == Tier::Vram && (at.address > self.vram_bytes || bytes > self.vram_bytes-at.address)) {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn window_read(&mut self, address: u64, words: &mut [u64]) {
        let saved = self.get(SELECT);
        for (i, value) in words.iter_mut().enumerate() {
            let at = address + i as u64 * 8;
            // BAR0's 64KiB aperture is independent of the PTE leaf size.
            if i == 0 || at & 65535 == 0 {
                self.put(SELECT, (at >> 16) as u32); self.get(SELECT);
            }
            let word = WINDOW + (at as usize & 65535) / 4;
            *value = u64::from(self.get(word)) | u64::from(self.get(word+1)) << 32;
        }
        self.put(SELECT, saved); self.get(SELECT);
    }
    fn window_write(&mut self, address: u64, words: &[u64]) {
        let saved = self.get(SELECT);
        for (i, value) in words.iter().enumerate() {
            let at = address + i as u64 * 8;
            if i == 0 || at & 65535 == 0 {
                self.put(SELECT, (at >> 16) as u32); self.get(SELECT);
            }
            let word = WINDOW + (at as usize & 65535) / 4;
            self.put(word, *value as u32); self.put(word+1, (*value >> 32) as u32);
        }
        fence(Ordering::SeqCst);
        self.get(WINDOW); // drain aperture writes before restoring selector
        self.put(SELECT, saved); self.get(SELECT);
    }
    fn invalidate_request(&mut self, root: Location, replay: bool) -> Result<u64, Error> {
        if root.tier == Tier::Disk || root.address & 4095 != 0 || root.address >> 52 != 0 {
            return Err(Error::Invalid);
        }
        if self.get(INVALIDATE) & TRIGGER != 0 { return Err(Error::Busy); }
        let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        self.completed = self.next;
        self.flush()?;
        self.put(PDB_LO, ((root.address >> 12) as u32) << 4 | if root.tier == Tier::Vram {0} else {2});
        self.put(PDB_HI, (root.address >> 40) as u32);
        fence(Ordering::SeqCst);
        // ALL_VA, SYS_MEMBAR, global ACK, all caches/TLBs, TRIGGER.
        self.put(INVALIDATE, 0x800000c1 | if replay {2 << 3} else {0});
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
impl<R: Ram> Hardware for Mmu<'_, R> {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        let mut value = [0]; self.read_entries(at, &mut value)?; Ok(value[0])
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> { self.write_entries(at, &[value]) }
    fn read_entries(&mut self, at: Location, values: &mut [u64]) -> Result<(), Error> {
        self.extent(at, values.len())?;
        if at.tier == Tier::Ram { self.ram.read(at.address, values) }
        else { self.window_read(at.address, values); Ok(()) }
    }
    fn write_entries(&mut self, at: Location, values: &[u64]) -> Result<(), Error> {
        self.extent(at, values.len())?;
        if at.tier == Tier::Ram { self.ram.write(at.address, values) }
        else { self.window_write(at.address, values); Ok(()) }
    }
    fn zero_table(&mut self, at: Location) -> Result<(), Error> { self.write_entries(at, &[0;512]) }
    fn flush(&mut self) -> Result<(), Error> {
        self.ram.flush()?;
        fence(Ordering::SeqCst); self.get(WINDOW); Ok(())
    }
    fn invalidate(&mut self, root: Location) -> Result<u64, Error> { self.invalidate_request(root, false) }
    fn completed(&mut self, ticket: &u64) -> Result<bool, Error> {
        if *ticket == 0 || *ticket > self.next { return Err(Error::Stale); }
        if *ticket <= self.completed { return Ok(true); }
        if self.get(INVALIDATE) & TRIGGER != 0 { return Ok(false); }
        fence(Ordering::Acquire); self.completed = self.next; Ok(true)
    }
}
