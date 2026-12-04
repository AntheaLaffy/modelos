// SPDX-License-Identifier: MIT
//! Owner backing in free BAR intervals; inherited translations stay untouched.
use super::*;
use alloc::vec::Vec;

struct Segment {
    physical: u64,
    bar: Range,
}
/// BAR translations and their backing tables stay with the GPU until reset.
/// This says nothing about PCI peer routing or GPU consumer cache visibility.
pub struct Window {
    vram: Range,
    segments: Vec<Segment>,
}
impl Window {
    pub fn vram_bytes(&self) -> u64 {
        self.vram.bytes
    }
    /// A peer transfer must fit one contiguous BAR interval. Page-sized PRPs
    /// cannot straddle these 2 MiB boundaries. `base` is the qualified bus base
    /// in that device's DMA domain, independently of the CPU BAR address.
    pub fn bus(&self, base: u64, physical: u64, bytes: u64) -> Result<u64, Error> {
        let segment = self
            .segments
            .iter()
            .find(|s| physical >= s.physical && physical - s.physical < s.bar.bytes)
            .ok_or(Error::Missing)?;
        let offset = physical - segment.physical;
        if bytes > segment.bar.bytes - offset {
            return Err(Error::Invalid);
        }
        Ok(base + segment.bar.address + offset)
    }
    /// Contiguous peer slice before the next retained BAR gap.
    pub fn max_bytes(&self, physical: u64, bytes: u64) -> u64 {
        self.segments.iter().find(|s| physical >= s.physical && physical - s.physical < s.bar.bytes)
            .map_or(0, |s| bytes.min(s.bar.bytes - (physical - s.physical)))
    }
    /// Aligned code stores through Space's retained WC mapping; drain before GPU use.
    pub(crate) unsafe fn write(&self, cpu: *mut u8, mut physical: u64, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let segment = self
                .segments
                .iter()
                .find(|s| physical >= s.physical && physical - s.physical < s.bar.bytes)
                .unwrap();
            let offset = physical - segment.physical;
            let n = bytes.len().min((segment.bar.bytes - offset) as usize);
            let target = cpu.add((segment.bar.address + offset) as usize);
            let (words, tail) = bytes[..n].as_chunks::<8>();
            for (i, word) in words.iter().enumerate() {
                target.add(i * 8).cast::<u64>().write_volatile(u64::from_le_bytes(*word));
            }
            for i in n - tail.len()..n {
                core::ptr::write_volatile(target.add(i), bytes[i]);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            // Drain posted PCI writes before a GPU can fetch the code.
            core::ptr::read_volatile(target.add(n - 1));
            physical += n as u64;
            bytes = &bytes[n..];
        }
    }
}
#[must_use = "Keep partial BAR mappings and table owners through reset"]
pub struct PendingWindow<F> {
    window: Window,
    next: usize,
    mapped: bool,
    fence: Option<F>,
    checked: u64,
    tier: Tier,
}
impl<const T: usize> PageTables<T> {
    /// Discover free whole 2 MiB slots from the actual BAR PDB. Even an empty
    /// inherited small-leaf directory stays reserved. Preflight the complete
    /// owner extent before writing any PTE; no heap growth in Memory borrows.
    /// # Safety
    /// This is the actual retained BAR VER3 root, not the compute root. The
    /// GPU owner serializes BAR allocation and retains the producer's mappings;
    /// no independent allocator may claim these free intervals before reset.
    pub unsafe fn prepare_bar<H: Hardware>(
        &self,
        hw: &mut H,
        tier: Tier,
        vram: Range,
    ) -> Result<PendingWindow<H::Fence>, Error> {
        let vram_end = vram.end()?;
        let bar_end = self.managed.end()?;
        if (vram.address | vram.bytes | self.managed.address | self.managed.bytes) & (LARGE - 1)
            != 0
        {
            return Err(Error::Invalid);
        }
        let mut occupied = Vec::new();
        self.inherited_ranges(hw, &[], |range| {
            occupied.push(range);
            Ok(())
        })?;
        let mut segments = Vec::new();
        let mut va = self.managed.address;
        let mut physical = vram.address;
        for reserved in occupied.iter().copied().chain(core::iter::once(Range {
            address: bar_end,
            bytes: 0,
        })) {
            let end = reserved.address;
            let bytes = (end - va).min(vram_end - physical);
            if bytes != 0 {
                segments.push(Segment {
                    physical,
                    bar: Range { address: va, bytes },
                });
                physical += bytes;
            }
            if physical == vram_end {
                break;
            }
            va = end + reserved.bytes;
        }
        if physical != vram_end {
            return Err(Error::NoSpace);
        }
        Ok(PendingWindow {
            window: Window { vram, segments },
            next: 0,
            mapped: false,
            fence: None,
            checked: 0,
            tier,
        })
    }
}
impl<F> PendingWindow<F> {
    /// One interval's mapping, MMU completion or bounded PTE readback per pass.
    /// Only complete readback exposes the CPU/peer address translation.
    pub fn finish<const O: usize, const R: usize, const T: usize, H: Hardware<Fence = F>>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Window, (Error, Self)> {
        let result = (|| {
            let segment = &self.window.segments[self.next];
            if !self.mapped {
                self.fence = tables.map_backing(
                    memory,
                    hw,
                    at(self.tier, segment.physical),
                    segment.bar.bytes,
                    segment.bar.address,
                    LARGE,
                )?;
                self.mapped = true;
                return Err(Error::Busy);
            }
            if self.fence.is_none() {
                self.fence = Some(hw.invalidate(tables.root)?);
            }
            if !hw.completed(self.fence.as_ref().unwrap())? {
                return Err(Error::Busy);
            }
            let va = segment.bar.address + self.checked;
            let count = leaf_count(va, segment.bar.bytes - self.checked, LARGE);
            let slot = tables
                .slot(memory, hw, va, None, LARGE)?
                .ok_or(Error::Uncertain)?;
            let mut words = [0; 512];
            hw.read_entries(slot, &mut words[..count * 2])?;
            for i in 0..count {
                if words[i * 2]
                    != pte(at(
                        self.tier,
                        segment.physical + self.checked + i as u64 * LARGE,
                    ))
                    || words[i * 2 + 1] != 0
                {
                    return Err(Error::Uncertain);
                }
            }
            self.checked += count as u64 * LARGE;
            if self.checked == segment.bar.bytes {
                self.next += 1;
                self.checked = 0;
                self.mapped = false;
                self.fence = None;
            }
            if self.next == self.window.segments.len() {
                Ok(())
            } else {
                Err(Error::Busy)
            }
        })();
        match result {
            Ok(()) => Ok(self.window),
            Err(error) => Err((error, self)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn code_stores_cross_segments_without_touching_retained_bar_bytes() {
        let mut cpu = alloc::vec![0x55u8; 8 << 20];
        let window = Window {
            vram: Range {
                address: 2 << 20,
                bytes: 4 << 20,
            },
            segments: alloc::vec![
                Segment {
                    physical: 2 << 20,
                    bar: Range {
                        address: 2 << 20,
                        bytes: 2 << 20
                    }
                },
                Segment {
                    physical: 4 << 20,
                    bar: Range {
                        address: 6 << 20,
                        bytes: 2 << 20
                    }
                },
            ],
        };
        unsafe {
            window.write(cpu.as_mut_ptr(), (4 << 20) - 16, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        }
        assert_eq!(&cpu[(4 << 20) - 16..4 << 20], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(&cpu[6 << 20..(6 << 20) + 3], &[17, 18, 19]);
        assert!(cpu[..2 << 20]
            .iter()
            .chain(&cpu[4 << 20..6 << 20])
            .all(|&b| b == 0x55));
    }
}

/// Observe the installed BAR instance and VER3 PDB through the shared MMU port.
pub(crate) fn root(hw: &mut (impl Hardware + crate::platform::mmio::Registers), block: u64) -> Result<Location, Error> {
    let lo = hw.read32(block)?;
    let hi = hw.read32(block + 4)?;
    if lo & 3 != 0 { return Err(Error::Busy); }
    if lo & 0x200 == 0 { return Err(Error::Invalid); }
    let tier = |value| match value & 3 { 0 => Ok(Tier::Vram), 2 | 3 => Ok(Tier::Ram), _ => Err(Error::Invalid) };
    let instance = Location { tier: tier(lo >> 10)?, address: (lo as u64 & 0xfffff000) | ((hi as u64) << 32) };
    let descriptor = hw.read(Location { address: instance.address + 0x200, ..instance })?;
    if descriptor & 0x400 != 0 { return Err(Error::Invalid); }
    Ok(Location { tier: tier(descriptor as u32)?, address: descriptor & ADDRESS })
}
