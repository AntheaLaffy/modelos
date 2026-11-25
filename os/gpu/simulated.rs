// SPDX-License-Identifier: MIT
//! The simulated GPU of the host tests: an MMU whose page-table words live in
//! a map instead of device memory, and the device's own page walk over those
//! words, so a test reads bytes through a mapping where the GPU would.
//!
//! One fixture for every host test that maps through `PageTables`; the space,
//! state-transfer and resident-copy tests each kept an identical copy.
extern crate std;
use crate::{
    gpu::page_tables::Hardware,
    memory::{self, Location, Tier},
};
use std::collections::BTreeMap;

/// Physical address bits of a page-table word (`page_tables::ADDRESS`).
const ADDRESS: u64 = 0x000f_ffff_ffff_f000;
const PAGE: u64 = 4096;
const LARGE: u64 = 2 << 20;

/// Page-table words by (tier, address); every invalidate completes at once.
#[derive(Default)]
pub(crate) struct Mmu {
    pub words: BTreeMap<(u32, u64), u64>,
    /// Reads fail as an uncertain MMIO read does.
    pub refuse_read: bool,
    /// Fault replays posted (`page_tables::demand::Replay`).
    pub replays: u64,
}
/// A replay of the faulted work completes at once, as an invalidate does.
impl crate::gpu::page_tables::demand::Replay for Mmu {
    fn replay(&mut self, _: Location) -> memory::Result<u64> {
        self.replays += 1;
        Ok(1)
    }
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, p: Location) -> memory::Result<u64> {
        if self.refuse_read {
            return Err(memory::Error::Uncertain);
        }
        Ok(self.word(p))
    }
    fn write(&mut self, p: Location, value: u64) -> memory::Result<()> {
        self.words.insert((p.tier as u32, p.address), value);
        Ok(())
    }
    fn flush(&mut self) -> memory::Result<()> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> memory::Result<u64> {
        Ok(1)
    }
    fn completed(&mut self, _: &u64) -> memory::Result<bool> {
        Ok(true)
    }
}
#[cfg_attr(not(feature = "kernel"), allow(dead_code))]
impl Mmu {
    fn word(&self, p: Location) -> u64 {
        *self.words.get(&(p.tier as u32, p.address)).unwrap_or(&0)
    }
    /// The device's walk from `root`: where `va` lands, or `None` when no
    /// valid PTE maps it. The same VER3 layout `PageTables` writes: four
    /// directory levels, a PD0 of 16-byte slots holding a 2 MiB PTE or the
    /// 4 KiB leaf table's pointer, then the 4 KiB PTE.
    pub fn translate(&self, root: Location, va: u64) -> Option<Location> {
        let child = |entry: u64| {
            let tier = match (entry >> 1) & 3 {
                1 => Tier::Vram,
                2 | 3 => Tier::Ram,
                _ => return None,
            };
            Some(Location {
                tier,
                address: entry & ADDRESS,
            })
        };
        let leaf = |entry: u64, page: u64| {
            (entry & 1 != 0).then(|| Location {
                tier: if (entry >> 1) & 3 == 0 {
                    Tier::Vram
                } else {
                    Tier::Ram
                },
                address: (entry & ADDRESS & !(page - 1)) + (va & (page - 1)),
            })
        };
        let mut table = root;
        for (depth, shift) in [56u32, 47, 38, 29].into_iter().enumerate() {
            let index = (va >> shift) & if depth == 0 { 1 } else { 511 };
            table = child(self.word(Location {
                address: table.address + index * 8,
                ..table
            }))?;
        }
        let slot = Location {
            address: table.address + ((va >> 21) & 255) * 16,
            ..table
        };
        let large = self.word(slot);
        if large & 1 != 0 {
            return leaf(large, LARGE);
        }
        let small = child(self.word(Location {
            address: slot.address + 8,
            ..slot
        }))?;
        leaf(
            self.word(Location {
                address: small.address + ((va >> 12) & 511) * 8,
                ..small
            }),
            PAGE,
        )
    }
    /// A device read of the page at `va` through its PTE. In a host test the
    /// RAM pool's ranges are host allocations, so a RAM physical address is
    /// the host address; VRAM has no host bytes and reads as `None`.
    /// # Safety
    /// The RAM behind a valid PTE is a live host allocation of the test.
    pub unsafe fn read_page(&self, root: Location, va: u64) -> Option<(Location, &[u64])> {
        let at = self.translate(root, va & !(PAGE - 1))?;
        if at.tier != Tier::Ram {
            return None;
        }
        let words = core::slice::from_raw_parts(at.address as *const u64, (PAGE / 8) as usize);
        Some((at, words))
    }
}
