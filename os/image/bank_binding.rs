// SPDX-License-Identifier: MIT
//! The selected bank is tied to retained Object leases and actual mappings.
//! Nominal bank0 addresses are inputs, never evidence of current ownership.
use super::{Error, Result};
use crate::{
    gpu::page_tables::Mapping,
    memory::state::{transfer::MappedRange, Region},
};
/// Borrowed Image bank rows; selection projects addresses without mapping ownership.
#[derive(Clone, Copy)]
pub struct Bank<'a> {
    rows: &'a [u8],
    slots: u32,
    selected: u32,
    ranges: u32,
}
impl<'a> Bank<'a> {
    pub const fn identity() -> Self {
        Self {
            rows: &[],
            slots: 1,
            selected: 0,
            ranges: 0,
        }
    }
    pub fn new(rows: &'a [u8], slots: u32, selected: u32) -> Result<Self> {
        let stride = (slots as usize)
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .ok_or(Error::Invalid)?;
        if slots == 0
            || selected >= slots
            || rows.len() % stride != 0
            || rows.is_empty() && (slots != 1 || selected != 0)
        {
            return Err(Error::Invalid);
        }
        let ranges = u32::try_from(rows.len() / stride).map_err(|_| Error::Invalid)?;
        Ok(Self {
            rows,
            slots,
            selected,
            ranges,
        })
    }
    fn word(&self, row: u32, column: u32) -> u64 {
        let at = (row as usize * (self.slots as usize + 1) + column as usize) * 8;
        u64::from_le_bytes(self.rows[at..at + 8].try_into().unwrap())
    }
    pub fn ranges(&self) -> u32 {
        self.ranges
    }
    pub fn selected(&self) -> u32 {
        self.selected
    }
    /// Select an owner-assigned slot from the admitted row layout.
    pub fn select(&self, slot: u32) -> Self {
        Self {
            selected: slot,
            ..*self
        }
    }
    /// Project a recorded range index to its canonical/selected addresses and byte count.
    pub fn range(&self, index: u32) -> (u64, u64, u64) {
        (
            self.word(index, 1),
            self.word(index, self.selected + 1),
            self.word(index, 0),
        )
    }
    pub fn address(&self, address: u64) -> Result<u64> {
        if self.ranges == 0 {
            return Ok(address);
        }
        for i in 0..self.ranges {
            if let Some(offset) = address.checked_sub(self.word(i, 1)) {
                if offset < self.word(i, 0) {
                    return Ok(self.word(i, self.selected + 1) + offset);
                }
            }
        }
        Err(Error::Missing)
    }
}

pub struct BankBinding<'a> {
    bank: Bank<'a>,
    mappings: &'a [&'a Mapping],
    state: Option<MappedRange<'a>>,
}
impl<'a> BankBinding<'a> {
    /// Bind the activation's existing state assignment, whose actual mapping
    /// already pins its Object. No extra leases or mappings.
    ///
    /// # Safety
    /// The activation owner assigned these exact retained mappings to this
    /// selected bank. Their MMU fences completed and the owner keeps them
    /// and their backing, excludes relocation/reassignment and orders all
    /// state readers/writers until the same Step drains. A matching VA alone
    /// does not establish that assignment or initialize the state.
    /// `state` retains the complete state reservation, including its declared
    /// first-touch holes; the activation's fault owner stays live with it.
    pub unsafe fn after_activation(
        bank: Bank<'a>, mappings: &'a [&'a Mapping], state: Option<MappedRange<'a>>,
    ) -> Self {
        Self { bank, mappings, state }
    }
    pub fn selected(&self) -> u32 {
        self.bank.selected()
    }
    pub fn range(&self, address: u64, bytes: u64) -> Result<MappedRange<'a>> {
        let address = self.bank.address(address)?;
        if let Some(state) = self.state {
            if address >= state.address() && address - state.address() < state.bytes() {
                return Ok(state.sub(address - state.address(), bytes));
            }
        }
        retained_range(self.mappings, address, bytes).map_err(|error| match error {
            crate::gpu::Error::Missing => Error::Missing,
            _ => Error::Invalid,
        })
    }

    /// Covers page-map readback, running state and all draft mirrors with the
    /// same retained bank identity.
    pub fn project(&self, regions: &mut [Region]) -> Result<()> {
        for r in regions {
            r.address = self.bank.address(r.address)?;
            if r.mirror != 0 {
                r.mirror = self.bank.address(r.mirror)?;
            }
        }
        Ok(())
    }
}

/// The Mapping holding `address` and, when `bytes` run past its end, the
/// Mappings that continue it in VA order: a KV's extents after its first,
/// listed one after another as `Resources::mappings` lists them.
/// The owner supplies the constructed span and its contiguous retained mappings.
pub fn retained_range<'a>(
    mappings: &'a [&'a Mapping],
    address: u64,
    bytes: u64,
) -> crate::gpu::Result<MappedRange<'a>> {
    use crate::gpu::Error;
    let holder = |at: u64| {
        mappings
            .iter()
            .position(|m| at >= m.virtual_address() && at - m.virtual_address() < m.bytes())
            .ok_or(Error::Missing)
    };
    let mapping = mappings[holder(address)?];
    let last = address + bytes;
    let mut end = mapping.virtual_address() + mapping.bytes();
    let more = if last <= end {
        &[][..]
    } else {
        let start = holder(end)?;
        let mut stop = start;
        while end < last {
            end += mappings[stop].bytes();
            stop += 1;
        }
        &mappings[start..stop]
    };
    Ok(MappedRange::over(mapping, more, address - mapping.virtual_address(), bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gpu::simulated::World, memory::Tier};
    use std::vec::Vec;

    fn rows() -> std::vec::Vec<u8> {
        [
            0x10000u64, 0x10000, 0x50000, 0xb0000, 0x20000, 0x20000, 0x80000, 0x100000,
        ]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect()
    }
    #[test]
    fn parsed_rows_project_canonical_addresses_into_the_selected_bank() {
        let rows = rows();
        assert!(Bank::new(&rows, 3, 3).is_err());
        assert!(Bank::new(&rows[..63], 3, 0).is_err());
        let b = Bank::new(&rows, 3, 0).unwrap();
        assert_eq!(b.address(0x40000), Err(Error::Missing));
        assert_eq!(b.address(0x1fffc), Ok(0x1fffc));
        assert_eq!(b.select(1).address(0x1fffc), Ok(0x5fffc));
        assert_eq!(b.select(2).address(0x20010), Ok(0x100010));
        assert_eq!(Bank::identity().address(0x10000), Ok(0x10000));
        // Borrowed wire data need not be naturally aligned.
        let mut unaligned = std::vec![0];
        unaligned.extend_from_slice(&rows);
        assert!(Bank::new(&unaligned[1..], 3, 2).is_ok());
    }

    const BASE: u64 = 4 << 30;

    #[test]
    fn a_range_is_held_by_one_mapping_or_continues_through_the_next_ones() {
        let mut world = World::new();
        let first = world.map_at(BASE, 4096, Tier::Ram);
        let second = world.map_at(BASE + 4096, 4096, Tier::Ram);
        let third = world.map_at(BASE + 8192, 4096, Tier::Ram);
        let held = [&first, &second, &third];

        let range = retained_range(&held, BASE + 8, 64).unwrap();
        assert_eq!(range.mapping().virtual_address(), BASE);
        assert_eq!(range.mappings().count(), 1);
        // A range ending exactly at a Mapping's end still needs no continuation.
        assert_eq!(retained_range(&held, BASE + 4032, 64).unwrap().mappings().count(), 1);

        let range = retained_range(&held, BASE + 4000, 200).unwrap();
        assert_eq!(range.mapping().virtual_address(), BASE);
        assert_eq!(range.address(), BASE + 4000);
        assert_eq!(range.mappings().map(|m| m.virtual_address()).collect::<std::vec::Vec<_>>(), [BASE, BASE + 4096]);

        let range = retained_range(&held, BASE + 4000, 8288).unwrap();
        assert_eq!(range.mappings().map(|m| m.virtual_address()).collect::<std::vec::Vec<_>>(), [BASE, BASE + 4096, BASE + 8192]);
        assert_eq!(range.bytes(), 8288);
        assert_eq!(retained_range(&held, BASE + 12288, 8).err(), Some(crate::gpu::Error::Missing));
    }

    #[test]
    fn a_bank_binding_maps_the_selected_slot_and_projects_regions() {
        let mut world = World::new();
        // One canonical 4 KiB range with slot 0 at BASE and slot 1 at BASE + 8192.
        let slot0 = world.map_at(BASE, 4096, Tier::Ram);
        let slot1 = world.map_at(BASE + 8192, 4096, Tier::Ram);
        let canonical = 1u64 << 40;
        let mut rows = Vec::new();
        for word in [4096u64, canonical, BASE + 8192] {
            rows.extend_from_slice(&word.to_le_bytes());
        }
        let held = [&slot0, &slot1];
        let bank = Bank::new(&rows, 2, 1).unwrap();
        let binding = unsafe { BankBinding::after_activation(bank, &held, None) };
        assert_eq!(binding.selected(), 1);
        assert_eq!(binding.range(canonical + 16, 32).unwrap().address(), BASE + 8192 + 16);
        // Address lookup still reports an absent canonical range.
        assert_eq!(binding.range(canonical + 4096, 1).err(), Some(Error::Missing));

        let mut regions = [Region { address: canonical, bytes: 64, mirror: canonical + 128, ..Default::default() }];
        binding.project(&mut regions).unwrap();
        assert_eq!((regions[0].address, regions[0].mirror), (BASE + 8192, BASE + 8192 + 128));

        // A range with no retained Mapping is refused when it is requested.
        let only = [&slot0];
        let bank = Bank::new(&rows, 2, 1).unwrap();
        let binding = unsafe { BankBinding::after_activation(bank, &only, None) };
        assert_eq!(binding.range(canonical, 4096).err(), Some(Error::Missing));
        let bank = Bank::new(&rows, 2, 1).unwrap();
        let binding = unsafe { BankBinding::after_activation(bank, &only, Some(MappedRange::new(&slot0, 0, 16384))) };
        assert_eq!(binding.range(canonical + 16, 32).unwrap().address(), BASE + 8192 + 16);
    }
}
