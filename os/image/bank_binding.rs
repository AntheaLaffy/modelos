// SPDX-License-Identifier: MIT
//! The selected bank is tied to retained Object leases and actual mappings.
//! Nominal bank0 addresses are inputs, never evidence of current ownership.
use super::{Error, Result};
use crate::{
    gpu::page_tables::Mapping,
    memory::state::{transfer::MappedRange, Bank, Region},
};
pub struct BankBinding<'a> {
    bank: Bank<'a>,
    mappings: &'a [&'a Mapping],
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
    pub unsafe fn after_activation(bank: Bank<'a>, mappings: &'a [&'a Mapping]) -> Result<Self> {
        for i in 0..bank.ranges() {
            let (_, address, bytes) = bank.range(i).map_err(bank_error)?;
            retained(mappings, address, bytes)?;
        }
        Ok(Self { bank, mappings })
    }
    pub fn selected(&self) -> u32 {
        self.bank.selected()
    }
    pub fn range(&self, address: u64, bytes: u64) -> Result<MappedRange<'a>> {
        let address = self.bank.address(address, bytes).map_err(bank_error)?;
        retained_range(self.mappings, address, bytes).map_err(|error| match error {
            crate::gpu::Error::Missing => Error::Missing,
            _ => Error::Invalid,
        })
    }

    /// Covers page-map readback, running state and all draft mirrors with the
    /// same retained bank identity. Late errors leave every Region unchanged.
    pub fn project(&self, regions: &mut [Region]) -> Result<()> {
        for r in regions.iter() {
            self.range(r.address, r.bytes)?;
            if r.mirror != 0 {
                self.range(r.mirror, r.bytes)?;
            }
        }
        for r in regions {
            r.address = self.range(r.address, r.bytes)?.address();
            if r.mirror != 0 {
                r.mirror = self.range(r.mirror, r.bytes)?.address();
            }
        }
        Ok(())
    }
}

fn bank_error(error: crate::memory::BankError) -> Error {
    match error {
        crate::memory::BankError::Invalid => Error::Invalid,
        crate::memory::BankError::Missing => Error::Missing,
    }
}

/// `bytes` at `address` as one range over `mappings`: the Mapping that holds
/// the first byte and the Mappings that continue it in VA order (`retained`).
/// A copy operand across a KV's extents resolves through each extent.
pub fn retained_range<'a>(
    mappings: &'a [&'a Mapping],
    address: u64,
    bytes: u64,
) -> crate::gpu::Result<MappedRange<'a>> {
    let (mapping, more) = retained(mappings, address, bytes).map_err(|error| match error {
        Error::Missing => crate::gpu::Error::Missing,
        _ => crate::gpu::Error::Invalid,
    })?;
    MappedRange::over(mapping, more, address - mapping.virtual_address(), bytes)
}

/// The Mapping holding `address` and, when `bytes` run past its end, the
/// Mappings that continue it in VA order: a KV's extents after its first,
/// listed one after another as `Resources::mappings` lists them. Two
/// Mappings holding one address are refused rather than guessed.
fn retained<'a>(
    mappings: &'a [&'a Mapping],
    address: u64,
    bytes: u64,
) -> Result<(&'a Mapping, &'a [&'a Mapping])> {
    let holder = |at: u64| -> Result<usize> {
        let mut selected = None;
        for (i, m) in mappings.iter().enumerate() {
            if at >= m.virtual_address() && at - m.virtual_address() < m.bytes() {
                if selected.is_some() {
                    return Err(Error::Invalid);
                }
                selected = Some(i);
            }
        }
        selected.ok_or(Error::Missing)
    };
    let mapping = mappings[holder(address)?];
    let last = address.checked_add(bytes).ok_or(Error::Missing)?;
    let mut end = mapping.virtual_address() + mapping.bytes();
    if last <= end {
        return Ok((mapping, &[]));
    }
    let start = holder(end)?;
    let mut stop = start;
    while end < last {
        let next = mappings.get(stop).ok_or(Error::Missing)?;
        if next.virtual_address() != end {
            return Err(Error::Missing);
        }
        end += next.bytes();
        stop += 1;
    }
    Ok((mapping, &mappings[start..stop]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::{
            page_tables::{PageTables, Quiescent},
            simulated::Mmu,
        },
        memory::{Kind, Location, ObjectMemory, Range, Tier},
    };
    use std::vec::Vec;

    const BASE: u64 = 4 << 30;

    struct World {
        memory: ObjectMemory<128, 128>,
        tables: PageTables<128>,
        hw: Mmu,
    }
    impl World {
        fn new() -> Self {
            let mut memory = ObjectMemory::new(97);
            memory
                .add_range(Tier::Ram, Range { address: 2 << 20, bytes: 64 << 20 })
                .unwrap();
            Self {
                memory,
                tables: PageTables::new_in(
                    Location { tier: Tier::Ram, address: 0x1000 },
                    Range { address: 4 << 30, bytes: 16 << 30 },
                    Tier::Ram,
                ),
                hw: Mmu::default(),
            }
        }
        fn map(&mut self, va: u64, bytes: u64) -> Mapping {
            let id = self.memory.allocate(Kind::Tensor, Tier::Ram, bytes, 4096).unwrap();
            let quiet = unsafe { Quiescent::after_work_fence() };
            self.tables
                .map(&mut self.memory, &mut self.hw, id, va, &quiet)
                .unwrap()
                .finish(&mut self.tables, &mut self.hw)
                .ok()
                .unwrap()
        }
    }

    #[test]
    fn a_range_is_held_by_one_mapping_or_continues_through_the_next_ones() {
        let mut world = World::new();
        let first = world.map(BASE, 4096);
        let second = world.map(BASE + 4096, 4096);
        let far = world.map(BASE + 16384, 4096);
        let held = [&first, &second, &far];

        let (mapping, more) = retained(&held, BASE + 8, 64).unwrap();
        assert_eq!(mapping.virtual_address(), BASE);
        assert!(more.is_empty());
        // A range ending exactly at a Mapping's end still needs no continuation.
        assert!(retained(&held, BASE + 4032, 64).unwrap().1.is_empty());

        let (mapping, more) = retained(&held, BASE + 4000, 200).unwrap();
        assert_eq!(mapping.virtual_address(), BASE);
        assert_eq!(more.len(), 1);
        assert_eq!(more[0].virtual_address(), BASE + 4096);

        // The next extent must start where the previous one ends.
        assert_eq!(retained(&held, BASE + 8000, 12000).err(), Some(Error::Missing));
        // An address no Mapping holds, and an address range that overflows.
        assert_eq!(retained(&held, BASE + 8192, 8).err(), Some(Error::Missing));
        assert_eq!(retained(&held, BASE, u64::MAX).err(), Some(Error::Missing));
    }

    #[test]
    fn two_mappings_holding_one_address_are_refused() {
        let mut world = World::new();
        let first = world.map(BASE, 8192);
        let second = world.map(BASE + 4096, 4096);
        let held = [&first, &second];
        assert_eq!(retained(&held, BASE + 4096, 8).err(), Some(Error::Invalid));
        // Addresses only the first holds are still unambiguous.
        assert!(retained(&held, BASE, 8).is_ok());
    }

    #[test]
    fn a_retained_range_reports_its_first_byte_and_missing_or_invalid_errors() {
        let mut world = World::new();
        let first = world.map(BASE, 4096);
        let second = world.map(BASE + 4096, 4096);
        let held = [&first, &second];
        let range = retained_range(&held, BASE + 4090, 12).unwrap();
        assert_eq!(range.address(), BASE + 4090);
        assert_eq!(
            retained_range(&held, BASE + (1 << 20), 8).err(),
            Some(crate::gpu::Error::Missing)
        );
    }

    #[test]
    fn a_bank_binding_maps_the_selected_slot_and_projects_regions_all_or_nothing() {
        let mut world = World::new();
        // One canonical 4 KiB range with slot 0 at BASE and slot 1 at BASE + 8192.
        let slot0 = world.map(BASE, 4096);
        let slot1 = world.map(BASE + 8192, 4096);
        let canonical = 1u64 << 40;
        let mut rows = Vec::new();
        for word in [4096u64, canonical, BASE + 8192] {
            rows.extend_from_slice(&word.to_le_bytes());
        }
        let held = [&slot0, &slot1];
        let bank = Bank::new(&rows, 2, 1).unwrap();
        let binding = unsafe { BankBinding::after_activation(bank, &held) }.unwrap();
        assert_eq!(binding.selected(), 1);
        assert_eq!(binding.range(canonical + 16, 32).unwrap().address(), BASE + 8192 + 16);
        // Outside the bank range, and inside it but past its end.
        assert_eq!(binding.range(canonical + 4096, 1).err(), Some(Error::Missing));
        assert_eq!(binding.range(canonical + 4090, 100).err(), Some(Error::Missing));

        let mut regions = [Region { address: canonical, bytes: 64, mirror: canonical + 128, ..Default::default() }];
        binding.project(&mut regions).unwrap();
        assert_eq!((regions[0].address, regions[0].mirror), (BASE + 8192, BASE + 8192 + 128));

        // A later bad Region leaves the earlier ones untouched.
        let mut regions = [
            Region { address: canonical, bytes: 64, ..Default::default() },
            Region { address: canonical + 8192, bytes: 64, ..Default::default() },
        ];
        assert!(binding.project(&mut regions).is_err());
        assert_eq!(regions[0].address, canonical);

        // A bank range with no retained Mapping is refused at binding time.
        let only = [&slot0];
        let bank = Bank::new(&rows, 2, 1).unwrap();
        assert!(unsafe { BankBinding::after_activation(bank, &only) }.is_err());
    }
}
