// SPDX-License-Identifier: MIT
//! Per-Instance views borrow actual non-Copy, MMU-fenced Mapping owners. Image offsets
//! never become GPU addresses by adding an unchecked canonical bank alias.
use super::{Error, Result};
use super::{FileRange, NativeDirectory, Tensor};
use crate::gpu::page_tables::Mapping;
/// The owner retains this exact Object and its mapping through the
/// last Step using the binding. A Move/unmap requires ending that borrow first.
pub struct MappedPart<'a> {
    pub source: FileRange,
    pub mapping: &'a Mapping,
    /// The rest of this part, in contiguous VA order, over original owners.
    pub more: &'a [&'a Mapping],
}
#[derive(Clone, Copy, Debug)]
pub struct BoundTensor<'a> {
    pub source: Tensor<'a>,
    pub address: u64,
}
unsafe fn erase<'a>(parts: &'a [MappedPart<'a>]) -> &'static [MappedPart<'static>] {
    core::mem::transmute(parts)
}
pub struct NativeBinding<'a> {
    directory: NativeDirectory<'a>,
    /// Lifetime-erased so the model stays covariant in `'a`; `new` and
    /// `attach` take the real borrow and every read gives it back.
    parts: core::cell::Cell<&'static [MappedPart<'static>]>,
}
impl<'a> NativeBinding<'a> {
    /// The owner built `parts` from its own mappings, one per header extent,
    /// each contiguous in VA; nothing here re-checks them.
    pub fn new(directory: NativeDirectory<'a>, parts: &'a [MappedPart<'a>]) -> Self {
        Self { directory, parts: core::cell::Cell::new(unsafe { erase(parts) }) }
    }
    /// A graph Image binds the model while parsing its directory, before any
    /// bank is mapped; the owner attaches the mapped parts once, after
    /// residency, and every tensor lookup resolves through them from then on.
    ///
    /// # Safety
    /// The owner keeps these mappings through every tensor lookup, and
    /// attaches an empty slice before they retire.
    pub unsafe fn attach(&self, parts: &'a [MappedPart<'a>]) {
        self.parts.set(erase(parts));
    }
    fn parts(&self) -> &'a [MappedPart<'a>] {
        unsafe { core::mem::transmute(self.parts.get()) }
    }
    pub fn directory(&self) -> &NativeDirectory<'a> {
        &self.directory
    }
    pub fn mappings(&self) -> impl Iterator<Item = &'a Mapping> + '_ {
        self.parts()
            .iter()
            .flat_map(|p| core::iter::once(p.mapping).chain(p.more.iter().copied()))
    }
    pub fn tensor_named(&self, name: &[u8]) -> Result<BoundTensor<'a>> {
        let source = self.directory.tensor_named(name)?;
        let part = self.part(source)?;
        Ok(BoundTensor {
            source,
            address: part.mapping.virtual_address() + (source.offset - part.source.offset),
        })
    }
    pub fn mapped_named(
        &self,
        name: &[u8],
    ) -> Result<crate::memory::state::transfer::MappedRange<'a>> {
        let tensor = self.directory.tensor_named(name)?;
        let part = self.part(tensor)?;
        Ok(crate::memory::state::transfer::MappedRange::over(
            part.mapping,
            part.more,
            tensor.offset - part.source.offset,
            tensor.bytes,
        ))
    }
    /// The part whose header extent holds the whole tensor.
    fn part(&self, tensor: Tensor<'a>) -> Result<&'a MappedPart<'a>> {
        let end = tensor.offset + tensor.bytes;
        self.parts()
            .iter()
            .find(|part| {
                part.source.offset <= tensor.offset && end <= part.source.offset + part.source.bytes
            })
            .ok_or(Error::Invalid)
    }
}

/// Exact Tensor aliases in Image order, borrowed from the residency owner.
/// A zero Image address is a declaration; the Mapping supplies its real VA.
#[derive(Clone, Copy)]
pub struct TensorBinding<'a> {
    tensors: super::Tensors<'a>,
    mappings: &'a [&'a Mapping],
}
impl<'a> TensorBinding<'a> {
    /// # Safety
    /// These are this exact class's assigned aliases in directory order,
    /// after their MMU fences. Retain mappings, reference slice and Objects
    /// through all readers; payload readiness belongs to the activation Step.
    pub unsafe fn after_residency(
        tensors: super::Tensors<'a>,
        mappings: &'a [&'a Mapping],
    ) -> Self {
        Self { tensors, mappings }
    }
    pub fn mappings(&self) -> &'a [&'a Mapping] {
        self.mappings
    }
    pub fn tensors(&self) -> super::Tensors<'a> {
        self.tensors
    }
    pub fn range(
        &self,
        alias: u32,
        offset: u64,
        bytes: u64,
    ) -> Result<crate::memory::state::transfer::MappedRange<'a>> {
        let a = self.tensors.alias(alias)?;
        let bank = self.tensors.bank(a.bank)?;
        if offset > bank.bytes || bytes > bank.bytes - offset {
            return Err(Error::Invalid);
        }
        Ok(crate::memory::state::transfer::MappedRange::new(
            self.mappings.get(alias as usize).ok_or(Error::Missing)?,
            offset,
            bytes,
        ))
    }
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

    fn map(
        memory: &mut ObjectMemory<128, 128>,
        tables: &mut PageTables<128>,
        hw: &mut Mmu,
        va: u64,
        bytes: u64,
    ) -> Mapping {
        let id = memory.allocate(Kind::Tensor, Tier::Ram, bytes, 4096).unwrap();
        let quiet = unsafe { Quiescent::after_work_fence() };
        tables
            .map(memory, hw, id, va, &quiet)
            .unwrap()
            .finish(tables, hw)
            .ok()
            .unwrap()
    }

    /// A directory with `banks` banks of `bank_bytes`, each with one alias at
    /// its own page-aligned VA and no spans.
    fn directory(banks: u32, bank_bytes: u64) -> Vec<u8> {
        let mut v = Vec::new();
        for n in [0u64, 0, 0] {
            v.extend_from_slice(&n.to_le_bytes());
        }
        for n in [banks, 0, banks, 0, 0, 0] {
            v.extend_from_slice(&n.to_le_bytes());
        }
        for i in 0..banks {
            v.extend_from_slice(&bank_bytes.to_le_bytes());
            for n in [0u32, 0, i, 1, 0, 0] {
                v.extend_from_slice(&n.to_le_bytes());
            }
        }
        for _ in 0..banks {
            v.extend_from_slice(&0u64.to_le_bytes());
            v.extend_from_slice(&0u64.to_le_bytes());
        }
        v
    }

    #[test]
    fn a_tensor_binding_maps_each_alias_to_its_mapping() {
        let mut memory = ObjectMemory::<128, 128>::new(97);
        memory
            .add_range(Tier::Ram, Range { address: 2 << 20, bytes: 64 << 20 })
            .unwrap();
        let mut tables = PageTables::<128>::new_in(
            Location { tier: Tier::Ram, address: 0x1000 },
            Range { address: 4 << 30, bytes: 16 << 30 },
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        let first = map(&mut memory, &mut tables, &mut hw, BASE, 4096);
        let second = map(&mut memory, &mut tables, &mut hw, BASE + (1 << 20), 8192);

        let data = directory(2, 4096);
        let tensors = super::super::Tensors::parse(&data, 0).unwrap();
        assert_eq!(tensors.maps(), 2);

        let both = [&first, &second];
        let binding = unsafe { TensorBinding::after_residency(tensors, &both) };
        assert_eq!(binding.mappings().len(), 2);
        assert_eq!(binding.mappings()[1].virtual_address(), BASE + (1 << 20));

        // A range lies in the alias's own Mapping, at its address plus offset.
        let range = binding.range(1, 100, 200).unwrap();
        assert_eq!((range.address(), range.bytes()), (BASE + (1 << 20) + 100, 200));
        assert_eq!(binding.range(0, 0, 4096).unwrap().address(), BASE);
        // An alias that is not in the directory is refused.
        assert!(binding.range(2, 0, 8).is_err());
    }

    #[test]
    fn a_tensor_range_stays_inside_the_bank_even_when_the_mapping_is_larger() {
        let mut memory = ObjectMemory::<128, 128>::new(97);
        memory
            .add_range(Tier::Ram, Range { address: 2 << 20, bytes: 64 << 20 })
            .unwrap();
        let mut tables = PageTables::<128>::new_in(
            Location { tier: Tier::Ram, address: 0x1000 },
            Range { address: 4 << 30, bytes: 16 << 30 },
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        // The Mapping is 8 KiB but the bank is 4 KiB.
        let big = map(&mut memory, &mut tables, &mut hw, BASE, 8192);
        let data = directory(1, 4096);
        let tensors = super::super::Tensors::parse(&data, 0).unwrap();
        let held = [&big];
        let binding = unsafe { TensorBinding::after_residency(tensors, &held) };

        assert!(binding.range(0, 4000, 96).is_ok());
        assert!(binding.range(0, 4000, 97).is_err());
        assert!(binding.range(0, 4097, 0).is_err());
        assert!(binding.range(0, u64::MAX, 2).is_err());
        assert!(binding.range(0, 0, u64::MAX).is_err());
    }

    #[test]
    fn a_native_binding_places_each_tensor_in_the_part_holding_its_extent() {
        let mut memory = ObjectMemory::<128, 128>::new(97);
        memory
            .add_range(Tier::Ram, Range { address: 2 << 20, bytes: 64 << 20 })
            .unwrap();
        let mut tables = PageTables::<128>::new_in(
            Location { tier: Tier::Ram, address: 0x1000 },
            Range { address: 4 << 30, bytes: 16 << 30 },
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        let weights = map(&mut memory, &mut tables, &mut hw, BASE, 4096);
        let rotary = map(&mut memory, &mut tables, &mut hw, BASE + (1 << 20), 4096);

        let data = super::super::tests::directory_bytes(|_, _, _| {});
        let directory = super::super::tests::native_header().bind(&data).unwrap();
        let weights_part = MappedPart {
            source: FileRange { offset: 4096, bytes: 4096 },
            mapping: &weights,
            more: &[],
        };
        let rotary_part = MappedPart {
            source: FileRange { offset: 8192, bytes: 4096 },
            mapping: &rotary,
            more: &[],
        };

        let both = [weights_part, rotary_part];
        let binding = NativeBinding::new(directory, &both);
        assert_eq!(binding.directory().name().unwrap(), b"model");
        assert_eq!(binding.mappings().map(|m| m.virtual_address()).collect::<Vec<_>>(), [BASE, BASE + (1 << 20)]);
        // The address is the part's Mapping plus the offset within its extent.
        assert_eq!(binding.tensor_named(b"weights").unwrap().address, BASE);
        assert_eq!(binding.tensor_named(b"rope").unwrap().address, BASE + (1 << 20));
        assert!(binding.tensor_named(b"absent").is_err());
        let range = binding.mapped_named(b"rope").unwrap();
        assert_eq!((range.address(), range.bytes()), (BASE + (1 << 20), 512));
        assert!(binding.mapped_named(b"absent").is_err());

        // A tensor whose extent no part holds is not bound.
        let only_weights = [MappedPart {
            source: FileRange { offset: 4096, bytes: 4096 },
            mapping: &weights,
            more: &[],
        }];
        let partial = NativeBinding::new(directory, &only_weights);
        assert!(partial.tensor_named(b"weights").is_ok());
        assert!(partial.tensor_named(b"rope").is_err());
        assert!(partial.mapped_named(b"rope").is_err());
    }
}
