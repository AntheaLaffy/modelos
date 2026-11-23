// SPDX-License-Identifier: MIT
//! Resident chunk copy planning over the activation's actual retained maps.
use super::CacheChunk;
use crate::{
    gpu::page_tables::Mapping,
    memory::{Move, ObjectId, ObjectMemory, Tier},
    Error, Result,
};

/// No alias is inferred from a CPU/physical address. The cache layout names
/// the target VA; both descriptors come from fenced GPU mappings. Borrow the
/// mappings' existing pins, rather than acquiring transient copies of them.
/// # Safety
/// Reads fenced; retain the exact maps and exclusive transfer backing until
/// the caller's Move drains. Planning neither publishes nor posts the copy.
pub(super) unsafe fn plan<const O: usize, const R: usize>(
    memory: &ObjectMemory<O, R>,
    stage: ObjectId,
    chunk: CacheChunk,
    cache_va: u64,
    mappings: &[&Mapping],
) -> Result<Move> {
    let va = cache_va.checked_add(chunk.offset).ok_or(Error::Capacity)?;
    let source = mappings
        .iter()
        .find(|m| m.object() == stage && m.object_offset() == 0 && m.bytes() >= chunk.bytes)
        .ok_or(Error::State)?;
    let target = mappings
        .iter()
        .find(|m| m.virtual_address() == va && m.bytes() >= chunk.bytes)
        .ok_or(Error::State)?;
    let from = memory.pinned(source.owner()).map_err(|_| Error::Invalid)?;
    let to = memory.pinned(target.owner()).map_err(|_| Error::Invalid)?;
    if from.location.tier != Tier::Ram || to.location.tier != Tier::Vram {
        return Err(Error::Invalid);
    }
    memory
        .copy_range(
            source.owner(),
            target.owner(),
            source.object_offset(),
            target.object_offset(),
            chunk.bytes,
        )
        .map_err(|_| Error::Invalid)
}

#[cfg(test)]
pub(super) mod tests {
    extern crate std;
    use super::*;
    use crate::{
        gpu::page_tables::{Hardware, PageTables, Quiescent},
        memory::{self, Kind, Location, Range},
    };
    use std::collections::BTreeMap;

    #[derive(Default)]
    pub(crate) struct Mmu(BTreeMap<(u32, u64), u64>);
    impl Hardware for Mmu {
        type Fence = ();
        fn read(&mut self, at: Location) -> memory::Result<u64> {
            Ok(*self.0.get(&(at.tier as u32, at.address)).unwrap_or(&0))
        }
        fn write(&mut self, at: Location, value: u64) -> memory::Result<()> {
            self.0.insert((at.tier as u32, at.address), value);
            Ok(())
        }
        fn flush(&mut self) -> memory::Result<()> {
            Ok(())
        }
        fn invalidate(&mut self, _: Location) -> memory::Result<()> {
            Ok(())
        }
        fn completed(&mut self, _: &()) -> memory::Result<bool> {
            Ok(true)
        }
    }
    #[test]
    fn resident_copy_borrows_real_mapping_pins_and_preserves_object_offsets() {
        let mut memory = ObjectMemory::<32, 64>::new(91);
        for (tier, address) in [(Tier::Ram, 0x100000), (Tier::Vram, 0x400000)] {
            memory
                .add_range(
                    tier,
                    Range {
                        address,
                        bytes: 2 << 20,
                    },
                )
                .unwrap();
        }
        let mut tables = PageTables::<16>::new(
            Location {
                tier: Tier::Vram,
                address: 0x80000,
            },
            Range {
                address: 0x4000000,
                bytes: 8 << 20,
            },
        )
        .unwrap();
        let mut mmu = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let stage = memory
            .allocate(Kind::Expert, Tier::Ram, 8192, 4096)
            .unwrap();
        let target = memory
            .allocate(Kind::Expert, Tier::Vram, 16384, 4096)
            .unwrap();
        let source = tables
            .map(&mut memory, &mut mmu, stage, 0x4000000, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut mmu)
            .ok()
            .unwrap();
        let dest = tables
            .map_part(&mut memory, &mut mmu, target, 4096, 8192, 0x4200000, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut mmu)
            .ok()
            .unwrap();
        let chunk = CacheChunk {
            first: 5,
            slots: 2,
            offset: 2 << 20,
            bytes: 5000,
        };
        let maps = [&source, &dest];
        let free = (
            memory.stats(Tier::Ram).free_bytes,
            memory.stats(Tier::Vram).free_bytes,
        );
        let count = memory.objects().count();
        let movement = unsafe { plan(&memory, stage, chunk, 0x4000000, &maps) }.unwrap();
        assert_eq!(movement.object().id, stage);
        assert_eq!(
            movement.object().location,
            memory.get(stage).unwrap().location
        );
        assert_eq!(movement.object().bytes, 5000);
        assert_eq!(
            movement.destination(),
            Location {
                tier: Tier::Vram,
                address: memory.get(target).unwrap().location.address + 4096,
            }
        );
        assert_eq!(memory.objects().count(), count);
        assert_eq!(
            (
                memory.stats(Tier::Ram).free_bytes,
                memory.stats(Tier::Vram).free_bytes
            ),
            free
        );
        for object in [stage, target] {
            assert_eq!(memory.free(object), Err(memory::Error::Busy));
        }
        // Extent/alias failures create neither extra pins nor a Move.
        assert_eq!(
            unsafe {
                plan(
                    &memory,
                    stage,
                    CacheChunk {
                        bytes: 8193,
                        ..chunk
                    },
                    0x4000000,
                    &maps,
                )
            }
            .unwrap_err(),
            Error::State
        );
        assert_eq!(
            unsafe { plan(&memory, stage, chunk, 0x4001000, &maps) }.unwrap_err(),
            Error::State
        );
        assert_eq!(
            unsafe {
                plan(
                    &memory,
                    stage,
                    CacheChunk { bytes: 0, ..chunk },
                    0x4000000,
                    &maps,
                )
            }
            .unwrap_err(),
            Error::Invalid
        );
        assert_eq!(
            unsafe { plan(&memory, stage, chunk, u64::MAX, &maps) }.unwrap_err(),
            Error::Capacity
        );
        assert_eq!(
            unsafe { plan(&memory, stage, chunk, 0x4000000, &[&dest]) }.unwrap_err(),
            Error::State
        );
        // After the caller's transfer fence, unmapping returns exactly the
        // existing pins: free succeeds, proving planning leaked no new pin.
        for mapping in [source, dest] {
            tables
                .unmap(&mut memory, &mut mmu, mapping, &quiet)
                .ok()
                .unwrap()
                .finish(&mut memory, &mut tables, &mut mmu)
                .ok()
                .unwrap();
        }
        memory.free(stage).unwrap();
        memory.free(target).unwrap();
    }
}
