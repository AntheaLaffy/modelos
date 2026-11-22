// SPDX-License-Identifier: MIT
//! Counter attribution against actual ObjectMemory and retained PageTables maps.
extern crate std;
use modelos_core::gpu::page_tables::{Hardware, PageTables, Quiescent};
use modelos_core::gpu::{access::*, fault::Binding};
use modelos_core::memory::access::KvUsage;
use modelos_core::memory::{Kind, Location, ObjectMemory, Range, Tier};
use modelos_core::resources::{Error, Result};
use std::collections::BTreeMap;
#[derive(Default)]
struct Mmu {
    words: BTreeMap<u64, u64>,
    fence: u64,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64> {
        Ok(*self.words.get(&at.address).unwrap_or(&0))
    }
    fn write(&mut self, at: Location, value: u64) -> Result<()> {
        self.words.insert(at.address, value);
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> Result<u64> {
        self.fence += 1;
        Ok(self.fence)
    }
    fn completed(&mut self, ticket: &u64) -> Result<bool> {
        Ok(*ticket != 0 && *ticket <= self.fence)
    }
}
#[test]
fn only_the_exact_retained_kv_object_receives_a_whole_granule() {
    unsafe {
        let mut memory = ObjectMemory::<32, 32>::new(57);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    bytes: 0x1000000,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 0x200000,
                    bytes: 0x400000,
                },
            )
            .unwrap();
        let first = memory
            .allocate(Kind::KvBlock, Tier::Vram, 0x200000, 0x200000)
            .unwrap();
        let second = memory
            .allocate(Kind::KvBlock, Tier::Vram, 0x200000, 0x200000)
            .unwrap();
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<16>::new_in(
            root,
            Range {
                address: 0x40000000,
                bytes: 0x400000,
            },
            Tier::Ram,
        )
        .unwrap();
        let mut mmu = Mmu::default();
        let quiet = Quiescent::after_work_fence();
        let first_map = match tables
            .map(&mut memory, &mut mmu, first, 0x40000000, &quiet)
            .unwrap()
            .finish(&mut tables, &mut mmu)
        {
            Ok(m) => m,
            Err((e, _)) => panic!("{e:?}"),
        };
        let second_map = match tables
            .map(&mut memory, &mut mmu, second, 0x40200000, &quiet)
            .unwrap()
            .finish(&mut tables, &mut mmu)
        {
            Ok(m) => m,
            Err((e, _)) => panic!("{e:?}"),
        };
        let mappings = [&first_map, &second_map];
        let mut usage = [
            KvUsage::new(memory.get(first).unwrap()).unwrap(),
            KvUsage::new(memory.get(second).unwrap()).unwrap(),
        ];
        let binding = Binding {
            version: 1,
            channel: 9,
            instance: 0x20000,
            bytes: 4096,
            aperture: 2,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        let event = Event {
            address: 0x40210000,
            instance: 0x20000,
            instance_aperture: 2,
            aperture: 0,
            physical: false,
            count: 37,
            subregions: 5,
            bank: 1,
            tag: 3,
            engine: 0,
            peer: 0,
        };
        let hit = attribute(event, &binding, 65536, &mappings)
            .unwrap()
            .unwrap();
        assert_eq!(hit.object(), second);
        assert_eq!(hit.mapping().object(), second);
        usage[1]
            .record(
                memory.get(hit.object()).unwrap(),
                hit.count(),
                hit.subregions(),
            )
            .unwrap();
        assert_eq!(usage[0].counts().notifications, 0);
        assert_eq!(usage[1].counts().accesses, 37);
        let mut canonical = None;
        let published = modelos_core::memory::access::observe(
            &memory,
            &mut canonical,
            &second_map,
            event,
            &binding,
            65536,
            1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (
                published.object,
                published.version,
                published.epoch,
                published.counts.accesses
            ),
            (second, memory.get(second).unwrap().version, 1, 37)
        );
        assert_eq!(
            modelos_core::memory::access::observe(
                &memory,
                &mut canonical,
                &second_map,
                event,
                &binding,
                65536,
                0
            )
            .unwrap(),
            None
        );
        let foreign_memory = ObjectMemory::<32, 32>::new(58);
        assert!(modelos_core::memory::access::observe(
            &foreign_memory,
            &mut canonical,
            &second_map,
            event,
            &binding,
            65536,
            1
        )
        .is_err());
        assert_eq!(canonical.as_ref().unwrap().counts().accesses, 37);
        let mut alien = event;
        alien.instance += 4096;
        assert!(attribute(alien, &binding, 65536, &mappings)
            .unwrap()
            .is_none());
        assert_eq!(
            modelos_core::memory::access::observe(
                &memory,
                &mut canonical,
                &second_map,
                alien,
                &binding,
                65536,
                1
            )
            .unwrap(),
            None
        );
        assert_eq!(canonical.as_ref().unwrap().counts().accesses, 37);
        assert!(matches!(
            attribute(event, &binding, 0x400000, &mappings),
            Err(Error::Invalid)
        ));
        assert_eq!(usage[1].counts().accesses, 37);
        assert_eq!(
            memory.begin_move(second, Tier::Ram, 4096).err(),
            Some(Error::Busy)
        );
        assert_eq!(
            usage[0].record(
                memory.get(hit.object()).unwrap(),
                hit.count(),
                hit.subregions()
            ),
            Err(Error::Stale)
        );
        // A different Tensor can invalidate the domain's sampling interval
        // without moving or remapping this KV Object. A newly cleared epoch
        // starts fresh counts on this exact same retained Mapping/version.
        let interval = modelos_core::memory::access::observe(
            &memory,
            &mut canonical,
            &second_map,
            Event {
                count: 13,
                subregions: 2,
                ..event
            },
            &binding,
            65536,
            2,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (interval.object, interval.version),
            (published.object, published.version)
        );
        assert_eq!(
            (
                interval.epoch,
                interval.counts.notifications,
                interval.counts.accesses,
                interval.counts.subregions
            ),
            (2, 1, 13, 2)
        );
        let continued = modelos_core::memory::access::observe(
            &memory,
            &mut canonical,
            &second_map,
            Event {
                count: 7,
                subregions: 8,
                ..event
            },
            &binding,
            65536,
            2,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (
                continued.counts.notifications,
                continued.counts.accesses,
                continued.counts.subregions
            ),
            (2, 20, 10)
        );
        assert_eq!(
            published.counts.accesses, 37,
            "the previous epoch remains a read-only snapshot"
        );
        // Retire the exact original mapping, move the same KV Object and
        // remap it only after the emulated clear/drain epoch changes.
        tables
            .unmap(&mut memory, &mut mmu, second_map, &quiet)
            .ok()
            .unwrap()
            .finish(&mut memory, &mut tables, &mut mmu)
            .ok()
            .unwrap();
        let movement = memory.begin_move(second, Tier::Ram, 4096).unwrap();
        memory.commit_move(movement).ok().unwrap();
        let changed = tables
            .map(&mut memory, &mut mmu, second, 0x40200000, &quiet)
            .unwrap()
            .finish(&mut tables, &mut mmu)
            .ok()
            .unwrap();
        let next = modelos_core::memory::access::observe(
            &memory,
            &mut canonical,
            &changed,
            Event {
                count: 11,
                subregions: 2,
                ..event
            },
            &binding,
            65536,
            3,
        )
        .unwrap()
        .unwrap();
        assert_eq!(next.object, published.object);
        assert_eq!(next.version, published.version + 1);
        assert_eq!(
            (
                next.epoch,
                next.counts.notifications,
                next.counts.accesses,
                next.counts.subregions
            ),
            (3, 1, 11, 2)
        );
        assert_eq!(
            published.counts.accesses, 37,
            "the earlier read-only policy input remains a snapshot"
        );
    }
}
