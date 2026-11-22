// SPDX-License-Identifier: MIT
//! Real ObjectMemory/PageTables first touch, with independently controlled
//! data-ready admission, mapping MMU completion and one batch replay fence.
extern crate std;
use modelos_core::gpu::{
    fault::{Binding, Fault},
    page_tables::{demand::*, Hardware, PageTables},
};
use modelos_core::memory::{Error, Kind, Location, ObjectId, ObjectMemory, Range, Tier};
use std::collections::BTreeMap;
#[derive(Default)]
struct Mmu {
    words: BTreeMap<u64, u64>,
    next: u64,
    maps_ready: bool,
    replay_ready: bool,
    replays: usize,
    fail_replay: bool,
    fail_write: bool,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        Ok(*self.words.get(&at.address).unwrap_or(&0))
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> {
        self.words.insert(at.address, value);
        if self.fail_write {
            Err(Error::Uncertain)
        } else {
            Ok(())
        }
    }
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> Result<u64, Error> {
        self.next += 1;
        Ok(self.next)
    }
    fn completed(&mut self, ticket: &u64) -> Result<bool, Error> {
        Ok(if *ticket >= 100 {
            self.replay_ready
        } else {
            self.maps_ready
        })
    }
}
impl Replay for Mmu {
    fn replay(&mut self, _: Location) -> Result<u64, Error> {
        self.replays += 1;
        if self.fail_replay {
            Err(Error::Uncertain)
        } else {
            Ok(100)
        }
    }
}
fn memory() -> ObjectMemory<32, 32> {
    let mut memory = ObjectMemory::new(93);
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
    memory
}
fn binding() -> Binding {
    Binding {
        version: 1,
        channel: 7,
        instance: 0x90000,
        bytes: 4096,
        aperture: 2,
        roots: 1,
        owned: 1,
        reserved: 0,
    }
}
fn fault(address: u64) -> Fault {
    Fault {
        address,
        instance: 0x90000,
        instance_aperture: 2,
        info: 0xc0000082,
        ..Fault::default()
    }
}
fn tables() -> PageTables<16> {
    PageTables::new_in(
        Location {
            tier: Tier::Ram,
            address: 0x1000,
        },
        Range {
            address: 0x40000000,
            bytes: 0x400000,
        },
        Tier::Ram,
    )
    .unwrap()
}
#[test]
fn two_faults_map_without_fake_work_fence_and_share_one_actual_replay() {
    unsafe {
        let mut memory = memory();
        let mut tables = tables();
        let mut hw = Mmu::default();
        let binding = binding();
        let context = Context::inherit(
            &binding,
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
        )
        .unwrap();
        let first = memory
            .allocate(Kind::KvBlock, Tier::Vram, 0x200000, 0x200000)
            .unwrap();
        let second = memory
            .allocate(Kind::KvBlock, Tier::Vram, 0x200000, 0x200000)
            .unwrap();
        let ready = DataReady::after_data_fence(&memory, first).unwrap();
        let first = match tables.first_touch(
            &mut memory,
            &mut hw,
            context,
            fault(0x40003000),
            ready,
            0x40000000,
            Role::Kv,
        ) {
            Ok(d) => d,
            Err((e, _)) => panic!("{e:?}"),
        };
        let ready = DataReady::after_data_fence(&memory, second).unwrap();
        let second = match tables.first_touch(
            &mut memory,
            &mut hw,
            context,
            fault(0x40200000),
            ready,
            0x40200000,
            Role::Kv,
        ) {
            Ok(d) => d,
            Err((e, _)) => panic!("{e:?}"),
        };
        let mut demands = [first, second];
        let mut batch = Batch::new(&mut demands).unwrap();
        assert_eq!(batch.poll(&mut tables, &mut hw), Ok(Progress::Pending));
        assert_eq!(hw.replays, 0);
        hw.maps_ready = true;
        assert_eq!(batch.poll(&mut tables, &mut hw), Ok(Progress::Pending));
        assert_eq!(hw.replays, 0);
        assert_eq!(batch.poll(&mut tables, &mut hw), Ok(Progress::Pending));
        assert_eq!(hw.replays, 1);
        assert_eq!(batch.poll(&mut tables, &mut hw), Ok(Progress::Pending));
        hw.replay_ready = true;
        assert_eq!(batch.poll(&mut tables, &mut hw), Ok(Progress::Replayed));
        drop(batch);
        assert_eq!(hw.replays, 1);
        for demand in demands {
            let mapping = match demand.into_mapping() {
                Ok(m) => m,
                Err(_) => panic!("replay receipt missing"),
            };
            assert_eq!(memory.free(mapping.object()), Err(Error::Busy));
        }
    }
}
#[test]
fn rejected_role_or_binding_does_not_map_or_pin_and_partial_publication_is_retained() {
    unsafe {
        let mut memory = memory();
        let mut tables = tables();
        let mut hw = Mmu::default();
        let binding = binding();
        let context = Context::inherit(
            &binding,
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
        )
        .unwrap();
        let expert = memory
            .allocate(Kind::Expert, Tier::Vram, 4096, 4096)
            .unwrap();
        let ready = DataReady::after_data_fence(&memory, expert).unwrap();
        assert!(matches!(
            tables.first_touch(
                &mut memory,
                &mut hw,
                context,
                fault(0x40000000),
                ready,
                0x40000000,
                Role::Kv
            ),
            Err((Error::Invalid, _))
        ));
        assert!(hw.words.is_empty());
        memory.free(expert).unwrap();
        let kv = memory
            .allocate(Kind::KvBlock, Tier::Vram, 4096, 4096)
            .unwrap();
        let ready = DataReady::after_data_fence(&memory, kv).unwrap();
        let mut alien = fault(0x40000000);
        alien.instance += 4096;
        let ready = match tables.first_touch(
            &mut memory,
            &mut hw,
            context,
            alien,
            ready,
            0x40000000,
            Role::Kv,
        ) {
            Err((Error::Stale, r)) => r,
            _ => panic!("foreign instance admitted"),
        };
        assert!(hw.words.is_empty());
        hw.fail_write = true;
        let held = match tables.first_touch(
            &mut memory,
            &mut hw,
            context,
            fault(0x40000000),
            ready,
            0x40000000,
            Role::Kv,
        ) {
            Ok(d) => d,
            Err((e, _)) => panic!("partial owner missing {e:?}"),
        };
        assert!(held.uncertain());
        assert_eq!(memory.free(kv), Err(Error::Busy));
        assert!(held.into_mapping().is_err());
        assert!(tables.uncertain());
        assert_eq!(hw.replays, 0);
    }
}
#[test]
fn replay_post_error_retains_every_mapping_and_never_marks_original_work_complete() {
    unsafe {
        let mut memory = memory();
        let mut tables = tables();
        let mut hw = Mmu {
            maps_ready: true,
            fail_replay: true,
            ..Mmu::default()
        };
        let binding = binding();
        let context = Context::inherit(
            &binding,
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
        )
        .unwrap();
        let id = memory
            .allocate(Kind::KvBlock, Tier::Vram, 4096, 4096)
            .unwrap();
        let ready = DataReady::after_data_fence(&memory, id).unwrap();
        let demand = match tables.first_touch(
            &mut memory,
            &mut hw,
            context,
            fault(0x40000000),
            ready,
            0x40000000,
            Role::Kv,
        ) {
            Ok(d) => d,
            Err((e, _)) => panic!("{e:?}"),
        };
        let mut demands = [demand];
        let mut batch = Batch::new(&mut demands).unwrap();
        batch.poll(&mut tables, &mut hw).unwrap();
        assert_eq!(batch.poll(&mut tables, &mut hw), Err(Error::Uncertain));
        hw.fail_replay = false;
        assert_eq!(batch.poll(&mut tables, &mut hw), Err(Error::Uncertain));
        assert_eq!(hw.replays, 1);
        drop(batch);
        assert_eq!(memory.free(id), Err(Error::Busy));
        assert!(demands.into_iter().next().unwrap().into_mapping().is_err());
    }
}
