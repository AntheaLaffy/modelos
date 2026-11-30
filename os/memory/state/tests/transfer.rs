// SPDX-License-Identifier: MIT
//! Real map/descriptor/Step ownership with emulated MMU and copy completions.
//! Host byte preservation does not qualify physical GPU state retirement.
extern crate std;
use super::*;
use crate::{
    engine::{Node, Step},
    gpu::{
        page_tables::{PageTables, Quiescent},
        simulated::Mmu,
    },
    memory::{Kind, Location, ObjectMemory, Range, Tier},
    resources::{Completion, Device, Op, Posted, Status, Ticket},
};
use std::{cell::Cell, vec, vec::Vec};
struct World {
    memory: ObjectMemory<128, 128>,
    tables: PageTables<128>,
    hw: Mmu,
}
impl World {
    fn new() -> Self {
        let mut memory = ObjectMemory::new(97);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 2 << 20,
                        bytes: 64 << 20,
                    },
                )
                .unwrap();
        }
        Self {
            memory,
            tables: PageTables::new_in(
                Location {
                    tier: Tier::Ram,
                    address: 0x1000,
                },
                Range {
                    address: 4 << 30,
                    bytes: 16 << 30,
                },
                Tier::Ram,
            )
            .unwrap(),
            hw: Mmu::default(),
        }
    }
    fn map(&mut self, index: u64, bytes: u64, tier: Tier) -> Mapping {
        self.map_at((4 << 30) + index * (16 << 20), bytes, tier)
    }

    fn map_at(&mut self, va: u64, bytes: u64, tier: Tier) -> Mapping {
        let id = self
            .memory
            .allocate(Kind::Tensor, tier, bytes, 4096)
            .unwrap();
        self.map_object_at(va, id)
    }

    fn map_object_at(&mut self, va: u64, id: ObjectId) -> Mapping {
        let quiet = unsafe { Quiescent::after_work_fence() };
        self.tables
            .map(&mut self.memory, &mut self.hw, id, va, &quiet)
            .unwrap()
            .finish(&mut self.tables, &mut self.hw)
            .ok()
            .unwrap()
    }
}
struct CopyFence<'a> {
    copies: &'a [DmaCopy],
    memory: &'a mut [(u64, Vec<u8>)],
    ready: &'a Cell<bool>,
    ticket: Option<Ticket>,
}
#[test]
fn command_only_frame_encodes_real_mappings_into_an_existing_destination() {
    let mut world = World::new();
    let sizes = [4096, 8192, 4096];
    let live: Vec<_> = sizes
        .into_iter()
        .enumerate()
        .map(|(i, bytes)| world.map(i as u64, bytes, Tier::Ram))
        .collect();
    let refs: Vec<_> = live.iter().collect();
    let destination = world.map(3, 16384, Tier::Vram);
    let mirror = world.map(5, 4096, Tier::Ram);
    let mut refs = refs;
    refs.push(&mirror);
    let regions = [
        Region {
            address: live[0].virtual_address(),
            bytes: 4096,
            mirror: mirror.virtual_address(),
            ..Default::default()
        },
        Region {
            address: live[1].virtual_address(),
            bytes: 8192,
            offset: 4096,
            ..Default::default()
        },
        Region {
            address: live[2].virtual_address(),
            bytes: 4096,
            offset: 12288,
            ..Default::default()
        },
    ];
    let layout = CommandLayout::for_regions(regions.len() as u32, 16384).unwrap();
    assert!(
        layout.bytes < destination.bytes(),
        "no redundant payload is charged in the command frame"
    );
    let frame = world.map(4, layout.bytes.next_multiple_of(4096), Tier::Ram);
    let push = MappedRange::new(
        &frame,
        layout.commands,
        u64::from(layout.command_capacity) * 4,
    )
    .unwrap();
    let signal = MappedRange::new(&frame, layout.release, 4).unwrap();
    assert!(!push.overlaps(signal));
    for direction in [Direction::Save, Direction::Restore] {
        let plan = CopyPlan::new(
            &regions,
            &refs,
            MappedRange::new(&destination, 0, 16384).unwrap(),
            direction,
        )
        .unwrap();
        let mut copies = (0..layout.copy_capacity)
            .map(|_| DmaCopy {
                source: 0,
                destination: 0,
                release: 0,
                value: 0,
                bytes: 0,
            })
            .collect::<Vec<_>>();
        let mut commands = vec![0; layout.command_capacity as usize];
        let words = plan.encode(&mut copies, &mut commands, signal, 7).unwrap();
        assert_eq!(plan.payload_bytes(), destination.bytes());
        assert!(words <= commands.len());
        if direction == Direction::Save {
            assert_eq!(plan.copy_count(), 3);
            for (copy, region) in copies.iter().zip(&regions) {
                assert_eq!(copy.source, region.address);
                assert_eq!(
                    copy.destination,
                    destination.virtual_address() + region.offset
                );
                assert_eq!(u64::from(copy.bytes), region.bytes);
            }
        } else {
            assert_eq!(plan.copy_count(), 4, "restore includes the declared mirror");
            assert_eq!(copies[0].source, destination.virtual_address());
            assert_eq!(copies[0].destination, live[0].virtual_address());
            assert_eq!(copies[1].destination, mirror.virtual_address());
        }
    }
}
impl Device for CopyFence<'_> {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, batch: &[crate::Work]) -> crate::Result<Posted> {
        assert!(batch.is_empty());
        self.ticket = Some(ticket);
        for copy in self.copies {
            let (base, source) = self
                .memory
                .iter()
                .find(|(base, data)| {
                    copy.source >= *base
                        && copy.source + u64::from(copy.bytes) <= *base + data.len() as u64
                })
                .unwrap();
            let at = (copy.source - base) as usize;
            let bytes = source[at..at + copy.bytes as usize].to_vec();
            let (base, destination) = self
                .memory
                .iter_mut()
                .find(|(base, data)| {
                    copy.destination >= *base
                        && copy.destination + u64::from(copy.bytes) <= *base + data.len() as u64
                })
                .unwrap();
            let at = (copy.destination - *base) as usize;
            destination[at..at + bytes.len()].copy_from_slice(&bytes);
        }
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> crate::Result<Option<Completion>> {
        Ok(if self.ready.get() {
            self.ticket.take().map(|ticket| Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            })
        } else {
            None
        })
    }
}
#[test]
fn state_save_and_restore_share_the_same_plan_and_require_the_original_step_fence() {
    let mut world = World::new();
    let sizes = [4096, 8192, 4096];
    let live: Vec<_> = sizes
        .into_iter()
        .enumerate()
        .map(|(i, n)| world.map(i as u64, n, Tier::Vram))
        .collect();
    let refs: Vec<_> = live.iter().collect();
    let snapshot = world.map(3, 16384, Tier::Ram);
    let signal = world.map(4, 4096, Tier::Ram);
    let mut offset = 0;
    let regions: Vec<_> = live
        .iter()
        .map(|m| {
            let r = Region {
                address: m.virtual_address(),
                bytes: m.bytes(),
                offset,
                ..Default::default()
            };
            offset += m.bytes();
            r
        })
        .collect();
    let mut memory = vec![
        (live[0].virtual_address(), vec![0x17; 4096]),
        (live[1].virtual_address(), vec![0x83; 8192]),
        (live[2].virtual_address(), vec![0xe9; 4096]),
        (snapshot.virtual_address(), vec![0; 16384]),
    ];
    let expected: Vec<_> = memory[..3].iter().map(|(_, data)| data.clone()).collect();
    for (direction, id) in [(Direction::Save, 19), (Direction::Restore, 31)] {
        let plan = CopyPlan::new(
            &regions,
            &refs,
            MappedRange::new(&snapshot, 0, 16384).unwrap(),
            direction,
        )
        .unwrap();
        let mut copies = (0..plan.copy_count())
            .map(|_| DmaCopy {
                source: 0,
                destination: 0,
                release: 0,
                bytes: 0,
                value: 0,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            plan.descriptors(&mut copies, MappedRange::new(&signal, 0, 4).unwrap(), 1),
            Ok(3)
        );
        let mut commands = vec![0; plan.word_count()];
        assert_eq!(dma::batch(&copies, &mut commands).unwrap(), 39);
        let ready = Cell::new(false);
        let mut device = CopyFence {
            copies: &copies,
            memory: &mut memory,
            ready: &ready,
            ticket: None,
        };
        let mut step = Step::<1>::new(
            id,
            &[Node {
                device: 0,
                op: Op::Gpu {
                    program: 9,
                    segment: 0,
                    bindings: id,
                },
                after: &[],
            }],
            &[],
        )
        .unwrap();
        step.post_ready(&mut [&mut device]).unwrap();
        assert_eq!(step.status(), Status::Running);
        assert!(
            device.poll().unwrap().is_none(),
            "accepted copy bytes alone are not a park/wake completion proof"
        );
        ready.set(true);
        step.complete(0, device.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), Status::Complete);
        drop(device);
        if direction == Direction::Save {
            for (_, data) in &mut memory[..3] {
                data.fill(0);
            }
        }
    }
    for (index, (_, actual)) in memory[..3].iter().enumerate() {
        assert_eq!(actual, &expected[index]);
    }
}
#[test]
fn the_copy_limit_splits_large_regions_before_publishing_descriptors() {
    let mut world = World::new();
    // These ranges add MMU metadata in the host fixture, with no payload allocation.
    for tier in [Tier::Ram, Tier::Vram] {
        world
            .memory
            .add_range(
                tier,
                Range {
                    address: 2 << 30,
                    bytes: 2 << 30,
                },
            )
            .unwrap();
    }
    let bytes = COPY_CHUNK_BYTES + 4096;
    let a = world.map_at(4 << 30, bytes, Tier::Vram);
    let b = world.map_at(6 << 30, 2 << 20, Tier::Vram);
    let snapshot = world.map_at(8 << 30, bytes + (2 << 20), Tier::Ram);
    let signal = world.map_at(10 << 30, 4096, Tier::Ram);
    let regions = [
        Region {
            address: a.virtual_address(),
            bytes,
            offset: 0,
            ..Default::default()
        },
        Region {
            address: b.virtual_address(),
            bytes: 2 << 20,
            offset: bytes,
            ..Default::default()
        },
    ];
    let live = [&a, &b];
    let payload = MappedRange::new(&snapshot, 0, bytes + (2 << 20)).unwrap();
    let release = MappedRange::new(&signal, 0, 4).unwrap();
    let plan = CopyPlan::new(&regions, &live, payload, Direction::Save).unwrap();
    assert_eq!(plan.copy_count(), 3);
    let mut copies = (0..3)
        .map(|_| DmaCopy {
            source: 99,
            destination: 99,
            release: 99,
            bytes: 99,
            value: 99,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        plan.descriptors(&mut copies[..2], release, 1),
        Err(Error::Bounds)
    );
    assert!(copies.iter().all(|c| c.value == 99));
    assert_eq!(
        plan.descriptors(&mut copies, MappedRange::new(&snapshot, 0, 4).unwrap(), 1),
        Err(Error::Bounds)
    );
    assert!(copies.iter().all(|c| c.value == 99));
    assert_eq!(plan.descriptors(&mut copies, release, 1), Ok(3));
    assert_eq!(
        copies.iter().map(|c| u64::from(c.bytes)).sum::<u64>(),
        bytes + (2 << 20)
    );
    assert_eq!(
        copies.iter().map(|c| c.bytes).collect::<Vec<_>>(),
        vec![COPY_CHUNK_BYTES as u32, 4096, 2 << 20]
    );
    let mut commands = vec![0; plan.word_count()];
    assert!(plan.encode(&mut copies, &mut commands, release, 1).is_ok());
    let overlapping = [Region {
        address: a.virtual_address(),
        bytes: 4096,
        ..Default::default()
    }];
    assert!(matches!(
        CopyPlan::new(
            &overlapping,
            &live,
            MappedRange::new(&a, 0, 4096).unwrap(),
            Direction::Save
        ),
        Err(Error::Invalid)
    ));
}
#[test]
fn a_range_over_a_run_of_mappings_resolves_through_each_extent() {
    let mut world = World::new();
    // Two KV extents mapped back to back in VA.
    let a = world.map(6, 16 << 20, Tier::Vram);
    let b = world.map(7, 16 << 20, Tier::Vram);
    let gap = world.map(9, 4096, Tier::Vram);
    assert_eq!(b.virtual_address(), a.virtual_address() + a.bytes());
    let more = [&b];
    let kv = MappedRange::over(&a, &more, 0, 32 << 20).unwrap();
    assert_eq!((kv.address(), kv.bytes()), (a.virtual_address(), 32 << 20));
    assert!(core::ptr::eq(kv.mapping(), &a));
    assert_eq!(kv.more().len(), 1);
    assert!(
        MappedRange::new(&a, 0, 32 << 20).is_err(),
        "one extent holds 16 MiB"
    );
    let apart = [&gap];
    assert!(matches!(
        MappedRange::over(&a, &apart, 0, 4096),
        Err(Error::Bounds)
    ));
    // A region across the extents' seam resolves through both Mappings.
    let snapshot = world.map(10, 4 << 20, Tier::Ram);
    let regions = [Region {
        address: a.virtual_address() + (15 << 20),
        bytes: 2 << 20,
        ..Default::default()
    }];
    let live = [&a, &b];
    let frame = MappedRange::new(&snapshot, 0, 2 << 20).unwrap();
    let plan = CopyPlan::new(&regions, &live, frame, Direction::Save).unwrap();
    assert_eq!((plan.payload_bytes(), plan.copy_count()), (2 << 20, 1));
    assert!(matches!(
        CopyPlan::new(&regions, &[&a], frame, Direction::Save),
        Err(Error::Missing)
    ));
    // The second extent backs the range too: a snapshot there aliases it.
    let inside = MappedRange::over(&a, &more, 16 << 20, 2 << 20).unwrap();
    assert_eq!(inside.address(), b.virtual_address());
    assert!(matches!(
        CopyPlan::new(&regions, &live, inside, Direction::Save),
        Err(Error::Invalid)
    ));
}
#[test]
fn a_kv_reservation_ranges_over_its_extents_as_live_holds_them() {
    use crate::memory::state::kv::KvPool;
    let mut world = World::new();
    // VRAM free as three 16 MiB holes: a 40 MiB pool in three extents.
    let mut held = [None; 6];
    for (slot, mib) in held.iter_mut().zip([16u64, 2, 16, 2, 16, 12]) {
        *slot = Some(
            world
                .memory
                .allocate(Kind::Tensor, Tier::Vram, mib << 20, 2 << 20)
                .unwrap(),
        );
    }
    for hole in [0, 2, 4] {
        world.memory.free(held[hole].unwrap()).unwrap();
    }
    let pool_backing = crate::memory::KvBacking::reserve(
        &mut world.memory,
        Tier::Vram,
        40 << 20,
        2 << 20,
        8192,
        1,
    )
    .unwrap();
    let mut pool = KvPool::<4>::from_backing(&world.memory, pool_backing).unwrap();
    assert_eq!(pool.extents().len(), 3);
    let reservation = pool
        .reserve(
            &mut world.memory,
            crate::resources::Handle {
                slot: 0,
                generation: 1,
            },
            crate::memory::state::KvDemand::new(1, 7, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(
        reservation.extents().collect::<Vec<_>>(),
        pool.extents().iter().map(|e| e.id).collect::<Vec<_>>()
    );
    // Mapped back to back in VA, where Space::reserve_run places them.
    let quiet = unsafe { Quiescent::after_work_fence() };
    let mut va = 4 << 30;
    let mut maps = Vec::new();
    for extent in pool.extents() {
        maps.push(
            world
                .tables
                .map(&mut world.memory, &mut world.hw, extent.id, va, &quiet)
                .unwrap()
                .finish(&mut world.tables, &mut world.hw)
                .ok()
                .unwrap(),
        );
        va += extent.bytes;
    }
    let other = world.map(8, 4096, Tier::Ram);
    // The first extent's Mapping anywhere, the others one after another.
    let live = [&maps[0], &other, &maps[1], &maps[2]];
    let kv = reservation.mapped_range(&live).unwrap();
    assert_eq!((kv.address(), kv.bytes()), (4 << 30, 40 << 20));
    let apart = [&maps[0], &maps[1], &other, &maps[2]];
    assert!(matches!(reservation.mapped_range(&apart), Err(Error::Missing)));
    let twice = [&maps[0], &maps[0], &maps[1], &maps[2]];
    assert!(matches!(reservation.mapped_range(&twice), Err(Error::Invalid)));
    let none = [&other];
    assert!(matches!(reservation.mapped_range(&none), Err(Error::Missing)));
    pool.release(&mut world.memory, reservation).ok().unwrap();
    assert_eq!(kv.more().len(), 2);
}

#[test]
fn mixed_tier_range_copy_keeps_each_extent_aperture() {
    let mut world = World::new();
    // Two KV extents mapped back to back in VA.
    let a = world.map(6, 16 << 20, Tier::Vram);
    let b = world.map(7, 16 << 20, Tier::Ram);
    let gap = world.map(9, 4096, Tier::Vram);
    assert_eq!(b.virtual_address(), a.virtual_address() + a.bytes());
    let root = Location {
        tier: Tier::Ram,
        address: 0x1000,
    };
    for mapping in [&a, &b] {
        let object = world.memory.get(mapping.object()).unwrap();
        for offset in [0, mapping.bytes() - 1] {
            assert_eq!(
                world.hw.translate(root, mapping.virtual_address() + offset),
                Some(Location {
                    tier: object.location.tier,
                    address: object.location.address + offset
                })
            );
        }
    }
    let more = [&b];
    let kv = MappedRange::over(&a, &more, 0, 32 << 20).unwrap();
    assert_eq!((kv.address(), kv.bytes()), (a.virtual_address(), 32 << 20));
    assert!(core::ptr::eq(kv.mapping(), &a));
    assert_eq!(kv.more().len(), 1);
    assert!(
        MappedRange::new(&a, 0, 32 << 20).is_err(),
        "one extent holds 16 MiB"
    );
    let apart = [&gap];
    assert!(matches!(
        MappedRange::over(&a, &apart, 0, 4096),
        Err(Error::Bounds)
    ));
    // A region across the extents' seam resolves through both Mappings.
    let snapshot = world.map(10, 4 << 20, Tier::Ram);
    let regions = [Region {
        address: a.virtual_address() + (15 << 20),
        bytes: 2 << 20,
        ..Default::default()
    }];
    let live = [&a, &b];
    let frame = MappedRange::new(&snapshot, 0, 2 << 20).unwrap();
    let plan = CopyPlan::new(&regions, &live, frame, Direction::Save).unwrap();
    assert_eq!((plan.payload_bytes(), plan.copy_count()), (2 << 20, 1));
    let release_map = world.map(11, 4096, Tier::Ram);
    let release = MappedRange::new(&release_map, 0, 4).unwrap();
    let mut descriptors = [DmaCopy {
        source: 0,
        destination: 0,
        release: 0,
        bytes: 0,
        value: 0,
    }];
    assert_eq!(plan.descriptors(&mut descriptors, release, 1).unwrap(), 1);
    assert_eq!(descriptors[0].source, regions[0].address);
    assert_eq!(
        world
            .hw
            .translate(root, descriptors[0].source)
            .unwrap()
            .tier,
        Tier::Vram
    );
    assert_eq!(
        world
            .hw
            .translate(root, descriptors[0].source + (1 << 20))
            .unwrap()
            .tier,
        Tier::Ram
    );

    assert!(matches!(
        CopyPlan::new(&regions, &[&a], frame, Direction::Save),
        Err(Error::Missing)
    ));
    // The second extent backs the range too: a snapshot there aliases it.
    let inside = MappedRange::over(&a, &more, 16 << 20, 2 << 20).unwrap();
    assert_eq!(inside.address(), b.virtual_address());
    assert!(matches!(
        CopyPlan::new(&regions, &live, inside, Direction::Save),
        Err(Error::Invalid)
    ));
}

#[test]
fn subrange_crosses_retained_contiguous_extents_and_rejects_sparse_holes() {
    let mut world = World::new();
    let start = 4 << 30;
    let first = world.map_at(start, 4096, Tier::Ram);
    let second = world.map_at(start + 4096, 4096, Tier::Ram);
    let far = world.map_at(start + 12288, 4096, Tier::Ram);
    let more = [&second];
    let full = MappedRange::over(&first, &more, 0, 8192).unwrap();
    let cross = full.sub(4088, 16).unwrap();
    assert_eq!(cross.address(), start + 4088);
    assert!(cross.is_retained_by(&[&first, &second]));
    assert!(!cross.is_retained_by(&[&first]));
    let tail = full.sub(4096, 16).unwrap();
    assert!(tail.same_bytes(MappedRange::new(&second, 0, 16).unwrap()));
    assert!(cross.overlaps(tail));
    assert!(!full.head(16).unwrap().overlaps(tail));

    let sparse_more = [&far];
    let sparse = MappedRange::sparse(&first, &sparse_more, 16384).unwrap();
    assert_eq!(sparse.sub(4096, 16).err(), Some(Error::Bounds));
    assert_eq!(sparse.sub(4088, 16).err(), Some(Error::Bounds));
    assert!(sparse
        .sub(12288, 16)
        .unwrap()
        .same_bytes(MappedRange::new(&far, 0, 16).unwrap()));
}
#[test]
fn copy_plan_rejects_a_second_mapping_starting_inside_a_piece() {
    let mut world = World::new();
    let start = 4 << 30;
    let main = world.map_at(start, 8192, Tier::Ram);
    let payload = world.map(1, 8192, Tier::Ram);
    let frame = MappedRange::new(&payload, 0, 8192).unwrap();

    // A second retained address space can hold a different Object under
    // part of the same numeric VA. Both pins are real.
    let mut other = PageTables::<8>::new_in(
        Location {
            tier: Tier::Ram,
            address: 0x2000,
        },
        Range {
            address: start,
            bytes: 16 << 20,
        },
        Tier::Ram,
    )
    .unwrap();
    let id = world
        .memory
        .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
        .unwrap();
    let quiet = unsafe { Quiescent::after_work_fence() };
    let overlap = other
        .map(&mut world.memory, &mut world.hw, id, start + 4096, &quiet)
        .unwrap()
        .finish(&mut other, &mut world.hw)
        .ok()
        .unwrap();
    let owners = [&main, &overlap];
    let mut regions = [Region {
        address: start,
        bytes: 4096,
        ..Default::default()
    }];
    assert!(CopyPlan::new(&regions, &owners, frame, Direction::Save).is_ok());
    regions[0].bytes += 1;
    assert!(matches!(
        CopyPlan::new(&regions, &owners, frame, Direction::Save),
        Err(Error::Invalid)
    ));
    let sparse = MappedRange::sparse(&main, &owners[1..], 8192).unwrap();
    regions[0].address = payload.virtual_address();
    assert!(matches!(
        CopyPlan::new(&regions, &[&payload], sparse, Direction::Restore),
        Err(Error::Invalid)
    ));
}

#[test]
fn kv_pages_keep_slots_and_pins_over_the_original_contiguous_va() {
    use crate::{
        memory::{KvBacking, KvPool},
        Handle,
    };

    let mut world = World::new();
    let backing =
        KvBacking::reserve_split(&mut world.memory, &[Tier::Ram; 2], &[4096; 2], 4096, 32, 4)
            .unwrap();
    let base = 4 << 30;
    let first = world.map_object_at(base, backing.extents()[0].id);
    let second = world.map_object_at(base + 4096, backing.extents()[1].id);
    let mut pool = KvPool::<8>::from_backing(&world.memory, backing).unwrap();
    let handle = Handle {
        slot: 0,
        generation: 1,
    };
    let lease = pool.reserve(&mut world.memory, handle, crate::memory::state::KvDemand::new(1, 5, 2).unwrap()).unwrap();
    let missing = MappedRange::new(&first, 0, 4096).unwrap();
    assert!(matches!(lease.view(missing), Err(Error::Invalid)));
    let remaining = [&second];
    let range = MappedRange::over(&first, &remaining, 0, 8192).unwrap();
    let view = lease.view(range).unwrap();
    assert_eq!(view.range().bytes(), 8192);
    assert_eq!(view.range().sub(4088, 16).unwrap().mappings().count(), 2);
    assert_eq!(lease.reserved_tokens(), 8);
    let full = view.page(0).unwrap();
    let tail = view.page(1).unwrap();
    assert_eq!(
        (full.handle(), full.first_slot(), full.tokens()),
        (handle, 1, 4)
    );
    assert_eq!(
        (tail.handle(), tail.first_slot(), tail.tokens()),
        (handle, 5, 3)
    );
    assert!(view.page(2).is_err());
    unsafe { lease.initialize_after_fence() }.unwrap();
    lease.begin_write(11, 0, 5).unwrap();
    // No transfer is posted in this fixture; the original write records
    // represent initialized data already held by this reservation.
    unsafe { lease.commit_after_fence(11, &[4, 5, 6, 7, 8], 5) }.unwrap();
    let reader_a = view.read_page(1).unwrap();
    let reader_b = view.read_page(1).unwrap();
    assert_eq!(reader_a.page().tokens(), 1);
    assert_eq!(reader_a.page().first_slot(), reader_b.page().first_slot());
    assert_eq!(reader_a.version(), lease.version());
    assert_eq!(lease.check_begin(12, 5, 1), Err(crate::memory::Error::Busy));

    let private = pool
        .reserve(
            &mut world.memory,
            Handle {
                slot: 1,
                generation: 1,
            },
            crate::memory::state::KvDemand::new(2, 5, 2).unwrap(),
        )
        .unwrap();
    assert!(private.slot(0).unwrap() > reader_a.page().first_slot());
    unsafe { private.initialize_after_fence() }.unwrap();
    assert!(private.check_begin(13, 0, 5).is_ok());
    drop(reader_a);
    assert_eq!(lease.check_begin(12, 5, 1), Err(crate::memory::Error::Busy));
    drop(reader_b);
    assert!(lease.check_begin(12, 5, 1).is_ok());
    pool.release(&mut world.memory, private).ok().unwrap();
    pool.release(&mut world.memory, lease).ok().unwrap();
    let quiet = unsafe { Quiescent::after_work_fence() };
    for mapping in [first, second] {
        world
            .tables
            .unmap(&mut world.memory, &mut world.hw, mapping, &quiet)
            .ok()
            .unwrap()
            .finish(&mut world.memory, &mut world.tables, &mut world.hw)
            .ok()
            .unwrap();
    }
    pool.retire(&mut world.memory).ok().unwrap();
}

#[test]
fn retained_writer_releases_only_after_the_exact_restore_copy_fence() {
    use crate::{
        memory::{
            state::prefix::snapshot::{RetiredTransfer, Snapshot},
            state::{
                abort, AbortState, RecoverySource, SchemaWorkspace, StateRecovery, StepWrites,
                WriteIntent, WriteKind,
            },
            KvPool,
        },
        model::program::{
            BindingSlot, LaunchOutcome, PreparedStep, StepDeviceSet, StepId,
        },
        Handle, Work,
    };

    let mut world = World::new();
    let pool_backing =
        crate::memory::KvBacking::reserve(&mut world.memory, Tier::Ram, 4096, 4096, 32, 1).unwrap();
    let mut pool = KvPool::<8>::from_backing(&world.memory, pool_backing).unwrap();
    let live = world.map_object_at(4 << 30, pool.object());
    let handle = Handle {
        slot: 0,
        generation: 2,
    };
    let lease = pool.reserve(&mut world.memory, handle, crate::memory::state::KvDemand::new(1, 4, 4).unwrap()).unwrap();
    unsafe { lease.initialize_after_fence() }.unwrap();
    let saved = lease.version();
    let pool_backing =
        crate::memory::KvBacking::reserve(&mut world.memory, Tier::Ram, 4096, 4096, 32, 1).unwrap();
    let mut append_pool = KvPool::<8>::from_backing(&world.memory, pool_backing).unwrap();
    let append_handle = Handle {
        slot: 1,
        generation: 4,
    };
    let append = append_pool
        .reserve(&mut world.memory, append_handle, crate::memory::state::KvDemand::new(2, 4, 4).unwrap())
        .unwrap();
    unsafe { append.initialize_after_fence() }.unwrap();
    let append_version = append.version();

    let frame_layout = frame_layout(SchemaWorkspace {
        records: 8,
        regions: 16,
        bytes: 16 + core::mem::size_of::<Region>() as u64,
        region_capacity: 1,
        map_capacity: 0,
        map_bytes: 0,
        payload_bytes: 4096,
    })
    .unwrap();
    let frame = world.map(1, frame_layout.bytes, Tier::Ram);
    let signal = world.map(2, 4096, Tier::Ram);
    let mut bytes = [
        (live.virtual_address(), vec![12; 4096]),
        (
            frame.virtual_address(),
            vec![0; frame_layout.bytes as usize],
        ),
    ];
    let save_ticket = Ticket { step: 3, op: 0 };
    let save = unsafe {
        Snapshot::prepare_save(
            &mut world.memory,
            frame.object(),
            live.object(),
            saved,
            saved,
            &[1],
            frame_layout,
            &mut bytes[1].1,
            save_ticket,
        )
    }
    .unwrap();
    let payload = MappedRange::new(&frame, frame_layout.payload, 4096).unwrap();
    let regions = [Region {
        address: live.virtual_address(),
        bytes: 4096,
        ..Region::default()
    }];
    let mappings = [&live];
    let release = MappedRange::new(&signal, 0, 4).unwrap();
    let node = Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    };
    let ready = Cell::new(true);
    let mut descriptors = [DmaCopy {
        source: 0,
        destination: 0,
        bytes: 0,
        release: 0,
        value: 0,
    }];
    let save_plan = CopyPlan::new(&regions, &mappings, payload, Direction::Save).unwrap();
    save_plan.descriptors(&mut descriptors, release, 1).unwrap();
    let mut save_queue = CopyFence {
        copies: &descriptors,
        memory: &mut bytes,
        ready: &ready,
        ticket: None,
    };
    save_queue.post(save_ticket, &node.op, &[]).unwrap();
    let copied = save_queue.poll().unwrap().unwrap();
    let RetiredTransfer::Copied(snapshot) = save
        .finish(&mut world.memory, copied, saved, Some(saved))
        .ok()
        .unwrap()
    else {
        panic!("the original copy must retire successfully");
    };
    bytes[0].1.fill(99);

    struct WriterQueue(Option<Ticket>);
    impl Device for WriterQueue {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> crate::Result<Posted> {
            self.0 = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> crate::Result<Option<Completion>> {
            Ok(self.0.take().map(|ticket| Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            }))
        }
    }

    let output = [
        core::cell::UnsafeCell::new(-1),
        core::cell::UnsafeCell::new(23),
    ];
    let failed_id = StepId::reserve_after(0).unwrap();
    let failed_serial = failed_id.get();
    let batch = [
        Work {
            handle,
            request: 1,
            position: 0,
            token: 17,
            count: 1,
        },
        Work {
            handle: append_handle,
            request: 2,
            position: 0,
            token: 18,
            count: 1,
        },
    ];
    let intents = [
        WriteIntent {
            work: batch[0],
            lease: &lease,
            tokens: &[17],
            kind: WriteKind::InPlace,
        },
        WriteIntent {
            work: batch[1],
            lease: &append,
            tokens: &[18],
            kind: WriteKind::Private,
        },
    ];
    let mut writes = StepWrites::begin(&failed_id, &intents).unwrap();
    let slot = BindingSlot::new(1, 0, 1).unwrap();
    let prepared = unsafe {
        PreparedStep::<_, 1>::new(
            failed_id,
            slot,
            &[node],
            &batch,
            (),
            Some(&output),
        )
    }
    .unwrap();
    let mut writer = WriterQueue(None);
    let set = StepDeviceSet::new().unwrap();
    let mut devices: [&mut dyn Device; 1] = [&mut writer];
    let LaunchOutcome::Accepted(mut flight) = (unsafe { prepared.launch(&set, &mut devices) })
    else {
        panic!("the writer must be accepted");
    };
    let Some(Ok(done)) = unsafe { flight.poll(&set, &mut devices) }.unwrap() else {
        panic!("both rows have fenced");
    };
    assert_eq!(done.token(0), None);
    assert_eq!(done.token(1), Some(23));
    let failed = done.reject(crate::Error::Invalid);
    assert!(failed.was_accepted());
    assert_eq!(failed.status(), Status::Failed(crate::Error::Invalid));
    assert_eq!(abort(&failed, &mut writes), Ok(AbortState::RetainedUnknown));
    flight.retire().ok().unwrap();
    assert_eq!(lease.writer(), Some(failed_serial));
    assert_eq!(append.writer(), None);
    assert_eq!(append.version(), append_version);
    let append_step = StepId::reserve_after(0).unwrap();
    let mut append_retry = StepWrites::begin(&append_step, &intents[1..]).unwrap();

    let restore_plan = CopyPlan::new(&regions, &mappings, payload, Direction::Restore).unwrap();
    assert!(!restore_plan.restores(snapshot.object(), frame_layout.payload + 4, 4096));
    restore_plan
        .descriptors(&mut descriptors, release, 2)
        .unwrap();
    let restore_id = StepId::reserve_after(0).unwrap();
    let wrong_direction = [RecoverySource {
        handle,
        snapshot: &snapshot,
        copies: &save_plan,
    }];
    assert!(matches!(
        unsafe { StateRecovery::prepare(&restore_id, &writes, &wrong_direction) },
        Err(crate::memory::Error::Stale)
    ));
    let sources = [RecoverySource {
        handle,
        snapshot: &snapshot,
        copies: &restore_plan,
    }];
    let recovery = unsafe { StateRecovery::prepare(&restore_id, &writes, &sources) }.unwrap();
    let prepared = unsafe {
        PreparedStep::<_, 1>::new(
            restore_id,
            slot,
            &[node],
            &[],
            &restore_plan,
            None,
        )
    }
    .unwrap();
    ready.set(false);
    let mut copy = CopyFence {
        copies: &descriptors,
        memory: &mut bytes,
        ready: &ready,
        ticket: None,
    };
    let set = StepDeviceSet::new().unwrap();
    let mut devices: [&mut dyn Device; 1] = [&mut copy];
    let LaunchOutcome::Accepted(mut flight) = (unsafe { prepared.launch(&set, &mut devices) })
    else {
        panic!("the original state copy should be accepted");
    };
    assert!(matches!(
        unsafe { flight.poll(&set, &mut devices) }.unwrap(),
        None
    ));
    assert_eq!(lease.writer(), Some(failed_serial));
    ready.set(true);
    let Some(Ok(done)) = unsafe { flight.poll(&set, &mut devices) }.unwrap() else {
        panic!("the exact restore copy fenced");
    };
    let Err((crate::memory::Error::Stale, recovery)) = recovery.finish(&done, &mut append_retry)
    else {
        panic!("the restore fence belongs to the original in-place writer");
    };
    assert_eq!(lease.writer(), Some(failed_serial));
    assert_eq!(append.writer(), Some(append_step.get()));
    assert!(matches!(
        recovery.finish(&done, &mut writes),
        Ok(AbortState::Restored)
    ));
    flight.retire().ok().unwrap();
    assert_eq!(lease.version(), saved);
    assert_eq!(lease.writer(), None);
    assert_eq!(append.version(), append_version);
    assert_eq!(append.writer(), Some(append_step.get()));
    append_retry.withdraw(&append_step).unwrap();
    assert!(bytes[0].1.iter().all(|&byte| byte == 12));
}
