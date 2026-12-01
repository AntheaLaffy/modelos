// SPDX-License-Identifier: MIT
//! Real map/descriptor/Step ownership with emulated MMU and copy completions.
//! Host byte preservation does not qualify physical GPU state retirement.
extern crate std;
use super::*;
use crate::memory::ObjectId;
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
            ),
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
    let destination = world.map(3, 16384, Tier::Vram);
    let mirror = world.map(5, 4096, Tier::Ram);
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
    );
    let signal = MappedRange::new(&frame, layout.release, 4);
    for direction in [Direction::Save, Direction::Restore] {
        let plan = CopyPlan::new(
            &regions,
            MappedRange::new(&destination, 0, 16384),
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
        assert_eq!(words, plan.word_count());
        assert_eq!(commands[10] & 3, 2);
        assert!(commands[11..words - 6]
            .chunks_exact(11)
            .all(|copy| copy[10] & 3 == 1));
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
            MappedRange::new(&snapshot, 0, 16384),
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
            plan.descriptors(&mut copies, MappedRange::new(&signal, 0, 4), 1),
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
        let mut step = Step::new(
            id,
            &[Node {
                device: 0,
                op: Op::Gpu {
                    program: 9,
                    segment: 0,
                    bindings: id,
                },
                gated: false,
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
    let payload = MappedRange::new(&snapshot, 0, bytes + (2 << 20));
    let release = MappedRange::new(&signal, 0, 4);
    let plan = CopyPlan::new(&regions, payload, Direction::Save).unwrap();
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
}
#[test]
fn a_range_over_a_run_of_mappings_resolves_through_each_extent() {
    let mut world = World::new();
    // Two KV extents mapped back to back in VA.
    let a = world.map(6, 16 << 20, Tier::Vram);
    let b = world.map(7, 16 << 20, Tier::Vram);
    assert_eq!(b.virtual_address(), a.virtual_address() + a.bytes());
    let more = [&b];
    let kv = MappedRange::over(&a, &more, 0, 32 << 20);
    assert_eq!((kv.address(), kv.bytes()), (a.virtual_address(), 32 << 20));
    assert!(core::ptr::eq(kv.mapping(), &a));
    assert_eq!(kv.more().len(), 1);
    // A region across the extents' seam resolves through both Mappings.
    let snapshot = world.map(10, 4 << 20, Tier::Ram);
    let regions = [Region {
        address: a.virtual_address() + (15 << 20),
        bytes: 2 << 20,
        ..Default::default()
    }];
    let frame = MappedRange::new(&snapshot, 0, 2 << 20);
    let plan = CopyPlan::new(&regions, frame, Direction::Save).unwrap();
    assert_eq!((plan.payload_bytes(), plan.copy_count()), (2 << 20, 1));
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
    let mut pool = KvPool::<4>::from_backing(pool_backing).unwrap();
    assert_eq!(pool.extents().len(), 3);
    let reservation = pool
        .reserve(
            &mut world.memory,
            crate::resources::Handle {
                slot: 0,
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
    let kv = MappedRange::over(&a, &more, 0, 32 << 20);
    assert_eq!((kv.address(), kv.bytes()), (a.virtual_address(), 32 << 20));
    assert!(core::ptr::eq(kv.mapping(), &a));
    assert_eq!(kv.more().len(), 1);
    // A region across the extents' seam resolves through both Mappings.
    let snapshot = world.map(10, 4 << 20, Tier::Ram);
    let regions = [Region {
        address: a.virtual_address() + (15 << 20),
        bytes: 2 << 20,
        ..Default::default()
    }];
    let frame = MappedRange::new(&snapshot, 0, 2 << 20);
    let plan = CopyPlan::new(&regions, frame, Direction::Save).unwrap();
    assert_eq!((plan.payload_bytes(), plan.copy_count()), (2 << 20, 1));
    let release_map = world.map(11, 4096, Tier::Ram);
    let release = MappedRange::new(&release_map, 0, 4);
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

}

#[test]
fn subrange_crosses_retained_contiguous_extents_and_rejects_sparse_holes() {
    let mut world = World::new();
    let start = 4 << 30;
    let first = world.map_at(start, 4096, Tier::Ram);
    let second = world.map_at(start + 4096, 4096, Tier::Ram);
    let far = world.map_at(start + 12288, 4096, Tier::Ram);
    let more = [&second];
    let full = MappedRange::over(&first, &more, 0, 8192);
    let cross = full.sub(4088, 16).unwrap();
    assert_eq!(cross.address(), start + 4088);
    let tail = full.sub(4096, 16).unwrap();
    assert!(core::ptr::eq(tail.mapping(), &second));

    let sparse_more = [&far];
    let sparse = MappedRange::over(&first, &sparse_more, 0, 16384);
    assert_eq!(sparse.sub(4096, 16).err(), Some(Error::Bounds));
    assert_eq!(sparse.sub(4088, 16).err(), Some(Error::Bounds));
    assert!(core::ptr::eq(sparse.sub(12288, 16).unwrap().mapping(), &far));
}
#[test]
fn kv_view_keeps_private_slots_over_the_original_contiguous_va() {
    use crate::{
        memory::{KvBacking, KvPool},
        Handle,
    };

    let mut world = World::new();
    let backing =
        KvBacking::reserve_split(&mut world.memory, &[Tier::Ram; 2], &[8192; 2], 4096, 32, 4)
            .unwrap();
    let base = 4 << 30;
    let first = world.map_object_at(base, backing.extents()[0].id);
    let second = world.map_object_at(base + 8192, backing.extents()[1].id);
    let alias = base + (2 << 20);
    let quiet = unsafe { Quiescent::after_work_fence() };
    let shifted_first = world
        .tables
        .map_part(&mut world.memory, &mut world.hw, first.object(), 4096, 4096, alias, &quiet)
        .unwrap()
        .finish(&mut world.tables, &mut world.hw)
        .ok()
        .unwrap();
    let shifted_second = world
        .tables
        .map_part(
            &mut world.memory,
            &mut world.hw,
            second.object(),
            4096,
            4096,
            alias + 4096,
            &quiet,
        )
        .unwrap()
        .finish(&mut world.tables, &mut world.hw)
        .ok()
        .unwrap();
    let mut pool = KvPool::<8>::from_backing(backing).unwrap();
    let handle = Handle {
        slot: 0,
    };
    let lease = pool.reserve(&mut world.memory, handle, crate::memory::state::KvDemand::new(1, 5, 2).unwrap()).unwrap();
    let missing = MappedRange::new(&first, 0, 8192);
    assert!(matches!(lease.view(missing), Err(Error::Invalid)));
    let remaining = [&second];
    let truncated = MappedRange::over(&first, &remaining, 0, 8192 + 1);
    assert!(matches!(lease.view(truncated), Err(Error::Invalid)));
    let shifted = MappedRange::over(&first, &remaining, 4096, 8192);
    assert!(matches!(lease.view(shifted), Err(Error::Invalid)));
    let aliases = [&shifted_first, &shifted_second];
    let alias_range = MappedRange::over(&shifted_first, &aliases[1..], 0, 8192);
    assert!(matches!(lease.view(alias_range), Err(Error::Invalid)));
    assert!(matches!(lease.mapped_range(&aliases), Err(Error::Invalid)));
    let later_alias = MappedRange::over(&first, &aliases[1..], 0, alias + 8192 - base);
    assert!(matches!(lease.view(later_alias), Err(Error::Invalid)));
    let range = MappedRange::over(&first, &remaining, 0, 16384);
    let range = lease.view(range).unwrap();
    assert_eq!(range.bytes(), 16384);
    assert_eq!(range.sub(8184, 16).unwrap().mappings().count(), 2);
    assert_eq!(lease.slot(0), Ok(1));
    assert_eq!(lease.slot(6), Ok(7));

    let private = pool
        .reserve(
            &mut world.memory,
            Handle {
                slot: 1,
            },
            crate::memory::state::KvDemand::new(2, 5, 2).unwrap(),
        )
        .unwrap();
    assert!(private.slot(0).unwrap() > lease.slot(6).unwrap());
    pool.release(&mut world.memory, private).ok().unwrap();
    pool.release(&mut world.memory, lease).ok().unwrap();
    for mapping in [shifted_first, shifted_second, first, second] {
        world
            .tables
            .unmap(&mut world.memory, &mut world.hw, mapping, &quiet)
            .ok()
            .unwrap()
            .finish(&mut world.tables, &mut world.hw)
            .ok()
            .unwrap()
            .release(&mut world.memory);
    }
    pool.retire(&mut world.memory).ok().unwrap();
}

#[test]
fn kernel_recipe_patches_operand_addresses_and_rejects_bad_operands() {
    use crate::gpu::program::{KernelRecipe, ParameterPatch};
    let mut world = World::new();
    let buffer = world.map(0, 8192, Tier::Ram);
    let base = buffer.virtual_address();
    let whole = MappedRange::new(&buffer, 0, 8192);
    let patch = |operand, bytes, alignment| ParameterPatch {
        operand,
        offset: 8,
        bytes,
        addend: 0x10,
        alignment,
    };
    let recipe = |patch| KernelRecipe {
        parameters: &[0xAA; 16],
        patches: [patch],
        grid: [2, 3, 4],
        block: [32, 1, 1],
        shared: 128,
    };
    let call = recipe(patch(0, 8192, 4096))
        .bind::<32, _>(7u8, &[whole])
        .unwrap();
    assert_eq!(call.op, 7);
    assert_eq!((call.grid, call.block, call.shared), ([2, 3, 4], [32, 1, 1], 128));
    assert_eq!(call.parameters().len(), 16);
    assert_eq!(call.parameters()[..8], [0xAA; 8]);
    assert_eq!(call.parameters()[8..16], (base + 0x10).to_le_bytes());

    let bind = |patch, operands: &[MappedRange<'_>]| recipe(patch).bind::<32, _>(0u8, operands);
    assert!(matches!(
        bind(patch(1, 8, 8), &[whole]),
        Err(crate::gpu::Error::Arguments)
    ));
    let short = MappedRange::new(&buffer, 0, 4096);
    assert!(matches!(
        bind(patch(0, 8192, 8), &[short]),
        Err(crate::gpu::Error::Bounds)
    ));
    let unaligned = MappedRange::new(&buffer, 8, 4096);
    assert!(matches!(
        bind(patch(0, 8, 4096), &[unaligned]),
        Err(crate::gpu::Error::Bounds)
    ));
    assert!(matches!(
        bind(patch(0, 8, 8), &[whole]).map(|_| ()),
        Ok(())
    ));
    // The patch must land inside the frame, and so must the parameters.
    let mut late = patch(0, 8, 8);
    late.offset = 28;
    assert!(matches!(bind(late, &[whole]), Err(crate::gpu::Error::Bounds)));
    assert!(matches!(
        KernelRecipe {
            parameters: &[0; 40],
            patches: [],
            grid: [1; 3],
            block: [1; 3],
            shared: 0,
        }
        .bind::<32, _>(0u8, &[]),
        Err(crate::gpu::Error::Bounds)
    ));
}
