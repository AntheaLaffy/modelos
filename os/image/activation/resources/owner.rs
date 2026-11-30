// SPDX-License-Identifier: MIT
//! Original uploaded entries and private shader-local backing, prepared on
//! the SAME address broker, MMU, Channel, CAB5 and whole initialization Step.
use super::{
    body::Placed,
    code::Code,
    experts::HeldExperts,
    plan::{
        resource_plan, ActivationProgress, BudgetTable, PlanState, PrepareRequirements,
        ReadyFacts, RequirementIdentity, Requirements, ResourcePlan, RoomFacts, PREPARE_BACKINGS,
    },
    prepare,
    retirement::Allocation,
};
use crate::memory::state::transfer::MappedRange;
use crate::{
    engine::{Device, Node, Op, Status, Step},
    gpu::device::{
        channels::Taken,
        space::{Reservation, Space},
    },
    gpu::{
        self,
        dma::{self, DmaCopy},
        entry::DriverWindows,
        execution::{Flight, GpuDevice, Key, Submission},
        launch::LocalStorage,
        page_tables::Mapping,
    },
    image::modules::{upload::Uploaded, Entry, Function, Registry},
    memory::{
        self,
        state::kv::{KvBacking, KvPool, PoolSource, KV_EXTENTS},
        Ask, Kind, Tier,
    },
    model::activation::{Model, PreparationLayout},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};
// Format roles: templates, local, zero, commands, KV, owned prompt arena,
// native causal metadata source, output cells and metadata destination.
use crate::model::activation::RESOURCE_MAPS as MAPS;
type Pool = KvPool<{ objects::RANGES }>;
pub(crate) use crate::memory::state::layout::KvLayout;
#[cfg(feature = "demand-faults")]
use crate::memory::state::layout::TAIL_WORDS;
use crate::memory::state::layout::ZERO_BYTES;
mod retained;
use retained::Phase as StatePhase;
type Source = PoolSource<'static, { objects::OBJECTS }, { objects::RANGES }, { objects::RANGES }>;
/// The slot of the KV's extent `k` in VA order: slot 4 holds the first, the
/// slots after the park backup's (`MAPS`) the rest. The KV's extents map as
/// one VA range from slot 4's address (`Space::reserve_run`).
const fn kv_slot(k: usize) -> usize {
    if k == 0 {
        4
    } else {
        MAPS + k
    }
}
/// Whether `slot` holds one of the KV's extents.
const fn is_kv_slot(slot: usize) -> bool {
    slot == 4 || (slot > MAPS && slot < MAPS + KV_EXTENTS)
}
const LOCAL_EXTENTS: usize = crate::model::activation::LOCAL_EXTENTS;
const fn local_slot(k: usize) -> usize {
    if k == 0 {
        1
    } else {
        MAPS + KV_EXTENTS + k - 1
    }
}
const fn is_local_slot(slot: usize) -> bool {
    slot == 1 || (slot >= MAPS + KV_EXTENTS && slot < SLOTS)
}
/// Allocation slots: the format roles, the park backup and the KV's
/// extents after its first.
const SLOTS: usize = MAPS + KV_EXTENTS + LOCAL_EXTENTS - 1;
/// VRAM held by the distinct Objects behind `ids`, each counted once.
fn held_vram<const O: usize, const R: usize>(
    memory: &memory::ObjectMemory<O, R>,
    ids: &[memory::ObjectId],
) -> u64 {
    ids.iter()
        .enumerate()
        .filter(|&(i, id)| !ids[..i].contains(id))
        .filter_map(|(_, &id)| memory.get(id).ok())
        .filter(|object| object.location.tier == Tier::Vram)
        .fold(0u64, |sum, object| sum.saturating_add(object.bytes))
}

/// Whether `kv` exceeds what a VRAM share leaves once `others` are placed
/// (`memory::tier::share_room`: a 0 share sets no cap).
fn kv_over_room(kv: u64, others: [u64; 3], share: u64) -> bool {
    let others = others
        .iter()
        .fold(0u64, |sum, &bytes| sum.saturating_add(bytes));
    kv > crate::memory::tier::share_room(share, others)
}

/// The Objects a live activation keeps besides its KV, which a growth
/// replaces: `kept` (its code's mappings and buffers) and every Resources
/// slot but the KV's (slot 4).
fn besides_kv(
    kept: impl Iterator<Item = memory::ObjectId>,
    slots: impl Iterator<Item = Option<memory::ObjectId>>,
) -> alloc::vec::Vec<memory::ObjectId> {
    kept.chain(
        slots
            .enumerate()
            .filter_map(|(slot, id)| id.filter(|_| !is_kv_slot(slot))),
    )
    .collect()
}

#[cfg(test)]
mod pressure_tests {
    use super::*;

    #[test]
    fn grown_kv_beyond_the_share_starts_in_ram_beside_what_the_activation_keeps() {
        let mut memory = memory::ObjectMemory::<16, 32>::new(99);
        for tier in [Tier::Vram, Tier::Ram] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: ZERO_BYTES,
                        bytes: 64 << 20,
                    },
                )
                .unwrap();
        }
        let weights = memory
            .allocate(Kind::Tensor, Tier::Vram, 16 << 20, ZERO_BYTES)
            .unwrap();
        let templates = memory
            .allocate(Kind::Tensor, Tier::Ram, 2 << 20, ZERO_BYTES)
            .unwrap();
        let local = memory
            .allocate(Kind::Program, Tier::Vram, 2 << 20, ZERO_BYTES)
            .unwrap();
        let native = memory
            .allocate(Kind::Tensor, Tier::Vram, 2 << 20, ZERO_BYTES)
            .unwrap();
        let current = Resources::reserve_state(&mut memory, 8 << 20, 8192, 1, Tier::Vram).unwrap();
        assert_eq!(current.tier(), Tier::Vram);
        // Slots: templates, local, two absent, the current KV, three absent,
        // native metadata; the weights sit behind two mappings.
        let slots = [
            Some(templates),
            Some(local),
            None,
            None,
            Some(current.object()),
            None,
            None,
            None,
            Some(native),
        ];
        let kept = besides_kv([weights, weights].into_iter(), slots.into_iter());
        assert!(!kept.contains(&current.object()), "the replaced KV");
        // 16 MiB of weights once, 2 + 2 MiB local and metadata; RAM: nothing.
        let held = held_vram(&memory, &kept);
        assert_eq!(held, 20 << 20);
        // A 32 MiB share leaves 12 MiB beside them: the grown KV takes the
        // current 8 MiB's place.
        assert!(!kv_over_room(12 << 20, [held, 0, 0], 32 << 20));
        assert!(kv_over_room(16 << 20, [held, 0, 0], 32 << 20));
        assert!(!kv_over_room(1 << 40, [held, 0, 0], 0), "no share, no cap");
        let grown = Resources::reserve_state(&mut memory, 16 << 20, 16384, 1, Tier::Ram).unwrap();
        assert_eq!(grown.tier(), Tier::Ram);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 36 << 20);
    }
    #[test]
    fn kv_beyond_the_share_starts_in_ram_while_vram_is_free() {
        let mut memory = memory::ObjectMemory::<16, 32>::new(99);
        for tier in [Tier::Vram, Tier::Ram] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: ZERO_BYTES,
                        bytes: 64 << 20,
                    },
                )
                .unwrap();
        }
        let weights = memory
            .allocate(Kind::Tensor, Tier::Vram, 16 << 20, ZERO_BYTES)
            .unwrap();
        let rotary = memory
            .allocate(Kind::Tensor, Tier::Ram, 4 << 20, ZERO_BYTES)
            .unwrap();
        // One Object behind two mappings counts once; RAM counts nothing.
        assert_eq!(held_vram(&memory, &[weights, rotary, weights]), 16 << 20);
        // A 24 MiB share less 16 MiB held and 2 + 2 MiB still needed: 4 MiB.
        let others = [16 << 20, 2 << 20, 2 << 20];
        assert!(kv_over_room(8 << 20, others, 24 << 20));
        assert!(!kv_over_room(4 << 20, others, 24 << 20));
        assert!(!kv_over_room(1 << 40, others, 0), "no share, no cap");
        let kv = Resources::reserve_state(&mut memory, 8 << 20, 8192, 1, Tier::Ram).unwrap();
        assert_eq!(kv.tier(), Tier::Ram);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 48 << 20);
    }
    #[test]
    fn state_growth_uses_ram_when_the_single_device_extent_cannot_hold_it() {
        let mut memory = memory::ObjectMemory::<16, 32>::new(99);
        for (tier, bytes) in [(Tier::Vram, 8 << 20), (Tier::Ram, 32 << 20)] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: ZERO_BYTES,
                        bytes,
                    },
                )
                .unwrap();
        }
        let device = Resources::reserve_state(&mut memory, 8 << 20, 8192, 1, Tier::Vram).unwrap();
        assert_eq!(device.tier(), Tier::Vram);
        let ram = Resources::reserve_state(&mut memory, 24 << 20, 262144, 1, Tier::Vram).unwrap();
        assert_eq!(ram.tier(), Tier::Ram);
        let old_id = device.object();
        let new_id = ram.object();
        assert_eq!(memory.get(old_id).unwrap().bytes, 8 << 20);
        assert_eq!(memory.get(new_id).unwrap().bytes, 24 << 20);
        let before = (memory.stats(Tier::Vram), memory.stats(Tier::Ram));
        assert!(matches!(
            Resources::reserve_state(&mut memory, 24 << 20, 262144, 1, Tier::Vram),
            Err(memory::Error::NoSpace)
        ));
        assert_eq!((memory.stats(Tier::Vram), memory.stats(Tier::Ram)), before);
        // A reserved replacement is not an initialized pool or a live writer.
        let mut pool = Pool::from_backing(&memory, ram).ok().unwrap();
        let lease = memory.pin(new_id).unwrap();
        let reservation = pool
            .reserve(
                &mut memory,
                crate::Handle {
                    slot: 0,
                    generation: 1,
                },
                crate::memory::state::KvDemand::new(1, 262141, 3).unwrap(),
            )
            .unwrap();
        assert_eq!(reservation.capacity(), 262144);
        assert_eq!(reservation.version().valid, 0);
        let (error, mut pool) = pool.retire(&mut memory).err().unwrap();
        assert_eq!(error, memory::Error::Busy);
        pool.release(&mut memory, reservation).ok().unwrap();
        // The original MMU/lease authority still blocks freeing RAM backing.
        let (error, pool) = pool.retire(&mut memory).err().unwrap();
        assert_eq!(error, memory::Error::Busy);
        memory.try_unpin(lease).unwrap();
        pool.retire(&mut memory).ok().unwrap();
        device.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 32 << 20);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 8 << 20);
    }
    #[test]
    fn a_growth_reserved_in_ram_moves_to_the_vram_its_park_gave_back() {
        // The 27B's growth was reserved while its old KV filled VRAM and
        // stayed in RAM after the park (agentx-27b-modelos on da73fecb9).
        let mut memory = memory::ObjectMemory::<16, 32>::new(97);
        for (tier, bytes) in [(Tier::Vram, 16 << 20), (Tier::Ram, 64 << 20)] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: ZERO_BYTES,
                        bytes,
                    },
                )
                .unwrap();
        }
        let old_kv = memory
            .allocate(Kind::Tensor, Tier::Vram, 16 << 20, ZERO_BYTES)
            .unwrap();
        let held = Resources::reserve_state(&mut memory, 12 << 20, 16384, 1, Tier::Vram).unwrap();
        assert!(held
            .extents()
            .iter()
            .all(|extent| extent.location.tier == Tier::Ram));
        // While the old KV still holds VRAM, nothing moves.
        assert!(Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &held).is_none());
        // The park gives the old KV's VRAM back.
        memory.free(old_kv).unwrap();
        let fresh = Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &held).unwrap();
        assert!(fresh
            .extents()
            .iter()
            .all(|extent| extent.location.tier == Tier::Vram));
        assert_eq!(fresh.bytes(), held.bytes());
        held.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 64 << 20);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 4 << 20);
        // A KV already wholly in VRAM stays as it is.
        assert!(Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &fresh).is_none());
        fresh.retire(&mut memory).ok().unwrap();
        // VRAM that holds only part of it moves nothing.
        let held = Resources::reserve_state(&mut memory, 12 << 20, 16384, 1, Tier::Ram).unwrap();
        let part = memory
            .allocate(Kind::Tensor, Tier::Vram, 8 << 20, ZERO_BYTES)
            .unwrap();
        assert!(Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &held).is_none());
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 8 << 20);
        memory.free(part).unwrap();
        held.retire(&mut memory).ok().unwrap();
    }
    #[test]
    fn state_growth_takes_ram_pieces_when_no_extent_of_either_tier_holds_it() {
        // R14c and R14d: a 9.13 GB KV, 3.29 GB of VRAM free and 25.75 GB of
        // RAM free whose largest extent was 6.80 GB. Scaled: a 20 MiB KV,
        // 4 MiB of VRAM and RAM free as 12 and 10 MiB holes. A KV is one
        // tier, so RAM pieces hold all of it.
        let mut memory = memory::ObjectMemory::<16, 32>::new(99);
        for (tier, bytes) in [(Tier::Vram, 4 << 20), (Tier::Ram, 32 << 20)] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: ZERO_BYTES,
                        bytes,
                    },
                )
                .unwrap();
        }
        let a = memory
            .allocate(Kind::Tensor, Tier::Ram, 12 << 20, ZERO_BYTES)
            .unwrap();
        let _neighbour = memory
            .allocate(Kind::Tensor, Tier::Ram, 10 << 20, ZERO_BYTES)
            .unwrap();
        let b = memory
            .allocate(Kind::Tensor, Tier::Ram, 10 << 20, ZERO_BYTES)
            .unwrap();
        memory.free(a).unwrap();
        memory.free(b).unwrap();
        let kv = Resources::reserve_state(&mut memory, 20 << 20, 16384, 1, Tier::Vram).unwrap();
        assert_eq!(kv.tier(), Tier::Ram);
        assert_eq!(
            kv.extents()
                .iter()
                .map(|extent| (extent.location.tier, extent.bytes))
                .collect::<alloc::vec::Vec<_>>(),
            [(Tier::Ram, 12 << 20), (Tier::Ram, 8 << 20)]
        );
        assert_eq!(kv.bytes(), 20 << 20);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 4 << 20);
        // The pool over both pieces serves the whole token range.
        let mut pool = Pool::from_backing(&memory, kv).ok().unwrap();
        let reservation = pool
            .reserve(
                &mut memory,
                crate::Handle {
                    slot: 0,
                    generation: 1,
                },
                crate::memory::state::KvDemand::new(1, 16383, 1).unwrap(),
            )
            .unwrap();
        assert_eq!(reservation.capacity(), 16384);
        pool.release(&mut memory, reservation).ok().unwrap();
        pool.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 22 << 20);
    }
    #[test]
    fn resources_ram_buffers_are_admitted_before_preparation() {
        // RQ1 rate-2-fixed on d72c92482: the device check passed while RAM
        // held 26.9 MB with a 5.4 MB largest extent, and the 2 MiB-aligned
        // input arena (0x819400 bytes, 10 MiB backed) failed preparation.
        let ram = [
            Ask::from((64 << 10, 64)),
            Ask::from((40 << 10, 4096)),
            Ask::from((ZERO_BYTES, ZERO_BYTES)),
            Ask::from((8 << 10, 4096)),
            Ask::from((10 << 20, ZERO_BYTES)),
            Ask::from((0, ZERO_BYTES)),
            Ask::from((4096, 4096)),
        ];
        let mut memory = memory::ObjectMemory::<16, 32>::new(98);
        memory
            .add_range(
                Tier::Ram,
                memory::Range {
                    address: ZERO_BYTES,
                    bytes: 8 << 20,
                },
            )
            .unwrap();
        let before = memory.stats(Tier::Ram);
        assert!(
            Resources::ram_needs_room_in(&ram, &memory).unwrap(),
            "a 10 MiB input arena in 8 MiB of RAM"
        );
        assert_eq!(memory.stats(Tier::Ram), before, "a query takes nothing");
        memory
            .add_range(
                Tier::Ram,
                memory::Range {
                    address: 1 << 30,
                    bytes: 32 << 20,
                },
            )
            .unwrap();
        assert!(!Resources::ram_needs_room_in(&ram, &memory).unwrap());
        // An arena the model does not declare asks nothing.
        assert!(!Resources::ram_needs_room_in(&[Ask::from((0, ZERO_BYTES))], &memory).unwrap());
    }
    #[test]
    fn preflight_counts_ram_and_declared_device_roles_before_consuming_owners() {
        for (input, metadata, source, reserved, records) in [
            (0, 0, 0, false, 7),
            (4096, 4096, 4096, false, 10),
            (4096, 4096, 0, false, 9),
            (4096, 4096, 4096, true, 9),
            (4096, 4096, 0, true, 8),
        ] {
            let state = crate::model::StateLayout {
                kv_tokens: 256,
                kv_stride: 1,
                kv_bytes: ZERO_BYTES,
                input_bytes: input,
                metadata_bytes: metadata,
                metadata_source_bytes: source,
                page_tokens: 1,
            };
            let mut memory = memory::ObjectMemory::<16, 32>::new(98);
            for tier in [Tier::Ram, Tier::Vram] {
                memory
                    .add_range(
                        tier,
                        memory::Range {
                            address: ZERO_BYTES,
                            bytes: 64 << 20,
                        },
                    )
                    .unwrap();
            }
            let mut retained = alloc::vec::Vec::new();
            for _ in 0..16 - records + 1 {
                retained.push(
                    memory
                        .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                        .unwrap(),
                );
            }
            let before = memory.stats(Tier::Vram);
            assert_eq!(memory.occupancy().1, records - 1);
            assert!(Resources::needs_room_in(state.into(), ZERO_BYTES, reserved, &memory).unwrap());
            assert_eq!(memory.stats(Tier::Vram), before);
            assert_eq!(memory.occupancy().1, records - 1);
            memory.free(retained.pop().unwrap()).unwrap();
            assert!(
                !Resources::needs_room_in(state.into(), ZERO_BYTES, reserved, &memory).unwrap()
            );
            for id in retained {
                memory.free(id).unwrap();
            }
        }
    }

    #[test]
    fn kv_first_can_fragment_shader_local_even_when_total_and_largest_initially_fit() {
        let state = crate::model::StateLayout {
            kv_tokens: 8192,
            kv_stride: 1,
            kv_bytes: 0x48200000,
            input_bytes: 0x100f00,
            metadata_bytes: 0x1f0e0,
            metadata_source_bytes: 0x1f0e0,
            page_tokens: 1,
        };
        let (_, local) = LocalStorage::requirements(0x680, 512).unwrap();
        assert_eq!(local, 0xd0000000);
        let requests = Resources::device_bytes(state.into(), local, false).unwrap();
        let mut memory = memory::ObjectMemory::<16, 16>::new(95);
        memory
            .add_range(
                Tier::Vram,
                memory::Range {
                    address: ZERO_BYTES,
                    bytes: 8 << 30,
                },
            )
            .unwrap();
        let a = memory
            .allocate(Kind::Tensor, Tier::Vram, 4 << 30, ZERO_BYTES)
            .unwrap();
        let middle = memory
            .allocate(Kind::Tensor, Tier::Vram, 1 << 30, ZERO_BYTES)
            .unwrap();
        let c = memory
            .allocate(Kind::Tensor, Tier::Vram, 1 << 30, ZERO_BYTES)
            .unwrap();
        let tail = memory
            .allocate(Kind::Tensor, Tier::Vram, 2 << 30, ZERO_BYTES)
            .unwrap();
        memory.free(a).unwrap();
        memory.free(c).unwrap();
        let before = memory.stats(Tier::Vram);
        assert!(before.free_bytes >= requests.iter().map(|ask| ask.bytes).sum());
        assert!(before.largest_free >= local);
        assert!(
            !memory
                .needs_room_for_asks(Tier::Vram, requests.into_iter().map(Ok))
                .unwrap(),
            "shader-local uses aligned pieces after the KV consumes the large gap"
        );
        assert_eq!(memory.stats(Tier::Vram), before);
        let kv = memory
            .allocate(
                Kind::KvBlock,
                Tier::Vram,
                requests[0].bytes,
                requests[0].alignment,
            )
            .unwrap();
        assert_eq!(
            memory.allocate(Kind::Program, Tier::Vram, local, ZERO_BYTES),
            Err(memory::Error::NoSpace)
        );
        memory.free(kv).unwrap();
        memory.free(middle).unwrap();
        assert!(!memory
            .needs_room_for_asks(Tier::Vram, requests.into_iter().map(Ok))
            .unwrap());
        let mut held = [None; 3];
        for (slot, ask) in held.iter_mut().zip(requests) {
            *slot = Some(
                memory
                    .allocate(Kind::Tensor, Tier::Vram, ask.bytes, ask.alignment)
                    .unwrap(),
            );
        }
        for id in held.into_iter().flatten() {
            memory.free(id).unwrap();
        }
        memory.free(tail).unwrap();
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 8 << 30);
        let restore =
            retained::Layout::new(local, &[requests[0].bytes], requests[2].bytes).unwrap();
        assert!(
            restore.requests().eq(requests
                .into_iter()
                .map(|ask| Ok((ask.bytes, ask.alignment)))),
            "warm restore uses the same actual allocation order"
        );
    }
    #[test]
    fn a_cold_kv_counts_as_the_pieces_its_reservation_takes() {
        // 24 MiB of VRAM free as three 8 MiB holes between live neighbours;
        // the KV needs 20 MiB, local storage 2 MiB and metadata a page.
        let state = crate::model::StateLayout {
            kv_tokens: 8192,
            kv_stride: 1,
            kv_bytes: 20 << 20,
            input_bytes: 0,
            metadata_bytes: 4096,
            metadata_source_bytes: 4096,
            page_tokens: 1,
        };
        let mut memory = memory::ObjectMemory::<16, 32>::new(94);
        memory
            .add_range(
                Tier::Vram,
                memory::Range {
                    address: ZERO_BYTES,
                    bytes: 64 << 20,
                },
            )
            .unwrap();
        let mut held = [None; 6];
        for (slot, bytes) in held.iter_mut().zip([8u64, 2, 8, 2, 8, 36]) {
            *slot = Some(
                memory
                    .allocate(Kind::Tensor, Tier::Vram, bytes << 20, ZERO_BYTES)
                    .unwrap(),
            );
        }
        for hole in [0, 2, 4] {
            memory.free(held[hole].unwrap()).unwrap();
        }
        let before = memory.stats(Tier::Vram);
        assert_eq!(
            (before.free_bytes, before.largest_free),
            (24 << 20, 8 << 20)
        );
        // As one extent the KV fits nowhere; as its reservation's pieces it
        // fits, with local storage and metadata after it.
        assert!(memory
            .needs_room_for_asks(Tier::Vram, [Ok((20 << 20, ZERO_BYTES).into())])
            .unwrap());
        assert!(!Resources::needs_room_in(state.into(), ZERO_BYTES, false, &memory).unwrap());
        assert_eq!(memory.stats(Tier::Vram), before);
        // The reservation takes those pieces, and the rest still fits.
        let kv = Resources::reserve_state(&mut memory, 20 << 20, 8192, 1, Tier::Vram).unwrap();
        assert_eq!(kv.tier(), Tier::Vram);
        assert_eq!(
            kv.extents()
                .iter()
                .map(|extent| extent.bytes)
                .collect::<alloc::vec::Vec<_>>(),
            [8 << 20, 8 << 20, 4 << 20]
        );
        let local = memory
            .allocate(Kind::Program, Tier::Vram, ZERO_BYTES, ZERO_BYTES)
            .unwrap();
        let metadata = memory
            .allocate(Kind::Tensor, Tier::Vram, 4096, 4096)
            .unwrap();
        for id in [local, metadata] {
            memory.free(id).unwrap();
        }
        kv.retire(&mut memory).ok().unwrap();
        // Pieces beyond what VRAM holds still need room.
        let mut more = state;
        more.kv_bytes = 26 << 20;
        assert!(Resources::needs_room_in(more.into(), ZERO_BYTES, false, &memory).unwrap());
    }
    #[test]
    fn pre_reserved_growth_kv_is_not_charged_again_by_state_preflight() {
        let state = crate::model::StateLayout {
            kv_tokens: 8192,
            kv_stride: 1,
            kv_bytes: 0x48200000,
            input_bytes: 0,
            metadata_bytes: 0x1f0e0,
            metadata_source_bytes: 0x1f0e0,
            page_tokens: 1,
        };
        let local = 0xd0000000;
        let fresh = Resources::device_bytes(state.into(), local, false).unwrap();
        let mut memory = memory::ObjectMemory::<16, 16>::new(96);
        memory
            .add_range(
                Tier::Vram,
                memory::Range {
                    address: ZERO_BYTES,
                    bytes: 5 << 30,
                },
            )
            .unwrap();
        let reserved = memory
            .allocate(
                Kind::KvBlock,
                Tier::Vram,
                fresh[0].bytes,
                fresh[0].alignment,
            )
            .unwrap();
        assert!(memory
            .needs_room_for_asks(Tier::Vram, fresh.into_iter().map(Ok))
            .unwrap());
        let growth = Resources::device_bytes(state.into(), local, true).unwrap();
        assert_eq!(growth[0].bytes, 0);
        assert!(!memory
            .needs_room_for_asks(Tier::Vram, growth.into_iter().map(Ok))
            .unwrap());
        memory.free(reserved).unwrap();
    }
    #[test]
    fn recorded_local_wait_places_program_extents_under_one_va_and_retains_each_copy_capability() {
        use crate::gpu::{
            page_tables::{PageTables, Quiescent},
            simulated::Mmu,
        };
        use memory::{AddressReservations, Location, ObjectMemory, Range};
        let free = 0x14fede000;
        let largest = 0x6e800000;
        let local = 0xd0000000;
        let state = crate::model::StateLayout {
            kv_tokens: 32768,
            kv_stride: 1,
            kv_bytes: 0x120200000,
            input_bytes: 0x100f00,
            metadata_bytes: 0x370e0,
            metadata_source_bytes: 0x370e0,
            page_tokens: 1,
        };
        let mut memory = ObjectMemory::<128, 256>::new(196);
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: ZERO_BYTES,
                    bytes: free + 3 * ZERO_BYTES,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 1 << 30,
                    bytes: 8 << 30,
                },
            )
            .unwrap();
        let mut holes = alloc::vec::Vec::new();
        let mut neighbours = alloc::vec::Vec::new();
        for k in 0..4 {
            holes.push(
                memory
                    .allocate(
                        Kind::Tensor,
                        Tier::Vram,
                        if k == 3 { free - 3 * largest } else { largest },
                        4096,
                    )
                    .unwrap(),
            );
            if k != 3 {
                neighbours.push(
                    memory
                        .allocate(Kind::Tensor, Tier::Vram, ZERO_BYTES, 4096)
                        .unwrap(),
                );
            }
        }
        for id in holes {
            memory.free(id).unwrap();
        }
        assert_eq!(
            (
                memory.stats(Tier::Vram).free_bytes,
                memory.stats(Tier::Vram).largest_free
            ),
            (free, largest)
        );
        let requests = Resources::device_bytes(state.into(), local, true).unwrap();
        let mut former = requests;
        former[1].pieces = false;
        assert!(memory
            .needs_room_for_asks(Tier::Vram, former.into_iter().map(Ok))
            .unwrap());
        assert!(!Resources::needs_room_in(state.into(), local, true, &memory).unwrap());
        let (ids, count) = super::super::retirement::allocate_extents(
            &mut memory,
            Tier::Vram,
            Kind::Program,
            local,
            ZERO_BYTES,
        )
        .unwrap();
        assert_eq!(count, 2);
        let ids = [ids[0].unwrap(), ids[1].unwrap()];
        let objects = ids.map(|id| memory.get(id).unwrap());
        assert_eq!(objects[0].bytes, largest);
        assert!(objects
            .iter()
            .all(|o| o.kind == Kind::Program && o.location.tier == Tier::Vram));
        let sizes = objects.map(|o| o.bytes);
        let managed = Range {
            address: 1 << 30,
            bytes: 8 << 30,
        };
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<128>::new_in(root, managed, Tier::Ram).unwrap();
        let mut addresses = AddressReservations::<128>::new(managed).unwrap();
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let mut leases = [None; 2];
        crate::gpu::device::space::reserve_run(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            &objects,
            ZERO_BYTES,
            &mut leases,
        )
        .unwrap();
        let mut maps = alloc::vec::Vec::new();
        for (id, lease) in ids.into_iter().zip(leases) {
            maps.push(
                tables
                    .map(
                        &mut memory,
                        &mut hw,
                        id,
                        lease.unwrap().range.address,
                        &quiet,
                    )
                    .unwrap()
                    .finish(&mut tables, &mut hw)
                    .ok()
                    .unwrap(),
            );
            assert_eq!(memory.free(id), Err(memory::Error::Busy));
        }
        let more = [&maps[1]];
        let range = MappedRange::over(&maps[0], &more, 0, local).unwrap();
        let storage = LocalStorage {
            address: range.address(),
            bytes: range.bytes(),
            bytes_per_thread: 0x680,
            tpc_slots: 512,
        };
        assert_eq!(storage.layout().unwrap().1, local);
        crate::gpu::launch::local_pushbuffer(&storage).unwrap();
        // Initialization still clears the exact same local VA in original
        // 2 MiB DMA chunks. Every chunk stays inside an actual Mapping.
        for offset in (0..local).step_by(ZERO_BYTES as usize) {
            let k = usize::from(offset >= sizes[0]);
            let into = offset - if k == 0 { 0 } else { sizes[0] };
            assert!(
                maps[k].virtual_address() <= range.address() + offset
                    && range.address() + offset + ZERO_BYTES
                        <= maps[k].virtual_address() + maps[k].bytes()
            );
            for delta in [0, ZERO_BYTES - 1] {
                assert_eq!(
                    hw.translate(root, range.address() + offset + delta)
                        .unwrap(),
                    Location {
                        tier: Tier::Vram,
                        address: objects[k].location.address + into + delta
                    }
                );
            }
        }
        // Park and restore keep one original Move per extent, with tiled
        // backup offsets; a single-Object Move may not span the seam.
        let plan = retained::Layout::new_extents(&sizes, &[], 0).unwrap();
        let backup = memory
            .allocate(Kind::Tensor, Tier::Ram, local, ZERO_BYTES)
            .unwrap();
        let base = memory.get(backup).unwrap().location.address;
        for direction in [
            crate::memory::state::transfer::Direction::Save,
            crate::memory::state::transfer::Direction::Restore,
        ] {
            let mut movements: [Option<crate::memory::Move>; retained::SPANS] =
                [const { None }; retained::SPANS];
            unsafe {
                plan.moves(
                    &mut memory,
                    |slot| (0..2).find(|&k| local_slot(k) == slot).map(|k| ids[k]),
                    backup,
                    direction,
                    &mut movements,
                )
                .unwrap();
            }
            let mut offset = 0;
            for (k, movement) in movements.into_iter().flatten().enumerate() {
                assert_eq!(movement.object().bytes, sizes[k]);
                match direction {
                    crate::memory::state::transfer::Direction::Save => {
                        assert_eq!(movement.object().location, objects[k].location);
                        assert_eq!(movement.destination().address, base + offset);
                    }
                    crate::memory::state::transfer::Direction::Restore => {
                        assert_eq!(movement.object().location.address, base + offset);
                        assert_eq!(movement.destination(), objects[k].location);
                    }
                }
                offset += sizes[k];
            }
            assert_eq!(offset, local);
        }
        for mapping in maps {
            tables
                .unmap(&mut memory, &mut hw, mapping, &quiet)
                .ok()
                .unwrap()
                .finish(&mut memory, &mut tables, &mut hw)
                .ok()
                .unwrap();
        }
        for id in ids {
            memory.free(id).unwrap();
        }
        assert_eq!(memory.stats(Tier::Vram).free_bytes, free);
        for id in neighbours {
            memory.free(id).unwrap();
        }
        memory.free(backup).unwrap();
    }

    #[test]
    fn split_local_preflight_counts_each_program_record_beside_original_ram_owners() {
        use memory::{ObjectMemory, Range};
        let mut memory = ObjectMemory::<16, 32>::new(197);
        for tier in [Tier::Vram, Tier::Ram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: ZERO_BYTES,
                        bytes: 16 << 20,
                    },
                )
                .unwrap();
        }
        let hole = memory
            .allocate(Kind::Tensor, Tier::Vram, 8 << 20, ZERO_BYTES)
            .unwrap();
        let neighbour = memory
            .allocate(Kind::Tensor, Tier::Vram, ZERO_BYTES, ZERO_BYTES)
            .unwrap();
        memory.free(hole).unwrap();
        let state = crate::model::StateLayout {
            kv_tokens: 256,
            kv_stride: 1,
            kv_bytes: ZERO_BYTES,
            input_bytes: 4096,
            metadata_bytes: 4096,
            metadata_source_bytes: 4096,
            page_tokens: 1,
        };
        let mut held = alloc::vec::Vec::new();
        while memory.occupancy().1 > 9 {
            held.push(
                memory
                    .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                    .unwrap(),
            );
        }
        let before = (memory.stats(Tier::Vram), memory.occupancy());
        assert!(Resources::needs_room_in(state.into(),10<<20,true,&memory).unwrap(),"seven original RAM owners, two local pieces and one native destination need ten records");
        assert_eq!((memory.stats(Tier::Vram), memory.occupancy()), before);
        memory.free(held.pop().unwrap()).unwrap();
        assert!(!Resources::needs_room_in(state.into(), 10 << 20, true, &memory).unwrap());
        for id in held {
            memory.free(id).unwrap();
        }
        memory.free(neighbour).unwrap();
    }
}

#[cfg(test)]
mod kv_layout_tests {
    use super::*;
    use crate::model::StateLayout;
    const MIB: u64 = 1 << 20;
    /// One layer's K and V planes of 256-byte rows with slot zero, as a
    /// Qwen3 KV lays them out (`StateLayout::for_tokens`).
    fn planes(tokens: u32) -> StateLayout {
        let stride = (u64::from(tokens) + 1) * 256;
        StateLayout {
            kv_tokens: tokens,
            kv_stride: stride,
            kv_bytes: stride * 2,
            input_bytes: 4096,
            metadata_bytes: 4096,
            metadata_source_bytes: 4096,
            page_tokens: 1,
        }
    }
    #[test]
    fn a_fully_backed_kv_reserves_and_lays_out_what_it_backs() {
        // The default build's KV, and with `demand-faults` a model without a
        // larger envelope: every token of its layout backed.
        let state = planes(8191);
        let kv = KvLayout::from(state);
        assert_eq!(state.kv_bytes, 4 * MIB);
        assert_eq!(kv.backing().unwrap(), 4 * MIB);
        assert_eq!((kv.backed_tokens(), kv.zero_copies().unwrap()), (8191, 2));
        let [asked, ..] = Resources::device_bytes(kv, ZERO_BYTES, false).unwrap();
        assert_eq!((asked.bytes, asked.alignment), (4 * MIB, ZERO_BYTES));
        // A layout of 3 MiB and a page still reserves whole 2 MiB extents.
        let odd = StateLayout {
            kv_bytes: 3 * MIB + 4096,
            ..state
        };
        assert_eq!(KvLayout::from(odd).backing().unwrap(), 4 * MIB);
    }
    #[cfg(feature = "demand-faults")]
    #[test]
    fn a_kv_of_whole_planes_lays_out_the_envelope_and_backs_only_its_heads() {
        // 63 startup tokens (16 KiB a plane) inside an envelope of 4,095
        // (1 MiB a plane, so plane 1 starts at 1 MiB).
        let (startup, envelope) = (planes(63), planes(4095));
        let kv = KvLayout::within(startup, envelope).unwrap();
        assert_eq!(
            (kv.state.kv_tokens, kv.state.kv_stride),
            (4095, envelope.kv_stride)
        );
        let tail = kv.tail().unwrap();
        assert_eq!(
            (tail.head(0), tail.head(1)),
            ((0, 0x4000), (MIB, MIB + 0x4000))
        );
        // The heads take 32 KiB: one 2 MiB extent, not the envelope's 2 MiB
        // a plane; the VA is the envelope's.
        assert_eq!(
            (kv.backing().unwrap(), kv.va_bytes().unwrap()),
            (2 * MIB, 2 * MIB)
        );
        assert_eq!((kv.backed_tokens(), kv.zero_copies().unwrap()), (63, 2));
        let [asked, ..] = Resources::device_bytes(kv, ZERO_BYTES, false).unwrap();
        assert_eq!(asked.bytes, 2 * MIB);
        // Backing the envelope's tokens leaves no tail.
        let whole = KvLayout::within(envelope, envelope).unwrap();
        assert!(whole.tail().is_none());
        assert_eq!(whole.backed_tokens(), 4095);
        // Recurrent state before the planes (Qwen3.5's GDN prefix) is not
        // whole planes, nor is Flash's byte a token: both stay backed whole.
        let prefixed = |layout: StateLayout| StateLayout {
            kv_bytes: layout.kv_bytes + 6 * MIB,
            ..layout
        };
        let kv = KvLayout::within(prefixed(startup), prefixed(envelope)).unwrap();
        assert!(kv.tail().is_none());
        assert_eq!(kv.state.kv_tokens, 63);
        let bytes = |tokens: u32| StateLayout {
            kv_tokens: tokens,
            kv_stride: 1,
            kv_bytes: u64::from(tokens),
            ..startup
        };
        assert!(KvLayout::within(bytes(4096), bytes(65536))
            .unwrap()
            .tail()
            .is_none());
    }
    /// A native activation's KV with `demand-faults`, over the host tests'
    /// simulated MMU: what `Resources` reserves (`KvLayout`, `reserve_kv`,
    /// `declare_tail`), maps (`map_kv`), serves (`serve_fault`,
    /// `replay_faults`), ranges (`kv_range`) and releases as it parks or
    /// retires (`park_tail`, `retire`).
    #[cfg(feature = "demand-faults")]
    #[test]
    fn a_head_only_kv_places_its_tail_on_faults_and_parks_and_retires_with_it() {
        extern crate std;
        use crate::gpu::fault::{Binding, Fault};
        use crate::gpu::page_tables::demand::{Context, Declared, Served, Tail};
        use crate::gpu::page_tables::PageTables;
        use crate::gpu::simulated::Mmu;
        use crate::memory::{Location, ObjectMemory, Range};
        use std::vec::Vec;
        static BINDING: Binding = Binding {
            version: 1,
            channel: 9,
            instance: 0x400000,
            bytes: 4096,
            aperture: 0,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        const ROOT: Location = Location {
            tier: Tier::Vram,
            address: 0x80000,
        };
        const VA: u64 = 0x40000000;
        let mut memory = ObjectMemory::<32, 64>::new(97);
        for tier in [Tier::Vram, Tier::Ram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 2 * MIB,
                        bytes: 16 * MIB,
                    },
                )
                .unwrap();
        }
        let mut tables = PageTables::<16>::new(
            ROOT,
            Range {
                address: VA,
                bytes: 64 * MIB,
            },
        )
        .unwrap();
        let mut mmu = Mmu::default();
        let kv = KvLayout::within(planes(63), planes(4095)).unwrap();
        let declare = |extents: usize| {
            let range = kv.tail().unwrap().at(VA).unwrap();
            let slots = |count: u64| (0..count).map(|_| None).collect::<Vec<Option<Mapping>>>();
            let mapped = slots(range.extents()).leak();
            let heads = slots(range.head_pieces(extents)).leak();
            let run = (0..mapped.len() + heads.len())
                .map(|_| None)
                .collect::<Vec<Option<&'static Mapping>>>()
                .leak();
            Tail::<TAIL_WORDS>::new(Declared::new(range).unwrap(), mapped, heads, run).unwrap()
        };
        let fault = |address: u64| Fault {
            address,
            instance: BINDING.instance,
            instance_aperture: BINDING.aperture,
            info: 0xc0000082,
            ..Fault::default()
        };
        // Head-only reservation: the pool backs 2 MiB for the envelope's
        // 4,095 tokens, and the tail is declared over the rest of its VA.
        let reserve = |memory: &mut ObjectMemory<32, 64>| {
            let backing = KvBacking::reserve_from(
                memory,
                Tier::Vram,
                kv.backing().unwrap(),
                ZERO_BYTES,
                kv.state.kv_tokens,
                kv.state.page_tokens,
            )
            .unwrap();
            Pool::from_backing(&*memory, backing).ok().unwrap()
        };
        let mut pool = reserve(&mut memory);
        assert_eq!((pool.bytes(), pool.tokens()), (2 * MIB, 4095));
        let mut tail = declare(pool.extents().len());
        let map = |tail: &mut Tail<TAIL_WORDS>,
                   pool: &Pool,
                   tables: &mut PageTables<16>,
                   memory: &mut ObjectMemory<32, 64>,
                   mmu: &mut Mmu| {
            for _ in 0..8 {
                if unsafe { tail.map_heads(pool, tables, memory, mmu) }.unwrap() {
                    return;
                }
            }
            panic!("heads still mapping");
        };
        let release = |tail: &mut Tail<TAIL_WORDS>,
                       tables: &mut PageTables<16>,
                       memory: &mut ObjectMemory<32, 64>,
                       mmu: &mut Mmu| {
            for _ in 0..16 {
                if unsafe { tail.release(tables, memory, mmu) }.unwrap() {
                    return;
                }
            }
            panic!("tail still releasing");
        };
        map(&mut tail, &pool, &mut tables, &mut memory, &mut mmu);
        let head = pool.extents()[0];
        assert_eq!(
            mmu.translate(ROOT, VA + MIB + 0x3000),
            Some(Location {
                tier: Tier::Vram,
                address: head.location.address + 0x7000
            })
        );
        assert_eq!(mmu.translate(ROOT, VA + 0x80000), None);
        // A fault beyond plane 1's head: the extent from its head's end to
        // the pool's end is placed in VRAM, owned by the Instance.
        memory.act_for(5);
        let served = unsafe {
            let context = Context::inherit(&BINDING, ROOT).unwrap();
            tail.fault(
                &pool,
                &mut tables,
                &mut memory,
                &mut mmu,
                context,
                fault(VA + MIB + 0x80000),
            )
        };
        assert_eq!(served, Ok(Served::Mapped));
        let replayed: usize = (0..4)
            .map(|_| tail.poll(&mut tables, &mut mmu).unwrap())
            .sum();
        assert_eq!(replayed, 1);
        let placed = tail.placed().next().unwrap();
        let block = memory.get(placed.object()).unwrap();
        assert_eq!(
            (
                placed.virtual_address(),
                placed.bytes(),
                block.location.tier
            ),
            (VA + MIB + 0x4000, MIB - 0x4000, Tier::Vram)
        );
        assert_eq!(memory.owner(block.id), Ok(5));
        // The KV's range then covers it, beside the heads.
        let run = tail.mappings();
        let range = MappedRange::sparse(run[0], &run[1..], kv.va_bytes().unwrap()).unwrap();
        assert_eq!((range.address(), range.bytes()), (VA, 2 * MIB));
        assert_eq!(
            range.mapping_at(VA + MIB + 0x80000).map(Mapping::object),
            Some(block.id)
        );
        assert!(range.mapping_at(VA + 0x80000).is_none());
        // Park: the placed extent and the heads are released through the
        // ledger, then the pool's extents go; the restore reserves the same
        // split, declares the tail again and maps fresh heads.
        let split: Vec<u64> = pool.extents().iter().map(|e| e.bytes).collect();
        release(&mut tail, &mut tables, &mut memory, &mut mmu);
        assert!(memory.get(block.id).is_err());
        assert!(pool.retire(&mut memory).is_ok());
        assert!(memory.objects().all(|o| o.kind != Kind::KvBlock));
        let backing = KvBacking::reserve_split(
            &mut memory,
            &[Tier::Vram; crate::memory::state::kv::KV_EXTENTS][..split.len()],
            &split,
            ZERO_BYTES,
            kv.state.kv_tokens,
            kv.state.page_tokens,
        )
        .unwrap();
        pool = Pool::from_backing(&memory, backing).ok().unwrap();
        tail = declare(pool.extents().len());
        map(&mut tail, &pool, &mut tables, &mut memory, &mut mmu);
        assert_eq!(tail.mappings().len(), 2);
        assert_eq!(mmu.translate(ROOT, VA + MIB + 0x80000), None);
        let served = unsafe {
            let context = Context::inherit(&BINDING, ROOT).unwrap();
            tail.fault(
                &pool,
                &mut tables,
                &mut memory,
                &mut mmu,
                context,
                fault(VA + 0x10000),
            )
        };
        assert_eq!(served, Ok(Served::Mapped));
        let replayed: usize = (0..4)
            .map(|_| tail.poll(&mut tables, &mut mmu).unwrap())
            .sum();
        assert_eq!(replayed, 1);
        // Retire: nothing is refused; every KV block goes back.
        release(&mut tail, &mut tables, &mut memory, &mut mmu);
        assert!(tail.is_empty());
        assert!(pool.retire(&mut memory).is_ok());
        assert!(memory.objects().all(|o| o.kind != Kind::KvBlock));
    }
}

fn region(at: usize, count: usize, bytes: usize, alignment: usize) -> Result<(usize, usize)> {
    let start = at
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or(Error::Capacity)?;
    let end = count
        .checked_mul(bytes)
        .and_then(|n| start.checked_add(n))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(Error::Capacity)?;
    Ok((start, end))
}
/// Only an unposted map can run out of Object records without a device
/// reference escaping: PageTables rolls its prepared directory transaction
/// back. Keep its original object/VA and ask the existing RAM reclaim path
/// for records before retrying. A refused finish or uncertain write stays an
/// error, never a new fence or a completed mapping.
pub(crate) fn mapping_progress(
    waiting: &mut Option<Tier>,
    result: core::result::Result<bool, (memory::Error, bool, usize)>,
) -> core::result::Result<bool, (memory::Error, bool, usize)> {
    *waiting = None;
    match result {
        Err((memory::Error::Capacity, false, _)) => {
            *waiting = Some(Tier::Ram);
            Ok(false)
        }
        other => other,
    }
}

fn page(bytes: u64) -> Result<u64> {
    bytes
        .checked_add(4095)
        .map(|n| n & !4095)
        .ok_or(Error::Capacity)
}
/// Original Memory backing held while old Requests and mappings drain.
/// There is no initialized second pool, and Drop grants no release or fence.
/// What the Instance's binding reads of the body's activation Step once
/// it fenced: its id, an empty batch, complete. Taken from the Step itself
/// (`of`) after every node fenced, so the Step's node storage is not held
/// for the Instance's life.
pub(crate) struct Fenced {
    id: u64,
}
impl Fenced {
    pub(crate) fn of(step: &super::body::BodyStep) -> Result<Self> {
        if step.status() != Status::Complete || !step.batch().is_empty() {
            return Err(Error::State);
        }
        Ok(Self { id: step.id() })
    }
}
impl crate::ActivationStep for Fenced {
    fn activation_id(&self) -> u64 {
        self.id
    }
    fn activation_batch_empty(&self) -> bool {
        true
    }
    fn activation_state(&self) -> crate::engine::objects::ActivationState {
        crate::engine::objects::ActivationState::Complete
    }
}

#[must_use = "Keep the charged next-state backing through activation or recovery"]
pub(crate) struct ReservedState {
    key: u64,
    layout: KvLayout,
    backing: Option<KvBacking>,
    /// The held KV extents this growth adopts when the park retires the
    /// pool (`Resources::reserve_extension`); 0 once adopted, or when the
    /// backing holds the whole state.
    kept: usize,
    /// It extends the held KV in place (`Resources::reserve_extension`), so
    /// its grown state was reserved beside the weights the Instance holds.
    in_place: bool,
}
impl ReservedState {
    #[cfg(test)]
    pub(crate) fn extension_fixture(
        key: u64,
        layout: crate::model::StateLayout,
        backing: KvBacking,
        kept: usize,
    ) -> Self {
        Self {
            key,
            layout: layout.into(),
            backing: Some(backing),
            kept,
            in_place: true,
        }
    }
    #[cfg(test)]
    pub(crate) fn take_backing_fixture(&mut self) -> KvBacking {
        self.backing.take().unwrap()
    }
    /// Whether it still waits for the held KV's extents (`adopt`).
    pub(crate) fn extends(&self) -> bool {
        self.kept != 0
    }
    /// Whether it extends the held KV in place, before and after `adopt`.
    pub(crate) fn in_place(&self) -> bool {
        self.in_place
    }
    /// Put the held KV's extents, kept by its retirement
    /// (`Resources::keep_kv`), before the added bytes. On an error the
    /// held extents stay the caller's.
    pub(crate) fn adopt(&mut self, held: &[memory::ObjectId]) -> Result<()> {
        if held.len() != self.kept {
            return Err(Error::State);
        }
        let backing = self.backing.take().ok_or(Error::State)?;
        let (tokens, granule) = (self.layout.state.kv_tokens, self.layout.state.page_tokens);
        match unsafe {
            objects::with_memory(|m| backing.adopt(m, held, ZERO_BYTES, tokens, granule))
        } {
            Ok(backing) => {
                self.backing = Some(backing);
                self.kept = 0;
                Ok(())
            }
            Err((_, backing)) => {
                self.backing = Some(backing);
                Err(Error::Invalid)
            }
        }
    }
    /// The tokens it backs, which the owner keeps for its next wake.
    pub(crate) fn tokens(&self) -> u32 {
        self.layout.backed_tokens()
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.backing.as_ref().map_or(0, KvBacking::bytes)
    }
}
/// What a live growth found (`Resources::reserve_growth`).
pub(crate) enum Growth {
    /// Backing for the grown state, held until the Instance's wake.
    Reserved(ReservedState),
    /// No backing for `bytes` of KV, `tokens` tokens: the smallest size it
    /// tried that the model lays out (`growth_targets`).
    Lacking { tokens: u32, bytes: u64 },
    /// The pool holds the demand, or the model lays out none of the sizes.
    Unneeded,
}

/// Charged immutable templates/registry and actual initialized local mapping.
/// Windows are leased VA apertures, not fabricated physical Mapping objects.
#[must_use = "Retain original model resources through every reader or actual reset"]
pub(crate) struct Resources<'c> {
    metadata: Option<RamBuffer>,
    templates: Option<RamBuffer>,
    zero: Option<RamBuffer>,
    command: Option<RamBuffer>,
    input_arena: Option<RamBuffer>,
    native_arena: Option<RamBuffer>,
    readback_arena: Option<RamBuffer>,
    pool: *mut Option<Pool>,
    source: *mut Option<Source>,
    held_experts: *mut HeldExperts,
    reserved: Option<ReservedState>,
    kv_tokens: u32,
    kv_page_tokens: u32,
    kv_stride: u64,
    kv_bytes: u64,
    kv_tier: Tier,
    /// The KV's extent sizes in VA order (`kv_slot`), as reserved: a park's
    /// backup and a restore's room check and allocation follow them.
    kv_extents: [u64; KV_EXTENTS],
    /// Each extent's tier: a KV may span VRAM and RAM
    /// (`KvBacking::reserve_from`), its head first.
    kv_tiers: [Tier; KV_EXTENTS],
    kv_count: usize,
    kv_usage: Option<crate::memory::access::KvUsage>,
    /// How the KV is laid out and backed (`KvLayout`): with a tail, its
    /// VA, stride and tokens are the envelope's and its backing the heads.
    #[cfg(feature = "demand-faults")]
    kv_layout: KvLayout,
    /// The KV tail this activation declared, in `tail_buffer` beside one
    /// Mapping slot for each extent it can place and each head piece.
    #[cfg(feature = "demand-faults")]
    tail: Option<&'static mut crate::gpu::page_tables::demand::Tail<TAIL_WORDS>>,
    #[cfg(feature = "demand-faults")]
    tail_buffer: Option<RamBuffer>,
    input_bytes: usize,
    native_bytes: u64,
    native_source_bytes: u64,
    windows: [Option<Reservation>; 2],
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    entries: *mut Entry<'static>,
    functions: *mut Function<'static>,
    flights: *mut Flight,
    copies: *mut DmaCopy,
    model: &'static dyn Model<'static>,
    uploaded: &'static Uploaded<'static, 'static>,
    upstream: &'static [&'static Mapping],
    tensors: &'static [&'static Mapping],
    entry_count: usize,
    function_count: usize,
    templates_bytes: usize,
    local_thread: u32,
    local_bytes: u64,
    local_extents: [u64; LOCAL_EXTENTS],
    local_count: usize,
    copy_count: usize,
    copy_capacity: usize,
    backup: Option<RamBuffer>,
    state_phase: StatePhase,
    state_cursor: usize,
    state_restored: bool,
    state_copy_started: u64,
    /// The Version of the state of record in VRAM, and of its RAM backup:
    /// a park's or restore's Moves are shadow state until their fence,
    /// then a Commit (`memory::state::copy_version`) publishes them.
    state_version: crate::memory::state::Version,
    parked_version: crate::memory::state::Version,
    depth: usize,
    id: u64,
    resource_progress: ActivationProgress,
    /// The exact policy generation and limits that admitted this progress.
    /// Actual prepare Objects are rechecked against this same table.
    resource_budget: BudgetTable,
    /// Fixed compiler preparation storage when the model declares it.
    prepare_backings: Option<prepare::PrepareBackings>,
    instance: u64,
    queue: u32,
    rm_handle: u32,
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    mapped: usize,
    taken: Option<Taken<'c>>,
    device: Option<GpuDevice<'static, 'c>>,
    /// The channel's device while a park or restore runs its Moves.
    mover: Option<crate::gpu::device::mover::Mover<'static, 'c>>,
    /// Those Moves, one a state span, borrowed by the Step until it drains.
    moves: [Option<crate::memory::Move>; retained::SPANS],
    step: Option<Step<'static, { retained::SPANS }>>,
    /// The activation Step a joined native Resources took from the body
    /// once it fenced: the Instance's binding names it.
    activation: Option<Fenced>,
    /// Whether the initial copy is a node of the body's activation Step.
    joined: bool,
    /// That node, and whether it was appended.
    node: u16,
    appended: bool,
    /// A joined restore's Moves' nodes in that Step.
    state_nodes: [u16; retained::SPANS],
    failed: Option<Error>,
    mmu_error: Option<memory::Error>,
    map_waiting: Option<Tier>,
    entry_error: Option<gpu::Error>,
    done: bool,
    started: u64,
}
impl<'c> Resources<'c> {
    pub(crate) fn admission_quiet(&self) -> bool {
        self.map_waiting.is_none()
            || (!self.appended && self.step.is_none() && self.mover.is_none())
    }
    /// The unposted map wait owns no device timeout budget while suspended.
    pub(crate) fn resume_admission(&mut self, now: u64) {
        if self.map_waiting.is_some() && self.admission_quiet() && self.failed.is_none() {
            self.started = now;
        }
    }

    /// The exact state layout and shader-local size used by construction.
    /// Inspect before transferring a channel or pre-reserved growth backing.
    fn device_layout(
        code: &Code<'c>,
        tokens: u32,
        reserved: &Option<ReservedState>,
    ) -> Result<(KvLayout, u32, u64)> {
        let model = code.model()?;
        let local_thread = code
            .uploaded()?
            .layout()
            .local_bytes
            .max(16)
            .max(model.local_bytes_per_thread());
        let (_, local_bytes) =
            LocalStorage::requirements(local_thread, 512).map_err(|_| Error::Invalid)?;
        let kv = if let Some(held) = reserved.as_ref() {
            if held.key != model.facts().key {
                return Err(Error::Stale);
            }
            held.layout
        } else {
            KvLayout::of(model, tokens)?
        };
        Ok((kv, local_thread, local_bytes))
    }
    /// The state's VRAM demand in allocation order: the KV's backing, which
    /// an unreserved activation reserves in one extent or in pieces
    /// (`Ask::kv`, `KvBacking::reserve`), then local storage and metadata.
    fn device_bytes(kv: KvLayout, local_bytes: u64, reserved: bool) -> Result<[Ask; 3]> {
        let backing = kv.backing()?;
        Ok([
            Ask::kv(if reserved { 0 } else { backing }, ZERO_BYTES),
            Ask::kv(local_bytes, ZERO_BYTES),
            Ask::from((page(kv.state.metadata_bytes)?, 4096)),
        ])
    }
    /// Read-only cold-activation demand before optional resident placement.
    /// Construction below uses these same state/local alignment rules.
    pub(crate) fn device_requests(
        model: &dyn crate::model::Model<'_>,
        compiled_local: u32,
        tokens: u32,
    ) -> Result<[Ask; 3]> {
        let thread = compiled_local.max(16).max(model.local_bytes_per_thread());
        let (_, local) = LocalStorage::requirements(thread, 512).map_err(|_| Error::Invalid)?;
        Self::device_bytes(KvLayout::of(model, tokens)?, local, false)
    }
    pub(crate) fn room_requests(
        code: &Code<'c>,
        tokens: u32,
        reserved: &Option<ReservedState>,
    ) -> Result<[Ask; 3]> {
        let (kv, _, local) = Self::device_layout(code, tokens, reserved)?;
        Self::device_bytes(kv, local, reserved.is_some())
    }

    /// Fixed-shape preparation geometry derived only from facts already
    /// retained by this Code. The ordinary room query and constructor both
    /// call this before either one translates the layout into charged C7
    /// backings, so neither path can silently omit a declared preparation.
    fn preparation_layout(
        code: &Code<'c>,
        tokens: u32,
        reserved: &Option<ReservedState>,
    ) -> Result<Option<PreparationLayout>> {
        let model = code.model()?;
        let Some(shape) = model.eager_preparation_shape() else {
            return Ok(None);
        };
        let state = Self::device_layout(code, tokens, reserved)?.0.state;
        let uploaded = code.uploaded()?;
        let mut bank = 0usize;
        for index in 0..uploaded.layout().modules {
            bank = bank.max(
                uploaded
                    .module(index)
                    .map_err(|_| Error::Invalid)?
                    .template_bytes,
            );
        }
        if bank == 0 {
            return Err(Error::Invalid);
        }
        let compute_units = code
            .channel_facts()
            .2
            .ok_or(Error::State)?
            .units();
        model.preparation_layout_before_code(shape, state, bank, compute_units)
    }

    /// The one ordered resource demand used by both the room check and the
    /// constructor's admission seal.
    fn requirements(
        code: &Code<'c>,
        tokens: u32,
        reserved: &Option<ReservedState>,
        identity: RequirementIdentity,
        prepare: Option<PrepareRequirements>,
    ) -> Result<Requirements> {
        let (kv, _, local) = Self::device_layout(code, tokens, reserved)?;
        let held = match reserved.as_ref() {
            Some(reserved) => Some(reserved.backing.as_ref().ok_or(Error::State)?),
            None => None,
        };
        let state = kv.requirements(identity.get(), Tier::Vram, held)?;
        let requirements = Requirements::new(
            identity,
            Self::ram_asks(code, tokens, reserved)?,
            Self::device_bytes(kv, local, reserved.is_some())?,
        )
        .with_state(state)?;
        Ok(match prepare {
            Some(prepare) => requirements.with_prepare(prepare),
            None => requirements,
        })
    }

    fn resource_plan(
        code: &Code<'c>,
        tokens: u32,
        reserved: &Option<ReservedState>,
        identity: RequirementIdentity,
        table: &BudgetTable,
        prepare: Option<PrepareRequirements>,
        experts: Option<crate::model::experts::ExpertRequirements<'static>>,
    ) -> Result<ResourcePlan> {
        let asks = Self::requirements(code, tokens, reserved, identity, prepare)?;
        unsafe {
            objects::with_memory(|memory| {
                let asks = match experts {
                    Some(geometry) => asks.with_experts_in(
                        crate::model::experts::ExpertRequirements {
                            // This is the first C7 publication, before sealing.
                            // The factory supplies geometry, not an owner epoch.
                            generation: identity.get(),
                            ..geometry
                        },
                        memory,
                    )?,
                    None => asks,
                };
                let facts = RoomFacts::inspect(&asks, memory)?;
                resource_plan(&asks, &facts, table)
            })
        }
    }

    /// The tier preparation cannot place now: RAM when the RAM buffers it
    /// allocates (`ram_asks`) do not fit, else VRAM when its device asks do
    /// not, else none. The owner asks that tier for room before taking the
    /// channel (RQ1 rate-2-fixed on d72c92482: the device check passed while
    /// RAM held 26.9 MB with a 5.4 MB largest extent, the 2 MiB-aligned
    /// input arena could not be placed, and the Instance failed).
    pub(crate) fn short_tier(
        code: &Code<'c>,
        tokens: u32,
        reserved: &Option<ReservedState>,
    ) -> Result<Option<Tier>> {
        let experts = code.model()?.expert_requirements()?;
        let activation_generation = code.next_step_id()?;
        let identity = RequirementIdentity::new(activation_generation).ok_or(Error::Invalid)?;
        let prepare = Self::preparation_layout(code, tokens, reserved)?
            .map(PrepareRequirements::from_layout)
            .transpose()?;
        let budget = BudgetTable {
            generation: activation_generation,
            ram_bytes: u64::MAX,
            vram_bytes: u64::MAX,
        };
        match Self::resource_plan(code, tokens, reserved, identity, &budget, prepare, experts)?
            .state()
        {
            PlanState::Ready => Ok(None),
            PlanState::NeedsRoom(tier) => Ok(Some(tier)),
            PlanState::DeferredByBudget => Err(Error::Capacity),
        }
    }
    /// The RAM buffers `prepare` allocates, in its order: metadata, templates,
    /// zero, commands, the input and native arenas (no bytes when the model
    /// declares none) and readback. Metadata is sized for a channel of
    /// `DEPTH_BOUND` flights and a KV tail of every extent, so the admission
    /// may wait early by a few KiB, never late.
    fn ram_asks(
        code: &Code<'c>,
        tokens: u32,
        reserved: &Option<ReservedState>,
    ) -> Result<[Ask; 7]> {
        const DEPTH_BOUND: usize = 256;
        let model = code.model()?;
        let uploaded = code.uploaded()?;
        let layout = uploaded.layout();
        // Layout already inspected these exact immutable modules. A suspended
        // room check must not reparse this and all preceding CUBINs per entry.
        let templates_bytes = layout.template_bytes;
        let (kv, _, local_bytes) = Self::device_layout(code, tokens, reserved)?;
        let state = kv.state;
        let copy_capacity = local_bytes
            .div_ceil(ZERO_BYTES)
            .checked_add(kv.zero_copies()?)
            .and_then(|n| n.checked_add(state.metadata_bytes.div_ceil(ZERO_BYTES)))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(Error::Capacity)?;
        let retained = code
            .mappings()?
            .len()
            .checked_add(code.tensors().len())
            .and_then(|n| n.checked_add(SLOTS + KV_EXTENTS))
            .ok_or(Error::Capacity)?;
        let (_, end) = region(0, SLOTS, size_of::<Allocation>(), align_of::<Allocation>())?;
        let (_, end) = region(end, retained, size_of::<&Mapping>(), align_of::<&Mapping>())?;
        let (_, end) = region(end, layout.entries, size_of::<Entry>(), align_of::<Entry>())?;
        let (_, end) = region(
            end,
            layout.functions,
            size_of::<Function>(),
            align_of::<Function>(),
        )?;
        let (_, end) = region(end, DEPTH_BOUND, size_of::<Flight>(), align_of::<Flight>())?;
        let (_, end) = region(
            end,
            copy_capacity,
            size_of::<DmaCopy>(),
            align_of::<DmaCopy>(),
        )?;
        let (_, end) = region(
            end,
            1,
            size_of::<Option<Pool>>(),
            align_of::<Option<Pool>>(),
        )?;
        let (_, end) = region(
            end,
            1,
            size_of::<Option<Source>>(),
            align_of::<Option<Source>>(),
        )?;
        let (_, end) = region(
            end,
            usize::from(model.expert_requirements()?.is_some()),
            size_of::<HeldExperts>(),
            align_of::<HeldExperts>(),
        )?;
        let metadata_alignment = align_of::<Allocation>()
            .max(align_of::<Entry>())
            .max(align_of::<Function>())
            .max(align_of::<Flight>()) as u64;
        let words = copy_capacity
            .checked_mul(11)
            .and_then(|n| n.checked_add(6))
            .filter(|n| *n < (1 << 21))
            .ok_or(Error::Capacity)?;
        let commands = page(
            words
                .checked_mul(4)
                .and_then(|n| n.checked_add(4))
                .ok_or(Error::Capacity)? as u64,
        )?;
        let arena = |bytes: u64| {
            bytes
                .checked_add(ZERO_BYTES - 1)
                .map(|n| n & !(ZERO_BYTES - 1))
                .ok_or(Error::Capacity)
        };
        Ok([
            Ask::from((end as u64, metadata_alignment)),
            Ask::from((page(templates_bytes as u64)?, 4096)),
            Ask::from((ZERO_BYTES, ZERO_BYTES)),
            Ask::from((commands, 4096)),
            Ask::from((arena(state.input_bytes as u64)?, ZERO_BYTES)),
            Ask::from((arena(state.metadata_source_bytes)?, ZERO_BYTES)),
            Ask::from((page(u64::from(model.facts().batch) * 8)?, 4096)),
        ])
    }
    /// Whether `ram`, Resources' RAM buffers, needs room in RAM: each is one
    /// aligned extent of its own record.
    #[cfg(test)]
    fn ram_needs_room_in<const O: usize, const R: usize>(
        ram: &[Ask],
        memory: &memory::ObjectMemory<O, R>,
    ) -> Result<bool> {
        memory
            .needs_room_for_tiered_asks(
                0,
                ram.iter()
                    .copied()
                    .filter(|ask| ask.bytes != 0)
                    .map(|ask| Ok((Tier::Ram, ask))),
            )
            .map_err(|_| Error::Capacity)
    }
    #[cfg(test)]
    fn needs_room_in<const O: usize, const R: usize>(
        kv: KvLayout,
        local: u64,
        reserved: bool,
        memory: &memory::ObjectMemory<O, R>,
    ) -> Result<bool> {
        let requests = Self::device_bytes(kv, local, reserved)?;
        let state = kv.state;
        // metadata, templates, zero, commands and readback, plus only the
        // input/native arenas the model declares. Reserved KV already owns a record.
        let records =
            5 + usize::from(state.input_bytes != 0) + usize::from(state.metadata_source_bytes != 0);
        memory
            .needs_room_for_tiered_asks(
                records,
                requests.into_iter().map(|ask| Ok((Tier::Vram, ask))),
            )
            .map_err(|_| Error::Capacity)
    }
    /// Rebuild the same Image at its retained capacity. A pre-reserved backing
    /// stays with the caller until all fallible handoff checks have passed.
    /// # Safety
    /// Same serialized activation and stable charged-frame contract as new.
    pub(crate) unsafe fn new_for_tokens(
        code: &mut Code<'c>,
        space: &mut Space<'_>,
        now: u64,
        tokens: u32,
        reserved: &mut Option<ReservedState>,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let experts = code
            .model()
            .and_then(Model::expert_requirements)
            .map_err(|error| (error, None))?;
        let prepare = Self::preparation_layout(code, tokens, reserved)
            .map_err(|error| (error, None))?
            .map(PrepareRequirements::from_layout)
            .transpose()
            .map_err(|error| (error, None))?;
        let id = code.next_step_id().map_err(|error| (error, None))?;
        let budget = BudgetTable {
            generation: id,
            ram_bytes: u64::MAX,
            vram_bytes: u64::MAX,
        };
        let model = code.model().map_err(|e| (e, None))?;
        let uploaded = code.uploaded().map_err(|e| (e, None))?;
        let upstream = code.mappings().map_err(|e| (e, None))?;
        let layout = uploaded.layout();
        let (kv, local_thread, local_bytes) =
            Self::device_layout(code, tokens, reserved).map_err(|e| (e, None))?;
        let state = kv.state;
        let kv_tokens = state.kv_tokens;
        let kv_stride = state.kv_stride;
        let kv_bytes = kv.backing().map_err(|e| (e, None))?;
        // A growth reserved while VRAM was full went to RAM; its park gave
        // that VRAM back. The wake places it again from VRAM first when the
        // Instance's VRAM share holds it (`kv_over_share`, as for a cold
        // activation), and gives the RAM reservation back.
        if let Some(held) = reserved.as_mut() {
            let share = crate::engine::owner::registry::vram_share(code.instance()).unwrap_or(0);
            let (bytes, tokens, granule) = (
                held.layout.backing().unwrap_or(0),
                held.layout.state.kv_tokens,
                held.layout.state.page_tokens,
            );
            let fresh = match (
                held.backing.as_ref(),
                Self::kv_over_share(code, held.layout, share),
            ) {
                (Some(backing), Ok(false)) if bytes != 0 => {
                    objects::with_memory(|m| Self::more_in_vram(m, bytes, tokens, granule, backing))
                }
                _ => None,
            };
            if let Some(fresh) = fresh {
                if let Some(old) = held.backing.replace(fresh) {
                    if let Err((_, old)) = objects::with_memory(|m| old.retire(m)) {
                        // The RAM one cannot be given back: keep it, and
                        // give back the new one instead.
                        if let Some(fresh) = held.backing.replace(old) {
                            let _ = objects::with_memory(|m| fresh.retire(m));
                        }
                    }
                }
            }
        }
        let kv_tier = reserved
            .as_ref()
            .and_then(|held| held.backing.as_ref())
            .map_or(Tier::Vram, KvBacking::tier);
        let native_bytes = state.metadata_bytes;
        let identity = RequirementIdentity::new(id).ok_or((Error::Invalid, None))?;
        let plan = Self::resource_plan(code, tokens, reserved, identity, &budget, prepare, experts)
            .map_err(|e| (e, None))?;
        let resource_progress =
            objects::with_memory(|memory| plan.begin_activation(memory, &budget))
                .map_err(|e| (e, None))?;
        let copy_count = local_bytes
            .div_ceil(ZERO_BYTES)
            .checked_add(kv.zero_copies().map_err(|e| (e, None))?)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or((Error::Capacity, None))?;
        let copy_capacity = copy_count
            .checked_add(
                usize::try_from(native_bytes.div_ceil(ZERO_BYTES))
                    .map_err(|_| (Error::Capacity, None))?,
            )
            .ok_or((Error::Capacity, None))?;
        // A joined native Code left the channel's copy engine in the body's
        // activation Step: the initial copy follows Code's node there.
        let joined = code.joined();
        let (taken, depth, queue, rm_handle, compute) = if joined {
            let (queue, rm_handle, compute, depth) = code.channel_facts();
            (None, depth, queue, rm_handle, compute)
        } else {
            let taken = code.take_channel().map_err(|e| (e, None))?;
            let (depth, queue, rm_handle, compute) = (
                taken.channel.depth(),
                taken.id,
                taken.rm_handle,
                taken.compute,
            );
            (Some(taken), depth, queue, rm_handle, compute)
        };
        let mut this = Self {
            metadata: None,
            templates: None,
            zero: None,
            command: None,
            input_arena: None,
            native_arena: None,
            readback_arena: None,
            pool: ptr::null_mut(),
            source: ptr::null_mut(),
            held_experts: ptr::null_mut(),
            reserved: reserved.take(),
            kv_tokens,
            kv_page_tokens: state.page_tokens,
            kv_stride,
            kv_bytes,
            kv_tier,
            kv_extents: [0; KV_EXTENTS],
            kv_tiers: [Tier::Vram; KV_EXTENTS],
            kv_count: 0,
            kv_usage: None,
            #[cfg(feature = "demand-faults")]
            kv_layout: kv,
            #[cfg(feature = "demand-faults")]
            tail: None,
            #[cfg(feature = "demand-faults")]
            tail_buffer: None,
            input_bytes: state.input_bytes,
            native_bytes,
            native_source_bytes: state.metadata_source_bytes,
            windows: [None, None],
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            entries: ptr::null_mut(),
            functions: ptr::null_mut(),
            flights: ptr::null_mut(),
            copies: ptr::null_mut(),
            model,
            uploaded,
            upstream,
            tensors: code.tensors(),
            entry_count: 0,
            function_count: 0,
            templates_bytes: layout.template_bytes,
            local_thread,
            local_bytes,
            local_extents: [0; LOCAL_EXTENTS],
            local_count: 0,
            copy_count,
            copy_capacity,
            backup: None,
            state_phase: StatePhase::Active,
            state_cursor: 0,
            state_restored: false,
            state_copy_started: 0,
            state_version: Default::default(),
            parked_version: Default::default(),
            depth,
            id,
            resource_progress,
            resource_budget: budget,
            prepare_backings: None,
            instance: code.instance(),
            queue,
            rm_handle,
            compute,
            mapped: 0,
            taken,
            device: None,
            mover: None,
            moves: [const { None }; retained::SPANS],
            step: None,
            activation: None,
            joined,
            node: 0,
            appended: false,
            state_nodes: [0; retained::SPANS],
            failed: None,
            mmu_error: None,
            map_waiting: None,
            entry_error: None,
            done: false,
            started: now,
        };
        match this.prepare(space) {
            Ok(()) => Ok(this),
            Err(e) => {
                this.failed = Some(e);
                Err((e, Some(this)))
            }
        }
    }
    unsafe fn prepare(&mut self, space: &mut Space<'_>) -> Result<()> {
        let layout = self.uploaded.layout();
        // With a tail, the KV's heads are listed after the format roles in
        // place of its extents (`fill_refs`).
        let heads = self
            .laid_tail()
            .map_or(0, |tail| tail.head_pieces(KV_EXTENTS) as usize);
        let retained = self
            .upstream
            .len()
            .checked_add(self.tensors.len())
            .and_then(|n| n.checked_add(SLOTS))
            .and_then(|n| n.checked_add(heads))
            .ok_or(Error::Capacity)?;
        let (slots, end) = region(0, SLOTS, size_of::<Allocation>(), align_of::<Allocation>())?;
        let (refs, end) = region(end, retained, size_of::<&Mapping>(), align_of::<&Mapping>())?;
        let (entries, end) = region(end, layout.entries, size_of::<Entry>(), align_of::<Entry>())?;
        let (functions, end) = region(
            end,
            layout.functions,
            size_of::<Function>(),
            align_of::<Function>(),
        )?;
        let (flights, end) = region(end, self.depth, size_of::<Flight>(), align_of::<Flight>())?;
        let (copies, end) = region(
            end,
            self.copy_capacity,
            size_of::<DmaCopy>(),
            align_of::<DmaCopy>(),
        )?;
        let (pool, end) = region(
            end,
            1,
            size_of::<Option<Pool>>(),
            align_of::<Option<Pool>>(),
        )?;
        let (source, end) = region(
            end,
            1,
            size_of::<Option<Source>>(),
            align_of::<Option<Source>>(),
        )?;
        let (held_experts, end) = region(
            end,
            usize::from(self.model.expert_requirements()?.is_some()),
            size_of::<HeldExperts>(),
            align_of::<HeldExperts>(),
        )?;
        self.metadata = Some(
            RamBuffer::allocate(
                4,
                end as u64,
                align_of::<Allocation>()
                    .max(align_of::<Entry>())
                    .max(align_of::<Function>())
                    .max(align_of::<Flight>()) as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        let base = self.metadata.as_ref().unwrap().pointer();
        self.slots = base.add(slots).cast();
        self.refs = base.add(refs).cast();
        self.entries = base.add(entries).cast();
        self.functions = base.add(functions).cast();
        self.flights = base.add(flights).cast();
        self.copies = base.add(copies).cast();
        self.pool = base.add(pool).cast();
        self.pool.write(None);
        self.source = base.add(source).cast();
        self.source.write(None);
        if self.model.expert_requirements()?.is_some() {
            self.held_experts = base.add(held_experts).cast();
        }
        for i in 0..SLOTS {
            self.slots.add(i).write(Allocation::new());
        }
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        for i in 0..self.copy_capacity {
            self.copies.add(i).write(DmaCopy {
                source: 0,
                destination: 0,
                release: 0,
                bytes: 0,
                value: 0,
            });
        }
        // NativeContext v2 contains no driver windows. Lease new disjoint 4GiB
        // apertures in the actual private VA broker; original context methods in
        // the first model Program bind them. They consume no physical data backing.
        // A model whose code was captured with its own windows keeps them: the
        // same apertures are reserved where its constants name them, the local
        // one up to the shared one when they are closer than 4 GiB.
        match self.model.driver_windows() {
            None => {
                for w in &mut self.windows {
                    *w = Some(space.reserve(1 << 32, 1 << 32).map_err(|e| {
                        self.mmu_error = Some(e);
                        Error::Capacity
                    })?);
                }
            }
            Some(windows) => {
                let local_end = windows
                    .local
                    .checked_add(1 << 32)
                    .ok_or(Error::Invalid)?
                    .min(if windows.shared > windows.local {
                        windows.shared
                    } else {
                        u64::MAX
                    });
                let ranges = [
                    (windows.local, local_end - windows.local),
                    (windows.shared, 1u64 << 32),
                ];
                for (w, (address, bytes)) in self.windows.iter_mut().zip(ranges) {
                    *w = Some(
                        space
                            .reserve_at(crate::memory::Range { address, bytes }, 4096)
                            .map_err(|e| {
                                self.mmu_error = Some(e);
                                Error::Capacity
                            })?,
                    );
                }
            }
        }
        self.templates = Some(
            RamBuffer::allocate(4, page(self.templates_bytes as u64)?, 4096)
                .map_err(|_| Error::Capacity)?,
        );
        self.zero =
            Some(RamBuffer::allocate(4, ZERO_BYTES, ZERO_BYTES).map_err(|_| Error::Capacity)?);
        ptr::write_bytes(
            self.zero.as_ref().unwrap().pointer(),
            0,
            ZERO_BYTES as usize,
        );
        let words = self
            .copy_capacity
            .checked_mul(11)
            .and_then(|n| n.checked_add(6))
            .filter(|n| *n < (1 << 21))
            .ok_or(Error::Capacity)?;
        let command_bytes = page(
            words
                .checked_mul(4)
                .and_then(|n| n.checked_add(4))
                .ok_or(Error::Capacity)? as u64,
        )?;
        self.command =
            Some(RamBuffer::allocate(4, command_bytes, 4096).map_err(|_| Error::Capacity)?);
        let input_backing = self
            .input_bytes
            .checked_add(ZERO_BYTES as usize - 1)
            .map(|n| n & !(ZERO_BYTES as usize - 1))
            .ok_or(Error::Capacity)?;
        // A model that declares no native inputs or metadata (Flash: its
        // argument views are its Live port's own arrays) gets no backing,
        // mapping or initialization for them; only declared parts exist.
        if input_backing != 0 {
            self.input_arena = Some(
                RamBuffer::allocate(4, input_backing as u64, ZERO_BYTES)
                    .map_err(|_| Error::Capacity)?,
            );
        }
        let native_backing = self
            .native_source_bytes
            .checked_add(ZERO_BYTES - 1)
            .map(|n| n & !(ZERO_BYTES - 1))
            .ok_or(Error::Capacity)?;
        if native_backing != 0 {
            self.native_arena = Some(
                RamBuffer::allocate(4, native_backing, ZERO_BYTES).map_err(|_| Error::Capacity)?,
            );
        }
        self.readback_arena = Some(
            RamBuffer::allocate(4, page(u64::from(self.model.facts().batch) * 8)?, 4096)
                .map_err(|_| Error::Capacity)?,
        );
        if let Some(arena) = self.input_arena.as_ref() {
            ptr::write_bytes(arena.pointer(), 0, self.input_bytes);
        }
        if let Some(arena) = self.native_arena.as_ref() {
            ptr::write_bytes(arena.pointer(), 0, self.native_source_bytes as usize);
        }
        for i in 0..self.model.facts().batch as usize {
            self.readback_arena
                .as_ref()
                .unwrap()
                .pointer()
                .cast::<i64>()
                .add(i)
                .write(-1);
        }
        let pool = if let Some(held) = self.reserved.as_mut() {
            let backing = held.backing.take().ok_or(Error::State)?;
            match objects::with_memory(|memory| Pool::from_backing(memory, backing)) {
                Ok(pool) => pool,
                Err((error, backing)) => {
                    held.backing = Some(backing);
                    self.mmu_error = Some(error);
                    return Err(Error::Capacity);
                }
            }
        } else {
            objects::with_memory(|m| {
                let backing = KvBacking::reserve(
                    m,
                    self.kv_tier,
                    self.kv_bytes,
                    ZERO_BYTES,
                    self.kv_tokens,
                    self.kv_page_tokens,
                )?;
                Pool::from_backing(m, backing).map_err(|(error, backing)| {
                    let _ = backing.retire(m);
                    error
                })
            })
            .map_err(|error| {
                self.mmu_error = Some(error);
                Error::Capacity
            })?
        };
        self.pool.write(Some(pool));
        for i in 0..MAPS {
            if self.absent(i) {
                continue;
            }
            if i == 4 {
                self.reserve_kv(space)?;
                #[cfg(feature = "demand-faults")]
                self.declare_tail()?;
                continue;
            }
            if i == 1 {
                self.reserve_local(space)?;
                continue;
            }
            let (id, _bytes, align) = if i == 8 {
                let bytes = page(self.native_bytes)?;
                let id = space
                    .allocate(Kind::Tensor, Tier::Vram, bytes, 4096)
                    .map_err(|e| {
                        self.mmu_error = Some(e);
                        Error::Capacity
                    })?;
                (id, bytes, 4096)
            } else {
                let ram = match i {
                    0 => self.templates.as_ref().unwrap(),
                    2 => self.zero.as_ref().unwrap(),
                    5 => self.input_arena.as_ref().unwrap(),
                    6 => self.native_arena.as_ref().unwrap(),
                    7 => self.readback_arena.as_ref().unwrap(),
                    _ => self.command.as_ref().unwrap(),
                };
                (
                    ram.object(),
                    ram.physical().bytes,
                    if matches!(i, 2 | 5 | 6) {
                        ZERO_BYTES
                    } else {
                        4096
                    },
                )
            };
            let slot = &mut *self.slots.add(i);
            slot.id = Some(id);
            slot.reservation = Some(space.reserve_object(id, align).map_err(|e| {
                self.mmu_error = Some(e);
                Error::Capacity
            })?);
        }
        if let Some(requirements) = self.resource_progress.prepare_requirements() {
            match prepare::PrepareBackings::allocate(requirements, space) {
                Ok((owner, objects)) => {
                    self.prepare_backings = Some(owner);
                    self.resource_progress
                        .realize_prepare(objects, &self.resource_budget)?;
                }
                Err((error, owner)) => {
                    self.prepare_backings = Some(owner);
                    return Err(error);
                }
            }
        }
        Ok(())
    }
    fn own(&self) -> usize {
        self.upstream.len() + self.tensors.len()
    }
    /// One shader-local VA run over Program Objects. The extent allocation
    /// and room query use the same split rule, before any mapping is posted.
    unsafe fn reserve_local(&mut self, space: &mut Space<'_>) -> Result<()> {
        let (ids, count) = objects::with_memory(|memory| {
            super::retirement::allocate_extents(
                memory,
                Tier::Vram,
                Kind::Program,
                self.local_bytes,
                ZERO_BYTES,
            )
        })
        .map_err(|e| {
            self.mmu_error = Some(e);
            Error::Capacity
        })?;
        let first = ids[0].ok_or(Error::State)?;
        let mut found = [first; LOCAL_EXTENTS];
        self.local_count = count;
        for (k, id) in ids.into_iter().take(count).enumerate() {
            let id = id.ok_or(Error::State)?;
            found[k] = id;
            self.local_extents[k] = objects::with_memory(|m| m.get(id))
                .map_err(|_| Error::Stale)?
                .bytes;
            (*self.slots.add(local_slot(k))).adopt(id)?;
        }
        let mut reservations = core::array::from_fn::<_, LOCAL_EXTENTS, _>(|_| None);
        space
            .reserve_run(&found[..count], ZERO_BYTES, &mut reservations)
            .map_err(|e| {
                self.mmu_error = Some(e);
                Error::Capacity
            })?;
        for (k, reservation) in reservations.into_iter().take(count).enumerate() {
            (*self.slots.add(local_slot(k))).reservation = reservation;
        }
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        crate::log::note(
            b"ROLE_NATIVE_LOCAL placed instance=",
            &[
                (b"", self.instance),
                (b" bytes=", self.local_bytes),
                (b" extents=", count as u64),
            ],
        );
        Ok(())
    }
    unsafe fn map_local(
        &mut self,
        space: &mut Space<'_>,
    ) -> core::result::Result<bool, (memory::Error, bool, usize)> {
        for k in 0..self.local_count {
            let at = local_slot(k);
            let slot = &mut *self.slots.add(at);
            if slot.mapped.is_some() {
                continue;
            }
            match slot.map_step(space) {
                Ok(true) => {}
                Ok(false) => return Ok(false),
                Err((error, finish)) => return Err((error, finish, at)),
            }
        }
        Ok(true)
    }
    fn local_listed(&self) -> usize {
        self.local_count.saturating_sub(1)
    }
    unsafe fn local_mapped(&self) -> Result<MappedRange<'static>> {
        let more = core::slice::from_raw_parts(
            self.refs.add(self.own() + MAPS + self.kv_listed()),
            self.local_listed(),
        );
        MappedRange::over(self.mapping(1)?, more, 0, self.local_bytes).map_err(|_| Error::Invalid)
    }
    /// Reserve the KV's one VA range and hand each extent its Reservation at
    /// its offset (`Space::reserve_run`) in its slot (`kv_slot`). The slots
    /// name the extents first, so a refusal still retires them. A KV with a
    /// tail reserves its whole laid-out VA as slot 4's one Reservation: its
    /// heads map inside it (`map_kv`) and its tail is placed there on faults.
    unsafe fn reserve_kv(&mut self, space: &mut Space<'_>) -> Result<()> {
        let pool = (&*self.pool).as_ref().ok_or(Error::State)?;
        let extents = pool.extents();
        let mut ids = [extents[0].id; KV_EXTENTS];
        for (k, extent) in extents.iter().enumerate() {
            ids[k] = extent.id;
            self.kv_extents[k] = extent.bytes;
            self.kv_tiers[k] = extent.location.tier;
            (*self.slots.add(kv_slot(k))).adopt(extent.id)?;
        }
        self.kv_count = extents.len();
        #[cfg(feature = "demand-faults")]
        if self.laid_tail().is_some() {
            let bytes = self.kv_layout.va_bytes()?;
            let reservation = space.reserve(bytes, ZERO_BYTES).map_err(|e| {
                self.mmu_error = Some(e);
                Error::Capacity
            })?;
            (*self.slots.add(4)).reservation = Some(reservation);
            return Ok(());
        }
        let mut reservations = [const { None }; KV_EXTENTS];
        space
            .reserve_run(&ids[..self.kv_count], ZERO_BYTES, &mut reservations)
            .map_err(|e| {
                self.mmu_error = Some(e);
                Error::Capacity
            })?;
        for (k, reservation) in reservations.into_iter().take(self.kv_count).enumerate() {
            (*self.slots.add(kv_slot(k))).reservation = reservation;
        }
        Ok(())
    }
    /// The KV tail this activation lays its pool out with (`KvLayout`), at
    /// VA 0: none by default.
    fn laid_tail(&self) -> Option<crate::gpu::page_tables::demand::KvTail> {
        #[cfg(feature = "demand-faults")]
        return self.kv_layout.tail();
        #[cfg(not(feature = "demand-faults"))]
        None
    }
    /// The KV tail this activation declared, at the KV's VA.
    fn declared(&self) -> Option<crate::gpu::page_tables::demand::KvTail> {
        #[cfg(feature = "demand-faults")]
        return self.tail.as_deref().map(|tail| tail.range());
        #[cfg(not(feature = "demand-faults"))]
        None
    }
    /// Declare the KV tail its layout has (`KvLayout`) at the KV's VA: the
    /// pool backs each plane's head and a fault places the rest. A declared
    /// tail lives in its own RAM with one Mapping slot for each extent it
    /// can place and each piece of the heads, and the run of them.
    #[cfg(feature = "demand-faults")]
    unsafe fn declare_tail(&mut self) -> Result<()> {
        use crate::gpu::page_tables::demand::{Declared, Tail};
        let Some(laid) = self.laid_tail() else {
            return Ok(());
        };
        let va = (*self.slots.add(4))
            .reservation
            .as_ref()
            .ok_or(Error::State)?
            .range()
            .address;
        let range = laid.at(va).map_err(|_| Error::Invalid)?;
        let declared = Declared::<TAIL_WORDS>::new(range).map_err(|_| Error::Capacity)?;
        let extents = usize::try_from(range.extents()).map_err(|_| Error::Capacity)?;
        let heads =
            usize::try_from(range.head_pieces(self.kv_count)).map_err(|_| Error::Capacity)?;
        let (tail, end) = region(
            0,
            1,
            size_of::<Tail<TAIL_WORDS>>(),
            align_of::<Tail<TAIL_WORDS>>(),
        )?;
        let (mapped, end) = region(
            end,
            extents + heads,
            size_of::<Option<Mapping>>(),
            align_of::<Option<Mapping>>(),
        )?;
        let (run, end) = region(
            end,
            extents + heads,
            size_of::<Option<&Mapping>>(),
            align_of::<Option<&Mapping>>(),
        )?;
        let alignment = align_of::<Tail<TAIL_WORDS>>()
            .max(align_of::<Option<Mapping>>())
            .max(align_of::<Option<&Mapping>>());
        let buffer =
            RamBuffer::allocate(4, end as u64, alignment as u64).map_err(|_| Error::Capacity)?;
        let slots = buffer.pointer().add(mapped).cast::<Option<Mapping>>();
        for i in 0..extents + heads {
            slots.add(i).write(None);
        }
        let listed = buffer.pointer().add(run).cast::<Option<&'static Mapping>>();
        for i in 0..extents + heads {
            listed.add(i).write(None);
        }
        let mut buffer = Some(buffer);
        match Tail::new(
            declared,
            core::slice::from_raw_parts_mut(slots, extents),
            core::slice::from_raw_parts_mut(slots.add(extents), heads),
            core::slice::from_raw_parts_mut(listed, extents + heads),
        ) {
            Ok(value) => {
                let at = buffer.as_ref().unwrap().pointer().add(tail).cast();
                ptr::write(at, value);
                self.tail = Some(&mut *at);
                self.tail_buffer = buffer;
                Ok(())
            }
            Err(_) => {
                super::retirement::buffer(&mut buffer)?;
                Err(Error::Invalid)
            }
        }
    }
    /// Place one drained fault of this activation's channel in the KV tail
    /// it declared (`Space::place_fault`); Outside while it declared none.
    /// # Safety
    /// The serialized owner pass, with this activation's Space.
    #[cfg(feature = "demand-faults")]
    pub(crate) unsafe fn serve_fault(
        &mut self,
        space: &mut Space<'_>,
        fault: crate::gpu::fault::Fault,
    ) -> memory::Result<crate::gpu::page_tables::demand::Served> {
        let Some(tail) = self.tail.as_deref_mut() else {
            return Ok(crate::gpu::page_tables::demand::Served::Outside);
        };
        let Some(pool) = self.pool.as_ref().and_then(Option::as_ref) else {
            return Ok(crate::gpu::page_tables::demand::Served::Outside);
        };
        space.place_fault(tail, pool, fault)
    }
    /// Advance the replay of the declared tail's placed extents one step
    /// (`Space::replay_faults`).
    /// # Safety
    /// As `serve_fault`.
    #[cfg(feature = "demand-faults")]
    pub(crate) unsafe fn replay_faults(&mut self, space: &mut Space<'_>) -> memory::Result<usize> {
        match self.tail.as_deref_mut() {
            Some(tail) => space.replay_faults(tail),
            None => Ok(0),
        }
    }
    /// Map the KV's extents, each at its offset in the KV's one VA range:
    /// `Ok(true)` once every extent's mapping is fenced. An error names the
    /// slot whose map, or its finish, the MMU refused. A declared tail maps
    /// the pool's extents as each plane's head instead
    /// (`Space::map_tail_heads`).
    unsafe fn map_kv(
        &mut self,
        space: &mut Space<'_>,
    ) -> core::result::Result<bool, (memory::Error, bool, usize)> {
        #[cfg(feature = "demand-faults")]
        if let Some(tail) = self.tail.as_deref_mut() {
            let pool = (&*self.pool)
                .as_ref()
                .ok_or((memory::Error::Invalid, false, 4))?;
            return space
                .map_tail_heads(tail, pool)
                .map_err(|error| (error, false, 4));
        }
        for k in 0..self.kv_count {
            let index = kv_slot(k);
            let slot = &mut *self.slots.add(index);
            if slot.mapped.is_some() {
                continue;
            }
            match slot.map_step(space) {
                Ok(true) => {}
                Ok(false) => return Ok(false),
                Err((error, finish)) => return Err((error, finish, index)),
            }
        }
        Ok(true)
    }
    /// How many of the KV's Mappings `fill_refs` lists after the format
    /// roles: its extents' after the first, or with a declared tail its
    /// heads' after the first.
    fn kv_listed(&self) -> usize {
        #[cfg(feature = "demand-faults")]
        if let Some(tail) = self.tail.as_deref() {
            return tail.head_count().saturating_sub(1);
        }
        self.kv_count.saturating_sub(1)
    }
    /// The Mappings of the KV's extents after its first, in VA order, where
    /// `fill_refs` keeps them: after the format roles.
    unsafe fn kv_more(&self) -> &'static [&'static Mapping] {
        core::slice::from_raw_parts(self.refs.add(self.own() + MAPS), self.kv_listed())
    }
    /// The KV's first Mapping, which format role 4 names: slot 4's, or a
    /// declared tail's first head.
    unsafe fn kv_first(&self) -> Result<&'static Mapping> {
        #[cfg(feature = "demand-faults")]
        if let Some(tail) = self.tail.as_deref() {
            return tail.mappings().first().copied().ok_or(Error::State);
        }
        self.mapping(4)
    }
    /// The KV's one range over its Mappings, from its first: its extents' in
    /// VA order, or with a declared tail the KV's whole laid-out VA over the
    /// heads' and each placed extent's Mapping (`MappedRange::sparse`).
    unsafe fn kv_mapped(&self) -> Result<MappedRange<'static>> {
        #[cfg(feature = "demand-faults")]
        if let Some(tail) = self.tail.as_deref() {
            let (first, more) = tail.mappings().split_first().ok_or(Error::State)?;
            return MappedRange::sparse(*first, more, self.kv_layout.va_bytes()?)
                .map_err(|_| Error::Invalid);
        }
        MappedRange::over(self.mapping(4)?, self.kv_more(), 0, self.kv_bytes)
            .map_err(|_| Error::Invalid)
    }
    /// A slot the model declared no bytes for: the input arena (5), the
    /// native arena (6) and the native metadata destination (8).
    fn absent(&self, i: usize) -> bool {
        (i == 5 && self.input_bytes == 0)
            || (i == 6 && self.native_source_bytes == 0)
            || (i == 8 && self.native_bytes == 0)
    }
    unsafe fn mapping(&self, i: usize) -> Result<&'static Mapping> {
        (*self.slots.add(i))
            .mapped
            .as_ref()
            .map(|m| m.mapping())
            .ok_or(Error::State)
    }
    /// The exact leased special windows; not physical pointers or topology facts.
    pub fn windows(&self) -> Result<DriverWindows> {
        Ok(DriverWindows {
            local: self.windows[0]
                .as_ref()
                .ok_or(Error::State)?
                .range()
                .address,
            shared: self.windows[1]
                .as_ref()
                .ok_or(Error::State)?
                .range()
                .address,
        })
    }
    /// Original LocalStorage contract over its retained actual backing Mapping.
    pub fn local(&self) -> Result<LocalStorage> {
        unsafe {
            let m = self.local_mapped()?;
            Ok(LocalStorage {
                address: m.address(),
                bytes: m.bytes(),
                bytes_per_thread: self.local_thread,
                tpc_slots: 512,
            })
        }
    }
    /// One map/fence or original initialization Step action per owner pass.
    pub fn poll(
        &mut self,
        body: Option<&mut Placed>,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let r = unsafe {
            if matches!(
                self.state_phase,
                StatePhase::RestoreMap | StatePhase::RestoreCopy
            ) {
                self.advance_restore(body, space)
            } else {
                self.advance(body, space)
            }
        };
        if let Err(e) = r {
            self.failed = Some(e);
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        r
    }
    unsafe fn advance(&mut self, body: Option<&mut Placed>, space: &mut Space<'_>) -> Result<bool> {
        if let Some(owner) = self.prepare_backings.as_mut() {
            if !owner.poll(space)? {
                return Ok(false);
            }
        }
        while self.mapped < MAPS {
            if self.absent(self.mapped) {
                self.mapped += 1;
                continue;
            }
            let index = self.mapped;
            let step = if index == 1 {
                self.map_local(space)
            } else if index == 4 {
                self.map_kv(space)
            } else {
                (*self.slots.add(index))
                    .map_step(space)
                    .map_err(|(e, finish)| (e, finish, index))
            };
            if matches!(step, Err((memory::Error::Capacity, false, _)))
                && self.map_waiting.is_none()
            {
                let slot = &*self.slots.add(index);
                super::retirement::refusal(
                    c"state_map_wait",
                    memory::Error::Capacity,
                    slot.id,
                    slot.id
                        .and_then(|id| objects::with_memory(|m| m.get(id)).ok())
                        .map_or(0, |object| object.bytes),
                );
            }
            match mapping_progress(&mut self.map_waiting, step) {
                Ok(true) => self.mapped += 1,
                Ok(false) => return Ok(false),
                Err((e, finish, index)) => {
                    self.mmu_error = Some(e);
                    let slot = &*self.slots.add(index);
                    let bytes = slot
                        .id
                        .and_then(|id| objects::with_memory(|m| m.get(id)).ok())
                        .map_or(0, |o| o.bytes);
                    super::retirement::refusal(
                        if finish {
                            c"state_map_finish"
                        } else {
                            c"state_map"
                        },
                        e,
                        slot.id,
                        bytes,
                    );
                    return Err(Error::Engine);
                }
            }
        }
        if self.joined {
            let body = body.ok_or(Error::State)?;
            if !self.appended {
                self.prepare_step(Some(&mut *body))?;
            }
            body.step_pass()?;
            let Some((device, step)) = body.take_gpu_step()? else {
                return Ok(false);
            };
            let node = step.completed_node(self.node)?;
            if !matches!(node.op,Op::Gpu{program,segment:0,bindings}if program==self.model.facts().key&&bindings==self.id)
            {
                return Err(Error::Stale);
            }
            self.device = Some(device);
            self.activation = Some(Fenced::of(&step)?);
            self.attach_model_views()?;
            self.commit_initial()?;
            if self.held_experts.is_null() {
                self.resource_progress.mark_ready()?;
            }
            self.done = true;
            return Ok(true);
        }
        if self.step.is_none() {
            self.prepare_step(None)?;
        }
        let step = self.step.as_mut().unwrap();
        let device = self.device.as_mut().ok_or(Error::State)?;
        if let Some(c) = device.poll()? {
            step.complete(0, c)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [device])?;
            return Ok(false);
        }
        let n = step.drained_node(0)?;
        if step.id() != self.id
            || !step.batch().is_empty()
            || n.device != 0
            || !matches!(n.op,Op::Gpu{program,segment:0,bindings}if program==self.model.facts().key&&bindings==self.id)
        {
            return Err(Error::Stale);
        }
        self.attach_model_views()?;
        self.commit_initial()?;
        if self.held_experts.is_null() {
            self.resource_progress.mark_ready()?;
        }
        self.done = true;
        Ok(true)
    }
    /// The initial state is the first committed Version of record.
    fn commit_initial(&mut self) -> Result<()> {
        if unsafe { crate::memory::state::initialize(&mut self.state_version) } != 0 {
            return Err(Error::Capacity);
        }
        Ok(())
    }
    unsafe fn attach_model_views(&mut self) -> Result<()> {
        // Only this actual whole initialization Step may expose the original
        // KV source and initialize fresh logical Versions on later reserve.
        let memory = objects::with_memory(|m| m as *mut _);
        let pool: &'static mut Pool = (&mut *self.pool).as_mut().ok_or(Error::State)?;
        let source = Source::after_pool_init(memory, pool).map_err(|e| {
            self.mmu_error = Some(e);
            Error::Invalid
        })?;
        self.source.write(Some(source));
        let broker: &'static mut Source = (&mut *self.source).as_mut().unwrap();
        if let Some(arena) = self.input_arena.as_ref() {
            self.model.initialize_inputs(
                MappedRange::new(self.mapping(5)?, 0, self.input_bytes as u64)
                    .map_err(|_| Error::Invalid)?,
                core::slice::from_raw_parts_mut(
                    arena.pointer().cast::<u64>(),
                    self.input_bytes.div_ceil(8),
                ),
                broker,
            )?;
        }
        if self.native_bytes != 0 {
            let source = self.native_arena.as_ref().map(|native| {
                Ok::<_, Error>((
                    MappedRange::new(self.mapping(6)?, 0, self.native_source_bytes)
                        .map_err(|_| Error::Invalid)?,
                    core::slice::from_raw_parts(
                        native.pointer().cast::<UnsafeCell<u8>>(),
                        self.native_source_bytes as usize,
                    ),
                ))
            }).transpose()?;
            self.model.initialize_metadata(
                source,
                MappedRange::new(self.mapping(8)?, 0, self.native_bytes)
                    .map_err(|_| Error::Invalid)?,
                self.kv_mapped()?,
            )?;
        }
        let readback = self.readback_arena.as_ref().unwrap();
        self.model.initialize_output(
            MappedRange::new(self.mapping(7)?, 0, u64::from(self.model.facts().batch) * 8)
                .map_err(|_| Error::Invalid)?,
            core::slice::from_raw_parts(
                readback.pointer().cast::<UnsafeCell<i64>>(),
                self.model.facts().batch as usize,
            ),
        )?;
        Ok(())
    }
    unsafe fn fill_refs(&mut self) -> Result<()> {
        for (i, m) in self.upstream.iter().enumerate() {
            self.refs.add(i).write(*m);
        }
        let own = self.own();
        for (i, m) in self.tensors.iter().enumerate() {
            self.refs.add(self.upstream.len() + i).write(*m);
        }
        for i in 0..MAPS {
            // Positions are fixed (`maps[own]` is the templates); an absent
            // slot repeats the templates mapping, which is retained anyway.
            let m = if self.absent(i) {
                self.mapping(0)?
            } else if i == 4 {
                self.kv_first()?
            } else {
                self.mapping(i)?
            };
            self.refs.add(own + i).write(m);
        }
        // Every local extent remains in the same binding/Submissions, after
        // the KV's extra mappings. Format role positions stay unchanged.
        for k in 1..self.local_count {
            self.refs
                .add(own + MAPS + self.kv_listed() + k - 1)
                .write(self.mapping(local_slot(k))?);
        }
        // A declared tail's heads after its first follow (`kv_more`).
        #[cfg(feature = "demand-faults")]
        if let Some(tail) = self.tail.as_deref() {
            let heads = tail.mappings().iter().skip(1).take(self.kv_listed());
            for (k, m) in heads.enumerate() {
                self.refs.add(own + MAPS + k).write(*m);
            }
            return Ok(());
        }
        // The KV's extents after its first follow, in VA order (`kv_more`).
        for k in 1..self.kv_count {
            self.refs
                .add(own + MAPS + k - 1)
                .write(self.mapping(kv_slot(k))?);
        }
        Ok(())
    }
    unsafe fn prepare_step(&mut self, body: Option<&mut Placed>) -> Result<()> {
        self.fill_refs()?;
        let own = self.own();
        let maps: &'static [&'static Mapping] = core::slice::from_raw_parts(
            self.refs,
            own + MAPS + self.kv_listed() + self.local_listed(),
        );
        let windows = self.windows()?;
        let templates = self.templates.as_ref().unwrap();
        let mut offset = 0;
        // Only the genuine Uploaded owner constructs kernel templates/functions.
        for i in 0..self.uploaded.layout().modules {
            let info = self.uploaded.module(i).map_err(|e| {
                self.entry_error = Some(e);
                Error::Invalid
            })?;
            if info.source.function_only {
                let f = self.uploaded.function(i).map_err(|e| {
                    self.entry_error = Some(e);
                    Error::Invalid
                })?;
                self.functions.add(self.function_count).write(f);
                self.function_count += 1;
            } else {
                let (start, end) = region(offset, 1, info.template_bytes, 256)?;
                offset = end;
                let cpu = core::slice::from_raw_parts_mut(
                    templates.pointer().add(start),
                    info.template_bytes,
                );
                let entry = self
                    .uploaded
                    .entry(i, cpu, maps[own].virtual_address() + start as u64, &windows)
                    .map_err(|e| {
                        self.entry_error = Some(e);
                        Error::Invalid
                    })?;
                self.entries.add(self.entry_count).write(entry);
                self.entry_count += 1;
            }
        }
        if offset != self.templates_bytes {
            return Err(Error::Stale);
        }
        let registry = Registry {
            entries: core::slice::from_raw_parts(self.entries, self.entry_count),
            functions: core::slice::from_raw_parts(self.functions, self.function_count),
        };
        self.model.validate_registry(registry).map_err(|e| {
            self.entry_error = Some(e);
            Error::Invalid
        })?;
        self.local()?.layout().map_err(|e| {
            self.entry_error = Some(e);
            Error::Invalid
        })?;
        let command = self.command.as_ref().unwrap();
        let signal_offset = command.physical().bytes - 4;
        let signal = &*command
            .pointer()
            .add(signal_offset as usize)
            .cast::<UnsafeCell<u32>>();
        ptr::write_volatile(signal.get(), 0);
        let release = maps[own + 3].virtual_address() + signal_offset;
        let mut next = 0;
        let copies = self.copies;
        let mut zero = |destination: u64, bytes: u64| {
            let mut offset = 0;
            while offset < bytes {
                let count = (bytes - offset).min(ZERO_BYTES) as u32;
                copies.add(next).write(DmaCopy {
                    source: maps[own + 2].virtual_address(),
                    destination: destination + offset,
                    release,
                    bytes: count,
                    value: 1,
                });
                offset += count as u64;
                next += 1;
            }
        };
        zero(maps[own + 1].virtual_address(), self.local_bytes);
        // A declared tail's KV is backed at each plane's head only.
        match self.declared() {
            Some(tail) => {
                for plane in 0..tail.planes() {
                    let (start, end) = tail.head(plane);
                    zero(start, end - start);
                }
            }
            None => zero(maps[own + 4].virtual_address(), self.kv_bytes),
        }
        if next != self.copy_count {
            return Err(Error::Stale);
        }
        let words = dma::batch(
            core::slice::from_raw_parts(self.copies, self.copy_count),
            core::slice::from_raw_parts_mut(
                command.pointer().cast::<u32>(),
                signal_offset as usize / 4,
            ),
        )
        .map_err(|e| {
            self.entry_error = Some(e);
            Error::Invalid
        })?;
        self.submit_copy(maps, words as u32, signal, body)
    }
    unsafe fn submit_copy(
        &mut self,
        maps: &'static [&'static Mapping],
        words: u32,
        signal: &'static UnsafeCell<u32>,
        body: Option<&mut Placed>,
    ) -> Result<()> {
        let own = self.own();
        let key = Key {
            program: self.model.facts().key,
            segment: 0,
            bindings: self.id,
        };
        let submission =
            Submission::copy(key, maps[own + 3].virtual_address(), words, signal, 1, maps)?;
        if self.joined {
            let body = body.ok_or(Error::State)?;
            body.prepare_gpu(submission)?;
            let device = body.gpu_device();
            self.node = body.append_gpu_op(Node {
                device,
                op: Op::Gpu {
                    program: key.program,
                    segment: 0,
                    bindings: key.bindings,
                },
                after: &[],
            })?;
            body.seal_gpu()?;
            self.appended = true;
            return Ok(());
        }
        let Taken {
            id,
            rm_handle,
            compute,
            channel,
        } = self.taken.take().ok_or(Error::State)?;
        let device = match GpuDevice::new(
            channel,
            &[],
            core::slice::from_raw_parts_mut(self.flights, self.depth),
        ) {
            Ok(d) => d,
            Err((e, channel)) => {
                self.taken = Some(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                });
                return Err(e);
            }
        };
        self.device = Some(device);
        self.device.as_mut().unwrap().prepare(submission)?;
        self.step = Some(Step::new(
            self.id,
            &[Node {
                device: 0,
                op: Op::Gpu {
                    program: key.program,
                    segment: 0,
                    bindings: key.bindings,
                },
                after: &[],
            }],
            &[],
        )?);
        Ok(())
    }
    /// Actual retained registry only after all templates and local data fences.
    pub fn registry(&self) -> Result<Registry<'static>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        unsafe {
            Ok(Registry {
                entries: core::slice::from_raw_parts(self.entries, self.entry_count),
                functions: core::slice::from_raw_parts(self.functions, self.function_count),
            })
        }
    }
    /// Exact original model; this reference creates no Instance or admission.
    pub fn model(&self) -> &'static dyn Model<'static> {
        self.model
    }
    /// Original immutable Mapping references for final Binding validation:
    /// the format roles, then the KV's extents after its first.
    pub fn mappings(&self) -> Result<&'static [&'static Mapping]> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        unsafe {
            Ok(core::slice::from_raw_parts(
                self.refs,
                self.own() + MAPS + self.kv_listed() + self.local_listed(),
            ))
        }
    }
    pub(crate) fn access_channel(&self, binding: &crate::gpu::fault::Binding) -> bool {
        self.done && self.failed.is_none() && binding.channel == self.rm_handle as u64
    }
    /// Original retained KV mapping and pin, supplied only by an active domain
    /// sampling epoch. Observations accumulate here while a Step is in flight;
    /// the Instance publishes a read-only policy row at its existing hook.
    /// # Safety
    /// The same Space/channel and current clear/drain epoch supplied this event.
    pub(crate) unsafe fn observe_access(
        &mut self,
        event: crate::gpu::access::Event,
        binding: &crate::gpu::fault::Binding,
        configuration: crate::gpu::access::Configuration,
        epoch: u64,
    ) -> Result<Option<crate::memory::access::Usage>> {
        if !self.access_channel(binding) {
            return Ok(None);
        }
        // Each KV extent's own Mapping; the one holding the event records it.
        for k in 0..self.kv_count {
            let mapping = match self.mapping(kv_slot(k)) {
                Ok(mapping) => mapping,
                Err(_) => return Ok(None),
            };
            // NVIDIA's UVM GPU notification path clears these entries as MIMC;
            // use that observed CONFIG field, not a fixed 64 KiB/2 MiB assumption.
            let usage = objects::with_memory(|memory| {
                crate::memory::access::observe(
                    memory,
                    &mut self.kv_usage,
                    mapping,
                    event,
                    binding,
                    configuration.mimc_granule_bytes(),
                    epoch,
                )
            })
            .map_err(|_| Error::Invalid)?;
            if usage.is_some() {
                return Ok(usage);
            }
        }
        Ok(None)
    }
    /// Select and charge growth from actual pending demand and free Memory.
    /// NoSpace leaves the initialized pool untouched and names what it
    /// lacks, which the owner asks the one reclaim path for
    /// (`Retained::grow_room`).
    /// This capability is not a mapped/initialized state or Ready Instance.
    /// KV its Instance's VRAM share cannot hold beside what the activation
    /// keeps starts in RAM (`growth_over_share`).
    pub(crate) fn reserve_growth(
        &self,
        reserved_tokens: u64,
        pending: u64,
        largest: u64,
    ) -> Result<Growth> {
        if !self.done || self.failed.is_some() || pending == 0 {
            return Ok(Growth::Unneeded);
        }
        let wanted = reserved_tokens
            .checked_add(pending)
            .ok_or(Error::Capacity)?;
        // The waiting demand is a sum over requests that may each fit while
        // the sum fits no layout: a growth asks at most for the largest one
        // (agentx-27b-modelos: 1,004,316 tokens against 262,144, 47 lines of
        // layout_wait with the pool already at 262,144).
        let ceiling = self.state_ceiling();
        let mut lacking = Growth::Unneeded;
        for target in Self::growth_targets(wanted, self.kv_tokens, ceiling)
            .into_iter()
            .flatten()
        {
            let layout = match self.model.state_layout_for_tokens(target) {
                Ok(layout) if layout.kv_tokens > self.kv_tokens => layout,
                Ok(_) | Err(Error::Capacity) => {
                    #[cfg(target_os = "none")]
                    {
                        crate::log::puts(c"ROLE_STATE_GROWTH layout_wait instance=");
                        unsafe { crate::log::role_hex(self.instance) };
                        crate::log::puts(c" tokens=");
                        unsafe { crate::log::role_hex(u64::from(target)) };
                        crate::log::puts(c" current=");
                        unsafe { crate::log::role_hex(u64::from(self.kv_tokens)) };
                        crate::log::puts(c"\n");
                    }
                    continue;
                }
                Err(error) => return Err(error),
            };
            let layout = KvLayout::over(self.model, layout)?;
            // The Instance's VRAM share (design.md 6, quote 186; 0 names none).
            // Serialized with the registry owner, as this owner pass is.
            let share =
                unsafe { crate::engine::owner::registry::vram_share(self.instance) }.unwrap_or(0);
            let first = if self.growth_over_share(layout, share)? {
                Tier::Ram
            } else {
                Tier::Vram
            };
            // Concurrency past the share waits for owned Requests to give
            // their KV back; only a request the pool cannot hold grows into
            // RAM (`growth_may_use_ram`).
            if first == Tier::Ram && !Self::growth_may_use_ram(largest, self.kv_tokens) {
                continue;
            }
            match Self::reserve_state_layout_in(
                self.model.facts().key,
                layout,
                Some(self.instance),
                first,
            )? {
                Some(reserved) => return Ok(Growth::Reserved(reserved)),
                None => {
                    if let Some(extended) = self.reserve_extension(layout, first)? {
                        return Ok(Growth::Reserved(extended));
                    }
                    lacking = Growth::Lacking {
                        tokens: layout.state.kv_tokens,
                        bytes: layout.backing()?,
                    }
                }
            }
        }
        Ok(lacking)
    }
    /// A growth to `layout` that no tier holds whole beside the KV it
    /// replaces keeps that KV's extents and adds only the bytes past them,
    /// in their tier. The 27B's state is a fixed GDN prefix before its K/V
    /// planes, and a growth reserved all of it again: RQ1-large count-2 on
    /// 3516b06f9 refused 48,150 tokens, 8.95 GB, with 1.32 GB of VRAM and
    /// 1.97 GB of RAM free beside its held 8.28 GB, where 0.66 GB more held
    /// it (bench-rq1-large-count-2-modelos-sample20-1795865769321435887); the
    /// AgentX and RQ5 27B samples waited for 8.95 GB with 2.6 GB and 4.4 GB
    /// free. A growth applies drained and its wake zeroes the state, so the
    /// kept extents carry nothing over (`Resources::keep_kv`). A KV in VRAM
    /// past its Instance's share (`first` is RAM) or over two tiers, or with
    /// a declared tail, does not extend.
    fn reserve_extension(&self, layout: KvLayout, first: Tier) -> Result<Option<ReservedState>> {
        #[cfg(feature = "demand-faults")]
        if layout.tail().is_some() || self.laid_tail().is_some() {
            return Ok(None);
        }
        let count = self.kv_count;
        if count == 0 || count >= KV_EXTENTS {
            return Ok(None);
        }
        let tier = self.kv_tiers[0];
        let extents = &self.kv_extents[..count];
        if self.kv_tiers[..count].iter().any(|&t| t != tier)
            || extents
                .iter()
                .any(|&bytes| bytes == 0 || bytes % ZERO_BYTES != 0)
            || (tier == Tier::Vram && first == Tier::Ram)
        {
            return Ok(None);
        }
        let held: u64 = extents.iter().sum();
        let bytes = layout.backing()?;
        if bytes <= held {
            return Ok(None);
        }
        match unsafe {
            objects::with_memory(|m| {
                KvBacking::reserve_extension(m, tier, bytes - held, ZERO_BYTES, count)
            })
        } {
            Ok(extra) => {
                #[cfg(target_os = "none")]
                {
                    crate::log::puts(c"ROLE_STATE_GROWTH extends instance=");
                    unsafe { crate::log::role_hex(self.instance) };
                    crate::log::puts(c" tokens=");
                    unsafe { crate::log::role_hex(u64::from(layout.state.kv_tokens)) };
                    crate::log::puts(c" held=");
                    unsafe { crate::log::role_hex(held) };
                    crate::log::puts(c" added=");
                    unsafe { crate::log::role_hex(extra.bytes()) };
                    crate::log::puts(c" tier=");
                    unsafe { crate::log::role_hex(tier as u64) };
                    crate::log::puts(c"\n");
                }
                Ok(Some(ReservedState {
                    key: self.model.facts().key,
                    layout,
                    backing: Some(extra),
                    kept: count,
                    in_place: true,
                }))
            }
            Err(memory::Error::NoSpace | memory::Error::Capacity | memory::Error::Invalid) => {
                Ok(None)
            }
            Err(_) => Err(Error::Engine),
        }
    }
    /// Whether a growth past the Instance's VRAM share, which starts in RAM,
    /// may be reserved: only when the largest single request waiting for it
    /// (`largest`) cannot run in the pool it holds (`capacity` tokens). Every
    /// decode Step reads the whole KV, and from RAM it reads it over PCIe:
    /// RQ1 count-6 on a45bbdd0d grew a 0.6B pool from 8,192 to 53,734 tokens
    /// for its backlog, past its 2.5 GB share into RAM, and its median time
    /// per output token rose to 368 ms against 15.7 ms for its fixed-share
    /// twin, whose pools stayed at 8,192 tokens. Concurrency past the share
    /// waits for owned Requests to give their KV back, as there.
    pub(crate) fn growth_may_use_ram(largest: u64, capacity: u32) -> bool {
        largest > u64::from(capacity)
    }
    /// The state sizes a growth tries, in order: twice the current pool (it
    /// amortizes repeated growth), then the demand itself when that is
    /// smaller. With the doubled size alone, an AgentX turn on the 27B asked
    /// for 262,144 tokens (17 GB) and waited for good while its own demand
    /// had backing (bench-agentx-27b-modelos-1795651445017431891). Both
    /// stop at `ceiling`, the largest layout (`state_ceiling`); with the
    /// pool already there, none.
    pub(crate) fn growth_targets(wanted: u64, current: u32, ceiling: u32) -> [Option<u32>; 2] {
        let exact = wanted.min(u64::from(ceiling)) as u32;
        if exact <= current {
            return [None, None];
        }
        let doubled = wanted
            .max(u64::from(current).saturating_mul(2))
            .min(u64::from(ceiling)) as u32;
        if doubled > exact {
            [Some(doubled), Some(exact)]
        } else {
            [Some(exact), None]
        }
    }
    /// The most KV tokens the model lays out for this Image (its envelope,
    /// `kv_slots - 1`), and never less than the pool it holds: no growth
    /// asks past it, and a request whose own prompt and output take more
    /// can never run (`Instance::admit` refuses it). A model whose state is
    /// fixed lays out only its pool.
    pub(crate) fn state_ceiling(&self) -> u32 {
        let envelope = self.model.facts().kv_slots.saturating_sub(1);
        match self.model.state_layout_for_tokens(envelope) {
            Ok(layout) => layout.kv_tokens.max(self.kv_tokens),
            Err(_) => self.kv_tokens,
        }
    }
    /// Charge the existing replacement-state capability from a layout the
    /// original model queried. A cold wake has no old pool to retain or copy.
    /// This reserves backing only; initialization and MMU fences stay with
    /// the same Resources construction below. The reservation starts at
    /// `first`: a native activation starts at RAM when its Instance's VRAM
    /// share cannot hold the KV beside what the activation already holds
    /// (`kv_over_share`, and `growth_over_share` for a live growth).
    pub(crate) fn reserve_state_layout_in(
        key: u64,
        layout: KvLayout,
        _diagnostic_instance: Option<u64>,
        first: Tier,
    ) -> Result<Option<ReservedState>> {
        let bytes = layout.backing()?;
        let (tokens, granule) = (layout.state.kv_tokens, layout.state.page_tokens);
        // Allocation is the budget decision, before changing lifecycle state.
        match unsafe {
            objects::with_memory(|m| Self::reserve_state(m, bytes, tokens, granule, first))
        } {
            Ok(backing) => Ok(Some(ReservedState {
                key,
                layout,
                backing: Some(backing),
                kept: 0,
                in_place: false,
            })),
            Err(memory::Error::NoSpace | memory::Error::Capacity) => {
                #[cfg(target_os = "none")]
                if let Some(instance) = _diagnostic_instance {
                    crate::log::puts(c"ROLE_STATE_GROWTH backing_wait instance=");
                    unsafe { crate::log::role_hex(instance) };
                    crate::log::puts(c" tokens=");
                    unsafe { crate::log::role_hex(u64::from(tokens)) };
                    crate::log::puts(c" bytes=");
                    unsafe { crate::log::role_hex(bytes) };
                    for (tier, free, largest) in [
                        (Tier::Vram, c" vram_free=", c" vram_largest="),
                        (Tier::Ram, c" ram_free=", c" ram_largest="),
                    ] {
                        let stats = unsafe { objects::with_memory(|m| m.stats(tier)) };
                        crate::log::puts(free);
                        unsafe { crate::log::role_hex(stats.free_bytes) };
                        crate::log::puts(largest);
                        unsafe { crate::log::role_hex(stats.largest_free) };
                    }
                    crate::log::puts(c"\n");
                }
                Ok(None)
            }
            Err(error) => {
                let _ = error;
                Err(Error::Engine)
            }
        }
    }
    /// Use the KV's pool and MMU owner in the fastest tier, from `first`,
    /// that holds the requested state, in one extent or in pieces
    /// (`KvBacking::reserve_from`) mapped as one VA range. RAM remains
    /// directly GPU-addressable; it neither changes KV precision nor adds a
    /// swap/copy execution path.
    pub(crate) fn reserve_state<const O: usize, const R: usize>(
        memory: &mut memory::ObjectMemory<O, R>,
        bytes: u64,
        tokens: u32,
        granule: u32,
        first: Tier,
    ) -> memory::Result<KvBacking> {
        KvBacking::reserve_from(memory, first, bytes, ZERO_BYTES, tokens, granule)
    }
    /// The held growth reserved again in VRAM, by the rule a growth itself
    /// follows (`reserve_state`), when VRAM holds all of it; `None` keeps the
    /// held one (a KV is one tier, `KvBacking::reserve_from`). A growth is reserved while the KV it
    /// replaces still holds its VRAM, so with VRAM full it lands in RAM, and
    /// the park that applies it gives that VRAM back. agentx-27b-modelos on
    /// da73fecb9 kept the 27B's 262,144-token KV in 17 GB of RAM beside about
    /// 30 GB of free VRAM after that park, and every MTP round read it over
    /// PCIe (7,887 rounds in 5.8 hours).
    pub(crate) fn more_in_vram<const O: usize, const R: usize>(
        memory: &mut memory::ObjectMemory<O, R>,
        bytes: u64,
        tokens: u32,
        granule: u32,
        held: &KvBacking,
    ) -> Option<KvBacking> {
        let in_vram = |backing: &KvBacking| -> u64 {
            backing
                .extents()
                .iter()
                .filter(|extent| extent.location.tier == Tier::Vram)
                .map(|extent| extent.bytes)
                .sum()
        };
        let before = in_vram(held);
        if before >= held.bytes() {
            return None;
        }
        let fresh = Self::reserve_state(memory, bytes, tokens, granule, Tier::Vram).ok()?;
        if in_vram(&fresh) == fresh.bytes() {
            Some(fresh)
        } else {
            let _ = fresh.retire(memory);
            None
        }
    }
    /// Whether a native activation's KV of `state` goes straight to RAM: its
    /// Instance's VRAM share (design.md 6, quote 186), less the VRAM its
    /// weights, rotary table and code already hold and the local storage and
    /// metadata it still needs, cannot hold it. No share (0): never.
    pub(crate) fn kv_over_share(code: &Code<'c>, state: KvLayout, share: u64) -> Result<bool> {
        if share == 0 {
            return Ok(false);
        }
        let (_, _, local) = Self::device_layout(code, 0, &None)?;
        let [kv, local, metadata] = Self::device_bytes(state, local, false)?;
        let ids: alloc::vec::Vec<memory::ObjectId> = code
            .mappings()?
            .iter()
            .chain(code.tensors())
            .map(|mapping| mapping.object())
            .collect();
        let held = unsafe { objects::with_memory(|m| held_vram(m, &ids)) };
        Ok(kv_over_room(
            kv.bytes,
            [held, local.bytes, metadata.bytes],
            share,
        ))
    }
    /// Immutable resident backing besides KV, each original Object once.
    /// Use the same owner set for the share floor and growth admission: code,
    /// tensor targets, every shader-local extent and native metadata count;
    /// RAM buffers and the KV being replaced do not.
    pub(crate) fn fixed_vram_bytes(&self) -> u64 {
        unsafe {
            objects::with_memory(|memory| {
                Self::fixed_vram_in(
                    memory,
                    self.upstream
                        .iter()
                        .chain(self.tensors)
                        .map(|mapping| mapping.object())
                        .chain(self.metadata.as_ref().map(|buffer| buffer.object())),
                    (0..SLOTS).map(|index| (*self.slots.add(index)).id),
                )
            })
        }
    }
    pub(crate) fn fixed_vram_in<const O: usize, const R: usize>(
        memory: &memory::ObjectMemory<O, R>,
        kept: impl Iterator<Item = memory::ObjectId>,
        slots: impl Iterator<Item = Option<memory::ObjectId>>,
    ) -> u64 {
        held_vram(memory, &besides_kv(kept, slots))
    }
    /// Whether this live activation's KV grown to `state` goes straight to
    /// RAM: its Instance's VRAM `share` (design.md 6, quote 186), less the
    /// VRAM the activation keeps besides the KV the growth replaces (its
    /// code, weight and rotary mappings, its shader-local storage, native
    /// metadata and every other slot and buffer, each Object once), cannot
    /// hold it. No share (0): never.
    fn growth_over_share(&self, state: KvLayout, share: u64) -> Result<bool> {
        if share == 0 || !self.done {
            return Ok(false);
        }
        let kv = Self::device_bytes(state, self.local_bytes, false)?[0].bytes;
        let held = self.fixed_vram_bytes();
        Ok(kv_over_room(kv, [held, 0, 0], share))
    }
    /// The tokens this backing holds at activation, which a later wake
    /// backs again: its usable token capacity, or with a tail laid out at
    /// the envelope (whose token range is the pool's) the heads' tokens.
    pub(crate) fn kv_tokens(&self) -> u32 {
        #[cfg(feature = "demand-faults")]
        return self.kv_layout.backed_tokens();
        #[cfg(not(feature = "demand-faults"))]
        self.kv_tokens
    }
    /// The model's token reservation granule for owner demand accounting.
    pub(crate) fn kv_page_tokens(&self) -> u32 {
        self.kv_page_tokens
    }
    /// Physical rows including native slot-zero, within the Image's own limit.
    pub fn kv_slots(&self) -> u32 {
        self.kv_tokens + 1
    }
    /// Actual private initialized KV range over its extents' Mappings, one
    /// VA range from slot 4's, borrowed only after its full Step. With a
    /// declared tail it is the KV's laid-out VA over its heads and the
    /// extents its faults placed so far (`kv_mapped`).
    pub fn kv_range(&self) -> Result<MappedRange<'static>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        unsafe { self.kv_mapped() }
    }
    /// Model-requested per-layer K or V stride in that same range.
    pub fn kv_stride(&self) -> u64 {
        self.kv_stride
    }
    /// Exact charged KV bytes, not a completed Request or prefix claim.
    pub fn kv_bytes(&self) -> u64 {
        self.kv_bytes
    }
    /// The KV this activation holds in VRAM, for the VRAM budget's held
    /// bytes (`policy::budget::Measured::vram_bytes`): its charged KV while
    /// reserved in VRAM and not parked, with the VRAM extents its declared
    /// tail placed; 0 in RAM or parked.
    pub fn kv_vram_bytes(&self) -> u64 {
        if self.kv_tier != Tier::Vram || self.parked_state() {
            return 0;
        }
        // A KV that spans tiers holds only its VRAM extents here; before
        // its extents are recorded the whole KV is the reservation's tier.
        let held = if self.kv_count == 0 {
            self.kv_bytes
        } else {
            (0..self.kv_count)
                .filter(|&k| self.kv_tiers[k] == Tier::Vram)
                .map(|k| self.kv_extents[k])
                .sum()
        };
        held.saturating_add(self.placed_vram_bytes())
    }
    /// The VRAM a declared tail's faults placed.
    fn placed_vram_bytes(&self) -> u64 {
        #[cfg(feature = "demand-faults")]
        if let Some(tail) = self.tail.as_deref() {
            return tail
                .placed()
                .filter(|mapping| {
                    unsafe { objects::with_memory(|m| m.get(mapping.object())) }
                        .is_ok_and(|object| object.location.tier == Tier::Vram)
                })
                .fold(0u64, |sum, mapping| sum.saturating_add(mapping.bytes()));
        }
        0
    }
    /// Same logical Core registry Instance, retained from the one Image reader.
    pub fn instance(&self) -> u64 {
        self.instance
    }
    /// Realize the adopted expert pins before the first Ready publication.
    /// # Safety
    /// Serialized activation owner, after weight handoff/seed drainage and
    /// before binding execution. The model retains these pins through all
    /// grant users and C7 retains this metadata until they retire.
    pub(crate) unsafe fn realize_experts(&mut self) -> Result<()> {
        if self.held_experts.is_null()
            || self.ready_facts().grant.is_some()
        {
            return Ok(());
        }
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        let floor = self.model.expert_requirements()?.ok_or(Error::State)?;
        let generation = RequirementIdentity::new(self.id).ok_or(Error::State)?;
        let actual = HeldExperts::read(floor, generation, |index| {
            let Some((id, bytes)) = self.model.ram_tier_chunk(index) else {
                return Ok(None);
            };
            let object = objects::with_memory(|memory| memory.get(id)).map_err(|_| Error::Stale)?;
            if object.bytes != bytes {
                return Err(Error::Stale);
            }
            Ok(Some(object))
        })?;
        self.held_experts.write(actual);
        let exact = (&*self.held_experts).requirements();
        objects::with_memory(|memory| {
            self.resource_progress
                .realize_experts(exact, memory, &self.resource_budget)
        })?;
        self.resource_progress.mark_ready()
    }
    /// Snapshot readiness from this still-live owner. The returned value is
    /// not an owner; a later seal must call this owner again and compare it.
    pub fn ready_facts(&self) -> ReadyFacts {
        let generation = match self.completed_step() {
            Ok(step) if step.activation_batch_empty()
                && step.activation_state() == crate::ActivationState::Complete => step.activation_id(),
            _ => 0,
        };
        self.resource_progress
            .ready_facts(self.instance, self.instance, generation)
    }
    /// Borrow the fixed preparation storage after every actual Mapping and
    /// initialization fence. Models without fixed preparation return `None`.
    ///
    /// # Safety
    /// The caller retains this pinned owner until the model's Binding detaches,
    /// then retires that Binding before Acceptance and this Resources owner.
    /// No device/CPU writer may access the returned aliases in between. The
    /// static lifetime matches the other pinned activation views; it does not
    /// permit the owner to retire early.
    pub unsafe fn preparation_handoff(
        &mut self,
    ) -> Result<Option<crate::model::PreparationHandoff<'static>>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        self.prepare_backings
            .as_mut()
            .map(|owner| owner.handoff())
            .transpose()
    }
    /// Number of actual fixed-preparation backing Mappings retained by this
    /// owner. Coallocated logical regions count their backing only once.
    pub(crate) fn preparation_mapping_count(&self) -> usize {
        self.prepare_backings
            .as_ref()
            .map_or(0, prepare::PrepareBackings::mapping_count)
    }
    /// Exact fenced preparation backing Mappings in canonical backing order.
    pub(crate) unsafe fn preparation_mappings(
        &self,
    ) -> Result<[Option<&'static crate::gpu::page_tables::Mapping>; PREPARE_BACKINGS]> {
        self.prepare_backings
            .as_ref()
            .map(|owner| owner.mappings())
            .unwrap_or(Ok([None; PREPARE_BACKINGS]))
    }
    /// The activation's proof, which the Instance's binding names: this
    /// owner's own initialization or restore Step, or the activation Step a
    /// joined native Resources took from the body once it fenced. Never a
    /// reconstructed or empty Ready flag.
    pub fn completed_step(&self) -> Result<&dyn crate::ActivationStep> {
        if !self.done {
            return Err(Error::State);
        }
        if let Some(step) = self.step.as_ref() {
            return Ok(step);
        }
        Ok(self.activation.as_ref().ok_or(Error::State)?)
    }
    /// The id the next Step continues after: past this owner's own id and
    /// its proof's.
    pub fn completed_id(&self) -> Result<u64> {
        Ok(crate::ActivationStep::activation_id(self.completed_step()?).max(self.id))
    }
    /// Charged local byte footprint for serial accounting; not readiness.
    pub fn local_bytes(&self) -> u64 {
        self.local_bytes
    }
    /// Every size this owner computed before allocating: KV state bytes and
    /// tokens, shader-local bytes and per-thread bytes, constant templates,
    /// input and native metadata backings. For a refusal's diagnostic.
    pub fn sizes(&self) -> [u64; 7] {
        [
            self.kv_bytes,
            u64::from(self.kv_tokens),
            self.local_bytes,
            u64::from(self.local_thread),
            self.templates_bytes as u64,
            self.input_bytes as u64,
            self.native_bytes,
        ]
    }
    /// An unposted map is waiting for the existing RAM reclaim path to
    /// free Object records. Its original reserved KV and VA remain owned.
    pub(crate) fn map_waiting(&self) -> Option<Tier> {
        self.map_waiting
    }
    /// Exact retained admission/map diagnostics.
    pub fn errors(&self) -> (usize, Option<memory::Error>, Option<gpu::Error>) {
        (self.mapped, self.mmu_error, self.entry_error)
    }
    /// Actual inherited FIFO depth, used only for retained Flight records.
    /// Live static-GR geometry retained with this exact inherited Channel.
    pub fn compute_units(&self) -> Result<u32> {
        self.compute.map(|c| c.units()).ok_or(Error::State)
    }
    pub fn channel_depth(&self) -> usize {
        self.depth
    }
    /// Only actual complete work permits handing the same channel forward.
    pub fn take_channel(&mut self) -> Result<Taken<'c>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        self.detach_completed_channel()
    }
    fn detach_completed_channel(&mut self) -> Result<Taken<'c>> {
        let device = self.device.take().ok_or(Error::State)?;
        match device.into_channel() {
            Ok(channel) => Ok(self.original_channel(channel)),
            Err(d) => {
                self.device = Some(d);
                Err(Error::State)
            }
        }
    }
    pub(crate) fn original_channel(&self, channel: crate::Channel<'c>) -> Taken<'c> {
        Taken {
            id: self.queue,
            rm_handle: self.rm_handle,
            compute: self.compute,
            channel,
        }
    }
    /// A growth that extends this KV (`reserve_extension`) keeps its
    /// extents: retirement unmaps them and retires their VA, and leaves
    /// them charged for the growth (`take_kept_kv`, `ReservedState::adopt`).
    /// # Safety
    /// This original frame's slots are live.
    pub(crate) unsafe fn keep_kv(&mut self) -> Result<()> {
        for k in 0..self.kv_count {
            (*self.slots.add(kv_slot(k))).keep_backing()?;
        }
        Ok(())
    }
    /// The KV extents retirement kept (`keep_kv`), in VA order.
    /// # Safety
    /// This original frame's slots are live.
    pub(crate) unsafe fn take_kept_kv(&mut self) -> [Option<memory::ObjectId>; KV_EXTENTS] {
        let mut kept = [None; KV_EXTENTS];
        for (k, id) in kept.iter_mut().enumerate() {
            *id = (*self.slots.add(kv_slot(k))).take_kept();
        }
        kept
    }
    /// Retire original allocation/mapping owners after the model detached.
    /// # Safety
    /// All old compiler/CPU views and accepted work have drained; retain this
    /// original frame and every refused owner through uncertainty or reset.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<super::retirement::Retirement>,
    ) -> Result<bool> {
        if self.device.is_some() || self.taken.is_some() {
            return Err(Error::State);
        }
        if self
            .step
            .as_ref()
            .is_some_and(|s| s.status() != Status::Complete)
        {
            return Err(Error::State);
        }
        self.done = false;
        // A declared tail unmaps its placed extents and frees them, then
        // unmaps the heads, before the pool's extents and its VA retire.
        #[cfg(feature = "demand-faults")]
        if let Some(tail) = self.tail.as_deref_mut() {
            match space.release_tail(tail) {
                Ok(true) => {}
                Ok(false) => return Ok(false),
                Err(error) => {
                    super::retirement::refusal(c"release_tail", error, None, 0);
                    self.mmu_error = Some(error);
                    return Err(Error::Engine);
                }
            }
        }
        for k in (1..LOCAL_EXTENTS).rev() {
            if !(*self.slots.add(local_slot(k))).retire(space, next, last)? {
                return Ok(false);
            }
        }
        // The KV's extents after its first, mapped with slot 4 as one unit.
        for k in (1..KV_EXTENTS).rev() {
            if !(*self.slots.add(kv_slot(k))).retire(space, next, last)? {
                return Ok(false);
            }
        }
        if !super::retirement::allocations(self.slots, &mut self.mapped, space, next, last)? {
            return Ok(false);
        }
        if let Some(owner) = self.prepare_backings.as_mut() {
            if !owner.retire(space, next, last)? {
                return Ok(false);
            }
            self.prepare_backings = None;
        }
        self.step = None;
        self.activation = None;
        self.source.write(None);
        self.pool.write(None);
        for window in &mut self.windows {
            if let Some(r) = window.take() {
                if let Err((_e, r)) = space.release(r) {
                    *window = Some(r);
                    return Err(Error::Engine);
                }
            }
        }
        super::retirement::buffer(&mut self.templates)?;
        super::retirement::buffer(&mut self.zero)?;
        super::retirement::buffer(&mut self.command)?;
        super::retirement::buffer(&mut self.input_arena)?;
        super::retirement::buffer(&mut self.native_arena)?;
        super::retirement::buffer(&mut self.readback_arena)?;
        super::retirement::buffer(&mut self.backup)?;
        super::retirement::buffer(&mut self.metadata)?;
        #[cfg(feature = "demand-faults")]
        {
            self.tail = None;
            super::retirement::buffer(&mut self.tail_buffer)?;
        }
        self.resource_progress.release();
        Ok(true)
    }
}

#[cfg(test)]
mod growth_target_tests {
    use super::Resources;

    #[test]
    fn only_a_request_the_pool_cannot_hold_grows_past_the_share_into_ram() {
        // RQ1 count-6 on a45bbdd0d: every 0.6B request fit its 8,192-token
        // pool; the backlog's sum grew it into RAM.
        assert!(!Resources::growth_may_use_ram(1315, 8192));
        assert!(!Resources::growth_may_use_ram(8192, 8192));
        assert!(Resources::growth_may_use_ram(8193, 8192));
        assert!(!Resources::growth_may_use_ram(0, 8192), "nothing waits");
    }

    #[test]
    fn a_growth_tries_twice_the_pool_then_the_demand_itself() {
        // 131,072 tokens held, 140,000 wanted: 262,144 first, then 140,000.
        assert_eq!(
            Resources::growth_targets(140_000, 131_072, u32::MAX),
            [Some(262_144), Some(140_000)]
        );
        // A demand past twice the pool is tried once, as itself.
        assert_eq!(
            Resources::growth_targets(300_000, 131_072, u32::MAX),
            [Some(300_000), None]
        );
        // A tiny pool doubles past a small demand, then falls back to it.
        assert_eq!(
            Resources::growth_targets(3, 2, u32::MAX),
            [Some(4), Some(3)]
        );
        // Clamped to the u32 range the layouts take.
        assert_eq!(
            Resources::growth_targets(u64::MAX, 1, u32::MAX),
            [Some(u32::MAX), None]
        );
    }
    #[test]
    fn a_growth_stops_at_the_largest_layout_and_asks_nothing_past_it() {
        // agentx-27b-modelos: 1,004,316 tokens waited in all, the 27B lays
        // out 262,144 at most. From a smaller pool the growth asks for the
        // largest layout; at it, for nothing (no layout_wait).
        assert_eq!(
            Resources::growth_targets(1_004_316, 8_192, 262_144),
            [Some(262_144), None]
        );
        assert_eq!(
            Resources::growth_targets(1_004_316, 262_144, 262_144),
            [None, None]
        );
        // Twice the pool past the largest layout stops there, then the demand.
        assert_eq!(
            Resources::growth_targets(140_000, 131_072, 200_000),
            [Some(200_000), Some(140_000)]
        );
        assert_eq!(Resources::growth_targets(9, 16, 262_144), [None, None]);
    }
}

#[cfg(test)]
mod mapping_pressure_tests {
    use super::*;
    use crate::gpu::page_tables::{PageTables, Quiescent};
    use crate::gpu::simulated::Mmu;
    use crate::memory::{AddressReservations, Location, ObjectMemory, Range};

    #[test]
    fn a_reserved_growth_keeps_its_kv_and_va_after_map_capacity_then_fences_after_reclaim() {
        let mut memory = ObjectMemory::<16, 32>::new(973);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: ZERO_BYTES,
                    bytes: 4 << 30,
                },
            )
            .unwrap();
        // The four-model failure's actual reserved 16,384-token KV size.
        let kv =
            KvBacking::reserve(&mut memory, Tier::Ram, 0x90200000, ZERO_BYTES, 16384, 1).unwrap();
        let object = kv.extents()[0];
        let retained: alloc::vec::Vec<_> = (0..9)
            .map(|_| {
                memory
                    .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                    .unwrap()
            })
            .collect();
        let managed = Range {
            address: 1 << 30,
            bytes: 4 << 30,
        };
        let mut addresses = AddressReservations::<32>::new(managed).unwrap();
        let lease = addresses.reserve(object.bytes, ZERO_BYTES).unwrap();
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<16>::new_in(root, managed, Tier::Ram).unwrap();
        let mut mmu = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let before = memory.occupancy();
        let refused = tables
            .map(
                &mut memory,
                &mut mmu,
                object.id,
                lease.range.address,
                &quiet,
            )
            .map(|_| true)
            .map_err(|error| (error, false, 4));
        assert_eq!(refused, Err((memory::Error::Capacity, false, 4)));
        let mut waiting = None;
        assert_eq!(mapping_progress(&mut waiting, refused), Ok(false));
        assert_eq!(waiting, Some(Tier::Ram));
        assert_eq!(memory.get(object.id), Ok(object));
        assert_eq!(memory.occupancy(), before, "unpublished tables rolled back");
        assert!(!tables.uncertain());
        assert!(mmu.words.is_empty(), "no PTE publication or completion");
        assert_eq!(mmu.translate(root, lease.range.address), None);
        let reserved_va = addresses.stats();
        // The policy frees idle cached Objects, not the KV or its lease.
        for id in retained {
            memory.free(id).unwrap();
        }
        let pending = tables
            .map(
                &mut memory,
                &mut mmu,
                object.id,
                lease.range.address,
                &quiet,
            )
            .unwrap();
        assert_eq!(mapping_progress(&mut waiting, Ok(false)), Ok(false));
        assert_eq!(waiting, None, "a posted map waits for its own fence");
        let mapped = pending.finish(&mut tables, &mut mmu).ok().unwrap();
        assert_eq!(mapping_progress(&mut waiting, Ok(true)), Ok(true));
        assert_eq!(addresses.stats(), reserved_va);
        assert_eq!(
            (mapped.object(), mapped.virtual_address(), mapped.bytes()),
            (object.id, lease.range.address, 0x90200000)
        );
        assert_eq!(
            mmu.translate(root, lease.range.address + object.bytes - 4096),
            Some(Location {
                address: object.location.address + object.bytes - 4096,
                tier: Tier::Ram
            })
        );
        assert_eq!(memory.free(object.id), Err(memory::Error::Busy));
        tables
            .unmap(&mut memory, &mut mmu, mapped, &quiet)
            .ok()
            .unwrap()
            .finish(&mut memory, &mut tables, &mut mmu)
            .ok()
            .unwrap();
        addresses.release(lease.ticket).unwrap();
        assert!(kv.retire(&mut memory).is_ok());
    }
    #[test]
    fn a_refused_finish_or_uncertain_map_never_becomes_a_capacity_wait() {
        for (error, finish) in [
            (memory::Error::Capacity, true),
            (memory::Error::Uncertain, false),
            (memory::Error::Stale, false),
        ] {
            let mut waiting = Some(Tier::Ram);
            let refused = Err((error, finish, 4));
            assert_eq!(mapping_progress(&mut waiting, refused), refused);
            assert_eq!(waiting, None);
        }
    }
}

#[cfg(test)]
impl Resources<'static> {
    pub(crate) unsafe fn joined_acceptance_fixture(
        body: &mut Placed,
        model: &'static dyn Model<'static>,
        uploaded: &'static Uploaded<'static, 'static>,
    ) -> Self {
        let id = body.next_step_id().unwrap();
        let (device, step) = body.take_gpu_step().unwrap().unwrap();
        assert_eq!(id, step.id() + 1);
        assert!(matches!(step.completed_node(0).unwrap().op,Op::Gpu{bindings,..} if bindings==id));
        let memory = memory::ObjectMemory::<8, 8>::new(998);
        let empty = Ask::from((0, 1));
        let asks = Requirements::new(
            RequirementIdentity::new(id).unwrap(),
            [empty; 7],
            [empty; 3],
        );
        let budget = BudgetTable {
            generation: id,
            ram_bytes: u64::MAX,
            vram_bytes: u64::MAX,
        };
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        let mut progress = resource_plan(&asks, &facts, &budget)
            .unwrap()
            .begin_activation(&memory, &budget)
            .unwrap();
        progress.mark_ready().unwrap();
        Self {
            metadata: None,
            templates: None,
            zero: None,
            command: None,
            input_arena: None,
            native_arena: None,
            readback_arena: None,
            pool: ptr::null_mut(),
            source: ptr::null_mut(),
            held_experts: ptr::null_mut(),
            reserved: None,
            kv_tokens: 0,
            kv_page_tokens: 0,
            kv_stride: 0,
            kv_bytes: 0,
            kv_tier: Tier::Vram,
            kv_extents: [0; KV_EXTENTS],
            kv_tiers: [Tier::Vram; KV_EXTENTS],
            kv_count: 0,
            kv_usage: None,
            #[cfg(feature = "demand-faults")]
            kv_layout: KvLayout::from(crate::model::StateLayout {
                kv_tokens: 0,
                kv_stride: 0,
                kv_bytes: 0,
                input_bytes: 0,
                metadata_bytes: 0,
                metadata_source_bytes: 0,
                page_tokens: 0,
            }),
            #[cfg(feature = "demand-faults")]
            tail: None,
            #[cfg(feature = "demand-faults")]
            tail_buffer: None,
            input_bytes: 0,
            native_bytes: 0,
            native_source_bytes: 0,
            windows: [None, None],
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            entries: core::ptr::NonNull::dangling().as_ptr(),
            functions: core::ptr::NonNull::dangling().as_ptr(),
            flights: ptr::null_mut(),
            copies: ptr::null_mut(),
            model: model,
            uploaded: uploaded,
            upstream: &[],
            tensors: &[],
            entry_count: 0,
            function_count: 0,
            templates_bytes: 0,
            local_thread: 0,
            local_bytes: 0,
            local_extents: [0; LOCAL_EXTENTS],
            local_count: 0,
            copy_count: 0,
            copy_capacity: 0,
            backup: None,
            state_phase: StatePhase::Active,
            state_cursor: 0,
            state_restored: false,
            state_copy_started: 0,
            state_version: Default::default(),
            parked_version: Default::default(),
            depth: device.depth(),
            id: id,
            resource_progress: progress,
            resource_budget: budget,
            prepare_backings: None,
            instance: 11,
            queue: 0,
            rm_handle: 0,
            compute: None,
            mapped: 0,
            taken: None,
            device: Some(device),
            mover: None,
            moves: [const { None }; retained::SPANS],
            step: None,
            activation: Some(Fenced::of(&step).unwrap()),
            joined: true,
            node: 0,
            appended: true,
            state_nodes: [0; retained::SPANS],
            failed: None,
            mmu_error: None,
            map_waiting: None,
            entry_error: None,
            done: true,
            started: 0,
        }
    }
}
