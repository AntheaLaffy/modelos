// SPDX-License-Identifier: MIT
//! Actual hybrid schema/reservations/MMU and common Snapshot/CopyPlan metadata.
//! Payload copies, physical aliases, visibility and completions are EMULATED.
use modelos_core::memory::state::KvDemand;
use modelos_core::memory::state::transfer::{CopyPlan, Direction, MappedRange};
use modelos_core::{
    gpu::dma::DmaCopy,
    image::NativeHeader,
    memory::{
        self,
        state::prefix::snapshot::{RetiredTransfer, Snapshot},
        state::{kv::KvPool, Region},
        Tier,
    },
    model::StateCopy,
    resources::{Completion, Handle, Ticket},
};
use modelos_models::{
    qwen3::native::metadata::KvAssignment,
    qwen3_5::{checkpoint::Checkpoint, image::Schema, state},
};
use std::collections::BTreeMap;
#[path = "support/snapshot_disk.rs"]
mod snapshot_disk;
#[path = "support/gpu_program.rs"]
mod support;
/// The KV's whole Mapping as the one range a model binds.
fn whole(
    m: &modelos_core::gpu::page_tables::Mapping,
) -> modelos_core::memory::state::transfer::MappedRange<'_> {
    modelos_core::memory::state::transfer::MappedRange::new(m, 0, m.bytes()).unwrap()
}
fn input() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    hybrid_input::input()
}
#[path = "support/hybrid_input.rs"]
mod hybrid_input;

fn freeze(r: &memory::KvReservation) {
    unsafe {
        r.initialize_after_fence().unwrap();
        r.begin_write(41, 0, 3).unwrap();
        r.commit_after_fence(41, &[10, 11, 12], 3).unwrap();
    }
}
fn encode(view: &Checkpoint<'_, '_>) -> (Vec<u8>, Vec<Region>) {
    let l = view.layout();
    let mut schema = vec![0; l.schema_bytes];
    let mut regions = vec![Region::default(); l.space.region_capacity as usize];
    assert_eq!(view.encode(&mut schema, &mut regions), Ok(l));
    (schema, regions)
}
fn fixture(roundtrip: bool) {
    fixture_tier(roundtrip, false)
}
fn fixture_tier(roundtrip: bool, disk: bool) {
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let geometry = state::Layout::for_tokens(&schema, 32).unwrap();
    let grown = state::Layout::for_tokens(&schema, 64).unwrap();
    let mut owner = support::Owner::new();
    let pool_backing = memory::KvBacking::reserve(
        &mut owner.memory,
        Tier::Vram,
        geometry.bytes(),
        2 << 20,
        32,
        1,
    )
    .unwrap();
    let mut source_pool = KvPool::<16>::from_backing(&owner.memory, pool_backing).unwrap();
    let pool_backing = memory::KvBacking::reserve(
        &mut owner.memory,
        Tier::Vram,
        grown.bytes(),
        2 << 20,
        64,
        1,
    )
    .unwrap();
    let mut target_pool = KvPool::<16>::from_backing(&owner.memory, pool_backing).unwrap();
    let source = source_pool
        .reserve(
            &mut owner.memory,
            Handle {
                slot: 3,
                generation: 1,
            },
            KvDemand::new(11, 3, 2).unwrap(),
        )
        .unwrap();
    // A preceding unrelated reservation changes the target's first KV cell too.
    let unrelated = target_pool
        .reserve(
            &mut owner.memory,
            Handle {
                slot: 0,
                generation: 1,
            },
            KvDemand::new(12, 2, 1).unwrap(),
        )
        .unwrap();
    let target = target_pool
        .reserve(
            &mut owner.memory,
            Handle {
                slot: 11,
                generation: 2,
            },
            KvDemand::new(13, 5, 2).unwrap(),
        )
        .unwrap();
    let mapped = owner.map_object(source_pool.object(), 0x400000000);
    let target_map = owner.map_object(target_pool.object(), 0x1400000000);
    let range = MappedRange::new(&mapped, 0, geometry.bytes()).unwrap();
    let target_range = MappedRange::new(&target_map, 0, grown.bytes()).unwrap();
    freeze(&source);
    unsafe { target.initialize_after_fence() }.unwrap();
    let view = Checkpoint::new(
        &schema,
        geometry,
        range,
        &source,
        StateCopy::Save,
        &[10, 11, 12],
    )
    .unwrap();
    let l = view.layout();
    let (version, frozen) = (l.version, l.frozen);
    assert_eq!(version, frozen);
    let mtp = geometry.has_mtp();
    let (schema_bytes, copy_count, payload_bytes) = if mtp {
        (344, 131, 154056704)
    } else {
        (336, 128, 154042368)
    };
    assert_eq!(
        (
            l.schema_bytes,
            l.space.region_capacity,
            l.space.payload_bytes
        ),
        (schema_bytes, copy_count, payload_bytes)
    );
    let (header, regions) = encode(&view);
    let restore = Checkpoint::new(
        &schema,
        grown,
        target_range,
        &target,
        StateCopy::Restore(version),
        &[10, 11, 12, 13, 14],
    )
    .unwrap();
    let (target_header, target_regions) = encode(&restore);
    assert_eq!(header, target_header);
    assert_eq!(l.space, restore.layout().space);
    assert_eq!(target.version().position, 0);
    assert_ne!(regions[0].address, target_regions[0].address);
    assert_eq!(
        regions[0].address,
        range.address() + u64::from(geometry.canonical_slot(3).unwrap()) * 61440
    );
    assert_eq!(
        target_regions[0].address,
        target_range.address() + u64::from(grown.canonical_slot(11).unwrap()) * 61440
    );
    assert_ne!(source.slot(0).unwrap(), target.slot(0).unwrap());
    let mut slots = vec![0; source.capacity() as usize];
    source.write_slots(&mut slots).unwrap();
    let assignment = KvAssignment::from_memory(&source, &slots, whole(&mapped)).unwrap();
    let mut original = vec![Region::default(); copy_count as usize];
    assert_eq!(
        geometry
            .checkpoint_regions(&schema, 3, &assignment, &mut original)
            .unwrap(),
        (copy_count as usize, payload_bytes)
    );
    assert_eq!(regions, original);
    let mut offset = 0;
    let mut roles = [0; 7];
    for r in &regions {
        assert_eq!(r.offset, offset);
        offset += r.bytes;
        roles[r.role as usize] += 1;
    }
    assert_eq!(offset, l.space.payload_bytes);
    let mtp_regions = usize::from(mtp);
    assert_eq!(
        roles,
        [48, 48, 16, 16, mtp_regions, mtp_regions, mtp_regions]
    );
    assert!(Checkpoint::new(
        &schema,
        geometry,
        range,
        &source,
        StateCopy::SavePrefix(2),
        &[10, 11, 12]
    )
    .is_err());
    let exact = Checkpoint::new(
        &schema,
        geometry,
        range,
        &source,
        StateCopy::SavePrefix(3),
        &[10, 11, 12],
    )
    .unwrap();
    assert_eq!(encode(&exact).0, header);
    assert!(Checkpoint::new(
        &schema,
        geometry,
        range,
        &source,
        StateCopy::Restore(version),
        &[10, 11, 12]
    )
    .is_err());
    assert!(Checkpoint::new(
        &schema,
        grown,
        target_range,
        &target,
        StateCopy::Restore(version),
        &[10, 11, 99, 13, 14]
    )
    .is_err());
    let sentinel = Region {
        address: 77,
        ..Default::default()
    };
    let mut short_header = vec![0xa5; l.schema_bytes];
    let mut unchanged = vec![sentinel; copy_count as usize];
    assert!(view
        .encode(&mut short_header[..schema_bytes - 1], &mut unchanged)
        .is_err());
    assert!(short_header.iter().all(|&b| b == 0xa5));
    assert!(unchanged.iter().all(|r| *r == sentinel));
    assert!(view
        .encode(&mut short_header, &mut unchanged[..copy_count as usize - 1])
        .is_err());
    assert!(short_header.iter().all(|&b| b == 0xa5));
    assert!(unchanged.iter().all(|r| *r == sentinel));
    source.begin_write(42, 3, 1).unwrap();
    assert_eq!(
        view.encode(&mut short_header, &mut unchanged),
        Err(modelos_core::Error::State)
    );
    assert!(short_header.iter().all(|&b| b == 0xa5));
    assert!(unchanged.iter().all(|r| *r == sentinel));
    unsafe { source.release_writer_after_fence(42) }.unwrap();
    if roundtrip {
        let frame = modelos_core::memory::state::transfer::frame_layout(l.space).unwrap();
        let frame_map = owner.map_in(Tier::Ram, 0x2400000000, frame.bytes);
        let logical_owner = owner
            .memory
            .allocate(memory::Kind::Program, Tier::Ram, 4096, 4096)
            .unwrap();
        let ticket = Ticket { step: 51, op: 0 };
        let mut prefix = vec![0; l.schema_bytes];
        let save = unsafe {
            Snapshot::prepare_save(
                &mut owner.memory,
                frame_map.object(),
                logical_owner,
                version,
                version,
                &header,
                frame,
                &mut prefix,
                ticket,
            )
        }
        .unwrap();
        let payload = MappedRange::new(&frame_map, frame.payload, l.space.payload_bytes).unwrap();
        let release = MappedRange::new(&frame_map, frame.release, 4).unwrap();
        let live = [&mapped, &target_map];
        let save_plan = CopyPlan::new(&regions, &live, payload, Direction::Save).unwrap();
        let mut copies = (0..save_plan.copy_count())
            .map(|_| DmaCopy {
                source: 0,
                destination: 0,
                release: 0,
                bytes: 0,
                value: 0,
            })
            .collect::<Vec<_>>();
        let mut commands = vec![0; save_plan.word_count()];
        let words = save_plan
            .encode(&mut copies, &mut commands, release, 99)
            .unwrap();
        assert_eq!(words, commands.len());
        assert_eq!(
            (
                save_plan.copy_count(),
                save_plan.payload_bytes(),
                save_plan.transfer_bytes()
            ),
            (copy_count as usize, payload_bytes, payload_bytes)
        );
        let pattern: Vec<u8> = (0..4096).map(|n| ((n * 13 + 7) % 251) as u8).collect();
        let mut source_bytes = BTreeMap::new();
        for r in &regions {
            let mut bytes = vec![0; r.bytes as usize];
            for (i, page) in bytes.chunks_mut(4096).enumerate() {
                let n = page.len();
                page.copy_from_slice(&pattern[..n]);
                page[..8].copy_from_slice(&(r.address + i as u64 * 4096).to_le_bytes());
            }
            source_bytes.insert(r.address, bytes);
        }
        let mut saved = vec![0; frame.bytes as usize];
        for c in &copies {
            let src = &source_bytes[&c.source];
            let at = (c.destination - frame_map.virtual_address()) as usize;
            saved[at..at + c.bytes as usize].copy_from_slice(&src[..c.bytes as usize]);
        }
        let (error, save) = save
            .finish(
                &mut owner.memory,
                Completion {
                    ticket: Ticket { step: 52, ..ticket },
                    result: Ok(()),
                    busy_ns: 0,
                },
                version,
                Some(version),
            )
            .err()
            .unwrap();
        assert_eq!(error, memory::state::prefix::snapshot::Error::Stale);
        let RetiredTransfer::Copied(snapshot) = save
            .finish(
                &mut owner.memory,
                Completion {
                    ticket,
                    result: Ok(()),
                    busy_ns: 0,
                },
                version,
                Some(version),
            )
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        saved[..prefix.len()].copy_from_slice(&prefix);
        let (snapshot, frame_map, saved) = if disk {
            snapshot_disk::roundtrip(&mut owner, snapshot, frame_map, saved)
        } else {
            (snapshot, frame_map, saved)
        };
        prefix.copy_from_slice(&saved[..l.schema_bytes]);
        let payload = MappedRange::new(&frame_map, frame.payload, l.space.payload_bytes).unwrap();
        let release = MappedRange::new(&frame_map, frame.release, 4).unwrap();
        let mut bad_header = target_header.clone();
        bad_header[80] ^= 1;
        let (error, snapshot) = unsafe {
            snapshot.prepare_restore(
                &mut owner.memory,
                logical_owner,
                &bad_header,
                &prefix,
                ticket,
            )
        }
        .err()
        .unwrap();
        assert_eq!(error, memory::state::prefix::snapshot::Error::Stale);
        let transfer = unsafe {
            snapshot.prepare_restore(
                &mut owner.memory,
                logical_owner,
                &target_header,
                &prefix,
                ticket,
            )
        }
        .ok()
        .unwrap();
        let plan = CopyPlan::new(&target_regions, &live, payload, Direction::Restore).unwrap();
        let mut copies = (0..plan.copy_count())
            .map(|_| DmaCopy {
                source: 0,
                destination: 0,
                release: 0,
                bytes: 0,
                value: 0,
            })
            .collect::<Vec<_>>();
        let mut commands = vec![0; plan.word_count()];
        plan.encode(&mut copies, &mut commands, release, 100)
            .unwrap();
        let mut restored = BTreeMap::new();
        for c in &copies {
            let at = (c.source - frame_map.virtual_address()) as usize;
            restored.insert(c.destination, saved[at..at + c.bytes as usize].to_vec());
        }
        let mut mismatches = 0usize;
        for (a, b) in regions.iter().zip(&target_regions) {
            mismatches += source_bytes[&a.address]
                .iter()
                .zip(&restored[&b.address])
                .filter(|(a, b)| a != b)
                .count();
        }
        println!("snapshot_payload_bytes={} CPU_EMULATED_byte_mismatches={mismatches}; actual original Snapshot/CopyPlan, no GPU transfer",l.space.payload_bytes);
        assert_eq!(target.version().position, 0);
        let (step, completion) = support::snapshot_copy_step(ticket);
        let RetiredTransfer::Copied(snapshot) = transfer
            .finish(&mut owner.memory, completion, version, None)
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        let done = unsafe { step.retirement() }.unwrap().ok().unwrap();
        unsafe { target.restore_after_fence(&done, &snapshot.version()) }.unwrap();
        assert_eq!(target.version(), version);
        assert_eq!(snapshot.into_object(), frame_map.object());
        owner.retire(frame_map);
        owner.memory.free(logical_owner).unwrap();
    }
    println!("hybrid_checkpoint schema={schema_bytes} regions={copy_count} payload={payload_bytes} source_row=3 target_row=11 KV32->64; current-state-only, aliases/data/fences EMULATED");
    drop(assignment);
    drop(exact);
    drop(restore);
    drop(view);
    owner.unmap(mapped);
    owner.unmap(target_map);
    source_pool.release(&mut owner.memory, source).ok().unwrap();
    target_pool.release(&mut owner.memory, target).ok().unwrap();
    target_pool
        .release(&mut owner.memory, unrelated)
        .ok()
        .unwrap();
    source_pool.retire(&mut owner.memory).ok().unwrap();
    target_pool.retire(&mut owner.memory).ok().unwrap();
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; actual model/reservations/MMU, EMULATED initialization"]
fn hybrid_checkpoint_rebinds_gdn_and_kv_without_exposing_earlier_recurrence() {
    fixture(false)
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; full CPU payload simulation, no GPU transfer"]
fn hybrid_current_state_round_trips_through_the_existing_snapshot_copy_plan() {
    fixture(true)
}

#[test]
#[ignore = "actual hybrid schema/complete payload; RAM/disk/DMA/flush completions EMULATED"]
fn hybrid_snapshot_retains_its_version_through_disk_flush_and_fresh_ram_readback() {
    fixture_tier(true, true)
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to MTP; Snapshot/CopyPlan metadata with emulated data fences"]
fn mtp_checkpoint_saves_canonical_state_and_excludes_the_next_token_dependent_tail() {
    mtp_checkpoint_with_tiers(false)
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to MTP; mixed-tier metadata/copy commands, EMULATED data/fences"]
fn mixed_tier_mtp_checkpoint_projects_and_copies_both_extents() {
    mtp_checkpoint_with_tiers(true)
}
fn mtp_checkpoint_with_tiers(split_kv: bool) {
    mtp_checkpoint_case(split_kv, false)
}
#[test]
#[ignore = "current Image; full-size growth codec/CopyPlan metadata, EMULATED data/fences"]
fn full_size_growth_mtp_checkpoint_rebinds_a_mixed_tier_pool() {
    mtp_checkpoint_case(true, true)
}
fn mtp_checkpoint_case(split_kv: bool, full: bool) {
    let lengths: &[u32] = if full { &[45056] } else { &[1, 3] };
    for &tokens in lengths {
        let (p, d, s) = if full {
            hybrid_input::published_input()
        } else {
            input()
        };
        let old_tokens = if full { 86365 } else { 32 };
        let new_tokens = if full { 262144 } else { 64 };
        let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
        let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
        let geometry = state::Layout::for_tokens(&schema, old_tokens).unwrap();
        let grown = state::Layout::for_tokens(&schema, new_tokens).unwrap();
        assert!(geometry.has_mtp());
        let mut owner = support::Owner::new();
        // Emulated address capacity only, not a new guest/production RAM budget.
        if split_kv {
            owner
                .memory
                .add_range(
                    Tier::Ram,
                    memory::Range {
                        address: 16 << 30,
                        bytes: 64 << 30,
                    },
                )
                .unwrap();
        }
        let allocate = |owner: &mut support::Owner, bytes, tokens| {
            if !split_kv || (full && bytes == geometry.bytes()) {
                let pool_backing = memory::KvBacking::reserve(
                    &mut owner.memory,
                    Tier::Vram,
                    bytes,
                    2 << 20,
                    tokens,
                    1,
                )
                .unwrap();
                return KvPool::<16>::from_backing(&owner.memory, pool_backing).unwrap();
            }
            let first = if full { 12 << 30 } else { 2 << 20 };
            assert!(bytes > first);
            let backing = memory::KvBacking::reserve_split(
                &mut owner.memory,
                &[Tier::Vram, Tier::Ram],
                &[first, bytes - first],
                2 << 20,
                tokens,
                1,
            )
            .unwrap();
            KvPool::<16>::from_backing(&owner.memory, backing)
                .ok()
                .unwrap()
        };
        let mut source_pool = allocate(&mut owner, geometry.bytes(), old_tokens);
        let mut target_pool = allocate(&mut owner, grown.bytes(), new_tokens);
        let source = source_pool
            .reserve(
                &mut owner.memory,
                Handle {
                    slot: 3,
                    generation: 1,
                },
                KvDemand::new(11, if full { 49152 } else { 3 }, 2).unwrap(),
            )
            .unwrap();
        let unrelated = target_pool
            .reserve(
                &mut owner.memory,
                Handle {
                    slot: 0,
                    generation: 1,
                },
                KvDemand::new(12, 2, 1).unwrap(),
            )
            .unwrap();
        let target = target_pool
            .reserve(
                &mut owner.memory,
                Handle {
                    slot: 11,
                    generation: 2,
                },
                KvDemand::new(13, if full { 49153 } else { 5 }, 2).unwrap(),
            )
            .unwrap();
        let map = owner.map_object(source_pool.object(), 0x400000000);
        let target_map = owner.map_object(target_pool.object(), 0x1400000000);
        let tail = (source_pool.extents().len() > 1).then(|| {
            owner.map_object(
                source_pool.extents()[1].id,
                map.virtual_address() + map.bytes(),
            )
        });
        let target_tail = split_kv.then(|| {
            owner.map_object(
                target_pool.extents()[1].id,
                target_map.virtual_address() + target_map.bytes(),
            )
        });
        let more: Vec<_> = tail.iter().collect();
        let target_more: Vec<_> = target_tail.iter().collect();
        let range = MappedRange::over(&map, &more, 0, geometry.bytes()).unwrap();
        let target_range = MappedRange::over(&target_map, &target_more, 0, grown.bytes()).unwrap();
        let known: Vec<u32> = if full {
            (0..49152).map(|n| 101 + n).collect()
        } else {
            vec![10, 11, 12]
        };
        let prompt: Vec<i32> = known.iter().map(|&n| n as i32).collect();
        unsafe { source.initialize_after_fence() }.unwrap();
        source.begin_write(41, 0, tokens).unwrap();
        unsafe { source.commit_after_fence(41, &prompt[..tokens as usize], tokens) }.unwrap();
        unsafe { target.initialize_after_fence() }.unwrap();
        let view =
            Checkpoint::new(&schema, geometry, range, &source, StateCopy::Save, &known).unwrap();
        let (header, regions) = encode(&view);
        let l = view.layout();
        // A different next token after the shared prefix remains compatible:
        // MTP's last KV entry and normalized draft hidden are not in this codec.
        let mut incoming = known.clone();
        incoming.truncate(tokens as usize);
        incoming.push(99);
        let restore = Checkpoint::new(
            &schema,
            grown,
            target_range,
            &target,
            StateCopy::Restore(l.version),
            &incoming,
        )
        .unwrap();
        let (target_header, target_regions) = encode(&restore);
        assert_eq!(header, target_header);
        assert_eq!(&header[..8], b"QWHB\0\0\0\x02");
        assert_eq!(l.schema_bytes, 344);
        assert_eq!(regions.len(), if tokens == 1 { 129 } else { 131 });
        assert_eq!(
            u64::from_le_bytes(header[80..88].try_into().unwrap()),
            10240
        );
        let (c, r) = geometry.gdn(&schema, 0, range).unwrap();
        assert_eq!(regions[0].address, c.address() + 4 * 61440);
        assert_eq!(regions[1].address, r.address() + 4 * 3145728);
        let (tc, _) = grown.gdn(&schema, 0, target_range).unwrap();
        assert_eq!(target_regions[0].address, tc.address() + 12 * 61440);
        let mut offset = 0;
        let mut roles = [0; 7];
        for r in &regions {
            assert_eq!(r.offset, offset);
            offset += r.bytes;
            roles[r.role as usize] += 1;
        }
        assert_eq!(offset, l.space.payload_bytes);
        let kv_roles = usize::from(tokens > 1);
        assert_eq!(roles, [48, 48, 16, 16, kv_roles, kv_roles, 1]);
        let (k, v) = geometry.mtp_kv(&schema, range).unwrap();
        for role in [4, 5] {
            if tokens > 1 {
                let part = regions.iter().find(|r| r.role == role).unwrap();
                let bank = if role == 4 { k } else { v };
                assert_eq!(
                    (part.address, part.bytes),
                    (
                        bank.address() + source.slot(0).unwrap() as u64 * 1024,
                        (tokens as u64 - 1) * 1024
                    )
                );
            }
        }
        let last = regions.last().unwrap();
        let hidden = geometry
            .mtp_row(&schema, range, 3, 0, state::MtpField::TargetHidden)
            .unwrap();
        assert_eq!(
            (last.role, last.address, last.bytes),
            (6, hidden.address(), 10240)
        );
        let mut slots = vec![0; source.capacity() as usize];
        source.write_slots(&mut slots).unwrap();
        let assignment = KvAssignment::from_memory(&source, &slots, range).unwrap();
        let mut sparse = vec![Region::default(); regions.len()];
        assert_eq!(
            geometry
                .checkpoint_regions(&schema, 3, &assignment, &mut sparse)
                .unwrap(),
            (regions.len(), l.space.payload_bytes)
        );
        assert_eq!(sparse, regions);
        let mirror = owner.map_in(
            if split_kv { Tier::Ram } else { Tier::Vram },
            0x3000000000,
            l.space.payload_bytes,
        );
        let payload = MappedRange::new(&mirror, 0, l.space.payload_bytes).unwrap();
        let live: Vec<_> = [&map, &target_map]
            .into_iter()
            .chain(tail.iter())
            .chain(target_tail.iter())
            .collect();
        println!("old_tokens={} new_tokens={} prefix={} old_bytes={} new_bytes={} old_extents={} new_extents={}", geometry.kv_tokens(), grown.kv_tokens(), tokens, geometry.bytes(), grown.bytes(), source_pool.extents().len(), target_pool.extents().len());
        if full {
            assert!(target_regions.iter().any(|region| {
                target_range.mapping_at(region.address).is_some_and(|m| {
                    owner.memory.get(m.object()).unwrap().location.tier == Tier::Ram
                })
            }));
            assert!(target_regions.iter().any(|region| target_range
                .mapping_at(region.address)
                .is_some_and(
                    |m| owner.memory.get(m.object()).unwrap().location.tier == Tier::Vram
                )));
        }
        let save = CopyPlan::new(&regions, &live, payload, Direction::Save).unwrap();
        let load = CopyPlan::new(&target_regions, &live, payload, Direction::Restore).unwrap();
        assert_eq!(
            (save.payload_bytes(), load.payload_bytes()),
            (l.space.payload_bytes, l.space.payload_bytes)
        );
        let release_map = owner.map_in(Tier::Ram, 0x3400000000, 4096);
        let release = MappedRange::new(&release_map, 0, 4).unwrap();
        for plan in [&save, &load] {
            let mut copies: Vec<DmaCopy> = (0..plan.copy_count())
                .map(|_| DmaCopy {
                    source: 0,
                    destination: 0,
                    release: 0,
                    bytes: 0,
                    value: 0,
                })
                .collect();
            assert_eq!(
                plan.descriptors(&mut copies, release, 1).unwrap(),
                plan.copy_count()
            );
            assert!(copies.iter().all(|copy| copy.build().is_ok()));
        }
        let mut unchanged = vec![
            Region {
                address: 77,
                ..Default::default()
            };
            regions.len() - 1
        ];
        let mut scratch = vec![0xa5; l.schema_bytes];
        assert!(view.encode(&mut scratch, &mut unchanged).is_err());
        assert!(scratch.iter().all(|&b| b == 0xa5));
        assert!(unchanged.iter().all(|r| r.address == 77));
        println!("MTP checkpoint prefix={tokens} regions={} payload={} same_codec_across_row/KV_growth=true omitted_last_MTP_KV=true; Snapshot/CopyPlan metadata, EMULATED data/no GPU",regions.len(),l.space.payload_bytes);
        drop(load);
        drop(save);
        drop(assignment);
        drop(restore);
        drop(view);
        if let Some(tail) = tail {
            owner.unmap(tail);
        }
        if let Some(tail) = target_tail {
            owner.unmap(tail);
        }
        owner.unmap(map);
        owner.unmap(target_map);
        source_pool.release(&mut owner.memory, source).ok().unwrap();
        target_pool.release(&mut owner.memory, target).ok().unwrap();
        target_pool
            .release(&mut owner.memory, unrelated)
            .ok()
            .unwrap();
        source_pool.retire(&mut owner.memory).ok().unwrap();
        target_pool.retire(&mut owner.memory).ok().unwrap();
        owner.retire(release_map);
        owner.retire(mirror);
    }
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; committed generated inputs, EMULATED fences"]
fn finished_request_checkpoint_validates_the_consumed_sequence() {
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let geometry = state::Layout::for_tokens(&schema, 16).unwrap();
    let mut owner = support::Owner::new();
    let pool_backing = memory::KvBacking::reserve(
        &mut owner.memory,
        Tier::Vram,
        geometry.bytes(),
        4096,
        16,
        1,
    )
    .unwrap();
    let mut pool = KvPool::<4>::from_backing(&owner.memory, pool_backing).unwrap();
    let r = pool
        .reserve(
            &mut owner.memory,
            Handle {
                slot: 0,
                generation: 1,
            },
            KvDemand::new(31, 3, 3).unwrap(),
        )
        .unwrap();
    let map = owner.map_object(pool.object(), 0x400000000);
    let range = MappedRange::new(&map, 0, geometry.bytes()).unwrap();
    freeze(&r);
    r.begin_write(42, 3, 2).unwrap();
    unsafe { r.commit_after_fence(42, &[13, 14], 2) }.unwrap();
    let consumed = [10, 11, 12, 13, 14];
    assert!(Checkpoint::new(
        &schema,
        geometry,
        range,
        &r,
        StateCopy::Save,
        &consumed[..3]
    )
    .is_err());
    assert!(Checkpoint::new(
        &schema,
        geometry,
        range,
        &r,
        StateCopy::Save,
        &[10, 11, 12, 13, 99]
    )
    .is_err());
    let saved = Checkpoint::new(
        &schema,
        geometry,
        range,
        &r,
        StateCopy::SavePrefix(5),
        &consumed,
    )
    .unwrap();
    assert_eq!(saved.layout().version.position, 5);
    let (_, regions) = encode(&saved);
    assert!(regions
        .iter()
        .filter(|r| r.role == 2 || r.role == 3)
        .all(|r| r.bytes == 5 * 1024));
    assert!(Checkpoint::new(
        &schema,
        geometry,
        range,
        &r,
        StateCopy::SavePrefix(4),
        &consumed
    )
    .is_err());
}
