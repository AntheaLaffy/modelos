// SPDX-License-Identifier: MIT
use super::*;
extern crate std;
use std::vec;
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

fn saved<'a>(tokens: &'a [u32], position: usize) -> CachedCheckpoint<'a, usize> {
    CachedCheckpoint {
        tokens: &tokens[..position],
        snapshot: position,
    }
}

#[test]
fn six_running_checkpoints_keep_root_and_rotate_other_slots_by_use() {
    let tokens = [7; 20];
    let mut policy = CheckpointPolicy::new();
    for n in 1..=6 {
        assert_eq!(policy.record(saved(&tokens, n)), None);
    }
    assert_eq!(policy.touch(2), Some(saved(&tokens, 2)));
    assert_eq!(policy.record(saved(&tokens, 7)), Some(saved(&tokens, 3)));
    assert_eq!(policy.record(saved(&tokens, 8)), Some(saved(&tokens, 4)));
    // Landing on an existing length is a use. Its newly supplied handle is
    // returned untouched; the shared owner still retains the original one.
    assert_eq!(
        policy.record(CachedCheckpoint {
            tokens: &tokens[..5],
            snapshot: 99
        }),
        Some(CachedCheckpoint {
            tokens: &tokens[..5],
            snapshot: 99
        })
    );
    assert_eq!(policy.record(saved(&tokens, 9)), Some(saved(&tokens, 6)));
    let mut held = policy
        .clear()
        .into_iter()
        .flatten()
        .map(|e| e.snapshot)
        .collect::<std::vec::Vec<_>>();
    held.sort_unstable();
    assert_eq!(held, [1, 2, 5, 7, 8, 9]);
    assert!(policy.clear().into_iter().all(|e| e.is_none()));
}

#[test]
fn deepest_prefix_mounts_but_an_equal_live_session_needs_no_restore() {
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut policy = CheckpointPolicy::new();
    for n in [2, 4, 6] {
        assert_eq!(policy.record(saved(&tokens, n)), None);
    }
    assert_eq!(
        policy.resume(&tokens, Some(&tokens[..4])),
        Some(CheckpointResume::Snapshot {
            position: 6,
            snapshot: 6
        })
    );
    assert_eq!(
        policy.resume(&tokens, Some(&tokens[..6])),
        Some(CheckpointResume::Live { position: 6 })
    );
    assert_eq!(
        policy.resume(&tokens, Some(&tokens[..7])),
        Some(CheckpointResume::Live { position: 7 })
    );
    let branch = [1, 2, 3, 9, 10, 11];
    assert_eq!(
        policy.resume(&branch, Some(&tokens[..7])),
        Some(CheckpointResume::Snapshot {
            position: 2,
            snapshot: 2
        })
    );
    let removed = policy.rewriting(&branch, 2);
    assert_eq!(removed.into_iter().flatten().count(), 2);
    assert_eq!(policy.record(saved(&branch, 5)), None);
    assert_eq!(
        policy.resume(&tokens, None),
        Some(CheckpointResume::Snapshot {
            position: 2,
            snapshot: 2
        })
    );
    assert_eq!(
        policy.rewriting(&tokens, 0).into_iter().flatten().count(),
        2
    );
    assert_eq!(policy.resume(&tokens, None), None);
}

#[test]
fn resume_leaves_the_last_prompt_input_for_the_sampling_window() {
    // generate.cpp starts_with rejects L > n-1, even for the live session.
    // Running-state snapshots contain no sampled output for that last input.
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut policy = CheckpointPolicy::new();
    for n in [2, 4, 6] {
        assert!(policy.record(saved(&tokens, n)).is_none());
    }
    for (n, expected) in [(6, Some(4)), (4, Some(2)), (2, None)] {
        assert_eq!(
            policy.resume(&tokens[..n], Some(&tokens[..n])),
            expected.map(|position| CheckpointResume::Snapshot {
                position,
                snapshot: position
            })
        );
    }
    assert_eq!(policy.resume(&tokens[..1], Some(&tokens[..1])), None);
    assert_eq!(
        policy.resume(&tokens, Some(&tokens[..6])),
        Some(CheckpointResume::Live { position: 6 })
    );
}

#[test]
fn a_rewind_drops_deeper_snapshots_even_if_the_new_tokens_match() {
    let tokens = [1; 10];
    let mut policy = CheckpointPolicy::new();
    for n in [2, 4, 6] {
        assert_eq!(policy.record(saved(&tokens, n)), None);
    }
    let removed = policy.rewriting(&tokens, 4);
    assert_eq!(
        removed
            .into_iter()
            .flatten()
            .map(|e| e.snapshot)
            .collect::<std::vec::Vec<_>>(),
        [6]
    );
    assert_eq!(
        policy.resume(&tokens, None),
        Some(CheckpointResume::Snapshot {
            position: 4,
            snapshot: 4
        })
    );
    let empty = CachedCheckpoint {
        tokens: &[],
        snapshot: 99,
    };
    assert_eq!(policy.record(empty), Some(empty));
}

#[test]
fn only_the_first_large_system_boundary_becomes_the_root() {
    let turn = CheckpointBoundaries::TURN_TOKEN;
    let mut prompt = vec![7; 8192];
    prompt[0] = turn;
    prompt[2048] = turn;
    prompt[4000] = turn;
    prompt[8000] = turn;
    let mut cuts = CheckpointBoundaries::new(&prompt, 0, true, turn);
    assert_eq!((cuts.root, cuts.turn), (Some(2048), Some(8000)));
    assert_eq!(cuts.limit(0, 8192), 2048);
    assert!(cuts.after_chunk(2048));
    assert_eq!(cuts.limit(2048, 8192), 8000);
    assert!(cuts.after_chunk(8000));
    assert_eq!(cuts.limit(8000, 8192), 8192);
    let resumed = CheckpointBoundaries::new(&prompt, 4000, false, turn);
    assert_eq!((resumed.root, resumed.turn), (None, Some(8000)));
    // Source stops after the FIRST boundary even when it is too short.
    prompt[1024] = turn;
    assert_eq!(CheckpointBoundaries::new(&prompt, 0, true, turn).root, None);
    assert_eq!(
        CheckpointBoundaries::new(&prompt, 8000, false, turn).turn,
        None
    );
}

#[test]
fn periodic_saves_use_the_completed_chunk_without_splitting_it() {
    let mut cuts = CheckpointBoundaries::new(&[], 4096, false, CheckpointBoundaries::TURN_TOKEN);
    assert_eq!(cuts.limit(4096, 30000), 30000);
    assert!(!cuts.after_chunk(20479));
    assert!(cuts.after_chunk(24576)); // overshoot retained: next is 40960
    assert!(!cuts.after_chunk(40959));
    assert!(cuts.after_chunk(40960));
}

#[test]
fn installed_schema_plans_running_snapshots_without_copying_positional_kv() {
    use crate::flash::{state, Model};
    use modelos_core::{image::Part, memory::Region};
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let raw = model.image().part(Part::State).unwrap().unwrap();
            let context = model.image().description().context;
            let (count, bytes) = state::running_regions(raw, 0, &mut []).unwrap();
            assert_eq!(count, 38); // 36 GDN in one extent, PLE, three records per QSA
            assert!(bytes > 0);
            for position in [0, 2048, context] {
                let mut regions = vec![Region::default(); count as usize];
                assert_eq!(
                    state::running_regions(raw, position, &mut regions).unwrap(),
                    (count, bytes)
                );
                assert_eq!(regions[0].address, state::gdn_layer(raw, 0).unwrap().0);
                assert_eq!(regions[1].address, state::ple_history(raw).unwrap().0);
                assert!(regions.iter().all(|r| r.role <= 4));
                assert_eq!(
                    regions
                        .iter()
                        .filter(|r| r.role == 3 && r.mirror != 0)
                        .count(),
                    12
                );
                assert_eq!(regions.iter().map(|r| r.bytes).sum::<u64>(), bytes);
            }
            let sentinel = Region {
                address: 0x12340000,
                role: 99,
                ..Region::default()
            };
            let mut short = vec![sentinel; count as usize - 1];
            assert!(state::running_regions(raw, 2048, &mut short).is_err());
            assert!(short
                .iter()
                .all(|r| r.address == sentinel.address && r.role == sentinel.role));
            assert!(state::running_regions(raw, context + 1, &mut []).is_err());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn running_checkpoint_transfers_use_retained_banks_and_common_mirror_plans() {
    use crate::flash::{state, Model};
    use modelos_core::{
        image::{BankBinding, Part},
        memory::{Region, Tier},
    };
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let raw = model.image().part(Part::State).unwrap().unwrap();
            let (count, bytes) = state::running_regions(raw, 2048, &mut []).unwrap();
            let mut canonical = vec![Region::default(); count as usize];
            state::running_regions(raw, 2048, &mut canonical).unwrap();
            let mut owner = support::Owner::new();
            let schema = model.slot_schema(0).unwrap();
            let states: std::vec::Vec<_> = if schema.ranges() != 0 {
                (0..schema.ranges())
                    .map(|i| {
                        let r = schema.range(i).unwrap();
                        owner.map(r.selected, r.bytes)
                    })
                    .collect()
            } else {
                let t = &model.image().tensors;
                (0..t.maps())
                    .filter_map(|i| {
                        let a = t.alias(i).unwrap();
                        let b = t.bank(a.bank).unwrap();
                        canonical
                            .iter()
                            .any(|r| {
                                [r.address, r.mirror]
                                    .into_iter()
                                    .any(|address| a.va <= address && address < a.va + b.bytes)
                            })
                            .then(|| owner.map(a.va, b.bytes))
                    })
                    .collect()
            };
            let live: std::vec::Vec<_> = states.iter().collect();
            let bank = unsafe { BankBinding::after_activation(schema, &live) }.unwrap();
            let frame = owner.map_in(Tier::Ram, 0xd900000000, bytes);
            let snapshot = MappedRange::new(&frame, 0, bytes).unwrap();
            let signal = owner.map_in(Tier::Ram, 0xda00000000, 4096);
            let release = MappedRange::new(&signal, 0, 4).unwrap();
            for (direction, copies) in [(Direction::Save, 38), (Direction::Restore, 50)] {
                let mut regions = canonical.clone();
                let plan = model
                    .conversation_copy(2048, &bank, &mut regions, &live, snapshot, direction)
                    .unwrap();
                assert_eq!(plan.copy_count(), copies);
                assert_eq!(plan.payload_bytes(), bytes);
                assert!(plan.transfer_bytes() >= bytes);
                let mut words = vec![0; plan.word_count()];
                let mut descriptors = (0..plan.copy_count())
                    .map(|_| modelos_core::gpu::dma::DmaCopy {
                        source: 0,
                        destination: 0,
                        release: 0,
                        bytes: 0,
                        value: 0,
                    })
                    .collect::<std::vec::Vec<_>>();
                assert_eq!(
                    plan.encode(&mut descriptors, &mut words, release, 91)
                        .unwrap()
                        .payload_bytes,
                    bytes
                );
            }
            // The charged conversation arena supplies the same plan's region
            // records and RAM payload. Device work is still not executed here.
            use modelos_core::memory::{Kind, Range};
            use std::alloc::{alloc, dealloc, Layout};
            let layout = model.conversation_layout().unwrap();
            let allocation =
                Layout::from_size_align(layout.storage.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let arena = owner.map_object(object, 0xdb00000000);
            let frames = unsafe {
                layout.initialize(
                    core::slice::from_raw_parts_mut(cpu, layout.storage.size()),
                    MappedRange::new(&arena, 0, layout.storage.size() as u64).unwrap(),
                )
            }
            .unwrap();
            let tokens = vec![7; 2048];
            let mut version = modelos_core::memory::Version::default();
            assert_eq!(
                unsafe { modelos_core::memory::state::initialize(&mut version) },
                0
            );
            let commit = modelos_core::memory::state::Commit {
                version: &mut version,
                tokens: tokens.as_ptr().cast(),
                rows: tokens.len() as u32,
                keep: tokens.len() as u32,
                position: 0,
            };
            assert_eq!(
                unsafe { modelos_core::memory::state::commit_batch(&commit, 1) },
                0
            );
            for slot in [0, 6] {
                unsafe { frames.stage(slot, &tokens) }.unwrap();
                for (direction, copies) in [(Direction::Save, 38), (Direction::Restore, 50)] {
                    let plan =
                        unsafe { frames.plan(&model, slot, &bank, &live, direction) }.unwrap();
                    assert_eq!(plan.copy_count(), copies);
                    assert_eq!(plan.payload_bytes(), bytes);
                }
                assert!(unsafe { frames.plan(&model, slot, &bank, &[], Direction::Save) }.is_err());
                let save =
                    unsafe { frames.prepare_save(slot, bank.selected(), version, &tokens, 44) }
                        .unwrap();
                let plan = unsafe { save.plan(&model, &bank, &live) }.unwrap();
                assert_eq!(plan.copy_count(), 38);
                assert_eq!(plan.payload_bytes(), bytes);
                drop(plan);
                drop(save);
                let wrong_bank =
                    unsafe { frames.prepare_save(slot, bank.selected() + 1, version, &tokens, 45) }
                        .unwrap();
                assert!(unsafe { wrong_bank.plan(&model, &bank, &live) }.is_err());
                let key = super::save::ConversationCheckpoint {
                    slot,
                    bank: bank.selected(),
                    version,
                };
                let restore = unsafe { frames.prepare_restore(key, 46) }.unwrap();
                let plan = unsafe { restore.plan(&model, &bank, &live) }.unwrap();
                assert_eq!(plan.copy_count(), 50);
                assert_eq!(plan.payload_bytes(), bytes);
                drop(plan);
                let wrong = unsafe {
                    frames.prepare_restore(
                        super::save::ConversationCheckpoint {
                            bank: bank.selected() + 1,
                            ..key
                        },
                        47,
                    )
                }
                .unwrap();
                assert!(unsafe { wrong.plan(&model, &bank, &live) }.is_err());
            }
            owner.retire(arena);
            unsafe { dealloc(cpu, allocation) };
            let mut regions = canonical.clone();
            assert!(model
                .conversation_copy(2048, &bank, &mut regions, &[], snapshot, Direction::Save)
                .is_err());
            let mut duplicate = live.clone();
            duplicate.push(live[0]);
            assert!(model
                .conversation_copy(
                    2048,
                    &bank,
                    &mut regions,
                    &duplicate,
                    snapshot,
                    Direction::Save
                )
                .is_err());
            let alias = MappedRange::new(live[0], 0, live[0].bytes()).unwrap();
            assert!(model
                .conversation_copy(2048, &bank, &mut regions, &live, alias, Direction::Save)
                .is_err());
            drop(bank);
            drop(live);
            for mapping in states {
                owner.retire(mapping);
            }
            owner.retire(signal);
            owner.retire(frame);
        })
        .unwrap()
        .join()
        .unwrap();
}
