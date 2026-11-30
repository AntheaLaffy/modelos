// SPDX-License-Identifier: MIT
use super::*;
extern crate std;
use modelos_core::memory::{Kind, Range, Tier};
use modelos_core::{
    resources::{Completion, Device, Op, Posted, Status, Ticket},
    step::{Node, Step},
    Work,
};
use std::{
    alloc::{alloc, dealloc, Layout},
    vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn charged_conversation_slots_preserve_payload_and_stage_only_metadata() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let layout = model.conversation_layout().unwrap();
            assert_eq!(ConversationLayout::SLOTS, 7);
            let (outer, offset) = Layout::from_size_align(4096, 256)
                .unwrap()
                .extend(layout.storage)
                .unwrap();
            let allocation =
                Layout::from_size_align(outer.size().next_multiple_of(4096), 2 << 20).unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let frame_cpu = unsafe { cpu.add(offset) };
            unsafe { cpu.write(0x7e) };
            let mut owner = support::Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xdb00000000);
            let mapped =
                MappedRange::new(&host, offset as u64, layout.storage.size() as u64).unwrap();
            // Codec sentinels only. No tensor payload is initialized or emulated.
            for slot in layout.slots.iter().take(layout.slots()) {
                unsafe {
                    frame_cpu.add(slot.payload.offset as usize).write(0xa5);
                    frame_cpu
                        .add((slot.payload.offset + slot.payload.bytes - 1) as usize)
                        .write(0x5a);
                }
            }
            assert!(unsafe {
                layout.initialize(
                    core::slice::from_raw_parts_mut(frame_cpu, layout.storage.size() - 1),
                    mapped,
                )
            }
            .is_err());
            let frame = unsafe {
                layout.initialize(
                    core::slice::from_raw_parts_mut(frame_cpu, layout.storage.size()),
                    mapped,
                )
            }
            .unwrap();
            assert_eq!(unsafe { cpu.read() }, 0x7e);
            let mut views = std::vec::Vec::<MappedRange<'_>>::new();
            for index in 0..layout.slots() {
                let slot = layout.slots[index];
                assert!(unsafe { frame.tokens(index) }.unwrap().is_empty());
                assert_eq!(
                    unsafe { frame_cpu.add(slot.payload.offset as usize).read() },
                    0xa5
                );
                assert_eq!(
                    unsafe {
                        frame_cpu
                            .add((slot.payload.offset + slot.payload.bytes - 1) as usize)
                            .read()
                    },
                    0x5a
                );
                let tokens = vec![index as u32; 2048 + index];
                unsafe { frame.stage(index, &tokens) }.unwrap();
                assert_eq!(unsafe { frame.tokens(index) }.unwrap(), &tokens);
                let payload = frame.payload(index).unwrap();
                assert_eq!(payload.bytes(), layout.payload_bytes);
                assert_eq!(
                    payload.address(),
                    host.virtual_address() + offset as u64 + slot.payload.offset
                );
                assert_eq!(payload.mapping().object(), object);
                assert!(views.iter().all(|&previous| !previous.overlaps(payload)));
                views.push(payload);
            }
            let oversized = vec![0; layout.capacity as usize + 1];
            assert!(unsafe { frame.stage(0, &oversized) }.is_err());
            assert_eq!(unsafe { frame.tokens(0) }.unwrap().len(), 2048);
            assert!(frame.payload(layout.slots()).is_err());
            assert!(unsafe { frame.tokens(layout.slots()) }.is_err());
            save_metadata_follows_the_exact_step(frame);
            cached_keys_and_the_live_key_rotate_without_overwriting_retained_slots(frame);
            drop(views);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}

// Host protocol fixture only: no tensor data or device-copy completion is
// asserted by this mock. The common Step still owns/drains its real ticket.
struct Port(Option<Ticket>);
impl Device for Port {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        self.0 = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(self.0.take().map(|ticket| Completion {
            ticket,
            result: Ok(()),
            busy_ns: 0,
        }))
    }
}

fn save_metadata_follows_the_exact_step(frame: ConversationFrame<'_>) {
    use modelos_core::memory::state::{self, Commit};
    let mut version = modelos_core::memory::Version::default();
    assert_eq!(unsafe { state::initialize(&mut version) }, 0);
    let inputs = [10i32, 11, 12];
    let commit = Commit {
        version: &mut version,
        tokens: inputs.as_ptr(),
        rows: 3,
        keep: 3,
        position: 0,
    };
    assert_eq!(unsafe { state::commit_batch(&commit, 1) }, 0);
    let sequence = [10, 11, 12, 99]; // The sampled output is not consumed.
    let slot = 6;
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let mut policy = CheckpointPolicy::new();
    let mut root_version = modelos_core::memory::Version::default();
    assert_eq!(unsafe { state::initialize(&mut root_version) }, 0);
    let root_commit = Commit {
        version: &mut root_version,
        keep: 2,
        ..commit
    };
    assert_eq!(unsafe { state::commit_batch(&root_commit, 1) }, 0);
    let root = unsafe { frame.prepare_save(5, 0, root_version, &sequence, 87) }.unwrap();
    let mut root_step = Step::<1>::new(87, &nodes, &[]).unwrap();
    let mut port = Port(None);
    root_step.post_ready(&mut [&mut port]).unwrap();
    root_step
        .complete(0, port.poll().unwrap().unwrap())
        .unwrap();
    let root = match unsafe { root.retire(&root_step.retirement().unwrap()) } {
        Ok(Some(root)) => root,
        _ => panic!("the completed root precedes the pending saves"),
    };
    assert!(policy.record(root).is_none());
    for (serial, cancel, fail, publish) in [
        (88, true, false, true),
        (89, false, true, true),
        (90, false, false, false),
        (91, false, false, true),
    ] {
        let save = unsafe { frame.prepare_save(slot, 0, version, &sequence, serial) }.unwrap();
        let mut step = Step::<1>::new(serial, &nodes, &[]).unwrap();
        let other = Step::<1>::new(serial + 100, &[], &[]).unwrap();
        let save = match unsafe { save.retire(&other.retirement().unwrap()) } {
            Err((Error::State, save)) => save,
            _ => panic!("an unrelated completion cannot publish the save"),
        };
        assert!(unsafe { step.retirement() }.is_none());
        let mut port = Port(None);
        assert_eq!(step.post_ready(&mut [&mut port]).unwrap(), 1);
        if cancel {
            step.cancel();
            assert!(!step.is_drained());
        }
        let mut completion = port.poll().unwrap().unwrap();
        if fail {
            completion.result = Err(Error::Engine);
        }
        step.complete(0, completion).unwrap();
        assert_eq!(
            step.status(),
            if cancel {
                Status::Cancelled
            } else if fail {
                Status::Failed(Error::Engine)
            } else {
                Status::Complete
            }
        );
        let proof = match unsafe { step.retirement() }.unwrap() {
            Ok(done) if !publish => Err(done.reject(Error::State)),
            proof => proof,
        };
        let completed = match unsafe { save.retire(&proof) } {
            Ok(completed) => completed,
            Err(_) => panic!("the matching drained Step retires its metadata"),
        };
        if cancel || fail || !publish {
            assert!(completed.is_none());
            assert_eq!(
                policy.resume(&sequence, None),
                Some(super::super::CheckpointResume::Snapshot {
                    position: 2,
                    snapshot: root.snapshot
                })
            );
        } else {
            let completed = completed.unwrap();
            assert_eq!(completed.tokens, &sequence[..3]);
            assert_eq!(completed.snapshot.version, version);
            assert_eq!(completed.snapshot.bank, 0);
            assert_eq!(completed.snapshot.slot, slot);
            assert!(policy.record(completed).is_none());
            assert!(matches!(
                policy.resume(&sequence, None),
                Some(super::super::CheckpointResume::Snapshot { position: 3, .. })
            ));
        }
    }
    // A forged frontier, a mismatched history and a short input sequence must
    // not even overwrite the immutable dependency records.
    for (bad, tokens) in [
        (modelos_core::memory::Version::default(), &sequence[..]),
        (
            modelos_core::memory::Version {
                history: [11, 99],
                ..version
            },
            &sequence[..],
        ),
        (version, &sequence[..2]),
    ] {
        assert!(unsafe { frame.prepare_save(0, 0, bad, tokens, 91) }.is_err());
        assert_eq!(unsafe { frame.tokens(0) }.unwrap().len(), 2048);
    }
    let mut destination = version;
    for (serial, cancel, fail, publish) in [
        (92, true, false, true),
        (93, false, true, true),
        (94, false, false, false),
        (95, false, false, true),
    ] {
        let before = destination;
        let restore = unsafe { frame.prepare_restore(root.snapshot, serial) }.unwrap();
        let mut step = Step::<1>::new(serial, &nodes, &[]).unwrap();
        let other = Step::<1>::new(serial + 100, &[], &[]).unwrap();
        let restore = match unsafe { restore.retire(&other.retirement().unwrap(), &mut destination) } {
            Err((Error::State, restore)) => restore,
            _ => panic!("another Step cannot publish restored lineage"),
        };
        assert!(unsafe { step.retirement() }.is_none());
        assert_eq!(destination, before);
        let mut port = Port(None);
        step.post_ready(&mut [&mut port]).unwrap();
        if cancel {
            step.cancel();
        }
        let mut completion = port.poll().unwrap().unwrap();
        if fail {
            completion.result = Err(Error::Engine);
        }
        step.complete(0, completion).unwrap();
        let proof = match unsafe { step.retirement() }.unwrap() {
            Ok(done) if !publish => Err(done.reject(Error::State)),
            proof => proof,
        };
        let restored = match unsafe { restore.retire(&proof, &mut destination) } {
            Ok(restored) => restored,
            Err(_) => panic!("the exact drained restore retires"),
        };
        if cancel || fail || !publish {
            assert!(!restored);
            assert_eq!(destination, before);
        } else {
            assert!(restored);
            assert_eq!(destination.epoch, before.epoch + 1);
            assert_eq!(destination.position, root.snapshot.version.position);
            assert_eq!(destination.history, root.snapshot.version.history);
            assert_eq!(destination.valid, 1);
        }
    }
}

fn cached_keys_and_the_live_key_rotate_without_overwriting_retained_slots(
    frame: ConversationFrame<'_>,
) {
    use modelos_core::memory::{
        state::{self, Commit},
        Version,
    };
    let tokens = vec![7u32; 24];
    let version = |position: u32| {
        let mut version = Version::default();
        assert_eq!(unsafe { state::initialize(&mut version) }, 0);
        let commit = Commit {
            version: &mut version,
            tokens: tokens.as_ptr().cast(),
            rows: position,
            keep: position,
            position: 0,
        };
        assert_eq!(unsafe { state::commit_batch(&commit, 1) }, 0);
        version
    };
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let mut cache = frame.cache();
    assert_eq!(cache.bank(), None);
    assert_eq!(cache.live_version(0), None);
    cache.rewriting(0, &tokens, 0);
    assert_eq!(cache.bank(), Some(0));
    for n in [2, 4, 6, 8, 10, 12, 16] {
        if n == 16 {
            // Each bank keeps its live key outside the snapshot spare.
            unsafe { cache.record_live(0, version(14), &tokens) }.unwrap();
            assert_eq!(cache.live_version(0), Some(version(14)));
            assert_eq!(
                cache.resume(0, &tokens),
                Some(super::super::CheckpointResume::Live { position: 14 })
            );
        }
        let save = unsafe { cache.prepare_save(version(n), &tokens, u64::from(n) + 200) }
            .unwrap()
            .unwrap();
        let mut step = Step::<1>::new(u64::from(n) + 200, &nodes, &[]).unwrap();
        let mut port = Port(None);
        step.post_ready(&mut [&mut port]).unwrap();
        step.complete(0, port.poll().unwrap().unwrap()).unwrap();
        let completed = match unsafe { save.retire(&step.retirement().unwrap()) } {
            Ok(Some(completed)) => completed,
            _ => panic!("only a completed save is retained"),
        };
        cache.saved(completed).unwrap();
        assert!(cache.retained().count() <= CheckpointPolicy::<usize>::CAPACITY);
        for key in cache.retained() {
            let key_tokens = unsafe { frame.tokens(key.slot) }.unwrap();
            assert_eq!(key_tokens.len() as u64, key.version.position);
            assert!(key_tokens.iter().all(|&t| t == 7));
        }
    }
    let mut kept: std::vec::Vec<_> = cache.retained().map(|key| key.version.position).collect();
    kept.sort_unstable();
    assert_eq!(kept, [2, 6, 8, 10, 12, 16]);
    unsafe { cache.record_live(0, version(18), &tokens) }.unwrap();
    for key in cache.retained() {
        assert_eq!(
            unsafe { frame.tokens(key.slot) }.unwrap().len() as u64,
            key.version.position
        );
    }
    assert!(matches!(
        cache.resume(0, &tokens[..6]),
        Some(super::super::CheckpointResume::Snapshot { position: 2, .. })
    ));
    let branch = [7, 7, 9, 9];
    cache.rewriting(0, &branch, 2);
    assert_eq!(cache.retained().count(), 1);
    assert!(matches!(
        cache.resume(0, &branch),
        Some(super::super::CheckpointResume::Snapshot { position: 2, .. })
    ));
    cache.invalidate(0);
    assert_eq!(cache.resume(0, &branch), None);
    cache.rewriting(0, &tokens, 0);
    let mut request = tokens.clone();
    unsafe { cache.record_live(0, version(3), &request) }.unwrap();
    request.fill(99);
    assert_eq!(
        cache.resume(0, &tokens),
        Some(super::super::CheckpointResume::Live { position: 3 })
    );
    assert_eq!(cache.resume(1, &tokens), None);
    assert_eq!(cache.resume(0, &tokens[..3]), None);
}
