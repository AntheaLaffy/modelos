// SPDX-License-Identifier: MIT
//! Actual row storage, bank leases and Memory metadata; no device math/fences.
use super::*;
use modelos_core::{image::BankBinding, memory::Version};

fn round<'a>(
    batch: &'a [Work],
    operands: &'a [&'a Mapping],
    plan: NativeBatch,
    window: NativeWindowFrame<'a>,
) -> PromptRound<'a> {
    let g = plan.first();
    PromptRound {
        batch,
        banked: Some(plan),
        operands,
        request: g.request,
        bank: g.bank,
        rows: plan.rows,
        position: g.work.position,
        inputs: None,
        window: Some(window),
        native_tail: None,
        owned: true,
        reset: g.reset,
        copies: [(0, 0, 0); MAX_COPIES],
        copied: 0,
        reset_at: 0,
        phase: Phase::NativeComplete,
        layer: 0,
        shared_issued: false,
        policy: None,
        summary: Summary {
            experts: 0,
            gpu_rows: 0,
            cpu_rows: 0,
        },
        on_cpu: [false; EXPERTS],
        group: 0,
        cpu: 0,
        members: [0; GROUP],
        misses: [0; GROUP],
        missing: 0,
        group_rows: None,
        source: None,
        fill: None,
        ring: 0,
        next_missing: 0,
        transfer: None,
        staged: None,
        compute: None,
        sequence: 0,
        scan_first: 0,
        scan_quantized: false,
        mtp: 0,
        mtp_end: 0,
        first_needed: 0,
        draft: None,
        conversation_saves: [const { None }; MAX_REQUESTS],
        conversation_next: 0,
        after_save: None,
    }
}

pub(in crate::flash::runtime) fn exercise(
    model: &Model<'_>,
    native: NativeExecutionFrame<'_>,
    banks: &[BankBinding<'_>],
    maps: &[&Mapping],
    cpu: *mut u8,
    host_va: u64,
) {
    crate::flash::runtime::checkpoints::cache::tests::exercise(native.conversation());
    live_bank_keys_are_independent_of_snapshot_spares_and_request_buffers(native.conversation());
    let works = [
        Work {
            handle: modelos_core::Handle {
                slot: 1,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 11,
            count: 2,
        },
        Work {
            handle: modelos_core::Handle {
                slot: 2,
                generation: 1,
            },
            request: 2,
            position: 0,
            token: 21,
            count: 1,
        },
    ];
    let mut slot = FlashSlot::device_less(6, model);
    slot.bind_native_execution(native);
    let mut bindings = [None; MAX_REQUESTS];
    bindings[0] = Some(&banks[0]);
    bindings[1] = Some(&banks[1]);
    slot.bind_state_banks(bindings);
    slot.load(&modelos_core::Image::graph(&model.facts(), 0).unwrap())
        .unwrap();
    slot.reserve(works[0], &[11, 12, 13, 14], 3).unwrap();
    slot.reserve(works[1], &[21, 22], 3).unwrap();
    let plan = slot.native_row_plan(&works).unwrap().unwrap();
    assert_eq!((plan.count, plan.rows), (2, 3));
    assert_eq!(&plan.tokens[..3], &[11, 12, 21]);
    assert_eq!(&plan.positions[..3], &[0, 1, 0]);
    assert_eq!(&plan.previous[..3], &[[-1, -1], [-1, 11], [-1, -1]]);
    assert_eq!(plan.groups[0].unwrap().bank, 0);
    assert_eq!(plan.groups[1].unwrap().bank, 1);
    assert!(slot
        .requests
        .iter()
        .flatten()
        .all(|r| r.bank.is_none() && r.frontier == 0));
    slot.conversation_writing(0, 0, 0).unwrap();
    slot.conversation_inputs(1, 1, 0).unwrap();
    let frame = slot.native_execution.as_ref().unwrap();
    let window =
        unsafe { frame.window_rows(model, &plan.tokens[..3], &plan.positions[..3], false, false) }
            .unwrap();
    for bank in 0..2 {
        let record = unsafe { frame.version_record(bank) }.unwrap();
        assert_eq!(unsafe { state::initialize(record) }, 0);
        frame.remember(bank, unsafe { record.read() }).unwrap();
    }
    let first = frame.saved_for(0).unwrap().version;
    let second = frame.saved_for(1).unwrap().version;
    // Ready-phase fixture supplies frozen head IDs only, never model output
    // arithmetic or transport. Existing ABI tests cover physical Commit Calls.
    let target = unsafe { window.target_tokens(model.image().description().vocab) };
    assert!(target.is_err(), "unwritten output cells are not samples");
    // The readback is in the same actual charged Object as window metadata.
    struct Base;
    impl modelos_core::model::graph::Places for Base {
        fn weight(&self, _: u32, _: u32) -> Result<(u64, u64)> {
            Err(Error::Invalid)
        }
        fn state(&self, _: u32) -> Result<(u64, u64)> {
            Err(Error::Invalid)
        }
        fn live(&self, _: u32, _: u32) -> Result<(u64, u64)> {
            Err(Error::Invalid)
        }
    }
    fn sample(window: &NativeWindowFrame<'_>, cpu: *mut u8, host_va: u64, values: &[i32]) {
        use modelos_core::model::graph::Places;
        let (address, _) = window
            .head_places(&Base)
            .live(0, crate::flash::vocabulary::NATIVE_TARGET_IDS)
            .unwrap();
        // NativeFrame's public window ports retain this coherent host view.
        let pointer = unsafe { cpu.add((address - host_va) as usize).cast::<i32>() };
        for (i, &v) in values.iter().enumerate() {
            unsafe {
                pointer.add(i).write(v);
            }
        }
    }
    sample(&window, cpu, host_va, &[101, 102, 103]);
    let bad = Version {
        epoch: u64::MAX,
        ..second
    };
    unsafe {
        frame.version_record(1).unwrap().write(bad);
    }
    frame.remember(1, bad).unwrap();
    slot.native = Some(round(&works, maps, plan, window));
    let mut output = [0xdeadbeef; 2];
    assert_eq!(slot.publish_native_batch(&mut output), Err(Error::Invalid));
    assert_eq!(output, [0xdeadbeef; 2]);
    assert_eq!(slot.conversation.as_ref().unwrap().live_version(0), None);
    assert_eq!(slot.conversation.as_ref().unwrap().live_version(1), None);
    let frame = slot.native_execution.as_ref().unwrap();
    assert_eq!(unsafe { frame.version_record(0).unwrap().read() }, first);
    assert!(frame.saved_for(0).is_some() && frame.saved_for(1).is_some());
    unsafe {
        frame.version_record(1).unwrap().write(second);
    }
    frame.remember(1, second).unwrap();
    // A corrupt second key cannot advance the first canonical Version either.
    unsafe { slot.conversation.as_mut().unwrap().begin_inputs(1, &[999]) }.unwrap();
    assert_eq!(slot.publish_native_batch(&mut output), Err(Error::Stale));
    assert_eq!(output, [0xdeadbeef; 2]);
    assert_eq!(
        unsafe {
            slot.native_execution
                .as_ref()
                .unwrap()
                .version_record(0)
                .unwrap()
                .read()
        },
        first
    );
    unsafe { slot.conversation.as_mut().unwrap().begin_inputs(1, &[]) }.unwrap();
    slot.publish_native_batch(&mut output).unwrap();
    assert_eq!(output, [13, 22]);
    assert_eq!(slot.requests[0].as_ref().unwrap().frontier, 2);
    assert_eq!(slot.requests[1].as_ref().unwrap().frontier, 1);
    let frame = slot.native_execution.as_ref().unwrap();
    assert_eq!(frame.version(0).unwrap().history, [11, 12]);
    assert_eq!(frame.version(1).unwrap().history, [-1, 21]);
    assert!(frame.saved().is_none());
    slot.native = None;

    // Both idle slots keep consumed keys, independently of Request reuse and
    // the main session's selected checkpoint bank. No snapshot is copied.
    slot.release(works[0]).unwrap();
    slot.release(works[1]).unwrap();
    let cache = slot.conversation.as_ref().unwrap();
    assert_eq!(cache.bank(), Some(0));
    assert_eq!(cache.live_version(0).unwrap().position, 2);
    assert_eq!(cache.live_version(1).unwrap().position, 1);
    slot.reserve(works[0], &[11, 12, 13, 14], 3).unwrap();
    assert_eq!(slot.resumed(works[0]), 2);
    assert_eq!(slot.requests[0].as_ref().unwrap().bank, Some(0));
    assert!(
        slot.conversation_resume(&[11, 12, 13, 14]).is_none(),
        "an active bank is not a reuse source"
    );
    let frame = slot.native_execution.as_ref().unwrap();
    frame.remember(1, frame.version(1).unwrap()).unwrap();
    assert!(
        slot.conversation_resume(&[21, 22]).is_none(),
        "a pending recovery is not live state"
    );
    assert_eq!(slot.conversation.as_ref().unwrap().live_version(1), None);
    let frame = slot.native_execution.as_ref().unwrap();
    frame.release_saved(1);
    frame.published(1);
    let version = frame.version(1).unwrap();
    unsafe {
        slot.conversation
            .as_mut()
            .unwrap()
            .record_live(1, version, &[21, 22])
    }
    .unwrap();
    slot.reserve(works[1], &[21, 22], 3).unwrap();
    assert_eq!(slot.resumed(works[1]), 1);
    assert_eq!(slot.requests[1].as_ref().unwrap().bank, Some(1));

    // A held sibling needs no physical row. Release/reuse after planning may
    // drop its answer, while the old bank must still publish consumed inputs.
    let mixed = [
        works[0],
        Work {
            position: 1,
            ..works[1]
        },
    ];
    let plan = slot.native_row_plan(&mixed).unwrap().unwrap();
    assert_eq!((plan.count, plan.rows), (1, 1));
    assert_eq!(plan.groups[0].unwrap().bank, 1);
    assert_eq!(plan.groups[0].unwrap().index, 1);
    slot.conversation_inputs(1, 1, 1).unwrap();
    let frame = slot.native_execution.as_ref().unwrap();
    let unchanged = frame.version(0).unwrap();
    let window =
        unsafe { frame.window_rows(model, &plan.tokens[..1], &plan.positions[..1], false, false) }
            .unwrap();
    assert!(!window.self_commits());
    sample(&window, cpu, host_va, &[777]);
    frame.remember(1, frame.version(1).unwrap()).unwrap();
    slot.native = Some(round(&mixed, maps, plan, window));
    slot.release(mixed[1]).unwrap();
    let replacement = Work {
        handle: modelos_core::Handle {
            slot: 2,
            generation: 2,
        },
        request: 3,
        token: 91,
        position: 0,
        count: 1,
    };
    slot.reserve(replacement, &[91, 92, 93], 1).unwrap();
    slot.publish_native_batch(&mut output).unwrap();
    assert_eq!(output, [13, 777]);
    let frame = slot.native_execution.as_ref().unwrap();
    assert_eq!(frame.version(0), Some(unchanged));
    assert_eq!(frame.version(1).unwrap().position, 2);
    assert_eq!(frame.version(1).unwrap().history, [21, 22]);
    assert_eq!(
        slot.conversation.as_ref().unwrap().live_version(1),
        frame.version(1)
    );
    let new = slot.requests[slot.slot(replacement).unwrap()]
        .as_ref()
        .unwrap();
    assert_eq!(new.frontier, 0);
    assert_eq!(new.bank, None);
    assert_eq!(&new.prompt[..3], &[91, 92, 93]);
    assert!(frame.saved().is_none());
    slot.native = None;

    slot.release(works[0]).unwrap();
    slot.release(replacement).unwrap();
    let continued = Work {
        request: 4,
        token: 21,
        ..replacement
    };
    slot.reserve(continued, &[21, 22, 999], 1).unwrap();
    assert_eq!(
        slot.resumed(continued),
        2,
        "the released old Request's consumed inputs survived its replacement"
    );
    assert_eq!(
        slot.requests[slot.slot(continued).unwrap()]
            .as_ref()
            .unwrap()
            .bank,
        Some(1)
    );
    slot.release(continued).unwrap();
    let sequence = [11u32, 12, 13, 14, 15];
    let frame = slot.native_execution.as_ref().unwrap();
    let record = unsafe { frame.version_record(1) }.unwrap();
    assert_eq!(unsafe { state::initialize(record) }, 0);
    let commit = state::Commit {
        version: record,
        tokens: sequence.as_ptr().cast(),
        rows: 3,
        keep: 3,
        position: 0,
    };
    assert_eq!(unsafe { state::commit_batch(&commit, 1) }, 0);
    frame.published(1);
    let version = frame.version(1).unwrap();
    unsafe {
        slot.conversation
            .as_mut()
            .unwrap()
            .record_live(1, version, &sequence)
    }
    .unwrap();
    // Equal positions alone are insufficient: the actual Memory epoch must
    // still be the recorded publication. A stale sibling falls back to bank0.
    assert_eq!(unsafe { state::copy_version(record, &version) }, 0);
    assert_eq!(slot.conversation_resume(&sequence).unwrap().0, 0);
    assert_eq!(slot.conversation.as_ref().unwrap().live_version(1), None);
    let version = slot.native_execution.as_ref().unwrap().version(1).unwrap();
    unsafe {
        slot.conversation
            .as_mut()
            .unwrap()
            .record_live(1, version, &sequence)
    }
    .unwrap();
    let next = Work {
        request: 5,
        token: 11,
        ..replacement
    };
    slot.reserve(next, &sequence, 1).unwrap();
    assert_eq!(slot.resumed(next), 3, "the deepest matching idle bank wins");
    assert_eq!(
        slot.requests[slot.slot(next).unwrap()]
            .as_ref()
            .unwrap()
            .bank,
        Some(1)
    );
    let sibling = Work { request: 6, ..next };
    slot.reserve(sibling, &sequence, 1).unwrap();
    assert_eq!(
        slot.resumed(sibling),
        2,
        "an active deeper bank leaves the idle shorter prefix available"
    );
    assert_eq!(
        slot.requests[slot.slot(sibling).unwrap()]
            .as_ref()
            .unwrap()
            .bank,
        Some(0)
    );
    assert!(slot.conversation_resume(&sequence).is_none());
}

fn live_bank_keys_are_independent_of_snapshot_spares_and_request_buffers(
    frame: crate::flash::runtime::checkpoints::ConversationFrame<'_>,
) {
    use crate::flash::runtime::checkpoints::CheckpointResume;
    use modelos_core::memory::{
        state::{self, Commit},
        Version,
    };
    assert!(frame.layout().banks >= 2);
    let version = |tokens: &[u32]| {
        let mut v = Version::default();
        assert_eq!(unsafe { state::initialize(&mut v) }, 0);
        let c = Commit {
            version: &mut v,
            tokens: tokens.as_ptr().cast(),
            rows: tokens.len() as u32,
            keep: tokens.len() as u32,
            position: 0,
        };
        assert_eq!(unsafe { state::commit_batch(&c, 1) }, 0);
        v
    };
    let mut cache = frame.cache();
    let mut a = [10, 11, 12, 99];
    let mut b = [20, 21, 88];
    let av = version(&a[..3]);
    let bv = version(&b[..2]);
    cache.rewriting(0, &a, 0);
    unsafe { cache.record_live(0, av, &a) }.unwrap();
    unsafe { cache.record_live(1, bv, &b) }.unwrap();
    a.fill(77);
    b.fill(66);
    assert_eq!(
        cache.bank(),
        Some(0),
        "a finished sibling does not clear the main chain"
    );
    assert_eq!(cache.live_version(0), Some(av));
    assert_eq!(cache.live_version(1), Some(bv));
    assert_eq!(
        cache.resume(0, &[10, 11, 12, 13]),
        Some(CheckpointResume::Live { position: 3 })
    );
    assert_eq!(
        cache.resume(1, &[20, 21, 22]),
        Some(CheckpointResume::Live { position: 2 })
    );
    assert_eq!(
        cache.resume(0, &[10, 11, 12]),
        None,
        "leave the final sampling input"
    );
    assert_eq!(cache.resume(1, &[20, 99, 22]), None);
    // Saving all seven metadata keys must not change either live record.
    for slot in 0..frame.layout().slots() {
        unsafe { frame.stage(slot, &[42, 43]) }.unwrap();
    }
    assert_eq!(
        cache.resume(0, &[10, 11, 12, 13]),
        Some(CheckpointResume::Live { position: 3 })
    );
    assert_eq!(
        cache.resume(1, &[20, 21, 22]),
        Some(CheckpointResume::Live { position: 2 })
    );
    let bad = Version {
        history: [21, 99],
        ..bv
    };
    assert_eq!(
        unsafe { cache.record_live(1, bad, &[20, 21]) },
        Err(Error::Invalid)
    );
    assert_eq!(cache.live_version(1), Some(bv));
    assert_eq!(
        cache.resume(1, &[20, 21, 22]),
        Some(CheckpointResume::Live { position: 2 })
    );
    assert_eq!(
        unsafe { cache.record_live(frame.layout().banks, bv, &[20, 21]) },
        Err(Error::Invalid)
    );
    cache.invalidate(0);
    assert_eq!(cache.live_version(0), None);
    assert_eq!(
        cache.resume(1, &[20, 21, 22]),
        Some(CheckpointResume::Live { position: 2 })
    );
    cache.rewriting(1, &[20, 99], 1);
    assert_eq!(cache.live_version(1), None);
}
