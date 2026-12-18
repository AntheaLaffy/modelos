// SPDX-License-Identifier: MIT
//! Actual row storage, bank leases and Memory metadata; no device math/fences.
use super::*;
use modelos_core::memory::{state, state::transfer::MappedRange};
use crate::flash::runtime::tests::{metadata_step, restore_version};
use modelos_core::image::BankBinding;
use modelos_core::engine::policy::{StepRound, batch::*};

fn prepare<'a>(slot: &mut FlashSlot<'a>, batch: &[Work], intent: BatchIntent<'_>) -> NativeBatch<'a> {
    let mut lease = slot.program_slots().reserve().unwrap();
    slot.prepare_program_step(Phase::Decode, batch, intent, &mut lease).unwrap();
    unsafe {
        let cpu = lease.aliases().extra.as_mut_ptr().cast::<u8>();
        (*cpu.add(crate::activation::preparation::StepStorage::new::<PreparedRound<'_>>().frame)
            .cast::<PreparedRound<'a>>()).plan
    }
}

pub(in crate::flash::runtime) fn groups<'a>(lease: &os_model::program::SlotLease<'a, 'a>, groups: &[BankGroup<'a>]) -> &'a mut [BankGroup<'a>] {
    unsafe {
        let cpu = lease.aliases().extra.as_mut_ptr().cast::<u8>();
        let prepared = cpu.add(crate::activation::preparation::StepStorage::new::<PreparedRound<'_>>().frame).cast::<PreparedRound<'a>>();
        let at = core::ptr::addr_of_mut!((*prepared).plan.groups).cast::<BankGroup<'a>>();
        core::ptr::copy_nonoverlapping(groups.as_ptr(), at, groups.len());
        core::slice::from_raw_parts_mut(at, groups.len())
    }
}

fn round<'a>(operands: &'a [&'a Mapping], plan: NativeBatch<'a>, lease: &os_model::program::SlotLease<'a, 'a>, window: NativeWindowFrame<'a>) -> PromptRound<'a> {
    PromptRound {
        captured: None,
        groups: groups(lease, &plan.groups[..plan.count]),
        resident: false, device_plan: false,
        operands,
        inputs: window.inputs,
        window: Some(window),
        native_tail: None,
        draft: None,
        fronts: [const { None }; MAX_WINDOW],
    }
}

fn version(slot: &FlashSlot<'_>, bank: u32) -> Option<Version> {
    slot.requests.iter().flatten().find(|r| r.bank == bank as usize)
        .map(|r| slot.request_version(r)).filter(|v| v.valid == 1 && v.position != 0)
}
fn publish(slot: &mut FlashSlot<'_>, output: &mut [u32]) -> Result<()> {
    let step = metadata_step();
    let proof = unsafe { step.retirement().unwrap() };
    for group in slot.native.as_ref().unwrap().groups.iter() {
        slot.requests[group.work.handle.slot as usize].as_ref().unwrap().reservation.begin_write(group.work.position);
    }
    slot.publish_native_batch(&proof, output)?;
    for group in slot.native.as_ref().unwrap().groups.iter() {
        unsafe { slot.requests[group.work.handle.slot as usize].as_ref().unwrap().reservation.release_writer_after_fence() };
    }
    Ok(())
}

pub(in crate::flash::runtime) fn exercise<'a>(
    model: &'a Model<'a>,
    native: &'a NativeExecutionFrame<'a>,
    banks: &'a [BankBinding<'a>],
    maps: &'a [&'a Mapping],
    composition: &'a Composition<'a>,
    cpu: *mut u8,
    host: MappedRange<'a>,
    filler: &'a crate::flash::walk::Filler,
) {
    let host_va = host.address();
    let works = [
        Work { handle: modelos_core::Handle { slot: 0 }, request: 1, position: 0, token: 11, count: 2 },
        Work { handle: modelos_core::Handle { slot: 1 }, request: 2, position: 0, token: 21, count: 1 },
    ];
    let mixed = [works[0], Work { position: 1, ..works[1] }];
    let publication_batches: [[Work; 1]; 4] = core::array::from_fn(|mode| [Work {
        request: 10 + mode as u32, position: u32::from(mode >= 2), count: 2, ..works[0]
    }]);
    let mut slot = FlashSlot::device_less(model, composition, native, filler);
    let lease = native.preparation.slots.reserve().unwrap();
    let mut bindings = [None; MAX_REQUESTS];
    bindings[0] = Some(&banks[0]);
    bindings[1] = Some(&banks[1]);
    slot.state_banks = bindings;
    slot.reserve(works[0], &[11, 12, 13, 14], 3).unwrap();
    slot.reserve(works[1], &[21, 22], 3).unwrap();
    let prepare_rows = |slot: &mut FlashSlot<'a>, batch: &[Work], round: StepRound, rows: u32, drafts: u32| {
        let ready: Vec<_> = batch.iter().map(|&work| ReadyRequest { work, ready_tokens: work.count, ..Default::default() }).collect();
        let demands: Vec<_> = batch.iter().flat_map(|w| [
            PassDemand { request: w.handle, pass: 0, target_rows: rows.max(w.count), target_query_work: 0 },
            PassDemand { request: w.handle, pass: 1, target_rows: rows.max(w.count) + drafts, target_query_work: 0 },
        ]).collect();
        let limits = [PassLimit { pass: 0, physical_rows: MAX_WINDOW as u32, query_work: 0, per_request_rows: MAX_WINDOW as u32 },
            PassLimit { pass: 1, physical_rows: 2 * MAX_WINDOW as u32, query_work: 0, per_request_rows: 2 * MAX_WINDOW as u32 }];
        let mut planner = Planner::new(batch.len(), demands.len()).unwrap();
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
            TokenBudget { round, useful_tokens: MAX_WINDOW as u64, passes: &mut limits.clone(), batch_slots: batch.len() as u32 }).unwrap();
        prepare(slot, batch, intent)
    };
    let plan = prepare_rows(&mut slot, &works, StepRound::Slots, 1, 0);
    assert_eq!((plan.count, plan.rows), (2, 3));
    assert_eq!(&plan.tokens[..3], &[11, 12, 21]);
    assert_eq!(&plan.positions[..3], &[0, 1, 0]);
    assert_eq!(&plan.previous[..3], &[[-1, -1], [-1, 11], [-1, -1]]);
    assert_eq!((plan.groups[0].bank.selected(), plan.groups[1].bank.selected()), (0, 1));
    assert_eq!((slot.checkpoint_layout(works[1], StateCopy::Restore(Version::default())).unwrap().unwrap().version, slot.requests[1].as_ref().unwrap().bank), (Version::default(), 1));
    let solo = prepare_rows(&mut slot, &works[..1], StepRound::Window, 1, 0);
    assert_eq!((solo.count, solo.rows, solo.drafts, solo.lookup), (1, 2, 0, None));
    assert_eq!(&solo.tokens[..2], &plan.tokens[..2]);
    assert_eq!(&solo.positions[..2], &plan.positions[..2]);
    assert_eq!(&solo.previous[..2], &plan.previous[..2]);
    assert!(slot.requests.iter().flatten().all(|r|
        r.reservation.version().valid == 0 && slot.request_version(r).position == 0));
    let frame = slot.native_execution;
    let execution = frame.layout;
    let mut window = frame.window;
    window.inputs = unsafe { frame.window.inputs.stage(&plan.tokens[..3], execution.window.capacity, plan.positions[..3].iter().copied()) };
    window.self_commit = false;
    assert!(slot.requests.iter().flatten().all(|r| r.reservation.version().valid == 0));
    let first = slot.requests[0].as_ref().unwrap().reservation.version();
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
        let (address, _) = crate::flash::vocabulary::PlanPlaces::window(&Base, window, Stage::Head)
            .live(0, crate::flash::vocabulary::NATIVE_TARGET_IDS)
            .unwrap();
        let pointer = unsafe { cpu.add((address - host_va) as usize).cast::<i32>() };
        for (i, &v) in values.iter().enumerate() {
            unsafe {
                pointer.add(i).write(v);
                window.targets[window.layout.capacity as usize + i].get().write(1.0f32.to_bits() as i32);
            }
        }
    }
    slot.native = Some(round(maps, plan, &lease, window));
    let mut output = [0xdeadbeef; 2];
    let window = slot.native.as_ref().unwrap().window.unwrap();
    slot.set_sampling(works[1], modelos_core::engine::Sampling { temperature: 0.8, top_p: 0.9, seed: 7 }).unwrap();
    slot.native.as_mut().unwrap().groups[1].answer = None;
    let vocab = model.image().description().vocab as usize;
    let logits = unsafe { cpu.add((window.logits_host.address() - host_va) as usize).cast::<f32>().add(2 * vocab) };
    unsafe { core::slice::from_raw_parts_mut(logits, vocab).fill(f32::NAN); }
    for bits in [0x7fffffff, f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits(), 1.0f32.to_bits()] {
        sample(&window, cpu, host_va, &[101, 102, 103]);
        unsafe { window.targets[window.layout.capacity as usize + 2].get().write(bits as i32); }
        assert_eq!((publish(&mut slot, &mut output), output, slot.requests[0].as_ref().unwrap().reservation.version()), (Err(Error::Invalid), [0xdeadbeef; 2], first));
    }
    slot.set_sampling(works[1], modelos_core::engine::Sampling::GREEDY).unwrap();
    slot.native.as_mut().unwrap().groups[1].answer = Some(22);
    sample(&window, cpu, host_va, &[101, 102, 103]);
    publish(&mut slot, &mut output).unwrap();
    assert_eq!(output, [13, 22]);
    assert_eq!(slot.version(works[0]).unwrap().position, 2);
    assert_eq!(slot.version(works[1]).unwrap().position, 1);
    assert_eq!(version(&slot, 0).unwrap().history, [11, 12]);
    assert_eq!(version(&slot, 1).unwrap().history, [-1, 21]);
    slot.native = None;

    for work in works {
        let reservation = &slot.requests[work.handle.slot as usize].as_ref().unwrap().reservation;
        reservation.begin_write(work.position);
        assert_eq!(slot.committed_output(work), Ok(None));
        unsafe { reservation.release_writer_after_fence() };
    }

    let request = slot.requests[0].as_mut().unwrap();
    let (count, token) = (request.count, request.prompt[2]);
    request.count = 2;
    request.prompt[2] = 105;
    let next = [Work { position: 2, token: 105, count: 1, ..works[0] }];
    slot.lookup = Some(Lookup {
        request: 0, at: 2, tokens: [201, 0, 0, 0, 0, 0, 0, 0], count: 1, matched: 3,
    });
    let solo = prepare_rows(&mut slot, &next, StepRound::Window, 2, 2);
    assert_eq!((solo.rows, solo.drafts, solo.lookup), (2, 2, Some(3)));
    assert_eq!(&solo.tokens[..2], &[0, 201]);
    assert_eq!(&solo.positions[..2], &[2, 3]);
    assert_eq!(&solo.previous[..2], &[[-1; 2]; 2]);
    let slots = prepare_rows(&mut slot, &next, StepRound::Slots, 1, 0);
    assert_eq!((slots.rows, slots.drafts, slots.lookup), (1, 0, None));
    assert_eq!((slots.tokens[0], slots.previous[0]), (0, [-1; 2]));
    assert_eq!(version(&slot, 0).unwrap().position, 2);
    // C4 can reduce the policy's lookup proposal independently of useful
    // progress. Preparation consumes that frozen width, without selecting again.
    slot.lookup.as_mut().unwrap().tokens[..3].copy_from_slice(&[201, 202, 203]);
    slot.lookup.as_mut().unwrap().count = 3;
    let mut sibling = slot.requests[1].take();
    for (sibling_present, advice, physical_rows, query_work, target_rows) in [
        (false, 3, 8, u64::MAX, 4), (false, 3, 3, u64::MAX, 3),
        (false, 3, 2, u64::MAX, 2), (false, 3, 1, u64::MAX, 1), (false, 1, 8, u64::MAX, 2), (false, 0, 8, u64::MAX, 1),
        (false, 3, 8, 8, 2), (true, 0, 8, u64::MAX, 1),
    ] {
        if sibling_present { slot.requests[1] = sibling.take(); }
        let mut ready = [ReadyRequest { work: next[0], ready_tokens: 1, proposals: advice, ..Default::default() }];
        let mut demands = [PassDemand::default(); 2 * MAX_WINDOW];
        let mut limits = [PassLimit::default(); 2];
        let (count, budget) = slot.program_facts(modelos_core::Phase::Decode,
            &mut ready, &mut demands, &mut limits).unwrap();
        let (round, useful_tokens, batch_slots, passes) =
            (budget.round, budget.useful_tokens, budget.batch_slots, budget.passes.len());
        limits[0].physical_rows = physical_rows;
        limits[0].query_work = query_work;
        let budget = TokenBudget { round, useful_tokens, batch_slots, passes: &mut limits[..passes] };
        let mut planner = Planner::new(1, 2).unwrap();
        let intent = planner.plan_next(&ReadySnapshot {
            ready_requests: &ready, pass_demands: &demands[..count],
        }, budget).unwrap();
        assert_eq!((intent.entries[0].useful_tokens, count), (1, passes * (1 + advice as usize)));
        let passes = intent.request_passes().next().unwrap();
        assert_eq!(passes[0].target_rows, target_rows);
        let prepared = prepare(&mut slot, &next, intent);
        assert_eq!(prepared.rows, target_rows);
        assert_eq!(&prepared.tokens[..target_rows as usize], &[0, 201, 202, 203][..target_rows as usize]);
        assert_eq!(prepared.lookup, (target_rows > 1).then_some(3));
    }
    assert!(slot.mixed());
    let works_mixed = [next[0], Work { count: 2, ..works[1] }];
    let mut ready = works_mixed.map(|work| ReadyRequest {
        work,
        ready_tokens: work.count, proposals: 0, ..Default::default() });
    let mut demands = [PassDemand::default(); 4];
    let mut limits = [PassLimit::default(); 2];
    let (count_mixed, budget) = slot.program_facts(modelos_core::Phase::Prefill,
        &mut ready, &mut demands, &mut limits).unwrap();
    let mut planner = Planner::new(2, 4).unwrap();
    let intent = planner.plan_next(&ReadySnapshot {
        ready_requests: &ready, pass_demands: &demands[..count_mixed],
    }, budget).unwrap();
    assert_eq!(intent.entries.len(), 2);
    let prepared = prepare(&mut slot, &works_mixed, intent);
    assert_eq!((prepared.count, prepared.rows), (2, 3));
    assert_eq!(&prepared.tokens[..3], &[0, 21, 22]);
    assert_eq!(&prepared.positions[..3], &[2, 0, 1]);
    assert!(!prepared.groups[0].known && prepared.groups[1].known);
    assert_eq!(prepared.groups[..prepared.count].iter().map(|g| g.bank.selected()).collect::<Vec<_>>(), [0, 1]);
    let saved = slot.requests[1].as_ref().unwrap().count;
    slot.requests[1].as_mut().unwrap().count = 10;
    assert_eq!((slot.checkpoint_layout(works[1], StateCopy::Restore(Version::default())).unwrap().unwrap().version, slot.requests[1].as_ref().unwrap().bank), (Version::default(), 1));
    slot.filler.set_placement(modelos_core::engine::policy::abi::Placement { prefill: 1, ..slot.filler.fills.placement.get() });
    ready[1].work = works[1]; ready[1].ready_tokens = 10;
    let (n, budget) = slot.program_facts(modelos_core::Phase::Prefill,
        &mut ready[1..], &mut demands, &mut limits).unwrap();
    assert_eq!((budget.round, n, ready[1].ready_tokens), (StepRound::Prefill, 1, 9));
    let intent = planner.plan_next(&ReadySnapshot {
        ready_requests: &ready[1..], pass_demands: &demands[..n],
    }, budget).unwrap();
    let mut join = unsafe { alloc::boxed::Box::<modelos_core::engine::policy::abi::Join>::new_zeroed().assume_init() };
    slot.read_join(&mut join, &works[1..], intent);
    assert_eq!((join.pcie_supported, join.room), (1, 32));
    assert!((0..model.experts().layers()).all(|layer| composition.device(crate::flash::runtime::DeviceBuffer::StreamRing).bytes() >= u64::from(join.room) * model.experts().format(layer).unwrap().bytes));
    slot.requests[1].as_mut().unwrap().count = saved;
    slot.filler.set_placement(modelos_core::engine::policy::abi::Placement { prefill: 0, ..slot.filler.fills.placement.get() });
    assert_eq!(version(&slot, 0).unwrap().position, 2);
    let request = slot.requests[0].as_mut().unwrap();
    (request.count, request.prompt[2]) = (count, token);
    slot.lookup = None;

    // The owner answers the committed sibling before planning the remaining row.
    assert_eq!(slot.committed_output(Work { count: 1, ..mixed[0] }), Ok(Some(12)));
    let plan = prepare_rows(&mut slot, &mixed[1..], StepRound::Slots, 1, 0);
    assert_eq!((plan.count, plan.rows), (1, 1));
    assert_eq!(plan.groups[0].bank.selected(), 1);
    let unchanged = version(&slot, 0).unwrap();
    let mut window = frame.window;
    window.inputs = unsafe { frame.window.inputs.stage(&plan.tokens[..1], execution.window.capacity, plan.positions[..1].iter().copied()) };
    window.self_commit = false;
    sample(&window, cpu, host_va, &[777]);
    slot.native = Some(round(maps, plan, &lease, window));
    publish(&mut slot, &mut output[..1]).unwrap();
    assert_eq!(output[0], 777);
    assert_eq!(version(&slot, 0), Some(unchanged));
    assert_eq!(version(&slot, 1).unwrap().position, 2);
    assert_eq!(version(&slot, 1).unwrap().history, [21, 22]);
    slot.native = None;
    let saved = version(&slot, 1).unwrap();
    slot.release(mixed[1]).unwrap();
    let replacement = Work { handle: modelos_core::Handle { slot: 1 }, request: 3, token: 91, position: 0, count: 1 };
    slot.reserve(replacement, &[91, 92, 93], 1).unwrap();
    let new = slot.requests[replacement.handle.slot as usize].as_ref().unwrap();
    assert_eq!(slot.version(replacement).unwrap().position, 0);
    assert_eq!(new.reservation.version().valid, 0);
    assert_eq!(&new.prompt[..3], &[91, 92, 93]);

    // A SAVE takes the Request's own bank at its committed Version; a prefix
    // save must name that position; an in-flight bank waits for Commit.
    let held = version(&slot, 0).unwrap();
    assert_eq!(slot.checkpoint_layout(works[0], StateCopy::SavePrefix(held.position as u32)).unwrap().unwrap().version, held);
    assert_eq!(slot.checkpoint_layout(works[0], StateCopy::SavePrefix(1)), Ok(None));
    let layout = slot.checkpoint_layout(works[0], StateCopy::Save).unwrap().unwrap();
    assert_eq!(layout.version, held);
    let mut regions = alloc::vec![modelos_core::memory::Region::default(); layout.space.region_capacity as usize];
    slot.checkpoint(works[0], StateCopy::Save, layout, &mut regions).unwrap();
    assert_eq!(regions.iter().map(|r| r.bytes).sum::<u64>(), layout.space.payload_bytes);
    slot.requests[0].as_ref().unwrap().reservation.begin_write(0);
    assert_eq!(slot.checkpoint_layout(works[0], StateCopy::Save), Ok(None));
    unsafe { slot.requests[0].as_ref().unwrap().reservation.release_writer_after_fence() };
    assert_eq!(slot.checkpoint_layout(replacement, StateCopy::Save), Ok(None));

    slot.release(works[0]).unwrap();
    slot.release(replacement).unwrap();
    let next = Work { request: 4, token: 21, ..replacement };
    slot.reserve(next, &[21, 22, 999], 1).unwrap();
    assert_eq!(slot.requests[next.handle.slot as usize].as_ref().unwrap().bank, 0);
    let layout = slot.checkpoint_layout(next, StateCopy::Restore(saved)).unwrap().unwrap();
    assert_eq!(layout.version, saved);
    regions.resize(layout.space.region_capacity as usize, Default::default());
    slot.checkpoint(next, StateCopy::Restore(saved), layout, &mut regions).unwrap();
    slot.release(next).unwrap();
    slot.reserve(next, &[21, 23, 999], 1).unwrap();
    assert_eq!(slot.checkpoint_layout(next, StateCopy::Restore(saved)).unwrap().unwrap().version, saved);
    slot.release(next).unwrap();
    slot.reserve(next, &[21, 22], 1).unwrap();
    assert_eq!(slot.checkpoint_layout(next, StateCopy::Restore(saved)).unwrap().unwrap().version, saved);

    assert_eq!(slot.requests[1].as_ref().unwrap().reservation.version().position, 0);

    // Prefix chunks, known windows and speculative windows all use the
    // same production Commit/publication loop on the charged frame.
    slot.release(next).unwrap();
    for (mode, batch) in publication_batches.iter().enumerate() {
        let position = batch[0].position;
        slot.reserve(batch[0], match mode { 0 => &[11, 12, 13, 14][..], 1 => &[11, 12][..], _ => &[11][..] }, 4).unwrap();
        let reservation = &slot.requests[0].as_ref().unwrap().reservation;
        unsafe { reservation.initialize_after_fence() };
        if mode >= 2 {
            let request = slot.requests[0].as_mut().unwrap();
            let step = metadata_step();
            let proof = unsafe { step.retirement().unwrap() };
            request.reservation.begin_write(0);
            let commit = request.reservation.commit_item(&proof, &[11], 1);
            unsafe { state::commit_batch(&commit, 1); request.reservation.release_writer_after_fence(); };

            request.prompt[1] = 17;
            request.drafts[0] = 201;
        }
        let tokens = if mode >= 2 { [17, 201] } else { [11, 12] };
        let mut window = frame.window;
        window.inputs = unsafe { frame.window.inputs.stage(&tokens, execution.window.capacity, [position, position + 1].iter().copied()) };
        window.self_commit = false;
        sample(&window, cpu, host_va, &[101, 102]);
        let planned = prepare_rows(&mut slot, batch, StepRound::Window, 2, 0);
        let mut r = round(maps, planned, &lease, window);
        if mode == 0 {
            r.window = None;
            r.inputs = unsafe { composition.inputs.stage(&[11, 12], composition.layout().capacity, 0..2) };
        } else {
            r.native_tail = Some(super::window::NativeTail {
                parts: [const { None }; MAX_WINDOW],
                keep: if mode == 3 { 1 } else { 2 }, generated: 0, known: mode == 1, lookup: None, started: 0,
            });
        }
        slot.requests[0].as_ref().unwrap().reservation.begin_write(0);
        slot.native = Some(r);
        let mut answer = [0xdeadbeef];
        let expected = match mode { 0 => 13, 1 => 102, _ => 101 };
        if mode == 1 {
            // A bad late device token changes neither Version nor public output.
            sample(&window, cpu, host_va, &[101, -1]);
            assert_eq!(publish(&mut slot, &mut answer), Err(Error::Invalid));
            assert_eq!(answer, [0xdeadbeef]);
            assert_eq!(slot.requests[0].as_ref().unwrap().reservation.version().position, 0);
            assert!(slot.requests[0].as_ref().unwrap().reservation.writer());
            sample(&window, cpu, host_va, &[101, 102]);
        }
        publish(&mut slot, &mut answer).unwrap();
        assert_eq!(answer, [expected]);
        let committed = slot.version(batch[0]).unwrap();
        let keep = if mode == 3 { 1 } else { 2 };
        assert_eq!((committed.position, slot.native.as_ref().unwrap().groups[0].rows), (u64::from(position + keep), 2));
        assert_eq!(committed.history, if mode == 3 { [11, 17] } else { tokens.map(|token| token as i32) });
        if mode >= 2 {
            assert_eq!(&slot.requests[0].as_ref().unwrap().prompt[2..(position + keep + 1) as usize], &[101, 102][..keep as usize]);
        }
        slot.requests[0].as_ref().unwrap().reservation.begin_write(0);
        assert_eq!(slot.committed_output(batch[0]), Ok(None));
        unsafe { slot.requests[0].as_ref().unwrap().reservation.release_writer_after_fence() };
        assert_eq!(slot.committed_output(batch[0]), Ok(Some(expected)));
        slot.native = None;
        let sibling = version(&slot, 1);
        restore_version(slot.requests[0].as_ref().unwrap(), Version::default());
        assert_eq!(slot.requests[0].as_ref().unwrap().reservation.version().valid, 0);
        assert!(version(&slot, 0).is_none());
        assert_eq!(version(&slot, 1), sibling);
        assert_eq!(slot.committed_output(batch[0]), Ok(None));
        slot.native = None;
        slot.release(batch[0]).unwrap();
    }

    // The owner publishes the solo round before releasing its Request;
    // reusing the slot then leaves the new prompt and bank untouched.
    slot.reserve(works[0], &[11, 12, 13], 1).unwrap();
    let plan = prepare_rows(&mut slot, &works[..1], StepRound::Window, 2, 0);
    let mut window = frame.window;
    window.inputs = unsafe { frame.window.inputs.stage(&plan.tokens[..2], execution.window.capacity, plan.positions[..2].iter().copied()) };
    window.self_commit = false;
    sample(&window, cpu, host_va, &[101, 102]);
    let mut r = round(maps, plan, &lease, window);
    r.native_tail = Some(super::window::NativeTail {
        parts: [const { None }; MAX_WINDOW], keep: 2, generated: 0,
        known: true, lookup: None, started: 0,
    });
    slot.native = Some(r);
    let mut answer = [0xdeadbeef];
    publish(&mut slot, &mut answer).unwrap();
    assert_eq!(answer, [13]);
    assert_eq!(version(&slot, 0).unwrap().position, 2);
    assert_eq!(version(&slot, 0).unwrap().history, [11, 12]);
    slot.native = None;
    slot.release(works[0]).unwrap();
    let replacement = Work { request: 99, ..works[0] };
    slot.reserve(replacement, &[91, 92, 93], 1).unwrap();
    assert_eq!(slot.version(replacement).unwrap().valid, 0);
    assert_eq!(slot.prompt(replacement).unwrap(), &[91, 92, 93]);
    slot.release(replacement).unwrap();
}
