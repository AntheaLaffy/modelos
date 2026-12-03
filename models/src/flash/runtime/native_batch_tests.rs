// SPDX-License-Identifier: MIT
//! Actual row storage, bank leases and Memory metadata; no device math/fences.
use super::*;
use modelos_core::memory::state;
use modelos_core::image::BankBinding;

fn round<'a>(
    operands: &'a [&'a Mapping],
    plan: NativeBatch,
    window: NativeWindowFrame<'a>,
) -> PromptRound<'a> {
    PromptRound {
        captured: None,
        groups: plan.groups,
        device_plan: false,
        operands,
        inputs: *window.inputs(),
        window: Some(window),
        native_tail: None,
        draft: None,
        fronts: [const { None }; MAX_WINDOW],
    }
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
    let mut bindings = [None; MAX_REQUESTS];
    bindings[0] = Some(&banks[0]);
    bindings[1] = Some(&banks[1]);
    slot.state_banks = bindings;
    slot.reserve(works[0], &[11, 12, 13, 14], 3).unwrap();
    slot.reserve(works[1], &[21, 22], 3).unwrap();
    let plan = slot.native_row_plan(&works, modelos_core::engine::policy::StepRound::Slots, 1, 0).unwrap();
    assert_eq!((plan.groups.iter().flatten().count(), plan.rows), (2, 3));
    assert_eq!(&plan.tokens[..3], &[11, 12, 21]);
    assert_eq!(&plan.positions[..3], &[0, 1, 0]);
    assert_eq!(&plan.previous[..3], &[[-1, -1], [-1, 11], [-1, -1]]);
    assert_eq!(plan.groups[0].unwrap().bank, 0);
    assert_eq!(plan.groups[1].unwrap().bank, 1);
    slot.requests[0].as_mut().unwrap().bank = Some(1);
    let reordered = slot.native_row_plan(&works, modelos_core::engine::policy::StepRound::Slots, 1, 0).unwrap();
    assert_eq!(reordered.groups[0].unwrap().bank, 1);
    assert_eq!(reordered.groups[1].unwrap().bank, 0);
    assert_eq!(slot.snapshot_bank(works[1], StateCopy::Restore(Version::default())), Ok(0));
    slot.requests[0].as_mut().unwrap().bank = None;
    // Solo windows and slots write the same token/position/history records.
    let solo = slot.native_row_plan(&works[..1], modelos_core::engine::policy::StepRound::Window, 1, 0).unwrap();
    assert_eq!((solo.groups.iter().flatten().count(), solo.rows, solo.drafts, solo.lookup), (1, 2, 0, None));
    assert_eq!(&solo.tokens[..2], &plan.tokens[..2]);
    assert_eq!(&solo.positions[..2], &plan.positions[..2]);
    assert_eq!(&solo.previous[..2], &plan.previous[..2]);
    assert!(slot.requests.iter().flatten().all(|r|
        r.bank.is_none() && slot.request_version(r).position == 0));
    let frame = slot.native_execution;
    let execution = frame.layout;
    let window =
        unsafe { NativeWindowFrame::initialize_rows(&execution.window,
            frame.inputs.stage(&plan.tokens[..3], execution.window.capacity, plan.positions[..3].iter().copied()).unwrap(), false,
            frame.cpu(execution.window_host), frame.host.sub(execution.window_host.offset, execution.window_host.bytes),
            frame.workspace.sub(execution.window_device.offset, execution.window_device.bytes)) }
            .unwrap();
    for bank in 0..2 {
        let record = unsafe { frame.version_record(bank) };
        unsafe { state::initialize(record) };
        assert!(frame.version(bank).is_none(), "empty initialization is not publication");
    }
    // All selected banks reset through one charged list, with no owner cursor.
    let initial = round(maps, plan, window);
    let expected = (0..2).map(|bank| model.native_state().unwrap().reset(bank).count()).sum::<usize>();
    composition.prelude_copies(|copies| {
        let count = slot.native_bank_state(&initial, copies)?;
        assert_eq!(count, expected);
        Ok(count)
    }).unwrap();
    for bank in 0..2 { assert!(frame.version(bank).is_none()); }
    // The following readback fixture starts from fenced initialization metadata.
    for bank in 0..2 { unsafe { state::initialize(frame.version_record(bank)) }; }
    let first = unsafe { frame.version_record(0).read() };
    // Ready-phase fixture supplies frozen head IDs only, never model output
    // arithmetic or transport. Existing ABI tests cover physical Commit Calls.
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
        let (address, _) = crate::flash::vocabulary::PlanPlaces::window(&Base, window, Stage::Head)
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
    sample(&window, cpu, host_va, &[101, -1, 103]);
    let target = unsafe { window.target_tokens(model.image().description().vocab) };
    assert!(target.is_err(), "out-of-range head IDs are not samples");
    slot.native = Some(round(maps, plan, window));
    let mut output = [0xdeadbeef; 2];
    assert_eq!(slot.publish_native_batch(&mut output), Err(Error::Invalid));
    assert_eq!(output, [0xdeadbeef; 2]);
    let frame = slot.native_execution;
    assert_eq!(unsafe { frame.version_record(0).read() }, first);
    assert!(slot.requests.iter().flatten().all(|r| r.bank.is_none()));
    let window = slot.native.as_ref().unwrap().window.as_ref().unwrap();
    sample(window, cpu, host_va, &[101, 102, 103]);
    let window = *window;
    slot.publish_native_batch(&mut output).unwrap();
    assert_eq!(output, [13, 22]);
    assert_eq!(slot.version(works[0]).unwrap().position, 2);
    assert_eq!(slot.version(works[1]).unwrap().position, 1);
    let frame = slot.native_execution;
    assert_eq!(frame.version(0).unwrap().history, [11, 12]);
    assert_eq!(frame.version(1).unwrap().history, [-1, 21]);
    slot.native = None;


    // Preparing retained banks needs no COPY and hands both bank associations
    // to the Step. Requests remain unpublished until successful Commit.
    let mut continuing = plan;
    for group in continuing.groups.iter_mut().flatten() { group.reset = false; }
    let continuing = round(maps, continuing, window);
    let mut copies = alloc::vec![CopyOperands { source: 0, destination: 0, bytes: 0 };
        composition.layout().host(HostBuffer::CopyCommands).bytes as usize / 4];
    assert_eq!(slot.native_bank_state(&continuing, &mut copies), Ok(0));
    for (index, work) in works.iter().enumerate() {
        assert_eq!(slot.requests[index].as_ref().unwrap().bank, None);
        assert_eq!(slot.committed_output(*work), Ok(None));
        slot.requests[index].as_mut().unwrap().bank = Some(index);
    }

    // Lookup drafts are extra target rows in a solo window; the same request
    // in a slots round consumes just its next input. Neither plan publishes it.
    let request = slot.requests[0].as_mut().unwrap();
    let (count, token) = (request.count, request.prompt[2]);
    request.count = 2;
    request.prompt[2] = 105;
    let next = [Work { position: 2, token: 105, count: 1, ..works[0] }];
    slot.lookup = Some(Lookup {
        request: 0, at: 2, tokens: [201, 0, 0, 0, 0, 0, 0, 0], count: 1, matched: 3,
    });
    let solo = slot.native_row_plan(&next, modelos_core::engine::policy::StepRound::Window, 2, 2).unwrap();
    assert_eq!((solo.rows, solo.drafts, solo.lookup), (2, 2, Some(3)));
    assert_eq!(&solo.tokens[..2], &[0, 201]);
    assert_eq!(&solo.positions[..2], &[2, 3]);
    assert_eq!(&solo.previous[..2], &[[-1; 2]; 2]);
    let slots = slot.native_row_plan(&next, modelos_core::engine::policy::StepRound::Slots, 1, 0).unwrap();
    assert_eq!((slots.rows, slots.drafts, slots.lookup), (1, 0, None));
    assert_eq!((slots.tokens[0], slots.previous[0]), (0, [-1; 2]));
    assert_eq!(frame.version(0).unwrap().position, 2);
    // C4 can reduce the policy's lookup proposal independently of useful
    // progress. Preparation consumes that frozen width, without selecting again.
    slot.lookup.as_mut().unwrap().tokens[..3].copy_from_slice(&[201, 202, 203]);
    slot.lookup.as_mut().unwrap().count = 3;
    let mut sibling = slot.requests[1].take();
    for (sibling_present, physical_rows, query_work, target_rows) in [
        (false, 8, u64::MAX, 4), (false, 3, u64::MAX, 3),
        (false, 2, u64::MAX, 2), (false, 1, u64::MAX, 1),
        (false, 8, 8, 2), (true, 8, u64::MAX, 1),
    ] {
        if sibling_present { slot.requests[1] = sibling.take(); }
        use modelos_core::engine::policy::batch::*;
        let mut ready = [ReadyRequest { key: next[0].handle, ready_tokens: 1, proposals: (MAX_WINDOW - 1) as u32, ..Default::default() }];
        let mut demands = [PassDemand::default(); 2 * MAX_WINDOW];
        let mut limits = [PassLimit::default(); 2];
        let (count, budget) = slot.program_facts(modelos_core::Phase::Decode,
            &next, &mut ready, &mut demands, &mut limits).unwrap();
        let (round, useful_tokens, batch_slots, passes) =
            (budget.round, budget.useful_tokens, budget.batch_slots, budget.passes.len());
        limits[0].physical_rows = physical_rows;
        limits[0].query_work = query_work;
        let budget = TokenBudget { round, useful_tokens, batch_slots, passes: &limits[..passes] };
        let mut planner = Planner::new(1, 2).unwrap();
        let intent = planner.plan_next(&ReadySnapshot {
            ready_requests: &ready, pass_demands: &demands[..count],
        }, budget).unwrap();
        assert_eq!(intent.entries[0].useful_tokens, 1);
        let passes = intent.request_passes().next().unwrap();
        assert_eq!(passes[0].target_rows, target_rows);
        let prepared = slot.native_row_plan(&next, if sibling_present { modelos_core::engine::policy::StepRound::Slots } else { modelos_core::engine::policy::StepRound::Window },
            passes[0].target_rows, passes.get(1).map_or(0, |p| p.target_rows - target_rows)).unwrap();
        assert_eq!(prepared.rows, target_rows);
        assert_eq!(&prepared.tokens[..target_rows as usize], &[0, 201, 202, 203][..target_rows as usize]);
        assert_eq!(prepared.lookup, (target_rows > 1).then_some(3));
    }
    // The same planned banked rows carry a decode input and a prompt cell.
    assert!(slot.mixed());
    let works_mixed = [next[0], mixed[1]];
    use modelos_core::engine::policy::batch::*;
    let mut ready = works_mixed.map(|work| ReadyRequest {
        key: work.handle,
        ready_tokens: 1, proposals: (MAX_WINDOW - 1) as u32, ..Default::default() });
    let mut demands = [PassDemand::default(); 4];
    let mut limits = [PassLimit::default(); 2];
    let (count_mixed, budget) = slot.program_facts(modelos_core::Phase::Prefill,
        &works_mixed, &mut ready, &mut demands, &mut limits).unwrap();
    let mut planner = Planner::new(2, 4).unwrap();
    let intent = planner.plan_next(&ReadySnapshot {
        ready_requests: &ready, pass_demands: &demands[..count_mixed],
    }, budget).unwrap();
    assert_eq!(intent.entries.len(), 2);
    let prepared = slot.native_row_plan(&works_mixed, modelos_core::engine::policy::StepRound::Slots,
        intent.request_passes().next().unwrap()[0].target_rows, 0).unwrap();
    assert_eq!((prepared.groups.iter().flatten().count(), prepared.rows), (2, 2));
    assert_eq!(&prepared.tokens[..2], &[0, 22]);
    assert_eq!(&prepared.positions[..2], &[2, 1]);
    assert!(!prepared.groups[0].unwrap().known && prepared.groups[1].unwrap().known);
    assert_eq!(prepared.groups.map(|g| g.map(|g| g.bank))[..2], [Some(0), Some(1)]);
    // A sole ready prompt may use its wide shape while another Request owns
    // bank zero. Select the free bank rather than treating 'one ready' as 'alone'.
    let saved = {
        let r = slot.requests[1].as_mut().unwrap();
        let saved = (r.bank, r.count);
        (r.bank, r.count) = (None, 10);
        saved
    };
    assert_eq!(slot.snapshot_bank(works[1], StateCopy::Restore(Version::default())), Ok(1));
    slot.prefill = true;
    ready[1].ready_tokens = 10;
    let (n, budget) = slot.program_facts(modelos_core::Phase::Prefill,
        &works[1..], &mut ready[1..], &mut demands, &mut limits).unwrap();
    assert_eq!(budget.round, modelos_core::engine::policy::StepRound::Prefill);
    assert_eq!((n, ready[1].ready_tokens), (1, 9));
    let r = slot.requests[1].as_mut().unwrap();
    (r.bank, r.count) = saved;
    slot.prefill = false;
    let request = slot.requests[0].as_mut().unwrap();
    assert_eq!(frame.version(request.bank.unwrap() as u32).unwrap().position, 2);
    (request.count, request.prompt[2]) = (count, token);
    slot.lookup = None;

    // The owner answers the committed sibling before planning the remaining
    // row. Release/reuse still leaves its producing bank's Commit intact.
    assert_eq!(slot.committed_output(Work { count: 1, ..mixed[0] }), Ok(Some(12)));
    let plan = slot.native_row_plan(&mixed[1..], modelos_core::engine::policy::StepRound::Slots, 1, 0).unwrap();
    assert_eq!((plan.groups.iter().flatten().count(), plan.rows), (1, 1));
    assert_eq!(plan.groups[0].unwrap().bank, 1);
    let frame = slot.native_execution;
    let unchanged = frame.version(0).unwrap();
    let window =
        unsafe { NativeWindowFrame::initialize_rows(&execution.window,
            frame.inputs.stage(&plan.tokens[..1], execution.window.capacity, plan.positions[..1].iter().copied()).unwrap(), false,
            frame.cpu(execution.window_host), frame.host.sub(execution.window_host.offset, execution.window_host.bytes),
            frame.workspace.sub(execution.window_device.offset, execution.window_device.bytes)) }
            .unwrap();
    assert!(!window.self_commits());
    sample(&window, cpu, host_va, &[777]);
    slot.requests[1].as_mut().unwrap().bank = None;
    slot.native = Some(round(maps, plan, window));
    slot.publish_native_batch(&mut output[..1]).unwrap();
    assert_eq!(output[0], 777);
    let frame = slot.native_execution;
    assert_eq!(frame.version(0), Some(unchanged));
    assert_eq!(frame.version(1).unwrap().position, 2);
    assert_eq!(frame.version(1).unwrap().history, [21, 22]);
    slot.native = None;
    slot.release(mixed[1]).unwrap();
    let replacement = Work {
        handle: modelos_core::Handle {
            slot: 1,
        },
        request: 3,
        token: 91,
        position: 0,
        count: 1,
    };
    slot.reserve(replacement, &[91, 92, 93], 1).unwrap();
    let new = slot.requests[replacement.handle.slot as usize]
        .as_ref()
        .unwrap();
    assert_eq!(slot.version(replacement).unwrap().position, 0);
    assert_eq!(new.bank, None);
    assert_eq!(&new.prompt[..3], &[91, 92, 93]);

    // A SAVE takes the Request's own bank at its committed Version; a prefix
    // save must name that position; an in-flight bank waits for Commit.
    let held = frame.version(0).unwrap();
    assert_eq!(slot.snapshot_bank(works[0], StateCopy::SavePrefix(held.position as u32)), Ok(0));
    assert_eq!(slot.snapshot_bank(works[0], StateCopy::SavePrefix(1)), Err(Error::Capacity));
    let layout = slot.checkpoint_layout(works[0], StateCopy::Save).unwrap().unwrap();
    assert_eq!((layout.version, layout.frozen), (held, held));
    let mut regions = alloc::vec![modelos_core::memory::Region::default(); layout.space.region_capacity as usize];
    slot.checkpoint(works[0], StateCopy::Save, layout, &mut [], &mut regions).unwrap();
    assert_eq!(regions.iter().map(|r| r.bytes).sum::<u64>(), layout.space.payload_bytes);
    slot.requests[0].as_mut().unwrap().bank = None;
    assert_eq!(slot.snapshot_bank(works[0], StateCopy::Save), Err(Error::Capacity));
    assert_eq!(slot.checkpoint_layout(works[0], StateCopy::Save), Ok(None));
    slot.requests[0].as_mut().unwrap().bank = Some(0);
    assert_eq!(slot.snapshot_bank(replacement, StateCopy::Save), Err(Error::Capacity));

    slot.release(works[0]).unwrap();
    slot.release(replacement).unwrap();
    // The radix selected the token prefix before this call. Its complete
    // frozen root restores into any free bank, including an unrelated one.
    let next = Work {
        request: 4,
        token: 21,
        ..replacement
    };
    slot.reserve(next, &[21, 22, 999], 1).unwrap();
    let saved = frame.version(1).unwrap();
    assert_eq!(slot.snapshot_bank(next, StateCopy::Restore(saved)), Ok(0));
    let layout = slot
        .checkpoint_layout(next, StateCopy::Restore(saved))
        .unwrap()
        .unwrap();
    assert_eq!(layout.version, saved);
    regions.resize(layout.space.region_capacity as usize, Default::default());
    slot.checkpoint(next, StateCopy::Restore(saved), layout, &mut [], &mut regions).unwrap();
    slot.release(next).unwrap();
    slot.reserve(next, &[21, 23, 999], 1).unwrap();
    assert_eq!(slot.checkpoint_layout(next, StateCopy::Restore(saved)).unwrap().unwrap().version, saved);
    slot.release(next).unwrap();
    slot.reserve(next, &[21, 22], 1).unwrap();
    assert_eq!(slot.checkpoint_layout(next, StateCopy::Restore(saved)).unwrap().unwrap().version, saved);

    // An existing bank needs no state COPY and keeps its committed Version.
    let mut chunk = round(maps, plan, window);
    chunk.window = None;
    for group in chunk.groups.iter_mut().flatten() { group.reset = false; }
    assert_eq!(slot.native_bank_state(&chunk, &mut copies), Ok(0));
    assert_eq!(frame.version(1), Some(saved));

    // Prefix chunks, known windows and speculative windows all use the
    // same production Commit/publication loop on the charged frame.
    slot.release(next).unwrap();
    for (mode, batch) in publication_batches.iter().enumerate() {
        let position = batch[0].position;
        slot.reserve(batch[0], match mode { 0 => &[11, 12, 13, 14][..], 1 => &[11, 12][..], _ => &[11][..] }, 4).unwrap();
        let record = unsafe { frame.version_record(0) };
        unsafe { state::initialize(record) };
        if mode >= 2 {
            let request = slot.requests[0].as_mut().unwrap();
            let commit = state::Commit { version: record, tokens: request.prompt.as_ptr().cast(), keep: 1, position: 0 };
            unsafe { state::commit_batch(&commit, 1) };
            request.bank = Some(0);
            request.prompt[1] = 17;
            request.drafts[0] = 201;
        }
        let tokens = if mode >= 2 { [17, 201] } else { [11, 12] };
        let window = unsafe { NativeWindowFrame::initialize_rows(&execution.window,
            frame.inputs.stage(&tokens, execution.window.capacity, [position, position + 1].iter().copied()).unwrap(), false,
            frame.cpu(execution.window_host), frame.host.sub(execution.window_host.offset, execution.window_host.bytes),
            frame.workspace.sub(execution.window_device.offset, execution.window_device.bytes)) }.unwrap();
        sample(&window, cpu, host_va, &[101, 102]);
        let planned = slot.native_row_plan(batch, modelos_core::engine::policy::StepRound::Window, 2, 0).unwrap();
        let mut r = round(maps, planned, window);
        if mode == 0 {
            r.window = None;
            r.inputs = unsafe { composition.prompt_inputs(model, &[11, 12, 13, 14], 0, 2) }.unwrap();
        } else {
            r.native_tail = Some(super::window::NativeTail {
                parts: [const { None }; MAX_WINDOW],
                keep: if mode == 3 { 1 } else { 2 }, generated: 0, known: mode == 1, lookup: None, started: 0,
            });
        }
        slot.requests[0].as_mut().unwrap().bank = None;
        slot.native = Some(r);
        let mut answer = [0xdeadbeef];
        let expected = match mode { 0 => 13, 1 => 102, _ => 101 };
        if mode == 1 {
            // A bad late device token changes neither Version nor public output.
            sample(&window, cpu, host_va, &[101, -1]);
            assert_eq!(slot.publish_native_batch(&mut answer), Err(Error::Invalid));
            assert_eq!(answer, [0xdeadbeef]);
            assert_eq!(unsafe { record.read() }.position, 0);
            assert_eq!(slot.requests[0].as_ref().unwrap().bank, None);
            sample(&window, cpu, host_va, &[101, 102]);
        }
        slot.publish_native_batch(&mut answer).unwrap();
        assert_eq!(answer, [expected]);
        let version = slot.version(batch[0]).unwrap();
        let keep = if mode == 3 { 1 } else { 2 };
        assert_eq!(version.position, u64::from(position + keep));
        assert_eq!(version.history, if mode == 3 { [11, 17] } else { tokens.map(|token| token as i32) });
        if mode >= 2 {
            assert_eq!(&slot.requests[0].as_ref().unwrap().prompt[2..(position + keep + 1) as usize], &[101, 102][..keep as usize]);
        }
        assert_eq!(slot.requests[0].as_ref().unwrap().bank, Some(0));
        slot.requests[0].as_mut().unwrap().bank = None;
        assert_eq!(slot.committed_output(batch[0]), Ok(None));
        slot.requests[0].as_mut().unwrap().bank = Some(0);
        assert_eq!(slot.committed_output(batch[0]), Ok(Some(expected)));
        let mut reset = slot.native.take().unwrap();
        reset.groups[0].as_mut().unwrap().reset = true;
        let sibling = frame.version(1);
        // Reset invalidates the old Version before its first physical COPY.
        // The actual declared reset Move is prepared without posting hardware.
        let count = slot.native_bank_state(&reset, &mut copies).unwrap();
        assert!(count > 0);
        assert_eq!(unsafe { frame.version_record(0).read() }.valid, 0);
        assert!(frame.version(0).is_none());
        assert_eq!(frame.version(1), sibling);
        assert_eq!(slot.committed_output(batch[0]), Ok(None));
        slot.native = None;
        slot.release(batch[0]).unwrap();
    }

    // The owner publishes the solo round before releasing its Request;
    // reusing the slot then leaves the new prompt and bank untouched.
    slot.reserve(works[0], &[11, 12, 13], 1).unwrap();
    let plan = slot.native_row_plan(&works[..1], modelos_core::engine::policy::StepRound::Window, 2, 0).unwrap();
    let window = unsafe { NativeWindowFrame::initialize_rows(&execution.window,
        frame.inputs.stage(&plan.tokens[..2], execution.window.capacity, plan.positions[..2].iter().copied()).unwrap(), false,
        frame.cpu(execution.window_host), frame.host.sub(execution.window_host.offset, execution.window_host.bytes),
        frame.workspace.sub(execution.window_device.offset, execution.window_device.bytes)) }.unwrap();
    sample(&window, cpu, host_va, &[101, 102]);
    let mut r = round(maps, plan, window);
    r.native_tail = Some(super::window::NativeTail {
        parts: [const { None }; MAX_WINDOW], keep: 2, generated: 0,
        known: true, lookup: None, started: 0,
    });
    slot.native = Some(r);
    let mut answer = [0xdeadbeef];
    slot.publish_native_batch(&mut answer).unwrap();
    assert_eq!(answer, [13]);
    assert_eq!(frame.version(0).unwrap().position, 2);
    assert_eq!(frame.version(0).unwrap().history, [11, 12]);
    slot.native = None;
    slot.release(works[0]).unwrap();
    let replacement = Work { request: 99, ..works[0] };
    slot.reserve(replacement, &[91, 92, 93], 1).unwrap();
    assert_eq!(slot.version(replacement).unwrap().position, 0);
    let request = slot.request(replacement).unwrap();
    assert_eq!(request.bank, None);
    assert_eq!(&request.prompt[..3], &[91, 92, 93]);
    slot.release(replacement).unwrap();
}
