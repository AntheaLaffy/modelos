// SPDX-License-Identifier: MIT
//! Actual Object/Program/Step control fixture; tensor data/math are emulated
//! only by successful completion metadata, never claimed as hardware evidence.
use super::*;
use crate::flash;
use crate::flash::runtime::{Composition, FlashSlot};
type Owner = support::Owner;
#[path = "../../../../tests/support/flash_registry.rs"]
mod flash_registry;
use core::cell::UnsafeCell;
use modelos_core::{
    engine::CpuKernels,
    gpu::{
        channel::{Aliases, Channel, Pending},
        execution::{Flight, GpuDevice},
        launch::LocalStorage,
        program::Storage,
    },
    memory::state::{self, Commit},
    model::Runtime as _,
    step::{Device, Node, Rows, Status, Step},
    Work,
};

pub(super) fn checkpoint_serving(
    owner: &mut support::Owner,
    model: &Model<'_>,
    composition: Composition<'_>,
    native: NativeExecutionFrame<'_>,
    bank: &BankBinding<'_>,
    states: &[&Mapping],
    host: &Mapping,
    arena: &Mapping,
) {
    let staging = composition.layout().staging;
    let descriptors = staging.descriptors.next_multiple_of(4096);
    let push = (staging.push_words * 4).next_multiple_of(4096);
    let allocation = Layout::from_size_align(descriptors + push + 4096, 4096).unwrap();
    let cpu = unsafe { std::alloc::alloc_zeroed(allocation) };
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
    let command = owner.map_object(object, 0xe400000000);
    let signal = unsafe { &*cpu.add(descriptors + push).cast::<UnsafeCell<u32>>() };
    let context = model.image().graphs.context().unwrap();
    let flash_registry::Modules {
        modules,
        code,
        indices,
        mut templates,
        max_local,
    } = flash_registry::modules(model, owner);
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local = owner.map(0xe500000000, local_bytes);
    let payload_bytes = model.image().part(Part::Prompt).unwrap().unwrap();
    let payload = modelos_core::image::ProgramPayload::new(
        modelos_core::image::FileRange {
            offset: model.image().prompt_offset(),
            bytes: payload_bytes.len() as u64,
        },
        payload_bytes,
    )
    .unwrap();
    let windows = modelos_core::gpu::entry::DriverWindows {
        local: context.local_window,
        shared: context.shared_window,
    };
    let (entries, functions) = flash_registry::register_payload(
        model,
        &indices,
        &modules,
        &code,
        &mut templates,
        command.virtual_address(),
        &windows,
        payload,
    );
    let storage = Storage {
        descriptors: MappedRange::new(&command, 0, descriptors as u64).unwrap(),
        descriptor_source: None,
        descriptor_bytes: unsafe { core::slice::from_raw_parts_mut(cpu, descriptors) },
        push: MappedRange::new(&command, descriptors as u64, push as u64).unwrap(),
        push_words: unsafe {
            core::slice::from_raw_parts_mut(cpu.add(descriptors).cast(), push / 4)
        },
        signal: MappedRange::new(&command, (descriptors + push) as u64, 4).unwrap(),
        signal_cpu: signal,
        value: 91,
        windows: modelos_core::gpu::entry::DriverWindows {
            local: context.local_window,
            shared: context.shared_window,
        },
        local: LocalStorage {
            address: local.virtual_address(),
            bytes: local.bytes(),
            bytes_per_thread: max_local,
            tpc_slots: 512,
        },
        timing: None,
        initialize_context: true,
    };
    let mut mappings = states.to_vec();
    mappings.extend([host, arena, &command, &local]);
    mappings.extend(code.iter());
    let mut fifo = [0; 8];
    let mut userd = [0; 36];
    let mut bell = [0; 37];
    let mut pending = [Pending::FREE; 7];
    let mut flights = [Flight::FREE; 7];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 8,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            modelos_core::memory::table::Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
        )
    }
    .unwrap();
    let device = GpuDevice::new(channel, &[], &mut flights).ok().unwrap();
    let mut queue = modelos_core::engine::CpuQueue::<1>::new();
    let (cpu_device, mut worker) = queue.split().unwrap();
    let filler = crate::flash::walk::Filler::new();
    let mut slot = FlashSlot::device_less(6, model);
    slot.bind_composition(composition);
    slot.bind_native_execution(native);
    slot.state_banks[0] = Some(bank);
    slot.registry = Some(crate::flash::program::Registry {
        entries: &entries,
        functions: &functions,
    });
    slot.storage = Some(storage);
    slot.device = Some(device);
    slot.mappings = &mappings;
    slot.cpu = Some(crate::flash::runtime::CpuRings::new(cpu_device));
    slot.filler = Some(&filler);
    let record = unsafe { slot.native_execution().unwrap().version_record(0) }.unwrap();
    assert_eq!(unsafe { state::initialize(record) }, 0);
    let initial = unsafe { record.read() };
    let turn = crate::flash::runtime::CheckpointBoundaries::TURN_TOKEN;
    let work = |request, position, count| Work {
        handle: modelos_core::Handle {
            slot: 1,
            generation: 1,
        },
        request,
        position,
        token: turn,
        count,
    };
    let first = [work(90, 0, 2)];
    let prompt = [turn, 7, turn, 9];
    slot.reserve(first[0], &prompt, 2).unwrap();
    slot.plan_round(modelos_core::engine::policy::StepRound::Prefill);
    let mut normalized = [work(90, 0, 3)];
    slot.normalize(&mut normalized, 8).unwrap();
    assert_eq!(
        normalized[0].count, 2,
        "the Step stops at the actual turn boundary"
    );
    unsafe { slot.test_checkpoint_round(&first, 501, false) }.unwrap();
    let mut nodes = [Node {
        device: 0,
        op: modelos_core::step::Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }; 8];
    let stage = slot.continue_round(501, 0, &mut nodes).unwrap();
    assert_eq!((stage.nodes, stage.sealed), (1, false));
    assert!(slot.program.as_ref().unwrap().recording().copies >= 38);
    assert_eq!(
        unsafe { record.read() },
        initial,
        "a planned save cannot publish the bank"
    );
    let mut step = Step::<8>::open(501, &first).unwrap();
    step.append(nodes[0]).unwrap();
    gpu_complete(&mut slot, &mut step, signal, false);
    let done = slot.continue_round(501, 1, &mut nodes).unwrap();
    assert_eq!((done.nodes, done.sealed), (0, true));
    step.seal().unwrap();
    slot.retire(unsafe { step.retirement() }.unwrap(), &mut [0]).unwrap();
    assert_eq!(slot.conversation.as_ref().unwrap().retained().count(), 1);
    let snapshot = slot
        .conversation
        .as_ref()
        .unwrap()
        .retained()
        .next()
        .unwrap();
    assert_eq!(snapshot.version.position, 2);
    assert_eq!(snapshot.version, unsafe { record.read() });
    // Model a later successful consumed-input publication. The next prompt
    // branches after the checkpoint, so the longer live key cannot match.
    let append = Commit {
        version: record,
        tokens: prompt[2..].as_ptr().cast(),
        rows: 2,
        keep: 2,
        position: 2,
    };
    assert_eq!(unsafe { state::commit_batch(&append, 1) }, 0);
    let first_slot = slot.slot(first[0]).unwrap();
    slot.requests[first_slot].as_mut().unwrap().frontier = 4;
    slot.release(first[0]).unwrap();
    // Restoring a retained C5 transfer does not need the forward graph.
    // Keep it absent through cancellation and the retry's actual COPY fence.
    let forward = slot.composition.take().unwrap();
    let resumed = [work(91, 0, 1)];
    slot.reserve(resumed[0], &[turn, 7, 12, 13, 14], 2).unwrap();
    assert_eq!(slot.resumed(resumed[0]), 2);
    assert_eq!(slot.version(resumed[0]).unwrap().valid, 0);
    let before_restore = unsafe { record.read() };
    let retained = slot.restore_needed.unwrap();
    let mut stale = retained;
    stale.version.history[1] += 1;
    slot.restore_needed = Some(stale);
    assert!(slot.prepare(modelos_core::Phase::Decode, &resumed, 502, &mut nodes).is_err());
    assert_eq!(unsafe { record.read() }, before_restore);
    assert!(slot.restore_step.is_none());
    assert!(slot.program.is_none());
    slot.restore_needed = Some(retained);
    let count = slot
        .prepare(modelos_core::Phase::Decode, &resumed, 502, &mut nodes)
        .unwrap();
    assert_eq!(count, 1);
    assert!(slot.round_open());
    assert!(slot.program.as_ref().unwrap().recording().copies >= 50);
    assert_eq!(slot.program.as_ref().unwrap().recording().kernels, 0);
    assert_eq!(slot.program.as_ref().unwrap().recording().bytes, 0);
    let mut cancelled = Step::<8>::open(502, &resumed).unwrap();
    cancelled.append(nodes[0]).unwrap();
    gpu_complete(&mut slot, &mut cancelled, signal, true);
    let unrelated = Step::<8>::new(999, &[], &resumed).unwrap();
    assert_eq!(slot.retire(unsafe { unrelated.retirement() }.unwrap(), &mut [123]), Err(Error::Stale));
    assert_eq!(unsafe { record.read() }, before_restore);
    assert!(slot.restore_needed.is_some());
    slot.retire(unsafe { cancelled.retirement() }.unwrap(), &mut [123]).unwrap();
    assert_eq!(unsafe { record.read() }, before_restore);
    assert_eq!(slot.version(resumed[0]).unwrap().valid, 0);
    assert!(slot.restore_needed.is_some());
    // Retry the exact copy, then continue the SAME Step through the ordinary
    // held-answer dispatcher. No fake copy-completion view authorizes Version.
    slot.prepare(modelos_core::Phase::Decode, &resumed, 503, &mut nodes)
        .unwrap();
    let mut retry = Step::<8>::open(503, &resumed).unwrap();
    retry.append(nodes[0]).unwrap();
    gpu_complete(&mut slot, &mut retry, signal, false);
    assert!(slot.composition.is_none());
    slot.composition = Some(forward);
    let stage = slot.continue_round(503, 1, &mut nodes).unwrap();
    assert_eq!((stage.nodes, stage.sealed), (1, true));
    assert_eq!(unsafe { record.read() }.position, 2);
    assert_eq!(unsafe { record.read() }.epoch, before_restore.epoch + 1);
    assert_eq!(slot.restore_needed, None);
    retry.append(nodes[0]).unwrap();
    retry.seal().unwrap();
    let (gpu_device, cpu_device) = slot.devices_mut();
    let cpu_device = cpu_device.unwrap();
    retry.post_ready(&mut [gpu_device, cpu_device]).unwrap();
    struct Held;
    impl CpuKernels for Held {
        fn run(&mut self, kernel: u64, _: u64, _: Rows) -> core::task::Poll<modelos_core::Result<()>> {
            assert_eq!(kernel, crate::flash::walk::HELD);
            core::task::Poll::Ready(Ok(()))
        }
    }
    assert!(worker.run_one(&mut Held));
    let (_, cpu_device) = slot.devices_mut();
    retry
        .complete(1, cpu_device.unwrap().poll().unwrap().unwrap())
        .unwrap();
    let mut output = [0];
    slot.retire(unsafe { retry.retirement() }.unwrap(), &mut output)
        .unwrap();
    assert_eq!(output, [7]);
    slot.release(resumed[0]).unwrap();
    // Cancel a later save. The old root survives, and no deadline/frontier or
    // canonical Version advances before the native recovery has restored.
    let later = [work(92, 2, 2)];
    slot.reserve(later[0], &[turn, 7, turn, 9, turn, 11], 2)
        .unwrap();
    assert_eq!(slot.resumed(later[0]), 2);
    let before = unsafe { record.read() };
    unsafe { slot.test_checkpoint_round(&later, 504, true) }.unwrap();
    slot.continue_round(504, 0, &mut nodes).unwrap();
    let mut abort_save = Step::<8>::open(504, &later).unwrap();
    abort_save.append(nodes[0]).unwrap();
    gpu_complete(&mut slot, &mut abort_save, signal, true);
    slot.retire(unsafe { abort_save.retirement() }.unwrap(), &mut [123]).unwrap();
    assert_eq!(unsafe { record.read() }, before);
    assert_eq!(
        slot.conversation
            .as_ref()
            .unwrap()
            .retained()
            .map(|k| k.version.position)
            .collect::<Vec<_>>(),
        [2]
    );
    assert_eq!(
        slot.requests[slot.slot(later[0]).unwrap()]
            .as_ref()
            .unwrap()
            .frontier,
        2
    );
    slot.release(later[0]).unwrap();
    drop(slot);
    drop(entries);
    drop(functions);
    for module in code {
        owner.retire(module);
    }
    owner.retire(local);
    owner.retire(command);
    unsafe { std::alloc::dealloc(cpu, allocation) };
}

fn gpu_complete(
    slot: &mut FlashSlot<'_>,
    step: &mut Step<'_, 8>,
    signal: &UnsafeCell<u32>,
    cancel: bool,
) {
    let device = slot.device.as_mut().unwrap();
    assert_eq!(step.post_ready(&mut [device]).unwrap(), 1);
    assert!(device.poll().unwrap().is_none());
    if cancel {
        step.cancel();
        assert!(!step.is_drained());
    }
    unsafe { signal.get().write_volatile(91) };
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    if cancel {
        assert_eq!(step.status(), Status::Cancelled);
    }
}
