// SPDX-License-Identifier: MIT
use super::*;
use crate::gpu::{execution::GpuDevice, program::TemplateStorage};
use crate::model::program::{
    next_id, test_support, StepTicket,
};
use crate::step::{Completion, Op, Posted, Ticket};
use crate::step::{Node, Status};
use crate::{Device, Work};
use alloc::rc::Rc;
use core::{cell::{Cell, UnsafeCell}, mem::MaybeUninit};

struct Queue<'a> {
    ready: &'a Cell<bool>,
    accepts: usize,
    busy_posts: usize,
    result: Result<()>,
    ticket: Option<Ticket>,
}

impl Device for Queue<'_> {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.busy_posts != 0 {
            self.busy_posts -= 1;
            return Ok(Posted::Busy);
        }
        assert!(self.ticket.replace(ticket).is_none());
        self.accepts += 1;
        Ok(Posted::Accepted)
    }

    fn poll(&mut self) -> Result<Option<Completion>> {
        if !self.ready.get() {
            return Ok(None);
        }
        Ok(self.ticket.take().map(|ticket| Completion {
            ticket,
            result: self.result,
            busy_ns: 41,
        }))
    }
}

fn prepare<R>(id: u64, resources: R) -> StepTicket<'static, R> {
    let node = Node {
        device: 0,
        op: Op::Gpu,
        after: 0,
    };
    StepTicket::new(crate::step::Step::new(id, &[node], &[]).unwrap(), resources, None)
}

#[test]
fn busy_preserves_preparation_and_cancel_waits_for_exact_ticket() {
    let ready = Cell::new(false);
    let mut queue = Queue {
        ready: &ready,
        accepts: 0,
        busy_posts: 1,
        result: Ok(()),
        ticket: None,
    };
    let mut devices: [&mut dyn Device; 1] = [&mut queue];
    let held = Rc::new(());
    let mut memory = test_support::Owner::new();
    let mapping = memory.map_in(crate::memory::Tier::Ram, 0x500000000, 32768);
    let slots = BindingSlots::new(areas(&mapping), None);
    let slot = slots.reserve().unwrap();
    let floor = 1024;
    let id = next_id(floor).unwrap();
    assert!(id > floor);
    assert!(next_id(floor).unwrap() > id);
    assert!(matches!(
        next_id(u64::MAX),
        Err(Error::Capacity)
    ));
    let slot_id = slot.index();
    let mut flight = prepare(id, (slot, Rc::clone(&held)));
    assert_eq!(unsafe { flight.post(&mut devices) }, Ok(0));
    assert!(slots.reserve().is_none());
    assert_eq!(unsafe { flight.post(&mut devices) }, Ok(1));
    unsafe { flight.poll(&mut devices) }.unwrap();
    assert!(matches!(
        unsafe { flight.retirement() },
        None
    ));
    assert_eq!(flight.busy().total(), 0);
    flight.cancel();
    unsafe { flight.poll(&mut devices) }.unwrap();
    assert!(matches!(
        unsafe { flight.retirement() },
        None
    ));
    assert_eq!(Rc::strong_count(&held), 2);
    ready.set(true);
    let mut devices: [&mut dyn Device; 1] = [&mut queue];
    unsafe { flight.poll(&mut devices) }.unwrap();
    match unsafe { flight.retirement() } {
        Some(proof) if !proof.succeeded() => {
            assert_eq!(proof.id(), id);
            assert_eq!(proof.status(), Status::Cancelled);
            assert!(proof.was_accepted());
        }
        _ => panic!("cancellation must wait for the accepted ticket"),
    }
    assert!(slots.reserve().is_none());
    assert_eq!(flight.busy().total(), 41);
    unsafe { flight.poll(&mut devices) }.unwrap();
    assert!(matches!(
        unsafe { flight.retirement() },
        Some(proof) if !proof.succeeded()
    ));
    assert_eq!(flight.busy().total(), 41);
    let owners = flight.retire().ok().unwrap();
    assert_eq!(owners.0.index(), slot_id);
    assert!(slots.reserve().is_none());
    drop(owners);
    assert!(slots.reserve().is_some());
    assert_eq!(Rc::strong_count(&held), 1);
    assert_eq!(queue.accepts, 1);
}

fn areas(map: &Mapping) -> SlotStorage<'_> {
    let range = |offset, bytes| MappedRange::new(map, offset, bytes);
    SlotStorage {
        rows: range(0, 4096),
        descriptor_source: Some(range(4096, 8192)),
        descriptors: range(12288, 8192),
        push: range(20480, 4096),
        readback: range(24576, 4),
        signal: range(24580, 4),
        extra: Some(range(25088, 32)),
    }
}

#[test]
fn fenced_replay_posts_after_the_descriptor_upload_and_cancellation_restores_it() {
    use crate::{
        gpu::{
            channel::{Aliases, Channel, Pending, Table}, entry::{DriverWindows, Prepared},
            launch::{ConstantBank, LocalStorage},
            program::{RelocationSlot, Sequence, Storage},
        },
        memory::Tier,
    };
    let mut owner = test_support::Owner::new();
    let mapping = owner.map_in(Tier::Ram, 0x500000000, 32768);
    let areas = areas(&mapping);
    let slots = BindingSlots::new(areas, None);
    let windows = DriverWindows { shared: 0x5000000000, local: 0x6000000000 };
    let local = LocalStorage {
        address: 0x710000000, bytes: LocalStorage::requirements(256, 512).unwrap().1,
        bytes_per_thread: 256, tpc_slots: 512,
    };
    let mut descriptors = [0; 8192];
    let mut push = [0; 256];
    let mut sites = [MaybeUninit::uninit(); 17];
    let mut recorder = Sequence::new(
        &mut descriptors, areas.descriptors.address(), &mut push, &windows, &local,
        areas.signal.address(), 91, false,
    ).with_relocations(RelocationSlot::initialize(&mut sites), &[]);
    recorder.upload_descriptors(areas.descriptor_source.unwrap().address());
    let input = recorder.copy(areas.rows.address(), areas.descriptors.address() + 4096, 64, None).unwrap();
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank { address: 64, bytes: 0x390 };
    let kernel = Prepared {
        program: 0x400008000, image_bytes: 8192, constant0_bytes: 0x390, code_bytes: 8192,
        registers: 32, barriers: 1, shared_section_bytes: 16384, local_bytes: 0,
        parameter_base: 0x380, parameter_bytes: 16, constants,
    };
    recorder.kernel(&kernel, &[0; 0x390], &[0; 16], [1; 3], [256, 1, 1], 0, None).unwrap();
    let recorded = recorder.finish_template().unwrap();
    let original_words = recorded.push_words.to_vec();
    let mut retained_descriptors = [0; 8192];
    let mut retained_push = [0; 256];
    let mut retained_sites = [MaybeUninit::uninit(); 17];
    let program = install(
        &recorded, &[input], TemplateStorage {
            descriptors: &mut retained_descriptors, push_words: &mut retained_push,
            relocations: RelocationSlot::initialize(&mut retained_sites),
        }, (0, 0),
    ).ok().unwrap();
    let mut fifo = [0u64; 2];
    let mut userd = [0u32; 0x90 / 4];
    let mut doorbell = [0u32; 0x94 / 4];
    let mut pending = [Pending::FREE];
    let channel = unsafe { Channel::inherit_engine(
        Aliases {
            fifo: fifo.as_mut_ptr(), entries: 2, userd: userd.as_mut_ptr(), userd_bytes: 0x90,
            doorbell: doorbell.as_mut_ptr(), doorbell_bytes: 0x94, token: 7,
        }, Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
        crate::gpu::channel::Engine::Compute,
    ) }.unwrap();
    let mut gpu = GpuDevice::new(channel);
    let mut descriptors = [0; 8192];
    let mut push = [0; 256];
    let signal = UnsafeCell::new(0);
    let mappings = [&mapping];
    let operands = crate::gpu::program::CopyOperands {
        source: areas.rows.address(), destination: areas.descriptors.address() + 4096, bytes: 64,
    };
    let mut storage = Storage {
        timing: None, descriptors: areas.descriptors, descriptor_source: areas.descriptor_source,
        descriptor_bytes: &mut descriptors, push: areas.push, push_words: &mut push,
        signal: areas.signal, signal_cpu: &signal, value: 91, windows, local, initialize_context: false,
    };
    for (round, (skip, cancel)) in [(0, false), (23, false), (23, true), (0, false), (23, false)].into_iter().enumerate() {
        let bound = unsafe { bind(&program, slots.reserve().unwrap(), storage, (&[operands], &[]), &[]) }.unwrap();
        assert_eq!(bound.recording.start, skip);
        assert_eq!(&bound.storage.push_words[skip..bound.recording.words], &original_words[skip..]);
        gpu.prepare(unsafe { bound.submission(&mappings) }).unwrap();
        let nodes = [Node { device: 0, op: Op::Gpu, after: 0 }];
        let serial = next_id(0).unwrap();
        let mut open = crate::step::Step::open(serial, &[]).unwrap();
        open.append(nodes[0]).unwrap();
        let mut step = unsafe { bound.prepare_step(open, None) };
        assert_eq!(unsafe { step.post(&mut [&mut gpu]) }, Ok(1));
        assert_eq!(fifo[round % 2], areas.push.address() + (skip * 4) as u64
            | (((original_words.len() - skip) as u64) << 42) | (1 << 41));
        if cancel { step.cancel(); }
        unsafe { step.poll(&mut [&mut gpu]) }.unwrap();
        assert!(unsafe { step.retirement() }.is_none());
        assert!(slots.reserve().is_none());
        unsafe { signal.get().write_volatile(91) };
        unsafe { step.poll(&mut [&mut gpu]) }.unwrap();
        assert_eq!(unsafe { step.retirement() }.unwrap().succeeded(), !cancel);
        gpu.clear_prepared().unwrap();
        let BoundProgram { slot, storage: returned, .. } = step.retire().ok().unwrap().unwrap();
        drop(slot);
        storage = returned;
    }
}

#[test]
fn one_recording_rebinds_readback_and_holds_two_slots_through_fences() {
    for offsets in [(0, 0), (512, 16)] { recording_rebinds_at(offsets); }
}

fn recording_rebinds_at(offsets: (usize, usize)) {
    use crate::{
        gpu::{
            channel::{Aliases, Channel, Pending, Table},
            entry::{DriverWindows, Prepared},
            launch::{ConstantBank, LocalStorage},
            program::{RelocationSlot, Sequence},
        },
        memory::Tier,
    };

    let mut owner = test_support::Owner::new();
    let a = owner.map_in(Tier::Ram, 0x500000000, 32768);
    let b = owner.map_in(Tier::Ram, 0x600000000, 32768);
    let slot_storage = |mapping| SlotStorage { descriptor_source: None, ..areas(mapping) };
    let original = slot_storage(&a);
    let slots = BindingSlots::new(original, Some(slot_storage(&b)));
    let first = slots.reserve().unwrap();
    let second = slots.reserve().unwrap();
    assert_ne!(first.index(), second.index());
    assert!(slots.reserve().is_none());

    let windows = DriverWindows { shared: 0x5000000000, local: 0x6000000000 };
    let local = LocalStorage {
        address: 0x710000000,
        bytes: LocalStorage::requirements(256, 512).unwrap().1,
        bytes_per_thread: 256,
        tpc_slots: 512,
    };
    #[repr(align(256))]
    struct Descriptors([u8; 8192]);
    let mut source = Descriptors([0; 8192]);
    let mut source_push = [0u32; 256];
    let mut sites = [MaybeUninit::uninit(); 17];
    let mut recorder = Sequence::new(
        &mut source.0, original.descriptors.address(), &mut source_push,
        &windows, &local, original.signal.address(), 91, false,
    )
    .with_relocations(RelocationSlot::initialize(&mut sites), &[]);
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank { address: 64, bytes: 0x390 };
    let kernel = Prepared {
        program: 0x400008000, image_bytes: 8192, constant0_bytes: 0x390, code_bytes: 8192,
        registers: 32, barriers: 1, shared_section_bytes: 16384, local_bytes: 0,
        parameter_base: 0x380, parameter_bytes: 16, constants,
    };
    let mut parameters = [27; 16];
    parameters[..8].copy_from_slice(&original.readback.address().to_le_bytes());
    parameters[8..].copy_from_slice(&(original.rows.address() + 16).to_le_bytes());
    recorder.kernel(&kernel, &[0; 0x390], &parameters, [1, 1, 1], [256, 1, 1], 0, None).unwrap();
    recorder.argument(0, 0, original.readback.address()).unwrap();
    recorder.argument(8, 1, original.rows.address()).unwrap();
    let recording = recorder.finish_template().unwrap();

    let mut retained = Descriptors([0; 8192]);
    let mut retained_push = [0; 256];
    let mut retained_sites = [MaybeUninit::uninit(); 17];
    let program = install(
        &recording,
        &[],
        TemplateStorage {
            descriptors: &mut retained.0,
            push_words: &mut retained_push,
            relocations: RelocationSlot::initialize(&mut retained_sites),
        }, offsets,
    )
    .ok()
    .unwrap();

    let mut arena = Descriptors([0; 8192]);
    arena.0[offsets.0..offsets.0 + recording.descriptors.len()].copy_from_slice(recording.descriptors);
    let mut arena_push = [0; 256];
    arena_push[offsets.1..offsets.1 + recording.push_words.len()].copy_from_slice(recording.push_words);
    let mut successor_descriptors = Descriptors([0; 8192]);
    let mut successor_push = [0; 256];
    let successor_signal = UnsafeCell::new(0);
    let successor_areas = second.storage();
    let mut successor_storage = Some(Storage {
        timing: None, descriptors: successor_areas.descriptors, descriptor_source: None,
        descriptor_bytes: &mut successor_descriptors.0, push: successor_areas.push,
        push_words: &mut successor_push, signal: successor_areas.signal,
        signal_cpu: &successor_signal, value: 91, windows, local, initialize_context: false,
    });
    let mut leases = [Some(first), Some(second)];
    for (index, mapping) in [&a, &b].into_iter().enumerate() {
        let slot = leases[index].take().unwrap();
        let index = slot.index();
        let areas = slot.storage();
        let mut descriptors = Descriptors([0; 8192]);
        let mut push_words = [0; 256];
        let signal = UnsafeCell::new(0);
        let signal = if index == 1 { &successor_signal } else { &signal };
        let storage = if index == 1 { successor_storage.take().unwrap() } else { Storage {
            timing: None,
            descriptors: areas.descriptors,
            descriptor_source: None,
            descriptor_bytes: &mut descriptors.0,
            push: areas.push,
            push_words: &mut push_words,
            signal: areas.signal,
            signal_cpu: signal,
            value: 91,
            windows,
            local,
            initialize_context: false,
        } };
        let bound = unsafe { bind(&program, slot, storage, (&[], &[areas.rows.address()]), &[]) }.unwrap();
        if index == 1 {
            assert!(!bound.storage.descriptor_bytes[..recording.descriptors.len()].windows(8)
                .any(|b| b == original.readback.address().to_le_bytes()),
                "the selected template uses no predecessor output address");
            assert_eq!(bound.storage.descriptor_bytes[0x3f0], 0x73,
                "sealing must retain the commands prepared before the predecessor fence");
        }
        let bound = if index == 0 && offsets == (0, 0) {
            // The native constant bank ends at 0x390, before its aligned
            // QMD at 0x400. This padding sentinel affects no command.
            let BoundProgram { slot, storage, .. } = bound;
            storage.descriptor_bytes[0x3f0] = 0x91;
            drop(slot);
            let slot = slots.reserve().unwrap();
            let rebound = unsafe { bind(&program, slot, storage, (&[], &[areas.rows.address() + 64]), &[]) }.unwrap();
            assert_eq!(&rebound.storage.descriptor_bytes[0x388..0x390], &(areas.rows.address() + 80).to_le_bytes());
            assert_eq!(rebound.storage.descriptor_bytes[0x3f0], 0x91,
                "idle coherent rebind preserves the same materialized commands");
            // A recorder can overwrite a prefix and fail before installing.
            // Returning that lease must force the previous Program to restore.
            let BoundProgram { slot, storage, .. } = rebound;
            slot.begin_recording();
            storage.descriptor_bytes[..recording.descriptors.len()].fill(0xa5);
            drop(slot);
            let slot = slots.reserve().unwrap();
            let restored = unsafe { bind(&program, slot, storage, (&[], &[areas.rows.address()]), &[]) }.unwrap();
            assert_eq!(&restored.storage.descriptor_bytes[..recording.descriptors.len()], recording.descriptors);
            restored
        } else { bound };
        assert_eq!(
            &bound.storage.descriptor_bytes[0x380..0x388],
            &areas.readback.address().to_le_bytes(),
        );
        assert_eq!(&bound.storage.descriptor_bytes[0x388..0x390], &(areas.rows.address() + 16).to_le_bytes());
        assert_eq!(bound.slot.index(), index);
        let mut fifo = [0u64; 2];
        let mut userd = [0u32; 0x90 / 4];
        let mut doorbell = [0u32; 0x94 / 4];
        let mut pending = [Pending::FREE];
        let channel = unsafe {
            Channel::inherit_engine(
                Aliases {
                    fifo: fifo.as_mut_ptr(), entries: 2,
                    userd: userd.as_mut_ptr(), userd_bytes: 0x90,
                    doorbell: doorbell.as_mut_ptr(), doorbell_bytes: 0x94, token: 7,
                },
                Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
                crate::gpu::channel::Engine::Compute,
            )
        }.unwrap();
        let mut gpu = GpuDevice::new(channel);
        let mappings = [mapping];
        gpu.prepare(unsafe { bound.submission(&mappings) }).unwrap();
        let nodes = [Node {
            device: 0,
            op: Op::Gpu,
            after: 0,
        }];
        let serial = next_id(0).unwrap();
        let mut open = crate::step::Step::open(serial, &[]).unwrap();
        open.append(nodes[0]).unwrap();
        let step = unsafe { bound.prepare_step(open, None) };
        let mut flight = step;
        assert_eq!(unsafe { flight.post(&mut [&mut gpu]) }, Ok(1));
        unsafe { flight.poll(&mut [&mut gpu]) }.unwrap();
        assert!(unsafe { flight.retirement() }.is_none());
        if index == 0 {
            assert!(slots.reserve().is_none());
            let next = leases[1].as_ref().unwrap();
            let next_storage = successor_storage.as_mut().unwrap();
            unsafe { next.prepare_commands(next_storage,
                &arena.0[..offsets.0 + recording.descriptors.len()],
                &arena_push[..offsets.1 + recording.push_words.len()]) };
            assert_eq!(&next_storage.descriptor_bytes[offsets.0 + 0x380..offsets.0 + 0x388],
                &original.readback.address().to_le_bytes(), "slot relocation waits for the selected shape");
            assert_eq!(&next_storage.descriptor_bytes[offsets.0 + 0x388..offsets.0 + 0x390],
                &(original.rows.address() + 16).to_le_bytes(),
                "the next row's dynamic argument waits for sealing");
            next_storage.descriptor_bytes[offsets.0 + 0x3f0] = 0x73;
            unsafe { next.prepare_commands(next_storage, &arena.0, &arena_push) };
            assert_eq!(next_storage.descriptor_bytes[offsets.0 + 0x3f0], 0x73,
                "appending a template copies only the new arena suffix");
            assert_eq!(next_storage.descriptor_bytes[8191], arena.0[8191]);
            assert_eq!(gpu.in_flight(), 1);
            assert!(gpu.prepared().unwrap().requires_compute());
            assert!(unsafe { flight.retirement() }.is_none());
        }
        unsafe { signal.get().write_volatile(91) };
        unsafe { flight.poll(&mut [&mut gpu]) }.unwrap();
        let done = unsafe { flight.retirement() }.unwrap();
        assert_eq!(done.id(), serial);
        assert!(done.succeeded());
        gpu.clear_prepared().unwrap();
        drop(flight.retire().ok().unwrap());
    }
    assert_eq!(slots.reserve().unwrap().index(), 0);
}
