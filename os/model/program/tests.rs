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
    let mut flight = StepTicket::new(crate::step::Step::new(id, &[Node { device: 0, op: Op::Gpu, after: 0 }], &[]).unwrap(),
        (slot, Rc::clone(&held)), None);
    assert_eq!(unsafe { flight.post(&mut devices) }, Ok(0));
    assert!(slots.reserve().is_none());
    assert_eq!(unsafe { flight.post(&mut devices) }, Ok(1));
    unsafe { flight.poll(&mut devices) }.unwrap();
    assert!(unsafe { flight.retirement() }.is_none());
    assert_eq!(flight.busy().total(), 0);
    flight.cancel();
    unsafe { flight.poll(&mut devices) }.unwrap();
    assert!(unsafe { flight.retirement() }.is_none());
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
fn retained_ranges_upload_once_then_patch_and_cancellation_requires_a_new_fence() {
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
    let mut parameters = [0; 16];
    parameters[..8].copy_from_slice(&areas.rows.address().to_le_bytes());
    recorder.kernel(&kernel, &[0; 0x390], &parameters, [1; 3], [256, 1, 1], 0, None).unwrap();
    recorder.argument(0, 1, areas.rows.address()).unwrap();
    let recorded = recorder.finish_template().unwrap();
    let original_words = recorded.push_words.to_vec();
    let mut retained_descriptors = [[0; 2048]; 2];
    let mut retained_push = [[0; 128]; 2];
    let mut retained_sites = [[MaybeUninit::uninit(); 17]; 2];
    let programs: alloc::vec::Vec<_> = retained_descriptors.iter_mut().zip(&mut retained_push).zip(&mut retained_sites)
        .enumerate().map(|(i, ((descriptors, push_words), sites))| install(&recorded, &[input],
            TemplateStorage { descriptors, push_words, relocations: RelocationSlot::initialize(sites) },
            (i * 2048, i * 128))).collect();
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
    let mut push = [0; 512];
    let descriptor_cpu = descriptors.as_mut_ptr();
    let push_cpu = push.as_mut_ptr();
    let mut device = [0; 8192];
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
    for (round, (selected, skip, cancel, patch)) in [
        (0, 0, false, 0), (1, 0, false, 0), (0, 0, false, 0),
        (0, 0, false, 64), (1, 0, false, 0), (0, 0, true, 64),
        (1, 0, false, 0), (0, 0, false, 64), (0, 0, false, 64),
    ].into_iter().enumerate() {
        let program = &programs[selected];
        let slot = slots.reserve().unwrap();
        if round == 2 { slot.begin_recording(&programs); storage.descriptor_bytes.fill(0xa5); }
        let bound = unsafe { bind(program, slot, storage,
            (&[operands], &|port| [areas.rows.address() + patch][port]), &[]) }.unwrap();
        assert_eq!(bound.recording.start, skip);
        if skip == 0 {
            let words = &bound.storage.push_words;
            let at = ((u64::from(words[5]) << 32 | u64::from(words[6])) - bound.storage.descriptors.address()) as usize;
            let bytes = words[8] as usize;
            assert_eq!((at, bytes), if [0, 1, 7].contains(&round) { (0, bound.recording.bytes) } else { (0x380, 8) });
            let start = program.commands.0.start + at;
            device[start..start + bytes].copy_from_slice(&bound.storage.descriptor_bytes[at..at + bytes]);
        }
        assert_eq!(&device[program.commands.0.clone()], bound.storage.descriptor_bytes);
        gpu.prepare(unsafe { bound.submission(&mappings) }).unwrap();
        let nodes = [Node { device: 0, op: Op::Gpu, after: 0 }];
        let serial = next_id(0).unwrap();
        let mut open = crate::step::Step::open(serial, &[]);
        open.append(nodes[0]).unwrap();
        let mut step = unsafe { bound.prepare_step(open, None) };
        assert_eq!(unsafe { step.post(&mut [&mut gpu]) }, Ok(1));
        assert_eq!(fifo[round % 2], areas.push.address() + ((program.commands.1.start + skip) * 4) as u64
            | (((original_words.len() - skip) as u64) << 42) | (1 << 41));
        assert_eq!(program.images[0].get(), 1, "post does not publish a device range");
        if cancel { step.cancel(); }
        unsafe { step.poll(&mut [&mut gpu]) }.unwrap();
        assert!(unsafe { step.retirement() }.is_none());
        assert!(slots.reserve().is_none());
        unsafe { signal.get().write_volatile(91) };
        unsafe { step.poll(&mut [&mut gpu]) }.unwrap();
        assert_eq!(unsafe { step.retirement() }.unwrap().succeeded(), !cancel);
        assert_eq!(program.images[0].get(), if cancel { 1 } else { 3 });
        gpu.clear_prepared().unwrap();
        let BoundProgram { slot, storage: returned, .. } = step.retire().ok().unwrap().unwrap();
        drop(slot);
        storage = Storage { descriptors: areas.descriptors, descriptor_source: areas.descriptor_source, push: areas.push,
            descriptor_bytes: unsafe { core::slice::from_raw_parts_mut(descriptor_cpu, 8192) },
            push_words: unsafe { core::slice::from_raw_parts_mut(push_cpu, 512) }, ..returned };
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
    );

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
        let bound = unsafe { bind(&program, slot, storage, (&[], &|port| [areas.rows.address()][port]), &[]) }.unwrap();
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
            let rebound = unsafe { bind(&program, slot, storage, (&[], &|port| [areas.rows.address() + 64][port]), &[]) }.unwrap();
            assert_eq!(&rebound.storage.descriptor_bytes[0x388..0x390], &(areas.rows.address() + 80).to_le_bytes());
            assert_eq!(rebound.storage.descriptor_bytes[0x3f0], 0x91,
                "idle coherent rebind preserves the same materialized commands");
            // A recorder can overwrite a prefix and fail before installing.
            // Returning that lease must force the previous Program to restore.
            let BoundProgram { slot, storage, .. } = rebound;
            slot.begin_recording([&program]);
            storage.descriptor_bytes[..recording.descriptors.len()].fill(0xa5);
            drop(slot);
            let slot = slots.reserve().unwrap();
            let restored = unsafe { bind(&program, slot, storage, (&[], &|port| [areas.rows.address()][port]), &[]) }.unwrap();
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
        let mut open = crate::step::Step::open(serial, &[]);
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
                &arena_push[..offsets.1 + recording.push_words.len()], [&program]) };
            assert_eq!(&next_storage.descriptor_bytes[offsets.0 + 0x380..offsets.0 + 0x388],
                &original.readback.address().to_le_bytes(), "slot relocation waits for the selected shape");
            assert_eq!(&next_storage.descriptor_bytes[offsets.0 + 0x388..offsets.0 + 0x390],
                &(original.rows.address() + 16).to_le_bytes(),
                "the next row's dynamic argument waits for sealing");
            next_storage.descriptor_bytes[offsets.0 + 0x3f0] = 0x73;
            unsafe { next.prepare_commands(next_storage, &arena.0, &arena_push, [&program]) };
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
