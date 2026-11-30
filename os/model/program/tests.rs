// SPDX-License-Identifier: MIT
use super::*;
use crate::gpu::{execution::GpuDevice, program::TemplateStorage};
use crate::model::program::{
    test_support, LaunchOutcome, PreparedStep, StepId,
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

fn prepare<R>(id: StepId, resources: R) -> PreparedStep<'static, R, 1> {
    let node = Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    };
    unsafe {
        PreparedStep::new(
            id,
            &[node],
            &[],
            resources,
            None,
        )
        .unwrap()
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
    let slots = BindingSlots::new(areas(&mapping), None).unwrap();
    let slot = slots.reserve().unwrap();
    let floor = 1024;
    let serial = StepId::reserve_after(floor).unwrap();
    let id = serial.get();
    assert!(id > floor);
    assert!(StepId::reserve_after(floor).unwrap().get() > id);
    assert!(matches!(
        StepId::reserve_after(u64::MAX),
        Err(Error::Capacity)
    ));
    let slot_id = slot.index();
    let prepared = prepare(serial, (slot, Rc::clone(&held)));
    let prepared = match unsafe { prepared.launch(&mut devices) } {
        LaunchOutcome::Busy(prepared) => prepared,
        _ => panic!("Busy must return the preparation"),
    };
    assert!(slots.reserve().is_none());
    let mut flight = match unsafe { prepared.launch(&mut devices) } {
        LaunchOutcome::Accepted(flight) => flight,
        _ => panic!("the same Program should accept on retry"),
    };
    assert!(matches!(
        unsafe { flight.poll(&mut devices) }.unwrap(),
        None
    ));
    assert_eq!(flight.device_busy_ns(), 0);
    flight.cancel();
    assert!(matches!(
        unsafe { flight.poll(&mut devices) }.unwrap(),
        None
    ));
    assert_eq!(Rc::strong_count(&held), 2);
    ready.set(true);
    let mut devices: [&mut dyn Device; 1] = [&mut queue];
    match unsafe { flight.poll(&mut devices) }.unwrap() {
        Some(proof) if !proof.succeeded() => {
            assert_eq!(proof.id(), id);
            assert_eq!(proof.status(), Status::Cancelled);
            assert!(proof.was_accepted());
        }
        _ => panic!("cancellation must wait for the accepted ticket"),
    }
    assert!(slots.reserve().is_none());
    assert_eq!(flight.device_busy_ns(), 41);
    assert!(matches!(
        unsafe { flight.poll(&mut devices) }.unwrap(),
        Some(proof) if !proof.succeeded()
    ));
    assert_eq!(flight.device_busy_ns(), 41);
    let owners = flight.retire().ok().unwrap();
    assert_eq!(owners.0.index(), slot_id);
    assert!(slots.reserve().is_none());
    drop(owners);
    assert!(slots.reserve().is_some());
    assert_eq!(Rc::strong_count(&held), 1);
    assert_eq!(queue.accepts, 1);
}

fn areas(map: &Mapping) -> SlotStorage<'_> {
    let range = |offset, bytes| MappedRange::new(map, offset, bytes).unwrap();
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
fn one_recording_rebinds_readback_and_holds_two_slots_through_fences() {
    use crate::{
        gpu::{
            channel::{Aliases, Channel, Pending, Table},
            entry::{DriverWindows, Prepared},
            execution::Flight,
            launch::{ConstantBank, LocalStorage},
            program::{RelocationSlot, Sequence},
        },
        memory::Tier,
        model::graph::{ShapeClassId, TemplateKey},
    };

    let mut owner = test_support::Owner::new();
    let a = owner.map_in(Tier::Ram, 0x500000000, 32768);
    let b = owner.map_in(Tier::Ram, 0x600000000, 32768);
    let slot_storage = |mapping| SlotStorage { descriptor_source: None, ..areas(mapping) };
    let original = slot_storage(&a);
    let slots = BindingSlots::new(original, Some(slot_storage(&b))).unwrap();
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
    .unwrap()
    .with_relocations(RelocationSlot::initialize(&mut sites), &[])
    .unwrap();
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank { address: 64, bytes: 0x390 };
    let kernel = Prepared {
        program: 0x400008000, image_bytes: 8192, constant0_bytes: 0x390, code_bytes: 8192,
        registers: 32, barriers: 1, shared_section_bytes: 16384, local_bytes: 0,
        parameter_base: 0x380, parameter_bytes: 16, constants,
    };
    let mut parameters = [27; 16];
    parameters[..8].copy_from_slice(&original.readback.address().to_le_bytes());
    recorder.kernel(&kernel, &[0; 0x390], &parameters, [1, 1, 1], [256, 1, 1], 0, None).unwrap();
    recorder.readback_argument(0, original.readback, original.readback.bytes()).unwrap();
    let recording = recorder.finish_template().unwrap();

    let mut retained = Descriptors([0; 8192]);
    let mut retained_push = [0; 256];
    let mut retained_sites = [MaybeUninit::uninit(); 17];
    let program = install(
        TemplateKey { image: a.object(), shape: ShapeClassId(1), pass: None },
        &recording,
        &[],
        TemplateStorage {
            descriptors: &mut retained.0,
            push_words: &mut retained_push,
            relocations: RelocationSlot::initialize(&mut retained_sites),
        },
        &first,
        true,
    )
    .ok()
    .unwrap();

    for (slot, mapping) in [(first, &a), (second, &b)] {
        let index = slot.index();
        let areas = slot.storage();
        let mut descriptors = Descriptors([0; 8192]);
        let mut push_words = [0; 256];
        let signal = UnsafeCell::new(0);
        let storage = Storage {
            timing: None,
            descriptors: areas.descriptors,
            descriptor_source: None,
            descriptor_bytes: &mut descriptors.0,
            push: areas.push,
            push_words: &mut push_words,
            signal: areas.signal,
            signal_cpu: &signal,
            value: 91,
            windows,
            local,
            initialize_context: false,
        };
        let bound = unsafe { bind(&program, slot, storage, &[], &[]) }.unwrap();
        assert_eq!(
            &bound.storage.descriptor_bytes[0x380..0x388],
            &areas.readback.address().to_le_bytes(),
        );
        let key = bound.key();
        assert_eq!(key.bindings, index as u64);
        let mut fifo = [0u64; 2];
        let mut userd = [0u32; 0x90 / 4];
        let mut doorbell = [0u32; 0x94 / 4];
        let mut pending = [Pending::FREE];
        let channel = unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: fifo.as_mut_ptr(), entries: 2,
                    userd: userd.as_mut_ptr(), userd_bytes: 0x90,
                    doorbell: doorbell.as_mut_ptr(), doorbell_bytes: 0x94, token: 7,
                },
                Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
            )
        }.unwrap();
        let mut gpu_flights = [Flight::FREE];
        let mut gpu = GpuDevice::new(channel, &[], &mut gpu_flights).ok().unwrap();
        let mappings = [mapping];
        gpu.prepare(unsafe { bound.submission(&mappings) }.unwrap()).unwrap();
        let nodes = [Node {
            device: 0,
            op: Op::Gpu { program: key.program, segment: key.segment, bindings: key.bindings },
            after: &[],
        }];
        let mut scratch = [UnsafeCell::new(0)];
        let id = StepId::reserve_after(0).unwrap();
        let serial = id.get();
        let step = unsafe {
            bound.prepare_step(
                id, &nodes, (areas.extra.unwrap().head(8).unwrap(), &mut scratch),
                &[], &[Some(&gpu)], (), None,
            )
        }.ok().unwrap();
        let LaunchOutcome::Accepted(mut flight) = (unsafe { step.launch(&mut [&mut gpu]) }) else {
            panic!("recorded Program must submit");
        };
        assert!(unsafe { flight.poll(&mut [&mut gpu]) }.unwrap().is_none());
        if index == 0 {
            assert!(slots.reserve().is_none());
        }
        unsafe { signal.get().write_volatile(91) };
        let done = unsafe { flight.poll(&mut [&mut gpu]) }.unwrap().unwrap();
        assert_eq!(done.id(), serial);
        assert!(done.succeeded());
        gpu.clear_prepared().unwrap();
        drop(flight.retire().ok().unwrap());
    }
    assert_eq!(slots.reserve().unwrap().index(), 0);
}
