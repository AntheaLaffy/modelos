// SPDX-License-Identifier: MIT
use super::*;
use crate::gpu::{execution::GpuDevice, program::TemplateStorage};
use crate::model::program::{
    test_support, LaunchOutcome, PreparedProgramStep, PreparedStep, StepId,
};
use crate::step::{Completion, Op, Posted, Ticket};
use crate::step::{Node, Status};
use crate::{Device, Work};
use alloc::rc::Rc;
use core::{cell::Cell, mem::MaybeUninit};

struct Queue<'a> {
    ready: &'a Cell<bool>,
    accepts: usize,
    busy_posts: usize,
    result: Result<()>,
    unknown: bool,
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
        if self.unknown {
            return Err(Error::Engine);
        }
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
        unknown: false,
        ticket: None,
    };
    let mut devices: [&mut dyn Device; 1] = [&mut queue];
    let held = Rc::new(());
    let mut memory = test_support::Owner::new();
    let mapping = memory.map_in(crate::memory::Tier::Ram, 0x500000000, 32768);
    let slots = BindingSlots::new(1, areas(&mapping), None).unwrap();
    let slot = slots.reserve().unwrap().unwrap();
    let floor = 1024;
    let serial = StepId::reserve_after(floor).unwrap();
    let id = serial.get();
    assert!(id > floor);
    assert!(StepId::reserve_after(floor).unwrap().get() > id);
    assert!(matches!(
        StepId::reserve_after(u64::MAX),
        Err(Error::Capacity)
    ));
    let slot_id = slot.identity();
    let prepared = prepare(serial, (slot, Rc::clone(&held)));
    let prepared = match unsafe { prepared.launch(&mut devices) } {
        LaunchOutcome::Busy(prepared) => prepared,
        _ => panic!("Busy must return the preparation"),
    };
    assert!(slots.reserve().unwrap().is_none());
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
    assert!(matches!(
        unsafe { flight.poll(&mut []) },
        Err(Error::Stale)
    ));
    let mut devices: [&mut dyn Device; 1] = [&mut queue];
    match unsafe { flight.poll(&mut devices) }.unwrap() {
        Some(proof) if !proof.succeeded() => {
            assert_eq!(proof.id(), id);
            assert_eq!(proof.status(), Status::Cancelled);
            assert!(proof.was_accepted());
        }
        _ => panic!("cancellation must wait for the accepted ticket"),
    }
    assert!(slots.reserve().unwrap().is_none());
    assert_eq!(flight.device_busy_ns(), 41);
    assert!(matches!(
        unsafe { flight.poll(&mut devices) }.unwrap(),
        Some(proof) if !proof.succeeded()
    ));
    assert_eq!(flight.device_busy_ns(), 41);
    let owners = flight.retire().ok().unwrap();
    assert_eq!(owners.0.identity(), slot_id);
    assert!(slots.reserve().unwrap().is_none());
    drop(owners);
    assert!(slots.reserve().unwrap().is_some());
    assert_eq!(Rc::strong_count(&held), 1);
    assert_eq!(queue.accepts, 1);
}

#[test]
fn declared_rendezvous_keeps_posting_a_busy_peer_after_cancel() {
    use crate::{
        gpu::program::CoherentFlag,
        step::Rows,
        worker::{CpuDevice, CpuKernels, CpuQueue},
    };
    use core::{
        cell::UnsafeCell,
        sync::atomic::{AtomicU32, Ordering},
    };

    struct BusyOnce<'a> {
        cpu: CpuDevice<'a, 2>,
        attempts: usize,
    }
    impl Device for BusyOnce<'_> {
        fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted> {
            self.attempts += 1;
            if self.attempts == 1 {
                return Ok(Posted::Busy);
            }
            self.cpu.post(ticket, op, batch)
        }

        fn poll(&mut self) -> Result<Option<Completion>> {
            self.cpu.poll()
        }
    }

    struct Kernel;
    impl CpuKernels for Kernel {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
            assert_eq!((kernel, args, rows.first, rows.count), (1, 0, 0, 1));
            core::task::Poll::Ready(Ok(()))
        }
    }

    let mut memory = test_support::Owner::new();
    let ram = memory.map_in(crate::memory::Tier::Ram, 0x500000000, 4096);
    let extra = memory.map_in(crate::memory::Tier::Ram, 0x500002000, 4096);
    let mappings = [&ram];
    let signal = UnsafeCell::new(0);
    let routed = AtomicU32::new(0);
    let staged = AtomicU32::new(0);
    let flag_at = |offset, word| unsafe {
        CoherentFlag::after_prepare(MappedRange::new(&ram, offset, 4).unwrap(), word, 7).unwrap()
    };
    let producer = flag_at(64, &routed);
    let release = flag_at(68, &staged);
    let command_word = AtomicU32::new(0);
    let other_word = AtomicU32::new(0);
    let bad = flag_at(0, &command_word);
    let unretained = unsafe {
        CoherentFlag::after_prepare(MappedRange::new(&extra, 0, 4).unwrap(), &other_word, 7)
            .unwrap()
    };
    let key = Key {
        program: 1,
        segment: 0,
        bindings: 2,
    };
    let submission =
        unsafe { Submission::new(key, ram.virtual_address(), 4, &signal, 3, &mappings) }.unwrap();
    let rows = Rows { first: 0, count: 1 };
    for wrong in [&bad, &unretained, &producer] {
        assert!(matches!(
            unsafe { submission.worker_dependency(Some(&producer), Some(wrong), rows) },
            Err(Error::Invalid)
        ));
    }
    let ready =
        unsafe { submission.worker_dependency(Some(&producer), Some(&release), rows) }.unwrap();

    let nodes = [
        Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 2,
            },
            after: &[],
        },
        Node {
            device: 1,
            op: Op::Cpu {
                kernel: 1,
                args: 0,
                rows: ready.rows,
                producer: ready.producer,
                release: ready.release,
            },
            after: &[],
        },
    ];
    let batch = [Work {
        handle: crate::Handle {
            slot: 0,
            generation: 1,
        },
        request: 1,
        position: 0,
        token: 3,
        count: 1,
    }];
    let compute_done = Cell::new(false);
    let mut gpu = Queue {
        ready: &compute_done,
        accepts: 0,
        busy_posts: 0,
        result: Ok(()),
        unknown: false,
        ticket: None,
    };
    let mut ring = CpuQueue::<2>::new();
    let (cpu, mut worker) = ring.split().unwrap();
    let mut cpu = BusyOnce { cpu, attempts: 0 };
    let held = Rc::new(());
    let id = StepId::reserve_after(0).unwrap();
    let prepared = unsafe {
        PreparedStep::<_, 2>::new(
            id,
            &nodes,
            &batch,
            (Rc::clone(&held), producer, release),
            None,
        )
        .unwrap()
    };
    let mut flight = match unsafe { prepared.launch(&mut [&mut gpu, &mut cpu]) } {
        LaunchOutcome::Accepted(ticket) => ticket,
        _ => panic!("the first device accepted"),
    };
    assert_eq!((gpu.accepts, cpu.attempts), (1, 1));
    flight.cancel();
    assert!(matches!(
        unsafe { flight.poll(&mut [&mut gpu, &mut cpu]) }.unwrap(),
        None
    ));
    assert_eq!((gpu.accepts, cpu.attempts), (1, 2));
    assert_eq!(staged.load(Ordering::Acquire), 0);
    assert!(!worker.run_one(&mut Kernel));
    // Model the recorded GPU publication; the worker consumes the flag itself.
    routed.store(7, Ordering::Release);
    assert!(worker.run_one(&mut Kernel));
    assert_eq!(staged.load(Ordering::Acquire), 7);
    assert!(matches!(
        unsafe { flight.poll(&mut [&mut gpu, &mut cpu]) }.unwrap(),
        None
    ));
    assert_eq!(Rc::strong_count(&held), 2);
    compute_done.set(true);
    match unsafe { flight.poll(&mut [&mut gpu, &mut cpu]) }.unwrap() {
        Some(proof) if !proof.succeeded() => assert_eq!(proof.status(), Status::Cancelled),
        _ => panic!("cancelled output must not be published"),
    }
    assert!(flight.device_busy_ns() >= 41);
    drop(flight.retire().ok().unwrap());
    assert_eq!(Rc::strong_count(&held), 1);
}

#[test]
fn failed_peer_drains_the_accepted_consumer_without_posting_its_dependents() {
    let compute_done = Cell::new(false);
    let peer_done = Cell::new(true);
    let queue = |ready, busy_posts, result| Queue {
        ready,
        accepts: 0,
        busy_posts,
        result,
        unknown: false,
        ticket: None,
    };
    let mut compute = queue(&compute_done, 0, Ok(()));
    let mut worker = queue(&peer_done, 0, Err(Error::Engine));
    let mut copy = queue(&peer_done, 2, Ok(()));
    let node = |device, after| Node {
        device,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after,
    };
    let ready = core::sync::atomic::AtomicU32::new(0);
    let worker_node = Node {
        device: 1,
        op: Op::Cpu {
            kernel: 1,
            args: 0,
            rows: crate::step::Rows { first: 0, count: 1 },
            producer: crate::step::Producer::NONE,
            release: unsafe { crate::step::Release::after_prepare(&ready, 1) }.unwrap(),
        },
        after: &[],
    };
    let nodes = [node(0, &[]), worker_node, node(2, &[]), node(2, &[1])];
    let prepared = unsafe {
        PreparedStep::<_, 4>::new(
            StepId::reserve_after(0).unwrap(),
            &nodes,
            &[],
            (),
            None,
        )
        .unwrap()
    };
    let LaunchOutcome::Accepted(mut flight) =
        (unsafe { prepared.launch(&mut [&mut compute, &mut worker, &mut copy]) })
    else {
        panic!("the compute and its worker must post");
    };

    assert!(matches!(
        unsafe { flight.poll(&mut [&mut compute, &mut worker, &mut copy]) }.unwrap(),
        None
    ));
    assert!(worker.ticket.is_none());
    assert_eq!(copy.accepts, 0);
    assert!(matches!(
        unsafe { flight.poll(&mut [&mut compute, &mut worker, &mut copy]) }.unwrap(),
        None
    ));
    assert_eq!(copy.accepts, 1);
    assert!(copy.ticket.is_none());

    compute_done.set(true);
    let Some(proof) =
        (unsafe { flight.poll(&mut [&mut compute, &mut worker, &mut copy]) }.unwrap()) else {
        panic!("the accepted consumer has drained");
    };
    assert!(!proof.succeeded());
    assert_eq!(proof.status(), Status::Failed(Error::Engine));
    assert_eq!(copy.accepts, 1);
    assert!(flight.retire().is_ok());
}

#[test]
fn device_error_without_completion_retains_the_owners() {
    let ready = Cell::new(false);
    let mut queue = Queue {
        ready: &ready,
        accepts: 0,
        busy_posts: 0,
        result: Ok(()),
        unknown: true,
        ticket: None,
    };
    struct Pin<'a>(&'a Cell<bool>);
    impl Drop for Pin<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let released = Cell::new(false);
    let mut devices: [&mut dyn Device; 1] = [&mut queue];
    let preparation = prepare(StepId::reserve_after(0).unwrap(), Pin(&released));
    let mut flight = match unsafe { preparation.launch(&mut devices) } {
        LaunchOutcome::Accepted(flight) => flight,
        _ => panic!("the device accepted before its fence became uncertain"),
    };
    assert!(matches!(
        unsafe { flight.poll(&mut devices) },
        Err(Error::Quarantined)
    ));
    drop(flight.retire().err().unwrap());
    assert!(!released.get());
    assert_eq!(queue.accepts, 1);
}
#[test]
fn binding_domain_preserves_each_capability_component_and_slot_owner() {
    let object = ObjectId {
        namespace: 7,
        slot: 3,
        generation: 2,
    };
    let live = object;
    let domain = BindingDomain::new(11, live, live, live, live).unwrap();
    for replacement in [
        ObjectId {
            namespace: 8,
            ..object
        },
        ObjectId { slot: 4, ..object },
        ObjectId {
            generation: 3,
            ..object
        },
    ] {
        let changed = replacement;
        for changed_domain in [
            BindingDomain {
                instance: changed,
                ..domain
            },
            BindingDomain {
                space: changed,
                ..domain
            },
            BindingDomain {
                context: changed,
                ..domain
            },
            BindingDomain {
                channel: changed,
                ..domain
            },
        ] {
            assert_ne!(domain, changed_domain);
        }
    }
    assert_ne!(
        domain,
        BindingDomain::new(12, live, live, live, live).unwrap()
    );
    assert_eq!(
        BindingDomain::new(
            11,
            ObjectId {
                generation: 0,
                ..object
            },
            live,
            live,
            live
        ),
        Err(Error::Invalid)
    );
    assert_eq!(
        BindingDomain::new(0, live, live, live, live),
        Err(Error::Invalid)
    );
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
fn binding_key_rejects_a_different_mapping_at_the_same_va() {
    use crate::memory::Tier;

    let mut original_space = test_support::Owner::new();
    let original = original_space.map_in(Tier::Ram, 0x500000000, 32768);
    let mut other_space = test_support::Owner::new();
    let remapped = other_space.map_in(Tier::Ram, original.virtual_address(), original.bytes());
    let capability = original.object();
    let domain = BindingDomain::new(1, capability, capability, capability, capability).unwrap();
    let key = BindingKey {
        domain,
        operands: [Some(areas(&original).rows), None, None],
    };
    assert!(
        key != BindingKey {
            operands: [Some(areas(&remapped).rows), None, None],
            ..key
        }
    );
}

#[test]
fn cache_install_refusal_returns_the_template_for_retry() {
    use crate::{
        gpu::{
            entry::{DriverWindows, Prepared},
            launch::{ConstantBank, LocalStorage},
            program::{RelocationSlot, Sequence},
        },
        memory::Tier,
        model::graph::ShapeClassId,
    };

    let mut owner = test_support::Owner::new();
    let map = owner.map_in(Tier::Ram, 0x500000000, 32768);
    let area = areas(&map);
    let capability = map.object();
    let binding = BindingKey {
        domain: BindingDomain::new(1, capability, capability, capability, capability).unwrap(),
        operands: [Some(area.rows), Some(area.readback), None],
    };
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x6000000000,
    };
    let local = LocalStorage {
        address: 0x710000000,
        bytes: LocalStorage::requirements(256, 512).unwrap().1,
        bytes_per_thread: 256,
        tpc_slots: 512,
    };
    let mut descriptors = [0u8; 4096];
    let mut words = [0u32; 128];
    let mut trace = [MaybeUninit::uninit(); 8];
    let mut recorder = Sequence::new(
        &mut descriptors,
        area.descriptors.address(),
        &mut words,
        &windows,
        &local,
        area.signal.address(),
        91,
        false,
    )
    .unwrap()
    .with_relocations(RelocationSlot::initialize(&mut trace), &[])
    .unwrap();
    recorder
        .upload_descriptors(area.descriptor_source.unwrap().address())
        .unwrap();
    let copy = recorder
        .copy(area.rows.address(), area.readback.address(), 4, None)
        .unwrap();
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank {
        address: 64,
        bytes: 0x390,
    };
    let kernel = Prepared {
        program: 0x400008000,
        image_bytes: 8192,
        constant0_bytes: 0x390,
        code_bytes: 8192,
        registers: 32,
        barriers: 1,
        shared_section_bytes: 16384,
        local_bytes: 0,
        parameter_base: 0x380,
        parameter_bytes: 16,
        constants,
    };
    recorder
        .kernel(&kernel, &[0; 0x390], &[0; 16], [1; 3], [256, 1, 1], 0, None)
        .unwrap();
    let recorded = recorder.finish_template().unwrap();
    let key = TemplateKey {
        image: map.object(),
        graph_version: 1,
        shape: ShapeClassId(1),
        pass: None,
        vocabulary_abi: 1,
    };
    let mut cpu_source = [0u8; 4096];
    let mut cpu_push = [0u32; 128];
    let mut relocations = [MaybeUninit::uninit(); 8];
    let template = ProgramTemplate::retain(
        key,
        &recorded,
        &[copy],
        TemplateStorage {
            descriptors: &mut cpu_source,
            push_words: &mut cpu_push,
            relocations: RelocationSlot::initialize(&mut relocations),
        },
    )
    .ok()
    .unwrap();
    let (error, template) = unsafe { install(&mut [], key, template, binding, area, &[]) }
        .err()
        .unwrap();
    assert_eq!(error, Error::Capacity);

    let mut entries = [None];
    let stale = TemplateKey {
        graph_version: key.graph_version + 1,
        ..key
    };
    let (error, template) = unsafe { install(&mut entries, stale, template, binding, area, &[]) }
        .err()
        .unwrap();
    assert_eq!(error, Error::Invalid);
    let overlapping = SlotStorage {
        rows: area.push,
        ..area
    };
    let (error, template) = unsafe { install(&mut entries, key, template, binding, overlapping, &[]) }
        .err()
        .unwrap();
    assert_eq!(error, Error::Invalid);
    assert_eq!(template.key(), key);
    assert_eq!(template.recorded_copies().next().unwrap().1.bytes, 4);
    let alias = owner.alias(&map, 0x700000000);
    let aliased_readback = MappedRange::new(&alias, 24576, 4).unwrap();
    let alias_key = BindingKey {
        operands: [Some(area.rows), Some(aliased_readback), None],
        ..binding
    };
    let (error, template) = unsafe { install(&mut entries, key, template, alias_key, area, &[]) }
        .err()
        .unwrap();
    assert_eq!(error, Error::Invalid);
    let incomplete = BindingKey {
        operands: [Some(area.rows), None, None],
        ..binding
    };
    let (error, template) = unsafe {
        install(&mut entries, key, template, incomplete, area, &[])
    }
    .err()
    .unwrap();
    assert_eq!(error, Error::Invalid);
    assert!(entries[0].is_none());
    let reference = unsafe { install(&mut entries, key, template, binding, area, &[]) }
        .ok()
        .unwrap();
    assert_eq!(entries[0].as_ref().unwrap().reference, reference);
}

#[test]
fn one_template_binds_two_charged_slots_and_each_flight_waits_for_its_release() {
    use crate::{
        gpu::{
            channel::{Aliases, Channel, Pending, Table},
            entry::{DriverWindows, Prepared},
            execution::Flight,
            launch::{ConstantBank, LocalStorage},
            program::{CoherentFlag, RelocationSlot, Sequence, Timing},
        },
        memory::{Kind, Location, Object, Tier},
        model::graph::ShapeClassId,
        step::Rows,
        worker::{CpuKernels, CpuQueue},
    };
    use core::{
        cell::UnsafeCell,
        sync::atomic::{AtomicU32, Ordering},
    };

    let mut owner = test_support::Owner::new();
    let a = owner.map_in(Tier::Ram, 0x500000000, 32768);
    let b = owner.map_in(Tier::Ram, 0x600000000, 32768);
    let alias = owner.alias(&a, 0x700000000);
    let alias_b = owner.alias(&b, 0x800000000);
    assert!(BindingSlots::new(1, areas(&a), Some(areas(&alias))).is_err());
    let area = SlotStorage {
        descriptor_source: None,
        extra: Some(MappedRange::new(&a, 25088, 64).unwrap()),
        ..areas(&a)
    };
    let area_b = SlotStorage {
        descriptor_source: None,
        extra: Some(MappedRange::new(&b, 25088, 64).unwrap()),
        ..areas(&b)
    };
    #[repr(align(16))]
    struct Reports([UnsafeCell<u64>; 4]);
    let reports = Reports([const { UnsafeCell::new(0) }; 4]);
    let reports_b = Reports([const { UnsafeCell::new(0) }; 4]);
    let timing = unsafe {
        Timing::after_mapping(area.extra.unwrap().sub(32, Timing::BYTES).unwrap(), &reports.0)
    }
    .unwrap();
    let timing_b = unsafe {
        Timing::after_mapping(area_b.extra.unwrap().sub(32, Timing::BYTES).unwrap(), &reports_b.0)
    }
    .unwrap();
    let flag_word = AtomicU32::new(0);
    let flag_word_b = AtomicU32::new(0);
    let flag = unsafe {
        CoherentFlag::after_prepare(area.extra.unwrap().head(4).unwrap(), &flag_word, 7)
    }
    .unwrap();
    let flag_b = unsafe {
        CoherentFlag::after_prepare(area_b.extra.unwrap().head(4).unwrap(), &flag_word_b, 11)
    }
    .unwrap();
    let handoff_words = [const { AtomicU32::new(0) }; 3];
    let handoff_words_b = [const { AtomicU32::new(0) }; 3];
    let handoff = [0, 1, 2].map(|i| unsafe {
        CoherentFlag::after_prepare(
            area.extra.unwrap().sub((i as u64 + 1) * 4, 4).unwrap(),
            &handoff_words[i],
            7,
        )
        .unwrap()
    });
    let handoff_b = [0, 1, 2].map(|i| unsafe {
        CoherentFlag::after_prepare(
            area_b.extra.unwrap().sub((i as u64 + 1) * 4, 4).unwrap(),
            &handoff_words_b[i],
            11,
        )
        .unwrap()
    });
    let workers = [&flag, &handoff[0], &handoff[1], &handoff[2]];
    let workers_b = [&flag_b, &handoff_b[0], &handoff_b[1], &handoff_b[2]];
    let aliased_reports = SlotStorage {
        extra: Some(MappedRange::new(&alias, 25088, 32).unwrap()),
        ..area_b
    };
    assert!(BindingSlots::new(1, area, Some(aliased_reports)).is_err());
    let slots = BindingSlots::new(1, area, Some(area_b)).unwrap();
    let instance = a.object();
    let device = b.object();
    let domain = BindingDomain::new(1, instance, device, device, device).unwrap();
    let metadata_port = MappedRange::new(&alias, 24584, 256).unwrap();
    let operands = [area.rows, metadata_port, area.readback];
    let binding = BindingKey {
        domain,
        operands: operands.map(Some),
    };
    let partial_key = BindingKey {
        operands: [Some(area.rows), None, Some(area.readback)],
        ..binding
    };
    assert!(binding != partial_key);
    assert!(
        binding
            != BindingKey {
                operands: [Some(metadata_port), Some(area.rows), Some(area.readback),],
                ..binding
            }
    );
    let wrong_operands = [areas(&b).rows, metadata_port, area.readback];
    let other_binding = BindingKey {
        domain,
        operands: wrong_operands.map(Some),
    };
    assert!(binding != other_binding);
    assert!(
        binding
            != BindingKey {
                domain: BindingDomain {
                    channel: ObjectId {
                        generation: b.object().generation + 1,
                        ..b.object()
                    },
                    ..domain
                },
                ..binding
            }
    );
    let windows = || DriverWindows {
        shared: 0x5000000000,
        local: 0x6000000000,
    };
    let local = || LocalStorage {
        address: 0x710000000,
        bytes: LocalStorage::requirements(256, 512).unwrap().1,
        bytes_per_thread: 256,
        tpc_slots: 512,
    };
    #[repr(align(256))]
    struct Descriptors([u8; 8192]);
    let mut recorded_descriptors = Descriptors([0; 8192]);
    let mut recorded_push = [0u32; 256];
    let record_windows = windows();
    let record_local = local();
    const RELOCATION_SLOTS: usize = 17;
    let mut sites = [MaybeUninit::uninit(); RELOCATION_SLOTS];
    let mut recorder = Sequence::new(
        &mut recorded_descriptors.0,
        area.descriptors.address(),
        &mut recorded_push,
        &record_windows,
        &record_local,
        area.signal.address(),
        91,
        false,
    )
    .unwrap()
    .with_relocations(RelocationSlot::initialize(&mut sites), &workers)
    .unwrap();
    recorder.time_interval(timing.range().address()).unwrap();
    let copy_slot = recorder
        .copy(area.rows.address(), metadata_port.address() + 4, 4, None)
        .unwrap();
    let copy = CopyOperands {
        source: area.rows.address() + 4,
        destination: metadata_port.address() + 16,
        bytes: 4,
    };
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank {
        address: 64,
        bytes: 0x390,
    };
    let kernel = Prepared {
        program: 0x400008000,
        image_bytes: 8192,
        constant0_bytes: 0x390,
        code_bytes: 8192,
        registers: 32,
        barriers: 1,
        shared_section_bytes: 16384,
        local_bytes: 0,
        parameter_base: 0x380,
        parameter_bytes: 16,
        constants,
    };
    let mut parameters = [27; 16];
    parameters[..8].copy_from_slice(&area.readback.address().to_le_bytes());
    recorder
        .kernel(&kernel, &[0; 0x390], &parameters, [1, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    recorder
        .readback_argument(0, area.readback, area.readback.bytes())
        .unwrap();
    recorder.publish(&flag).unwrap();
    recorder.wait_external(&handoff[0]).unwrap();
    recorder
        .kernel(&kernel, &[0; 0x390], &[0; 16], [2, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    recorder.publish(&handoff[1]).unwrap();
    recorder.wait_external(&handoff[2]).unwrap();
    let recorded = recorder.finish_template().unwrap();
    let key = TemplateKey {
        image: a.object(),
        graph_version: 1,
        shape: ShapeClassId(1),
        pass: None,
        vocabulary_abi: 1,
    };
    let mut cpu_source = Descriptors([0; 8192]);
    let mut cpu_push = [0; 256];
    let mut retained_sites = [MaybeUninit::uninit(); RELOCATION_SLOTS];
    let template = ProgramTemplate::retain(
        key,
        &recorded,
        &[copy_slot],
        TemplateStorage {
            descriptors: &mut cpu_source.0,
            push_words: &mut cpu_push,
            relocations: RelocationSlot::initialize(&mut retained_sites),
        },
    )
    .ok()
    .unwrap();
    let mut entries = [None];
    let reference = unsafe { install(&mut entries, key, template, binding, area, &[]) }
        .ok()
        .unwrap();

    let signal = UnsafeCell::new(0);
    fn storage<'a>(
        area: SlotStorage<'a>,
        descriptor_bytes: &'a mut [u8],
        push_words: &'a mut [u32],
        signal: &'a UnsafeCell<u32>,
        timing: Timing<'a>,
        windows: DriverWindows,
        local: LocalStorage,
    ) -> Storage<'a> {
        Storage {
            timing: Some(timing),
            descriptors: area.descriptors,
            descriptor_source: area.descriptor_source,
            descriptor_bytes,
            push: area.push,
            push_words,
            signal: area.signal,
            signal_cpu: signal,
            value: 91,
            windows,
            local,
            initialize_context: false,
        }
    }
    let mut staged = Descriptors([0xff; 8192]);
    let mut push = [u32::MAX; 256];
    let first = slots.reserve().unwrap().unwrap();
    let first_id = first.identity();
    assert!(matches!(
        unsafe {
            bind(
                &entries,
                reference,
                other_binding,
                first,
                storage(area, &mut staged.0, &mut push, &signal, timing, windows(), local()),
                &[],
                &workers,
            )
        },
        Err(Error::Stale)
    ));
    let other_activation = BindingSlots::new(2, area, None).unwrap();
    let stale_slot = other_activation.reserve().unwrap().unwrap();
    assert!(matches!(
        unsafe {
            bind(
                &entries,
                reference,
                binding,
                stale_slot,
                storage(area, &mut staged.0, &mut push, &signal, timing, windows(), local()),
                &[copy],
                &workers,
            )
        },
        Err(Error::Stale)
    ));
    let slot = slots.reserve().unwrap().unwrap();
    let mut mismatched = storage(area, &mut staged.0, &mut push, &signal, timing, windows(), local());
    mismatched.descriptor_source = areas(&a).descriptor_source;
    assert!(matches!(
        unsafe { bind(&entries, reference, binding, slot, mismatched, &[copy], &workers) },
        Err(Error::Invalid)
    ));
    let protected = CopyOperands {
        destination: area.signal.address(),
        ..copy
    };
    let protected_alias = CopyOperands {
        destination: alias.virtual_address() + 24580,
        ..copy
    };
    let wrong_port = CopyOperands {
        destination: area.readback.address(),
        ..copy
    };
    for copy in [protected, protected_alias, wrong_port] {
        let slot = slots.reserve().unwrap().unwrap();
        let bind = unsafe {
            bind(
                &entries,
                reference,
                binding,
                slot,
                storage(area, &mut staged.0, &mut push, &signal, timing, windows(), local()),
                &[copy],
                &workers,
            )
        };
        assert!(matches!(bind, Err(Error::Invalid)));
    }
    assert!(staged.0.iter().all(|&byte| byte == 0xff));
    assert!(push.iter().all(|&word| word == u32::MAX));
    let signal_b = UnsafeCell::new(0);
    let mut staged_b = Descriptors([0xab; 8192]);
    let mut push_b = [0u32; 256];
    let copy_b = CopyOperands {
        source: area_b.rows.address() + 4,
        ..copy
    };
    let mut fifo = [0u64; 2];
    let mut userd = [0u32; 0x90 / 4];
    let mut doorbell = [0u32; 0x94 / 4];
    let mut pending = [Pending::FREE];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 2,
                userd: userd.as_mut_ptr(),
                userd_bytes: 0x90,
                doorbell: doorbell.as_mut_ptr(),
                doorbell_bytes: 0x94,
                token: 7,
            },
            Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
        )
    }
    .unwrap();
    let mut device_flights = [Flight::FREE];
    let mut gpu = GpuDevice::new(channel, &[], &mut device_flights)
        .ok()
        .unwrap();

    let old = slots.reserve().unwrap().unwrap();
    assert!(old.identity().generation() > first_id.generation());
    let bound = unsafe {
        bind(
            &entries,
            reference,
            binding,
            old,
            storage(area, &mut staged.0, &mut push, &signal, timing, windows(), local()),
            &[copy],
            &workers,
        )
    }
    .unwrap();
    let recording = bound.recording;
    assert_eq!((recording.kernels, recording.roots), (2, 2));
    assert_eq!(
        &bound.storage.descriptor_bytes[..recording.bytes],
        recorded.descriptors()
    );
    let mappings = [&a, &alias];
    let mappings_b = [&b, &alias];
    gpu.prepare(unsafe { bound.submission(&mappings) }.unwrap())
        .unwrap();
    let gpu_key = bound.key();
    let node = Node {
        device: 0,
        op: Op::Gpu {
            program: gpu_key.program,
            segment: gpu_key.segment,
            bindings: gpu_key.bindings,
        },
        after: &[],
    };
    let id = StepId::reserve_after(0).unwrap();
    let batch = [Work {
        handle: crate::Handle { slot: 0, generation: 1 },
        request: 1,
        position: 0,
        count: 1,
        token: 9,
    }];
    let scratch_range = area.extra.unwrap().sub(16, 16).unwrap();
    let short_range = scratch_range.head(8).unwrap();
    let single = [node];
    let duplicated = [node, node];
    let mut short_storage = [const { core::cell::UnsafeCell::new(0) }; 1];
    let mut duplicated_storage = [const { core::cell::UnsafeCell::new(0) }; 1];
    let mut absent_storage = [];
    let mut aliased_storage = [UnsafeCell::new(0)];
    let short = unsafe {
        bound.prepare_step(id, &single, (short_range, &mut short_storage), &batch, &[Some(&gpu)], (), Some(&[]))
    };
    let (error, id, bound, ()) = short.err().unwrap();
    assert_eq!(error, Error::Capacity);
    let doubled =
        unsafe { bound.prepare_step(id, &duplicated, (short_range, &mut duplicated_storage), &[], &[Some(&gpu)], (), None) };
    let (error, id, bound, resources) = doubled.err().unwrap();
    assert_eq!(error, Error::Invalid);
    assert_eq!(gpu.channel().put(), 0);
    let current = bound.slot();
    let missing = unsafe {
        bound.prepare_step(id, &single, (short_range, &mut absent_storage), &[], &[Some(&gpu)], resources, None)
    };
    let (error, id, bound, ()) = missing.err().unwrap();
    assert_eq!(error, Error::Capacity);
    let overlap = unsafe {
        bound.prepare_step(
            id, &single, (area.extra.unwrap().head(8).unwrap(), &mut aliased_storage),
            &[], &[Some(&gpu)], (), None,
        )
    };
    let (error, id, bound, ()) = overlap.err().unwrap();
    assert_eq!(error, Error::Invalid);
    assert_eq!(gpu.channel().put(), 0);
    let rows = Rows { first: 0, count: 1 };
    let target = unsafe { bound.cpu_peer(1, 100, rows, Some(0), Some(1)) }.unwrap();
    let prime = unsafe { bound.cpu_peer(2, 200, rows, Some(2), Some(3)) }.unwrap();
    let nodes = [node, target, prime];
    let mut worker_scratch = [const { core::cell::UnsafeCell::new(0) }; 2];
    let prepared = unsafe {
        bound.prepare_step(id, &nodes, (scratch_range, &mut worker_scratch), &[], &[Some(&gpu), None], (), None)
    }
    .ok()
    .unwrap();
    let mut queue = CpuQueue::<2>::new();
    let (mut cpu, mut worker) = queue.split().unwrap();
    let mut kernels = Advance(0);
    let mut devices: [&mut dyn Device; 2] = [&mut gpu, &mut cpu];
    let LaunchOutcome::Accepted(mut flight) = (unsafe { prepared.launch(&mut devices) })
    else {
        panic!("the bound compute Program must post");
    };
    let next = slots.reserve().unwrap().unwrap();
    assert_eq!(next.identity().index(), 1);
    assert_ne!(current, next.identity());
    assert!(slots.reserve().unwrap().is_none());
    let target_ports = [area_b.rows, metadata_port, area_b.readback];
    let target_key = BindingKey {
        operands: target_ports.map(Some),
        ..binding
    };
    let old_key = unsafe {
        bind(
            &entries,
            reference,
            binding,
            next,
            storage(
                area_b,
                &mut staged_b.0,
                &mut push_b,
                &signal_b,
                timing_b,
                windows(),
                local(),
            ),
            &[copy_b],
            &workers_b,
        )
    };
    assert!(matches!(old_key, Err(Error::Stale)));
    drop(old_key);

    // The old slot still has an active reader. Neither a fixed old-slot
    // address nor a stable backing that aliases the new slot may rebind.
    let alias_backings = [MappedRange::new(&alias_b, 0, 4).unwrap()];
    for (ports, copies, backings) in [
        (&[][..], &[][..], &[][..]),
        (&[copy_slot][..], &[copy_b][..], &alias_backings[..]),
    ] {
        let mut rejected_descriptors = Descriptors([0; 8192]);
        let mut rejected_push = [0; 256];
        let mut rejected_sites = [MaybeUninit::uninit(); RELOCATION_SLOTS];
        let rejected = ProgramTemplate::retain(
            key,
            &recorded,
            ports,
            TemplateStorage {
                descriptors: &mut rejected_descriptors.0,
                push_words: &mut rejected_push,
                relocations: RelocationSlot::initialize(&mut rejected_sites),
            },
        )
        .ok()
        .unwrap();
        let mut rejected_entries = [None];
        let rejected_ref = unsafe {
            install(&mut rejected_entries, key, rejected, binding, area, backings)
        }
        .ok()
        .unwrap();
        let next = slots.reserve().unwrap().unwrap();
        assert!(matches!(
            unsafe {
                bind(
                    &rejected_entries,
                    rejected_ref,
                    target_key,
                    next,
                    storage(
                        area_b, &mut staged_b.0, &mut push_b, &signal_b, timing_b, windows(), local(),
                    ),
                    copies,
                    &workers_b,
                )
            },
            Err(Error::Invalid)
        ));
        assert!(staged_b.0.iter().all(|&byte| byte == 0xab));
        assert!(push_b.iter().all(|&word| word == 0));
    }

    let next = slots.reserve().unwrap().unwrap();
    let old_source = unsafe {
        bind(
            &entries,
            reference,
            target_key,
            next,
            storage(
                area_b,
                &mut staged_b.0,
                &mut push_b,
                &signal_b,
                timing_b,
                windows(),
                local(),
            ),
            &[copy],
            &workers_b,
        )
    };
    assert!(matches!(old_source, Err(Error::Invalid)));
    drop(old_source);
    assert!(staged_b.0.iter().all(|&byte| byte == 0xab));
    let next = slots.reserve().unwrap().unwrap();
    assert!(matches!(
        unsafe {
            bind(
                &entries,
                reference,
                target_key,
                next,
                storage(
                    area_b, &mut staged_b.0, &mut push_b, &signal_b, timing_b, windows(), local(),
                ),
                &[copy_b],
                &workers,
            )
        },
        Err(Error::Invalid)
    ));
    let next = slots.reserve().unwrap().unwrap();
    assert_eq!(next.identity().index(), 1);
    let bound_b = unsafe {
        bind(
            &entries,
            reference,
            target_key,
            next,
            storage(
                area_b,
                &mut staged_b.0,
                &mut push_b,
                &signal_b,
                timing_b,
                windows(),
                local(),
            ),
            &[copy_b],
            &workers_b,
        )
    }
    .unwrap();
    assert_eq!(
        &bound_b.storage.descriptor_bytes[0x380..0x388],
        &area_b.readback.address().to_le_bytes()
    );
    assert_eq!(
        &bound_b.storage.descriptor_bytes[0x388..0x390],
        &parameters[8..]
    );
    let recording_b = bound_b.recording;
    assert_eq!(
        recording_b.first_root - area_b.descriptors.address(),
        recording.first_root - area.descriptors.address()
    );
    assert_ne!(bound_b.key(), gpu_key);
    assert!(matches!(
        unsafe { flight.poll(&mut devices) }.unwrap(),
        None
    ));
    flag_word.store(7, Ordering::Release);
    assert!(worker.run_one(&mut kernels));
    assert_eq!(handoff_words[0].load(Ordering::Acquire), 7);
    handoff_words[1].store(7, Ordering::Release);
    assert!(worker.run_one(&mut kernels));
    assert_eq!(handoff_words[2].load(Ordering::Acquire), 7);
    assert!(matches!(unsafe { flight.poll(&mut devices) }.unwrap(), None));
    unsafe {
        reports.0[1].get().write_volatile(13);
        reports.0[3].get().write_volatile(54);
        signal.get().write_volatile(91);
    }
    assert!(matches!(
        unsafe { flight.poll(&mut devices) }.unwrap(),
        Some(proof) if proof.succeeded()
    ));
    assert!(slots.reserve().unwrap().is_none());
    assert!(flight.device_busy_ns() >= 41);
    let (bound, ()) = flight.retire().ok().unwrap();
    assert_eq!(bound.slot(), current);
    assert!(slots.reserve().unwrap().is_none());
    assert_eq!(gpu.channel().put(), 1);
    gpu.clear_prepared().unwrap();
    drop(bound);

    gpu.prepare(unsafe { bound_b.submission(&mappings_b) }.unwrap())
        .unwrap();
    let key_b = bound_b.key();
    let op_b = Op::Gpu {
        program: key_b.program,
        segment: key_b.segment,
        bindings: key_b.bindings,
    };
    let identity_b = bound_b.slot();
    let serial_b = StepId::reserve_after(0).unwrap();
    let id_b = serial_b.get();
    let object = owner.memory.allocate(Kind::KvBlock, Tier::Ram, 4096, 4096).unwrap();
    let movement = owner.memory.begin_move(object, Tier::Ram, 4096).unwrap();
    let rows = Rows { first: 0, count: 1 };
    assert!(matches!(
        unsafe { bound_b.cpu_peer(1, 100, rows, Some(0), Some(2)) },
        Err(Error::Invalid),
    ));
    let target = unsafe { bound_b.cpu_peer(1, 100, rows, Some(0), Some(1)) }.unwrap();
    let prime = unsafe { bound_b.cpu_peer(2, 200, rows, Some(2), Some(3)) }.unwrap();
    let nodes = [
        Node { op: op_b, ..node },
        target,
        prime,
        Node {
            device: target.device,
            op: Op::Move { plan: &movement },
            after: &[2],
        },
    ];
    let scratch_range_b = area_b.extra.unwrap().sub(16, 16).unwrap();
    let mut nodes_storage = [const { core::cell::UnsafeCell::new(0) }; 2];
    let rejected = unsafe {
        bound_b.prepare_step(
            serial_b, &nodes, (scratch_range_b, &mut nodes_storage), &[], &[Some(&gpu)], (), None,
        )
    };
    let (error, serial_b, bound_b, ()) = rejected.err().unwrap();
    assert_eq!(error, Error::Invalid);
    let waits_for_prime = unsafe { bound_b.cpu_peer(1, 100, rows, Some(3), Some(1)) }.unwrap();
    let waits_for_target = unsafe { bound_b.cpu_peer(2, 200, rows, Some(1), Some(3)) }.unwrap();
    let cycle = [nodes[0], waits_for_prime, waits_for_target, nodes[3]];
    let mut cycle_storage = [const { core::cell::UnsafeCell::new(0) }; 2];
    let rejected = unsafe {
        bound_b.prepare_step(
            serial_b, &cycle, (scratch_range_b, &mut cycle_storage), &[], &[Some(&gpu), None], (), None,
        )
    };
    let (error, serial_b, bound_b, ()) = rejected.err().unwrap();
    assert_eq!(error, Error::Invalid);
    // The GPU waits for flag 1 before it publishes flag 2.
    let mixed_wait = unsafe { bound_b.cpu_peer(1, 100, rows, Some(2), Some(1)) }.unwrap();
    let mixed = [nodes[0], mixed_wait, prime, nodes[3]];
    let mut mixed_storage = [const { core::cell::UnsafeCell::new(0) }; 2];
    let rejected = unsafe {
        bound_b.prepare_step(
            serial_b, &mixed, (scratch_range_b, &mut mixed_storage), &[], &[Some(&gpu), None], (), None,
        )
    };
    let (error, serial_b, bound_b, ()) = rejected.err().unwrap();
    assert_eq!(error, Error::Invalid);
    // The earlier waiter must stay off the FIFO until its publisher queues.
    let ready_prime = unsafe { bound_b.cpu_peer(2, 200, rows, None, Some(3)) }.unwrap();
    let reversed = [nodes[0], waits_for_prime, ready_prime, nodes[3]];
    unsafe { bound_b.validate_worker_order(&reversed, 0, &mut [State::Pending; 4], &mut [0; 4]) }
        .unwrap();
    assert_eq!(gpu.channel().put(), 1);
    let mut storage_b = [const { core::cell::UnsafeCell::new(0) }; 2];
    let prepared_b: PreparedProgramStep<'_> = unsafe {
        bound_b.prepare_step(serial_b, &nodes, (scratch_range_b, &mut storage_b), &[], &[Some(&gpu), None], (), None)
    }
    .ok()
    .unwrap();

    struct Advance(u64);
    impl CpuKernels for Advance {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
            assert_eq!((kernel, args, rows.first, rows.count), (self.0 + 1, kernel * 100, 0, 1));
            self.0 = kernel;
            core::task::Poll::Ready(Ok(()))
        }
        fn move_object(&mut self, object: Object, destination: Location) -> Result<()> {
            assert_eq!(self.0, 2);
            assert_eq!((object.location.tier, destination.tier), (Tier::Ram, Tier::Ram));
            self.0 += 1;
            Ok(())
        }
    }
    let mut kernels = Advance(0);
    let mut devices: [&mut dyn Device; 2] = [&mut gpu, &mut cpu];
    let LaunchOutcome::Accepted(mut flight_b) = (unsafe { prepared_b.launch(&mut devices) })
    else {
        panic!("relocated slot should launch its own compute");
    };
    assert!(!worker.run_one(&mut kernels));
    flag_word_b.store(11, Ordering::Release);
    assert!(worker.run_one(&mut kernels));
    assert_eq!(handoff_words_b[0].load(Ordering::Acquire), 11);
    assert!(!worker.run_one(&mut kernels));
    handoff_words_b[1].store(11, Ordering::Release);
    assert!(worker.run_one(&mut kernels));
    assert_eq!(handoff_words_b[2].load(Ordering::Acquire), 11);
    assert!(!worker.run_one(&mut kernels));
    // Collect both CPU completions before a later owner pass can post MOVE.
    for _ in 0..3 {
        assert!(matches!(unsafe { flight_b.poll(&mut devices) }.unwrap(), None));
    }
    assert!(worker.run_one(&mut kernels));
    assert_eq!(kernels.0, 3);
    assert!(matches!(unsafe { flight_b.poll(&mut devices) }.unwrap(), None));
    unsafe {
        reports_b.0[1].get().write_volatile(60);
        reports_b.0[3].get().write_volatile(133);
        signal_b.get().write_volatile(91);
    }
    let Some(done) = unsafe { flight_b.poll(&mut devices) }.unwrap() else {
        panic!("the second slot's device release was visible");
    };
    assert!(done.succeeded());
    assert_eq!(done.id(), id_b);
    assert!(done.batch().is_empty());
    assert!(flight_b.device_busy_ns() >= 73);
    let (bound_b, ()) = flight_b.retire().ok().unwrap();
    assert_eq!(gpu.channel().put(), 0);
    gpu.clear_prepared().unwrap();
    assert_eq!(bound_b.slot(), identity_b);
    drop(bound_b);
    owner.memory.commit_move(movement).unwrap();
    owner.memory.free(object).unwrap();

    staged.0.fill(0xbe);
    push.fill(u32::MAX);
    let reused = slots.reserve().unwrap().unwrap();
    assert_eq!(reused.identity().index(), current.index());
    assert!(reused.identity().generation() > current.generation());
    // The address belongs to this slot again after the previous Step drains.
    let next_flag = unsafe {
        CoherentFlag::after_prepare(area.extra.unwrap().head(4).unwrap(), &flag_word, 13)
    }
    .unwrap();
    let next_handoff = [0, 1, 2].map(|i| unsafe {
        CoherentFlag::after_prepare(handoff[i].range(), &handoff_words[i], 13).unwrap()
    });
    let next_workers = [&next_flag, &next_handoff[0], &next_handoff[1], &next_handoff[2]];
    let bound = unsafe {
        bind(
            &entries,
            reference,
            binding,
            reused,
            storage(area, &mut staged.0, &mut push, &signal, timing, windows(), local()),
            &[copy],
            &next_workers,
        )
    }
    .unwrap();
    assert_eq!(bound.recording, recording);
    assert_ne!(
        &bound.storage.descriptor_bytes[..recording.bytes],
        recorded.descriptors()
    );
    drop(bound);
    assert!(slots.reserve().unwrap().is_some());
}
