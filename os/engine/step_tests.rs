// SPDX-License-Identifier: MIT
//! Step: append, validate and ordering rules.
use super::*;
use crate::Handle;
#[derive(Default)]
struct Queue {
    ticket: Option<Ticket>,
    busy: bool,
}
impl Device for Queue {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.busy || self.ticket.is_some() {
            return Ok(Posted::Busy);
        }
        self.ticket = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(self.ticket.take().map(|ticket| Completion {
            ticket,
            result: Ok(()),
            busy_ns: 0,
        }))
    }
}
#[test]
fn owner_polls_fanout_backpressure_and_join() {
    use crate::memory::{Kind, ObjectMemory, Range, Tier};
    let mut memory = ObjectMemory::<4, 4>::new(92);
    memory
        .add_range(
            Tier::Disk,
            Range {
                address: 2048,
                bytes: 512,
            },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 4096,
                bytes: 512,
            },
        )
        .unwrap();
    let object = memory.allocate(Kind::Tensor, Tier::Disk, 512, 1).unwrap();
    let plan = memory.begin_move(object, Tier::Ram, 1).unwrap();
    let frames = [Frame {
        address: 8192,
        bytes: 64,
    }];
    let cpu_op = Op::Cpu {
        kernel: 3,
        args: 4096,
        rows: Rows { first: 0, count: 32 },
        producer: Producer::NONE,
        release: Release::NONE,
    };
    let gpu_op = Op::Gpu { program: 9, segment: 0, bindings: 4096 };
    let nodes = [
        Node { device: 3, op: gpu_op, after: 0 },
        Node { device: 0, op: Op::Move { plan: &plan }, after: 0 },
        Node { device: 2, op: Op::Network { frames: &frames }, after: 0 },
        Node { device: 1, op: cpu_op, after: 1 },
    ];
    let mut step = Step::new(10, &nodes, &[]).unwrap();
    let mut disk = Queue::default();
    let mut cpu = Queue {
        busy: true,
        ..Queue::default()
    };
    let mut net = Queue::default();
    let mut gpu = Queue::default();
    assert!(!step.is_drained());
    // The gated CPU node waits for the GPU's fence, then for its busy queue.
    assert_eq!(
        step.post_ready(&mut [&mut disk, &mut cpu, &mut net, &mut gpu]),
        Ok(3)
    );
    step.complete(0, disk.poll().unwrap().unwrap()).unwrap();
    step.complete(2, net.poll().unwrap().unwrap()).unwrap();
    assert!(cpu.ticket.is_none());
    assert_eq!(step.complete_prefix, 0, "later completions cannot open the prefix gate");
    step.complete(3, gpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.complete_prefix, 3);
    assert_eq!(
        step.post_ready(&mut [&mut disk, &mut cpu, &mut net, &mut gpu]),
        Ok(0)
    );
    cpu.busy = false;
    assert_eq!(
        step.post_ready(&mut [&mut disk, &mut cpu, &mut net, &mut gpu]),
        Ok(1)
    );
    step.complete(1, cpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Complete);
    assert!(step.is_drained());
}
#[test]
fn cancellation_drains_the_accepted_ticket() {
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after: 0,
    }];
    let mut q = Queue::default();
    let mut step = Step::new(7, &nodes, &[]).unwrap();
    step.post_ready(&mut [&mut q]).unwrap();
    step.cancel();
    assert_eq!(step.status(), Status::Draining);
    assert!(!step.is_drained());
    let c = q.poll().unwrap().unwrap();
    step.complete(0, c).unwrap();
    assert_eq!(step.status(), Status::Cancelled);
    assert!(step.is_drained());
}
#[test]
fn pending_worker_copy_retains_its_ticket_and_release_until_retirement() {
    use crate::engine::{CpuKernels, CpuQueue};
    use crate::model::program::StepTicket;
    use core::sync::atomic::{AtomicU32, Ordering};

    use core::task::Poll;

    struct Kernel {
        called: bool,
        result: Result<()>,
    }
    impl CpuKernels for Kernel {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Poll<Result<()>> {
            assert_eq!((kernel, args, rows.first, rows.count), (1, 7, 0, 1));
            if core::mem::replace(&mut self.called, true) {
                Poll::Ready(self.result)
            } else {
                Poll::Pending
            }
        }
    }

    for result in [Ok(()), Err(Error::Engine)] {
        let release = AtomicU32::new(0);
        let nodes = [Node {
            device: 0,
            op: Op::Cpu {
                kernel: 1,
                args: 7,
                rows: Rows { first: 0, count: 1 },
                producer: Producer::NONE,
                release: Release {
                    address: core::ptr::addr_of!(release) as u64,
                    value: 11,
                },
            },
            after: 0,
        }];
        let mut queue = CpuQueue::<1>::new();
        let (mut device, mut worker) = queue.split().unwrap();
        let id = StepId::reserve_after(0).unwrap();
        let mut ticket = StepTicket::new(Step::new(id.get(), &nodes, &[]).unwrap(), (), None);
        assert_eq!(unsafe { ticket.post(&mut [&mut device]) }, Ok(1));
        let mut kernel = Kernel { called: false, result };
        assert!(!worker.run_one(&mut kernel));
        assert_eq!(release.load(Ordering::Acquire), 0);
        unsafe { ticket.poll(&mut [&mut device]) }.unwrap();
        assert!(unsafe { ticket.retirement() }.is_none());
        assert!(worker.run_one(&mut kernel));
        assert_eq!(release.load(Ordering::Acquire), 0, "the owner publishes at completion");
        unsafe { ticket.poll(&mut [&mut device]) }.unwrap();
        let Some(done) = (unsafe { ticket.retirement() }) else {
            panic!("the same CPU ticket must retire");
        };
        let expected = if result.is_ok() { 11 } else { 0 };
        assert_eq!(release.load(Ordering::Acquire), expected, "a failed Op never releases");
        assert_eq!(done.succeeded(), result.is_ok());
        assert!(done.was_accepted());
        assert!(ticket.retire().is_ok());
    }
}
#[test]
fn a_node_posts_once_its_producer_reached_and_publishes_its_release_on_completion() {
    use core::sync::atomic::{AtomicU32, Ordering};
    let produced = AtomicU32::new(0);
    let released = AtomicU32::new(0);
    let op = Op::Cpu {
        kernel: 1,
        args: 0,
        rows: Rows { first: 0, count: 1 },
        producer: Producer { address: core::ptr::addr_of!(produced) as u64, value: 7 },
        release: Release { address: core::ptr::addr_of!(released) as u64, value: 5 },
    };
    for advanced in [7, 9] {
        produced.store(0, Ordering::Release);
        released.store(0, Ordering::Release);
        let nodes = [Node { device: 0, op, after: 0 }];
        let mut step = Step::new(4, &nodes, &[]).unwrap();
        let mut cpu = Queue::default();
        assert_eq!(step.post_ready(&mut [&mut cpu]), Ok(0), "the producer has not published");
        assert!(cpu.ticket.is_none());
        // A monotonic producer may pass the consumed value before the owner looks.
        produced.store(advanced, Ordering::Release);
        assert_eq!(step.post_ready(&mut [&mut cpu]), Ok(1));
        assert_eq!(released.load(Ordering::Acquire), 0);
        let completion = cpu.poll().unwrap().unwrap();
        step.complete(0, completion).unwrap();
        assert_eq!(released.load(Ordering::Acquire), 5);
        assert_eq!(step.status(), Status::Complete);
    }
}
#[test]
fn a_copy_posts_after_the_worker_publishes_and_its_consumer_waits_for_its_release() {
    use crate::memory::{Kind, ObjectMemory, Range, Tier};
    use core::sync::atomic::{AtomicU32, Ordering};
    let mut memory = ObjectMemory::<4, 4>::new(93);
    for (tier, address) in [(Tier::Disk, 2048), (Tier::Ram, 4096)] {
        memory.add_range(tier, Range { address, bytes: 512 }).unwrap();
    }
    let object = memory.allocate(Kind::Tensor, Tier::Disk, 512, 1).unwrap();
    let worker = AtomicU32::new(0);
    let copied = AtomicU32::new(0);
    let plan = memory.begin_move(object, Tier::Ram, 1).unwrap().gated(
        Producer { address: core::ptr::addr_of!(worker) as u64, value: 3 },
        Release { address: core::ptr::addr_of!(copied) as u64, value: 4 },
    );
    let consumer = Op::Cpu {
        kernel: 1,
        args: 0,
        rows: Rows { first: 0, count: 1 },
        producer: Producer { address: core::ptr::addr_of!(copied) as u64, value: 4 },
        release: Release::NONE,
    };
    let nodes = [
        Node { device: 0, op: Op::Move { plan: &plan }, after: 0 },
        Node { device: 1, op: consumer, after: 0 },
    ];
    let mut step = Step::new(5, &nodes, &[]).unwrap();
    let (mut disk, mut cpu) = (Queue::default(), Queue::default());
    assert_eq!(step.post_ready(&mut [&mut disk, &mut cpu]), Ok(0), "the worker has not published");
    assert!(disk.ticket.is_none() && cpu.ticket.is_none());
    worker.store(3, Ordering::Release);
    assert_eq!(step.post_ready(&mut [&mut disk, &mut cpu]), Ok(1), "only the copy is posted");
    assert!(cpu.ticket.is_none(), "the consumer waits for the copy's release");
    let completion = disk.poll().unwrap().unwrap();
    step.complete(0, completion).unwrap();
    assert_eq!(copied.load(Ordering::Acquire), 4);
    assert_eq!(step.post_ready(&mut [&mut disk, &mut cpu]), Ok(1));
    assert!(cpu.ticket.is_some());
}
#[test]
fn fenced_failure_blocks_dependents_without_losing_other_ownership() {
    let nodes = [
        Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 0,
            },
            after: 0,
        },
        Node {
            device: 1,
            op: Op::Gpu {
                program: 1,
                segment: 1,
                bindings: 0,
            },
            after: 0,
        },
        Node {
            device: 0,
            op: Op::Cpu {
                kernel: 1,
                args: 0,
                rows: Rows { first: 0, count: 0 },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after: 1,
        },
    ];
    let mut a = Queue::default();
    let mut b = Queue::default();
    let mut step = Step::new(4, &nodes, &[]).unwrap();
    assert_eq!(step.post_ready(&mut [&mut a, &mut b]), Ok(2));
    let c = a.poll().unwrap().unwrap();
    step.complete(
        0,
        Completion {
            result: Err(Error::Engine),
            ..c
        },
    )
    .unwrap();
    assert_eq!(step.status(), Status::Draining);
    assert_eq!(step.post_ready(&mut [&mut a, &mut b]), Ok(0));
    step.complete(1, b.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Failed(Error::Engine));
    assert_eq!(step.complete_prefix, 0, "failure cannot advance a successful prefix");
    assert!(step.is_drained());
}

#[test]
fn a_multi_node_round_produces_its_exact_terminal_proof() {
    let nodes = [
        Node {
            device: 0,
            op: Op::Cpu {
                kernel: 1,
                args: 4096,
                rows: Rows { first: 0, count: 1 },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after: 0,
        },
        Node {
            device: 1,
            op: Op::Cpu {
                kernel: 2,
                args: 8192,
                rows: Rows { first: 0, count: 1 },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after: 0,
        },
    ];
    let work = [
        Work {
            handle: Handle {
                slot: 1,
            },
            request: 2,
            position: 0,
            token: 8,
            count: 1,
        },
        Work {
            handle: Handle {
                slot: 3,
            },
            request: 4,
            position: 0,
            token: 9,
            count: 1,
        },
    ];
    let mut step = Step::new(7, &nodes, &work).unwrap();
    assert!(unsafe { step.retirement() }.is_none());
    let mut a = Queue::default();
    let mut b = Queue::default();
    step.post_ready(&mut [&mut a, &mut b]).unwrap();
    step.complete(0, a.poll().unwrap().unwrap()).unwrap();
    step.post_ready(&mut [&mut a, &mut b]).unwrap();
    step.complete(1, b.poll().unwrap().unwrap()).unwrap();
    let Some(done) = (unsafe { step.retirement() }) else {
        panic!("the owner collected both node fences");
    };
    assert!(done.succeeded());
    assert_eq!(done.id(), 7);
    assert_eq!(done.batch(), &work);
}

/// The model's channel must survive an unload. A park hands its channel to
/// the Image owner through `detach_placement_channel`; an unload had nowhere
/// to put it, so the native rebuild after `load` found `self.channel` empty
/// and refused (`code=3 phase=body`, job
/// `bench-activation-modelos-qwen-1795077432369153012`). `release_model`
/// keeps the channel `detach_model` recovered.
#[test]
fn unload_retries_the_same_runtime_and_keeps_its_detached_channel() {
    extern crate std;
    use crate::gpu::channel::{Aliases, Pending};
    use crate::resources::table::Table;
    use crate::Channel;
    struct DeviceMemory {
        fifo: [u64; 8],
        userd: [u32; 0x90 / 4],
        doorbell: [u32; 0x94 / 4],
        pending: [Pending; 7],
    }
    // The channel's memory outlives the Gpu, so it is leaked, not dropped.
    let memory = std::boxed::Box::leak(std::boxed::Box::new(DeviceMemory {
        fifo: [0; 8],
        userd: [0; 0x90 / 4],
        doorbell: [0; 0x94 / 4],
        pending: [Pending::FREE; 7],
    }));
    let channel = unsafe {
        Channel::inherit_engine(
            Aliases {
                fifo: memory.fifo.as_mut_ptr(),
                entries: 8,
                userd: memory.userd.as_mut_ptr(),
                userd_bytes: 0x90,
                doorbell: memory.doorbell.as_mut_ptr(),
                doorbell_bytes: 0x94,
                token: 7,
            },
            Table::from_raw_parts(memory.pending.as_mut_ptr(), memory.pending.len()),
            crate::gpu::channel::Engine::Compute,
        )
        .unwrap()
    };
    // The device is idle while the model's worker acknowledges its stop.
    struct Port {
        channel: Option<Channel<'static>>,
        worker_stopped: std::rc::Rc<core::cell::Cell<bool>>,
    }
    impl<'a> crate::model::runtime::Runtime<'a> for Port {
        fn load(&mut self, _: &crate::Image) -> Result<()> {
            Ok(())
        }
        fn queue_id(&self) -> u32 {
            3
        }
        fn device_mut(&mut self) -> &mut crate::gpu::execution::GpuDevice<'a, 'a> {
            panic!("no device work in this fixture")
        }
        fn reserve(&mut self, _: Work, _: &[u32], _: u32) -> Result<()> {
            Err(Error::State)
        }
        fn prompt(&self, _: Work) -> Result<&[u32]> {
            Err(Error::State)
        }
        fn release(&mut self, _: Work) -> Result<()> {
            Err(Error::State)
        }
        fn normalize(&self, _: &mut [Work], _: u32) -> Result<()> {
            Err(Error::State)
        }
        fn mixed(&self) -> bool {
            false
        }
        fn prepare(
            &mut self,
            _: Phase,
            _: &'a [Work],
            _: u64,
            _: &mut [Node<'static>],
            _: &mut dyn FnMut() -> Option<crate::gpu::copy::Lease<'a>>,
        ) -> Result<usize> {
            Err(Error::State)
        }
        fn retire(
            &mut self,
            _: crate::model::program::CompletedStep<'_>,
            _: &mut [u32],
        ) -> Result<()> {
            Err(Error::State)
        }
        unsafe fn restore(
            &mut self,
            _: Work,
            _: &crate::memory::Version,
            _: &crate::model::program::CompletedStep<'_>,
        ) -> Result<()> {
            Err(Error::State)
        }
        fn version(&self, _: Work) -> Result<crate::memory::Version> {
            Err(Error::State)
        }
        fn detach(&mut self) -> Result<Channel<'a>> {
            if !self.worker_stopped.get() {
                return Err(Error::State);
            }
            let taken = self.channel.take().ok_or(Error::State)?;
            let taken: Channel<'a> = unsafe { std::mem::transmute(taken) };
            Ok(taken)
        }
        fn is_idle(&self) -> bool {
            true
        }
    }
    let worker_stopped = std::rc::Rc::new(core::cell::Cell::new(false));
    let port = std::boxed::Box::leak(std::boxed::Box::new(Port {
        channel: Some(channel),
        worker_stopped: worker_stopped.clone(),
    }));
    // A loaded model: the Binding holds the retained runtime, and `load`
    // turns it into the `Native` the Engine owns.
    let image = crate::Image::candidate(
        crate::Identity {
            weights: [1; 32],
            code: [2; 32],
            layout: 1,
            platform: 120,
            adapter: 0,
        },
        crate::Envelope {
            host: 60,
            device: 60,
            weights_host: 20,
            weights_device: 20,
            request_host: 10,
            request_device: 10,
            max_prompt: 16,
            max_output: 16,
            max_sequence: 32,
            vocab: 100,
            max_batch: 8,
            prefill_quantum: 64,
        },
    );
    let native = crate::model::runtime::Binding::after_retention(port)
        .load(&image)
        .ok()
        .unwrap();
    let mut gpu = Gpu::new();
    gpu.native = Some(native);
    assert_eq!(gpu.release_model(), Err(Error::State));
    assert_eq!(gpu.native.as_ref().map(|runtime| runtime.queue_id()), Some(3));
    assert!(gpu.released.is_none());
    worker_stopped.set(true);
    gpu.release_model().unwrap();
    assert!(gpu.native.is_none(), "unload drops the model");
    assert_eq!(
        gpu.released.as_ref().map(|c| c.depth()),
        Some(7),
        "unload keeps the detached channel for the rebuild a later load performs"
    );
}

#[test]
fn a_step_sorts_the_busy_time_by_the_kind_of_op_that_fenced() {
    let cpu = Op::Cpu {
        kernel: 3,
        args: 0,
        rows: Rows { first: 0, count: 1 },
        producer: Producer::NONE,
        release: Release::NONE,
    };
    let gpu = Op::Gpu { program: 9, segment: 0, bindings: 0 };
    let nodes = [
        Node { device: 0, op: gpu, after: 0 },
        Node { device: 0, op: gpu, after: 0 },
        Node { device: 1, op: cpu, after: 0 },
    ];
    let mut step = Step::new(7, &nodes, &[]).unwrap();
    let (mut a, mut b) = (Queue::default(), Queue::default());
    let mut devices: [&mut dyn Device; 2] = [&mut a, &mut b];
    step.post_ready(&mut devices).unwrap();
    for (index, busy_ns) in [(0usize, 40u64), (1, 2)] {
        let completion = devices[index].poll().unwrap().unwrap();
        step.complete(index, Completion { busy_ns, ..completion }).unwrap();
    }
    let busy = step.busy();
    assert_eq!((busy.kernel_ns, busy.copy_ns, busy.cpu_ns), (40, 0, 2));
    assert!(!step.flag_blocked());
}

fn gpu_node() -> Node<'static> {
    Node {
        device: 0,
        op: Op::Gpu { program: 1, segment: 0, bindings: 0 },
        after: 0,
    }
}

#[test]
fn an_open_step_grows_until_sealed_and_an_empty_sealed_step_is_complete() {
    let mut step = Step::open(3, &[]).unwrap();
    assert_eq!(step.status(), Status::Ready);
    assert_eq!(step.append(gpu_node()), Ok(0));
    assert_eq!(step.append(gpu_node()), Ok(1));
    step.seal();
    assert_eq!(step.status(), Status::Ready);
    assert!(!step.is_drained());
    let empty = Step::new(4, &[], &[]).unwrap();
    assert_eq!((empty.id(), empty.status()), (4, Status::Complete));
    assert!(empty.is_drained());
}

#[test]
fn a_step_holds_at_most_a_u16_worth_of_nodes() {
    let mut step = Step::open(1, &[]).unwrap();
    for at in 0..=u16::MAX {
        assert_eq!(step.append(gpu_node()), Ok(at));
    }
    assert_eq!(step.append(gpu_node()), Err(Error::Capacity));
    assert_eq!(step.completed_node(u16::MAX).err(), Some(Error::State));
    assert_eq!(step.status(), Status::Ready);
}

#[test]
fn a_cancelled_or_refused_step_takes_no_more_nodes_and_posts_nothing() {
    let mut cancelled = Step::open(1, &[]).unwrap();
    cancelled.append(gpu_node()).unwrap();
    cancelled.cancel();
    let mut q = Queue::default();
    assert_eq!(cancelled.post_ready(&mut [&mut q]), Ok(0));
    assert!(q.ticket.is_none());
    // Nothing was in flight, so it drains at once as Cancelled.
    assert_eq!(cancelled.status(), Status::Cancelled);

    let mut refused = Step::open(2, &[]).unwrap();
    refused.refuse(Error::Capacity);
    refused.refuse(Error::Engine);
    assert_eq!(refused.failure(), Some(Error::Capacity));
    assert_eq!(refused.status(), Status::Failed(Error::Capacity));
}

#[test]
fn a_completion_for_another_step_device_or_an_unposted_op_is_refused() {
    let mut step = Step::new(5, &[gpu_node(), gpu_node()], &[]).unwrap();
    let completion = |step, op| Completion {
        ticket: Ticket { step, op },
        result: Ok(()),
        busy_ns: 0,
    };
    // Nothing is posted yet.
    assert_eq!(step.complete(0, completion(5, 0)), Err(Error::Invalid));
    let mut q = Queue::default();
    assert_eq!(step.post_ready(&mut [&mut q]), Ok(1));
    assert_eq!(step.complete(0, completion(6, 0)), Err(Error::Invalid));
    assert_eq!(step.complete(1, completion(5, 0)), Err(Error::Invalid));
    assert_eq!(step.complete(0, completion(5, 9)), Err(Error::Invalid));
    // The second node is still pending, not posted.
    assert_eq!(step.complete(0, completion(5, 1)), Err(Error::Invalid));
    step.complete(0, completion(5, 0)).unwrap();
    // A duplicate of the accepted completion never advances the Step.
    assert_eq!(step.complete(0, completion(5, 0)), Err(Error::Invalid));
    assert_eq!(step.status(), Status::Ready);
}

#[test]
fn a_post_error_fails_the_step_and_keeps_it_draining_until_the_op_fences() {
    struct Failing;
    impl Device for Failing {
        fn post(&mut self, _: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            Err(Error::Engine)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(None)
        }
    }
    let mut step = Step::new(8, &[gpu_node()], &[]).unwrap();
    assert_eq!(step.post_ready(&mut [&mut Failing]), Err(Error::Engine));
    assert_eq!(step.failure(), Some(Error::Engine));
    // The device may own the Op: its memory stays reserved.
    assert_eq!(step.status(), Status::Draining);
    assert!(!step.is_drained());
    assert!(step.has_posted_work());
    step.complete(
        0,
        Completion { ticket: Ticket { step: 8, op: 0 }, result: Ok(()), busy_ns: 0 },
    )
    .unwrap();
    assert_eq!(step.status(), Status::Failed(Error::Engine));
    assert!(step.is_drained());
}

#[test]
fn a_node_is_inspectable_only_after_its_own_op_fenced() {
    let mut step = Step::new(9, &[gpu_node(), gpu_node()], &[]).unwrap();
    assert_eq!(step.completed_node(0).err(), Some(Error::State));
    assert_eq!(step.completed_node(7).err(), Some(Error::State));
    let mut q = Queue::default();
    step.post_ready(&mut [&mut q]).unwrap();
    // Node 0 is posted, node 1 waits for the single-ticket queue.
    assert_eq!(step.completed_node(0).err(), Some(Error::State));
    step.complete(0, q.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.completed_node(0).unwrap().device, 0);
    assert_eq!(step.completed_node(1).err(), Some(Error::State));
}

#[test]
fn a_round_continues_only_at_a_successful_frontier_and_a_failed_continuation_fails_the_step() {
    use crate::model::runtime::RoundStage;
    let stage = |nodes, sealed| move |_: u64, _: usize, out: &mut [Node<'static>]| {
        out[..nodes].fill(gpu_node());
        Ok(RoundStage { nodes, sealed })
    };
    let mut step = Step::open(6, &[]).unwrap();
    // Nothing posted yet, so the frontier is reached: two nodes are appended.
    step.continue_round(stage(2, false)).unwrap();
    assert_eq!((step.status(), step.completed_node(0).err()), (Status::Ready, Some(Error::State)));
    // Two nodes are unfinished: the callback must not run.
    step.continue_round(|_, _, _| panic!("not at a frontier")).unwrap();
    let mut q = Queue::default();
    for _ in 0..2 {
        step.post_ready(&mut [&mut q]).unwrap();
        step.complete(0, q.poll().unwrap().unwrap()).unwrap();
    }
    // The callback sees the Step id and the node count so far, and may seal.
    step.continue_round(|id, done, _| {
        assert_eq!((id, done), (6, 2));
        Ok(RoundStage::COMPLETE)
    })
    .unwrap();
    assert_eq!(step.status(), Status::Complete);
    // A sealed Step never asks again.
    step.continue_round(|_, _, _| panic!("sealed")).unwrap();

    // An error from the callback fails the same Step.
    let mut failing = Step::open(7, &[]).unwrap();
    assert_eq!(failing.continue_round(|_, _, _| Err(Error::Engine)), Err(Error::Engine));
    assert_eq!(failing.status(), Status::Failed(Error::Engine));
    // A stage larger than the buffer is a capacity error, not a panic.
    let mut large = Step::open(8, &[]).unwrap();
    let too_many = |_: u64, _: usize, _: &mut [Node<'static>]| {
        Ok(RoundStage { nodes: ROUND_NODES + 1, sealed: false })
    };
    assert_eq!(large.continue_round(too_many), Err(Error::Capacity));
    assert_eq!(large.status(), Status::Failed(Error::Capacity));
}

#[test]
fn one_ticket_grows_drains_and_reuses_the_gpu_graph_storage() {
    let mut gpu = Gpu::new();
    let mut task = ProgramStep::new(Step::open(19, &[]).unwrap(), None, None);
    task.step.append(gpu_node()).unwrap();
    let mut queue = Queue::default();
    unsafe { task.poll(&mut [&mut queue]) }.unwrap();
    assert!(unsafe { task.retirement() }.is_none(), "the open round has more stages");
    task.step.continue_round(|id, completed, nodes| {
        assert_eq!((id, completed), (19, 1));
        nodes[0] = Node { after: 1, ..gpu_node() };
        Ok(RoundStage { nodes: 1, sealed: true })
    }).unwrap();
    let addresses = (task.step.nodes.as_ptr(), task.step.states.as_ptr());
    unsafe { task.poll(&mut [&mut queue]) }.unwrap();
    assert!(unsafe { task.retirement() }.unwrap().succeeded());
    gpu.task = Some(task);
    gpu.end_task();
    let step = Step::open_in(20, &[], core::mem::take(&mut gpu.spare)).unwrap();
    assert_eq!((step.nodes.as_ptr(), step.states.as_ptr()), addresses);
    assert_eq!(step.node_count(), 0);
    assert_eq!(step.complete_prefix, 0);
    let mut task = ProgramStep::new(step, None, None);
    task.step.append(gpu_node()).unwrap();
    task.step.seal();
    unsafe { task.post(&mut [&mut queue]) }.unwrap();
    task.cancel();
    assert!(unsafe { task.retirement() }.is_none(), "the accepted Op must fence");
    unsafe { task.poll(&mut [&mut queue]) }.unwrap();
    let done = unsafe { task.retirement() }.unwrap();
    assert_eq!(done.status(), Status::Cancelled);
    assert!(done.was_accepted());
    gpu.task = Some(task);
    gpu.end_task();
    assert_eq!((gpu.spare.nodes.as_ptr(), gpu.spare.states.as_ptr()), addresses);
}
