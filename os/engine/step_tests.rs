// SPDX-License-Identifier: MIT
//! Step: append, validate and ordering rules.
use super::*;
use crate::Handle;
#[derive(Default)]
struct Queue {
    ticket: Option<Ticket>,
    busy: bool,
    fail: bool,
}
#[test]
fn round_service_binds_a_busy_peer_before_cancel_drains_compute() {
    use crate::model::runtime::RoundStep;
    // Queue emulates completion routing only, with no GPU packet or payload.
    let release = core::sync::atomic::AtomicU32::new(0);
    let release = unsafe { Release::after_prepare(&release, 1) }.unwrap();
    for peer_first in [false, true] {
        let mut step = Step::<3>::open(82, &[]).unwrap();
        step.append(Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        })
        .unwrap();
        step.append(Node {
            device: 1,
            op: Op::Cpu {
                kernel: 2,
                args: 7,
                rows: Rows { first: 0, count: 1 },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after: &[],
        })
        .unwrap();
        let mut compute = Queue::default();
        let mut cpu = Queue::default();
        let mut peer = Queue { busy: true, ..Queue::default() };
        assert_eq!(
            step.post_ready(&mut [&mut compute, &mut cpu, &mut peer]),
            Ok(2)
        );
        let view: &dyn RoundStep = &step;
        assert_eq!(view.step_id(), 82);
        assert_eq!(view.node_range(), 0..2);
        assert_eq!(view.completed_node(1).err(), Some(Error::State));
        step.complete(1, cpu.poll().unwrap().unwrap()).unwrap();
        let view: &dyn RoundStep = &step;
        assert_eq!(view.status(), Status::Running);
        assert!(!step.is_drained());
        assert!(matches!(
            view.completed_node(1).unwrap().op,
            Op::Cpu { args: 7, .. }
        ));
        assert_eq!(view.completed_node(0).err(), Some(Error::State));
        assert_eq!(view.completed_node(2).err(), Some(Error::State));
        step.service_round(|view, nodes| {
            assert_eq!(view.status(), Status::Running);
            assert!(view.completed_node(1).is_ok());
            assert_eq!(nodes.len(), 1, "live readers keep their descriptor slots");
            nodes[0] = Node {
                device: 2,
                op: Op::Cpu {
                    kernel: 3,
                    args: 0,
                    rows: Rows { first: 0, count: 1 },
                    producer: Producer::NONE,
                    release,
                },
                after: &[1],
            };
            Ok(1)
        })
        .unwrap();
        assert_eq!(step.post_ready(&mut [&mut compute, &mut cpu, &mut peer]), Ok(0));
        step.cancel();
        assert_eq!(step.status(), Status::Draining);
        peer.busy = false;
        assert_eq!(step.post_ready(&mut [&mut compute, &mut cpu, &mut peer]), Ok(1));
        assert_eq!(peer.ticket.unwrap().op, 2);
        if peer_first {
            step.complete(2, peer.poll().unwrap().unwrap()).unwrap();
        } else {
            step.complete(0, compute.poll().unwrap().unwrap()).unwrap();
        }
        assert_eq!(step.status(), Status::Draining);
        if peer_first {
            step.complete(0, compute.poll().unwrap().unwrap()).unwrap();
        } else {
            step.complete(2, peer.poll().unwrap().unwrap()).unwrap();
        }
        assert_eq!(step.status(), Status::Cancelled);
        assert!(step.is_drained());
    }
}

#[test]
fn service_keeps_a_full_live_prefix_and_reclaims_it_only_at_its_fence() {
    use crate::model::runtime::RoundStep;
    let node = Node {
        device: 0,
        op: Op::Gpu {
            program: 3,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    };
    let mut step = Step::<1>::open(84, &[]).unwrap();
    step.append(node).unwrap();
    let mut device = Queue::default();
    step.post_ready(&mut [&mut device]).unwrap();
    step.service_round(|view, nodes| {
        assert!(nodes.is_empty());
        assert_eq!(view.status(), Status::Running);
        assert_eq!(view.node_range(), 0..1);
        assert_eq!(view.completed_node(0).err(), Some(Error::State));
        Ok(0)
    })
    .unwrap();
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(
        step.service_round(|_, nodes| {
            nodes[0] = Node {
                after: &[1],
                ..node
            };
            Ok(1)
        }),
        Err(Error::Invalid)
    );
    assert_eq!(RoundStep::node_range(&step), 0..1);
    assert!(step.completed_node(0).is_ok());
    step.service_round(|view, nodes| {
        assert_eq!(nodes.len(), 1);
        assert!(view.completed_node(0).is_ok());
        nodes[0] = node;
        Ok(1)
    })
    .unwrap();
    assert_eq!(RoundStep::node_range(&step), 1..2);
    assert_eq!(
        RoundStep::completed_node(&step, 0).err(),
        Some(Error::Stale)
    );
    step.post_ready(&mut [&mut device]).unwrap();
    assert_eq!(
        device.ticket.unwrap().op,
        1,
        "reclaimed tickets never repeat"
    );
    step.cancel();
    step.service_round(|view, nodes| {
        assert_eq!(view.status(), Status::Draining);
        assert!(nodes.is_empty());
        Ok(0)
    })
    .unwrap();
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Cancelled);
}

#[test]
fn round_service_view_refuses_reclaimed_descriptor_indices() {
    use crate::model::runtime::{RoundStage, RoundStep};
    let node = Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    };
    let mut step = Step::<1>::open(83, &[]).unwrap();
    step.append(node).unwrap();
    let mut device = Queue::default();
    step.post_ready(&mut [&mut device]).unwrap();
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert!(RoundStep::completed_node(&step, 0).is_ok());
    step.continue_round(|serial, next, nodes| {
        assert_eq!((serial, next), (83, 1));
        nodes[0] = Node {
            after: &[0],
            ..node
        };
        Ok(RoundStage {
            nodes: 1,
            sealed: false,
        })
    })
    .unwrap();
    let view: &dyn RoundStep = &step;
    assert_eq!(view.node_range(), 1..2);
    assert_eq!(view.completed_node(0).err(), Some(Error::Stale));
    assert_eq!(view.completed_node(1).err(), Some(Error::State));
    step.cancel();
    assert!(step.is_drained());
}
impl Device for Queue {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.fail {
            return Err(Error::Engine);
        }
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
    let nodes = [
        Node {
            device: 0,
            op: Op::Move { plan: &plan },
            after: &[],
        },
        Node {
            device: 1,
            op: Op::Cpu {
                kernel: 3,
                args: 4096,
                rows: Rows {
                    first: 0,
                    count: 32,
                },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after: &[0],
        },
        Node {
            device: 2,
            op: Op::Network { frames: &frames },
            after: &[0],
        },
        Node {
            device: 3,
            op: Op::Gpu {
                program: 9,
                segment: 0,
                bindings: 4096,
            },
            after: &[1, 2],
        },
    ];
    let mut step = Step::<4>::new(10, &nodes, &[]).unwrap();
    let mut disk = Queue::default();
    let mut cpu = Queue {
        busy: true,
        ..Queue::default()
    };
    let mut net = Queue::default();
    let mut gpu = Queue::default();
    assert!(!step.is_drained());
    assert_eq!(
        step.post_ready(&mut [&mut disk, &mut cpu, &mut net, &mut gpu]),
        Ok(1)
    );
    step.complete(0, disk.poll().unwrap().unwrap()).unwrap();
    assert_eq!(
        step.post_ready(&mut [&mut disk, &mut cpu, &mut net, &mut gpu]),
        Ok(1)
    );
    step.complete(2, net.poll().unwrap().unwrap()).unwrap();
    assert!(gpu.ticket.is_none());
    cpu.busy = false;
    assert_eq!(
        step.post_ready(&mut [&mut disk, &mut cpu, &mut net, &mut gpu]),
        Ok(1)
    );
    step.complete(1, cpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(
        step.post_ready(&mut [&mut disk, &mut cpu, &mut net, &mut gpu]),
        Ok(1)
    );
    step.complete(3, gpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Complete);
    assert!(step.is_drained());
}
#[test]
fn a_ready_cpu_waiter_cannot_block_its_pending_fifo_producer() {
    use core::sync::atomic::AtomicU32;

    let signal = AtomicU32::new(0);
    let producer = unsafe { Producer::after_prepare(&signal, 7) }.unwrap();
    let release = unsafe { Release::after_prepare(&signal, 7) }.unwrap();
    let gate = |device| Node {
        device,
        op: Op::Gpu { program: 1, segment: 0, bindings: 0 },
        after: &[],
    };
    let nodes = [
        gate(0),
        gate(1),
        Node {
            device: 2,
            op: Op::Cpu {
                kernel: 1,
                args: 0,
                rows: Rows { first: 0, count: 1 },
                producer: Producer::NONE,
                release,
            },
            after: &[0],
        },
        Node {
            device: 2,
            op: Op::Cpu {
                kernel: 1,
                args: 1,
                rows: Rows { first: 0, count: 1 },
                producer,
                release: Release::NONE,
            },
            after: &[1],
        },
        Node { after: &[3], ..gate(0) },
    ];
    let mut states = [State::Pending; 5];
    let mut step = Step::new_in(31, &nodes, &mut states, &[], false).unwrap();
    let mut slow = Queue::default();
    let mut fast = Queue::default();
    let mut cpu = Queue::default();

    assert_eq!(step.post_ready(&mut [&mut slow, &mut fast, &mut cpu]), Ok(2));
    step.complete(1, fast.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.post_ready(&mut [&mut slow, &mut fast, &mut cpu]), Ok(0));
    step.complete(0, slow.poll().unwrap().unwrap()).unwrap();
    for op in [2, 3] {
        assert_eq!(step.post_ready(&mut [&mut slow, &mut fast, &mut cpu]), Ok(1));
        let completion = cpu.poll().unwrap().unwrap();
        assert_eq!(completion.ticket.op, op);
        step.complete(2, completion).unwrap();
    }
    assert_eq!(step.post_ready(&mut [&mut slow, &mut fast, &mut cpu]), Ok(1));
    let completion = slow.poll().unwrap().unwrap();
    assert_eq!(completion.ticket.op, 4);
    step.complete(0, completion).unwrap();
    assert_eq!(step.status(), Status::Complete);
}

#[test]
fn cancellation_retains_inflight_and_rejects_stale_completion() {
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let mut q = Queue::default();
    let mut step = Step::<1>::new(7, &nodes, &[]).unwrap();
    step.post_ready(&mut [&mut q]).unwrap();
    step.cancel();
    assert_eq!(step.status(), Status::Draining);
    assert!(!step.is_drained());
    let c = q.poll().unwrap().unwrap();
    assert_eq!(step.complete(1, c), Err(Error::Stale));
    assert_eq!(
        step.complete(
            0,
            Completion {
                ticket: Ticket { step: 6, op: 0 },
                ..c
            }
        ),
        Err(Error::Stale)
    );
    step.complete(0, c).unwrap();
    assert_eq!(step.status(), Status::Cancelled);
    assert!(step.is_drained());
    assert_eq!(step.complete(0, c), Err(Error::Stale));
}
#[test]
fn uncertain_post_never_releases_reservations() {
    let nodes = [Node {
        device: 0,
        op: Op::Cpu {
            kernel: 1,
            args: 0,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        },
        after: &[],
    }];
    let mut q = Queue {
        fail: true,
        ..Queue::default()
    };
    let mut step = Step::<1>::new(3, &nodes, &[]).unwrap();
    assert_eq!(step.post_ready(&mut [&mut q]), Err(Error::Quarantined));
    step.cancel();
    assert_eq!(step.status(), Status::Quarantined);
    assert!(!step.is_drained());
}
#[test]
fn pending_worker_copy_retains_its_ticket_and_release_until_retirement() {
    use crate::engine::{CpuKernels, CpuQueue};
    use crate::model::program::PreparedStep;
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

    for result in [Ok(()), Err(Error::Quarantined)] {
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
            after: &[],
        }];
        let mut queue = CpuQueue::<1>::new();
        let (mut device, mut worker) = queue.split().unwrap();
        let id = StepId::reserve_after(0).unwrap();
        let prepared = unsafe { PreparedStep::<_, 1>::new(id, &nodes, &[], (), None) }.unwrap();
        let LaunchOutcome::Accepted(mut ticket) = (unsafe { prepared.launch(&mut [&mut device]) })
        else {
            panic!("the CPU peer must be accepted before it launches its COPY");
        };
        let mut kernel = Kernel { called: false, result };
        assert!(!worker.run_one(&mut kernel));
        assert_eq!(release.load(Ordering::Acquire), 0);
        assert!(matches!(unsafe { ticket.poll(&mut [&mut device]) }, Ok(None)));
        assert!(worker.run_one(&mut kernel));
        if result.is_ok() {
            assert_eq!(release.load(Ordering::Acquire), 11);
            let Some(Ok(done)) = (unsafe { ticket.poll(&mut [&mut device]) }).unwrap() else {
                panic!("the same CPU ticket must retire");
            };
            assert!(done.was_accepted());
            assert!(ticket.retire().is_ok());
        } else {
            assert_eq!(release.load(Ordering::Acquire), 0);
            assert!(matches!(
                unsafe { ticket.poll(&mut [&mut device]) },
                Err(Error::Quarantined)
            ));
            assert_eq!(device.poll(), Err(Error::Quarantined));
            assert!(!worker.run_one(&mut kernel));
            assert!(ticket.retire().is_err());
        }
    }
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
            after: &[],
        },
        Node {
            device: 1,
            op: Op::Gpu {
                program: 1,
                segment: 1,
                bindings: 0,
            },
            after: &[],
        },
        Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 2,
                bindings: 0,
            },
            after: &[0, 1],
        },
    ];
    let mut a = Queue::default();
    let mut b = Queue::default();
    let mut step = Step::<3>::new(4, &nodes, &[]).unwrap();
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
    assert!(step.is_drained());
}

#[test]
fn routing_completion_can_extend_a_round_before_it_is_sealed() {
    let mut gpu = Queue::default();
    let mut cpu = Queue::default();
    let mut step = Step::<3>::open(50, &[]).unwrap();
    let route = step
        .append(Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 1,
            },
            after: &[],
        })
        .unwrap();
    assert_eq!(route, 0);
    assert_eq!(step.post_ready(&mut [&mut gpu, &mut cpu]), Ok(1));
    step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
    assert!(!step.is_drained()); // route result has not yet selected experts
    let current_routed_rows = Rows {
        first: 12,
        count: 7,
    };
    step.append(Node {
        device: 1,
        op: Op::Cpu {
            kernel: 3,
            args: 44,
            rows: current_routed_rows,
            producer: Producer::NONE,
            release: Release::NONE,
        },
        after: &[0],
    })
    .unwrap();
    step.seal().unwrap();
    assert_eq!(step.post_ready(&mut [&mut gpu, &mut cpu]), Ok(1));
    step.complete(1, cpu.poll().unwrap().unwrap()).unwrap();
    assert!(step.is_drained());
    assert_eq!(
        step.append(Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 1
            },
            after: &[]
        }),
        Err(Error::State)
    );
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
            after: &[],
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
            after: &[0],
        },
    ];
    let work = [
        Work {
            handle: Handle {
                slot: 1,
                generation: 1,
            },
            request: 2,
            position: 0,
            token: 8,
            count: 1,
        },
        Work {
            handle: Handle {
                slot: 3,
                generation: 1,
            },
            request: 4,
            position: 0,
            token: 9,
            count: 1,
        },
    ];
    let mut step = Step::<2>::new(7, &nodes, &work).unwrap();
    assert!(unsafe { step.retirement() }.is_none());
    let mut a = Queue::default();
    let mut b = Queue::default();
    step.post_ready(&mut [&mut a, &mut b]).unwrap();
    step.complete(0, a.poll().unwrap().unwrap()).unwrap();
    step.post_ready(&mut [&mut a, &mut b]).unwrap();
    step.complete(1, b.poll().unwrap().unwrap()).unwrap();
    let Some(Ok(done)) = (unsafe { step.retirement() }) else {
        panic!("the owner collected both node fences");
    };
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
        Channel::inherit_fenced(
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
        )
        .unwrap()
    };
    // The device is idle while the model's worker acknowledges its stop.
    struct Port {
        channel: Option<Channel<'static>>,
        worker_stopped: std::rc::Rc<core::cell::Cell<bool>>,
    }
    impl<'a> crate::model::runtime::Runtime<'a> for Port {
        fn activation_id(&self) -> u64 {
            1
        }
        fn load(&mut self, _: &crate::Image) -> Result<()> {
            Ok(())
        }
        fn retain_binding(&mut self, _: u64) {}
        fn queue_id(&self) -> u32 {
            3
        }
        fn device_mut(&mut self) -> &mut crate::gpu::execution::GpuDevice<'a, 'a> {
            panic!("no device work in this fixture")
        }
        fn validate_image(&self, _: &crate::Image) -> Result<()> {
            Ok(())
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
        ) -> Result<usize> {
            Err(Error::State)
        }
        fn retire(
            &mut self,
            _: crate::model::program::RetiredStep<'_>,
            _: &mut [u32],
        ) -> Result<()> {
            Err(Error::State)
        }
        unsafe fn restore(
            &self,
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
        .unwrap()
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

mod continuation {
    use super::*;
    use crate::{
        gpu::{
            channel::{Aliases, Channel, Pending},
            execution::{Flight, GpuDevice},
        },
        model::{program::RetiredStep, Binding, RoundStage, Runtime},
        resources::table::Table,
    };
    use core::cell::Cell;
    extern crate std;
    use std::boxed::Box;

    #[derive(Default)]
    struct Counts {
        held: Cell<bool>,
        ready: Cell<bool>,
        pending: Cell<bool>,
        fail_route: Cell<bool>,
        fail_continue: Cell<bool>,
        oversized: Cell<bool>,
        rounds: Cell<usize>,
        normalized: Cell<u32>,
        posts: Cell<usize>,
        advances: Cell<usize>,
        retired: Cell<usize>,
        published: Cell<bool>,
        status: Cell<Option<Status>>,
        services: Cell<usize>,
        serviced_sources: Cell<usize>,
        prepared_programs: Cell<usize>,
        service_emit: Cell<bool>,
        service_emitted: Cell<bool>,
        fail_service: Cell<bool>,
        fail_retire: Cell<bool>,
        wrong_step: Cell<bool>,
    }
    struct Cpu {
        ticket: Option<Ticket>,
        counts: &'static Counts,
    }
    impl Device for Cpu {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            if self.ticket.is_some() {
                return Ok(Posted::Busy);
            }
            if self.counts.rounds.get() != 0 {
                assert_eq!(
                    ticket.op as usize,
                    self.counts.posts.get(),
                    "descriptor reuse keeps cumulative tickets"
                );
            }
            self.counts.posts.set(self.counts.posts.get() + 1);
            self.ticket = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            if !self.counts.ready.get() {
                return Ok(None);
            }
            Ok(self.ticket.take().map(|ticket| Completion {
                ticket,
                result: if self.counts.fail_route.get() {
                    Err(Error::Engine)
                } else {
                    Ok(())
                },
                busy_ns: 0,
            }))
        }
    }
    struct Port {
        device: GpuDevice<'static, 'static>,
        cpu: Cpu,
        dynamic: bool,
        serial: u64,
        idle: bool,
        retained: Option<RetainedFixture>,
        planned_round: Option<crate::engine::policy::StepRound>,
    }

    struct RetainedFixture {
        activation: u64,
        entries: &'static [Option<crate::model::program::InstalledProgram<'static>>],
        slots: &'static crate::model::program::BindingSlots<'static>,
        key: crate::model::program::BindingKey<'static>,
        reference: crate::model::program::ProgramRef,
        storage: Option<crate::gpu::program::Storage<'static>>,
        mappings: &'static [&'static crate::gpu::page_tables::Mapping],
    }

    fn retained_fixture(activation: u64) -> RetainedFixture {
        use crate::{
            gpu::{
                entry::{DriverWindows, Prepared},
                launch::{ConstantBank, LocalStorage},
                program::{ProgramTemplate, RelocationSlot, Sequence, Storage, TemplateStorage},
            },
            memory::{state::transfer::MappedRange, Tier},
            model::{
                graph::{ShapeClassId, TemplateKey},
                program::{
                    install, test_support::Owner, BindingDomain, BindingKey, BindingSlots,
                    SlotStorage,
                },
            },
        };
        use core::{cell::UnsafeCell, mem::MaybeUninit};

        let owner = Box::leak(Box::new(Owner::new()));
        let mapping: &'static crate::gpu::page_tables::Mapping =
            Box::leak(Box::new(owner.map_in(Tier::Ram, 0x500000000, 32768)));
        let range = |offset, size| MappedRange::new(mapping, offset, size).unwrap();
        let area = SlotStorage {
            rows: range(0, 4096),
            descriptor_source: Some(range(4096, 4096)),
            descriptors: range(8192, 4096),
            push: range(12288, 4096),
            readback: range(16384, 4),
            signal: range(16388, 4),
            extra: Some(range(16392, 8)),
        };
        let slots = Box::leak(Box::new(BindingSlots::new(activation, area, None).unwrap()));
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
        let mut constants = [ConstantBank::default(); 8];
        constants[0] = ConstantBank {
            address: 64,
            bytes: 0x390,
        };
        let ready = Prepared {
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
        let mut descriptors = [0; 4096];
        let mut words = [0; 256];
        let mut trace = [MaybeUninit::uninit(); 16];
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
        recorder
            .kernel(&ready, &[0; 0x390], &[0; 16], [1; 3], [256, 1, 1], 0, None)
            .unwrap();
        let recorded = recorder.finish_template().unwrap();
        let key = TemplateKey {
            image: mapping.object(),
            graph_version: 1,
            shape: ShapeClassId(1),
            pass: None,
            vocabulary_abi: 1,
        };
        let version = mapping.object();
        let binding = BindingKey {
            domain: BindingDomain::new(activation, version, version, version, version).unwrap(),
            operands: [None; 3],
        };
        let template = ProgramTemplate::retain(
            key,
            &recorded,
            &[],
            TemplateStorage {
                descriptors: Box::leak(Box::new([0; 4096])),
                push_words: Box::leak(Box::new([0; 256])),
                relocations: RelocationSlot::initialize(Box::leak(Box::new(
                    [MaybeUninit::uninit(); 16],
                ))),
            },
        )
        .ok()
        .unwrap();
        let entries = Box::leak(Box::new([None]));
        let reference = unsafe { install(entries, key, template, binding, area, &[]) }
            .ok()
            .unwrap();
        RetainedFixture {
            activation,
            entries,
            slots,
            key: binding,
            reference,
            storage: Some(Storage {
                timing: None,
                descriptors: area.descriptors,
                descriptor_source: area.descriptor_source,
                descriptor_bytes: Box::leak(Box::new([0; 4096])),
                push: area.push,
                push_words: Box::leak(Box::new([0; 256])),
                signal: area.signal,
                signal_cpu: Box::leak(Box::new(UnsafeCell::new(0))),
                value: 91,
                windows,
                local,
                initialize_context: false,
            }),
            mappings: Box::leak(Box::new([mapping])),
        }
    }

    fn node(after: &'static [u16]) -> Node<'static> {
        Node {
            device: 1,
            op: Op::Cpu {
                kernel: 1,
                args: 0,
                rows: Rows { first: 0, count: 1 },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after,
        }
    }
    impl Runtime<'static> for Port {
        fn activation_id(&self) -> u64 {
            self.retained.as_ref().map_or(1, |frame| frame.activation)
        }
        fn load(&mut self, _: &crate::Image) -> Result<()> {
            Ok(())
        }
        fn retain_binding(&mut self, _: u64) {}
        fn queue_id(&self) -> u32 {
            7
        }
        fn device_mut(&mut self) -> &mut GpuDevice<'static, 'static> {
            &mut self.device
        }
        fn devices_mut(&mut self) -> (&mut GpuDevice<'static, 'static>, Option<&mut dyn Device>) {
            (&mut self.device, Some(&mut self.cpu))
        }
        fn validate_image(&self, _: &crate::Image) -> Result<()> {
            Ok(())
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
        fn plan_round(&mut self, round: crate::engine::policy::StepRound) {
            self.planned_round = Some(round);
        }
        fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
            if self.planned_round == Some(crate::engine::policy::StepRound::Prefill) {
                for row in batch {
                    row.count = 1;
                }
                return Ok(());
            }
            let cap = self.cpu.counts.normalized.get();
            if cap != 0 {
                for work in batch {
                    work.count = work.count.min(quantum).min(cap);
                }
            }
            Ok(())
        }
        fn mixed(&self) -> bool {
            false
        }
        fn program_slots(&self) -> Option<&'static crate::model::program::BindingSlots<'static>> {
            self.retained.as_ref().map(|frame| frame.slots)
        }

        fn prepare_program_step(
            &mut self,
            _: Phase,
            batch: &'static [Work],
            id: StepId,
            plan: (
                crate::engine::policy::batch::PendingStep<'_>,
                SlotLease<'static, 'static>,
            ),
            _checkout_worker_copy: &mut dyn FnMut() -> Option<crate::gpu::copy::Lease<'static>>,
        ) -> Result<PreparedProgramStep<'static>> {
            use crate::model::program::bind;
            self.cpu
                .counts
                .prepared_programs
                .set(self.cpu.counts.prepared_programs.get() + 1);
            let frame = self.retained.as_mut().ok_or(Error::State)?;
            let (_, slot) = plan;
            assert_eq!(slot.identity().owner(), frame.activation);
            let scratch_range = slot.storage().extra.ok_or(Error::State)?;
            let storage = frame.storage.take().ok_or(Error::State)?;
            let bound = unsafe {
                bind(
                    frame.entries,
                    frame.reference,
                    frame.key,
                    slot,
                    storage,
                    &[],
                    &[],
                )
            }?;
            self.device
                .prepare(unsafe { bound.submission(frame.mappings) }?)?;
            let key = bound.key();
            let nodes = alloc::boxed::Box::leak(alloc::boxed::Box::new([Node {
                device: 0,
                op: Op::Gpu {
                    program: key.program,
                    segment: key.segment,
                    bindings: key.bindings,
                },
                after: &[],
            }]));
            let scratch =
                alloc::boxed::Box::leak(alloc::boxed::Box::new([core::cell::UnsafeCell::new(0)]));
            let id = if self.cpu.counts.wrong_step.get() {
                StepId::reserve_after(id.get())?
            } else {
                id
            };
            self.serial = id.get();
            self.idle = false;
            self.cpu.counts.held.set(true);
            unsafe {
                bound.prepare_step(
                    id,
                    nodes,
                    (scratch_range, scratch),
                    batch,
                    &[Some(&self.device)],
                    (),
                    None,
                )
            }
            .map_err(|(error, ..)| error)
        }
        fn prepare(
            &mut self,
            _: Phase,
            _: &'static [Work],
            serial: u64,
            nodes: &mut [Node<'static>],
        ) -> Result<usize> {
            self.serial = serial;
            self.idle = false;
            if self.cpu.counts.held.get() {
                return Ok(0);
            }
            nodes[0] = node(&[]);
            Ok(1)
        }
        fn round_open(&self) -> bool {
            self.dynamic
        }
        fn service(
            &mut self,
            step: &dyn crate::model::runtime::RoundStep,
            nodes: &mut [Node<'static>],
        ) -> Result<usize> {
            assert_eq!(step.step_id(), self.serial);
            let counts = self.cpu.counts;
            counts.services.set(counts.services.get() + 1);
            if counts.fail_service.get() {
                return Err(Error::Engine);
            }
            if matches!(step.status(), Status::Ready | Status::Running) {
                let fenced = step
                    .node_range()
                    .filter(|&i| {
                        step.completed_node(i as u16).is_ok_and(|node| {
                            node.device == 1 && matches!(node.op, Op::Cpu { kernel: 1, .. })
                        })
                    })
                    .count();
                counts.serviced_sources.set(fenced);
                if counts.service_emit.get()
                    && !counts.service_emitted.get()
                    && fenced != 0
                    && !nodes.is_empty()
                {
                    nodes[0] = node(&[]);
                    counts.service_emitted.set(true);
                    return Ok(1);
                }
            }
            Ok(0)
        }
        fn continue_round(
            &mut self,
            serial: u64,
            completed: usize,
            nodes: &mut [Node<'static>],
        ) -> Result<RoundStage> {
            assert_eq!(serial, self.serial, "one round keeps its Step identity");
            if self.cpu.counts.rounds.get() == 0 {
                assert_eq!(
                    completed,
                    if self.cpu.counts.service_emitted.get() {
                        2
                    } else {
                        1
                    },
                    "the route node fenced before continuation"
                );
            } else {
                assert!(completed > 0 && completed < self.cpu.counts.rounds.get());
            }
            assert!(self.cpu.ticket.is_none());
            assert_eq!(self.device.in_flight(), 0);
            let c = self.cpu.counts;
            c.advances.set(c.advances.get() + 1);
            if c.pending.get() {
                return Ok(RoundStage::PENDING);
            }
            if c.fail_continue.get() {
                return Err(Error::Invalid);
            }
            nodes[0] = node(&[0]);
            Ok(RoundStage {
                nodes: if c.oversized.get() {
                    ROUND_NODES + 1
                } else {
                    1
                },
                sealed: c.rounds.get() == 0 || completed + 1 == c.rounds.get(),
            })
        }
        fn retire(&mut self, proof: RetiredStep<'_>, output: &mut [u32]) -> Result<()> {
            let (id, status) = match proof {
                Ok(done) => (done.id(), Status::Complete),
                Err(drained) => (drained.id(), drained.status()),
            };
            let publish = status == Status::Complete;
            assert_eq!(id, self.serial);
            if self.retained.is_some() {
                if self.cpu.counts.fail_retire.get() {
                    return Err(Error::Engine);
                }
                self.device.clear_prepared()?;
            }
            assert!(
                self.cpu.ticket.is_none(),
                "accepted readers drain even on cancel/failure"
            );
            self.idle = true;
            let c = self.cpu.counts;
            if c.held.get() && publish {
                output.fill(42);
            }
            c.retired.set(c.retired.get() + 1);
            c.published.set(publish);
            c.status.set(Some(status));
            // Continuation errors must also reach the owner if abort itself
            // succeeds, rather than being swallowed by retire's Ok.
            if self.retained.is_some() && !publish {
                return Err(Error::State);
            }
            Ok(())
        }
        unsafe fn restore(
            &self,
            _: Work,
            _: &crate::memory::Version,
            _: &crate::model::program::CompletedStep<'_>,
        ) -> Result<()> {
            Err(Error::State)
        }
        fn version(&self, _: Work) -> Result<crate::memory::Version> {
            Err(Error::State)
        }
        fn detach(&mut self) -> Result<Channel<'static>> {
            Err(Error::State)
        }
        fn is_idle(&self) -> bool {
            self.idle
        }
    }
    fn work() -> Work {
        Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 3,
            count: 1,
        }
    }
    fn fixture(dynamic: bool) -> (Gpu<'static>, &'static Counts) {
        fixture_with_retained(dynamic, None)
    }

    fn fixture_with_retained(
        dynamic: bool,
        retained: Option<RetainedFixture>,
    ) -> (Gpu<'static>, &'static Counts) {
        struct Registers {
            fifo: [u64; 8],
            userd: [u32; 36],
            bell: [u32; 37],
            pending: [Pending; 7],
        }
        let r = Box::leak(Box::new(Registers {
            fifo: [0; 8],
            userd: [0; 36],
            bell: [0; 37],
            pending: [Pending::FREE; 7],
        }));
        let channel = unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: r.fifo.as_mut_ptr(),
                    entries: 8,
                    userd: r.userd.as_mut_ptr(),
                    userd_bytes: 144,
                    doorbell: r.bell.as_mut_ptr(),
                    doorbell_bytes: 148,
                    token: 7,
                },
                Table::from_raw_parts(r.pending.as_mut_ptr(), 7),
            )
        }
        .unwrap();
        let flights = Box::leak(Box::new([Flight::FREE; 7]));
        let device = GpuDevice::new(channel, &[], flights).ok().unwrap();
        let counts: &'static Counts = Box::leak(Box::new(Counts::default()));
        let port = Box::leak(Box::new(Port {
            device,
            cpu: Cpu {
                ticket: None,
                counts,
            },
            dynamic,
            serial: 0,
            idle: true,
            retained,
            planned_round: None,
        }));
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
                max_batch: 1,
                prefill_quantum: 16,
            },
        );
        let mut gpu = Gpu::new();
        gpu.native = Some(
            Binding::after_retention(port)
                .unwrap()
                .load(&image)
                .ok()
                .unwrap(),
        );
        let batch = Box::leak(Box::new([work()]));
        unsafe { gpu.bind_batch_storage(batch.as_mut_ptr(), 1) };
        (gpu, counts)
    }

    #[test]
    fn program_fact_storage_reuses_the_full_request_and_pass_capacity() {
        let (mut gpu, _) = fixture(false);
        let mut batch = [work(); 4];
        unsafe { gpu.bind_batch_storage(batch.as_mut_ptr(), batch.len()) };
        gpu.resize_program_facts(3).unwrap();
        assert_eq!(
            (gpu.program_demands.len(), gpu.program_limits.len()),
            (12, 3)
        );
        let demands = gpu.program_demands.as_ptr();
        let limits = gpu.program_limits.as_ptr();
        gpu.resize_program_facts(1).unwrap();
        assert_eq!(
            (gpu.program_demands.len(), gpu.program_limits.len()),
            (4, 1)
        );
        gpu.resize_program_facts(3).unwrap();
        assert_eq!(gpu.program_demands.as_ptr(), demands);
        assert_eq!(gpu.program_limits.as_ptr(), limits);
    }

    fn plan_retained(
        gpu: &mut Gpu<'_>,
        phase: Phase,
        row: Work,
        activation: u64,
    ) -> Result<PlannerEpoch> {
        use crate::engine::policy::{
            batch::{PassDemand, PassLimit, ReadyPhase, ReadyRequest},
            StepRound,
        };

        let mut version = crate::memory::Version::default();
        assert_eq!(unsafe { crate::memory::initialize(&mut version) }, 0);
        let mut request = ReadyRequest {
            phase: if phase == Phase::Prefill {
                ReadyPhase::Prefill
            } else {
                ReadyPhase::Decode
            },
            remaining_prompt: 2,
            remaining_output: 2,
            ready_tokens: 1,
            committed_version: version,
            ..Default::default()
        };
        request.key.request = row.request;
        request.key.slot = row.handle.slot;
        request.key.generation = row.handle.generation;
        let key = request.key;
        let requests = [request];
        let demands = [PassDemand {
            request: key,
            target_rows: 1,
            target_query_work: 1,
            ..Default::default()
        }];
        let ready = ReadySnapshot {
            epoch: PlannerEpoch {
                instance: 11,
                activation_generation: activation,
                ..Default::default()
            },
            ready_requests: &requests,
            pass_demands: &demands,
        };
        let budget = TokenBudget {
            round: if phase == Phase::Prefill {
                StepRound::Prefill
            } else {
                StepRound::Slots
            },
            useful_tokens: 1,
            passes: &[PassLimit {
                physical_rows: 1,
                query_work: 1,
                per_request_rows: 1,
                ..Default::default()
            }],
            prefill_quantum: 1,
            batch_slots: 1,
        };

        let costs = SpecCosts::default();
        gpu.plan_program_batch(&ready, budget, &costs)?;
        Ok(ready.epoch)
    }

    #[test]
    fn frozen_program_plan_releases_its_slot_on_rejection_or_retirement() {
        let program = retained_fixture(7);
        let slots = program.slots;
        let signal = program.storage.as_ref().unwrap().signal_cpu;
        let (mut gpu, _) = fixture_with_retained(false, Some(program));
        let row = Work { count: 2, ..work() };
        let epoch = plan_retained(&mut gpu, Phase::Prefill, row, 7).unwrap();
        assert!(slots.reserve().unwrap().is_none());
        assert_eq!(
            gpu.post_planned_gpu(Phase::Prefill, &[], epoch),
            Err(Error::Invalid)
        );
        assert!(slots.reserve().unwrap().is_some());

        let epoch = plan_retained(&mut gpu, Phase::Prefill, row, 7).unwrap();
        assert!(slots.reserve().unwrap().is_none());
        let stale = PlannerEpoch {
            policy_epoch: 1,
            ..epoch
        };
        assert_eq!(
            gpu.post_planned_gpu(Phase::Prefill, &[row], stale),
            Err(Error::Stale)
        );
        assert!(slots.reserve().unwrap().is_some());

        let epoch = plan_retained(&mut gpu, Phase::Prefill, row, 7).unwrap();
        assert_eq!(
            gpu.post_planned_gpu(Phase::Prefill, &[row], epoch),
            Ok(false)
        );
        assert!(slots.reserve().unwrap().is_none());
        unsafe { signal.get().write_volatile(91) };
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
        assert!(slots.reserve().unwrap().is_some());
    }

    #[test]
    fn a_prepared_program_from_another_step_is_withdrawn_before_post() {
        let program = retained_fixture(7);
        let slots = program.slots;
        let (mut gpu, counts) = fixture_with_retained(false, Some(program));
        let row = work();
        let epoch = plan_retained(&mut gpu, Phase::Decode, row, 7).unwrap();
        counts.wrong_step.set(true);

        assert_eq!(
            gpu.post_planned_gpu(Phase::Decode, &[row], epoch),
            Ok(false)
        );
        assert_eq!(gpu.native.as_mut().unwrap().device_mut().channel().put(), 0);
        assert!(slots.reserve().unwrap().is_none());

        let mut output = [0];
        assert_eq!(gpu.poll_gpu(&mut output), Err(Error::Stale));
        assert_eq!(output, [0]);
        assert_eq!(counts.retired.get(), 1);
        assert!(!counts.published.get());
        assert!(slots.reserve().unwrap().is_some());
    }

    #[test]
    fn retained_gpu_task_keeps_its_slot_through_model_retire_refusal() {
        let program = retained_fixture(7);
        let slots = program.slots;
        let signal = program.storage.as_ref().unwrap().signal_cpu;
        let (mut gpu, counts) = fixture_with_retained(false, Some(program));
        let floor = 4096;
        gpu.serial = floor;
        let epoch = plan_retained(&mut gpu, Phase::Decode, work(), 7).unwrap();
        assert_eq!(
            gpu.post_planned_gpu(Phase::Decode, &[work()], epoch),
            Ok(false)
        );
        assert!(gpu.serial > floor);
        assert!(matches!(gpu.task.as_ref(), Some(ActiveStep::Program(_))));
        assert!(slots.reserve().unwrap().is_none());
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert_eq!(gpu.native.as_mut().unwrap().device_mut().channel().put(), 1);

        unsafe { signal.get().write_volatile(91) };
        counts.fail_retire.set(true);
        assert_eq!(gpu.poll_gpu(&mut [0]), Err(Error::Quarantined));
        assert!(slots.reserve().unwrap().is_none());
        assert_eq!(counts.retired.get(), 0);
        counts.fail_retire.set(false);
        let mut output = [0];
        assert_eq!(gpu.poll_gpu(&mut output), Ok(true));
        assert_eq!(output, [42]);
        assert_eq!(counts.retired.get(), 1);
        assert!(counts.published.get());
        assert!(gpu.task.is_none());
        assert_eq!(gpu.native.as_mut().unwrap().device_mut().channel().put(), 1);
        assert!(slots.reserve().unwrap().is_some());
    }

    #[test]
    fn cancelled_gpu_program_releases_its_slot_after_model_abort() {
        let program = retained_fixture(7);
        let slots = program.slots;
        let signal = program.storage.as_ref().unwrap().signal_cpu;
        let (mut gpu, counts) = fixture_with_retained(false, Some(program));
        let epoch = plan_retained(&mut gpu, Phase::Decode, work(), 7).unwrap();
        assert_eq!(
            gpu.post_planned_gpu(Phase::Decode, &[work()], epoch),
            Ok(false)
        );
        gpu.cancel_step().unwrap();
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert!(slots.reserve().unwrap().is_none());

        unsafe { signal.get().write_volatile(91) };
        let mut output = [0];
        assert_eq!(gpu.poll_gpu(&mut output), Err(Error::State));
        assert_eq!(output, [0]);
        assert_eq!(counts.retired.get(), 1);
        assert_eq!(counts.status.get(), Some(Status::Cancelled));
        assert!(!counts.published.get());
        assert!(gpu.task.is_none());
        assert_eq!(gpu.native.as_mut().unwrap().device_mut().channel().put(), 1);
        assert!(slots.reserve().unwrap().is_some());
    }

    #[test]
    fn already_computed_output_retires_an_empty_step_without_any_device_post() {
        let (mut gpu, c) = fixture(false);
        c.held.set(true);
        let batch = [work()];
        let mut output = [u32::MAX];
        assert_eq!(gpu.post_gpu(Phase::Decode, &batch), Ok(false));
        assert!(gpu.task.as_ref().unwrap().incremental().is_drained());
        assert_eq!(gpu.task.as_ref().unwrap().incremental().batch(), &batch);
        assert_eq!(c.retired.get(), 0);
        assert_eq!(gpu.poll_gpu(&mut output), Ok(true));
        assert_eq!(output, [42]);
        assert_eq!(
            (c.posts.get(), c.advances.get(), c.retired.get()),
            (0, 0, 1)
        );
        assert!(c.published.get());
        assert_eq!(c.status.get(), Some(Status::Complete));
        assert!(gpu.task.is_none());
    }
    #[test]
    fn a_short_prompt_tail_keeps_the_other_requests_quantum() {
        let (mut gpu, counts) = fixture(false);
        let work = [
            Work {
                count: 17,
                ..work()
            },
            Work {
                handle: Handle {
                    slot: 1,
                    generation: 1,
                },
                request: 2,
                count: 65,
                ..work()
            },
        ];
        let batch = Box::leak(Box::new(work));
        unsafe { gpu.bind_batch_storage(batch.as_mut_ptr(), batch.len()) };
        counts.normalized.set(65);
        assert_eq!(gpu.normalized_quantum(&work, 65), Ok(65));
        assert_eq!((batch[0].count, batch[1].count), (17, 65));
        assert_eq!((work[0].count, work[1].count), (17, 65));
    }
    #[test]
    fn normalized_prefix_quantum_keeps_the_sampled_cell_for_the_next_step() {
        use crate::engine::objects::Engine;
        let (mut gpu, counts) = fixture(false);
        gpu.bounds = Some(crate::Envelope {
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
            max_batch: 1,
            prefill_quantum: 8,
        });
        counts.normalized.set(4);
        let mut work = work();
        work.count = 5;
        assert_eq!(Engine::prefill_quantum(&mut gpu, 8, 8, &[work]), Ok(4));
        assert_eq!(work.count, 5, "the scheduler's original Work stays intact");
        assert_eq!(gpu.post_gpu(Phase::Prefill, &[work]), Ok(false));
        assert_eq!(gpu.task.as_ref().unwrap().incremental().batch()[0].count, 4);
        assert_eq!(
            gpu.quantum, 4,
            "Flight and the accepted Step consume the same prefix"
        );
        counts.ready.set(true);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
        assert!(counts.published.get());
    }
    #[test]
    fn owner_keeps_the_step_open_until_route_dependent_work_fences() {
        let (mut gpu, c) = fixture(true);
        assert_eq!(gpu.post_gpu(Phase::Prefill, &[work()]), Ok(false));
        assert_eq!(c.posts.get(), 1);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert_eq!(c.advances.get(), 0, "an in-flight route cannot be consumed");
        c.ready.set(true);
        c.pending.set(true);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert_eq!(c.advances.get(), 1);
        assert_eq!(
            c.retired.get(),
            0,
            "a fenced prefix is not a complete round"
        );
        c.pending.set(false);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert_eq!(c.advances.get(), 2);
        assert_eq!(c.posts.get(), 1, "new work posts on the next pass");
        assert_eq!(gpu.task.as_ref().unwrap().incremental().id(), 1);
        assert_eq!(gpu.task.as_ref().unwrap().incremental().count, 2);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
        assert_eq!(c.posts.get(), 2);
        assert_eq!(c.retired.get(), 1);
        assert!(c.published.get());
        assert_eq!(c.status.get(), Some(Status::Complete));
        assert!(gpu.task.is_none());
    }
    #[test]
    fn owner_services_only_collected_sources_in_its_actual_open_step() {
        let (mut gpu, c) = fixture(true);
        gpu.post_gpu(Phase::Prefill, &[work()]).unwrap();
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert_eq!(c.services.get(), 1);
        assert_eq!(c.serviced_sources.get(), 0);
        c.ready.set(true);
        c.pending.set(true);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert_eq!(
            c.serviced_sources.get(),
            0,
            "service precedes this pass's poll"
        );
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert_eq!(
            c.serviced_sources.get(),
            1,
            "the owner collected the CPU ticket"
        );
        assert_eq!(c.retired.get(), 0);
        gpu.cancel_step().unwrap();
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
        assert_eq!(
            c.services.get(),
            4,
            "cancellation still services accepted I/O"
        );
        assert_eq!(c.status.get(), Some(Status::Cancelled));
        assert!(!c.published.get());
    }
    #[test]
    fn owner_posts_service_work_in_the_same_open_step() {
        let (mut gpu, c) = fixture(true);
        c.service_emit.set(true);
        c.pending.set(true);
        c.ready.set(true);
        gpu.post_gpu(Phase::Prefill, &[work()]).unwrap();
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert!(
            !c.service_emitted.get(),
            "the source is only collected in this pass"
        );
        assert_eq!(c.posts.get(), 1);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
        assert!(c.service_emitted.get());
        assert_eq!(
            c.posts.get(),
            2,
            "service nodes post through the original owner"
        );
        assert_eq!(gpu.task.as_ref().unwrap().incremental().id(), 1);
        assert_eq!(gpu.task.as_ref().unwrap().incremental().count, 2);
        assert_eq!(c.retired.get(), 0);
        gpu.cancel_step().unwrap();
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
        assert_eq!(c.posts.get(), 2);
        assert!(!c.published.get());
    }
    #[test]
    fn service_refusal_keeps_the_original_accepted_reader_quarantined() {
        let (mut gpu, c) = fixture(true);
        gpu.post_gpu(Phase::Prefill, &[work()]).unwrap();
        c.fail_service.set(true);
        assert_eq!(gpu.poll_gpu(&mut [0]), Err(Error::Quarantined));
        let held = gpu.task.as_ref().unwrap().incremental();
        assert_eq!(held.status(), Status::Quarantined);
        assert!(!held.is_drained());
        assert_eq!(held.batch(), &[work()]);
        assert_eq!(c.posts.get(), 1);
        assert_eq!(c.retired.get(), 0);
        assert!(!c.published.get());
    }
    #[test]
    fn owner_runs_more_nodes_than_its_descriptor_capacity_in_one_step() {
        let (mut gpu, c) = fixture(true);
        c.rounds.set(1600);
        c.ready.set(true);
        gpu.post_gpu(Phase::Prefill, &[work()]).unwrap();
        for completed in 1..=1600 {
            assert_eq!(gpu.poll_gpu(&mut [0]), Ok(completed == 1600));
            if completed != 1600 {
                assert_eq!(c.retired.get(), 0);
                assert_eq!(gpu.task.as_ref().unwrap().incremental().id(), 1);
            }
        }
        assert_eq!(c.posts.get(), 1600);
        assert_eq!(c.advances.get(), 1599);
        assert_eq!(c.retired.get(), 1);
        assert_eq!(c.status.get(), Some(Status::Complete));
        assert!(c.published.get());
    }
    #[test]
    fn owner_does_not_continue_a_cancelled_or_failed_prefix() {
        for cancelled in [true, false] {
            let (mut gpu, c) = fixture(true);
            gpu.post_gpu(Phase::Prefill, &[work()]).unwrap();
            if cancelled {
                gpu.cancel_step().unwrap()
            } else {
                c.fail_route.set(true)
            }
            assert_eq!(gpu.poll_gpu(&mut [0]), Ok(false));
            assert_eq!(c.retired.get(), 0);
            c.ready.set(true);
            assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
            assert_eq!(c.advances.get(), 0);
            assert_eq!(c.posts.get(), 1);
            assert_eq!(c.retired.get(), 1);
            assert!(!c.published.get());
            assert_eq!(
                c.status.get(),
                Some(if cancelled {
                    Status::Cancelled
                } else {
                    Status::Failed(Error::Engine)
                })
            );
        }
    }
    #[test]
    fn continuation_failure_aborts_without_posting_and_preserves_its_error() {
        for oversized in [false, true] {
            let (mut gpu, c) = fixture(true);
            gpu.post_gpu(Phase::Prefill, &[work()]).unwrap();
            c.ready.set(true);
            c.oversized.set(oversized);
            c.fail_continue.set(!oversized);
            let error = if oversized {
                Error::Capacity
            } else {
                Error::Invalid
            };
            assert_eq!(gpu.poll_gpu(&mut [0]), Err(error));
            assert_eq!(c.advances.get(), 1);
            assert_eq!(c.posts.get(), 1);
            assert_eq!(c.retired.get(), 1);
            assert_eq!(c.status.get(), Some(Status::Failed(error)));
            assert!(!c.published.get());
            assert!(gpu.task.is_none());
        }
    }
    #[test]
    fn a_static_runtime_keeps_its_existing_sealed_step() {
        let (mut gpu, c) = fixture(false);
        gpu.post_gpu(Phase::Prefill, &[work()]).unwrap();
        c.ready.set(true);
        assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
        assert_eq!(c.posts.get(), 1);
        assert_eq!(c.advances.get(), 0);
        assert_eq!(c.retired.get(), 1);
        assert!(c.published.get());
    }

    #[test]
    #[cfg(feature = "kernel")]
    fn joined_native_acceptance_prepares_the_first_retained_program() {
        std::thread::Builder::new()
            .stack_size(32 << 20)
            .spawn(|| unsafe {
                let counts: &'static Counts = Box::leak(Box::new(Counts::default()));
                let program = retained_fixture(7);
                let signal = program.storage.as_ref().unwrap().signal_cpu;
                let mapping = program.mappings[0];
                let scratch =
                    crate::memory::state::transfer::MappedRange::new(mapping, 0, 4).unwrap();
                // Acceptance receives the same storage the retained compiler binds.
                let mut program = program;
                let storage = program.storage.take().unwrap();
                let maps = program.mappings;
                let frame = core::cell::RefCell::new(Some(program));
                let bind = Box::new(
                    move |activation: &dyn crate::ActivationStep,
                          channel: Channel<'static>,
                          flights: &'static mut [Flight],
                          storage| {
                        let mut program = frame.borrow_mut().take().unwrap();
                        assert_eq!(activation.activation_id(), program.activation);
                        program.storage = Some(storage);
                        let device =
                            GpuDevice::new(channel, &[], flights).map_err(|(error, channel)| {
                                crate::model::BindFailure::Channel(error, channel)
                            })?;
                        let port = Box::leak(Box::new(Port {
                            device,
                            cpu: Cpu {
                                ticket: None,
                                counts,
                            },
                            dynamic: false,
                            serial: 0,
                            idle: true,
                            retained: Some(program),
                            planned_round: None,
                        }));
                        Binding::after_retention(port)
                            .map_err(|_| panic!("actual activation owner was lost"))
                    },
                );
                let mut joined = crate::image::activation::joined_acceptance_tests::accept(
                    bind, storage, maps, scratch,
                );
                assert_eq!(joined.resources.completed_id().unwrap(), 8);
                let facts = joined.resources.ready_facts();
                assert_eq!(facts.activation_generation, 7);
                assert_eq!(facts.grant.unwrap().plan.budget_generation, 8);
                assert!(joined.acceptance.is_prepared());
                let binding = joined.acceptance.take_binding().unwrap();
                let mut gpu = Gpu::new();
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
                        max_batch: 1,
                        prefill_quantum: 16,
                    },
                );
                gpu.native = Some(binding.load(&image).ok().unwrap());
                let batch = Box::leak(Box::new([work()]));
                gpu.bind_batch_storage(batch.as_mut_ptr(), 1);
                let row = work();
                // The old resource serial still fails the unchanged C3 guard.
                assert_eq!(
                    plan_retained(&mut gpu, Phase::Decode, row, 8),
                    Err(Error::Stale)
                );
                assert_eq!(counts.prepared_programs.get(), 0);
                let epoch =
                    plan_retained(&mut gpu, Phase::Decode, row, facts.activation_generation)
                        .unwrap();
                assert_eq!(
                    gpu.post_planned_gpu(Phase::Decode, &[row], epoch),
                    Ok(false)
                );
                assert_eq!(
                    counts.prepared_programs.get(),
                    1,
                    "must reach prepare_program_step"
                );
                signal.get().write_volatile(91);
                assert_eq!(gpu.poll_gpu(&mut [0]), Ok(true));
                assert_eq!(counts.retired.get(), 1);
                joined.retire_source();
            })
            .unwrap()
            .join()
            .unwrap();
    }
}

#[test]
fn open_round_reuses_fenced_descriptor_storage_with_distinct_tickets() {
    let predecessors: &'static [[u16; 1]] = alloc::boxed::Box::leak(
        (0usize..1600)
            .map(|i| [i.saturating_sub(1) as u16])
            .collect::<alloc::vec::Vec<_>>()
            .into_boxed_slice(),
    );
    let node = |i: usize| Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: i as u32,
            bindings: 1,
        },
        after: if i == 0 { &[] } else { &predecessors[i] },
    };
    let mut task = Step::<2>::open(751, &[]).unwrap();
    task.append(node(0)).unwrap();
    let mut queue = Queue::default();
    let mut first_completion = None;
    for i in 0..1600 {
        if i != 0 {
            task.continue_round(|id, completed, next| {
                assert_eq!((id, completed), (751, i));
                next[0] = node(i);
                Ok(crate::model::RoundStage {
                    nodes: 1,
                    sealed: i == 1599,
                })
            })
            .unwrap();
        }
        assert_eq!(task.post_ready(&mut [&mut queue]), Ok(1));
        let ticket = queue.ticket.unwrap();
        assert_eq!((ticket.step, ticket.op), (751, i as u16));
        let mut called = false;
        task.continue_round(|_, _, _| {
            called = true;
            Ok(crate::model::RoundStage::COMPLETE)
        })
        .unwrap();
        assert!(!called, "an accepted reader excludes descriptor reuse");
        if i >= 2 {
            assert_eq!(
                task.complete(0, first_completion.unwrap()),
                Err(Error::Stale)
            );
            assert_eq!(task.completed_node(0).err(), Some(Error::Stale));
            assert_eq!(task.flight, 1);
        }
        let completion = queue.poll().unwrap().unwrap();
        if i == 0 {
            first_completion = Some(completion);
        }
        task.complete(0, completion).unwrap();
    }
    assert_eq!(task.status(), Status::Complete);
    assert_eq!(task.first + task.done, 1600);
    assert_eq!(task.drained_node(0).err(), Some(Error::Stale));
    assert!(matches!(
        task.drained_node(1599).unwrap().op,
        Op::Gpu { segment: 1599, .. }
    ));
}

#[test]
fn cancelled_failed_and_quarantined_reused_prefixes_keep_their_readers() {
    let node = Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 1,
        },
        after: &[],
    };
    for mode in 0..3 {
        let mut task = Step::<1>::open(752, &[]).unwrap();
        let mut queue = Queue::default();
        task.append(node).unwrap();
        for index in 0..4 {
            if index != 0 {
                task.continue_round(|_, completed, next| {
                    assert_eq!(completed, index);
                    next[0] = node;
                    Ok(crate::model::RoundStage {
                        nodes: 1,
                        sealed: false,
                    })
                })
                .unwrap();
            }
            task.post_ready(&mut [&mut queue]).unwrap();
            if index != 3 {
                task.complete(0, queue.poll().unwrap().unwrap()).unwrap();
            }
        }
        assert_eq!(task.first, 3);
        if mode == 0 {
            task.cancel();
            assert_eq!(task.status(), Status::Draining);
        }
        if mode == 2 {
            task.quarantine();
            assert_eq!(task.status(), Status::Quarantined);
        }
        let mut called = false;
        task.continue_round(|_, _, _| {
            called = true;
            Ok(crate::model::RoundStage::COMPLETE)
        })
        .unwrap();
        assert!(!called);
        assert!(!task.is_drained());
        let mut completion = queue.poll().unwrap().unwrap();
        assert_eq!(completion.ticket.op, 3);
        if mode == 1 {
            completion.result = Err(Error::Engine);
        }
        task.complete(0, completion).unwrap();
        task.continue_round(|_, _, _| {
            called = true;
            Ok(crate::model::RoundStage::COMPLETE)
        })
        .unwrap();
        assert!(!called);
        assert_eq!(task.first, 3);
        assert_eq!(
            task.status(),
            match mode {
                0 => Status::Cancelled,
                1 => Status::Failed(Error::Engine),
                _ => Status::Quarantined,
            }
        );
        assert_eq!(task.is_drained(), mode != 2);
    }
}
