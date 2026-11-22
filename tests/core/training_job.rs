use modelos_core::engine::{Completion, Device, Node, Op, Posted, Status, Ticket};
use modelos_core::memory::{Error as MemoryError, Kind, ObjectMemory, Range, Tier};
use modelos_core::training::{Error, Job, Parameter};

fn fixture() -> (ObjectMemory<16, 16>, [Parameter; 1]) {
    let mut memory = ObjectMemory::new(91);
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 0x1000,
                bytes: 0x10000,
            },
        )
        .unwrap();
    let mut allocate = || memory.allocate(Kind::Tensor, Tier::Ram, 1024, 64).unwrap();
    let parameter = Parameter {
        weight: allocate(),
        first_moment: allocate(),
        second_moment: allocate(),
    };
    (memory, [parameter])
}
struct Queue(Vec<Ticket>);
impl Device for Queue {
    fn post(
        &mut self,
        ticket: Ticket,
        _: &Op<'_>,
        batch: &[modelos_core::Work],
    ) -> modelos_core::Result<Posted> {
        assert!(batch.is_empty());
        self.0.push(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> modelos_core::Result<Option<Completion>> {
        Ok(None)
    }
}
fn gpu(after: &[u16]) -> Node<'_> {
    Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 1,
        },
        after,
    }
}

#[test]
fn gradient_lives_until_forward_backward_optimizer_fences() {
    let (mut memory, parameters) = fixture();
    let persistent = memory.stats(Tier::Ram).allocated_bytes;
    let mut job = Job::bind(&memory, parameters).unwrap();
    let mut round = job
        .begin::<3, 16, 16>(&mut memory, 10, Tier::Ram, 64)
        .unwrap();
    let gradient = round.gradient(0).unwrap();
    assert_eq!(memory.get(gradient).unwrap().kind, Kind::Gradient);
    round.append(gpu(&[])).unwrap();
    round.append(gpu(&[0])).unwrap();
    round.append(gpu(&[1])).unwrap();
    round.seal().unwrap();
    let mut queue = Queue(Vec::new());
    for operation in 0..3 {
        assert_eq!(round.post_ready(&mut [&mut queue]).unwrap(), 1);
        assert_eq!(memory.free(gradient), Err(MemoryError::Busy));
        assert_eq!(memory.free(parameters[0].weight), Err(MemoryError::Busy));
        assert_eq!(
            round.finish(&mut memory),
            Err(Error::Memory(MemoryError::Busy))
        );
        let ticket = queue.0.pop().unwrap();
        assert_eq!(ticket.op, operation);
        round
            .complete(
                0,
                Completion {
                    busy_ns: 0,
                    ticket,
                    result: Ok(()),
                },
            )
            .unwrap();
    }
    assert_eq!(round.finish(&mut memory).unwrap(), Status::Complete);
    assert_eq!(job.fenced_updates(), 1);
    assert_eq!(memory.get(gradient), Err(MemoryError::Stale));
    assert_eq!(memory.stats(Tier::Ram).allocated_bytes, persistent);
    assert!(job
        .begin::<3, 16, 16>(&mut memory, 10, Tier::Ram, 64)
        .is_err());
}
#[test]
fn cancellation_drains_and_quarantine_never_reclaims() {
    for uncertain in [false, true] {
        let (mut memory, parameters) = fixture();
        let mut job = Job::bind(&memory, parameters).unwrap();
        let mut round = job
            .begin::<1, 16, 16>(&mut memory, 12, Tier::Ram, 64)
            .unwrap();
        let gradient = round.gradient(0).unwrap();
        round.append(gpu(&[])).unwrap();
        round.seal().unwrap();
        let mut queue = Queue(Vec::new());
        round.post_ready(&mut [&mut queue]).unwrap();
        round.cancel();
        assert_eq!(
            round.finish(&mut memory),
            Err(Error::Memory(MemoryError::Busy))
        );
        if uncertain {
            round.quarantine();
            assert_eq!(memory.free(gradient), Err(MemoryError::Busy));
            assert!(job
                .begin::<1, 16, 16>(&mut memory, 13, Tier::Ram, 64)
                .is_err());
        } else {
            round
                .complete(
                    0,
                    Completion {
                        busy_ns: 0,
                        ticket: queue.0[0],
                        result: Err(modelos_core::Error::Engine),
                    },
                )
                .unwrap();
            assert_eq!(
                round.finish(&mut memory).unwrap(),
                Status::Failed(modelos_core::Error::Engine)
            );
            assert!(job.failed());
            assert_eq!(memory.get(gradient), Err(MemoryError::Stale));
            assert!(job
                .begin::<1, 16, 16>(&mut memory, 13, Tier::Ram, 64)
                .is_err());
        }
    }
}
#[test]
fn failed_admission_rolls_back_and_foreign_finish_keeps_lease() {
    let (mut memory, parameters) = fixture();
    let mut job = Job::bind(&memory, parameters).unwrap();
    let before = memory.stats(Tier::Ram).allocated_bytes;
    assert!(job
        .begin::<1, 16, 16>(&mut memory, 20, Tier::Vram, 64)
        .is_err());
    assert_eq!(memory.stats(Tier::Ram).allocated_bytes, before);
    let mut round = job
        .begin::<1, 16, 16>(&mut memory, 20, Tier::Ram, 64)
        .unwrap();
    let gradient = round.gradient(0).unwrap();
    round.seal().unwrap();
    let mut foreign = ObjectMemory::<16, 16>::new(92);
    assert_eq!(
        round.finish(&mut foreign),
        Err(Error::Memory(MemoryError::Stale))
    );
    assert_eq!(memory.free(gradient), Err(MemoryError::Busy));
    round.finish(&mut memory).unwrap();
    memory.free(parameters[0].weight).unwrap();
}

/// A device that accepts a post and hands back its completion on the next
/// poll, so one `owner_loop::turn` can post and the next can drain.
struct Latch(Vec<Ticket>, Option<Ticket>);
impl Device for Latch {
    fn post(
        &mut self,
        ticket: Ticket,
        _: &Op<'_>,
        batch: &[modelos_core::Work],
    ) -> modelos_core::Result<Posted> {
        assert!(batch.is_empty());
        self.0.push(ticket);
        // Accepted, and fenced as soon as the owner next polled this device.
        self.1 = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> modelos_core::Result<Option<Completion>> {
        Ok(self.1.take().map(|ticket| Completion {
            busy_ns: 7,
            ticket,
            result: Ok(()),
        }))
    }
}

#[test]
fn the_owner_loop_posts_and_drains_a_training_round() {
    use modelos_core::engine::owner_loop::{self, Instance as _};
    use modelos_core::training::Training;
    let (mut memory, parameters) = fixture();
    let mut job = Job::bind(&memory, parameters).unwrap();
    let mut device = Latch(Vec::new(), None);
    {
        let mut devices: [&mut dyn Device; 1] = [&mut device];
        {
            let mut training = Training::<1, 4, 16, 16>::new(&mut job, &mut memory, &mut devices);
            training.begin(40).unwrap();
            training.round().unwrap().append(gpu(&[])).unwrap();
            // The Round is open, so the loop sees one ready unit and posts it.
            let mut events = [None; 4];
            let posted = owner_loop::turn(&mut training, &mut events, 0).unwrap();
            assert_eq!(
                posted,
                owner_loop::Turn {
                    polled: 0,
                    posted: 1
                }
            );
            // The device has not completed yet: the Step is still in flight.
            assert!(training.in_flight());
            let polled = owner_loop::turn(&mut training, &mut events, 1).unwrap();
            assert_eq!(
                polled.posted, 0,
                "a Step with a fence outstanding blocks the next"
            );
            assert!(!training.in_flight(), "the completion drained the Step");
            assert_eq!(training.finish().unwrap(), Status::Complete);
            assert_eq!(training.fenced_updates(), 1);
        }
    }
    let gradient_was_freed = memory.stats(Tier::Ram).allocated_bytes;
    assert_eq!(
        gradient_was_freed,
        3 * 1024,
        "only the parameter objects remain"
    );
    assert!(!job.active());
}
