// SPDX-License-Identifier: MIT
//! Typed production CPU ownership on the boot's existing APs.
//!
//! One owner CPU port aggregates the existing per-AP SPSC rings. Registry
//! entries borrow the same kernel interface through their stop acknowledgement.
use crate::platform::processor::{CPUS, MAX_CPUS};
use crate::{
    engine::{worker::POSTED, CpuDevice, CpuKernels, CpuQueue, Worker},
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    ptr,
    sync::atomic::{AtomicPtr, AtomicU32, Ordering},
};

const NEW: u32 = 0;
const LIVE: u32 = 1;
const STOPPING: u32 = 2;
const STOPPED: u32 = 3;

/// Storage provisioned by the owner and exclusively consumed by one AP.
/// Several Instances may register disjoint rings on that same AP.
/// Queue, registered Experts and their buffers remain borrowed until the AP
/// acknowledges stop. The owner reads only atomic state/link fields.
pub struct Assignment<'queue> {
    context: UnsafeCell<(Worker<'queue, 1>, &'queue mut dyn CpuKernels)>,
    state: AtomicU32,
    // Intrusive membership needs no separate allocation. The owner initializes
    // this link before publishing; only the assigned AP unlinks registrations.
    next: AtomicPtr<Assignment<'static>>,
}
// Safety: only the uniquely registered AP accesses context. Publication and
// stop acknowledgement bound its lifetime; all owner-visible fields are atomic.
unsafe impl Sync for Assignment<'_> {}

static ASSIGNED: [AtomicPtr<Assignment<'static>>; MAX_CPUS] =
    [const { AtomicPtr::new(ptr::null_mut()) }; MAX_CPUS];

impl<'queue> Assignment<'queue> {
    /// Split a ring into the owner port and its borrowed AP kernel body.
    pub fn with_kernels(
        queue: &'queue mut CpuQueue<1>,
        kernels: &'queue mut dyn CpuKernels,
    ) -> Result<(CpuDevice<'queue, 1>, Self)> {
        let (device, worker) = queue.split()?;
        Ok((
            device,
            Self {
                context: UnsafeCell::new((worker, kernels)),
                state: AtomicU32::new(NEW),
                next: AtomicPtr::new(ptr::null_mut()),
            },
        ))
    }
    /// Publish one ring to an online AP. The AP services each registered ring
    /// once per turn, retaining one consumer for each Instance. The caller
    /// then wakes it using the
    /// existing platform rendezvous; descriptor posts need no further wake.
    ///
    /// # Safety
    /// Owner only. Pin this Assignment, queue, table and all borrowed buffers
    /// at their current addresses until stop() acknowledges the request.
    /// No other executor may access this worker/backend. `core` is a
    /// dedicated online AP; the caller must arrange its platform wake after
    /// publication. Never drop a possibly published registration on failure.
    pub unsafe fn publish(&self, core: u32) -> Result<()> {
        let slot = core as usize;
        self.state
            .compare_exchange(NEW, LIVE, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| Error::State)?;
        let pointer = self as *const Self as *mut Assignment<'static>;
        // The serialized owner prepends; the AP may concurrently remove a
        // stopped head. Retry that race without touching any other ring.
        let mut head = ASSIGNED[slot].load(Ordering::Acquire);
        loop {
            self.next.store(head, Ordering::Relaxed);
            match ASSIGNED[slot].compare_exchange_weak(
                head,
                pointer,
                Ordering::Release,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(current) => head = current,
            }
        }
        Ok(())
    }
    /// Ask the AP to relinquish its storage and observe its acknowledgement.
    /// Repeated calls keep the same stop request. An unpublished registration
    /// has no AP reader and can be released immediately.
    ///
    /// # Safety
    /// Owner only, after all accepted queue completions have been consumed.
    /// Post no further Ops or publish this registration again. Retain every
    /// referenced owner until this returns Ok; cancellation is insufficient.
    pub unsafe fn stop(&self) -> Result<()> {
        match self.state.load(Ordering::Acquire) {
            NEW => self.state.store(STOPPED, Ordering::Release),
            LIVE => self.state.store(STOPPING, Ordering::Release),
            _ => {}
        }
        (self.state.load(Ordering::Acquire) == STOPPED).then_some(()).ok_or(Error::State)
    }
}

/// Number of actual online APs, excluding the boot/owner core.
pub fn online_workers() -> usize {
    (CPUS.load(Ordering::Acquire) as usize).saturating_sub(1)
}

/// Service every registered ring, then wait on a descriptor word if all idle.
/// The bounded wait lets other rings, publication, stop and cache/TLB requests
/// be serviced on the next AP turn, even when they do not store to this word.
/// False leaves an unassigned AP on the platform's rendezvous wait.
///
/// # Safety
/// Called only by the actual dedicated AP identified by core, once per turn.
/// Its normal role initialization already enabled the FPU. No reentrant caller
/// may run that core's body. The owner obeys publish/stop retention contracts.
pub unsafe fn poll(core: u32) -> bool {
    let slot = core as usize;
    let mut pointer = ASSIGNED[slot].load(Ordering::Acquire);
    if pointer.is_null() {
        return false;
    }
    let mut previous: *mut Assignment<'static> = ptr::null_mut();
    let mut idle = None;
    let mut active = false;
    while !pointer.is_null() {
        let assignment = &*pointer;
        let next = assignment.next.load(Ordering::Acquire);
        if assignment.state.load(Ordering::Acquire) == STOPPING {
            if previous.is_null() {
                if ASSIGNED[slot]
                    .compare_exchange(pointer, next, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    // A new head arrived. The stopped ring stays retained;
                    // the next AP turn sees its actual predecessor.
                    return true;
                }
            } else {
                // Only this AP edits an already-published next link. A
                // predecessor visited live cannot be freed until this AP
                // acknowledges its stop on a later turn.
                (*previous).next.store(next, Ordering::Release);
            }
            // No discoverable link names this registration. Capture next
            // before acknowledging: the owner may now free this Assignment.
            assignment.state.store(STOPPED, Ordering::Release);
        } else {
            let (worker, kernels) = &mut *assignment.context.get();
            active |= worker.run_one(&mut **kernels);
            let word = &worker.queue.slots[worker.next].state;
            // A Pending kernel still owns a POSTED descriptor and needs another
            // turn; its release word is not a new-descriptor notification.
            active |= word.load(Ordering::Acquire) == POSTED;
            idle = Some(word.as_ptr());
            previous = pointer;
        }
        pointer = next;
    }
    if !active {
        if let Some(word) = idle {
            crate::platform::wait::mos_role_wait_word(word, POSTED, 4096);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{cpu::Expert, Device, Rows};

    #[test]
    fn shared_ap_waits_once_only_when_every_ring_is_idle() {
        use crate::platform::wait::arch;
        use crate::step::{Op, Posted, Producer, Release, Ticket};
        use core::task::Poll;
        struct Kernel(bool);
        impl CpuKernels for Kernel {
            fn run(&mut self, _: u64, _: u64, _: Rows) -> Poll<Result<()>> {
                if core::mem::take(&mut self.0) {
                    Poll::Pending
                } else {
                    Poll::Ready(Ok(()))
                }
            }
        }
        let core = 6;
        let mut qa = CpuQueue::<1>::new();
        let mut qb = CpuQueue::<1>::new();
        let mut ka = Kernel(true);
        let mut kb = Kernel(false);
        let (mut da, a) = Assignment::with_kernels(&mut qa, &mut ka).unwrap();
        let (mut db, b) = Assignment::with_kernels(&mut qb, &mut kb).unwrap();
        unsafe {
            a.publish(core).unwrap();
            b.publish(core).unwrap();
        }
        arch::reset(0, 0);
        assert!(unsafe { poll(core) });
        assert_eq!(arch::snapshot().monitors, 1, "one wait after all rings, not per ring");
        assert_eq!(arch::snapshot().sleeps, 1);
        assert_eq!(
            arch::snapshot().watched,
            unsafe { (&*a.context.get()).0.queue.slots[0].state.as_ptr() }.cast_const(),
            "the wait monitors the descriptor's own atomic publication word"
        );
        let op = Op::Cpu {
            kernel: 7, args: 0, rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE, release: Release::NONE,
        };
        let ticket = Ticket { step: 1, op: 0 };
        assert_eq!(db.post(ticket, &op, &[]), Ok(Posted::Accepted));
        arch::reset(0, 0);
        unsafe { poll(core) };
        assert_eq!(arch::snapshot().monitors, 0, "an idle tail must not hide head work");
        assert_eq!(db.poll().unwrap().unwrap().ticket, ticket);
        assert_eq!(da.post(ticket, &op, &[]), Ok(Posted::Accepted));
        unsafe { poll(core) };
        assert_eq!(arch::snapshot().monitors, 0, "a Pending kernel stays runnable");
        assert!(da.poll().unwrap().is_none());
        unsafe { poll(core) };
        assert_eq!(arch::snapshot().monitors, 0);
        assert_eq!(da.poll().unwrap().unwrap().ticket, ticket);
        unsafe { poll(core) };
        assert_eq!(arch::snapshot().monitors, 1, "drained rings wait again");
        arch::reset(0, 0);
        unsafe {
            let _ = a.stop();
            let _ = b.stop();
            poll(core);
        }
        assert_eq!(arch::snapshot().monitors, 0, "retired storage must never be monitored");
        assert_eq!(unsafe { a.stop() }, Ok(()));
        assert_eq!(unsafe { b.stop() }, Ok(()));
        assert!(!unsafe { poll(core) });
    }

    #[test]
    fn a_published_assignment_holds_its_ring_until_the_stop_is_acknowledged() {
        // `ap_idle` calls `poll` once per turn and reads one bit: remain on
        // the ring, or fall through to the platform's rendezvous wait. An AP
        // with no Assignment must fall through; a published one must stay;
        // the stop is acknowledged by exactly one more true, and the next
        // poll is false again so the idle path resumes.
        let core = 1;
        let mut queue = CpuQueue::<1>::new();
        let mut experts: [Expert<'_>; 0] = [];
        let (mut device, assignment) = Assignment::with_kernels(&mut queue, &mut experts).unwrap();
        assert!(!unsafe { poll(core) }, "no Assignment published yet");
        unsafe { assignment.publish(core).unwrap() };
        assert!(unsafe { poll(core) }, "a live Assignment keeps the AP here");
        assert_eq!(assignment.state.load(Ordering::Acquire), LIVE);
        assert!(device.poll().unwrap().is_none(), "an empty ring runs nothing");
        assert_eq!(unsafe { assignment.stop() }, Err(Error::State));
        assert_eq!(unsafe { assignment.stop() }, Err(Error::State));
        assert!(
            unsafe { poll(core) },
            "the stop is acknowledged by one more poll, not dropped"
        );
        assert!(unsafe { assignment.stop().is_ok() }, "the AP retired its storage");
        assert!(
            !unsafe { poll(core) },
            "a retired Assignment leaves the AP on the idle path"
        );
    }
    #[test]
    fn unpublished_registration_can_retire_and_the_same_queue_can_bind_again() {
        let mut queue = CpuQueue::<1>::new();
        let mut experts: [Expert<'_>; 0] = [];
        for _ in 0..2 {
            let (_device, assignment) = Assignment::with_kernels(&mut queue, &mut experts).unwrap();
            assert_eq!(unsafe { assignment.stop() }, Ok(()));
            assert_eq!(unsafe { assignment.stop() }, Ok(()));
            assert_eq!(unsafe { assignment.publish(5) }, Err(Error::State));
        }
        for _ in 0..2 {
            let (_device, assignment) = Assignment::with_kernels(&mut queue, &mut experts).unwrap();
            unsafe {
                assignment.publish(5).unwrap();
                assert_eq!(assignment.stop(), Err(Error::State));
                poll(5);
                assert_eq!(assignment.stop(), Ok(()));
                assert_eq!(assignment.stop(), Ok(()));
                assert!(!poll(5));
            }
        }
    }
    #[test]
    fn shared_ap_runs_each_instances_ring_and_retires_only_the_stopped_one() {
        use crate::step::{Device, Op, Posted, Producer, Release, Ticket};
        struct Count;
        impl CpuKernels for Count {
            fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
                assert_eq!((kernel, args, rows.first, rows.count), (7, 19, 0, 1));
                core::task::Poll::Ready(Ok(()))
            }
        }
        let core = 2;
        let mut qa = CpuQueue::<1>::new();
        let mut qb = CpuQueue::<1>::new();
        let mut ka = Count;
        let mut kb = Count;
        let (mut da, a) = Assignment::with_kernels(&mut qa, &mut ka).unwrap();
        let (mut db, b) = Assignment::with_kernels(&mut qb, &mut kb).unwrap();
        unsafe { a.publish(core).unwrap() };
        assert_eq!(unsafe { a.publish(core) }, Err(Error::State));
        let second = unsafe { b.publish(core) };
        // The old single pointer refuses b. Retire a before the assertion,
        // so a failed negative control never leaves a dangling global link.
        if second.is_err() {
            unsafe {
                let _ = a.stop();
                poll(core);
            }
        }
        assert_eq!(second, Ok(()), "another Instance already holds this AP");
        let op = Op::Cpu {
            kernel: 7,
            args: 19,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        let ta = Ticket { step: 1, op: 0 };
        let tb = Ticket { step: 2, op: 0 };
        assert_eq!(da.post(ta, &op, &[]), Ok(Posted::Accepted));
        assert_eq!(db.post(tb, &op, &[]), Ok(Posted::Accepted));
        unsafe {
            poll(core);
            poll(core);
        }
        let completion = da.poll().unwrap().unwrap();
        assert_eq!((completion.ticket, completion.result), (ta, Ok(())));
        let completion = db.poll().unwrap().unwrap();
        assert_eq!((completion.ticket, completion.result), (tb, Ok(())), "b runs on the same AP");
        assert!(da.poll().unwrap().is_none());
        assert!(db.poll().unwrap().is_none());
        // a is the interior/tail registration. Its stop cannot remove b.
        unsafe {
            let _ = a.stop();
            poll(core);
        }
        assert!(unsafe { a.stop().is_ok() });
        assert_eq!(b.state.load(Ordering::Acquire), LIVE);
        assert_eq!(db.post(tb, &op, &[]), Ok(Posted::Accepted));
        unsafe {
            poll(core);
        }
        let completion = db.poll().unwrap().unwrap();
        assert_eq!((completion.ticket, completion.result), (tb, Ok(())));
        assert!(db.poll().unwrap().is_none());
        unsafe {
            let _ = b.stop();
            poll(core);
        }
        assert!(unsafe { b.stop().is_ok() });
        assert!(!unsafe { poll(core) });
    }

    #[test]
    fn shared_ap_acknowledges_head_and_middle_before_their_owners_are_dropped() {
        let core = 3;
        let mut qa = CpuQueue::<1>::new();
        let mut qb = CpuQueue::<1>::new();
        let mut qc = CpuQueue::<1>::new();
        let mut ea: [Expert<'_>; 0] = [];
        let mut eb: [Expert<'_>; 0] = [];
        let mut ec: [Expert<'_>; 0] = [];
        let (_, a) = Assignment::with_kernels(&mut qa, &mut ea).unwrap();
        let (_, b) = Assignment::with_kernels(&mut qb, &mut eb).unwrap();
        let (_, c) = Assignment::with_kernels(&mut qc, &mut ec).unwrap();
        unsafe {
            a.publish(core).unwrap();
            b.publish(core).unwrap();
            c.publish(core).unwrap();
        }
        unsafe {
            let _ = b.stop();
            poll(core);
        }
        assert!(unsafe { b.stop().is_ok() });
        drop(b);
        unsafe {
            let _ = c.stop();
            poll(core);
        }
        assert!(unsafe { c.stop().is_ok() });
        drop(c);
        assert_eq!(a.state.load(Ordering::Acquire), LIVE);
        assert!(unsafe { poll(core) });
        unsafe {
            let _ = a.stop();
            poll(core);
        }
        assert!(unsafe { a.stop().is_ok() });
        assert!(!unsafe { poll(core) });
    }

    #[test]
    fn shared_ap_publication_can_race_its_consumers_retirement() {
        extern crate std;
        use core::sync::atomic::AtomicBool;
        let core = 4;
        let mut base_queue = CpuQueue::<1>::new();
        let mut base_experts: [Expert<'_>; 0] = [];
        let (_, base) = Assignment::with_kernels(&mut base_queue, &mut base_experts).unwrap();
        unsafe {
            base.publish(core).unwrap();
        }
        let finished = AtomicBool::new(false);
        let mut admitted = 0;
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                while !finished.load(Ordering::Acquire) {
                    unsafe {
                        poll(core);
                    }
                }
            });
            for _ in 0..256 {
                let mut queue = CpuQueue::<1>::new();
                let mut experts: [Expert<'_>; 0] = [];
                let (_, registration) = Assignment::with_kernels(&mut queue, &mut experts).unwrap();
                if unsafe { registration.publish(core) }.is_err() {
                    break;
                }
                admitted += 1;
                unsafe {
                    let _ = registration.stop();
                }
                while !unsafe { registration.stop().is_ok() } {
                    std::thread::yield_now();
                }
                // This owner and its queue leave scope while the AP keeps
                // polling base. No published link may still name them.
            }
            finished.store(true, Ordering::Release);
            worker.join().unwrap();
        });
        unsafe {
            let _ = base.stop();
            poll(core);
        }
        assert!(unsafe { base.stop().is_ok() });
        assert!(!unsafe { poll(core) });
        assert_eq!(admitted, 256);
    }
}
