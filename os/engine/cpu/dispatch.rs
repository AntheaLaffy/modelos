// SPDX-License-Identifier: MIT
//! Typed production CPU ownership on the boot's existing APs.
//!
//! One owner CPU port aggregates the existing per-AP SPSC rings. Registry
//! entries name only this concrete production backend, never arbitrary code.
use super::{Expert, ProductionKernels};
use crate::platform::processor::{CPUS, MAX_CPUS};
use crate::{
    engine::Rows,
    engine::{CpuDevice, CpuKernels, CpuQueue, Worker},
    memory::{Location, Object},
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    ptr,
    sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering},
};

const NEW: u32 = 0;
const LIVE: u32 = 1;
const STOPPING: u32 = 2;
const STOPPED: u32 = 3;

struct Context<'queue, 'buffers> {
    worker: Worker<'queue, 1>,
    kernels: Backend<'queue, 'buffers>,
}
/// What an AP's ring runs: the production Expert kernels over a registered
/// table, or a model's own CPU kernels in storage the owner retains exactly as
/// it retains the queue (Flash's per-layer walk).
enum Backend<'queue, 'buffers> {
    Production(ProductionKernels<'queue, 'buffers>),
    Model(&'queue mut dyn CpuKernels),
}
impl CpuKernels for Backend<'_, '_> {
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        match self {
            Self::Production(kernels) => kernels.run(kernel, args, rows),
            Self::Model(kernels) => kernels.run(kernel, args, rows),
        }
    }
    fn move_object(&mut self, object: Object, destination: Location) -> Result<()> {
        match self {
            Self::Production(kernels) => kernels.move_object(object, destination),
            Self::Model(kernels) => kernels.move_object(object, destination),
        }
    }
}

/// Storage provisioned by the owner and exclusively consumed by one AP.
/// Several Instances may register disjoint rings on that same AP.
/// Queue, registered Experts and their buffers remain borrowed until the AP
/// acknowledges stop. The owner reads only atomic state/receipt fields.
pub struct Assignment<'queue, 'buffers> {
    context: UnsafeCell<Context<'queue, 'buffers>>,
    state: AtomicU32,
    observed_core: AtomicU32,
    completed: AtomicUsize,
    // Intrusive membership needs no separate allocation. The owner initializes
    // this link before publishing; only the assigned AP unlinks registrations.
    next: AtomicPtr<Assignment<'static, 'static>>,
}
// Safety: only the uniquely registered AP accesses context. Publication and
// stop acknowledgement bound its lifetime; all owner-visible fields are atomic.
unsafe impl Sync for Assignment<'_, '_> {}

static ASSIGNED: [AtomicPtr<Assignment<'static, 'static>>; MAX_CPUS] =
    [const { AtomicPtr::new(ptr::null_mut()) }; MAX_CPUS];

impl<'queue, 'buffers> Assignment<'queue, 'buffers> {
    /// Split the same existing queue into an owner port and a typed AP body.
    /// Each AP's table must borrow its own disjoint mutable scratch/output.
    pub fn new(
        queue: &'queue mut CpuQueue<1>,
        experts: &'queue mut [Expert<'buffers>],
    ) -> Result<(CpuDevice<'queue, 1>, Self)> {
        let (device, worker) = queue.split()?;
        Ok((
            device,
            Self {
                context: UnsafeCell::new(Context {
                    worker,
                    kernels: Backend::Production(ProductionKernels::new(experts)),
                }),
                state: AtomicU32::new(NEW),
                observed_core: AtomicU32::new(u32::MAX),
                completed: AtomicUsize::new(0),
                next: AtomicPtr::new(ptr::null_mut()),
            },
        ))
    }
    /// The same split for a model's own CPU kernels (`Backend::Model`).
    pub fn with_kernels(
        queue: &'queue mut CpuQueue<1>,
        kernels: &'queue mut dyn CpuKernels,
    ) -> Result<(CpuDevice<'queue, 1>, Self)> {
        let (device, worker) = queue.split()?;
        Ok((
            device,
            Self {
                context: UnsafeCell::new(Context {
                    worker,
                    kernels: Backend::Model(kernels),
                }),
                state: AtomicU32::new(NEW),
                observed_core: AtomicU32::new(u32::MAX),
                completed: AtomicUsize::new(0),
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
    /// at their current addresses until is_stopped() is observed after a stop
    /// request. No other executor may access this worker/backend. `core` is a
    /// dedicated online AP; the caller must arrange its platform wake after
    /// publication. Never drop a possibly published registration on failure.
    pub unsafe fn publish(&self, core: u32) -> Result<()> {
        let slot = core as usize;
        if slot == 0 || slot >= MAX_CPUS {
            return Err(Error::Invalid);
        }
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        if core >= CPUS.load(Ordering::Acquire) {
            return Err(Error::Invalid);
        }
        self.state
            .compare_exchange(NEW, LIVE, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| Error::State)?;
        let pointer = self as *const Self as *mut Assignment<'static, 'static>;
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
    /// Ask the AP to relinquish its exact registered storage.
    ///
    /// # Safety
    /// Owner only, after all accepted queue completions have been consumed.
    /// Post no further Ops. Retain every referenced owner until is_stopped()
    /// observes the AP's acknowledgement; cancellation alone is insufficient.
    pub unsafe fn stop(&self) -> Result<()> {
        self.state
            .compare_exchange(LIVE, STOPPING, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| Error::State)
    }
    pub fn is_stopped(&self) -> bool {
        self.state.load(Ordering::Acquire) == STOPPED
    }
    pub fn completed(&self) -> usize {
        self.completed.load(Ordering::Acquire)
    }
    pub fn observed_core(&self) -> Option<u32> {
        match self.observed_core.load(Ordering::Acquire) {
            u32::MAX => None,
            core => Some(core),
        }
    }
}

/// Number of actual online APs, excluding the boot/owner core.
pub fn online_workers() -> usize {
    (CPUS.load(Ordering::Acquire) as usize).saturating_sub(1)
}

/// Poll each of this AP's registered rings once; true keeps it on these rings.
/// Unassigned APs return to the platform's existing fence/idle path.
///
/// # Safety
/// Called only by the actual dedicated AP identified by core, once per turn.
/// Its normal role initialization already enabled the FPU. No reentrant caller
/// may run that core's body. The owner obeys publish/stop retention contracts.
pub unsafe fn poll(core: u32) -> bool {
    let slot = core as usize;
    if slot == 0 || slot >= MAX_CPUS {
        return false;
    }
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    if crate::platform::processor::core_slot() != Some(core) {
        return false;
    }
    let mut pointer = ASSIGNED[slot].load(Ordering::Acquire);
    if pointer.is_null() {
        return false;
    }
    let mut previous: *mut Assignment<'static, 'static> = ptr::null_mut();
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
            let context = &mut *assignment.context.get();
            if context.worker.run_one(&mut context.kernels) {
                assignment.observed_core.store(core, Ordering::Release);
                assignment.completed.fetch_add(1, Ordering::Release);
            }
            previous = pointer;
        }
        pointer = next;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_published_assignment_holds_its_ring_until_the_stop_is_acknowledged() {
        // `ap_idle` calls `poll` once per turn and reads one bit: remain on
        // the ring, or fall through to the platform's fence and `hlt`. An AP
        // with no Assignment must fall through; a published one must stay;
        // the stop is acknowledged by exactly one more true, and the next
        // poll is false again so the idle path resumes.
        let core = 1;
        let mut queue = CpuQueue::<1>::new();
        let mut experts: [Expert<'_>; 0] = [];
        let (_device, assignment) = Assignment::new(&mut queue, &mut experts).unwrap();
        assert!(!unsafe { poll(core) }, "no Assignment published yet");
        unsafe { assignment.publish(core).unwrap() };
        assert!(unsafe { poll(core) }, "a live Assignment keeps the AP here");
        assert!(!assignment.is_stopped());
        assert_eq!(assignment.completed(), 0, "an empty ring runs nothing");
        unsafe { assignment.stop().unwrap() };
        assert!(
            unsafe { poll(core) },
            "the stop is acknowledged by one more poll, not dropped"
        );
        assert!(assignment.is_stopped(), "the AP retired its storage");
        assert!(
            !unsafe { poll(core) },
            "a retired Assignment leaves the AP on the idle path"
        );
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
                a.stop().unwrap();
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
        let producer = AtomicU32::new(0);
        let waiting = Op::Cpu {
            kernel: 7,
            args: 19,
            rows: Rows { first: 0, count: 1 },
            producer: Producer {
                address: core::ptr::addr_of!(producer) as u64,
                value: 7,
            },
            release: Release::NONE,
        };
        assert_eq!(da.post(ta, &waiting, &[]), Ok(Posted::Accepted));
        assert_eq!(db.post(tb, &op, &[]), Ok(Posted::Accepted));
        assert!(unsafe { poll(core) });
        assert!(
            da.poll().unwrap().is_none(),
            "the GPU producer has not released a"
        );
        assert_eq!(
            db.poll().unwrap().unwrap().ticket,
            tb,
            "b still runs on the same AP"
        );
        producer.store(7, Ordering::Release);
        unsafe {
            poll(core);
        }
        assert_eq!(da.poll().unwrap().unwrap().ticket, ta);
        assert_eq!((a.completed(), b.completed()), (1, 1));
        assert_eq!(
            (a.observed_core(), b.observed_core()),
            (Some(core), Some(core))
        );
        // a is the interior/tail registration. Its stop cannot remove b.
        unsafe {
            a.stop().unwrap();
            poll(core);
        }
        assert!(a.is_stopped());
        assert!(!b.is_stopped());
        assert_eq!(db.post(tb, &op, &[]), Ok(Posted::Accepted));
        unsafe {
            poll(core);
        }
        assert_eq!(db.poll().unwrap().unwrap().ticket, tb);
        assert_eq!(b.completed(), 2);
        unsafe {
            b.stop().unwrap();
            poll(core);
        }
        assert!(b.is_stopped());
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
        let (_, a) = Assignment::new(&mut qa, &mut ea).unwrap();
        let (_, b) = Assignment::new(&mut qb, &mut eb).unwrap();
        let (_, c) = Assignment::new(&mut qc, &mut ec).unwrap();
        unsafe {
            a.publish(core).unwrap();
            b.publish(core).unwrap();
            c.publish(core).unwrap();
        }
        unsafe {
            b.stop().unwrap();
            poll(core);
        }
        assert!(b.is_stopped());
        drop(b);
        unsafe {
            c.stop().unwrap();
            poll(core);
        }
        assert!(c.is_stopped());
        drop(c);
        assert!(!a.is_stopped());
        assert!(unsafe { poll(core) });
        unsafe {
            a.stop().unwrap();
            poll(core);
        }
        assert!(a.is_stopped());
        assert!(!unsafe { poll(core) });
    }

    #[test]
    fn shared_ap_publication_can_race_its_consumers_retirement() {
        extern crate std;
        use core::sync::atomic::AtomicBool;
        let core = 4;
        let mut base_queue = CpuQueue::<1>::new();
        let mut base_experts: [Expert<'_>; 0] = [];
        let (_, base) = Assignment::new(&mut base_queue, &mut base_experts).unwrap();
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
                let (_, registration) = Assignment::new(&mut queue, &mut experts).unwrap();
                if unsafe { registration.publish(core) }.is_err() {
                    break;
                }
                admitted += 1;
                unsafe {
                    registration.stop().unwrap();
                }
                while !registration.is_stopped() {
                    std::thread::yield_now();
                }
                // This owner and its queue leave scope while the AP keeps
                // polling base. No published link may still name them.
            }
            finished.store(true, Ordering::Release);
            worker.join().unwrap();
        });
        unsafe {
            base.stop().unwrap();
            poll(core);
        }
        assert!(base.is_stopped());
        assert!(!unsafe { poll(core) });
        assert_eq!(admitted, 256);
    }
}
