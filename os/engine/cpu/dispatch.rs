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
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()> {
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
/// Queue, registered Experts and their buffers remain borrowed until the AP
/// acknowledges stop. The owner reads only atomic state/receipt fields.
pub struct Assignment<'queue, 'buffers> {
    context: UnsafeCell<Context<'queue, 'buffers>>,
    state: AtomicU32,
    observed_core: AtomicU32,
    completed: AtomicUsize,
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
            },
        ))
    }
    /// Publish to one dedicated online AP. The caller then wakes it using the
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
        if ASSIGNED[slot]
            .compare_exchange(
                ptr::null_mut(),
                pointer,
                Ordering::Release,
                Ordering::Acquire,
            )
            .is_err()
        {
            self.state.store(NEW, Ordering::Release);
            return Err(Error::State);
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

/// Poll this AP's registered ring; true means it must remain on that ring.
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
    let pointer = ASSIGNED[slot].load(Ordering::Acquire);
    if pointer.is_null() {
        return false;
    }
    let assignment = &*pointer;
    if assignment.state.load(Ordering::Acquire) == STOPPING {
        // Remove the only discoverable pointer before the final access. The
        // owner's acquire of STOPPED then permits retirement of the backing.
        ASSIGNED[slot].store(ptr::null_mut(), Ordering::Release);
        assignment.state.store(STOPPED, Ordering::Release);
        return true;
    }
    let context = &mut *assignment.context.get();
    if context.worker.run_one(&mut context.kernels) {
        assignment.observed_core.store(core, Ordering::Release);
        assignment.completed.fetch_add(1, Ordering::Release);
    } else {
        core::hint::spin_loop();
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
}
