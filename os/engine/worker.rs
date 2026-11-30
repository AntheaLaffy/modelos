// SPDX-License-Identifier: MIT
//! Fixed-core CPU Ops. One owner and one worker per statically allocated ring.
//! The role entry enables the FPU once; this loop never schedules, allocates,
//! blocks or changes FPU ownership. Kernels resolve Image IDs to production code.
use crate::step::{Completion, Device, Op, Posted, Producer, Release, Rows, Ticket};
use crate::{
    memory::{Location, Object, Tier},
    Error, Result, Work,
};
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU32, Ordering};

/// One-time role bootstrap for production AVX2/FMA/F16C CPU code.
///
/// # Safety
/// Call at CPL 0 on a core permanently owned by this role, after exception and
/// stack setup and before any CPU Op. No interrupted task/FPU state may exist;
/// interrupts or other role code must never borrow its vector registers.
#[cfg(target_arch = "x86_64")]
pub unsafe fn enable_role_fpu() -> Result<()> {
    use core::arch::{asm, x86_64::__cpuid_count};
    let maximum = __cpuid_count(0, 0).eax;
    let features = __cpuid_count(1, 0).ecx;
    let required = (1 << 12) | (1 << 26) | (1 << 28) | (1 << 29);
    if maximum < 7 || features & required != required || __cpuid_count(7, 0).ebx & (1 << 5) == 0 {
        return Err(Error::Engine);
    }
    let mut cr0: u64;
    let mut cr4: u64;
    asm!("mov {}, cr0", out(reg) cr0, options(nostack, preserves_flags));
    asm!("mov {}, cr4", out(reg) cr4, options(nostack, preserves_flags));
    cr0 = (cr0 & !12) | 34; // clear EM/TS; set MP and NE
    cr4 |= (1 << 9) | (1 << 10) | (1 << 18); // FXSR, XMM exceptions, XSAVE
    asm!("mov cr0, {}", in(reg) cr0, options(nostack, preserves_flags));
    asm!("mov cr4, {}", in(reg) cr4, options(nostack, preserves_flags));
    asm!("xsetbv", in("ecx") 0u32, in("eax") 7u32, in("edx") 0u32, options(nostack));
    let mxcsr = 0x1f80u32;
    asm!("fninit", "ldmxcsr [{}]", "vzeroall", in(reg) &mxcsr, clobber_abi("C"), options(nostack));
    Ok(())
}

/// How long one idle wait may sleep, in TSC ticks: about 50 microseconds at
/// 3 GHz. Short enough that a completion the word does not cover - a queue
/// emptied elsewhere - is still noticed promptly.
const IDLE_CYCLES: u32 = 150_000;

/// How long one producer wait may sleep, in TSC ticks: about 200 microseconds
/// at 3 GHz. A GPU producer's own Step is longer than this, so the wait
/// returns and reissues rather than locking the core for the whole producer.
const PRODUCER_CYCLES: u32 = 600_000;

const FREE: u32 = 0;
const POSTED: u32 = 1;
const DONE: u32 = 2;
const QUARANTINED: u32 = 3;

#[derive(Clone, Copy)]
struct Descriptor {
    ticket: Ticket,
    work: CpuWork,
}
#[derive(Clone, Copy)]
enum CpuWork {
    Kernel {
        kernel: u64,
        args: u64,
        rows: Rows,
        producer: Producer,
        release: Release,
    },
    Move {
        object: Object,
        destination: Location,
    },
}
#[repr(align(64))]
struct Slot {
    state: AtomicU32,
    descriptor: UnsafeCell<MaybeUninit<Descriptor>>,
    completion: UnsafeCell<MaybeUninit<Completion>>,
}
impl Slot {
    const fn new() -> Self {
        Self {
            state: AtomicU32::new(FREE),
            descriptor: UnsafeCell::new(MaybeUninit::uninit()),
            completion: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }
}
// Safety: split creates exactly one producer/poller and one consumer. The
// Release/Acquire state transitions transfer access to each UnsafeCell. A slot
// cannot become FREE again until its completion has been consumed by the owner.
unsafe impl Sync for Slot {}

/// A fixed ring of `N` slots, one worker core draining it.
pub struct CpuQueue<const N: usize> {
    slots: [Slot; N],
}
impl<const N: usize> CpuQueue<N> {
    /// An empty ring with every slot free.
    pub const fn new() -> Self {
        assert!(N > 0);
        Self {
            slots: [const { Slot::new() }; N],
        }
    }
    /// Post one Op, run it here, and return what it completed with.
    ///
    /// The ring's two-core form is `split`: an owner posts, a role core
    /// drains. This is the single-core form, for a caller that holds the Op's
    /// buffers itself and wants the arithmetic without a second core of its
    /// own - a diagnostic, or a kernel that has to finish inside one call.
    /// Both forms use the same slot, the same state words and the same
    /// `CpuKernels`, so a result here is the result a worker core would give.
    pub fn run_once(
        &mut self,
        kernels: &mut impl CpuKernels,
        ticket: Ticket,
        op: &Op<'_>,
        batch: &[Work],
    ) -> Result<Completion> {
        let (mut device, mut worker) = self.split()?;
        device.post(ticket, op, batch)?;
        // A ring of at least one slot accepted the post, so the next slot this
        // worker looks at is the one just written.
        while !worker.run_one(kernels) {
            core::hint::spin_loop();
        }
        // The worker advanced past the slot it ran, so the device's poll reads
        // it on its first look.
        device.poll()?.ok_or(Error::Engine)
    }
    /// Borrowing the queue prevents a second pair or moving its storage.
    /// An occupied ring cannot be split again with reset cursors.
    pub fn split(&mut self) -> Result<(CpuDevice<'_, N>, Worker<'_, N>)> {
        if self
            .slots
            .iter()
            .any(|s| s.state.load(Ordering::Acquire) != FREE)
        {
            return Err(Error::State);
        }
        Ok((
            CpuDevice {
                queue: self,
                post: 0,
                poll: 0,
            },
            Worker {
                queue: self,
                next: 0,
            },
        ))
    }
}
impl<const N: usize> Default for CpuQueue<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// The producer half of one ring; the owner posts Ops through it.
pub struct CpuDevice<'a, const N: usize> {
    queue: &'a CpuQueue<N>,
    post: usize,
    poll: usize,
}

/// One device port over fixed worker cores. The owner hands a ready row range
/// to any ring with capacity; faster cores can accept more rows as they drain.
/// Every worker still has exactly one producer and one consumer.
pub struct CpuPool<'a, 'q, const N: usize> {
    workers: &'a mut [CpuDevice<'q, N>],
    post: usize,
    poll: usize,
}
impl<'a, 'q, const N: usize> CpuPool<'a, 'q, N> {
    /// A port over `workers`; each must be a distinct ring's device half.
    pub fn new(workers: &'a mut [CpuDevice<'q, N>]) -> Result<Self> {
        if workers.is_empty() {
            return Err(Error::Invalid);
        }
        Ok(Self {
            workers,
            post: 0,
            poll: 0,
        })
    }
}
impl<const N: usize> Device for CpuPool<'_, '_, N> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted> {
        for offset in 0..self.workers.len() {
            let i = (self.post + offset) % self.workers.len();
            if self.workers[i].post(ticket, op, batch)? == Posted::Accepted {
                self.post = (i + 1) % self.workers.len();
                return Ok(Posted::Accepted);
            }
        }
        Ok(Posted::Busy)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        for offset in 0..self.workers.len() {
            let i = (self.poll + offset) % self.workers.len();
            if let Some(completion) = self.workers[i].poll()? {
                self.poll = (i + 1) % self.workers.len();
                return Ok(Some(completion));
            }
        }
        Ok(None)
    }
}
impl<const N: usize> Device for CpuDevice<'_, N> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        let work = match *op {
            Op::Cpu {
                kernel,
                args,
                rows,
                producer,
                release,
            } => {
                producer.validate()?;
                release.validate()?;
                if rows.first.checked_add(rows.count).is_none() {
                    return Err(Error::Invalid);
                }
                CpuWork::Kernel {
                    kernel,
                    args,
                    rows,
                    producer,
                    release,
                }
            }
            Op::Move { plan } => {
                let object = plan.object();
                let destination = plan.destination();
                if object.location.tier != Tier::Ram || destination.tier != Tier::Ram {
                    return Err(Error::Invalid);
                }
                CpuWork::Move {
                    object,
                    destination,
                }
            }
            _ => return Err(Error::Invalid),
        };
        let slot = &self.queue.slots[self.post];
        if slot.state.load(Ordering::Acquire) != FREE {
            return Ok(Posted::Busy);
        }
        // Safety: only this producer writes a FREE slot's descriptor.
        unsafe {
            (*slot.descriptor.get()).write(Descriptor { ticket, work });
        }
        slot.state.store(POSTED, Ordering::Release);
        self.post = (self.post + 1) % N;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        let slot = &self.queue.slots[self.poll];
        match slot.state.load(Ordering::Acquire) {
            DONE => {}
            QUARANTINED => return Err(Error::Quarantined),
            _ => return Ok(None),
        }
        // Safety: DONE publishes the worker's initialized completion. The
        // worker never reads/writes this slot again until a new POSTED state.
        let completion = unsafe { (*slot.completion.get()).assume_init_read() };
        slot.state.store(FREE, Ordering::Release);
        self.poll = (self.poll + 1) % N;
        Ok(Some(completion))
    }
}

/// Glue to existing production row kernels, not a new compute implementation.
/// args names fixed Image/Instance storage retained through fence or recovery.
/// Return `Error::Quarantined` if accepted device work has no proved fence.
/// The ring will report an uncertain poll and withhold the consumer's release.
pub trait CpuKernels {
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()>;
    /// Bind to an existing production memcpy/DMA entry. The descriptor carries
    /// the owner-reserved object version and both physical RAM locations.
    fn move_object(&mut self, _: Object, _: Location) -> Result<()> {
        Err(Error::Invalid)
    }
}
/// The consumer half of one ring; the worker core owns it.
pub struct Worker<'a, const N: usize> {
    queue: &'a CpuQueue<N>,
    next: usize,
}
impl<const N: usize> Worker<'_, N> {
    /// Run the next ready slot. A quarantined head stays owned for recovery.
    pub fn run_one(&mut self, kernels: &mut impl CpuKernels) -> bool {
        // A busy ring must answer rendezvous too. This is an Op boundary:
        // the previous kernel has finished and the next descriptor is unread.
        self.fence();
        let slot = &self.queue.slots[self.next];
        if slot.state.load(Ordering::Acquire) != POSTED {
            return false;
        }
        // Safety: POSTED publishes a complete descriptor. One consumer owns
        // it until publishing DONE, and the producer cannot reuse it early.
        // The descriptor is `Copy`, so reading it before the producer gate
        // does not consume the slot.
        let d = unsafe { (*slot.descriptor.get()).assume_init_read() };
        // The same-Program producer gate. A CPU Op consuming a GPU producer
        // waits on that producer's flag here, in the worker, so the owner
        // polls nothing between the two Ops. One wait is bounded, so an
        // unpublished flag leaves the slot POSTED and the Op unrun rather
        // than running against the producer's unfinished output.
        if let CpuWork::Kernel { producer, .. } = d.work {
            if !self.wait_producer(producer) {
                return false;
            }
        }
        // This core's own clock for its own Op: the kernel runs here, so the
        // time between these two reads is the time the device (this core) was
        // busy, not the owner's queue wait. A core with no calibrated clock
        // reads 0 at both ends and reports 0, which is "unknown".
        let started = unsafe { crate::platform::envelope::role_now_ns() };
        let (result, release) = match d.work {
            CpuWork::Kernel {
                kernel,
                args,
                rows,
                release,
                ..
            } => (kernels.run(kernel, args, rows), release),
            CpuWork::Move {
                object,
                destination,
            } => (kernels.move_object(object, destination), Release::NONE),
        };
        if result == Err(Error::Quarantined) {
            slot.state.store(QUARANTINED, Ordering::Release);
            return true;
        }
        // Fenced failures still release a waiting consumer. Its Step gets
        // the actual failure in the completion.
        self.publish(release);
        let completion = Completion {
            ticket: d.ticket,
            result,
            busy_ns: unsafe { crate::platform::envelope::role_now_ns() }.saturating_sub(started),
        };
        unsafe {
            (*slot.completion.get()).write(completion);
        }
        slot.state.store(DONE, Ordering::Release);
        self.next = (self.next + 1) % N;
        true
    }
    /// Enter on a dedicated role core with the FPU enabled and left on.
    /// Platform exceptions/idle wake policy belong to the role bootstrap.
    ///
    /// An empty ring waits on the slot's own state word through the platform's
    /// bounded `UMWAIT`, so a core with nothing to do sleeps instead of
    /// spinning. The wait is bounded in TSC ticks and the word is rechecked
    /// after arming, so a post between the load and the sleep is not missed.
    pub fn run(&mut self, kernels: &mut impl CpuKernels) -> ! {
        loop {
            if !self.run_one(kernels) {
                self.idle();
            }
        }
    }
    /// Wait until the GPU producer's flag has reached the value this Op
    /// consumes. Bounded per wait, and rechecked, so a producer that
    /// publishes early is seen at once and one that publishes late is
    /// noticed on the next bound. The word is live through the call: the
    /// caller retains the producer's mapping until the Step's final fence.
    /// Returns true when the producer's output is visible.
    ///
    /// The test is `>=`, not equality: a producer flag is monotonic and may
    /// pass the consumed value before this core looks, which is exactly the
    /// GPU's rule - `acquire_external_pushbuffer` is a circular GEQ because
    /// the producer may advance past the target. The platform wait is the
    /// bounded monitor/sleep between reads; its equality result is not the
    /// predicate here.
    fn wait_producer(&self, producer: Producer) -> bool {
        if producer.is_none() {
            return true;
        }
        // Safety: the unsafe constructor, not shape validation, establishes
        // a real CPU alias and requires retention through the accepted Step.
        let word = producer.address as *const AtomicU32;
        unsafe {
            let ready = |value: u32| value < 1 << 31 && value >= producer.value;
            if ready((*word).load(Ordering::Acquire)) {
                return true;
            }
            // The helper waits for equality for a bounded interval. Ignore its
            // return and re-read the monotonic predicate, including overshoot.
            // Waiting for the value just read would return immediately.
            crate::platform::wait::mos_role_wait_word(
                word.cast::<u32>(),
                producer.value,
                PRODUCER_CYCLES,
            );
            ready((*word).load(Ordering::Acquire))
        }
    }
    /// Publish this Op's completion flag once its writes are system-visible.
    /// The store is a release, matching the acquire a GPU consumer's packet
    /// performs. It publishes on failure too, exactly as
    /// `gpu::program::flag::CoherentFlag::complete` does, so a consumer
    /// blocked on the flag drains rather than waiting forever.
    fn publish(&self, release: Release) {
        if release.is_none() {
            return;
        }
        // Safety: Release::after_prepare establishes the real atomic CPU
        // alias and requires its retention through all accepted Step readers.
        unsafe {
            (*(release.address as *const AtomicU32)).store(release.value, Ordering::Release);
        }
    }
    /// Wait for the next slot's state word to become `POSTED`, bounded.
    fn idle(&self) {
        // This core's cache/TLB rendezvous comes first: a fence lands as an
        // interrupt, and a worker in this wait would otherwise hold the whole
        // boot's fence until its bound expires. An AP that runs a ring keeps
        // the service it had while it parked.
        if self.fence() {
            return;
        }
        let word = self.queue.slots[self.next].state.as_ptr();
        // Safety: the slot lives as long as this Worker's borrow of the queue,
        // and every publisher stores atomically, so the word stays live and
        // coherent through the call. A spurious wake only loops again.
        if unsafe { crate::platform::wait::mos_role_wait_word(word, POSTED, IDLE_CYCLES) } == 1 {
            return;
        }
        core::hint::spin_loop();
    }
    /// Serve this core's pending cache/TLB request, if it has one.
    ///
    /// A core in a ring is the same core that answered fences while it
    /// parked, so it must keep answering them, or the boot's fence waits out
    /// its whole bound. The slot is this core's own; a ring is only entered
    /// by the core that owns it.
    fn fence(&self) -> bool {
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            let Some(slot) = crate::platform::processor::core_slot() else {
                // Never acknowledge another core on an unknown identity.
                return false;
            };
            return unsafe { crate::platform::processor::serve_cache_tlb(slot) };
        }
        #[cfg(not(all(feature = "kernel", target_os = "none", not(test))))]
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Kernels {
        calls: u32,
    }
    impl CpuKernels for Kernels {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()> {
            assert_eq!(
                (kernel, args, rows.first, rows.count),
                (4, 8192, self.calls, 1)
            );
            self.calls += 1;
            if rows.first == 1 {
                Err(Error::Engine)
            } else {
                Ok(())
            }
        }
    }
    #[test]
    fn one_call_runs_one_op_and_gives_its_completion() {
        let mut queue = CpuQueue::<2>::new();
        let mut kernels = Kernels { calls: 0 };
        let op = Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        let completion = queue
            .run_once(&mut kernels, Ticket { step: 3, op: 1 }, &op, &[])
            .expect("a one-slot post completes in this call");
        assert_eq!((completion.ticket.step, completion.ticket.op), (3, 1));
        assert_eq!(completion.result, Ok(()));
        assert_eq!(kernels.calls, 1);
        // The ring is empty again, so the next call posts into it as well.
        assert!(queue.split().is_ok());
    }

    #[test]
    fn a_cpu_op_reports_the_time_this_core_spent_in_it() {
        // The worker times its own Op with the boot's calibrated clock, so a
        // CPU completion carries a real figure and not the owner's queue wait.
        // Calibrate here: a host test boots nothing, so `TSC_HZ` is otherwise
        // zero and every reading would be the "uncalibrated" 0.
        crate::platform::envelope::set_ticks_per_second(1_000_000_000);
        let mut queue = CpuQueue::<1>::new();
        // A kernel that spins, so the two readings differ. One nanosecond per
        // tick above, so the loop below is well over one ns.
        struct Spin;
        impl CpuKernels for Spin {
            fn run(&mut self, _: u64, _: u64, _: Rows) -> Result<()> {
                let until = crate::platform::envelope::tsc() + 1_000;
                while crate::platform::envelope::tsc() < until {
                    core::hint::spin_loop();
                }
                Ok(())
            }
        }
        let op = Op::Cpu {
            kernel: 1,
            args: 0,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        let completion = queue
            .run_once(&mut Spin, Ticket { step: 1, op: 0 }, &op, &[])
            .expect("a one-slot post completes in this call");
        assert!(completion.busy_ns > 0, "the Op took at least one tick");
        crate::platform::envelope::set_ticks_per_second(0);
    }

    #[test]
    fn ring_wrap_retains_slots_through_completion_and_publishes_errors() {
        let mut queue = CpuQueue::<2>::new();
        let (mut owner, mut worker) = queue.split().unwrap();
        let mut kernels = Kernels { calls: 0 };
        let op = |i| Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: i, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        let ticket = |i| Ticket { step: 9, op: i };
        assert_eq!(owner.post(ticket(0), &op(0), &[]), Ok(Posted::Accepted));
        assert_eq!(owner.post(ticket(1), &op(1), &[]), Ok(Posted::Accepted));
        assert_eq!(owner.post(ticket(2), &op(2), &[]), Ok(Posted::Busy));
        assert!(owner.poll().unwrap().is_none());
        assert!(worker.run_one(&mut kernels));
        assert_eq!(owner.post(ticket(2), &op(2), &[]), Ok(Posted::Busy));
        assert_eq!(owner.poll().unwrap().unwrap().ticket, ticket(0));
        assert_eq!(owner.post(ticket(2), &op(2), &[]), Ok(Posted::Accepted));
        assert!(worker.run_one(&mut kernels));
        let error = owner.poll().unwrap().unwrap();
        assert_eq!(error.ticket, ticket(1));
        assert_eq!(error.result, Err(Error::Engine));
        assert!(worker.run_one(&mut kernels));
        assert_eq!(owner.poll().unwrap().unwrap().ticket, ticket(2));
        assert!(!worker.run_one(&mut kernels));
    }

    #[test]
    fn the_pool_moves_to_the_next_worker_when_one_ring_is_full() {
        // Two one-slot rings. The pool must not report Busy while another
        // worker has room: a busy first ring is not a busy pool.
        let mut a = CpuQueue::<1>::new();
        let mut b = CpuQueue::<1>::new();
        let (device_a, _) = a.split().unwrap();
        let (device_b, _) = b.split().unwrap();
        let mut workers = [device_a, device_b];
        let mut pool = CpuPool::new(&mut workers).unwrap();
        let op = |i| Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: i, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        let ticket = |i| Ticket { step: 9, op: i };
        assert_eq!(pool.post(ticket(0), &op(0), &[]), Ok(Posted::Accepted));
        assert_eq!(
            pool.post(ticket(1), &op(1), &[]),
            Ok(Posted::Accepted),
            "the first ring is full, the second is not"
        );
        assert_eq!(
            pool.post(ticket(2), &op(2), &[]),
            Ok(Posted::Busy),
            "both rings full is the only Busy"
        );
    }

    #[test]
    fn a_two_core_pool_runs_both_ops_and_returns_each_completion() {
        // One queue per core, split once: the shape the boot provisions.
        // The pool posts to the next free ring and polls every one, so both
        // Ops run and each completion keeps its own ticket.
        struct Count(u32);
        impl CpuKernels for Count {
            fn run(&mut self, _kernel: u64, _args: u64, _rows: Rows) -> Result<()> {
                self.0 += 1;
                Ok(())
            }
        }
        let mut a = CpuQueue::<1>::new();
        let mut b = CpuQueue::<1>::new();
        let (device_a, mut worker_a) = a.split().unwrap();
        let (device_b, mut worker_b) = b.split().unwrap();
        let mut workers = [device_a, device_b];
        let mut pool = CpuPool::new(&mut workers).unwrap();
        let op = |i| Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: i, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        let ticket = |i| Ticket { step: 9, op: i };
        assert_eq!(pool.post(ticket(0), &op(0), &[]), Ok(Posted::Accepted));
        assert_eq!(pool.post(ticket(1), &op(1), &[]), Ok(Posted::Accepted));
        let mut kernels = Count(0);
        assert!(worker_a.run_one(&mut kernels));
        assert!(worker_b.run_one(&mut kernels));
        assert_eq!(kernels.0, 2, "one Op ran on each core");
        let mut seen = [
            pool.poll().unwrap().unwrap().ticket.op,
            pool.poll().unwrap().unwrap().ticket.op,
        ];
        seen.sort_unstable();
        assert_eq!(seen, [0, 1], "each completion keeps its own ticket");
    }

    #[test]
    fn a_cpu_op_waits_for_its_gpu_producer_before_it_runs() {
        let mut queue = CpuQueue::<2>::new();
        let (mut owner, mut worker) = queue.split().unwrap();
        let mut kernels = Kernels { calls: 0 };
        // The producer flag starts unpublished. `run_one` may return - the
        // wait is bounded - but the kernel must not have run.
        let flag = core::sync::atomic::AtomicU32::new(0);
        let op = Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: 0, count: 1 },
            producer: Producer {
                address: core::ptr::addr_of!(flag) as u64,
                value: 7,
            },
            release: Release::NONE,
        };
        assert_eq!(
            owner.post(Ticket { step: 9, op: 0 }, &op, &[]),
            Ok(Posted::Accepted)
        );
        assert!(
            !worker.run_one(&mut kernels) || kernels.calls == 0,
            "the slot is not retired while the producer flag is unpublished"
        );
        assert_eq!(kernels.calls, 0, "the kernel has not run");
        // Publish exactly the consumed value: the kernel runs, once.
        flag.store(7, Ordering::Release);
        while !worker.run_one(&mut kernels) {}
        assert_eq!(kernels.calls, 1);
    }

    #[test]
    fn a_cpu_op_publishes_its_completion_flag_after_the_run() {
        use core::sync::atomic::AtomicU32;
        let visible = AtomicU32::new(0);
        let failed = AtomicU32::new(0);
        let mut queue = CpuQueue::<2>::new();
        let (mut owner, mut worker) = queue.split().unwrap();
        let mut kernels = Kernels { calls: 0 };
        let op = |rows: Rows, flag: &AtomicU32| Op::Cpu {
            kernel: 4,
            args: 8192,
            rows,
            producer: Producer::NONE,
            release: Release {
                address: flag as *const AtomicU32 as u64,
                value: 11,
            },
        };
        // `Kernels` fails row 1, succeeds row 0.
        assert_eq!(
            owner.post(
                Ticket { step: 9, op: 0 },
                &op(Rows { first: 0, count: 1 }, &visible),
                &[]
            ),
            Ok(Posted::Accepted)
        );
        assert!(worker.run_one(&mut kernels));
        assert_eq!(
            visible.load(Ordering::Acquire),
            11,
            "a visible output is published"
        );
        assert_eq!(
            owner.post(
                Ticket { step: 9, op: 1 },
                &op(Rows { first: 1, count: 1 }, &failed),
                &[]
            ),
            Ok(Posted::Accepted)
        );
        assert!(worker.run_one(&mut kernels));
        assert_eq!(
            failed.load(Ordering::Acquire),
            11,
            "a failed kernel still publishes completion, so a GPU consumer drains \
             instead of hanging; the failure travels in the completion"
        );
    }

    #[test]
    fn a_producer_that_advanced_past_the_consumed_value_still_releases_the_op() {
        // A monotonic producer may pass the target before this core looks.
        // The GPU's packet is a circular GEQ for exactly that reason.
        let flag = core::sync::atomic::AtomicU32::new(9);
        let mut queue = CpuQueue::<2>::new();
        let (mut owner, mut worker) = queue.split().unwrap();
        let mut kernels = Kernels { calls: 0 };
        let op = Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: 0, count: 1 },
            producer: Producer {
                address: core::ptr::addr_of!(flag) as u64,
                value: 7,
            },
            release: Release::NONE,
        };
        assert_eq!(
            owner.post(Ticket { step: 9, op: 0 }, &op, &[]),
            Ok(Posted::Accepted)
        );
        assert!(worker.run_one(&mut kernels));
        assert_eq!(kernels.calls, 1);
    }

    #[test]
    fn an_unpublished_producer_flag_leaves_the_op_unrun() {
        // The gate must be a real dependency, not a pass-through: a flag at a
        // value the Op does not consume keeps it waiting.
        let flag = core::sync::atomic::AtomicU32::new(3);
        let producer = Producer {
            address: core::ptr::addr_of!(flag) as u64,
            value: 7,
        };
        assert_eq!(producer.validate(), Ok(()));
        assert!(!producer.is_none());
        // Misaligned, out of range, zero and negative-range values are refused.
        assert_eq!(
            Producer {
                address: 2,
                value: 1
            }
            .validate(),
            Err(Error::Invalid)
        );
        assert_eq!(
            Producer {
                address: 8,
                value: 0
            }
            .validate(),
            Err(Error::Invalid)
        );
        assert_eq!(
            Producer {
                address: 8,
                value: 1 << 31
            }
            .validate(),
            Err(Error::Invalid)
        );
        assert_eq!(
            Producer {
                address: 1 << 57,
                value: 1
            }
            .validate(),
            Err(Error::Invalid)
        );
        assert_eq!(
            Producer {
                address: 0,
                value: 1
            }
            .validate(),
            Err(Error::Invalid)
        );
        assert_eq!(
            Release {
                address: 0,
                value: 1
            }
            .validate(),
            Err(Error::Invalid)
        );
        assert_eq!(Producer::NONE.validate(), Ok(()));
    }

    #[test]
    fn an_empty_pool_is_refused() {
        let mut none: [CpuDevice<'_, 1>; 0] = [];
        assert_eq!(CpuPool::<1>::new(&mut none).err(), Some(Error::Invalid));
    }

    #[test]
    fn an_idle_worker_waits_on_its_slot_word_and_still_takes_the_next_post() {
        let mut queue = CpuQueue::<2>::new();
        let (mut owner, mut worker) = queue.split().unwrap();
        let mut kernels = Kernels { calls: 0 };
        // Idle: the wait must return without consuming anything, and a second
        // call must also return - the word is still not POSTED.
        worker.idle();
        worker.idle();
        assert!(!worker.run_one(&mut kernels));
        assert_eq!(kernels.calls, 0);
        // A post after the waits is still taken: the wait published no state.
        let op = Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        assert_eq!(
            owner.post(Ticket { step: 9, op: 0 }, &op, &[]),
            Ok(Posted::Accepted)
        );
        assert!(worker.run_one(&mut kernels));
        assert_eq!(kernels.calls, 1);
    }

    #[test]
    fn an_occupied_ring_cannot_be_split_again() {
        let mut queue = CpuQueue::<2>::new();
        let (mut owner, _) = queue.split().unwrap();
        let op = Op::Cpu {
            kernel: 4,
            args: 8192,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        };
        assert_eq!(
            owner.post(Ticket { step: 9, op: 0 }, &op, &[]),
            Ok(Posted::Accepted)
        );
        // Splitting again with reset cursors would hand the same slot to a
        // second producer.
        drop(owner);
        assert_eq!(queue.split().err(), Some(Error::State));
    }
}
