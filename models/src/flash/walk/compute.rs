// SPDX-License-Identifier: MIT
//! A composed round's CPU share on the existing walk ring: one Op computes
//! every Expert of the claimed request, as the walk's own step computes its
//! share after its one fill. Their RAM sources stay held by Filler until the
//! owner consumes the real CPU completion.
use super::{MAX_MISSES, PROMPT_COMPUTE};
use core::{
    cell::UnsafeCell,
    sync::atomic::{AtomicU32, Ordering},
};
use modelos_core::{
    engine::cpu::Format,
    step::{Op, Producer, Release, Rows},
    Error, Result,
};
const IDLE: u32 = 0;
const STAGED: u32 = 1;
const RUNNING: u32 = 2;
const DONE: u32 = 3;

/// Frozen CPU views of one layer. The owner keeps their backing and the
/// row mapping unchanged until the accepted CPU Op drains.
#[derive(Clone, Copy)]
pub(crate) struct PromptRows {
    pub(crate) ids: *const i32,
    /// Null selects the existing kernel's original token/rank destinations;
    /// otherwise this is the prompt's inverse slot map.
    pub(crate) slots: *const i32,
    pub(crate) input: *const f32,
    pub(crate) output: *mut f32,
    pub(crate) rows: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptCompute {
    epoch: u32,
    rows: u32,
}
impl PromptCompute {
    pub(crate) fn op(self) -> Op<'static> {
        Op::Cpu {
            kernel: PROMPT_COMPUTE,
            args: u64::from(self.epoch),
            rows: Rows {
                first: 0,
                count: self.rows,
            },
            producer: Producer::NONE,
            release: Release::NONE,
        }
    }
}
/// The views one share's Experts all read and write, and how many Experts
/// the share has (`Task`'s `experts` and `blobs`).
#[derive(Clone, Copy)]
pub(super) struct Descriptor {
    pub format: Format,
    pub bytes: usize,
    pub count: u32,
    pub ids: usize,
    pub slots: usize,
    pub input: usize,
    pub output: usize,
    pub rows: u32,
    pub top_k: u32,
}
pub(super) struct Task {
    epoch: AtomicU32,
    state: AtomicU32,
    descriptor: UnsafeCell<Option<Descriptor>>,
    /// Each Expert of the staged share and the CPU address of its RAM-tier
    /// blob, in the claimed request's order.
    experts: UnsafeCell<[i32; MAX_MISSES]>,
    blobs: UnsafeCell<[usize; MAX_MISSES]>,
}
// The owner writes only an idle mailbox, then publishes STAGED with Release.
// One worker acquires STAGED and reads its immutable descriptor and entries.
// The owner clears/reuses them only after that accepted Op's actual
// completion is drained.
unsafe impl Sync for Task {}
impl Task {
    pub const fn new() -> Self {
        Self {
            epoch: AtomicU32::new(0),
            state: AtomicU32::new(IDLE),
            descriptor: UnsafeCell::new(None),
            experts: UnsafeCell::new([0; MAX_MISSES]),
            blobs: UnsafeCell::new([0; MAX_MISSES]),
        }
    }
    pub fn idle(&self) -> bool {
        self.state.load(Ordering::Acquire) == IDLE
    }
    /// Stage a share of `d.count` Experts; `entry(k)` names the k-th Expert
    /// and its blob's CPU address.
    ///
    /// # Safety
    /// Exclusive owner; retained descriptor views have no conflicting writers
    /// until clear after the same Step's actual CPU completion (or no post).
    pub unsafe fn stage(
        &self,
        d: Descriptor,
        mut entry: impl FnMut(usize) -> Result<(i32, usize)>,
    ) -> Result<PromptCompute> {
        if !self.idle() {
            return Err(Error::State);
        }
        // Filler validated the packed format against the Image before
        // staging. Only the already-charged worker scratch bounds live here.
        if d.bytes == 0
            || d.format.input == 0
            || d.format.input > 4096
            || d.format.hidden == 0
            || d.format.hidden > 1024
        {
            return Err(Error::Invalid);
        }
        if d.count == 0
            || d.count as usize > MAX_MISSES
            || d.rows == 0
            || d.top_k == 0
            || [d.ids, d.input, d.output].contains(&0)
        {
            return Err(Error::Invalid);
        }
        let (experts, blobs) = (&mut *self.experts.get(), &mut *self.blobs.get());
        for k in 0..d.count as usize {
            let (expert, blob) = entry(k)?;
            if expert < 0 || blob == 0 {
                return Err(Error::Invalid);
            }
            experts[k] = expert;
            blobs[k] = blob;
        }
        let epoch = self.epoch.load(Ordering::Relaxed).wrapping_add(1).max(1);
        *self.descriptor.get() = Some(d);
        self.epoch.store(epoch, Ordering::Relaxed);
        self.state.store(STAGED, Ordering::Release);
        Ok(PromptCompute {
            epoch,
            rows: d.rows,
        })
    }
    /// Every Expert of the staged share in order, `execute` with its blob;
    /// the first failure ends the share.
    pub fn run_with(
        &self,
        args: u64,
        mut execute: impl FnMut(&Descriptor, i32, usize) -> Result<()>,
    ) -> Result<()> {
        if args != u64::from(self.epoch.load(Ordering::Acquire)) {
            return Err(Error::Stale);
        }
        self.state
            .compare_exchange(STAGED, RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| Error::State)?;
        let result = (|| {
            let d = unsafe { (*self.descriptor.get()).ok_or(Error::State) }?;
            let (experts, blobs) = unsafe { (&*self.experts.get(), &*self.blobs.get()) };
            for k in 0..d.count as usize {
                execute(&d, experts[k], blobs[k])?;
            }
            Ok(())
        })();
        self.state.store(DONE, Ordering::Release);
        result
    }
    /// # Safety
    /// Unposted descriptor, or its accepted Op has actually drained; DONE is
    /// not a replacement for the device completion consumed by the Step.
    pub unsafe fn clear(&self, task: PromptCompute) -> Result<()> {
        if self.epoch.load(Ordering::Acquire) != task.epoch
            || !matches!(self.state.load(Ordering::Acquire), STAGED | DONE)
        {
            return Err(Error::State);
        }
        *self.descriptor.get() = None;
        self.state.store(IDLE, Ordering::Release);
        Ok(())
    }
}
/// One Expert of a share through the production CPU kernels
/// (`cpu_layer::gathered`), for every pair that routes to it.
pub(super) fn execute(
    d: &Descriptor,
    expert: i32,
    blob: usize,
    scratch: *mut super::Scratch,
) -> Result<()> {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    unsafe {
        let window = crate::flash::cpu_layer::Window {
            ids: d.ids as *const i32,
            slots: (d.slots != 0).then_some(d.slots as *const i32),
            top_k: d.top_k as usize,
            pairs: d.rows as usize * d.top_k as usize,
            tokens: d.rows as usize,
            width: d.format.input,
            x: d.input as *const f32,
            ymiss: d.output as *mut f32,
        };
        crate::flash::cpu_layer::gathered(
            d.format,
            core::slice::from_raw_parts(blob as *const u8, d.bytes),
            expert,
            &window,
            &mut *scratch,
        )
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    {
        let _ = (d, expert, blob, scratch);
        Err(Error::Engine)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::flash::walk::{Filler, PromptFill};
    use modelos_core::{
        engine::{CpuKernels, CpuQueue},
        step::{Device, Node, Status, Step},
    };
    fn descriptor() -> Descriptor {
        let format = Format {
            input: 4096,
            hidden: 1024,
            gate_up: 40,
            down: 40,
        };
        Descriptor {
            format,
            bytes: 0x100000,
            count: 1,
            ids: 0x2000,
            slots: 0x3000,
            input: 0x4000,
            output: 0x5000,
            rows: 512,
            top_k: 8,
        }
    }
    struct Control<'a> {
        filler: &'a Filler,
        task: PromptCompute,
        failed: bool,
        calls: usize,
        slots: usize,
    }
    impl CpuKernels for Control<'_> {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
            assert_eq!(kernel, PROMPT_COMPUTE);
            assert_eq!((rows.first, rows.count), (0, 512));
            core::task::Poll::Ready(self.filler.fills.compute.run_with(args, |d, expert, blob| {
                // Record descriptor dispatch only. Host control tests do
                // not substitute any arithmetic for the production kernels.
                assert_eq!((expert, d.rows, d.top_k, d.count), (7, 512, 8, 1));
                assert_eq!(
                    (blob, d.ids, d.slots, d.input, d.output),
                    (0x1000, 0x2000, self.slots, 0x4000, 0x5000)
                );
                assert_eq!(
                    unsafe { self.filler.retire_prompt_compute(self.task) },
                    Err(Error::State)
                );
                assert_eq!(
                    unsafe { self.filler.end_prompt(self.filler.prompt.get().unwrap()) },
                    Err(Error::State)
                );
                self.calls += 1;
                if self.failed {
                    Err(Error::Engine)
                } else {
                    Ok(())
                }
            }))
        }
    }
    #[test]
    fn accepted_compute_retains_sources_through_real_step_completion() {
        for (cancelled, failed, slots) in [
            (false, false, 0x3000),
            (true, false, 0x3000),
            (false, true, 0x3000),
            (true, true, 0x3000),
            (false, false, 0),
            (true, false, 0),
            (false, true, 0),
            (true, true, 0),
        ] {
            let filler = Filler::new();
            let fill = PromptFill {
                generation: 1,
                layer: 0,
                count: 1,
            };
            filler.prompt.set(Some(fill));
            filler.fills.filled.store(1, Ordering::Release);
            let task = unsafe {
                filler.fills.compute.stage(
                    Descriptor {
                        slots,
                        ..descriptor()
                    },
                    |_| Ok((7, 0x1000)),
                )
            }
            .unwrap();
            assert_eq!(unsafe { filler.end_prompt(fill) }, Err(Error::State));
            let nodes = [Node {
                device: 0,
                op: task.op(),
                after: &[],
            }];
            let mut step = Step::<1>::new(882, &nodes, &[]).unwrap();
            let mut queue = CpuQueue::<1>::new();
            let (mut device, mut worker) = queue.split().unwrap();
            step.post_ready(&mut [&mut device]).unwrap();
            if cancelled {
                step.cancel();
                assert_eq!(step.status(), Status::Draining);
            }
            let mut control = Control {
                filler: &filler,
                task,
                failed,
                calls: 0,
                slots,
            };
            assert!(worker.run_one(&mut control));
            assert_eq!(control.calls, 1);
            // Worker publication is not the owner consuming its completion.
            assert!(!step.is_drained());
            assert_eq!(unsafe { filler.end_prompt(fill) }, Err(Error::State));
            let done = device.poll().unwrap().unwrap();
            step.complete(0, done).unwrap();
            assert!(step.is_drained());
            assert_eq!(
                step.status(),
                if failed {
                    Status::Failed(Error::Engine)
                } else if cancelled {
                    Status::Cancelled
                } else {
                    Status::Complete
                }
            );
            unsafe { filler.retire_prompt_compute(task) }.unwrap();
            unsafe { filler.end_prompt(fill) }.unwrap();
            assert!(filler.fills.compute.idle());
        }
    }
    #[test]
    fn one_op_computes_the_whole_share_in_its_order_and_takes_the_round_compute_time() {
        let filler = Filler::new();
        let experts = [41, 3, 17, 9];
        let task = unsafe {
            filler.fills.compute.stage(
                Descriptor {
                    count: experts.len() as u32,
                    ..descriptor()
                },
                |k| Ok((experts[k], 0x10000 * (k + 1))),
            )
        }
        .unwrap();
        let mut seen = std::vec::Vec::new();
        filler
            .fills
            .run_share(u64::from(task.epoch), |d, expert, blob| {
                assert_eq!(d.count, 4);
                seen.push((expert, blob));
                std::thread::sleep(std::time::Duration::from_micros(20));
                Ok(())
            })
            .unwrap();
        assert_eq!(
            seen,
            [(41, 0x10000), (3, 0x20000), (17, 0x30000), (9, 0x40000)],
            "every Expert of the request, in its order, each from its own blob"
        );
        assert!(filler.state().spent_compute >= 80_000);
        // A failed Expert ends the share; the time still counts.
        unsafe { filler.retire_prompt_compute(task) }.unwrap();
        let task = unsafe {
            filler.fills.compute.stage(
                Descriptor {
                    count: 3,
                    ..descriptor()
                },
                |k| Ok((experts[k], 0x10000 * (k + 1))),
            )
        }
        .unwrap();
        let mut calls = 0;
        assert_eq!(
            filler.fills.run_share(u64::from(task.epoch), |_, _, _| {
                calls += 1;
                if calls == 2 {
                    Err(Error::Engine)
                } else {
                    Ok(())
                }
            }),
            Err(Error::Engine)
        );
        assert_eq!(calls, 2);
        unsafe { filler.retire_prompt_compute(task) }.unwrap();
        // An entry with no blob is refused before anything is staged.
        assert_eq!(
            unsafe {
                filler.fills.compute.stage(
                    Descriptor {
                        count: 2,
                        ..descriptor()
                    },
                    |k| Ok((experts[k], k * 0x10000)),
                )
            },
            Err(Error::Invalid)
        );
        assert!(filler.fills.compute.idle());
    }
    #[test]
    fn unposted_and_stale_descriptors_do_not_execute() {
        let task = Task::new();
        let first = unsafe { task.stage(descriptor(), |_| Ok((7, 0x1000))) }.unwrap();
        unsafe { task.clear(first) }.unwrap();
        let next = unsafe { task.stage(descriptor(), |_| Ok((7, 0x1000))) }.unwrap();
        assert_eq!(
            task.run_with(u64::from(first.epoch), |_, _, _| panic!(
                "stale descriptor executed"
            )),
            Err(Error::Stale)
        );
        assert_eq!(unsafe { task.clear(first) }, Err(Error::State));
        task.run_with(u64::from(next.epoch), |_, _, _| Ok(()))
            .unwrap();
        assert_eq!(
            task.run_with(u64::from(next.epoch), |_, _, _| panic!(
                "duplicate descriptor executed"
            )),
            Err(Error::State)
        );
        unsafe { task.clear(next) }.unwrap();
    }
}
