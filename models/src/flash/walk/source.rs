// SPDX-License-Identifier: MIT
//! A prompt fill starts on an accepted CPU Op. The worker waits for the
//! existing reader's quiet generation before returning its real completion.
use super::{Fills, PromptFill, MAX_MISSES, PROMPT_SOURCE};
use core::sync::atomic::{AtomicU32, Ordering};
use modelos_core::{
    resources::Rows,
    step::{Op, Producer, Release},
    Error, Result,
};
const IDLE: u32 = 0;
const STAGED: u32 = 1;
const RUNNING: u32 = 2;
const DONE: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSource {
    epoch: u32,
    rows: u32,
}
impl PromptSource {
    pub fn op(self) -> Op<'static> {
        Op::Cpu {
            kernel: PROMPT_SOURCE,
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
pub(super) struct Task {
    epoch: AtomicU32,
    state: AtomicU32,
    layer: AtomicU32,
    count: AtomicU32,
    entries: [AtomicU32; MAX_MISSES],
    generation: AtomicU32,
    ple_round: AtomicU32,
    error: AtomicU32,
}
impl Task {
    pub const fn new() -> Self {
        Self {
            epoch: AtomicU32::new(0),
            state: AtomicU32::new(IDLE),
            layer: AtomicU32::new(0),
            count: AtomicU32::new(0),
            entries: [const { AtomicU32::new(0) }; MAX_MISSES],
            generation: AtomicU32::new(0),
            ple_round: AtomicU32::new(0),
            error: AtomicU32::new(0),
        }
    }
    pub(super) fn state(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }
    pub fn idle(&self) -> bool {
        self.state.load(Ordering::Acquire) == IDLE
    }
    pub fn stage(&self, layer: u32, entries: &[u32], rows: u32) -> Result<PromptSource> {
        if !self.idle() {
            return Err(Error::State);
        }
        if entries.len() > MAX_MISSES || rows == 0 {
            return Err(Error::Invalid);
        }
        let epoch = self.epoch.load(Ordering::Relaxed).wrapping_add(1).max(1);
        self.layer.store(layer, Ordering::Relaxed);
        self.count.store(entries.len() as u32, Ordering::Relaxed);
        for (cell, &entry) in self.entries.iter().zip(entries) {
            cell.store(entry, Ordering::Relaxed);
        }
        self.generation.store(0, Ordering::Relaxed);
        self.ple_round.store(0, Ordering::Relaxed);
        self.error.store(0, Ordering::Relaxed);
        self.epoch.store(epoch, Ordering::Relaxed);
        self.state.store(STAGED, Ordering::Release);
        Ok(PromptSource { epoch, rows })
    }
    pub fn stage_ple(&self, round: u32, rows: u32) -> Result<PromptSource> {
        if round == 0 {
            return Err(Error::Invalid);
        }
        let source = self.stage(0, &[], rows)?;
        // Owner is serialized: no Op can post until this returns.
        self.ple_round.store(round, Ordering::Release);
        Ok(source)
    }
    pub fn ple(&self, source: PromptSource) -> Result<Option<u32>> {
        if self.epoch.load(Ordering::Acquire) != source.epoch || self.idle() {
            return Err(Error::State);
        }
        let round = self.ple_round.load(Ordering::Acquire);
        Ok((round != 0).then_some(round))
    }
    pub fn ple_staged(&self) -> bool {
        self.ple_round.load(Ordering::Acquire) != 0 && self.state.load(Ordering::Acquire) == STAGED
    }
    pub fn run(&self, fills: &Fills, args: u64) -> Result<()> {
        if args != u64::from(self.epoch.load(Ordering::Acquire)) {
            return Err(Error::State);
        }
        self.state
            .compare_exchange(STAGED, RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| Error::State)?;
        let result = (|| {
            let layer = self.layer.load(Ordering::Relaxed);
            let ple = self.ple_round.load(Ordering::Relaxed);
            if ple != 0 {
                // A PLE source names no Expert (`stage_ple`).
                let request = fills.begin(layer, &[])?;
                self.generation.store(request.generation, Ordering::Release);
                // A ready/error report alone can precede a late disk writer.
                while fills.ple_quiet.load(Ordering::Acquire) != ple {
                    core::hint::spin_loop();
                }
                return if fills.failed.load(Ordering::Acquire) == 0 {
                    Ok(())
                } else {
                    Err(Error::Engine)
                };
            }
            let count = self.count.load(Ordering::Relaxed) as usize;
            let entries: [u32; MAX_MISSES] =
                core::array::from_fn(|i| self.entries[i].load(Ordering::Relaxed));
            // The walk's step asks the same way: every blob in one request.
            // Even a failed read can have other lanes still writing pool
            // destinations; the fill keeps this accepted CPU Op until all of
            // them fence.
            let request = fills.fill(layer, &entries[..count])?;
            self.generation.store(request.generation, Ordering::Release);
            Ok(())
        })();
        self.error
            .store(u32::from(result.is_err()), Ordering::Relaxed);
        self.state.store(DONE, Ordering::Release);
        result
    }
    pub fn request(&self, source: PromptSource) -> Result<PromptFill> {
        if self.epoch.load(Ordering::Acquire) != source.epoch
            || self.state.load(Ordering::Acquire) != DONE
        {
            return Err(Error::State);
        }
        if self.error.load(Ordering::Relaxed) != 0 {
            return Err(Error::Engine);
        }
        Ok(PromptFill {
            generation: self.generation.load(Ordering::Relaxed),
            layer: self.layer.load(Ordering::Relaxed),
            count: self.count.load(Ordering::Relaxed),
        })
    }
    pub fn clear(&self, source: PromptSource) -> Result<()> {
        if self.epoch.load(Ordering::Acquire) != source.epoch
            || !matches!(self.state.load(Ordering::Acquire), STAGED | DONE)
        {
            return Err(Error::State);
        }
        self.state.store(IDLE, Ordering::Release);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::flash::walk::Filler;
    use modelos_core::{
        engine::{CpuKernels, CpuQueue},
        step::{Device, Node, Status, Step},
    };
    use std::sync::Arc;
    struct Execute(Arc<Fills>);
    impl CpuKernels for Execute {
        fn run(&mut self, kernel: u64, args: u64, _: Rows) -> Result<()> {
            assert_eq!(kernel, PROMPT_SOURCE);
            self.0.source.run(&self.0, args)
        }
    }
    #[test]
    fn staged_source_can_be_abandoned_without_starting_a_fill() {
        let f = Filler::new().fills;
        let source = f.source.stage(0, &[7], 512).unwrap();
        assert_eq!(f.requested.load(Ordering::Acquire), 0);
        f.source.clear(source).unwrap();
        let current = f.source.stage(0, &[], 512).unwrap();
        assert_ne!(source.epoch, current.epoch);
        assert_eq!(f.source.run(&f, u64::from(source.epoch)), Err(Error::State));
        assert_eq!(f.requested.load(Ordering::Acquire), 0);
        f.source.run(&f, u64::from(current.epoch)).unwrap();
        let request = f.source.request(current).unwrap();
        assert_eq!(request.count, 0);
        assert_eq!(f.quiet.load(Ordering::Acquire), request.generation);
        f.source.clear(current).unwrap();
    }
    #[test]
    fn staged_ple_cancel_preserves_the_independent_startup_probe() {
        let filler = Filler::new();
        // Emulate the owner's outstanding probe tag, not a PLE payload or a
        // disk completion. The probe has its own output and owns ple_raw.
        filler.inflight.set(3);
        filler.probe_pending.set(true);
        filler.ple_base.set(4096);
        let rows = [0; crate::flash::ple::HEADS];
        let mut output = [17.; crate::flash::ple::HEADS * crate::flash::ple::HEAD_DIM];
        filler.begin_ple(&rows, output.as_mut_ptr()).unwrap();
        let source = filler
            .fills
            .source
            .stage_ple(filler.fills.ple_round.load(Ordering::Acquire), 1)
            .unwrap();
        assert!(filler.fills.source.ple_staged());
        assert_eq!(filler.ple_count.get(), rows.len() as u32);
        assert_eq!(filler.fills.requested.load(Ordering::Acquire), 0);
        unsafe { filler.abandon_prompt_source(source) }.unwrap();
        assert!(filler.fills.source.idle());
        assert_eq!(filler.ple_count.get(), 0);
        assert_eq!(filler.ple_cursor.get(), 0);
        assert_eq!(filler.inflight.get(), 3);
        assert!(filler.probe_pending.get());
        assert!(output.iter().all(|&v| v == 17.));
        // The former descriptor cannot execute after its cancelled Step.
        assert_eq!(
            filler
                .fills
                .source
                .run(&filler.fills, u64::from(source.epoch)),
            Err(Error::State)
        );
    }
    #[test]
    fn accepted_ple_source_waits_for_quiet_on_success_failure_and_cancel() {
        for (cancelled, failed) in [(false, false), (true, false), (false, true), (true, true)] {
            let fills = Arc::new(Filler::new().fills);
            fills.ple_round.store(7, Ordering::Release);
            let source = fills.source.stage_ple(7, 512).unwrap();
            assert!(fills.source.ple_staged());
            let nodes = [Node {
                device: 0,
                op: source.op(),
                after: &[],
            }];
            let mut task = Step::<1>::new(763, &nodes, &[]).unwrap();
            let mut queue = CpuQueue::<1>::new();
            let (mut device, mut worker) = queue.split().unwrap();
            task.post_ready(&mut [&mut device]).unwrap();
            assert!(
                fills.source.ple_staged(),
                "acceptance alone cannot start a reader before worker execution"
            );
            if cancelled {
                task.cancel();
                assert_eq!(task.status(), Status::Draining);
            }
            std::thread::scope(|scope| {
                let f = fills.clone();
                let thread = scope.spawn(move || {
                    assert!(worker.run_one(&mut Execute(f)));
                });
                while fills.requested.load(Ordering::Acquire) == 0 {
                    std::thread::yield_now();
                }
                assert!(!fills.source.ple_staged());
                if failed {
                    fills.failed.store(1, Ordering::Release);
                }
                // Emulate a PLE reader report before its final lane fences.
                // The test supplies no PLE payload or arithmetic stand-in.
                fills.ple_ready.store(7, Ordering::Release);
                assert!(device.poll().unwrap().is_none());
                assert!(!task.is_drained());
                fills.ple_quiet.store(7, Ordering::Release);
                thread.join().unwrap();
                let done = device.poll().unwrap().unwrap();
                assert_eq!(
                    done.result,
                    if failed { Err(Error::Engine) } else { Ok(()) }
                );
                task.complete(0, done).unwrap();
                assert!(task.is_drained());
                assert_eq!(
                    task.status(),
                    if failed {
                        Status::Failed(Error::Engine)
                    } else if cancelled {
                        Status::Cancelled
                    } else {
                        Status::Complete
                    }
                );
            });
            let filler = Filler {
                fills: Arc::try_unwrap(fills).ok().unwrap(),
                ..Filler::new()
            };
            if cancelled || failed {
                unsafe { filler.abandon_prompt_source(source) }.unwrap();
            } else {
                assert_eq!(
                    unsafe { filler.claim_prompt_source(source) },
                    Err(Error::State),
                    "PLE is not an Expert fill"
                );
                unsafe { filler.finish_prompt_inputs(source) }.unwrap();
            }
            assert!(filler.fills.source.idle());
            assert_eq!(filler.ple_count.get(), 0);
        }
    }
    #[test]
    fn abandoning_unposted_ple_clears_rows_without_io() {
        let filler = Filler::new();
        filler.ple_count.set(16);
        let source = filler.fills.source.stage_ple(1, 1).unwrap();
        assert_eq!(
            unsafe { filler.finish_prompt_inputs(source) },
            Err(Error::State)
        );
        unsafe { filler.abandon_prompt_source(source) }.unwrap();
        assert_eq!(filler.ple_count.get(), 0);
        assert_eq!(filler.ple_cursor.get(), 0);
        assert_eq!(filler.fills.requested.load(Ordering::Acquire), 0);
        assert!(!filler.fills.source.ple_staged());
    }
    #[test]
    fn accepted_source_op_drains_disk_lanes_on_success_failure_and_cancel() {
        for (cancelled, failed) in [(false, false), (true, false), (false, true), (true, true)] {
            let fills = Arc::new(Filler::new().fills);
            let source = fills.source.stage(3, &[7, 13], 512).unwrap();
            let nodes = [Node {
                device: 0,
                op: source.op(),
                after: &[],
            }];
            let mut task = Step::<1>::new(761, &nodes, &[]).unwrap();
            let mut queue = CpuQueue::<1>::new();
            let (mut device, mut worker) = queue.split().unwrap();
            task.post_ready(&mut [&mut device]).unwrap();
            assert_eq!(fills.requested.load(Ordering::Acquire), 0);
            if cancelled {
                task.cancel();
                assert_eq!(task.status(), Status::Draining);
            }
            std::thread::scope(|scope| {
                let f = fills.clone();
                let thread = scope.spawn(move || {
                    assert!(worker.run_one(&mut Execute(f)));
                });
                while fills.requested.load(Ordering::Acquire) == 0 {
                    std::thread::yield_now();
                }
                let generation = fills.requested.load(Ordering::Acquire);
                if failed {
                    fills.failed.store(1, Ordering::Relaxed);
                }
                // Emulate a reader report before its last outstanding lane.
                // No numerical kernel or source payload is emulated by this Op.
                fills.filled.store(generation, Ordering::Release);
                assert_eq!(fills.source.state.load(Ordering::Acquire), RUNNING);
                assert!(device.poll().unwrap().is_none());
                assert!(!task.is_drained());
                assert_eq!(fills.source.clear(source), Err(Error::State));
                fills.quiet.store(generation, Ordering::Release);
                thread.join().unwrap();
                let completion = device.poll().unwrap().unwrap();
                assert_eq!(
                    completion.result,
                    if failed { Err(Error::Engine) } else { Ok(()) }
                );
                task.complete(0, completion).unwrap();
                assert!(task.is_drained());
                assert_eq!(
                    task.status(),
                    if failed {
                        Status::Failed(Error::Engine)
                    } else if cancelled {
                        Status::Cancelled
                    } else {
                        Status::Complete
                    }
                );
            });
            let filler = Filler {
                fills: Arc::try_unwrap(fills).ok().unwrap(),
                ..Filler::new()
            };
            if cancelled || failed {
                unsafe { filler.abandon_prompt_source(source) }.unwrap();
            } else {
                // The actual CPU completion was consumed before this claim.
                let request = unsafe { filler.claim_prompt_source(source) }.unwrap();
                assert_eq!(filler.prompt_ready(request), Ok(true));
                assert_eq!(
                    unsafe { filler.claim_prompt_source(source) },
                    Err(Error::State)
                );
                unsafe { filler.end_prompt(request) }.unwrap();
            }
        }
    }
}
