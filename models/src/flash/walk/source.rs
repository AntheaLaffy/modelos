// SPDX-License-Identifier: MIT
//! A prompt fill starts on an accepted CPU Op and retains that ticket across
//! Pending turns until every source reader reaches its quiet generation.
use super::{round_clock, Fills, PromptFill, MAX_MISSES, PROMPT_SOURCE};
use core::{
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
    task::Poll,
};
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
    started: AtomicU64,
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
            started: AtomicU64::new(0),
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
    pub fn run(&self, fills: &Fills, args: u64) -> Poll<Result<()>> {
        if args != u64::from(self.epoch.load(Ordering::Acquire)) {
            return Poll::Ready(Err(Error::State));
        }
        if !matches!(self.state.load(Ordering::Acquire), STAGED | RUNNING) {
            return Poll::Ready(Err(Error::State));
        }
        let ple = self.ple_round.load(Ordering::Relaxed);
        let result = (|| {
            match self.state.load(Ordering::Acquire) {
                STAGED => {
                    self.state
                        .compare_exchange(STAGED, RUNNING, Ordering::AcqRel, Ordering::Acquire)
                        .map_err(|_| Error::State)?;
                    self.started.store(round_clock(), Ordering::Relaxed);
                    let count = self.count.load(Ordering::Relaxed) as usize;
                    let entries: [u32; MAX_MISSES] =
                        core::array::from_fn(|i| self.entries[i].load(Ordering::Relaxed));
                    let request =
                        fills.begin(self.layer.load(Ordering::Relaxed), &entries[..count])?;
                    self.generation.store(request.generation, Ordering::Release);
                }
                RUNNING => {}
                _ => return Err(Error::State),
            }
            let generation = self.generation.load(Ordering::Acquire);
            // A reader's report, including an error, does not fence its other
            // lanes. Keep this exact worker ticket until the quiet generation.
            if ple != 0 {
                if fills.ple_quiet.load(Ordering::Acquire) != ple {
                    return Ok(false);
                }
                return if fills.failed.load(Ordering::Acquire) == 0 {
                    Ok(true)
                } else {
                    Err(Error::Engine)
                };
            }
            if fills.quiet.load(Ordering::Acquire) != generation {
                return Ok(false);
            }
            if !fills.complete(PromptFill {
                generation,
                layer: self.layer.load(Ordering::Relaxed),
                count: self.count.load(Ordering::Relaxed),
            })? {
                return Err(Error::State);
            }
            Ok(true)
        })();
        if result == Ok(false) {
            return Poll::Pending;
        }
        let result = result.map(|_| ());
        if ple == 0 {
            fills.spent_fill.fetch_add(
                round_clock().saturating_sub(self.started.load(Ordering::Relaxed)),
                Ordering::Relaxed,
            );
        }
        self.error
            .store(u32::from(result.is_err()), Ordering::Relaxed);
        self.state.store(DONE, Ordering::Release);
        Poll::Ready(result)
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
    struct Execute<'a>(&'a Fills);
    impl CpuKernels for Execute<'_> {
        fn run(&mut self, kernel: u64, args: u64, _: Rows) -> core::task::Poll<Result<()>> {
            assert_eq!(kernel, PROMPT_SOURCE);
            self.0.source.run(self.0, args)
        }
    }
    #[test]
    fn unposted_sources_abandon_without_io_or_disturbing_the_startup_probe() {
        for ple in [false, true] {
            let filler = Filler::new();
            filler.inflight.set(3);
            filler.probe_pending.set(true);
            filler.ple_base.set(4096);
            let rows = [0; crate::flash::ple::HEADS];
            let mut output = [17.; crate::flash::ple::HEADS * crate::flash::ple::HEAD_DIM];
            let source = if ple {
                filler.begin_ple(&rows, output.as_mut_ptr()).unwrap();
                let source = filler
                    .fills
                    .source
                    .stage_ple(filler.fills.ple_round.load(Ordering::Acquire), 1)
                    .unwrap();
                assert_eq!(
                    unsafe { filler.finish_prompt_inputs(source) },
                    Err(Error::State)
                );
                source
            } else {
                filler.fills.source.stage(3, &[7, 13], 512).unwrap()
            };
            assert_eq!(filler.fills.requested.load(Ordering::Acquire), 0);
            unsafe { filler.abandon_prompt_source(source) }.unwrap();
            assert!(filler.fills.source.idle());
            assert_eq!(filler.ple_count.get(), 0);
            assert_eq!(filler.ple_cursor.get(), 0);
            assert_eq!(filler.inflight.get(), 3);
            assert!(filler.probe_pending.get());
            assert!(output.iter().all(|&v| v == 17.));
            let current = filler.fills.source.stage(0, &[], 512).unwrap();
            assert_ne!(source.epoch, current.epoch);
            assert_eq!(
                filler
                    .fills
                    .source
                    .run(&filler.fills, u64::from(source.epoch)),
                Poll::Ready(Err(Error::State))
            );
            assert_eq!(filler.fills.requested.load(Ordering::Acquire), 0);
            assert_eq!(
                filler
                    .fills
                    .source
                    .run(&filler.fills, u64::from(current.epoch)),
                Poll::Ready(Ok(()))
            );
            let request = filler.fills.source.request(current).unwrap();
            assert_eq!(request.count, 0);
            assert_eq!(
                filler.fills.quiet.load(Ordering::Acquire),
                request.generation
            );
            filler.fills.source.clear(current).unwrap();
        }
    }
    #[test]
    fn pending_sources_keep_the_same_ticket_and_release_only_after_quiet() {
        for ple in [false, true] {
            for (cancelled, failed) in [(false, false), (true, false), (false, true), (true, true)]
            {
                let filler = Filler::new();
                let fills = &filler.fills;
                let source = if ple {
                    fills.ple_round.store(7, Ordering::Release);
                    fills.source.stage_ple(7, 512).unwrap()
                } else {
                    fills.source.stage(3, &[7, 13], 512).unwrap()
                };
                let release = AtomicU32::new(0);
                let mut op = source.op();
                let Op::Cpu { release: flag, .. } = &mut op else {
                    unreachable!()
                };
                *flag = unsafe { Release::after_prepare(&release, 11) }.unwrap();
                let nodes = [Node {
                    device: 0,
                    op,
                    after: &[],
                }];
                let mut task = Step::<1>::new(763, &nodes, &[]).unwrap();
                let mut queue = CpuQueue::<1>::new();
                let (mut device, mut worker) = queue.split().unwrap();
                task.post_ready(&mut [&mut device]).unwrap();
                assert_eq!(fills.requested.load(Ordering::Acquire), 0);
                if cancelled {
                    task.cancel();
                }
                let mut kernel = Execute(fills);
                assert!(!worker.run_one(&mut kernel));
                let generation = fills.requested.load(Ordering::Acquire);
                assert_ne!(generation, 0);
                assert!(!worker.run_one(&mut kernel));
                assert_eq!(fills.requested.load(Ordering::Acquire), generation);
                assert_eq!(fills.source.state(), RUNNING);
                assert_eq!(fills.source.clear(source), Err(Error::State));
                if failed {
                    fills.failed.store(1, Ordering::Release);
                }
                // Source payload/math is not emulated: these are only the
                // reader report and its later, independent lane fence.
                if ple {
                    fills.ple_ready.store(7, Ordering::Release);
                } else {
                    fills.filled.store(generation, Ordering::Release);
                }
                assert!(!worker.run_one(&mut kernel));
                assert_eq!(release.load(Ordering::Acquire), 0);
                assert!(device.poll().unwrap().is_none());
                assert!(!task.is_drained());
                if ple {
                    fills.ple_quiet.store(7, Ordering::Release);
                } else {
                    fills.quiet.store(generation, Ordering::Release);
                }
                assert!(worker.run_one(&mut kernel));
                assert_eq!(release.load(Ordering::Acquire), 11);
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
                if cancelled || failed {
                    unsafe { filler.abandon_prompt_source(source) }.unwrap();
                } else if ple {
                    assert_eq!(
                        unsafe { filler.claim_prompt_source(source) },
                        Err(Error::State)
                    );
                    unsafe { filler.finish_prompt_inputs(source) }.unwrap();
                } else {
                    let request = unsafe { filler.claim_prompt_source(source) }.unwrap();
                    assert_eq!(filler.prompt_ready(request), Ok(true));
                    assert_eq!(
                        unsafe { filler.claim_prompt_source(source) },
                        Err(Error::State)
                    );
                    unsafe { filler.end_prompt(request) }.unwrap();
                }
                assert!(fills.source.idle());
            }
        }
    }
}
