// SPDX-License-Identifier: MIT
//! A prompt fill starts on an accepted CPU Op and retains that ticket across
//! Pending turns until every source reader reaches its quiet fence.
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
    rows: u32,
}
impl PromptSource {
    pub fn op(self) -> Op<'static> {
        Op::Cpu {
            kernel: PROMPT_SOURCE,
            args: 0,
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
    state: AtomicU32,
    layer: AtomicU32,
    count: AtomicU32,
    entries: [AtomicU32; MAX_MISSES],
    fence: AtomicU32,
    ple_round: AtomicU32,
    error: AtomicU32,
    started: AtomicU64,
}
impl Task {
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(IDLE),
            layer: AtomicU32::new(0),
            count: AtomicU32::new(0),
            entries: [const { AtomicU32::new(0) }; MAX_MISSES],
            fence: AtomicU32::new(0),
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

        self.layer.store(layer, Ordering::Relaxed);
        self.count.store(entries.len() as u32, Ordering::Relaxed);
        for (cell, &entry) in self.entries.iter().zip(entries) {
            cell.store(entry, Ordering::Relaxed);
        }
        self.fence.store(0, Ordering::Relaxed);
        self.ple_round.store(0, Ordering::Relaxed);
        self.error.store(0, Ordering::Relaxed);

        self.state.store(STAGED, Ordering::Release);
        Ok(PromptSource { rows })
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
    pub fn ple(&self) -> Result<Option<u32>> {
        if self.idle() {
            return Err(Error::State);
        }
        let round = self.ple_round.load(Ordering::Acquire);
        Ok((round != 0).then_some(round))
    }
    pub fn ple_staged(&self) -> bool {
        self.ple_round.load(Ordering::Acquire) != 0 && self.state.load(Ordering::Acquire) == STAGED
    }
    pub fn run(&self, fills: &Fills) -> Poll<Result<()>> {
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
                    self.fence.store(request.fence, Ordering::Release);
                }
                RUNNING => {}
                _ => return Err(Error::State),
            }
            let fence = self.fence.load(Ordering::Acquire);
            // A reader's report, including an error, does not fence its other
            // lanes. Keep this exact worker ticket until the quiet fence.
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
            if fills.quiet.load(Ordering::Acquire) != fence {
                return Ok(false);
            }
            if !fills.complete(PromptFill {
                fence,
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
    pub fn request(&self) -> Result<PromptFill> {
        if self.state.load(Ordering::Acquire) != DONE {
            return Err(Error::State);
        }
        if self.error.load(Ordering::Relaxed) != 0 {
            return Err(Error::Engine);
        }
        Ok(PromptFill {
            fence: self.fence.load(Ordering::Relaxed),
            layer: self.layer.load(Ordering::Relaxed),
            count: self.count.load(Ordering::Relaxed),
        })
    }
    pub fn clear(&self) -> Result<()> {
        if !matches!(self.state.load(Ordering::Acquire), STAGED | DONE) {
            return Err(Error::State);
        }
        self.state.store(IDLE, Ordering::Release);
        Ok(())
    }
}
