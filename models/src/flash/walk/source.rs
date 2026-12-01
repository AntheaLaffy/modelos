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

pub(super) struct Task {
    serial: AtomicU32,
    state: AtomicU32,
    fence: AtomicU32,
    ple_round: AtomicU32,
    started: AtomicU64,
}
impl Task {
    pub const fn new() -> Self {
        Self {
            serial: AtomicU32::new(0),
            state: AtomicU32::new(IDLE),
            fence: AtomicU32::new(0),
            ple_round: AtomicU32::new(0),
            started: AtomicU64::new(0),
        }
    }
    pub(super) fn state(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }
    pub fn idle(&self) -> bool {
        self.state.load(Ordering::Acquire) == IDLE
    }
    pub fn stage(&self, fills: &Fills, layer: u32, entries: &[u32], rows: u32) -> Result<Op<'static>> {
        if !self.idle() {
            return Err(Error::State);
        }
        if entries.len() > MAX_MISSES || rows == 0 {
            return Err(Error::Invalid);
        }
        fills.layer.store(layer, Ordering::Relaxed);
        fills.count.store(entries.len() as u32, Ordering::Relaxed);
        for (cell, &entry) in fills.entries.iter().zip(entries) {
            cell.store(entry, Ordering::Relaxed);
        }
        self.ple_round.store(0, Ordering::Relaxed);
        self.state.store(STAGED, Ordering::Release);
        Ok(Op::Cpu {
            kernel: PROMPT_SOURCE,
            args: u64::from(self.serial.fetch_add(1, Ordering::Relaxed) + 1),
            rows: Rows { first: 0, count: rows },
            producer: Producer::NONE,
            release: Release::NONE,
        })
    }
    pub fn stage_ple(&self, fills: &Fills, round: u32, rows: u32) -> Result<Op<'static>> {
        if round == 0 {
            return Err(Error::Invalid);
        }
        let source = self.stage(fills, 0, &[], rows)?;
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
        if self.state.load(Ordering::Acquire) == STAGED {
            if fills.failed.load(Ordering::Acquire) != 0 {
                self.state.store(DONE, Ordering::Release);
                return Poll::Ready(Err(Error::Engine));
            }
            self.started.store(round_clock(), Ordering::Relaxed);
            self.fence.store(fills.publish().fence, Ordering::Relaxed);
            self.state.store(RUNNING, Ordering::Release);
        }
        let ple = self.ple_round.load(Ordering::Relaxed);
        let quiet = if ple == 0 { &fills.quiet } else { &fills.ple_quiet };
        let target = if ple == 0 { self.fence.load(Ordering::Relaxed) } else { ple };
        // An error report does not fence other accepted disk writers.
        if quiet.load(Ordering::Acquire) != target {
            return Poll::Pending;
        }
        if ple == 0 {
            fills.spent_fill.fetch_add(
                round_clock().saturating_sub(self.started.load(Ordering::Relaxed)),
                Ordering::Relaxed,
            );
        }
        self.state.store(DONE, Ordering::Release);
        Poll::Ready(fills.complete(PromptFill {
            fence: self.fence.load(Ordering::Relaxed),
            layer: fills.layer.load(Ordering::Relaxed),
            count: fills.count.load(Ordering::Relaxed),
        }).map(|_| ()))
    }
    pub fn request(&self, fills: &Fills) -> Result<PromptFill> {
        if self.state.load(Ordering::Acquire) != DONE {
            return Err(Error::State);
        }
        if fills.failed.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        Ok(PromptFill {
            fence: self.fence.load(Ordering::Relaxed),
            layer: fills.layer.load(Ordering::Relaxed),
            count: fills.count.load(Ordering::Relaxed),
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_staged_source_names_a_different_op() {
        let filler = super::super::Filler::new();
        let task = &filler.fills.source;
        let first = task.stage(&filler.fills, 0, &[], 3).unwrap();
        task.clear().unwrap();
        let second = task.stage(&filler.fills, 0, &[], 3).unwrap();
        let (Op::Cpu { args: a, .. }, Op::Cpu { args: b, .. }) = (first, second) else {
            panic!("a source is a CPU Op");
        };
        assert_ne!(a, b);
    }
}
