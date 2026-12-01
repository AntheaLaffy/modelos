// SPDX-License-Identifier: MIT
//! A round's PLE rows: one CPU Op waits, across Pending turns, until the
//! reader decoded them and reached its quiet fence.
use super::{Fills, PROMPT_SOURCE};
use core::{
    sync::atomic::{AtomicU32, Ordering},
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
    ple_round: AtomicU32,
}
impl Task {
    pub const fn new() -> Self {
        Self {
            serial: AtomicU32::new(0),
            state: AtomicU32::new(IDLE),
            ple_round: AtomicU32::new(0),
        }
    }
    pub(super) fn state(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }
    pub fn idle(&self) -> bool {
        self.state.load(Ordering::Acquire) == IDLE
    }
    /// The Op that waits for the round's PLE rows (`round`) to decode.
    pub fn stage_ple(&self, round: u32, rows: u32) -> Result<Op<'static>> {
        if !self.idle() {
            return Err(Error::State);
        }
        if round == 0 || rows == 0 {
            return Err(Error::Invalid);
        }
        // Owner is serialized: no Op can post until this returns.
        self.ple_round.store(round, Ordering::Release);
        self.state.store(STAGED, Ordering::Release);
        Ok(Op::Cpu {
            kernel: PROMPT_SOURCE,
            args: u64::from(self.serial.fetch_add(1, Ordering::Relaxed) + 1),
            rows: Rows { first: 0, count: rows },
            producer: Producer::NONE,
            release: Release::NONE,
        })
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
            self.state.store(RUNNING, Ordering::Release);
        }
        // An error report does not fence other accepted disk writers.
        if fills.ple_quiet.load(Ordering::Acquire) != self.ple_round.load(Ordering::Relaxed) {
            return Poll::Pending;
        }
        self.state.store(DONE, Ordering::Release);
        Poll::Ready(self.done(fills))
    }
    /// The staged PLE rows were read without a failed read.
    pub fn done(&self, fills: &Fills) -> Result<()> {
        if self.state.load(Ordering::Acquire) != DONE {
            return Err(Error::State);
        }
        if fills.failed.load(Ordering::Acquire) != 0 {
            return Err(Error::Engine);
        }
        Ok(())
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
        let first = task.stage_ple(1, 3).unwrap();
        task.clear().unwrap();
        let second = task.stage_ple(1, 3).unwrap();
        let (Op::Cpu { args: a, .. }, Op::Cpu { args: b, .. }) = (first, second) else {
            panic!("a source is a CPU Op");
        };
        assert_ne!(a, b);
    }
}
