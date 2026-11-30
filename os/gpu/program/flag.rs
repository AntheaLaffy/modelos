// SPDX-License-Identifier: MIT
//! A retained coherent producer flag, distinct from the native Step release.
use crate::gpu::{launch, Error, Result};
use crate::memory::state::transfer::MappedRange;
use crate::resources::{ExecutionResult, Producer, Release};
use core::sync::atomic::{AtomicU32, Ordering};

/// One producer epoch shared by CPU and GPU readers. This supplies ordering,
/// never the producer's success result or a Channel/Step completion ticket.
/// The enclosing Step retains both producer and consumer through drainage.
pub struct CoherentFlag<'a> {
    range: MappedRange<'a>,
    cpu: &'a AtomicU32,
    value: u32,
}
impl<'a> CoherentFlag<'a> {
    /// # Safety
    /// cpu aliases exactly range in SYS-coherent RAM after the actual MMU
    /// fence. Its sole producer writes value only after all of its data writes
    /// are system-visible. The flag stays in 0..2^31 without reset, unmap or
    /// reuse until every reader and writer drains, including cancellation and
    /// failure. Retain the real Object/assignment with this Mapping borrow.
    /// CPU aliases and GPU stores must support coherent aligned 32-bit access.
    pub unsafe fn after_prepare(
        range: MappedRange<'a>,
        cpu: &'a AtomicU32,
        value: u32,
    ) -> Result<Self> {
        launch::acquire_external_pushbuffer(range.address(), value)?;
        if range.bytes() != 4 || cpu.load(Ordering::Acquire) >= value {
            return Err(Error::Invalid);
        }
        Ok(Self { range, cpu, value })
    }
    /// # Safety
    /// Retain this flag/CPU alias and every producer through all accepted CPU
    /// and GPU Ops of the SAME Step. This descriptor uses the CPU alias, while
    /// the GPU acquire/release packets use range().address().
    pub unsafe fn cpu_producer(&self) -> ExecutionResult<Producer> {
        Producer::after_prepare(self.cpu, self.value)
    }
    /// # Safety
    /// As cpu_producer, with exactly one CPU producer Op for this epoch. Its
    /// result is separately collected even though completion releases X on Err.
    pub unsafe fn cpu_release(&self) -> ExecutionResult<Release> {
        Release::after_prepare(self.cpu, self.value)
    }
    pub fn range(&self) -> MappedRange<'a> {
        self.range
    }
    pub(super) fn pending(&self) -> bool {
        self.cpu.load(Ordering::Acquire) < self.value
    }

    pub(super) fn value(&self) -> u32 {
        self.value
    }
}

/// Two ports cannot use the same flag word while the Program is live.
pub(super) fn worker_ports_alias(workers: &[&CoherentFlag<'_>]) -> bool {
    workers.iter().enumerate().any(|(index, flag)| {
        workers[..index]
            .iter()
            .any(|other| flag.range().overlaps(other.range()))
    })
}
