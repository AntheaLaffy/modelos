// SPDX-License-Identifier: MIT
//! A retained coherent producer flag, distinct from the native Step release.
use crate::memory::state::transfer::MappedRange;
use crate::gpu::{ launch, Error, Result};
use core::sync::atomic::{AtomicU32, Ordering};
use crate::resources::{Producer, Release, ExecutionResult};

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
    pub fn value(&self) -> u32 {
        self.value
    }
    /// One readiness observation for the existing worker/owner wait mechanism.
    /// A flag from a reset/wrapped epoch is refused, never interpreted as ready.
    pub fn ready(&self) -> Result<bool> {
        let value = self.cpu.load(Ordering::Acquire);
        if value >= 1 << 31 {
            return Err(Error::Invalid);
        }
        Ok(value >= self.value)
    }
    /// Publish CPU producer completion, also when its separately held result
    /// is failure. This lets accepted GPU consumers drain; it does not permit
    /// the owner to publish output/Version/Commit after a failed producer.
    ///
    /// # Safety
    /// All producer writes are complete and system-visible. The caller is the
    /// sole producer, and the Step retains their backing through all readers.
    pub unsafe fn complete(&self) -> Result<()> {
        let before = self.cpu.load(Ordering::Acquire);
        if before >= self.value {
            return Err(Error::Invalid);
        }
        self.cpu
            .compare_exchange(before, self.value, Ordering::Release, Ordering::Relaxed)
            .map(|_| ())
            .map_err(|_| Error::Busy)
    }
}
