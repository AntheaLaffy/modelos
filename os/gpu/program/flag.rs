// SPDX-License-Identifier: MIT
//! A retained coherent producer flag, distinct from the native Step release.
use crate::memory::state::transfer::MappedRange;

/// One producer epoch shared by CPU and GPU readers. This supplies ordering,
/// never the producer's success result or a Channel/Step completion ticket.
/// The enclosing Step retains both producer and consumer through drainage.
pub struct CoherentFlag<'a> {
    range: MappedRange<'a>,
    value: u32,
}
impl<'a> CoherentFlag<'a> {
    /// # Safety
    /// range names SYS-coherent RAM after the actual MMU fence. Its sole
    /// producer writes value only after all of its data writes are system-visible.
    /// The flag stays in 0..2^31 without reset, unmap or reuse until every reader
    /// and writer drains, including cancellation and failure. Retain the real
    /// Object/assignment with this Mapping borrow. GPU stores must support
    /// coherent aligned 32-bit access.
    pub unsafe fn after_prepare(range: MappedRange<'a>, value: u32) -> Self {
        Self { range, value }
    }
    pub fn range(&self) -> MappedRange<'a> {
        self.range
    }
    pub(super) fn value(&self) -> u32 {
        self.value
    }
}
