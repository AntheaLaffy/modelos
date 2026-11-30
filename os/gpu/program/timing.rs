// SPDX-License-Identifier: MIT
//! Two original CE timestamp reports in caller-charged coherent RAM.
use crate::gpu::{Error, Result};
use crate::memory::state::transfer::MappedRange;
use core::cell::UnsafeCell;
/// Each NVIDIA timestamp report writes 16 bytes; its second u64 is time in ns.
/// The payload is unspecified and never used as a completion condition.
#[derive(Clone, Copy)]
pub struct Timing<'a> {
    range: MappedRange<'a>,
    cpu: &'a [UnsafeCell<u64>; 4],
}
impl<'a> Timing<'a> {
    pub const BYTES: u64 = 32;
    /// Start report+release+acquire, then final acquire+report+release.
    pub(super) const PUSH_WORDS: usize = 44;
    /// # Safety
    /// cpu aliases these exact 32 coherent bytes after their real MMU fence.
    /// They are initialized, private and retained through the SAME Program's
    /// final SYS release, including cancellation/uncertainty. CPU writes and
    /// unrelated device writers are excluded while the Program is posted.
    pub unsafe fn after_mapping(
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u64>; 4],
    ) -> Result<Self> {
        if range.bytes() != Self::BYTES
            || range.address() & 15 != 0
            || cpu.as_ptr() as usize & 15 != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self { range, cpu })
    }
    pub fn range(self) -> MappedRange<'a> {
        self.range
    }
    /// Only the final Program fence grants CPU access. Reports alone neither
    /// complete an Op nor authorize staging/Mapping reuse.
    pub(crate) unsafe fn elapsed_ns_after_fence(self) -> Option<u64> {
        let start_ns = core::ptr::read_volatile(self.cpu[1].get());
        let end_ns = core::ptr::read_volatile(self.cpu[3].get());
        if start_ns == 0 {
            return None;
        }
        end_ns.checked_sub(start_ns)
    }
}
