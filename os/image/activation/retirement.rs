// SPDX-License-Identifier: MIT
//! Resource retirement shared by the original Image stages. Actual map Steps
//! precede backing release; every refusal returns ownership to the same field.
use crate::{
    gpu::device::space::{Allocation, Retirement, Space},
    platform::objects::RamBuffer,
    Error, Result,
};
/// # Safety
/// The caller detached every old model reader. `slots` remains in its original
/// charged frame through all MMU operations and uncertain completions.
pub(super) unsafe fn allocations(
    slots: *mut Allocation,
    cursor: &mut usize,
    space: &mut Space<'_>,
    next: &mut u64,
    last: &mut Option<Retirement>,
) -> Result<bool> {
    if *cursor != 0 {
        if (*slots.add(*cursor - 1)).retire(space, next, last)? {
            *cursor -= 1;
        }
        return Ok(false);
    }
    Ok(true)
}
/// # Safety
/// Every original CPU/device/mapping user has actually drained or retired.
pub(super) unsafe fn buffer(slot: &mut Option<RamBuffer>) -> Result<()> {
    if let Some(owner) = slot.take() {
        if let Err((_error, owner)) = owner.retire() {
            *slot = Some(owner);
            return Err(Error::Engine);
        }
    }
    Ok(())
}
