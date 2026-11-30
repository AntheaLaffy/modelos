// SPDX-License-Identifier: MIT
//! Checked storage arithmetic for generic Version and copy metadata.
use core::mem::{align_of, size_of};
type Result<T> = core::result::Result<T, i32>;
const INVALID: i32 = -22;
pub(crate) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(INVALID)
}
pub(crate) fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(INVALID)
}
pub(crate) fn overlap(a: u64, n: u64, b: u64, m: u64) -> bool {
    n != 0 && m != 0 && (a as u128) < b as u128 + m as u128 && (b as u128) < a as u128 + n as u128
}
pub(super) fn va_end(address: u64, bytes: u64) -> Option<u64> {
    address.checked_add(bytes).filter(|&end| address != 0 && bytes != 0 && end <= 1 << 57)
}
pub(crate) fn storage<T>(p: *const T, n: u64) -> Result<()> {
    let address = p as usize as u64;
    let bytes = mul(n, size_of::<T>() as u64)?;
    if n != 0
        && (address == 0
            || address % align_of::<T>() as u64 != 0
            || address.checked_add(bytes).is_none()
            || bytes > isize::MAX as u64)
    {
        return Err(INVALID);
    }
    Ok(())
}
