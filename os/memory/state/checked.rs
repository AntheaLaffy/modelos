// SPDX-License-Identifier: MIT
//! One address-boundary calculation for borrowed bank and Mapping views.
pub(super) fn va_end(address: u64, bytes: u64) -> Option<u64> {
    address.checked_add(bytes).filter(|&end| address != 0 && bytes != 0 && end <= 1 << 57)
}
