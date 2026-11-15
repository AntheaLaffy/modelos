// SPDX-License-Identifier: MIT
//! Request identities and row ownership, carried as Instance data.
//! Records may embed payloads after Row; all queries leave payloads untouched.
use core::mem::{align_of, size_of};
/// One stored record's request identity and row ownership; C layout.
#[repr(C)]
pub struct Row {
    used: u8,
    live: u8,
    slotted: u8,
    reserved: u8,
    bank: u32,
    slot: u32,
    generation: u32,
    request: u32,
}
struct Table {
    base: *const u8,
    stride: usize,
    count: usize,
}
impl Table {
    unsafe fn new(base: *const u8, stride: usize, count: u32) -> Result<Self, i32> {
        let count = count as usize;
        if count == 0 {
            return Ok(Self {
                base,
                stride,
                count,
            });
        }
        let end = stride
            .checked_mul(count - 1)
            .and_then(|n| n.checked_add(size_of::<Row>()))
            .ok_or(-22)?;
        if base.is_null()
            || stride < size_of::<Row>()
            || stride % align_of::<Row>() != 0
            || base as usize % align_of::<Row>() != 0
            || end > isize::MAX as usize
            || (base as usize).checked_add(end).is_none()
            || count > i32::MAX as usize
        {
            return Err(-22);
        }
        Ok(Self {
            base,
            stride,
            count,
        })
    }
    unsafe fn row(&self, index: usize) -> &Row {
        &*self.base.add(index * self.stride).cast::<Row>()
    }
    unsafe fn find(&self, mut test: impl FnMut(&Row) -> bool) -> i32 {
        for i in 0..self.count {
            if test(self.row(i)) {
                return i as i32;
            }
        }
        -1
    }
}
/// `mos_request_rows_find`: index of the row matching slot, generation and
/// request, or -1.
pub unsafe extern "C" fn mos_request_rows_find(
    base: *const u8,
    stride: usize,
    count: u32,
    slot: u32,
    generation: u32,
    request: u32,
) -> i32 {
    let t = match Table::new(base, stride, count) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    t.find(|r| r.used != 0 && r.slot == slot && r.generation == generation && r.request == request)
}
/// `mos_request_rows_empty`: index of the first unused row, or -1.
pub unsafe extern "C" fn mos_request_rows_empty(base: *const u8, stride: usize, count: u32) -> i32 {
    let t = match Table::new(base, stride, count) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    t.find(|r| r.used == 0)
}
/// `mos_request_rows_any`: 1 when any row is used, 0 when none is.
pub unsafe extern "C" fn mos_request_rows_any(base: *const u8, stride: usize, count: u32) -> i32 {
    let t = match Table::new(base, stride, count) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    if t.find(|r| r.used != 0) >= 0 {
        1
    } else {
        0
    }
}
/// `mos_request_rows_live`: 1 when any used row is live and slotted, else 0.
pub unsafe extern "C" fn mos_request_rows_live(base: *const u8, stride: usize, count: u32) -> i32 {
    let t = match Table::new(base, stride, count) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    if t.find(|r| r.used != 0 && r.live != 0 && r.slotted != 0) >= 0 {
        1
    } else {
        0
    }
}
/// `mos_request_rows_bank`: the lowest bank no slotted row claims, or -1.
pub unsafe extern "C" fn mos_request_rows_bank(
    base: *const u8,
    stride: usize,
    count: u32,
    capacity: u32,
) -> i32 {
    let t = match Table::new(base, stride, count) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    // A bank returned to C must be representable in this signed result ABI.
    if capacity > i32::MAX as u32 {
        return -22;
    }
    for bank in 1..capacity {
        if t.find(|r| r.used != 0 && r.slotted != 0 && r.bank == bank) < 0 {
            return bank as i32;
        }
    }
    -1
}
#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
