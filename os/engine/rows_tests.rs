// SPDX-License-Identifier: MIT
//! Rows: the data a Step moves between Ops.
use super::*;
#[repr(C)]
struct Request {
    row: Row,
    payload: [u64; 3],
}
fn empty() -> Request {
    Request {
        row: Row {
            used: 0,
            live: 0,
            slotted: 0,
            reserved: 0,
            bank: 0,
            slot: 0,
            generation: 0,
            request: 0,
        },
        payload: [7, 11, 19],
    }
}
#[test]
fn generation_and_request_identity_ignore_retired_records() {
    unsafe {
        let mut requests: [Request; 65] = core::array::from_fn(|_| empty());
        requests[48].row = Row {
            used: 1,
            live: 0,
            slotted: 0,
            reserved: 0,
            bank: 0,
            slot: 12,
            generation: 3,
            request: 99,
        };
        let stride = size_of::<Request>();
        let base = requests.as_ptr().cast();
        assert_eq!(mos_request_rows_find(base, stride, 65, 12, 3, 99), 48);
        assert_eq!(mos_request_rows_find(base, stride, 65, 12, 4, 99), -1);
        assert_eq!(mos_request_rows_find(base, stride, 65, 12, 3, 100), -1);
        assert_eq!(mos_request_rows_empty(base, stride, 65), 0);
        assert_eq!(mos_request_rows_any(base, stride, 65), 1);
        requests[48].row.used = 0;
        let base = requests.as_ptr().cast();
        assert_eq!(mos_request_rows_find(base, stride, 65, 12, 3, 99), -1);
        assert_eq!(mos_request_rows_any(base, stride, 65), 0);
        assert!(requests.iter().all(|r| r.payload == [7, 11, 19]));
    }
}
#[test]
fn inactive_slotted_rows_hold_banks_until_retirement() {
    unsafe {
        let mut requests = [empty(), empty(), empty(), empty(), empty()];
        for (i, r) in requests.iter_mut().enumerate() {
            r.row.used = 1;
            r.row.slotted = 1;
            r.row.bank = i as u32 + 1;
        }
        let base = requests.as_ptr().cast();
        let stride = size_of::<Request>();
        assert_eq!(mos_request_rows_live(base, stride, 5), 0);
        assert_eq!(mos_request_rows_bank(base, stride, 5, 6), -1);
        assert_eq!(mos_request_rows_bank(base, stride, 5, 9), 6);
        requests[2].row.live = 1;
        let base = requests.as_ptr().cast();
        assert_eq!(mos_request_rows_live(base, stride, 5), 1);
        requests[2].row.used = 0;
        let base = requests.as_ptr().cast();
        assert_eq!(mos_request_rows_bank(base, stride, 5, 6), 3);
        assert_eq!(mos_request_rows_live(base, stride, 5), 0);
    }
}
#[test]
fn invalid_record_extents_are_rejected_and_empty_tables_are_valid() {
    unsafe {
        let request = empty();
        let base = (&request as *const Request).cast();
        assert_eq!(
            mos_request_rows_find(base, size_of::<Row>() - 1, 1, 0, 0, 0),
            -22
        );
        assert_eq!(
            mos_request_rows_any(core::ptr::null(), size_of::<Row>(), 1),
            -22
        );
        assert_eq!(mos_request_rows_any(base, usize::MAX - 3, 4), -22);
        assert_eq!(mos_request_rows_any(core::ptr::null(), 0, 0), 0);
        assert_eq!(mos_request_rows_empty(core::ptr::null(), 0, 0), -1);
    }
}
