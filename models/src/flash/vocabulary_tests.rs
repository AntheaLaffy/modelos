// SPDX-License-Identifier: MIT
//! The MTP record staging and row selection the vocabulary exposes.
extern crate std;
use super::*;

#[test]
fn record_batches_leave_each_others_cells_and_padding_untouched() {
    let mut out = [-99; 32];
    write_mtp_records(&mut out[4..20], &[1, 2], 7, 3);
    assert_eq!(&out[4..20], &[1, 2, 7, 8, 2, 8, 8, 9, 2, 9, 7, 7, 7, 8, 8, 8]);
    let prior = out[4..20].to_vec();
    write_mtp_records(&mut out[20..28], &[3], 19, 3);
    assert_eq!(&out[20..28], &[3, 19, 20, 5, 20, 19, 19, 19]);
    assert_eq!(&out[4..20], prior);
    assert_eq!(&out[..4], &[-99; 4]);
    assert_eq!(&out[28..], &[-99; 4]);
}
