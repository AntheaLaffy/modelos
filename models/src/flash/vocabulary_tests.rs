// SPDX-License-Identifier: MIT
//! The MTP record staging and row selection the vocabulary exposes.
extern crate std;
use super::*;
use std::vec;

#[test]
fn draft_rows_skip_only_unreachable_cells() {
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let g = model.geometry();
    let mut rows = mtp::Batches::plan(&g, 100, 17, 20, 64 << 20, None, true).unwrap();
    let first = rows.next().unwrap();
    assert_eq!((first.first, first.rows, first.position), (3, 97, 20));
    assert!(rows.next().is_none());
}

#[test]
fn records_hold_tokens_then_steps_then_positions_per_row() {
    let heads = 3;
    let mut out = vec![0i32; (heads + 5) * 2];
    write_mtp_records(&mut out, &[10, 20], 8, heads as u32);
    assert_eq!(&out[..2], &[10, 20]);
    assert_eq!(&out[2..6], &[8, 9, 2, 9]);
    assert_eq!(&out[6..10], &[9, 10, 2, 10]);
    assert_eq!(&out[10..13], &[8, 8, 8]);
    assert_eq!(&out[13..16], &[9, 9, 9]);
}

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
