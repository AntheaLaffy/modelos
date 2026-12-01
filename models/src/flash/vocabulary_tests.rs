// SPDX-License-Identifier: MIT
//! The MTP record staging and row selection the vocabulary exposes.
extern crate std;
use super::*;
use std::vec;

#[test]
fn all_rows_start_at_zero_and_skip_nothing() {
    let rows = MtpRows::all(7);
    assert_eq!((rows.first, rows.end, rows.first_needed), (0, 7, 0));
}

#[test]
fn records_hold_tokens_then_steps_then_positions_per_row() {
    let heads = 3;
    let mut out = vec![0i32; (heads + 5) * 2];
    write_mtp_records(&mut out, &[10, 20], 8, heads as u32).unwrap();
    assert_eq!(&out[..2], &[10, 20]);
    assert_eq!(&out[2..6], &[8, 9, 2, 9]);
    assert_eq!(&out[6..10], &[9, 10, 2, 10]);
    assert_eq!(&out[10..13], &[8, 8, 8]);
    assert_eq!(&out[13..16], &[9, 9, 9]);
}

#[test]
fn records_refuse_a_wrong_shape_or_out_of_range_value() {
    let mut out = vec![0i32; 8];
    assert!(write_mtp_records(&mut out, &[1], 0, 3).is_ok());
    assert!(matches!(
        write_mtp_records(&mut out, &[1], 0, 0),
        Err(gpu::Error::Invalid)
    ));
    assert!(matches!(
        write_mtp_records(&mut out, &[], 0, 3),
        Err(gpu::Error::Invalid)
    ));
    assert!(matches!(
        write_mtp_records(&mut out[..7], &[1], 0, 3),
        Err(gpu::Error::Invalid)
    ));
    assert!(matches!(
        write_mtp_records(&mut out, &[i32::MAX as u32 + 1], 0, 3),
        Err(gpu::Error::Invalid)
    ));
    assert!(matches!(
        write_mtp_records(&mut out, &[1], i32::MAX as u32, 3),
        Err(gpu::Error::Invalid)
    ));
    assert!(matches!(
        write_mtp_records(&mut out, &[1], u32::MAX, 3),
        Err(gpu::Error::Bounds)
    ));
}
