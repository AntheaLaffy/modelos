// SPDX-License-Identifier: MIT
//! Original GGML metadata ABI, independently evaluated on the CPU.
use modelos_core::{gpu::Error};
use modelos_models::{flash::mmq::{fast_divisor, q8_bytes}};
#[test]
fn original_fast_divisor_represents_exact_u32_division() {
    for d in [1, 2, 3, 7, 16, 127, 640, 2560, 65537, 0x80000001, u32::MAX] {
        let [mp, l, stored] = fast_divisor(d).unwrap();
        assert_eq!(stored, d);
        for n in [0, 1, 17, 65535, 0x7fffffff, 0xfffffffe, u32::MAX] {
            let hi = (u64::from(n) * u64::from(mp)) >> 32;
            assert_eq!(((u64::from(n) + hi) >> l) as u32, n / d, "n={n} d={d}");
        }
    }
    assert_eq!(fast_divisor(0), Err(Error::Invalid));
}
#[test]
fn original_q8_pitch_and_tail_are_charged_without_truncation() {
    assert_eq!(q8_bytes(80, 2560), Ok(248832));
    assert_eq!(q8_bytes(80, 640), Ok(110592));
    assert_eq!(q8_bytes(0, 640), Err(Error::Invalid));
    assert_eq!(q8_bytes(u32::MAX, u32::MAX), Err(Error::Bounds));
}
