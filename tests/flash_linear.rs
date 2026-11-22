// SPDX-License-Identifier: MIT
//! Original Flash CUTLASS parameter ABI; no device execution or new math.
use modelos_core::gpu::Error;
use modelos_models::flash::linear::{
    Matrix, Precision, BF16_NARROW, BF16_WIDE, F16_NARROW, F16_WIDE,
};
fn matrix() -> Matrix {
    Matrix {
        precision: Precision::Bf16,
        rows: 129,
        columns: 256,
        depth: 2560,
        input: 0x100000,
        input_stride: 2568,
        weight: 0x20000000,
        output: 0x30000000,
        output_stride: 264,
        accumulate: false,
    }
}
fn word(p: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(p[i..i + 4].try_into().unwrap())
}
fn signed(p: &[u8], i: usize) -> i64 {
    i64::from_le_bytes(p[i..i + 8].try_into().unwrap())
}
#[test]
fn original_unsplit_rows_strides_epilogue_and_datatypes() {
    for precision in [Precision::Bf16, Precision::F16] {
        let mut m = matrix();
        m.precision = precision;
        for (columns, narrow) in [(256, false), (124, true)] {
            m.columns = columns;
            m.accumulate = narrow;
            let l = m.build().unwrap();
            assert_eq!(
                l.index,
                match (precision, narrow) {
                    (Precision::Bf16, false) => BF16_WIDE,
                    (Precision::Bf16, true) => BF16_NARROW,
                    (Precision::F16, false) => F16_WIDE,
                    _ => F16_NARROW,
                }
            );
            assert_eq!(
                (
                    word(&l.parameters, 0),
                    word(&l.parameters, 4),
                    word(&l.parameters, 8)
                ),
                (129, columns, 2560)
            );
            assert_eq!(
                (
                    word(&l.parameters, 20),
                    word(&l.parameters, 32),
                    word(&l.parameters, 36)
                ),
                (1, 1, 2560)
            );
            assert_eq!(signed(&l.parameters, 56), 2568);
            assert_eq!(signed(&l.parameters, 72), 128 - 24 * 2568);
            assert_eq!(
                signed(&l.parameters, 104),
                128 - if narrow { 24 * 2560 } else { 56 * 2560 }
            );
            assert_eq!(
                (word(&l.parameters, 248), word(&l.parameters, 252)),
                (1f32.to_bits(), if narrow { 1f32.to_bits() } else { 0 })
            );
            assert_eq!(&l.parameters[40..56], &[0; 16]);
            assert_eq!(l.grid, [6, 1, 1]);
        }
    }
}
#[test]
fn rejects_incomplete_or_overflowing_operand_views() {
    for case in 0..7 {
        let mut m = matrix();
        match case {
            0 => m.rows = 0,
            1 => m.columns = 0,
            2 => m.depth = 7,
            3 => m.input_stride = 2552,
            4 => m.output_stride = 252,
            5 => m.rows = u32::MAX,
            _ => m.output = (1 << 57) - 16,
        };
        assert!(m.build().is_err());
    }
    let mut m = matrix();
    m.input += 1;
    assert_eq!(m.build().err(), Some(Error::Bounds));
}
