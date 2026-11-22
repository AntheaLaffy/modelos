// SPDX-License-Identifier: MIT
//! Flash's PLE rows: the per-layer token embeddings a window reads in its
//! `ple` port, 16 rows a token and 160 values a row, as the original reads
//! them (Strata `src/kernels/ngram.cpp`, `ngram_rows` and `PleTable`).
//!
//! The row numbers hash the token with its two predecessors (2-grams and
//! 3-grams, eight heads each). Each row is one IQ4_NL row (90 bytes) of the
//! 320,001,536-row table, which the Image names as a source object on the
//! weight source disk.

/// Rows a token reads, and values a row holds.
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 160;
/// One IQ4_NL row: five blocks of an f16 scale and sixteen code bytes.
pub const ROW_BYTES: u64 = 90;
/// The end-of-sequence id, which cuts a token's history.
pub const EOS: i32 = 248_044;
const NGRAM: usize = 3;
const PER_NGRAM: usize = 8;
const MULT: [u64; NGRAM] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
const VOCAB: [u64; HEADS] = [
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081,
    20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
];
const OFFSET: [u64; HEADS] = [
    0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374,
    180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275,
];

/// The table rows `token` reads, given its two predecessors, oldest first
/// (-1 for none). A predecessor that is missing or EOS cuts the history from
/// there back, and the cut positions read as EOS.
pub fn rows(token: i32, prev: [i32; 2], out: &mut [u32; HEADS]) {
    let mut ctx = [0i64; NGRAM];
    ctx[0] = i64::from(token);
    let mut cut = false;
    for s in 1..NGRAM {
        let t = if cut { -1 } else { prev[NGRAM - 1 - s] };
        cut = cut || t < 0 || t == EOS;
        ctx[s] = i64::from(if cut { EOS } else { t });
    }
    for n in 2..=NGRAM {
        let mut mixed = (ctx[0] as u64).wrapping_mul(MULT[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(MULT[j]);
        }
        for g in 0..PER_NGRAM {
            let h = (n - 2) * PER_NGRAM + g;
            out[h] = (mixed % VOCAB[h] + OFFSET[h]) as u32;
        }
    }
}

/// IEEE half to single, subnormals kept (the original's `f32_from_f16`).
pub fn f32_from_f16(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exponent = u32::from(h >> 10) & 0x1f;
    let mantissa = u32::from(h) & 0x3ff;
    let bits = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            let (mut m, mut s) = (mantissa, 0u32);
            while m & 0x400 == 0 {
                m <<= 1;
                s += 1;
            }
            sign | (113 - s) << 23 | (m & 0x3ff) << 13
        }
    } else if exponent == 31 {
        sign | 0x7f80_0000 | mantissa << 13
    } else {
        sign | (exponent + 112) << 23 | mantissa << 13
    };
    f32::from_bits(bits)
}

const IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// One IQ4_NL row to its 160 values: each block's two halves are the low and
/// high nibbles of the same sixteen bytes.
pub fn dequant(row: &[u8], out: &mut [f32]) {
    for b in 0..HEAD_DIM / 32 {
        let block = &row[b * 18..b * 18 + 18];
        let d = f32_from_f16(u16::from_le_bytes([block[0], block[1]]));
        for j in 0..16 {
            out[b * 32 + j] = d * f32::from(IQ4_NL[usize::from(block[2 + j] & 15)]);
            out[b * 32 + j + 16] = d * f32::from(IQ4_NL[usize::from(block[2 + j] >> 4)]);
        }
    }
}

/// The original's own table probe: row 12,345's first and last eight values
/// (Strata `src/kernels/ple_oracle_vectors.inc`, dequantized with numpy from
/// the original GGUF's bytes).
pub const PROBE_ROW: u32 = 12_345;
pub const PROBE_HEAD: [f32; 8] = [
    5.563795567e-03,
    -4.314780235e-03,
    3.974139690e-03,
    -1.476109028e-03,
    -1.135468483e-04,
    1.135468483e-03,
    -1.010566950e-02,
    -6.017982960e-03,
];
pub const PROBE_TAIL: [f32; 8] = [
    -1.942408085e-02,
    5.811929703e-03,
    -9.941458702e-03,
    3.823637962e-03,
    -5.353093147e-03,
    -1.529455185e-03,
    -1.529455185e-03,
    -5.353093147e-03,
];

#[cfg(test)]
mod tests {
    use super::*;
    /// The original's hash oracle (`ref/ngram.py::ngram_rows`), first rows of
    /// each case: window direction, EOS one back, NULL, and real ids.
    #[test]
    fn rows_match_the_original_hash_oracle() {
        let cases: [(i32, [i32; 2], [u32; HEADS]); 5] = [
            (
                11,
                [-1, -1],
                [
                    13555483, 24877159, 54278900, 63631058, 98394898, 117447587, 136774765,
                    157274238, 173487882, 192109366, 213364329, 236577563, 258758149, 262164274,
                    283572184, 312653920,
                ],
            ),
            (
                44,
                [33, 22],
                [
                    12721672, 27113445, 44309803, 60385209, 97021817, 115900810, 134219364,
                    151977589, 161183764, 181257609, 201344488, 221596875, 241635416, 261674107,
                    281687144, 301751935,
                ],
            ),
            (
                8,
                [7, 248044],
                [
                    7508793, 29969020, 54939975, 74089003, 91535754, 104816064, 125484693,
                    154439441, 164805529, 181662903, 214193203, 238193346, 259492009, 262016223,
                    296463606, 310742083,
                ],
            ),
            (
                101,
                [-1, -1],
                [
                    14526383, 36975477, 51939184, 65076202, 94510971, 111786935, 138448715,
                    155393638, 167579692, 181767276, 211184823, 226303266, 246271192, 267465224,
                    281469089, 313531602,
                ],
            ),
            (
                200000,
                [7, 248043],
                [
                    19540326, 36155593, 54730668, 61035256, 83860210, 111525643, 123077188,
                    158579165, 171421264, 181503411, 210257194, 220050508, 255765827, 271545193,
                    290152687, 303296503,
                ],
            ),
        ];
        for (token, prev, want) in cases {
            let mut got = [0; HEADS];
            rows(token, prev, &mut got);
            assert_eq!(got, want, "token {token} prev {prev:?}");
        }
    }
    #[test]
    fn halves_keep_subnormals() {
        assert_eq!(f32_from_f16(0x3c00), 1.0);
        assert_eq!(f32_from_f16(0xc000), -2.0);
        assert_eq!(f32_from_f16(0x0001), 2f32.powi(-24));
        assert_eq!(f32_from_f16(0x0000), 0.0);
        assert_eq!(f32_from_f16(0x7bff), 65504.0);
    }
    #[test]
    fn a_row_dequantizes_by_halves() {
        let mut row = [0u8; ROW_BYTES as usize];
        row[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[2] = 0xf0;
        let mut out = [0f32; HEAD_DIM];
        dequant(&row, &mut out);
        assert_eq!((out[0], out[16], out[1]), (-127.0, 113.0, -127.0));
    }
}
