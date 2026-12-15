// SPDX-License-Identifier: MIT
//! Flash's PLE rows: the per-layer token embeddings a window reads in its
//! `ple` port, 16 rows a token, as the original reads them (Strata
//! `src/kernels/ngram.cpp`, `ngram_rows` and `PleTable`).
//!
//! The row numbers hash the token with its two predecessors (2-grams and
//! 3-grams, eight heads each). Each row is one IQ4_NL row of the table the
//! Image names as a source object on the weight source disk. A row holds
//! `n / 16` values; the head vocabularies come from the Image, and an Image
//! without them reads the original Flash-Next table.

/// Rows a token reads.
pub const HEADS: usize = 16;
/// The original table's row width in values, and the largest a buffer sizes for.
pub const HEAD_DIM: usize = 160;
/// One original IQ4_NL row: five blocks of an f16 scale and sixteen code bytes.
pub const ROW_BYTES: u64 = 90;
/// The end-of-sequence id, which cuts a token's history.
pub const EOS: i32 = 248_044;
const NGRAM: usize = 3;
const PER_NGRAM: usize = 8;
const MULT: [u64; NGRAM] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
const FLASH_NEXT: [u64; HEADS] = [
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081,
    20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
];

/// An IQ4_NL row of `dim` values: `dim / 32` blocks of an f16 scale and sixteen code bytes.
pub const fn row_bytes(dim: usize) -> u64 {
    (dim / 32 * 18) as u64
}

/// A model's PLE table: its row width and the head vocabularies, laid out
/// back to back in the table.
#[derive(Clone, Copy)]
pub struct Table {
    pub head_dim: usize,
    vocab: [u64; HEADS],
    offset: [u64; HEADS],
}
impl Table {
    pub const FLASH_NEXT: Table = Table::new(HEAD_DIM, FLASH_NEXT);
    pub const fn new(head_dim: usize, vocab: [u64; HEADS]) -> Self {
        let (mut offset, mut at, mut h) = ([0; HEADS], 0, 0);
        while h < HEADS {
            offset[h] = at;
            at += vocab[h];
            h += 1;
        }
        Self { head_dim, vocab, offset }
    }
}

/// The table rows `token` reads, given its two predecessors, oldest first
/// (-1 for none). A predecessor that is missing or EOS cuts the history from
/// there back, and the cut positions read as EOS.
pub fn rows(table: &Table, token: i32, prev: [i32; 2], out: &mut [u32; HEADS]) {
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
            out[h] = (mixed % table.vocab[h] + table.offset[h]) as u32;
        }
    }
}

extern "C" {
    /// Original ggml IQ4_NL decoder; `n` values require `n / 32` input blocks.
    #[link_name = "dequantize_row_iq4_nl"]
    pub fn dequant(row: *const u8, out: *mut f32, n: i64);
}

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
            rows(&Table::FLASH_NEXT, token, prev, &mut got);
            assert_eq!(got, want, "token {token} prev {prev:?}");
        }
    }
    #[test]
    fn halves_keep_subnormals() {
        let mut row = [0u8; ROW_BYTES as usize];
        row[..2].copy_from_slice(&0x0001u16.to_le_bytes());
        let mut out = [0f32; HEAD_DIM];
        unsafe { dequant(row.as_ptr(), out.as_mut_ptr(), HEAD_DIM as i64) };
        assert_eq!(out[0], -127.0 * 2f32.powi(-24));
    }
    #[test]
    fn a_row_dequantizes_by_halves() {
        let mut row = [0u8; ROW_BYTES as usize];
        row.chunks_exact_mut(18)
            .for_each(|block| block[..3].copy_from_slice(&[0, 0x3c, 0xf0]));
        let mut out = [0f32; HEAD_DIM];
        unsafe { dequant(row.as_ptr(), out.as_mut_ptr(), HEAD_DIM as i64) };
        assert!(out.chunks_exact(32).all(|v| (v[0], v[16], v[1]) == (-127.0, 113.0, -127.0)));
    }
}
