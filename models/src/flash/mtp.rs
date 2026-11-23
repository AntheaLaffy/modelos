// SPDX-License-Identifier: MIT
//! Strata Prefill::draft_kv (E-9) batch geometry. No captured group width
//! determines which prompt cells enter the drafter's cache.
use super::{mmq, WeightGeometry};
use modelos_core::gpu::{Error, Result};
#[cfg(test)]
#[path = "mtp_tests.rs"]
mod kernel_tests;
#[path = "mtp_kernels.rs"]
mod kernels;
pub(super) use kernels::{view, Hc, Projection, Rms};

/// Drafter tensor roles, independently of the main layers' weight roles.
/// The first ten are the stable Prefill::draft_kv (E-9) prefix.
pub mod tensor {
    pub const EMBEDDING_NORM: u32 = 0;
    pub const EMBEDDING: u32 = 1;
    pub const HIDDEN_NORM: u32 = 2;
    pub const HIDDEN: u32 = 3;
    pub const HC_NORM: u32 = 4;
    pub const HC_DOWN: u32 = 5;
    pub const HC_UP: u32 = 6;
    pub const KEY: u32 = 7;
    pub const VALUE: u32 = 8;
    pub const KEY_NORM: u32 = 9;
    pub const FRONT_COUNT: u32 = 10;
    pub const MIXER_NORM: u32 = 10;
    pub const MIXER_DOWN: u32 = 11;
    pub const MIXER_UP: u32 = 12;
    pub const ATTENTION_INJECT: u32 = 13;
    pub const ROUTER: u32 = 14;
    pub const SHARED_DOWN: u32 = 15;
    pub const SHARED_GATE: u32 = 16;
    pub const SHARED_UP: u32 = 17;
    pub const SHARED_SCALAR: u32 = 18;
    pub const FFN_INJECT: u32 = 19;
    pub const FFN_NORM: u32 = 20;
    pub const FFN_DOWN: u32 = 21;
    pub const FFN_UP: u32 = 22;
    // Original dense MTP attention does not run its indexer.
    pub const INDEX_QK: u32 = 23;
    pub const INDEX_KEY_NORM: u32 = 24;
    pub const INDEX_QUERY_NORM: u32 = 25;
    pub const OUTPUT: u32 = 26;
    pub const QUERY_NORM: u32 = 27;
    pub const QUERY: u32 = 28;
    pub const COUNT: u32 = 29;
}

#[cfg(test)]
#[path = "mtp_bindings_tests.rs"]
mod bindings_tests;

/// Original deployment facts, supplied by the Image/owner, never inferred
/// from an available captured group or from cache payload contents.
#[derive(Clone, Copy)]
pub struct Options {
    pub hidden_per_stream: bool,
    pub rotate_cache: bool,
}

pub const IOTA: &str = "11iota_kernelEPil";
pub const ADD_STREAMS: &str = "28add_streams_broadcast_kernelEPKfS3_Pfli";
pub const GROUPED_NORM: &str = "12norm_groupedILi1024EEEvPKfS4_Pfiif";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batch {
    /// Offset in the prompt chunk, for residuals and next-token records.
    pub first: u32,
    pub rows: u32,
    pub position: u32,
}

pub struct Batches {
    next: u32,
    end: u32,
    position: u32,
    capacity: u32,
}

impl Batches {
    /// Scratch capacity is fixed while active rows shrink for the tail.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    /// `scratch_bytes` is the owner's reusable prompt region. For a ring,
    /// `ring` supplies (physical slots, page size); reserve one page because
    /// an unaligned batch can straddle an additional page. A small final
    /// batch is exact, while a region unable to hold 64 rows uses the
    /// drafter's own fallback path, as the original does.
    pub fn new(
        g: &WeightGeometry,
        rows: u32,
        position: u32,
        first_needed: u64,
        scratch_bytes: u64,
        ring: Option<(u32, u32)>,
    ) -> Result<Self> {
        Self::plan(g, rows, position, first_needed, scratch_bytes, ring, false)
    }
    /// The composed owner can reuse E-9's exact tail with a 64-row arena for
    /// a short chunk. This changes no active cell, bound or kernel arithmetic;
    /// the source selector above still describes when Strata falls back.
    pub(super) fn for_composition(
        g: &WeightGeometry,
        rows: u32,
        position: u32,
        first_needed: u64,
        scratch_bytes: u64,
        ring: Option<(u32, u32)>,
    ) -> Result<Self> {
        Self::plan(g, rows, position, first_needed, scratch_bytes, ring, true)
    }
    fn plan(
        g: &WeightGeometry,
        rows: u32,
        position: u32,
        first_needed: u64,
        scratch_bytes: u64,
        ring: Option<(u32, u32)>,
        exact_tail: bool,
    ) -> Result<Self> {
        position.checked_add(rows).ok_or(Error::Bounds)?;
        let first = first_needed
            .saturating_sub(u64::from(position))
            .min(u64::from(rows)) as u32;
        if first == rows {
            return Ok(Self {
                next: rows,
                end: rows,
                position,
                capacity: 0,
            });
        }
        let n = u64::from(g.n);
        let hc = u64::from(g.hc);
        let wide = n.checked_mul(hc).ok_or(Error::Bounds)?;
        let kv = u64::from(g.kv_heads)
            .checked_mul(u64::from(g.head_dim))
            .ok_or(Error::Bounds)?;
        let lr = u64::from(g.lr);
        // The original Q8_0 branch's conservative per-row scratch estimate,
        // including quantizer padding, identity rows, token and bounds.
        let sum = |terms: &[(u64, u64)]| {
            terms.iter().try_fold(0u64, |s, &(v, k)| {
                v.checked_mul(k)
                    .and_then(|v| s.checked_add(v))
                    .ok_or(Error::Bounds)
            })
        };
        let floats = sum(&[(n, 3), (wide, 4), (lr, 1), (hc, 1), (kv, 2), (1, 1)])?;
        let halves = sum(&[(n, 2), (wide, 2), (lr, 1)])?;
        let quantized = mmq::q8_bytes(g.hc, g.n)?;
        let per_row = floats
            .checked_mul(4)
            .and_then(|v| halves.checked_mul(2).and_then(|h| v.checked_add(h)))
            .and_then(|v| v.checked_add(64))
            .and_then(|v| v.checked_add(quantized))
            .and_then(|v| v.checked_add(4 * hc))
            .ok_or(Error::Bounds)?;
        let mut capacity = (scratch_bytes / per_row) & !63;
        if let Some((slots, page)) = ring {
            let cells = u64::from(slots.checked_sub(1).ok_or(Error::Invalid)?)
                .checked_mul(u64::from(page))
                .ok_or(Error::Bounds)?;
            capacity = capacity.min(cells & !63);
        }
        if capacity < 64 {
            return Err(Error::Unsupported);
        }
        capacity = capacity.min(u64::from(rows - first));
        if capacity < 64 {
            if exact_tail {
                capacity = 64;
            } else {
                return Err(Error::Unsupported);
            }
        }
        Ok(Self {
            next: first,
            end: rows,
            position,
            capacity: capacity as u32,
        })
    }
}

impl Iterator for Batches {
    type Item = Batch;
    fn next(&mut self) -> Option<Self::Item> {
        if self.next == self.end {
            return None;
        }
        let first = self.next;
        let rows = self.capacity.min(self.end - first);
        self.next += rows;
        Some(Batch {
            first,
            rows,
            position: self.position + first,
        })
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    #[test]
    fn e9_keeps_exact_cells_and_partial_batch_without_capture_widths() {
        let data = super::super::runtime::tests::physical_parts().unwrap();
        let model = super::super::Model::parse(&data).unwrap();
        let g = model.prompt().weights().geometry().unwrap();
        let batches: std::vec::Vec<_> = Batches::new(&g, 2949, 0, 0, u64::MAX, Some((65, 4)))
            .unwrap()
            .collect();
        assert_eq!(batches.len(), 12);
        assert_eq!(
            batches.last(),
            Some(&Batch {
                first: 2816,
                rows: 133,
                position: 2816
            })
        );
        let cells: std::vec::Vec<_> = batches
            .iter()
            .flat_map(|b| b.position..b.position + b.rows)
            .collect();
        assert_eq!(cells, (0..2949).collect::<std::vec::Vec<_>>());
        // E-9 skips individual unreachable cells, unlike the fallback's
        // whole-group skip. A non-aligned first cell stays non-aligned.
        let tail: std::vec::Vec<_> = Batches::new(&g, 2949, 100, 2913, u64::MAX, None)
            .unwrap()
            .collect();
        assert_eq!(
            tail,
            [Batch {
                first: 2813,
                rows: 136,
                position: 2913
            }]
        );
        assert_eq!(
            Batches::new(&g, 2949, 100, 3050, 0, None).unwrap().count(),
            0
        );
        assert!(matches!(
            Batches::new(&g, 3, 0, 0, u64::MAX, None),
            Err(Error::Unsupported)
        ));
        assert!(matches!(
            Batches::new(&g, 2949, 0, 0, 0, None),
            Err(Error::Unsupported)
        ));
    }
}
