// SPDX-License-Identifier: MIT
//! FlashInfer paged-attention tables from retained model sequences.
//! Pure CPU staging into caller-provided aliases of the Step's mapped inputs.
//! No KV allocation, Request scheduling, device queue or independent owner.
use modelos_core::gpu::{Error, Result};

pub struct Sequence<'a> {
    pub queries: u32,
    /// Exact physical page indices retained by the caller's KV reservation.
    pub pages: &'a [u32],
    pub last_page: u32,
}
#[derive(Clone, Copy)]
pub struct Configuration {
    pub query_heads: u32,
    pub kv_heads: u32,
    pub query_tile: u32,
    pub page_size: u32,
    /// None is the original direct path. Some is its split-KV chunk size.
    pub kv_chunk: Option<u32>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub rows: u32,
    pub indices: u32,
    pub blocks: u32,
    pub partial_rows: u32,
    pub partition: bool,
}
pub struct Tables<'a> {
    pub query_indptr: &'a mut [u32],
    pub kv_indptr: &'a mut [u32],
    /// None when this Step already published the reserved page list.
    pub indices: Option<&'a mut [u32]>,
    pub last_page: &'a mut [u32],
    pub requests: &'a mut [u32],
    pub query_tiles: &'a mut [u32],
    pub kv_tiles: &'a mut [u32],
    pub output_indptr: &'a mut [u32],
    pub merge_indptr: &'a mut [u32],
    pub valid: &'a mut [u8],
    pub chunk_size: &'a mut u32,
    pub total_rows: &'a mut u32,
}
/// Original FlashInfer PrefillBinarySearchKVChunkSize for one-query Decode,
/// page_size=1, no sliding window/fixed split, with graph split enabled.
/// The installed scheduler budgets two CTAs per SM across KV heads and uses
/// a minimum 128-token chunk. This is model launch data, not a cache policy.
pub fn decode_chunk_size(
    lengths: impl Iterator<Item = u64> + Clone,
    query_heads: u32,
    kv_heads: u32,
    query_tile: u32,
    compute_units: u32,
) -> u32 {
    let budget = (compute_units * 2 / kv_heads) as u64;
    let maximum = lengths.clone().max().unwrap_or(1).max(1) as u32;
    let tiles = (query_heads / kv_heads).div_ceil(query_tile) as u64;
    let (mut low, mut high) = (128, maximum);
    while low < high {
        let mid = low + (high - low) / 2;
        let blocks: u64 = lengths.clone().map(|len| len.div_ceil(u64::from(mid)) * tiles).sum();
        if blocks > budget {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}
impl Configuration {
    /// Encode the owner's retained sequences into its charged tables.
    pub fn stage(&self, sequences: &[Sequence<'_>], mut t: Tables<'_>) -> Result<Summary> {
        let mut maximum = 0u64;
        let (mut row, mut index, mut block, mut partial) = (0usize, 0usize, 0usize, 0u32);
        t.query_indptr[0] = 0;
        t.kv_indptr[0] = 0;
        t.output_indptr[0] = 0;
        t.merge_indptr[0] = 0;
        t.valid.fill(0);
        for (request, s) in sequences.iter().enumerate() {
            let len = (s.pages.len() as u64 - 1) * self.page_size as u64 + s.last_page as u64;
            maximum = maximum.max(len);
            let tiles = (s.queries as u64 * (self.query_heads / self.kv_heads) as u64)
                .div_ceil(u64::from(self.query_tile)) as u32;
            let chunks = match self.kv_chunk {
                Some(k) => len.div_ceil(u64::from(k)) as u32,
                None => 1,
            };
            if let Some(indices) = t.indices.as_deref_mut() {
                indices[index..index + s.pages.len()].copy_from_slice(s.pages);
            }
            index += s.pages.len();
            t.last_page[request] = s.last_page;
            for tile in 0..tiles {
                for chunk in 0..chunks {
                    t.requests[block] = request as u32;
                    t.query_tiles[block] = tile;
                    t.kv_tiles[block] = chunk;
                    t.valid[block] = 1;
                    block += 1;
                }
            }
            for _ in 0..s.queries {
                partial += chunks;
                row += 1;
                t.merge_indptr[row] = partial;
            }
            t.query_indptr[request + 1] = row as u32;
            t.kv_indptr[request + 1] = index as u32;
            t.output_indptr[request + 1] = partial;
        }
        // The original prefill entry computes num_kv_chunks even on its
        // direct path. Keep its divisor positive: direct attention is one
        // complete-context chunk rather than a zero chunk-size sentinel.
        *t.chunk_size = self.kv_chunk.unwrap_or(maximum as u32);
        *t.total_rows = row as u32;
        Ok(Summary { rows: row as u32, indices: index as u32, blocks: block as u32,
            partial_rows: partial, partition: self.kv_chunk.is_some() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_chunk_is_the_smallest_size_within_the_cta_budget() {
        // Budget is 4 * 2 / 2 = 4 blocks and one tile per request.
        assert_eq!(decode_chunk_size([1000u64].into_iter(), 2, 2, 1, 4), 250);
        // Two requests share the budget, so the chunk grows to fit both.
        assert_eq!(decode_chunk_size([1000u64, 1000].into_iter(), 2, 2, 1, 4), 500);
        // Short contexts and an empty batch keep the 128-token minimum.
        assert_eq!(decode_chunk_size([10u64].into_iter(), 2, 2, 1, 4), 128);
        assert_eq!(decode_chunk_size(core::iter::empty(), 2, 2, 1, 4), 128);
    }

    struct Storage {
        query_indptr: [u32; 4],
        kv_indptr: [u32; 4],
        indices: [u32; 4],
        last_page: [u32; 3],
        requests: [u32; 16],
        query_tiles: [u32; 16],
        kv_tiles: [u32; 16],
        output_indptr: [u32; 4],
        merge_indptr: [u32; 8],
        valid: [u8; 16],
        chunk_size: u32,
        total_rows: u32,
    }
    impl Storage {
        fn new() -> Self {
            Self {
                query_indptr: [9; 4],
                kv_indptr: [9; 4],
                indices: [9; 4],
                last_page: [9; 3],
                requests: [9; 16],
                query_tiles: [9; 16],
                kv_tiles: [9; 16],
                output_indptr: [9; 4],
                merge_indptr: [9; 8],
                valid: [1; 16],
                chunk_size: 0,
                total_rows: 0,
            }
        }
        fn tables(&mut self) -> Tables<'_> {
            Tables {
                query_indptr: &mut self.query_indptr,
                kv_indptr: &mut self.kv_indptr,
                indices: Some(&mut self.indices),
                last_page: &mut self.last_page,
                requests: &mut self.requests,
                query_tiles: &mut self.query_tiles,
                kv_tiles: &mut self.kv_tiles,
                output_indptr: &mut self.output_indptr,
                merge_indptr: &mut self.merge_indptr,
                valid: &mut self.valid,
                chunk_size: &mut self.chunk_size,
                total_rows: &mut self.total_rows,
            }
        }
    }
    const SEQUENCES: [Sequence<'static>; 2] = [
        Sequence { queries: 1, pages: &[5, 6], last_page: 3 },
        Sequence { queries: 2, pages: &[9], last_page: 16 },
    ];
    fn configuration(kv_chunk: Option<u32>) -> Configuration {
        Configuration { query_heads: 4, kv_heads: 2, query_tile: 1, page_size: 16, kv_chunk }
    }

    #[test]
    fn direct_staging_writes_one_chunk_per_tile() {
        let mut s = Storage::new();
        let summary = configuration(None).stage(&SEQUENCES, s.tables()).unwrap();
        assert_eq!(
            summary,
            Summary { rows: 3, indices: 3, blocks: 6, partial_rows: 3, partition: false }
        );
        assert_eq!(s.query_indptr[..3], [0, 1, 3]);
        assert_eq!(s.kv_indptr[..3], [0, 2, 3]);
        assert_eq!(s.indices[..3], [5, 6, 9]);
        assert_eq!(s.last_page[..2], [3, 16]);
        assert_eq!(s.output_indptr[..3], [0, 1, 3]);
        assert_eq!(s.merge_indptr[..4], [0, 1, 2, 3]);
        assert_eq!(s.requests[..6], [0, 0, 1, 1, 1, 1]);
        assert_eq!(s.query_tiles[..6], [0, 1, 0, 1, 2, 3]);
        assert_eq!(s.kv_tiles[..6], [0; 6]);
        // Stale validity from the previous Step is cleared past the new blocks.
        assert_eq!(s.valid[..6], [1; 6]);
        assert_eq!(s.valid[6..], [0; 10]);
        // Direct attention is one complete-context chunk: the longest length.
        assert_eq!((s.chunk_size, s.total_rows), (19, 3));
    }

    #[test]
    fn split_staging_cuts_each_tile_into_kv_chunks() {
        let mut s = Storage::new();
        let summary = configuration(Some(8)).stage(&SEQUENCES, s.tables()).unwrap();
        assert_eq!(
            summary,
            Summary { rows: 3, indices: 3, blocks: 14, partial_rows: 7, partition: true }
        );
        // The 19-token request has three chunks per tile, the 16-token two.
        assert_eq!(s.merge_indptr[..4], [0, 3, 5, 7]);
        assert_eq!(s.output_indptr[..3], [0, 3, 7]);
        assert_eq!(s.requests[..14], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(s.kv_tiles[..8], [0, 1, 2, 0, 1, 2, 0, 1]);
        assert_eq!(s.query_tiles[..8], [0, 0, 0, 1, 1, 1, 0, 0]);
        assert_eq!(s.valid[..14], [1; 14]);
        assert_eq!(s.valid[14..], [0; 2]);
        assert_eq!((s.chunk_size, s.total_rows), (8, 3));
    }
}
