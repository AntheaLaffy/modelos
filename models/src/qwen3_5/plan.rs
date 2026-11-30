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
    pub indices: &'a mut [u32],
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
fn ceil(n: u64, d: u32) -> u64 {
    n / u64::from(d) + u64::from(n % u64::from(d) != 0)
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
) -> Result<u32> {
    if kv_heads == 0
        || query_heads == 0
        || query_heads % kv_heads != 0
        || query_tile == 0
        || compute_units == 0
    {
        return Err(Error::Invalid);
    }
    let budget = compute_units.checked_mul(2).ok_or(Error::Bounds)? / kv_heads;
    if budget == 0 {
        return Err(Error::Invalid);
    }
    let mut maximum = 1;
    let mut count = 0u64;
    for n in lengths.clone() {
        if n == 0 || n > u32::MAX as u64 {
            return Err(Error::Bounds);
        }
        maximum = maximum.max(n as u32);
        count += 1;
    }
    if count == 0 {
        return Err(Error::Invalid);
    }
    let tiles = (query_heads / kv_heads).div_ceil(query_tile) as u64;
    let (mut low, mut high) = (128, maximum);
    while low < high {
        let mid = low + (high - low) / 2;
        let blocks = lengths.clone().try_fold(0u64, |n, len| {
            n.checked_add(ceil(len, mid).checked_mul(tiles).ok_or(Error::Bounds)?)
                .ok_or(Error::Bounds)
        })?;
        if blocks > budget as u64 {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    Ok(low)
}
impl Configuration {
    /// Encode the owner's retained sequences into its charged tables.
    pub fn stage(&self, sequences: &[Sequence<'_>], t: Tables<'_>) -> Result<Summary> {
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
            let tiles = ceil(
                s.queries as u64 * (self.query_heads / self.kv_heads) as u64,
                self.query_tile,
            ) as u32;
            let chunks = match self.kv_chunk {
                Some(k) => ceil(len, k) as u32,
                None => 1,
            };
            t.indices[index..index + s.pages.len()].copy_from_slice(s.pages);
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
