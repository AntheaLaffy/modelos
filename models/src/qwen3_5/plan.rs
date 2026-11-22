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
    pub cache_pages: u32,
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
    fn counts(&self, s: &Sequence<'_>) -> Result<(u32, u32)> {
        if s.queries == 0
            || s.pages.is_empty()
            || s.last_page == 0
            || s.last_page > self.page_size
            || s.pages.len() > i32::MAX as usize
            || s.pages.iter().any(|&p| p >= self.cache_pages)
        {
            return Err(Error::Bounds);
        }
        let len = (s.pages.len() as u64 - 1)
            .checked_mul(self.page_size as u64)
            .and_then(|n| n.checked_add(s.last_page as u64))
            .ok_or(Error::Bounds)?;
        let packed = u64::from(s.queries) * u64::from(self.query_heads / self.kv_heads);
        if len > u32::MAX as u64 || packed > u32::MAX as u64 {
            return Err(Error::Bounds);
        }
        let tiles = ceil(packed, self.query_tile) as u32;
        let chunks = match self.kv_chunk {
            Some(k) => ceil(len, k) as u32,
            None => 1,
        };
        Ok((tiles, chunks))
    }
    fn shape(&self, sequences: &[Sequence<'_>]) -> Result<(Summary, u32)> {
        if self.query_heads == 0
            || self.kv_heads == 0
            || self.query_heads % self.kv_heads != 0
            || self.query_tile == 0
            || self.page_size == 0
            || self.cache_pages == 0
            || self.cache_pages > i32::MAX as u32
            || self.kv_chunk == Some(0)
            || sequences.is_empty()
            || sequences.len() > i32::MAX as usize
        {
            return Err(Error::Invalid);
        }
        let (mut rows, mut indices, mut blocks, mut partials, mut maximum) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        for s in sequences {
            let (tiles, chunks) = self.counts(s)?;
            rows = rows.checked_add(s.queries as u64).ok_or(Error::Bounds)?;
            indices = indices
                .checked_add(s.pages.len() as u64)
                .ok_or(Error::Bounds)?;
            blocks = blocks
                .checked_add(u64::from(tiles) * u64::from(chunks))
                .ok_or(Error::Bounds)?;
            partials = partials
                .checked_add(u64::from(s.queries) * u64::from(chunks))
                .ok_or(Error::Bounds)?;
            maximum = maximum
                .max((s.pages.len() as u64 - 1) * self.page_size as u64 + s.last_page as u64);
        }
        // Original query/KV/partial indptr entries have signed 32-bit type.
        if [rows, indices, blocks, partials]
            .iter()
            .any(|&n| n > i32::MAX as u64)
        {
            return Err(Error::Bounds);
        }
        Ok((
            Summary {
                rows: rows as u32,
                indices: indices as u32,
                blocks: blocks as u32,
                partial_rows: partials as u32,
                partition: self.kv_chunk.is_some(),
            },
            maximum as u32,
        ))
    }
    /// Validate source geometry without touching output. Ownership and data
    /// visibility remain with the same retained reservations and Step.
    pub fn requirements(&self, sequences: &[Sequence<'_>]) -> Result<Summary> {
        Ok(self.shape(sequences)?.0)
    }
    /// Validate all source sequences and every destination capacity before
    /// changing any word. No reservation or Version is created by this plan.
    pub fn stage(&self, sequences: &[Sequence<'_>], t: Tables<'_>) -> Result<Summary> {
        let (summary, maximum) = self.shape(sequences)?;
        let (rows, indices, blocks) = (summary.rows, summary.indices, summary.blocks);
        let batch = sequences.len();
        let r = rows as usize;
        let i = indices as usize;
        let b = blocks as usize;
        if t.query_indptr.len() < batch + 1
            || t.kv_indptr.len() < batch + 1
            || t.indices.len() < i
            || t.last_page.len() < batch
            || t.requests.len() < b
            || t.query_tiles.len() < b
            || t.kv_tiles.len() < b
            || t.valid.len() < b
            || t.output_indptr.len() < batch + 1
            || t.merge_indptr.len() < r + 1
        {
            return Err(Error::Bounds);
        }
        let (mut row, mut index, mut block, mut partial) = (0usize, 0usize, 0usize, 0u32);
        t.query_indptr[0] = 0;
        t.kv_indptr[0] = 0;
        t.output_indptr[0] = 0;
        t.merge_indptr[0] = 0;
        t.valid.fill(0);
        for (request, s) in sequences.iter().enumerate() {
            // counts already validated over these same immutable sequences.
            let len = (s.pages.len() as u64 - 1) * self.page_size as u64 + s.last_page as u64;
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
        *t.total_rows = rows as u32;
        Ok(summary)
    }
}
