// SPDX-License-Identifier: MIT
//! Original FlashInfer BF16-query/FP8-KV paged attention and split merge ABIs.
//! Plans and KV indices are data supplied by the model over retained mappings.
//! This module owns no allocation, reservation, submission or device arithmetic.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

/// FlashInfer uint_fastdiv with its vendored CCCL unsigned fast_mod_div.
/// Four source primitive words followed by FlashInfer's original divisor.
pub fn fast_divisor(divisor: u32) -> Result<[u32; 5]> {
    if divisor == 0 {
        return Err(Error::Invalid);
    }
    let shift = 31 - divisor.leading_zeros();
    let (multiplier, add) = if divisor.is_power_of_two() {
        (0, 0)
    } else {
        let power = 1u64 << (32 + shift);
        let d = divisor as u64;
        let (q, r) = (power / d, power % d);
        let threshold = d - (1u64 << shift);
        (
            (q + u64::from(r >= threshold)) as u32,
            u32::from(r < threshold),
        )
    };
    Ok([divisor, multiplier, add, shift, divisor])
}
fn product(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Bounds)
}
fn span(axes: &[(u32, u32)], width: u64) -> Result<u64> {
    let mut count = 1u64;
    for &(n, stride) in axes {
        if n == 0 {
            return Err(Error::Invalid);
        }
        count = count
            .checked_add(product((n - 1) as u64, stride as u64)?)
            .ok_or(Error::Bounds)?;
    }
    product(count, width)
}
fn view(v: MappedRange<'_>, bytes: u64, alignment: u64) -> Result<u64> {
    if bytes == 0 || v.bytes() < bytes || v.address() % alignment != 0 {
        return Err(Error::Bounds);
    }
    Ok(v.address())
}
fn optional(v: Option<MappedRange<'_>>, bytes: u64, alignment: u64) -> Result<u64> {
    match v {
        Some(v) => view(v, bytes, alignment),
        None => Ok(0),
    }
}
#[derive(Clone, Copy)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
#[derive(Clone, Copy)]
pub struct CacheShape {
    pub pages: u32,
    pub page_size: u32,
    pub heads: u32,
    pub indices: u32,
    /// Element strides for page, token-within-page and head.
    pub key_strides: [u32; 3],
    pub value_strides: [u32; 3],
}
#[derive(Clone, Copy)]
pub struct PlanShape {
    pub blocks: u32,
    /// Total rows of partial output addressed by the plan's output indptr.
    pub partial_rows: u32,
    pub partition: bool,
}
#[derive(Clone, Copy)]
pub struct Attention {
    pub rows: u32,
    pub requests: u32,
    pub heads: u32,
    pub query_strides: [u32; 2],
    /// Dimensions and stride equality come from the selected original entry.
    pub query_dim: u32,
    pub output_dim: u32,
    pub same_kv_strides: bool,
    pub cache: CacheShape,
    pub plan: PlanShape,
    pub launch: Launch,
    pub sm_scale: f64,
    pub rope_rcp_scale: f64,
    pub rope_rcp_theta: f64,
    pub window_left: i32,
}
pub struct CacheBuffers<'a> {
    pub key: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub indices: MappedRange<'a>,
    pub indptr: MappedRange<'a>,
    pub last_page: MappedRange<'a>,
    pub rope_offsets: Option<MappedRange<'a>>,
}
pub struct PlanBuffers<'a> {
    pub requests: MappedRange<'a>,
    pub query_tiles: MappedRange<'a>,
    pub kv_tiles: MappedRange<'a>,
    pub merge_indptr: MappedRange<'a>,
    pub output_indptr: MappedRange<'a>,
    pub valid_mask: Option<MappedRange<'a>>,
    pub chunk_size: MappedRange<'a>,
    pub total_rows: Option<MappedRange<'a>>,
}
pub struct Buffers<'a> {
    pub query: MappedRange<'a>,
    pub cache: CacheBuffers<'a>,
    pub query_indptr: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub lse: Option<MappedRange<'a>>,
    pub plan: PlanBuffers<'a>,
}
impl Attention {
    /// The model retains the plan's CPU aliases and has checked its indices:
    /// valid blocks name existing requests/tiles, KV indices fit cache.pages,
    /// query/merge/output indptr fit these row capacities, and total_rows does
    /// not exceed rows. These buffers and KV reservations live through fence.
    /// DefaultAttention's custom mask, soft cap and ALiBi are disabled in the
    /// selected original specialization; their unused pointers stay zero.
    pub fn build(&self, b: Buffers<'_>) -> Result<Invocation<384>> {
        let c = self.cache;
        let p = self.plan;
        if self.rows == 0
            || self.requests == 0
            || self.requests > self.rows
            || c.heads == 0
            || self.heads == 0
            || self.heads % c.heads != 0
            || self.query_dim == 0
            || self.output_dim == 0
            || c.pages == 0
            || c.page_size == 0
            || c.indices == 0
            || c.pages > i32::MAX as u32
            || c.indices > i32::MAX as u32
            || self.rows > i32::MAX as u32
            || p.blocks == 0
            || p.partial_rows == 0
            || self.launch.grid[0] == 0
            || self.launch.grid[0] > p.blocks
            || self.launch.grid[1] != 1
            || self.launch.grid[2] != c.heads
            || self.launch.block.contains(&0)
            || (p.partition && b.lse.is_none())
            || (self.same_kv_strides && c.key_strides != c.value_strides)
        {
            return Err(Error::Invalid);
        }
        let qbytes = span(
            &[
                (self.rows, self.query_strides[0]),
                (self.heads, self.query_strides[1]),
                (self.query_dim, 1),
            ],
            2,
        )?;
        let key_bytes = span(
            &[
                (c.pages, c.key_strides[0]),
                (c.page_size, c.key_strides[1]),
                (c.heads, c.key_strides[2]),
                (self.query_dim, 1),
            ],
            1,
        )?;
        let value_bytes = span(
            &[
                (c.pages, c.value_strides[0]),
                (c.page_size, c.value_strides[1]),
                (c.heads, c.value_strides[2]),
                (self.output_dim, 1),
            ],
            1,
        )?;
        let output_rows = if p.partition {
            p.partial_rows
        } else {
            self.rows
        };
        let output_elements = product(
            product(output_rows as u64, self.heads as u64)?,
            self.output_dim as u64,
        )?;
        // Source query/output pointer expressions multiply uint32 operands.
        if qbytes / 2 > u32::MAX as u64 || output_elements > u32::MAX as u64 {
            return Err(Error::Bounds);
        }
        let mut call = Invocation {
            op: Op::PagedAttention,
            data: [0; 384],
            used: 384,
            grid: self.launch.grid,
            block: self.launch.block,
            shared: self.launch.shared,
        };
        call.wide(0, view(b.query, qbytes, 16)?);
        for (i, w) in fast_divisor(c.page_size)?.into_iter().enumerate() {
            call.word(8 + i * 4, w);
        }
        for (at, w) in [(28, c.heads), (32, self.query_dim), (36, self.requests)] {
            call.word(at, w);
        }
        for (i, w) in c.key_strides.into_iter().chain(c.value_strides).enumerate() {
            call.word(40 + i * 4, w);
        }
        let batch_words = (self.requests as u64 + 1) * 4;
        for (at, address) in [
            (64, view(b.cache.key, key_bytes, 16)?),
            (72, view(b.cache.value, value_bytes, 16)?),
            (80, view(b.cache.indices, c.indices as u64 * 4, 4)?),
            (88, view(b.cache.indptr, batch_words, 4)?),
            (96, view(b.cache.last_page, self.requests as u64 * 4, 4)?),
            (
                104,
                optional(b.cache.rope_offsets, self.requests as u64 * 4, 4)?,
            ),
            (112, view(b.query_indptr, batch_words, 4)?),
            (120, view(b.output, output_elements * 2, 16)?),
            (
                128,
                optional(
                    b.lse,
                    product(output_rows as u64, self.heads as u64)? * 4,
                    4,
                )?,
            ),
        ] {
            call.wide(at, address);
        }
        for (i, w) in fast_divisor(self.heads / c.heads)?.into_iter().enumerate() {
            call.word(136 + i * 4, w);
        }
        for (at, f) in [
            (232, self.sm_scale),
            (240, self.rope_rcp_scale),
            (248, self.rope_rcp_theta),
        ] {
            call.wide(at, f.to_bits());
        }
        call.word(264, self.heads);
        call.word(268, self.query_strides[0]);
        call.word(272, self.query_strides[1]);
        call.word(300, self.window_left as u32);
        let blocks = p.blocks as u64;
        for (at, address) in [
            (304, view(b.plan.requests, blocks * 4, 4)?),
            (312, view(b.plan.query_tiles, blocks * 4, 4)?),
            (320, view(b.plan.kv_tiles, blocks * 4, 4)?),
            (
                328,
                view(b.plan.merge_indptr, (self.rows as u64 + 1) * 4, 4)?,
            ),
            (336, view(b.plan.output_indptr, batch_words, 4)?),
            (344, optional(b.plan.valid_mask, blocks, 1)?),
            (352, view(b.plan.chunk_size, 4, 4)?),
            (368, optional(b.plan.total_rows, 4, 4)?),
        ] {
            call.wide(at, address);
        }
        call.word(360, self.rows);
        call.word(376, p.blocks);
        call.data[380] = u8::from(p.partition);
        Ok(call)
    }
}
#[derive(Clone, Copy)]
pub struct Merge {
    pub rows: u32,
    pub partial_rows: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub launch: Launch,
}
pub struct MergeBuffers<'a> {
    pub partial: MappedRange<'a>,
    pub lse: MappedRange<'a>,
    pub indptr: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub output_lse: Option<MappedRange<'a>>,
    pub total_rows: Option<MappedRange<'a>>,
}
impl Merge {
    /// The same retained plan bounds every partial-row index and total_rows.
    /// LSE values use base two, as produced by the original attention entry.
    pub fn build(&self, b: MergeBuffers<'_>) -> Result<Invocation> {
        if self.rows == 0
            || self.partial_rows == 0
            || self.heads == 0
            || self.head_dim == 0
            || self.launch.grid.contains(&0)
            || self.launch.block.contains(&0)
            || product(self.rows as u64, self.heads as u64)? > u32::MAX as u64
        {
            return Err(Error::Invalid);
        }
        let partial = product(self.partial_rows as u64, self.heads as u64)?;
        let output = product(self.rows as u64, self.heads as u64)?;
        let mut call = Invocation {
            op: Op::AttentionMerge,
            data: [0; 96],
            used: 60,
            grid: self.launch.grid,
            block: self.launch.block,
            shared: self.launch.shared,
        };
        for (at, address) in [
            (
                0,
                view(b.partial, product(partial, self.head_dim as u64 * 2)?, 16)?,
            ),
            (8, view(b.lse, partial * 4, 4)?),
            (16, view(b.indptr, (self.rows as u64 + 1) * 4, 4)?),
            (
                24,
                view(b.output, product(output, self.head_dim as u64 * 2)?, 16)?,
            ),
            (32, optional(b.output_lse, output * 4, 4)?),
            (48, optional(b.total_rows, 4, 4)?),
        ] {
            call.wide(at, address);
        }
        call.word(40, self.rows);
        call.word(56, self.heads);
        Ok(call)
    }
}
