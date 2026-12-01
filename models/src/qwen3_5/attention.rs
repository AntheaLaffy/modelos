// SPDX-License-Identifier: MIT
//! Original FlashInfer BF16-query/FP8-KV paged attention and split merge ABIs.
//! Plans and KV indices are data supplied by the model over retained mappings.
//! This module owns no allocation, reservation, submission or device arithmetic.
use super::{Invocation, Op};
use modelos_core::gpu::Result;
use modelos_core::memory::state::transfer::MappedRange;

/// FlashInfer uint_fastdiv with its vendored CCCL unsigned fast_mod_div.
/// Four source primitive words followed by FlashInfer's original divisor.
pub fn fast_divisor(divisor: u32) -> Result<[u32; 5]> {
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
    pub fn build(&self, b: Buffers<'_>) -> Result<Invocation<384, Op>> {
        let c = self.cache;
        let p = self.plan;
        let mut call = Invocation {
            op: Op::PagedAttention,
            data: [0; 384],
            used: 384,
            grid: self.launch.grid,
            block: self.launch.block,
            shared: self.launch.shared,
        };
        call.wide(0, b.query.address());
        for (i, w) in fast_divisor(c.page_size)?.into_iter().enumerate() {
            call.word(8 + i * 4, w);
        }
        for (at, w) in [(28, c.heads), (32, self.query_dim), (36, self.requests)] {
            call.word(at, w);
        }
        for (i, w) in c.key_strides.into_iter().chain(c.value_strides).enumerate() {
            call.word(40 + i * 4, w);
        }
        for (at, address) in [
            (64, b.cache.key.address()),
            (72, b.cache.value.address()),
            (80, b.cache.indices.address()),
            (88, b.cache.indptr.address()),
            (96, b.cache.last_page.address()),
            (
                104,
                (b.cache.rope_offsets).map_or(0, |v| v.address()),
            ),
            (112, b.query_indptr.address()),
            (120, b.output.address()),
            (
                128,
                (b.lse).map_or(0, |v| v.address()),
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
        for (at, address) in [
            (304, b.plan.requests.address()),
            (312, b.plan.query_tiles.address()),
            (320, b.plan.kv_tiles.address()),
            (
                328,
                b.plan.merge_indptr.address(),
            ),
            (336, b.plan.output_indptr.address()),
            (344, (b.plan.valid_mask).map_or(0, |v| v.address())),
            (352, b.plan.chunk_size.address()),
            (368, (b.plan.total_rows).map_or(0, |v| v.address())),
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
    pub fn build(&self, b: MergeBuffers<'_>) -> Result<Invocation<96, Op>> {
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
                b.partial.address(),
            ),
            (8, b.lse.address()),
            (16, b.indptr.address()),
            (
                24,
                b.output.address(),
            ),
            (32, (b.output_lse).map_or(0, |v| v.address())),
            (48, (b.total_rows).map_or(0, |v| v.address())),
        ] {
            call.wide(at, address);
        }
        call.word(40, self.rows);
        call.word(56, self.heads);
        Ok(call)
    }
}
