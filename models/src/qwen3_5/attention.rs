// SPDX-License-Identifier: MIT
//! Original FlashInfer BF16-query/FP8-KV paged attention and split merge ABIs.
//! Plans and KV indices are data supplied by the model over retained mappings.
//! This module owns no allocation, reservation, submission or device arithmetic.
use super::{Invocation, Op};
use super::gate::frame_at;
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;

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
    pub fn build(&self, recipe: &Recipe<'_>, b: Buffers<'_>) -> Result<Invocation<384, Op>> {
        let (c, p) = (self.cache, self.plan);
        let (k, v) = (c.key_strides, c.value_strides);
        let args = [
            c.page_size, c.heads, self.query_dim, self.requests, k[0], k[1], k[2], v[0], v[1], v[2], self.heads,
            self.query_strides[0], self.query_strides[1],
        ]
        .map(i64::from);
        let bits = [self.sm_scale, self.rope_rcp_scale, self.rope_rcp_theta].map(|f| f.to_bits() as i64);
        let tail = [self.window_left as u32, self.rows, p.blocks, u32::from(p.partition)].map(i64::from);
        let args: [i64; 20] = core::array::from_fn(|i| match i {
            0..13 => args[i],
            13..16 => bits[i - 13],
            _ => tail[i - 16],
        });
        let at = |v: Option<MappedRange<'_>>| v.map_or(0, |v| v.address());
        let addresses = [
            b.query.address(),
            b.cache.key.address(),
            b.cache.value.address(),
            b.cache.indices.address(),
            b.cache.indptr.address(),
            b.cache.last_page.address(),
            at(b.cache.rope_offsets),
            b.query_indptr.address(),
            b.output.address(),
            at(b.lse),
            b.plan.requests.address(),
            b.plan.query_tiles.address(),
            b.plan.kv_tiles.address(),
            b.plan.merge_indptr.address(),
            b.plan.output_indptr.address(),
            at(b.plan.valid_mask),
            b.plan.chunk_size.address(),
            at(b.plan.total_rows),
        ];
        frame_at(recipe, b"paged_attention", Op::PagedAttention, &args, &addresses, (self.launch.grid, self.launch.block, self.launch.shared))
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
    pub fn build(&self, recipe: &Recipe<'_>, b: MergeBuffers<'_>) -> Result<Invocation<96, Op>> {
        let at = |v: Option<MappedRange<'_>>| v.map_or(0, |v| v.address());
        let addresses = [b.partial.address(), b.lse.address(), b.indptr.address(), b.output.address(), at(b.output_lse), at(b.total_rows)];
        frame_at(recipe, b"attention_merge", Op::AttentionMerge, &[self.rows.into(), self.heads.into()], &addresses, (self.launch.grid, self.launch.block, self.launch.shared))
    }
}
