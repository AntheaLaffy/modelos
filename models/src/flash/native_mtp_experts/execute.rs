// SPDX-License-Identifier: MIT
//! Borrowed resident MTP operands, lowered by the common recorder.
use super::*;
use crate::flash::{
    native_moe::GroupTables,
    program::Command,
    Model,
};
use modelos_core::{
    gpu::{page_tables::Mapping, program::Recipe, Error, Result},
    memory::state::transfer::MappedRange,
};

/// Original moe_grouped_s2 scratch offsets. Gate/up is first, followed by
/// 16-byte-padded Q8_0 blocks and then the intermediate's FP32 scale plane.
#[derive(Clone, Copy)]
pub struct ScratchLayout {
    pub hits: u32,
    pub hidden_offset: u64,
    pub scales_offset: u64,
    pub bytes: u64,
}
impl ScratchLayout {
    pub fn new(rows: u32) -> Self {
        // The selected grouped shape stages at most GMAX=8 tokens for one Expert.
        let hits = rows * 10;
        let hidden_offset = (u64::from(hits) * 2 * u64::from(FF) * 4).next_multiple_of(16);
        let scales_offset = hidden_offset + (u64::from(hits) * u64::from(FF / 32) * 34).next_multiple_of(16);
        Self {
            hits,
            hidden_offset,
            scales_offset,
            bytes: scales_offset + u64::from(hits) * u64::from(FF / 32) * 4,
        }
    }
}

/// The original GPU router supplies ten valid, distinct IDs per token in
/// 0..512. Its publication precedes this sequence, and every mapping stays
/// retained through the Step. Tables are outputs here; `counts` has TWO
/// int32 slots (number of groups, total hits). No host table is inferred.
#[derive(Clone, Copy)]
pub struct Buffers<'a> {
    pub rows: u32,
    pub mixed: MappedRange<'a>,
    pub ids: MappedRange<'a>,
    pub tables: GroupTables<'a>,
    pub input_blocks: MappedRange<'a>,
    pub input_scales: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
    pub parts: MappedRange<'a>,
}

impl<'image> Model<'image> {
    pub(in crate::flash) fn native_mtp_experts_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Buffers<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let layout = ScratchLayout::new(p.rows);
        let w = self.prompt().weights().draft_experts().map_err(|_| Error::Invalid)?;
        let pool = modelos_core::image::retained_range(operands, w.data, u64::from(w.ne0))?;
        let hits = u64::from(layout.hits);
        let blocks = u64::from(p.rows) * u64::from(EMBEDDING / 32);
        let mixed = p.mixed.head(u64::from(p.rows) * u64::from(EMBEDDING) * 4);
        let ids = p.ids.head(hits * 4);
        let t = GroupTables {
            pointers: p.tables.pointers.head(hits * 8),
            starts: p.tables.starts.head((hits + 1) * 4),
            counts: p.tables.counts.head(8),
            tokens: p.tables.tokens.head(hits * 4),
            destinations: p.tables.destinations.head(hits * 4),
        };
        let input = p.input_blocks.head(blocks * 34);
        let scales = p.input_scales.head(blocks * 4);
        let scratch = p.scratch.head(layout.bytes);
        let parts = p.parts.head(hits * u64::from(EMBEDDING) * 4);
        // Resolve every entry before emitting the first call.
        let roles = [
            self.entry(registry, RESIDENT_KEY)?,
            self.entry(registry, QUANTIZE_KEY)?,
            self.entry(registry, GU_KEY)?,
            self.entry(registry, SWIGLU_KEY)?,
            self.entry(registry, DOWN_KEY)?,
        ];
        let a = Recipe::arguments::<72>([
            (8, ids.address()), (4, u64::from(layout.hits)), (4, 10), (8, pool.address()),
            (8, BLOB_BYTES), (8, t.pointers.address()), (8, t.starts.address()),
            (8, t.counts.address()), (8, t.destinations.address()), (8, t.tokens.address()),
        ]);
        sink(Command::Kernel { role: (roles[0], None, &[], &[]), parameters: a.bytes(), grid: [1, 1, 1], block: [128, 1, 1], shared: 0 })?;
        // The original quantizer takes Q8_0 block count and a separate FP32 scale plane.
        let a = Recipe::arguments::<32>([
            (8, mixed.address()), (8, input.address()), (8, scales.address()), (8, blocks),
        ]);
        sink(Command::Kernel { role: (roles[1], None, &[], &[]), parameters: a.bytes(), grid: [blocks.div_ceil(4) as u32, 1, 1], block: [128, 1, 1], shared: 0 })?;
        let a = Recipe::arguments::<60>([
            (8, t.pointers.address()), (8, t.starts.address()), (8, t.counts.address()),
            (8, t.tokens.address()), (8, input.address()), (8, scales.address()),
            (8, scratch.address()), (4, u64::from(layout.hits)),
        ]);
        sink(Command::Kernel { role: (roles[2], None, &[], &[]), parameters: a.bytes(), grid: [2 * FF / 32, layout.hits, 1], block: [256, 1, 1], shared: 0 })?;
        let hidden = scratch.address() + layout.hidden_offset;
        let hidden_scales = scratch.address() + layout.scales_offset;
        // The fused kernel also writes activated gate values back to the scratch plane.
        let a = Recipe::arguments::<32>([
            (8, scratch.address()), (8, hits * u64::from(FF)), (8, hidden), (8, hidden_scales),
        ]);
        sink(Command::Kernel { role: (roles[3], None, &[], &[]), parameters: a.bytes(), grid: [(hits * u64::from(FF / 32)).div_ceil(8) as u32, 1, 1], block: [256, 1, 1], shared: 0 })?;
        let a = Recipe::arguments::<56>([
            (8, t.pointers.address()), (8, t.starts.address()), (8, t.counts.address()),
            (8, t.destinations.address()), (8, hidden), (8, hidden_scales), (8, parts.address()),
        ]);
        sink(Command::Kernel { role: (roles[4], None, &[], &[]), parameters: a.bytes(), grid: [EMBEDDING / 64, layout.hits, 1], block: [256, 1, 1], shared: 0 })?;
        Ok(())
    }
}
