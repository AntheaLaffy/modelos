// SPDX-License-Identifier: MIT
//! Borrowed resident MTP operands, lowered by the common recorder.
use super::*;
use crate::flash::{
    mmq,
    native_moe::GroupTables,
    program::{self, Call, Program, Registry},
    Model,
};
use core::alloc::Layout;
use modelos_core::{
    gpu::{execution::Key, page_tables::Mapping, program::Storage, Error, Result},
    memory::state::transfer::MappedRange,
    Work,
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
    pub fn new(rows: u32) -> Result<Self> {
        // The original grouped entry stages GMAX=8 tokens for one Expert.
        if !(1..=8).contains(&rows) {
            return Err(Error::Invalid);
        }
        let hits = rows * 10;
        let array = |elements| Layout::array::<u8>(elements).map_err(|_| Error::Bounds);
        let padded = |bytes| {
            array(bytes)?
                .align_to(16)
                .map(|l| l.pad_to_align())
                .map_err(|_| Error::Bounds)
        };
        let gate = padded(hits as usize * 2 * FF as usize * 4)?;
        let hidden = padded(hits as usize * (FF as usize / 32) * 34)?;
        let scales =
            Layout::array::<f32>(hits as usize * (FF as usize / 32)).map_err(|_| Error::Bounds)?;
        let (layout, hidden_offset) = gate.extend(hidden).map_err(|_| Error::Bounds)?;
        let (layout, scales_offset) = layout.extend(scales).map_err(|_| Error::Bounds)?;
        Ok(Self {
            hits,
            hidden_offset: hidden_offset as u64,
            scales_offset: scales_offset as u64,
            bytes: layout.size() as u64,
        })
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
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_mtp_experts<'a>(
        &'a self,
        p: &Buffers<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if self.validate_work(batch)? != p.rows {
            return Err(Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.native_mtp_experts_calls(p, &private, operands, sink)
        })
    }

    pub(in crate::flash) fn native_mtp_experts_calls(
        &self,
        p: &Buffers<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let layout = ScratchLayout::new(p.rows)?;
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| Error::Invalid)?;
        if (g.n, g.ff, g.experts, g.top_k) != (EMBEDDING, FF, EXPERTS, 10) {
            return Err(Error::Unsupported);
        }
        let w = weights.draft_experts().map_err(|_| Error::Invalid)?;
        if u64::from(w.ne0) < BLOB_BYTES * u64::from(EXPERTS) {
            return Err(Error::Bounds);
        }
        let pool = program::locate(operands, w.data, u64::from(w.ne0))?;
        let view = crate::flash::program::view;
        let hits = u64::from(layout.hits);
        let blocks = u64::from(p.rows) * u64::from(EMBEDDING / 32);
        let mixed = view(p.mixed, u64::from(p.rows) * u64::from(EMBEDDING) * 4)?;
        let ids = view(p.ids, hits * 4)?;
        let t = GroupTables {
            pointers: view(p.tables.pointers, hits * 8)?,
            starts: view(p.tables.starts, (hits + 1) * 4)?,
            counts: view(p.tables.counts, 8)?,
            tokens: view(p.tables.tokens, hits * 4)?,
            destinations: view(p.tables.destinations, hits * 4)?,
        };
        let input = view(p.input_blocks, blocks * 34)?;
        let scales = view(p.input_scales, blocks * 4)?;
        let scratch = view(p.scratch, layout.bytes)?;
        let parts = view(p.parts, hits * u64::from(EMBEDDING) * 4)?;
        if (pool.address() | t.pointers.address() | scratch.address()) & 7 != 0
            || [
                mixed,
                ids,
                t.starts,
                t.counts,
                t.tokens,
                t.destinations,
                input,
                scales,
                parts,
            ]
            .iter()
            .any(|r| r.address() & 3 != 0)
        {
            return Err(Error::Invalid);
        }
        mmq::aliases(
            &[pool, mixed, ids],
            &[
                t.pointers,
                t.starts,
                t.counts,
                t.tokens,
                t.destinations,
                input,
                scales,
                scratch,
                parts,
            ],
            private,
            operands,
        )?;
        // Resolve every entry before emitting the first call.
        let mut roles = [0; 5];
        for (slot, key) in
            roles
                .iter_mut()
                .zip([RESIDENT_KEY, QUANTIZE_KEY, GU_KEY, SWIGLU_KEY, DOWN_KEY])
        {
            *slot = self
                .prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)?;
        }
        let a = Resident {
            ids: ids.address(),
            hits: layout.hits,
            top_k: 10,
            pool: pool.address(),
            blob_bytes: BLOB_BYTES,
            pointers: t.pointers.address(),
            starts: t.starts.address(),
            counts: t.counts.address(),
            destinations: t.destinations.address(),
            tokens: t.tokens.address(),
        }
        .parameters();
        sink(a.0.call_with(roles[0], [1, 1, 1], [128, 1, 1], 0))?;
        let a = QuantizeScaled {
            input: mixed.address(),
            blocks_out: input.address(),
            scales: scales.address(),
            blocks,
        }
        .parameters();
        sink(a.0.call_with(roles[1], [blocks.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0))?;
        let a = GateUp {
            pointers: t.pointers.address(),
            starts: t.starts.address(),
            counts: t.counts.address(),
            tokens: t.tokens.address(),
            input: input.address(),
            scales: scales.address(),
            output: scratch.address(),
            capacity: layout.hits,
        }
        .parameters();
        sink(a.0.call_with(roles[2], [2 * FF / 32, layout.hits, 1], [256, 1, 1], 0))?;
        let hidden = scratch.address() + layout.hidden_offset;
        let hidden_scales = scratch.address() + layout.scales_offset;
        let a = SwiGluScaled {
            gate_up: scratch.address(),
            pairs: hits * u64::from(FF),
            blocks_out: hidden,
            scales: hidden_scales,
        }
        .parameters();
        sink(a.0.call_with(
            roles[3],
            [(hits * u64::from(FF / 32)).div_ceil(8) as u32, 1, 1],
            [256, 1, 1],
            0,
        ))?;
        let a = Down {
            pointers: t.pointers.address(),
            starts: t.starts.address(),
            counts: t.counts.address(),
            destinations: t.destinations.address(),
            input: hidden,
            scales: hidden_scales,
            output: parts.address(),
        }
        .parameters();
        sink(a.0.call_with(roles[4], [EMBEDDING / 64, layout.hits, 1], [256, 1, 1], 0))?;
        Ok(())
    }
}
