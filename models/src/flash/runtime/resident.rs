// SPDX-License-Identifier: MIT
//! Current cache assignments over the activation's filled packed prefix.
//! Slot offsets are immutable; the owner changes the residency table only
//! after the preceding readers and replacement transfers fence.
use super::super::{expert::ExpertBlob, program, Model};
use core::{cell::UnsafeCell, mem::MaybeUninit};
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::{state::transfer::MappedRange, tier::resident::CacheChunk},
    Error, Result,
};

pub struct ResidentSources<'a, 'image> {
    model: &'a Model<'image>,
    table: &'a [UnsafeCell<i32>],
    offsets: &'a [u64],
    filled: u32,
    chunks: &'a [CacheChunk],
    mappings: &'a [&'a Mapping],
}
impl<'a, 'image> ResidentSources<'a, 'image> {
    /// # Safety
    /// Activation completed the exact Image cache transfers and MMU fences.
    /// `table` is the current residency table's retained CPU view; offsets
    /// name the activation's packed slots, whose filled prefix is initialized.
    /// The owner retains every view and updates the table only between Steps.
    pub unsafe fn after_activation(
        model: &'a Model<'image>,
        table: &'a [UnsafeCell<i32>],
        offsets: &'a [u64],
        filled: u32,
        chunks: &'a [CacheChunk],
        mappings: &'a [&'a Mapping],
    ) -> Result<Self> {
        let entries = (model.experts().layers() as usize)
            .checked_mul(model.experts().experts() as usize)
            .ok_or(Error::Capacity)?;
        if table.len() != entries
            || filled as usize > offsets.len()
            || filled != 0 && chunks.is_empty()
            || chunks.iter().any(|chunk| {
                chunk.slots == 0
                    || chunk.bytes == 0
                    || chunk.first >= filled
                    || chunk.first.checked_add(chunk.slots).is_none()
            })
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            model,
            table,
            offsets,
            filled,
            chunks,
            mappings,
        })
    }
    /// Materialize the activation-fixed resident chunk ranges for Program
    /// recording. Route results select pointers inside these ranges; they do
    /// not change which mappings the Program retains.
    pub(crate) fn fixed_ranges(
        &self,
        output: &mut [MaybeUninit<MappedRange<'a>>],
    ) -> Result<usize> {
        if output.len() < self.chunks.len() {
            return Err(Error::Capacity);
        }
        for (out, chunk) in output.iter_mut().zip(self.chunks) {
            let address = self
                .model
                .live()
                .plan
                .cache_base
                .checked_add(chunk.offset)
                .ok_or(Error::Capacity)?;
            out.write(
                program::locate(self.mappings, address, chunk.bytes)
                    .map_err(|_| Error::Invalid)?,
            );
        }
        Ok(self.chunks.len())
    }
    pub fn slot(&self, layer: u32, expert: u32) -> Result<Option<u32>> {
        if layer >= self.model.experts().layers() || expert >= self.model.experts().experts() {
            return Err(Error::Invalid);
        }
        let at = layer as usize * self.model.experts().experts() as usize + expert as usize;
        let slot = unsafe { self.table[at].get().read_volatile() };
        Ok(u32::try_from(slot).ok().filter(|&slot| slot < self.filled))
    }
    /// Freeze this exact current assignment, not the Image's initial VA.
    ///
    /// # Safety
    /// The owner excludes cache replacement, table changes and relocation
    /// until every accepted reader of the returned blob drains, including
    /// cancellation/error. A copy into a cache slot is an actual prior fence.
    pub unsafe fn blob(&self, layer: u32, expert: u32) -> Result<Option<ExpertBlob<'a, 'image>>> {
        let Some(slot) = self.slot(layer, expert)? else {
            return Ok(None);
        };
        let address = self
            .model
            .live()
            .plan
            .cache_base
            .checked_add(self.offsets[slot as usize])
            .ok_or(Error::Capacity)?;
        let bytes = self
            .model
            .experts()
            .format(layer)
            .map_err(|_| Error::Invalid)?
            .bytes;
        let range = program::locate(self.mappings, address, bytes).map_err(|_| Error::Invalid)?;
        ExpertBlob::after_transfer(self.model, layer, expert, range)
            .map(Some)
            .map_err(|_| Error::Invalid)
    }
}
