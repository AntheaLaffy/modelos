// SPDX-License-Identifier: MIT
//! Current cache assignments over the activation's filled packed prefix.
//! Slot offsets are immutable; the owner changes the residency table only
//! after the preceding readers and replacement transfers fence.
use super::super::{program, Model};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::state::transfer::MappedRange,
    Error, Result,
};

pub struct ResidentSources<'a, 'image> {
    model: &'a Model<'image>,
    table: &'a [UnsafeCell<i32>],
    offsets: &'a [u64],
    filled: u32,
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
        mappings: &'a [&'a Mapping],
    ) -> Result<Self> {
        let entries = (model.experts().layers() as usize)
            .checked_mul(model.experts().experts() as usize)
            .ok_or(Error::Capacity)?;
        if table.len() != entries
            || filled as usize > offsets.len()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            model,
            table,
            offsets,
            filled,
            mappings,
        })
    }
    pub(super) fn complete(&self) -> bool {
        self.table.iter().all(|slot| {
            let slot = unsafe { slot.get().read_volatile() };
            slot >= 0 && (slot as u32) < self.filled
        })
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
    pub unsafe fn blob(&self, layer: u32, expert: u32) -> Result<Option<MappedRange<'a>>> {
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
        program::locate(self.mappings, address, bytes)
            .map(Some)
            .map_err(|_| Error::Invalid)
    }
}

#[cfg(test)]
#[path = "resident_tests.rs"]
mod tests;
