// SPDX-License-Identifier: MIT
//! Current filled cache assignments, borrowed from activation through reader drainage.
use core::cell::UnsafeCell;
#[derive(Clone, Copy)]
pub struct ResidentSources<'a> {
    table: &'a [UnsafeCell<i32>],
    offsets: &'a [u64],
    experts: u32,
    base: u64,
    filled: u32,
}
impl<'a> ResidentSources<'a> {
    /// # Safety
    /// Activation completed the exact cache transfers and MMU fences. Retain
    /// table and offsets through every reader; replace assignments only between
    /// Steps after preceding readers and replacement copies have fenced.
    pub unsafe fn after_activation(
        base: u64,
        experts: u32,
        table: &'a [UnsafeCell<i32>],
        offsets: &'a [u64],
        filled: u32,
    ) -> Self {
        Self {
            table,
            offsets,
            experts,
            base,
            filled,
        }
    }
    pub fn slot(&self, layer: u32, expert: u32) -> Option<u32> {
        if expert >= self.experts {
            return None;
        }
        let cell = self
            .table
            .get(layer as usize * self.experts as usize + expert as usize)?;
        let slot = unsafe { cell.get().read_volatile() };
        self.filled(slot).then_some(slot as u32)
    }
    /// # Safety
    /// Exclude replacement and relocation until every accepted blob reader drains.
    pub unsafe fn blob(&self, layer: u32, expert: u32) -> Option<u64> {
        self.slot(layer, expert).map(|slot| self.address(slot))
    }
    pub fn geometry(&self) -> (u32, u32) { (self.table.len() as u32 / self.experts, self.experts) }
    /// Publish a replacement only after its copy and preceding readers fenced.
    /// # Safety
    /// Exclusive owner between Steps; no reader can use the overwritten slot.
    pub unsafe fn replace(&self, layer: u32, expert: u32, slot: i32) -> i32 {
        self.table[(layer * self.experts + expert) as usize].get().replace(slot)
    }
    pub fn offsets(&self) -> &'a [u64] {
        &self.offsets[..self.filled as usize]
    }
    pub fn filled(&self, slot: i32) -> bool {
        slot >= 0 && (slot as u32) < self.filled
    }
    pub fn address(&self, slot: u32) -> u64 {
        self.base + self.offsets[slot as usize]
    }
}

#[cfg(test)]
#[path = "resident_tests.rs"]
mod tests;
