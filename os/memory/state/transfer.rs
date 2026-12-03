// SPDX-License-Identifier: MIT
//! State-transfer operands over real retained Mapping owners.
//! The Engine posts them through Move/Mover and routes the exact Step fence
//! to Memory.
use super::abi::FrameLayout;
use crate::gpu::{
    dma::{self, COPY_CHUNK_BYTES},
    program::CopyOperands,
    page_tables::Mapping,
    Error, Result,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Save,
    Restore,
}
/// A range retaining its original Mapping owners. Dense extents follow in
/// VA order; state reservations may include first-touch holes, and an input
/// alias borrows its initialized source until its fault mapping fences.
/// The owner retains those reservations and services their faults. A nominal
/// Image address alone cannot construct a range or supply backing.
#[derive(Clone, Copy)]
pub struct MappedRange<'a> {
    mapping: &'a Mapping,
    more: &'a [&'a Mapping],
    address: u64,
    bytes: u64,
}
impl<'a> MappedRange<'a> {
    /// Command packets occupy one mapped extent.
    pub fn commands(
        &self,
        offset: u64,
        words: usize,
    ) -> crate::memory::MemoryRegion<&'a Mapping> {
        let bytes = words as u64 * 4;
        let address = self.address() + offset;
        let mapping = self.mappings().find(|m| contains(m, address)).unwrap();
        crate::memory::MemoryRegion::mapped(mapping, address - mapping.virtual_address(), bytes)
    }

    pub fn new(mapping: &'a Mapping, offset: u64, bytes: u64) -> Self {
        Self::over(mapping, &[], offset, bytes)
    }
    /// A range over `first` and the mappings in `more`, each of which starts
    /// in VA where the one before it ends. `offset` counts from `first`.
    pub fn over(
        first: &'a Mapping,
        more: &'a [&'a Mapping],
        offset: u64,
        bytes: u64,
    ) -> Self {
        Self {
            mapping: first,
            more,
            address: first.virtual_address() + offset,
            bytes,
        }
    }
    pub fn address(&self) -> u64 {
        self.address
    }
    /// Retain the source Object behind a reserved first-touch alias.
    /// # Safety
    /// The owner retains this exact VA reservation and services its faults
    /// from this initialized source; the alias is not command storage.
    pub unsafe fn alias(self, address: u64) -> Self { Self { address, ..self } }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// The first Mapping, where the range's VA counts from.
    pub fn mapping(&self) -> &'a Mapping {
        self.mapping
    }
    /// The Mappings after the first, in VA order: empty for one Mapping.
    pub fn more(&self) -> &'a [&'a Mapping] {
        self.more
    }
    /// Project the owner's constructed range onto its retained extents.
    pub fn sub(self, offset: u64, bytes: u64) -> Self {
        let start = self.address() + offset;
        let at = self.more.partition_point(|m| m.virtual_address() <= start);
        let first = if at == 0 { self.mapping } else { self.more[at - 1] };
        let more = &self.more[at..];
        let count = more.partition_point(|m| m.virtual_address() < start + bytes);
        Self { mapping: first, more: &more[..count], address: start, bytes }
    }
    pub fn head(self, bytes: u64) -> Self {
        self.sub(0, bytes)
    }
    /// The first Mapping and the rest of this view's retained Mapping list.
    pub fn mappings(self) -> impl Iterator<Item = &'a Mapping> + Clone + 'a {
        core::iter::once(self.mapping).chain(self.more.iter().copied())
    }
}
fn contains(m: &Mapping, address: u64) -> bool {
    address >= m.virtual_address() && address - m.virtual_address() < m.bytes()
}

/// Command storage for the existing checked transfer encoder. The destination
/// payload already has an owner; this layout charges only descriptors, commands
/// and their release word. It neither allocates nor grants a completion fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandLayout {
    pub commands: u64,
    pub release: u64,
    pub bytes: u64,
    pub copy_capacity: u32,
    pub command_capacity: u32,
}
impl CommandLayout {
    /// The checkpoint encoder's original bound, shared with transfers into an
    /// already retained destination. `largest` bounds bytes in either pass;
    /// restoration may write each region and its mirror.
    pub fn for_regions(regions: u32, largest: u64) -> Result<Self> {
        if regions == 0 || largest == 0 {
            return Err(Error::Invalid);
        }
        // A u32 region count plus 1 GiB chunks, doubled for RESTORE mirrors,
        // fits in u64. The GPFIFO cap then bounds all command offsets.
        let worst_copies = 2 * (u64::from(regions) + (largest - 1) / COPY_CHUNK_BYTES);
        let copies = worst_copies.min(dma::MAX_BATCH_COPIES as u64);
        let words = dma::batch_words(copies as usize)? as u64;
        let commands = (copies * core::mem::size_of::<CopyOperands>() as u64).next_multiple_of(8);
        let release = (commands + words * 4).next_multiple_of(8);
        Ok(Self {
            commands,
            release,
            bytes: release + 4,
            copy_capacity: copies as u32,
            command_capacity: words as u32,
        })
    }
}

/// All private staging and payload for one committed version, in one charged
/// mapped RAM Object. No maximum-context allocation or initial-map assumption.
pub fn frame_layout(space: crate::memory::SchemaWorkspace) -> Result<FrameLayout> {
    let command = CommandLayout::for_regions(
        space.region_capacity.max(space.map_capacity),
        space.payload_bytes.max(space.map_bytes),
    )?;
    let maps = space.bytes.next_multiple_of(8);
    let copy_at = (maps + space.map_bytes).next_multiple_of(8);
    let commands = copy_at + command.commands;
    let release = copy_at + command.release;
    let payload = (copy_at + command.bytes).next_multiple_of(4096);
    let bytes = (payload + space.payload_bytes).next_multiple_of(4096);
    Ok(FrameLayout {
        space,
        maps,
        copies: copy_at,
        commands,
        release,
        payload,
        bytes,
        copy_capacity: command.copy_capacity,
        command_capacity: command.command_capacity,
    })
}

#[cfg(test)]
#[path = "tests/transfer.rs"]
mod tests;
