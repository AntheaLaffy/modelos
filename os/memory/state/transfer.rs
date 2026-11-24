// SPDX-License-Identifier: MIT
//! One checked state-transfer plan over real retained Mapping owners.
//! No channel/callback/phase loop: the Engine posts the encoded Program with
//! gpu::execution::GpuDevice and routes its exact completion to Memory.
use crate::gpu::{
    dma::{self, DmaCopy},
    page_tables::Mapping,
    Error, Result,
};
pub use crate::memory::state::abi::FrameLayout;
use crate::memory::{state::Region, ObjectId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Save,
    Restore,
}
/// A subrange of an actual MMU-fenced Mapping. The mapping's Object pin is
/// held by this borrow; a nominal Image bank address cannot construct one.
#[derive(Clone, Copy)]
pub struct MappedRange<'a> {
    mapping: &'a Mapping,
    offset: u64,
    bytes: u64,
}
impl<'a> MappedRange<'a> {
    pub fn new(mapping: &'a Mapping, offset: u64, bytes: u64) -> Result<Self> {
        if bytes == 0 || offset > mapping.bytes() || bytes > mapping.bytes() - offset {
            return Err(Error::Bounds);
        }
        let range = Self {
            mapping,
            offset,
            bytes,
        };
        extent(range.address(), bytes)?;
        Ok(range)
    }
    pub fn address(&self) -> u64 {
        self.mapping.virtual_address() + self.offset
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn mapping(&self) -> &'a Mapping {
        self.mapping
    }
    fn backing(&self) -> Backing {
        Backing {
            object: self.mapping.object(),
            offset: self.mapping.object_offset() + self.offset,
            bytes: self.bytes,
        }
    }
}
#[derive(Clone, Copy)]
struct Backing {
    object: ObjectId,
    offset: u64,
    bytes: u64,
}
fn aliases(a: Backing, b: Backing) -> bool {
    a.object == b.object && a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes
}
fn extent(address: u64, bytes: u64) -> Result<()> {
    if address == 0 || bytes == 0 || address.checked_add(bytes).is_none_or(|e| e > 1 << 57) {
        Err(Error::Bounds)
    } else {
        Ok(())
    }
}
fn locate(mappings: &[&Mapping], address: u64, bytes: u64) -> Result<Backing> {
    extent(address, bytes)?;
    let mut found = None;
    for m in mappings {
        if address >= m.virtual_address()
            && address - m.virtual_address() < m.bytes()
            && bytes <= m.bytes() - (address - m.virtual_address())
        {
            if found.is_some() {
                return Err(Error::Invalid);
            }
            found = Some(Backing {
                object: m.object(),
                offset: m.object_offset() + address - m.virtual_address(),
                bytes,
            });
        }
    }
    found.ok_or(Error::Missing)
}
/// The canonical schema/page-map decoder supplies Regions. Before constructing
/// this plan, the owner has fenced actual map readback, decoded it with the model's
/// state codec, and projected the selected bank. Two dependent passes can extend
/// the same open Step after readback completes; no second checkpoint loop.
///
/// Keep this plan and all mappings until the Engine's copy Op has fenced.
pub struct CopyPlan<'a> {
    regions: &'a [Region],
    live: &'a [&'a Mapping],
    snapshot: MappedRange<'a>,
    direction: Direction,
    payload: u64,
    transferred: u64,
    copies: usize,
    words: usize,
    chunk: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Encoded {
    pub words: usize,
    pub payload_bytes: u64,
    pub transfer_bytes: u64,
}
impl<'a> CopyPlan<'a> {
    /// Refuse physical aliases as well as VA overlaps. Different virtual aliases
    /// of the same Object still describe the same backing bytes.
    pub fn new(
        regions: &'a [Region],
        live: &'a [&'a Mapping],
        snapshot: MappedRange<'a>,
        direction: Direction,
    ) -> Result<Self> {
        Self::new_chunked(regions, live, snapshot, direction, 1 << 30)
    }
    /// Preserve the caller's existing CE chunk bound. This changes neither
    /// storage nor Step ownership; every extent still uses actual map pins.
    pub fn new_chunked(
        regions: &'a [Region],
        live: &'a [&'a Mapping],
        snapshot: MappedRange<'a>,
        direction: Direction,
        chunk: u64,
    ) -> Result<Self> {
        if regions.is_empty() || chunk == 0 || chunk > u64::from(u32::MAX) {
            return Err(Error::Invalid);
        }
        let mut payload = 0u64;
        let mut transferred = 0u64;
        let mut copies = 0usize;
        for (i, r) in regions.iter().enumerate() {
            if r.offset != payload || r.bytes == 0 {
                return Err(Error::Invalid);
            }
            let main = locate(live, r.address, r.bytes)?;
            let mirror = if r.mirror != 0 {
                Some(locate(live, r.mirror, r.bytes)?)
            } else {
                None
            };
            if aliases(main, snapshot.backing())
                || mirror.is_some_and(|b| aliases(b, snapshot.backing()) || aliases(b, main))
            {
                return Err(Error::Invalid);
            }
            for old in &regions[..i] {
                let a = locate(live, old.address, old.bytes)?;
                let b = if old.mirror != 0 {
                    Some(locate(live, old.mirror, old.bytes)?)
                } else {
                    None
                };
                if aliases(main, a)
                    || b.is_some_and(|b| aliases(main, b))
                    || mirror.is_some_and(|m| aliases(m, a) || b.is_some_and(|b| aliases(m, b)))
                {
                    return Err(Error::Invalid);
                }
            }
            let mult = if direction == Direction::Restore && mirror.is_some() {
                2
            } else {
                1
            };
            let parts = r.bytes.div_ceil(chunk);
            copies = copies
                .checked_add(usize::try_from(parts * mult).map_err(|_| Error::Bounds)?)
                .ok_or(Error::Bounds)?;
            payload = payload.checked_add(r.bytes).ok_or(Error::Bounds)?;
            transferred = transferred
                .checked_add(r.bytes.checked_mul(mult).ok_or(Error::Bounds)?)
                .ok_or(Error::Bounds)?;
        }
        if snapshot.bytes < payload {
            return Err(Error::Bounds);
        }
        let words = copies
            .checked_mul(11)
            .and_then(|v| v.checked_add(6))
            .filter(|v| *v < 1 << 21)
            .ok_or(Error::Bounds)?;
        Ok(Self {
            regions,
            live,
            snapshot,
            direction,
            payload,
            transferred,
            copies,
            words,
            chunk,
        })
    }
    pub fn copy_count(&self) -> usize {
        self.copies
    }
    pub fn word_count(&self) -> usize {
        self.words
    }
    pub fn payload_bytes(&self) -> u64 {
        self.payload
    }
    pub fn transfer_bytes(&self) -> u64 {
        self.transferred
    }
    fn each(
        &self,
        release: u64,
        value: u32,
        mut f: impl FnMut(DmaCopy) -> Result<()>,
    ) -> Result<()> {
        for r in self.regions {
            let mut offset = 0;
            while offset < r.bytes {
                let bytes = (r.bytes - offset).min(self.chunk) as u32;
                let frame = self.snapshot.address() + r.offset + offset;
                let (source, destination) = match self.direction {
                    Direction::Save => (r.address + offset, frame),
                    Direction::Restore => (frame, r.address + offset),
                };
                f(DmaCopy {
                    source,
                    destination,
                    release,
                    bytes,
                    value,
                })?;
                if self.direction == Direction::Restore && r.mirror != 0 {
                    f(DmaCopy {
                        source: frame,
                        destination: r.mirror + offset,
                        release,
                        bytes,
                        value,
                    })?;
                }
                offset += bytes as u64;
            }
        }
        Ok(())
    }
    /// Emit the same checked descriptors for an owner's existing serial or
    /// pipelined CAB5 encoder. All map/alias/capacity checks precede writes;
    /// this grants neither a post ticket nor state publication.
    pub fn descriptors(
        &self,
        copies: &mut [DmaCopy],
        release: MappedRange<'_>,
        value: u32,
    ) -> Result<usize> {
        if copies.len() < self.copies
            || release.bytes != 4
            || release.address() & 3 != 0
            || aliases(release.backing(), self.snapshot.backing())
        {
            return Err(Error::Bounds);
        }
        for r in self.regions {
            if aliases(release.backing(), locate(self.live, r.address, r.bytes)?)
                || r.mirror != 0
                    && aliases(release.backing(), locate(self.live, r.mirror, r.bytes)?)
            {
                return Err(Error::Invalid);
            }
        }
        self.each(release.address(), value, |copy| copy.build().map(|_| ()))?;
        let mut i = 0;
        self.each(release.address(), value, |copy| {
            copies[i] = copy;
            i += 1;
            Ok(())
        })?;
        Ok(self.copies)
    }
    /// Write unpublished CPU staging only. The owner supplies actual CPU aliases
    /// for mapped command storage, then uses Submission's admission contract.
    /// Complete validation precedes every write; no ticket/Commit is implied.
    pub fn encode(
        &self,
        copies: &mut [DmaCopy],
        commands: &mut [u32],
        release: MappedRange<'_>,
        value: u32,
    ) -> Result<Encoded> {
        if commands.len() < self.words {
            return Err(Error::Bounds);
        }
        self.descriptors(copies, release, value)?;
        let words = dma::batch(&copies[..self.copies], commands)?;
        // Preserve the existing encoder's first serialized copy, followed by
        // independent pipelined copies and one final SYS-flushing release.
        if self.copies > 1 {
            dma::batch_pipelined(&copies[1..self.copies], &mut commands[11..words])?;
        }
        Ok(Encoded {
            words,
            payload_bytes: self.payload,
            transfer_bytes: self.transferred,
        })
    }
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
        let add = |a: u64, b: u64| a.checked_add(b).ok_or(Error::Bounds);
        let mul = |a: u64, b: u64| a.checked_mul(b).ok_or(Error::Bounds);
        let align = |n: u64, a: u64| -> Result<u64> { Ok(add(n, a - 1)? & !(a - 1)) };
        // Every region can cross 1GiB boundaries; RESTORE may also write its
        // mirror. A GPFIFO entry carries fewer than 2^21 words. The actual
        // CopyPlan still checks its coalesced region count before encoding.
        let worst_copies = mul(2, add(u64::from(regions), (largest - 1) / (1 << 30))?)?;
        let copies = worst_copies.min(((1u64 << 21) - 1 - 6) / 11);
        let words = add(mul(copies, 11)?, 6)?;
        let commands = align(mul(copies, core::mem::size_of::<DmaCopy>() as u64)?, 8)?;
        let release = align(add(commands, mul(words, 4)?)?, 8)?;
        Ok(Self {
            commands,
            release,
            bytes: add(release, 4)?,
            copy_capacity: copies as u32,
            command_capacity: words as u32,
        })
    }
}

/// All private staging and payload for one committed version, in one charged
/// mapped RAM Object. No maximum-context allocation or initial-map assumption.
pub fn frame_layout(space: crate::memory::SchemaWorkspace) -> Result<FrameLayout> {
    use core::mem::size_of;
    let add = |a: u64, b: u64| a.checked_add(b).ok_or(Error::Bounds);
    let mul = |a: u64, b: u64| a.checked_mul(b).ok_or(Error::Bounds);
    let end = add(
        space.regions,
        mul(space.region_capacity as u64, size_of::<Region>() as u64)?,
    )?;
    if space.records & 7 != 0
        || space.regions & 7 != 0
        || space.records > space.regions
        || end != space.bytes
        || space.region_capacity == 0
        || space.payload_bytes == 0
        || (space.map_bytes | space.payload_bytes) & 3 != 0
        || (space.map_bytes != 0 && space.map_capacity == 0)
    {
        return Err(Error::Invalid);
    }
    let command = CommandLayout::for_regions(
        space.region_capacity.max(space.map_capacity),
        space.payload_bytes.max(space.map_bytes),
    )?;
    let align = |n: u64, a: u64| -> Result<u64> { Ok(add(n, a - 1)? & !(a - 1)) };
    let maps = align(space.bytes, 8)?;
    let copy_at = align(add(maps, space.map_bytes)?, 8)?;
    let commands = add(copy_at, command.commands)?;
    let release = add(copy_at, command.release)?;
    let payload = align(add(copy_at, command.bytes)?, 4096)?;
    let bytes = align(add(payload, space.payload_bytes)?, 4096)?;
    if bytes > isize::MAX as u64 {
        return Err(Error::Invalid);
    }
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
