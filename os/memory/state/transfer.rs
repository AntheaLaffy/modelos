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

/// An exact, still-borrowed MMU mapping and the Object placement version its
/// pin holds. A binding keeps this borrow for every patched Mapping.
#[derive(Clone, Copy)]
pub struct MappingIdentity<'a> {
    mapping: &'a Mapping,
    version: u64,
}

impl<'a> MappingIdentity<'a> {
    pub fn of(mapping: &'a Mapping) -> Self {
        Self {
            mapping,
            version: mapping.owner().version,
        }
    }

    pub fn object(self) -> ObjectId {
        self.mapping.object()
    }

    pub fn version(self) -> u64 {
        self.version
    }
}

impl PartialEq for MappingIdentity<'_> {
    fn eq(&self, other: &Self) -> bool {
        core::ptr::eq(self.mapping, other.mapping) && self.version == other.version
    }
}
impl Eq for MappingIdentity<'_> {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Save,
    Restore,
}
/// A subrange of actual MMU-fenced Mappings: one Mapping, or a run of them
/// each starting in VA where the one before it ends (a KV built from several
/// extents, `Space::reserve_run`). The mappings' Object pins are held by
/// this borrow; a nominal Image bank address cannot construct one.
#[derive(Clone, Copy)]
pub struct MappedRange<'a> {
    mapping: &'a Mapping,
    more: &'a [&'a Mapping],
    offset: u64,
    bytes: u64,
}
impl<'a> MappedRange<'a> {
    pub fn new(mapping: &'a Mapping, offset: u64, bytes: u64) -> Result<Self> {
        Self::over(mapping, &[], offset, bytes)
    }
    /// A range over `first` and the mappings in `more`, each of which starts
    /// in VA where the one before it ends. `offset` counts from `first`.
    pub fn over(
        first: &'a Mapping,
        more: &'a [&'a Mapping],
        offset: u64,
        bytes: u64,
    ) -> Result<Self> {
        let mut total = first.bytes();
        for m in more {
            let end = first
                .virtual_address()
                .checked_add(total)
                .ok_or(Error::Bounds)?;
            if m.virtual_address() != end {
                return Err(Error::Bounds);
            }
            total = total.checked_add(m.bytes()).ok_or(Error::Bounds)?;
        }
        if bytes == 0 || offset > total || bytes > total - offset {
            return Err(Error::Bounds);
        }
        let range = Self {
            mapping: first,
            more,
            offset,
            bytes,
        };
        extent(range.address(), bytes)?;
        Ok(range)
    }
    /// A range of `bytes` from `first`'s VA over Mappings that each lie
    /// inside it, in any order, with unbacked VA between them: a KV laid
    /// out at its envelope of which only the heads and the extents its
    /// faults placed are backed (`gpu::page_tables::demand::Tail`). A region
    /// over unbacked VA resolves to no Mapping (Missing).
    pub fn sparse(first: &'a Mapping, more: &'a [&'a Mapping], bytes: u64) -> Result<Self> {
        let start = first.virtual_address();
        let end = start.checked_add(bytes).ok_or(Error::Bounds)?;
        for m in core::iter::once(first).chain(more.iter().copied()) {
            if m.virtual_address() < start
                || m.virtual_address()
                    .checked_add(m.bytes())
                    .is_none_or(|stop| stop > end)
            {
                return Err(Error::Bounds);
            }
        }
        let range = Self {
            mapping: first,
            more,
            offset: 0,
            bytes,
        };
        extent(range.address(), bytes)?;
        Ok(range)
    }
    /// The Mapping of this range that holds `address`, if one does.
    pub fn mapping_at(&self, address: u64) -> Option<&'a Mapping> {
        if address < self.address() || address - self.address() >= self.bytes {
            return None;
        }
        core::iter::once(self.mapping)
            .chain(self.more.iter().copied())
            .find(|m| contains(m, address))
    }
    pub fn address(&self) -> u64 {
        self.mapping.virtual_address() + self.offset
    }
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
    /// A backed subrange. Narrow the retained Mapping list to the extents
    /// actually crossed, in VA order. A sparse hole cannot satisfy a view.
    pub fn sub(self, offset: u64, bytes: u64) -> Result<Self> {
        if bytes == 0 || offset > self.bytes || bytes > self.bytes - offset {
            return Err(Error::Bounds);
        }
        let start = self.address() + offset;
        let mut mappings = self.more;
        let mut first = self.mapping;
        while !contains(first, start) {
            let (&next, tail) = mappings.split_first().ok_or(Error::Bounds)?;
            (first, mappings) = (next, tail);
        }
        let inside = start - first.virtual_address();
        let mut covered = first.bytes() - inside;
        let mut count = 0;
        while covered < bytes {
            let next = mappings.get(count).ok_or(Error::Bounds)?;
            covered = covered.checked_add(next.bytes()).ok_or(Error::Bounds)?;
            count += 1;
        }
        Self::over(first, &mappings[..count], inside, bytes)
    }
    pub fn head(self, bytes: u64) -> Result<Self> {
        self.sub(0, bytes)
    }
    /// The first Mapping and the rest of this view's retained Mapping list.
    pub fn mappings(self) -> impl Iterator<Item = &'a Mapping> + Clone + 'a {
        core::iter::once(self.mapping).chain(self.more.iter().copied())
    }
    pub fn is_retained_by(self, owners: &[&Mapping]) -> bool {
        self.mappings()
            .all(|m| owners.iter().any(|owner| core::ptr::eq(m, *owner)))
    }
    /// Check actual Mapping owners as well as the VA range.
    pub fn same_bytes(self, other: MappedRange<'_>) -> bool {
        let (Ok(a), Ok(b)) = (self.head(self.bytes), other.head(other.bytes)) else {
            return false;
        };
        a.address() == b.address()
            && a.bytes == b.bytes
            && a.more.len() == b.more.len()
            && a.mappings()
                .zip(b.mappings())
                .all(|(x, y)| core::ptr::eq(x, y))
    }
    /// Intersect VA or actual Object bytes, including two VAs that alias
    /// the same Object. The VA check also covers sparse ranges.
    pub fn overlaps(self, other: MappedRange<'_>) -> bool {
        let va = self.address() < other.address() + other.bytes
            && other.address() < self.address() + self.bytes;
        va || self
            .backing_pieces()
            .any(|a| other.backing_pieces().any(|b| aliases(a, b)))
    }

    fn backing_pieces(self) -> impl Iterator<Item = Backing> + 'a {
        let start = self.address();
        let end = start + self.bytes;
        self.mappings().filter_map(move |mapping| {
            let low = start.max(mapping.virtual_address());
            let high = end.min(mapping.virtual_address() + mapping.bytes());
            (low < high).then(|| Backing {
                object: mapping.object(),
                offset: mapping.object_offset() + (low - mapping.virtual_address()),
                bytes: high - low,
            })
        })
    }
    /// The whole KV range of `reservation`'s pool as `live` holds its
    /// extents' Mappings: the first extent's anywhere, the others one after
    /// another in VA order (`Resources::mappings`). Two Mappings of one
    /// extent are refused (Invalid) rather than guessing a live bank.
    pub fn of_kv(
        live: &'a [&'a Mapping],
        reservation: &crate::memory::KvReservation,
    ) -> Result<Self> {
        let only = |id: ObjectId| -> Result<usize> {
            let mut found = None;
            for (i, m) in live.iter().enumerate() {
                if m.object() == id {
                    if found.is_some() {
                        return Err(Error::Invalid);
                    }
                    found = Some(i);
                }
            }
            found.ok_or(Error::Missing)
        };
        let mut extents = reservation.extents();
        let first = live[only(extents.next().ok_or(Error::Missing)?)?];
        let mut more: &'a [&'a Mapping] = &[];
        if let Some(second) = extents.next() {
            let start = only(second)?;
            let mut stop = start + 1;
            for id in extents {
                if only(id)? != stop {
                    return Err(Error::Missing);
                }
                stop += 1;
            }
            more = &live[start..stop];
        }
        let bytes = more.iter().try_fold(first.bytes(), |sum, m| {
            sum.checked_add(m.bytes()).ok_or(Error::Bounds)
        })?;
        Self::over(first, more, 0, bytes)
    }
    fn pieces(&self) -> Result<Pieces> {
        Pieces::of(self.mappings(), self.address(), self.bytes)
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
/// The most Mappings one range resolves through: a KV's extents.
const PIECES: usize = crate::memory::state::kv::KV_EXTENTS;
/// The Backing of each Mapping a VA range crosses, in VA order: one for a
/// range inside one Mapping, one an extent for a range across a KV's.
#[derive(Clone, Copy)]
struct Pieces {
    items: [Backing; PIECES],
    count: usize,
}
impl Pieces {
    fn of<'m>(
        mappings: impl Iterator<Item = &'m Mapping> + Clone,
        address: u64,
        bytes: u64,
    ) -> Result<Self> {
        extent(address, bytes)?;
        let (mut at, mut left) = (address, bytes);
        let mut pieces: Option<Self> = None;
        while left != 0 {
            let mut found = None;
            let mut next_start = at + left;
            for m in mappings.clone() {
                if contains(m, at) {
                    if found.replace(m).is_some() {
                        return Err(Error::Invalid);
                    }
                } else if m.virtual_address() > at {
                    next_start = next_start.min(m.virtual_address());
                }
            }
            let m = found.ok_or(Error::Missing)?;
            let inside = at - m.virtual_address();
            let bytes = left.min(m.bytes() - inside);
            // A second Mapping may start inside the piece we would skip.
            // Adjacent extents and mappings outside the region remain valid.
            if next_start < at + bytes {
                return Err(Error::Invalid);
            }
            let piece = Backing {
                object: m.object(),
                offset: m.object_offset() + inside,
                bytes,
            };
            match pieces.as_mut() {
                None => {
                    pieces = Some(Self {
                        items: [piece; PIECES],
                        count: 1,
                    })
                }
                Some(p) if p.count < PIECES => {
                    p.items[p.count] = piece;
                    p.count += 1;
                }
                Some(_) => return Err(Error::Bounds),
            }
            at += piece.bytes;
            left -= piece.bytes;
        }
        pieces.ok_or(Error::Bounds)
    }
    fn aliases(&self, other: &Self) -> bool {
        self.items[..self.count]
            .iter()
            .any(|&a| other.items[..other.count].iter().any(|&b| aliases(a, b)))
    }
}
fn contains(m: &Mapping, address: u64) -> bool {
    address >= m.virtual_address() && address - m.virtual_address() < m.bytes()
}
fn extent(address: u64, bytes: u64) -> Result<()> {
    if address == 0 || bytes == 0 || address.checked_add(bytes).is_none_or(|e| e > 1 << 57) {
        Err(Error::Bounds)
    } else {
        Ok(())
    }
}
/// Resolve a VA range through `mappings`: one piece a Mapping it crosses,
/// so a region across a KV's extents resolves through each extent's
/// Mapping. Two Mappings holding one address are refused.
fn locate<'m>(mappings: &[&'m Mapping], address: u64, bytes: u64) -> Result<Pieces> {
    Pieces::of(mappings.iter().copied(), address, bytes)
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
        let frame = snapshot.pieces()?;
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
            if main.aliases(&frame) || mirror.is_some_and(|b| b.aliases(&frame) || b.aliases(&main))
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
                if main.aliases(&a)
                    || b.is_some_and(|b| main.aliases(&b))
                    || mirror.is_some_and(|m| m.aliases(&a) || b.is_some_and(|b| m.aliases(&b)))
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
    pub(super) fn restores(&self, object: ObjectId, offset: u64, bytes: u64) -> bool {
        if self.direction != Direction::Restore || self.payload != bytes {
            return false;
        }
        let Ok(source) = self.snapshot.head(bytes) else {
            return false;
        };
        let mut next = offset;
        for piece in source.backing_pieces() {
            if piece.object != object || piece.offset != next {
                return false;
            }
            next += piece.bytes;
        }
        next - offset == bytes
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
        let signal = release.pieces()?;
        if copies.len() < self.copies
            || release.bytes != 4
            || release.address() & 3 != 0
            || signal.aliases(&self.snapshot.pieces()?)
        {
            return Err(Error::Bounds);
        }
        for r in self.regions {
            if signal.aliases(&locate(self.live, r.address, r.bytes)?)
                || r.mirror != 0 && signal.aliases(&locate(self.live, r.mirror, r.bytes)?)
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
