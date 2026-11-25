// SPDX-License-Identifier: MIT
//! Model-object placement and retained RAM byte allocations, serialized by the owner.
//!
//! Feed usable E820 RAM ranges after subtracting kernel/firmware/device ranges.
//! The identical range code manages VRAM (and optional disk byte extents).
//! RAM addresses are physical; VRAM addresses are device-local byte offsets;
//! optional disk ranges are byte extents. GPU virtual mappings are owned by hw.
//! Alignment belongs to each object/engine; neither size nor alignment is tied
//! to a page. Metadata capacity is a deployment bound, not a fixed placement.

pub use crate::resources::{
    table, Error, Kind, Location, Move, Object, ObjectId, Range, Result, Tier, TIERS,
};

pub mod access;
/// Coalescing byte allocations over retained original RAM Objects.
pub mod heap;
pub mod tier;

/// Sorted allocations within caller-declared ranges, not a buddy or page map.
/// Backing bytes and logical address domains share this same range mechanism.
/// Gaps between live spans are free; release needs no new metadata and gaps
/// coalesce automatically. First-fit is bounded by R regions and live ranges.
pub struct RangeAllocator<const R: usize> {
    regions: [Range; R],
    region_count: usize,
    live: [Range; R],
    live_count: usize,
}
impl<const R: usize> RangeAllocator<R> {
    pub const fn new() -> Self {
        Self {
            regions: [Range::EMPTY; R],
            region_count: 0,
            live: [Range::EMPTY; R],
            live_count: 0,
        }
    }
    pub fn add_range(&mut self, range: Range) -> Result<()> {
        range.end()?;
        if self.regions[..self.region_count]
            .iter()
            .any(|r| r.overlaps(range))
        {
            return Err(Error::Invalid);
        }
        let at = self.regions[..self.region_count].partition_point(|r| r.address < range.address);
        let left =
            at > 0 && self.regions[at - 1].address + self.regions[at - 1].bytes == range.address;
        let right =
            at < self.region_count && range.address + range.bytes == self.regions[at].address;
        if left {
            self.regions[at - 1].bytes += range.bytes;
            if right {
                self.regions[at - 1].bytes += self.regions[at].bytes;
                self.regions.copy_within(at + 1..self.region_count, at);
                self.region_count -= 1;
            }
        } else if right {
            self.regions[at].address = range.address;
            self.regions[at].bytes += range.bytes;
        } else {
            if self.region_count == R {
                return Err(Error::Capacity);
            }
            self.regions.copy_within(at..self.region_count, at + 1);
            self.regions[at] = range;
            self.region_count += 1;
        }
        Ok(())
    }
    fn reserve(&mut self, range: Range) -> Result<()> {
        let end = range.end()?;
        if !self.regions[..self.region_count]
            .iter()
            .any(|r| range.address >= r.address && end <= r.address + r.bytes)
        {
            return Err(Error::Invalid);
        }
        if self.live[..self.live_count]
            .iter()
            .any(|r| r.overlaps(range))
        {
            return Err(Error::NoSpace);
        }
        if self.live_count == R {
            return Err(Error::Capacity);
        }
        let at = self.live[..self.live_count].partition_point(|r| r.address < range.address);
        self.live.copy_within(at..self.live_count, at + 1);
        self.live[at] = range;
        self.live_count += 1;
        Ok(())
    }
    fn align(address: u64, alignment: u64) -> Result<u64> {
        if !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        address
            .checked_add(alignment - 1)
            .map(|n| n & !(alignment - 1))
            .ok_or(Error::NoSpace)
    }
    fn take(&mut self, bytes: u64, alignment: u64) -> Result<Range> {
        self.take_within(bytes, alignment, None)
    }
    fn take_within(&mut self, bytes: u64, alignment: u64, within: Option<Range>) -> Result<Range> {
        let bounds = within
            .map(|r| r.end().map(|end| (r.address, end)))
            .transpose()?;
        if bytes == 0 || !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        if self.live_count == R {
            return Err(Error::Capacity);
        }
        for i in 0..self.region_count {
            let region = self.regions[i];
            let end = region.end()?.min(bounds.map_or(u64::MAX, |(_, end)| end));
            let mut cursor = region.address.max(bounds.map_or(0, |(start, _)| start));
            if cursor >= end {
                continue;
            }
            for occupied in &self.live[..self.live_count] {
                if occupied.address >= end {
                    break;
                }
                if occupied.address + occupied.bytes <= cursor {
                    continue;
                }
                if let Ok(start) = Self::align(cursor, alignment) {
                    if start
                        .checked_add(bytes)
                        .is_some_and(|n| n <= occupied.address)
                    {
                        let range = Range {
                            address: start,
                            bytes,
                        };
                        self.reserve(range)?;
                        return Ok(range);
                    }
                }
                cursor = cursor.max(occupied.address + occupied.bytes);
            }
            if let Ok(start) = Self::align(cursor, alignment) {
                if start.checked_add(bytes).is_some_and(|n| n <= end) {
                    let range = Range {
                        address: start,
                        bytes,
                    };
                    self.reserve(range)?;
                    return Ok(range);
                }
            }
        }
        Err(Error::NoSpace)
    }
    fn release(&mut self, range: Range) -> Result<()> {
        let at = self.live[..self.live_count]
            .iter()
            .position(|r| *r == range)
            .ok_or(Error::Stale)?;
        self.live.copy_within(at + 1..self.live_count, at);
        self.live_count -= 1;
        self.live[self.live_count] = Range::EMPTY;
        Ok(())
    }
    pub fn stats(&self) -> Stats {
        self.stats_aligned(1).0
    }
    /// Free extents usable by an allocation with this alignment. Other
    /// accounting remains physical bytes, including unusable prefix slack.
    fn stats_aligned(&self, alignment: u64) -> (Stats, u64) {
        let align = |address: u64| {
            address
                .checked_add(alignment - 1)
                .map(|n| n & !(alignment - 1))
                .unwrap_or(u64::MAX)
        };
        let total_bytes = self.regions[..self.region_count]
            .iter()
            .map(|r| r.bytes)
            .sum();
        let allocated_bytes: u64 = self.live[..self.live_count].iter().map(|r| r.bytes).sum();
        let mut largest_free = 0;
        let mut aligned_free = 0;
        for region in &self.regions[..self.region_count] {
            let mut cursor = region.address;
            let end = region.address + region.bytes;
            for r in &self.live[..self.live_count] {
                if r.address >= end {
                    break;
                }
                if r.address + r.bytes <= cursor {
                    continue;
                }
                let gap = r.address.saturating_sub(align(cursor));
                largest_free = largest_free.max(gap);
                aligned_free += gap & !(alignment - 1);
                cursor = cursor.max(r.address + r.bytes);
            }
            let gap = end.saturating_sub(align(cursor));
            largest_free = largest_free.max(gap);
            aligned_free += gap & !(alignment - 1);
        }
        (
            Stats {
                total_bytes,
                allocated_bytes,
                free_bytes: total_bytes - allocated_bytes,
                largest_free,
                allocations: self.live_count,
            },
            aligned_free,
        )
    }
}
impl<const R: usize> Default for RangeAllocator<R> {
    fn default() -> Self {
        Self::new()
    }
}
/// Logical address reservation, independent of physical object backing.
/// Device VA and native KV token domains use this SAME range/ticket mechanism.
/// A fresh ticket prevents a retired Instance from releasing a reused address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressLease {
    pub ticket: u64,
    pub range: Range,
}
pub struct AddressReservations<const R: usize> {
    ranges: RangeAllocator<R>,
    leases: [Option<AddressLease>; R],
    next: u64,
}
impl<const R: usize> AddressReservations<R> {
    pub fn new(range: Range) -> Result<Self> {
        let mut ranges = RangeAllocator::new();
        ranges.add_range(range)?;
        Ok(Self {
            ranges,
            leases: [None; R],
            next: 0,
        })
    }
    /// Remove inherited device-owned intervals before issuing any lease.
    /// Exclusions consume region geometry, never releasable lease tickets.
    /// Repeated/overlapping exclusions are idempotent; all cuts are clipped
    /// to this broker's domain. No physical memory is inferred or reclaimed.
    pub fn exclude(&mut self, range: Range) -> Result<()> {
        let end = range.end()?;
        if self.next != 0 {
            return Err(Error::Busy);
        }
        let count = self.ranges.region_count;
        let removed = self.ranges.regions[..count]
            .iter()
            .filter(|r| range.address <= r.address && r.address + r.bytes <= end)
            .count();
        let split = self.ranges.regions[..count]
            .iter()
            .filter(|r| r.address < range.address && end < r.address + r.bytes)
            .count();
        if count - removed + split > R {
            return Err(Error::Capacity);
        }
        let mut i = 0;
        while i < self.ranges.region_count {
            let old = self.ranges.regions[i];
            let old_end = old.address + old.bytes;
            if end <= old.address || range.address >= old_end {
                i += 1;
                continue;
            }
            if range.address <= old.address && end >= old_end {
                self.ranges
                    .regions
                    .copy_within(i + 1..self.ranges.region_count, i);
                self.ranges.region_count -= 1;
                continue;
            }
            if old.address < range.address && end < old_end {
                self.ranges
                    .regions
                    .copy_within(i + 1..self.ranges.region_count, i + 2);
                self.ranges.regions[i] = Range {
                    address: old.address,
                    bytes: range.address - old.address,
                };
                self.ranges.regions[i + 1] = Range {
                    address: end,
                    bytes: old_end - end,
                };
                self.ranges.region_count += 1;
                i += 2;
            } else {
                self.ranges.regions[i] = if range.address <= old.address {
                    Range {
                        address: end,
                        bytes: old_end - end,
                    }
                } else {
                    Range {
                        address: old.address,
                        bytes: range.address - old.address,
                    }
                };
                i += 1;
            }
        }
        Ok(())
    }
    pub fn reserve(&mut self, bytes: u64, alignment: u64) -> Result<AddressLease> {
        self.reserve_within(bytes, alignment, None)
    }
    /// Reserve through the same domain/ledger, excluding addresses below a
    /// caller's read-only mapping-topology observation. No second allocator.
    pub fn reserve_from(
        &mut self,
        bytes: u64,
        alignment: u64,
        minimum: u64,
    ) -> Result<AddressLease> {
        let bytes_after = u64::MAX
            .checked_sub(minimum)
            .filter(|bytes| *bytes != 0)
            .ok_or(Error::NoSpace)?;
        self.reserve_within(
            bytes,
            alignment,
            Some(Range {
                address: minimum,
                bytes: bytes_after,
            }),
        )
    }
    fn reserve_within(
        &mut self,
        bytes: u64,
        alignment: u64,
        within: Option<Range>,
    ) -> Result<AddressLease> {
        let index = self
            .leases
            .iter()
            .position(Option::is_none)
            .ok_or(Error::Capacity)?;
        let ticket = self.next.checked_add(1).ok_or(Error::Capacity)?;
        let range = self.ranges.take_within(bytes, alignment, within)?;
        let lease = AddressLease { ticket, range };
        self.next = ticket;
        self.leases[index] = Some(lease);
        Ok(lease)
    }
    /// Preserve a compiled Image address inside an explicitly admitted domain.
    /// Metadata only: the page-table writer must separately reject live PTEs.
    pub fn reserve_at(&mut self, range: Range, alignment: u64) -> Result<AddressLease> {
        if !alignment.is_power_of_two() || range.address & (alignment - 1) != 0 {
            return Err(Error::Invalid);
        }
        let index = self
            .leases
            .iter()
            .position(Option::is_none)
            .ok_or(Error::Capacity)?;
        let ticket = self.next.checked_add(1).ok_or(Error::Capacity)?;
        self.ranges.reserve(range)?;
        let lease = AddressLease { ticket, range };
        self.next = ticket;
        self.leases[index] = Some(lease);
        Ok(lease)
    }
    /// Current allocation accounting in this domain's caller-defined units.
    pub fn stats(&self) -> Stats {
        self.ranges.stats()
    }
    /// No logical lease remains live; physical mappings are a separate owner.
    pub fn is_empty(&self) -> bool {
        self.leases.iter().all(Option::is_none)
    }
    pub fn covering(&self, range: Range) -> Result<AddressLease> {
        let end = range.end()?;
        self.leases
            .iter()
            .flatten()
            .find(|l| l.range.address <= range.address && end <= l.range.address + l.range.bytes)
            .copied()
            .ok_or(Error::Invalid)
    }
    pub fn get(&self, ticket: u64) -> Result<Range> {
        self.leases
            .iter()
            .flatten()
            .find(|l| l.ticket == ticket)
            .map(|l| l.range)
            .ok_or(Error::Stale)
    }
    /// The device owner must first retire every mapping, alias and pending
    /// device operation touching this range. This is address metadata only.
    pub fn release(&mut self, ticket: u64) -> Result<()> {
        let index = self
            .leases
            .iter()
            .position(|l| l.is_some_and(|l| l.ticket == ticket))
            .ok_or(Error::Stale)?;
        self.ranges.release(self.leases[index].unwrap().range)?;
        self.leases[index] = None;
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub total_bytes: u64,
    pub allocated_bytes: u64,
    pub free_bytes: u64,
    pub largest_free: u64,
    pub allocations: usize,
}

#[derive(Clone, Copy)]
struct Pending {
    destination: Location,
    version: u64,
}
/// One Object's record: its placement, pins and pending Move, and the
/// ledger's fact of the Instance that holds it. The owner fits the Entry's
/// former size, so the boot table's capacity is unchanged.
#[derive(Clone, Copy)]
struct Entry {
    generation: u32,
    object: Option<Object>,
    pins: u32,
    pending: Option<Pending>,
    /// The pending Move's transport failed; only resolve_fenced ends it.
    uncertain: bool,
    /// The holding Instance (0: the system's own memory).
    owner: u32,
}
impl Entry {
    const EMPTY: Self = Self {
        generation: 0,
        object: None,
        pins: 0,
        pending: None,
        uncertain: false,
        owner: 0,
    };
}

/// Instances whose evicted Images hold RAM back for their wakes.
pub const HOLDS: usize = 32;

fn owner_word(owner: u64) -> u32 {
    u32::try_from(owner).unwrap_or(u32::MAX)
}

/// An in-flight Op pins the current version; consume this once after its fence.
#[derive(Debug)]
pub struct Lease {
    id: ObjectId,
    version: u64,
}
impl Lease {
    pub fn object(&self) -> ObjectId {
        self.id
    }
}
/// Physical record capacity for an explicitly reserved metadata-byte budget.
/// This counts complete entries, including pins and in-flight Move state; it
/// is not a model, Request, batch, prompt or KV capacity.
pub const fn object_capacity_for_metadata(bytes: usize) -> usize {
    bytes / core::mem::size_of::<Entry>()
}

/// Use a distinct namespace per table. All methods are single-owner calls.
/// R bounds live ranges in EACH tier, including pending move destinations.
/// Capacity/NoSpace are admission failures, never a fallback to Linux memory.
///
/// The one physical-memory ledger. Each Object records the Instance that
/// holds it (the Instance the owner is acting for when it is allocated,
/// `act_for`), and RAM held back for an evicted Instance's wake is a hold
/// here (`hold`).
pub struct ObjectMemory<const O: usize, const R: usize> {
    namespace: u64,
    entries: [Entry; O],
    pools: [RangeAllocator<R>; 3],
    holds: [(u64, u64); HOLDS],
    acting: u64,
}
impl<const O: usize, const R: usize> ObjectMemory<O, R> {
    pub const fn new(namespace: u64) -> Self {
        assert!(O <= u32::MAX as usize);
        Self {
            namespace,
            entries: [Entry::EMPTY; O],
            pools: [const { RangeAllocator::new() }; 3],
            holds: [(0, 0); HOLDS],
            acting: 0,
        }
    }
    /// The Instance the owner acts for now: Objects allocated from here on
    /// belong to it. Returns the previous one, for the caller to restore.
    pub fn act_for(&mut self, owner: u64) -> u64 {
        core::mem::replace(&mut self.acting, owner)
    }
    pub fn acting(&self) -> u64 {
        self.acting
    }
    /// The Instance that holds this Object (0: the system).
    pub fn owner(&self, id: ObjectId) -> Result<u64> {
        Ok(u64::from(self.entries[self.index(id)?].owner))
    }
    /// Hand an Object to another holder, as a wake hands retained stages.
    pub fn set_owner(&mut self, id: ObjectId, owner: u64) -> Result<()> {
        let at = self.index(id)?;
        self.entries[at].owner = owner_word(owner);
        Ok(())
    }
    /// How many Objects `owner` holds in `tier`, and their bytes.
    pub fn owned(&self, owner: u64, tier: Tier) -> (usize, u64) {
        let owner = owner_word(owner);
        self.entries
            .iter()
            .filter(|e| e.owner == owner)
            .filter_map(|e| e.object)
            .filter(|o| o.location.tier == tier)
            .fold((0, 0), |(count, bytes), o| (count + 1, bytes + o.bytes))
    }
    /// Hold `bytes` of RAM back for `owner`'s wake: what its evicted Image
    /// needs back. Zero ends the hold. The RAM caches size their pools from
    /// the free RAM less every hold (`held`).
    pub fn hold(&mut self, owner: u64, bytes: u64) -> Result<()> {
        if owner == 0 {
            return Err(Error::Invalid);
        }
        if let Some(hold) = self.holds.iter_mut().find(|h| h.0 == owner) {
            *hold = if bytes == 0 { (0, 0) } else { (owner, bytes) };
            return Ok(());
        }
        if bytes == 0 {
            return Ok(());
        }
        let free = self
            .holds
            .iter_mut()
            .find(|h| h.0 == 0)
            .ok_or(Error::Capacity)?;
        *free = (owner, bytes);
        Ok(())
    }
    pub fn release_holds(&mut self) {
        self.holds = [(0, 0); HOLDS];
    }
    /// RAM held back for every evicted Instance's wake.
    pub fn held(&self) -> u64 {
        self.holds
            .iter()
            .fold(0u64, |sum, h| sum.saturating_add(h.1))
    }
    pub fn held_for(&self, owner: u64) -> u64 {
        self.holds
            .iter()
            .find(|h| owner != 0 && h.0 == owner)
            .map_or(0, |h| h.1)
    }
    pub fn add_range(&mut self, tier: Tier, range: Range) -> Result<()> {
        self.pools[tier as usize].add_range(range)
    }
    pub fn stats(&self, tier: Tier) -> Stats {
        self.pools[tier as usize].stats()
    }
    /// Read-only ordered allocation query over the original range ledger and
    /// Object records shared by all tiers.
    /// A non-owning numerical snapshot uses the SAME take implementation:
    /// first-fit KV can fragment the extent a later local allocation needs.
    /// This issues no ObjectIds, physical grants, mappings or reservations.
    /// Actual calls still admit their Objects against the live ledger.
    /// Zero bytes describe an absent role, not a physical allocation.
    pub fn needs_room_for(
        &self,
        tier: Tier,
        requests: impl IntoIterator<Item = Result<(u64, u64)>>,
    ) -> Result<bool> {
        let pool = &self.pools[tier as usize];
        let mut snapshot = RangeAllocator {
            regions: pool.regions,
            region_count: pool.region_count,
            live: pool.live,
            live_count: pool.live_count,
        };
        let (_, mut records) = self.occupancy();
        for request in requests {
            let (bytes, alignment) = request?;
            if bytes == 0 {
                continue;
            }
            if records == 0 {
                return Ok(true);
            }
            records -= 1;
            match snapshot.take(bytes, alignment) {
                Ok(_) => {}
                Err(Error::NoSpace | Error::Capacity) => return Ok(true),
                Err(error) => return Err(error),
            }
        }
        Ok(false)
    }
    pub fn largest_free_aligned(&self, tier: Tier, alignment: u64) -> Result<u64> {
        if !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        Ok(self.pools[tier as usize]
            .stats_aligned(alignment)
            .0
            .largest_free)
    }
    /// Sum of full aligned granules across every currently free extent.
    /// Unlike largest_free_aligned this admits a bank split across objects.
    pub fn free_aligned_bytes(&self, tier: Tier, alignment: u64) -> Result<u64> {
        if !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        Ok(self.pools[tier as usize].stats_aligned(alignment).1)
    }
    /// How many slots hold an object and how many are still free. A
    /// `Capacity` from an allocation names which of the two ran out only if
    /// the caller can see both numbers.
    pub fn occupancy(&self) -> (usize, usize) {
        self.entries.iter().fold((0, 0), |(used, free), e| {
            if e.object.is_some() {
                (used + 1, free)
            } else {
                (used, free + 1)
            }
        })
    }
    fn index(&self, id: ObjectId) -> Result<usize> {
        let at = id.slot as usize;
        if id.namespace != self.namespace
            || at >= O
            || self.entries[at].generation != id.generation
            || self.entries[at].object.is_none()
        {
            return Err(Error::Stale);
        }
        Ok(at)
    }
    fn available_slot(&self) -> Result<usize> {
        self.entries
            .iter()
            .position(|e| e.object.is_none() && e.generation < u32::MAX)
            .ok_or(Error::Capacity)
    }
    fn insert(&mut self, at: usize, kind: Kind, bytes: u64, location: Location) -> ObjectId {
        let generation = self.entries[at].generation + 1;
        let id = ObjectId {
            namespace: self.namespace,
            slot: at as u32,
            generation,
        };
        self.entries[at] = Entry {
            generation,
            object: Some(Object {
                id,
                kind,
                bytes,
                location,
                version: 1,
            }),
            pins: 0,
            pending: None,
            uncertain: false,
            owner: owner_word(self.acting),
        };
        id
    }
    pub fn allocate(
        &mut self,
        kind: Kind,
        tier: Tier,
        bytes: u64,
        alignment: u64,
    ) -> Result<ObjectId> {
        let at = self.available_slot()?;
        let range = self.pools[tier as usize].take(bytes, alignment)?;
        Ok(self.insert(
            at,
            kind,
            bytes,
            Location {
                tier,
                address: range.address,
            },
        ))
    }
    /// Import an Image's initial placement. The range must belong to this pool
    /// and be free; importing never silently adopts an overlapping live object.
    pub fn import(&mut self, kind: Kind, tier: Tier, range: Range) -> Result<ObjectId> {
        let at = self.available_slot()?;
        self.pools[tier as usize].reserve(range)?;
        Ok(self.insert(
            at,
            kind,
            range.bytes,
            Location {
                tier,
                address: range.address,
            },
        ))
    }
    /// Snapshot of the published placement. During a move it remains the old
    /// location, but pin() refuses new users until commit or fenced rollback.
    pub fn get(&self, id: ObjectId) -> Result<Object> {
        Ok(self.entries[self.index(id)?].object.unwrap())
    }
    pub fn objects(&self) -> impl Iterator<Item = Object> + '_ {
        self.entries.iter().filter_map(|e| e.object)
    }
    pub fn pin(&mut self, id: ObjectId) -> Result<Lease> {
        let at = self.index(id)?;
        let e = &mut self.entries[at];
        if e.pending.is_some() {
            return Err(Error::Busy);
        }
        e.pins = e.pins.checked_add(1).ok_or(Error::Capacity)?;
        Ok(Lease {
            id,
            version: e.object.unwrap().version,
        })
    }
    /// Read the placement covered by this actual current-generation pin.
    /// A copied ObjectId or physical address cannot stand in for the lease.
    pub fn pinned(&self, lease: &Lease) -> Result<Object> {
        let at = self.index(lease.id)?;
        let e = &self.entries[at];
        let object = e.object.unwrap();
        if e.pins == 0 || object.version != lease.version || e.pending.is_some() {
            return Err(Error::Stale);
        }
        Ok(object)
    }
    /// Failure returns the exact still-owned lease; an uncertain operation
    /// cannot lose its pin by consuming an error-only result.
    pub fn try_unpin(&mut self, lease: Lease) -> core::result::Result<(), (Error, Lease)> {
        let at = match self.index(lease.id) {
            Ok(at) => at,
            Err(e) => return Err((e, lease)),
        };
        let e = &mut self.entries[at];
        if e.object.unwrap().version != lease.version || e.pins == 0 {
            return Err((Error::Stale, lease));
        }
        e.pins -= 1;
        Ok(())
    }
    pub fn unpin(&mut self, lease: Lease) -> Result<()> {
        self.try_unpin(lease).map_err(|(e, _)| e)
    }
    pub fn free(&mut self, id: ObjectId) -> Result<()> {
        let at = self.index(id)?;
        let e = self.entries[at];
        if e.pins != 0 || e.pending.is_some() {
            return Err(Error::Busy);
        }
        let o = e.object.unwrap();
        self.pools[o.location.tier as usize].release(Range {
            address: o.location.address,
            bytes: o.bytes,
        })?;
        self.entries[at].object = None;
        Ok(())
    }
    fn movable(&self, id: ObjectId) -> Result<(usize, Object)> {
        self.movable_with_pins(id, 0)
    }
    fn movable_with_pins(&self, id: ObjectId, pins: u32) -> Result<(usize, Object)> {
        let at = self.index(id)?;
        let e = self.entries[at];
        if e.pins != pins || e.pending.is_some() {
            return Err(Error::Busy);
        }
        let object = e.object.unwrap();
        object.version.checked_add(1).ok_or(Error::Capacity)?;
        Ok((at, object))
    }
    pub fn begin_move(&mut self, id: ObjectId, tier: Tier, alignment: u64) -> Result<Move> {
        let (at, object) = self.movable(id)?;
        self.reserve_move(at, object, tier, alignment, None)
    }
    /// Place a relocation within an explicitly admitted namespace in the SAME
    /// allocator. Immutable Disk source gaps must never become cache targets.
    pub fn begin_move_within(
        &mut self,
        id: ObjectId,
        tier: Tier,
        alignment: u64,
        within: Range,
    ) -> Result<Move> {
        let (at, object) = self.movable(id)?;
        self.reserve_move(at, object, tier, alignment, Some(within))
    }
    /// Bind an initialization/copy Op between pinned object subranges.
    /// This descriptor does not reserve new backing or change either object's
    /// placement. It cannot be committed/aborted as a relocation: neither
    /// source nor target has a pending placement. Return both leases only
    /// after the transfer fence; publication belongs to the enclosing group.
    /// # Safety
    /// The owner keeps both leases and excludes other writers/source changes
    /// and all readers of the destination range until the copy fences.
    pub unsafe fn copy_range(
        &self,
        source: &Lease,
        target: &Lease,
        source_offset: u64,
        target_offset: u64,
        bytes: u64,
    ) -> Result<Move> {
        let mut object = self.get(source.id)?;
        let destination = self.get(target.id)?;
        if object.version != source.version || destination.version != target.version {
            return Err(Error::Stale);
        }
        if bytes == 0
            || source_offset > object.bytes
            || bytes > object.bytes - source_offset
            || target_offset > destination.bytes
            || bytes > destination.bytes - target_offset
        {
            return Err(Error::Invalid);
        }
        object.location.address += source_offset;
        object.bytes = bytes;
        let destination = Location {
            tier: destination.location.tier,
            address: destination.location.address + target_offset,
        };
        if object.location.tier == destination.tier
            && object.location.address < destination.address + bytes
            && destination.address < object.location.address + bytes
        {
            return Err(Error::Invalid);
        }
        Ok(Move::reserved(object, destination))
    }
    fn reserve_move(
        &mut self,
        at: usize,
        object: Object,
        tier: Tier,
        alignment: u64,
        within: Option<Range>,
    ) -> Result<Move> {
        let range = self.pools[tier as usize].take_within(object.bytes, alignment, within)?;
        let destination = Location {
            tier,
            address: range.address,
        };
        self.entries[at].pending = Some(Pending {
            destination,
            version: object.version,
        });
        self.entries[at].uncertain = false;
        Ok(Move::reserved(object, destination))
    }
    /// Exchange the sole mapping lease for a move reservation, atomically.
    /// The owner must first fence every user of that mapping. The page-table
    /// writer retains the old mapping and this non-Copy plan until both the
    /// data copy and replacement translations have completed. A second mapping
    /// or work lease blocks the exchange; admission errors return the original
    /// lease unchanged. Pending placement blocks all new pins and frees.
    pub fn begin_move_from_lease(
        &mut self,
        lease: Lease,
        tier: Tier,
        alignment: u64,
    ) -> core::result::Result<Move, (Error, Lease)> {
        self.begin_move_from_lease_within(lease, tier, alignment, None)
    }
    /// The same atomic pin exchange, confined to an explicitly admitted
    /// namespace. Cache destinations cannot use a free gap in an Image disk.
    /// Refusal returns the unchanged source pin and reserves no destination.
    pub fn begin_move_from_lease_within(
        &mut self,
        lease: Lease,
        tier: Tier,
        alignment: u64,
        within: Option<Range>,
    ) -> core::result::Result<Move, (Error, Lease)> {
        let (at, object) = match self.movable_with_pins(lease.id, 1) {
            Ok(value) => value,
            Err(error) => return Err((error, lease)),
        };
        if object.version != lease.version {
            return Err((Error::Stale, lease));
        }
        match self.reserve_move(at, object, tier, alignment, within) {
            Ok(plan) => {
                // No callback or hardware publication occurs between reserving
                // destination storage and consuming the unique source lease.
                self.entries[at].pins = 0;
                Ok(plan)
            }
            Err(error) => Err((error, lease)),
        }
    }
    /// Same-tier compaction uses an explicit FREE destination, at object
    /// granularity. Core schedules its copy Op; this never moves bytes itself.
    pub fn begin_move_at(&mut self, id: ObjectId, destination: Location) -> Result<Move> {
        let (at, object) = self.movable(id)?;
        let range = Range {
            address: destination.address,
            bytes: object.bytes,
        };
        self.pools[destination.tier as usize].reserve(range)?;
        self.entries[at].pending = Some(Pending {
            destination,
            version: object.version,
        });
        self.entries[at].uncertain = false;
        Ok(Move::reserved(object, destination))
    }
    fn pending(&self, plan: &Move) -> Result<usize> {
        let at = self.index(plan.object().id)?;
        let p = self.entries[at].pending.ok_or(Error::Stale)?;
        if p.destination != plan.destination()
            || p.version != plan.object().version
            || self.entries[at].object != Some(plan.object())
        {
            return Err(Error::Stale);
        }
        Ok(at)
    }
    /// Ownership is uncertain after a transport failure. Retain the plan and
    /// both allocations. Only resolve_fenced() may release either range now.
    pub fn quarantine(&mut self, plan: &Move) -> Result<()> {
        let at = self.pending(plan)?;
        self.entries[at].uncertain = true;
        Ok(())
    }
    /// Caller guarantees all data-copy AND GPU page-table/TLB operations have
    /// completed before publication. Hardware accessors must use pinned objects.
    pub fn commit_move(&mut self, plan: Move) -> core::result::Result<(), (Error, Move)> {
        self.finish(plan, true, false)
    }
    /// Caller guarantees the failed/cancelled move cannot perform further DMA.
    pub fn abort_move(&mut self, plan: Move) -> core::result::Result<(), (Error, Move)> {
        self.finish(plan, false, false)
    }
    /// Explicit recovery after a reset/completion fence resolves quarantine.
    pub fn resolve_fenced(
        &mut self,
        plan: Move,
        publish_destination: bool,
    ) -> core::result::Result<(), (Error, Move)> {
        self.finish(plan, publish_destination, true)
    }
    fn finish(
        &mut self,
        plan: Move,
        commit: bool,
        recovered: bool,
    ) -> core::result::Result<(), (Error, Move)> {
        let at = match self.pending(&plan) {
            Ok(at) => at,
            Err(e) => return Err((e, plan)),
        };
        if self.entries[at].uncertain && !recovered {
            return Err((Error::Uncertain, plan));
        }
        let release = if commit {
            plan.object().location
        } else {
            plan.destination()
        };
        if let Err(e) = self.pools[release.tier as usize].release(Range {
            address: release.address,
            bytes: plan.object().bytes,
        }) {
            return Err((e, plan));
        }
        if commit {
            let o = self.entries[at].object.as_mut().unwrap();
            o.location = plan.destination();
            o.version += 1;
        }
        self.entries[at].pending = None;
        self.entries[at].uncertain = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn memory() -> ObjectMemory<8, 16> {
        let mut m = ObjectMemory::new(42);
        m.add_range(
            Tier::Ram,
            Range {
                address: 101,
                bytes: 1000,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 2001,
                bytes: 1000,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Vram,
            Range {
                address: 0x10000,
                bytes: 1000,
            },
        )
        .unwrap();
        m
    }
    #[test]
    fn instance_addresses_are_disjoint_and_retired_tickets_cannot_free_reuse() {
        let mut va = AddressReservations::<3>::new(Range {
            address: 0x4200000000,
            bytes: 24 << 30,
        })
        .unwrap();
        let a = va.reserve(6 << 30, 2 << 20).unwrap();
        let b = va.reserve(7 << 30, 2 << 20).unwrap();
        assert!(a.range.address + a.range.bytes <= b.range.address);
        assert_eq!(va.reserve(12 << 30, 2 << 20), Err(Error::NoSpace));
        assert_eq!(va.get(a.ticket), Ok(a.range));
        va.release(a.ticket).unwrap();
        let c = va.reserve(6 << 30, 2 << 20).unwrap();
        assert_eq!(c.range, a.range);
        assert_ne!(c.ticket, a.ticket);
        assert_eq!(va.release(a.ticket), Err(Error::Stale));
        assert_eq!(va.get(c.ticket), Ok(c.range));
        let d = va.reserve(1 << 30, 2 << 20).unwrap();
        assert_eq!(va.reserve(4096, 4096), Err(Error::Capacity));
        va.release(b.ticket).unwrap();
        va.release(c.ticket).unwrap();
        va.release(d.ticket).unwrap();
        assert_eq!(va.reserve(24 << 30, 4096).unwrap().range.bytes, 24 << 30);
    }
    #[test]
    fn exact_image_addresses_preserve_gaps_and_reject_overlap_or_stale_reuse() {
        let mut va = AddressReservations::<4>::new(Range {
            address: 4096,
            bytes: (1 << 47) - 4096,
        })
        .unwrap();
        let r = Range {
            address: 0x7fa527600000,
            bytes: 2 << 20,
        };
        assert_eq!(va.reserve_at(r, 3), Err(Error::Invalid));
        let a = va.reserve_at(r, 4096).unwrap();
        assert_eq!(a.ticket, 1);
        assert_eq!(va.reserve_at(r, 4096), Err(Error::NoSpace));
        assert_eq!(
            va.reserve_at(
                Range {
                    address: u64::MAX - 4095,
                    bytes: 8192
                },
                4096
            ),
            Err(Error::Invalid)
        );
        assert_eq!(
            va.covering(Range {
                address: r.address + 4096,
                bytes: 4096
            }),
            Ok(a)
        );
        assert_eq!(
            va.covering(Range {
                address: r.address + r.bytes - 4096,
                bytes: 8192
            }),
            Err(Error::Invalid)
        );
        assert_eq!(va.reserve(4096, 4096).unwrap().range.address, 4096);
        va.release(a.ticket).unwrap();
        let b = va.reserve_at(r, 4096).unwrap();
        assert_ne!(a.ticket, b.ticket);
        assert_eq!(va.release(a.ticket), Err(Error::Stale));
    }
    #[test]
    fn copy_range_pins_existing_backing_without_placement_or_scratch_allocation() {
        let mut m = ObjectMemory::<4, 4>::new(91);
        m.add_range(
            Tier::Disk,
            Range {
                address: 8192,
                bytes: 4096,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 32768,
                bytes: 4096,
            },
        )
        .unwrap();
        let source = m.allocate(Kind::Tensor, Tier::Disk, 2048, 1).unwrap();
        let target = m.allocate(Kind::Tensor, Tier::Ram, 2048, 1).unwrap();
        let a = m.pin(source).unwrap();
        let b = m.pin(target).unwrap();
        let free = m.stats(Tier::Ram).free_bytes;
        let plan = unsafe { m.copy_range(&a, &b, 17, 29, 1024) }.unwrap();
        assert_eq!(
            (
                plan.object().location.address,
                plan.destination().address,
                plan.object().bytes
            ),
            (8209, 32797, 1024)
        );
        assert_eq!(m.stats(Tier::Ram).free_bytes, free);
        assert_eq!(m.free(target), Err(Error::Busy));
        assert_eq!(m.begin_move(target, Tier::Ram, 1).unwrap_err(), Error::Busy);
        assert_eq!(
            unsafe { m.copy_range(&a, &b, 1025, 0, 1024) }.unwrap_err(),
            Error::Invalid
        );
        assert_eq!(m.commit_move(plan).unwrap_err().0, Error::Stale);
        m.unpin(a).unwrap();
        m.unpin(b).unwrap();
        assert_eq!(m.get(target).unwrap().location.address, 32768);
        m.free(source).unwrap();
        m.free(target).unwrap();
    }
    #[test]
    fn inherited_address_exclusions_merge_and_never_become_leases() {
        let mut a = AddressReservations::<8>::new(Range {
            address: 4096,
            bytes: 4096 * 16,
        })
        .unwrap();
        a.exclude(Range {
            address: 0,
            bytes: 8192,
        })
        .unwrap();
        a.exclude(Range {
            address: 12288,
            bytes: 8192,
        })
        .unwrap();
        a.exclude(Range {
            address: 16384,
            bytes: 8192,
        })
        .unwrap();
        a.exclude(Range {
            address: 24576,
            bytes: 4096,
        })
        .unwrap();
        assert_eq!(
            a.reserve_at(
                Range {
                    address: 16384,
                    bytes: 4096
                },
                4096
            ),
            Err(Error::Invalid)
        );
        let x = a.reserve(4096, 4096).unwrap();
        assert_eq!((x.ticket, x.range.address), (1, 8192));
        let y = a.reserve(8192, 4096).unwrap();
        assert_eq!(y.range.address, 28672);
        assert_eq!(
            a.exclude(Range {
                address: 28672,
                bytes: 4096
            }),
            Err(Error::Busy)
        );
        a.release(x.ticket).unwrap();
        a.release(y.ticket).unwrap();
        assert_eq!(a.reserve(8192, 4096).unwrap().range.address, 28672);
        let mut tight = AddressReservations::<1>::new(Range {
            address: 0,
            bytes: 16384,
        })
        .unwrap();
        assert_eq!(
            tight.exclude(Range {
                address: 4096,
                bytes: 4096
            }),
            Err(Error::Capacity)
        );
        assert_eq!(tight.reserve(16384, 1).unwrap().range.address, 0);
    }
    #[test]
    fn address_admission_rejects_overflow_without_consuming_metadata() {
        assert!(matches!(
            AddressReservations::<2>::new(Range {
                address: u64::MAX,
                bytes: 1
            }),
            Err(Error::Invalid)
        ));
        let mut va = AddressReservations::<2>::new(Range {
            address: 0,
            bytes: 4096,
        })
        .unwrap();
        assert_eq!(va.reserve(0, 4096), Err(Error::Invalid));
        assert_eq!(va.reserve(1, 3), Err(Error::Invalid));
        assert_eq!(va.reserve(u64::MAX, 4096), Err(Error::NoSpace));
        assert_eq!(va.reserve(4096, 4096).unwrap().ticket, 1);
    }
    #[test]
    fn object_sizes_gaps_and_stale_ids() {
        let mut m = memory();
        let a = m.allocate(Kind::Tensor, Tier::Ram, 37, 1).unwrap();
        let b = m.allocate(Kind::KvBlock, Tier::Ram, 55, 16).unwrap();
        assert_eq!(m.get(a).unwrap().location.address, 101);
        assert_eq!(m.get(b).unwrap().location.address, 144);
        m.free(a).unwrap();
        let c = m.allocate(Kind::Expert, Tier::Ram, 37, 1).unwrap();
        assert_eq!(c.slot, a.slot);
        assert_ne!(c.generation, a.generation);
        assert_eq!(m.get(a), Err(Error::Stale));
        assert_eq!(m.free(a), Err(Error::Stale));
        m.free(b).unwrap();
        m.free(c).unwrap();
        assert_eq!(m.stats(Tier::Ram).free_bytes, 2000);
        assert_eq!(m.stats(Tier::Ram).largest_free, 1000);
    }
    #[test]
    fn move_retains_source_and_fences_version() {
        let mut m = memory();
        let id = m.allocate(Kind::Gradient, Tier::Ram, 73, 32).unwrap();
        let original = m.get(id).unwrap();
        let lease = m.pin(id).unwrap();
        assert_eq!(m.begin_move(id, Tier::Vram, 16).err(), Some(Error::Busy));
        m.unpin(lease).unwrap();
        let plan = m.begin_move(id, Tier::Vram, 16).unwrap();
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.pin(id).err(), Some(Error::Busy));
        assert_eq!(m.free(id), Err(Error::Busy));
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 73);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 73);
        m.commit_move(plan).unwrap();
        let moved = m.get(id).unwrap();
        assert_eq!(moved.location.tier, Tier::Vram);
        assert_eq!(moved.version, original.version + 1);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
        m.free(id).unwrap();
    }
    #[test]
    fn mapped_move_exchanges_only_the_exclusive_lease_and_retains_both_ranges() {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Vram, 73, 16).unwrap();
        let original = m.get(id).unwrap();
        let mapping = m.pin(id).unwrap();
        let user = m.pin(id).unwrap();
        let (error, mapping) = m.begin_move_from_lease(mapping, Tier::Ram, 16).unwrap_err();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
        m.unpin(user).unwrap();
        // Failed destination admission leaves a usable mapping lease, rather
        // than leaking a pin or leaving an unguarded source interval.
        let (error, mapping) = m
            .begin_move_from_lease(mapping, Tier::Disk, 16)
            .unwrap_err();
        assert_eq!(error, Error::NoSpace);
        assert_eq!(m.free(id), Err(Error::Busy));
        let plan = m.begin_move_from_lease(mapping, Tier::Ram, 16).unwrap();
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 73);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 73);
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.pin(id).err(), Some(Error::Busy));
        assert_eq!(m.free(id), Err(Error::Busy));
        assert_eq!(m.begin_move(id, Tier::Ram, 16).err(), Some(Error::Busy));
        m.quarantine(&plan).unwrap();
        let (error, plan) = m.commit_move(plan).unwrap_err();
        assert_eq!(error, Error::Uncertain);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 73);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 73);
        m.resolve_fenced(plan, true).unwrap();
        let published = m.get(id).unwrap();
        assert_eq!(published.id, original.id);
        assert_eq!(published.version, original.version + 1);
        assert_eq!(published.location.tier, Tier::Ram);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 0);
        let mapping = m.pin(id).unwrap();
        m.unpin(mapping).unwrap();
        m.free(id).unwrap();
    }
    #[test]
    fn quarantine_cancel_and_failed_move_are_atomic() {
        let mut m = memory();
        let id = m.allocate(Kind::Program, Tier::Ram, 99, 1).unwrap();
        let old = m.get(id).unwrap();
        let plan = m.begin_move(id, Tier::Vram, 1).unwrap();
        m.quarantine(&plan).unwrap();
        let (error, plan) = m.abort_move(plan).unwrap_err();
        assert_eq!(error, Error::Uncertain);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 99);
        m.resolve_fenced(plan, false).unwrap();
        assert_eq!(m.get(id).unwrap(), old);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 0);
        assert_eq!(m.begin_move(id, Tier::Disk, 1).err(), Some(Error::NoSpace));
        assert_eq!(m.get(id).unwrap(), old);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 99);
    }
    #[test]
    fn fragmentation_compacts_whole_objects() {
        let mut m = ObjectMemory::<5, 10>::new(1);
        m.add_range(
            Tier::Ram,
            Range {
                address: 0,
                bytes: 100,
            },
        )
        .unwrap();
        let a = m.allocate(Kind::Tensor, Tier::Ram, 25, 1).unwrap();
        let b = m.allocate(Kind::Tensor, Tier::Ram, 25, 1).unwrap();
        let c = m.allocate(Kind::Tensor, Tier::Ram, 25, 1).unwrap();
        let d = m.allocate(Kind::Tensor, Tier::Ram, 25, 1).unwrap();
        m.free(a).unwrap();
        m.free(c).unwrap();
        assert_eq!(
            m.allocate(Kind::Expert, Tier::Ram, 40, 1),
            Err(Error::NoSpace)
        );
        let plan = m
            .begin_move_at(
                b,
                Location {
                    tier: Tier::Ram,
                    address: 0,
                },
            )
            .unwrap();
        m.commit_move(plan).unwrap();
        let large = m.allocate(Kind::Expert, Tier::Ram, 40, 1).unwrap();
        assert_eq!(m.get(large).unwrap().location.address, 25);
        m.free(b).unwrap();
        m.free(d).unwrap();
        m.free(large).unwrap();
        assert_eq!(m.stats(Tier::Ram).largest_free, 100);
    }
    #[test]
    fn adjacent_e820_regions_merge_even_with_full_region_metadata() {
        let mut m = ObjectMemory::<2, 2>::new(5);
        m.add_range(
            Tier::Ram,
            Range {
                address: 10,
                bytes: 10,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 30,
                bytes: 10,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 20,
                bytes: 10,
            },
        )
        .unwrap();
        let id = m.allocate(Kind::Tensor, Tier::Ram, 30, 1).unwrap();
        assert_eq!(m.get(id).unwrap().location.address, 10);
        assert_eq!(m.objects().count(), 1);
    }
    #[test]
    fn initial_placement_holes_capacity_and_overflow() {
        let mut m = ObjectMemory::<2, 2>::new(3);
        assert_eq!(
            m.add_range(
                Tier::Ram,
                Range {
                    address: u64::MAX,
                    bytes: 1
                }
            ),
            Err(Error::Invalid)
        );
        m.add_range(
            Tier::Ram,
            Range {
                address: 3,
                bytes: 97,
            },
        )
        .unwrap();
        assert_eq!(
            m.add_range(
                Tier::Ram,
                Range {
                    address: 50,
                    bytes: 1
                }
            ),
            Err(Error::Invalid)
        );
        let a = m
            .import(
                Kind::Program,
                Tier::Ram,
                Range {
                    address: 30,
                    bytes: 20,
                },
            )
            .unwrap();
        assert_eq!(
            m.import(
                Kind::Tensor,
                Tier::Ram,
                Range {
                    address: 35,
                    bytes: 1
                }
            ),
            Err(Error::NoSpace)
        );
        assert_eq!(
            m.allocate(Kind::Tensor, Tier::Ram, 1, 3),
            Err(Error::Invalid)
        );
        let b = m.allocate(Kind::Tensor, Tier::Ram, 20, 1).unwrap();
        assert_eq!(
            m.allocate(Kind::Tensor, Tier::Ram, 1, 1),
            Err(Error::Capacity)
        );
        assert_eq!(m.get(a).unwrap().location.address, 30);
        m.free(a).unwrap();
        m.free(b).unwrap();
        assert_eq!(m.stats(Tier::Ram).free_bytes, 97);
    }
    #[test]
    fn allocation_preflight_accounts_for_records_shared_by_all_tiers() {
        let mut memory = ObjectMemory::<3, 8>::new(9);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 4096,
                        bytes: 1 << 20,
                    },
                )
                .unwrap();
        }
        let ram = memory
            .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
            .unwrap();
        let before = memory.stats(Tier::Vram).free_bytes;
        assert_eq!(
            memory.needs_room_for(Tier::Vram, [Ok((4096, 4096)); 3]),
            Ok(true)
        );
        assert_eq!(
            memory.needs_room_for(
                Tier::Vram,
                [Ok((0, 4096)), Ok((4096, 4096)), Ok((4096, 4096))]
            ),
            Ok(false)
        );
        assert_eq!(memory.occupancy(), (1, 2));
        assert_eq!(memory.stats(Tier::Vram).free_bytes, before);
        let vram = memory
            .allocate(Kind::Tensor, Tier::Vram, 4096, 4096)
            .unwrap();
        let other = memory
            .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
            .unwrap();
        assert_eq!(
            memory.needs_room_for(Tier::Vram, [Ok((4096, 4096))]),
            Ok(true)
        );
        assert_eq!(
            memory.needs_room_for(Tier::Vram, [Ok((0, 4096))]),
            Ok(false)
        );
        memory.free(ram).unwrap();
        assert_eq!(
            memory.needs_room_for(Tier::Vram, [Ok((4096, 4096))]),
            Ok(false)
        );
        assert_eq!(memory.get(vram).unwrap().location.tier, Tier::Vram);
        assert_eq!(memory.get(other).unwrap().location.tier, Tier::Ram);
    }

    #[test]
    fn aligned_capacity_matches_actual_placement() {
        let mut memory = ObjectMemory::<8, 8>::new(9);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 3,
                    bytes: 10000,
                },
            )
            .unwrap();
        let capacity = memory.largest_free_aligned(Tier::Ram, 4096).unwrap();
        assert_eq!(capacity, 5907);
        let object = memory
            .allocate(Kind::Expert, Tier::Ram, capacity, 4096)
            .unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 4093);
        assert_eq!(memory.largest_free_aligned(Tier::Ram, 4096).unwrap(), 0);
        memory.free(object).unwrap();
        assert_eq!(
            memory.largest_free_aligned(Tier::Ram, 4096).unwrap(),
            capacity
        );
    }

    #[test]
    fn bank_capacity_spans_disjoint_aligned_extents() {
        let mut memory = ObjectMemory::<8, 8>::new(9);
        for address in [3, 0x4003] {
            memory
                .add_range(
                    Tier::Ram,
                    Range {
                        address,
                        bytes: 10000,
                    },
                )
                .unwrap();
        }
        assert_eq!(memory.largest_free_aligned(Tier::Ram, 4096).unwrap(), 5907);
        assert_eq!(memory.free_aligned_bytes(Tier::Ram, 4096).unwrap(), 8192);
        assert!(memory
            .allocate(Kind::Expert, Tier::Ram, 8192, 4096)
            .is_err());
        let a = memory
            .allocate(Kind::Expert, Tier::Ram, 4096, 4096)
            .unwrap();
        let b = memory
            .allocate(Kind::Expert, Tier::Ram, 4096, 4096)
            .unwrap();
        assert_eq!(memory.free_aligned_bytes(Tier::Ram, 4096).unwrap(), 0);
        memory.free(a).unwrap();
        memory.free(b).unwrap();
        assert_eq!(memory.free_aligned_bytes(Tier::Ram, 4096).unwrap(), 8192);
    }

    const MIB: u64 = 1 << 20;
    fn ledger() -> ObjectMemory<16, 32> {
        let mut m = ObjectMemory::new(5);
        for (tier, address) in [(Tier::Ram, 1 << 30), (Tier::Vram, 0), (Tier::Disk, 0)] {
            m.add_range(
                tier,
                Range {
                    address,
                    bytes: 64 * MIB,
                },
            )
            .unwrap();
        }
        m
    }
    #[test]
    fn owner_records_follow_park_wake_and_shrink() {
        let mut m = ledger();
        // Flash (1) adopts a pool of two chunks; the 27B (2) reads its body.
        m.act_for(1);
        let kept = m
            .allocate(Kind::Expert, Tier::Ram, 4 * MIB, 2 * MIB)
            .unwrap();
        let surplus = m
            .allocate(Kind::Expert, Tier::Ram, 4 * MIB, 2 * MIB)
            .unwrap();
        assert_eq!(m.act_for(2), 1);
        let body = m
            .allocate(Kind::Tensor, Tier::Ram, 16 * MIB, 2 * MIB)
            .unwrap();
        let weights = m
            .allocate(Kind::Tensor, Tier::Vram, 8 * MIB, 2 * MIB)
            .unwrap();
        assert_eq!(m.owned(1, Tier::Ram), (2, 8 * MIB));
        assert_eq!(m.owned(2, Tier::Ram), (1, 16 * MIB));
        assert_eq!(m.owner(body), Ok(2));
        // Park: the VRAM goes, the body stays retained under its owner.
        m.free(weights).unwrap();
        assert_eq!(m.owned(2, Tier::Vram), (0, 0));
        assert_eq!(m.owned(2, Tier::Ram), (1, 16 * MIB));
        // RAM eviction: the body goes back and its wake's need is held.
        m.free(body).unwrap();
        m.hold(2, 16 * MIB).unwrap();
        assert_eq!(m.owned(2, Tier::Ram), (0, 0));
        assert_eq!(
            (m.held(), m.held_for(2), m.held_for(1)),
            (16 * MIB, 16 * MIB, 0)
        );
        assert_eq!(m.hold(0, MIB), Err(Error::Invalid));
        // Shrink: Flash gives its surplus chunk back.
        m.act_for(1);
        m.free(surplus).unwrap();
        assert_eq!(m.owned(1, Tier::Ram), (1, 4 * MIB));
        assert_eq!(m.owner(kept), Ok(1));
        // Wake: the body comes back under its owner and the hold ends.
        m.act_for(2);
        let body = m
            .allocate(Kind::Tensor, Tier::Ram, 16 * MIB, 2 * MIB)
            .unwrap();
        m.hold(2, 0).unwrap();
        assert_eq!(m.owned(2, Tier::Ram), (1, 16 * MIB));
        assert_eq!(m.held(), 0);
        // A handoff names the new holder; a Move keeps it.
        m.set_owner(body, 3).unwrap();
        let plan = m.begin_move(body, Tier::Vram, 2 * MIB).unwrap();
        m.commit_move(plan).unwrap();
        assert_eq!(m.owned(3, Tier::Vram), (1, 16 * MIB));
        m.release_holds();
        for owner in 1..=HOLDS as u64 {
            m.hold(owner, MIB).unwrap();
        }
        assert_eq!(m.hold(HOLDS as u64 + 1, MIB), Err(Error::Capacity));
        assert_eq!(m.held(), HOLDS as u64 * MIB);
    }
    #[test]
    fn the_ledger_keeps_the_entry_size() {
        // The boot table's Object capacity comes from the Entry's size.
        assert_eq!(core::mem::size_of::<Entry>(), 96);
    }
}

pub mod prefix;

pub mod state;
pub use state::abi as state_abi;
pub use state::kv::{KvBacking, KvPool, KvReservation, PoolSource, ReservationSource};
/// The state layer's names, at the root a model reads them by: a model
/// speaks of Banks, Regions and Versions, not of the module that holds them.
pub use state::{
    commit_batch, copy_version, initialize, Bank, BankError, BankRange, Commit, Region,
    SchemaWorkspace, Version,
};
