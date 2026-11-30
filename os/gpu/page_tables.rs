// SPDX-License-Identifier: MIT
//! Owner-serialized VRAM objects and Blackwell VER3 page-table updates.
//! The allocator is core::memory, not an independent GPU heap. Hardware tables
//! are driver-private Program objects retained until device reset. No faults,
//! processes, Linux allocator or RM entry is used here.

use crate::memory::{Error, Kind, Lease, Location, ObjectId, ObjectMemory, Range, Tier};
pub mod bar;
pub mod demand;
pub mod mmu;
mod relocation;
pub use relocation::{CopyComplete, PendingCopyDestination, PendingRelocation, Relocation};

const PAGE: u64 = 4096;
const LARGE: u64 = 2 << 20;
const LEAF_ENTRIES: usize = PAGE as usize / core::mem::size_of::<u64>();
#[repr(C)]
pub struct BackingGeometry {
    pub granule: u64,
    pub span: u64,
}
/// One large-page leaf table, independent of model or available free memory.
pub const fn backing_geometry() -> BackingGeometry {
    BackingGeometry {
        granule: LARGE,
        span: LARGE * (LEAF_ENTRIES / leaf_stride(LARGE)) as u64,
    }
}

const ADDRESS: u64 = 0x000f_ffff_ffff_f000;

/// An MMU completion is distinct from a work completion. The caller must
/// quiesce work using the affected VA range before changing its translations.
pub trait Hardware {
    type Fence;
    fn read(&mut self, at: Location) -> Result<u64, Error>;
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error>;
    /// Contiguous PTEs, bounded by one leaf. Implementations may hold a
    /// device aperture for the whole range; flush publishes the update.
    fn read_entries(&mut self, at: Location, values: &mut [u64]) -> Result<(), Error> {
        for (i, value) in values.iter_mut().enumerate() {
            *value = self.read(Location {
                address: at.address + i as u64 * 8,
                ..at
            })?;
        }
        Ok(())
    }
    fn write_entries(&mut self, at: Location, values: &[u64]) -> Result<(), Error> {
        for (i, value) in values.iter().enumerate() {
            self.write(
                Location {
                    address: at.address + i as u64 * 8,
                    ..at
                },
                *value,
            )?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error>;
    fn invalidate(&mut self, root: Location) -> Result<Self::Fence, Error>;
    fn completed(&mut self, fence: &Self::Fence) -> Result<bool, Error>;
    fn zero_table(&mut self, at: Location) -> Result<(), Error> {
        for off in (0..PAGE).step_by(8) {
            self.write(
                Location {
                    address: at.address + off,
                    ..at
                },
                0,
            )?;
        }
        Ok(())
    }
}

// Reserve the complete directory transaction without touching the device.
// New tables read as zero; staged parent pointers make later walks see the
// same topology that will be published. Capacity failures can release every
// reservation because no hardware reference has escaped.
struct Prepared<'a, H: Hardware, const N: usize> {
    hw: &'a mut H,
    tables: [Option<Location>; N],
    links: [Option<(Location, u64)>; N],
}
impl<H: Hardware, const N: usize> Prepared<'_, H, N> {
    fn publish(self) -> Result<(), Error> {
        for p in self.tables.into_iter().flatten() {
            self.hw.zero_table(p)?;
        }
        self.hw.flush()?;
        for (p, value) in self.links.into_iter().flatten() {
            self.hw.write(p, value)?;
        }
        self.hw.flush()
    }
}
impl<H: Hardware, const N: usize> Hardware for Prepared<'_, H, N> {
    type Fence = H::Fence;
    fn read(&mut self, p: Location) -> Result<u64, Error> {
        if let Some((_, value)) = self.links.iter().flatten().find(|(at, _)| *at == p) {
            return Ok(*value);
        }
        if self
            .tables
            .iter()
            .flatten()
            .any(|t| t.tier == p.tier && p.address >= t.address && p.address - t.address < PAGE)
        {
            return Ok(0);
        }
        self.hw.read(p)
    }
    fn read_entries(&mut self, p: Location, values: &mut [u64]) -> Result<(), Error> {
        if values.len() > 512 || p.address & 7 != 0 {
            return Err(Error::Invalid);
        }
        let bytes = values.len() as u64 * 8;
        if bytes > PAGE - (p.address & (PAGE - 1)) {
            return Err(Error::Invalid);
        }
        if self
            .tables
            .iter()
            .flatten()
            .any(|t| t.tier == p.tier && p.address >= t.address && p.address - t.address < PAGE)
        {
            // Unpublished tables are logically zero. Do not rescan the entire
            // shadow transaction for every PTE in a checkpoint-sized mapping.
            values.fill(0);
        } else {
            self.hw.read_entries(p, values)?;
        }
        // Parent pointers staged inside the queried range override either
        // backing. This preserves the same topology as individual read().
        for (at, value) in self.links.iter().flatten() {
            if at.tier == p.tier && at.address >= p.address && at.address - p.address < bytes {
                values[((at.address - p.address) / 8) as usize] = *value;
            }
        }
        Ok(())
    }
    fn write(&mut self, p: Location, value: u64) -> Result<(), Error> {
        let free = self
            .links
            .iter_mut()
            .find(|v| v.is_none())
            .ok_or(Error::Capacity)?;
        *free = Some((p, value));
        Ok(())
    }
    fn zero_table(&mut self, p: Location) -> Result<(), Error> {
        let free = self
            .tables
            .iter_mut()
            .find(|v| v.is_none())
            .ok_or(Error::Capacity)?;
        *free = Some(p);
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn invalidate(&mut self, root: Location) -> Result<Self::Fence, Error> {
        self.hw.invalidate(root)
    }
    fn completed(&mut self, fence: &Self::Fence) -> Result<bool, Error> {
        self.hw.completed(fence)
    }
}

/// Construct only after the owner has fenced every Op that can use the VA.
pub struct Quiescent(());
impl Quiescent {
    /// # Safety
    /// No device/worker may use the affected virtual range until the returned
    /// mapping update has completed. An idle CPU alone is not sufficient.
    pub unsafe fn after_work_fence() -> Self {
        Self(())
    }
}

fn end(r: Range) -> Result<u64, Error> {
    if r.bytes == 0 {
        return Err(Error::Invalid);
    }
    r.address.checked_add(r.bytes).ok_or(Error::Invalid)
}
fn aperture(tier: Tier) -> Result<u64, Error> {
    match tier {
        Tier::Vram => Ok(1),
        Tier::Ram => Ok(2),
        Tier::Disk => Err(Error::Invalid),
    }
}
// One walk covers the remainder of a hardware table page: 512 small leaves
// or 256 PD0 large leaves, each followed by its unused small-directory half.
fn leaf_count(va: u64, bytes: u64, granule: u64) -> usize {
    let capacity = LEAF_ENTRIES / leaf_stride(granule);
    core::cmp::min(
        (bytes / granule) as usize,
        capacity - ((va / granule) as usize & (capacity - 1)),
    )
}
const fn leaf_stride(granule: u64) -> usize {
    if granule == LARGE {
        2
    } else {
        1
    }
}
// A mapping's leaf runs as (offset, bytes, leaf). With 2 MiB leaves the
// object's 2 MiB-aligned body uses them and only a tail below 2 MiB takes
// 4 KiB leaves, so a large object never needs one small table per 2 MiB.
fn runs(bytes: u64, granule: u64) -> [(u64, u64, u64); 2] {
    let body = if granule == LARGE {
        bytes & !(LARGE - 1)
    } else {
        bytes
    };
    [(0, body, granule), (body, bytes - body, PAGE)]
}
fn at(tier: Tier, address: u64) -> Location {
    Location { tier, address }
}
fn pte(location: Location) -> u64 {
    // VID remains cached. CPU/GPU-shared RAM uses SYS_COH and VER3 PCF1:
    // REGULAR_RW_ATOMIC_UNCACHED_ACE, including after a live relocation.
    location.address
        | 1
        | if location.tier == Tier::Ram {
            (2 << 1) | (1 << 3)
        } else {
            0
        }
}
fn child(entry: u64, alignment: u64) -> Result<Location, Error> {
    let tier = match (entry >> 1) & 3 {
        1 => Tier::Vram,
        2 | 3 => Tier::Ram,
        _ => return Err(Error::Invalid),
    };
    Ok(at(tier, entry & (ADDRESS | (PAGE - alignment))))
}

/// A managed user-VA interval excludes firmware/server reserved addresses.
/// Placement and batch membership can change every round. Only the root and
/// hardware format are inherited from bring-up. Aligned whole objects use
/// 2MiB PDE0 PTEs; other objects keep4KiB leaves. Existing mappings and
/// directory topology are never silently split or replaced.
pub struct PageTables<const TABLES: usize> {
    root: Location,
    managed: Range,
    table_tier: Tier,
    tables: [Option<Lease>; TABLES],
    uncertain: bool,
}
impl<const TABLES: usize> PageTables<TABLES> {
    pub fn new(root: Location, managed: Range) -> Result<Self, Error> {
        Self::new_in(root, managed, Tier::Vram)
    }
    /// Table storage is a device-owner decision, separate from model backing.
    /// Host tables remain pinned and GPU accessible through the same aperture
    /// encoding and invalidation protocol as device-local tables.
    pub fn new_in(root: Location, managed: Range, table_tier: Tier) -> Result<Self, Error> {
        aperture(root.tier)?;
        aperture(table_tier)?;
        let limit = end(managed)?;
        if root.address & (PAGE - 1) != 0
            || root.address & !ADDRESS != 0
            || managed.address & (PAGE - 1) != 0
            || managed.bytes & (PAGE - 1) != 0
            || limit > 1 << 57
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            root,
            managed,
            table_tier,
            tables: [const { None }; TABLES],
            uncertain: false,
        })
    }
    pub fn uncertain(&self) -> bool {
        self.uncertain
    }
    fn check(&self, va: u64, bytes: u64) -> Result<(), Error> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        let limit = end(Range { address: va, bytes })?;
        if va & (PAGE - 1) != 0
            || bytes & (PAGE - 1) != 0
            || va < self.managed.address
            || limit > end(self.managed)?
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    /// Visit directory intervals already owned by the inherited Image.
    /// Stop at PDE0: even an empty leaf table belongs to that Image and may
    /// not be assigned to a different object owner. Read directory pages in
    /// batches; do not scan every4KiB/64KiB PTE or mutate inherited entries.
    pub fn inherited_ranges<H: Hardware>(
        &self,
        hw: &mut H,
        excluded: &[Range],
        mut visit: impl FnMut(Range) -> Result<(), Error>,
    ) -> Result<(), Error> {
        fn walk<H: Hardware>(
            hw: &mut H,
            table: Location,
            depth: usize,
            base: u64,
            managed: Range,
            excluded: &[Range],
            visit: &mut impl FnMut(Range) -> Result<(), Error>,
        ) -> Result<(), Error> {
            let shift = [56, 47, 38, 29, 21][depth];
            let (count, stride) = if depth == 0 {
                (2, 1)
            } else if depth == 4 {
                (256, 2)
            } else {
                (512, 1)
            };
            let mut entries = [0u64; 512];
            hw.read_entries(table, &mut entries[..count * stride])?;
            for i in 0..count {
                let start = base + ((i as u64) << shift);
                let end = start + (1u64 << shift);
                if start >= managed.address + managed.bytes || end <= managed.address {
                    continue;
                }
                if excluded
                    .iter()
                    .any(|r| r.address <= start && end <= r.address + r.bytes)
                {
                    continue;
                }
                let entry = entries[i * stride];
                if entry == 0 && (depth != 4 || entries[i * stride + 1] == 0) {
                    continue;
                }
                if depth == 4 || entry & 1 != 0 {
                    let begin = start.max(managed.address);
                    let limit = end.min(managed.address + managed.bytes);
                    visit(Range {
                        address: begin,
                        bytes: limit - begin,
                    })?;
                } else {
                    walk(
                        hw,
                        child(entry, PAGE)?,
                        depth + 1,
                        start,
                        managed,
                        excluded,
                        visit,
                    )?;
                }
            }
            Ok(())
        }
        walk(hw, self.root, 0, 0, self.managed, excluded, &mut visit)
    }
    fn allocate_table<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
    ) -> Result<Location, Error> {
        let slot = self
            .tables
            .iter()
            .position(Option::is_none)
            .ok_or(Error::Capacity)?;
        let id = memory.allocate(Kind::Program, self.table_tier, PAGE, PAGE)?;
        // Retain this allocation even if a subsequent MMIO operation fails.
        self.tables[slot] = Some(memory.pin(id)?);
        let location = memory.get(id)?.location;
        if location.address & !ADDRESS != 0 {
            return Err(Error::Invalid);
        }
        hw.zero_table(location)?;
        hw.flush()?;
        Ok(location)
    }
    fn slot<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        va: u64,
        create: bool,
        granule: u64,
    ) -> Result<Option<Location>, Error> {
        let mut table = self.root;
        for (depth, shift) in [56, 47, 38, 29, 21].iter().enumerate() {
            let index = (va >> shift)
                & if depth == 0 {
                    1
                } else if depth == 4 {
                    255
                } else {
                    511
                };
            let slot = at(
                table.tier,
                table.address + index * if depth == 4 { 16 } else { 8 },
            );
            let entry = hw.read(slot)?;
            if depth == 4 && granule == LARGE {
                // VER3's128-bit PD0 slot is a2MiB PTE when bit0 is set.
                // Its small-leaf half must remain zero. A retired4KiB
                // directory stays owned; select4KiB for that whole object.
                if hw.read(at(slot.tier, slot.address + 8))? != 0 {
                    return Err(Error::Busy);
                }
                if entry != 0 && entry & 1 == 0 {
                    return Err(Error::Invalid);
                }
                return Ok(Some(slot));
            }
            if entry & 1 != 0 {
                return Err(Error::Invalid);
            }
            let selected = if depth == 4 {
                if (entry >> 1) & 3 != 0 {
                    let big = child(entry, 256)?;
                    let large = hw.read(at(big.tier, big.address + ((va >> 16) & 31) * 8))?;
                    if large != 0 {
                        return Err(Error::Invalid);
                    }
                }
                at(slot.tier, slot.address + 8)
            } else {
                slot
            };
            let existing = if depth == 4 {
                hw.read(selected)?
            } else {
                entry
            };
            table = if (existing >> 1) & 3 == 0 {
                if existing != 0 {
                    return Err(Error::Invalid);
                }
                if !create {
                    return Ok(None);
                }
                let table = self.allocate_table(memory, hw)?;
                hw.write(
                    selected,
                    table.address | (aperture(table.tier)? << 1) | 0x10,
                )?;
                table
            } else {
                child(existing, PAGE)?
            };
        }
        Ok(Some(at(table.tier, table.address + ((va >> 12) & 511) * 8)))
    }
    /// Allocate a model object using the authoritative core memory table.
    /// Sizes are object sizes; a GPU mapping additionally requires aligned
    /// backing. Non-aligned objects can remain unmapped until packed by core.
    pub fn allocate<const O: usize, const R: usize>(
        &self,
        memory: &mut ObjectMemory<O, R>,
        kind: Kind,
        bytes: u64,
        alignment: u64,
    ) -> Result<ObjectId, Error> {
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        memory.allocate(kind, Tier::Vram, bytes, alignment)
    }
    fn large_slots_available<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        va: u64,
        bytes: u64,
    ) -> Result<bool, Error> {
        Ok(self.large_slot_conflict(memory, hw, va, bytes)?.is_none())
    }
    /// First retained small-page directory in the proposed large-leaf body.
    /// Read-only topology; an empty small directory remains owned and cannot
    /// be replaced by a large PTE. Other failures retain their original error.
    pub(crate) fn large_slot_conflict<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        va: u64,
        bytes: u64,
    ) -> Result<Option<u64>, Error> {
        let mut offset = 0;
        let mut entries = [0; 512];
        while offset < bytes {
            let count = leaf_count(va + offset, bytes - offset, LARGE);
            match self.slot(memory, hw, va + offset, false, LARGE) {
                Err(Error::Busy) => return Ok(Some(va + offset)),
                Err(error) => return Err(error),
                Ok(Some(slot)) => {
                    hw.read_entries(slot, &mut entries[..count * 2])?;
                    for (index, entry) in entries[..count * 2].chunks_exact(2).enumerate() {
                        if entry[1] != 0 {
                            return Ok(Some(va + offset + index as u64 * LARGE));
                        }
                        if entry[0] != 0 && entry[0] & 1 == 0 {
                            return Err(Error::Invalid);
                        }
                    }
                }
                Ok(None) => {}
            }
            offset += count as u64 * LARGE;
        }
        Ok(None)
    }

    /// Metadata admission failures roll back before any hardware publication.
    /// MMU backpressure returns a retained operation which retries on finish.
    /// Partial hardware failures retain leases and quarantine the table until
    /// reset; never reuse storage that might remain visible to a device.
    pub fn map<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        id: ObjectId,
        va: u64,
        quiescent: &Quiescent,
    ) -> Result<PendingMap<H::Fence>, Error> {
        let bytes = memory.get(id)?.bytes;
        self.map_part(memory, hw, id, 0, bytes, va, quiescent)
    }
    /// Map `bytes` of an Object, starting `offset` bytes into it, at `va`.
    /// A graph Image's banks share one class arena and each appears at its
    /// own alias VA, so one Object carries several part mappings. The part
    /// starts on a page inside the Object; the lease pins the whole Object.
    #[allow(clippy::too_many_arguments)]
    pub fn map_part<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        id: ObjectId,
        offset: u64,
        bytes: u64,
        va: u64,
        _quiescent: &Quiescent,
    ) -> Result<PendingMap<H::Fence>, Error> {
        let object = memory.get(id)?;
        if bytes == 0
            || offset & (PAGE - 1) != 0
            || offset > object.bytes
            || bytes > object.bytes - offset
        {
            return Err(Error::Invalid);
        }
        self.check(va, bytes)?;
        let location = Location {
            tier: object.location.tier,
            address: object
                .location
                .address
                .checked_add(offset)
                .ok_or(Error::Invalid)?,
        };
        if location.tier == Tier::Disk
            || location.address & (PAGE - 1) != 0
            || location.address.checked_add(bytes).ok_or(Error::Invalid)? > (1 << 52)
        {
            return Err(Error::Invalid);
        }
        let mut granule = PAGE;
        let body = bytes & !(LARGE - 1);
        if body != 0 && (va | location.address) & (LARGE - 1) == 0 {
            if self.large_slots_available(memory, hw, va, body)? {
                granule = LARGE;
            }
        }
        let lease = memory.pin(id)?;
        let result = self.map_backing(memory, hw, location, bytes, va, granule);
        match result {
            Ok(fence) => {
                // The ledger keeps the physical range these PTEs now name,
                // until the unmap fences (`PendingUnmap::finish`).
                let _ = memory.note_mapped(id, offset, bytes, va);
                Ok(PendingMap {
                    mapping: Mapping {
                        id,
                        offset,
                        va,
                        bytes,
                        granule,
                        root: self.root,
                        lease,
                    },
                    fence,
                })
            }
            Err(e) => {
                // Lease intentionally remains pinned in ObjectMemory. There is
                // no automatic Drop/unpin path after an uncertain MMIO write.
                if !self.uncertain {
                    memory.unpin(lease)?;
                }
                Err(e)
            }
        }
    }
    fn map_backing<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        location: Location,
        bytes: u64,
        va: u64,
        granule: u64,
    ) -> Result<Option<H::Fence>, Error> {
        self.check(va, bytes)?;
        if !matches!(granule, PAGE | LARGE)
            || (va | location.address) & (granule - 1) != 0
            || bytes & (PAGE - 1) != 0
        {
            return Err(Error::Invalid);
        }
        if location.tier == Tier::Disk
            || location.address & (PAGE - 1) != 0
            || location
                .address
                .checked_add(bytes)
                .is_none_or(|end| end > 1 << 52)
        {
            return Err(Error::Invalid);
        }
        let before = core::array::from_fn::<_, TABLES, _>(|i| self.tables[i].is_some());
        let mut prepared = Prepared::<_, TABLES> {
            hw: &mut *hw,
            tables: [None; TABLES],
            links: [None; TABLES],
        };
        let check = (|| {
            let mut entries = [0; 512];
            for (start, length, leaf) in runs(bytes, granule) {
                let mut off = start;
                while off < start + length {
                    let slot = self
                        .slot(memory, &mut prepared, va + off, true, leaf)?
                        .ok_or(Error::Invalid)?;
                    let count = leaf_count(va + off, start + length - off, leaf);
                    prepared.read_entries(slot, &mut entries[..count * leaf_stride(leaf)])?;
                    if entries[..count * leaf_stride(leaf)].iter().any(|v| *v != 0) {
                        return Err(Error::Busy);
                    }
                    off += count as u64 * leaf;
                }
            }
            Ok(())
        })();
        if let Err(e) = check {
            for i in (0..TABLES).rev() {
                if !before[i] {
                    if let Some(lease) = self.tables[i].take() {
                        let id = lease.object();
                        memory.unpin(lease)?;
                        memory.free(id)?;
                    }
                }
            }
            return Err(e);
        }
        let published = prepared.publish();
        let result = published.and_then(|()| {
            let mut entries = [0; 512];
            for (start, length, leaf) in runs(bytes, granule) {
                let mut off = start;
                while off < start + length {
                    let slot = self
                        .slot(memory, hw, va + off, false, leaf)?
                        .ok_or(Error::Invalid)?;
                    let count = leaf_count(va + off, start + length - off, leaf);
                    let stride = leaf_stride(leaf);
                    for i in 0..count {
                        entries[i * stride] =
                            pte(at(location.tier, location.address + off + i as u64 * leaf));
                    }
                    hw.write_entries(slot, &entries[..count * stride])?;
                    off += count as u64 * leaf;
                }
            }
            hw.flush()?;
            match hw.invalidate(self.root) {
                Ok(fence) => Ok(Some(fence)),
                Err(Error::Busy) => Ok(None),
                Err(e) => Err(e),
            }
        });
        if result.is_err() {
            self.uncertain = true;
        }
        result
    }
    pub fn unmap<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        mapping: Mapping,
        _quiescent: &Quiescent,
    ) -> Result<PendingUnmap<H::Fence>, (Error, Mapping)> {
        if mapping.root != self.root {
            return Err((Error::Stale, mapping));
        }
        if let Err(e) = self.check(mapping.va, mapping.bytes) {
            return Err((e, mapping));
        }
        let result = (|| {
            let zeros = [0; 512];
            for (start, length, leaf) in runs(mapping.bytes, mapping.granule) {
                let mut off = start;
                while off < start + length {
                    let slot = self
                        .slot(memory, hw, mapping.va + off, false, leaf)?
                        .ok_or(Error::Invalid)?;
                    let count = leaf_count(mapping.va + off, start + length - off, leaf);
                    hw.write_entries(slot, &zeros[..count * leaf_stride(leaf)])?;
                    off += count as u64 * leaf;
                }
            }
            hw.flush()?;
            match hw.invalidate(self.root) {
                Ok(fence) => Ok(Some(fence)),
                Err(Error::Busy) => Ok(None),
                Err(e) => Err(e),
            }
        })();
        match result {
            Ok(fence) => Ok(PendingUnmap { mapping, fence }),
            Err(e) => {
                self.uncertain = true;
                Err((e, mapping))
            }
        }
    }
}

#[must_use = "A mapping keeps its model object pinned until unmap completes"]
pub struct Mapping {
    id: ObjectId,
    /// Where `va` falls inside the Object: 0 for a whole-Object mapping.
    offset: u64,
    va: u64,
    bytes: u64,
    granule: u64,
    root: Location,
    lease: Lease,
}
impl Mapping {
    /// The actual retained Object generation this MMU-fenced mapping pins.
    /// Borrowing it creates no second assignment or initialization fence.
    pub(crate) fn owner(&self) -> &Lease {
        &self.lease
    }
    pub fn object(&self) -> ObjectId {
        self.id
    }
    /// Where this mapping's first byte lies inside its Object.
    pub fn object_offset(&self) -> u64 {
        self.offset
    }
    pub fn virtual_address(&self) -> u64 {
        self.va
    }
    /// Largest hardware leaf of this mapping, kept through relocation. With
    /// 2 MiB leaves, a tail below 2 MiB still uses 4 KiB leaves.
    pub fn granule_bytes(&self) -> u64 {
        self.granule
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}
#[must_use = "Poll the MMU fence before allowing any device to use this VA"]
pub struct PendingMap<F> {
    mapping: Mapping,
    fence: Option<F>,
}
impl<F> PendingMap<F> {
    pub fn finish<const T: usize, H: Hardware<Fence = F>>(
        mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Mapping, (Error, Self)> {
        if self.mapping.root != tables.root {
            return Err((Error::Stale, self));
        }
        if let Err(e) = tables.check(self.mapping.va, self.mapping.bytes) {
            return Err((e, self));
        }
        if self.fence.is_none() {
            match hw.invalidate(self.mapping.root) {
                Ok(fence) => self.fence = Some(fence),
                Err(e) => {
                    if e != Error::Busy {
                        tables.uncertain = true;
                    }
                    return Err((e, self));
                }
            }
        }
        match hw.completed(self.fence.as_ref().unwrap()) {
            Ok(true) => Ok(self.mapping),
            Ok(false) => Err((Error::Busy, self)),
            Err(e) => {
                if e != Error::Busy {
                    tables.uncertain = true;
                }
                Err((e, self))
            }
        }
    }
}

#[must_use = "Do not release the model object until the MMU fence completes"]
pub struct PendingUnmap<F> {
    mapping: Mapping,
    fence: Option<F>,
}
impl<F> PendingUnmap<F> {
    pub fn finish<const O: usize, const R: usize, const T: usize, H: Hardware<Fence = F>>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<(), (Error, Self)> {
        if self.mapping.root != tables.root {
            return Err((Error::Stale, self));
        }
        if let Err(e) = tables.check(self.mapping.va, self.mapping.bytes) {
            return Err((e, self));
        }
        if self.fence.is_none() {
            match hw.invalidate(self.mapping.root) {
                Ok(fence) => self.fence = Some(fence),
                Err(e) => {
                    if e != Error::Busy {
                        tables.uncertain = true;
                    }
                    return Err((e, self));
                }
            }
        }
        match hw.completed(self.fence.as_ref().unwrap()) {
            Ok(false) => return Err((Error::Busy, self)),
            Err(e) => {
                if e != Error::Busy {
                    tables.uncertain = true;
                }
                return Err((e, self));
            }
            Ok(true) => (),
        }
        // No PTE names the range any more: it leaves the ledger, and only
        // now may the Object be freed or its range reused.
        memory.note_unmapped(self.mapping.id, self.mapping.offset, self.mapping.va);
        // This lease is the one acquired by map(); no caller can fabricate it.
        assert!(
            memory.unpin(self.mapping.lease).is_ok(),
            "mapped lease invariant"
        );
        Ok(())
    }
}

#[cfg(test)]
extern crate std;
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    struct Device {
        words: BTreeMap<(u32, u64), u64>,
        ready: bool,
        fail: Option<usize>,
        writes: usize,
        busy: bool,
    }
    impl Device {
        fn new() -> Self {
            Self {
                words: BTreeMap::new(),
                ready: false,
                fail: None,
                writes: 0,
                busy: false,
            }
        }
    }
    impl Hardware for Device {
        type Fence = u64;
        fn read(&mut self, p: Location) -> Result<u64, Error> {
            Ok(*self.words.get(&(p.tier as u32, p.address)).unwrap_or(&0))
        }
        fn write(&mut self, p: Location, value: u64) -> Result<(), Error> {
            self.writes += 1;
            if self.fail == Some(self.writes) {
                return Err(Error::Uncertain);
            }
            self.words.insert((p.tier as u32, p.address), value);
            Ok(())
        }
        fn flush(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn invalidate(&mut self, _: Location) -> Result<u64, Error> {
            if self.busy {
                Err(Error::Busy)
            } else {
                Ok(7)
            }
        }
        fn completed(&mut self, _: &u64) -> Result<bool, Error> {
            Ok(self.ready)
        }
    }
    fn setup() -> (ObjectMemory<32, 64>, PageTables<16>, Device, Quiescent) {
        let mut m = ObjectMemory::new(77);
        m.add_range(
            Tier::Vram,
            Range {
                address: 0x100000,
                bytes: 0x100000,
            },
        )
        .unwrap();
        let pt = PageTables::new(
            at(Tier::Vram, 0x80000),
            Range {
                address: 0x4000000,
                bytes: 0x800000,
            },
        )
        .unwrap();
        (m, pt, Device::new(), unsafe {
            Quiescent::after_work_fence()
        })
    }
    fn large_word(hw: &Device, root: u64, va: u64) -> (u64, u64) {
        let mut table = root;
        for (depth, shift) in [56, 47, 38, 29].into_iter().enumerate() {
            let index = (va >> shift) & if depth == 0 { 1 } else { 511 };
            let word = hw.words[&(Tier::Vram as u32, table + index * 8)];
            assert_eq!(word & 7, 2); // VID directory, not a large PTE
            table = word & 0x000f_ffff_ffff_f000;
        }
        let at = table + ((va >> 21) & 255) * 16;
        (
            hw.words[&(Tier::Vram as u32, at)],
            hw.words[&(Tier::Vram as u32, at + 8)],
        )
    }
    #[test]
    fn large_expert_bank_maps_and_moves_with_bounded_metadata() {
        let mut m = ObjectMemory::<96, 128>::new(91);
        m.add_range(
            Tier::Vram,
            Range {
                address: 0x200000,
                bytes: 20 << 30,
            },
        )
        .unwrap();
        // An unaligned free range verifies the relocation's2MiB alignment.
        m.add_range(
            Tier::Ram,
            Range {
                address: 0x100001000,
                bytes: 16 << 30,
            },
        )
        .unwrap();
        let va = 0x4000000000;
        let alias = va + (16 << 30);
        let mut pt = PageTables::<64>::new(
            at(Tier::Vram, 0x80000),
            Range {
                address: va,
                bytes: 32 << 30,
            },
        )
        .unwrap();
        let mut hw = Device::new();
        let q = unsafe { Quiescent::after_work_fence() };
        let id = pt
            .allocate(&mut m, Kind::Expert, 12 << 30, 2 << 20)
            .unwrap();
        let original = m.get(id).unwrap();
        let pending = pt.map(&mut m, &mut hw, id, va, &q).ok().unwrap();
        let (error, pending) = pending.finish(&mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.free(id), Err(Error::Busy));
        hw.ready = true;
        let mapping = pending.finish(&mut pt, &mut hw).ok().unwrap();
        assert_eq!(mapping.granule, 2 << 20);
        assert!(pt.tables.iter().flatten().count() < 32);
        for offset in (0..12u64 << 30).step_by(2 << 20) {
            assert_eq!(
                large_word(&hw, 0x80000, va + offset),
                ((original.location.address + offset) | 1, 0)
            );
        }
        let writes = hw.writes;
        assert_eq!(pt.map(&mut m, &mut hw, id, va, &q).err(), Some(Error::Busy));
        let small = pt.allocate(&mut m, Kind::Tensor, 4096, 4096).unwrap();
        assert_eq!(
            pt.map(&mut m, &mut hw, small, va + 4096, &q).err(),
            Some(Error::Invalid)
        );
        assert_eq!(hw.writes, writes);
        m.free(small).unwrap();
        let movement = pt
            .begin_relocation(&mut m, mapping, Tier::Ram, &q)
            .ok()
            .unwrap();
        let destination = movement.destination();
        assert_eq!(destination.address & ((2 << 20) - 1), 0);
        let (error, movement) = movement
            .map_copy_destination(&mut m, &mut pt, &mut hw, alias + 4096, &q)
            .err()
            .unwrap();
        assert_eq!(error, Error::Invalid);
        let pending = movement
            .map_copy_destination(&mut m, &mut pt, &mut hw, alias, &q)
            .ok()
            .unwrap();
        let movement = pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        assert_eq!(
            large_word(&hw, 0x80000, alias),
            (destination.address | 13, 0)
        );
        // Metadata/ownership test only: the data-copy proof is simulated.
        let copied = unsafe { movement.after_copy_fence() };
        hw.ready = false;
        let pending = copied.publish(&mut m, &mut pt, &mut hw, &q).ok().unwrap();
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.free(id), Err(Error::Busy));
        hw.ready = true;
        let mapping = pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        assert_eq!(m.get(id).unwrap().location, destination);
        assert_eq!(mapping.granule, 2 << 20);
        for offset in (0..12u64 << 30).step_by(2 << 20) {
            assert_eq!(
                large_word(&hw, 0x80000, va + offset),
                ((destination.address + offset) | 13, 0)
            );
            assert_eq!(large_word(&hw, 0x80000, alias + offset), (0, 0));
        }
        let pending = pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap();
        pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        m.free(id).unwrap();
        assert!(!pt.uncertain());
        // The two refused frees above; the relocation carried the record to
        // the destination, so no reuse or unmap found a stale one.
        assert_eq!(m.violations().0, 2);
    }
    #[test]
    fn the_ledger_follows_a_mapping_from_publication_to_its_unmap_fence() {
        let (mut m, mut pt, mut hw, q) = setup();
        m.act_for(3);
        let id = pt.allocate(&mut m, Kind::KvBlock, 0x8000, 4096).unwrap();
        let va = 0x4000000;
        let pending = pt.map(&mut m, &mut hw, id, va, &q).ok().unwrap();
        // Published PTEs are in the ledger before their fence completes.
        assert_eq!(m.ledger(id), Ok((1, 0)));
        hw.ready = true;
        let mapping = pending.finish(&mut pt, &mut hw).ok().unwrap();
        // A free while the GPU maps the Object is refused and names it.
        assert_eq!(m.free(id), Err(Error::Busy));
        let last = m.violations().1.unwrap();
        assert_eq!(last.breach, crate::memory::Breach::FreeMapped);
        assert_eq!(
            last.mapping
                .map(|(holder, at)| (holder.object, holder.owner, at)),
            Some((id, 3, va))
        );
        // A refused map leaves nothing in the ledger.
        let other = pt.allocate(&mut m, Kind::KvBlock, 0x1000, 4096).unwrap();
        assert!(pt.map(&mut m, &mut hw, other, va, &q).is_err());
        assert_eq!(m.ledger(other), Ok((0, 0)));
        // The unmap's fence retires the record; then the Object may go.
        hw.ready = false;
        let pending = pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap();
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.ledger(id), Ok((1, 0)));
        hw.ready = true;
        pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        assert_eq!(m.ledger(id), Ok((0, 0)));
        m.free(id).unwrap();
        m.free(other).unwrap();
        assert_eq!(m.violations().0, 1);
    }
    fn small_word(hw: &Device, root: u64, va: u64) -> u64 {
        let mut table = root;
        for (depth, shift) in [56, 47, 38, 29].into_iter().enumerate() {
            let index = (va >> shift) & if depth == 0 { 1 } else { 511 };
            table = hw.words[&(Tier::Vram as u32, table + index * 8)] & 0x000f_ffff_ffff_f000;
        }
        let directory = hw.words[&(Tier::Vram as u32, table + ((va >> 21) & 255) * 16 + 8)];
        let leaf = (directory & 0x000f_ffff_ffff_f000) + ((va >> 12) & 511) * 8;
        *hw.words.get(&(Tier::Vram as u32, leaf)).unwrap_or(&0)
    }
    // An Image-sized object is not a multiple of 2 MiB. Its aligned body still
    // takes 2 MiB leaves and only the tail takes 4 KiB leaves, before and after
    // a relocation, so table use does not grow with the object.
    #[test]
    fn unaligned_tail_keeps_large_leaves_for_the_body() {
        let mut m = ObjectMemory::<32, 64>::new(93);
        m.add_range(
            Tier::Vram,
            Range {
                address: 0x200000,
                bytes: 64 << 20,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 0x100000000,
                bytes: 64 << 20,
            },
        )
        .unwrap();
        let va = 0x4000000000;
        let alias = va + (32 << 20);
        let mut pt = PageTables::<16>::new(
            at(Tier::Vram, 0x80000),
            Range {
                address: va,
                bytes: 64 << 20,
            },
        )
        .unwrap();
        let mut hw = Device::new();
        hw.ready = true;
        let q = unsafe { Quiescent::after_work_fence() };
        let bytes = (6 << 20) + 3 * PAGE;
        let id = pt.allocate(&mut m, Kind::Program, bytes, LARGE).unwrap();
        let original = m.get(id).unwrap().location.address;
        let mapping = pt
            .map(&mut m, &mut hw, id, va, &q)
            .ok()
            .unwrap()
            .finish(&mut pt, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(mapping.granule, LARGE);
        assert!(pt.tables.iter().flatten().count() <= 6);
        for offset in (0..6u64 << 20).step_by(2 << 20) {
            assert_eq!(
                large_word(&hw, 0x80000, va + offset),
                ((original + offset) | 1, 0)
            );
        }
        for page in 0..3 {
            let offset = (6 << 20) + page * PAGE;
            assert_eq!(
                small_word(&hw, 0x80000, va + offset),
                (original + offset) | 1
            );
        }
        let movement = pt
            .begin_relocation(&mut m, mapping, Tier::Ram, &q)
            .ok()
            .unwrap();
        let destination = movement.destination().address;
        let movement = movement
            .map_copy_destination(&mut m, &mut pt, &mut hw, alias, &q)
            .ok()
            .unwrap()
            .finish(&mut m, &mut pt, &mut hw)
            .ok()
            .unwrap();
        let copied = unsafe { movement.after_copy_fence() };
        let mapping = copied
            .publish(&mut m, &mut pt, &mut hw, &q)
            .ok()
            .unwrap()
            .finish(&mut m, &mut pt, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(
            large_word(&hw, 0x80000, va + (4 << 20)),
            ((destination + (4 << 20)) | 13, 0)
        );
        assert_eq!(
            small_word(&hw, 0x80000, va + (6 << 20) + 2 * PAGE),
            (destination + (6 << 20) + 2 * PAGE) | 13
        );
        assert_eq!(small_word(&hw, 0x80000, alias + (6 << 20)), 0);
        pt.unmap(&mut m, &mut hw, mapping, &q)
            .ok()
            .unwrap()
            .finish(&mut m, &mut pt, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(large_word(&hw, 0x80000, va), (0, 0));
        assert_eq!(small_word(&hw, 0x80000, va + (6 << 20)), 0);
        m.free(id).unwrap();
        assert!(!pt.uncertain());
    }
    #[test]
    fn large_object_reuses_a_retired_small_directory_without_replacing_it() {
        let mut m = ObjectMemory::<32, 64>::new(92);
        m.add_range(
            Tier::Vram,
            Range {
                address: 0x200000,
                bytes: 16 << 20,
            },
        )
        .unwrap();
        let va = 0x4000000;
        let mut pt = PageTables::<16>::new(
            at(Tier::Vram, 0x80000),
            Range {
                address: va,
                bytes: 8 << 20,
            },
        )
        .unwrap();
        let mut hw = Device::new();
        hw.ready = true;
        let q = unsafe { Quiescent::after_work_fence() };
        let small = pt.allocate(&mut m, Kind::Program, 4096, 4096).unwrap();
        let mapping = pt
            .map(&mut m, &mut hw, small, va, &q)
            .ok()
            .unwrap()
            .finish(&mut pt, &mut hw)
            .ok()
            .unwrap();
        let pending = pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap();
        pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        m.free(small).unwrap();
        let count = pt.tables.iter().flatten().count();
        let id = pt.allocate(&mut m, Kind::Expert, 2 << 20, 2 << 20).unwrap();
        let mapping = pt
            .map(&mut m, &mut hw, id, va, &q)
            .ok()
            .unwrap()
            .finish(&mut pt, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(mapping.granule, 4096);
        assert_eq!(pt.tables.iter().flatten().count(), count);
        let pending = pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap();
        pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        m.free(id).unwrap();
    }
    #[test]
    fn map_unmap_waits_for_device_fence_and_reuses_object_range() {
        let (mut m, mut pt, mut hw, q) = setup();
        let id = pt.allocate(&mut m, Kind::KvBlock, 8192, PAGE).unwrap();
        let old = m.get(id).unwrap().location;
        let pending = pt.map(&mut m, &mut hw, id, 0x4000000, &q).ok().unwrap();
        assert_eq!(m.free(id), Err(Error::Busy));
        let (error, pending) = pending.finish(&mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        hw.ready = true;
        let mapping = pending.finish(&mut pt, &mut hw).ok().unwrap();
        assert_eq!(mapping.object(), id);
        assert_eq!(mapping.virtual_address(), 0x4000000);
        assert_eq!(mapping.bytes(), 8192);
        assert_eq!(
            pt.map(&mut m, &mut hw, id, 0x4000000, &q).err(),
            Some(Error::Busy)
        );
        hw.ready = false;
        let pending = pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap();
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.free(id), Err(Error::Busy));
        hw.ready = true;
        pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        m.free(id).unwrap();
        let next = pt.allocate(&mut m, Kind::Expert, 8192, PAGE).unwrap();
        assert_eq!(m.get(next).unwrap().location, old);
        assert_ne!(id.generation, next.generation);
        assert_eq!(m.get(id), Err(Error::Stale));
        // Driver-private page tables remain pinned, never free for a tensor.
        for object in m.objects().filter(|o| o.kind == Kind::Program) {
            assert_ne!(object.id, next);
        }
    }
    #[test]
    fn failure_retains_backing_and_poisoned_tables_reject_new_maps() {
        let (mut m, mut pt, mut hw, q) = setup();
        let id = pt.allocate(&mut m, Kind::Tensor, PAGE, PAGE).unwrap();
        hw.fail = Some(10);
        assert_eq!(
            pt.map(&mut m, &mut hw, id, 0x4000000, &q).err(),
            Some(Error::Uncertain)
        );
        assert!(pt.uncertain());
        assert_eq!(m.free(id), Err(Error::Busy));
        assert_eq!(
            pt.allocate(&mut m, Kind::Tensor, PAGE, PAGE),
            Err(Error::Uncertain)
        );
        let tables: std::vec::Vec<_> = m
            .objects()
            .filter(|o| o.kind == Kind::Program)
            .map(|o| o.id)
            .collect();
        assert_eq!(tables.len(), 5);
        assert_eq!(m.free(tables[0]), Err(Error::Busy));
    }
    #[test]
    fn reject_reserved_ranges_alignment_and_foreign_root() {
        let (mut m, mut pt, mut hw, q) = setup();
        let id = pt.allocate(&mut m, Kind::Program, PAGE, PAGE).unwrap();
        assert_eq!(
            pt.map(&mut m, &mut hw, id, 0x1000, &q).err(),
            Some(Error::Invalid)
        );
        assert_eq!(
            pt.map(&mut m, &mut hw, id, 0x4000001, &q).err(),
            Some(Error::Invalid)
        );
        assert_eq!(hw.writes, 0);
        hw.ready = true;
        let mapping = pt
            .map(&mut m, &mut hw, id, 0x4000000, &q)
            .ok()
            .unwrap()
            .finish(&mut pt, &mut hw)
            .ok()
            .unwrap();
        let mut other = PageTables::<8>::new(
            at(Tier::Vram, 0x90000),
            Range {
                address: 0x4000000,
                bytes: 0x800000,
            },
        )
        .unwrap();
        let (error, mapping) = other.unmap(&mut m, &mut hw, mapping, &q).err().unwrap();
        assert_eq!(error, Error::Stale);
        pt.unmap(&mut m, &mut hw, mapping, &q)
            .ok()
            .unwrap()
            .finish(&mut m, &mut pt, &mut hw)
            .ok()
            .unwrap();
        m.free(id).unwrap();
    }

    // Migrate rev-os's two exact-source reproductions into the existing
    // hardware contract suite: metadata admission and MMU backpressure are
    // recoverable; only uncertain hardware publication quarantines storage.
    #[test]
    fn review_capacity_and_mmu_backpressure_do_not_poison_the_owner() {
        let mut m = ObjectMemory::<128, 512>::new(1);
        m.add_range(
            Tier::Vram,
            Range {
                address: 0x100000,
                bytes: 1 << 30,
            },
        )
        .unwrap();
        let mut pt = PageTables::<64>::new(
            at(Tier::Vram, 0x80000),
            Range {
                address: 0x40000000,
                bytes: 1 << 30,
            },
        )
        .unwrap();
        let mut hw = Device::new();
        let q = unsafe { Quiescent::after_work_fence() };
        let large = pt.allocate(&mut m, Kind::Tensor, 128 << 20, PAGE).unwrap();
        assert_eq!(
            pt.map(&mut m, &mut hw, large, 0x40000000, &q).err(),
            Some(Error::Capacity)
        );
        assert_eq!(hw.writes, 0);
        assert!(!pt.uncertain());
        m.free(large).unwrap();
        assert_eq!(m.objects().count(), 0);

        let id = pt.allocate(&mut m, Kind::Tensor, PAGE, PAGE).unwrap();
        hw.busy = true;
        let pending = pt.map(&mut m, &mut hw, id, 0x40000000, &q).ok().unwrap();
        let (e, pending) = pending.finish(&mut pt, &mut hw).err().unwrap();
        assert_eq!(e, Error::Busy);
        assert!(!pt.uncertain());
        assert_eq!(m.free(id), Err(Error::Busy));
        let other = pt.allocate(&mut m, Kind::Tensor, PAGE, PAGE).unwrap();
        m.free(other).unwrap();
        hw.busy = false;
        hw.ready = true;
        let mapping = pending.finish(&mut pt, &mut hw).ok().unwrap();
        hw.busy = true;
        let pending = pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap();
        let (e, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(e, Error::Busy);
        assert!(!pt.uncertain());
        assert_eq!(m.free(id), Err(Error::Busy));
        hw.busy = false;
        pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        m.free(id).unwrap();
    }

    #[test]
    fn relocation_keeps_identity_and_both_ranges_until_copy_and_mmu_finish() {
        let (mut m, mut pt, mut hw, q) = setup();
        m.add_range(
            Tier::Ram,
            Range {
                address: 0x300000,
                bytes: 0x100000,
            },
        )
        .unwrap();
        let id = pt.allocate(&mut m, Kind::KvBlock, 8192, PAGE).unwrap();
        let original = m.get(id).unwrap();
        hw.ready = true;
        let va = 0x41ff000; // Cross a leaf boundary, including both PTE runs.
        let mapping = pt
            .map(&mut m, &mut hw, id, va, &q)
            .ok()
            .unwrap()
            .finish(&mut pt, &mut hw)
            .ok()
            .unwrap();
        let before = m.stats(Tier::Vram).allocated_bytes;
        let movement = pt
            .begin_relocation(&mut m, mapping, Tier::Ram, &q)
            .ok()
            .unwrap();
        let destination = movement.destination();
        assert_eq!(movement.object(), original);
        assert_eq!(movement.virtual_address(), va);
        assert_eq!(m.pin(id).err(), Some(Error::Busy));
        // Independent mock transport copies the entire payload. This tests
        // ownership/translation sequencing, not real DMA or GPU coherence.
        for off in (0u64..8192).step_by(8) {
            let value = off.wrapping_mul(0x9e3779b97f4a7c15);
            hw.words
                .insert((Tier::Vram as u32, original.location.address + off), value);
            hw.words
                .insert((Tier::Ram as u32, destination.address + off), value);
        }
        let copied = unsafe { movement.after_copy_fence() };
        hw.busy = true;
        hw.ready = false;
        let pending = copied.publish(&mut m, &mut pt, &mut hw, &q).ok().unwrap();
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert!(!pt.uncertain());
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.free(id), Err(Error::Busy));
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, before);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 8192);
        hw.busy = false;
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        hw.ready = true;
        let mapping = pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        assert_eq!(mapping.object(), id);
        assert_eq!(mapping.virtual_address(), va);
        let published = m.get(id).unwrap();
        assert_eq!(published.location, destination);
        assert_eq!(published.version, original.version + 1);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, before - 8192);
        // The original backing can be reused only now. The old GPU VA still
        // translates to the copied RAM bytes, with the normal uncached policy.
        let replacement = m.allocate(Kind::Tensor, Tier::Vram, 8192, PAGE).unwrap();
        assert_eq!(m.get(replacement).unwrap().location, original.location);
        for off in (0..8192).step_by(8) {
            hw.words
                .insert((Tier::Vram as u32, original.location.address + off), 0xdead);
            let slot = pt
                .slot(&mut m, &mut hw, va + off, false, PAGE)
                .unwrap()
                .unwrap();
            let entry = hw.read(slot).unwrap();
            assert_eq!(entry & 0xfff, 1 | (2 << 1) | (1 << 3));
            let backing = (entry & ADDRESS) + (off & 4095);
            assert_eq!(
                hw.read(at(Tier::Ram, backing)).unwrap(),
                off.wrapping_mul(0x9e3779b97f4a7c15)
            );
        }
        pt.unmap(&mut m, &mut hw, mapping, &q)
            .ok()
            .unwrap()
            .finish(&mut m, &mut pt, &mut hw)
            .ok()
            .unwrap();
        m.free(id).unwrap();
        m.free(replacement).unwrap();
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
    }

    #[test]
    fn completed_copy_can_cancel_without_leaving_a_reusable_witness() {
        let (mut m, mut pt, mut hw, q) = setup();
        m.add_range(
            Tier::Ram,
            Range {
                address: 0x300000,
                bytes: 0x100000,
            },
        )
        .unwrap();
        hw.ready = true;
        let mut movements = std::vec::Vec::new();
        for i in 0..2 {
            let id = pt.allocate(&mut m, Kind::Tensor, PAGE, PAGE).unwrap();
            let mapping = pt
                .map(&mut m, &mut hw, id, 0x4000000 + i * PAGE, &q)
                .ok()
                .unwrap()
                .finish(&mut pt, &mut hw)
                .ok()
                .unwrap();
            movements.push(
                pt.begin_relocation(&mut m, mapping, Tier::Ram, &q)
                    .ok()
                    .unwrap(),
            );
        }
        let a = movements.remove(0);
        let b = movements.remove(0);
        let before = hw.writes;
        let id = a.object().id;
        let copied = unsafe { a.after_copy_fence() };
        let mapping = copied.cancel(&mut m, &pt, &q).ok().unwrap();
        assert_eq!(hw.writes, before);
        assert_eq!(m.get(id).unwrap().version, 1);
        // A new reservation may reuse the same destination and object version,
        // but the cancelled completion was consumed, so it cannot publish it.
        let again = pt
            .begin_relocation(&mut m, mapping, Tier::Ram, &q)
            .ok()
            .unwrap();
        for movement in [again, b] {
            let id = movement.object().id;
            let mapping = movement.cancel(&mut m, &pt, &q).ok().unwrap();
            assert_eq!(m.get(id).unwrap().version, 1);
            pt.unmap(&mut m, &mut hw, mapping, &q)
                .ok()
                .unwrap()
                .finish(&mut m, &mut pt, &mut hw)
                .ok()
                .unwrap();
            m.free(id).unwrap();
        }
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
        assert!(!pt.uncertain());
    }

    #[test]
    fn partial_relocation_publication_quarantines_both_backings() {
        let (mut m, mut pt, mut hw, q) = setup();
        m.add_range(
            Tier::Ram,
            Range {
                address: 0x300000,
                bytes: 0x100000,
            },
        )
        .unwrap();
        hw.ready = true;
        let id = pt.allocate(&mut m, Kind::Tensor, 8192, PAGE).unwrap();
        let mapping = pt
            .map(&mut m, &mut hw, id, 0x4000000, &q)
            .ok()
            .unwrap()
            .finish(&mut pt, &mut hw)
            .ok()
            .unwrap();
        let original = m.get(id).unwrap();
        let before = m.stats(Tier::Vram).allocated_bytes;
        let movement = pt
            .begin_relocation(&mut m, mapping, Tier::Ram, &q)
            .ok()
            .unwrap();
        let copied = unsafe { movement.after_copy_fence() };
        hw.fail = Some(hw.writes + 2);
        let (error, movement) = copied.publish(&mut m, &mut pt, &mut hw, &q).err().unwrap();
        assert_eq!(error, Error::Uncertain);
        assert!(pt.uncertain());
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.free(id), Err(Error::Busy));
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, before);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 8192);
        let (error, _retained) = movement.cancel(&mut m, &pt, &q).err().unwrap();
        assert_eq!(error, Error::Uncertain);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 8192);
    }

    #[test]
    fn copy_alias_fences_before_use_and_retires_before_commit_or_cancellation() {
        let (mut m, mut pt, mut hw, q) = setup();
        m.add_range(
            Tier::Ram,
            Range {
                address: 0x300000,
                bytes: 0x100000,
            },
        )
        .unwrap();
        let id = pt.allocate(&mut m, Kind::Tensor, 8192, PAGE).unwrap();
        let original = m.get(id).unwrap();
        hw.ready = true;
        let va = 0x41ff000;
        let alias = 0x43ff000;
        let mapping = pt
            .map(&mut m, &mut hw, id, va, &q)
            .ok()
            .unwrap()
            .finish(&mut pt, &mut hw)
            .ok()
            .unwrap();
        let movement = pt
            .begin_relocation(&mut m, mapping, Tier::Ram, &q)
            .ok()
            .unwrap();
        let writes = hw.writes;
        let (error, movement) = movement
            .map_copy_destination(&mut m, &mut pt, &mut hw, va, &q)
            .err()
            .unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(hw.writes, writes);
        hw.ready = false;
        let pending = movement
            .map_copy_destination(&mut m, &mut pt, &mut hw, alias, &q)
            .ok()
            .unwrap();
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.free(id), Err(Error::Busy));
        hw.ready = true;
        let movement = pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        assert_eq!(movement.copy_destination(), Some(alias));
        // The independent mock DMA follows the real temporary PTEs. It does
        // not write a guessed physical destination or bypass the alias fence.
        for offset in (0..8192).step_by(8) {
            let value = offset ^ 0xaabbccdd;
            hw.words.insert(
                (Tier::Vram as u32, original.location.address + offset),
                value,
            );
            let slot = pt
                .slot(&mut m, &mut hw, alias + offset, false, PAGE)
                .unwrap()
                .unwrap();
            let entry = hw.read(slot).unwrap();
            assert_eq!((entry >> 1) & 3, 2);
            hw.words.insert(
                (Tier::Ram as u32, (entry & ADDRESS) + (offset & 4095)),
                value,
            );
        }
        let copied = unsafe { movement.after_copy_fence() };
        let allocated = m.stats(Tier::Vram).allocated_bytes;
        hw.ready = false;
        let pending = copied.publish(&mut m, &mut pt, &mut hw, &q).ok().unwrap();
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, allocated);
        assert_eq!(m.get(id).unwrap(), original);
        hw.ready = true;
        let mapping = pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        assert_eq!(m.get(id).unwrap().version, 2);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, allocated - 8192);
        for offset in [0, 4088, 4096, 8184] {
            let slot = pt
                .slot(&mut m, &mut hw, alias + offset, false, PAGE)
                .unwrap()
                .unwrap();
            assert_eq!(hw.read(slot).unwrap(), 0);
            let slot = pt
                .slot(&mut m, &mut hw, va + offset, false, PAGE)
                .unwrap()
                .unwrap();
            let entry = hw.read(slot).unwrap();
            assert_eq!(
                hw.read(at(Tier::Ram, (entry & ADDRESS) + (offset & 4095)))
                    .unwrap(),
                offset ^ 0xaabbccdd
            );
        }
        // Cancelling a reverse relocation must also invalidate the temporary
        // alias before releasing its VRAM backing, preserving the old version.
        let movement = pt
            .begin_relocation(&mut m, mapping, Tier::Vram, &q)
            .ok()
            .unwrap();
        let movement = movement
            .map_copy_destination(&mut m, &mut pt, &mut hw, alias, &q)
            .ok()
            .unwrap()
            .finish(&mut m, &mut pt, &mut hw)
            .ok()
            .unwrap();
        let (error, movement) = movement.cancel(&mut m, &pt, &q).err().unwrap();
        assert_eq!(error, Error::Busy);
        let allocated = m.stats(Tier::Vram).allocated_bytes;
        hw.ready = false;
        let pending = movement
            .cancel_alias(&mut m, &mut pt, &mut hw, &q)
            .ok()
            .unwrap();
        let (error, pending) = pending.finish(&mut m, &mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, allocated);
        hw.ready = true;
        let mapping = pending.finish(&mut m, &mut pt, &mut hw).ok().unwrap();
        assert_eq!(m.get(id).unwrap().version, 2);
        assert_eq!(m.get(id).unwrap().location.tier, Tier::Ram);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, allocated - 8192);
        pt.unmap(&mut m, &mut hw, mapping, &q)
            .ok()
            .unwrap()
            .finish(&mut m, &mut pt, &mut hw)
            .ok()
            .unwrap();
        m.free(id).unwrap();
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
    }
    /// `demand.rs`: a KV tail declared from the model's state layouts and
    /// placed on first touch through the same object memory and MMU owner.
    mod first_touch {
        use super::{setup, Device};
        use crate::gpu::fault::{Binding, Fault};
        use crate::gpu::page_tables::demand::{
            Batch, Context, Declared, KvTail, Placed, Progress, Replay, Touch,
        };
        use crate::gpu::page_tables::{at, PageTables, PAGE};
        use crate::memory::state::kv::{KvBacking, KvPool};
        use crate::memory::{Error, Kind, Location, ObjectMemory, Range, Tier};
        use crate::model::StateLayout;
        impl Replay for Device {
            fn replay(&mut self, _: Location) -> Result<u64, Error> {
                Ok(9)
            }
        }
        const VA: u64 = 0x4000000;
        const BINDING: Binding = Binding {
            version: 1,
            channel: 9,
            instance: 0x400000,
            bytes: 4096,
            aperture: 0,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        // Two planes (one layer's K and V) of 256-byte rows with slot zero.
        fn layout(tokens: u32, stride: u64) -> StateLayout {
            StateLayout {
                kv_tokens: tokens,
                kv_stride: stride,
                kv_bytes: stride * 2,
                input_bytes: 0,
                metadata_bytes: 0,
                metadata_source_bytes: 0,
                page_tokens: 1,
            }
        }
        // 255 tokens at the envelope (64 KiB planes), 32 at startup (0x2100,
        // a 12 KiB head), placed 16 KiB at a time: 52 KiB of tail a plane.
        fn tail() -> KvTail {
            KvTail::from_layouts(VA, &layout(32, 0x2100), &layout(255, 0x10000), 0x4000)
                .unwrap()
                .unwrap()
        }
        fn fault(address: u64) -> Fault {
            Fault {
                address,
                instance: 0x400000,
                instance_aperture: 0,
                info: 0xc0000082,
                ..Fault::default()
            }
        }
        fn context() -> Context<'static> {
            unsafe { Context::inherit(&BINDING, at(Tier::Vram, 0x80000)) }.unwrap()
        }
        /// The KV pool the tail belongs to: its two backed 12 KiB heads.
        fn pool(m: &mut ObjectMemory<32, 64>) -> KvPool<4> {
            let pool_backing = KvBacking::reserve(m, Tier::Vram, 0x6000, PAGE, 64, 1).unwrap();
            KvPool::from_backing(m, pool_backing).unwrap()
        }
        /// KV blocks besides the pool's own extent.
        fn blocks(m: &ObjectMemory<32, 64>) -> usize {
            m.objects().filter(|o| o.kind == Kind::KvBlock).count() - 1
        }
        #[test]
        fn the_kv_tail_is_every_plane_beyond_the_startup_tokens() {
            let t = tail();
            assert_eq!(
                (t.virtual_address(), t.bytes(), t.extents()),
                (VA, 0x20000, 8)
            );
            // Plane 1's second extent; a plane's last extent is its 4 KiB rest.
            assert_eq!(
                t.touch(VA + 0x18123),
                Some(Touch {
                    va: VA + 0x17000,
                    bytes: 0x4000,
                    index: 5
                })
            );
            assert_eq!(
                t.touch(VA + 0xffff),
                Some(Touch {
                    va: VA + 0xf000,
                    bytes: 0x1000,
                    index: 3
                })
            );
            // The backed heads and everything beyond the pool are no extent.
            for address in [
                VA - 1,
                VA,
                VA + 0x2fff,
                VA + 0x10000,
                VA + 0x12fff,
                VA + 0x20000,
            ] {
                assert_eq!(t.touch(address), None);
            }
            let full = layout(255, 0x10000);
            assert_eq!(KvTail::from_layouts(VA, &full, &full, 0x4000), Ok(None));
            let startup = layout(32, 0x2100);
            // A KV that is not whole planes of both layouts (state beside the
            // planes that does not grow with the tokens) is backed whole.
            let mut three = full;
            three.kv_bytes = 0x30000;
            assert_eq!(KvTail::from_layouts(VA, &startup, &three, 0x4000), Ok(None));
            let mut prefixed = full;
            prefixed.kv_bytes += 0x8000;
            assert_eq!(
                KvTail::from_layouts(VA, &startup, &prefixed, 0x4000),
                Ok(None)
            );
            assert_eq!(
                KvTail::from_layouts(VA + 0x800, &startup, &full, 0x4000),
                Err(Error::Invalid)
            );
            assert_eq!(Declared::<0>::new(t).err(), Some(Error::Capacity));
        }
        #[test]
        fn planes_that_are_not_whole_pages_share_a_boundary_page_with_the_next_head() {
            // A model's plane holds its slots' rows, not whole pages: 0x10100
            // bytes a plane here, so plane 1 starts 0x100 into a page.
            let t = KvTail::from_layouts(VA, &layout(32, 0x2100), &layout(255, 0x10100), 0x4000)
                .unwrap()
                .unwrap();
            assert_eq!((t.bytes(), t.extents()), (0x20200, 8));
            // Plane 1's head starts at the page its first row is in.
            assert_eq!(t.head(0), (VA, VA + 0x3000));
            assert_eq!(t.head(1), (VA + 0x10000, VA + 0x13000));
            assert_eq!(t.head_bytes(), 0x6000);
            // Plane 0's last rows share that page: backed, no extent.
            assert_eq!(t.touch(VA + 0x100ff), None);
            assert_eq!(
                t.touch(VA + 0xfff0),
                Some(Touch {
                    va: VA + 0xf000,
                    bytes: 0x1000,
                    index: 3
                })
            );
            // The last plane's tail runs to the page past the pool.
            assert_eq!(
                t.touch(VA + 0x20100),
                Some(Touch {
                    va: VA + 0x1f000,
                    bytes: 0x2000,
                    index: 7
                })
            );
            assert_eq!(t.touch(VA + 0x21000), None);
            assert_eq!(t.at(VA + 0x200000).unwrap().head(1).0, VA + 0x210000);
        }
        #[test]
        fn a_fault_in_the_tail_maps_one_kv_block_and_one_replay_serves_it() {
            let (mut m, mut pt, mut hw, _) = setup();
            hw.ready = true;
            let pool = pool(&mut m);
            let mut declared = Declared::<1>::new(tail()).unwrap();
            let placed = unsafe {
                declared.place(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x18000),
                )
            };
            let Ok(Placed::Mapped(demand)) = placed else {
                panic!("not mapped");
            };
            assert_eq!(blocks(&m), 1);
            assert!(declared.placed(VA + 0x1a000) && !declared.placed(VA + 0x1b000));
            let mut demands = [demand];
            let mut batch = Batch::new(&mut demands).unwrap();
            let mut progress = Progress::Pending;
            for _ in 0..4 {
                progress = batch.poll(&mut pt, &mut hw).unwrap();
            }
            assert_eq!(progress, Progress::Replayed);
            let [demand] = demands;
            let mapping = demand.into_mapping().ok().unwrap();
            assert_eq!(
                (
                    mapping.virtual_address(),
                    mapping.bytes(),
                    mapping.granule_bytes()
                ),
                (VA + 0x17000, 0x4000, PAGE)
            );
            let block = m.get(mapping.object()).unwrap();
            assert_eq!(
                (block.kind, block.location.tier),
                (Kind::KvBlock, Tier::Vram)
            );
            assert!(pool.extents().iter().all(|extent| extent.id != block.id));
            // The ledger holds the mapping first_touch published.
            assert_eq!(m.ledger(block.id), Ok((1, 0)));
            // Each of its four pages is a VRAM leaf to the new block.
            for page in 0..4 {
                let leaf = (block.location.address + page * PAGE) | 1;
                assert!(hw.words.values().any(|word| *word == leaf));
            }
        }
        #[test]
        fn a_fault_outside_the_tail_is_reported_and_places_nothing() {
            let (mut m, mut pt, mut hw, _) = setup();
            let pool = pool(&mut m);
            let mut declared = Declared::<1>::new(tail()).unwrap();
            for address in [VA - PAGE, VA + 0x1000, VA + 0x11000, VA + 0x20000] {
                let placed = unsafe {
                    declared.place(&pool, &mut pt, &mut m, &mut hw, context(), fault(address))
                };
                assert!(matches!(placed, Ok(Placed::Outside)));
            }
            // A protection fault inside the tail is no first touch either.
            let mut protection = fault(VA + 0x4000);
            protection.info = 0xc0000081;
            let placed =
                unsafe { declared.place(&pool, &mut pt, &mut m, &mut hw, context(), protection) };
            assert!(matches!(placed, Err(Error::Invalid)));
            assert_eq!((blocks(&m), hw.writes), (0, 0));
            assert!(!declared.placed(VA + 0x4000));
        }
        #[test]
        fn a_repeated_fault_in_a_placed_extent_allocates_and_maps_nothing_again() {
            let (mut m, mut pt, mut hw, _) = setup();
            hw.ready = true;
            let pool = pool(&mut m);
            let mut declared = Declared::<1>::new(tail()).unwrap();
            let placed = unsafe {
                declared.place(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x3000),
                )
            };
            let Ok(Placed::Mapped(first)) = placed else {
                panic!("not mapped");
            };
            let (writes, records) = (hw.writes, m.objects().count());
            for address in [VA + 0x3000, VA + 0x6000] {
                let placed = unsafe {
                    declared.place(&pool, &mut pt, &mut m, &mut hw, context(), fault(address))
                };
                assert!(matches!(placed, Ok(Placed::Repeated)));
            }
            assert_eq!((hw.writes, m.objects().count()), (writes, records));
            // The neighbouring extent is a second block; one replay serves both.
            let placed = unsafe {
                declared.place(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x7000),
                )
            };
            let Ok(Placed::Mapped(second)) = placed else {
                panic!("not mapped");
            };
            assert_eq!(blocks(&m), 2);
            let mut demands = [first, second];
            let mut batch = Batch::new(&mut demands).unwrap();
            let mut progress = Progress::Pending;
            for _ in 0..4 {
                progress = batch.poll(&mut pt, &mut hw).unwrap();
            }
            assert_eq!(progress, Progress::Replayed);
            let [first, second] = demands;
            let (first, second) = (
                first.into_mapping().ok().unwrap(),
                second.into_mapping().ok().unwrap(),
            );
            assert_eq!(
                (first.virtual_address(), second.virtual_address()),
                (VA + 0x3000, VA + 0x7000)
            );
            let placed = unsafe {
                declared.place(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x3000),
                )
            };
            assert!(matches!(placed, Ok(Placed::Repeated)));
            assert_eq!(blocks(&m), 2);
        }
        #[test]
        fn a_first_touch_extent_comes_from_the_pools_tier_else_ram() {
            let (mut m, _, mut hw, _) = setup();
            hw.ready = true;
            m.add_range(
                Tier::Ram,
                Range {
                    address: 0x10000000,
                    bytes: 0x100000,
                },
            )
            .unwrap();
            // Tables in RAM, so VRAM's last page is all it has left.
            let mut pt = PageTables::<16>::new_in(
                at(Tier::Vram, 0x80000),
                Range {
                    address: 0x4000000,
                    bytes: 0x800000,
                },
                Tier::Ram,
            )
            .unwrap();
            let pool = pool(&mut m);
            let rest = m.stats(Tier::Vram).free_bytes - PAGE;
            m.allocate(Kind::Tensor, Tier::Vram, rest, PAGE).unwrap();
            let mut declared = Declared::<1>::new(tail()).unwrap();
            let placed = unsafe {
                declared.place(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x18000),
                )
            };
            let Ok(Placed::Mapped(demand)) = placed else {
                panic!("not mapped");
            };
            let mut demands = [demand];
            let mut batch = Batch::new(&mut demands).unwrap();
            while batch.poll(&mut pt, &mut hw).unwrap() != Progress::Replayed {}
            let [demand] = demands;
            let mapping = demand.into_mapping().ok().unwrap();
            let block = m.get(mapping.object()).unwrap();
            // VRAM had no 16 KiB extent, and one touch takes no pieces: the
            // block is in RAM, its leaves SYS_COH.
            assert_eq!(
                (block.kind, block.location.tier, block.bytes),
                (Kind::KvBlock, Tier::Ram, 0x4000)
            );
            assert_eq!(m.stats(Tier::Vram).free_bytes, PAGE);
            for page in 0..4 {
                let leaf = (block.location.address + page * PAGE) | 1 | (2 << 1) | (1 << 3);
                assert!(hw.words.values().any(|word| *word == leaf));
            }
            assert_eq!(m.ledger(block.id), Ok((1, 0)));
        }
    }
}
