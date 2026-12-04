// SPDX-License-Identifier: MIT
//! Memory's retained Snapshot Store. One original radix, charged RAM
//! frames, caller-owned MMU/CE Steps and the existing model state codec. This
//! has no independent owner loop, tokenizer, kernel or allocation namespace.
use crate::{
    gpu::{
        dma::COPY_CHUNK_BYTES,
        program::CopyOperands,
        device::mover::Mover,
        page_tables::Mapping,
    },
    memory::{
        CoherentRam, MemoryRegion, Region,
        self,
        state::{
            prefix::{
                self as index,
                snapshot::Snapshot,
                PrefixPublish, PrefixReceipt, PrefixRestore,
            },
            transfer::MappedRange,
        },
        ObjectId, Tier, TIERS,
    },
    model::{program::StepTicket, runtime::Runtime, CheckpointLayout, StateCopy},
    platform::objects,
    resources::{Op, SlotBatch, Status},
    step::{Node, Step},
    Error, Result, Work,
};
use alloc::{boxed::Box, rc::Rc, vec::Vec};
use crate::memory::state::kv::KvPrefix;
use core::{cell::UnsafeCell, mem::size_of, ptr, slice};
mod medium;
mod movement;
pub(crate) use medium::Medium;

use crate::{
    gpu::device::{
        slots::SlotStep,
        space::Space,
    },
    image::activation::retirement::Allocation,
};

struct Frame {
    scope: usize,
    key: Vec<u32>,
    entry: index::Entry,
    nodes: [index::Node; 2],
    registered: bool,
    layout: CheckpointLayout,
    frame: crate::memory::state::abi::FrameLayout,
    buffer: Option<MemoryRegion<CoherentRam>>,
    regions: Vec<crate::memory::Region>,
    copy: memory::Move,
    schema: Vec<u8>,
    snapshot: Option<Snapshot>,
    borrowed: Option<Rc<KvPrefix>>,
    planned: bool,
}
impl Frame {
    fn charge(&self) -> u64 {
        (size_of::<Self>() + size_of::<Allocation>()) as u64 + self.borrowed.as_ref().map_or(0, |p| p.bytes())
            + (self.key.capacity() * 4
                + self.schema.capacity()
                + self.regions.capacity() * size_of::<crate::memory::Region>()) as u64
            + if self.planned || self.buffer.is_some() {
                self.frame.bytes
            } else {
                0
            }
    }
    fn entry(&mut self) -> *mut index::Entry {
        &mut self.entry
    }
    unsafe fn begin_save(&mut self, cache: &mut index::Cache, slot: usize, backing: index::Backing) -> Result<()> {
        if !self.registered {
            index::extend_nodes(cache, self.nodes.as_mut_ptr(), 2);
            self.registered = true;
        }
        index::begin_save(cache, self.entry(), &self.key, self.layout.version.position, backing)?;
        self.entry.slot = slot;
        Ok(())
    }
    /// Hide a ready entry, retaining its radix key while readers still hold it.
    /// Accepted saves and moves retain the invalidated entry until their fence.
    unsafe fn invalidate_entry(&mut self) {
        if !self.entry.cache.is_null() {
            index::invalidate_entry(self.entry());
        }
        if self.entry.cache.is_null() { self.borrowed = None; }
    }
    /// Retire the backing after the radix entry, readers and GPU view drain.
    unsafe fn retire_backing(&mut self) -> Result<()> {
        if let (None, Some(snapshot)) = (&self.buffer, &self.snapshot) {
            objects::with_memory(|m| m.free(snapshot.object()))?;
        }
        MemoryRegion::retire_slot(&mut self.buffer)?;
        self.snapshot = None;
        self.borrowed = None;
        self.planned = false;
        self.key.clear();
        self.schema.clear();
        self.regions.clear();
        Ok(())
    }
    // Admission may fail before PageTables publishes any hardware reference.
    /// The frame's RAM backing, allocated once.
    unsafe fn backed(&mut self) -> Result<()> {
        if self.buffer.is_none() {
            let bytes = self.frame.bytes;
            // Readback relocates the same Snapshot Object. A fresh allocation
            // would not contain the bytes the disk actually restored.
            let b = match self.snapshot.as_ref() {
                Some(snapshot) => MemoryRegion::from_object(snapshot.object()),
                None => {
                    // Keep the exact charged frame size, but let the existing
                    // MMU use large leaves for its body and4KiB for its tail.
                    // Fragmented RAM may still admit the original small pages.
                    let alignment = if bytes >= 2 << 20 { 2 << 20 } else { 4096 };
                    match MemoryRegion::allocate(crate::memory::Kind::Program, bytes, alignment) {
                        Err(crate::resources::Error::NoSpace) if alignment > 4096 => {
                            MemoryRegion::allocate(crate::memory::Kind::Program, bytes, 4096)
                        }
                        result => result,
                    }
                }
            }?;
            self.buffer = Some(b);
        }
        Ok(())
    }
    unsafe fn reserve(&mut self, mapping: &mut Allocation, space: &mut Space<'_>) -> Result<()> {
        self.backed()?;
        if mapping.id.is_none() {
            let buffer = self.buffer.as_ref().unwrap();
            let alignment = if self.frame.bytes >= 2 << 20
                && buffer.physical().address & ((2 << 20) - 1) == 0 { 2 << 20 } else { 4096 };
            mapping.reservation = Some(space.reserve_object(buffer.object(), alignment)?);
            mapping.id = Some(buffer.object());
        }
        Ok(())
    }

}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Save,
    Restore,
}
struct Pending {
    kind: Kind,
    slot: usize,
    work: Work,
    ticket: u64,
    cancelled: bool,
    done: bool,
    restore_error: Option<Error>,
    published: bool,
    source: Tier,
    lease: Option<index::PrefixLease>,
}
impl Pending {
    fn new(kind: Kind, slot: usize, work: Work, ticket: u64) -> Self {
        Self {
            kind,
            slot,
            work,
            ticket,
            cancelled: false,
            done: false,
            restore_error: None,
            published: false,
            source: Tier::Ram,
            lease: None,
        }
    }

    unsafe fn release_prefix(&mut self) -> Result<()> {
        self.lease.take().ok_or(Error::State)?.release_after_fence();
        Ok(())
    }

    unsafe fn finish_restore(
        &mut self,
        frame: &mut Frame,
        adoption: Result<()>,
    ) -> Result<bool> {
        // A cancelled or fenced copy no longer borrows the snapshot.
        // Report any adoption failure after retiring the mapping.
        self.release_prefix()?;
        if frame.entry.phase == index::INVALIDATED {
            index::remove(frame.entry())?;
        }
        self.restore_error = adoption.err();
        self.done = true;
        Ok(true)
    }
}
/// This handle moves; its live radix headers and Entry/node/key storage never
/// do. Image lends its original Space once per owner pass.
pub(crate) struct Store {
    owner: ObjectId,
    image: u64,
    capacity: [u64; TIERS],
    /// What its Instance's RAM share leaves this Store (`share`).
    share: u64,
    // A radix Entry retains its Cache's stable address.
    scopes: Vec<Box<index::Cache>>,
    // Stable slots and node arenas; drained frames are reused within their scope.
    frames: Vec<Box<Frame>>,
    pending: Vec<Pending>,
    // One contiguous slot batch shares the map/unmap fence; frames retain
    // their original backing and radix entries at the same indices.
    mappings: Vec<Allocation>,
    map: SlotStep,
    step: Option<StepTicket<'static, Vec<(usize, Snapshot, memory::Lease)>>>,
    spare: Option<(Vec<(usize, Snapshot, memory::Lease)>, crate::engine::step::Storage<'static>)>,
    moving: Option<movement::Moving>,
    cache: Option<Medium<crate::disk::virtio_blk::ModelDisk<'static>>>,
    detaching: Option<usize>,
}
impl Store {
    /// Construct metadata only; Image enables it after the real binding.
    pub const fn new() -> Self {
        Self {
            owner: ObjectId {
                namespace: 0,
                slot: 0,
            },
            image: 0,
            capacity: [0; TIERS],
            share: u64::MAX,
            scopes: Vec::new(),
            frames: Vec::new(),
            pending: Vec::new(),
            mappings: Vec::new(),
            map: SlotStep::EMPTY,
            step: None,
            spare: None,
            moving: None,
            cache: None,
            detaching: None,
        }
    }
    fn disk_busy(&self) -> bool {
        self.moving.is_some() || self.detaching.is_some()
    }
    /// Whether Image installed this logical Instance owner.
    pub fn enabled(&self) -> bool {
        self.image != 0
    }
    /// No accepted prefix transfer, disk move or reader handoff owns this
    /// Instance. Pressure must not detach its model while these still drain.
    pub(crate) fn is_idle(&self) -> bool {
        self.pending.is_empty() && !self.disk_busy()
    }
    /// Bind the logical owner and its Image key after the owner installs it.
    /// The owner invalidates saved prefixes before replacing its Image.
    pub fn enable(&mut self, owner: ObjectId, image: u64) {
        self.owner = owner;
        self.image = image;
    }
    /// The RAM its Instance's RAM share leaves this Store, written each
    /// pass from the one ledger (`ObjectMemory::cache_room` plus the RAM
    /// the Store holds): a save is admitted only within it, never from all
    /// free RAM, and `shed` gives back what a smaller share no
    /// longer covers. Pending saves retain their admitted storage through
    /// publication even if the share shrinks.
    pub fn share(&mut self, bytes: u64) {
        self.share = bytes;
    }
    /// The RAM a save may bring the Store to: its Instance's headroom
    /// within its RAM share.
    fn ram_capacity(&self) -> u64 {
        self.capacity[Tier::Ram as usize].min(self.share)
    }
    /// Set provider headroom for this tier; ObjectMemory grants write authority.
    pub(crate) fn set_capacity(&mut self, tier: Tier, bytes: u64) {
        self.capacity[tier as usize] = bytes;
    }
    /// Reserved and retained host bytes, including stable radix metadata.
    pub fn bytes(&self) -> u64 {
        self.frames.iter().map(|f| f.charge()).sum::<u64>()
            + self.scopes.len() as u64 * size_of::<index::Cache>() as u64
    }
    /// The RAM the ledger counts for this Store's frames: each frame's RAM
    /// Object, saved or still being saved.
    pub fn ram_bytes(&self) -> u64 {
        self.frames
            .iter()
            .filter_map(|f| f.buffer.as_ref())
            .map(|buffer| buffer.physical().bytes)
            .sum()
    }
    /// Give saved prefixes' RAM back until the Store's frames hold at most
    /// `target` bytes of RAM: idle saved frames first, least recently used
    /// first. An idle frame is in the radix with no reader, no transfer and
    /// no GPU view; its key leaves the radix before its RAM is freed, so no
    /// later lookup finds it. A frame a transfer or reader holds stays.
    /// Returns the bytes freed. This is the RAM reclaim `request_room`
    /// takes first and what a smaller RAM share asks of the Store.
    pub fn shed(&mut self, target: u64) -> Result<u64> {
        if !self.enabled() || self.disk_busy() {
            return Ok(0);
        }
        let reclaim = self.ram_bytes().saturating_sub(target);
        if reclaim == 0 {
            return Ok(0);
        }
        let mut freed = 0u64;
        let mut slots: Vec<_> = self.frames.iter().enumerate().filter_map(|(slot, f)| {
            (f.entry.phase == index::READY
                && f.buffer.is_some()
                && f.entry.readers == 0
                && f.entry.backing.tier == Tier::Ram as u32
                && !self.mappings[slot].has_ownership()
                && self.pending.iter().all(|p| p.slot != slot)).then_some(slot)
        }).collect();
        slots.sort_unstable_by_key(|&slot| (self.frames[slot].entry.last_used, slot));
        for slot in slots {
            if freed >= reclaim {
                break;
            }
            let f = &mut self.frames[slot];
            // SAFETY: the one owner; the entry is idle, so no lease, save or
            // Move borrows it or its backing.
            unsafe { f.invalidate_entry() };
            let bytes = f.buffer.as_ref().ok_or(Error::State)?.physical().bytes;
            // SAFETY: no reader, transfer or GPU view of this frame remains.
            unsafe { f.retire_backing()? };
            freed = freed.saturating_add(bytes);
        }
        Ok(freed)
    }
    fn scope(&mut self, scope: u64) -> Result<usize> {
        if let Some(i) = self.scopes.iter().position(|cache| cache.scope == scope) {
            return Ok(i);
        }
        self.scopes.try_reserve(1)?;
        let mut cache = Box::<index::Cache>::new_uninit();
        unsafe { index::initialize(cache.as_mut_ptr(), &mut [], scope) };
        self.scopes.push(unsafe { cache.assume_init() });
        Ok(self.scopes.len() - 1)
    }
    /// Retain a committed Dense range or a recurrent snapshot within the
    /// Instance's budget. Dense may select an earlier prefix; recurrent state
    /// can only retain its consumed position. Leave one input for identical prompts.
    pub fn start_save(
        &mut self,
        native: &dyn Runtime<'_>,
        work: Work,
        scope: u64,
        ticket: u64,
    ) -> Result<PrefixPublish> {
        if !self.enabled() || scope == 0 || self.pending.first().is_some_and(|p| p.kind != Kind::Save || p.ticket != ticket) || self.disk_busy() {
            return Ok(PrefixPublish::Skipped);
        }
        let dense = native.committed_kv(work);
        let full = if let Some(kv) = dense {
            CheckpointLayout { version: kv.version(), schema_bytes: 0, space: Default::default() }
        } else if let Some(layout) = native.checkpoint_layout(work, StateCopy::Save)? { layout }
        else { return Ok(PrefixPublish::Skipped); };
        let prompt = native.prompt(work)?;
        let sequence = native.consumed(work)?;
        let position = u32::try_from(full.version.position)?;
        let mut n = if position as usize > prompt.len() {
            position.min(u32::try_from(sequence.len())?)
        } else {
            position.min(prompt.len().saturating_sub(1) as u32)
        };
        let reuse = self.frames.iter().position(|f| self.scopes[f.scope].scope == scope && f.key.is_empty());
        let room = self.ram_capacity().checked_sub(self.bytes());
        let metadata = |key: usize, regions: usize, schema: usize| {
            (key * 4 + regions * size_of::<crate::memory::Region>() + schema) as u64
        };
        let mut consumed = false;
        while n != 0 {
            let layout = if dense.is_some() || n == position {
                Some(full)
            } else {
                native.checkpoint_layout(work, StateCopy::SavePrefix(n))?
            };
            let mut layout = match layout {
                Some(layout) => layout,
                None if !consumed && n < position && position as usize <= sequence.len() => {
                    consumed = true;
                    n = position;
                    full
                }
                None => return Ok(PrefixPublish::Skipped),
            };
            let borrowed = dense.map(|kv| kv.prefix(n, sequence));
            if let Some(prefix) = &borrowed { layout.version = prefix.version; }
            let frame = if dense.is_some() {
                crate::memory::state::abi::FrameLayout {
                    maps: 0, copies: 0, commands: 0, release: 0, payload: 0, bytes: 0,
                    copy_capacity: 0, command_capacity: 0,
                }
            } else { crate::memory::state::transfer::frame_layout(layout.space)? };
            // Extend only the first frame's unposted staging. Every operand in
            // this Flight then fits one COPY list and one final SYS release.
            let mut staging = self.pending.first().map(|p| self.frames[p.slot].frame);
            let extra = if dense.is_none() {
                if let Some(first) = staging.as_mut() {
                    first.copy_capacity += frame.copy_capacity;
                    first.commands = first.copies + u64::from(first.copy_capacity) * size_of::<CopyOperands>() as u64;
                    first.command_capacity = match crate::gpu::dma::batch_words(first.copy_capacity as usize) {
                        Ok(words) => words as u32,
                        Err(_) => return Ok(PrefixPublish::Skipped),
                    };
                    first.release = first.commands + u64::from(first.command_capacity) * 4;
                    first.payload = (first.release + 4).next_multiple_of(4096);
                    first.bytes = (first.payload + self.frames[self.pending[0].slot].layout.space.payload_bytes).next_multiple_of(4096);
                    first.bytes - self.frames[self.pending[0].slot].frame.bytes
                } else { 0 }
            } else { 0 };
            let estimate = extra + frame.bytes + borrowed.as_ref().map_or(0, |p| p.bytes()) + if let Some(slot) = reuse {
                let f = &self.frames[slot];
                metadata(
                    (n as usize).saturating_sub(f.key.capacity()),
                    (layout.space.region_capacity as usize).saturating_sub(f.regions.capacity()),
                    layout.schema_bytes.saturating_sub(f.schema.capacity()),
                )
            } else {
                (size_of::<Frame>() + size_of::<Allocation>()) as u64 + size_of::<index::Cache>() as u64
                    + metadata(n as usize, layout.space.region_capacity as usize, layout.schema_bytes)
            };
            if room.is_some_and(|room| estimate <= room) {
                let prefix = sequence.get(..n as usize).ok_or(Error::State)?;
                let scope = self.scope(scope)?;
                if unsafe { index::contains(&self.scopes[scope], prefix) }
                    || self.pending.iter().any(|p| self.frames[p.slot].scope == scope && self.frames[p.slot].key == prefix) {
                    return Ok(PrefixPublish::Skipped);
                }
                // Retired or unposted frames have empty keys. Keep the Box
                // and its registered nodes in their original scope.
                let slot = match reuse {
                    Some(slot) => slot,
                    None => {
                        self.frames.try_reserve(1)?;
                        self.mappings.try_reserve(1)?;
                        self.frames.push(Box::new(Frame {
                            scope,
                            key: Vec::new(),
                            entry: unsafe { core::mem::zeroed() },
                            nodes: unsafe { core::mem::zeroed() },
                            registered: false,
                            layout,
                            frame,
                            buffer: None,
                            regions: Vec::new(),
                            copy: memory::Move::EMPTY,
                            schema: Vec::new(),
                            snapshot: None,
                            borrowed: None,
                            planned: false,
                        }));
                        self.mappings.push(Allocation::default());
                        self.frames.len() - 1
                    }
                };
                self.pending.try_reserve(1)?;
                let f = &mut self.frames[slot];
                f.key.try_reserve_exact(prefix.len())?;
                f.regions.try_reserve_exact(layout.space.region_capacity as usize)?;
                f.schema.try_reserve_exact(layout.schema_bytes)?;
                f.key.extend_from_slice(prefix);
                f.regions.resize(layout.space.region_capacity as usize, crate::memory::Region::default());
                f.schema.resize(layout.schema_bytes, 0);
                f.layout = layout;
                f.borrowed = borrowed;
                f.frame = frame;
                f.planned = true;
                if dense.is_none() {
                    if let Some(first) = staging { self.frames[self.pending[0].slot].frame = first; }
                }
                self.pending.push(Pending::new(Kind::Save, slot, work, ticket));
                return Ok(PrefixPublish::Pending(ticket));
            }
            n /= 2; // Capacity selection, independent of model outputs or timing.
        }
        Ok(PrefixPublish::Skipped)
    }
    /// Acquire one literal scoped radix lease; copying is serviced by Image.
    pub fn start_restore(
        &mut self,
        work: Work,
        prompt: &[u32],
        scope: u64,
        ticket: u64,
    ) -> Result<PrefixRestore> {
        if !self.enabled() || scope == 0 || !self.pending.is_empty() || self.disk_busy() {
            return Ok(PrefixRestore::Miss);
        }
        let Some(cache) = self.scopes.iter_mut().find(|cache| cache.scope == scope) else {
            return Ok(PrefixRestore::Miss);
        };
        self.pending.try_reserve(1)?;
        let Some(lease) =
            (unsafe { index::acquire_prefix(&mut **cache, prompt) })
                ?
        else {
            return Ok(PrefixRestore::Miss);
        };
        let slot = unsafe { (*lease.entry).slot };
        let frame = &self.frames[slot];
        let source = match frame.entry.backing.tier {
            n if n == Tier::Disk as u32 => Tier::Disk,
            n if n == Tier::Vram as u32 => Tier::Vram,
            _ => Tier::Ram,
        };
        self.pending.push(Pending {
            source,
            lease: Some(lease),
            ..Pending::new(Kind::Restore, slot, work, ticket)
        });
        Ok(PrefixRestore::Pending(ticket))
    }
    /// Request cancellation without retiring accepted copy/mapping readers.
    pub fn cancel(&mut self, ticket: u64, work: Option<Work>) {
        for op in self.pending.iter_mut().filter(|p| p.ticket == ticket
            && work.is_none_or(|w| w.handle == p.work.handle && w.request == p.work.request)) {
            op.cancelled = true;
            if op.kind == Kind::Save {
                op.published = false;
                unsafe { self.frames[op.slot].invalidate_entry() };
            }
        }
        if self.pending.iter().all(|p| p.cancelled) {
            if let Some(step) = self.step.as_mut() { step.cancel(); }
        }
    }
    /// All SAVE frames answer together after their COPY and shared unmap fence.
    pub fn poll_save(&mut self, ticket: u64) -> PrefixPublish {
        if self.pending.iter().any(|p| !p.done || self.mappings[p.slot].has_ownership()) {
            return PrefixPublish::Pending(ticket);
        }
        let published = self.pending.iter().any(|p| p.published);
        self.pending.clear();
        if published { PrefixPublish::Published } else { PrefixPublish::Skipped }
    }
    /// A hit requires the copied bytes and canonical private Version.
    pub fn poll_restore(&mut self, ticket: u64) -> Result<PrefixRestore> {
        let op = self
            .pending
            .first()
            .filter(|p| p.ticket == ticket && p.kind == Kind::Restore)
            .ok_or(Error::State)?;
        if !op.done || self.mappings[op.slot].has_ownership() {
            return Ok(PrefixRestore::Pending(ticket));
        }
        let result = if let Some(error) = op.restore_error {
            Err(error)
        } else if op.cancelled {
            Ok(PrefixRestore::Miss)
        } else {
            Ok(PrefixRestore::Restored(PrefixReceipt {
                consumed: self.frames[op.slot].layout.version.position as u32,
                source: op.source,
            }))
        };
        self.pending.clear();
        result
    }
    /// Hide future lookup; existing immutable readers keep their leases.
    pub fn invalidate(&mut self) {
        { self.detaching = None; }
        for p in &mut self.pending { p.cancelled = true; p.published = false; }
        if let Some(step) = self.step.as_mut() { step.cancel(); }
        for f in &mut self.frames {
            unsafe { f.invalidate_entry() };
        }
    }
    /// A detached binding will retire its KV pool and mappings. Hide only
    /// entries borrowing those ranges; copied recurrent snapshots survive wake.
    pub(crate) fn invalidate_kv(&mut self) {
        for f in &mut self.frames {
            if f.borrowed.is_some() { unsafe { f.invalidate_entry() }; }
        }
    }
    /// One service turn, from the existing Image owner and original Space.
    /// # Safety
    /// The single owner excludes all other Store/Runtime accesses. Mapping,
    /// command/region and key storage remain immovable until all accepted users
    /// drain; old compiler mappings cannot retire while a transfer is pending.
    pub unsafe fn poll<'a>(
        &mut self,
        space: &mut Space<'_>,
        native: Option<&mut (dyn Runtime<'a> + 'a)>,
        serial: &mut u64,
        charged: &mut u64,
        retired: bool,
        back_restore: &mut dyn FnMut(&mut Space<'_>, &[Region]) -> Result<bool>,
    ) -> Result<bool> {
        // The same owner services its bound disk before any CPU alias or
        // model RESTORE can touch a relocated frame.
        if retired {
            self.invalidate();
        }
        let slot = self.moving.as_ref().map(|m| m.slot).or_else(|| self.readback_slot());
        let held = slot.map_or(0, |slot| self.frames[slot].charge());
        let disk = self.service_cache(space, serial, retired);
        if let Some(slot) = slot {
            *charged = *charged - held + self.frames[slot].charge();
        }
        let disk = disk?;
        if disk.blocked || self.disk_busy() {
            return Ok(disk.progress);
        }
        if !self.pending.is_empty() {
            let held: u64 = self.pending.iter().map(|p| self.frames[p.slot].charge()).sum();
            let (start, end) = self.pending.iter().fold((usize::MAX, 0),
                |(start, end), p| (start.min(p.slot), end.max(p.slot + 1)));
            let batch = SlotBatch::new(self.mappings.as_mut_ptr(), start, end);
            let result = if self.pending.iter().all(|p| p.done) {
                if self.mappings.iter().any(|m| m.pending.is_some())
                    && !self.map.map(batch, space)? {
                    return Ok(false);
                }
                self.map.unmap(batch, space)
            } else if let Some(native) = native {
                self.advance(space, native, back_restore)
            } else { Ok(false) };
            *charged = *charged - held + self.pending.iter().map(|p| self.frames[p.slot].charge()).sum::<u64>();
            return result.map(|progress| progress || disk.progress);
        }
        for (f, mapping) in self.frames.iter_mut().zip(&mut self.mappings) {
            if !f.entry.cache.is_null() { continue; }
            if mapping.has_ownership() && !mapping.retire(space)? { return Ok(false); }
            let held = f.charge();
            f.retire_backing()?;
            *charged = *charged - held + f.charge();
        }
        if retired {
            self.scopes.clear();
            self.frames.clear();
            self.mappings.clear();
            *charged = 0;
            self.image = 0;
        }
        Ok(disk.progress)
    }
    unsafe fn advance<'a>(
        &mut self,
        space: &mut Space<'_>,
        native: &mut (dyn Runtime<'a> + 'a),
        back_restore: &mut dyn FnMut(&mut Space<'_>, &[Region]) -> Result<bool>,
    ) -> Result<bool> {
        let first = self.pending[0].slot;
        if self.step.is_none() {
            if !native.is_idle() { return Ok(false); }
            for op in &mut self.pending {
                if op.done { continue; }
                let f = &mut *self.frames[op.slot];
                if op.cancelled {
                    f.planned = false;
                    if op.kind == Kind::Restore { op.finish_restore(f, Ok(()))?; }
                    else { op.done = true; }
                    continue;
                }
                if let Some(prefix) = &f.borrowed {
                    let kv = native.committed_kv(op.work).unwrap();
                    let tier = objects::with_memory(|m| m.get(kv.object()))?.location.tier;
                    if op.kind == Kind::Save {
                        f.begin_save(&mut self.scopes[f.scope], op.slot, index::Backing { bytes: 0, tier: tier as u32 })?;
                        index::finish_save(f.entry(), true);
                        f.planned = false;
                        op.published = true;
                        op.done = true;
                    } else {
                        native.borrow_prefix(op.work, prefix.clone());
                        op.finish_restore(f, Ok(()))?;
                    }
                    Self::record(if op.kind == Kind::Save { b"saved" } else { b"restored" },
                        op.work, f.layout.version.position, 0, tier as u32);
                    continue;
                }
                let mapping = &mut self.mappings[op.slot];
                if mapping.id.is_none() {
                    let copy = if op.kind == Kind::Save { StateCopy::SavePrefix(f.layout.version.position as u32) }
                        else { StateCopy::Restore(f.snapshot.as_ref().ok_or(Error::State)?.version()) };
                    let encoded = native.checkpoint(op.work, copy, f.layout, &mut f.schema, &mut f.regions)
                        .and_then(|()| f.reserve(mapping, space));
                    match encoded {
                        Err(Error::Capacity) => {
                            f.planned = false;
                            op.cancelled = true;
                            if op.kind == Kind::Restore { op.finish_restore(f, Ok(()))?; }
                            else { op.done = true; }
                        }
                        other => other?,
                    }
                }
            }
            if self.pending.iter().all(|p| p.done) { return Ok(true); }
            // The first frame owns staging even when its own publication was
            // cancelled; the other frames still need that same batch fence.
            let (start, end) = self.pending.iter().fold((usize::MAX, 0),
                |(start, end), p| (start.min(p.slot), end.max(p.slot + 1)));
            let mapped = self.frames[first].reserve(&mut self.mappings[first], space).and_then(|()|
                self.map.map(SlotBatch::new(self.mappings.as_mut_ptr(), start, end), space));
            match mapped {
                Err(Error::Capacity) => {
                    for op in &mut self.pending {
                        let mapping = &mut self.mappings[op.slot];
                        if mapping.pending.is_none() && mapping.mapped.is_none() { mapping.retire(space)?; }
                        if op.done { continue; }
                        op.cancelled = true;
                        self.frames[op.slot].planned = false;
                        if op.kind == Kind::Restore { op.finish_restore(&mut self.frames[op.slot], Ok(()))?; }
                        else { op.done = true; }
                    }
                    return Ok(true);
                }
                Ok(false) => return Ok(false),
                other => { other?; }
            }
            let staging = &self.frames[first];
            let cpu = staging.buffer.as_ref().unwrap().pointer();
            let copies = slice::from_raw_parts_mut(cpu.add(staging.frame.copies as usize).cast::<CopyOperands>(), staging.frame.copy_capacity as usize);
            let mut count = 0;
            for op in self.pending.iter().filter(|p| !p.done) {
                let f = &self.frames[op.slot];
                if op.kind == Kind::Restore && !back_restore(space, &f.regions)? { return Ok(false); }
                let payload = self.mappings[op.slot].mapped.as_ref().unwrap().mapping().virtual_address() + f.frame.payload;
                for r in &f.regions {
                    let frame = payload + r.offset;
                    let (source, destination) = if op.kind == Kind::Save { (r.address, frame) } else { (frame, r.address) };
                    for copy in CopyOperands::chunks(source, destination, r.bytes, COPY_CHUNK_BYTES) {
                        copies[count] = copy;
                        count += 1;
                        if op.kind == Kind::Restore && r.mirror != 0 {
                            copies[count] = CopyOperands { destination: r.mirror + (copy.destination - r.address), ..copy };
                            count += 1;
                        }
                    }
                }
            }
            self.frames[first].copy = memory::Move::EMPTY.listed(copies.as_ptr() as u64, count as u32);
            // Each Region copies between frozen state and its private Snapshot payload.
            self.frames[first].copy.independent = true;
            let (mut transfers, storage) = self.spare.take().unwrap_or_default();
            transfers.try_reserve(self.pending.len())?;
            let mut step = Step::open_in(self.pending[0].ticket, &[], storage);
            step.append(Node { device: 0, op: Op::Move { plan: &*ptr::addr_of!(self.frames[first].copy) }, after: 0 })?;
            step.seal();
            native.device_mut().clear_prepared();
            for op in self.pending.iter().filter(|p| !p.done && p.kind == Kind::Save) {
                let f = &mut *self.frames[op.slot];
                f.begin_save(&mut self.scopes[f.scope], op.slot, index::Backing {
                    bytes: f.buffer.as_ref().unwrap().physical().bytes, tier: Tier::Ram as u32 })?;
            }
            // Every original Snapshot and pin is owned by this one Step until
            // its final COPY release. Radix publication remains per frame.
            for op in self.pending.iter().filter(|p| !p.done) {
                let f = &mut *self.frames[op.slot];
                let transfer = if op.kind == Kind::Save {
                    let buffer = f.buffer.as_ref().unwrap();
                    objects::with_memory(|m| Snapshot::prepare_save(m, buffer.object(), f.layout.version, &f.schema,
                        slice::from_raw_parts_mut(buffer.pointer(), f.layout.schema_bytes)))
                } else {
                    objects::with_memory(|m| m.pin(f.snapshot.as_ref().unwrap().object()))
                        .map(|lease| (f.snapshot.take().unwrap(), lease))
                };
                match transfer {
                    Ok((snapshot, lease)) => transfers.push((op.slot, snapshot, lease)),
                    Err(_) => {
                        if op.kind == Kind::Save { index::finish_save(f.entry(), false); }
                        for (slot, snapshot, lease) in transfers {
                            objects::with_memory(|m| m.unpin(lease));
                            self.frames[slot].snapshot = Some(snapshot);
                        }
                        return Err(Error::Engine);
                    }
                }
            }
            self.step = Some(StepTicket::new(step, transfers, None));
        }
        let f = &self.frames[first];
        let cmd_map = &*(self.mappings[first].mapped.as_ref().unwrap().mapping() as *const Mapping);
        let cpu = f.buffer.as_ref().unwrap().pointer();
        let mut device = Mover::with_device(native.device_mut(),
            (MappedRange::new(cmd_map, f.frame.commands, u64::from(f.frame.command_capacity) * 4),
             slice::from_raw_parts_mut(cpu.add(f.frame.commands as usize).cast(), f.frame.command_capacity as usize)),
            (MappedRange::new(cmd_map, f.frame.release, 4), &*cpu.add(f.frame.release as usize).cast::<UnsafeCell<u32>>()));
        let step = self.step.as_mut().unwrap();
        step.poll(&mut [&mut device])?;
        let Some(done) = step.retirement() else { return Ok(false); };
        let succeeded = done.succeeded();
        let failed = matches!(done.status(), Status::Failed(_));
        for op in self.pending.iter_mut().filter(|p| !p.done) {
            let f = &mut *self.frames[op.slot];
            if op.kind == Kind::Restore {
                let adoption = if matches!(done.status(), Status::Failed(_)) { Err(Error::Engine) }
                    else if succeeded && !op.cancelled { native.restore(op.work, &f.layout.version, &done) }
                    else { Ok(()) };
                op.finish_restore(f, adoption)?;
            } else {
                op.published = succeeded && !op.cancelled;
                index::finish_save(f.entry(), op.published);
                f.planned = false;
                op.done = true;
            }
            if op.kind == Kind::Save || (succeeded && !op.cancelled && op.restore_error.is_none()) {
                Self::record(if op.kind == Kind::Restore { b"restored" } else if op.published { b"saved" } else { b"save_cancelled" },
                    op.work, f.layout.version.position, f.layout.space.payload_bytes, Tier::Ram as u32);
            }
        }
        let (mut transfers, storage) = self.step.take().unwrap().retire().ok().unwrap();
        for (slot, snapshot, lease) in transfers.drain(..) {
            if self.pending[0].kind == Kind::Restore || succeeded { self.frames[slot].snapshot = Some(snapshot); }
            objects::with_memory(|m| m.unpin(lease));
        }
        self.spare = Some((transfers, storage));
        if failed && self.pending[0].kind == Kind::Save { return Err(Error::Engine); }
        Ok(true)
    }
    fn record(what: &[u8], work: Work, tokens: u64, bytes: u64, tier: u32) {
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            use crate::log::{put, put_hex, ring};
            let mut line = [0u8; 192];
            let mut at = put(&mut line, 0, b"ROLE_PREFIX ");
            at = put(&mut line, at, what);
            for (label, value) in [
                (b" request=" as &[u8], u64::from(work.request)),
                (b" consumed=", tokens),
                (b" bytes=", bytes),
            ] {
                at = put(&mut line, at, label);
                at = put_hex(&mut line, at, value);
            }
            at = put(&mut line, at, b" tier=");
            at = put(&mut line, at, if tier == Tier::Vram as u32 { b"vram\n" } else { b"ram\n" });
            ring::record(&line[..at]);
        }
        #[cfg(not(all(feature = "kernel", target_os = "none")))]
        let _ = (what, work, tokens, bytes, tier);
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::{Completion, Device, Ticket};

    impl Store {
        /// A Store holding one saved prefix, key `[9, 10]` in scope 7, with the
        /// memory its frame was saved into. For the Instance's host tests, which
        /// restore from it.
        pub(crate) fn saved_prefix() -> (Store, memory::ObjectMemory<16, 32>) {
            let (store, memory, _) = saved();
            (store, memory)
        }
        /// What the Image owner's poll leaves when the copy of the pending save or
        /// restore has fenced: `published` for a save that reached the radix.
        /// The Instance's host tests stand in for the owner and its copy engine
        /// with this one call.
        pub(crate) unsafe fn settle_pending(&mut self, published: bool) -> Result<()> {
            for op in self.pending.iter_mut().filter(|op| !op.done) {
                if op.kind == Kind::Restore { op.release_prefix()?; }
                op.published = published && !op.cancelled;
                op.done = true;
            }
            Ok(())
        }
        /// Give this Store, as Instance `instance`'s, one saved prefix under the
        /// key `[key, key + 1]` with a `payload`-byte payload, as a finished
        /// save leaves it: its frame a RAM Object of the one ledger held by
        /// `instance`, in the radix, read by no one. Returns the frame's RAM.
        /// For the RAM budget's host tests.
        pub(crate) unsafe fn saved_fixture(
            &mut self,
            instance: u64,
            key: u32,
            payload: u64,
        ) -> Result<u64> {
            if !self.enabled() {
                self.enable(
                    ObjectId {
                        namespace: 0,
                        slot: instance as u32,
                    },
                    9,
                );
            }
            if self.capacity[Tier::Ram as usize] == 0 {
                self.set_capacity(Tier::Ram, u64::MAX);
            }
            let scope = self.scope(7)?;
            let version = crate::memory::state::Version {

                position: 2,
                history: [9, 10],
                valid: 1,
                reserved: 0,
            };
            let space = crate::memory::SchemaWorkspace {
                records: 32,
                regions: 32,
                bytes: 32 + size_of::<memory::Region>() as u64 * 2,
                region_capacity: 2,
                map_capacity: 0,
                map_bytes: 0,
                payload_bytes: payload,
            };
            let frame =
                crate::memory::state::transfer::frame_layout(space)?;
            let previous = objects::with_memory(|m| m.act_for(instance));
            let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, frame.bytes, 4096);
            objects::with_memory(|m| m.act_for(previous));
            let buffer = buffer?;
            let bytes = buffer.physical().bytes;
            let mut f = Box::new(Frame {
                scope,
                key: alloc::vec![key, key + 1],
                entry: core::mem::zeroed(),
                nodes: core::mem::zeroed(),
                registered: false,
                layout: CheckpointLayout {
                    version,
                    schema_bytes: 32,
                    space,
                },
                frame,
                buffer: Some(buffer),
                regions: Vec::new(),
                copy: memory::Move::EMPTY,
                schema: alloc::vec![5; 32],
                snapshot: None,
                borrowed: None,
                planned: false,
            });
            let c = &mut *self.scopes[scope];
            index::extend_nodes(c, f.nodes.as_mut_ptr(), 2);
            f.registered = true;
            index::begin_save(
                c,
                f.entry(),
                &f.key,
                2,
                index::Backing {
                    bytes,
                    tier: Tier::Ram as u32,
                },
            )?;
            f.entry.slot = self.frames.len();
            index::finish_save(f.entry(), true);
            self.frames.push(f);
            self.mappings.push(Allocation::default());
            Ok(bytes)
        }
    }
    use crate::memory::{
        state::{SchemaWorkspace, Version},
        Kind as MemoryKind, ObjectMemory, Range,
    };
    #[test]
    fn two_instances_prefix_stores_stay_within_their_ram_shares() {
        let _pool = objects::HostPool::new(32 << 20);
        unsafe {
            let mib = 1u64 << 20;
            let (mut a, mut b) = (Store::new(), Store::new());
            let mut frame = 0;
            for n in 0..4u32 {
                frame = a.saved_fixture(1, 10 + 2 * n, mib).unwrap();
                assert_eq!(b.saved_fixture(2, 10 + 2 * n, mib).unwrap(), frame);
            }
            for (f, used) in a.frames.iter_mut().zip([3, 2, 2, 1]) {
                f.entry.last_used = used;
            }
            assert_eq!(a.ram_bytes(), 4 * frame);
            let pressure = objects::with_memory(|m| m.allocate(MemoryKind::Tensor, Tier::Ram, m.largest_free_aligned(Tier::Ram, 4096).unwrap(), 4096)).unwrap();
            let need = frame;
            assert_eq!(objects::with_memory(|m| m.allocate(MemoryKind::KvBlock, Tier::Ram, need, 4096)), Err(memory::Error::NoSpace));
            objects::with_memory(|m| {
                m.replace_ram_shares(alloc::vec![(1, 2 * frame), (2, 6 * frame)]);
            });
            for (store, owner) in [(&mut a, 1u64), (&mut b, 2)] {
                let room = objects::with_memory(|m| m.cache_room(owner, 0, store.ram_bytes()));
                store.share(room);
                store.shed(room).unwrap();
                let (share, owned) = objects::with_memory(|m| {
                    (m.ram_share(owner).unwrap(), m.owned(owner, Tier::Ram).1)
                });
                assert!(owned <= share, "{owner} holds {owned} past its share {share}");
                assert!(store.ram_bytes() <= room);
            }
            let id = objects::with_memory(|m| m.allocate(MemoryKind::KvBlock, Tier::Ram, need, 4096)).unwrap();
            objects::with_memory(|m| { m.free(id).unwrap(); m.free(pressure).unwrap(); });
            assert_eq!(a.ram_bytes(), 2 * frame, "1 gave back two");
            assert_eq!(b.ram_bytes(), 4 * frame, "2's share covers all four");
            assert!(a.frames[1].entry.cache.is_null() && a.frames[3].entry.cache.is_null());
            assert!(a.frames[0].entry.phase == index::READY && a.frames[2].entry.phase == index::READY);
            assert_eq!(a.ram_capacity().checked_sub(a.bytes()).unwrap_or(0), 0);
            assert!((frame..=2 * frame).contains(&b.ram_capacity().checked_sub(b.bytes()).unwrap()));
            // A frame a reader holds is never given back.
            b.frames[0].entry.readers = 1;
            assert_eq!(b.shed(0).unwrap(), 3 * frame);
            assert_eq!(b.ram_bytes(), frame);
            b.frames[0].entry.readers = 0;
            assert_eq!(b.shed(0).unwrap(), frame);
            assert_eq!(objects::with_memory(|m| m.owned(2, Tier::Ram)), (0, 0));
            assert_eq!(a.shed(0).unwrap(), 2 * frame);
            objects::with_memory(|m| m.replace_ram_shares(alloc::vec::Vec::new()));
        }
    }
    #[test]
    fn shed_stops_at_the_target_and_keeps_frames_a_reader_holds() {
        let _pool = objects::HostPool::new(32 << 20);
        unsafe {
            let mib = 1u64 << 20;
            let mut a = Store::new();
            let mut frame = 0;
            for n in 0..3u32 {
                frame = a.saved_fixture(1, 10 + 2 * n, mib).unwrap();
            }
            assert_eq!(a.ram_bytes(), 3 * frame);
            assert_eq!(a.shed(3 * frame).unwrap(), 0, "already within the target");
            let (key, schema) = (a.frames[0].key.as_ptr(), a.frames[0].schema.as_ptr());
            assert_eq!(a.shed(2 * frame).unwrap(), frame, "one frame is enough");
            assert!(a.frames[0].key.is_empty() && a.frames[0].schema.is_empty());
            assert_eq!((a.frames[0].key.as_ptr(), a.frames[0].schema.as_ptr()), (key, schema));
            assert_eq!(a.ram_bytes(), 2 * frame);
            assert!(a.frames[0].entry.cache.is_null(), "the least recently saved went first");
            a.frames[1].entry.readers = 1;
            a.frames[2].entry.readers = 1;
            assert_eq!(a.shed(0).unwrap(), 0, "frames with a reader stay");
            assert_eq!(a.ram_bytes(), 2 * frame);
            a.frames[1].entry.readers = 0;
            a.frames[2].entry.readers = 0;
            assert_eq!(a.shed(0).unwrap(), 2 * frame);
            objects::with_memory(|m| m.replace_ram_shares(alloc::vec::Vec::new()));
        }
    }
    pub(super) fn saved() -> (Store, ObjectMemory<16, 32>, usize) {
        let mut memory = ObjectMemory::new(37);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    bytes: 1 << 20,
                },
            )
            .unwrap();
        let (store, slot) = saved_in(&mut memory);
        (store, memory, slot)
    }
    pub(super) fn saved_in<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
    ) -> (Store, usize) {
        unsafe {
            let owner = memory
                .allocate(MemoryKind::Program, Tier::Ram, 4096, 4096)
                .unwrap();
            let mut store = Store::new();
            store.enable(owner, 9);
            store.set_capacity(Tier::Ram, 1 << 20);
            let slot = add_saved(&mut store, memory, &[9, 10]);
            let f = &mut store.frames[slot];
            index::finish_save(f.entry(), true);
            (store, slot)
        }
    }

    pub(super) fn add_saved<const O: usize, const R: usize>(
        store: &mut Store,
        memory: &mut ObjectMemory<O, R>,
        key: &[u32],
    ) -> usize {
        unsafe {
            let scope = store.scope(7).unwrap();
            let version = Version {

                position: key.len() as u64,
                history: [9, 10],
                valid: 1,
                reserved: 0,
            };
            let space = SchemaWorkspace {
                records: 32,
                regions: 32,
                bytes: 32 + size_of::<memory::Region>() as u64 * 2,
                region_capacity: 2,
                map_capacity: 0,
                map_bytes: 0,
                payload_bytes: 16,
            };
            let frame = crate::memory::state::transfer::frame_layout(space).unwrap();
            let layout = CheckpointLayout {
                version,
                schema_bytes: 32,
                space,
            };
            let bytes = frame.bytes;
            let object = memory
                .allocate(MemoryKind::Program, Tier::Ram, bytes, 4096)
                .unwrap();
            let schema = alloc::vec![5;32];
            let mut prefix = [0; 32];
            let (snapshot, lease) = Snapshot::prepare_save(memory, object, version, &schema, &mut prefix)
                .unwrap();
            memory.unpin(lease);
            let mut f = Box::new(Frame {
                scope,
                key: key.to_vec(),
                entry: core::mem::zeroed(),
                nodes: core::mem::zeroed(),
                registered: false,
                layout,
                frame,
                buffer: None,
                regions: Vec::new(),
                copy: memory::Move::EMPTY,
                schema,
                snapshot: Some(snapshot),
                borrowed: None,
                planned: false,
            });
            let c = &mut *store.scopes[scope];
            index::extend_nodes(c, f.nodes.as_mut_ptr(), 2);
            f.registered = true;
            index::begin_save(
                c,
                f.entry(),
                &f.key,
                version.position,
                index::Backing {
                    bytes,
                    tier: Tier::Ram as u32,
                },
            )
            .unwrap();
            let slot = store.frames.len();
            f.entry.slot = slot;
            store.frames.push(f);
            store.mappings.push(Allocation::default());
            slot
        }
    }

    pub(super) fn work() -> Work {
        Work {
            handle: crate::Handle {
                slot: 0,
            },
            request: 31,
            position: 0,
            count: 3,
            token: 0,
        }
    }
    #[test]
    fn serving_radix_lookup_keeps_its_reader_through_cancel_and_owner_growth() {
        unsafe {
            let (store, mut m, slot) = saved();
            let mut gpu = crate::step::Gpu::new();
            gpu.prefix = store;
            gpu.serial = 20;
            let entry = gpu.prefix.frames[slot].entry();
            assert!(gpu.prefix.is_idle());
            assert_eq!(
                gpu.start_prefix_restore(work(), &[9, 10, 11], 8),
                Ok(PrefixRestore::Miss)
            );
            assert_eq!(
                gpu.start_prefix_restore(work(), &[9, 12, 11], 7),
                Ok(PrefixRestore::Miss)
            );
            assert_eq!(gpu.serial, 20, "misses consume no copy ticket");
            assert_eq!(
                gpu.start_prefix_restore(work(), &[9, 10, 11], 7),
                Ok(PrefixRestore::Pending(21))
            );
            assert!(
                !gpu.prefix.is_idle(),
                "pressure cannot detach the model of this exact reader"
            );
            gpu.prefix.frames.reserve(128);
            assert_eq!(gpu.prefix.frames[slot].entry(), entry);
            assert_eq!((*entry).readers, 1);
            assert_eq!(gpu.prefix.poll_restore(22), Err(Error::State));
            assert_eq!(gpu.prefix.poll_restore(21), Ok(PrefixRestore::Pending(21)));
            struct BusyCopy;
            impl Device for BusyCopy {
                fn post(&mut self, _: Ticket, _: &Op<'_>, _: &[Work]) -> Result<crate::resources::Posted> {
                    Ok(crate::resources::Posted::Busy)
                }
                fn poll(&mut self) -> Result<Option<Completion>> {
                    Ok(None)
                }
            }
            let frame = &mut gpu.prefix.frames[slot];
            let ticket = Ticket { step: 21, op: 0 };
            let snapshot = frame.snapshot.take().unwrap();
            let object = snapshot.object();
            let pin = m.pin(snapshot.object()).unwrap();
            let transfer = (snapshot, pin);
            let mut step = Step::new(
                ticket.step,
                &[Node {
                    device: 0,
                    op: Op::Gpu,
                    after: 0,
                }],
                &[],
            ).unwrap();
            assert_eq!(step.post_ready(&mut [&mut BusyCopy]), Ok(0));
            gpu.prefix.step = Some(StepTicket::new(step, alloc::vec![(slot, transfer.0, transfer.1)], None));
            assert_eq!(m.free(object), Err(memory::Error::Busy));
            gpu.prefix.cancel(21, None);
            assert_eq!((*entry).readers, 1);
            assert_eq!(gpu.prefix.poll_restore(21), Ok(PrefixRestore::Pending(21)));
            assert!(!gpu.prefix.is_idle(), "cancellation is not a transfer fence");
            let ticket = gpu.prefix.step.take().unwrap();
            assert_eq!(ticket.retirement().unwrap().status(), Status::Cancelled);
            let (_, snapshot, lease) = ticket.retire().ok().unwrap().0.pop().unwrap();
            m.unpin(lease);
            gpu.prefix.frames[slot].snapshot = Some(snapshot);
            gpu.prefix.pending.first_mut().unwrap().finish_restore(&mut gpu.prefix.frames[slot], Ok(())).unwrap();
            assert_eq!(gpu.prefix.poll_restore(21), Ok(PrefixRestore::Miss));
            assert_eq!((*entry).readers, 0);
            assert!(
                gpu.prefix.is_idle(),
                "only the drained original lookup may yield to pressure"
            );
            let scope = gpu.prefix.frames[slot].scope;
            gpu.prefix.invalidate();
            gpu.prefix.enable(gpu.prefix.owner, 10);
            assert!((*entry).cache.is_null());
            assert_eq!(gpu.prefix.scope(7).unwrap(), scope);
            gpu.prefix.enable(gpu.prefix.owner, 9);
            assert_eq!(
                gpu.start_prefix_restore(work(), &[9, 10, 11], 7),
                Ok(PrefixRestore::Miss)
            );
            m.free(gpu.prefix.frames[slot].snapshot.take().unwrap().object())
                .unwrap();
            m.free(gpu.prefix.owner).unwrap();
        }
    }
    #[test]
    fn owner_binds_the_store_and_invalidates_saved_prefixes_before_a_model_change() {
        unsafe {
            let owner = ObjectId { namespace: 0, slot: 5 };
            let mut s = Store::new();
            assert!(!s.enabled() && s.is_idle());
            assert_eq!(s.shed(0), Ok(0), "a disabled Store has nothing to give");
            s.enable(owner, 9);
            assert!(s.enabled());
            assert_eq!(s.owner, owner);
            assert_eq!(s.image, 9);
            // A new model on the same owner hides its previous prefixes now.
            let (mut s, mut m, slot) = saved();
            let entry = s.frames[slot].entry();
            let owner = s.owner;
            s.invalidate();
            s.enable(owner, 10);
            assert!((*entry).cache.is_null());
            assert_eq!(
                s.start_restore(work(), &[9, 10, 11], 7, 21),
                Ok(PrefixRestore::Miss)
            );
            m.free(s.frames[slot].snapshot.take().unwrap().object()).unwrap();
            m.free(owner).unwrap();
        }
    }
    #[test]
    fn ram_capacity_limits_the_share_and_save_room_excludes_held_bytes() {
        let mut s = Store::new();
        s.set_capacity(Tier::Ram, 1000);
        assert_eq!(s.ram_capacity(), 1000, "an unset share leaves the capacity");
        s.share(400);
        assert_eq!(s.ram_capacity(), 400);
        assert_eq!(s.ram_capacity().checked_sub(s.bytes()), Some(400));
        s.share(5000);
        assert_eq!(s.ram_capacity(), 1000);
        s.set_capacity(Tier::Ram, 0);
        assert_eq!(s.ram_capacity().checked_sub(s.bytes()), Some(0));
    }
    #[test]
    fn flush_hides_future_lookup_while_the_original_reader_keeps_its_frame() {
        unsafe {
            let (mut s, mut m, slot) = saved();
            let entry = s.frames[slot].entry();
            assert_eq!(
                s.start_restore(work(), &[9, 10, 11], 7, 21),
                Ok(PrefixRestore::Pending(21))
            );
            s.invalidate();
            assert_eq!((*entry).readers, 1);
            assert!(s.pending.first().unwrap().cancelled);
            assert!(s.frames[slot].snapshot.is_some());
            let p = s.pending.first_mut().unwrap();
            p.release_prefix().unwrap();
            p.done = true;
            assert_eq!(
                s.poll_restore(21),
                Ok(PrefixRestore::Miss)
            );
            assert_eq!(
                s.start_restore(work(), &[9, 10, 11], 7, 23),
                Ok(PrefixRestore::Miss)
            );
            s.invalidate();
            assert!((*entry).cache.is_null());
            m.free(s.frames[slot].snapshot.take().unwrap().object())
                .unwrap();
            m.free(s.owner).unwrap();
        }
    }
}


#[cfg(test)]
mod mapping_lifetime_tests {
    use super::*;
    #[test]
    fn completed_copy_keeps_ticket_pending_until_temporary_mapping_ownership_returns() {
        unsafe {
            for restore in [false, true] {
                let (mut store, mut memory, slot) = super::tests::saved();
                let object = store.frames[slot].snapshot.as_ref().unwrap().object();
                let version = store.frames[slot].snapshot.as_ref().unwrap().version();
                // The same recorded Object remains owned through mapping retirement.
                // Copy/MMU completion is EMULATED here; no Mapping/fence is fabricated.
                store.mappings[slot].id = Some(object);
                if restore {
                    assert_eq!(
                        store.start_restore(super::tests::work(), &[9, 10, 11], 7, 41),
                        Ok(PrefixRestore::Pending(41))
                    );
                    let op = store.pending.first_mut().unwrap();
                    op.release_prefix().unwrap();
                    op.done = true;
                    assert_eq!(store.poll_restore(41), Ok(PrefixRestore::Pending(41)));
                } else {
                    store.pending.push(Pending {
                        kind: Kind::Save,
                        slot,
                        work: super::tests::work(),
                        ticket: 41,
                        cancelled: false,
                        done: true,
                        restore_error: None,
                        published: true,
                        source: Tier::Ram,
                        lease: None,
                    });
                    assert_eq!(store.poll_save(41), PrefixPublish::Pending(41));
                }
                assert!(store.mappings[slot].has_ownership());
                assert_eq!(
                    store.start_restore(super::tests::work(), &[9, 10, 11], 7, 42),
                    Ok(PrefixRestore::Miss),
                    "no second transfer may reuse this frame before retirement"
                );
                assert_eq!(
                    store.frames[slot].snapshot.as_ref().unwrap().version(),
                    version
                );
                assert_eq!(memory.get(object).unwrap().location.tier, Tier::Ram);
                // Emulate the SAME original retirement owner returning its last
                // capability. Cached Snapshot bytes/Entry/identity never move.
                store.mappings[slot].id = None;
                if restore {
                    assert_eq!(
                        store.poll_restore(41),
                        Ok(PrefixRestore::Restored(PrefixReceipt {
                            consumed: 2,
                            source: Tier::Ram
                        }))
                    );
                } else {
                    assert_eq!(store.poll_save(41), PrefixPublish::Published);
                }
                assert_eq!(
                    store.start_restore(super::tests::work(), &[9, 10, 11], 7, 43),
                    Ok(PrefixRestore::Pending(43))
                );
                assert_eq!(store.frames[slot].entry.readers, 1);
                let op = store.pending.first_mut().unwrap();
                op.release_prefix().unwrap();
                op.done = true;
                op.cancelled = true;
                assert_eq!(store.poll_restore(43), Ok(PrefixRestore::Miss));
                // An owner change also revokes a fenced copy whose temporary
                // Mapping still prevents delivery of its publication receipt.
                store.mappings[slot].id = Some(object);
                store.pending.push(Pending {
                    done: true,
                    published: !restore,
                    ..Pending::new(if restore { Kind::Restore } else { Kind::Save }, slot,
                        super::tests::work(), 44)
                });
                store.invalidate();
                assert!(store.pending.first().unwrap().cancelled);
                store.mappings[slot].id = None;
                if restore {
                    assert_eq!(store.poll_restore(44), Ok(PrefixRestore::Miss));
                } else {
                    assert_eq!(store.poll_save(44), PrefixPublish::Skipped);
                }
                memory.free(object).unwrap();
                memory.free(store.owner).unwrap();
            }
        }
    }
}
