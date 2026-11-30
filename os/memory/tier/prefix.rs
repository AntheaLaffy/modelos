// SPDX-License-Identifier: MIT
//! Memory's retained Snapshot Store. One original radix, charged RAM
//! frames, caller-owned MMU/CE Steps and the existing model state codec. This
//! has no independent owner loop, tokenizer, kernel or allocation namespace.
use crate::{
    gpu::{
        dma::DmaCopy,
        execution::{Key, Submission},
        page_tables::Mapping,
    },
    memory::{
        self,
        state::{
            prefix::{
                self as index,
                snapshot::{Snapshot, Transfer},
                PrefixPublish, PrefixReceipt, PrefixRestore,
            },
            transfer::{CopyPlan, Direction, MappedRange},
        },
        ObjectId, Tier,
    },
    model::{runtime::Native, CheckpointLayout, StateCopy},
    platform::objects::{self, RamBuffer},
    resources::{Completion, Device, Op, Status, Ticket},
    step::{Node, Step},
    Error, Identity, Result, Work,
};
use alloc::{boxed::Box, vec::Vec};
use core::{cell::UnsafeCell, mem::size_of, ptr, slice};
mod medium;
mod movement;
pub(crate) use medium::Medium;

#[cfg(feature = "kernel")]
use crate::{
    gpu::device::space::Space,
    image::activation::retirement::{Allocation, Retirement},
};

#[cfg(any(feature = "kernel", test))]
use crate::memory::state::prefix::snapshot::RetiredTransfer;
use crate::platform::envelope::now_ns as clock;
struct Frame {
    scope: usize,
    key: Vec<u32>,
    entry: index::Entry,
    nodes: [index::Node; 2],
    registered: bool,
    layout: CheckpointLayout,
    frame: crate::memory::state::abi::FrameLayout,
    buffer: Option<RamBuffer>,
    #[cfg(feature = "kernel")]
    mapping: Allocation,
    #[cfg(feature = "kernel")]
    last: Option<Retirement>,
    /// The Move the copy engine takes from the save's shadow to `buffer`.
    #[cfg(feature = "kernel")]
    movement: Option<memory::Move>,
    regions: Vec<crate::memory::Region>,
    schema: Vec<u8>,
    refs: Vec<&'static Mapping>,
    snapshot: Option<Snapshot>,
    valid: bool,
    planned: bool,
}
impl Frame {
    fn charge(&self) -> u64 {
        size_of::<Self>() as u64
            + (self.key.capacity() * 4
                + self.schema.capacity()
                + self.regions.capacity() * size_of::<crate::memory::Region>()
                + self.refs.capacity() * size_of::<&Mapping>()) as u64
            + if self.planned || self.buffer.is_some() {
                self.frame.bytes
            } else {
                0
            }
    }
    fn entry(&mut self) -> *mut index::Entry {
        &mut self.entry
    }
    fn mapping_retained(&self) -> bool {
        #[cfg(feature = "kernel")]
        {
            self.mapping.has_ownership()
        }
        #[cfg(not(feature = "kernel"))]
        {
            false
        }
    }
    /// Copy users and native prepared borrows have already drained. Retire
    /// only this temporary GPU view; keep the Snapshot and its RAM pin.
    #[cfg(feature = "kernel")]
    unsafe fn retire_mapping(&mut self, space: &mut Space<'_>, serial: &mut u64) -> Result<bool> {
        if !self.refs.is_empty() {
            return Err(Error::State);
        }
        // Cancellation can precede the first copy but follow a map post.
        // Join that exact MMU ticket before attempting its unmap.
        if let Some(pending) = self.mapping.pending.take() {
            match pending.finish(space) {
                Ok(mapped) => self.mapping.mapped = Some(mapped),
                Err((memory::Error::Busy, pending)) => {
                    self.mapping.pending = Some(pending);
                    return Ok(false);
                }
                Err((error, pending)) => {
                    self.mapping.pending = Some(pending);
                    crate::image::activation::retirement::refusal(
                        c"prefix_retire_map_finish",
                        error,
                        self.mapping.id,
                        self.frame.bytes,
                    );
                    return Err(Error::Engine);
                }
            }
        }
        if self.mapping.mapped.is_some() {
            *serial = serial.checked_add(1).ok_or(Error::Capacity)?;
        }
        self.mapping.retire(space, serial, &mut self.last)
    }
    // Admission may fail before PageTables publishes any hardware reference.
    // The existing Space live check distinguishes this from an uncertain MMU.
    #[cfg(feature = "kernel")]
    fn admission_error(error: memory::Error, space_live: bool) -> Error {
        match error {
            memory::Error::Capacity | memory::Error::NoSpace if space_live => Error::Capacity,
            _ => Error::Engine,
        }
    }
    /// Arena and shadow maps are optional snapshot admission too. A
    /// directory allocation refused before posting is not a failed model or
    /// copy engine. A finish refusal retains its accepted MMU ownership.
    #[cfg(feature = "kernel")]
    fn auxiliary_admission(
        result: core::result::Result<bool, (memory::Error, bool)>,
        space_live: bool,
    ) -> Result<bool> {
        result.map_err(|(error, finish)| {
            if finish {
                Error::Engine
            } else {
                Self::admission_error(error, space_live)
            }
        })
    }
    #[cfg(feature = "kernel")]
    /// The frame's RAM backing, allocated once.
    unsafe fn backed(&mut self) -> Result<()> {
        if self.buffer.is_none() {
            let bytes = self.frame.bytes;
            // Readback relocates the same Snapshot Object. A fresh allocation
            // would not contain the bytes the disk actually restored.
            let b = match self.snapshot.as_ref() {
                Some(snapshot) => RamBuffer::from_object(snapshot.object(), bytes),
                None => {
                    // Keep the exact charged frame size, but let the existing
                    // MMU use large leaves for its body and4KiB for its tail.
                    // Fragmented RAM may still admit the original small pages.
                    let alignment = if bytes >= 2 << 20 { 2 << 20 } else { 4096 };
                    match RamBuffer::allocate(4, bytes, alignment) {
                        Err(crate::resources::Error::NoSpace) if alignment > 4096 => {
                            RamBuffer::allocate(4, bytes, 4096)
                        }
                        result => result,
                    }
                }
            }
            .map_err(|e| match e {
                crate::resources::Error::Capacity | crate::resources::Error::NoSpace => {
                    Error::Capacity
                }
                _ => Error::Engine,
            })?;
            self.mapping.id = Some(b.object());
            self.buffer = Some(b);
        }
        Ok(())
    }
    #[cfg(feature = "kernel")]
    unsafe fn mapped(&mut self, space: &mut Space<'_>) -> Result<bool> {
        self.backed()?;
        self.mapping.id = Some(self.buffer.as_ref().unwrap().object());
        if self.mapping.mapped.is_some() {
            return Ok(true);
        }
        if self.mapping.pending.is_none() {
            if self.mapping.reservation.is_none() {
                let buffer = self.buffer.as_ref().unwrap();
                let alignment = if self.frame.bytes >= 2 << 20
                    && buffer.physical().address & ((2 << 20) - 1) == 0
                {
                    2 << 20
                } else {
                    4096
                };
                self.mapping.reservation = Some(
                    space
                        .reserve_object(buffer.object(), alignment)
                        .map_err(|error| Self::admission_error(error, space.domain().is_ok()))?,
                );
            }
            let r = self.mapping.reservation.take().unwrap();
            match space.map(self.buffer.as_ref().unwrap().object(), r) {
                Ok(p) => self.mapping.pending = Some(p),
                Err((error, r)) => {
                    crate::image::activation::retirement::refusal(
                        c"prefix_map",
                        error,
                        Some(self.buffer.as_ref().unwrap().object()),
                        self.frame.bytes,
                    );
                    self.mapping.reservation = Some(r);
                    return Err(Self::admission_error(error, space.domain().is_ok()));
                }
            }
        }
        let p = self.mapping.pending.take().unwrap();
        match p.finish(space) {
            Ok(m) => {
                self.mapping.mapped = Some(m);
                Ok(true)
            }
            Err((memory::Error::Busy, p)) => {
                self.mapping.pending = Some(p);
                Ok(false)
            }
            Err((error, p)) => {
                crate::image::activation::retirement::refusal(
                    c"prefix_map_finish",
                    error,
                    Some(self.buffer.as_ref().unwrap().object()),
                    self.frame.bytes,
                );
                self.mapping.pending = Some(p);
                Err(Error::Engine)
            }
        }
    }
}
/// The VRAM shadows of saves committed and not yet in RAM: `SHADOWS`
/// slots of one size in one object, mapped once, so a save's commit maps
/// nothing on the Request's path.
#[cfg(feature = "kernel")]
const SHADOWS: usize = 8;
#[cfg(feature = "kernel")]
struct Shadows {
    mapping: Allocation,
    last: Option<Retirement>,
    slot: u64,
    used: [bool; SHADOWS],
}
#[cfg(feature = "kernel")]
impl Shadows {
    /// A free slot of at least `bytes`: `Ok(Some(slot))` once the ring is
    /// mapped and a slot is free, `Ok(None)` while it maps or every slot is
    /// in use. A ring too small retires once no slot is in use, and is
    /// `Capacity` while one is (or when VRAM refuses): that save then copies
    /// to RAM directly.
    unsafe fn take(
        ring: &mut Option<Box<Shadows>>,
        space: &mut Space<'_>,
        serial: &mut u64,
        bytes: u64,
    ) -> Result<Option<usize>> {
        let bytes = bytes.checked_add((2 << 20) - 1).ok_or(Error::Capacity)? & !((2 << 20) - 1);
        if let Some(shadows) = ring.as_mut() {
            if shadows.slot >= bytes {
                if shadows.mapping.mapped.is_none()
                    && !Frame::auxiliary_admission(
                        shadows.mapping.map_step(space),
                        space.domain().is_ok(),
                    )?
                {
                    return Ok(None);
                }
                let Some(slot) = shadows.used.iter().position(|used| !used) else {
                    return Ok(None);
                };
                shadows.used[slot] = true;
                return Ok(Some(slot));
            }
            if shadows.used.iter().any(|used| *used) {
                return Err(Error::Capacity);
            }
            if !Self::retire(ring, space, serial)? {
                return Ok(None);
            }
        }
        let total = bytes.checked_mul(SHADOWS as u64).ok_or(Error::Capacity)?;
        let id = space
            .allocate(memory::Kind::Tensor, Tier::Vram, total, 2 << 20)
            .map_err(|_| Error::Capacity)?;
        let reservation = match space.reserve_object(id, 2 << 20) {
            Ok(reservation) => reservation,
            Err(_) => {
                space.free(id).map_err(|_| Error::Engine)?;
                return Err(Error::Capacity);
            }
        };
        let mut shadows = Box::new(Shadows {
            mapping: Allocation::new(),
            last: None,
            slot: bytes,
            used: [false; SHADOWS],
        });
        shadows.mapping.id = Some(id);
        shadows.mapping.reservation = Some(reservation);
        *ring = Some(shadows);
        Ok(None)
    }
    fn mapping(&self) -> Result<&'static Mapping> {
        unsafe {
            Ok(&*(self.mapping.mapped.as_ref().ok_or(Error::State)?.mapping() as *const Mapping))
        }
    }
    /// Where slot `slot` starts in the ring.
    fn at(&self, slot: usize) -> u64 {
        self.slot * slot as u64
    }
    fn release(&mut self, slot: usize) {
        if let Some(used) = self.used.get_mut(slot) {
            *used = false;
        }
    }
    /// Unmap and free the ring once no slot is in use; true once gone.
    unsafe fn retire(
        ring: &mut Option<Box<Shadows>>,
        space: &mut Space<'_>,
        serial: &mut u64,
    ) -> Result<bool> {
        let Some(shadows) = ring.as_mut() else {
            return Ok(true);
        };
        if shadows.used.iter().any(|used| *used) {
            return Err(Error::State);
        }
        if shadows.mapping.mapped.is_some() {
            *serial = serial.checked_add(1).ok_or(Error::Capacity)?;
        }
        if !shadows.mapping.retire(space, serial, &mut shadows.last)? {
            return Ok(false);
        }
        *ring = None;
        Ok(true)
    }
}
/// A Store's own command storage for the saves it commits into shadows,
/// mapped once, so a save's copy needs no RAM frame mapped first.
#[cfg(feature = "kernel")]
struct Arena {
    buffer: Option<RamBuffer>,
    mapping: Allocation,
    last: Option<Retirement>,
}
#[cfg(feature = "kernel")]
impl Arena {
    /// Where a frame's copies start here, after its command words.
    fn copies(frame: &crate::memory::state::abi::FrameLayout) -> u64 {
        (u64::from(frame.command_capacity) * 4 + 15) & !15
    }
    /// Where its release word lies, after its copies.
    fn release(frame: &crate::memory::state::abi::FrameLayout) -> u64 {
        Self::copies(frame) + u64::from(frame.copy_capacity) * size_of::<DmaCopy>() as u64
    }
    /// Mapped and holding `frame`'s commands: `Ok(true)`. A smaller arena
    /// retires first; `Capacity` when RAM or the VA refuses a new one.
    unsafe fn ready(
        slot: &mut Option<Box<Arena>>,
        space: &mut Space<'_>,
        serial: &mut u64,
        frame: &crate::memory::state::abi::FrameLayout,
    ) -> Result<bool> {
        let bytes = Self::release(frame) + 16;
        if let Some(arena) = slot.as_mut() {
            if arena
                .buffer
                .as_ref()
                .is_some_and(|b| b.physical().bytes >= bytes)
            {
                if arena.mapping.mapped.is_some() {
                    return Ok(true);
                }
                return Frame::auxiliary_admission(
                    arena.mapping.map_step(space),
                    space.domain().is_ok(),
                );
            }
            if arena.mapping.mapped.is_some() {
                *serial = serial.checked_add(1).ok_or(Error::Capacity)?;
            }
            if !arena.mapping.retire(space, serial, &mut arena.last)? {
                return Ok(false);
            }
            if let Some(buffer) = arena.buffer.take() {
                if let Err((_, buffer)) = buffer.retire() {
                    arena.buffer = Some(buffer);
                    return Err(Error::Engine);
                }
            }
            *slot = None;
        }
        let buffer = RamBuffer::allocate(4, (bytes.max(64 << 10) + 4095) & !4095, 4096)
            .map_err(|_| Error::Capacity)?;
        let reservation = match space.reserve_object(buffer.object(), 4096) {
            Ok(reservation) => reservation,
            Err(_) => {
                if buffer.retire().is_err() {
                    return Err(Error::Engine);
                }
                return Err(Error::Capacity);
            }
        };
        let mut arena = Box::new(Arena {
            buffer: None,
            mapping: Allocation::new(),
            last: None,
        });
        arena.mapping.id = Some(buffer.object());
        arena.mapping.reservation = Some(reservation);
        arena.buffer = Some(buffer);
        *slot = Some(arena);
        Ok(false)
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
    started: u64,
    mapped: u64,
    copied: u64,
    device_ns: u64,
    lease: Option<index::PrefixLease>,
    transfer: Option<Transfer>,
    step: Option<Step<'static, 1>>,
    completion: Option<Completion>,
    /// The save commits into its frame's VRAM shadow; `committed` once that
    /// fenced, with the Version it froze; `answered` once the Engine heard.
    shadowed: bool,
    committed: bool,
    answered: bool,
    current: Option<memory::Version>,
    /// Its slot in the Store's shadows.
    ring: usize,
    /// The copy engine moving the shadow to RAM, and its channel's identity.
    #[cfg(feature = "kernel")]
    mover: Option<crate::gpu::device::mover::Mover<'static, 'static>>,
    #[cfg(feature = "kernel")]
    lent: Option<(u32, u32, Option<crate::gpu::bootstrap::topology::Compute>)>,
}
impl Pending {
    fn cancel(&mut self) {
        self.cancelled = true;
        if let Some(step) = self.step.as_mut() {
            step.cancel();
        }
    }

    unsafe fn release_prefix(&mut self) -> Result<()> {
        self.lease
            .as_mut()
            .ok_or(Error::State)?
            .release_after_fence()
            .map_err(|_| Error::Engine)?;
        self.lease = None;
        Ok(())
    }

    #[cfg(any(feature = "kernel", test))]
    unsafe fn withdraw_copy<const O: usize, const R: usize>(
        &mut self,
        frame: &mut Frame,
        memory: &mut memory::ObjectMemory<O, R>,
    ) -> Result<()> {
        let Some(Err(drained)) = self.step.as_ref().and_then(|step| step.retirement()) else {
            return Err(Error::State);
        };
        let transfer = self.transfer.take().ok_or(Error::State)?;
        match transfer.withdraw(memory, &drained) {
            Ok(Some(snapshot)) => {
                frame.snapshot = Some(snapshot);
                self.finish_restore(frame, Ok(()), 0)?;
            }
            Ok(None) => {
                index::finish_save(frame.entry(), false).map_err(|_| Error::Engine)?;
                frame.valid = false;
                frame.planned = false;
                self.done = true;
            }
            Err((_, transfer)) => {
                self.transfer = Some(transfer);
                return Err(Error::State);
            }
        }
        self.step = None;
        Ok(())
    }

    #[cfg(any(feature = "kernel", test))]
    unsafe fn finish_restore(
        &mut self,
        frame: &mut Frame,
        adoption: Result<()>,
        busy_ns: u64,
    ) -> Result<bool> {
        // A fenced copy no longer borrows the snapshot even if adoption of
        // its Version failed. Report that failure after retiring the mapping.
        self.release_prefix()?;
        if !frame.valid && !frame.entry.cache.is_null() {
            index::remove(frame.entry()).map_err(|_| Error::State)?;
        }
        self.restore_error = adoption.err();
        self.copied = clock();
        self.device_ns = busy_ns;
        self.done = true;
        Ok(true)
    }
}
/// The copy engine a committed checkpoint's shadow moves to RAM on: one
/// copy channel the activation owner lends each Store in turn. `Absent`
/// when the GPU gave the owner none: a save then copies to RAM on the
/// model's own channel.
#[cfg(feature = "kernel")]
pub(crate) enum CopyEngine {
    Absent,
    Free(crate::gpu::device::channels::Taken<'static>),
    Lent,
}
/// This handle moves; its live radix headers and Entry/node/key storage never
/// do. Image lends its original Space and mappings once per owner pass.
pub(crate) struct Store {
    owner: ObjectId,
    image: u64,
    identity: Option<Identity>,
    enabled: bool,
    limit: u64,
    /// What its Instance's RAM share leaves this Store (`share`).
    share: u64,
    disk_limit: u64,
    // A radix Entry retains its Cache's stable address.
    scopes: Vec<Box<index::Cache>>,
    frames: Vec<Box<Frame>>,
    pending: Option<Pending>,
    /// Saves committed into their shadows, moving to RAM in order.
    draining: Vec<Pending>,
    /// The copy engine's flight records while this Store holds it.
    #[cfg(feature = "kernel")]
    flights: Option<RamBuffer>,
    /// Command storage for shadowed saves.
    #[cfg(feature = "kernel")]
    arena: Option<Box<Arena>>,
    /// The VRAM shadows saves commit into.
    #[cfg(feature = "kernel")]
    shadows: Option<Box<Shadows>>,
    moving: Option<movement::Moving>,
    #[cfg(feature = "kernel")]
    cache: Option<Medium<crate::disk::virtio_blk::ModelDisk>>,
    #[cfg(feature = "kernel")]
    detaching: Option<ObjectId>,
}
impl Store {
    /// Construct metadata only; Image enables it after the real binding.
    pub const fn new() -> Self {
        Self {
            owner: ObjectId {
                namespace: 0,
                slot: 0,
                generation: 0,
            },
            image: 0,
            identity: None,
            enabled: false,
            limit: 0,
            share: u64::MAX,
            disk_limit: 0,
            scopes: Vec::new(),
            frames: Vec::new(),
            pending: None,
            draining: Vec::new(),
            moving: None,
            #[cfg(feature = "kernel")]
            cache: None,
            #[cfg(feature = "kernel")]
            detaching: None,
            #[cfg(feature = "kernel")]
            flights: None,
            #[cfg(feature = "kernel")]
            arena: None,
            #[cfg(feature = "kernel")]
            shadows: None,
        }
    }
    fn disk_busy(&self) -> bool {
        if self.moving.is_some() {
            return true;
        }
        #[cfg(feature = "kernel")]
        if self.detaching.is_some() {
            return true;
        }
        false
    }
    /// Whether Image installed this logical Instance owner.
    pub fn enabled(&self) -> bool {
        self.enabled
    }
    /// No accepted prefix transfer, disk move or reader handoff owns this
    /// Instance. Pressure must not detach its model while these still drain.
    pub(crate) fn is_idle(&self) -> bool {
        self.pending.is_none() && self.draining.is_empty() && !self.disk_busy()
    }
    /// `is_idle`'s three parts: a pending transfer, how many readers still
    /// drain, and a disk move or reader detach, for the owner's receipts.
    pub(crate) fn wait_state(&self) -> (bool, usize, bool) {
        (
            self.pending.is_some(),
            self.draining.len(),
            self.disk_busy(),
        )
    }
    /// Bind the original logical owner, retained across physical reactivation.
    pub fn enable(&mut self, owner: ObjectId, image: u64, identity: Identity) -> Result<()> {
        if self.enabled && self.owner != owner {
            return Err(Error::Stale);
        }
        self.owner = owner;
        self.image = image;
        self.identity = Some(identity);
        self.enabled = true;
        Ok(())
    }
    /// Update total provider headroom after active Request charges.
    pub fn budget(&mut self, bytes: u64) {
        self.limit = bytes;
        self.set_capacity();
    }
    /// The RAM its Instance's RAM share leaves this Store, written each
    /// pass from the one ledger (`ObjectMemory::cache_room` plus the RAM
    /// the Store holds): a save is admitted only within it, never from all
    /// free RAM (`admits`), and `shed` gives back what a smaller share no
    /// longer covers. The radix's own capacity stays the Instance's
    /// headroom (`budget`): a save admitted under a larger share must still
    /// enter the radix at its commit. rq1-count-2's 8B lost its Store, and
    /// with it its placement, when a share that fell to 0 under a pending
    /// save refused that save's radix entry (`ROLE_IMAGE
    /// prefix_service_failed`, code 2).
    pub fn share(&mut self, bytes: u64) {
        self.share = bytes;
    }
    /// The RAM a save may bring the Store to: its Instance's headroom
    /// (`budget`) within its RAM share (`share`).
    fn ram_capacity(&self) -> u64 {
        self.limit.min(self.share)
    }
    /// Whether a save of `estimate` more bytes stays within that capacity.
    fn admits(&self, estimate: u64) -> bool {
        self.bytes()
            .checked_add(estimate)
            .is_some_and(|bytes| bytes <= self.ram_capacity())
    }
    fn set_capacity(&mut self) {
        let bytes = self.limit;
        for cache in &mut self.scopes {
            cache.capacity[Tier::Ram as usize] = bytes;
        }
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
        if !self.enabled || self.disk_busy() {
            return Ok(0);
        }
        let mut held = self.ram_bytes();
        let mut freed = 0u64;
        while held > target {
            let busy = |slot: usize| {
                self.pending.as_ref().is_some_and(|p| p.slot == slot)
                    || self.draining.iter().any(|d| d.slot == slot)
            };
            let Some(slot) = self
                .frames
                .iter()
                .enumerate()
                .filter(|(slot, f)| {
                    f.valid
                        && f.buffer.is_some()
                        && !f.entry.cache.is_null()
                        && f.entry.readers == 0
                        && f.entry.backing.tier == Tier::Ram as u32
                        && f.refs.is_empty()
                        && !f.mapping_retained()
                        && !busy(*slot)
                })
                .min_by_key(|(_, f)| f.entry.last_used)
                .map(|(slot, _)| slot)
            else {
                break;
            };
            let f = &mut self.frames[slot];
            // SAFETY: the one owner; the entry is idle, so no lease, save or
            // Move borrows it or its backing.
            unsafe {
                index::invalidate_entry(f.entry()).map_err(|_| Error::State)?;
                index::remove(f.entry()).map_err(|_| Error::State)?;
            }
            f.valid = false;
            let buffer = f.buffer.take().ok_or(Error::State)?;
            let bytes = buffer.physical().bytes;
            // SAFETY: no reader, transfer or GPU view of this frame remains.
            if let Err((_, buffer)) = unsafe { buffer.retire() } {
                f.buffer = Some(buffer);
                return Err(Error::Engine);
            }
            f.snapshot = None;
            f.planned = false;
            held = held.saturating_sub(bytes);
            freed = freed.saturating_add(bytes);
        }
        Ok(freed)
    }
    fn state_validity(&self, scope: u64) -> Result<index::StateValidity> {
        let id = self.identity.ok_or(Error::State)?;
        Ok(index::StateValidity {
            image: self.image,
            model_generation: u64::from(self.owner.generation),
            storage_owner: u64::from(self.owner.slot) + 1,
            storage_generation: u64::from(self.owner.generation),
            layout: id.layout,
            tokenizer: self.image,
            adapter: id.adapter,
            scope,
        })
    }
    fn scope(&mut self, scope: u64) -> Result<usize> {
        let validity = self.state_validity(scope)?;
        if let Some(i) = self.scopes.iter().position(|cache| cache.identity == validity) {
            return Ok(i);
        }
        self.scopes.try_reserve(1).map_err(|_| Error::Capacity)?;
        let mut cache: Box<index::Cache> = Box::new(unsafe { core::mem::zeroed() });
        let mut capacity = [0; crate::memory::TIERS];
        capacity[Tier::Ram as usize] = self.limit;
        capacity[Tier::Disk as usize] = self.disk_limit;
        unsafe { index::initialize(&mut *cache, &mut [], validity, capacity) }
            .map_err(|_| Error::Capacity)?;
        self.scopes.push(cache);
        Ok(self.scopes.len() - 1)
    }
    /// The retained token prefix a save keeps and its layout. A model that can project
    /// an earlier prefix (an attention cache) keeps the prompt's last token but
    /// one, so an identical prompt reuses all but that token. A model whose
    /// state exists only at its consumed position (a GDN recurrence) cannot;
    /// as SGLang's hybrid radix cache does, it keeps the consumed prompt with
    /// the state it holds. A later prompt that extends it reuses it, and an
    /// identical one falls back to a shorter entry, because an entry must
    /// leave a token to compute (`acquire_prefix`). The fallback is taken
    /// once, so a budget-halved length never returns to it.
    fn save_prefix<L>(
        position: u32,
        tokens: usize,
        n: u32,
        consumed: &mut bool,
        mut layout: impl FnMut(u32) -> Result<Option<L>>,
    ) -> Result<Option<(u32, L)>> {
        if let Some(l) = layout(n)? {
            return Ok(Some((n, l)));
        }
        if !*consumed && n < position && position as usize <= tokens {
            *consumed = true;
            if let Some(l) = layout(position)? {
                return Ok(Some((position, l)));
            }
        }
        Ok(None)
    }
    /// Retain a producing Work and choose a model-proved prefix within budget.
    pub fn start_save(
        &mut self,
        native: &Native<'_>,
        work: Work,
        scope: u64,
        ticket: u64,
    ) -> Result<PrefixPublish> {
        if !self.enabled || scope == 0 || self.pending.is_some() || self.disk_busy() {
            self.decision(b"busy_or_disabled", work, 0, 0);
            return Ok(PrefixPublish::Skipped);
        }
        let Some(full) = native.checkpoint_layout(work, StateCopy::Save)? else {
            self.decision(b"no_layout", work, 0, 0);
            return Ok(PrefixPublish::Skipped);
        };
        let prompt = native.prompt(work)?;
        let sequence = native.consumed(work)?;
        let position = u32::try_from(full.version.position).map_err(|_| Error::Capacity)?;
        let mut n = if position as usize > prompt.len() {
            position.min(u32::try_from(sequence.len()).map_err(|_| Error::Capacity)?)
        } else {
            position.min(prompt.len().saturating_sub(1) as u32)
        };
        let mut consumed = false;
        while n != 0 {
            let Some((at, layout)) =
                Self::save_prefix(position, sequence.len(), n, &mut consumed, |n| {
                    native.checkpoint_layout(work, StateCopy::SavePrefix(n))
                })?
            else {
                self.decision(
                    b"no_prefix_layout",
                    work,
                    full.version.position,
                    u64::from(n),
                );
                return Ok(PrefixPublish::Skipped);
            };
            n = at;
            let frame = crate::memory::state::transfer::frame_layout(layout.space)
                .map_err(|_| Error::Invalid)?;
            let estimate = frame.bytes
                + size_of::<Frame>() as u64
                + size_of::<index::Cache>() as u64
                + u64::from(n) * 4
                + u64::from(layout.space.region_capacity)
                    * size_of::<crate::memory::Region>() as u64
                + layout.schema_bytes as u64;
            if self.admits(estimate) {
                let scope = self.scope(scope)?;
                let c = &mut *self.scopes[scope];
                if unsafe { index::contains(c, &sequence[..n as usize]) } {
                    return Ok(PrefixPublish::Skipped);
                }
                self.frames.try_reserve(1).map_err(|_| Error::Capacity)?;
                self.draining.try_reserve(1).map_err(|_| Error::Capacity)?;
                let mut key = Vec::new();
                key.try_reserve_exact(n as usize)
                    .map_err(|_| Error::Capacity)?;
                key.extend_from_slice(&sequence[..n as usize]);
                let mut regions = Vec::new();
                regions
                    .try_reserve_exact(layout.space.region_capacity as usize)
                    .map_err(|_| Error::Capacity)?;
                regions.resize(
                    layout.space.region_capacity as usize,
                    crate::memory::Region::default(),
                );
                let mut schema = Vec::new();
                schema
                    .try_reserve_exact(layout.schema_bytes)
                    .map_err(|_| Error::Capacity)?;
                schema.resize(layout.schema_bytes, 0);
                // Nodes/Entry are fresh raw metadata in the original heap. The
                // Box keeps every intrusive pointer stable across Vec growth.
                let f = Box::new(Frame {
                    scope,
                    key,
                    entry: unsafe { core::mem::zeroed() },
                    nodes: unsafe { core::mem::zeroed() },
                    registered: false,
                    layout,
                    frame,
                    buffer: None,
                    #[cfg(feature = "kernel")]
                    mapping: Allocation::new(),
                    #[cfg(feature = "kernel")]
                    last: None,
                    #[cfg(feature = "kernel")]
                    movement: None,
                    regions,
                    schema,
                    refs: Vec::new(),
                    snapshot: None,
                    valid: false,
                    planned: true,
                });
                let slot = self.frames.len();
                self.frames.push(f);
                self.pending = Some(Pending {
                    kind: Kind::Save,
                    slot,
                    work,
                    ticket,
                    cancelled: false,
                    done: false,
                    restore_error: None,
                    published: false,
                    source: Tier::Ram,
                    started: clock(),
                    mapped: 0,
                    copied: 0,
                    device_ns: 0,
                    lease: None,
                    transfer: None,
                    step: None,
                    completion: None,
                    shadowed: false,
                    ring: 0,
                    committed: false,
                    answered: false,
                    current: None,
                    #[cfg(feature = "kernel")]
                    mover: None,
                    #[cfg(feature = "kernel")]
                    lent: None,
                });
                return Ok(PrefixPublish::Pending(ticket));
            }
            self.decision(b"host_budget", work, full.version.position, estimate);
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
        if !self.enabled || scope == 0 || self.pending.is_some() || self.disk_busy() {
            return Ok(PrefixRestore::Miss);
        }
        let validity = self.state_validity(scope)?;
        let Some(cache) = self.scopes.iter_mut().find(|cache| cache.identity == validity) else {
            return Ok(PrefixRestore::Miss);
        };
        let Some(mut lease) =
            (unsafe { index::acquire_prefix(&mut **cache, prompt, validity) })
                .map_err(|_| Error::Engine)?
        else {
            return Ok(PrefixRestore::Miss);
        };
        let Some(slot) = self
            .frames
            .iter_mut()
            .position(|f| f.entry() == lease.entry && f.valid && f.snapshot.is_some())
        else {
            unsafe { lease.release_after_fence() }.map_err(|_| Error::Engine)?;
            return Ok(PrefixRestore::Miss);
        };
        // A shadow save publishes its Snapshot before retiring the RAM
        // frame's temporary GPU view. That save still owns this frame's
        // mapping and command storage. A restore cannot prepare into them
        // while the older save unmaps; use the ordinary optional miss until
        // the draining record leaves, without accepting a restore ticket.
        if self.draining.iter().any(|save| save.slot == slot) {
            unsafe { lease.release_after_fence() }.map_err(|_| Error::Engine)?;
            return Ok(PrefixRestore::Miss);
        }
        let source = if self.frames[slot].entry.backing.tier == Tier::Disk as u32 {
            Tier::Disk
        } else {
            Tier::Ram
        };
        self.pending = Some(Pending {
            kind: Kind::Restore,
            slot,
            work,
            ticket,
            cancelled: false,
            done: false,
            restore_error: None,
            published: false,
            source,
            started: clock(),
            mapped: 0,
            copied: 0,
            device_ns: 0,
            lease: Some(lease),
            transfer: None,
            step: None,
            completion: None,
            shadowed: false,
            ring: 0,
            committed: false,
            answered: false,
            current: None,
            #[cfg(feature = "kernel")]
            mover: None,
            #[cfg(feature = "kernel")]
            lent: None,
        });
        Ok(PrefixRestore::Pending(ticket))
    }
    /// Request cancellation without retiring accepted copy/mapping readers.
    pub fn cancel(&mut self, ticket: u64) -> Result<()> {
        let op = self
            .draining
            .iter_mut()
            .find(|op| op.ticket == ticket)
            .or_else(|| self.pending.as_mut().filter(|op| op.ticket == ticket))
            .ok_or(Error::Stale)?;
        op.cancel();
        if op.done && op.kind == Kind::Save && op.published {
            let f = &mut self.frames[op.slot];
            f.valid = false;
            op.published = false;
            unsafe {
                if !f.entry.cache.is_null() {
                    index::invalidate_entry(f.entry()).map_err(|_| Error::State)?;
                    if f.entry.readers == 0 {
                        index::remove(f.entry()).map_err(|_| Error::State)?;
                    }
                }
            }
        }
        Ok(())
    }
    /// Consume only this transfer ticket after all original fences drain.
    pub fn poll_save(&mut self, ticket: u64) -> Result<PrefixPublish> {
        // A save committed into its VRAM shadow is answered: the Request may
        // go on while the copy engine moves the shadow to RAM.
        if let Some(op) = self
            .draining
            .iter_mut()
            .find(|p| p.ticket == ticket && p.kind == Kind::Save && !p.answered)
        {
            op.answered = true;
            return Ok(if op.cancelled {
                PrefixPublish::Skipped
            } else {
                PrefixPublish::Published
            });
        }
        let op = self
            .pending
            .as_ref()
            .filter(|p| p.ticket == ticket && p.kind == Kind::Save)
            .ok_or(Error::Stale)?;
        if !op.done || self.frames[op.slot].mapping_retained() {
            return Ok(PrefixPublish::Pending(ticket));
        }
        if op.published {
            Self::record_timing(op);
        }
        let result = if op.published {
            PrefixPublish::Published
        } else {
            PrefixPublish::Skipped
        };
        self.pending = None;
        Ok(result)
    }
    /// A hit requires the copied bytes and canonical private Version.
    pub fn poll_restore(&mut self, ticket: u64) -> Result<PrefixRestore> {
        let op = self
            .pending
            .as_ref()
            .filter(|p| p.ticket == ticket && p.kind == Kind::Restore)
            .ok_or(Error::Stale)?;
        if !op.done || self.frames[op.slot].mapping_retained() {
            return Ok(PrefixRestore::Pending(ticket));
        }
        if let Some(error) = op.restore_error {
            self.pending = None;
            return Err(error);
        }
        if !op.cancelled {
            Self::record_timing(op);
        }
        let result = if op.cancelled {
            PrefixRestore::Miss
        } else {
            PrefixRestore::Restored(PrefixReceipt {
                consumed: self.frames[op.slot]
                    .snapshot
                    .as_ref()
                    .ok_or(Error::State)?
                    .version()
                    .position as u32,
                source: op.source,
            })
        };
        self.pending = None;
        Ok(result)
    }
    /// Hide future lookup; existing immutable readers keep their leases.
    pub fn invalidate(&mut self) -> Result<()> {
        if self.disk_busy() {
            return Err(Error::State);
        }
        let pending = self.pending.as_mut().filter(|p| !p.done).map(|p| {
            if p.kind == Kind::Save {
                p.cancel();
            }
            p.slot
        });
        for save in &mut self.draining {
            save.cancel();
        }
        for (index, f) in self.frames.iter_mut().enumerate() {
            f.valid = false;
            if !f.entry.cache.is_null() {
                if (Some(index) != pending
                    || self
                        .pending
                        .as_ref()
                        .is_some_and(|p| p.kind == Kind::Restore))
                    && !self.draining.iter().any(|d| d.slot == index)
                {
                    unsafe {
                        index::invalidate_entry(f.entry()).map_err(|_| Error::State)?;
                    }
                    if f.entry.readers == 0 {
                        unsafe { index::remove(f.entry()) }.map_err(|_| Error::State)?;
                    }
                }
            }
        }
        Ok(())
    }
    /// One service turn, from the existing Image owner and original Space.
    /// # Safety
    /// The single owner excludes all other Store/Native accesses. Mapping,
    /// command/region and key storage remain immovable until all accepted users
    /// drain; old compiler mappings cannot retire while a transfer is pending.
    #[cfg(feature = "kernel")]
    pub unsafe fn poll<'a>(
        &mut self,
        space: &mut Space<'_>,
        native: Option<&mut Native<'a>>,
        live: &'static [&'static Mapping],
        serial: &mut u64,
        retired: bool,
        copy: &mut CopyEngine,
    ) -> Result<bool> {
        // The same owner services its bound disk before any CPU alias or
        // model RESTORE can touch a relocated frame.
        let disk = self
            .service_cache(space, serial, retired)
            .map_err(|error| self.service_error(b"cache", error))?;
        if disk.blocked {
            return Ok(disk.progress);
        }
        if self.disk_busy() {
            return Ok(false);
        }
        if retired {
            self.invalidate()?;
        }
        let drained = self
            .drain(space, serial, copy)
            .map_err(|error| self.service_error(b"drain", error))?;
        if let Some(mut op) = self.pending.take() {
            let result = if op.done {
                let frame = &mut self.frames[op.slot];
                if frame.mapping_retained() {
                    frame.retire_mapping(space, serial).map(|_| true)
                } else {
                    Ok(false)
                }
            } else if let Some(native) = native {
                self.advance(
                    &mut op,
                    space,
                    native,
                    live,
                    serial,
                    !matches!(copy, CopyEngine::Absent),
                )
            } else {
                Ok(false)
            };
            if op.committed && !op.done {
                self.draining.push(op);
            } else {
                self.pending = Some(op);
            }
            return result
                .map(|progress| progress || disk.progress || drained)
                .map_err(|error| self.service_error(b"pending", error));
        }
        for f in &mut self.frames {
            if f.valid || !f.entry.cache.is_null() {
                continue;
            }
            if f.mapping.pending.is_some() {
                let p = f.mapping.pending.take().unwrap();
                match p.finish(space) {
                    Ok(m) => f.mapping.mapped = Some(m),
                    Err((memory::Error::Busy, p)) => {
                        f.mapping.pending = Some(p);
                        return Ok(false);
                    }
                    Err((_, p)) => {
                        f.mapping.pending = Some(p);
                        return Err(Error::Engine);
                    }
                }
            }
            if f.mapping_retained() && !f.retire_mapping(space, serial)? {
                return Ok(false);
            }
            if let Some(buffer) = f.buffer.take() {
                if let Err((e, b)) = buffer.retire() {
                    f.buffer = Some(b);
                    let _ = e;
                    return Err(Error::Engine);
                }
            } else if let Some(snapshot) = f.snapshot.as_ref() {
                // A disk frame has no RamBuffer. Retire its same Object after
                // the original radix/mapping/reader owners have all drained.
                objects::with_memory(|m| m.free(snapshot.object())).map_err(|_| Error::Engine)?;
            }
            f.planned = false;
            f.snapshot = None;
        }
        if retired {
            if !self.draining.is_empty() {
                return Ok(true);
            }
            if !Shadows::retire(&mut self.shadows, space, serial)? {
                return Ok(true);
            }
            if let Some(arena) = self.arena.as_mut() {
                if arena.mapping.mapped.is_some() {
                    *serial = serial.checked_add(1).ok_or(Error::Capacity)?;
                }
                if !arena.mapping.retire(space, serial, &mut arena.last)? {
                    return Ok(true);
                }
                if let Some(buffer) = arena.buffer.take() {
                    if let Err((_, buffer)) = buffer.retire() {
                        arena.buffer = Some(buffer);
                        return Err(Error::Engine);
                    }
                }
                self.arena = None;
            }
            self.scopes.clear();
            self.frames.clear();
            self.enabled = false;
        }
        Ok(disk.progress || drained)
    }
    /// A declined optional snapshot grants no published SAVE or restored state.
    /// Only an unposted mapping can use the ordinary cache Skipped/Miss path;
    /// a pending map/copy remains retained for the existing failure handling.
    #[cfg(feature = "kernel")]
    fn mapping_admission(f: &mut Frame, op: &mut Pending, result: Result<bool>) -> Result<bool> {
        match result {
            Err(Error::Capacity)
                if f.mapping.pending.is_none()
                    && f.mapping.mapped.is_none()
                    && op.step.is_none()
                    && op.transfer.is_none()
                    && op.completion.is_none() =>
            {
                if op.kind == Kind::Restore {
                    unsafe { op.release_prefix() }?;
                    op.cancelled = true;
                }
                f.planned = false;
                op.done = true;
                Ok(false)
            }
            other => other,
        }
    }
    #[cfg(feature = "kernel")]
    unsafe fn advance<'a>(
        &mut self,
        op: &mut Pending,
        space: &mut Space<'_>,
        native: &mut Native<'a>,
        live: &'static [&'static Mapping],
        serial: &mut u64,
        shadow: bool,
    ) -> Result<bool> {
        let charged = self.bytes();
        let f = &mut *self.frames[op.slot];
        if op.step.is_none() {
            if !native.is_idle() {
                return Ok(false);
            }
            if op.cancelled {
                if op.kind == Kind::Restore {
                    op.release_prefix()?;
                }
                f.planned = false;
                op.done = true;
                return Ok(true);
            }
            let more = live
                .len()
                .saturating_add(2)
                .saturating_sub(f.refs.capacity());
            let can_reserve = charged
                .checked_add((more * size_of::<&Mapping>()) as u64)
                .is_some_and(|n| n <= self.limit);
            if !can_reserve || f.refs.try_reserve_exact(live.len() + 2).is_err() {
                if op.kind == Kind::Restore {
                    op.release_prefix()?;
                    op.cancelled = true;
                } else {
                    f.planned = false;
                }
                op.done = true;
                return Ok(true);
            }
            // With a copy engine, a save commits into a VRAM shadow on the
            // model's channel at device bandwidth, its commands in this
            // Store's own mapped arena, and answers there; the copy engine
            // moves the shadow to RAM beside the model's next Step, the RAM
            // frame mapped then (`drain`).
            op.shadowed = false;
            if shadow
                && op.kind == Kind::Save
                && f.mapping.pending.is_none()
                && f.mapping.mapped.is_none()
            {
                let backing = f.backed().map(|()| true);
                if !Self::mapping_admission(f, op, backing)? {
                    return Ok(op.done);
                }
                match Arena::ready(&mut self.arena, space, serial, &f.frame) {
                    Ok(true) => match Shadows::take(
                        &mut self.shadows,
                        space,
                        serial,
                        f.layout.space.payload_bytes,
                    ) {
                        Ok(Some(ring)) => {
                            op.shadowed = true;
                            op.ring = ring;
                        }
                        Ok(None) => return Ok(false),
                        Err(Error::Capacity) => {}
                        Err(error) => return Err(error),
                    },
                    Ok(false) => return Ok(false),
                    Err(Error::Capacity) => {}
                    Err(error) => return Err(error),
                }
            }
            if !op.shadowed {
                let mapping = f.mapped(space);
                if !Self::mapping_admission(f, op, mapping)? {
                    return Ok(op.done);
                }
            }
            let mut installed = false;
            let prepared = (|| {
                op.mapped = clock();
                let copy = match op.kind {
                    Kind::Save => StateCopy::SavePrefix(f.layout.version.position as u32),
                    Kind::Restore => {
                        StateCopy::Restore(f.snapshot.as_ref().ok_or(Error::State)?.version())
                    }
                };
                let actual = native.checkpoint(op.work, copy, &mut f.schema, &mut f.regions)?;
                if actual.version != f.layout.version
                    || actual.space != f.layout.space
                    || op.kind == Kind::Save && actual.frozen != f.layout.frozen
                {
                    return Err(Error::Stale);
                }
                let map: Option<&'static Mapping> = f
                    .mapping
                    .mapped
                    .as_ref()
                    .map(|m| &*(m.mapping() as *const Mapping));
                let object = f.buffer.as_ref().unwrap().object();
                let cpu = f.buffer.as_ref().unwrap().pointer();
                let ticket = Ticket {
                    step: op.ticket,
                    op: 0,
                };
                // Where this copy's commands, copies and release word live: the
                // Store's arena for a shadowed save, the RAM frame otherwise.
                let (cmd_map, cmd_cpu, commands_at, copies_at, release_at): (
                    &'static Mapping,
                    *mut u8,
                    u64,
                    u64,
                    u64,
                ) = if op.shadowed {
                    let arena = self.arena.as_ref().ok_or(Error::State)?;
                    (
                        &*(arena.mapping.mapped.as_ref().ok_or(Error::State)?.mapping()
                            as *const Mapping),
                        arena.buffer.as_ref().ok_or(Error::State)?.pointer(),
                        0,
                        Arena::copies(&f.frame),
                        Arena::release(&f.frame),
                    )
                } else {
                    (
                        map.ok_or(Error::State)?,
                        cpu,
                        f.frame.commands,
                        f.frame.copies,
                        f.frame.release,
                    )
                };
                let payload = if op.shadowed {
                    let shadows = self.shadows.as_ref().ok_or(Error::State)?;
                    MappedRange::new(
                        shadows.mapping()?,
                        shadows.at(op.ring),
                        f.layout.space.payload_bytes,
                    )
                } else {
                    MappedRange::new(
                        map.ok_or(Error::State)?,
                        f.frame.payload,
                        f.layout.space.payload_bytes,
                    )
                }
                .map_err(|_| Error::Invalid)?;
                let release = MappedRange::new(cmd_map, release_at, 4).map_err(|_| Error::Invalid)?;
                let plan = CopyPlan::new(
                    &f.regions,
                    live,
                    payload,
                    if op.kind == Kind::Save {
                        Direction::Save
                    } else {
                        Direction::Restore
                    },
                )
                .map_err(|_| Error::Invalid)?;
                let copies = slice::from_raw_parts_mut(
                    cmd_cpu.add(copies_at as usize).cast::<DmaCopy>(),
                    f.frame.copy_capacity as usize,
                );
                let commands = slice::from_raw_parts_mut(
                    cmd_cpu.add(commands_at as usize).cast::<u32>(),
                    f.frame.command_capacity as usize,
                );
                let words = plan
                    .encode(copies, commands, release, 1)
                    .map_err(|_| Error::Invalid)?;
                let signal: &'static UnsafeCell<u32> = &*cmd_cpu.add(release_at as usize).cast();
                ptr::write_volatile(signal.get(), 0);
                f.refs.clear();
                f.refs.extend_from_slice(live);
                f.refs.push(cmd_map);
                if op.shadowed {
                    f.refs
                        .push(self.shadows.as_ref().ok_or(Error::State)?.mapping()?);
                }
                let refs: &'a [&'a Mapping] = slice::from_raw_parts(f.refs.as_ptr(), f.refs.len());
                let key = Key {
                    program: self.image,
                    segment: u32::MAX,
                    bindings: op.ticket,
                };
                let submission = Submission::copy(
                    key,
                    cmd_map.virtual_address() + commands_at,
                    words as u32,
                    signal,
                    1,
                    refs,
                )?;
                let step = Step::new(
                    op.ticket,
                    &[Node {
                        device: 0,
                        op: Op::Gpu {
                            program: key.program,
                            segment: key.segment,
                            bindings: key.bindings,
                        },
                        after: &[],
                    }],
                    &[],
                )?;
                native.device_mut().prepare(submission)?;
                installed = true;

                // The complete copy and its Step are ready to post. Only now
                // register the SAVE key or take the Snapshot's transfer pin.
                let prefix = slice::from_raw_parts_mut(cpu, f.layout.schema_bytes);
                let transfer = if op.kind == Kind::Save {
                    let c = &mut *self.scopes[f.scope];
                    if !f.registered {
                        index::extend_nodes(c, f.nodes.as_mut_ptr(), 2).map_err(|_| Error::Capacity)?;
                        f.registered = true;
                    }
                    let backing = index::Backing {
                        handle: movement::backing(object, Tier::Ram),
                        bytes: f.buffer.as_ref().unwrap().physical().bytes,
                        tier: Tier::Ram as u32,
                    };
                    index::begin_save(
                        c,
                        f.entry(),
                        c.identity,
                        &f.key,
                        f.layout.version.position,
                        f.frame.space.payload_bytes,
                        backing,
                    )
                    .map_err(|_| Error::Capacity)?;
                    let save = match objects::with_memory(|m| {
                        Snapshot::prepare_save(
                            m,
                            object,
                            self.owner,
                            f.layout.version,
                            f.layout.frozen,
                            &f.schema,
                            f.frame,
                            prefix,
                            ticket,
                        )
                    }) {
                        Ok(save) => save,
                        Err(_) => {
                            index::finish_save(f.entry(), false).map_err(|_| Error::Engine)?;
                            return Err(Error::Engine);
                        }
                    };
                    save
                } else {
                    let snapshot = f.snapshot.take().unwrap();
                    let restore = match objects::with_memory(|m| {
                        snapshot.prepare_restore(m, self.owner, &f.schema, prefix, ticket)
                    }) {
                        Ok(r) => r,
                        Err((_, s)) => {
                            f.snapshot = Some(s);
                            return Err(Error::Stale);
                        }
                    };
                    restore
                };
                Ok((step, transfer))
            })();
            match prepared {
                Ok((step, transfer)) => {
                    op.transfer = Some(transfer);
                    op.step = Some(step);
                }
                Err(error) => {
                    if installed {
                        native.device_mut().clear_prepared()?;
                    }
                    f.refs.clear();
                    if op.shadowed {
                        self.shadows.as_mut().unwrap().release(op.ring);
                        op.shadowed = false;
                    }
                    return Err(error);
                }
            }
        }
        let step = op.step.as_mut().unwrap();
        let device = native.device_mut();
        if let Some(completion) = device.poll()? {
            step.complete(0, completion)?;
            op.completion = Some(completion);
        }
        if !step.is_drained() {
            step.post_ready(&mut [device])?;
            return Ok(false);
        }
        native.device_mut().clear_prepared()?;
        // Drop stale compiler Mapping borrows BEFORE Image park/rebinding.
        f.refs.clear();
        let Some(completion) = op.completion else {
            objects::with_memory(|m| op.withdraw_copy(f, m))?;
            if op.shadowed {
                self.shadows.as_mut().unwrap().release(op.ring);
                op.shadowed = false;
            }
            return Ok(true);
        };
        let complete = step.status() == Status::Complete;
        if op.kind == Kind::Save {
            let current = native.version(op.work)?;
            if op.shadowed && complete && !op.cancelled {
                // The frozen state is in the shadow: the model may go on
                // while the copy engine moves it to RAM (`drain`).
                op.current = Some(current);
                op.committed = true;
                op.step = None;
                return Ok(true);
            }
            // An uncommitted save gives its shadow slot back.
            if op.shadowed {
                if let Some(shadows) = self.shadows.as_mut() {
                    shadows.release(op.ring);
                }
                op.shadowed = false;
            }
            Self::finish_save(f, op, completion, current, complete)?;
        } else {
            let restore = op.transfer.take().ok_or(Error::State)?;
            let saved = f.layout.version;
            let restored = match objects::with_memory(|m| restore.finish(m, completion, saved, None)) {
                Ok(RetiredTransfer::Copied(snapshot)) => {
                    f.snapshot = Some(snapshot);
                    true
                }
                Ok(RetiredTransfer::RestoreFailed(snapshot, _)) => {
                    f.snapshot = Some(snapshot);
                    false
                }
                Ok(RetiredTransfer::SaveFailed(_, _)) => return Err(Error::State),
                Err((_, restore)) => {
                    op.transfer = Some(restore);
                    return Err(Error::Engine);
                }
            };
            // The retained Store owns the exact copy and its collected fence.
            let adoption = match (restored, op.cancelled, step.retirement()) {
                (false, _, _) => Err(Error::Engine),
                (true, true, _) => Ok(()),
                (true, false, Some(Ok(done))) => {
                    native.restore(op.work, &saved, &done).map(|()| {
                        Self::record(
                            b"restored",
                            op.work,
                            saved.position,
                            f.frame.space.payload_bytes,
                        );
                    })
                }
                _ => Err(Error::State),
            };
            return op.finish_restore(f, adoption, completion.busy_ns);
        }
        op.copied = clock();
        op.device_ns = completion.busy_ns;
        op.done = true;
        Ok(true)
    }
    /// Publish a save whose bytes landed in its RAM frame: the Snapshot of
    /// the frozen Version, then the radix entry, unless it was cancelled.
    #[cfg(feature = "kernel")]
    unsafe fn finish_save(
        f: &mut Frame,
        op: &mut Pending,
        completion: Completion,
        current: memory::Version,
        complete: bool,
    ) -> Result<()> {
        let save = op.transfer.take().ok_or(Error::State)?;
        let copied = match objects::with_memory(|m| {
            save.finish(m, completion, f.layout.version, Some(current))
        }) {
            Ok(RetiredTransfer::Copied(snapshot)) => {
                f.snapshot = Some(snapshot);
                true
            }
            Ok(RetiredTransfer::SaveFailed(_, _)) => false,
            Ok(RetiredTransfer::RestoreFailed(snapshot, _)) => {
                f.snapshot = Some(snapshot);
                return Err(Error::State);
            }
            Err((_, save)) => {
                op.transfer = Some(save);
                return Err(Error::Engine);
            }
        };
        let published = copied && complete && !op.cancelled;
        index::finish_save(f.entry(), published).map_err(|_| Error::Engine)?;
        f.valid = published;
        op.published = f.valid;
        Self::record(
            if f.valid { b"saved" } else { b"save_cancelled" },
            op.work,
            f.layout.version.position,
            f.frame.space.payload_bytes,
        );
        if !copied {
            op.done = true;
            return Err(Error::Engine);
        }
        Ok(())
    }
    /// A failed owner settles nothing further, but its accepted Move still
    /// runs on the copy engine the activation owner lends each Store in turn.
    /// Once that Move fences, the engine goes back for the other Stores'
    /// saves; this save stays with the failed Store. A channel that reports
    /// an error stays here too, and the other Stores then copy on their
    /// models' own channels (`CopyEngine::Absent`).
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn return_copy(&mut self, copy: &mut CopyEngine) -> bool {
        use crate::gpu::device::channels::Taken;
        let Some(op) = self.draining.first_mut() else {
            return false;
        };
        if op.lent.is_none() || !matches!(copy, CopyEngine::Lent) {
            return false;
        }
        let Some(mover) = op.mover.as_mut() else {
            return false;
        };
        if mover.poll().is_err() {
            crate::log::puts(
                c"ROLE_PREFIX_COPY failed_owner channel_error; saves_on_model_channels\n",
            );
            *copy = CopyEngine::Absent;
            return true;
        }
        let Some(mover) = op.mover.take() else {
            return false;
        };
        let device = match mover.into_device() {
            Ok(device) => device,
            Err(mover) => {
                op.mover = Some(mover);
                return false;
            }
        };
        let Some((id, rm_handle, compute)) = op.lent.take() else {
            return false;
        };
        *copy = match device.into_channel() {
            Ok(channel) => {
                crate::log::puts(c"ROLE_PREFIX_COPY failed_owner returned\n");
                CopyEngine::Free(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                })
            }
            Err(_) => {
                crate::log::puts(
                    c"ROLE_PREFIX_COPY failed_owner channel_error; saves_on_model_channels\n",
                );
                CopyEngine::Absent
            }
        };
        true
    }
    /// Move committed saves' shadows to RAM on the copy engine, in order and
    /// one at a time; then publish each, and release its shadow and its
    /// frame's temporary mapping.
    #[cfg(feature = "kernel")]
    unsafe fn drain(
        &mut self,
        space: &mut Space<'_>,
        serial: &mut u64,
        copy: &mut CopyEngine,
    ) -> Result<bool> {
        use crate::gpu::{
            device::{channels::Taken, mover::Mover},
            execution::{Flight, GpuDevice},
        };
        let Some(op) = self.draining.first_mut() else {
            return Ok(false);
        };
        let f = &mut *self.frames[op.slot];
        if !op.done {
            if op.mover.is_none() {
                // A cancelled save whose Move never started needs no copy
                // engine: its shadow goes back and it ends unpublished, as one
                // whose frame cannot map does. Retirement cancels every
                // draining save (`invalidate`), so waiting here for the engine
                // another Store holds kept the Store from retiring (RQ1
                // count-6 on 5ffb9e6f4: a parked copy's RAM eviction waited on
                // one such save, eviction_waits_prefix draining=1, from its
                // park to the end of the run, and an 8B's wake behind it).
                if op.cancelled {
                    f.refs.clear();
                    if let Some(shadows) = self.shadows.as_mut() {
                        shadows.release(op.ring);
                    }
                    let completion = op.completion.ok_or(Error::State)?;
                    let current = op.current.ok_or(Error::State)?;
                    Self::finish_save(f, op, completion, current, false)?;
                    op.done = true;
                    return Ok(true);
                }
                if !matches!(copy, CopyEngine::Free(_)) {
                    return Ok(false);
                }
                // The RAM frame maps now, off the Request's path. One that
                // cannot map cancels the save; the commit's completion ends it.
                match f.mapped(space) {
                    Ok(true) => {}
                    Ok(false) => return Ok(true),
                    Err(Error::Capacity)
                        if f.mapping.pending.is_none() && f.mapping.mapped.is_none() =>
                    {
                        op.cancelled = true;
                        if let Some(shadows) = self.shadows.as_mut() {
                            shadows.release(op.ring);
                        }
                        let completion = op.completion.ok_or(Error::State)?;
                        let current = op.current.ok_or(Error::State)?;
                        Self::finish_save(f, op, completion, current, false)?;
                        op.done = true;
                        return Ok(true);
                    }
                    Err(error) => return Err(error),
                }
                let map: &'static Mapping =
                    &*(f.mapping.mapped.as_ref().ok_or(Error::State)?.mapping() as *const Mapping);
                let shadows = self.shadows.as_ref().ok_or(Error::State)?;
                let shadow = shadows.mapping()?;
                let from_at = shadow
                    .object_offset()
                    .checked_add(shadows.at(op.ring))
                    .ok_or(Error::Capacity)?;
                let to_at = map
                    .object_offset()
                    .checked_add(f.frame.payload)
                    .ok_or(Error::Capacity)?;
                let bytes = f.layout.space.payload_bytes;
                // The shadow and frame keep these exact Mapping pins through
                // the copy engine's fence.
                let movement = objects::with_memory(|m| {
                    m.copy_range(shadow.owner(), map.owner(), from_at, to_at, bytes)
                })
                .map_err(|_| Error::Invalid)?;
                f.movement = Some(movement);
                let plan: &'static memory::Move =
                    &*(f.movement.as_ref().ok_or(Error::State)? as *const memory::Move);
                op.step = Some(Step::new(
                    op.ticket,
                    &[Node {
                        device: 0,
                        op: Op::Move { plan },
                        after: &[],
                    }],
                    &[],
                )?);
                f.refs.clear();
                f.refs.push(map);
                f.refs.push(shadow);
                let live: &'static [&'static Mapping] =
                    slice::from_raw_parts(f.refs.as_ptr(), f.refs.len());
                // The flight records the copy channel's depth needs (its FIFO
                // is far deeper than a page of them); a refused allocation
                // waits for a later pass.
                let depth = match copy {
                    CopyEngine::Free(taken) => taken.channel.depth(),
                    _ => return Ok(false),
                };
                let need = (depth * size_of::<Flight>()) as u64;
                if self
                    .flights
                    .as_ref()
                    .is_some_and(|b| b.physical().bytes < need)
                {
                    if let Some(buffer) = self.flights.take() {
                        if let Err((_, buffer)) = buffer.retire() {
                            self.flights = Some(buffer);
                            return Err(Error::Engine);
                        }
                    }
                }
                if self.flights.is_none() {
                    match RamBuffer::allocate(4, (need.max(1) + 4095) & !4095, 4096) {
                        Ok(buffer) => self.flights = Some(buffer),
                        Err(_) => return Ok(false),
                    }
                }
                let cpu = f.buffer.as_ref().ok_or(Error::State)?.pointer();
                let signal: &'static UnsafeCell<u32> = &*cpu.add(f.frame.release as usize).cast();
                let commands = slice::from_raw_parts_mut(
                    cpu.add(f.frame.commands as usize).cast::<u32>(),
                    f.frame.command_capacity as usize,
                );
                let copies = slice::from_raw_parts_mut(
                    cpu.add(f.frame.copies as usize).cast::<DmaCopy>(),
                    f.frame.copy_capacity as usize,
                );
                let key = Key {
                    program: self.image,
                    segment: u32::MAX - 1,
                    bindings: op.ticket,
                };
                // Everything fallible above is done: lend the copy engine.
                let CopyEngine::Free(taken) = core::mem::replace(copy, CopyEngine::Lent) else {
                    return Err(Error::State);
                };
                let Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                } = taken;
                if channel.depth() != depth {
                    *copy = CopyEngine::Free(Taken {
                        id,
                        rm_handle,
                        compute,
                        channel,
                    });
                    return Err(Error::State);
                }
                let flights = slice::from_raw_parts_mut(
                    self.flights
                        .as_ref()
                        .ok_or(Error::State)?
                        .pointer()
                        .cast::<Flight>(),
                    depth,
                );
                flights.fill(Flight::FREE);
                let device = match GpuDevice::new(channel, &[], flights) {
                    Ok(device) => device,
                    Err((error, channel)) => {
                        *copy = CopyEngine::Free(Taken {
                            id,
                            rm_handle,
                            compute,
                            channel,
                        });
                        return Err(error);
                    }
                };
                match Mover::new(
                    device,
                    live,
                    commands,
                    map.virtual_address() + f.frame.commands,
                    signal,
                    map.virtual_address() + f.frame.release,
                    copies,
                    key,
                    u64::from(u32::MAX),
                ) {
                    Ok(mover) => {
                        op.mover = Some(mover);
                        op.lent = Some((id, rm_handle, compute));
                    }
                    Err((error, device)) => {
                        if let Ok(channel) = device.into_channel() {
                            *copy = CopyEngine::Free(Taken {
                                id,
                                rm_handle,
                                compute,
                                channel,
                            });
                        }
                        return Err(error);
                    }
                }
            }
            let (Some(mover), Some(step)) = (op.mover.as_mut(), op.step.as_mut()) else {
                return Err(Error::State);
            };
            if let Some(completion) = mover.poll()? {
                step.complete(0, completion)?;
                op.completion = Some(completion);
            }
            if !step.is_drained() {
                step.post_ready(&mut [mover])?;
                return Ok(true);
            }
            let complete = step.status() == Status::Complete;
            // The copy engine goes back for the next shadow.
            let device = match op.mover.take().ok_or(Error::State)?.into_device() {
                Ok(device) => device,
                Err(mover) => {
                    op.mover = Some(mover);
                    return Ok(false);
                }
            };
            let (id, rm_handle, compute) = op.lent.take().ok_or(Error::State)?;
            match device.into_channel() {
                Ok(channel) => {
                    *copy = CopyEngine::Free(Taken {
                        id,
                        rm_handle,
                        compute,
                        channel,
                    })
                }
                Err(_) => return Err(Error::Engine),
            }
            f.refs.clear();
            // The MOVE drained or was withdrawn before using the shadow.
            if let Some(shadows) = self.shadows.as_mut() {
                shadows.release(op.ring);
            }
            let completion = op.completion.ok_or(Error::State)?;
            let current = op.current.ok_or(Error::State)?;
            Self::finish_save(f, op, completion, current, complete)?;
            op.copied = clock();
            op.device_ns = completion.busy_ns;
            op.done = true;
            if op.published {
                Self::record_timing(op);
            }
            return Ok(true);
        }
        // Published or cancelled: the frame's temporary mapping goes, then
        // the record.
        if f.mapping_retained() && !f.retire_mapping(space, serial)? {
            return Ok(true);
        }
        f.movement = None;
        self.draining.remove(0);
        Ok(true)
    }
    // Permanent failure context for the Image's prefix_service_failed line:
    // distinguish a pending restore from an older save's retirement.
    #[cfg(feature = "kernel")]
    fn service_error(&self, phase: &[u8], error: Error) -> Error {
        #[cfg(all(target_os = "none", not(test)))]
        {
            use crate::log::{put, put_hex};
            let mut line = [0u8; 512];
            let mut at = put(&mut line, 0, b"ROLE_PREFIX_SERVICE_ERROR phase=");
            at = put(&mut line, at, phase);
            at = put(&mut line, at, b" code=");
            at = put_hex(&mut line, at, error as u64);
            for (name, op) in [
                (b" pending" as &[u8], self.pending.as_ref()),
                (b" draining" as &[u8], self.draining.first()),
            ] {
                let Some(op) = op else { continue };
                for (suffix, value) in [
                    (b"_ticket=" as &[u8], op.ticket),
                    (b"_kind=", u64::from(op.kind == Kind::Restore)),
                    (b"_slot=", op.slot as u64),
                    (b"_done=", u64::from(op.done)),
                    (b"_refs=", self.frames[op.slot].refs.len() as u64),
                ] {
                    at = put(&mut line, at, name);
                    at = put(&mut line, at, suffix);
                    at = put_hex(&mut line, at, value);
                }
            }
            at = put(&mut line, at, b"; original_owners_retained\n");
            unsafe { crate::log::write_bytes(&line[..at]) };
        }
        #[cfg(not(all(target_os = "none", not(test))))]
        let _ = phase;
        error
    }
    fn record_timing(op: &Pending) {
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            use crate::log::{put, put_hex, ring};
            let mut line = [0u8; 320];
            let mut at = put(&mut line, 0, b"ROLE_PREFIX_TRANSFER");
            for (label, value) in [
                (b" request=" as &[u8], u64::from(op.work.request)),
                (b" ticket=", op.ticket),
                (b" map_ns=", op.mapped.saturating_sub(op.started)),
                (b" copy_ns=", op.copied.saturating_sub(op.mapped)),
                (b" unmap_ns=", clock().saturating_sub(op.copied)),
                (b" device_ns=", op.device_ns),
            ] {
                at = put(&mut line, at, label);
                at = put_hex(&mut line, at, value);
            }
            at = put(&mut line, at, b"; owner_wall_phases_device_overlaps_copy\n");
            ring::record(&line[..at]);
        }
        #[cfg(not(all(feature = "kernel", target_os = "none")))]
        let _ = op;
    }
    // This describes an existing skipped decision, never a completed transfer.
    fn decision(&self, reason: &[u8], work: Work, position: u64, needed: u64) {
        #[cfg(all(feature = "kernel", target_os = "none"))]
        unsafe {
            use crate::log::{put, put_hex};
            let mut line = [0u8; 256];
            let mut at = put(&mut line, 0, b"ROLE_PREFIX_PLAN skipped reason=");
            at = put(&mut line, at, reason);
            for (label, value) in [
                (b" request=" as &[u8], u64::from(work.request)),
                (b" position=", position),
                (b" needed=", needed),
                (b" limit=", self.ram_capacity()),
                (b" charged=", self.bytes()),
            ] {
                at = put(&mut line, at, label);
                at = put_hex(&mut line, at, value);
            }
            at = put(&mut line, at, b"; decision_only\n");
            line[at.min(line.len() - 1)] = 0;
            crate::platform::envelope::write_str(line.as_ptr());
        }
        #[cfg(not(all(feature = "kernel", target_os = "none")))]
        let _ = (reason, work, position, needed);
    }
    fn record(what: &[u8], work: Work, tokens: u64, bytes: u64) {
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
            at = put(&mut line, at, b" tier=ram; original_step_and_radix\n");
            ring::record(&line[..at]);
        }
        #[cfg(not(all(feature = "kernel", target_os = "none")))]
        let _ = (what, work, tokens, bytes);
    }
}

#[cfg(test)]
impl Store {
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
        if !self.enabled {
            self.enable(
                ObjectId {
                    namespace: 0,
                    slot: instance as u32,
                    generation: 1,
                },
                9,
                Identity {
                    weights: [1; 32],
                    code: [2; 32],
                    layout: 9,
                    platform: 1,
                    adapter: 3,
                },
            )?;
        }
        if self.limit == 0 {
            self.budget(u64::MAX);
        }
        let scope = self.scope(7)?;
        let version = crate::memory::state::Version {
            epoch: 2,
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
            crate::memory::state::transfer::frame_layout(space).map_err(|_| Error::Invalid)?;
        let previous = objects::with_memory(|m| m.act_for(instance));
        let buffer = RamBuffer::allocate(4, frame.bytes, 4096);
        objects::with_memory(|m| m.act_for(previous));
        let buffer = buffer.map_err(|_| Error::Capacity)?;
        let (object, bytes) = (buffer.object(), buffer.physical().bytes);
        let mut f = Box::new(Frame {
            scope,
            key: alloc::vec![key, key + 1],
            entry: core::mem::zeroed(),
            nodes: core::mem::zeroed(),
            registered: false,
            layout: CheckpointLayout {
                version,
                frozen: version,
                schema_bytes: 32,
                space,
            },
            frame,
            buffer: Some(buffer),
            #[cfg(feature = "kernel")]
            mapping: Allocation::new(),
            #[cfg(feature = "kernel")]
            last: None,
            #[cfg(feature = "kernel")]
            movement: None,
            regions: Vec::new(),
            schema: alloc::vec![5; 32],
            refs: Vec::new(),
            snapshot: None,
            valid: true,
            planned: false,
        });
        let c = &mut *self.scopes[scope];
        index::extend_nodes(c, f.nodes.as_mut_ptr(), 2).map_err(|_| Error::Capacity)?;
        f.registered = true;
        let identity = c.identity;
        index::begin_save(
            c,
            f.entry(),
            identity,
            &f.key,
            2,
            payload,
            index::Backing {
                handle: movement::backing(object, Tier::Ram),
                bytes,
                tier: Tier::Ram as u32,
            },
        )
        .map_err(|_| Error::Capacity)?;
        index::finish_save(f.entry(), true).map_err(|_| Error::Capacity)?;
        self.frames.push(f);
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{
        state::{SchemaWorkspace, Version},
        Kind as MemoryKind, ObjectMemory, Range,
    };
    #[cfg(feature = "kernel")]
    #[test]
    fn a_failed_store_without_a_lent_move_leaves_the_shared_copy_engine_alone() {
        let _pool = objects::HostPool::new(32 << 20);
        unsafe {
            let mut store = Store::new();
            // Another Store holds the engine lent: this one gives nothing back.
            let mut copy = CopyEngine::Lent;
            assert!(!store.return_copy(&mut copy));
            assert!(matches!(copy, CopyEngine::Lent));
            let mut copy = CopyEngine::Absent;
            assert!(!store.return_copy(&mut copy));
            assert!(matches!(copy, CopyEngine::Absent));
        }
    }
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
            assert_eq!(a.ram_bytes(), 4 * frame);
            // The RAM budget writes Instance 1 a share that covers two of
            // its four saved prefixes, and Instance 2 one that covers more
            // than its four. Each Store's RAM comes from its share (the
            // ledger's one cache rule), never from all free RAM.
            objects::with_memory(|m| {
                m.set_ram_share(1, 2 * frame).unwrap();
                m.set_ram_share(2, 6 * frame).unwrap();
            });
            for (store, owner) in [(&mut a, 1u64), (&mut b, 2)] {
                let room = objects::with_memory(|m| m.cache_room(owner, 0, store.ram_bytes()));
                store.share(room);
                store.shed(room).unwrap();
                let (share, owned) = objects::with_memory(|m| {
                    (m.ram_share(owner).unwrap(), m.owned(owner, Tier::Ram).1)
                });
                assert!(
                    owned <= share,
                    "{owner} holds {owned} past its share {share}"
                );
                assert!(store.ram_bytes() <= room);
            }
            assert_eq!(a.ram_bytes(), 2 * frame, "1 gave back two");
            assert_eq!(b.ram_bytes(), 4 * frame, "2's share covers all four");
            // The two least recently saved went; their keys left the radix.
            assert!(!a.frames[0].valid && !a.frames[1].valid);
            assert!(a.frames[2].valid && a.frames[3].valid);
            assert!(a.frames[0].entry.cache.is_null());
            // No save takes a Store past its share.
            assert!(!a.admits(1));
            assert!(b.admits(frame));
            assert!(!b.admits(2 * frame + 1));
            // A frame a reader holds is never given back.
            b.frames[0].entry.readers = 1;
            assert_eq!(b.shed(0).unwrap(), 3 * frame);
            assert_eq!(b.ram_bytes(), frame);
            b.frames[0].entry.readers = 0;
            assert_eq!(b.shed(0).unwrap(), frame);
            assert_eq!(objects::with_memory(|m| m.owned(2, Tier::Ram)), (0, 0));
            assert_eq!(a.shed(0).unwrap(), 2 * frame);
            objects::with_memory(|m| m.clear_ram_shares());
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
            store
                .enable(
                    owner,
                    9,
                    Identity {
                        weights: [1; 32],
                        code: [2; 32],
                        layout: 9,
                        platform: 1,
                        adapter: 3,
                    },
                )
                .unwrap();
            store.budget(1 << 20);
            let scope = store.scope(7).unwrap();
            let version = Version {
                epoch: 2,
                position: 2,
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
                frozen: version,
                schema_bytes: 32,
                space,
            };
            let bytes = frame.bytes;
            let object = memory
                .allocate(MemoryKind::Program, Tier::Ram, bytes, 4096)
                .unwrap();
            let schema = alloc::vec![5;32];
            let mut prefix = [0; 32];
            let ticket = Ticket { step: 9, op: 0 };
            let save = Snapshot::prepare_save(
                memory,
                object,
                owner,
                version,
                version,
                &schema,
                frame,
                &mut prefix,
                ticket,
            )
            .unwrap();
            let RetiredTransfer::Copied(snapshot) = save
                .finish(
                    memory,
                    Completion {
                        ticket,
                        result: Ok(()),
                        busy_ns: 0,
                    },
                    version,
                    Some(version),
                )
                .ok()
                .unwrap()
            else {
                panic!("the original copy must retire successfully");
            };
            let mut f = Box::new(Frame {
                scope,
                key: alloc::vec![9, 10],
                entry: core::mem::zeroed(),
                nodes: core::mem::zeroed(),
                registered: false,
                layout,
                frame,
                buffer: None,
                #[cfg(feature = "kernel")]
                mapping: Allocation::new(),
                #[cfg(feature = "kernel")]
                last: None,
                #[cfg(feature = "kernel")]
                movement: None,
                regions: Vec::new(),
                schema,
                refs: Vec::new(),
                snapshot: Some(snapshot),
                valid: true,
                planned: false,
            });
            let c = &mut *store.scopes[scope];
            index::extend_nodes(c, f.nodes.as_mut_ptr(), 2).unwrap();
            f.registered = true;
            let identity = c.identity;
            index::begin_save(
                c,
                f.entry(),
                identity,
                &f.key,
                2,
                16,
                index::Backing {
                    handle: movement::backing(object, Tier::Ram),
                    bytes,
                    tier: Tier::Ram as u32,
                },
            )
            .unwrap();
            index::finish_save(f.entry(), true).unwrap();
            store.frames.push(f);
            (store, 0)
        }
    }
    pub(super) fn work() -> Work {
        Work {
            handle: crate::Handle {
                slot: 0,
                generation: 1,
            },
            request: 31,
            position: 0,
            count: 3,
            token: 0,
        }
    }
    #[test]
    fn a_refused_save_returns_its_radix_key_and_capacity() {
        let (mut store, _memory, slot) = saved();
        let frame = &mut store.frames[slot];
        let cache = &mut *store.scopes[frame.scope] as *mut index::Cache;
        let backing = frame.entry.backing;
        unsafe {
            index::remove(frame.entry()).unwrap();
            let baseline = (*cache).used;
            let identity = (*cache).identity;
            let entry = frame.entry();
            let key = &frame.key;
            for _ in 0..2 {
                index::begin_save(cache, entry, identity, key, 2, 16, backing).unwrap();
                assert_ne!((*cache).used, baseline);
                index::finish_save(entry, false).unwrap();
                assert_eq!((*cache).used, baseline);
                assert!((*entry).cache.is_null());
            }
        }
    }
    #[test]
    fn an_attention_cache_keeps_the_prompt_but_its_last_token() {
        let mut consumed = false;
        // Any prefix projects: the first length asked is kept.
        let kept = Store::save_prefix(9, 9, 8, &mut consumed, |n| Ok(Some(n))).unwrap();
        assert_eq!(kept, Some((8, 8)));
        assert!(!consumed);
    }
    #[test]
    fn a_recurrent_state_keeps_the_consumed_prompt_once() {
        // A GDN layout exists only at the consumed position (9 of 9).
        let gdn = |n: u32| -> Result<Option<u32>> { Ok((n == 9).then_some(n)) };
        let mut consumed = false;
        assert_eq!(
            Store::save_prefix(9, 9, 8, &mut consumed, gdn).unwrap(),
            Some((9, 9))
        );
        assert!(consumed);
        // After a budget halving the fallback is not taken again.
        assert_eq!(
            Store::save_prefix(9, 9, 4, &mut consumed, gdn).unwrap(),
            None
        );
        // Past the prompt (decode rows consumed) there is no prompt prefix.
        let mut fresh = false;
        let later = |n: u32| -> Result<Option<u32>> { Ok((n == 12).then_some(n)) };
        assert_eq!(
            Store::save_prefix(12, 9, 8, &mut fresh, later).unwrap(),
            None
        );
        // Finished-request state can name the consumed prompt plus output.
        // The final sampled output is not part of the recurrent position.
        assert_eq!(
            Store::save_prefix(12, 12, 11, &mut fresh, later).unwrap(),
            Some((12, 12))
        );
    }
    #[test]
    fn refused_version_after_restore_fence_returns_the_reader_and_request_error() {
        unsafe {
            let (mut store, mut memory, slot) = saved();
            let entry = store.frames[slot].entry();
            assert_eq!(
                store.start_restore(work(), &[9, 10, 11], 7, 21),
                Ok(PrefixRestore::Pending(21))
            );
            assert_eq!((*entry).readers, 1);
            // The copy is fenced but the runtime rejects its Version.
            store.pending.as_mut().unwrap()
                .finish_restore(&mut store.frames[slot], Err(Error::Stale), 5)
                .unwrap();
            assert_eq!((*entry).readers, 0);
            assert_eq!(store.poll_restore(21), Err(Error::Stale));
            assert!(store.is_idle());
            store.invalidate().unwrap();
            memory.free(store.frames[slot].snapshot.take().unwrap().into_object())
                  .unwrap();
            memory.free(store.owner).unwrap();
        }
    }

    #[test]
    fn serving_radix_lookup_keeps_its_reader_through_cancel_and_owner_growth() {
        unsafe {
            use crate::Engine as _;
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
            let identity = gpu.prefix.identity.unwrap();
            gpu.prefix
                .enable(
                    gpu.prefix.owner,
                    gpu.prefix.image,
                    Identity {
                        adapter: identity.adapter + 1,
                        ..identity
                    },
                )
                .unwrap();
            assert_eq!(
                gpu.start_prefix_restore(work(), &[9, 10, 11], 7),
                Ok(PrefixRestore::Miss)
            );
            assert_eq!((*entry).readers, 0);
            assert_eq!(gpu.serial, 20, "misses consume no copy ticket");
            assert_ne!(gpu.prefix.scope(7).unwrap(), gpu.prefix.frames[slot].scope);
            gpu.prefix
                .enable(gpu.prefix.owner, gpu.prefix.image, identity)
                .unwrap();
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
            assert_eq!(gpu.poll_prefix_restore(22), Err(Error::Stale));
            assert_eq!(gpu.poll_prefix_restore(21), Ok(PrefixRestore::Pending(21)));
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
            let transfer = snapshot
                .prepare_restore(&mut m, gpu.prefix.owner, &frame.schema, &frame.schema, ticket)
                .ok()
                .unwrap();
            let mut step = Step::new(
                ticket.step,
                &[Node {
                    device: 0,
                    op: Op::Gpu { program: 9, segment: 0, bindings: ticket.step },
                    after: &[],
                }],
                &[],
            ).unwrap();
            assert_eq!(step.post_ready(&mut [&mut BusyCopy]), Ok(0));
            let p = gpu.prefix.pending.as_mut().unwrap();
            p.step = Some(step);
            p.transfer = Some(transfer);
            assert_eq!(m.free(object), Err(memory::Error::Busy));
            gpu.cancel_prefix_restore(21).unwrap();
            assert_eq!((*entry).readers, 1);
            assert_eq!(gpu.poll_prefix_restore(21), Ok(PrefixRestore::Pending(21)));
            assert!(!gpu.prefix.is_idle(), "cancellation is not a transfer fence");
            gpu.prefix.pending.as_mut().unwrap()
                .withdraw_copy(&mut gpu.prefix.frames[slot], &mut m)
                .unwrap();
            assert_eq!(gpu.poll_prefix_restore(21), Ok(PrefixRestore::Miss));
            assert_eq!((*entry).readers, 0);
            assert!(
                gpu.prefix.is_idle(),
                "only the drained original lookup may yield to pressure"
            );
            gpu.prefix.invalidate().unwrap();
            assert!((*entry).cache.is_null());
            assert_eq!(
                gpu.start_prefix_restore(work(), &[9, 10, 11], 7),
                Ok(PrefixRestore::Miss)
            );
            m.free(gpu.prefix.frames[slot].snapshot.take().unwrap().into_object())
                .unwrap();
            m.free(gpu.prefix.owner).unwrap();
        }
    }
    #[test]
    fn cancelling_a_draining_save_withdraws_its_unposted_step() {
        unsafe {
            let (mut store, mut memory, slot) = saved();
            let ticket = 21;
            store.start_restore(work(), &[9, 10, 11], 7, ticket).unwrap();
            let mut save = store.pending.take().unwrap();
            save.release_prefix().unwrap();
            save.kind = Kind::Save;
            save.committed = true;
            save.step = Some(Step::new(
                ticket,
                &[Node {
                    device: 0,
                    op: Op::Gpu { program: 9, segment: 0, bindings: ticket },
                    after: &[],
                }],
                &[],
            ).unwrap());
            store.draining.push(save);

            store.cancel(ticket).unwrap();
            let step = store.draining[0].step.as_ref().unwrap();
            assert_eq!(step.status(), Status::Cancelled);
            assert!(!step.has_posted_work());
            assert_eq!(store.poll_save(ticket), Ok(PrefixPublish::Skipped));

            store.draining.clear();
            store.invalidate().unwrap();
            memory.free(store.frames[slot].snapshot.take().unwrap().into_object()).unwrap();
            memory.free(store.owner).unwrap();
        }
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
            s.invalidate().unwrap();
            assert_eq!((*entry).readers, 1);
            assert!(!s.frames[slot].valid);
            assert!(s.frames[slot].snapshot.is_some());
            let p = s.pending.as_mut().unwrap();
            p.release_prefix().unwrap();
            p.done = true;
            assert_eq!(
                s.poll_restore(21),
                Ok(PrefixRestore::Restored(PrefixReceipt {
                    consumed: 2,
                    source: Tier::Ram
                }))
            );
            assert_eq!(
                s.start_restore(work(), &[9, 10, 11], 7, 23),
                Ok(PrefixRestore::Miss)
            );
            s.invalidate().unwrap();
            assert!((*entry).cache.is_null());
            m.free(s.frames[slot].snapshot.take().unwrap().into_object())
                .unwrap();
            m.free(s.owner).unwrap();
        }
    }
}

#[cfg(all(test, feature = "kernel"))]
mod admission_tests {
    use super::*;
    use crate::{
        gpu::page_tables::{Hardware, PageTables, Quiescent},
        memory::{Kind as MemoryKind, Location, Range},
    };
    struct Unpublished;
    impl Hardware for Unpublished {
        type Fence = u64;
        fn read(&mut self, _: Location) -> memory::Result<u64> {
            Ok(0)
        }
        fn write(&mut self, _: Location, _: u64) -> memory::Result<()> {
            panic!("no PTE may publish after admission exhaustion")
        }
        fn flush(&mut self) -> memory::Result<()> {
            panic!("no MMU flush before admission")
        }
        fn invalidate(&mut self, _: Location) -> memory::Result<u64> {
            panic!("no MMU ticket before admission")
        }
        fn completed(&mut self, _: &u64) -> memory::Result<bool> {
            panic!("no fabricated MMU fence")
        }
    }
    #[test]
    fn a_published_shadow_snapshot_misses_until_its_mapping_retirement_fences() {
        use crate::gpu::simulated::Mmu;
        struct Delayed {
            mmu: Mmu,
            held: bool,
        }
        impl Hardware for Delayed {
            type Fence = u64;
            fn read(&mut self, at: Location) -> memory::Result<u64> {
                self.mmu.read(at)
            }
            fn write(&mut self, at: Location, word: u64) -> memory::Result<()> {
                self.mmu.write(at, word)
            }
            fn flush(&mut self) -> memory::Result<()> {
                self.mmu.flush()
            }
            fn invalidate(&mut self, root: Location) -> memory::Result<u64> {
                self.mmu.invalidate(root)
            }
            fn completed(&mut self, fence: &u64) -> memory::Result<bool> {
                if self.held {
                    Ok(false)
                } else {
                    self.mmu.completed(fence)
                }
            }
        }
        unsafe {
            let (mut store, mut memory, slot) = super::tests::saved();
            let original = store.frames[slot].snapshot.as_ref().unwrap().object();
            let version = store.frames[slot].snapshot.as_ref().unwrap().version();
            let entry = store.frames[slot].entry();
            let root = Location {
                tier: Tier::Ram,
                address: 0x80000,
            };
            let managed = Range {
                address: 1 << 30,
                bytes: 2 << 30,
            };
            let mut tables = PageTables::<16>::new_in(root, managed, Tier::Ram).unwrap();
            let mut hw = Delayed {
                mmu: Mmu::default(),
                held: false,
            };
            let quiet = Quiescent::after_work_fence();
            let mapping = tables
                .map(&mut memory, &mut hw, original, managed.address, &quiet)
                .unwrap()
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap();
            // A completed save has published its immutable radix entry but
            // still owns the temporary mapping until its unmap fence. Reuse
            // the ordinary ticket fixture; no GPU copy completion is invented.
            assert_eq!(
                store.start_restore(super::tests::work(), &[9, 10, 11], 7, 40),
                Ok(PrefixRestore::Pending(40))
            );
            let mut save = store.pending.take().unwrap();
            save.release_prefix().unwrap();
            save.kind = Kind::Save;
            save.done = true;
            save.published = true;
            save.committed = true;
            save.answered = true;
            store.draining.push(save);
            let before = hw.mmu.words.clone();
            assert_eq!(
                store.start_restore(super::tests::work(), &[9, 10, 11], 7, 41),
                Ok(PrefixRestore::Miss)
            );
            assert!(store.pending.is_none(), "no second command owner");
            assert_eq!((*entry).readers, 0, "declined lookup returns its lease");
            assert_eq!(hw.mmu.words, before);
            assert_eq!(memory.free(original), Err(memory::Error::Busy));
            hw.held = true;
            let unmap = tables
                .unmap(&mut memory, &mut hw, mapping, &quiet)
                .ok()
                .unwrap();
            let unmap = match unmap.finish(&mut memory, &mut tables, &mut hw) {
                Err((memory::Error::Busy, pending)) => pending,
                _ => panic!("the original MMU fence must remain pending"),
            };
            assert_eq!(
                store.start_restore(super::tests::work(), &[9, 10, 11], 7, 42),
                Ok(PrefixRestore::Miss)
            );
            assert_eq!((*entry).readers, 0);
            assert_eq!(memory.free(original), Err(memory::Error::Busy));
            assert_eq!(
                store.frames[slot].snapshot.as_ref().unwrap().version(),
                version
            );
            hw.held = false;
            unmap
                .finish(&mut memory, &mut tables, &mut hw)
                .ok()
                .unwrap();
            store.draining.remove(0);
            assert_eq!(
                store.start_restore(super::tests::work(), &[9, 10, 11], 7, 43),
                Ok(PrefixRestore::Pending(43))
            );
            assert_eq!((*entry).readers, 1);
            assert_eq!(
                store.frames[slot].snapshot.as_ref().unwrap().object(),
                original
            );
            store.cancel(43).unwrap();
            let op = store.pending.as_mut().unwrap();
            op.release_prefix().unwrap();
            op.done = true;
            assert_eq!(store.poll_restore(43), Ok(PrefixRestore::Miss));
            store.invalidate().unwrap();
            memory
                .free(store.frames[slot].snapshot.take().unwrap().into_object())
                .unwrap();
            memory.free(store.owner).unwrap();
        }
    }
    #[test]
    fn a_growth_and_prefix_auxiliary_maps_share_records_without_failing_an_active_reader() {
        use crate::gpu::simulated::Mmu;
        use crate::memory::{state::kv::KvBacking, ObjectMemory};
        unsafe {
            let mut memory = ObjectMemory::<24, 64>::new(37);
            memory
                .add_range(
                    Tier::Ram,
                    Range {
                        address: 2 << 20,
                        bytes: 4 << 30,
                    },
                )
                .unwrap();
            let (mut reader, reader_slot) = super::tests::saved_in(&mut memory);
            let (mut writer, writer_slot) = super::tests::saved_in(&mut memory);
            let original = reader.frames[reader_slot]
                .snapshot
                .as_ref()
                .unwrap()
                .object();
            let version = reader.frames[reader_slot]
                .snapshot
                .as_ref()
                .unwrap()
                .version();
            let managed = Range {
                address: 1 << 30,
                bytes: 16 << 30,
            };
            let root = Location {
                tier: Tier::Ram,
                address: 0x1000,
            };
            let mut tables = PageTables::<32>::new_in(root, managed, Tier::Ram).unwrap();
            let mut mmu = Mmu::default();
            let quiet = Quiescent::after_work_fence();
            let active = tables
                .map(&mut memory, &mut mmu, original, managed.address, &quiet)
                .unwrap()
                .finish(&mut tables, &mut mmu)
                .ok()
                .unwrap();
            assert_eq!(
                reader.start_restore(super::tests::work(), &[9, 10, 11], 7, 91),
                Ok(PrefixRestore::Pending(91))
            );
            let physical = memory.get(original).unwrap().location;
            let growth =
                KvBacking::reserve(&mut memory, Tier::Ram, 0x90200000, 2 << 20, 16384, 1).unwrap();
            let auxiliary = memory
                .allocate(MemoryKind::Program, Tier::Ram, 64 << 10, 4096)
                .unwrap();
            let mut idle = Vec::new();
            while memory.occupancy().1 > 4 {
                idle.push(
                    memory
                        .allocate(MemoryKind::Tensor, Tier::Ram, 4096, 4096)
                        .unwrap(),
                );
            }
            let before = mmu.words.clone();
            assert_eq!(
                tables
                    .map(&mut memory, &mut mmu, growth.object(), 4 << 30, &quiet)
                    .err(),
                Some(memory::Error::Capacity)
            );
            assert_eq!(
                mmu.words, before,
                "growth admission publishes no partial tables"
            );
            // Growth reclaims idle records. The live prefix's Object, radix
            // reader and mapping remain owned and unchanged throughout it.
            for id in idle.drain(..) {
                memory.free(id).unwrap();
            }
            let grown = tables
                .map(&mut memory, &mut mmu, growth.object(), 4 << 30, &quiet)
                .unwrap()
                .finish(&mut tables, &mut mmu)
                .ok()
                .unwrap();
            while memory.occupancy().1 > 1 {
                idle.push(
                    memory
                        .allocate(MemoryKind::Tensor, Tier::Ram, 4096, 4096)
                        .unwrap(),
                );
            }
            // Another Store's arena or shadow needs directory records next.
            // Neither optional refusal may fail that Store/Instance or take
            // the first Store's accepted reader.
            for role in ["command arena", "shadow"] {
                let before = mmu.words.clone();
                let error = tables
                    .map(&mut memory, &mut mmu, auxiliary, 8 << 30, &quiet)
                    .err()
                    .unwrap();
                assert_eq!(error, memory::Error::Capacity, "{role}");
                assert_eq!(
                    Frame::auxiliary_admission(Err((error, false)), !tables.uncertain()),
                    Err(Error::Capacity),
                    "{role} remains optional admission"
                );
                assert_eq!(mmu.words, before);
                assert!(!tables.uncertain());
                assert_eq!(reader.frames[reader_slot].entry.readers, 1);
                assert_eq!(
                    reader.frames[reader_slot]
                        .snapshot
                        .as_ref()
                        .unwrap()
                        .version(),
                    version
                );
                assert_eq!(
                    mmu.translate(root, active.virtual_address()),
                    Some(physical)
                );
                assert_eq!(memory.free(original), Err(memory::Error::Busy));
                assert!(reader.enabled);
            }
            writer.invalidate().unwrap();
            let mut op = Pending {
                kind: Kind::Save,
                slot: writer_slot,
                work: super::tests::work(),
                ticket: 92,
                cancelled: false,
                done: false,
                restore_error: None,
                published: false,
                source: Tier::Ram,
                started: clock(),
                mapped: 0,
                copied: 0,
                device_ns: 0,
                lease: None,
                transfer: None,
                step: None,
                completion: None,
                shadowed: false,
                ring: 0,
                committed: false,
                answered: false,
                current: None,
                mover: None,
                lent: None,
            };
            let refused = Frame::auxiliary_admission(Err((memory::Error::Capacity, false)), true);
            assert_eq!(
                Store::mapping_admission(&mut writer.frames[writer_slot], &mut op, refused),
                Ok(false)
            );
            assert!(op.done && !op.published && op.step.is_none());
            writer.pending = Some(op);
            assert_eq!(writer.poll_save(92), Ok(PrefixPublish::Skipped));
            assert!(writer.enabled && reader.enabled);
            assert_eq!(reader.frames[reader_slot].entry.readers, 1);
            // A real finish refusal or uncertain transaction remains owned;
            // no Skipped/Miss or completion is invented for it.
            assert_eq!(
                Frame::auxiliary_admission(Err((memory::Error::Capacity, true)), true),
                Err(Error::Engine)
            );
            assert_eq!(
                Frame::auxiliary_admission(Err((memory::Error::Capacity, false)), false),
                Err(Error::Engine)
            );
            assert_eq!(
                Frame::auxiliary_admission(Err((memory::Error::Uncertain, false)), true),
                Err(Error::Engine)
            );
            let op = reader.pending.as_mut().unwrap();
            op.release_prefix().unwrap();
            op.done = true;
            op.cancelled = true;
            assert_eq!(reader.poll_restore(91), Ok(PrefixRestore::Miss));
            for mapping in [grown, active] {
                tables
                    .unmap(&mut memory, &mut mmu, mapping, &quiet)
                    .ok()
                    .unwrap()
                    .finish(&mut memory, &mut tables, &mut mmu)
                    .ok()
                    .unwrap();
            }
            growth.retire(&mut memory).ok().unwrap();
            for id in idle {
                memory.free(id).unwrap();
            }
            memory.free(auxiliary).unwrap();
            reader.invalidate().unwrap();
            for store in [&mut reader, &mut writer] {
                memory
                    .free(store.frames[0].snapshot.take().unwrap().into_object())
                    .unwrap();
                memory.free(store.owner).unwrap();
            }
        }
    }
    #[test]
    fn exhausted_page_table_admission_skips_save_or_misses_restore_without_losing_the_reader() {
        unsafe {
            for restore in [false, true] {
                let (mut store, mut memory, slot) = super::tests::saved();
                let object = store.frames[slot].snapshot.as_ref().unwrap().object();
                let version = store.frames[slot].snapshot.as_ref().unwrap().version();
                let mut held = Vec::new();
                while let Ok(id) = memory.allocate(MemoryKind::Program, Tier::Ram, 4096, 4096) {
                    held.push(id)
                }
                let mut tables = PageTables::<16>::new(
                    Location {
                        tier: Tier::Ram,
                        address: 0x80000,
                    },
                    Range {
                        address: 0x4000000,
                        bytes: 0x800000,
                    },
                )
                .unwrap();
                let cause = tables
                    .map(
                        &mut memory,
                        &mut Unpublished,
                        object,
                        0x4000000,
                        &Quiescent::after_work_fence(),
                    )
                    .err()
                    .unwrap();
                assert_eq!(cause, memory::Error::Capacity);
                assert!(!tables.uncertain());
                if restore {
                    assert_eq!(
                        store.start_restore(super::tests::work(), &[9, 10, 11], 7, 31),
                        Ok(PrefixRestore::Pending(31))
                    );
                    assert_eq!(store.frames[slot].entry.readers, 1);
                } else {
                    store.invalidate().unwrap();
                    store.pending = Some(Pending {
                        kind: Kind::Save,
                        slot,
                        work: super::tests::work(),
                        ticket: 31,
                        cancelled: false,
                        done: false,
                        restore_error: None,
                        published: false,
                        source: Tier::Ram,
                        started: clock(),
                        mapped: 0,
                        copied: 0,
                        device_ns: 0,
                        lease: None,
                        transfer: None,
                        step: None,
                        completion: None,
                        shadowed: false,
                        ring: 0,
                        committed: false,
                        answered: false,
                        current: None,
                        #[cfg(feature = "kernel")]
                        mover: None,
                        #[cfg(feature = "kernel")]
                        lent: None,
                    });
                }
                let mut op = store.pending.take().unwrap();
                let result = Err(Frame::admission_error(cause, !tables.uncertain()));
                assert_eq!(
                    Store::mapping_admission(&mut store.frames[slot], &mut op, result),
                    Ok(false)
                );
                assert!(op.done);
                assert!(!op.published);
                assert!(op.step.is_none());
                assert!(op.transfer.is_none());
                store.pending = Some(op);
                if restore {
                    assert_eq!(store.poll_restore(31), Ok(PrefixRestore::Miss));
                    assert_eq!(store.frames[slot].entry.readers, 0);
                    assert_eq!(
                        store.frames[slot].snapshot.as_ref().unwrap().version(),
                        version
                    );
                    assert_eq!(
                        store.start_restore(super::tests::work(), &[9, 10, 11], 7, 32),
                        Ok(PrefixRestore::Pending(32))
                    );
                    assert_eq!(
                        store.frames[slot].entry.readers, 1,
                        "a fresh lookup still owns the original Snapshot"
                    );
                    let op = store.pending.as_mut().unwrap();
                    op.release_prefix().unwrap();
                    op.done = true;
                    op.cancelled = true;
                    assert_eq!(store.poll_restore(32), Ok(PrefixRestore::Miss));
                } else {
                    assert_eq!(store.poll_save(31), Ok(PrefixPublish::Skipped));
                }
                // Uncertain storage keeps the ticket/reader pending; a capacity
                // label cannot manufacture a known-unpublished MMU transaction.
                let mut op = Pending {
                    kind: Kind::Save,
                    slot,
                    work: super::tests::work(),
                    ticket: 33,
                    cancelled: false,
                    done: false,
                    restore_error: None,
                    published: false,
                    source: Tier::Ram,
                    started: clock(),
                    mapped: 0,
                    copied: 0,
                    device_ns: 0,
                    lease: None,
                    transfer: None,
                    step: None,
                    completion: None,
                    shadowed: false,
                    ring: 0,
                    committed: false,
                    answered: false,
                    current: None,
                    #[cfg(feature = "kernel")]
                    mover: None,
                    #[cfg(feature = "kernel")]
                    lent: None,
                };
                assert_eq!(
                    Store::mapping_admission(
                        &mut store.frames[slot],
                        &mut op,
                        Err(Frame::admission_error(cause, false))
                    ),
                    Err(Error::Engine)
                );
                assert!(!op.done);
                for id in held {
                    memory.free(id).unwrap();
                }
                memory.free(object).unwrap();
                memory.free(store.owner).unwrap();
            }
        }
    }
}

#[cfg(all(test, feature = "kernel"))]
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
                store.frames[slot].mapping.id = Some(object);
                if restore {
                    assert_eq!(
                        store.start_restore(super::tests::work(), &[9, 10, 11], 7, 41),
                        Ok(PrefixRestore::Pending(41))
                    );
                    let op = store.pending.as_mut().unwrap();
                    op.release_prefix().unwrap();
                    op.done = true;
                    assert_eq!(store.poll_restore(41), Ok(PrefixRestore::Pending(41)));
                } else {
                    store.pending = Some(Pending {
                        kind: Kind::Save,
                        slot,
                        work: super::tests::work(),
                        ticket: 41,
                        cancelled: false,
                        done: true,
                        restore_error: None,
                        published: true,
                        source: Tier::Ram,
                        started: clock(),
                        mapped: 0,
                        copied: 0,
                        device_ns: 0,
                        lease: None,
                        transfer: None,
                        step: None,
                        completion: None,
                        shadowed: false,
                        ring: 0,
                        committed: false,
                        answered: false,
                        current: None,
                        #[cfg(feature = "kernel")]
                        mover: None,
                        #[cfg(feature = "kernel")]
                        lent: None,
                    });
                    assert_eq!(store.poll_save(41), Ok(PrefixPublish::Pending(41)));
                }
                assert!(store.frames[slot].mapping.has_ownership());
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
                store.frames[slot].mapping.id = None;
                if restore {
                    assert_eq!(
                        store.poll_restore(41),
                        Ok(PrefixRestore::Restored(PrefixReceipt {
                            consumed: 2,
                            source: Tier::Ram
                        }))
                    );
                } else {
                    assert_eq!(store.poll_save(41), Ok(PrefixPublish::Published));
                }
                assert_eq!(
                    store.start_restore(super::tests::work(), &[9, 10, 11], 7, 43),
                    Ok(PrefixRestore::Pending(43))
                );
                assert_eq!(store.frames[slot].entry.readers, 1);
                let op = store.pending.as_mut().unwrap();
                op.release_prefix().unwrap();
                op.done = true;
                op.cancelled = true;
                assert_eq!(store.poll_restore(43), Ok(PrefixRestore::Miss));
                store.invalidate().unwrap();
                memory.free(object).unwrap();
                memory.free(store.owner).unwrap();
            }
        }
    }
}
