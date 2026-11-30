// SPDX-License-Identifier: MIT
//! One caller-owned writable medium, lent to the original prefix Store.
//! Its queue and Migration remain stationary across owner/Store handoffs.
use super::{Kind, Store};
use crate::{
    disk::{BlockQueue, CacheQueue, MoveStatus},
    memory::{tier::Migration, Lease, ObjectId, ObjectMemory, Range},
    Error, Result,
};
use alloc::boxed::Box;
use core::pin::Pin;

/// Engine and its selected Store retain this binding through frames and accepted I/O.
/// This is an owned transport port, not another cache index or service loop.
#[must_use = "Retain the queue, pinned Migration and original Store through data/flush drainage or reset"]
pub(crate) struct Medium<Q> {
    namespace: Range,
    io: Pin<Box<Migration<CacheQueue<Q>>>>,
    active: Option<ObjectId>,
    started_ns: Option<u64>,
    instance: u64,
    #[cfg(feature = "kernel")]
    returned: Option<Lease>,
}
impl<Q: BlockQueue> Medium<Q> {
    /// Validate transport geometry before adding its exclusive namespace to
    /// the same ObjectMemory used by RAM frames. No command is posted here.
    pub fn admit<const O: usize, const R: usize>(
        queue: Q,
        namespace: Range,
        memory: &mut ObjectMemory<O, R>,
        max_bytes: u32,
    ) -> Result<Self> {
        if max_bytes == 0 || queue.max_in_flight() == 0 {
            return Err(Error::Invalid);
        }
        let queue = CacheQueue::admit(queue, namespace, memory).map_err(|(error, _)| error)?;
        let io = Box::pin(Migration::new(queue, max_bytes)?);
        Ok(Self {
            namespace,
            io,
            active: None,
            started_ns: None,
            instance: 0,
            #[cfg(feature = "kernel")]
            returned: None,
        })
    }
    pub fn namespace(&self) -> Range {
        self.namespace
    }
    pub fn active_owner(&self) -> Option<ObjectId> {
        self.active
    }
    /// Rotate from the Store that actually last owned THIS medium. Engine
    /// supplies traversal/waiting facts; Memory keeps the one handoff cursor
    /// already carried by its transport, with no registry or second scheduler.
    pub(crate) fn next_store(
        &self,
        next: impl FnMut(u64) -> Option<u64>,
        waiting: impl FnMut(u64) -> bool,
    ) -> Option<u64> {
        next_prefix_store(self.instance, next, waiting)
    }
    fn available(&self) -> Result<()> {
        if self.active.is_some() {
            Err(Error::State)
        } else {
            Ok(())
        }
    }
    /// Only idle transport moves between Stores. A selected MMU retirement,
    /// pending disk reader or uncertain pin still belongs to this Store.
    fn can_lend(&self, store: &Store) -> bool {
        #[cfg(feature = "kernel")]
        if self.returned.is_some() {
            return false;
        }
        self.active.is_none() && !store.disk_busy() && Self::restore_object(store).is_none()
    }
    /// The caller retired the original GPU mapping and detached its same RAM
    /// pin. Refusal leaves that pin with the caller; accepted uncertainty keeps
    /// the binding and Store paired until their original ownership is known.
    /// # Safety
    /// The same original Store/Snapshot/Entry and memory table stay live and
    /// serialized with all model users until the terminal Move/reset.
    pub unsafe fn spill<const O: usize, const R: usize>(
        &mut self,
        store: &mut Store,
        memory: &mut ObjectMemory<O, R>,
        object: ObjectId,
        pin: &mut Option<Lease>,
        step: u64,
    ) -> Result<()> {
        self.available()?;
        store.disk_budget(self.namespace.bytes);
        let started = move_now_ns();
        let result = store.begin_spill(self.io.as_mut(), memory, object, pin, self.namespace, step);
        if store.moving.is_some() {
            self.active = Some(store.owner);
            self.started_ns = Some(started);
        }
        result
    }
    /// Use the exact pending disk lookup reader; no second lookup or new
    /// model restore is introduced by binding the queue.
    /// # Safety
    /// Same original-owner contract as spill.
    pub unsafe fn readback<const O: usize, const R: usize>(
        &mut self,
        store: &mut Store,
        memory: &mut ObjectMemory<O, R>,
        within: Option<Range>,
        step: u64,
    ) -> Result<()> {
        self.available()?;
        let started = move_now_ns();
        let result = store.begin_readback(self.io.as_mut(), memory, within, step);
        if store.moving.is_some() {
            self.active = Some(store.owner);
            self.started_ns = Some(started);
        }
        result
    }
    /// One pass of the existing Image owner. A different Store cannot poll,
    /// cancel or take over this queue while an earlier Store still owns I/O.
    /// # Safety
    /// Same originals/serialized table as the accepted operation.
    pub unsafe fn poll<const O: usize, const R: usize>(
        &mut self,
        store: &mut Store,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<MoveStatus> {
        if self.active != Some(store.owner) {
            return Err(Error::State);
        }
        let moving = store.moving.as_ref().ok_or(Error::State)?;
        let frame = &store.frames[moving.slot];
        let object = frame.snapshot.as_ref().ok_or(Error::State)?.object();
        let bytes = frame.frame.bytes;
        let readback = moving.readback;
        let status = store.poll_migration(self.io.as_mut(), memory)?;
        if status == MoveStatus::Committed {
            record_move(self.instance, object, bytes, readback, self.started_ns);
        }
        if !matches!(status, MoveStatus::Pending | MoveStatus::Quarantined) {
            self.active = None;
            self.started_ns = None;
        }
        Ok(status)
    }
    /// Cancellation requests drainage; it does not hand the binding to another
    /// Store or release the original reader before the terminal data fence.
    pub fn cancel(&mut self, store: &Store) -> Result<()> {
        if self.active != Some(store.owner) {
            return Err(Error::State);
        }
        self.io.as_mut().cancel()
    }
    /// The owner's next readback demand, not a reconstructed memory alias.
    pub fn restore_object(store: &Store) -> Option<ObjectId> {
        let op = store.pending.as_ref()?;
        if op.kind != Kind::Restore || op.done || op.cancelled || op.step.is_some() {
            return None;
        }
        let f = &store.frames[op.slot];
        (f.entry.backing.tier == crate::memory::Tier::Disk as u32)
            .then(|| f.snapshot.as_ref().map(|s| s.object()))
            .flatten()
    }
}
fn move_now_ns() -> u64 {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        unsafe { crate::platform::envelope::role_now_ns() }
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    {
        0
    }
}
fn record_move(instance: u64, object: ObjectId, bytes: u64, readback: bool, started: Option<u64>) {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    unsafe {
        use crate::platform::envelope::{role_hex, write_str};
        write_str(c"ROLE_PREFIX_MOVE committed instance=".as_ptr().cast());
        role_hex(instance);
        write_str(c" object=".as_ptr().cast());
        role_hex(u64::from(object.slot));
        write_str(c" generation=".as_ptr().cast());
        role_hex(u64::from(object.generation));
        write_str(c" bytes=".as_ptr().cast());
        role_hex(bytes);
        if let Some(started) = started {
            // Same calibrated clock around admission through data/flush
            // completion. Includes owner polling; excludes MMU detach/restore.
            let ended = move_now_ns();
            write_str(c" begin_ns=".as_ptr().cast());
            role_hex(started);
            write_str(c" committed_ns=".as_ptr().cast());
            role_hex(ended);
            write_str(c" elapsed_ns=".as_ptr().cast());
            role_hex(ended.saturating_sub(started));
        }
        write_str(
            if readback {
                c" from=disk to=ram; original_disk_step\n"
            } else {
                c" from=ram to=disk; original_disk_step\n"
            }
            .as_ptr()
            .cast(),
        );
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    let _ = (instance, object, bytes, readback, started);
}
#[cfg(feature = "kernel")]
impl Medium<crate::disk::virtio_blk::ModelDisk> {}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{
        memory::{
            state::prefix::{self as index, PrefixRestore},
            Kind as ObjectKind, Tier,
        },
        step::Posted,
        Handle, Work,
    };
    use alloc::{collections::VecDeque, vec::Vec};
    use std::{cell::Cell, rc::Rc};
    const BASE: u64 = 2 << 48;
    struct Queue {
        pending: VecDeque<bool>,
        flush: Rc<Cell<bool>>,
        polls: Rc<Cell<u32>>,
    }
    impl BlockQueue for Queue {
        fn max_in_flight(&self) -> usize {
            4
        }
        fn validate_write(&self, at: u64, bytes: u64) -> Result<()> {
            if bytes != 0 && at.checked_add(bytes).is_some_and(|end| end <= 1 << 17) {
                Ok(())
            } else {
                Err(Error::Invalid)
            }
        }
        fn post(&mut self, _: u64, _: u64, _: u32) -> Result<Posted> {
            self.pending.push_back(false);
            Ok(Posted::Accepted)
        }
        fn post_write(&mut self, _: u64, _: u64, _: u32) -> Result<Posted> {
            self.pending.push_back(false);
            Ok(Posted::Accepted)
        }
        fn post_flush(&mut self) -> Result<Posted> {
            self.pending.push_back(true);
            Ok(Posted::Accepted)
        }
        fn max_write_bytes(&self, _: u64, _: u64, n: u32) -> u32 {
            n
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            self.polls.set(self.polls.get() + 1);
            if self
                .pending
                .front()
                .is_some_and(|flush| *flush && !self.flush.get())
            {
                return Ok(None);
            }
            Ok(self.pending.pop_front().map(|_| Ok(())))
        }
    }
    fn queue(flush: Rc<Cell<bool>>, polls: Rc<Cell<u32>>) -> Queue {
        Queue {
            pending: VecDeque::new(),
            flush,
            polls,
        }
    }
    #[test]
    fn bound_medium_preserves_queue_owner_and_reader_through_flush_and_readback() {
        unsafe {
            let (mut store, mut memory, slot) = super::super::tests::saved();
            let other_owner = memory
                .allocate(ObjectKind::Program, Tier::Ram, 4096, 4096)
                .unwrap();
            let mut other = Store::new();
            other
                .enable(other_owner, 9, store.identity.unwrap())
                .unwrap();
            let flush = Rc::new(Cell::new(false));
            let polls = Rc::new(Cell::new(0));
            let mut medium = Medium::admit(
                queue(flush.clone(), polls.clone()),
                Range {
                    address: BASE,
                    bytes: 1 << 17,
                },
                &mut memory,
                4096,
            )
            .unwrap();
            let original_address = &*medium.io as *const _ as usize;
            let object = store.frames[slot].snapshot.as_ref().unwrap().object();
            let version = store.frames[slot].snapshot.as_ref().unwrap().version();
            let mut pin = Some(memory.pin(object).unwrap());
            assert!(medium.can_lend(&store));
            medium
                .spill(&mut store, &mut memory, object, &mut pin, 71)
                .unwrap();
            assert!(pin.is_none());
            assert!(!medium.can_lend(&store));
            assert_eq!(medium.active_owner(), Some(store.owner));
            assert!(!medium.can_lend(&store), "pending flush retains the queue");
            assert_eq!(
                medium.namespace(),
                Range {
                    address: BASE,
                    bytes: 1 << 17
                }
            );
            let mut other_pin = Some(memory.pin(other_owner).unwrap());
            let count = polls.get();
            assert_eq!(
                medium.spill(&mut other, &mut memory, other_owner, &mut other_pin, 72),
                Err(Error::State)
            );
            assert!(other_pin.is_some());
            assert_eq!(medium.poll(&mut other, &mut memory), Err(Error::State));
            assert_eq!(medium.cancel(&other), Err(Error::State));
            assert_eq!(polls.get(), count);
            for _ in 0..12 {
                assert_eq!(
                    medium.poll(&mut store, &mut memory),
                    Ok(MoveStatus::Pending)
                );
            }
            assert_eq!(memory.get(object).unwrap().location.tier, Tier::Ram);
            assert_eq!(medium.active_owner(), Some(store.owner));
            // Move the containing handle while original pinned Step metadata lives.
            let mut holders = Vec::new();
            holders.push(medium);
            holders.reserve(12);
            let medium = &mut holders[0];
            assert_eq!(&*medium.io as *const _ as usize, original_address);
            flush.set(true);
            for _ in 0..32 {
                if medium.poll(&mut store, &mut memory) == Ok(MoveStatus::Committed) {
                    break;
                }
            }
            assert_eq!(medium.active_owner(), None);
            assert_eq!(memory.get(object).unwrap().location.tier, Tier::Disk);
            assert!(
                medium.can_lend(&store),
                "an idle disk Snapshot retains no transport"
            );
            let work = Work {
                handle: Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 31,
                position: 0,
                count: 3,
                token: 0,
            };
            assert_eq!(
                store.start_restore(work, &[9, 10, 11], 7, 81),
                Ok(PrefixRestore::Pending(81))
            );
            assert_eq!(Medium::<Queue>::restore_object(&store), Some(object));
            #[cfg(feature = "kernel")]
            assert!(
                store.needs_cache(),
                "a queued disk restore asks boot for the actual medium before RAM access"
            );
            assert!(
                !medium.can_lend(&store),
                "the exact pending disk reader owns readback"
            );
            let entry = store.pending.as_ref().unwrap().lease.as_ref().unwrap().entry();
            let epoch = store.pending.as_ref().unwrap().lease.as_ref().unwrap().epoch();
            medium.readback(&mut store, &mut memory, None, 82).unwrap();
            assert!(store.pending.as_ref().unwrap().lease.is_none());
            assert!(
                store.frames[slot].planned,
                "accepted readback destination is charged before its fence"
            );
            assert_eq!(medium.poll(&mut other, &mut memory), Err(Error::State));
            for _ in 0..32 {
                if medium.poll(&mut store, &mut memory) == Ok(MoveStatus::Committed) {
                    break;
                }
            }
            assert_eq!(medium.active_owner(), None);
            assert_eq!(memory.get(object).unwrap().location.tier, Tier::Ram);
            assert!(
                medium.can_lend(&store),
                "RAM model restore needs no disk transport"
            );
            assert_eq!(
                Medium::<Queue>::restore_object(&store),
                None,
                "current physical backing decides, not original hit source"
            );
            assert_eq!(
                store.frames[slot].snapshot.as_ref().unwrap().version(),
                version
            );
            let op = store.pending.as_mut().unwrap();
            assert_eq!(op.lease.as_ref().unwrap().entry(), entry);
            assert!(op.lease.as_ref().unwrap().epoch() > epoch);
            assert_eq!(op.source, Tier::Disk);
            assert_eq!(store.poll_restore(81), Ok(PrefixRestore::Pending(81)));
            let op = store.pending.as_mut().unwrap();
            op.release_prefix().unwrap();
            op.done = true;
            assert!(matches!(
                store.poll_restore(81),
                Ok(PrefixRestore::Restored(_))
            ));
            memory.unpin(other_pin.take().unwrap()).unwrap();
            store.invalidate().unwrap();
            memory.free(object).unwrap();
            memory.free(other_owner).unwrap();
            memory.free(store.owner).unwrap();
        }
    }
    #[test]
    fn one_queue_serves_two_stores_without_aliasing_their_retained_snapshots() {
        unsafe {
            let (mut first, mut memory, a) = super::super::tests::saved();
            let (mut second, b) = super::super::tests::saved_in(&mut memory);
            let objects = [
                first.frames[a].snapshot.as_ref().unwrap().object(),
                second.frames[b].snapshot.as_ref().unwrap().object(),
            ];
            assert_ne!(first.owner, second.owner);
            assert_ne!(objects[0], objects[1]);
            let flush = Rc::new(Cell::new(true));
            let polls = Rc::new(Cell::new(0));
            let mut medium = Medium::admit(
                queue(flush, polls),
                Range {
                    address: BASE,
                    bytes: 1 << 17,
                },
                &mut memory,
                4096,
            )
            .unwrap();
            let address = &*medium.io as *const _ as usize;
            let mut locations = Vec::new();
            for (store, object) in [(&mut first, objects[0]), (&mut second, objects[1])] {
                assert!(medium.can_lend(store));
                let mut pin = Some(memory.pin(object).unwrap());
                medium
                    .spill(store, &mut memory, object, &mut pin, 71)
                    .unwrap();
                for _ in 0..32 {
                    if medium.poll(store, &mut memory) == Ok(MoveStatus::Committed) {
                        break;
                    }
                }
                assert!(medium.can_lend(store));
                let location = memory.get(object).unwrap().location;
                assert_eq!(location.tier, Tier::Disk);
                locations.push(location);
            }
            assert_ne!(
                locations[0].address, locations[1].address,
                "same namespace uses distinct original extents"
            );
            let work = Work {
                handle: Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 31,
                position: 0,
                count: 3,
                token: 0,
            };
            for (store, object) in [(&mut first, objects[0]), (&mut second, objects[1])] {
                assert_eq!(
                    store.start_restore(work, &[9, 10, 11], 7, 81),
                    Ok(PrefixRestore::Pending(81))
                );
                assert!(!medium.can_lend(store));
                medium.readback(store, &mut memory, None, 82).unwrap();
                for _ in 0..32 {
                    if medium.poll(store, &mut memory) == Ok(MoveStatus::Committed) {
                        break;
                    }
                }
                assert_eq!(
                    &*medium.io as *const _ as usize, address,
                    "same original pinned transport throughout"
                );
                assert_eq!(memory.get(object).unwrap().location.tier, Tier::Ram);
                let pending = store.pending.as_mut().unwrap();
                pending.release_prefix().unwrap();
                pending.done = true;
                let PrefixRestore::Restored(receipt) = store.poll_restore(81).unwrap() else {
                    panic!("missing original restore")
                };
                assert_eq!(receipt.consumed, 2);
                assert!(medium.can_lend(store));
                store.invalidate().unwrap();
                memory.free(object).unwrap();
                memory.free(store.owner).unwrap();
            }
        }
    }
    #[test]
    fn refused_geometry_changes_no_namespace_and_failed_move_admission_keeps_exact_pin() {
        unsafe {
            let (mut store, mut memory, slot) = super::super::tests::saved();
            let flush = Rc::new(Cell::new(true));
            let polls = Rc::new(Cell::new(0));
            let before = memory.stats(Tier::Disk);
            assert!(matches!(
                Medium::admit(
                    queue(flush.clone(), polls.clone()),
                    Range {
                        address: BASE,
                        bytes: 1 << 17
                    },
                    &mut memory,
                    0
                ),
                Err(Error::Invalid)
            ));
            assert_eq!(memory.stats(Tier::Disk), before);
            assert_eq!(polls.get(), 0);
            let mut medium = Medium::admit(
                queue(flush, polls.clone()),
                Range {
                    address: BASE,
                    bytes: 1 << 17,
                },
                &mut memory,
                4096,
            )
            .unwrap();
            let blocker = memory
                .allocate(ObjectKind::KvBlock, Tier::Disk, 1 << 17, 4096)
                .unwrap();
            let object = store.frames[slot].snapshot.as_ref().unwrap().object();
            let mut pin = Some(memory.pin(object).unwrap());
            assert_eq!(
                medium.spill(&mut store, &mut memory, object, &mut pin, 71),
                Err(Error::Capacity)
            );
            assert_eq!(memory.pinned(pin.as_ref().unwrap()).unwrap().id, object);
            assert_eq!(medium.active_owner(), None);
            assert!(store.moving.is_none());
            assert_eq!(polls.get(), 0);
            memory.free(blocker).unwrap();
            medium
                .spill(&mut store, &mut memory, object, &mut pin, 72)
                .unwrap();
            assert!(pin.is_none());
            medium.cancel(&store).unwrap();
            assert_eq!(medium.active_owner(), Some(store.owner));
            for _ in 0..32 {
                if medium.poll(&mut store, &mut memory) == Ok(MoveStatus::Cancelled) {
                    break;
                }
            }
            assert_eq!(medium.active_owner(), None);
            assert_eq!(memory.get(object).unwrap().location.tier, Tier::Ram);
            store.invalidate().unwrap();
            memory.free(object).unwrap();
            memory.free(store.owner).unwrap();
        }
    }
}

#[cfg(feature = "kernel")]
#[derive(Default)]
pub(super) struct Pass {
    pub progress: bool,
    pub blocked: bool,
}

#[cfg(feature = "kernel")]
impl Store {
    /// The boot hands the actual queue to one original Store. A refused bind
    /// returns the same medium; no hardware owner is silently discarded.
    pub(crate) fn bind_cache(
        &mut self,
        mut medium: Medium<crate::disk::virtio_blk::ModelDisk>,
        instance: u64,
    ) -> core::result::Result<(), (Error, Medium<crate::disk::virtio_blk::ModelDisk>)> {
        if !self.enabled
            || self.cache.is_some()
            || medium.available().is_err()
            || medium.returned.is_some()
        {
            return Err((Error::State, medium));
        }
        medium.instance = instance;
        self.disk_budget(medium.namespace().bytes);
        self.cache = Some(medium);
        Ok(())
    }
    pub(crate) fn lend_cache(&mut self) -> Option<Medium<crate::disk::virtio_blk::ModelDisk>> {
        if !self
            .cache
            .as_ref()
            .is_some_and(|medium| medium.can_lend(self))
        {
            return None;
        }
        self.cache.take()
    }
    pub(crate) fn needs_cache(&self) -> bool {
        self.enabled
            && self.cache.is_none()
            && (self.detaching.is_some()
                || Medium::<crate::disk::virtio_blk::ModelDisk>::restore_object(self).is_some()
                || self.bytes() > self.ram_capacity() && self.spill_candidate().is_some())
    }
    /// Queue one ordinary Move of an unleased saved RAM frame. Selection is
    /// data; the existing owner still performs MMU, write and flush Steps.
    pub(crate) fn request_spill(&mut self) -> Result<()> {
        // Boot offers the same queue's capacity to every enabled Store. A
        // queued selection may wait for its current owner to drain; it does
        // not acquire write authority until the actual Medium arrives.
        if self.disk_limit == 0 {
            return Err(Error::State);
        }
        if let Some(medium) = self.cache.as_ref() {
            medium.available()?;
        }
        self.select_spill()?;
        Ok(())
    }
    fn select_spill(&mut self) -> Result<ObjectId> {
        let object = self.spill_candidate().ok_or(Error::State)?;
        self.detaching = Some(object);
        Ok(object)
    }
    pub(super) unsafe fn service_cache(
        &mut self,
        space: &mut super::Space<'_>,
        serial: &mut u64,
        retired: bool,
    ) -> Result<Pass> {
        // A readback can be selected after boot's routing pass. Defer its RAM
        // alias/model restore until a later pass lends the actual transport.
        let Some(mut medium) = self.cache.take() else {
            return Ok(Pass {
                blocked: self.needs_cache(),
                ..Pass::default()
            });
        };
        let result = self.advance_cache(&mut medium, space, serial, retired);
        self.cache = Some(medium);
        result
    }
    unsafe fn advance_cache(
        &mut self,
        medium: &mut Medium<crate::disk::virtio_blk::ModelDisk>,
        space: &mut super::Space<'_>,
        serial: &mut u64,
        retired: bool,
    ) -> Result<Pass> {
        let mut pass = Pass::default();
        if medium.returned.is_some() {
            return Err(Error::Quarantined);
        }
        if medium.active_owner().is_some() {
            if retired || self.pending.as_ref().is_some_and(|p| p.cancelled) {
                medium.cancel(self)?;
            }
            let slot = self.moving.as_ref().ok_or(Error::State)?.slot;
            let status = crate::platform::objects::with_memory(|m| medium.poll(self, m))?;
            pass.progress = true;
            if matches!(status, MoveStatus::Pending | MoveStatus::Quarantined) {
                pass.blocked = true;
                return Ok(pass);
            }
            if status != MoveStatus::Committed {
                // Aborted spill returns the same Object to RAM after its data
                // users drain. Rebuild only its CPU owner, never a fresh frame.
                let frame = &mut self.frames[slot];
                if frame.entry.backing.tier == crate::memory::Tier::Ram as u32
                    && frame.buffer.is_none()
                {
                    let object = frame.snapshot.as_ref().ok_or(Error::State)?.object();
                    let buffer = super::RamBuffer::from_object(object, frame.frame.bytes)
                        .map_err(|_| Error::Quarantined)?;
                    frame.mapping.id = Some(object);
                    frame.buffer = Some(buffer);
                }
            }
        }
        if retired && self.detaching.is_none() {
            return Ok(pass);
        }
        if Medium::<crate::disk::virtio_blk::ModelDisk>::restore_object(self).is_some() {
            *serial = serial.checked_add(1).ok_or(Error::Capacity)?;
            match crate::platform::objects::with_memory(|m| medium.readback(self, m, None, *serial))
            {
                Ok(()) => {
                    pass.progress = true;
                    pass.blocked = true;
                    return Ok(pass);
                }
                Err(Error::Capacity) => {
                    // An unposted miss keeps its exact reader until the same
                    // model restore path releases it and admits normal prefill.
                    self.pending.as_mut().ok_or(Error::State)?.cancelled = true;
                    return Ok(pass);
                }
                Err(error) => return Err(error),
            }
        }
        // A pressure-selected frame stays unavailable to new lookup while
        // its original MMU retirement spans owner passes.
        let object = match self.detaching {
            Some(object) => object,
            None if self.pending.is_none() && self.bytes() > self.ram_capacity() => {
                match self.spill_candidate() {
                    Some(object) => {
                        self.detaching = Some(object);
                        object
                    }
                    None => return Ok(pass),
                }
            }
            None => return Ok(pass),
        };
        *serial = (*serial).max(1);
        if !self.unmap_for_spill(object, space, serial)? {
            pass.progress = true;
            pass.blocked = true;
            return Ok(pass);
        }
        self.detaching = None;
        if retired {
            pass.progress = true;
            return Ok(pass);
        }
        let mut pin = Some(self.take_spill_pin(object)?);
        *serial = serial.checked_add(1).ok_or(Error::Capacity)?;
        let result = crate::platform::objects::with_memory(|m| {
            medium.spill(self, m, object, &mut pin, *serial)
        });
        if let Some(pin) = pin {
            let frame = self
                .frames
                .iter_mut()
                .find(|f| f.snapshot.as_ref().is_some_and(|s| s.object() == object))
                .ok_or(Error::Stale)?;
            match super::RamBuffer::from_lease(pin) {
                Ok(buffer) => {
                    frame.mapping.id = Some(object);
                    frame.buffer = Some(buffer);
                }
                Err((_, pin)) => {
                    // Retain the original pin even if recovery cannot build a
                    // CPU owner; reset, never a guessed free, resolves it.
                    medium.returned = Some(pin);
                    return Err(Error::Quarantined);
                }
            }
        }
        match result {
            Ok(()) => {
                pass.progress = true;
                pass.blocked = true;
                Ok(pass)
            }
            Err(Error::Capacity) => Ok(pass),
            Err(error) => Err(error),
        }
    }
}

#[cfg(all(test, feature = "kernel"))]
mod detach_tests {
    use super::*;
    #[test]
    fn selected_spill_excludes_new_lookup_before_the_unmap_finishes() {
        let (mut store, mut memory, slot) = super::super::tests::saved();
        let object = store.frames[slot].snapshot.as_ref().unwrap().object();
        let work = crate::Work {
            handle: crate::Handle {
                slot: 0,
                generation: 1,
            },
            request: 31,
            position: 0,
            count: 3,
            token: 0,
        };
        assert_eq!(
            store.request_spill(),
            Err(Error::State),
            "no offered writable capacity grants no Move"
        );
        store.disk_budget(1 << 17);
        assert!(!store.needs_cache());
        assert_eq!(
            store.request_spill(),
            Ok(()),
            "selection may queue while another Store owns the medium"
        );
        assert_eq!(store.detaching, Some(object));
        assert!(store.needs_cache());
        assert!(store.spill_candidate().is_none());
        assert_eq!(
            store.start_restore(work, &[9, 10, 11], 7, 81),
            Ok(crate::memory::state::prefix::PrefixRestore::Miss)
        );
        assert!(store.pending.is_none());
        assert_eq!(store.invalidate(), Err(Error::State));
        assert_eq!(store.frames[slot].entry.readers, 0);
        assert_eq!(
            memory.get(object).unwrap().location.tier,
            crate::memory::Tier::Ram
        );
        store.detaching = None;
        store.invalidate().unwrap();
        memory.free(object).unwrap();
        memory.free(store.owner).unwrap();
    }
}

#[cfg(test)]
mod boot_namespace_tests {
    use super::*;
    use crate::memory::{Kind, Tier};
    use crate::step::Posted;
    struct Writable;
    impl BlockQueue for Writable {
        fn max_in_flight(&self) -> usize {
            4
        }
        fn validate_write(&self, _: u64, n: u64) -> Result<()> {
            if n <= 1 << 17 {
                Ok(())
            } else {
                Err(Error::Invalid)
            }
        }
        fn post(&mut self, _: u64, _: u64, _: u32) -> Result<Posted> {
            panic!("admission posts no IO")
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            panic!("admission polls no IO")
        }
    }
    #[test]
    fn cache_namespace_does_not_overlap_or_replace_the_pinned_boot_disk() {
        let mut memory = ObjectMemory::<8, 16>::new(71);
        let boot = Range {
            address: 0,
            bytes: 4096,
        };
        memory.add_range(Tier::Disk, boot).unwrap();
        let source = memory.import(Kind::Program, Tier::Disk, boot).unwrap();
        let pin = memory.pin(source).unwrap();
        assert!(matches!(
            Medium::admit(
                Writable,
                Range {
                    address: 0,
                    bytes: 1 << 17
                },
                &mut memory,
                4096
            ),
            Err(Error::Invalid)
        ));
        let cache = Medium::admit(
            Writable,
            Range {
                address: 2 << 48,
                bytes: 1 << 17,
            },
            &mut memory,
            4096,
        )
        .unwrap();
        assert_eq!(cache.namespace().address, 2 << 48);
        let retained = memory.pinned(&pin).unwrap();
        assert_eq!(retained.id, source);
        assert_eq!(retained.location.address, 0);
        assert_eq!(retained.bytes, 4096);
        memory.unpin(pin).unwrap();
        memory.free(source).unwrap();
    }
}

#[cfg(not(feature = "kernel"))]
impl Store {
    pub(crate) fn request_spill(&mut self) -> Result<()> {
        Err(Error::State)
    }
}

/// Registry links define traversal order; IDs only identify entries. A new
/// registration may prepend a larger ID while the previous Store keeps a disk
/// Snapshot. Include that cursor last after wrapping, regardless of its value.
fn next_prefix_store(
    cursor: u64,
    mut next: impl FnMut(u64) -> Option<u64>,
    mut waiting: impl FnMut(u64) -> bool,
) -> Option<u64> {
    for wrap in [false, true] {
        if wrap && cursor == 0 {
            break;
        }
        let mut after = if wrap { 0 } else { cursor };
        while let Some(id) = next(after) {
            after = id;
            if waiting(id) {
                return Some(id);
            }
            if wrap && id == cursor {
                break;
            }
        }
    }
    None
}

#[cfg(test)]
mod rotation_tests {
    use super::next_prefix_store;
    #[test]
    fn cache_readback_reaches_its_previous_store_after_a_new_registry_head() {
        // Boot registered0.6B=1 and8B=2; while2 retained its disk Snapshot,
        // Flash=3 became the newest head. next() follows these actual links.
        let links = [3, 2, 1];
        let next = |after| {
            if after == 0 {
                links.first().copied()
            } else {
                links
                    .iter()
                    .position(|id| *id == after)
                    .and_then(|at| links.get(at + 1))
                    .copied()
            }
        };
        assert_eq!(
            next_prefix_store(2, next, |id| id == 2),
            Some(2),
            "pending8B readback cannot be skipped by newer Flash3"
        );
        assert_eq!(
            next_prefix_store(2, next, |id| id != 2),
            Some(1),
            "registry successor goes before wrapped head"
        );
        assert_eq!(
            next_prefix_store(1, next, |_| true),
            Some(3),
            "end wraps to actual head"
        );
        assert_eq!(next_prefix_store(3, next, |_| true), Some(2));
        assert_eq!(
            next_prefix_store(99, next, |id| id == 2),
            Some(2),
            "retired cursor wraps from head"
        );
        let mut visited = alloc::vec::Vec::new();
        assert_eq!(
            next_prefix_store(2, next, |id| {
                visited.push(id);
                false
            }),
            None
        );
        assert_eq!(
            visited,
            [1, 3, 2],
            "each registered Store visited once; cursor is last"
        );
        visited.clear();
        assert_eq!(
            next_prefix_store(0, next, |id| {
                visited.push(id);
                false
            }),
            None
        );
        assert_eq!(
            visited, links,
            "an initial idle scan visits the head only once"
        );
        assert_eq!(next_prefix_store(0, |_| None, |_| true), None);
    }
}
