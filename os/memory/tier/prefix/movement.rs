// SPDX-License-Identifier: MIT
//! The existing Store's frame/reader handoff to a caller-owned disk Step.
//! Transport, namespace, allocator and scheduling stay with their original owners.
use super::*;
use crate::{
    disk::{BlockQueue, MoveStatus},
    memory::{tier::Migration, Lease, ObjectMemory, Range},
};
use core::pin::Pin;

pub(super) struct Moving {
    pub(super) slot: usize,
    pub(super) readback: bool,
}
// A radix placement label, not an allocation/pin or a reconstructed address.
// Migration requires distinct source/destination labels while the original
// Snapshot Object (including its generation) remains the physical authority.
pub(super) fn backing(object: ObjectId, tier: Tier) -> u64 {
    ((tier as u64) << 33) | (u64::from(object.slot) + 1)
}

impl Store {
    /// Accounting for the caller's admitted cache medium. This number grants
    /// no write authority; CacheQueue and the original ObjectMemory do that.
    pub fn disk_budget(&mut self, bytes: u64) {
        self.disk_limit = bytes;
        for scope in &mut self.scopes {
            scope.cache.capacity[Tier::Disk as usize] = bytes;
        }
    }
    /// One unleased RAM Snapshot eligible for the owner's placement decision.
    pub fn spill_candidate(&self) -> Option<ObjectId> {
        if self.pending.is_some() || self.disk_busy() {
            return None;
        }
        self.frames
            .iter()
            .find(|f| {
                f.valid
                    && !f.entry.cache.is_null()
                    && f.entry.readers == 0
                    && f.entry.backing.tier == Tier::Ram as u32
                    && f.snapshot.is_some()
            })
            .and_then(|f| f.snapshot.as_ref().map(Snapshot::object))
    }
    /// Reserve the physical Move and radix transition together. `source` is
    /// the original RamBuffer's pin, already detached from every GPU mapping.
    /// # Safety
    /// Retain Store, Snapshot/Entry and pinned Migration through drainage or
    /// reset. The one owner excludes all old CPU/GPU users and services this
    /// same disk Step before poll() can access the relocated frame again.
    pub unsafe fn begin_spill<Q: BlockQueue, const O: usize, const R: usize>(
        &mut self,
        mut io: Pin<&mut Migration<Q>>,
        memory: &mut ObjectMemory<O, R>,
        object: ObjectId,
        source: &mut Option<Lease>,
        namespace: Range,
        step: u64,
    ) -> Result<()> {
        if self.pending.is_some() || self.disk_busy() {
            return Err(Error::State);
        }
        let slot = self
            .frames
            .iter()
            .position(|f| f.snapshot.as_ref().is_some_and(|s| s.object() == object))
            .ok_or(Error::Stale)?;
        let f = &mut *self.frames[slot];
        if !f.valid || f.buffer.is_some() || !f.refs.is_empty() {
            return Err(Error::State);
        }
        #[cfg(feature = "kernel")]
        if f.mapping_retained() {
            return Err(Error::State);
        }
        f.planned = true; // The detached original pin still consumes RAM.
        let entry = f.entry();
        let result = io.as_mut().begin(
            memory,
            f.snapshot.as_ref().unwrap(),
            entry,
            source,
            Tier::Disk,
            Some(namespace),
            4096,
            backing(object, Tier::Disk),
            step,
        );
        if result.is_ok() || io.status() == Some(MoveStatus::Quarantined) {
            self.moving = Some(Moving {
                slot,
                readback: false,
            });
        }
        result
    }
    /// Exchange the exact Store lookup lease for readback; never look up the
    /// key again or manufacture another reader. The model transfer stays pending.
    /// # Safety
    /// Same stable-owner/transport contract as begin_spill. No CPU alias of a
    /// disk Object exists. RAM publication and remapping precede model restore.
    pub unsafe fn begin_readback<Q: BlockQueue, const O: usize, const R: usize>(
        &mut self,
        mut io: Pin<&mut Migration<Q>>,
        memory: &mut ObjectMemory<O, R>,
        within: Option<Range>,
        step: u64,
    ) -> Result<()> {
        if self.disk_busy() {
            return Err(Error::State);
        }
        let op = self
            .pending
            .as_mut()
            .filter(|op| op.kind == Kind::Restore && !op.done && op.step.is_none())
            .ok_or(Error::State)?;
        let f = &mut *self.frames[op.slot];
        if op.source != Tier::Disk || f.buffer.is_some() || !f.refs.is_empty() {
            return Err(Error::State);
        }
        let object = f.snapshot.as_ref().ok_or(Error::State)?.object();
        let mut reader = Some(op.lease.take().ok_or(Error::State)?.into_raw());
        let result = io.as_mut().begin_for_read(
            memory,
            f.snapshot.as_ref().unwrap(),
            &mut reader,
            within,
            4096,
            backing(object, Tier::Ram),
            step,
        );
        if let Some(reader) = reader {
            op.lease = Some(index::PrefixLease::from_raw(reader));
        } else {
            f.planned = true;
            self.moving = Some(Moving {
                slot: op.slot,
                readback: true,
            });
        }
        result
    }
    /// One tick of the owner's original disk Step. Flush/data fences, radix
    /// accounting and physical publication come from Migration/ObjectMove.
    /// # Safety
    /// Same retained originals and original ObjectMemory as begin. Unknown
    /// ownership leaves moving/reader state intact for recovery.
    pub unsafe fn poll_migration<Q: BlockQueue, const O: usize, const R: usize>(
        &mut self,
        mut io: Pin<&mut Migration<Q>>,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<MoveStatus> {
        let moving = self.moving.as_ref().ok_or(Error::State)?;
        let status = io.as_mut().poll(memory)?;
        if matches!(status, MoveStatus::Pending | MoveStatus::Quarantined) {
            return Ok(status);
        }
        let slot = moving.slot;
        let f = &mut *self.frames[slot];
        let current = memory
            .get(f.snapshot.as_ref().ok_or(Error::State)?.object())
            .map_err(|_| Error::Stale)?;
        // A refused/cancelled spill and successful readback still consume RAM
        // even before the original RamBuffer owner is reconstructed.
        f.planned = current.location.tier == Tier::Ram;
        if moving.readback {
            let op = self
                .pending
                .as_mut()
                .filter(|op| op.slot == slot)
                .ok_or(Error::State)?;
            if op.lease.is_some() {
                return Err(Error::State);
            }
            let reader = io.as_mut().take_reader()?.ok_or(Error::State)?;
            op.lease = Some(index::PrefixLease::from_raw(reader));
            if status != MoveStatus::Committed {
                op.cancelled = true;
            }
        }
        self.moving = None;
        Ok(status)
    }
    /// Retire the actual existing GPU mapping while keeping the valid Snapshot.
    /// # Safety
    /// The owner joined all old model users. This is the original MMU Step,
    /// not evidence that a CPU/DMA alias has drained merely because it is empty.
    #[cfg(feature = "kernel")]
    pub unsafe fn unmap_for_spill(
        &mut self,
        object: ObjectId,
        space: &mut Space<'_>,
        serial: &mut u64,
    ) -> Result<bool> {
        if self.pending.is_some() || self.moving.is_some() {
            return Err(Error::State);
        }
        let f = self
            .frames
            .iter_mut()
            .find(|f| f.snapshot.as_ref().is_some_and(|s| s.object() == object))
            .ok_or(Error::Stale)?;
        if !f.valid || f.entry.readers != 0 || !f.refs.is_empty() {
            return Err(Error::State);
        }
        f.retire_mapping(space, serial)
    }
    /// Give the disk Step the original RAM pin after actual mapping retirement.
    /// Admission refusal returns this same pin for RamBuffer::from_lease.
    /// # Safety
    /// All CPU/GPU/DMA aliases are joined; retain the returned pin on refusal.
    #[cfg(feature = "kernel")]
    pub unsafe fn take_spill_pin(&mut self, object: ObjectId) -> Result<Lease> {
        if self.pending.is_some() || self.disk_busy() {
            return Err(Error::State);
        }
        let f = self
            .frames
            .iter_mut()
            .find(|f| f.snapshot.as_ref().is_some_and(|s| s.object() == object))
            .ok_or(Error::Stale)?;
        if !f.valid || f.entry.readers != 0 || !f.refs.is_empty() || f.mapping_retained() {
            return Err(Error::State);
        }
        match f.buffer.take().ok_or(Error::State)?.into_lease() {
            Ok(pin) => {
                f.planned = true;
                Ok(pin)
            }
            Err((_, buffer)) => {
                f.buffer = Some(buffer);
                Err(Error::State)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{disk::CacheQueue, memory::Kind as MemoryKind, step::Posted};
    use alloc::collections::VecDeque;
    use std::{cell::Cell, rc::Rc};
    const BASE: u64 = 2 << 48;
    struct Queue {
        pending: VecDeque<bool>,
        flush: Rc<Cell<bool>>,
    }
    impl BlockQueue for Queue {
        fn max_in_flight(&self) -> usize {
            4
        }
        fn validate(&self, at: u64, bytes: u64) -> Result<()> {
            if bytes != 0 && at.checked_add(bytes).is_some_and(|end| end <= 1 << 17) {
                Ok(())
            } else {
                Err(Error::Invalid)
            }
        }
        fn validate_write(&self, at: u64, bytes: u64) -> Result<()> {
            self.validate(at, bytes)
        }
        fn max_bytes(&self, _: u64, _: u64, bytes: u32) -> u32 {
            bytes.min(4096)
        }
        fn max_write_bytes(&self, _: u64, _: u64, bytes: u32) -> u32 {
            bytes.min(4096)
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
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            match self.pending.front() {
                None => Ok(None),
                Some(true) if !self.flush.get() => Ok(None),
                _ => {
                    self.pending.pop_front();
                    Ok(Some(Ok(())))
                }
            }
        }
    }
    #[test]
    fn store_uses_original_snapshot_object_and_lookup_reader_across_disk_flush_and_readback() {
        unsafe {
            let (mut store, mut memory, slot) = super::super::tests::saved();
            let namespace = Range {
                address: BASE,
                bytes: 1 << 17,
            };
            store.disk_budget(namespace.bytes);
            let flush = Rc::new(Cell::new(false));
            let queue = CacheQueue::admit(
                Queue {
                    pending: VecDeque::new(),
                    flush: flush.clone(),
                },
                namespace,
                &mut memory,
            )
            .ok()
            .unwrap();
            let mut io = Box::pin(Migration::new(queue, 4 << 20).unwrap());
            let object = store.frames[slot].snapshot.as_ref().unwrap().object();
            let original = memory.get(object).unwrap();
            let version = store.frames[slot].snapshot.as_ref().unwrap().version();
            assert_eq!(
                original.bytes & 511,
                0,
                "Store frame Object must be sector aligned, actual bytes={}",
                original.bytes
            );
            let work = Work {
                handle: crate::Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 31,
                position: 0,
                count: 3,
                token: 0,
            };
            let entry = store.frames[slot].entry();
            let mut pin = Some(memory.pin(object).unwrap());
            assert_eq!(store.spill_candidate(), Some(object));
            store
                .begin_spill(io.as_mut(), &mut memory, object, &mut pin, namespace, 71)
                .unwrap();
            assert!(pin.is_none());
            assert!(store.spill_candidate().is_none());
            for _ in 0..24 {
                assert_eq!(
                    store.poll_migration(io.as_mut(), &mut memory).unwrap(),
                    MoveStatus::Pending
                );
            }
            assert_eq!(
                memory.get(object).unwrap().location.tier,
                Tier::Ram,
                "write completion alone is not the flush fence"
            );
            assert_eq!(
                store.start_restore(work, &[9, 10, 11], 7, 80),
                Ok(PrefixRestore::Miss)
            );
            assert_eq!(
                store.invalidate(),
                Err(Error::State),
                "original metadata cannot be removed while a Move owns it"
            );
            flush.set(true);
            loop {
                if store.poll_migration(io.as_mut(), &mut memory).unwrap() == MoveStatus::Committed
                {
                    break;
                }
            }
            assert_eq!(memory.get(object).unwrap().location.tier, Tier::Disk);
            assert_eq!((*entry).backing.tier, Tier::Disk as u32);
            assert_eq!(
                store.frames[slot].snapshot.as_ref().unwrap().version(),
                version
            );
            assert!(!store.frames[slot].planned);
            // Occupy the former RAM range: readback must keep the Object identity
            // even when its physical destination changes.
            let blocker = memory
                .allocate(MemoryKind::Program, Tier::Ram, original.bytes, 4096)
                .unwrap();
            assert_eq!(
                store.start_restore(work, &[9, 10, 11], 7, 81),
                Ok(PrefixRestore::Pending(81))
            );
            let epoch = store.pending.as_ref().unwrap().lease.as_ref().unwrap().epoch();
            store
                .begin_readback(io.as_mut(), &mut memory, None, 82)
                .unwrap();
            assert!(store.pending.as_ref().unwrap().lease.is_none());
            assert_eq!(store.poll_restore(81), Ok(PrefixRestore::Pending(81)));
            loop {
                if store.poll_migration(io.as_mut(), &mut memory).unwrap() == MoveStatus::Committed
                {
                    break;
                }
            }
            let current = memory.get(object).unwrap();
            assert_eq!(current.location.tier, Tier::Ram);
            assert_ne!(current.location.address, original.location.address);
            let op = store.pending.as_mut().unwrap();
            assert_eq!(op.lease.as_ref().unwrap().entry(), entry);
            assert!(op.lease.as_ref().unwrap().epoch() > epoch);
            assert_eq!((*entry).readers, 1);
            assert_eq!(op.source, Tier::Disk);
            assert!(
                store.frames[slot].planned,
                "RAM readback bytes remain charged before remapping"
            );
            // Only emulate the later model RESTORE's own completion. Disk drainage
            // above must not publish a Request Version or complete this operation.
            assert_eq!(store.poll_restore(81), Ok(PrefixRestore::Pending(81)));
            let op = store.pending.as_mut().unwrap();
            op.release_prefix().unwrap();
            op.done = true;
            assert_eq!(
                store.poll_restore(81),
                Ok(PrefixRestore::Restored(PrefixReceipt {
                    consumed: 2,
                    source: Tier::Disk
                }))
            );
            store.invalidate().unwrap();
            memory.free(blocker).unwrap();
            memory
                .free(store.frames[slot].snapshot.take().unwrap().into_object())
                .unwrap();
            memory.free(store.owner).unwrap();
        }
    }
    #[test]
    fn readback_admission_refusal_returns_the_same_store_reader() {
        unsafe {
            let (mut store, mut memory, slot) = super::super::tests::saved();
            let namespace = Range {
                address: BASE,
                bytes: 1 << 17,
            };
            store.disk_budget(namespace.bytes);
            let queue = CacheQueue::admit(
                Queue {
                    pending: VecDeque::new(),
                    flush: Rc::new(Cell::new(true)),
                },
                namespace,
                &mut memory,
            )
            .ok()
            .unwrap();
            let mut io = Box::pin(Migration::new(queue, 4 << 20).unwrap());
            let object = store.frames[slot].snapshot.as_ref().unwrap().object();
            let mut pin = Some(memory.pin(object).unwrap());
            store
                .begin_spill(io.as_mut(), &mut memory, object, &mut pin, namespace, 71)
                .unwrap();
            loop {
                if store.poll_migration(io.as_mut(), &mut memory).unwrap() == MoveStatus::Committed
                {
                    break;
                }
            }
            let work = Work {
                handle: crate::Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 31,
                position: 0,
                count: 3,
                token: 0,
            };
            store.start_restore(work, &[9, 10, 11], 7, 81).unwrap();
            let entry = store.pending.as_ref().unwrap().lease.as_ref().unwrap().entry();
            let epoch = store.pending.as_ref().unwrap().lease.as_ref().unwrap().epoch();
            assert_eq!(
                store.begin_readback(
                    io.as_mut(),
                    &mut memory,
                    Some(Range {
                        address: 1,
                        bytes: 1
                    }),
                    82
                ),
                Err(Error::Capacity)
            );
            assert!(store.moving.is_none());
            assert_eq!(store.pending.as_ref().unwrap().lease.as_ref().unwrap().entry(), entry);
            assert_eq!(store.pending.as_ref().unwrap().lease.as_ref().unwrap().epoch(), epoch);
            assert_eq!((*entry).readers, 1);
            store.cancel(81).unwrap();
            let op = store.pending.as_mut().unwrap();
            op.release_prefix().unwrap();
            op.done = true;
            assert_eq!(store.poll_restore(81), Ok(PrefixRestore::Miss));
            store.invalidate().unwrap();
            memory
                .free(store.frames[slot].snapshot.take().unwrap().into_object())
                .unwrap();
            memory.free(store.owner).unwrap();
        }
    }
}
