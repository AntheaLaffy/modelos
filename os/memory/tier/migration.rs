// SPDX-License-Identifier: MIT
//! Join the original radix accounting to the original ObjectMove. The Image
//! owner retires all GPU mappings before handing this operation the sole pin;
//! it remaps the actual RAM destination before a model can restore its state.
use crate::{
    disk::{BlockQueue, MoveStatus, ObjectMove},
    memory::{
        self,
        state::prefix::{snapshot::Snapshot, Backing, Entry, MoveItem, MoveOp, PrefixLease},
        Lease, ObjectMemory, Range, Tier,
    },
    Error, Result,
};
use core::pin::Pin;

/// Stationary metadata for one frame move. It holds no second cache, allocator
/// or transport and adds no polling loop. The existing owner calls one tick.
#[must_use = "Retain active radix metadata and ObjectMove through drainage/reset"]
pub struct Migration<Q> {
    io: ObjectMove<Q>,
    item: [MoveItem; 1],
    metadata: MoveOp,
    status: Option<MoveStatus>,
    reader: Option<PrefixLease>,
}
fn admission(error: memory::Error) -> Error {
    match error {
        memory::Error::Invalid => Error::Invalid,
        memory::Error::Capacity | memory::Error::NoSpace => Error::Capacity,
        memory::Error::Busy => Error::State,
        memory::Error::Stale => Error::Stale,
        memory::Error::Uncertain => Error::Quarantined,
    }
}
impl<Q: BlockQueue> Migration<Q> {
    /// The queue is the existing exclusive CacheQueue, not an Image reader.
    pub fn new(queue: Q, max_bytes: u32) -> Result<Self> {
        Ok(Self {
            io: ObjectMove::new(queue, max_bytes)?,
            item: [MoveItem {
                entry: core::ptr::null_mut(),
                target: Backing::default(),
            }],
            metadata: MoveOp::new(),
            status: None,
            reader: None,
        })
    }
    pub fn status(&self) -> Option<MoveStatus> {
        self.status
    }
    pub fn is_drained(&self) -> bool {
        self.metadata.active == 0 && self.io.is_drained()
    }
    /// Reserve both ledgers while every old reader is excluded. A RAM source
    /// supplies its exact original pin; a disk source has no CPU alias and
    /// normally supplies None. Backing handles identify physical placement
    /// descriptors; Snapshot/Object identity and semantic Version stay intact.
    /// # Safety
    /// Pin Self through actual completion or reset; retain the same original
    /// Snapshot/Entry/key/Cache and Memory table. Entry belongs to this Snapshot.
    /// All GPU/CPU/DMA users and mappings are drained. No competing migration
    /// or reader admission runs outside this serialized owner.
    pub unsafe fn begin<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        snapshot: &Snapshot,
        entry: *mut Entry,
        source: &mut Option<Lease>,
        tier: Tier,
        within: Option<Range>,
        alignment: u64,
        target_handle: u64,
        step_id: u64,
    ) -> Result<()> {
        let j = self.get_unchecked_mut();
        if j.reader.is_some() {
            return Err(Error::State);
        }
        if entry.is_null() {
            return Err(Error::Invalid);
        }
        if j.status.is_some() {
            if !j.is_drained() {
                return Err(Error::State);
            }
            Pin::new_unchecked(&mut j.io).rearm()?;
            j.status = None;
        }
        let object = memory.get(snapshot.object()).map_err(admission)?;
        if (*entry).cache.is_null()
            || (*entry).consumed != snapshot.version().position
            || (*entry).payload_bytes != snapshot.frame().space.payload_bytes
            || (*entry).backing.bytes != object.bytes
            || (*entry).backing.tier != object.location.tier as u32
            || !matches!(
                (object.location.tier, tier),
                (Tier::Ram, Tier::Disk) | (Tier::Disk, Tier::Ram)
            )
            || object.location.tier == Tier::Ram && source.is_none()
            || source.as_ref().is_some_and(|pin| pin.object() != object.id)
        {
            return Err(Error::Invalid);
        }
        j.item[0] = MoveItem {
            entry,
            target: Backing {
                handle: target_handle,
                bytes: object.bytes,
                tier: tier as u32,
            },
        };
        j.metadata.begin(&j.item).map_err(admission)?;
        let io = Pin::new_unchecked(&mut j.io);
        let result = if source.is_some() {
            io.begin_from_lease(memory, source, tier, alignment, within, step_id)
        } else {
            io.begin_within(memory, object.id, tier, alignment, within, step_id)
        };
        match result {
            Ok(()) => {
                j.status = Some(MoveStatus::Pending);
                Ok(())
            }
            Err(error) => {
                if j.io.status() == MoveStatus::Quarantined {
                    j.status = Some(MoveStatus::Quarantined);
                    return Err(Error::Quarantined);
                }
                if j.metadata.finish(false).is_err() {
                    j.status = Some(MoveStatus::Quarantined);
                    return Err(Error::Quarantined);
                }
                // The original pin/source and READY entry are restored; this
                // metadata can be retried without abandoning either ledger.
                Err(error)
            }
        }
    }
    /// Exchange the lookup's exact sole reader for disk readback ownership.
    /// Normal refusal restores that same caller lease. Success/uncertainty
    /// retains it here; take_reader returns it after the terminal data fence.
    /// Other readers exclude movement, and no new key lookup is performed.
    /// # Safety
    /// As begin. The caller owns this exact, un-copied radix reader, with no
    /// CPU/GPU payload aliases to the disk frame. Exclude invalidation while
    /// MOVING; it can hide new lookup once the original reader returns.
    pub unsafe fn begin_for_read<const O: usize, const R: usize>(
        mut self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        snapshot: &Snapshot,
        reader: &mut Option<PrefixLease>,
        within: Option<Range>,
        alignment: u64,
        target_handle: u64,
        step_id: u64,
    ) -> Result<()> {
        let lease = reader.as_ref().ok_or(Error::State)?;
        let entry = lease.entry;
        if entry.is_null() || (*entry).cache.is_null() || (*entry).epoch != lease.epoch {
            return Err(Error::Stale);
        }
        if (*entry).phase != crate::memory::state::prefix::READY || (*entry).readers != 1 {
            return Err(Error::State);
        }
        if (*entry).backing.tier != Tier::Disk as u32 {
            return Err(Error::Invalid);
        }
        let previous = self.as_ref().get_ref();
        if previous.reader.is_some() || previous.status.is_some() && !previous.is_drained() {
            return Err(Error::State);
        }
        let held = reader.take();
        (*entry).readers = 0;
        let mut no_cpu_pin = None;
        let result = self.as_mut().begin(
            memory,
            snapshot,
            entry,
            &mut no_cpu_pin,
            Tier::Ram,
            within,
            alignment,
            target_handle,
            step_id,
        );
        let j = self.get_unchecked_mut();
        if result.is_ok() || j.metadata.active != 0 {
            j.reader = held;
        } else {
            // An unposted admission rollback keeps the original entry epoch.
            (*entry).readers = 1;
            *reader = held;
        }
        result
    }
    /// Return the retained original lookup borrow; this is no model restore,
    /// GPU mapping or Request Version publication. Uncertain I/O keeps it here.
    pub fn take_reader(self: Pin<&mut Self>) -> Result<Option<PrefixLease>> {
        if !self.is_drained() {
            return Err(Error::State);
        }
        Ok(unsafe { self.get_unchecked_mut() }.reader.take())
    }
    pub fn cancel(self: Pin<&mut Self>) -> Result<()> {
        unsafe { Pin::new_unchecked(&mut self.get_unchecked_mut().io) }.cancel()
    }
    /// One original owner pass. ObjectMemory and radix change together only
    /// after the same Step's data and queued-flush fences have completed.
    /// # Safety
    /// Same pinned metadata, retained originals and serialized table as begin.
    pub unsafe fn poll<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<MoveStatus> {
        let j = self.get_unchecked_mut();
        match j.status {
            None => return Err(Error::State),
            Some(MoveStatus::Pending) => {}
            Some(status) => return Ok(status),
        }
        let status = Pin::new_unchecked(&mut j.io).poll(memory)?;
        if !matches!(status, MoveStatus::Pending | MoveStatus::Quarantined) {
            if let Err(error) = j.metadata.finish(status == MoveStatus::Committed) {
                // Physical ownership is known, but no mismatched radix ledger
                // is allowed to reappear as a ready cache hit.
                j.status = Some(MoveStatus::Quarantined);
                return Err(admission(error));
            }
            if let Some(reader) = j.reader.as_mut() {
                let entry = reader.entry;
                if (*entry).phase != crate::memory::state::prefix::READY || (*entry).readers != 0 {
                    j.status = Some(MoveStatus::Quarantined);
                    return Err(Error::State);
                }
                (*entry).readers = 1;
                reader.epoch = (*entry).epoch;
            }
        }
        j.status = Some(status);
        Ok(status)
    }
}
