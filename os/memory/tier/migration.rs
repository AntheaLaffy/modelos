// SPDX-License-Identifier: MIT
//! Join the original radix accounting to the original ObjectMove. The Image
//! owner retires all GPU mappings before handing this operation the sole pin;
//! it remaps the actual RAM destination before a model can restore its state.
use crate::{
    disk::{BlockQueue, MoveStatus, ObjectMove},
    memory::{
        self,
        state::prefix::{snapshot::Snapshot, Backing, Entry, MoveOp, PrefixLease},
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
    metadata: Option<MoveOp>,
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
            metadata: None,
            reader: None,
        })
    }
    pub fn status(&self) -> Option<MoveStatus> {
        match self.io.status() {
            MoveStatus::Pending if self.metadata.is_none() => None,
            status => Some(status),
        }
    }
    pub fn is_drained(&self) -> bool {
        self.metadata.is_none() && self.io.is_drained()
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
        self.begin_move(
            memory, snapshot, entry, source, tier, within, alignment, target_handle, step_id,
            &mut None,
        )
    }

    unsafe fn begin_move<const O: usize, const R: usize>(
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
        reader: &mut Option<PrefixLease>,
    ) -> Result<()> {
        let j = self.get_unchecked_mut();
        if j.reader.is_some() || j.metadata.is_some() {
            return Err(Error::State);
        }
        if entry.is_null() {
            return Err(Error::Invalid);
        }
        if j.io.status() != MoveStatus::Pending {
            Pin::new_unchecked(&mut j.io).rearm()?;
        }
        let object = memory.get(snapshot.object()).map_err(admission)?;
        if (*entry).cache.is_null()
            || (*entry).consumed != snapshot.version().position
            || (*entry).payload_bytes != snapshot.payload_bytes()
            || (*entry).backing.bytes != object.bytes
            || (*entry).backing.tier != object.location.tier as u32
            || !matches!(
                (object.location.tier, tier),
                (Tier::Ram, Tier::Disk) | (Tier::Disk, Tier::Ram)
            )
            || object.location.tier == Tier::Ram && source.is_none()
            || reader.is_some() && object.location.tier != Tier::Disk
            || source.as_ref().is_some_and(|pin| pin.object() != object.id)
        {
            return Err(Error::Invalid);
        }
        // Retain the reader count through successful and failed readback.
        let metadata = MoveOp::begin(
            entry,
            Backing {
                handle: target_handle,
                bytes: object.bytes,
                tier: tier as u32,
            },
            reader.as_ref(),
        )
        .map_err(admission)?;
        let io = Pin::new_unchecked(&mut j.io);
        let result = if source.is_some() {
            io.begin_from_lease(memory, source, tier, alignment, within, step_id)
        } else {
            io.begin_within(memory, object.id, tier, alignment, within, step_id)
        };
        match result {
            Ok(()) => {
                j.metadata = Some(metadata);
                j.reader = reader.take();
                Ok(())
            }
            Err(error) => {
                if j.io.status() == MoveStatus::Quarantined {
                    j.metadata = Some(metadata);
                    j.reader = reader.take();
                    return Err(Error::Quarantined);
                }
                metadata.finish(false);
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
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        snapshot: &Snapshot,
        reader: &mut Option<PrefixLease>,
        within: Option<Range>,
        alignment: u64,
        target_handle: u64,
        step_id: u64,
    ) -> Result<()> {
        let entry = reader.as_ref().ok_or(Error::State)?.entry;
        self.begin_move(
            memory,
            snapshot,
            entry,
            &mut None,
            Tier::Ram,
            within,
            alignment,
            target_handle,
            step_id,
            reader,
        )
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
        let status = Pin::new_unchecked(&mut j.io).poll(memory)?;
        if matches!(status, MoveStatus::Pending | MoveStatus::Quarantined) {
            return Ok(status);
        }
        if let Some(metadata) = j.metadata.take() {
            metadata.finish(status == MoveStatus::Committed);
        }
        Ok(status)
    }
}
