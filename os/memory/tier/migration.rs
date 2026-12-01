// SPDX-License-Identifier: MIT
//! Join the original radix accounting to the original ObjectMove. The Image
//! owner retires all GPU mappings before handing this operation the sole pin;
//! it remaps the actual RAM destination before a model can restore its state.
use crate::{
    disk::{BlockQueue, MoveStatus, ObjectMove},
    memory::{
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
impl<Q: BlockQueue> Migration<Q> {
    /// The queue is the exclusive cache disk, not an Image reader; `base` is
    /// the Disk-tier address of its byte zero.
    pub fn new(queue: Q, max_bytes: u32, base: u64) -> Self {
        Self {
            io: ObjectMove::new(queue, max_bytes, base),
            metadata: None,
            reader: None,
        }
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
    /// A readback exchanges the lookup's exact sole `reader` for ownership of
    /// the disk readback: normal refusal restores that same caller lease,
    /// success/uncertainty retains it here, and `take_reader` returns it
    /// after the terminal data fence. Other readers exclude movement, and no
    /// new key lookup is performed.
    /// # Safety
    /// Pin Self through actual completion or reset; retain the same original
    /// Snapshot/Entry/key/Cache and Memory table. Entry belongs to this Snapshot.
    /// Entry metadata names this Snapshot and its actual Object placement;
    /// source is its original sole RAM pin, or None for disk readback.
    /// All GPU/CPU/DMA users and mappings are drained, and no CPU/GPU payload
    /// aliases a disk frame. No competing migration or reader admission runs
    /// outside this serialized owner; invalidation is excluded while MOVING.
    pub unsafe fn begin<const O: usize, const R: usize>(
        self: Pin<&mut Self>,
        memory: &mut ObjectMemory<O, R>,
        snapshot: &Snapshot,
        entry: *mut Entry,
        source: &mut Option<Lease>,
        tier: Tier,
        within: Option<Range>,
        target_handle: u64,
        step_id: u64,
        reader: &mut Option<PrefixLease>,
    ) -> Result<()> {
        let j = self.get_unchecked_mut();
        if j.io.status() != MoveStatus::Pending {
            Pin::new_unchecked(&mut j.io).rearm();
        }
        let object = memory.get(snapshot.object())?;
        // Retain the reader count through successful and failed readback.
        let metadata = MoveOp::begin(
            entry,
            Backing {
                handle: target_handle,
                bytes: object.bytes,
                tier: tier as u32,
            },
            reader.as_ref(),
        )?;
        let io = Pin::new_unchecked(&mut j.io);
        let result = io.begin(memory, object.id, source, tier, 4096, within, step_id);
        match result {
            Ok(()) => {
                j.metadata = Some(metadata);
                j.reader = reader.take();
                Ok(())
            }
            Err(error) => {
                if j.io.status() != MoveStatus::Pending {
                    j.metadata = Some(metadata);
                    j.reader = reader.take();
                    return Err(Error::Engine);
                }
                metadata.finish(false);
                // The original pin/source and READY entry are restored; this
                // metadata can be retried without abandoning either ledger.
                Err(error)
            }
        }
    }
    /// Return the retained original lookup borrow; this is no model restore,
    /// GPU mapping or Request Version publication. Uncertain I/O keeps it here.
    pub fn take_reader(self: Pin<&mut Self>) -> Result<Option<PrefixLease>> {
        if !self.is_drained() {
            return Err(Error::State);
        }
        Ok(unsafe { self.get_unchecked_mut() }.reader.take())
    }
    pub fn cancel(self: Pin<&mut Self>) {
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
        match status {
            MoveStatus::Pending => return Ok(status),
            MoveStatus::Committed | MoveStatus::Cancelled | MoveStatus::Failed(_) => {}
            _ => return Err(Error::Engine),
        }
        if let Some(metadata) = j.metadata.take() {
            metadata.finish(status == MoveStatus::Committed);
        }
        match status {
            MoveStatus::Failed(error) => Err(error),
            _ => Ok(status),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{memory::Location, step::Posted};

    /// A queue that never accepts anything: the Migration under test only
    /// has to exist, not move.
    struct Idle;
    impl BlockQueue for Idle {
        fn max_in_flight(&self) -> usize {
            1
        }
        fn max_bytes(&self, _: u64, _: Location, bytes: u32) -> u32 {
            bytes
        }
        fn post(&mut self, _: u64, _: Location, _: u32) -> Result<Posted> {
            Err(Error::Engine)
        }
        fn post_write(&mut self, _: u64, _: u64, _: u32) -> Result<Posted> {
            Err(Error::Engine)
        }
        fn post_flush(&mut self) -> Result<Posted> {
            Err(Error::Engine)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            Ok(None)
        }
    }

    #[test]
    fn a_migration_that_never_began_reports_no_status_and_is_not_drained() {
        let migration = Migration::new(Idle, 4096, 0);
        assert_eq!(migration.status(), None);
        assert!(!migration.is_drained());
    }

    #[test]
    fn the_reader_cannot_be_taken_back_before_the_move_drains() {
        let mut migration = alloc::boxed::Box::pin(Migration::new(Idle, 4096, 0));
        assert_eq!(migration.as_mut().take_reader().err(), Some(Error::State));
        migration.as_mut().cancel();
        assert_eq!(migration.status(), None);
    }
}
