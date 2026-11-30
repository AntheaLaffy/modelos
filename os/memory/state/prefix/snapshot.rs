// SPDX-License-Identifier: MIT
//! Snapshot metadata participates in the Engine's actual Step. There is no
//! provider loop, allocator, transport, opaque model pointer or function table.
//! Keys and tier accounting remain in the sole radix in the parent module.
use crate::memory::{state, Error as MemoryError, Lease, ObjectId, ObjectMemory, Tier};
use crate::resources::{Completion, ExecutionError, Ticket};
use state::abi::{FrameLayout, Version};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Stale,
    Storage(MemoryError),
    Codec(i32),
    Device(ExecutionError),
}
/// A successful copy is not itself a prefix hit. The radix separately admits
/// all dependency tokens and publishes only a completed, frozen Snapshot.
#[must_use = "Keep the frame Object until the radix entry and all readers retire"]
pub struct Snapshot {
    object: ObjectId,
    owner: ObjectId,
    version: Version,
    frame: FrameLayout,
    schema_bytes: usize,
}
/// Owns the frame pin until the exact copy's completion is collected.
#[must_use = "Retain the frame pin through the exact copy fence"]
pub struct Transfer {
    snapshot: Snapshot,
    frozen: Option<Version>,
    lease: Lease,
    ticket: Ticket,
    completion: Option<Result<(), Error>>,
}

pub enum RetiredTransfer {
    Copied(Snapshot),
    /// No Snapshot was produced, but the frame backing is free to retire.
    SaveFailed(ObjectId, Error),
    /// The failed copy leaves the original Snapshot available for retry.
    RestoreFailed(Snapshot, Error),
}

fn valid(owner: ObjectId, ticket: Ticket) -> bool {
    owner.namespace != 0 && owner.generation != 0 && ticket.step != 0
}
impl Snapshot {
    /// Prepare the actual frame before posting SAVE. `version` names the
    /// projected prefix and `frozen` names the producing state. They share
    /// one lineage, and the model declares which prefixes it can project.
    /// # Safety
    /// `prefix` is the exclusive CPU alias of `object`'s schema prefix.
    /// Keep the source at `frozen` and the mapped frame and every device view
    /// live until all accepted users drain.
    pub unsafe fn prepare_save<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
        object: ObjectId,
        owner: ObjectId,
        version: Version,
        frozen: Version,
        schema: &[u8],
        frame: FrameLayout,
        prefix: &mut [u8],
        ticket: Ticket,
    ) -> Result<Transfer, Error> {
        version.checkpoint().map_err(Error::Codec)?;
        frozen.checkpoint().map_err(Error::Codec)?;
        if version.epoch != frozen.epoch || version.position > frozen.position {
            return Err(Error::Stale);
        }
        if !valid(owner, ticket)
            || schema.is_empty()
            || prefix.len() < schema.len()
            || schema.len() as u64 > frame.space.records
        {
            return Err(Error::Invalid);
        }
        let backing = memory.get(object).map_err(Error::Storage)?;
        if backing.location.tier != Tier::Ram || backing.bytes < frame.bytes {
            return Err(Error::Invalid);
        }
        let lease = memory.pin(object).map_err(Error::Storage)?;
        prefix[..schema.len()].copy_from_slice(schema);
        Ok(Transfer {
            snapshot: Snapshot {
                object,
                owner,
                version,
                frame,
                schema_bytes: schema.len(),
            },
            frozen: Some(frozen),
            lease,
            ticket,
            completion: None,
        })
    }
    pub fn object(&self) -> ObjectId {
        self.object
    }
    pub fn version(&self) -> Version {
        self.version
    }
    pub fn frame(&self) -> FrameLayout {
        self.frame
    }
    /// Called after any required Disk->RAM Move and mapping have fenced.
    /// Exact immutable schema and logical Instance identity survive parking.
    /// # Safety
    /// `prefix` is the actual CPU-visible prefix of the retained frame Object;
    /// the Engine separately retains target writer ownership and its Step.
    pub unsafe fn prepare_restore<const O: usize, const R: usize>(
        self,
        memory: &mut ObjectMemory<O, R>,
        owner: ObjectId,
        schema: &[u8],
        prefix: &[u8],
        ticket: Ticket,
    ) -> Result<Transfer, (Error, Self)> {
        if !valid(owner, ticket)
            || owner != self.owner
            || schema.len() != self.schema_bytes
            || prefix.get(..self.schema_bytes) != Some(schema)
        {
            return Err((Error::Stale, self));
        }
        let object = match memory.get(self.object) {
            Ok(o) => o,
            Err(e) => return Err((Error::Storage(e), self)),
        };
        if object.location.tier != Tier::Ram || object.bytes < self.frame.bytes {
            return Err((Error::Invalid, self));
        }
        let lease = match memory.pin(self.object) {
            Ok(l) => l,
            Err(e) => return Err((Error::Storage(e), self)),
        };
        Ok(Transfer {
            snapshot: self,
            frozen: None,
            lease,
            ticket,
            completion: None,
        })
    }
    /// No free happens here. The owner first removes the original radix entry
    /// and retires every mapping/reader, then returns the Object to Memory.
    pub fn into_object(self) -> ObjectId {
        self.object
    }
}
impl Transfer {
    /// Settle the frame pin using the actual copy's completion. A SAVE must
    /// also supply the current producer Version it kept frozen. The caller
    /// publishes a copied frame only after its enclosing Step succeeds.
    pub fn finish<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        c: Completion,
        copied: Version,
        current: Option<Version>,
    ) -> Result<RetiredTransfer, (Error, Self)> {
        if c.ticket != self.ticket {
            return Err((Error::Stale, self));
        }
        let completion = *self.completion.get_or_insert_with(|| match c.result {
            Err(error) => Err(Error::Device(error)),
            Ok(()) if copied != self.snapshot.version || current != self.frozen => Err(Error::Stale),
            Ok(()) => Ok(()),
        });
        let save = self.frozen.is_some();
        let snapshot = self.unpin(memory)?;
        Ok(match (completion, save) {
            (Ok(()), _) => RetiredTransfer::Copied(snapshot),
            (Err(error), true) => RetiredTransfer::SaveFailed(snapshot.object, error),
            (Err(error), false) => RetiredTransfer::RestoreFailed(snapshot, error),
        })
    }

    /// Withdraw the sole copy Op before device acceptance. A RESTORE
    /// returns its original Snapshot; an unposted SAVE produced none.
    #[cfg(any(feature = "kernel", test))]
    pub(in crate::memory) fn withdraw<const O: usize, const R: usize>(
        self,
        memory: &mut ObjectMemory<O, R>,
        drained: &crate::model::program::DrainedProof<'_>,
    ) -> Result<Option<Snapshot>, (Error, Self)> {
        if drained.id() != self.ticket.step
            || self.ticket.op != 0
            || !drained.batch().is_empty()
            || drained.status() != crate::resources::Status::Cancelled
            || drained.was_accepted()
            || self.completion.is_some()
        {
            return Err((Error::Stale, self));
        }
        let restore = self.frozen.is_none();
        Ok(restore.then_some(self.unpin(memory)?))
    }

    fn unpin<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<Snapshot, (Error, Self)> {
        if let Err((error, lease)) = memory.try_unpin(self.lease) {
            self.lease = lease;
            return Err((Error::Storage(error), self));
        }
        Ok(self.snapshot)
    }
}
