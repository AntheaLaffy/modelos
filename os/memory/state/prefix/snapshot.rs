// SPDX-License-Identifier: MIT
//! Snapshot backing and transfer pins. The owner invalidates prepared copies
//! when its state changes and collects the Step's completion before retirement.
use crate::memory::{state, Error as MemoryError, Lease, ObjectId, ObjectMemory};
use crate::resources::{Completion, ExecutionError};
use state::abi::{FrameLayout, Version};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Storage(MemoryError),
    Device(ExecutionError),
}
#[must_use = "Keep the frame Object until the radix entry and all readers retire"]
pub struct Snapshot {
    object: ObjectId,
    version: Version,
    payload_bytes: u64,
}
#[must_use = "Retain the frame pin through the copy fence"]
pub struct Transfer {
    snapshot: Snapshot,
    lease: Lease,
    save: bool,
}
pub enum RetiredTransfer {
    Copied(Snapshot),
    SaveFailed(ObjectId, Error),
    RestoreFailed(Snapshot, Error),
}
impl Snapshot {
    /// Prepare a SAVE in the owner's constructed RAM frame.
    /// # Safety
    /// The schema prefix belongs to object. Keep the source and frame live
    /// until the copy fences; invalidate the prepared copy on owner changes.
    pub unsafe fn prepare_save<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
        object: ObjectId,
        version: Version,
        schema: &[u8],
        frame: FrameLayout,
        prefix: &mut [u8],
    ) -> Result<Transfer, Error> {
        let lease = memory.pin(object).map_err(Error::Storage)?;
        prefix[..schema.len()].copy_from_slice(schema);
        Ok(Transfer {
            snapshot: Self { object, version, payload_bytes: frame.space.payload_bytes },
            lease,
            save: true,
        })
    }
    pub fn object(&self) -> ObjectId { self.object }
    pub fn version(&self) -> Version { self.version }
    pub fn payload_bytes(&self) -> u64 { self.payload_bytes }
    /// Pin the owner-selected RAM snapshot after any readback and mapping fence.
    /// # Safety
    /// The owner selected this schema for its Instance and retains its target
    /// writer and Step through completion. The backing is already in RAM.
    pub unsafe fn prepare_restore<const O: usize, const R: usize>(
        self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<Transfer, (Error, Self)> {
        match memory.pin(self.object) {
            Ok(lease) => Ok(Transfer { snapshot: self, lease, save: false }),
            Err(error) => Err((Error::Storage(error), self)),
        }
    }
}
impl Transfer {
    /// Collect the completion routed by the original Step, then release its pin.
    pub fn finish<const O: usize, const R: usize>(
        self,
        memory: &mut ObjectMemory<O, R>,
        completion: Completion,
    ) -> Result<RetiredTransfer, (Error, Self)> {
        let save = self.save;
        let snapshot = self.unpin(memory)?;
        Ok(match (completion.result, save) {
            (Ok(()), _) => RetiredTransfer::Copied(snapshot),
            (Err(error), true) => RetiredTransfer::SaveFailed(snapshot.object, Error::Device(error)),
            (Err(error), false) => RetiredTransfer::RestoreFailed(snapshot, Error::Device(error)),
        })
    }
    /// Release an unaccepted copy after its owner cancels the prepared Step.
    /// # Safety
    /// No device accepted this copy; its prepared mapping borrows are cleared.
    pub unsafe fn cancel<const O: usize, const R: usize>(
        self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<Option<Snapshot>, (Error, Self)> {
        let restore = !self.save;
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
