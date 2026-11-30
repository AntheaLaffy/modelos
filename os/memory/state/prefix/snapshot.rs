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
    InFlight,
    Storage(MemoryError),
    Codec(i32),
    Device(ExecutionError),
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Receipt {
    pub ticket: u64,
    pub consumed: u32,
    pub tier: u32,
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
struct Transfer {
    snapshot: Snapshot,
    frozen: Version,
    lease: Option<Lease>,
    ticket: Ticket,
    drained: bool,
    failed: Option<Error>,
}
#[must_use = "Drain or explicitly cancel unposted work; dropping metadata does not release its Object pin"]
pub struct Save(Transfer);
#[must_use = "Retain the source Object pin through the exact restore completion"]
pub struct Restore(Transfer);
fn valid(owner: ObjectId, ticket: Ticket) -> bool {
    owner.namespace != 0 && owner.generation != 0 && ticket.step != 0
}
impl Snapshot {
    /// Prepare before the Engine posts its SAVE Op. The caller supplies the
    /// frame layout computed by its backend from this exact model schema.
    /// `prefix` is an exclusive
    /// CPU alias of this exact Object's schema prefix; the full Object is
    /// charged and remains pinned until completion or cancellation drains.
    /// # Safety
    /// The platform supplies the actual retained RAM alias for `object`.
    /// Every device/worker view and mapping of the full frame stays owned
    /// through the Step; a CPU slice alone does not prove a GPU/DMA fence.
    pub unsafe fn prepare_save<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
        object: ObjectId,
        owner: ObjectId,
        version: Version,
        schema: &[u8],
        frame: FrameLayout,
        prefix: &mut [u8],
        ticket: Ticket,
    ) -> Result<Save, Error> {
        Self::prepare_save_selected(
            memory, object, owner, version, version, schema, frame, prefix, ticket,
        )
    }
    /// Prepare a model-proved projection of an immutable append prefix. The
    /// saved Version and the producing frozen Version have one lineage; only
    /// the model knows whether its declared state supports this selection.
    /// # Safety
    /// As for prepare_save; the projected bytes encode exactly `version`, and
    /// all producing state remains at `frozen` through this entire transfer.
    pub unsafe fn prepare_save_selected<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
        object: ObjectId,
        owner: ObjectId,
        version: Version,
        frozen: Version,
        schema: &[u8],
        frame: FrameLayout,
        prefix: &mut [u8],
        ticket: Ticket,
    ) -> Result<Save, Error> {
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
        Ok(Save(Transfer {
            snapshot: Snapshot {
                object,
                owner,
                version,
                frame,
                schema_bytes: schema.len(),
            },
            frozen,
            lease: Some(lease),
            ticket,
            drained: false,
            failed: None,
        }))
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
    ) -> Result<Restore, (Error, Self)> {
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
        let frozen = self.version;
        Ok(Restore(Transfer {
            snapshot: self,
            frozen,
            lease: Some(lease),
            ticket,
            drained: false,
            failed: None,
        }))
    }
    /// No free happens here. The owner first removes the original radix entry
    /// and retires every mapping/reader, then returns the Object to Memory.
    pub fn into_object(self) -> ObjectId {
        self.object
    }
}
impl Transfer {
    fn complete(
        &mut self,
        c: Completion,
        copied: Version,
        current: Option<Version>,
    ) -> Result<(), Error> {
        if self.drained {
            return Err(self.failed.unwrap_or(Error::Stale));
        }
        if c.ticket != self.ticket {
            return Err(Error::Stale);
        }
        self.drained = true;
        let error = if let Err(e) = c.result {
            Some(Error::Device(e))
        } else if copied != self.snapshot.version || current.is_some_and(|v| v != self.frozen) {
            Some(Error::Stale)
        } else {
            None
        };
        self.failed = error;
        error.map_or(Ok(()), Err)
    }
    fn release<const O: usize, const R: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<(), Error> {
        let Some(lease) = self.lease.take() else {
            return Err(Error::Stale);
        };
        match memory.try_unpin(lease) {
            Ok(()) => Ok(()),
            Err((e, lease)) => {
                self.lease = Some(lease);
                Err(Error::Storage(e))
            }
        }
    }
}
impl Save {
    pub fn frame(&self) -> FrameLayout {
        self.0.snapshot.frame
    }
    /// The Engine suppresses publication for cancelled/failed Steps. A successful
    /// device completion alone does not express the owning Step's cancellation.
    pub fn finish<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        c: Completion,
        copied: Version,
        current: Version,
    ) -> Result<Snapshot, (Error, Self)> {
        if let Err(e) = self.0.complete(c, copied, Some(current)) {
            return Err((e, self));
        }
        if let Err(e) = self.0.release(memory) {
            return Err((e, self));
        }
        Ok(self.0.snapshot)
    }
    pub fn discard<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<ObjectId, (Error, Self)> {
        if !self.0.drained {
            return Err((Error::InFlight, self));
        }
        if let Err(e) = self.0.release(memory) {
            return Err((e, self));
        }
        Ok(self.0.snapshot.object)
    }
    /// # Safety
    /// No GPU, disk or worker has accepted any Op using this frame or ticket.
    pub unsafe fn cancel_unposted<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<ObjectId, (Error, Self)> {
        self.0.drained = true;
        self.discard(memory)
    }
}
impl Restore {
    pub fn frame(&self) -> FrameLayout {
        self.0.snapshot.frame
    }
    /// The Engine suppresses publication for cancelled/failed Steps. A successful
    /// device completion alone does not express the owning Step's cancellation.
    pub fn finish<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
        c: Completion,
        copied: Version,
    ) -> Result<Snapshot, (Error, Self)> {
        if let Err(e) = self.0.complete(c, copied, None) {
            return Err((e, self));
        }
        if let Err(e) = self.0.release(memory) {
            return Err((e, self));
        }
        Ok(self.0.snapshot)
    }
    pub fn discard<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<Snapshot, (Error, Self)> {
        if !self.0.drained {
            return Err((Error::InFlight, self));
        }
        if let Err(e) = self.0.release(memory) {
            return Err((e, self));
        }
        Ok(self.0.snapshot)
    }
    /// # Safety
    /// No restore Op has been accepted by any device or worker.
    pub unsafe fn cancel_unposted<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<Snapshot, (Error, Self)> {
        self.0.drained = true;
        self.discard(memory)
    }
}
