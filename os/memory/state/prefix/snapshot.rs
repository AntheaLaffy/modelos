// SPDX-License-Identifier: MIT
//! Frozen committed state, including model-declared positional pages, in one
//! Snapshot Object. Its Version and data move together across tiers. Private
//! writers restore into their own pages before appending. The owner invalidates
//! prepared copies when its state changes and collects completion before retirement.
use crate::memory::{state, Error as MemoryError, Lease, ObjectId, ObjectMemory};
use crate::resources::{execution, Completion};
use state::abi::{FrameLayout, Version};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Storage(MemoryError),
    Device(execution::Error),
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
#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Kind, Range, Tier};
    use crate::resources::execution::Ticket;

    type Memory = ObjectMemory<4, 4>;

    fn memory() -> (Memory, ObjectId) {
        let mut memory = Memory::new(5);
        memory.add_range(Tier::Ram, Range { address: 4096, bytes: 4096 }).unwrap();
        let object = memory.allocate(Kind::Tensor, Tier::Ram, 512, 1).unwrap();
        (memory, object)
    }
    fn frame(payload_bytes: u64) -> FrameLayout {
        let mut space = state::abi::SchemaWorkspace::default();
        space.payload_bytes = payload_bytes;
        FrameLayout {
            space,
            maps: 0,
            copies: 0,
            commands: 0,
            release: 0,
            payload: 0,
            bytes: 0,
            copy_capacity: 0,
            command_capacity: 0,
        }
    }
    fn completion(result: Result<(), execution::Error>) -> Completion {
        Completion { ticket: Ticket { step: 1, op: 0 }, result, busy_ns: 0 }
    }
    fn save(memory: &mut Memory, object: ObjectId, prefix: &mut [u8]) -> Transfer {
        let version = Version { position: 9, ..Version::default() };
        unsafe { Snapshot::prepare_save(memory, object, version, &[1, 2, 3], frame(77), prefix) }.unwrap()
    }
    fn pins_block_free(memory: &mut Memory, object: ObjectId) -> bool {
        memory.free(object).is_err()
    }

    #[test]
    fn prepare_save_pins_the_object_and_copies_the_schema_prefix() {
        let (mut memory, object) = memory();
        let mut prefix = [0u8; 8];
        let transfer = save(&mut memory, object, &mut prefix);
        assert_eq!(prefix, [1, 2, 3, 0, 0, 0, 0, 0]);
        assert_eq!(transfer.snapshot.object(), object);
        assert_eq!(transfer.snapshot.version().position, 9);
        assert_eq!(transfer.snapshot.payload_bytes(), 77);
        assert!(pins_block_free(&mut memory, object));
    }

    #[test]
    fn prepare_save_on_a_freed_object_fails_without_touching_the_prefix() {
        let (mut memory, object) = memory();
        memory.free(object).unwrap();
        let mut prefix = [9u8; 4];
        let result = unsafe {
            Snapshot::prepare_save(&mut memory, object, Version::default(), &[1, 2], frame(0), &mut prefix)
        };
        assert!(matches!(result, Err(Error::Storage(_))));
        assert_eq!(prefix, [9; 4]);
    }

    #[test]
    fn a_completed_save_releases_the_pin_and_returns_the_snapshot() {
        let (mut memory, object) = memory();
        let transfer = save(&mut memory, object, &mut [0u8; 4]);
        match transfer.finish(&mut memory, completion(Ok(()))) {
            Ok(RetiredTransfer::Copied(snapshot)) => assert_eq!(snapshot.object(), object),
            _ => panic!("save should copy"),
        }
        assert!(memory.free(object).is_ok());
    }

    #[test]
    fn a_failed_save_gives_back_only_the_object_with_the_device_error() {
        let (mut memory, object) = memory();
        let transfer = save(&mut memory, object, &mut [0u8; 4]);
        match transfer.finish(&mut memory, completion(Err(execution::Error::Engine))) {
            Ok(RetiredTransfer::SaveFailed(id, error)) => {
                assert_eq!(id, object);
                assert_eq!(error, Error::Device(execution::Error::Engine));
            }
            _ => panic!("save should fail"),
        }
        assert!(memory.free(object).is_ok());
    }

    #[test]
    fn restore_pins_again_and_keeps_the_snapshot_on_failure() {
        let (mut memory, object) = memory();
        let snapshot = match save(&mut memory, object, &mut [0u8; 4]).finish(&mut memory, completion(Ok(()))) {
            Ok(RetiredTransfer::Copied(snapshot)) => snapshot,
            _ => panic!("save should copy"),
        };
        let transfer = unsafe { snapshot.prepare_restore(&mut memory) }.ok().unwrap();
        assert!(pins_block_free(&mut memory, object));
        match transfer.finish(&mut memory, completion(Err(execution::Error::Engine))) {
            Ok(RetiredTransfer::RestoreFailed(snapshot, error)) => {
                assert_eq!(snapshot.object(), object);
                assert_eq!(snapshot.payload_bytes(), 77);
                assert_eq!(error, Error::Device(execution::Error::Engine));
            }
            _ => panic!("restore should fail"),
        }
        assert!(memory.free(object).is_ok());
    }

    #[test]
    fn prepare_restore_on_a_freed_object_returns_the_snapshot_with_the_error() {
        let (mut memory, object) = memory();
        let snapshot = match save(&mut memory, object, &mut [0u8; 4]).finish(&mut memory, completion(Ok(()))) {
            Ok(RetiredTransfer::Copied(snapshot)) => snapshot,
            _ => panic!("save should copy"),
        };
        memory.free(object).unwrap();
        match unsafe { snapshot.prepare_restore(&mut memory) } {
            Err((Error::Storage(_), snapshot)) => assert_eq!(snapshot.object(), object),
            _ => panic!("restore should be refused"),
        }
    }

    #[test]
    fn cancel_drops_a_save_but_returns_a_restore_snapshot() {
        let (mut memory, object) = memory();
        let transfer = save(&mut memory, object, &mut [0u8; 4]);
        assert!(matches!(unsafe { transfer.cancel(&mut memory) }, Ok(None)));
        assert!(memory.free(object).is_ok());

        let (mut memory, object) = self::memory();
        let snapshot = match save(&mut memory, object, &mut [0u8; 4]).finish(&mut memory, completion(Ok(()))) {
            Ok(RetiredTransfer::Copied(snapshot)) => snapshot,
            _ => panic!("save should copy"),
        };
        let transfer = unsafe { snapshot.prepare_restore(&mut memory) }.ok().unwrap();
        match unsafe { transfer.cancel(&mut memory) } {
            Ok(Some(snapshot)) => assert_eq!(snapshot.object(), object),
            _ => panic!("restore cancel should return the snapshot"),
        }
        assert!(memory.free(object).is_ok());
    }
}
