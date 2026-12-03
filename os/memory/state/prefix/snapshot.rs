// SPDX-License-Identifier: MIT
//! Frozen committed state, including model-declared positional pages, in one
//! Snapshot Object. Its Version and data move together across tiers. Private
//! writers restore into their own pages before appending. The owner invalidates
//! prepared copies when its state changes and collects completion before retirement.
use crate::memory::{state, Error, Lease, ObjectId, ObjectMemory};
use state::abi::{FrameLayout, Version};
#[must_use = "Keep the frame Object until the radix entry and all readers retire"]
pub struct Snapshot {
    object: ObjectId,
    version: Version,
    payload_bytes: u64,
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
    ) -> Result<(Self, Lease), Error> {
        let lease = memory.pin(object)?;
        prefix[..schema.len()].copy_from_slice(schema);
        Ok((Self { object, version, payload_bytes: frame.space.payload_bytes }, lease))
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
    ) -> Result<(Self, Lease), (Error, Self)> {
        match memory.pin(self.object) {
            Ok(lease) => Ok((self, lease)),
            Err(error) => Err((error, self)),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        memory::{Kind, Range, Tier},
        model::program::StepTicket,
        resources::{Completion, Device, Op, Posted, Ticket},
        step::{Node, Status, Step},
        Work,
    };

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
            space, maps: 0, copies: 0, commands: 0, release: 0, payload: 0,
            bytes: 0, copy_capacity: 0, command_capacity: 0,
        }
    }
    fn save(memory: &mut Memory, object: ObjectId, prefix: &mut [u8]) -> (Snapshot, Lease) {
        let version = Version { position: 9, ..Version::default() };
        unsafe { Snapshot::prepare_save(memory, object, version, &[1, 2, 3], frame(77), prefix) }.unwrap()
    }
    struct CopyDevice {
        completion: Option<Completion>,
        ready: bool,
        result: crate::Result<()>,
    }
    impl Device for CopyDevice {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> crate::Result<Posted> {
            self.completion = Some(Completion { ticket, result: self.result, busy_ns: 0 });
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> crate::Result<Option<Completion>> {
            Ok(if self.ready { self.completion.take() } else { None })
        }
    }

    #[test]
    fn prepare_save_pins_the_object_and_copies_the_schema_prefix() {
        let (mut memory, object) = memory();
        let mut prefix = [0u8; 8];
        let (snapshot, lease) = save(&mut memory, object, &mut prefix);
        assert_eq!(prefix, [1, 2, 3, 0, 0, 0, 0, 0]);
        assert_eq!(snapshot.object(), object);
        assert_eq!(snapshot.version().position, 9);
        assert_eq!(snapshot.payload_bytes(), 77);
        assert_eq!(memory.free(object), Err(Error::Busy));
        memory.unpin(lease).unwrap();
        memory.free(object).unwrap();
    }
    #[test]
    fn prepare_save_on_a_freed_object_fails_without_touching_the_prefix() {
        let (mut memory, object) = memory();
        memory.free(object).unwrap();
        let mut prefix = [9u8; 4];
        let result = unsafe {
            Snapshot::prepare_save(&mut memory, object, Version::default(), &[1, 2], frame(0), &mut prefix)
        };
        assert!(matches!(result, Err(Error::Missing)));
        assert_eq!(prefix, [9; 4]);
    }
    #[test]
    fn the_original_ticket_retains_save_and_restore_pins_until_success_failure_or_cancel_drains() {
        for restore in [false, true] {
            for status in [Status::Complete, Status::Failed(crate::Error::Engine), Status::Cancelled] {
                let (mut memory, object) = memory();
                let mut resources = save(&mut memory, object, &mut [0u8; 4]);
                if restore {
                    memory.unpin(resources.1).unwrap();
                    resources = unsafe { resources.0.prepare_restore(&mut memory) }.ok().unwrap();
                }
                let step = Step::new(1, &[Node { device: 0, op: Op::Gpu, after: 0 }], &[]).unwrap();
                let mut ticket = StepTicket::new(step, resources, None);
                let mut device = CopyDevice { completion: None, ready: false,
                    result: if status == Status::Failed(crate::Error::Engine) { Err(crate::Error::Engine) } else { Ok(()) } };
                unsafe { ticket.poll(&mut [&mut device]) }.unwrap();
                if status == Status::Cancelled { ticket.cancel(); }
                assert!(unsafe { ticket.retirement() }.is_none());
                assert_eq!(memory.free(object), Err(Error::Busy));
                ticket = ticket.retire().err().unwrap();
                device.ready = true;
                unsafe { ticket.poll(&mut [&mut device]) }.unwrap();
                let done = unsafe { ticket.retirement() }.unwrap();
                assert_eq!(done.status(), status);
                assert!(done.was_accepted());
                let (snapshot, lease) = ticket.retire().ok().unwrap();
                assert_eq!(snapshot.object(), object);
                assert_eq!(snapshot.payload_bytes(), 77);
                memory.unpin(lease).unwrap();
                memory.free(object).unwrap();
            }
        }
    }
    #[test]
    fn prepare_restore_on_a_freed_object_returns_the_snapshot_with_the_error() {
        let (mut memory, object) = memory();
        let (snapshot, lease) = save(&mut memory, object, &mut [0u8; 4]);
        memory.unpin(lease).unwrap();
        memory.free(object).unwrap();
        match unsafe { snapshot.prepare_restore(&mut memory) } {
            Err((Error::Missing, snapshot)) => assert_eq!(snapshot.object(), object),
            _ => panic!("restore should be refused"),
        }
    }
}
