// SPDX-License-Identifier: MIT
//! Resident chunk transfer ordering. The activation lends its existing disk
//! reader and Step/Move adapter; this owns no channel, allocator or second loop.
use crate::Result;

/// The existing activation's transports, not a separate tier scheduler.
pub trait StreamIo {
    /// # Safety
    /// One serialized owner retains the chunk backing, reader and Step through
    /// every accepted read. No destination reader starts before true.
    unsafe fn fill(&mut self, chunk: usize, cursor: &mut u32, landed: &mut u32) -> Result<bool>;
    /// Append the whole staging-to-chunk Move to that same Step.
    /// # Safety
    /// Reads fenced. Keep the exact Move/Step/source/destination until drainage.
    unsafe fn copy(&mut self, chunk: usize) -> Result<u16>;
    /// True only for this exact successful Move node. Account it once on true;
    /// failure/cancellation must propagate without releasing the staging chunk.
    fn copied(&mut self, chunk: usize, node: u16) -> Result<bool>;
}

/// Metadata for the resident group's current fill and upload. The owner holds
/// it alongside the group; the staging chunk is reusable only after its Move.
pub struct Stream {
    active: usize,
    vram: usize,
    chunk: usize,
    cursor: u32,
    landed: u32,
    ready: bool,
    node: Option<u16>,
}
impl Stream {
    pub(super) fn new(active: usize, vram: usize, resident: bool) -> Self {
        Self {
            active,
            vram,
            chunk: if resident { active } else { 0 },
            cursor: 0,
            landed: 0,
            ready: false,
            node: None,
        }
    }
    /// One tick of the caller's original activation pass. An error retains all
    /// transfer metadata; that caller drains/retains the same physical owners.
    /// # Safety
    /// StreamIo's read/Move ownership contracts hold until completion/reset.
    pub unsafe fn advance(&mut self, io: &mut impl StreamIo) -> Result<bool> {
        while self.chunk < self.active {
            if !self.ready {
                self.ready = io.fill(self.chunk, &mut self.cursor, &mut self.landed)?;
                if !self.ready {
                    return Ok(false);
                }
            }
            if self.chunk < self.vram {
                if self.node.is_none() {
                    self.node = Some(io.copy(self.chunk)?);
                }
                if !io.copied(self.chunk, self.node.unwrap())? {
                    return Ok(false);
                }
            }
            self.chunk += 1;
            self.cursor = 0;
            self.landed = 0;
            self.ready = false;
            self.node = None;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{
        memory::{Kind, Move, ObjectMemory, Range, Tier},
        resources::{Completion, Device, Op, Posted, Status, Ticket},
        step::{Node, Step},
        Error, Work,
    };
    use std::vec::Vec;
    #[derive(Default)]
    struct Queue(Option<Ticket>);
    impl Device for Queue {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            if self.0.is_some() {
                return Ok(Posted::Busy);
            }
            self.0 = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(self.0.take().map(|ticket| Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            }))
        }
    }
    struct Io<'a> {
        step: Step<'a, 8>,
        plans: &'a [Move],
        ready: Option<usize>,
        fills: Vec<(usize, u32, u32)>,
        copies: Vec<(usize, u16)>,
        retired: Vec<usize>,
    }
    impl StreamIo for Io<'_> {
        unsafe fn fill(
            &mut self,
            chunk: usize,
            cursor: &mut u32,
            landed: &mut u32,
        ) -> Result<bool> {
            self.fills.push((chunk, *cursor, *landed));
            *cursor = 3;
            if self.ready == Some(chunk) {
                *landed = 3;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        unsafe fn copy(&mut self, chunk: usize) -> Result<u16> {
            let node = self.step.append(Node {
                device: 0,
                op: Op::Move {
                    plan: &self.plans[chunk],
                },
                after: &[],
            })?;
            self.copies.push((chunk, node));
            Ok(node)
        }
        fn copied(&mut self, chunk: usize, node: u16) -> Result<bool> {
            if let Some(error) = self.step.failure() {
                return Err(error);
            }
            if matches!(self.step.status(), Status::Draining | Status::Cancelled) {
                return Err(Error::State);
            }
            if self.step.completed_node(node).is_err() {
                return Ok(false);
            }
            self.retired.push(chunk);
            Ok(true)
        }
    }
    fn memory() -> ObjectMemory<4, 8> {
        let mut memory = ObjectMemory::new(91);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x1000,
                    bytes: 0x4000,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 0x10000,
                    bytes: 0x4000,
                },
            )
            .unwrap();
        memory
    }
    #[test]
    fn one_stage_is_reused_only_after_its_exact_step_move_fences() {
        let mut memory = memory();
        let source = memory
            .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
            .unwrap();
        let a = memory
            .allocate(Kind::Tensor, Tier::Vram, 4096, 4096)
            .unwrap();
        let b = memory
            .allocate(Kind::Tensor, Tier::Vram, 4096, 4096)
            .unwrap();
        let source_pin = memory.pin(source).unwrap();
        let a_pin = memory.pin(a).unwrap();
        let b_pin = memory.pin(b).unwrap();
        let plans = unsafe {
            [
                memory.copy_range(&source_pin, &a_pin, 0, 0, 1024).unwrap(),
                memory.copy_range(&source_pin, &b_pin, 0, 0, 1024).unwrap(),
            ]
        };
        let mut io = Io {
            step: Step::open(7, &[]).unwrap(),
            plans: &plans,
            ready: None,
            fills: Vec::new(),
            copies: Vec::new(),
            retired: Vec::new(),
        };
        // An unrelated accepted node cannot release this resident staging.
        io.step
            .append(Node {
                device: 0,
                op: Op::Gpu {
                    program: 1,
                    segment: 0,
                    bindings: 1,
                },
                after: &[],
            })
            .unwrap();
        let mut stream = Stream::new(3, 2, false);
        let mut queue = Queue::default();
        assert!(!unsafe { stream.advance(&mut io) }.unwrap());
        assert!(io.copies.is_empty());
        io.ready = Some(0);
        assert!(!unsafe { stream.advance(&mut io) }.unwrap());
        assert_eq!(&io.fills[..2], &[(0, 0, 0), (0, 3, 0)]);
        assert_eq!(io.step.post_ready(&mut [&mut queue]), Ok(1));
        let unrelated = queue.poll().unwrap().unwrap();
        assert_eq!(unrelated.ticket.op, 0);
        io.step.complete(0, unrelated).unwrap();
        assert!(!unsafe { stream.advance(&mut io) }.unwrap());
        assert_eq!(io.fills.len(), 2);
        assert!(io.retired.is_empty());
        for chunk in 0..2 {
            assert_eq!(io.step.post_ready(&mut [&mut queue]), Ok(1));
            assert!(!unsafe { stream.advance(&mut io) }.unwrap());
            assert_eq!(memory.free(source), Err(crate::memory::Error::Busy));
            io.step.complete(0, queue.poll().unwrap().unwrap()).unwrap();
            io.ready = Some(chunk + 1);
            let complete = unsafe { stream.advance(&mut io) }.unwrap();
            assert_eq!(complete, chunk == 1);
        }
        assert_eq!(io.retired, [0, 1]);
        assert_eq!(
            io.copies
                .iter()
                .map(|&(chunk, _)| chunk)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(
            io.fills.last().unwrap().0,
            2,
            "RAM suffix needs no copy Move"
        );
        io.step.seal().unwrap();
        assert_eq!(io.step.status(), Status::Complete);
        memory.unpin(source_pin).unwrap();
        memory.unpin(a_pin).unwrap();
        memory.unpin(b_pin).unwrap();
        for object in [source, a, b] {
            memory.free(object).unwrap();
        }
    }
    #[test]
    fn failed_or_cancelled_move_keeps_transfer_state_and_never_refills_stage() {
        for failed in [false, true] {
            let mut memory = memory();
            let source = memory
                .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                .unwrap();
            let target = memory
                .allocate(Kind::Tensor, Tier::Vram, 4096, 4096)
                .unwrap();
            let a = memory.pin(source).unwrap();
            let b = memory.pin(target).unwrap();
            let plans = [unsafe { memory.copy_range(&a, &b, 0, 0, 1024) }.unwrap()];
            let mut io = Io {
                step: Step::open(8, &[]).unwrap(),
                plans: &plans,
                ready: Some(0),
                fills: Vec::new(),
                copies: Vec::new(),
                retired: Vec::new(),
            };
            let mut stream = Stream::new(2, 1, false);
            let mut queue = Queue::default();
            assert!(!unsafe { stream.advance(&mut io) }.unwrap());
            io.step.post_ready(&mut [&mut queue]).unwrap();
            if !failed {
                io.step.cancel();
                assert!(!io.step.is_drained());
            }
            let mut done = queue.poll().unwrap().unwrap();
            if failed {
                done.result = Err(Error::Engine);
            }
            io.step.complete(0, done).unwrap();
            assert!(io.step.is_drained());
            assert_eq!(
                unsafe { stream.advance(&mut io) },
                Err(if failed { Error::Engine } else { Error::State })
            );
            assert_eq!(io.fills.len(), 1);
            assert!(io.retired.is_empty());
            memory.unpin(a).unwrap();
            memory.unpin(b).unwrap();
        }
    }
    #[test]
    fn retained_resident_payload_starts_no_disk_or_copy_work() {
        let mut io = Io {
            step: Step::open(9, &[]).unwrap(),
            plans: &[],
            ready: None,
            fills: Vec::new(),
            copies: Vec::new(),
            retired: Vec::new(),
        };
        assert!(unsafe { Stream::new(3, 2, true).advance(&mut io) }.unwrap());
        assert!(io.fills.is_empty() && io.copies.is_empty() && io.retired.is_empty());
    }
}
