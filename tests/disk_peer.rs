// SPDX-License-Identifier: MIT
//! One actual DiskDevice/Step Move keeps the typed VRAM destination through
//! source extent projection and every transfer/visibility fence.
extern crate std;
use modelos_core::disk::*;
use modelos_core::memory::{Kind, ObjectMemory, Range};
use modelos_core::memory::{Location, Tier};
use modelos_core::{
    step::{Completion, Device, Op, Posted, Ticket},
    Error, Result, Work,
};
use std::{cell::RefCell, rc::Rc, vec::Vec};
struct State {
    posts: Vec<(u64, Location, u32)>,
    pending: usize,
    dma_done: bool,
    visible: bool,
}
struct Peer(Rc<RefCell<State>>);
impl BlockQueue for Peer {
    fn post(&mut self, _: u64, _: u64, _: u32) -> Result<Posted> {
        panic!("peer VRAM must not use RAM interface")
    }
    fn validate_memory(&self, location: Location, bytes: u64, _: bool) -> Result<()> {
        if location.tier != Tier::Vram
            || location.address < 0x200000
            || location
                .address
                .checked_add(bytes)
                .is_none_or(|end| end > 0x202000)
        {
            Err(Error::Invalid)
        } else {
            Ok(())
        }
    }
    fn max_bytes_to(&self, _: u64, destination: Location, bytes: u32) -> u32 {
        if self
            .validate_memory(destination, bytes as u64, true)
            .is_ok()
        {
            bytes
        } else {
            0
        }
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.validate_memory(destination, bytes as u64, true)?;
        let mut s = self.0.borrow_mut();
        s.posts.push((source, destination, bytes));
        s.pending += 1;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        let mut s = self.0.borrow_mut();
        if s.pending == 0 || !s.dma_done || !s.visible {
            return Ok(None);
        }
        s.pending -= 1;
        Ok(Some(Ok(())))
    }
}
#[test]
fn noncontiguous_disk_extents_stay_on_same_typed_vram_move_until_visibility() {
    let mut memory = ObjectMemory::<8, 8>::new(73);
    memory
        .add_range(
            Tier::Disk,
            Range {
                address: 0x1000000,
                bytes: 8192,
            },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Vram,
            Range {
                address: 0x200000,
                bytes: 8192,
            },
        )
        .unwrap();
    let id = memory
        .allocate(Kind::Expert, Tier::Disk, 8192, 4096)
        .unwrap();
    let plan = memory.begin_move(id, Tier::Vram, 4096).unwrap();
    let extents = [
        Extent {
            logical: 0x1000000,
            physical: 0x3000,
            bytes: 4096,
        },
        Extent {
            logical: 0x1001000,
            physical: 0x9000,
            bytes: 4096,
        },
    ];
    let state = Rc::new(RefCell::new(State {
        posts: Vec::new(),
        pending: 0,
        dma_done: false,
        visible: false,
    }));
    let peer = Peer(state.clone());
    let queue = ExtentQueue::new(peer, &extents, 0x10000).unwrap();
    let mut device = DiskDevice::new(queue, 8192).unwrap();
    let ticket = Ticket { step: 5, op: 0 };
    assert_eq!(
        device.post(ticket, &Op::Move { plan: &plan }, &[]),
        Ok(Posted::Accepted)
    );
    assert_eq!(device.poll(), Ok(None));
    assert_eq!(device.poll(), Ok(None));
    state.borrow_mut().dma_done = true;
    assert_eq!(device.poll(), Ok(None));
    assert_eq!(memory.get(id).unwrap().location.tier, Tier::Disk);
    assert_eq!(
        memory.pin(id).err(),
        Some(modelos_core::memory::Error::Busy)
    );
    assert_eq!(
        state.borrow().posts,
        [
            (
                0x3000,
                Location {
                    tier: Tier::Vram,
                    address: 0x200000
                },
                4096
            ),
            (
                0x9000,
                Location {
                    tier: Tier::Vram,
                    address: 0x201000
                },
                4096
            )
        ]
    );
    state.borrow_mut().visible = true;
    let done = device.poll().unwrap().unwrap();
    assert_eq!(done.result, Ok(()));
    assert_eq!(done.ticket, ticket);
    memory.commit_move(plan).unwrap();
    assert_eq!(
        memory.get(id).unwrap().location,
        Location {
            tier: Tier::Vram,
            address: 0x200000
        }
    );
}
