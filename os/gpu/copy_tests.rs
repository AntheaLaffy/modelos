// SPDX-License-Identifier: MIT
//! Real Step, mappings, channel and release protocol; CPU-emulated hardware.
extern crate std;
use super::*;
use crate::{
    gpu::channel::{Aliases, Engine, Pending},
    resources::{Op, Posted, Ticket},
};
use core::cell::UnsafeCell;
use std::boxed::Box;
#[path = "../../tests/support/gpu_program.rs"]
mod support;

struct Registers {
    fifo: [u64; 4],
    userd: [u32; 36],
    doorbell: [u32; 37],
    pending: [Pending; 3],
}
impl Registers {
    fn channel(engine: Engine, id: u32) -> Channel<'static> {
        let r = Box::leak(Box::new(Self {
            fifo: [0; 4],
            userd: [0; 36],
            doorbell: [0; 37],
            pending: [Pending::FREE; 3],
        }));
        unsafe {
            Channel::inherit_engine(
                Aliases {
                    fifo: r.fifo.as_mut_ptr(),
                    entries: 4,
                    userd: r.userd.as_mut_ptr(),
                    userd_bytes: 144,
                    doorbell: r.doorbell.as_mut_ptr(),
                    doorbell_bytes: 148,
                    token: id + 1,
                },
                crate::resources::table::Table::from_raw_parts(r.pending.as_mut_ptr(), 3),
                engine,
            )
        }
        .unwrap()
    }
}
fn pool() -> &'static Pool<'static> {
    let pool = Box::leak(Box::new(Pool::new()));
    for id in [2, 3] {
        unsafe {
            pool.install(Taken {
                id,
                rm_handle: 70 + id,
                compute: None,
                channel: Registers::channel(Engine::Copy, id),
            })
        };
    }
    pool
}
#[test]
fn an_idle_control_borrow_returns_only_after_its_native_ticket_is_collected() {
    let pool = pool();
    let mut owner = support::Owner::new();
    let map = owner.map(0x10000, 4096);
    let signal = UnsafeCell::new(0);
    let mut lease = unsafe { pool.take(true) }.unwrap();
    let id = lease.id();
    let mut taken = lease.take().unwrap();
    let ticket = crate::resources::Ticket { step: 1, op: 0 };
    unsafe { taken.channel.post(ticket, 0x10000, 8, signal.get(), 19) }.unwrap();
    unsafe { lease.restore(taken.channel) };
    let lease = unsafe { lease.release() }.err().unwrap();
    let other = unsafe { pool.take(true) }.unwrap();
    assert_ne!(other.id(), id);
    assert!(unsafe { pool.take(true) }.is_none());
    assert_eq!(
        owner.memory.free(map.object()),
        Err(crate::memory::Error::Busy)
    );
    // A device-written word is still not a collected native ticket.
    unsafe { signal.get().write_volatile(19) };
    let mut lease = unsafe { lease.release() }.err().unwrap();
    let mut taken = lease.take().unwrap();
    assert_eq!(taken.channel.poll(), Some(ticket));
    unsafe { lease.restore(taken.channel) };
    unsafe { lease.release() }.ok().unwrap();
    unsafe { other.release() }.ok().unwrap();
    owner.retire(map);
}

#[test]
fn control_capability_can_skip_the_hint_without_hiding_the_other_copy_context() {
    let pool = pool();
    pool.set_table(Table {
        independent: true,
        preferred: Some(2),
    });
    let mut seen = std::vec::Vec::new();
    let control = unsafe {
        pool.take_matching(true, |t| {
            seen.push(t.id);
            t.rm_handle == 73
        })
    }
    .unwrap();
    assert_eq!(control.id(), 3);
    assert_eq!(seen, [2, 3], "each available original is inspected once");
    let transfer = unsafe { pool.take(false) }.unwrap();
    assert_eq!(transfer.id(), 2);
    assert!(unsafe { pool.take(true) }.is_none());
    unsafe { control.release() }.ok().unwrap();
    pool.set_table(Table {
        independent: false,
        preferred: Some(3),
    });
    assert!(unsafe { pool.take_matching(false, |_| panic!("disabled data path")) }.is_none());
    let control = unsafe { pool.take_matching(true, |t| t.rm_handle == 73) }.unwrap();
    assert_eq!(control.id(), 3);
    unsafe { control.release() }.ok().unwrap();
    unsafe { transfer.release() }.ok().unwrap();
}

#[test]
fn a_declared_move_runs_the_list_its_worker_wrote_and_completes_its_ticket() {
    use crate::{
        gpu::{device::mover::Mover, program::CopyOperands},
        memory::{state::transfer::MappedRange, Tier},
        resources::{Device as Step, Move},
    };

    let mut owner = support::Owner::new();
    let commands = owner.map_in(Tier::Ram, 0x10000, 4096);
    let state = owner.map(0x30000, 4096);
    let data = MappedRange::new(&state, 0, 4096);
    let push = MappedRange::new(&commands, 0, 192);
    let signal = MappedRange::new(&commands, 256, 4);
    let done = UnsafeCell::new(0);
    let mut words = [u32::MAX; 48];
    let pool = pool();
    let mut lease = unsafe { pool.take(false) }.unwrap();
    let mut taken = lease.take().unwrap();
    let mut share = crate::gpu::channel::Share { outstanding: 3, views: 2 };
    unsafe { taken.channel.attach(&mut share) };
    let list = [
        CopyOperands { source: data.address() + 256, destination: data.address() + 768, bytes: 128 },
        CopyOperands { source: data.address() + 768, destination: data.address() + 1024, bytes: 128 },
        CopyOperands { source: data.address(), destination: data.address() + 2048, bytes: 256 },
    ];
    let plan = Move::EMPTY.listed(list.as_ptr() as u64, 0);
    plan.set_list_len(2);
    let mut peer = unsafe { Mover::bind(taken.channel, (push, &mut words), (signal, &done)) };
    let ticket = Ticket { step: 7, op: 3 };
    assert!(Step::poll(&mut peer).unwrap().is_none());
    assert_eq!(Step::post(&mut peer, ticket, &Op::Move { plan: &plan }, &[]), Ok(Posted::Busy));
    assert_eq!(unsafe { done.get().read_volatile() }, 0, "a refused post does not reset the release");
    share.outstanding = 0;
    assert_eq!(Step::post(&mut peer, ticket, &Op::Move { plan: &plan }, &[]), Ok(Posted::Accepted));
    assert_eq!(Step::post(&mut peer, ticket, &Op::Move { plan: &plan }, &[]), Ok(Posted::Busy));
    assert!(Step::poll(&mut peer).unwrap().is_none(), "the copy has not retired");
    peer = peer.into_device().err().unwrap();
    let retired = !unsafe { done.get().read_volatile() };
    unsafe { done.get().write_volatile(retired) };
    peer = peer.into_device().err().unwrap();
    assert_eq!(Step::poll(&mut peer).unwrap().unwrap().ticket, ticket);
    assert!(Step::poll(&mut peer).unwrap().is_none());
    assert_eq!(share.outstanding, 0);
    // A layer with nothing to copy completes without a hardware post.
    plan.set_list_len(0);
    assert_eq!(Step::post(&mut peer, ticket, &Op::Move { plan: &plan }, &[]), Ok(Posted::Accepted));
    peer = peer.into_device().err().unwrap();
    assert_eq!(Step::post(&mut peer, ticket, &Op::Move { plan: &plan }, &[]), Ok(Posted::Busy));
    assert_eq!(Step::poll(&mut peer).unwrap().unwrap().ticket, ticket);
    assert!(Step::poll(&mut peer).unwrap().is_none());
    let channel = peer.into_device().ok().unwrap().into_channel().ok().unwrap();
    assert_eq!(channel.put(), 1);
    let mut expected = [0; 48];
    let used = crate::gpu::dma::encode_batch(
        list[..2].iter().map(|copy| copy.with_release(signal.address(), 1)), false, &mut expected,
    ).unwrap();
    assert_eq!(&words[..used], &expected[..used]);
    unsafe { lease.restore(channel) };
    unsafe { lease.release() }.ok().unwrap();
}
