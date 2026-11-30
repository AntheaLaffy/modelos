// SPDX-License-Identifier: MIT
//! Real Step, mappings, channel and release protocol; CPU-emulated hardware.
extern crate std;
use super::*;
use crate::{
    gpu::{
        channel::{Aliases, Pending},
        execution::{Flight, Key, Submission},
    },
    step::{Node, Status, Step},
};
use core::{cell::UnsafeCell, task::Poll};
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
        }
        .ok()
        .unwrap();
    }
    pool
}
fn op(key: Key) -> Op<'static> {
    Op::Gpu {
        program: key.program,
        segment: key.segment,
        bindings: key.bindings,
    }
}
fn node(key: Key) -> Node<'static> {
    Node {
        device: 0,
        op: op(key),
        after: &[],
    }
}

#[test]
fn worker_selected_copy_respects_protected_aliases_and_drains_its_ticket() {
    use crate::{
        gpu::{
            dma::{self, DmaCopy},
            program::{CopyOperands, WorkerCopy},
        },
        memory::{state::transfer::MappedRange, Tier},
    };

    let mut owner = support::Owner::new();
    let commands = owner.map_in(Tier::Ram, 0x10000, 4096);
    let mirror = owner.alias(&commands, 0x20000);
    let state = owner.map(0x30000, 4096);
    let data = MappedRange::new(&state, 0, 4096).unwrap();
    let push = MappedRange::new(&commands, 0, 192).unwrap();
    let signal = MappedRange::new(&commands, 256, 4).unwrap();
    let external = MappedRange::new(&commands, 512, 4).unwrap();
    let backings = [data, MappedRange::new(&mirror, 0, 4096).unwrap()];
    let protected = [external];
    let done = UnsafeCell::new(0);
    let mut words = [u32::MAX; 48];
    let original = words.as_ptr();
    let pool = pool();
    let mut lease = unsafe { pool.take(false) }.unwrap();
    let id = lease.id();
    let taken = lease.take().unwrap();
    let max_copies = 2;
    let short = dma::batch_words(max_copies).unwrap() - 1;
    let (error, taken, refused_words) = unsafe {
        WorkerCopy::bind(
            taken,
            (push, &mut words[..short]),
            (signal, &done),
            &backings,
            &protected,
            max_copies,
        )
    }
    .err()
    .unwrap();
    assert_eq!(error, crate::gpu::Error::Bounds);
    assert_eq!(
        (refused_words.as_ptr(), refused_words.len()),
        (original, short)
    );
    assert_eq!(taken.id, id);
    assert_eq!(taken.channel.put(), 0);
    assert_eq!(unsafe { done.get().read_volatile() }, 0);
    assert_eq!(words, [u32::MAX; 48]);

    let selected = CopyOperands {
        source: data.address() + 256,
        destination: data.address() + 768,
        bytes: 128,
    };
    let gather = CopyOperands {
        source: selected.destination,
        destination: data.address() + 1024,
        ..selected
    };
    let copies = [selected, gather];
    let (taken, words) = {
        let mut peer = unsafe {
            WorkerCopy::bind(
                taken,
                (push, &mut words),
                (signal, &done),
                &backings,
                &protected,
                max_copies,
            )
        }
        .ok()
        .unwrap();
        let alias = CopyOperands {
            destination: mirror.virtual_address() + 512,
            bytes: 4,
            ..selected
        };
        assert_eq!(peer.post(&[selected; 3]), Err(crate::gpu::Error::Bounds));
        assert_eq!(
            peer.post(&[selected, alias]),
            Err(crate::gpu::Error::Invalid)
        );
        assert_eq!(peer.poll(), Poll::Ready(Err(crate::Error::State)));
        assert_eq!(unsafe { done.get().read_volatile() }, 0);
        peer.post(&copies).unwrap();
        assert_eq!(peer.poll(), Poll::Pending);
        let mut peer = peer.into_parts().err().unwrap();
        assert!(unsafe { pool.take_matching(false, |candidate| candidate.id == id) }.is_none());
        assert_eq!(peer.post(&copies), Err(crate::gpu::Error::Busy));
        let completion = !unsafe { done.get().read_volatile() };
        unsafe { done.get().write_volatile(completion) };
        assert_eq!(peer.poll(), Poll::Ready(Ok(())));
        assert_eq!(peer.poll(), Poll::Ready(Err(crate::Error::State)));
        peer.into_parts().ok().unwrap()
    };
    assert_eq!(taken.id, id);
    assert!(!taken.channel.in_flight());
    assert_eq!(taken.channel.put(), 1);
    assert_eq!((words.as_ptr(), words.len()), (original, 48));
    unsafe { lease.restore(taken) }.ok().unwrap();
    unsafe { lease.release() }.ok().unwrap();
    let returned = unsafe { pool.take_matching(false, |candidate| candidate.id == id) }.unwrap();
    unsafe { returned.release() }.ok().unwrap();
    let mut expected = [u32::MAX; 48];
    let copies = copies.map(|copy| DmaCopy {
        source: copy.source,
        destination: copy.destination,
        bytes: copy.bytes,
        release: signal.address(),
        value: 1,
    });
    dma::batch(&copies, &mut expected).unwrap();
    assert_eq!(words, &expected);
}

#[test]
fn both_copy_roles_follow_actual_tickets_and_ablation_keeps_compute_fallback() {
    let pool = pool();
    let mut owner = support::Owner::new();
    let map = owner.map(0x10000, 4096);
    let mappings = [&map];
    let signals = [UnsafeCell::new(0), UnsafeCell::new(0), UnsafeCell::new(0)];
    let keys = core::array::from_fn::<_, 3, _>(|i| Key {
        program: 30 + i as u64,
        segment: 1,
        bindings: 7,
    });
    let mut flights = [[Flight::FREE; 3]; 3];
    let mut devices: std::vec::Vec<_> = flights
        .iter_mut()
        .enumerate()
        .map(|(i, flights)| {
            let mut gpu = GpuDevice::new(
                Registers::channel(Engine::Compute, i as u32 + 4),
                &[],
                flights,
            )
            .ok()
            .unwrap();
            // The original clear/copy release stream is CPU-emulated, as in the
            // bootstrap handoff fixture. The retained Mapping/pin is real.
            gpu.prepare(
                unsafe {
                    Submission::copy(
                        keys[i],
                        0x10000 + i as u64 * 64,
                        8,
                        &signals[i],
                        11,
                        &mappings,
                    )
                }
                .unwrap(),
            )
            .unwrap();
            gpu
        })
        .collect();
    let mut loans = [None, None, None];
    let mut steps = [
        Step::<1>::new(71, &[node(keys[0])], &[]).unwrap(),
        Step::<1>::new(71, &[node(keys[1])], &[]).unwrap(),
        Step::<1>::new(71, &[node(keys[2])], &[]).unwrap(),
    ];
    pool.set_table(Table {
        independent: true,
        preferred: Some(3),
    });
    for i in 0..3 {
        let mut port = unsafe { Device::new(&mut devices[i], Some(pool), &mut loans[i]) };
        assert_eq!(steps[i].post_ready(&mut [&mut port]), Ok(1));
        assert_eq!(port.poll(), Ok(None));
    }
    assert_eq!(loans[0].as_ref().unwrap().id(), 3);
    assert_eq!(loans[1].as_ref().unwrap().id(), 2);
    assert!(
        loans[2].is_none(),
        "both copy contexts are held; preserve original compute path"
    );
    assert_eq!(devices[2].channel().engine(), Engine::Compute);
    assert!(unsafe { pool.take(true) }.is_none());
    pool.set_table(Table {
        independent: false,
        preferred: Some(2),
    });
    steps[0].cancel();
    assert!(!steps[0].is_drained());
    assert_eq!(
        loans[0].as_ref().unwrap().id(),
        3,
        "ablation never revokes accepted DMA"
    );
    unsafe { signals[0].get().write_volatile(11) };
    let done = unsafe { Device::new(&mut devices[0], Some(pool), &mut loans[0]) }
        .poll()
        .unwrap()
        .unwrap();
    assert_eq!(done.ticket, Ticket { step: 71, op: 0 });
    steps[0].complete(0, done).unwrap();
    assert_eq!(steps[0].status(), Status::Cancelled);
    assert!(loans[0].is_none());
    assert_eq!(devices[0].channel().engine(), Engine::Compute);
    assert_eq!(devices[0].channel().put(), 0);
    assert!(
        unsafe { pool.take(false) }.is_none(),
        "disabled data-copy table is read"
    );
    let mut control = unsafe { pool.take(true) }.unwrap();
    assert_eq!(
        control.id(),
        3,
        "host control still respects actual ownership"
    );
    let taken = control.take().unwrap();
    assert_eq!(taken.channel.put(), 1);
    control = unsafe { control.release() }.err().unwrap();
    unsafe { control.restore(taken) }.ok().unwrap();
    unsafe { control.release() }.ok().unwrap();
    // With the ablation disabled, a fresh transfer really posts on the
    // original compute FIFO rather than waiting for a copy loan.
    let mut fallback = Step::<1>::new(72, &[node(keys[0])], &[]).unwrap();
    assert_eq!(
        fallback.post_ready(&mut [&mut unsafe {
            Device::new(&mut devices[0], Some(pool), &mut loans[0])
        }]),
        Ok(1)
    );
    assert!(loans[0].is_none());
    assert_eq!(devices[0].channel().put(), 1);
    for i in [1, 2, 0] {
        unsafe { signals[i].get().write_volatile(11) };
        let done = unsafe { Device::new(&mut devices[i], Some(pool), &mut loans[i]) }
            .poll()
            .unwrap()
            .unwrap();
        if i == 0 {
            fallback.complete(0, done).unwrap();
        } else {
            steps[i].complete(0, done).unwrap();
        }
        assert!(loans[i].is_none());
        assert_eq!(devices[i].channel().engine(), Engine::Compute);
    }
    assert_eq!(fallback.status(), Status::Complete);
    // Re-enabling prefers COPY4 this time, using the very same context whose
    // earlier consumer fenced. No new context or pending table is built.
    pool.set_table(Table {
        independent: true,
        preferred: Some(2),
    });
    let mut again = Step::<1>::new(73, &[node(keys[0])], &[]).unwrap();
    assert_eq!(
        again.post_ready(&mut [&mut unsafe {
            Device::new(&mut devices[0], Some(pool), &mut loans[0])
        }]),
        Ok(1)
    );
    assert_eq!(loans[0].as_ref().unwrap().id(), 2);
    unsafe { signals[0].get().write_volatile(11) };
    again
        .complete(
            0,
            unsafe { Device::new(&mut devices[0], Some(pool), &mut loans[0]) }
                .poll()
                .unwrap()
                .unwrap(),
        )
        .unwrap();
    assert!(loans[0].is_none());
    drop(devices);
    let first = unsafe { pool.take(true) }.unwrap();
    let second = unsafe { pool.take(true) }.unwrap();
    assert_ne!(first.id(), second.id());
    assert!(unsafe { pool.take(true) }.is_none());
    unsafe { first.release() }.ok().unwrap();
    unsafe { second.release() }.ok().unwrap();
    owner.retire(map);
}

#[test]
fn a_separate_transfer_posts_beside_compute_and_returns_its_own_copy_context() {
    for independent in [true, false] {
        for copy_first in [true, false] {
            let pool = pool();
            pool.set_table(Table {
                independent,
                preferred: Some(3),
            });
            let mut owner = support::Owner::new();
            let map = owner.map(0x10000, 4096);
            let mappings = [&map];
            let signals = [UnsafeCell::new(0), UnsafeCell::new(0)];
            let keys = [
                Key {
                    program: 41,
                    segment: 1,
                    bindings: 7,
                },
                Key {
                    program: 42,
                    segment: 1,
                    bindings: 7,
                },
            ];
            let mut flights = [Flight::FREE; 3];
            let mut gpu = GpuDevice::new(Registers::channel(Engine::Compute, 5), &[], &mut flights)
                .ok()
                .unwrap();
            gpu.prepare(
                unsafe { Submission::new(keys[0], 0x10000, 8, &signals[0], 11, &mappings) }
                    .unwrap(),
            )
            .unwrap();
            let mut loan = None;
            let mut step = Step::<2>::open(89, &[]).unwrap();
            step.append(node(keys[0])).unwrap();
            assert_eq!(
                step.post_ready(&mut [&mut unsafe {
                    Device::new(&mut gpu, Some(pool), &mut loan)
                }]),
                Ok(1)
            );
            assert!(loan.is_none());
            assert_eq!(gpu.channel().put(), 1);
            assert_eq!(pool.observed.get(), 0);
            gpu.prepare_copy(
                unsafe { Submission::copy(keys[1], 0x10040, 8, &signals[1], 17, &mappings) }
                    .unwrap(),
            )
            .unwrap();
            step.append(node(keys[1])).unwrap();
            step.seal().unwrap();
            assert_eq!(
                step.post_ready(&mut [&mut unsafe {
                    Device::new(&mut gpu, Some(pool), &mut loan)
                }]),
                Ok(1)
            );
            assert_eq!(gpu.in_flight(), 2);
            assert_eq!(gpu.channel().engine(), Engine::Compute);
            assert_eq!(gpu.channel().put(), if independent { 1 } else { 2 });
            assert_eq!(loan.as_ref().map(Loan::id), independent.then_some(3));
            assert_eq!(pool.observed.get(), u8::from(independent));
            assert_eq!(
                unsafe { &*pool.slots.get() }
                    .iter()
                    .filter(|s| s.taken.is_some())
                    .count(),
                if independent { 1 } else { 2 }
            );
            pool.set_table(Table {
                independent: false,
                preferred: Some(2),
            });
            step.cancel();
            let first = usize::from(copy_first);
            unsafe {
                signals[first]
                    .get()
                    .write_volatile(if copy_first { 17 } else { 11 })
            };
            // A written SYS release is not a hand-back until the actual
            // original Channel ticket is collected by the same Step adapter.
            assert_eq!(loan.is_some(), independent);
            let done = unsafe { Device::new(&mut gpu, Some(pool), &mut loan) }
                .poll()
                .unwrap()
                .unwrap();
            assert_eq!(
                done.ticket,
                Ticket {
                    step: 89,
                    op: first as u16
                }
            );
            step.complete(0, done).unwrap();
            assert!(!step.is_drained());
            assert_eq!(
                pool.observed.get(),
                if !independent {
                    0
                } else if copy_first {
                    3
                } else {
                    1
                }
            );
            assert_eq!(gpu.in_flight(), 1);
            assert_eq!(loan.is_some(), independent && !copy_first);
            assert_eq!(
                gpu.release_word(),
                (signals[1 - first].get(), if copy_first { 11 } else { 17 })
            );
            if copy_first {
                gpu.clear_copy().unwrap();
            }
            let second = 1 - first;
            unsafe {
                signals[second]
                    .get()
                    .write_volatile(if copy_first { 11 } else { 17 })
            };
            let done = unsafe { Device::new(&mut gpu, Some(pool), &mut loan) }
                .poll()
                .unwrap()
                .unwrap();
            assert_eq!(
                done.ticket,
                Ticket {
                    step: 89,
                    op: second as u16
                }
            );
            step.complete(0, done).unwrap();
            assert_eq!(step.status(), Status::Cancelled);
            assert!(step.is_drained());
            assert!(loan.is_none());
            gpu.clear_copy().unwrap();
            gpu.clear_prepared().unwrap();
            assert!(gpu.into_channel().is_ok());
            // Both original copy roles remain available after either order.
            let a = unsafe { pool.take(true) }.unwrap();
            let b = unsafe { pool.take(true) }.unwrap();
            assert!(unsafe { pool.take(true) }.is_none());
            unsafe { a.release() }.ok().unwrap();
            unsafe { b.release() }.ok().unwrap();
            owner.retire(map);
        }
    }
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
    let ticket = unsafe { taken.channel.post(0x10000, 8, signal.get(), 19) }.unwrap();
    unsafe { lease.restore(taken) }.ok().unwrap();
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
    assert!(taken.channel.poll(ticket).unwrap().0);
    unsafe { lease.restore(taken) }.ok().unwrap();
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
