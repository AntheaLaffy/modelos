// SPDX-License-Identifier: MIT
//! Actual original Channel and map pins; CPU-emulated HOST commands/release.
extern crate std;
use super::*;
use crate::gpu::channel::{Aliases, Channel, Engine, Pending};
use std::boxed::Box;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn idle_clear_returns_its_original_context_only_after_collected_native_work() {
    struct Registers {
        fifo: [u64; 4],
        userd: [u32; 36],
        doorbell: [u32; 37],
        pending: [Pending; 3],
    }
    let r = Box::leak(Box::new(Registers {
        fifo: [0; 4],
        userd: [0; 36],
        doorbell: [0; 37],
        pending: [Pending::FREE; 3],
    }));
    let channel = unsafe {
        Channel::inherit_engine(
            Aliases {
                fifo: r.fifo.as_mut_ptr(),
                entries: 4,
                userd: r.userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: r.doorbell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 7,
            },
            core::slice::from_raw_parts_mut(r.pending.as_mut_ptr(), 3),
            Engine::Copy,
        )
    }
    .unwrap();
    let mut owner = support::Owner::new();
    let map = owner.map(0x10000, 4096);
    let mut clear = Clear::new(Taken {
        id: 3,
        rm_handle: 73,
        compute: None,
        channel,
    });
    let taken = clear.take_idle().unwrap();
    assert_eq!((taken.id, taken.rm_handle, taken.channel.put()), (3, 73, 0));
    assert!(clear.can_bind());
    clear.bind(taken);
    let signal = UnsafeCell::new(0);
    let words = access::clear_program(0x10200, 19);
    let native = crate::resources::Ticket { step: 1, op: 0 };
    unsafe {
        clear
            .taken
            .as_mut()
            .unwrap()
            .channel
            .post(native, 0x10000, words.len() as u32, signal.get(), 19)
    }
    .unwrap();
    assert!(clear.take_idle().is_none());
    assert_eq!(
        owner.memory.free(map.object()),
        Err(crate::memory::Error::Busy)
    );
    unsafe { signal.get().write_volatile(19) };
    assert!(
        clear.take_idle().is_none(),
        "a release word is not a collected ticket"
    );
    assert_eq!(clear.taken.as_mut().unwrap().channel.poll(), Some(native));
    let taken = clear.take_idle().unwrap();
    assert_eq!((taken.id, taken.rm_handle, taken.channel.put()), (3, 73, 1));
    assert_eq!(taken.channel.engine(), Engine::Copy);
    assert_eq!(taken.channel.count(), 0);
    assert!(clear.can_bind());
    clear.bind(taken);
    drop(clear.take_idle().unwrap());
    owner.retire(map);
}
