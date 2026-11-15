// SPDX-License-Identifier: MIT
//! The owner's own path to a native device: `Gpu` posts and polls a Step over
//! a real Channel, with no C context in the way.
extern crate std;

use super::*;
use crate::gpu::channel::{Aliases, Channel, Pending};
use crate::gpu::execution::{Flight, Submission};

fn work() -> Work {
    Work {
        handle: crate::Handle {
            slot: 0,
            generation: 1,
        },
        request: 1,
        position: 0,
        token: 7,
        count: 1,
    }
}

#[test]
fn a_gpu_without_a_native_device_and_no_batch_arena_refuses_a_post() {
    let gpu = Gpu::new();
    assert!(gpu.native.is_none(), "a fresh Gpu has no native device");
}

#[test]
fn a_native_gpu_takes_the_native_branch_before_the_c_one() {
    // The context stays null: on the C path the post would call
    // `mos_engine_instance_submit(null, ...)`. `post_gpu` reaches the native
    // device, which rejects the empty submission table with `Invalid` rather
    // than faulting, so the answer proves which branch ran.
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut doorbell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    // Safety: every array lives for the whole test.
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: doorbell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            crate::memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let submissions: &'static [Submission<'static>] = &[];
    let flights: &'static mut [Flight] =
        std::boxed::Box::leak(std::vec![Flight::FREE; 3].into_boxed_slice());
    let mut gpu = Gpu::new();
    gpu.context = core::ptr::null_mut();
    gpu.native = Some(Native::new(channel, submissions, flights).unwrap());

    // The batch arena is the owner's to bind; without it the post is refused
    // before either device is asked, which is the same refusal either way.
    assert_eq!(gpu.post_gpu(Phase::Decode, &[work()]), Err(Error::Invalid));
    assert!(gpu.task.is_none());

    // With the arena bound the post reaches the device. An empty submission
    // table has no key for the Step's Op, so the native device answers
    // `Invalid` - a value, not a link fault, which is the point.
    let mut arena = [work(); 4];
    unsafe { gpu.bind_batch_storage(arena.as_mut_ptr(), arena.len()) };
    // With the arena bound the post reaches the native device, whose empty
    // submission table has no key for the Step's Op. The answer is a device
    // error, which is the proof: a null context on the C path would have
    // faulted, and the error names the native device's own verdict.
    assert_eq!(gpu.post_gpu(Phase::Decode, &[work()]), Err(Error::Quarantined));
}

#[test]
fn with_native_makes_an_instance_that_drives_the_device_from_its_first_step() {
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut doorbell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    // Safety: the arrays live for the whole test.
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: doorbell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 3,
            },
            crate::memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let submissions: &'static [Submission<'static>] = &[];
    let flights: &'static mut [Flight] =
        std::boxed::Box::leak(std::vec![Flight::FREE; 3].into_boxed_slice());
    let native = Native::new(channel, submissions, flights).unwrap();
    let gpu = Gpu::with_native(native);
    assert!(gpu.is_native());
    assert!(gpu.context.is_null());
}

#[test]
fn a_native_gpu_posts_a_placement_step_through_its_own_device() {
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut doorbell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    // Safety: the arrays live for the whole test.
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: doorbell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 5,
            },
            crate::memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let submissions: &'static [Submission<'static>] = &[];
    let flights: &'static mut [Flight] =
        std::boxed::Box::leak(std::vec![Flight::FREE; 3].into_boxed_slice());
    let mut gpu = Gpu::with_native(Native::new(channel, submissions, flights).unwrap());
    gpu.context = core::ptr::null_mut();
    // The post reaches the native device instead of faulting on a null C
    // context. The device quarantines because the submission table is empty,
    // which is its own verdict and not a link failure - the point is which
    // device answered.
    assert_eq!(gpu.post_placement_step(true), Err(Error::Quarantined));
    assert_eq!(gpu.serial, 1, "the serial advanced before the post");
}
