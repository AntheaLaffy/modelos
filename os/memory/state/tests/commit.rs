// SPDX-License-Identifier: MIT
use super::*;
use core::ptr;
fn initial() -> Version {
    let mut v = Version::default();
    unsafe { initialize(&mut v) };
    v
}
fn apply(v: &mut Version, tokens: &[i32], keep: u32, position: u64) {
    let item = Commit {
        version: v,
        tokens: tokens.as_ptr(),
        keep,
        position,
    };
    unsafe { commit_batch(&item, 1) };
}
#[test]
fn accepted_prefix_counts_publish_only_the_consumed_inputs() {
    for (inputs, keep) in [
        (&[10, 11, 12][..], 1),
        (&[10, 11, 12][..], 2),
        (&[10, 11, 12][..], 3),
        (&[10, 11, 11][..], 1),
        (&[10][..], 1),
    ] {
        let mut v = initial();
        apply(&mut v, inputs, keep, 0);
        assert_eq!(v.position, u64::from(keep));
        assert_eq!(v.history[1], inputs[keep as usize - 1]);
        assert_eq!(v.valid, 1);
    }
}
#[test]
fn accepted_inputs_and_zero_keep_define_consumed_position() {
    let mut v = initial();
    assert_eq!(v.history, [-1, -1]);
    apply(&mut v, &[11, 12, 13, 14], 2, 0);
    assert_eq!((v.position, v.history, v.valid), (2, [11, 12], 1));
    let first = v;
    apply(&mut v, &[999], 0, 2);
    assert_eq!(
        (v.position, v.history, v.valid),
        (first.position, first.history, 1)
    );
    assert_eq!(v, first);
    apply(&mut v, &[15], 1, 2);
    assert_eq!((v.position, v.history, v.valid), (3, [12, 15], 1));
    unsafe { initialize(&mut v) };
    assert_eq!((v.position, v.history, v.valid), (0, [-1, -1], 1));
}
#[test]
fn a_completed_batch_publishes_each_consumed_prefix() {
    let mut a = initial();
    let mut b = initial();
    let ta = [17, 18];
    let tb = [19, 20];
    let items = [
        Commit {
            version: &mut a,
            tokens: ta.as_ptr(),
            keep: 1,
            position: 0,
        },
        Commit {
            version: &mut b,
            tokens: tb.as_ptr(),
            keep: 2,
            position: 0,
        },
    ];
    unsafe { commit_batch(items.as_ptr(), 2) };
    assert_eq!(
        (a.position, a.history, b.position, b.history),
        (1, [-1, 17], 2, [19, 20])
    );
}
#[test]
fn restore_preserves_the_complete_published_state() {
    use crate::memory::{KvBacking, KvPool, ObjectMemory, Range, Tier};
    let mut memory = ObjectMemory::<8, 16>::new(71);
    memory.add_range(Tier::Ram, Range { address: 0x100000, bytes: 4096 }).unwrap();
    let backing = KvBacking::reserve(&mut memory, Tier::Ram, 4096, 4096, 8, 1).unwrap();
    let mut pool = KvPool::<1>::from_backing(backing).unwrap();
    let destination = pool.reserve(&mut memory, crate::Handle { slot: 0 }, KvDemand { request: 1, tokens: 3 }).unwrap();
    // Emulated completion for CPU Version publication, without device copies.
    let step = crate::engine::Step::new(1, &[], &[]).unwrap();
    let done = unsafe { step.retirement() }.unwrap();
    let mut source = initial();
    apply(&mut source, &[7, 8, 9], 3, 0);
    unsafe { destination.restore_after_fence(&done, &source) };
    assert_eq!(destination.version(), source);
    let saved = destination.version();
    unsafe { destination.initialize_after_fence() };
    unsafe { destination.restore_after_fence(&done, &saved) };
    assert_eq!(destination.version(), saved);
    pool.release(&mut memory, destination);
    pool.retire(&mut memory).ok().unwrap();
}
#[test]
fn empty_batch_and_reinitialization_do_not_replay_prior_state() {
    unsafe { commit_batch(ptr::null(), 0) };
    let mut v = initial();
    apply(&mut v, &[7, 8], 2, 0);
    assert_eq!(v.position, 2);
    unsafe { initialize(&mut v) };
    assert_eq!((v.position, v.history, v.valid), (0, [-1, -1], 1));
}
