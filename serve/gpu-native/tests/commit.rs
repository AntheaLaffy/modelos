// SPDX-License-Identifier: MIT
use core::{mem::MaybeUninit, ptr};
use modelos_gpu_native::commit::*;
fn initial() -> Version {
    let mut v = Version::default();
    assert_eq!(unsafe { mos_commit_initialize(&mut v) }, 0);
    v
}
fn apply(v: &mut Version, tokens: &[i32], keep: u32, position: u64) -> i32 {
    let item = Commit {
        version: v,
        tokens: tokens.as_ptr(),
        rows: tokens.len() as u32,
        keep,
        position,
    };
    unsafe { mos_commit_batch(&item, 1) }
}
#[test]
fn accepted_inputs_and_zero_keep_define_consumed_position() {
    let mut v = initial();
    assert_eq!(v.history, [-1, -1]);
    assert_eq!(apply(&mut v, &[11, 12, 13, 14], 2, 0), 0);
    assert_eq!((v.position, v.history, v.valid), (2, [11, 12], 1));
    let first = v;
    assert_eq!(apply(&mut v, &[999], 0, 2), 0);
    assert_eq!(
        (v.position, v.history, v.valid),
        (first.position, first.history, 1)
    );
    assert!(v.epoch > first.epoch);
    assert_eq!(apply(&mut v, &[15], 1, 2), 0);
    assert_eq!((v.position, v.history, v.valid), (3, [12, 15], 1));
    // A padded bank written from another position cannot become a prefix hit.
    assert_eq!(apply(&mut v, &[0], 1, 0), 0);
    assert_eq!(v.valid, 0);
    assert_eq!(v.position, 1);
    assert_eq!(apply(&mut v, &[3], 1, 1), 0);
    assert_eq!(v.valid, 0);
    assert_eq!(unsafe { mos_commit_initialize(&mut v) }, 0);
    assert_eq!((v.position, v.history, v.valid), (0, [-1, -1], 1));
}
#[test]
fn complete_batch_failure_never_publishes_an_earlier_row() {
    let mut a = initial();
    let mut b = initial();
    let before = (a, b);
    let ta = [17, 18];
    let tb = [19, -1];
    let mut items = [
        Commit {
            version: &mut a,
            tokens: ta.as_ptr(),
            rows: 2,
            keep: 1,
            position: 0,
        },
        Commit {
            version: &mut b,
            tokens: tb.as_ptr(),
            rows: 2,
            keep: 2,
            position: 0,
        },
    ];
    assert_eq!(unsafe { mos_commit_batch(items.as_ptr(), 2) }, -22);
    assert_eq!((a, b), before);
    let good = [19, 20];
    items[1].tokens = good.as_ptr();
    items[1].version = items[0].version;
    assert_eq!(unsafe { mos_commit_batch(items.as_ptr(), 2) }, -22);
    assert_eq!((a, b), before);
    items[1].version = &mut b;
    items[1].position = u64::MAX;
    assert_eq!(unsafe { mos_commit_batch(items.as_ptr(), 2) }, -22);
    assert_eq!((a, b), before);
    items[1].position = 0;
    b.epoch = u64::MAX;
    let saved = b;
    assert_eq!(unsafe { mos_commit_batch(items.as_ptr(), 2) }, -75);
    assert_eq!(a, before.0);
    assert_eq!(b, saved);
    b = before.1;
    assert_eq!(unsafe { mos_commit_batch(items.as_ptr(), 2) }, 0);
    assert_eq!(
        (a.position, a.history, b.position, b.history),
        (1, [-1, 17], 2, [19, 20])
    );
}
#[test]
fn clone_preserves_consumed_state_but_uses_destination_epoch() {
    let mut source = initial();
    assert_eq!(apply(&mut source, &[7, 8, 9], 3, 0), 0);
    let mut destination = initial();
    let epoch = destination.epoch;
    assert_eq!(unsafe { mos_commit_clone(&mut destination, &source) }, 0);
    assert_eq!(
        (destination.position, destination.history, destination.valid),
        (3, [8, 9], 1)
    );
    assert_eq!(destination.epoch, epoch + 1);
    let saved = destination;
    let p = &mut destination as *mut Version;
    assert_eq!(unsafe { mos_commit_clone(p, p) }, 0);
    assert_eq!(destination, saved);
    destination.epoch = u64::MAX;
    let saved = destination;
    assert_eq!(unsafe { mos_commit_clone(&mut destination, &source) }, -75);
    assert_eq!(destination, saved);
}
#[test]
fn aliases_alignment_and_empty_batch() {
    assert_eq!(unsafe { mos_commit_batch(ptr::null(), 0) }, 0);
    assert_eq!(unsafe { mos_commit_initialize(ptr::null_mut()) }, -22);
    let mut storage = MaybeUninit::<[u64; 8]>::zeroed();
    let misaligned = unsafe { storage.as_mut_ptr().cast::<u8>().add(1).cast::<Version>() };
    assert_eq!(unsafe { mos_commit_initialize(misaligned) }, -22);
    let mut v = initial();
    let old = v;
    let item = Commit {
        version: &mut v,
        tokens: v.history.as_ptr(),
        rows: 1,
        keep: 1,
        position: 0,
    };
    assert_eq!(unsafe { mos_commit_batch(&item, 1) }, -22);
    assert_eq!(v, old);
}
