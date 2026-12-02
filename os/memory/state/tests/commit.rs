// SPDX-License-Identifier: MIT
use super::*;
use core::ptr;
fn initial() -> Version {
    let mut v = Version::default();
    assert_eq!(unsafe { initialize(&mut v) }, 0);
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
    // A padded bank written from another position cannot become a prefix hit.
    apply(&mut v, &[0], 1, 0);
    assert_eq!(v.valid, 0);
    assert_eq!(v.position, 1);
    apply(&mut v, &[3], 1, 1);
    assert_eq!(v.valid, 0);
    assert_eq!(unsafe { initialize(&mut v) }, 0);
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
fn clone_preserves_the_complete_published_state() {
    let mut source = initial();
    apply(&mut source, &[7, 8, 9], 3, 0);
    let mut destination = initial();
    unsafe { copy_version(&mut destination, &source) };
    assert_eq!(
        (destination.position, destination.history, destination.valid),
        (3, [8, 9], 1)
    );
    assert_eq!(destination, source);
    let saved = destination;
    let p = &mut destination as *mut Version;
    unsafe { copy_version(p, p) };
    assert_eq!(destination, saved);
    destination = Version::default();
    unsafe { copy_version(&mut destination, &source) };
    assert_eq!(destination, source);
}
#[test]
fn empty_batch_and_reinitialization_do_not_replay_prior_state() {
    unsafe { commit_batch(ptr::null(), 0) };
    let mut v = initial();
    apply(&mut v, &[7, 8], 2, 0);
    assert_eq!(v.position, 2);
    assert_eq!(unsafe { initialize(&mut v) }, 0);
    assert_eq!((v.position, v.history, v.valid), (0, [-1, -1], 1));
}
