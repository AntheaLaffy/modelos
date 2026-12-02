// SPDX-License-Identifier: MIT
use super::*;
use core::ptr;
fn initial() -> Version {
    let mut v = Version::default();
    assert_eq!(unsafe { initialize(&mut v) }, 0);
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
    unsafe { commit_batch(&item, 1) }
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
        assert_eq!(apply(&mut v, inputs, keep, 0), 0);
        assert_eq!(v.position, u64::from(keep));
        assert_eq!(v.history[1], inputs[keep as usize - 1]);
        assert_eq!(v.valid, 1);
    }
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
    assert_eq!(v, first);
    assert_eq!(apply(&mut v, &[15], 1, 2), 0);
    assert_eq!((v.position, v.history, v.valid), (3, [12, 15], 1));
    // A padded bank written from another position cannot become a prefix hit.
    assert_eq!(apply(&mut v, &[0], 1, 0), 0);
    assert_eq!(v.valid, 0);
    assert_eq!(v.position, 1);
    assert_eq!(apply(&mut v, &[3], 1, 1), 0);
    assert_eq!(v.valid, 0);
    assert_eq!(unsafe { initialize(&mut v) }, 0);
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
    assert_eq!(unsafe { commit_batch(items.as_ptr(), 2) }, -22);
    assert_eq!((a, b), before);
    let good = [19, 20];
    items[1].tokens = good.as_ptr();
    items[1].keep = 3;
    assert_eq!(unsafe { commit_batch(items.as_ptr(), 2) }, -22);
    assert_eq!((a, b), before);
    items[1].keep = 2;
    b.valid = 2;
    let saved = b;
    assert_eq!(unsafe { commit_batch(items.as_ptr(), 2) }, -22);
    assert_eq!(a, before.0);
    assert_eq!(b, saved);
    b = before.1;
    assert_eq!(unsafe { commit_batch(items.as_ptr(), 2) }, 0);
    assert_eq!(
        (a.position, a.history, b.position, b.history),
        (1, [-1, 17], 2, [19, 20])
    );
}
#[test]
fn clone_preserves_the_complete_published_state() {
    let mut source = initial();
    assert_eq!(apply(&mut source, &[7, 8, 9], 3, 0), 0);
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
    assert_eq!(unsafe { commit_batch(ptr::null(), 0) }, 0);
    let mut v = initial();
    assert_eq!(apply(&mut v, &[7, 8], 2, 0), 0);
    assert_eq!(v.position, 2);
    assert_eq!(unsafe { initialize(&mut v) }, 0);
    assert_eq!((v.position, v.history, v.valid), (0, [-1, -1], 1));
}
