// SPDX-License-Identifier: MIT
use super::*;
extern crate std;
use std::vec;
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

fn saved<'a>(tokens: &'a [u32], position: usize) -> CachedCheckpoint<'a, usize> {
    CachedCheckpoint {
        tokens: &tokens[..position],
        snapshot: position,
    }
}

#[test]
fn six_running_checkpoints_keep_root_and_rotate_other_slots_by_use() {
    let tokens = [7; 20];
    let mut policy = CheckpointPolicy::new();
    for n in 1..=6 {
        assert_eq!(policy.record(saved(&tokens, n)), None);
    }
    assert_eq!(policy.touch(2), Some(saved(&tokens, 2)));
    assert_eq!(policy.record(saved(&tokens, 7)), Some(saved(&tokens, 3)));
    assert_eq!(policy.record(saved(&tokens, 8)), Some(saved(&tokens, 4)));
    // Landing on an existing length is a use. Its newly supplied handle is
    // returned untouched; the shared owner still retains the original one.
    assert_eq!(
        policy.record(CachedCheckpoint {
            tokens: &tokens[..5],
            snapshot: 99
        }),
        Some(CachedCheckpoint {
            tokens: &tokens[..5],
            snapshot: 99
        })
    );
    assert_eq!(policy.record(saved(&tokens, 9)), Some(saved(&tokens, 6)));
    let mut held = policy
        .entries
        .iter()
        .flatten()
        .map(|e| e.checkpoint.snapshot)
        .collect::<std::vec::Vec<_>>();
    held.sort_unstable();
    assert_eq!(held, [1, 2, 5, 7, 8, 9]);
    policy.clear();
    assert!(policy.entries.iter().all(|e| e.is_none()));
}
