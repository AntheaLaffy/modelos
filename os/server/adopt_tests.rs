// SPDX-License-Identifier: MIT
extern crate std;

use super::*;

// These touch only the adapter's own state. Every path through `poll_steps`
// and `post_steps` reaches an Instance, and an Instance's engine entry points
// exist in the booted image; `engine::turn`'s tests cover that behaviour with
// a plain Instance instead.

#[test]
fn a_new_cycle_serves_nothing_and_reads_no_events() {
    let cycle = EngineCycle::new(250_000);
    assert_eq!(cycle.current, None);
    assert_eq!(cycle.window, 250_000, "the Image's batching deadline");
    assert!(cycle.events.iter().all(|event| event.is_none()));
}

#[test]
fn the_event_buffer_holds_a_full_owner_batch() {
    // An Instance publishes at most one event per row, and the owner's row
    // batch is 16; 32 leaves room for a mixed Step that publishes twice.
    assert!(OWNER_EVENTS >= 2 * crate::engine::turn::OWNER_BATCH as usize);
}

#[test]
fn a_missing_instance_is_a_fault_a_retry_would_hide() {
    // Acknowledging a Request that already moved on would acknowledge the
    // wrong one, so the error is reported rather than retried.
    assert_eq!(ACK_LOST, Error::Stale);
}
