// SPDX-License-Identifier: MIT
//! Turns: which Requests a pass advances.
extern crate std;

use super::*;
use crate::engine::objects::Handle;

/// A plain Instance: records what the loop asked for and answers yes or no,
/// so a test can state a rule without a device.
struct Fake {
    in_flight: bool,
    ready: Ready,
    window_open: bool,
    budget: std::vec::Vec<(u32, u32, u32)>,
    submitted: std::vec::Vec<bool>,
    /// The result each `submit` returns, consumed in order.
    submissions: std::vec::Vec<Result<bool>>,
    pending_events: usize,
    acks: usize,
    /// Whether a failed submit leaves the Instance in flight.
    fail_in_flight: bool,
}

impl Fake {
    fn new(ready: Ready) -> Self {
        Self {
            in_flight: false,
            ready,
            window_open: true,
            budget: std::vec::Vec::new(),
            submitted: std::vec::Vec::new(),
            submissions: std::vec::Vec::new(),
            pending_events: 0,
            acks: 0,
            fail_in_flight: false,
        }
    }
    fn answering(mut self, results: std::vec::Vec<Result<bool>>) -> Self {
        self.submissions = results;
        self
    }
}

impl Instance for Fake {
    fn in_flight(&self) -> bool {
        self.in_flight
    }
    fn ready(&self) -> Result<Ready> {
        Ok(self.ready)
    }
    fn gather(&mut self, _: Ready, _: u64) -> bool {
        self.window_open
    }
    fn budget(&mut self, tokens: u32, prefill: u32, decode: u32) -> Result<()> {
        self.budget.push((tokens, prefill, decode));
        Ok(())
    }
    fn submit(&mut self) -> Result<bool> {
        let next = if self.submissions.is_empty() {
            Ok(true)
        } else {
            self.submissions.remove(0)
        };
        self.submitted.push(next.is_ok());
        match next {
            Ok(accepted) => {
                self.in_flight = accepted;
                Ok(accepted)
            }
            Err(error) => {
                self.in_flight = self.fail_in_flight;
                Err(error)
            }
        }
    }
    fn poll(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>> {
        if self.pending_events == 0 {
            return Ok(None);
        }
        let count = self.pending_events.min(events.len());
        for (index, slot) in events[..count].iter_mut().enumerate() {
            *slot = Some(Event {
                handle: Handle {
                    slot: index as u32,
                    generation: 1,
                },
                request: 1,
                session: 1,
                token: 7,
                sequence: index as u32,
                terminal: false,
                cancelled: false,
            });
        }
        self.pending_events -= count;
        // Publishing events is the fence: the Step has ended, so the
        // Instance's channel is free for the next post.
        self.in_flight = false;
        Ok(Some(count))
    }
    fn ack(&mut self, _: &Event, _: u64) -> Result<()> {
        self.acks += 1;
        Ok(())
    }
}

#[test]
fn a_step_in_flight_blocks_the_next_post() {
    let mut fake = Fake::new(Ready {
        prefill: 0,
        decode: 1,
    });
    fake.in_flight = true;
    assert_eq!(post(&mut fake, 0), Ok(0));
    assert!(fake.submitted.is_empty(), "nothing posted over a live Step");
    assert!(fake.budget.is_empty());
}

#[test]
fn an_idle_instance_posts_nothing() {
    let mut fake = Fake::new(Ready::default());
    assert_eq!(post(&mut fake, 0), Ok(0));
    assert!(fake.submitted.is_empty());
}

#[test]
fn a_prompt_inside_its_window_waits() {
    let mut fake = Fake::new(Ready {
        prefill: 3,
        decode: 0,
    });
    fake.window_open = false;
    assert_eq!(post(&mut fake, 10), Ok(0));
    assert!(fake.submitted.is_empty(), "the window has not passed");
}

#[test]
fn a_ready_step_is_bounded_then_submitted() {
    let mut fake = Fake::new(Ready {
        prefill: 1,
        decode: 2,
    });
    assert_eq!(post(&mut fake, 0), Ok(1));
    assert_eq!(fake.budget, [(u32::MAX, OWNER_BATCH, OWNER_BATCH)]);
    assert_eq!(fake.submitted.len(), 1);
}

#[test]
fn a_refused_frame_retries_once_with_one_row() {
    // An old Image rejects the whole-prefill frame before accepting any Op.
    let mut fake = Fake::new(Ready {
        prefill: 0,
        decode: 4,
    })
    .answering(std::vec![Err(Error::Invalid), Ok(true)]);
    assert_eq!(post(&mut fake, 0), Ok(1));
    assert_eq!(
        fake.budget,
        [
            (u32::MAX, OWNER_BATCH, OWNER_BATCH),
            (u32::MAX, RETRY_BATCH, RETRY_BATCH)
        ],
        "the retry asks for one row, not the batch"
    );
}

#[test]
fn a_refused_frame_with_no_decode_work_is_not_retried() {
    let mut fake = Fake::new(Ready {
        prefill: 2,
        decode: 0,
    })
    .answering(std::vec![Err(Error::Invalid)]);
    assert_eq!(post(&mut fake, 0), Err(Error::Invalid));
    assert_eq!(fake.submitted.len(), 1, "one attempt, not two");
}

#[test]
fn an_uncertain_submission_is_never_retried() {
    // The retry needs proof that no Op was accepted; a live Step is that
    // proof's absence, so the failure is reported instead.
    let mut fake = Fake::new(Ready {
        prefill: 0,
        decode: 1,
    })
    .answering(std::vec![Err(Error::Invalid)]);
    fake.fail_in_flight = true;
    assert_eq!(post(&mut fake, 0), Err(Error::Invalid));
    assert_eq!(fake.submitted.len(), 1);
}

#[test]
fn a_poll_with_no_events_accounts_nothing() {
    let mut fake = Fake::new(Ready::default());
    let mut events = [None, None];
    assert_eq!(poll(&mut fake, &mut events, 0), Ok(0));
    assert_eq!(fake.acks, 0);
}

#[test]
fn every_polled_event_is_acknowledged_in_order() {
    let mut fake = Fake::new(Ready::default());
    fake.pending_events = 2;
    let mut events = [None, None];
    assert_eq!(poll(&mut fake, &mut events, 0), Ok(2));
    assert_eq!(fake.acks, 2, "each event is acknowledged after its token");
}

#[test]
fn a_turn_polls_before_it_posts() {
    // The fence that says a Step finished is what frees the channel its next
    // Step needs. Posting first would cost every Instance a turn per token.
    let mut fake = Fake::new(Ready {
        prefill: 0,
        decode: 1,
    });
    fake.in_flight = true;
    fake.pending_events = 1;
    let mut events = [None];
    let turn = turn(&mut fake, &mut events, 0).unwrap();
    assert_eq!(turn.polled, 1);
    assert_eq!(turn.posted, 1, "the polled Step freed the channel");
    assert_eq!(turn, Turn { polled: 1, posted: 1 });
}