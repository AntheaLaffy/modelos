// SPDX-License-Identifier: MIT
//! Prefix publish: a computed prefix leaving its Step.
extern crate std;
use self::std::{collections::VecDeque, vec::Vec};
use super::*;
struct Saving {
    cpu: Cpu,
    start: Result<PrefixPublish>,
    replies: VecDeque<Result<PrefixPublish>>,
    starts: Vec<Work>,
    pending: Option<(Work, u64)>,
    compute_polls: u32,
    released: u32,
    dynamic: bool,
    storage: u64,
    limit: u64,
    cancelled: u32,
    quanta: Vec<u32>,
    preference: Option<Option<u32>>,
}
impl Saving {
    fn finish(&mut self, result: Result<PrefixPublish>) -> Result<PrefixPublish> {
        let result =
            if self.dynamic && self.cancelled != 0 && result == Ok(PrefixPublish::Published) {
                Ok(PrefixPublish::Skipped)
            } else {
                result
            };
        if result == Ok(PrefixPublish::Published) && !self.dynamic {
            let (work, scope) = self.pending.take().unwrap();
            self.cpu.start_prefix_publish(work, scope)?;
        } else if result == Ok(PrefixPublish::Published) || result == Ok(PrefixPublish::Skipped) {
            self.pending = None;
        }
        result
    }
}
impl Engine for Saving {
    fn prefill_quantum(&mut self, requested: u32, initial: u32, work: &[Work]) -> Result<u32> {
        self.quanta.push(requested);
        self.cpu.prefill_quantum(requested, initial, work)
    }
    fn preferred_prefix_tokens(&self, _position: u32, maximum: u32) -> Result<Option<u32>> {
        Ok(self.preference.unwrap_or(Some(maximum)))
    }
    fn dynamic_prefix(&self) -> bool {
        self.dynamic
    }
    fn prefix_host_bytes(&self) -> u64 {
        self.storage
    }
    fn set_prefix_budget(&mut self, bytes: u64) {
        self.limit = bytes;
    }
    fn cancel_prefix_publish(&mut self, ticket: u64) -> Result<()> {
        assert_eq!(ticket, 7);
        self.cancelled += 1;
        Ok(())
    }
    fn load(&mut self, i: &Image) -> Result<()> {
        self.cpu.load(i)
    }
    fn reserve(&mut self, w: Work, p: &[u32], n: u32) -> Result<()> {
        self.cpu.reserve(w, p, n)
    }
    fn run_batch(&mut self, p: Phase, w: &[Work], out: &mut [u32]) -> Result<()> {
        self.cpu.run_batch(p, w, out)
    }
    fn submit_batch(
        &mut self,
        _: u64,
        p: Phase,
        w: &[Work],
        out: &mut [u32],
        _: Option<crate::engine::policy::batch::ReadyRequest>,
    ) -> Result<bool> {
        self.run_batch(p, w, out)?;
        Ok(false)
    }
    fn poll_batch(&mut self, _: &mut [u32]) -> Result<bool> {
        self.compute_polls += 1;
        Ok(true)
    }
    fn release(&mut self, w: Work) -> Result<()> {
        self.released += 1;
        self.cpu.release(w)
    }
    fn unload(&mut self) -> Result<()> {
        self.cpu.unload()
    }
    fn prefix(&mut self, p: PrefixOp, w: Work) -> Result<()> {
        self.cpu.prefix(p, w)
    }
    fn start_prefix_publish(&mut self, w: Work, scope: u64) -> Result<PrefixPublish> {
        assert!(self.pending.is_none());
        self.starts.push(w);
        self.pending = Some((w, scope));
        if self.dynamic {
            self.storage = 10;
        }
        self.finish(self.start)
    }
    fn poll_prefix_publish(&mut self, ticket: u64) -> Result<PrefixPublish> {
        assert_eq!(ticket, 7);
        let result = self
            .replies
            .pop_front()
            .unwrap_or(Ok(PrefixPublish::Pending(ticket)));
        self.finish(result)
    }
}
fn owner() -> TestInstance<Saving> {
    let template = instance(Policy::Deadline, 2);
    let id = template.image.identity();
    let mut image = Image::candidate(id, template.image.bounds());
    image.validate(id).unwrap();
    let mut c = load_instance(
        image,
        Saving {
            cpu: Cpu::default(),
            start: Ok(PrefixPublish::Pending(7)),
            replies: VecDeque::new(),
            starts: Vec::new(),
            pending: None,
            compute_polls: 0,
            released: 0,
            dynamic: false,
            storage: 0,
            limit: 0,
            cancelled: 0,
            quanta: Vec::new(),
            preference: None,
        },
        Policy::Deadline,
    )
    .unwrap();
    c.configure_prefix_layout(true, 3, 16, 10, 10).unwrap();
    c
}
#[test]
fn a_step_answers_at_its_compute_fence_and_its_flight_waits_for_the_checkpoint() {
    let mut c = owner();
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    assert!(c.submit_step().unwrap());
    let mut events = [None; TEST_ROWS];
    // The answer goes out at the compute fence; the save is still copying.
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert_eq!(events[0].unwrap().handle, h);
    assert!(!events[0].unwrap().terminal);
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 4);
    c.acknowledge(1, h, 0).unwrap();
    for _ in 0..3 {
        assert_eq!(c.poll_step(&mut events), Ok(None));
        assert!(events.iter().all(Option::is_none));
        // The next Step waits for the copy, which reads this Step's state.
        assert!(c.step_in_flight());
        assert_eq!(c.submit_step(), Err(Error::State));
        assert_eq!(c.withdraw_admission(1, h), Err(Error::State));
        assert_eq!(c.engine.compute_polls, 1);
        assert_eq!(c.engine.starts.len(), 1);
        assert_eq!(c.engine.released, 0);
        assert_eq!(c.prefix_stats().publishes, 0);
        assert!(c.engine.cpu.key.is_none());
    }
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert!(!c.step_in_flight());
    assert_eq!(c.prefix_stats().publishes, 1);
    assert_eq!(c.engine.cpu.key, Some((1, self::std::vec![1, 2, 3])));
    assert_eq!(c.engine.compute_polls, 1);
}
#[test]
fn a_terminal_answer_keeps_its_acknowledged_transport_state_until_copy_drains() {
    let mut c = owner();
    let mut a = admission(1, 1);
    a.output = 1;
    let h = c.admit(a, &[1, 2, 3, 4]).unwrap();
    assert!(c.submit_step().unwrap());
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().terminal);
    // The transport gets its event before even the copy-start hook runs.
    assert!(c.engine.starts.is_empty());
    c.acknowledge(1, h, 10).unwrap();
    c.acknowledge(1, h, 11).unwrap();
    assert_eq!(c.request_state(1, h), Ok(RequestState::Done));
    assert_eq!(c.acknowledge(1, h, 12), Err(Error::Stale));
    c.cancel(1, h).unwrap(); // A delivered terminal is settled, still retained.
    c.quiesce().unwrap();
    for _ in 0..3 {
        assert_eq!(c.poll_step(&mut events), Ok(None));
        assert!(events.iter().all(Option::is_none));
        assert!(c.step_in_flight());
        assert_eq!(c.engine.released, 0);
        assert_eq!(c.accounting().live, 1);
        assert_eq!(c.park(), Err(Error::State));
    }
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert!(events.iter().all(Option::is_none));
    assert!(!c.step_in_flight());
    assert_eq!(c.engine.released, 1);
    assert_eq!(c.accounting().live, 0);
    assert_eq!(c.state(), InstanceState::Drained);
    assert_eq!(c.request_state(1, h), Err(Error::Stale));
}
#[test]
fn final_decode_answers_before_snapshot_and_releases_after_its_transport_and_copy() {
    let mut c = owner();
    let old = c.prefix.take().unwrap();
    c.accounting.host -= old.host;
    c.accounting.device -= old.device;
    c.engine.dynamic = true;
    c.engine.preference = Some(None);
    c.engine.start = Ok(PrefixPublish::Published);
    let mut a = admission(1, 1);
    a.output = 2;
    let h = c.admit(a, &[1, 2, 3, 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    c.submit_step().unwrap();
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(!events[0].unwrap().terminal);
    c.acknowledge(1, h, 0).unwrap();
    c.engine.start = Ok(PrefixPublish::Pending(7));
    c.submit_step().unwrap();
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().terminal);
    assert_eq!(c.engine.starts.len(), 1);
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.engine.starts.len(), 2);
    assert_eq!(c.engine.starts[1].position, 4);
    c.acknowledge(1, h, 0).unwrap();
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.engine.released, 0);
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.engine.released, 1);
}
#[test]
fn batch_terminal_transport_references_retire_once_after_the_last_snapshot() {
    let mut c = owner();
    let mut a = admission(1, 1);
    a.output = 1;
    let h1 = c.admit(a, &[1, 2, 3, 4]).unwrap();
    let mut a = admission(2, 1);
    a.output = 1;
    a.session = 2;
    let h2 = c.admit(a, &[5, 6, 7, 8]).unwrap();
    c.submit_step().unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(2)));
    assert!(events[..2].iter().all(|e| e.unwrap().terminal));
    c.acknowledge(1, h1, 0).unwrap();
    c.acknowledge(1, h1, 0).unwrap();
    c.acknowledge(2, h2, 0).unwrap();
    assert!(c.engine.starts.is_empty());
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.engine.starts.len(), 1);
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.engine.released, 0);
    assert_eq!(c.engine.starts.len(), 2);
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.engine.released, 1);
    assert_eq!(c.request_state(1, h1), Err(Error::Stale));
    assert_eq!(c.request_state(2, h2), Ok(RequestState::Done));
    c.acknowledge(2, h2, 0).unwrap();
    assert_eq!(c.engine.released, 2);
}
#[test]
fn an_uncertain_copy_keeps_terminal_state_even_after_transport_acknowledgement() {
    let mut c = owner();
    let mut a = admission(1, 1);
    a.output = 1;
    let h = c.admit(a, &[1, 2, 3, 4]).unwrap();
    c.submit_step().unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    c.acknowledge(1, h, 0).unwrap();
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.poll_step(&mut events), Ok(None));
    c.engine.replies.push_back(Err(Error::Stale));
    assert_eq!(c.poll_step(&mut events), Err(Error::Quarantined));
    assert_eq!(c.request_state(1, h), Ok(RequestState::Quarantined));
    assert_eq!(c.engine.released, 0);
    assert_eq!(c.accounting().live, 1);
    assert!(c.step_in_flight());
}
#[test]
fn cancellation_drains_save_before_terminal_event_and_transport_release() {
    let mut c = owner();
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    c.submit_step().unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(!events[0].unwrap().cancelled);
    c.cancel(1, h).unwrap();
    c.quiesce().unwrap();
    assert_eq!(c.park(), Err(Error::State));
    assert_eq!(c.retire(), Err(Error::State));
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.engine.released, 0);
    c.engine.replies.push_back(Ok(PrefixPublish::Skipped));
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    assert_eq!(c.prefix_stats().publishes, 0);
    assert_eq!(c.engine.released, 0);
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.engine.released, 1);
    assert_eq!(c.state(), InstanceState::Drained);
}
#[test]
fn each_batch_publication_starts_once_and_the_flight_waits_for_the_last_fence() {
    let mut c = owner();
    c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    c.admit(admission(2, 1), &[5, 6, 7, 8]).unwrap();
    c.submit_step().unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(2)));
    assert!(c.step_in_flight());
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.engine.starts.len(), 2);
    assert_eq!(c.prefix_stats().publishes, 1);
    assert_eq!(c.engine.compute_polls, 1);
    assert!(events.iter().all(Option::is_none));
    c.engine.replies.push_back(Ok(PrefixPublish::Skipped));
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.engine.starts.len(), 2);
    assert_eq!(c.prefix_stats().publishes, 1);
    assert_eq!(c.accounting().steps, 2);
    assert!(!c.step_in_flight());
}
#[test]
fn changed_or_zero_ticket_and_uncertain_copies_quarantine_without_freeing() {
    for start in [Ok(PrefixPublish::Pending(0)), Err(Error::Engine)] {
        let mut c = owner();
        c.engine.start = start;
        c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
        c.submit_step().unwrap();
        assert_eq!(c.poll_step(&mut [None; TEST_ROWS]), Err(Error::Quarantined));
        assert!(c.step_in_flight());
        assert_eq!(c.engine.released, 0);
    }
    for reply in [Ok(PrefixPublish::Pending(8)), Err(Error::Stale)] {
        let mut c = owner();
        let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
        c.submit_step().unwrap();
        assert_eq!(c.poll_step(&mut [None; TEST_ROWS]), Ok(Some(1)));
        c.engine.replies.push_back(reply);
        assert_eq!(c.poll_step(&mut [None; TEST_ROWS]), Err(Error::Quarantined));
        assert_eq!(c.request_state(1, h), Ok(RequestState::Quarantined));
        assert_eq!(c.accounting().live, 1);
        assert_eq!(c.engine.released, 0);
        assert_eq!(c.retire(), Err(Error::State));
        assert!(c.step_in_flight());
    }
}

#[test]
fn dynamic_snapshot_eligibility_and_host_charges_need_no_fixed_prefix_length() {
    let mut c = owner();
    let old = c.prefix.take().unwrap();
    c.accounting.host -= old.host;
    c.accounting.device -= old.device;
    c.engine.dynamic = true;
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4, 5]).unwrap();
    assert!(c.submit_step().unwrap());
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.engine.starts.len(), 1);
    assert_eq!(c.engine.limit, 70);
    // The retained transfer's budget is included before another admission.
    c.admit(admission(2, 1), &[6, 7]).unwrap();
    assert_eq!(c.prefix_charged, 10);
    assert_eq!(c.accounting.host, 50);
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.prefix_stats().publishes, 1);
    assert!(events.iter().all(Option::is_none));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 4);
}
#[test]
fn a_cancelled_dynamic_save_keeps_the_original_ticket_until_provider_drainage() {
    let mut c = owner();
    let old = c.prefix.take().unwrap();
    c.accounting.host -= old.host;
    c.accounting.device -= old.device;
    c.engine.dynamic = true;
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    c.submit_step().unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(None));
    c.cancel(1, h).unwrap();
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert!(c.engine.cancelled > 0);
    assert_eq!(c.engine.released, 0);
    assert_eq!(c.prefix_stats().publishes, 0);
    c.engine.replies.push_back(Ok(PrefixPublish::Published));
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert_eq!(c.prefix_stats().publishes, 0);
    assert!(events[0].unwrap().cancelled);
}

fn dynamic_owner() -> TestInstance<Saving> {
    let mut c = owner();
    let old = c.prefix.take().unwrap();
    c.accounting.host -= old.host;
    c.accounting.device -= old.device;
    c.engine.dynamic = true;
    c.engine.start = Ok(PrefixPublish::Published);
    c.image.bounds.max_prompt = 256;
    c.image.bounds.max_sequence = 272;
    c.image.bounds.prefill_quantum = 128;
    c.budget.prefill_tokens = 128;
    c
}
#[test]
fn dynamic_shared_prompts_expose_current_state_before_the_last_input() {
    let mut c = dynamic_owner();
    let prompt = self::std::vec![17;128];
    let mut a = admission(1, 1);
    a.output = 1;
    let h = c.admit(a, &prompt).unwrap();
    c.submit_step().unwrap();
    assert_eq!(c.engine.quanta, [127]);
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert!(events.iter().all(Option::is_none));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 127);
    assert_eq!(c.prefix_stats().publishes, 1);
    c.submit_step().unwrap();
    assert_eq!(c.engine.quanta, [127, 128]);
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert_eq!(events[0].unwrap().handle, h);
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 128);
}
#[test]
fn requests_without_a_sharing_scope_keep_the_original_full_prompt_budget() {
    let mut c = dynamic_owner();
    let prompt = self::std::vec![17;128];
    let mut a = admission(1, 1);
    a.output = 1;
    a.sharing_scope = 0;
    c.admit(a, &prompt).unwrap();
    c.submit_step().unwrap();
    assert_eq!(c.engine.quanta, [128]);
    assert_eq!(c.poll_step(&mut [None; TEST_ROWS]), Ok(Some(1)));
    assert!(c.engine.starts.is_empty());
}

#[test]
fn dynamic_snapshot_ram_allowance_preserves_request_geometry_and_survives_placement() {
    let mut c = owner();
    let old = c.prefix.take().unwrap();
    c.accounting.host -= old.host;
    c.accounting.device -= old.device;
    c.engine.dynamic = true;
    let original_host = c.image.bounds.host;
    let slots = c.request_capacity();
    let batch = c.image.bounds.max_batch;
    assert_eq!(c.set_prefix_ram(u64::MAX), Err(Error::Capacity));
    assert!(c.prefix_ram_grant.is_none());
    // The owner writes the room the RAM share leaves each pass; a later
    // write replaces the last.
    assert_eq!(c.set_prefix_ram(999), Ok(()));
    assert_eq!(c.set_prefix_ram(200), Ok(()));
    assert_eq!(c.prefix_ram_grant, Some(200));
    assert_eq!(c.image.bounds.host, original_host);
    assert_eq!(c.request_capacity(), slots);
    assert_eq!(c.image.bounds.max_batch, batch);
    c.engine.storage = 150;
    c.refresh_prefix_charge().unwrap();
    assert_eq!(c.accounting.host, c.image.bounds.weights_host + 150);
    assert_eq!(c.prefix_charged, 150);
    assert!(c.accounting.host > original_host);
    assert!(c.available_admissions() <= batch);
    c.placement_weights(30, 20).unwrap();
    assert_eq!(c.accounting.host, 180);
    c.refresh_prefix_charge().unwrap();
    assert_eq!(
        c.accounting.host, 180,
        "weight placement must not erase a retained snapshot charge"
    );
    c.engine.storage = 10;
    c.refresh_prefix_charge().unwrap();
    assert_eq!(c.accounting.host, 40);
    assert_eq!(c.prefix_charged, 10);
    c.engine.storage = 400;
    assert_eq!(c.refresh_prefix_charge(), Err(Error::Capacity));
    assert_eq!(c.accounting.host, 40);
    // A share that shrank below what the Store holds keeps its charge
    // valid until the Store gives the rest back.
    c.engine.storage = 150;
    c.refresh_prefix_charge().unwrap();
    c.set_prefix_ram(5).unwrap();
    assert_eq!(c.prefix_ram_grant, Some(150));
    c.refresh_prefix_charge().unwrap();
    // A save admitted since the last refresh already holds its frame. The
    // ceiling covers what the Store holds now, so the next poll's charge
    // refresh passes: in rq1-count-2-modelos Instance 2's Store grew between
    // refreshes as its share fell to 0, the ceiling stayed at the older
    // charge, and every engine pass failed with Capacity.
    c.engine.storage = 180;
    c.set_prefix_ram(5).unwrap();
    assert_eq!(c.prefix_ram_grant, Some(180));
    c.refresh_prefix_charge().unwrap();
    assert_eq!(c.prefix_charged, 180);
    c.engine.storage = 10;
    c.refresh_prefix_charge().unwrap();
    c.set_prefix_ram(200).unwrap();
    c.admit(admission(9, 1), &[1, 2, 3, 4, 5]).unwrap();
    c.submit_step().unwrap();
    assert_eq!(c.poll_step(&mut [None; TEST_ROWS]), Ok(None));
    assert_eq!(
        c.engine.limit, 260,
        "provider receives granted headroom minus ordinary charges"
    );
}

#[test]
fn dynamic_cache_split_uses_the_provider_preference_and_can_leave_a_remainder_unsplit() {
    let mut c = dynamic_owner();
    let prompt = self::std::vec![17;125];
    let mut a = admission(1, 1);
    a.output = 1;
    c.engine.preference = Some(Some(64));
    let h = c.admit(a, &prompt).unwrap();
    c.submit_step().unwrap();
    assert_eq!(c.engine.quanta, [64]);
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert!(events.iter().all(Option::is_none));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 64);
    c.engine.preference = Some(None);
    c.submit_step().unwrap();
    assert_eq!(c.engine.quanta, [64, 128]);
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 125);
    for invalid in [0, 125] {
        let mut c = dynamic_owner();
        c.engine.preference = Some(Some(invalid));
        c.admit(a, &prompt).unwrap();
        assert_eq!(c.submit_step(), Err(Error::Invalid));
        assert!(c.engine.quanta.is_empty());
    }
}

#[test]
fn flushing_between_a_terminal_event_and_snapshot_start_skips_the_old_publication() {
    let mut c = owner();
    let mut a = admission(1, 1);
    a.output = 1;
    let h = c.admit(a, &[1, 2, 3, 4]).unwrap();
    c.submit_step().unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().terminal);
    assert!(c.engine.starts.is_empty());
    c.acknowledge(1, h, 0).unwrap();
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.engine.released, 0);
    c.flush_prefix().unwrap();
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert!(c.engine.starts.is_empty());
    assert!(c.engine.pending.is_none());
    assert_eq!(c.prefix_stats().publishes, 0);
    assert_eq!(c.engine.released, 1);
    assert!(!c.step_in_flight());
    assert_eq!(c.accounting().live, 0);
}

#[test]
fn a_terminal_without_a_due_snapshot_retires_in_the_original_poll() {
    let mut c = owner();
    let mut a = admission(1, 1);
    a.output = 1;
    a.sharing_scope = 0;
    let h = c.admit(a, &[1, 2, 3, 4]).unwrap();
    c.submit_step().unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().terminal);
    assert!(c.engine.starts.is_empty());
    assert!(!c.step_in_flight());
    c.acknowledge(1, h, 0).unwrap();
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.engine.released, 1);
}
