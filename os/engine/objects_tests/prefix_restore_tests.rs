//! Prefix restore: a saved prefix reloaded into a live table.
extern crate std;
use self::std::{collections::VecDeque, vec, vec::Vec};
use super::*;
struct AsyncPrefix {
    cpu: Cpu,
    start: Result<PrefixRestore>,
    polls: VecDeque<Result<PrefixRestore>>,
    scopes: Vec<u64>,
    retained_prompt: Vec<u32>,
    cancelled: Vec<u64>,
    released: u32,
    serial_restore: bool,
    steps: Vec<Vec<Work>>,
}
impl Engine for AsyncPrefix {
    fn prefix_restore_serializes_steps(&self) -> bool {
        self.serial_restore
    }
    fn load(&mut self, image: &Image) -> Result<()> {
        self.cpu.load(image)
    }
    fn reserve(&mut self, work: Work, prompt: &[u32], output: u32) -> Result<()> {
        assert_eq!(work.position, 0);
        self.cpu.reserve(work, prompt, output)
    }
    fn submit_batch(
        &mut self,
        _: u64,
        _phase: Phase,
        work: &[Work],
        out: &mut [u32],
        _: Option<crate::engine::policy::batch::ReadyRequest>,
    ) -> Result<bool> {
        self.steps.push(work.to_vec());
        self.cpu.execute(work, out)?;
        Ok(true)
    }
    fn release(&mut self, work: Work) -> Result<()> {
        self.released += 1;
        self.cpu.release(work)
    }
    fn unload(&mut self) -> Result<()> {
        self.cpu.unload()
    }
    fn prefix(&mut self, op: PrefixOp, work: Work) -> Result<()> {
        self.cpu.prefix(op, work)
    }
    fn start_prefix_restore(
        &mut self,
        _: Work,
        prompt: &[u32],
        scope: u64,
    ) -> Result<PrefixRestore> {
        self.scopes.push(scope);
        self.retained_prompt = prompt.to_vec();
        self.start
    }
    fn poll_prefix_restore(&mut self, ticket: u64) -> Result<PrefixRestore> {
        assert_eq!(ticket, 7);
        self.polls
            .pop_front()
            .unwrap_or(Ok(PrefixRestore::Pending(ticket)))
    }
    fn cancel_prefix_restore(&mut self, ticket: u64) -> Result<()> {
        self.cancelled.push(ticket);
        Ok(())
    }
}
fn owner(start: Result<PrefixRestore>) -> TestInstance<AsyncPrefix> {
    let template = instance(Policy::Deadline, 2);
    let id = template.image.identity();
    let mut image = Image::candidate(id, template.image.bounds());
    image.validate(id).unwrap();
    load_instance(
        image,
        AsyncPrefix {
            cpu: Cpu {
                fail: false,
                copies: [0; 4],
                defer_publish: false,
                ..Cpu::default()
            },
            start,
            polls: VecDeque::new(),
            scopes: vec![],
            retained_prompt: vec![],
            cancelled: vec![],
            released: 0,
            serial_restore: false,
            steps: vec![],
        },
        Policy::Deadline,
    )
    .unwrap()
}
fn ready(consumed: u32, source: PrefixSource) -> PrefixRestore {
    PrefixRestore::Restored(PrefixReceipt { consumed, source })
}
#[test]
fn pending_restore_excludes_only_its_request_and_counts_after_all_fences() {
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    let mut prompt = vec![1, 2, 3, 4];
    let h = c.admit(admission(1, 1), &prompt).unwrap();
    prompt.fill(99); // The provider kept its owned key, not admission's borrow.
    assert_eq!(c.engine.retained_prompt, [1, 2, 3, 4]);
    assert_eq!(c.engine.scopes, [1]);
    assert_eq!(c.request_state(1, h), Ok(RequestState::Restoring));
    assert_eq!(c.request_counts(), (0, 1));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    assert_eq!(c.prefix_stats().hits, 0);
    assert_eq!(c.prefix_sources(), [0; 3]);
    assert_eq!(c.ready_work().prefill, 0);
    assert!(!c.submit_step().unwrap());
    // An unrelated nonsharing request can compute during the restore.
    let mut a = admission(2, 2);
    a.sharing_scope = 0;
    let other = c.admit(a, &[8, 9]).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, other);
    assert!(c.engine.steps.iter().flatten().all(|w| w.handle != h));
    c.engine.polls.push_back(Ok(ready(3, PrefixSource::Disk)));
    c.poll_step(&mut events).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 3);
    assert_eq!(c.prefix_stats().hits, 1);
    assert_eq!(c.prefix_stats().skipped_tokens, 3);
    assert_eq!(c.prefix_sources(), [0, 0, 3]);
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(c.engine.steps.last().unwrap()[0].position, 3);
}
#[test]
fn terminal_miss_returns_to_zero_without_a_hit_and_scope_zero_skips_lookup() {
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    c.engine.polls.push_back(Ok(PrefixRestore::Miss));
    c.poll_step(&mut [None; TEST_ROWS]).unwrap();
    assert_eq!(c.request_state(1, h), Ok(RequestState::Admitted));
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    assert_eq!(c.prefix_stats().hits, 0);
    let mut a = admission(2, 2);
    a.sharing_scope = 0;
    c.admit(a, &[1, 2]).unwrap();
    assert_eq!(c.engine.scopes.len(), 1);
}
#[test]
fn cancellation_retains_all_backing_until_terminal_poll_and_then_transport_ack() {
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    assert_eq!(c.withdraw_admission(1, h), Err(Error::State));
    c.cancel(1, h).unwrap();
    c.cancel(1, h).unwrap();
    assert_eq!(c.engine.cancelled, [7]);
    c.quiesce().unwrap();
    assert_eq!(c.park(), Err(Error::State));
    assert_eq!(c.retire(), Err(Error::State));
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    assert_eq!(c.engine.released, 0);
    assert_eq!(c.accounting().live, 1);
    c.engine.polls.push_back(Ok(ready(3, PrefixSource::Ram)));
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    assert_eq!(c.engine.released, 0);
    assert_eq!(c.prefix_stats().hits, 0);
    assert_eq!(c.prefix_sources(), [0; 3]);
    c.acknowledge(1, h, 0).unwrap();
    assert_eq!(c.engine.released, 1);
    assert_eq!(c.state(), InstanceState::Drained);
    assert_eq!(c.poll_step(&mut events), Err(Error::State));
}
#[test]
fn invalid_terminal_positions_or_changed_tickets_quarantine_without_freeing() {
    for result in [
        ready(0, PrefixSource::Vram),
        ready(4, PrefixSource::Ram),
        ready(5, PrefixSource::Disk),
        PrefixRestore::Pending(8),
    ] {
        let mut c = owner(Ok(PrefixRestore::Pending(7)));
        let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
        c.engine.polls.push_back(Ok(result));
        assert_eq!(c.poll_step(&mut [None; TEST_ROWS]), Err(Error::Quarantined));
        assert_eq!(c.request_state(1, h), Ok(RequestState::Quarantined));
        assert_eq!(c.accounting().live, 1);
        assert_eq!(c.engine.released, 0);
        assert_eq!(c.prefix_stats().hits, 0);
        assert_eq!(c.retire(), Err(Error::State));
    }
}
#[test]
fn uncertain_start_or_poll_preserves_image_and_destination_reservations() {
    for start in [Err(Error::Engine), Ok(PrefixRestore::Pending(0))] {
        let mut c = owner(start);
        assert_eq!(c.admit(admission(1, 1), &[1, 2]), Err(Error::Quarantined));
        assert_eq!(c.accounting().live, 1);
        assert_eq!(c.engine.released, 0);
        assert_eq!(c.state(), InstanceState::Failed);
    }
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    let h = c.admit(admission(1, 1), &[1, 2]).unwrap();
    c.engine.polls.push_back(Err(Error::Stale));
    assert_eq!(c.poll_step(&mut [None; TEST_ROWS]), Err(Error::Quarantined));
    assert_eq!(c.request_state(1, h), Ok(RequestState::Quarantined));
    assert_eq!(c.accounting().live, 1);
    assert_eq!(c.engine.released, 0);
}
#[test]
fn synchronous_provider_uses_the_same_consumed_receipt_and_origin_accounting() {
    let mut c = owner(Ok(ready(3, PrefixSource::Ram)));
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    assert_eq!(c.request_state(1, h), Ok(RequestState::Prefill));
    assert_eq!(c.prefix_stats().skipped_tokens, 3);
    assert_eq!(c.prefix_sources(), [0, 3, 0]);
}

#[test]
fn a_ticket_cannot_borrow_two_request_destinations() {
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    c.admit(admission(1, 1), &[1, 2]).unwrap();
    assert_eq!(c.admit(admission(2, 1), &[1, 2]), Err(Error::Quarantined));
    assert_eq!(c.accounting().live, 2);
    assert_eq!(c.engine.released, 0);
    assert_eq!(c.state(), InstanceState::Failed);
}

#[test]
fn exclusive_bank_restore_holds_other_step_writers_until_its_fence() {
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    c.engine.serial_restore = true;
    let restored = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    let mut other = admission(2, 2);
    other.sharing_scope = 0;
    c.admit(other, &[8, 9]).unwrap();
    assert!(!c.submit_step().unwrap());
    assert!(c.engine.steps.is_empty());
    c.engine.polls.push_back(Ok(ready(3, PrefixSource::Ram)));
    c.poll_step(&mut [None; TEST_ROWS]).unwrap();
    assert_eq!(c.requests[restored.slot as usize].unwrap().position, 3);
    assert!(c.submit_step().unwrap());
}

#[test]
fn the_production_owner_pass_polls_restore_admissions_before_a_compute_step_exists() {
    use crate::engine::owner_loop::{self, Candidate, MAX_INSTANCES};
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    c.engine.serial_restore = true;
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    assert!(!c.step_in_flight());
    let mut candidates = [Candidate {
        id: 1,
        state: 1,
        channel: -1,
        in_flight: 0,
    }];
    let mut events = [None; TEST_ROWS];
    let mut posted = [0; MAX_INSTANCES];
    let runlists = crate::gpu::runlist::Runlists::provisioned();
    c.engine.polls.push_back(Ok(PrefixRestore::Pending(7)));
    owner_loop::pass(
        &mut candidates,
        &mut c,
        |c, id| if id == 1 { Some(&mut **c) } else { None },
        &mut events,
        &runlists,
        &mut posted,
        &mut 0,
        10,
    )
    .unwrap();
    assert!(
        c.engine.polls.is_empty(),
        "the real owner must consume even a pending non-compute receipt"
    );
    assert_eq!(
        candidates[0].in_flight, 0,
        "restore service is not compute-channel occupancy"
    );
    assert_eq!(c.request_state(1, h), Ok(RequestState::Restoring));
    assert_eq!(c.prefix_stats().hits, 0);
    c.engine.polls.push_back(Ok(ready(3, PrefixSource::Ram)));
    let pass = owner_loop::pass(
        &mut candidates,
        &mut c,
        |c, id| if id == 1 { Some(&mut **c) } else { None },
        &mut events,
        &runlists,
        &mut posted,
        &mut 0,
        11,
    )
    .unwrap();
    assert_eq!(c.prefix_stats().hits, 1);
    assert_eq!(c.prefix_stats().skipped_tokens, 3);
    assert_eq!(pass.posted, 1);
    assert_eq!(c.engine.steps[0][0].position, 3);
    assert_eq!(
        c.engine.steps[0][0].count - c.engine.steps[0][0].position,
        1
    ); // Core retains prompt end; model normalization selects suffix rows.
}
#[test]
fn the_production_owner_pass_drains_a_cancelled_restore_with_no_compute_flight() {
    use crate::engine::owner_loop::{self, Candidate, MAX_INSTANCES};
    let mut c = owner(Ok(PrefixRestore::Pending(7)));
    c.engine.serial_restore = true;
    let h = c.admit(admission(1, 1), &[1, 2, 3, 4]).unwrap();
    c.cancel(1, h).unwrap();
    let mut candidates = [Candidate {
        id: 1,
        state: 1,
        channel: -1,
        in_flight: 0,
    }];
    let mut events = [None; TEST_ROWS];
    let mut posted = [0; MAX_INSTANCES];
    let runlists = crate::gpu::runlist::Runlists::provisioned();
    c.engine.polls.push_back(Ok(PrefixRestore::Miss));
    let pass = owner_loop::pass(
        &mut candidates,
        &mut c,
        |c, id| if id == 1 { Some(&mut **c) } else { None },
        &mut events,
        &runlists,
        &mut posted,
        &mut 0,
        10,
    )
    .unwrap();
    assert_eq!(pass.events, 1);
    assert!(events[0].unwrap().cancelled);
    assert_eq!(c.engine.released, 1);
    assert_eq!(c.accounting.live, 0);
    assert_eq!(c.prefix_stats().hits, 0);
    assert_eq!(pass.posted, 0);
}
