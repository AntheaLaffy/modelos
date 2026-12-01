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
        let publication = result?;
        if matches!(publication, PrefixPublish::Pending(_)) {
            return Ok(publication);
        }
        let (work, scope) = self.pending.take().unwrap();
        match publication {
            PrefixPublish::Published if !self.dynamic => self.cpu.start_prefix_publish(work, scope),
            PrefixPublish::Published if self.cancelled != 0 => Ok(PrefixPublish::Skipped),
            _ => Ok(publication),
        }
    }
}
impl TestEngine for Saving {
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
    fn submit_batch(
        &mut self,
        _: u64,
        _: u32,
        _p: Phase,
        w: &mut [Work],
        out: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<(usize, bool)> {
        self.cpu.execute(w, out)?;
        Ok((w.len(), false))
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
    let tokens = 3;
    c.engine.cpu.cache_tokens = tokens;
    c.configure_prefix_layout(true, tokens, 16, 10, 10).unwrap();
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
