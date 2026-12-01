//! Prefix restore: a saved prefix reloaded into a live table.
extern crate std;
use self::std::{collections::VecDeque, vec, vec::Vec};
use super::*;
use crate::memory::Tier;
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
impl TestEngine for AsyncPrefix {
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
        _: u32,
        _phase: Phase,
        work: &mut [Work],
        out: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<(usize, bool)> {
        self.steps.push(work.to_vec());
        self.cpu.execute(work, out)?;
        Ok((work.len(), true))
    }
    fn release(&mut self, work: Work) -> Result<()> {
        self.released += 1;
        self.cpu.release(work)
    }
    fn unload(&mut self) -> Result<()> {
        self.cpu.unload()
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
fn ready(consumed: u32, source: Tier) -> PrefixRestore {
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
    c.engine.polls.push_back(Ok(ready(3, Tier::Disk)));
    c.poll_step(&mut events).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 3);
    assert_eq!(c.prefix_stats().hits, 1);
    assert_eq!(c.prefix_stats().skipped_tokens, 3);
    assert_eq!(c.prefix_sources(), [0, 0, 3]);
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(c.engine.steps.last().unwrap()[0].position, 3);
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
    c.engine.polls.push_back(Ok(ready(3, Tier::Ram)));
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
