//! The engine object table: prefix publish and restore.
use super::*;
extern crate std;
use self::std::boxed::Box;
const TEST_ROWS: usize = 128;
pub(crate) struct TestInstance<E: TestEngine> {
    instance: Box<Instance<E>>,
    _workspace: Box<[u64]>,
}
impl<E: TestEngine> core::ops::Deref for TestInstance<E> {
    type Target = Instance<E>;
    fn deref(&self) -> &Self::Target {
        &self.instance
    }
}
impl<E: TestEngine> core::ops::DerefMut for TestInstance<E> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.instance
    }
}
/// A completed activation Step: the proof `complete_activation` requires.
struct Fenced;
impl ActivationStep for Fenced {
    fn activation_id(&self) -> u64 {
        1
    }
    fn activation_batch_empty(&self) -> bool {
        true
    }
    fn activation_state(&self) -> ActivationState {
        ActivationState::Complete
    }
}
fn load_instance<E: TestEngine>(image: Image, engine: E, policy: Policy) -> Result<TestInstance<E>> {
    let layout = InstanceWorkspaceLayout::for_image(&image)?;
    let mut arena = self::std::vec![0u64;(layout.bytes+7)/8].into_boxed_slice();
    let mut storage = Box::<Instance<E>>::new_uninit();
    unsafe {
        let workspace =
            InstanceWorkspace::bind(&image, arena.as_mut_ptr().cast(), arena.len() * 8)?;
        Instance::load_into(storage.as_mut_ptr(), image, engine, policy, workspace)?;
        let mut instance = storage.assume_init();
        // Registration is not readiness: every test that admits a Request
        // holds an activated Instance, as the owner does after its fence.
        instance.complete_activation(&Fenced)?;
        Ok(TestInstance {
            instance,
            _workspace: arena,
        })
    }
}

pub(super) fn drive_step<E: TestEngine>(
    instance: &mut Instance<E>,
    events: &mut [Option<Event>],
) -> Result<usize> {
    if events.len() < instance.event_capacity() {
        return Err(Error::Capacity);
    }
    if !instance.step_in_flight() {
        if let Some(emitted) = instance.poll_step(events)? {
            if emitted != 0 {
                return Ok(emitted);
            }
        }
        if !instance.submit_step()? {
            return Ok(0);
        }
    }
    loop {
        if let Some(emitted) = instance.poll_step(events)? {
            return Ok(emitted);
        }
        core::hint::spin_loop();
    }
}
#[derive(Default)]
pub(crate) struct Cpu {
    fail: bool,
    unload_error: Option<Error>,
    committed_output: Option<(Work, u32)>,
    /// Placement posts the owner asked for, counted by `resident`: 0 copied,
    /// 1 resident. Empty means the trait default, which refuses.
    placement: [u32; 2],
    placement_busy: bool,
    placement_pending: bool,
    prefix_bytes: u64,
    defer_publish: bool,
    prompts: self::std::collections::BTreeMap<u32, self::std::vec::Vec<u32>>,
    key: Option<(u64, self::std::vec::Vec<u32>)>,
    cache_tokens: u32,
    dynamic: bool,
    /// The last placement table the Instance's policy wrote, and how many
    /// times one was handed over: a policy that writes the same table twice
    /// is two calls only if the second changes it.
    table: crate::engine::policy::Placement,
    tables: u32,
    /// The Join bank this engine owns, when a test gives it one: the
    /// strategies and destinations a policy publishes, and the per-key
    /// source facts the round reads.
    join_layers: u32,
    join_entries: u32,
    join_strategy: self::std::vec::Vec<core::cell::UnsafeCell<u32>>,
    join_targets: self::std::vec::Vec<core::cell::UnsafeCell<u32>>,
    join_writer: Option<core::cell::UnsafeCell<crate::model::join::Writer>>,
    join_resident: self::std::vec::Vec<bool>,
    join_probe: self::std::vec::Vec<bool>,
}
impl Cpu {
    pub(super) fn execute(&mut self, w: &[Work], out: &mut [u32]) -> Result<()> {
        if self.fail {
            return Err(Error::Engine);
        }
        for (w, t) in w.iter().zip(out) {
            *t = (w.token + w.count + 1) % 100;
        }
        Ok(())
    }
}
impl TestEngine for Cpu {
    fn dynamic_prefix(&self) -> bool {
        self.dynamic
    }
    fn prefix_host_bytes(&self) -> u64 {
        self.prefix_bytes
    }
    fn prefill_quantum(&mut self, requested: u32, _: u32, _: &[Work]) -> Result<u32> {
        Ok(requested)
    }
    fn load(&mut self, _: &Image) -> Result<()> {
        Ok(())
    }
    fn reserve(&mut self, work: Work, prompt: &[u32], _: u32) -> Result<()> {
        self.prompts.insert(work.handle.slot, prompt.to_vec());
        Ok(())
    }
    fn submit_batch(
        &mut self,
        _: u64,
        _: u32,
        _: Phase,
        w: &mut [Work],
        out: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<(usize, bool)> {
        self.execute(w, out)?;
        Ok((w.len(), true))
    }
    fn release(&mut self, work: Work) -> Result<()> {
        self.prompts.remove(&work.handle.slot);
        Ok(())
    }
    fn post_placement(&mut self, resident: bool) -> Result<u64> {
        if self.placement_busy {
            return Err(Error::State);
        }
        self.placement[usize::from(resident)] += 1;
        Ok(1)
    }
    fn poll_placement(&mut self, _: u64) -> Result<bool> {
        Ok(!self.placement_pending)
    }
    fn set_placement(&mut self, table: crate::engine::policy::Placement) {
        self.table = table;
        self.tables += 1;
    }
    fn start_prefix_publish(&mut self, work: Work, scope: u64) -> Result<PrefixPublish> {
        if self.defer_publish || self.cache_tokens == 0 {
            return Ok(PrefixPublish::Skipped);
        }
        if self.fail {
            return Err(Error::Engine);
        }
        self.key = Some((
            scope,
            self.prompts[&work.handle.slot][..self.cache_tokens as usize].to_vec(),
        ));
        Ok(PrefixPublish::Published)
    }
    fn invalidate_prefix(&mut self) -> Result<()> {
        self.key = None;
        Ok(())
    }
    fn start_prefix_restore(
        &mut self,
        _work: Work,
        prompt: &[u32],
        scope: u64,
    ) -> Result<PrefixRestore> {
        let consumed = self
            .key
            .as_ref()
            .filter(|(s, k)| *s == scope && k.len() < prompt.len() && prompt.starts_with(k))
            .map(|(_, k)| k.len() as u32);
        if let Some(consumed) = consumed {
            if self.fail {
                return Err(Error::Engine);
            }
            Ok(PrefixRestore::Restored(PrefixReceipt {
                consumed,
                source: crate::memory::Tier::Vram,
            }))
        } else {
            Ok(PrefixRestore::Miss)
        }
    }
    fn committed_output(&self, work: Work) -> Result<Option<u32>> {
        Ok(self
            .committed_output
            .filter(|(known, _)| *known == work)
            .map(|(_, token)| token))
    }
    fn unload(&mut self) -> Result<()> {
        self.unload_error.map_or(Ok(()), Err)
    }
    fn join_policy(&self) -> Option<crate::model::join::Bank<'_>> {
        if self.join_layers == 0 {
            return None;
        }
        // Safety: the test engine is the owner of these cells and hands them
        // out only to a between-Steps round.
        unsafe {
            Some(crate::model::join::Bank::from_coherent(
                self.join_layers,
                self.join_entries,
                &self.join_strategy,
                &self.join_targets,
                self.join_writer.as_ref()?,
            ))
        }
    }
    fn join_source(&self, layer: u32, key: u32) -> Result<crate::model::join::Eligibility> {
        if layer >= self.join_layers || key >= self.join_entries {
            return Err(Error::Invalid);
        }
        let at = layer as usize * self.join_entries as usize + key as usize;
        Ok(crate::model::join::Eligibility {
            resident: self.join_resident[at],
            probe: self.join_probe[at],
        })
    }
}
pub(crate) fn instance(policy: Policy, batch: usize) -> TestInstance<Cpu> {
    let id = Identity {
        weights: [1; 32],
        code: [2; 32],
        layout: 1,
        platform: 120,
        adapter: 0,
    };
    let mut image = Image::candidate(
        id,
        Envelope {
            host: 20 + 10 * batch.max(8) as u64,
            device: 20 + 10 * batch.max(8) as u64,
            weights_host: 20,
            weights_device: 20,
            request_host: 10,
            request_device: 10,
            max_prompt: 16,
            max_output: 16,
            max_sequence: 32,
            vocab: 100,
            max_batch: batch,
            prefill_quantum: 64,
        },
    );
    image.validate(id).unwrap();
    load_instance(
        image,
        Cpu {
            fail: false,
            defer_publish: false,
            ..Cpu::default()
        },
        policy,
    )
    .unwrap()
}
/// An Instance whose engine owns a Join bank: `layers` by `entries`, with
/// `resident` naming the keys already in VRAM.
pub(crate) fn join_instance(
    policy: Policy,
    layers: u32,
    entries: u32,
    resident: &[(u32, u32)],
) -> TestInstance<Cpu> {
    let mut image = Image::candidate(
        Identity {
            weights: [1; 32],
            code: [2; 32],
            layout: 1,
            platform: 120,
            adapter: 0,
        },
        Envelope {
            host: 64,
            device: 64,
            weights_host: 20,
            weights_device: 20,
            request_host: 10,
            request_device: 10,
            max_prompt: 16,
            max_output: 16,
            max_sequence: 32,
            vocab: 100,
            max_batch: 4,
            prefill_quantum: 64,
        },
    );
    let id = image.identity();
    image.validate(id).unwrap();
    let cells = layers as usize * entries as usize;
    let mut facts = self::std::vec![false; cells];
    for &(layer, key) in resident {
        facts[layer as usize * entries as usize + key as usize] = true;
    }
    load_instance(
        image,
        Cpu {
            join_layers: layers,
            join_entries: entries,
            join_strategy: (0..layers)
                .map(|_| core::cell::UnsafeCell::new(0))
                .collect(),
            join_targets: (0..cells).map(|_| core::cell::UnsafeCell::new(0)).collect(),
            join_writer: Some(core::cell::UnsafeCell::new(crate::engine::policy::join_split as crate::model::join::Writer)),
            join_resident: facts.clone(),
            join_probe: facts,
            ..Cpu::default()
        },
        policy,
    )
    .unwrap()
}
fn admission(request: u32, deadline: u64) -> Admission {
    Admission {
        session: 1,
        sharing_scope: 1,
        request,
        output: 2,
        first_deadline: deadline,
        token_interval: 5,
    }
}

#[test]
fn requests_complete_cancel_and_release_their_reservations() {
    let mut c = instance(Policy::Deadline, 1);
    let mut events = [None; TEST_ROWS];
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_eq!(c.cancel(2, h), Err(Error::Stale));
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    for _ in 0..2 {
        assert_eq!(drive_step(&mut c, &mut events), Ok(1));
        c.acknowledge(1, h, 1).unwrap();
    }
    assert_eq!(c.request_state(1, h), Ok(RequestState::Done));
    assert_eq!(c.accounting().released, 0);
    c.acknowledge(1, h, 2).unwrap();
    let new = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_ne!(h, new);
    assert_eq!(c.cancel(1, h), Err(Error::Stale));
    c.cancel(1, new).unwrap();
    drive_step(&mut c, &mut events).unwrap();
    assert!(events[0].unwrap().cancelled);
    c.acknowledge(1, new, 3).unwrap();
    assert_eq!(c.accounting().live, 0);
    assert_eq!(c.accounting().host, 20);
    c.quiesce().unwrap();
    c.retire().unwrap();
    assert_eq!(c.accounting().device, 0);
}
#[test]
fn committed_answers_keep_acknowledgement_without_opening_another_step() {
    let mut c = instance(Policy::Deadline, 1);
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, h, 1).unwrap();
    let request = c.requests[h.slot as usize].unwrap();
    let work = Work {
        count: 1,
        ..request.work()
    };
    let steps = c.accounting().steps;
    let token = request.token + 1;
    // Emulated model-owned committed data. No GPU completion is asserted here.
    c.engine.committed_output = Some((work, token));
    assert_eq!(c.ready_work().decode, 0);
    assert!(!c.submit_step().unwrap());
    assert!(c.needs_poll());
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    let answer = events[0].unwrap();
    assert_eq!(
        (answer.handle, answer.token, answer.sequence),
        (h, token, 2)
    );
    assert!(answer.terminal);
    assert!(!c.step_in_flight());
    assert_eq!(c.accounting().steps, steps);
    assert_eq!(c.request_state(1, h), Ok(RequestState::Completing));
    c.acknowledge(1, h, 2).unwrap();
    c.acknowledge(1, h, 3).unwrap();
    assert_eq!(c.accounting().live, 0);
}

#[test]
fn committed_prefill_advances_only_consumed_rows_without_an_execution_step() {
    for resumed in [0, 1] {
        let mut c = instance(Policy::Deadline, 1);
        let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
        c.requests[h.slot as usize].as_mut().unwrap().position = resumed;
        let request = c.requests[h.slot as usize].unwrap();
        let work = Work { count: 1, ..request.work() };
        c.engine.committed_output = Some((work, if resumed == 0 {4} else {17}));
        let ready = c.ready_work();
        assert_eq!((ready.prefill, ready.decode), (0, 0));
        assert!(!c.submit_step().unwrap());
        assert!(c.needs_poll());
        let mut events = [None; TEST_ROWS];
        if resumed == 0 {
            assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
            assert!(events.iter().all(Option::is_none));
            assert_eq!(c.request_state(1, h), Ok(RequestState::Prefill));
            assert_eq!(c.requests[h.slot as usize].unwrap().sequence, 0);
            assert_eq!(c.ready_work().prefill, 1);
            let request = c.requests[h.slot as usize].unwrap();
            c.engine.committed_output = Some((Work {count:1, ..request.work()}, 17));
        }
        assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
        let answer = events[0].unwrap();
        assert_eq!((answer.handle, answer.token, answer.sequence), (h, 17, 1));
        assert!(!answer.terminal);
        assert_eq!(c.requests[h.slot as usize].unwrap().position, 2);
        assert_eq!(c.accounting().steps, 0);
        assert!(!c.step_in_flight());
        c.acknowledge(1, h, 1).unwrap();
        assert_eq!(c.request_state(1, h), Ok(RequestState::Decode));
    }
}


#[test]
fn reject_before_live_allocation() {
    let mut c = instance(Policy::Deadline, 1);
    assert_eq!(c.admit(admission(1, 1), &[100]), Err(Error::Invalid));
    assert_eq!(c.accounting().admitted, 0);
    let mut image = Image::candidate(c.image.identity(), c.image.bounds());
    let mut wrong = image.identity();
    wrong.layout += 1;
    assert_eq!(image.validate(wrong), Err(Error::Invalid));
    assert_eq!(image.state(), ImageState::Rejected);
}

#[test]
fn prefill_chunks_yield_to_admitted_decode_deadlines() {
    let mut c = instance(Policy::Deadline, 1);
    c.configure_step_budget(StepBudget {
        prefill_tokens: 4,
        prefill_batch: 1,
        decode_batch: 1,
    })
    .unwrap();
    let mut events = [None; TEST_ROWS];
    let short = c.admit(admission(1, 1), &[1; 4]).unwrap();
    let long = c.admit(admission(2, 1000), &[1; 16]).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, short, 1).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, short);
    c.acknowledge(1, short, 2).unwrap();
    c.acknowledge(1, short, 2).unwrap();
    for _ in 0..3 {
        assert_eq!(drive_step(&mut c, &mut events), Ok(0));
    }
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, long);
    assert_eq!(c.accounting().steps, 6);
}

fn prefix_instance() -> TestInstance<Cpu> {
    let mut c = instance(Policy::Deadline, 1);
    c.image.bounds.max_prompt = 128;
    c.image.bounds.max_sequence = 256;
    c.engine.cache_tokens = 64;
    c.engine.dynamic = true;
    c
}
fn finish(c: &mut Instance<Cpu>, h: Handle) {
    let mut e = [None; TEST_ROWS];
    while c.request_state(1, h).unwrap() != RequestState::Done {
        drive_step(c, &mut e).unwrap();
        if e[0].is_some() {
            c.acknowledge(1, h, 1).unwrap();
        }
    }
    c.acknowledge(1, h, 1).unwrap();
}


#[test]
fn immutable_prefix_hits_are_scope_and_token_bound() {
    let mut c = prefix_instance();
    let prompt = [1; 128];
    let h = c.admit(admission(1, 1), &prompt).unwrap();
    finish(&mut c, h);
    let h = c.admit(admission(2, 1), &prompt).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 64);
    finish(&mut c, h);
    let mut a = admission(3, 1);
    a.sharing_scope = 2;
    let h = c.admit(a, &prompt).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    finish(&mut c, h);
    let mut other = prompt;
    other[0] = 2;
    let h = c.admit(admission(4, 1), &other).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    finish(&mut c, h);
    let mut events = [None; TEST_ROWS];
    while c.step_in_flight() {
        c.poll_step(&mut events).unwrap();
    }
    c.quiesce().unwrap();
    c.retire().unwrap();
}


#[test]
fn continuous_batch_refills_while_an_older_request_decodes() {
    let mut c = instance(Policy::Deadline, 16);
    c.image.bounds.host = 180;
    c.image.bounds.device = 180;
    let mut first = admission(1, 100);
    first.output = 4;
    let h = c.admit(first, &[1; 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, h, 1).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, h, 2).unwrap();
    for id in 2..=16 {
        c.admit(admission(id, 1), &[2; 4]).unwrap();
    }
    assert_eq!(c.accounting().live, 16);
    assert_eq!(drive_step(&mut c, &mut events), Ok(15)); // admit into the running service
    for e in events.iter().flatten() {
        c.acknowledge(e.session, e.handle, 2).unwrap();
    }
    assert_eq!(drive_step(&mut c, &mut events), Ok(16)); // newcomers join the older decoder
    assert!(events
        .iter()
        .flatten()
        .any(|e| e.handle == h && e.sequence == 3));
    for e in events.iter().flatten() {
        c.acknowledge(e.session, e.handle, 3).unwrap();
        if e.terminal {
            c.acknowledge(e.session, e.handle, 3).unwrap();
        }
    }
    let newcomer = c.admit(admission(17, 1), &[3; 4]).unwrap();
    assert_ne!(newcomer, h);
    assert_eq!(c.accounting().released, 15);
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, newcomer);
}


struct Delayed {
    cpu: Cpu,
    pending: bool,
    polls: u32,
    fail_poll: bool,
    values: [u32; TEST_ROWS],
    prefill_cap: u32,
}
impl TestEngine for Delayed {
    fn prefill_quantum(&mut self, requested: u32, _: u32, _: &[Work]) -> Result<u32> {
        Ok(requested.min(self.prefill_cap))
    }
    fn load(&mut self, _: &Image) -> Result<()> {
        Ok(())
    }
    fn reserve(&mut self, _: Work, _: &[u32], _: u32) -> Result<()> {
        Ok(())
    }
    fn submit_batch(
        &mut self,
        _: u64,
        _: u32,
        _p: Phase,
        w: &mut [Work],
        _: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<(usize, bool)> {
        assert!(!self.pending);
        self.cpu.execute(w, &mut self.values[..w.len()])?;
        self.pending = true;
        Ok((w.len(), false))
    }
    fn poll_batch(&mut self, out: &mut [u32]) -> Result<bool> {
        assert!(self.pending);
        if self.fail_poll {
            return Err(Error::Engine);
        }
        if self.polls > 0 {
            self.polls -= 1;
            return Ok(false);
        }
        self.pending = false;
        out.copy_from_slice(&self.values[..out.len()]);
        Ok(true)
    }
    fn release(&mut self, _: Work) -> Result<()> {
        assert!(!self.pending);
        Ok(())
    }
    fn discard_step(&mut self) {
        self.pending = false;
    }
    fn unload(&mut self) -> Result<()> {
        assert!(!self.pending);
        Ok(())
    }
}
fn delayed() -> TestInstance<Delayed> {
    let base = instance(Policy::Deadline, 2);
    let mut image = Image::candidate(base.image.identity, base.image.bounds);
    image.validate(base.image.identity).unwrap();
    load_instance(
        image,
        Delayed {
            cpu: Cpu {
                fail: false,
                defer_publish: false,
                ..Cpu::default()
            },
            pending: false,
            polls: 2,
            fail_poll: false,
            values: [0; TEST_ROWS],
            prefill_cap: u32::MAX,
        },
        Policy::Deadline,
    )
    .unwrap()
}
#[test]
fn a_posted_chunk_keeps_its_consumed_budget_while_the_owner_replans() {
    let mut c = delayed();
    let mut events = [None; TEST_ROWS];
    let first = c.admit(admission(1, 10), &[1; 12]).unwrap();
    let second = c.admit(admission(2, 10), &[2; 12]).unwrap();
    c.engine.prefill_cap = 3;
    c.configure_step_budget(StepBudget {
        prefill_tokens: 8,
        prefill_batch: 1,
        decode_batch: 2,
    })
    .unwrap();
    assert_eq!(c.ready_work().prefill, 2);
    c.submit_step().unwrap();
    // These limits belong to the successor, not the outstanding descriptor.
    c.configure_step_budget(StepBudget {
        prefill_tokens: 6,
        prefill_batch: 2,
        decode_batch: 2,
    })
    .unwrap();
    for _ in 0..2 {
        assert_eq!(c.poll_step(&mut events), Ok(None));
    }
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.requests[first.slot as usize].unwrap().position, 3);
    assert_eq!(c.requests[second.slot as usize].unwrap().position, 0);
    c.engine.prefill_cap = 6;
    c.submit_step().unwrap();
    assert_eq!(c.poll_step(&mut events), Ok(Some(0)));
    assert_eq!(c.requests[first.slot as usize].unwrap().position, 9);
    assert_eq!(c.requests[second.slot as usize].unwrap().position, 6);
    for h in [first, second] {
        c.cancel(1, h).unwrap();
        assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
        assert!(events[0].unwrap().cancelled);
        c.acknowledge(1, h, 1).unwrap();
    }
    assert_eq!(c.accounting().live, 0);
}
#[test]
fn a_device_failure_resets_the_instance_and_drains_its_requests() {
    let mut c = delayed();
    let mut events = [None; TEST_ROWS];
    let h = c.admit(admission(1, 10), &[1, 2]).unwrap();
    c.submit_step().unwrap();
    c.engine.fail_poll = true;
    assert_eq!(c.poll_step(&mut events), Err(Error::Quarantined));
    assert_eq!(c.state(), InstanceState::Quiescing);
    assert!(!c.step_in_flight());
    assert!(c.admit(admission(2, 10), &[3, 4]).is_err());
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    c.acknowledge(1, h, 1).unwrap();
    assert_eq!(c.state(), InstanceState::Drained);
    assert_eq!(c.accounting().live, 0);
}
#[test]
fn async_cancel_waits_for_the_entire_step_fence() {
    let mut c = delayed();
    let mut events = [None; TEST_ROWS];
    let h = c.admit(admission(1, 10), &[1, 2]).unwrap();
    assert_eq!(c.submit_step(), Ok(true));
    assert_eq!(c.submit_step(), Err(Error::State));
    c.cancel(1, h).unwrap();
    assert_eq!(c.withdraw_admission(1, h), Err(Error::State));
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    // Reserve another CPU-side request without reusing the submitted slot.
    let next = c.admit(admission(2, 10), &[3, 4]).unwrap();
    assert_ne!(h.slot, next.slot);
    for _ in 0..2 {
        assert_eq!(c.poll_step(&mut events), Ok(None));
        assert!(events.iter().all(Option::is_none));
        assert_eq!(c.accounting().released, 0);
    }
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    assert!(!c.step_in_flight());
    c.acknowledge(1, h, 1).unwrap();
    assert_eq!(c.accounting().released, 1);
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, next);
}


#[test]
fn retained_instance_waits_for_its_disk_dma_activation_step() {
    use crate::step::*;
    let mut c = instance(Policy::Deadline, 1);
    c.quiesce().unwrap();
    c.retain().unwrap();
    let reserved = c.accounting();
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let mut step = Step::<1>::new(55, &nodes, &[]).unwrap();
    c.begin_restore(&step).unwrap();
    assert_eq!(c.state(), InstanceState::Restoring);
    assert_eq!(c.admit(admission(1, 1), &[1]), Err(Error::State));
    assert_eq!(c.poll_restore(&step), Ok(false));
    let other = Step::<1>::new(56, &nodes, &[]).unwrap();
    assert_eq!(c.poll_restore(&other), Err(Error::Stale));
    struct Queue;
    impl Device for Queue {
        fn post(&mut self, _: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(None)
        }
    }
    step.post_ready(&mut [&mut Queue]).unwrap();
    assert_eq!(c.retire(), Err(Error::State));
    step.complete(
        0,
        Completion {
            ticket: Ticket { step: 55, op: 0 },
            result: Ok(()),
            busy_ns: 0,
        },
    )
    .unwrap();
    assert_eq!(c.poll_restore(&step), Ok(true));
    assert_eq!(c.state(), InstanceState::Ready);
    assert_eq!(
        (c.accounting().host, c.accounting().device),
        (reserved.host, reserved.device)
    );
    c.admit(admission(1, 1), &[1]).unwrap();
}
#[test]
fn pressure_park_excludes_live_requests_and_keeps_the_original_placement_fence() {
    let mut c = instance(Policy::Deadline, 1);
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_eq!(c.park_idle(), Ok(false));
    assert_eq!(c.release_prefix_ram(), Err(Error::State));
    assert_eq!(c.state(), InstanceState::Ready);
    assert_eq!(c.engine.placement, [0, 0]);
    let mut events = [None; TEST_ROWS];
    while c.accounting().live != 0 {
        drive_step(&mut c, &mut events).unwrap();
        c.acknowledge(1, h, 1).unwrap();
    }
    c.engine.placement_busy = true;
    assert_eq!(c.park_idle(), Ok(false));
    assert_eq!(
        c.state(),
        InstanceState::Ready,
        "busy model remains available"
    );
    c.engine.placement_busy = false;
    c.engine.placement_pending = true;
    c.engine.prefix_bytes = 7;
    c.refresh_prefix_charge().unwrap();
    let charged = c.accounting();
    assert_eq!(c.park_idle(), Ok(true));
    assert_eq!(c.engine.placement, [1, 0]);
    assert_eq!(c.state(), InstanceState::Parking);
    assert_eq!(c.admit(admission(2, 20), &[3]), Err(Error::State));
    assert_eq!(
        c.park_idle(),
        Ok(false),
        "pressure does not duplicate a placement"
    );
    assert_eq!(c.poll_placement(), Ok(false));
    assert_eq!(
        (c.accounting().host, c.accounting().device),
        (charged.host, charged.device),
        "an accepted park has not released any backing"
    );
    c.engine.placement_pending = false;
    assert_eq!(c.poll_placement(), Ok(true));
    assert_eq!(c.state(), InstanceState::Retained);
    assert_eq!(
        c.release_prefix_ram(),
        Err(Error::State),
        "an original prefix frame still owns RAM"
    );
    // The fixture's original Store has now fenced and retired its bytes.
    c.engine.prefix_bytes = 0;
    c.release_prefix_ram().unwrap();
    assert_eq!(
        c.accounting().host,
        charged.host - 7,
        "retired RAM is no longer charged to this Instance"
    );
    c.activate().unwrap();
    assert_eq!(c.engine.placement, [1, 1]);
    c.poll_placement().unwrap();
    assert_eq!(c.state(), InstanceState::Ready);
    c.admit(admission(2, 20), &[3]).unwrap();
}


/// Records each Step and accepts decode rows inside a Prefill Step.
struct Mixed {
    cpu: Cpu,
    steps: self::std::vec::Vec<(Phase, self::std::vec::Vec<(u32, u32)>)>,
}
impl TestEngine for Mixed {
    fn prefill_quantum(&mut self, requested: u32, initial: u32, w: &[Work]) -> Result<u32> {
        self.cpu.prefill_quantum(requested, initial, w)
    }
    fn load(&mut self, image: &Image) -> Result<()> {
        self.cpu.load(image)
    }
    fn reserve(&mut self, w: Work, prompt: &[u32], output: u32) -> Result<()> {
        self.cpu.reserve(w, prompt, output)
    }
    fn submit_batch(
        &mut self,
        _: u64,
        _: u32,
        p: Phase,
        w: &mut [Work],
        out: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<(usize, bool)> {
        self.steps
            .push((p, w.iter().map(|w| (w.request, w.position)).collect()));
        self.cpu.execute(w, out)?;
        Ok((w.len(), true))
    }
    fn release(&mut self, w: Work) -> Result<()> {
        self.cpu.release(w)
    }
    fn unload(&mut self) -> Result<()> {
        self.cpu.unload()
    }
    fn mixed_steps(&self) -> bool {
        true
    }
}
#[test]
fn mixed_engine_runs_a_new_prompt_with_the_decode_rows_in_one_step() {
    let id = Identity {
        weights: [1; 32],
        code: [2; 32],
        layout: 1,
        platform: 120,
        adapter: 0,
    };
    let mut image = Image::candidate(
        id,
        Envelope {
            host: 100,
            device: 100,
            weights_host: 20,
            weights_device: 20,
            request_host: 10,
            request_device: 10,
            max_prompt: 16,
            max_output: 16,
            max_sequence: 32,
            vocab: 100,
            max_batch: 4,
            prefill_quantum: 64,
        },
    );
    image.validate(id).unwrap();
    let engine = Mixed {
        cpu: Cpu {
            fail: false,
            defer_publish: false,
            ..Cpu::default()
        },
        steps: self::std::vec::Vec::new(),
    };
    let mut c = load_instance(image, engine, Policy::RoundRobin).unwrap();
    let mut events = [None; TEST_ROWS];
    let first = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, first, 1).unwrap();
    let second = c.admit(admission(2, 10), &[5, 6, 7]).unwrap();
    // Request 1 decodes its second token while request 2's prompt prefills.
    assert_eq!(drive_step(&mut c, &mut events), Ok(2));
    let rows = c.engine.steps[1].1.clone();
    assert_eq!(
        (c.engine.steps[1].0, rows),
        (Phase::Prefill, self::std::vec![(1, 2), (2, 0)])
    );
    let tokens: self::std::vec::Vec<_> = events
        .iter()
        .flatten()
        .map(|e| (e.request, e.sequence, e.terminal))
        .collect();
    assert!(tokens.contains(&(1, 2, true)) && tokens.contains(&(2, 1, false)));
    c.acknowledge(1, first, 2).unwrap();
    c.acknowledge(1, second, 2).unwrap();
    // Only decode rows remain: an ordinary Decode Step.
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(c.engine.steps[2], (Phase::Decode, self::std::vec![(2, 3)]));
}


#[path = "prefix_restore_tests.rs"]
mod prefix_restore_tests;

#[path = "prefix_publish_tests.rs"]
mod prefix_publish_tests;

#[test]
fn image_capacity_above_128_keeps_every_request_and_event() {
    let rows = 257;
    let mut c = instance(Policy::RoundRobin, rows);
    assert_eq!(c.event_capacity(), rows);
    let mut handles = self::std::vec::Vec::new();
    for i in 0..rows {
        let h = c
            .admit(
                Admission {
                    output: 1,
                    ..admission(i as u32 + 1, 1)
                },
                &[1; 4],
            )
            .unwrap();
        assert_eq!(h.slot as usize, i);
        handles.push(h);
    }
    assert_eq!(c.available_admissions(), 0);
    assert_eq!(c.admit(admission(999, 1), &[1]), Err(Error::Capacity));
    assert!(c.submit_step().unwrap());
    let mut short = self::std::vec![None;rows-1];
    assert_eq!(c.poll_step(&mut short), Err(Error::Capacity));
    assert_eq!(c.accounting().steps, 0);
    let mut events = self::std::vec![None;rows];
    assert_eq!(c.poll_step(&mut events), Ok(Some(rows)));
    for (i, h) in handles.iter().enumerate() {
        let event = events[i].unwrap();
        assert_eq!(event.handle, *h);
        assert!(event.terminal);
        c.acknowledge(1, *h, 1).unwrap();
        c.acknowledge(1, *h, 1).unwrap();
    }
    assert_eq!(c.accounting().live, 0);
    for (i, old) in handles.into_iter().enumerate() {
        let h = c.admit(admission(i as u32 + 1, 1), &[1; 4]).unwrap();
        assert_eq!(h.slot, old.slot);
        assert_eq!(h.generation, old.generation + 1);
        c.withdraw_admission(1, h).unwrap();
    }
}


/// `reload` rebuilds the Image through `Image::candidate`, which starts
/// unnamed; the model's own `validate_image` compares the name and the
/// prefix flag against the Image it is handed, and refused the rebuild
/// (`code=5 phase=acceptance`, job
/// `bench-activation-modelos-qwen-1795081075535812289`). The reload keeps the
/// identity the first load recorded.


#[test]
fn a_round_publishes_the_join_table_the_object_wrote() {
    // The sample's Join rule: every key not resident in VRAM goes to the
    // CPU, and each layer scans. The round fills the facts from the
    // engine's own source view, runs the object, and publishes what it
    // wrote into the same bank.
    let mut joined = join_instance(Policy::Deadline, 2, 4, &[(0, 1), (1, 3)]);
    assert!(joined.join_policy().is_some(), "the engine owns a bank");
    let object = Box::new(
        crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::sample())
            .expect("the built sample loads"),
    );
    joined.attach_policy(object).unwrap();
    // Safety: the attachment ran its round, and no Flight is in progress.
    unsafe {
        let bank = joined.join_policy().unwrap();
        for layer in 0..2 {
            let table = bank.layer(layer);
            assert_eq!(
                table.strategy,
                crate::model::join::Strategy::Scan,
                "the object's strategy for layer {layer}"
            );
            for key in 0..4 {
                let want = if (layer, key) == (0, 1) || (layer, key) == (1, 3) {
                    crate::model::join::Target::Resident
                } else {
                    crate::model::join::Target::Cpu
                };
                assert_eq!(table.target(key).unwrap(), want, "layer {layer} key {key}");
            }
            assert!(
                table.target(4).is_err(),
                "a key past the dictionary is not in the table"
            );
        }
    }
    // A model with no Join bank hands the object no table, and the bank it
    // has stays as it was.
    let mut plain = instance(Policy::Deadline, 4);
    assert!(plain.join_policy().is_none());
    let object = Box::new(
        crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::sample())
            .expect("the built sample loads"),
    );
    plain.attach_policy(object).unwrap();
    assert!(plain.join_policy().is_none());
}
