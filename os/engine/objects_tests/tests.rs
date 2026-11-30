//! The engine object table: prefix publish and restore.
use super::*;
extern crate std;
use self::std::boxed::Box;
const TEST_ROWS: usize = 128;
pub(crate) struct TestInstance<E: Engine> {
    instance: Box<Instance<E>>,
    _workspace: Box<[u64]>,
}
impl<E: Engine> core::ops::Deref for TestInstance<E> {
    type Target = Instance<E>;
    fn deref(&self) -> &Self::Target {
        &self.instance
    }
}
impl<E: Engine> core::ops::DerefMut for TestInstance<E> {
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
fn load_instance<E: Engine>(image: Image, engine: E, policy: Policy) -> Result<TestInstance<E>> {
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

pub(super) fn drive_step<E: Engine>(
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
    join_version: core::cell::UnsafeCell<u64>,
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
impl Engine for Cpu {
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
        w: &[Work],
        out: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<bool> {
        self.execute(w, out)?;
        Ok(true)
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
            crate::model::join::Bank::from_coherent(
                self.join_layers,
                self.join_entries,
                &self.join_strategy,
                &self.join_targets,
                &self.join_version,
            )
            .ok()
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
            join_version: core::cell::UnsafeCell::new(0),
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
fn prompt_gather_deadlines_are_independent_between_instances() {
    let mut flash = instance(Policy::Deadline, 4);
    let mut qwen = instance(Policy::Deadline, 4);
    let prompt = ReadyWork {
        prefill: 1,
        decode: 0,
    };
    let idle = ReadyWork::default();
    let decode = ReadyWork {
        prefill: 0,
        decode: 1,
    };
    // Idle Qwen used to reset the shared timer on every owner-loop pass.
    for now in 0..2_000 {
        assert!(qwen.gather_ready(idle, 0, now));
        assert!(!flash.gather_ready(prompt, 2_000, now));
    }
    assert!(flash.gather_ready(prompt, 2_000, 2_000));
    // Expiry remains eligible until work changes, even if posting is deferred.
    assert!(flash.gather_ready(prompt, 2_000, 2_001));
    assert!(flash.gather_ready(idle, 2_000, 2_002));
    // Two gathering Instances keep different start times and deadlines.
    assert!(!flash.gather_ready(prompt, 2_000, 3_000));
    assert!(!qwen.gather_ready(prompt, 1_000, 3_500));
    assert!(qwen.gather_ready(prompt, 1_000, 4_500));
    assert!(!flash.gather_ready(prompt, 2_000, 4_500));
    assert!(flash.gather_ready(prompt, 2_000, 5_000));
    // Decode bypasses and clears gathering; the next prompt gets a full wait.
    assert!(flash.gather_ready(decode, 2_000, 5_001));
    assert!(!flash.gather_ready(prompt, 2_000, 5_002));
    assert!(!flash.gather_ready(prompt, 2_000, 7_001));
    assert!(flash.gather_ready(prompt, 2_000, 7_002));
    assert!(flash.gather_ready(prompt, 0, 7_003));
    assert!(!flash.gather_ready(prompt, 2_000, 7_004));
    // Publishing a Step also clears its timer, including chunked prompts
    // whose ready-work counts can remain unchanged at the next fence.
    flash.admit(admission(1, 10), &[3, 4]).unwrap();
    let ready = flash.ready_work();
    assert!(flash.gather_ready(ready, 2_000, 9_004));
    assert!(flash.submit_step().unwrap());
    assert!(!flash.gather_ready(prompt, 2_000, 9_005));
}
#[test]
fn ownership_completion_cancel_and_stale_handles() {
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
    assert!(crate::engine::owner_loop::Instance::needs_poll(&*c));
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
        assert!(crate::engine::owner_loop::Instance::needs_poll(&*c));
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
fn identical_engine_different_deadline_batch_choice() {
    for policy in [Policy::Deadline, Policy::RoundRobin] {
        let mut c = instance(policy, 2);
        let mut events = [None; TEST_ROWS];
        c.admit(admission(1, 100), &[1; 8]).unwrap();
        c.admit(admission(2, 5), &[1; 2]).unwrap();
        assert_eq!(drive_step(&mut c, &mut events), Ok(2));
        assert_eq!(
            events[0].unwrap().request,
            if policy == Policy::Deadline { 2 } else { 1 }
        );
    }
}
#[test]
fn capacity_quiescence_and_uncertain_device_work() {
    let mut c = instance(Policy::Deadline, 1);
    for id in 1..=8 {
        c.admit(admission(id, 10), &[1]).unwrap();
    }
    assert_eq!(c.admit(admission(9, 10), &[1]), Err(Error::Capacity));
    c.quiesce().unwrap();
    assert_eq!(c.admit(admission(9, 10), &[1]), Err(Error::State));
    c.engine.fail = true;
    assert_eq!(
        drive_step(&mut c, &mut [None; TEST_ROWS]),
        Err(Error::Quarantined)
    );
    assert_eq!(c.accounting().live, 8);
    assert_eq!(c.retire(), Err(Error::State));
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
    let b = c.image.bounds;
    c.engine.cache_tokens = 64;
    c.configure_prefix_layout(true, 64, 128, b.request_host, b.request_device)
        .unwrap();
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
fn provider_owned_prefix_keys_exceed_the_former_inline_limit() {
    let kept = 131072u32;
    let mut c = instance(Policy::Deadline, 1);
    c.image.bounds.max_prompt = 262144;
    c.image.bounds.max_sequence = 262160;
    c.image.bounds.host = 2 << 20;
    c.image.bounds.request_host = (kept as u64 + 1) * 4;
    c.image.bounds.prefill_quantum = kept;
    c.budget.prefill_tokens = kept;
    c.engine.cache_tokens = kept;
    c.configure_prefix_layout(true, kept, 262144, kept as u64 * 4, 10)
        .unwrap();
    let mut prompt = self::std::vec![1;kept as usize+1];
    prompt[kept as usize - 1] = 2;
    let h = c.admit(admission(1, 1), &prompt).unwrap();
    finish(&mut c, h);
    let h = c.admit(admission(2, 1), &prompt).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, kept);
    finish(&mut c, h);
    prompt[kept as usize - 1] = 3;
    let h = c.admit(admission(3, 1), &prompt).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    finish(&mut c, h);
    assert_eq!(c.prefix_stats().hits, 1);
}

#[test]
fn immutable_prefix_hits_are_scope_and_token_bound() {
    let mut c = prefix_instance();
    let prompt = [1; 128];
    let h = c.admit(admission(1, 1), &prompt).unwrap();
    finish(&mut c, h);
    assert_eq!(c.prefix_stats().publishes, 1);
    let h = c.admit(admission(2, 1), &prompt).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 64);
    finish(&mut c, h);
    assert_eq!(c.prefix_stats().hits, 1);
    assert_eq!(c.prefix_stats().skipped_tokens, 64);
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
    assert_eq!(c.prefix_stats().publishes, 3);
    c.quiesce().unwrap();
    c.retire().unwrap();
}
#[test]
fn failed_prefix_copy_keeps_both_owners_reserved() {
    let mut c = prefix_instance();
    let prompt = [1; 128];
    let h = c.admit(admission(1, 1), &prompt).unwrap();
    finish(&mut c, h);
    c.engine.fail = true;
    assert_eq!(c.admit(admission(2, 1), &prompt), Err(Error::Quarantined));
    assert_eq!(c.accounting().live, 1);
    assert_eq!(c.accounting().host, 40);
    assert_eq!(c.state(), InstanceState::Failed);
}
#[test]
fn disabled_prefix_control_reserves_identical_capacity() {
    let mut c = instance(Policy::Deadline, 1);
    let b = c.image.bounds;
    c.configure_prefix_layout(false, 64, b.max_prompt, b.request_host, b.request_device)
        .unwrap();
    for i in 1..=7 {
        c.admit(admission(i, 1), &[1]).unwrap();
    }
    assert_eq!(c.admit(admission(8, 1), &[1]), Err(Error::Capacity));
    assert_eq!(c.accounting().host, 100);
}

#[test]
fn dedicated_prefix_owner_admits_all_128_requests_and_still_charges_bytes() {
    let template = instance(Policy::Deadline, TEST_ROWS);
    let mut bounds = template.image.bounds();
    // Physically admit 128 requests PLUS charged cache backing.
    bounds.host += 10;
    bounds.device += 10;
    let mut image = Image::candidate(template.image.identity(), bounds);
    image.validate(template.image.identity()).unwrap();
    let mut c = load_instance(
        image,
        Cpu {
            fail: false,
            defer_publish: false,
            ..Cpu::default()
        },
        Policy::Deadline,
    )
    .unwrap();
    c.configure_prefix_layout(true, 3, 16, 10, 10).unwrap();
    assert_eq!(c.admission_capacity(), TEST_ROWS);
    assert_eq!(c.accounting().host, 30);
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; TEST_ROWS];
    for (i, h) in handles.iter_mut().enumerate() {
        *h = c.admit(admission(i as u32 + 1, 1), &[1; 4]).unwrap();
        assert_eq!(h.slot as usize, i);
    }
    assert_eq!(c.accounting().live, TEST_ROWS as u64);
    assert_eq!(c.available_admissions(), 0);
    assert_eq!(c.admit(admission(129, 1), &[1]), Err(Error::Capacity));
    for h in handles {
        c.withdraw_admission(1, h).unwrap();
    }
    assert_eq!(c.accounting().host, 30);
    c.quiesce().unwrap();
    c.retire().unwrap();
    assert_eq!((c.accounting().host, c.accounting().device), (0, 0));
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

#[test]
fn captured_in_place_prefix_is_owned_and_invalidated_by_full_prefill() {
    let mut c = instance(Policy::Deadline, 1);
    c.image.bounds.host = 30;
    c.image.bounds.device = 30;
    c.engine.cache_tokens = 3;
    c.configure_prefix_layout(true, 3, 8, 0, 0).unwrap();
    let h = c.admit(admission(1, 1), &[1; 8]).unwrap();
    finish(&mut c, h);
    let h = c.admit(admission(2, 1), &[1; 8]).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 3);
    finish(&mut c, h);
    assert_eq!(c.prefix_stats().skipped_tokens, 3);
    // A full-length graph has no captured p3 suffix and overwrites prefix KV.
    let h = c.admit(admission(3, 1), &[2; 16]).unwrap();
    finish(&mut c, h);
    let h = c.admit(admission(4, 1), &[1; 8]).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 0);
    finish(&mut c, h);
    assert_eq!(c.prefix_stats().hits, 1);
}

struct Delayed {
    cpu: Cpu,
    pending: bool,
    polls: u32,
    fail_poll: bool,
    values: [u32; TEST_ROWS],
    prefill_cap: u32,
}
impl Engine for Delayed {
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
        w: &[Work],
        _: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<bool> {
        assert!(!self.pending);
        self.cpu.execute(w, &mut self.values[..w.len()])?;
        self.pending = true;
        Ok(false)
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
fn async_uncertain_fence_quarantines_without_releasing() {
    let mut c = delayed();
    let mut events = [None; TEST_ROWS];
    let h = c.admit(admission(1, 10), &[1]).unwrap();
    c.submit_step().unwrap();
    c.engine.fail_poll = true;
    assert_eq!(c.poll_step(&mut events), Err(Error::Quarantined));
    assert!(c.step_in_flight());
    assert_eq!(c.request_state(1, h), Ok(RequestState::Quarantined));
    assert!(c.acknowledge(1, h, 1).is_err());
    assert_eq!(c.accounting().released, 0);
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
#[test]
fn every_park_path_waits_for_a_live_request_which_then_finishes_and_the_instance_wakes() {
    // R14j: Flash was parked and its RAM evicted only after its Request had
    // been cancelled; no path parks an Instance that holds one. Every park,
    // wake and RAM release asks `holds_requests`: the Request runs to its
    // terminal event with its whole output, then the Instance parks, no
    // Request becomes live while it is parked, and it wakes to serve again.
    let mut c = instance(Policy::Deadline, 1);
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert!(c.holds_requests());
    assert_eq!(c.park_idle(), Ok(false));
    assert_eq!(c.park(), Err(Error::State));
    assert_eq!(c.release_prefix_ram(), Err(Error::State));
    c.quiesce().unwrap();
    assert_eq!(
        c.state(),
        InstanceState::Quiescing,
        "admission closes, the Request runs on"
    );
    assert_eq!(c.park(), Err(Error::State));
    assert_eq!(c.retain(), Err(Error::State));
    assert_eq!(c.engine.placement, [0, 0], "no placement was posted");
    let mut events = [None; TEST_ROWS];
    let (mut tokens, mut ended) = (0u32, 0u32);
    while c.accounting().live != 0 {
        let n = drive_step(&mut c, &mut events).unwrap();
        for e in events[..n].iter().flatten() {
            assert!(!e.cancelled);
            tokens += 1;
            ended += u32::from(e.terminal);
        }
        c.acknowledge(1, h, 1).unwrap();
    }
    assert_eq!((tokens, ended), (admission(1, 10).output, 1));
    assert_eq!(c.state(), InstanceState::Drained);
    assert!(!c.holds_requests());
    c.park().unwrap();
    assert_eq!(c.engine.placement, [1, 0]);
    assert_eq!(c.poll_placement(), Ok(true));
    assert_eq!(c.state(), InstanceState::Retained);
    assert_eq!(
        c.admit(admission(2, 20), &[3]),
        Err(Error::State),
        "a parked Instance takes no Request"
    );
    assert!(
        !c.holds_requests(),
        "so its RAM release never drops a live Request's state"
    );
    c.release_prefix_ram().unwrap();
    c.activate().unwrap();
    assert_eq!(c.poll_placement(), Ok(true));
    assert_eq!(c.state(), InstanceState::Ready);
    let again = c.admit(admission(2, 20), &[3]).unwrap();
    finish(&mut c, again);
    assert_eq!(c.accounting().live, 0);
}
#[test]
fn uncertain_activation_retains_reservations_and_blocks_retirement() {
    use crate::step::*;
    let mut c = instance(Policy::Deadline, 1);
    c.quiesce().unwrap();
    c.retain().unwrap();
    let before = c.accounting();
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let mut step = Step::<1>::new(70, &nodes, &[]).unwrap();
    c.begin_restore(&step).unwrap();
    step.quarantine();
    assert_eq!(c.poll_restore(&step), Err(Error::Quarantined));
    assert_eq!(c.state(), InstanceState::Failed);
    assert_eq!(c.retire(), Err(Error::State));
    assert_eq!(
        (c.accounting().host, c.accounting().device),
        (before.host, before.device)
    );
}

#[test]
fn deferred_prefix_replacement_keeps_old_readers_key_until_flush() {
    let mut c = prefix_instance();
    let a = [1; 128];
    let b = [2; 128];
    let h = c.admit(admission(1, 1), &a).unwrap();
    finish(&mut c, h);
    let original = c.engine.key.clone();
    c.engine.defer_publish = true; // immutable bank still borrowed by a reader
    let h = c.admit(admission(2, 1), &b).unwrap();
    finish(&mut c, h);
    assert!(c.engine.key == original);
    assert_eq!(c.prefix_stats().publishes, 1);
    let h = c.admit(admission(3, 1), &a).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 64);
    // Flushing lookup must not rewind or release the reader's borrowed extent.
    c.flush_prefix().unwrap();
    assert!(c.engine.key.is_none());
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 64);
    finish(&mut c, h);
    c.engine.defer_publish = false;
    let h = c.admit(admission(4, 1), &b).unwrap();
    finish(&mut c, h);
    assert_eq!(c.prefix_stats().publishes, 2);
    let h = c.admit(admission(5, 1), &b).unwrap();
    assert_eq!(c.requests[h.slot as usize].unwrap().position, 64);
    finish(&mut c, h);
    assert_eq!(c.prefix_stats().hits, 2);
}

#[test]
fn repeated_model_reload_preserves_handles_counts_and_releases_every_reservation() {
    let mut c = instance(Policy::Deadline, 1);
    let mut stale = None;
    for _ in 0..64 {
        let session = 1;
        let h = c.admit(admission(1, 10), &[1, 2]).unwrap();
        if let Some(old) = stale {
            assert_eq!(c.cancel(session, old), Err(Error::Stale));
        }
        c.quiesce().unwrap();
        assert_eq!(c.admit(admission(2, 10), &[1]), Err(Error::State));
        let mut events = [None; TEST_ROWS];
        while c.accounting().live != 0 {
            let n = drive_step(&mut c, &mut events).unwrap();
            for e in events[..n].iter().flatten() {
                c.acknowledge(e.session, e.handle, 0).unwrap();
                if e.terminal {
                    c.acknowledge(e.session, e.handle, 0).unwrap();
                }
            }
        }
        assert_eq!(c.request_counts(), (0, 0));
        c.retire().unwrap();
        let a = c.accounting();
        assert_eq!((a.host, a.device), (0, 0));
        assert_eq!(a.admitted, a.released);
        c.reload().unwrap();
        assert_eq!(c.state(), InstanceState::Ready);
        stale = Some(h);
    }
}

#[test]
fn activate_resumes_a_retired_instance_through_the_same_placement() {
    // `unload` retires the Instance and keeps its entry: `0` is the
    // registry's "unloaded". `load` must bring it back through a real
    // fencing placement, not publish `Ready` from the reload alone. This is
    // the pair a scene posts as `/modelos/control/unload/<name>` then
    // `/modelos/control/load/<name>`.
    let mut c = instance(Policy::Deadline, 1);
    c.quiesce().unwrap();
    let mut events = [None; TEST_ROWS];
    while c.accounting().live != 0 {
        let n = drive_step(&mut c, &mut events).unwrap();
        for e in events[..n].iter().flatten() {
            c.acknowledge(e.session, e.handle, 0).unwrap();
            if e.terminal {
                c.acknowledge(e.session, e.handle, 0).unwrap();
            }
        }
    }
    assert_eq!(
        c.state(),
        InstanceState::Drained,
        "quiesce closes admission and drains to Drained"
    );
    let charged = c.accounting();
    let image_state = c.image.state();
    c.engine.unload_error = Some(Error::State);
    assert_eq!(c.retire(), Err(Error::State));
    assert_eq!(c.state(), InstanceState::Drained);
    assert_eq!(c.image.state(), image_state);
    assert_eq!((c.accounting().host, c.accounting().device), (charged.host, charged.device));
    c.engine.unload_error = None;
    c.retire().unwrap();
    assert_eq!(c.state(), InstanceState::Retired);
    c.activate().unwrap();
    assert_eq!(c.state(), InstanceState::Restoring);
    // The placement the reload posted is the resident one: the retained
    // body's weights stay where the copy put them.
    assert_eq!(
        c.engine.placement,
        [0, 1],
        "one resident placement, none copied"
    );
    assert!(c.poll_placement().unwrap());
    assert_eq!(c.state(), InstanceState::Ready);
}
/// Records each Step and accepts decode rows inside a Prefill Step.
struct Mixed {
    cpu: Cpu,
    steps: self::std::vec::Vec<(Phase, self::std::vec::Vec<(u32, u32)>)>,
}
impl Engine for Mixed {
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
        w: &[Work],
        out: &mut [u32],
        _: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<bool> {
        self.steps
            .push((p, w.iter().map(|w| (w.request, w.position)).collect()));
        self.cpu.execute(w, out)?;
        Ok(true)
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

#[test]
fn mixed_engine_shares_one_batch_bound_and_keeps_a_prompt_slot() {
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
            max_batch: 2,
            prefill_quantum: 64,
        },
    );
    image.validate(id).unwrap();
    let mut c = load_instance(
        image,
        Mixed {
            cpu: Cpu::default(),
            steps: self::std::vec::Vec::new(),
        },
        Policy::RoundRobin,
    )
    .unwrap();
    let mut events = [None; TEST_ROWS];
    let a = c
        .admit(
            Admission {
                output: 3,
                ..admission(1, 10)
            },
            &[3, 4],
        )
        .unwrap();
    let b = c
        .admit(
            Admission {
                output: 3,
                ..admission(2, 10)
            },
            &[5, 6],
        )
        .unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(2));
    c.acknowledge(1, a, 1).unwrap();
    c.acknowledge(1, b, 1).unwrap();
    c.admit(admission(3, 10), &[7, 8, 9]).unwrap();
    c.admit(admission(4, 10), &[10, 11, 12]).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(2));
    assert_eq!(
        c.engine.steps[1],
        (Phase::Prefill, self::std::vec![(1, 2), (3, 0)])
    );
    assert_eq!(c.request_state(1, b), Ok(RequestState::Decode));
}

#[path = "prefix_restore_tests.rs"]
mod prefix_restore_tests;

#[path = "prefix_publish_tests.rs"]
mod prefix_publish_tests;

#[test]
fn image_capacity_above_128_keeps_every_request_and_event() {
    let rows = 257;
    let mut c = instance(Policy::RoundRobin, rows);
    assert_eq!(c.request_capacity(), rows);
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
#[test]
fn instance_workspace_rejects_truncation_and_uses_actual_zero_byte_envelope() {
    let source = instance(Policy::Deadline, 1);
    let id = source.image.identity();
    let mut b = source.image.bounds();
    b.max_batch = 9;
    b.request_host = 0;
    b.request_device = 0;
    let mut image = Image::candidate(id, b);
    image.validate(id).unwrap();
    let layout = InstanceWorkspaceLayout::for_image(&image).unwrap();
    assert_eq!(layout.slots, 9);
    let mut raw = self::std::vec![0xa5a5_a5a5_a5a5_a5a5u64;(layout.bytes+7)/8];
    assert!(matches!(
        unsafe { InstanceWorkspace::bind(&image, raw.as_mut_ptr().cast(), layout.bytes - 1) },
        Err(Error::Capacity)
    ));
    assert!(raw.iter().all(|n| *n == 0xa5a5_a5a5_a5a5_a5a5));
    assert!(matches!(
        unsafe {
            InstanceWorkspace::bind(&image, raw.as_mut_ptr().cast::<u8>().add(1), layout.bytes)
        },
        Err(Error::Capacity)
    ));
    let c = load_instance(image, Cpu::default(), Policy::Deadline).unwrap();
    assert_eq!(c.request_capacity(), 9);
    let mut invalid = b;
    invalid.host = u64::MAX;
    invalid.request_host = 1;
    invalid.request_device = 0;
    let mut image = Image::candidate(id, invalid);
    image.validate(id).unwrap();
    assert!(matches!(
        InstanceWorkspaceLayout::for_image(&image),
        Err(Error::Capacity)
    ));
    // An explicitly exhausted request envelope may still retain its model.
    let mut exhausted = b;
    exhausted.host = exhausted.weights_host;
    exhausted.request_host = 1;
    let mut image = Image::candidate(id, exhausted);
    image.validate(id).unwrap();
    let mut c = load_instance(image, Cpu::default(), Policy::Deadline).unwrap();
    assert_eq!(c.request_capacity(), 0);
    assert_eq!(c.admission_capacity(), 0);
    assert_eq!(c.admit(admission(1, 1), &[1]), Err(Error::Capacity));
    assert_eq!(drive_step(&mut c, &mut []), Ok(0));
    c.quiesce().unwrap();
    c.retire().unwrap();
}

#[test]
fn a_registered_instance_is_not_ready_until_its_activation_step_fences() {
    // The owner's own path from registration: post the engine's empty-batch
    // placement Step, then publish Ready only when that Step fenced.
    let mut c = instance(Policy::Deadline, 1);
    c.quiesce().unwrap();
    c.retain().unwrap();
    // Back to the state registration leaves: no activation ticket, closed.
    c.state = InstanceState::Activating;
    assert_eq!(
        c.admit(admission(1, 0), &[1, 2]),
        Err(Error::State),
        "a registered but unfenced Instance admits nothing"
    );
    c.activate().unwrap();
    assert_eq!(c.state, InstanceState::Restoring, "the Step is in flight");
    assert_eq!(c.poll_placement().unwrap(), true);
    assert_eq!(c.state, InstanceState::Ready);
}

#[test]
fn activation_keeps_the_weights_resident_unless_the_cpu_is_cheaper() {
    // Nothing measured: the GPU has no reason to move, so activation restores
    // the resident program.
    let mut c = instance(Policy::Deadline, 1);
    c.quiesce().unwrap();
    c.retain().unwrap();
    assert_eq!(c.route(), None, "an empty table chooses no route");
    c.activate().unwrap();
    assert_eq!(c.engine.placement, [0, 1], "resident, not copied");
}

#[test]
fn activation_places_the_weights_as_a_copy_when_the_cpu_measures_cheaper() {
    use crate::engine::policy::{Observation, SELECT_CPU, SELECT_GPU};
    let mut c = instance(Policy::Deadline, 1);
    c.quiesce().unwrap();
    c.retain().unwrap();
    // A GPU Step at 300 ns/token, a CPU Step at 100 ns/token.
    c.observe(&Observation {
        tokens: 1,
        elapsed_ns: 300,
        busy_ns: 0,
    });
    c.costs.latency_ns[SELECT_CPU] = 100;
    assert_eq!(c.route(), Some(SELECT_CPU), "the cheaper tier wins");
    assert_ne!(c.route(), Some(SELECT_GPU));
    c.activate().unwrap();
    assert_eq!(c.engine.placement, [1, 0], "copied, not resident");
}

#[test]
fn an_attached_object_sizes_an_admission_where_the_compiled_in_plan_would() {
    use crate::engine::policy::{Queue, Request};
    let request = Request {
        request: 1,
        instance: 1,
        deadline: 0,
        work: 4,
    };
    // The Instance's own queue is what the object is handed: nothing
    // admitted means no plan, and the mechanism's sizing stands.
    let mut c = instance(Policy::Deadline, 4);
    let queue = c.queue();
    assert_eq!(queue.waiting, 0);
    let compiled = crate::engine::policy::plan(&queue, &request, 4, 4);
    assert_eq!(c.plan(&queue, &request, 4).rows, compiled.rows);
    let object = Box::new(
        crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::sample())
            .expect("the built sample loads"),
    );
    c.attach_policy(object).unwrap();
    assert_eq!(c.plan(&queue, &request, 4), compiled, "no queue, no change");
    // With work waiting, the sample's one row a Step is what the admission
    // is sized by; the compiled-in plan would take more.
    c.admit(admission(1, 0), &[1, 2, 3, 4]).unwrap();
    c.admit(admission(2, 0), &[5, 6, 7, 8]).unwrap();
    let queue: Queue = c.queue();
    assert!(queue.waiting > 0);
    assert!(
        crate::engine::policy::plan(&queue, &request, 4, 4).rows > 1,
        "the mechanism would take several"
    );
    assert_eq!(
        c.plan(&queue, &request, 4).rows,
        1,
        "the object narrowed it"
    );
}

#[test]
fn an_attached_object_routes_where_the_compiled_in_rule_would() {
    use crate::engine::policy::{Observation, SELECT_CPU, SELECT_GPU};
    // The route hook is the last between-Steps rule that read the Instance
    // directly; with an object attached, the object answers, and its answer
    // is what activation follows.
    let mut c = instance(Policy::Deadline, 1);
    let object = Box::new(
        crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::sample())
            .expect("the built sample loads"),
    );
    c.attach_policy(object).unwrap();
    assert_eq!(c.route(), None, "nothing measured, the mechanism decides");
    c.observe(&Observation {
        tokens: 1,
        elapsed_ns: 300,
        busy_ns: 0,
    });
    c.costs.latency_ns[SELECT_CPU] = 100;
    assert_eq!(c.route(), Some(SELECT_CPU), "the object routed by the cost");
    c.costs.latency_ns[SELECT_CPU] = 900;
    assert_eq!(c.route(), Some(SELECT_GPU));
}

#[test]
fn a_queue_snapshot_sizes_from_waiting_requests_and_the_image_capacity() {
    let mut c = instance(Policy::Deadline, 1);
    let empty = c.queue();
    assert_eq!(empty.waiting, 0, "nothing admitted yet");
    assert_eq!(empty.rows, 0);
    assert!(
        empty.capacity > 0,
        "the Image declares its own row capacity"
    );
    c.admit(admission(1, 4), &[1, 2, 3, 4]).unwrap();
    let one = c.queue();
    assert_eq!(one.waiting, 1);
    // The admission's own output budget is the request's work until it
    // starts decoding, so one request is two rows.
    assert_eq!(one.rows, 2);
}

#[test]
fn a_served_instance_is_the_owner_loops_view_of_one_step() {
    use crate::engine::owner_loop::Instance as Loop;
    let mut c = instance(Policy::Deadline, 1);
    c.admit(admission(1, 1), &[1, 2, 3]).unwrap();
    let c: &mut Instance<Cpu> = &mut c;
    assert!(!Loop::in_flight(c));
    let ready = Loop::ready(c).unwrap();
    assert_eq!(ready.prefill, 1, "the prompt is not decoded yet");
    assert_eq!(ready.decode, 0);
    assert!(
        Loop::gather(c, ready, 0),
        "a fitting prefill starts at once"
    );
    Loop::budget(c, u32::MAX, 4, 4).unwrap();
    assert!(Loop::submit(c).unwrap(), "the Step is accepted");
    assert!(Loop::in_flight(c), "and now fences the next one");
    // The loop measures what it posted; the Instance keeps the figure.
    Loop::observe(
        c,
        &crate::engine::policy::Observation {
            tokens: 1,
            elapsed_ns: 400,
            busy_ns: 0,
        },
    );
    assert_eq!(c.costs.latency_ns[crate::engine::policy::SELECT_GPU], 400);
    assert_eq!(Loop::route(c), Some(crate::engine::policy::SELECT_GPU));
}

#[test]
fn an_image_builds_its_envelope_from_its_own_header() {
    // The C engine read these twelve words from the loaded source. They are
    // in the Image header, so an Image must be able to name and bound itself
    // with no context at all.
    let header = crate::image::Envelope {
        key: 17,
        bytes: 1 << 20,
        layers: 16,
        hidden: 1024,
        kv_heads: 4,
        vocab: 32000,
        family: 1,
        programs: 24,
        sequence: 64,
        output: 32,
        batch: 4,
        rows: 8,
    };
    let weights = 1 << 19;
    let image = crate::engine::objects::Image::native(&header, weights).unwrap();
    let b = image.bounds();
    assert_eq!(b.vocab, 32000);
    assert_eq!(b.max_sequence, 64);
    assert_eq!(b.max_prompt, 63, "a prompt may span fenced Steps");
    assert_eq!(b.max_output, 32);
    assert_eq!(b.max_batch, 4);
    assert_eq!(b.prefill_quantum, 8);
    assert_eq!(b.weights_host, weights);
    assert_eq!(
        b.request_host, 4096,
        "one sequence's prompt and KV index, paged"
    );
    assert_eq!(b.host, weights + 4 * 4096);
    // The envelope is admitted by the same check every other Image meets.
    let identity = image.identity();
    let mut image = image;
    image.validate(identity).unwrap();
}

#[test]
fn equal_size_images_use_their_admitted_keys_without_identity_collision() {
    let a = crate::image::Envelope {
        key: 17,
        bytes: 1 << 20,
        layers: 16,
        hidden: 1024,
        kv_heads: 4,
        vocab: 32000,
        family: 1,
        programs: 24,
        sequence: 64,
        output: 32,
        batch: 4,
        rows: 8,
    };
    let b = crate::image::Envelope { key: 18, ..a };
    let ia = Image::native(&a, 1 << 19).unwrap().identity();
    let ib = Image::native(&b, 1 << 19).unwrap().identity();
    assert_ne!(ia, ib);
    assert_eq!((ia.layout, ib.layout), (17, 18));
    let zero = crate::image::Envelope { key: 0, ..a };
    assert!(Image::native(&zero, 1 << 19).is_err());
}

#[test]
fn a_graph_image_publishes_no_prefix_and_that_is_apart_from_its_identity() {
    // Same declared facts, two representations. The identity does not carry
    // which one, so `validate` alone admits either; what differs is where the
    // model keeps its state. A native Image keeps KV pages and a graph Image a
    // running bank per slot, so it publishes no prefix and its Steps are not
    // serialized for one. This pins that fact so a change that drops it is
    // caught.
    let envelope = crate::image::Envelope {
        key: 2,
        bytes: 1 << 20,
        layers: 48,
        hidden: 2560,
        kv_heads: 8,
        vocab: 248320,
        family: 2,
        programs: 26,
        sequence: 8,
        output: 8,
        batch: 8,
        rows: 8,
    };
    let header = crate::image::Header {
        magic: *b"MOSFLS01",
        version: 11,
        header_bytes: 0,
        bytes: 1 << 20,
        key: envelope.key,
        family: envelope.family,
        layers: envelope.layers,
        hidden: envelope.hidden,
        intermediate: 0,
        query_heads: 0,
        kv_heads: envelope.kv_heads,
        head_dim: 0,
        vocab: envelope.vocab,
        epsilon_bits: 0,
        sequence: envelope.sequence,
        output: envelope.output,
        batch: envelope.batch,
        rows: envelope.rows,
        kv_slots: 4,
        attention_backend: 0,
        attention_maximum: 0,
        name: 0,
        tensor_count: 0,
        program_count: 0,
        tensors: 0,
        programs: envelope.programs,
        strings: 0,
    };
    let weights = 1 << 19;
    let graph = crate::engine::objects::Image::graph(&header, weights).unwrap();
    assert!(!graph.publishes_prefix());
    let native = crate::engine::objects::Image::native(&envelope, weights).unwrap();
    assert!(native.publishes_prefix());
    // The declared bounds are the same numbers; where the state lives is not,
    // and that fact lives in the Image rather than in its identity, so a
    // runtime that compares identity alone must also ask this.
    assert_eq!(graph.bounds().max_sequence, native.bounds().max_sequence);
    assert_eq!(graph.identity(), native.identity());
    assert_ne!(graph.publishes_prefix(), native.publishes_prefix());
    let own = graph.identity();
    let mut admitted = crate::engine::objects::Image::graph(&header, weights).unwrap();
    admitted.validate(own).unwrap();
    assert!(!admitted.publishes_prefix());
    // Graph Images obey the same actual placement fence. Pressure cannot
    // publish Retained, or a later Ready, while the owner still has work.
    let mut live = load_instance(admitted, Cpu::default(), Policy::Deadline).unwrap();
    for turn in 1..=2 {
        live.engine.placement_pending = true;
        assert_eq!(live.park_idle(), Ok(true));
        assert_eq!(live.state(), InstanceState::Parking);
        assert_eq!(live.poll_placement(), Ok(false));
        live.engine.placement_pending = false;
        assert_eq!(live.poll_placement(), Ok(true));
        assert_eq!(live.state(), InstanceState::Retained);
        assert_eq!(live.image().identity(), own);
        live.engine.placement_pending = true;
        live.activate().unwrap();
        assert_eq!(live.poll_placement(), Ok(false));
        live.engine.placement_pending = false;
        assert_eq!(live.poll_placement(), Ok(true));
        assert_eq!(live.state(), InstanceState::Ready);
        assert!(!live.image().publishes_prefix());
        assert_eq!(live.engine.placement, [turn, turn]);
    }
    // A wrong identity is still refused, as for any Image.
    let mut refused = crate::engine::objects::Image::graph(&header, weights).unwrap();
    let mut other = own;
    other.layout = own.layout + 1;
    assert!(refused.validate(other).is_err());
}

#[test]
fn an_unusable_header_is_rejected_not_rounded_to_zero() {
    // Rows bound each Step; a header that declares none cannot bound one.
    let header = crate::image::Envelope {
        key: 17,
        bytes: 1 << 20,
        layers: 16,
        hidden: 1024,
        kv_heads: 4,
        vocab: 32000,
        family: 1,
        programs: 24,
        sequence: 64,
        output: 32,
        batch: 4,
        rows: 0,
    };
    let mut image = crate::engine::objects::Image::native(&header, 1 << 19).unwrap();
    let identity = image.identity();
    assert_eq!(image.validate(identity), Err(crate::Error::Invalid));
}

/// `reload` rebuilds the Image through `Image::candidate`, which starts
/// unnamed; the model's own `validate_image` compares the name and the
/// prefix flag against the Image it is handed, and refused the rebuild
/// (`code=5 phase=acceptance`, job
/// `bench-activation-modelos-qwen-1795081075535812289`). The reload keeps the
/// identity the first load recorded.
#[test]
fn reload_keeps_the_name_and_prefix_flag_the_load_recorded() {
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
            host: 60,
            device: 60,
            weights_host: 20,
            weights_device: 20,
            request_host: 10,
            request_device: 10,
            max_prompt: 16,
            max_output: 16,
            max_sequence: 32,
            vocab: 100,
            max_batch: 8,
            prefill_quantum: 64,
        },
    )
    .named(b"Qwen3-0.6B")
    .unwrap();
    image.publishes_prefix = false;
    image.validate(id).unwrap();
    let mut c = load_instance(image, Cpu::default(), Policy::Deadline).unwrap();
    assert_eq!(c.image().publishes_prefix(), false);
    c.quiesce().unwrap();
    c.retire().unwrap();
    assert_eq!(c.state(), InstanceState::Retired);
    c.reload().unwrap();
    assert_eq!(c.state(), InstanceState::Ready);
    let name = c.image().name();
    assert_eq!(
        &name[..name.iter().position(|b| *b == 0).unwrap_or(name.len())],
        b"Qwen3-0.6B",
        "the reload must not hand the model an unnamed Image"
    );
    assert!(
        !c.image().publishes_prefix(),
        "the reload keeps the flag the load recorded"
    );
}

#[test]
fn a_quarantined_instance_keeps_its_channel_without_stopping_other_polling() {
    use crate::engine::owner_loop::{self, Candidate, Instance as Loop, MAX_INSTANCES};
    for failed_channel in [0, -1] {
        let mut instances = [
            instance(Policy::Deadline, 1),
            instance(Policy::Deadline, 1),
            instance(Policy::Deadline, 1),
        ];
        for (index, instance) in instances.iter_mut().enumerate() {
            let mut request = admission(index as u32 + 1, 10);
            request.output = 8;
            instance.admit(request, &[1, 2, 3]).unwrap();
        }
        instances[0].engine.fail = true;
        assert_eq!(instances[0].submit_step(), Err(Error::Quarantined));
        let reserved = instances[0].accounting();
        assert_eq!(instances[0].state(), InstanceState::Failed);
        assert!(instances[0].step_in_flight());
        assert!(
            !Loop::needs_poll(&*instances[0]),
            "a quarantined compute fence stays owned, but poll_step cannot service Failed"
        );
        instances[1].submit_step().unwrap();
        let mut candidates = core::array::from_fn::<_, 3, _>(|i| Candidate {
            id: i as u64 + 1,
            state: instances[i].state() as u8,
            channel: if i == 0 {
                failed_channel
            } else if i == 1 {
                1
            } else {
                0
            },
            in_flight: u32::from(instances[i].step_in_flight()),
        });
        let mut events = [None; TEST_ROWS];
        let mut posted = [0; MAX_INSTANCES];
        for now in [100, 200] {
            let pass = owner_loop::pass(
                &mut candidates,
                &mut instances,
                |all, id| {
                    all.get_mut(id as usize - 1)
                        .map(|instance| &mut *instance.instance as &mut dyn Loop)
                },
                &mut events,
                &crate::gpu::runlist::Runlists::empty(),
                &mut posted,
                &mut 0,
                now,
            )
            .unwrap();
            assert_eq!(pass.events, usize::from(now == 100 || failed_channel == 0));
            assert_eq!(pass.posted, usize::from(failed_channel == 0));
            assert_eq!(candidates[0].in_flight, 1, "no synthetic fence completion");
            let held = instances[0].accounting();
            assert_eq!(
                (held.live, held.released, held.host, held.device),
                (
                    reserved.live,
                    reserved.released,
                    reserved.host,
                    reserved.device
                ),
                "no quarantine memory release"
            );
            assert_eq!(instances[0].state(), InstanceState::Failed);
            assert!(
                !instances[2].step_in_flight(),
                "same-channel work stays blocked"
            );
            assert_eq!(
                instances[2]
                    .requests
                    .iter()
                    .flatten()
                    .next()
                    .unwrap()
                    .position,
                0
            );
        }
    }
}

#[test]
fn kv_counter_observations_publish_as_policy_input_only_at_the_existing_hook() {
    let mut instance = instance(Policy::Deadline, 1);
    assert_eq!(instance.kv_usage(), None);
    let usage = crate::memory::access::Usage {
        object: crate::memory::ObjectId {
            namespace: 91,
            slot: 4,
            generation: 3,
        },
        version: 7,
        epoch: 12,
        counts: crate::memory::access::AccessCounts {
            notifications: 2,
            accesses: 37,
            subregions: 5,
        },
    };
    instance.stage_kv_usage(usage);
    assert_eq!(instance.kv_usage(), None);
    let observation = crate::engine::policy::Observation {
        tokens: 1,
        elapsed_ns: 10,
        busy_ns: 5,
    };
    instance.observe(&observation);
    assert_eq!(instance.kv_usage(), Some(usage));
    let next = crate::memory::access::Usage {
        epoch: 13,
        counts: crate::memory::access::AccessCounts {
            accesses: 48,
            ..usage.counts
        },
        ..usage
    };
    instance.stage_kv_usage(next);
    assert_eq!(instance.kv_usage(), Some(usage));
    instance.observe(&observation);
    assert_eq!(instance.kv_usage(), Some(next));
    instance.observe(&observation);
    assert_eq!(
        instance.kv_usage(),
        Some(next),
        "a quiet interval does not invent counts"
    );
}

#[test]
fn state_view_observations_publish_at_the_same_between_step_hook() {
    let mut instance = instance(Policy::Deadline, 1);
    let usage = crate::memory::access::StateUsage {
        object: crate::memory::ObjectId {
            namespace: 91,
            slot: 4,
            generation: 3,
        },
        version: 7,
        epoch: 12,
        offset: 4096,
        bytes: 65536,
        bank: 3,
        role: 5,
        layer: 2,
        counts: crate::memory::access::AccessCounts {
            notifications: 2,
            accesses: 37,
            subregions: 5,
        },
    };
    instance.state_pending = Some(usage);
    assert_eq!(instance.state_usage(), None);
    let observation = crate::engine::policy::Observation {
        tokens: 1,
        elapsed_ns: 10,
        busy_ns: 5,
    };
    instance.observe(&observation);
    assert_eq!(instance.state_usage(), Some(usage));
    let next = crate::memory::access::StateUsage { epoch: 13, ..usage };
    instance.state_pending = Some(next);
    assert_eq!(instance.state_usage(), Some(usage));
    instance.observe(&observation);
    assert_eq!(instance.state_usage(), Some(next));
    instance.observe(&observation);
    assert_eq!(instance.state_usage(), Some(next));
}

#[test]
fn an_attached_policy_writes_the_table_the_mechanism_reads() {
    let mut instance = instance(Policy::Deadline, 4);
    let object = Box::new(
        crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::sample())
            .expect("the built sample loads"),
    );
    instance.attach_policy(object).unwrap();
    // The attachment's own round: the sample's table reaches the mechanism
    // now, not at some later Step.
    let written = crate::engine::policy::Placement {
        lru: true,
        pcie_num: Some(3),
        pcie_auto: None,
        prefill: false,
        tail_skip: 0,
        ram_keep: crate::engine::policy::RAM_KEEP,
    };
    assert_eq!(instance.policy_table(), written);
    assert_eq!(instance.engine.table, written);
    assert_eq!(instance.engine.tables, 1);
    // A second between-Steps round writes the same table, so the mechanism
    // keeps its one copy: an attached object replaces the compiled-in rounds
    // and does not rewrite an unchanged table every Step.
    let observation = crate::engine::policy::Observation {
        tokens: 1,
        elapsed_ns: 10,
        busy_ns: 5,
    };
    instance.observe(&observation);
    assert_eq!(instance.engine.tables, 1);
    assert_eq!(instance.policy_table(), written);
}

#[test]
fn a_policy_object_that_is_not_one_is_refused_and_leaves_the_instance_alone() {
    let mut instance = instance(Policy::Lru, 4);
    let before = instance.policy_table();
    assert_eq!(
        crate::engine::policy::loaded::Policy::new(b"not an object").err(),
        Some(Error::Invalid)
    );
    assert_eq!(instance.policy_table(), before);
    assert_eq!(instance.engine.tables, 0);
}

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
        assert!(bank.version() > 0, "the round published a version");
        for layer in 0..2 {
            let table = bank.layer(layer).unwrap().expect("a published layer");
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

#[test]
fn the_engines_counter_inputs_cross_to_an_attached_policy() {
    // The Instance side of the policy boundary: what its engine kept is what
    // the attached object is handed. The test engine publishes one KV
    // observation through the existing between-Step hook.
    let mut instance = instance(Policy::Deadline, 4);
    let object = Box::new(
        crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::sample())
            .expect("the built sample loads"),
    );
    instance.attach_policy(object).unwrap();
    assert_eq!(instance.policy_table().prefill, false, "no observation yet");
    instance.kv_pending = Some(crate::memory::access::Usage {
        object: crate::memory::ObjectId {
            namespace: 2,
            slot: 5,
            generation: 1,
        },
        version: 7,
        epoch: 3,
        counts: crate::memory::access::AccessCounts {
            notifications: 2,
            accesses: 30,
            subregions: 1,
        },
    });
    // Publication is the existing between-Step hook: `observe` moves the
    // pending observation into the Instance's published row, and the same
    // round hands it to the object.
    let observation = crate::engine::policy::Observation {
        tokens: 1,
        elapsed_ns: 10,
        busy_ns: 5,
    };
    instance.observe(&observation);
    // The same hook folds it into the Instance's KV hot/cold row.
    assert_eq!(instance.kv_heat(0), 30);
    let inputs = crate::engine::policy::loaded::Inputs::of(&instance);
    let kv = inputs.kv.expect("the published observation is read");
    assert_eq!(
        (kv.object_namespace, kv.object_slot, kv.object_generation),
        (2, 5, 1)
    );
    assert_eq!((kv.version, kv.epoch), (7, 3));
    assert_eq!(kv.counts.accesses, 30);
    // The sample makes the observation visible in the table it writes, so
    // the round that published it also handed it over.
    assert!(instance.policy_table().prefill);
}

#[test]
fn a_refused_aggregate_growth_waits_for_owned_requests_and_reuses_the_pool() {
    let mut c = instance(Policy::Deadline, 1);
    let mut events = [None; TEST_ROWS];
    // Count-4: every 507 request was at most 1,315 tokens, within the
    // original 8K pool; only the sum of waiting wires needed a growth.
    // Scaled, each seven-token request fits while their sum exceeds 32.
    c.set_pending_state_tokens(7 * 6);
    let first = c.admit(admission(1, 10), &[3, 4, 5, 6, 7]).unwrap();
    assert!(c.holds_requests());
    assert_eq!(c.reserved_state_tokens(1), Ok(7));
    assert!(!c.refuse_state_demand(49));
    assert!(!c.state_refused());
    assert_eq!(c.pending_state_tokens(), 42);
    assert_eq!(c.request_state(1, first), Ok(RequestState::Admitted));
    assert_eq!(c.state(), InstanceState::Ready);
    for sequence in 1..=2 {
        assert!(c.submit_step().unwrap());
        assert!(!c.refuse_state_demand(49), "the flight still owns KV");
        assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
        assert_eq!(events[0].unwrap().handle, first);
        assert!(
            !c.refuse_state_demand(49),
            "output still awaits acknowledgement"
        );
        c.acknowledge(1, first, sequence).unwrap();
    }
    assert_eq!(c.request_state(1, first), Ok(RequestState::Done));
    assert!(
        !c.refuse_state_demand(49),
        "the final transport reference still owns KV"
    );
    c.acknowledge(1, first, 3).unwrap();
    assert!(!c.holds_requests());
    assert_eq!(c.reserved_state_tokens(1), Ok(0));
    // The next waiter uses the same capacity, without a growth, quiesce,
    // rejection or replacement of another Instance's original state.
    c.set_pending_state_tokens(7 * 5);
    let next = c.admit(admission(2, 20), &[8, 9, 10, 11, 12]).unwrap();
    assert_ne!(next, first);
    assert_eq!(c.reserved_state_tokens(1), Ok(7));
    assert_eq!(c.accounting().live, 1);
    assert_eq!(c.state(), InstanceState::Ready);
    assert!(!c.refuse_state_demand(42));
    assert!(!c.state_refused());
    for sequence in 1..=2 {
        assert!(c.submit_step().unwrap());
        assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
        c.acknowledge(1, next, sequence).unwrap();
    }
    assert!(!c.refuse_state_demand(42));
    c.acknowledge(1, next, 3).unwrap();
    // An idle Instance with demand no reclaim can cover retains the
    // existing explicit refusal, consumed once by the server.
    assert!(!c.holds_requests());
    assert!(c.refuse_state_demand(42));
    assert_eq!(c.take_state_refusal(), Some(42));
    assert_eq!(c.take_state_refusal(), None);
}

#[test]
fn a_waiting_image_closes_neighbour_admission_without_cutting_its_in_flight_step() {
    let mut c = delayed();
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(c.submit_step(), Ok(true));
    assert!(c.step_in_flight());
    let charged = c.accounting();
    assert_eq!(c.yield_for_room(), Ok(true));
    assert_eq!(c.state(), InstanceState::Quiescing);
    assert!(
        c.step_in_flight(),
        "quiesce cannot manufacture a completed Step"
    );
    assert_eq!(
        (c.accounting().host, c.accounting().device),
        (charged.host, charged.device)
    );
    assert_eq!(c.admit(admission(2, 20), &[7]), Err(Error::State));
    assert_eq!(c.park(), Err(Error::State));
    assert_eq!(c.release_prefix_ram(), Err(Error::State));
    // Unlike advance(), poll_step returns before the delayed fence. No
    // submitted work, Request or reservation disappears while it is pending.
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.poll_step(&mut events), Ok(None));
    assert_eq!(c.poll_step(&mut events), Ok(Some(1)));
    assert!(!c.step_in_flight());
    assert!(!events[0].unwrap().cancelled);
    let mut tokens = 1;
    let mut terminal = u32::from(events[0].unwrap().terminal);
    c.acknowledge(1, h, 1).unwrap();
    assert_eq!(
        c.yield_for_room(),
        Ok(false),
        "the admitted drain is not duplicated"
    );
    assert_eq!(
        c.park(),
        Err(Error::State),
        "the live Request still owns its state"
    );
    while c.accounting().live != 0 {
        let count = drive_step(&mut c, &mut events).unwrap();
        for event in events[..count].iter().flatten() {
            assert!(!event.cancelled);
            tokens += 1;
            terminal += u32::from(event.terminal);
            c.acknowledge(event.session, event.handle, 1).unwrap();
            if event.terminal {
                c.acknowledge(event.session, event.handle, 1).unwrap();
            }
        }
    }
    assert_eq!((tokens, terminal), (admission(1, 10).output, 1));
    assert_eq!(c.state(), InstanceState::Drained);
    assert!(!c.holds_requests() || c.step_in_flight());
    assert!(!c.step_in_flight());
}

#[cfg(feature = "kernel")]
#[test]
fn two_live_small_neighbours_cover_an_earlier_eight_billion_wake_then_serve_their_queued_requests()
{
    use crate::engine::policy::budget::{self, Candidate, Waiting};
    use crate::memory::{Ask, Kind, Range, Tier};
    // CPU engines exercise real Instance admission/terminal/placement states;
    // physical grants use the canonical ObjectMemory and the exact native
    // tensor split helper. This test invents no GPU mapping or DMA fence.
    fn model(key: u64, weights: u64) -> TestInstance<Cpu> {
        let id = Identity {
            weights: [1; 32],
            code: [2; 32],
            layout: key,
            platform: 1,
            adapter: 0,
        };
        let mut image = Image::candidate(
            id,
            Envelope {
                host: 100,
                device: weights + 100,
                weights_host: 20,
                weights_device: weights,
                request_host: 10,
                request_device: 10,
                max_prompt: 16,
                max_output: 16,
                max_sequence: 32,
                vocab: 100,
                max_batch: 1,
                prefill_quantum: 16,
            },
        );
        image.validate(id).unwrap();
        load_instance(image, Cpu::default(), Policy::Deadline).unwrap()
    }
    fn complete(c: &mut Instance<Cpu>, h: Handle) {
        let mut events = [None; TEST_ROWS];
        let (mut tokens, mut terminal) = (0, 0);
        while c.accounting().live != 0 {
            let n = drive_step(c, &mut events).unwrap();
            for event in events[..n].iter().flatten() {
                assert!(!event.cancelled);
                tokens += 1;
                terminal += u32::from(event.terminal);
                c.acknowledge(event.session, h, 1).unwrap();
                if event.terminal {
                    c.acknowledge(event.session, h, 1).unwrap();
                }
            }
        }
        assert_eq!(
            (tokens, terminal),
            (2, 1),
            "whole original output and terminal acknowledgement"
        );
    }
    unsafe {
        let _pool = crate::platform::objects::HostPool::new(64 << 20);
        const FREE: u64 = 0x3491e2000;
        const LARGE: u64 = 0x137200000;
        const WEIGHTS: u64 = 0x3d0800000;
        const SMALL_WEIGHTS: u64 = 0x48000000;
        const SMALL_HELD: u64 = 0x60000000;
        let grants = crate::platform::objects::with_memory(|m| {
            for (address, bytes) in [
                (2 << 20, LARGE),
                (0x2000000000, LARGE),
                (0x3000000000, FREE - 2 * LARGE),
                (0x4000000000, SMALL_HELD),
                (0x5000000000, SMALL_HELD),
            ] {
                m.add_range(Tier::Vram, Range { address, bytes }).unwrap();
            }
            m.act_for(1);
            let a = m
                .import(
                    Kind::Tensor,
                    Tier::Vram,
                    Range {
                        address: 0x4000000000,
                        bytes: SMALL_HELD,
                    },
                )
                .unwrap();
            m.act_for(2);
            let b = m
                .import(
                    Kind::Tensor,
                    Tier::Vram,
                    Range {
                        address: 0x5000000000,
                        bytes: SMALL_HELD,
                    },
                )
                .unwrap();
            m.act_for(0);
            assert_eq!(m.stats(Tier::Vram).free_bytes, FREE);
            assert_eq!(m.stats(Tier::Vram).largest_free, LARGE);
            [a, b]
        });
        let ask = Ask::kv(WEIGHTS, 2 << 20);
        let fits = || {
            crate::platform::objects::with_memory(|m| {
                !m.needs_room_for_asks(Tier::Vram, [Ok(ask)]).unwrap()
            })
        };
        assert!(!fits());
        let mut small = [model(61, SMALL_WEIGHTS), model(62, SMALL_WEIGHTS)];
        let live = [
            small[0].admit(admission(1, 20), &[3, 4]).unwrap(),
            small[1].admit(admission(1, 30), &[5, 6]).unwrap(),
        ];
        let later = [admission(2, 300), admission(2, 200)];
        let mut big = model(63, WEIGHTS);
        big.quiesce().unwrap();
        big.retain().unwrap();
        big.note_waiting_deadline(100);
        for n in 0..2 {
            small[n].note_waiting_deadline(later[n].first_deadline);
        }
        let waiting = [
            Waiting {
                instance: 3,
                posted: 1,
                deadline: big.waiting_deadline(),
            },
            Waiting {
                instance: 1,
                posted: 2,
                deadline: small[0].waiting_deadline(),
            },
            Waiting {
                instance: 2,
                posted: 3,
                deadline: small[1].waiting_deadline(),
            },
        ];
        assert_eq!(budget::wake_next(waiting).unwrap().instance, 3);
        let shortfall = WEIGHTS - FREE;
        assert!(SMALL_HELD < shortfall && 2 * SMALL_HELD >= shortfall);
        let mut candidates = [
            Candidate {
                slot: 1,
                last_active_ns: 2,
                value: Some(9),
            },
            Candidate {
                slot: 0,
                last_active_ns: 1,
                value: Some(1),
            },
        ];
        let chosen = budget::park_cover(&mut candidates, shortfall, |slot| {
            crate::platform::objects::with_memory(|m| m.owned((slot + 1) as u64, Tier::Vram).1)
        });
        assert_eq!(
            chosen, 2,
            "one small neighbour cannot cover this 8B shortfall"
        );
        assert_eq!(
            [candidates[0].slot, candidates[1].slot],
            [0, 1],
            "the existing least-value park order"
        );
        for c in &candidates[..chosen] {
            assert_eq!(small[c.slot].yield_for_room(), Ok(true));
            assert_eq!(small[c.slot].engine.placement, [0, 0]);
            assert_eq!(
                small[c.slot].admit(later[c.slot], &[7]),
                Err(Error::State),
                "new arrival stays buffered until the next wake"
            );
            assert_eq!(small[c.slot].park(), Err(Error::State));
        }
        for (at, c) in candidates[..chosen].iter().enumerate() {
            let i = c.slot;
            complete(&mut small[i], live[i]);
            assert_eq!(small[i].state(), InstanceState::Drained);
            small[i].park().unwrap();
            assert_eq!(small[i].poll_placement(), Ok(true));
            assert_eq!(small[i].state(), InstanceState::Retained);
            crate::platform::objects::with_memory(|m| m.free(grants[i]).unwrap());
            if at == 0 {
                assert!(
                    !fits(),
                    "keep the first neighbour's returned VRAM for the head while the other drains"
                );
            }
        }
        assert!(fits());
        big.activate().unwrap();
        assert_eq!(big.poll_placement(), Ok(true));
        let large = crate::platform::objects::with_memory(|m| {
            crate::image::activation::retirement::allocate_extents(
                m,
                Tier::Vram,
                Kind::Tensor,
                WEIGHTS,
                2 << 20,
            )
            .unwrap()
        });
        assert!(
            large.1 > 1,
            "the wake uses the existing split tensor placement"
        );
        let h = big.admit(admission(1, 100), &[8]).unwrap();
        complete(&mut big, h);
        big.quiesce().unwrap();
        big.park().unwrap();
        assert_eq!(big.poll_placement(), Ok(true));
        crate::platform::objects::with_memory(|m| {
            for object in large.0.into_iter().flatten() {
                m.free(object).unwrap();
            }
        });
        let mut later_order = [
            Waiting {
                instance: 1,
                posted: 2,
                deadline: Some(300),
            },
            Waiting {
                instance: 2,
                posted: 3,
                deadline: Some(200),
            },
        ]
        .to_vec();
        let mut served = 0;
        while let Some(next) = budget::wake_next(later_order.iter().copied()) {
            later_order.retain(|w| w.instance != next.instance);
            let i = (next.instance - 1) as usize;
            assert_eq!(
                i,
                1 - served,
                "later requests wake in deadline order, independent of park order"
            );
            small[i].activate().unwrap();
            assert_eq!(small[i].poll_placement(), Ok(true));
            let bytes = crate::platform::objects::with_memory(|m| {
                m.allocate(Kind::Tensor, Tier::Vram, SMALL_HELD, 2 << 20)
                    .unwrap()
            });
            let h = small[i].admit(later[i], &[7]).unwrap();
            complete(&mut small[i], h);
            small[i].quiesce().unwrap();
            small[i].park().unwrap();
            assert_eq!(small[i].poll_placement(), Ok(true));
            crate::platform::objects::with_memory(|m| m.free(bytes).unwrap());
            served += 1;
        }
        assert_eq!(served, 2);
        crate::platform::objects::with_memory(|m| {
            assert_eq!(m.stats(Tier::Vram).free_bytes, FREE + 2 * SMALL_HELD)
        });
    }
}

#[cfg(feature = "kernel")]
#[test]
fn four_fixed_shares_do_not_evict_a_woken_image_for_an_unattainable_ram_upload() {
    use crate::image::activation::upload::{Admission as UploadAdmission, Upload};
    use crate::memory::{Ask, Kind, ObjectMemory, Range, Tier};
    // Match the fixed count-four RAM ledger. The large Body is already
    // held; an Upload target in RAM is additional storage, not that Body.
    const TOTAL: u64 = 0x7fe08e000;
    const BEFORE_MODELS: u64 = 0x74bbe0cb0;
    const BODY: u64 = 0x3dbe00000;
    const WEIGHTS: u64 = 0x3d0800000;
    const FIXED: u64 = 0x1f7000000;
    const ROTARY: u64 = 0x1400000;
    let shares = [FIXED; 4];
    let mut memory: ObjectMemory<64, 128> = ObjectMemory::new(1770);
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 1 << 32,
                bytes: TOTAL,
            },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Vram,
            Range {
                address: 2 << 20,
                bytes: 4 * FIXED,
            },
        )
        .unwrap();
    let boot = memory
        .allocate(Kind::Tensor, Tier::Ram, TOTAL - BEFORE_MODELS, 4096)
        .unwrap();
    memory.act_for(2);
    let body = memory
        .allocate(Kind::Tensor, Tier::Ram, BODY, 2 << 20)
        .unwrap();
    memory.act_for(1);
    let a = memory
        .allocate(Kind::Tensor, Tier::Ram, 0x52800000, 2 << 20)
        .unwrap();
    memory.act_for(3);
    let b = memory
        .allocate(Kind::Tensor, Tier::Ram, 0x52400000, 2 << 20)
        .unwrap();
    memory.act_for(5);
    let d = memory
        .allocate(Kind::Tensor, Tier::Ram, 64 << 10, 4096)
        .unwrap();
    memory.act_for(0);
    memory.set_ram_share(1, 0x52800000).unwrap();
    memory.set_ram_share(3, 0x52400000).unwrap();
    assert_eq!(
        memory.cache_room(1, 0, 0),
        0,
        "share at its floor provides no optional cache room, not a park command"
    );
    let source = memory.pin(body).unwrap();
    let peer = memory.pin(a).unwrap();
    let asks = Upload::target_asks([WEIGHTS, ROTARY], shares[1]);
    assert_eq!([asks[0].0, asks[1].0], [Tier::Ram, Tier::Vram]);
    assert!(memory.stats(Tier::Vram).free_bytes > WEIGHTS);
    assert!(memory
        .needs_room_for_tiered_asks(2, asks.into_iter().map(Ok))
        .unwrap());
    let stats = memory.stats(Tier::Ram);
    let used = memory.occupancy();
    let originals = [boot, body, a, b, d].map(|id| memory.get(id).unwrap());
    let decision = Upload::admission_in(&memory, 2, asks.into_iter()).unwrap();
    assert_eq!(decision,UploadAdmission::Retain(Tier::Ram),"even evicting all peer Images cannot fit the extra RAM target beside its original Body and owner-zero system grants");
    assert_eq!(memory.stats(Tier::Ram), stats);
    assert_eq!(memory.occupancy(), used);
    assert_eq!(
        [boot, body, a, b, d].map(|id| memory.get(id).unwrap()),
        originals
    );
    assert!(
        memory.free(a).is_err(),
        "optimistic query did not release the peer's original pin"
    );
    // Four independent CPU-backed Instances model the host lifecycle; no
    // fixture claims a GPU upload/readiness proof for the unplaced 8B.
    let mut images = [
        instance(Policy::Deadline, 1),
        instance(Policy::Deadline, 1),
        instance(Policy::Deadline, 1),
        instance(Policy::Deadline, 1),
    ];
    images[1].quiesce().unwrap();
    images[1].retain().unwrap();
    images[3].quiesce().unwrap();
    images[3].retain().unwrap();
    images[0].quiesce().unwrap();
    images[0].retain().unwrap();
    images[0].activate().unwrap();
    assert_eq!(images[0].poll_placement(), Ok(true));
    let posts = images[0].engine.placement;
    let mut reclaim_calls = 0;
    assert!(!decision.reclaim(|tier| {
        assert_eq!(tier, Tier::Ram);
        reclaim_calls += 1;
        images[0].park_idle().unwrap()
    }));
    assert_eq!(reclaim_calls, 0);
    assert_eq!(images[0].engine.placement, posts);
    assert_eq!(
        images[0].state(),
        InstanceState::Ready,
        "a just-woken Image reaches admission instead of another immediate eviction"
    );
    let h = images[0].admit(admission(1, 100), &[3, 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    let (mut tokens, mut terminal) = (0, 0);
    while images[0].accounting().live != 0 {
        let n = drive_step(&mut images[0], &mut events).unwrap();
        for event in events[..n].iter().flatten() {
            assert!(!event.cancelled);
            tokens += 1;
            terminal += u32::from(event.terminal);
            images[0].acknowledge(1, h, 1).unwrap();
            if event.terminal {
                images[0].acknowledge(1, h, 1).unwrap();
            }
        }
    }
    assert_eq!((tokens, terminal), (2, 1));
    assert_eq!(images[0].state(), InstanceState::Ready);
    assert_eq!(images[0].engine.placement, posts);
    // Feasible RAM reclaim is still requested in RAM, not VRAM. This
    // smaller target fits after peers yield, and fits now after they do.
    let feasible = [
        (Tier::Ram, Ask::kv(0x340000000, 2 << 20)),
        (Tier::Vram, Ask::kv(ROTARY, 2 << 20)),
    ];
    let decision = Upload::admission_in(&memory, 2, feasible.into_iter()).unwrap();
    assert_eq!(decision, UploadAdmission::Reclaim(Tier::Ram));
    let mut routed = None;
    assert!(decision.reclaim(|tier| {
        routed = Some(tier);
        true
    }));
    assert_eq!(routed, Some(Tier::Ram));
    memory.unpin(peer).unwrap();
    for id in [a, b, d] {
        memory.free(id).unwrap();
    }
    assert_eq!(
        Upload::admission_in(&memory, 2, feasible.into_iter()).unwrap(),
        UploadAdmission::Fits
    );
    assert_eq!(
        Upload::admission_in(&memory, 2, asks.into_iter()).unwrap(),
        UploadAdmission::Retain(Tier::Ram),
        "an impossible plan cannot restart reclaim after each small wake"
    );
    memory.unpin(source).unwrap();
    memory.free(body).unwrap();
    memory.free(boot).unwrap();
    assert_eq!(memory.occupancy().0, 0);
}

#[test]
fn the_pacing_step_follows_short_steps_down_at_once_and_long_ones_up_slowly() {
    use crate::engine::objects::step_baseline;
    const MS: u64 = 1_000_000;
    assert_eq!(step_baseline(0, 80 * MS), 80 * MS, "the first Step sets it");
    assert_eq!(
        step_baseline(80 * MS, 5 * MS),
        5 * MS,
        "a decode Step after a prefill"
    );
    assert_eq!(
        step_baseline(5 * MS, 85 * MS),
        15 * MS,
        "a prefill moves it an eighth"
    );
    assert_eq!(step_baseline(5 * MS, 5 * MS), 5 * MS);
}
