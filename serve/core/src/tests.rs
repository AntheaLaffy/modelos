use super::*;
struct Cpu {
    fail: bool,
}
impl Engine for Cpu {
    fn load(&mut self, _: &Image) -> Result<()> {
        Ok(())
    }
    fn reserve(&mut self, _: Work, _: &[u32], _: u32) -> Result<()> {
        Ok(())
    }
    fn run_batch(&mut self, _: Phase, w: &[Work], out: &mut [u32]) -> Result<()> {
        if self.fail {
            return Err(Error::Engine);
        }
        for (w, t) in w.iter().zip(out) {
            *t = (w.token + w.count + 1) % 100;
        }
        Ok(())
    }
    fn release(&mut self, _: Work) -> Result<()> {
        Ok(())
    }
    fn unload(&mut self) -> Result<()> {
        Ok(())
    }
}
fn instance(policy: Policy, batch: usize) -> Instance<Cpu> {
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
            max_batch: batch,
            prefill_quantum: 64,
        },
    );
    image.validate(id).unwrap();
    Instance::load(image, Cpu { fail: false }, policy).unwrap()
}
fn admission(request: u32, deadline: u64) -> Admission {
    Admission {
        session: 1,
        request,
        output: 2,
        first_deadline: deadline,
        token_interval: 5,
    }
}
#[test]
fn ownership_completion_cancel_and_stale_handles() {
    let mut c = instance(Policy::Deadline, 1);
    let mut events = [None; SLOTS];
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_eq!(c.cancel(2, h), Err(Error::Stale));
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    for _ in 0..2 {
        assert_eq!(c.advance(&mut events), Ok(1));
        c.acknowledge(1, h, 1).unwrap();
    }
    assert_eq!(c.request_state(1, h), Ok(RequestState::Done));
    assert_eq!(c.accounting().released, 0);
    c.acknowledge(1, h, 2).unwrap();
    let new = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_ne!(h, new);
    assert_eq!(c.cancel(1, h), Err(Error::Stale));
    c.cancel(1, new).unwrap();
    c.advance(&mut events).unwrap();
    assert!(events[0].unwrap().cancelled);
    c.acknowledge(1, new, 3).unwrap();
    assert_eq!(c.accounting().live, 0);
    assert_eq!(c.accounting().host, 20);
    c.quiesce().unwrap();
    c.retire().unwrap();
    assert_eq!(c.accounting().device, 0);
}
#[test]
fn identical_engine_different_deadline_batch_choice() {
    for policy in [Policy::Deadline, Policy::RoundRobin] {
        let mut c = instance(policy, 2);
        let mut events = [None; SLOTS];
        c.admit(admission(1, 100), &[1; 8]).unwrap();
        c.admit(admission(2, 5), &[1; 2]).unwrap();
        assert_eq!(c.advance(&mut events), Ok(2));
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
    assert_eq!(c.advance(&mut [None; SLOTS]), Err(Error::Quarantined));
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
    c.image.bounds.prefill_quantum = 4;
    let mut events = [None; SLOTS];
    let short = c.admit(admission(1, 1), &[1; 4]).unwrap();
    let long = c.admit(admission(2, 1000), &[1; 16]).unwrap();
    assert_eq!(c.advance(&mut events), Ok(1));
    c.acknowledge(1, short, 1).unwrap();
    assert_eq!(c.advance(&mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, short);
    c.acknowledge(1, short, 2).unwrap();
    c.acknowledge(1, short, 2).unwrap();
    for _ in 0..3 {
        assert_eq!(c.advance(&mut events), Ok(0));
    }
    assert_eq!(c.advance(&mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, long);
    assert_eq!(c.accounting().steps, 6);
}
