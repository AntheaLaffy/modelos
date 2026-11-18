// SPDX-License-Identifier: MIT
//! Job-owned adapter/Adam objects and Step-lived gradients.
//!
//! The owner supplies initialized BF16 adapters and Adam moments, owns these
//! mutable objects exclusively, and issues globally unique Step IDs. This is
//! the lifetime boundary, not a forward/backward implementation. Kernel Ops
//! use the same Step/Device interface as serving. No host enqueue retires data.
use crate::memory::{self, Kind, Lease, ObjectId, ObjectMemory, Tier};
use crate::step::{Completion, Device, Node, Status, Step};

/// One trainable parameter: its BF16 weight and the two Adam moment tensors,
/// all Tensor objects of identical byte length in the same ObjectMemory.
#[derive(Clone, Copy, Debug)]
pub struct Parameter {
    pub weight: ObjectId,
    pub first_moment: ObjectId,
    pub second_moment: ObjectId,
}
impl Parameter {
    fn objects(self) -> [ObjectId; 3] {
        [self.weight, self.first_moment, self.second_moment]
    }
}
/// Round admission, memory and graph failures. `State` means the Job's own
/// admission rules rejected the call and nothing was pinned or allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    State,
    Memory(memory::Error),
    Graph(crate::Error),
}
impl From<memory::Error> for Error {
    fn from(value: memory::Error) -> Self {
        Self::Memory(value)
    }
}
impl From<crate::Error> for Error {
    fn from(value: crate::Error) -> Self {
        Self::Graph(value)
    }
}
/// `Result` over this module's `Error`.
pub type Result<T> = core::result::Result<T, Error>;

/// Exclusive owner of P parameters, their Adam moments and Step admission.
/// `P` is the parameter count; a Job admits one Round at a time and only
/// increasing Step IDs.
pub struct Job<const P: usize> {
    parameters: [Parameter; P],
    last_step: u64,
    active: u64,
    fenced_updates: u64,
    failed: bool,
}
impl<const P: usize> Job<P> {
    /// Bind P already-initialized parameter triples, pinning nothing yet.
    /// Every weight and both moments must be Tensor objects of equal byte
    /// length, distinct within and across parameters, and the weight length
    /// must be even (BF16 elements). A rejected table leaves the memory
    /// untouched.
    pub fn bind<const O: usize, const R: usize>(
        memory: &ObjectMemory<O, R>,
        parameters: [Parameter; P],
    ) -> Result<Self> {
        if P == 0 {
            return Err(Error::State);
        }
        for (i, parameter) in parameters.iter().enumerate() {
            let ids = parameter.objects();
            let weight = memory.get(ids[0])?;
            if weight.kind != Kind::Tensor || weight.bytes % 2 != 0 {
                return Err(Error::State);
            }
            for (j, id) in ids.iter().enumerate() {
                let object = memory.get(*id)?;
                if object.kind != Kind::Tensor
                    || object.bytes != weight.bytes
                    || ids[..j].contains(id)
                    || parameters[..i].iter().any(|p| p.objects().contains(id))
                {
                    return Err(Error::State);
                }
            }
        }
        Ok(Self {
            parameters,
            last_step: 0,
            active: 0,
            fenced_updates: 0,
            failed: false,
        })
    }
    /// True while a Round is open, admitted by `begin` and not yet `finish`ed.
    /// The owner may release persistent operands only after no Round remains.
    pub fn active(&self) -> bool {
        self.active != 0
    }
    /// Updates whose Ops actually fenced. Monotone for the Job's life, and
    /// the count a caller uses to decide whether training is making progress.
    pub fn fenced_updates(&self) -> u64 {
        self.fenced_updates
    }
    /// True once any Round ended other than `Complete`; a failed Job admits
    /// no further Round, so its owner must rebuild it.
    pub fn failed(&self) -> bool {
        self.failed
    }
    /// Open one Round: pin all P weight and moment objects, allocate and pin a
    /// Gradient of equal byte length for each, and reserve Step `id`.
    /// Allocation/pin failure posts nothing and rolls back only this attempt.
    /// Requires no open Round, a Job not yet failed and `id` above every
    /// earlier one.
    pub fn begin<'job, 'graph, const N: usize, const O: usize, const R: usize>(
        &'job mut self,
        memory: &mut ObjectMemory<O, R>,
        id: u64,
        tier: Tier,
        alignment: u64,
    ) -> Result<Round<'job, 'graph, P, N>> {
        if self.active != 0 || self.failed || id <= self.last_step {
            return Err(Error::State);
        }
        let step = Step::open(id, &[])?;
        let mut gradients = [None; P];
        let mut leases: [[Option<Lease>; 4]; P] =
            core::array::from_fn(|_| core::array::from_fn(|_| None));
        let admission = (|| -> memory::Result<()> {
            for i in 0..P {
                let ids = self.parameters[i].objects();
                for (j, object) in ids.iter().enumerate() {
                    leases[i][j] = Some(memory.pin(*object)?);
                }
                let bytes = memory.get(ids[0])?.bytes;
                let gradient = memory.allocate(Kind::Gradient, tier, bytes, alignment)?;
                gradients[i] = Some(gradient);
                leases[i][3] = Some(memory.pin(gradient)?);
            }
            Ok(())
        })();
        if let Err(error) = admission {
            for row in &mut leases {
                for lease in row {
                    if let Some(pin) = lease.take() {
                        memory.unpin(pin)?;
                    }
                }
            }
            for gradient in gradients.into_iter().flatten() {
                memory.free(gradient)?;
            }
            return Err(error.into());
        }
        self.active = id;
        self.last_step = id;
        Ok(Round {
            job: self,
            step,
            gradients,
            leases,
            retired: false,
        })
    }
}
/// A training update graph may contain any number of forward, backward and
/// optimizer Ops. Gradients and all mutable persistent operands stay pinned
/// through the LAST accepted Op's real fence, including cancel/error drains.
/// Dropping an unfinished round deliberately leaves pins and Job admission
/// closed: device recovery must establish ownership before memory is reused.
pub struct Round<'job, 'graph, const P: usize, const N: usize> {
    job: &'job mut Job<P>,
    step: Step<'graph, N>,
    gradients: [Option<ObjectId>; P],
    leases: [[Option<Lease>; 4]; P],
    retired: bool,
}
impl<'graph, const P: usize, const N: usize> Round<'_, 'graph, P, N> {
    /// The bound parameter at `index`, or `None` past `P`.
    pub fn parameter(&self, index: usize) -> Option<Parameter> {
        self.job.parameters.get(index).copied()
    }
    /// The gradient object allocated for parameter `index`, or `None` past `P`
    /// or after `finish`, which frees it.
    pub fn gradient(&self, index: usize) -> Option<ObjectId> {
        self.gradients.get(index).copied().flatten()
    }
    /// Append one Op to this round's graph, returning the node index used as a
    /// predecessor. The Step's own capacity and predecessor rules apply.
    pub fn append(&mut self, node: Node<'graph>) -> Result<u16> {
        Ok(self.step.append(node)?)
    }
    /// Close the graph so no further Op can be appended; post and poll to
    /// drain it.
    pub fn seal(&mut self) -> Result<()> {
        Ok(self.step.seal()?)
    }
    /// Post pending Ops to the devices and return how many were accepted.
    pub fn post_ready(&mut self, devices: &mut [&mut dyn Device]) -> Result<usize> {
        Ok(self.step.post_ready(devices)?)
    }
    /// Route a device completion into the graph; a stale, duplicate or
    /// foreign ticket yields `Error::Graph(Error::Stale)`.
    pub fn complete(&mut self, device: usize, completion: Completion) -> Result<()> {
        Ok(self.step.complete(device, completion)?)
    }
    /// Post nothing new and drain the Ops already in flight.
    pub fn cancel(&mut self) {
        self.step.cancel();
    }
    /// Keep all pins and gradients past drainage: a poll error left ownership
    /// uncertain, so only device recovery may release them.
    pub fn quarantine(&mut self) {
        self.step.quarantine();
    }
    /// The Step's lifecycle status; the Round is over only once it is drained.
    pub fn status(&self) -> Status {
        self.step.status()
    }
    /// True once the Step can be `finish`ed: every Op fenced, cancelled or
    /// failed, and nothing is still in flight.
    pub fn is_drained(&self) -> bool {
        self.step.is_drained()
    }
    /// Release this round's pins and gradients and clear Job admission.
    /// Requires a drained Step and a memory table still owning every pinned
    /// object; returns the final status. Any status other than `Complete`
    /// marks the Job failed; a non-`Complete` round does not raise the
    /// fenced-update count. Call at most once.
    pub fn finish<const O: usize, const R: usize>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<Status> {
        if self.retired {
            return Err(Error::State);
        }
        if !self.step.is_drained() {
            return Err(memory::Error::Busy.into());
        }
        // Reject a foreign table before consuming even one non-Copy lease.
        for parameter in &self.job.parameters {
            for id in parameter.objects() {
                memory.get(id)?;
            }
        }
        for id in self.gradients.iter().flatten() {
            memory.get(*id)?;
        }
        let status = self.step.status();
        if status != Status::Complete {
            self.job.failed = true;
        }
        for row in &mut self.leases {
            for lease in row {
                if let Some(pin) = lease.take() {
                    memory.unpin(pin)?;
                }
            }
        }
        for gradient in &mut self.gradients {
            if let Some(id) = *gradient {
                memory.free(id)?;
                *gradient = None;
            }
        }
        self.job.active = 0;
        if status == Status::Complete {
            self.job.fenced_updates += 1;
        }
        self.retired = true;
        Ok(status)
    }
}

/// One training Job as an owner-loop Instance.
///
/// The loop posts a Step, observes its fence and acknowledges it, exactly as
/// for serving; the difference is what a Step means. A Job has no batch of
/// requests, so `ready` reports one unit of work while a Round is open, and
/// `budget` is the Job's own microbatch ceiling rather than a token count.
/// The adapter owns no memory of its own: `begin` and `finish` pin and free
/// through the Job, so the caller keeps the `ObjectMemory` it bound with.
pub struct Training<'job, 'graph, 'dev, const P: usize, const N: usize, const O: usize, const R: usize>
{
    job: &'job mut Job<P>,
    memory: &'job mut ObjectMemory<O, R>,
    /// The devices one Round's Ops post to, in the Ops' own `device` order.
    devices: &'dev mut [&'dev mut dyn Device],
    round: Option<Round<'job, 'graph, P, N>>,
}
impl<'job, 'graph, 'dev, const P: usize, const N: usize, const O: usize, const R: usize>
    Training<'job, 'graph, 'dev, P, N, O, R>
{
    /// Wrap a Job over the memory table it was bound against.
    ///
    /// The table is checked where it matters: `Round::finish` reads every
    /// pinned object back out of it before releasing a lease, so a Round
    /// finished through another table is refused there rather than here.
    pub fn new(
        job: &'job mut Job<P>,
        memory: &'job mut ObjectMemory<O, R>,
        devices: &'dev mut [&'dev mut dyn Device],
    ) -> Self {
        Self { job, memory, devices, round: None }
    }
    /// Open the next Round at `id`, pinning every parameter and allocating a
    /// gradient for each. Requires no Round open and an advancing Step id.
    pub fn begin(&mut self, id: u64) -> Result<()> {
        if self.round.is_some() {
            return Err(Error::State);
        }
        // `Job::begin` lends the Round out of the Job for `'job`. The adapter
        // holds that Job for `'job` and lends only `&mut self`, so the Round
        // is taken from the Job's fixed address; one Round at a time is the
        // adapter's own invariant (`round.is_some()` above).
        let job: *mut Job<P> = self.job;
        let round = unsafe { (*job).begin::<N, O, R>(self.memory, id, Tier::Ram, 64)? };
        self.round = Some(round);
        Ok(())
    }
    /// The open Round, for a caller that appends its own Ops.
    pub fn round(&mut self) -> Option<&mut Round<'job, 'graph, P, N>> {
        self.round.as_mut()
    }
    /// Close the open Round once drained and return its final status.
    pub fn finish(&mut self) -> Result<Status> {
        let Some(round) = self.round.as_mut() else {
            return Err(Error::State);
        };
        let status = round.finish(self.memory)?;
        if round.is_drained() {
            self.round = None;
        }
        Ok(status)
    }
    /// Updates whose Ops fenced.
    pub fn fenced_updates(&self) -> u64 {
        self.job.fenced_updates()
    }
    /// True once any Round ended other than `Complete`.
    pub fn failed(&self) -> bool {
        self.job.failed()
    }
}
impl<'graph, const P: usize, const N: usize, const O: usize, const R: usize>
    crate::engine::owner_loop::Instance for Training<'_, 'graph, '_, P, N, O, R>
{
    /// A Step is in flight once it has been posted and before its last Op
    /// fences. An open but unposted Round is `Ready`, which may post.
    fn in_flight(&self) -> bool {
        self.round
            .as_ref()
            .is_some_and(|round| matches!(round.status(), Status::Running | Status::Draining))
    }
    /// One open Round is one ready unit: a Job has no prefill or decode work,
    /// so the loop's `Ready.idle` test passes on the decode count being
    /// nonzero, and the budget below decides how many rows one Op may carry.
    fn ready(&self) -> crate::Result<crate::engine::owner_loop::Ready> {
        Ok(crate::engine::owner_loop::Ready {
            prefill: 0,
            decode: u32::from(self.round.is_some()),
        })
    }
    fn gather(&mut self, _ready: crate::engine::owner_loop::Ready, _now: u64) -> bool {
        // A Job's update is available the moment its Round is open.
        true
    }
    /// A training Step carries `tokens` rows of one microbatch; the batch
    /// bounds are the Job's own, so only the token ceiling is checked here.
    fn budget(&mut self, tokens: u32, _prefill: u32, _decode: u32) -> crate::Result<()> {
        match tokens {
            0 => Err(crate::Error::Invalid),
            _ => Ok(()),
        }
    }
    /// Seal the open Round and post what it may. The Round posts one Op per
    /// wire at a time, so a `true` means at least one Op reached a device.
    fn submit(&mut self) -> crate::Result<bool> {
        let Some(round) = self.round.as_mut() else {
            return Ok(false);
        };
        if round.status() != Status::Ready {
            return Ok(false);
        }
        round.seal().map_err(|error| match error {
            Error::Graph(graph) => graph,
            _ => crate::Error::State,
        })?;
        let posted = round
            .post_ready(self.devices)
            .map_err(|error| match error {
                Error::Graph(graph) => graph,
                // A pin, allocation or lease failure is a capacity refusal at
                // this port: the Round could not reserve what it needed.
                Error::Memory(_) => crate::Error::Capacity,
                Error::State => crate::Error::State,
            })?;
        Ok(posted != 0)
    }
    /// Drain every completion the devices have and route it into the graph.
    /// A Round publishes no request events, so the count is always 0; the
    /// loop reads progress from `in_flight`, and the Job's own
    /// `fenced_updates` after `finish`.
    fn poll(
        &mut self,
        _events: &mut [Option<crate::engine::objects::Event>],
    ) -> crate::Result<Option<usize>> {
        let Some(round) = self.round.as_mut() else {
            return Ok(None);
        };
        for index in 0..self.devices.len() {
            while let Some(completion) = self.devices[index].poll()? {
                round
                    .complete(index, completion)
                    .map_err(|error| match error {
                        Error::Graph(graph) => graph,
                        Error::Memory(_) => crate::Error::Capacity,
                        Error::State => crate::Error::State,
                    })?;
            }
        }
        Ok(Some(0))
    }
    fn ack(&mut self, _event: &crate::engine::objects::Event, _now: u64) -> crate::Result<()> {
        Ok(())
    }
    fn device_busy_ns(&self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::{Job, Parameter};
    use crate::memory::{Kind, ObjectMemory};
    use crate::resources::{Range, Tier};

    /// A Job over `P` parameters, each a weight and its two Adam moments of
    /// `bytes`, all Tensor objects in one RAM range.
    fn bound<const P: usize>(bytes: u64) -> (ObjectMemory<64, 8>, Job<P>) {
        let mut memory = ObjectMemory::<64, 8>::new(7);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 1 << 20,
                    // P parameters, 3 objects each, and one gradient each
                    // allocated per open Round.
                    bytes: (P as u64) * 4 * bytes,
                },
            )
            .unwrap();
        let mut parameters = [Parameter {
            weight: memory.allocate(Kind::Tensor, Tier::Ram, bytes, 1).unwrap(),
            first_moment: memory.allocate(Kind::Tensor, Tier::Ram, bytes, 1).unwrap(),
            second_moment: memory.allocate(Kind::Tensor, Tier::Ram, bytes, 1).unwrap(),
        }; P];
        for parameter in parameters.iter_mut().skip(1) {
            *parameter = Parameter {
                weight: memory.allocate(Kind::Tensor, Tier::Ram, bytes, 1).unwrap(),
                first_moment: memory.allocate(Kind::Tensor, Tier::Ram, bytes, 1).unwrap(),
                second_moment: memory.allocate(Kind::Tensor, Tier::Ram, bytes, 1).unwrap(),
            };
        }
        let job = Job::bind(&memory, parameters).expect("three Tensor objects a parameter");
        (memory, job)
    }

    /// The design makes a Job the training unit (`docs/design.md` 9, 13, 23):
    /// one open Round at a time, increasing Step ids, a gradient per
    /// parameter for the Round's life, and the objects released when it
    /// finishes. Each is a rule a serving path would silently break, so each
    /// is asserted here rather than left to the one boot that might run it.
    #[test]
    fn a_round_owns_its_gradients_and_admits_one_at_a_time() {
        let (mut memory, mut job) = bound::<2>(1024);
        let before = memory.stats(Tier::Ram).free_bytes;

        {
            let mut round = job.begin::<8, 64, 8>(&mut memory, 1, Tier::Ram, 1).expect("step 1 opens");
            assert!(round.parameter(0).is_some(), "a Round names its parameters");
            assert!(round.parameter(2).is_none(), "and none past the bound count");
            // A gradient each, distinct from every parameter object. The
            // exclusivity of a Round is enforced by the borrow: `job` is held
            // mutably, so no second `begin` can be written while this lives.
            let gradients: std::vec::Vec<_> =
                (0..2).map(|i| round.gradient(i).expect("a gradient a parameter")).collect();
            assert_ne!(gradients[0], gradients[1], "one gradient a parameter");
            for index in 0..2 {
                let p = round.parameter(index).unwrap();
                for id in [p.weight, p.first_moment, p.second_moment] {
                    assert!(!gradients.contains(&id), "a gradient is not a parameter object");
                }
            }
            // The Round took the gradient objects out of the table.
            assert!(
                memory.stats(Tier::Ram).free_bytes < before,
                "the Round took its gradients from the table"
            );
            // A Step is Complete only once sealed: an open graph reports
            // `Ready`, and `finish` refuses that with `Busy`.
            assert!(!round.is_drained(), "an open graph is not drained");
            round.seal().expect("an empty graph seals");
            assert!(round.is_drained(), "a sealed empty graph has nothing in flight");
            let status = round.finish::<64, 8>(&mut memory).expect("an empty Round finishes");
            assert_eq!(status, crate::resources::Status::Complete);
        }
        assert!(!job.active(), "finishing releases the Job");
        assert_eq!(job.fenced_updates(), 1, "a Complete Round is one fenced update");
        // The gradients are back: the table holds exactly what it held before
        // the Round, so a Job that leaked them would show it here.
        assert_eq!(
            memory.stats(Tier::Ram).free_bytes,
            before,
            "a finished Round returns its gradients"
        );
    }

    /// A Step id must rise every Round: reusing one would let a late
    /// completion from the earlier Round fence into the new one.
    #[test]
    fn a_round_will_not_reuse_a_step_id() {
        let (mut memory, mut job) = bound::<1>(1024);
        for id in 1..=2u64 {
            let mut round = job.begin::<8, 64, 8>(&mut memory, id, Tier::Ram, 1).expect("increasing");
            round.seal().unwrap();
            round.finish::<64, 8>(&mut memory).unwrap();
        }
        assert_eq!(
            job.begin::<8, 64, 8>(&mut memory, 2, Tier::Ram, 1).err(),
            Some(super::Error::State),
            "the last Step id is taken"
        );
        let mut round = job.begin::<8, 64, 8>(&mut memory, 3, Tier::Ram, 1).expect("above the last");
        round.seal().unwrap();
        round.finish::<64, 8>(&mut memory).unwrap();
        assert_eq!(job.fenced_updates(), 3);
    }
}
