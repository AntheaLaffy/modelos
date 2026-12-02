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
    pub fn bind(parameters: [Parameter; P]) -> Self {
        Self {
            parameters,
            last_step: 0,
            active: 0,
            fenced_updates: 0,
            failed: false,
        }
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
    pub fn begin<'job, 'graph, const O: usize, const R: usize>(
        &'job mut self,
        memory: &mut ObjectMemory<O, R>,
        id: u64,
        tier: Tier,
        alignment: u64,
    ) -> Result<Round<'job, 'graph, P>> {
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
pub struct Round<'job, 'graph, const P: usize> {
    job: &'job mut Job<P>,
    step: Step<'graph>,
    gradients: [Option<ObjectId>; P],
    leases: [[Option<Lease>; 4]; P],
    retired: bool,
}
impl<'graph, const P: usize> Round<'_, 'graph, P> {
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
    pub fn seal(&mut self) {
        self.step.seal();
    }
    /// Post pending Ops to the devices and return how many were accepted.
    pub fn post_ready(&mut self, devices: &mut [&mut dyn Device]) -> Result<usize> {
        Ok(self.step.post_ready(devices)?)
    }
    /// Route a device completion into the graph; a stale, duplicate or
    /// foreign ticket yields `Error::Graph(Error::Invalid)`.
    pub fn complete(&mut self, device: usize, completion: Completion) -> Result<()> {
        Ok(self.step.complete(device, completion)?)
    }
    /// Post nothing new and drain the Ops already in flight.
    pub fn cancel(&mut self) {
        self.step.cancel();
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
                    bytes: ((P as u64) * 4 + 4) * bytes,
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
        let job = Job::bind(parameters);
        (memory, job)
    }

    /// A Step id must rise every Round: reusing one lets a late completion
    /// from the earlier Round fence into the new one. `tests/core/training_job.rs`
    /// covers one Round's gradients and a repeated id; what it does not cover is
    /// that a *rising* sequence keeps admitting. This pins the last-id rule
    /// rather than the whole Job contract.
    #[test]
    fn a_job_will_not_reuse_a_step_id_and_admits_every_rising_one() {
        let (mut memory, mut job) = bound::<2>(1024);
        for id in 1..=2u64 {
            let mut round = job
                .begin::<64, 8>(&mut memory, id, Tier::Ram, 1)
                .expect("a rising id admits");
            round.seal();
            assert_eq!(
                round.finish::<64, 8>(&mut memory).unwrap(),
                crate::resources::Status::Complete
            );
        }
        assert_eq!(job.fenced_updates(), 2, "each Complete Round fences once");
        assert_eq!(
            job.begin::<64, 8>(&mut memory, 2, Tier::Ram, 1).err(),
            Some(super::Error::State),
            "the last Step id is taken"
        );
        let mut round = job
            .begin::<64, 8>(&mut memory, 3, Tier::Ram, 1)
            .expect("above the last admits");
        round.seal();
        round.finish::<64, 8>(&mut memory).unwrap();
        assert_eq!(job.fenced_updates(), 3);
    }
}
