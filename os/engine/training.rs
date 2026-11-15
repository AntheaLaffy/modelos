// SPDX-License-Identifier: MIT
//! Job-owned adapter/Adam objects and Step-lived gradients.
//!
//! The owner supplies initialized BF16 adapters and Adam moments, owns these
//! mutable objects exclusively, and issues globally unique Step IDs. This is
//! the lifetime boundary, not a forward/backward implementation. Kernel Ops
//! use the same Step/Device interface as serving. No host enqueue retires data.
use crate::memory::{self, Kind, Lease, ObjectId, ObjectMemory, Tier};
use crate::step::{Completion, Device, Node, Status, Step};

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
pub type Result<T> = core::result::Result<T, Error>;

pub struct Job<const P: usize> {
    parameters: [Parameter; P],
    last_step: u64,
    active: u64,
    fenced_updates: u64,
    failed: bool,
}
impl<const P: usize> Job<P> {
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
    /// The owner may release persistent operands only after no Round remains.
    pub fn active(&self) -> bool {
        self.active != 0
    }
    pub fn fenced_updates(&self) -> u64 {
        self.fenced_updates
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    /// Allocation/pin failure posts nothing and rolls back only this attempt.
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
    pub fn parameter(&self, index: usize) -> Option<Parameter> {
        self.job.parameters.get(index).copied()
    }
    pub fn gradient(&self, index: usize) -> Option<ObjectId> {
        self.gradients.get(index).copied().flatten()
    }
    pub fn append(&mut self, node: Node<'graph>) -> Result<u16> {
        Ok(self.step.append(node)?)
    }
    pub fn seal(&mut self) -> Result<()> {
        Ok(self.step.seal()?)
    }
    pub fn post_ready(&mut self, devices: &mut [&mut dyn Device]) -> Result<usize> {
        Ok(self.step.post_ready(devices)?)
    }
    pub fn complete(&mut self, device: usize, completion: Completion) -> Result<()> {
        Ok(self.step.complete(device, completion)?)
    }
    pub fn cancel(&mut self) {
        self.step.cancel();
    }
    pub fn quarantine(&mut self) {
        self.step.quarantine();
    }
    pub fn status(&self) -> Status {
        self.step.status()
    }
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
