// SPDX-License-Identifier: MIT
//! Image-owned DAGs over a Request batch. No allocation, waits or device code.
//!
//! The owner polls each device, routes completions by Ticket, then calls
//! post_ready on its live Steps. Image/Request memory and the device table must
//! stay pinned until is_drained; cancellation drains accepted Ops, not buffers.
use crate::{Error, Result, Work};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub first: u32,
    pub count: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Extent {
    pub sector: u64,
    pub bytes: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub address: u64,
    pub bytes: u32,
}
/// Addresses and program/kernel IDs are admitted by the Image, never inferred
/// by the graph engine. Network frames may describe transmit or receive work as
/// defined by the selected device queue.
#[derive(Clone, Copy, Debug)]
pub enum Op<'a> {
    Gpu {
        program: u64,
        segment: u32,
        bindings: u64,
    },
    Cpu {
        kernel: u64,
        args: u64,
        rows: Rows,
    },
    Disk {
        extents: &'a [Extent],
        destination: u64,
    },
    Network {
        frames: &'a [Frame],
    },
}
#[derive(Clone, Copy, Debug)]
pub struct Node<'a> {
    pub device: usize,
    pub op: Op<'a>,
    /// Predecessors precede this node in the Image's topological order.
    pub after: &'a [u16],
}
/// Nonzero owner-issued Step ID, never reused while an old completion can arrive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub step: u64,
    pub op: u16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Posted {
    Accepted,
    Busy,
}
#[derive(Clone, Copy, Debug)]
pub struct Completion {
    pub ticket: Ticket,
    /// Even a failed completion fences this Op and releases device ownership.
    pub result: Result<()>,
}
/// All calls return promptly. Busy must accept nothing. A post/poll error can
/// leave ownership uncertain: the owner quarantines the affected Step(s).
/// post copies metadata into its queue; referenced buffers live until fenced.
pub trait Device {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted>;
    fn poll(&mut self) -> Result<Option<Completion>>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    Running,
    Draining,
    Complete,
    Cancelled,
    Failed(Error),
    Quarantined,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Pending,
    Posted,
    Complete,
}

/// N is caller-chosen static storage (e.g. 192 for an offloaded 48-layer DAG).
/// Empty batches are allowed for activation Steps; empty graphs complete at once.
pub struct Step<'a, const N: usize> {
    id: u64,
    nodes: &'a [Node<'a>],
    batch: &'a [Work],
    states: [State; N],
    flight: usize,
    done: usize,
    cancelled: bool,
    failure: Option<Error>,
    quarantined: bool,
}
impl<'a, const N: usize> Step<'a, N> {
    pub fn new(id: u64, nodes: &'a [Node<'a>], batch: &'a [Work]) -> Result<Self> {
        if id == 0 || nodes.len() > N || nodes.len() > u16::MAX as usize + 1 {
            return Err(Error::Capacity);
        }
        for (i, node) in nodes.iter().enumerate() {
            if node.after.iter().any(|p| *p as usize >= i) {
                return Err(Error::Invalid);
            }
            if let Op::Cpu { rows, .. } = node.op {
                if rows.first.checked_add(rows.count).is_none() {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(Self {
            id,
            nodes,
            batch,
            states: [State::Pending; N],
            flight: 0,
            done: 0,
            cancelled: false,
            failure: None,
            quarantined: false,
        })
    }
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn is_drained(&self) -> bool {
        matches!(
            self.status(),
            Status::Complete | Status::Cancelled | Status::Failed(_)
        )
    }
    pub fn status(&self) -> Status {
        if self.quarantined {
            Status::Quarantined
        } else if self.cancelled || self.failure.is_some() {
            if self.flight != 0 {
                Status::Draining
            } else if let Some(error) = self.failure {
                Status::Failed(error)
            } else {
                Status::Cancelled
            }
        } else if self.done == self.nodes.len() {
            Status::Complete
        } else if self.flight != 0 {
            Status::Running
        } else {
            Status::Ready
        }
    }
    pub fn cancel(&mut self) {
        self.cancelled = true;
    }
    /// A device poll error has no completion fence. Keep reservations until
    /// device recovery outside this graph proves ownership has ended.
    pub fn quarantine(&mut self) {
        self.quarantined = true;
    }
    pub fn post_ready(&mut self, devices: &mut [&mut dyn Device]) -> Result<usize> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if self.cancelled || self.failure.is_some() {
            return Ok(0);
        }
        if self.nodes.iter().any(|n| n.device >= devices.len()) {
            return Err(Error::Invalid);
        }
        let mut posted = 0;
        for (i, node) in self.nodes.iter().enumerate() {
            if self.states[i] != State::Pending
                || node
                    .after
                    .iter()
                    .any(|p| self.states[*p as usize] != State::Complete)
            {
                continue;
            }
            let ticket = Ticket {
                step: self.id,
                op: i as u16,
            };
            match devices[node.device].post(ticket, &node.op, self.batch) {
                Ok(Posted::Busy) => {}
                Ok(Posted::Accepted) => {
                    self.states[i] = State::Posted;
                    self.flight += 1;
                    posted += 1;
                }
                Err(error) => {
                    // No fence: do not reuse this Op's memory, even if the
                    // adapter failed after ringing its doorbell.
                    self.states[i] = State::Posted;
                    self.flight += 1;
                    self.failure = Some(error);
                    self.quarantine();
                    return Err(Error::Quarantined);
                }
            }
        }
        Ok(posted)
    }
    /// The owner routes the completion from this device's ring. Completions
    /// for other Steps and duplicate/stale tickets never advance the DAG.
    pub fn complete(&mut self, device: usize, completion: Completion) -> Result<()> {
        let i = completion.ticket.op as usize;
        if completion.ticket.step != self.id
            || i >= self.nodes.len()
            || self.nodes[i].device != device
            || self.states[i] != State::Posted
        {
            return Err(Error::Stale);
        }
        self.states[i] = State::Complete;
        self.flight -= 1;
        self.done += 1;
        if let Err(error) = completion.result {
            self.failure = Some(error);
        }
        Ok(())
    }
}

impl<const N: usize> crate::ActivationStep for Step<'_, N> {
    fn activation_id(&self) -> u64 {
        self.id
    }
    fn activation_batch_empty(&self) -> bool {
        self.batch.is_empty()
    }
    fn activation_state(&self) -> crate::ActivationState {
        use crate::ActivationState as A;
        match self.status() {
            Status::Ready | Status::Running | Status::Draining => A::Pending,
            Status::Complete => A::Complete,
            Status::Cancelled => A::Cancelled,
            Status::Failed(error) => A::Failed(error),
            Status::Quarantined => A::Quarantined,
        }
    }
}

#[cfg(test)]
#[path = "step_tests.rs"]
mod tests;
