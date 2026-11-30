// SPDX-License-Identifier: MIT
//! Device submission, ticket ownership and completion proofs.
use super::binding::{BindingSlot, BoundProgram};
use crate::{
    gpu::execution::{GpuDevice, Key},
    step::{Node, Op, Producer, Release, Rows, Status, Step},
    Device, Error, Result, Work,
};
use core::{
    cell::UnsafeCell,
    mem::ManuallyDrop,
    sync::atomic::{AtomicU64, Ordering},
};

impl<'s, 'a, 'd> BoundProgram<'s, 'a, 'd> {
    /// Declare a CPU kernel on the Runtime's worker port. The flag indices
    /// are the recorder's ports rebound to this exact charged slot. The CPU
    /// and GPU are posted together; the worker waits on its producer and
    /// publishes its release without waiting for the entire GPU Op to finish.
    /// # Safety
    /// The accepted Step retains the actual kernel argument storage through
    /// drainage. The recording must publish the producer before waiting for
    /// the release, and must not consume output from a failed CPU kernel.
    pub unsafe fn cpu_peer(
        &self,
        kernel: u64,
        args: u64,
        rows: Rows,
        producer: Option<usize>,
        release: Option<usize>,
    ) -> Result<Node<'d>> {
        if producer.is_some() && producer == release {
            return Err(Error::Invalid);
        }
        let flag = |index| self.workers.get(index).copied().ok_or(Error::Invalid);
        let producer = match producer {
            Some(index) => flag(index)?.cpu_producer()?,
            None => Producer::NONE,
        };
        let release = match release {
            Some(index) => self.cpu_release(index)?,
            None => Release::NONE,
        };
        Ok(Node {
            device: CPU_PORT,
            op: Op::Cpu {
                kernel,
                args,
                rows,
                producer,
                release,
            },
            after: &[],
        })
    }

    /// Seal the recorded dependency list with exactly one registered compute
    /// submission. Separately declared GPU dependencies must be copy-only.
    /// # Safety
    /// `gpu_ports` corresponds to the actual launch device table, including
    /// wrappers that preserve the underlying GPU submission key and role.
    /// Device 1 must be present as None when a CPU peer or RAM Move uses it.
    /// The binder retains the exact initialized operands and outputs in
    /// `resources`, including allocations named by borrowed or raw
    /// node metadata. Those owners must pin their storage independently of
    /// this value's lifetime when ownership is uncertain. `output` may read
    /// only this Step's actual completed readback, in batch order. State writes
    /// must use the same Work and consumed tokens, affect only the reserved
    /// state described by their writer, and fence every required promotion.
    /// For workers with recorded Producer/Release flags, all peers belong to
    /// the same rendezvous and are safe to post while accepted work drains.
    /// The flags release consumers even on worker failure.
    pub unsafe fn prepare_step<R, const N: usize>(
        self,
        id: StepId,
        nodes: &[Node<'d>],
        batch: &'d [Work],
        gpu_ports: &[Option<&GpuDevice<'_, '_>>],
        resources: R,
        output: Option<&'d [UnsafeCell<i64>]>,
    ) -> core::result::Result<PreparedStep<'d, (Self, R), N>, (Error, StepId, Self, R)> {
        let validated = (|| {
            if output.is_some_and(|cells| cells.len() < batch.len()) {
                return Err(Error::Capacity);
            }
            let mut compute = false;
            let has_cpu = matches!(gpu_ports.get(CPU_PORT), Some(None));
            for (index, node) in nodes.iter().enumerate() {
                match node.op {
                    Op::Gpu { program, segment, bindings } => {
                        let key = Key { program, segment, bindings };
                        let role = gpu_ports
                            .get(node.device)
                            .and_then(|device| *device)
                            .and_then(|device| device.requires_compute(key))
                            .ok_or(Error::Stale)?;
                        if role {
                            if compute || key != self.key() {
                                return Err(Error::Invalid);
                            }
                            compute = true;
                        }
                    }
                    Op::Cpu { producer, release, .. } if has_cpu && node.device == CPU_PORT => {
                        if !producer.is_none() {
                            if !self.workers.iter().any(|flag| flag.cpu_producer() == Ok(producer)) {
                                return Err(Error::Invalid);
                            }
                            // A CPU-published epoch may feed another peer, but
                            // a cycle of CPU waits cannot reach its first release.
                            let mut wait = producer;
                            for _ in nodes {
                                let Some(next) = nodes.iter().find_map(|peer| match peer.op {
                                    Op::Cpu { producer, release, .. }
                                        if !release.is_none()
                                            && release.address == wait.address
                                            && release.value == wait.value => Some(producer),
                                    _ => None,
                                }) else {
                                    break;
                                };
                                if next == producer {
                                    return Err(Error::Invalid);
                                }
                                wait = next;
                            }
                        }
                        if !release.is_none() {
                            let repeated = nodes[..index].iter().any(|prior| {
                                matches!(prior.op, Op::Cpu { release: other, .. } if other.address == release.address)
                            });
                            if producer.address == release.address
                                || repeated
                                || !(0..self.workers.len())
                                    .any(|port| self.cpu_release(port) == Ok(release))
                            {
                                return Err(Error::Invalid);
                            }
                        }
                    }
                    // CpuDevice executes physical RAM Moves with the same
                    // graph predecessor and completion rules as a kernel.
                    Op::Move { plan }
                        if has_cpu
                            && node.device == CPU_PORT
                            && plan.object().location.tier == crate::memory::Tier::Ram
                            && plan.destination().tier == crate::memory::Tier::Ram => {}
                    _ => return Err(Error::Invalid),
                }
            }
            if !compute {
                return Err(Error::Invalid);
            }
            let mut step = Step::new(id.0, nodes, batch)?;
            step.bind_declared_peers(!self.workers.is_empty());
            Ok(step)
        })();
        match validated {
            Ok(step) => Ok(PreparedStep {
                step,
                resources: (self, resources),
                output,
            }),
            Err(error) => Err((error, id, self, resources)),
        }
    }
}

const CPU_PORT: usize = 1;
// One compute submission, two CPU rendezvous, and a separately fenced promotion.
pub(crate) const PROGRAM_NODES: usize = 4;

/// One bound compute Program and its declared worker or copy peers.
pub type PreparedProgramStep<'a> = PreparedStep<'a, (BoundProgram<'a, 'a, 'a>, ()), PROGRAM_NODES>;

impl PreparedProgramStep<'_> {
    pub(crate) fn matches_plan(&self, id: u64, slot: BindingSlot, batch: &[Work]) -> bool {
        self.step.id() == id
            && self.resources.0.slot() == slot
            && core::ptr::eq(self.step.batch(), batch)
    }
}

pub(super) fn next_id(floor: u64) -> Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let minimum = floor.checked_add(1).ok_or(Error::Capacity)?;
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
        next.max(minimum).checked_add(1)
    })
    .map(|next| next.max(minimum))
    .map_err(|_| Error::Capacity)
}

/// A serial reserved before claiming the Step's state writers. Sealing
/// consumes the serial so two prepared Steps cannot share it.
pub struct StepId(u64);

impl StepId {
    /// Reserve a unique Step serial after the owner's last activation,
    /// placement or execution serial. Use this same value for state writers.
    pub fn reserve_after(floor: u64) -> Result<Self> {
        next_id(floor).map(Self)
    }

    pub fn get(&self) -> u64 {
        self.0
    }
}

/// Sealed once over immutable Work and a complete dependency list.
#[must_use]
pub struct PreparedStep<'a, R, const N: usize> {
    step: Step<'a, N>,
    resources: R,
    output: Option<&'a [UnsafeCell<i64>]>,
}

impl<'a, R, const N: usize> PreparedStep<'a, R, N> {
    /// # Safety
    /// The storage and fence requirements of [`BoundProgram::prepare_step`] apply.
    #[cfg(test)]
    pub(crate) unsafe fn new(
        id: StepId,
        nodes: &[Node<'a>],
        batch: &'a [Work],
        resources: R,
        output: Option<&'a [UnsafeCell<i64>]>,
    ) -> Result<Self> {
        if nodes.is_empty() {
            return Err(Error::Invalid);
        }
        let mut step = Step::new(id.0, nodes, batch)?;
        step.bind_declared_peers(false);
        Ok(Self {
            step,
            resources,
            output,
        })
    }

    /// Cancel a preparation that has never been accepted. The returned
    /// receipt only proves that its resources were never given to a device.
    pub(crate) fn withdraw(mut self) -> WithdrawnStep<'a, R, N> {
        self.step.cancel();
        WithdrawnStep(self)
    }

    /// # Safety
    /// These are the actual, exclusively held adapters in device-index order.
    /// Their queues contain no unrelated flight. They honor the Device fence
    /// contract including after cancel and error.
    pub unsafe fn launch(
        mut self,
        devices: &mut [&mut dyn Device],
    ) -> LaunchOutcome<'a, R, N> {
        let posted = self.step.post_ready(devices);
        match posted {
            Ok(0) => LaunchOutcome::Busy(self),
            Err(error) if self.step.status() != Status::Quarantined => {
                LaunchOutcome::Rejected(error, self)
            }
            Ok(_) | Err(_) => {
                let uncertain = posted.is_err();
                let ticket = StepTicket {
                    flight: ManuallyDrop::new(self),
                    device_count: devices.len(),
                    busy_ns: 0,
                };
                if uncertain {
                    LaunchOutcome::Quarantined(ticket)
                } else {
                    LaunchOutcome::Accepted(ticket)
                }
            }
        }
    }
}

#[must_use]
pub(crate) struct WithdrawnStep<'a, R, const N: usize>(PreparedStep<'a, R, N>);

impl<R, const N: usize> WithdrawnStep<'_, R, N> {
    pub(crate) fn proof(&self) -> DrainedProof<'_> {
        // A withdrawn preparation never gave descriptors to a device.
        match unsafe { self.0.step.retirement() } {
            Some(Err(proof)) => proof,
            _ => unreachable!("a withdrawn preparation never reached a device"),
        }
    }

    pub(crate) fn retire(self) -> R {
        self.0.resources
    }
}

#[must_use]
pub enum LaunchOutcome<'a, R, const N: usize> {
    Busy(PreparedStep<'a, R, N>),
    Rejected(Error, PreparedStep<'a, R, N>),
    Accepted(StepTicket<'a, R, N>),
    Quarantined(StepTicket<'a, R, N>),
}

/// Owns the same preparation after the first accepted Op. The owner
/// reborrows its device adapters on each pass while this ticket retains the
/// accepted storage.
#[must_use]
pub struct StepTicket<'a, R, const N: usize> {
    flight: ManuallyDrop<PreparedStep<'a, R, N>>,
    device_count: usize,
    busy_ns: u64,
}

impl<R, const N: usize> StepTicket<'_, R, N> {
    /// Sum of the busy time reported by this Step's collected completions.
    pub fn device_busy_ns(&self) -> u64 {
        self.busy_ns
    }

    pub fn cancel(&mut self) {
        if !self.flight.step.is_drained() {
            self.flight.step.cancel();
        }
    }

    /// # Safety
    /// These are the same underlying adapters, in the same index order,
    /// that accepted the Step. Their queues remain exclusive to the owner;
    /// the caller collects no completions outside this poll.
    pub unsafe fn poll(
        &mut self,
        devices: &mut [&mut dyn Device],
    ) -> Result<Option<RetiredStep<'_>>> {
        if devices.len() != self.device_count {
            return Err(Error::Stale);
        }
        let flight = &mut *self.flight;
        if !flight.step.is_drained() {
            flight.step.post_ready(devices)?;
            for (index, device) in devices.iter_mut().enumerate() {
                let collected = device.poll().and_then(|completion| match completion {
                    Some(completion) => {
                        let elapsed = completion.busy_ns;
                        flight.step.complete(index, completion)?;
                        self.busy_ns = self.busy_ns.saturating_add(elapsed);
                        Ok(())
                    }
                    None => Ok(()),
                });
                if collected.is_err() {
                    flight.step.quarantine();
                    return Err(Error::Quarantined);
                }
            }
        }
        // This flight retains the original Step and every bound output cell.
        let mut proof = unsafe { flight.step.retirement() };
        if let Some(Ok(done)) = &mut proof {
            done.output = flight.output;
        }
        Ok(proof)
    }

    /// Return the retained owners after collection proves no accepted users
    /// remain. An early attempt returns the same ticket.
    pub fn retire(self) -> core::result::Result<R, Self> {
        if !self.flight.step.is_drained() {
            return Err(self);
        }
        let mut ticket = ManuallyDrop::new(self);
        Ok(unsafe { ManuallyDrop::take(&mut ticket.flight) }.resources)
    }
}

impl<R, const N: usize> Drop for StepTicket<'_, R, N> {
    fn drop(&mut self) {
        if self.flight.step.is_drained() {
            // An abandoned unknown flight retains its owners. Returning its
            // pins here could recycle memory still named by the device.
            unsafe { ManuallyDrop::drop(&mut self.flight) };
        }
    }
}

impl<const N: usize> Step<'_, N> {
    /// Collect the terminal proof once the exact Step has drained.
    /// # Safety
    /// This is the authoritative Step for its batch and writer ID. Its Ops
    /// covered every device reader and producer, including visibility fences.
    pub unsafe fn retirement(&self) -> Option<RetiredStep<'_>> {
        match self.status() {
            Status::Complete => Some(Ok(CompletedStep {
                id: self.id(),
                batch: self.batch(),
                output: None,
                accepted: self.has_posted_work(),
            })),
            status @ (Status::Cancelled | Status::Failed(_)) => Some(Err(DrainedProof {
                id: self.id(),
                batch: self.batch(),
                status,
                accepted: self.has_posted_work(),
            })),
            _ => None,
        }
    }
}

/// The terminal proof of a successful or discarded Step.
pub type RetiredStep<'a> = core::result::Result<CompletedStep<'a>, DrainedProof<'a>>;

/// A successful Step over this exact batch, collected from its bound device
/// table. Holding the proof keeps the output and its owners borrowed.
pub struct CompletedStep<'a> {
    id: u64,
    batch: &'a [Work],
    output: Option<&'a [UnsafeCell<i64>]>,
    accepted: bool,
}

impl<'a> CompletedStep<'a> {
    /// Decline publication after a fence, for example when readback is invalid.
    /// The actual Step identity and evidence of device acceptance survive.
    pub fn reject(self, error: Error) -> DrainedProof<'a> {
        DrainedProof {
            id: self.id,
            batch: self.batch,
            status: Status::Failed(error),
            accepted: self.accepted,
        }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn batch(&self) -> &[Work] {
        self.batch
    }

    pub(crate) fn was_accepted(&self) -> bool {
        self.accepted
    }

    pub fn token(&self, row: usize) -> Option<u32> {
        self.batch.get(row)?;
        let cell = self.output?.get(row)?;
        // Preparation retains these exact cells and their exclusive writers
        // to this proof's fence. A CompletedStep never observes unfinished work.
        u32::try_from(unsafe { core::ptr::read_volatile(cell.get()) }).ok()
    }
}

/// The failed or withdrawn Step has no outstanding device ownership.
/// Drain does not prove restoration of state the Step could have changed.
pub struct DrainedProof<'a> {
    id: u64,
    batch: &'a [Work],
    status: Status,
    accepted: bool,
}

impl DrainedProof<'_> {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn batch(&self) -> &[Work] {
        self.batch
    }

    pub fn status(&self) -> Status {
        self.status
    }

    pub fn was_accepted(&self) -> bool {
        self.accepted
    }
}
