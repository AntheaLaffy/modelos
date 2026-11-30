// SPDX-License-Identifier: MIT
//! Device submission, ticket ownership and completion proofs.
use super::binding::{BindingSlot, BoundProgram};
use crate::{
    gpu::execution::{GpuDevice, Key},
    model::runtime::{DrainedStep, RoundStep},
    step::{Node, Status, Step},
    Device, Error, Result, Work,
};
use core::{
    cell::UnsafeCell,
    mem::ManuallyDrop,
    sync::atomic::{AtomicU64, Ordering},
};

impl<'s, 'a, 'd> BoundProgram<'s, 'a, 'd> {
    /// Seal the recorded dependency list with exactly one registered compute
    /// submission. Separately declared GPU dependencies must be copy-only.
    /// # Safety
    /// `gpu_ports` corresponds to the actual launch device table, including
    /// wrappers that preserve the underlying GPU submission key and role.
    /// `resources` and `output` meet the `PreparedStep::new` owner contract.
    pub unsafe fn prepare_step<R, const N: usize>(
        self,
        id: StepId,
        nodes: &[Node<'d>],
        batch: &'d [Work],
        gpu_ports: &[Option<&GpuDevice<'_, '_>>],
        deps: StepDeps<'d, R>,
    ) -> core::result::Result<PreparedStep<'d, (Self, R), N>, (Error, StepId, Self, StepDeps<'d, R>)>
    {
        let validated = (|| {
            let mut compute = false;
            for node in nodes {
                if let crate::step::Op::Gpu {
                    program,
                    segment,
                    bindings,
                } = node.op
                {
                    let key = Key {
                        program,
                        segment,
                        bindings,
                    };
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
            }
            if !compute {
                return Err(Error::Invalid);
            }
            Step::new(id.0, nodes, batch)
        })();
        match validated {
            Ok(step) => Ok(PreparedStep {
                step,
                slot: self.slot(),
                deps: StepDeps {
                    resources: (self, deps.resources),
                    output: deps.output,
                },
            }),
            Err(error) => Err((error, id, self, deps)),
        }
    }
}

pub(crate) const PROGRAM_NODES: usize = 3;

/// One bound compute Program and its declared worker or copy peers.
pub type PreparedProgramStep<'a> = PreparedStep<'a, (BoundProgram<'a, 'a, 'a>, ()), PROGRAM_NODES>;

pub(super) fn next_id() -> Result<u64> {
    next_id_after(0)
}

fn next_id_after(floor: u64) -> Result<u64> {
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
    pub fn reserve() -> Result<Self> {
        Self::reserve_after(0)
    }

    /// Reserve a unique Step serial after the owner's last activation,
    /// placement or execution serial. Use this same value for state writers.
    pub fn reserve_after(floor: u64) -> Result<Self> {
        next_id_after(floor).map(Self)
    }

    pub fn get(&self) -> u64 {
        self.0
    }
}

/// Resource ownership supplied by the binder. Includes every slot, mapping,
/// writer and staging pin a posted Op can use.
pub struct StepDeps<'a, R> {
    pub resources: R,
    /// SYS-coherent token cells in Work order, read only after completion.
    /// A negative cell or an absent row represents no output token.
    pub output: Option<&'a [UnsafeCell<i64>]>,
}

/// Identifies the original adapters of one live execution binding. Keep
/// this value across owner passes, and use a new set when replacing the
/// Space/Context/Channel. Device wrappers may be reconstructed per pass.
pub struct StepDeviceSet(u64);

impl StepDeviceSet {
    pub fn new() -> Result<Self> {
        next_id().map(Self)
    }
}

/// Sealed once over immutable Work and a complete dependency list.
#[must_use]
pub struct PreparedStep<'a, R, const N: usize = { crate::step::ROUND_NODES }> {
    step: Step<'a, N>,
    slot: BindingSlot,
    deps: StepDeps<'a, R>,
}

impl<'a, R, const N: usize> PreparedStep<'a, R, N> {
    /// # Safety
    /// The binder retains the exact initialized operands and outputs in
    /// `deps.resources`, including allocations named by borrowed or raw
    /// node metadata. Those owners must pin their storage independently of
    /// this value's lifetime when ownership is uncertain. `output` may read
    /// only this Step's actual completed readback, in batch order. State writes
    /// must use the same Work and consumed tokens, affect only the reserved
    /// state described by their writer, and fence every required promotion.
    pub unsafe fn new(
        id: StepId,
        slot: BindingSlot,
        nodes: &[Node<'a>],
        batch: &'a [Work],
        deps: StepDeps<'a, R>,
    ) -> Result<Self> {
        if nodes.is_empty() {
            return Err(Error::Invalid);
        }
        Ok(Self {
            step: Step::new(id.0, nodes, batch)?,
            slot,
            deps,
        })
    }

    /// After any peer accepts, cancellation drains the entire declaration.
    /// # Safety
    /// Every node belongs to the same immutable rendezvous. Peers release
    /// one another through the recorded Producer/Release protocol, including
    /// on worker failure. While an accepted Op drains, independent pending
    /// peers may still post, so they must be safe to run after another peer's
    /// failure. The table can run them concurrently, and all nodes write
    /// exclusively to the state this Step owns.
    pub unsafe fn with_declared_rendezvous(mut self) -> Self {
        self.step.require_declared_peers();
        self
    }

    pub(crate) fn matches_plan(&self, id: u64, slot: BindingSlot, batch: &[Work]) -> bool {
        self.step.id() == id && self.slot == slot && core::ptr::eq(self.step.batch(), batch)
    }

    /// Cancel a preparation that has never been accepted. The returned
    /// receipt only proves that its resources were never given to a device.
    pub fn withdraw(mut self) -> WithdrawnStep<'a, R, N> {
        self.step.cancel();
        WithdrawnStep(self)
    }

    /// # Safety
    /// The set names these actual, exclusively held adapters in device-index
    /// order. Their queues contain no unrelated flight. They honor the Device
    /// fence contract including after cancel and error.
    pub unsafe fn launch(
        mut self,
        set: &StepDeviceSet,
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
                    device_set: set.0,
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
pub struct WithdrawnStep<'a, R, const N: usize>(PreparedStep<'a, R, N>);

impl<R, const N: usize> WithdrawnStep<'_, R, N> {
    pub fn proof(&self) -> DrainedProof<'_> {
        match self.0.step.progress(None) {
            StepProgress::Drained(proof) => proof,
            _ => unreachable!("a withdrawn preparation never reached a device"),
        }
    }

    pub fn retire(self) -> R {
        self.0.deps.resources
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
/// accepted storage and the set identity.
#[must_use]
pub struct StepTicket<'a, R, const N: usize = { crate::step::ROUND_NODES }> {
    flight: ManuallyDrop<PreparedStep<'a, R, N>>,
    device_set: u64,
    device_count: usize,
    busy_ns: u64,
}

impl<R, const N: usize> StepTicket<'_, R, N> {
    pub fn id(&self) -> u64 {
        self.flight.step.id()
    }

    pub fn slot(&self) -> BindingSlot {
        self.flight.slot
    }

    /// Sum of the busy time reported by this Step's collected completions.
    pub fn device_busy_ns(&self) -> u64 {
        self.busy_ns
    }

    pub fn cancel(&mut self) {
        if !self.flight.step.is_drained() {
            self.flight.step.cancel();
        }
    }

    /// Progress the model's declared source service while its peers own work.
    /// The sealed declaration already contains every node the Step will post.
    pub(crate) fn service(
        &mut self,
        run: impl FnOnce(&dyn RoundStep) -> Result<usize>,
    ) -> Result<()> {
        let flight = &mut *self.flight;
        if !flight.step.has_declared_peers() || flight.step.is_drained() {
            return Ok(());
        }
        if flight.step.status() == Status::Quarantined || !matches!(run(&flight.step), Ok(0)) {
            flight.step.quarantine();
            return Err(Error::Quarantined);
        }
        Ok(())
    }

    /// # Safety
    /// These are the same underlying adapters, in the same index order,
    /// that accepted the Step. The set has remained exclusive to their
    /// original queues; the caller collects no completions outside this poll.
    pub unsafe fn poll(
        &mut self,
        set: &StepDeviceSet,
        devices: &mut [&mut dyn Device],
    ) -> Result<StepProgress<'_>> {
        if set.0 != self.device_set || devices.len() != self.device_count {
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
        Ok(flight.step.progress(flight.deps.output))
    }

    /// Return the retained owners after collection proves no accepted users
    /// remain. An early attempt returns the same ticket.
    pub fn retire(self) -> core::result::Result<R, Self> {
        if !self.flight.step.is_drained() {
            return Err(self);
        }
        let mut ticket = ManuallyDrop::new(self);
        Ok(unsafe { ManuallyDrop::take(&mut ticket.flight) }
            .deps
            .resources)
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

impl<const N: usize, const B: usize> Step<'_, N, B> {
    fn progress<'s>(&'s self, output: Option<&'s [UnsafeCell<i64>]>) -> StepProgress<'s> {
        match self.status() {
            Status::Complete => StepProgress::Complete(CompletedStep {
                id: self.id(),
                batch: self.batch(),
                output,
                accepted: self.has_posted_work(),
            }),
            status @ (Status::Cancelled | Status::Failed(_)) => {
                StepProgress::Drained(DrainedProof {
                    id: self.id(),
                    batch: self.batch(),
                    status,
                    accepted: self.has_posted_work(),
                })
            }
            _ => StepProgress::Pending,
        }
    }
}

pub enum StepProgress<'a> {
    Pending,
    Complete(CompletedStep<'a>),
    Drained(DrainedProof<'a>),
}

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

    pub fn token(&self, row: usize) -> Option<u32> {
        self.batch.get(row)?;
        let cell = self.output?.get(row)?;
        // Preparation retains these exact cells and their exclusive writers
        // to this proof's fence. A CompletedStep never observes unfinished work.
        u32::try_from(unsafe { core::ptr::read_volatile(cell.get()) }).ok()
    }
}

impl DrainedStep for CompletedStep<'_> {
    fn step_id(&self) -> u64 {
        self.id
    }

    fn batch(&self) -> &[Work] {
        self.batch
    }

    fn is_drained(&self) -> bool {
        true
    }

    fn status(&self) -> Status {
        Status::Complete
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

impl DrainedStep for DrainedProof<'_> {
    fn step_id(&self) -> u64 {
        self.id
    }

    fn batch(&self) -> &[Work] {
        self.batch
    }

    fn is_drained(&self) -> bool {
        true
    }

    fn status(&self) -> Status {
        self.status
    }
}
