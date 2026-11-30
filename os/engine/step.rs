// SPDX-License-Identifier: MIT
//! Owner-built per-round graphs over the current Request batch. No allocation.
//! Routing, placement, chunking and device roles are run-time decisions.
//!
//! The owner polls each device, routes completions by Ticket, then calls
//! post_ready on its live Steps. Model-object leases and the device table must
//! stay pinned until is_drained; cancellation drains accepted Ops, not buffers.
//! An open Step can grow after a routing completion; seal it when this round
//! has no further work to discover. Neither graphs nor placement belong to an
//! immutable Image. Only the bounded storage capacity N is chosen at build time.
use crate::engine::policy::batch::{
    prepare_known, PassDemand, PassLimit, Planner, PlannerEpoch, ReadySnapshot, SpecCosts, TokenBudget,
};
use crate::model::{
    program::{
        BoundProgram, LaunchOutcome, PreparedProgramStep, SlotLease, StepId, StepTicket,
        WithdrawnStep, PROGRAM_NODES,
    },
    runtime::{Binding, Native, ProgramInfo, Round, RoundStage},
};
pub use crate::resources::{
    Completion, Device, Frame, Op, Posted, Producer, Release, Rows, Status, Ticket,
};
use crate::{ActivationState, ActivationStep, Phase};
use crate::{Error, Handle, Result, Work};
use alloc::vec::Vec;
use core::mem::MaybeUninit;

/// Node descriptor storage for a round. An open round can reuse fully
/// fenced prefixes; its cumulative ticket indices remain distinct.
pub const ROUND_NODES: usize = 514;

/// One graph node: the device that runs `op` plus the earlier node indices in
/// this Step that must complete first. Every `after` entry must be below the
/// node's own index.
#[derive(Clone, Copy, Debug)]
pub struct Node<'a> {
    pub device: usize,
    pub op: Op<'a>,
    /// Predecessors are earlier owner-issued node indices in this round.
    pub after: &'a [u16],
}
impl Node<'_> {
    fn validate(self, index: usize) -> Result<()> {
        if self.after.iter().any(|p| *p as usize >= index) {
            return Err(Error::Invalid);
        }
        if let Op::Cpu {
            rows,
            producer,
            release,
            ..
        } = self.op
        {
            if rows.first.checked_add(rows.count).is_none() {
                return Err(Error::Invalid);
            }
            // Both halves are validated when the Step is built, so a bad
            // flag can never reach the worker's wait or its publish.
            producer.validate()?;
            release.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Pending,
    Posted,
    Complete,
    Failed,
}

/// N bounds storage, not the graph or policy. Nodes are copied as the owner
/// discovers work; referenced operands/Move plans remain borrowed until fenced.
/// Empty batches are allowed for activation Steps; empty graphs complete at once.
pub struct Step<'a, const N: usize, const B: usize = 0> {
    id: u64,
    nodes: [Option<Node<'a>>; N],
    /// Global ticket index of slot zero, after a successful prefix retires.
    first: usize,
    count: usize,
    sealed: bool,
    batch: &'a [Work],
    owned_batch: [Work; B],
    owned_count: usize,
    states: [State; N],
    flight: usize,
    done: usize,
    cancelled: bool,
    declared_peers: bool,
    failure: Option<Error>,
    quarantined: bool,
}
impl<'a, const N: usize, const B: usize> Step<'a, N, B> {
    /// Start a routing-dependent round. Poll/post the initial Ops, append
    /// work discovered from their results, then seal once this round is known.
    pub fn open(id: u64, batch: &'a [Work]) -> Result<Self> {
        if id == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            id,
            nodes: [None; N],
            first: 0,
            count: 0,
            sealed: false,
            batch,
            owned_batch: [Work {
                handle: Handle {
                    slot: 0,
                    generation: 0,
                },
                request: 0,
                position: 0,
                token: 0,
                count: 0,
            }; B],
            owned_count: 0,
            states: [State::Pending; N],
            flight: 0,
            done: 0,
            cancelled: false,
            declared_peers: false,
            failure: None,
            quarantined: false,
        })
    }
    /// `open` on the heap, field by field, for a Step too large for a stack
    /// frame: an Image's activation carries every load as one node.
    pub fn open_boxed(id: u64, batch: &'a [Work]) -> Result<alloc::boxed::Box<Self>> {
        if id == 0 {
            return Err(Error::Invalid);
        }
        let mut slot = alloc::boxed::Box::<Self>::new_uninit();
        let p = slot.as_mut_ptr();
        // Every field is written once below before `assume_init`; the two
        // arrays element by element, so no frame ever holds them whole.
        unsafe {
            let nodes = core::ptr::addr_of_mut!((*p).nodes).cast::<Option<Node<'a>>>();
            let states = core::ptr::addr_of_mut!((*p).states).cast::<State>();
            for i in 0..N {
                nodes.add(i).write(None);
                states.add(i).write(State::Pending);
            }
            let owned = core::ptr::addr_of_mut!((*p).owned_batch).cast::<Work>();
            for i in 0..B {
                owned.add(i).write(Work {
                    handle: Handle {
                        slot: 0,
                        generation: 0,
                    },
                    request: 0,
                    position: 0,
                    token: 0,
                    count: 0,
                });
            }
            core::ptr::addr_of_mut!((*p).id).write(id);
            core::ptr::addr_of_mut!((*p).first).write(0);
            core::ptr::addr_of_mut!((*p).count).write(0);
            core::ptr::addr_of_mut!((*p).sealed).write(false);
            core::ptr::addr_of_mut!((*p).batch).write(batch);
            core::ptr::addr_of_mut!((*p).owned_count).write(0);
            core::ptr::addr_of_mut!((*p).flight).write(0);
            core::ptr::addr_of_mut!((*p).done).write(0);
            core::ptr::addr_of_mut!((*p).cancelled).write(false);
            core::ptr::addr_of_mut!((*p).declared_peers).write(false);
            core::ptr::addr_of_mut!((*p).failure).write(None);
            core::ptr::addr_of_mut!((*p).quarantined).write(false);
            Ok(slot.assume_init())
        }
    }
    /// Seed a complete per-round graph generated by the caller. This copies
    /// nodes, never takes ownership of an immutable Image graph.
    pub fn new(id: u64, nodes: &[Node<'a>], batch: &'a [Work]) -> Result<Self> {
        let mut step = Self::open(id, batch)?;
        for node in nodes {
            step.append(*node)?;
        }
        step.seal()?;
        Ok(step)
    }
    /// Copy this round's Work descriptors into the Step's own bounded storage.
    /// They stay independent of the caller's admission buffer and survive
    /// moving the Step. This copies metadata only: object leases referenced by
    /// Ops remain the owner's responsibility through the completion fences.
    /// B is metadata capacity, independent of the number of graph nodes N.
    pub fn new_owned(id: u64, nodes: &[Node<'a>], batch: &[Work]) -> Result<Self> {
        if batch.len() > B {
            return Err(Error::Capacity);
        }
        let mut step = Self::new(id, nodes, &[])?;
        step.owned_batch[..batch.len()].copy_from_slice(batch);
        step.owned_count = batch.len();
        Ok(step)
    }
    /// Borrow the same immutable Work for owner-side fenced state publication.
    pub fn batch(&self) -> &[Work] {
        if self.owned_count == 0 {
            self.batch
        } else {
            &self.owned_batch[..self.owned_count]
        }
    }
    /// An exact admitted node after the WHOLE Step drained. A cancelled or
    /// failed node may never have executed; success is checked by the consumer.
    /// Inspection never replaces actual Device completion or visibility proof.
    /// A descriptor reclaimed by an open-round continuation returns Stale.
    pub(crate) fn drained_node(&self, index: u16) -> Result<Node<'a>> {
        if !self.is_drained() {
            return Err(Error::State);
        }
        let i = (index as usize)
            .checked_sub(self.first)
            .ok_or(Error::Stale)?;
        if i >= self.count {
            return Err(Error::Stale);
        }
        self.nodes[i].ok_or(Error::Stale)
    }
    /// One node once its own Op fenced, while the rest of the Step may still
    /// run: the owner finishes what that Op wrote before the Step drains.
    /// A node pending or in flight is refused. Reclaimed descriptors are Stale.
    pub(crate) fn completed_node(&self, index: u16) -> Result<Node<'a>> {
        let i = (index as usize)
            .checked_sub(self.first)
            .ok_or(Error::Stale)?;
        if i >= self.count || !matches!(self.states[i], State::Complete | State::Failed) {
            return Err(Error::State);
        }
        self.nodes[i].ok_or(Error::Stale)
    }
    /// Append one node and return the index later nodes use as a predecessor.
    /// Requires an open Step with storage left and every `after` entry below
    /// the new index; Cpu row ranges and producer/release flags are validated
    /// here, before any worker can observe them.
    pub fn append(&mut self, node: Node<'a>) -> Result<u16> {
        if self.sealed || self.cancelled || self.failure.is_some() || self.quarantined {
            return Err(Error::State);
        }
        if self.count == N || self.first + self.count > u16::MAX as usize {
            return Err(Error::Capacity);
        }
        node.validate(self.first + self.count)?;
        let at = self.count;
        self.nodes[at] = Some(node);
        self.count += 1;
        Ok((self.first + at) as u16)
    }
    /// Close the graph to further `append`, after which the Step can finish
    /// once every posted Op completes. Fails if cancelled, failed or
    /// quarantined.
    pub fn seal(&mut self) -> Result<()> {
        if self.cancelled || self.failure.is_some() || self.quarantined {
            return Err(Error::State);
        }
        self.sealed = true;
        Ok(())
    }
    /// Append new work while retaining every accepted reader's descriptors.
    /// Only a fully fenced prefix can surrender its descriptor storage.
    fn append_nodes(&mut self, nodes: &[Node<'a>]) -> Result<()> {
        if nodes.is_empty() {
            return Ok(());
        }
        let first_new = self.first + self.count;
        let reclaim = nodes.len() > N - self.count;
        if nodes.len() > N
            || first_new + nodes.len() - 1 > usize::from(u16::MAX)
            || reclaim && self.done != self.count
        {
            return Err(Error::Capacity);
        }
        if self.sealed || self.cancelled || self.failure.is_some() || self.quarantined {
            return Err(Error::State);
        }
        for (index, node) in nodes.iter().enumerate() {
            node.validate(first_new + index)?;
        }
        if reclaim {
            self.nodes[..self.count].fill(None);
            self.states[..self.count].fill(State::Pending);
            self.first = first_new;
            self.count = 0;
            self.done = 0;
        }
        for &node in nodes {
            self.nodes[self.count] = Some(node);
            self.count += 1;
        }
        Ok(())
    }
    /// Owner I/O service may append independent work after its actual source
    /// ticket completes. Full live prefixes expose no recording capacity.
    fn service_round(
        &mut self,
        service: impl FnOnce(
            &dyn crate::model::runtime::RoundStep,
            &mut [Node<'static>],
        ) -> Result<usize>,
    ) -> Result<()> {
        let mut nodes = [Node {
            device: 0,
            op: Op::Gpu {
                program: 0,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        }; N];
        let capacity =
            if self.sealed || self.cancelled || self.failure.is_some() || self.quarantined {
                0
            } else if self.done == self.count {
                N
            } else {
                N - self.count
            };
        let count = service(self, &mut nodes[..capacity])?;
        if count > capacity {
            return Err(Error::Capacity);
        }
        self.append_nodes(&nodes[..count])
    }
    /// Ask the model for more work only at a successful frontier of an open
    /// Step. Failed/cancelled Steps drain their existing readers without
    /// building another Program. The callback has no device-posting role.
    fn continue_round(
        &mut self,
        next: impl FnOnce(u64, usize, &mut [Node<'static>]) -> Result<RoundStage>,
    ) -> Result<()> {
        if self.sealed || self.done != self.count || self.status() != Status::Ready {
            return Ok(());
        }
        let mut nodes = [Node {
            device: 0,
            op: Op::Gpu {
                program: 0,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        }; N];
        let result = (|| {
            let stage = next(self.id, self.first + self.count, &mut nodes)?;
            if stage.nodes > N {
                return Err(Error::Capacity);
            }
            self.append_nodes(&nodes[..stage.nodes])?;
            if stage.sealed {
                self.seal()?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            // Every prior Op already fenced. Newly discovered nodes have
            // not posted; fail this same Step and let the runtime abort it.
            self.failure = Some(error);
        }
        result
    }
    /// The owner-issued Step ID this graph was opened with; every ticket of
    /// this round carries it.
    pub fn id(&self) -> u64 {
        self.id
    }
    /// True once no Op can still complete - status `Complete`, `Cancelled` or
    /// `Failed`. Only then may the owner release the Step's buffers and leases.
    pub fn is_drained(&self) -> bool {
        matches!(
            self.status(),
            Status::Complete | Status::Cancelled | Status::Failed(_)
        )
    }
    /// Current lifecycle state. A cancelled or failed Step reports `Draining`
    /// while Ops are in flight, and `Quarantined` takes precedence over all.
    pub fn status(&self) -> Status {
        if self.quarantined {
            Status::Quarantined
        } else if self.cancelled || self.failure.is_some() {
            let incomplete_cancel = self.declared_peers
                && self.has_posted_work()
                && self.failure.is_none()
                && self.done < self.count;
            if self.flight != 0 || incomplete_cancel {
                Status::Draining
            } else if let Some(error) = self.failure {
                Status::Failed(error)
            } else {
                Status::Cancelled
            }
        } else if self.sealed && self.done == self.count {
            Status::Complete
        } else if self.flight != 0 {
            Status::Running
        } else {
            Status::Ready
        }
    }
    /// The device error that failed this Step, if any. `post_ready` reports
    /// only that the Step is now quarantined; its caller needs the class the
    /// device actually returned to localize a fault.
    pub fn failure(&self) -> Option<Error> {
        self.failure
    }
    /// Cancel the result and drain accepted Ops. A declared rendezvous
    /// continues its peer protocol until no accepted Op can still use it.
    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    pub(crate) fn bind_declared_peers(&mut self, recorded_workers: bool) {
        debug_assert!(self.sealed);
        self.declared_peers = recorded_workers
            || self.nodes[..self.count].iter().flatten().any(|node| {
                matches!(
                    node.op,
                    Op::Cpu { producer, release, .. } if !producer.is_none() || !release.is_none()
                )
            });
    }

    pub(crate) fn has_posted_work(&self) -> bool {
        self.flight != 0 || self.done != 0 || self.first != 0
    }
    /// A device poll error has no completion fence. Keep reservations until
    /// device recovery outside this graph proves ownership has ended.
    pub fn quarantine(&mut self) {
        self.quarantined = true;
    }
    /// Post every pending node whose predecessors have all completed, and
    /// return how many devices accepted. `Busy` nodes stay pending; a post
    /// error fails and quarantines the Step because that Op's ownership is
    /// uncertain.
    pub fn post_ready(&mut self, devices: &mut [&mut dyn Device]) -> Result<usize> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if (self.cancelled && (!self.declared_peers || !self.has_posted_work()))
            || (self.failure.is_some() && (!self.declared_peers || self.flight == 0))
        {
            return Ok(0);
        }
        if self.nodes[..self.count]
            .iter()
            .flatten()
            .any(|n| n.device >= devices.len())
        {
            return Err(Error::Invalid);
        }
        let mut posted = 0;
        for (i, node) in self.nodes[..self.count].iter().flatten().enumerate() {
            if self.states[i] != State::Pending
                || node.after.iter().any(|p| {
                    (*p as usize) >= self.first
                        && self.states[*p as usize - self.first] != State::Complete
                })
            {
                continue;
            }
            let ticket = Ticket {
                step: self.id,
                op: (self.first + i) as u16,
            };
            match devices[node.device].post(ticket, &node.op, self.batch()) {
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
        let i = (completion.ticket.op as usize)
            .checked_sub(self.first)
            .ok_or(Error::Stale)?;
        if completion.ticket.step != self.id
            || i >= self.count
            || self.nodes[i].unwrap().device != device
            || self.states[i] != State::Posted
        {
            return Err(Error::Stale);
        }
        self.flight -= 1;
        self.done += 1;
        self.states[i] = match completion.result {
            Ok(()) => State::Complete,
            Err(error) => {
                self.failure = Some(error);
                State::Failed
            }
        };
        Ok(())
    }
}

impl<const N: usize, const B: usize> crate::model::runtime::RoundStep for Step<'_, N, B> {
    fn step_id(&self) -> u64 {
        self.id()
    }
    fn status(&self) -> Status {
        self.status()
    }
    fn node_range(&self) -> core::ops::Range<usize> {
        self.first..self.first + self.count
    }
    fn completed_node(&self, index: u16) -> Result<Node<'_>> {
        Step::completed_node(self, index)
    }
}

impl<const N: usize, const B: usize> crate::ActivationStep for Step<'_, N, B> {
    fn activation_id(&self) -> u64 {
        self.id
    }
    fn activation_batch_empty(&self) -> bool {
        self.batch().is_empty()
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

/// A placement request in the existing Instance, progressed by its Image owner.
/// This is not a completion: only original disk/GPU/MMU Steps can finish it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacementRequest {
    pub ticket: u64,
    pub resident: bool,
}
struct Placement {
    request: PlacementRequest,
    complete: bool,
    error: Option<Error>,
}

/// A round owns the GPU task slot from preparation through drainage.
enum ActiveStep<'a> {
    Incremental(Step<'a, ROUND_NODES>),
    Program(ProgramRound<'a>),
}

#[cfg(test)]
impl<'a> ActiveStep<'a> {
    fn incremental(&self) -> &Step<'a, ROUND_NODES> {
        match self {
            Self::Incremental(step) => step,
            Self::Program(_) => panic!("expected an incremental Step"),
        }
    }
}

enum ProgramPhase<'a> {
    Prepared(PreparedProgramStep<'a>),
    Withdrawn(
        WithdrawnStep<'a, (BoundProgram<'a, 'a, 'a>, ()), PROGRAM_NODES>,
        Option<Error>,
    ),
    Flight(StepTicket<'a, (BoundProgram<'a, 'a, 'a>, ()), PROGRAM_NODES>),
}

struct ProgramRound<'a> {
    phase: Option<ProgramPhase<'a>>,
}

impl<'a> ProgramRound<'a> {
    fn cancel(&mut self) {
        match self.phase.as_mut() {
            Some(ProgramPhase::Prepared(_)) => {
                let Some(ProgramPhase::Prepared(step)) = self.phase.take() else {
                    unreachable!("matched the preparation")
                };
                self.phase = Some(ProgramPhase::Withdrawn(step.withdraw(), None));
            }
            Some(ProgramPhase::Flight(ticket)) => ticket.cancel(),
            _ => {}
        }
    }

    /// The one native GPU adapter stays owned by the same Runtime until this
    /// Program drains, even if a host-side post or collection errors.
    fn launch(&mut self, devices: &mut [&mut dyn Device]) -> Result<()> {
        let Some(ProgramPhase::Prepared(step)) = self.phase.take() else {
            unreachable!("only the prepared Program is launched")
        };
        let (phase, result) = match unsafe { step.launch(devices) } {
            LaunchOutcome::Busy(step) => (ProgramPhase::Prepared(step), Ok(())),
            LaunchOutcome::Rejected(error, step) => (
                ProgramPhase::Withdrawn(step.withdraw(), Some(error)),
                Ok(()),
            ),
            LaunchOutcome::Accepted(ticket) => (ProgramPhase::Flight(ticket), Ok(())),
            LaunchOutcome::Quarantined(ticket) => {
                (ProgramPhase::Flight(ticket), Err(Error::Quarantined))
            }
        };
        self.phase = Some(phase);
        result
    }

    fn poll(
        &mut self,
        native: &mut Native<'a>,
        copy_pool: Option<&'a crate::gpu::copy::Pool<'a>>,
        copy_loan: &mut Option<crate::gpu::copy::Loan<'a>>,
        output: &mut [u32],
        busy_ns: &mut u64,
    ) -> Result<bool> {
        if matches!(self.phase, Some(ProgramPhase::Prepared(_))) {
            with_program_devices(native, copy_pool, copy_loan, |devices| self.launch(devices))?;
        }
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        let mut fenced = None;
        let (retired, rejection) = match self.phase.as_mut().ok_or(Error::State)? {
            ProgramPhase::Prepared(_) => return Ok(false),
            ProgramPhase::Withdrawn(step, reason) => {
                (native.retire(Err(step.proof()), output), *reason)
            }
            ProgramPhase::Flight(ticket) => {
                let Some(proof) = with_program_devices(native, copy_pool, copy_loan, |devices| {
                    // The same Runtime owns this device table until retirement.
                    unsafe { ticket.poll(devices) }
                })?
                else {
                    return Ok(false);
                };
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    fenced = proof.as_ref().ok().map(|done| {
                        let request = match done.batch() {
                            [work] => Some(*work),
                            _ => None,
                        };
                        (done.id(), request)
                    });
                }
                let retired = native.retire(proof, output);
                *busy_ns = ticket.device_busy_ns();
                (retired, None)
            }
        };
        if !native.is_idle() {
            return Err(Error::Quarantined);
        }
        // A model can report a request error after aborting its writes and
        // clearing its submission. At idle it no longer needs the storage.
        match self.phase.take().ok_or(Error::State)? {
            ProgramPhase::Withdrawn(step, _) => drop(step.retire()),
            ProgramPhase::Flight(ticket) => match ticket.retire() {
                Ok(owners) => drop(owners),
                Err(ticket) => {
                    self.phase = Some(ProgramPhase::Flight(ticket));
                    return Err(Error::Quarantined);
                }
            },
            ProgramPhase::Prepared(_) => unreachable!("only drained Programs retire"),
        }
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        if let (Some((serial, request)), Ok(())) = (fenced, &retired) {
            use crate::log::{fields, put, put_hex, ring};
            // One successful compute fence per Program. Single-Request
            // payloads retain the same identity used by Request retirement.
            let mut line = [0u8; 224];
            let mut at = put(&mut line, 0, b"ROLE_ENGINE_PROGRAM fenced serial=");
            at = put_hex(&mut line, at, serial);
            at = put(&mut line, at, b" compute_submissions=1");
            at = match request {
                Some(work) => {
                    at + fields(
                        &mut line[at..],
                        b" request=",
                        &[
                            (b"", u64::from(work.request)),
                            (b" handle=", u64::from(work.handle.slot)),
                            (b" generation=", u64::from(work.handle.generation)),
                            (b" position=", u64::from(work.position)),
                            (b" count=", u64::from(work.count)),
                        ],
                    )
                }
                None => put(&mut line, at, b"\n"),
            };
            ring::record(&line[..at]);
        }
        rejection.map_or_else(|| retired.map(|()| true), Err)
    }
}

fn with_program_devices<'a, R>(
    native: &mut Native<'a>,
    copy_pool: Option<&'a crate::gpu::copy::Pool<'a>>,
    copy_loan: &mut Option<crate::gpu::copy::Loan<'a>>,
    run: impl FnOnce(&mut [&mut dyn Device]) -> R,
) -> R {
    let (gpu, cpu) = native.devices_mut();
    let mut gpu = unsafe { crate::gpu::copy::Device::new(gpu, copy_pool, copy_loan) };
    match cpu {
        Some(cpu) => run(&mut [&mut gpu, cpu]),
        None => run(&mut [&mut gpu]),
    }
}

/// One Instance's model binding and the Step each round compiles through the
/// native Device. A `Gpu` owns at most one Step at a time.
pub struct Gpu<'a> {
    pub(crate) native: Option<Native<'a>>,
    copy_pool: Option<&'a crate::gpu::copy::Pool<'a>>,
    pub(crate) copy_loan: Option<crate::gpu::copy::Loan<'a>>,
    pub(crate) prefix: crate::memory::tier::Store,
    placement: Option<Placement>,
    /// The table the Instance's policy wrote last; the owner reads its
    /// `prefill` bit when it picks each Step's prompt round.
    pub(crate) table: crate::engine::policy::Placement,
    pending: Option<Binding<'a>>,
    /// The channel `unload` detached from this model, held for the rebuild a
    /// later `load` performs over the same retained Image stages. A park hands
    /// its channel to the Image owner the same way; an unload had nowhere to
    /// put it and dropped it with the model, so the rebuild found
    /// `self.channel` empty (`code=3 phase=body`).
    pub(crate) released: Option<crate::gpu::channel::Channel<'a>>,
    /// Whether this Image publishes a KV prefix; a graph Image keeps a running
    /// bank per slot and restores none, so its Steps are not serialized for one.
    pub(crate) publishes_prefix: bool,
    pub(crate) mixed: bool,
    /// Nanoseconds the devices reported they were busy with the last Step
    /// that fenced: the sum of every node's own report, whichever device ran
    /// it. 0 means none reported any; the owner reads it into
    /// `policy::Observation::busy_ns` at the fence.
    pub(crate) device_busy_ns: u64,
    pub(crate) bounds: Option<crate::Envelope>,
    pub(crate) identity: Option<crate::Identity>,
    pub(crate) name: [u8; 256],
    pub(crate) image_key: u64,
    task: Option<ActiveStep<'a>>,
    pub(crate) program_demands: Vec<PassDemand>,
    pub(crate) program_limits: Vec<PassLimit>,
    program_planner: Option<Planner>,
    planned_slot: Option<SlotLease<'a, 'a>>,
    pub(crate) serial: u64,
    count: usize,
    pub(crate) quantum: u32,
    batch: *mut Work,
    capacity: usize,
}
impl<'a> Gpu<'a> {
    /// An unbound `Gpu`: no model, no pending binding, no Step.
    pub const fn new() -> Self {
        Self {
            native: None,
            copy_pool: None,
            copy_loan: None,
            prefix: crate::memory::tier::Store::new(),
            placement: None,
            table: crate::engine::policy::Placement {
                lru: false,
                pcie_num: None,
                pcie_auto: None,
                prefill: false,
                tail_skip: 0,
                ram_keep: 0,
            },
            pending: None,
            released: None,
            publishes_prefix: true,
            mixed: false,
            device_busy_ns: 0,
            bounds: None,
            identity: None,
            name: [0; 256],
            image_key: 0,
            task: None,
            program_demands: Vec::new(),
            program_limits: Vec::new(),
            program_planner: None,
            planned_slot: None,
            serial: 0,
            count: 0,
            quantum: 0,
            batch: core::ptr::null_mut(),
            capacity: 0,
        }
    }
    /// A `Gpu` holding `binding` until `load_model` takes it.
    pub fn with_binding(binding: impl Into<Binding<'a>>) -> Self {
        let mut gpu = Self::new();
        gpu.pending = Some(binding.into());
        gpu
    }
    /// Bind the one owner's original copy contexts before this Instance posts
    /// work. Repeating the SAME binding leaves accepted work untouched.
    /// # Safety
    /// Pool and native Device address the same private Space and are driven
    /// by the same serialized owner. Pool/channel backing outlives the Instance.
    pub unsafe fn bind_copy_pool(&mut self, pool: &'a crate::gpu::copy::Pool<'a>) -> Result<()> {
        if let Some(old) = self.copy_pool {
            return if core::ptr::eq(old, pool) {
                Ok(())
            } else {
                Err(Error::State)
            };
        }
        if self.task.is_some() || self.copy_loan.is_some() {
            return Err(Error::State);
        }
        self.copy_pool = Some(pool);
        Ok(())
    }
    /// Take the pending binding, if any, and check it against `image`.
    pub(crate) fn load_model(&mut self, image: &crate::Image) -> Result<()> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        if let Some(binding) = self.pending.take() {
            match binding.load(image) {
                Ok(native) => {
                    self.mixed = native.mixed();
                    self.native = Some(native);
                }
                Err((error, binding)) => {
                    self.pending = Some(binding);
                    return Err(error);
                }
            }
        }
        if let Some(native) = self.native.as_ref() {
            if !native.is_idle() {
                return Err(Error::State);
            }
            native.validate_image(image)?;
        }
        Ok(())
    }
    /// The token ids `work` carries, as the bound model recorded them.
    pub fn owned_prompt(&self, work: Work) -> Result<&[u32]> {
        self.native.as_ref().ok_or(Error::State)?.prompt(work)
    }
    /// Whether this `Gpu` can take a binding: no model, binding or Step held.
    pub(crate) fn can_bind_model(&self) -> bool {
        self.native.is_none() && self.pending.is_none() && self.task.is_none()
    }
    /// Whether a model is bound, so rounds may be queued.
    pub fn is_native(&self) -> bool {
        self.native.is_some()
    }
    /// # Safety
    /// See model::runtime::Runtime::queue: every target is the actual initialized
    /// current-round input, with all producers/mappings retained through drain.
    pub unsafe fn queue_round(&mut self, round: Round<'_, 'a>) -> Result<()> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.native.as_mut().ok_or(Error::State)?.queue(round)
    }
    /// A private metadata observation, not a checkpoint or copied KV lease.
    pub fn request_version(&self, work: Work) -> Result<crate::memory::Version> {
        self.native.as_ref().ok_or(Error::State)?.version(work)
    }
    /// What keeps this Instance's prefix Store from settling, as bits: 1 a
    /// Step it still holds (`service_prefix` polls nothing while one is), 2 a
    /// pending transfer, 4 readers still draining, 8 a disk move or detach.
    pub(crate) fn prefix_wait(&self) -> u64 {
        let (pending, draining, disk) = self.prefix.wait_state();
        u64::from(self.task.is_some())
            | u64::from(pending) << 1
            | u64::from(draining != 0) << 2
            | u64::from(disk) << 3
    }
    /// Image lends its original Space/mappings after binding and through park.
    /// # Safety
    /// One owner serializes all Image/model/Store users and retains every
    /// mapping and frame until its exact accepted copy/unmap users drain.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn service_prefix(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        live: &'static [&'static crate::gpu::page_tables::Mapping],
        owner: crate::memory::ObjectId,
        retired: bool,
        copy: &mut crate::memory::tier::CopyEngine,
    ) -> Result<bool> {
        if let Some(identity) = self.identity {
            if !retired {
                self.prefix.enable(owner, self.image_key, identity)?;
            }
        }
        if self.task.is_some() {
            return Ok(false);
        }
        self.prefix.poll(
            space,
            self.native.as_mut(),
            live,
            &mut self.serial,
            retired,
            copy,
        )
    }
    /// A failed owner's Store gives back the copy engine it holds lent once
    /// its accepted Move fences; nothing else of the Store moves.
    /// # Safety
    /// The same owner pass and GPU Space as `service_prefix`.
    #[cfg(feature = "kernel")]
    pub(crate) unsafe fn return_prefix_copy(
        &mut self,
        copy: &mut crate::memory::tier::CopyEngine,
    ) -> bool {
        self.prefix.return_copy(copy)
    }
    /// Query the bound model's state codec while no execution Step owns it.
    /// The returned layout grants no snapshot, transfer fence or cache hit.
    pub fn request_checkpoint_layout(
        &self,
        work: Work,
        copy: crate::model::StateCopy,
    ) -> Result<Option<crate::model::CheckpointLayout>> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.native
            .as_ref()
            .ok_or(Error::State)?
            .checkpoint_layout(work, copy)
    }
    /// Fill caller-charged schema/ranges. The owning Flight keeps this Request
    /// and the same Mapping/Version frozen through all later transfer fences.
    pub fn encode_request_checkpoint(
        &self,
        work: Work,
        copy: crate::model::StateCopy,
        schema: &mut [u8],
        regions: &mut [crate::memory::Region],
    ) -> Result<crate::model::CheckpointLayout> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.native
            .as_ref()
            .ok_or(Error::State)?
            .checkpoint(work, copy, schema, regions)
    }
    /// # Safety
    /// The exact known-input KV prefix was restored into this private span and
    /// all data/MMU/visibility users drained in step. No new state copy occurs.
    pub unsafe fn restore_request_prefix(
        &mut self,
        work: Work,
        version: &crate::memory::Version,
        done: &crate::model::program::CompletedStep<'_>,
    ) -> Result<()> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.native
            .as_ref()
            .ok_or(Error::State)?
            .restore(work, version, done)
    }
    /// Cancel the WHOLE current Step logically; accepted device work still drains.
    pub fn cancel_step(&mut self) -> Result<()> {
        match self.task.as_mut().ok_or(Error::State)? {
            ActiveStep::Incremental(step) => step.cancel(),
            ActiveStep::Program(step) => step.cancel(),
        }
        Ok(())
    }
    /// The program the bound model currently holds.
    pub fn current_program(&self) -> Option<ProgramInfo> {
        self.native.as_ref().and_then(|n| n.info())
    }
    /// The bound model's program descriptors, when it has loaded one.
    pub fn descriptor_bytes(&self) -> Option<&[u8]> {
        self.native.as_ref().and_then(|n| n.descriptors())
    }
    /// The original owner-charged immutable Work copy; retained through Step or
    /// recovery. No borrow of the caller's reusable scheduler batch survives.
    pub(crate) unsafe fn bind_batch_storage(&mut self, batch: *mut Work, capacity: usize) {
        debug_assert!(self.task.is_none());
        self.planned_slot = None;
        self.batch = batch;
        self.capacity = capacity;
    }
    /// The Flight must advance by the rows the model actually keeps. Some
    /// models defer a prompt's final input to their sampled window. Use the
    /// existing charged Work storage, before any Step accepts its readers.
    pub(crate) fn normalized_quantum(&self, work: &[Work], mut quantum: u32) -> Result<u32> {
        let Some(native) = self.native.as_ref() else {
            return Ok(quantum);
        };
        if self.task.is_some() || self.batch.is_null() || work.len() > self.capacity {
            return Err(Error::State);
        }
        let rows = unsafe {
            core::ptr::copy_nonoverlapping(work.as_ptr(), self.batch, work.len());
            core::slice::from_raw_parts_mut(self.batch, work.len())
        };
        native.normalize(rows, quantum)?;
        let requested = quantum;
        for (original, normalized) in work.iter().zip(rows.iter()) {
            if original.position < original.count {
                // A short prompt consumes only its own remaining tail. It
                // does not lower the other Requests' budget. Only a model
                // deferral beyond that ordinary limit must cap the Flight.
                let expected = requested.min(original.count - original.position);
                if normalized.count < expected {
                    quantum = quantum.min(normalized.count);
                }
            }
        }
        if quantum == 0 {
            return Err(Error::Invalid);
        }
        Ok(quantum)
    }
    /// Retain capacity for every charged Request and every declared pass.
    /// Resizing for the same or a smaller shape reuses the existing storage.
    pub(crate) fn resize_program_facts(&mut self, passes: usize) -> Result<()> {
        let demands = self.capacity.checked_mul(passes).ok_or(Error::Capacity)?;
        if self.program_demands.len() == demands && self.program_limits.len() == passes {
            return Ok(());
        }
        self.program_demands
            .try_reserve_exact(demands.saturating_sub(self.program_demands.len()))
            .map_err(|_| Error::Capacity)?;
        self.program_limits
            .try_reserve_exact(passes.saturating_sub(self.program_limits.len()))
            .map_err(|_| Error::Capacity)?;
        self.program_demands.resize(demands, PassDemand::default());
        self.program_limits.resize(passes, PassLimit::default());
        Ok(())
    }

    /// Freeze one planned batch in the Instance's reusable storage and hold
    /// its actual slot while the scheduler obtains the committed inputs.
    pub(crate) fn plan_program_batch(
        &mut self,
        ready: &ReadySnapshot<'_>,
        budget: TokenBudget<'_>,
        costs: &SpecCosts,
    ) -> Result<()> {
        if self.planned_slot.is_some() || self.placement.is_some() {
            return Err(Error::State);
        }
        let native = self.native.as_ref().ok_or(Error::State)?;
        let slots = native.program_slots().ok_or(Error::State)?;
        if native.activation_id() != ready.epoch.activation_generation {
            return Err(Error::Stale);
        }
        let slot = slots.reserve()?.ok_or(Error::State)?;
        let entries = self.capacity;
        let passes = entries
            .checked_mul(budget.passes.len())
            .ok_or(Error::Capacity)?;
        if self.program_planner.as_ref().is_none_or(|planner| {
            let (old_entries, old_passes) = planner.capacity();
            old_entries < entries || old_passes < passes
        }) {
            self.program_planner = Some(Planner::new(entries, passes)?);
        }
        let planner = self.program_planner.as_mut().ok_or(Error::State)?;
        let intent = planner.plan_next(ready, budget, costs)?;
        if intent.entries.is_empty() {
            return Err(Error::State);
        }
        self.planned_slot = Some(slot);
        Ok(())
    }

    /// Bind the frozen plan against the current activation and policy epoch.
    pub(crate) fn post_planned_gpu(
        &mut self,
        phase: Phase,
        work: &[Work],
        epoch: PlannerEpoch,
    ) -> Result<bool> {
        self.post_gpu_inner(phase, work, Some(epoch))
    }

    /// Compile and post one round over `work`, copied into the bound storage.
    /// Returns whether the round already completed.
    pub(crate) fn post_gpu(&mut self, phase: Phase, work: &[Work]) -> Result<bool> {
        self.post_gpu_inner(phase, work, None)
    }

    fn post_gpu_inner(
        &mut self,
        phase: Phase,
        work: &[Work],
        epoch: Option<PlannerEpoch>,
    ) -> Result<bool> {
        if self.task.is_some() {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 96];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_BUSY serial=");
                at = put_hex(&mut line, at, self.serial);
                at = put(&mut line, at, b" task=1\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            return Err(Error::State);
        }
        // Once an idle owner tries this plan, every early failure must give
        // back its unposted slot. An outstanding Step can still defer it.
        let reserved = match epoch {
            Some(epoch) => Some((epoch, self.planned_slot.take().ok_or(Error::State)?)),
            None if self.planned_slot.is_none() => None,
            None => return Err(Error::State),
        };
        if work.is_empty() || work.len() > self.capacity || self.batch.is_null() {
            return Err(Error::Invalid);
        }
        let native = match self.native.as_mut() {
            Some(native) => native,
            None => {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    use crate::log::{put, put_hex};
                    let mut line = [0u8; 96];
                    let mut at = put(&mut line, 0, b"ROLE_ENGINE_NONATIVE serial=");
                    at = put_hex(&mut line, at, self.serial);
                    at = put(&mut line, at, b"\n");
                    unsafe { crate::log::write_bytes(&line[..at]) };
                }
                return Err(Error::State);
            }
        };
        let previous_serial = self.serial;
        self.serial = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        let plan = match reserved {
            Some((epoch, slot)) => {
                let planner = self.program_planner.as_ref().ok_or(Error::State)?;
                let pending = prepare_known(planner.intent()?, slot.identity())?;
                let intent = pending.intent();
                if !pending.is_current(epoch, slot.identity())
                    || intent.entries.len() != work.len()
                    || intent.entries.iter().zip(work).any(|(entry, work)| {
                        entry.request.slot != work.handle.slot
                            || entry.request.generation != work.handle.generation
                            || entry.request.request != work.request
                            || entry.committed_version.position != u64::from(work.position)
                    })
                {
                    return Err(Error::Stale);
                }
                native.plan_round(intent.round);
                Some((pending, slot))
            }
            None => None,
        };
        unsafe {
            core::ptr::copy_nonoverlapping(work.as_ptr(), self.batch, work.len());
        }
        let rows = unsafe { core::slice::from_raw_parts_mut(self.batch, work.len()) };
        native.normalize(rows, self.quantum)?;
        let batch: &'a [Work] = rows;
        if let Some((pending, slot)) = plan {
            if pending
                .intent()
                .entries
                .iter()
                .zip(batch)
                .any(|(entry, work)| entry.useful_tokens != work.count)
            {
                return Err(Error::Stale);
            }
            let planned_slot = slot.identity();
            let id = StepId::reserve_after(previous_serial)?;
            let serial = id.get();
            let step = native.prepare_program_step(phase, batch, id, (pending, slot))?;
            self.serial = serial;
            self.count = batch.len();
            self.device_busy_ns = 0;
            if !step.matches_plan(serial, planned_slot, batch) {
                self.task = Some(ActiveStep::Program(ProgramRound {
                    phase: Some(ProgramPhase::Withdrawn(step.withdraw(), Some(Error::Stale))),
                }));
                return Ok(false);
            }
            let mut round = ProgramRound {
                phase: Some(ProgramPhase::Prepared(step)),
            };
            let result =
                with_program_devices(native, self.copy_pool, &mut self.copy_loan, |devices| {
                    round.launch(devices)
                });
            self.task = Some(ActiveStep::Program(round));
            return result.map(|_| false);
        }
        // A native round fills one node; a graph round fills every Op its
        // stages emit. The buffer is at the model-visible bound, and only
        // the filled prefix is read.
        let mut buffer: [MaybeUninit<Node<'static>>; ROUND_NODES] =
            [const { MaybeUninit::uninit() }; ROUND_NODES];
        let filled = {
            // Safety: `prepare` writes initialized Nodes into the prefix and
            // reports how many; only that prefix is read below.
            let nodes: &mut [Node<'static>] = unsafe {
                core::slice::from_raw_parts_mut(
                    buffer.as_mut_ptr().cast::<Node<'static>>(),
                    ROUND_NODES,
                )
            };
            native.prepare(phase, batch, self.serial, nodes)?
        };
        // A model can answer already verified output without device work.
        // The ordinary empty Step still owns this batch through retirement.
        if filled > ROUND_NODES {
            return Err(Error::Invalid);
        }
        let nodes: &[Node<'static>] =
            unsafe { core::slice::from_raw_parts(buffer.as_ptr().cast::<Node<'static>>(), filled) };
        self.count = batch.len();
        // This Step's occupancy, not the previous one's: every node that
        // completes below adds its own device's report.
        self.device_busy_ns = 0;
        let mut task = Step::open(self.serial, batch)?;
        for node in nodes {
            task.append(*node)?;
        }
        if !native.round_open() {
            task.seal()?;
        }
        let active = self.task.insert(ActiveStep::Incremental(task));
        let ActiveStep::Incremental(task) = active else {
            unreachable!("stored the incremental Step")
        };
        match native.devices_mut() {
            (gpu, Some(cpu)) => {
                let mut gpu = unsafe {
                    crate::gpu::copy::Device::new(gpu, self.copy_pool, &mut self.copy_loan)
                };
                if let Err(error) = task.post_ready(&mut [&mut gpu, cpu]) {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    {
                        use crate::log::{put, put_hex};
                        let mut line = [0u8; 96];
                        let mut at = put(&mut line, 0, b"ROLE_ENGINE_POST_READY code=");
                        at = put_hex(&mut line, at, error as u64);
                        at = put(&mut line, at, b"\n");
                        unsafe { crate::log::write_bytes(&line[..at]) };
                    }
                    return Err(error);
                }
            }
            (gpu, None) => {
                let mut gpu = unsafe {
                    crate::gpu::copy::Device::new(gpu, self.copy_pool, &mut self.copy_loan)
                };
                if let Err(error) = task.post_ready(&mut [&mut gpu]) {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    {
                        use crate::log::{put, put_hex};
                        let mut line = [0u8; 96];
                        let mut at = put(&mut line, 0, b"ROLE_ENGINE_POST_READY code=");
                        at = put_hex(&mut line, at, error as u64);
                        at = put(&mut line, at, b"\n");
                        unsafe { crate::log::write_bytes(&line[..at]) };
                    }
                    return Err(error);
                }
            }
        };
        Ok(false)
    }
    /// Drain the current Step into `output`. Returns whether it completed; a
    /// quarantined device leaves the `Gpu` unusable until it is released.
    pub(crate) fn poll_gpu(&mut self, output: &mut [u32]) -> Result<bool> {
        if output.len() != self.count {
            return Err(Error::Invalid);
        }
        let native = match self.native.as_mut() {
            Some(native) => native,
            None => {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    use crate::log::{put, put_hex};
                    let mut line = [0u8; 96];
                    let mut at = put(&mut line, 0, b"ROLE_ENGINE_NONATIVE_POLL serial=");
                    at = put_hex(&mut line, at, self.serial);
                    at = put(&mut line, at, b"\n");
                    unsafe { crate::log::write_bytes(&line[..at]) };
                }
                return Err(Error::State);
            }
        };
        let task = match self.task.as_mut() {
            Some(ActiveStep::Incremental(task)) => task,
            Some(ActiveStep::Program(round)) => {
                let result = round.poll(
                    native,
                    self.copy_pool,
                    &mut self.copy_loan,
                    output,
                    &mut self.device_busy_ns,
                );
                if round.phase.is_none() {
                    self.task = None;
                }
                return result;
            }
            None => {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    use crate::log::{put, put_hex};
                    let mut line = [0u8; 96];
                    let mut at = put(&mut line, 0, b"ROLE_ENGINE_NOTASK serial=");
                    at = put_hex(&mut line, at, self.serial);
                    at = put(&mut line, at, b"\n");
                    unsafe { crate::log::write_bytes(&line[..at]) };
                }
                return Err(Error::State);
            }
        };
        // Owner-pass work the round depends on, before its devices.
        if let Err(_error) = task.service_round(|step, nodes| native.service(step, nodes)) {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 96];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_SERVICE code=");
                at = put_hex(&mut line, at, _error as u64);
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            task.quarantine();
            return Err(Error::Quarantined);
        }
        // The GPU is device 0 and a CPU ring, when the runtime has one, is
        // device 1: the indices its round's nodes name.
        let (gpu, mut cpu) = native.devices_mut();
        let mut gpu =
            unsafe { crate::gpu::copy::Device::new(gpu, self.copy_pool, &mut self.copy_loan) };
        match cpu.as_mut() {
            Some(cpu) => task.post_ready(&mut [&mut gpu, &mut **cpu])?,
            None => task.post_ready(&mut [&mut gpu])?,
        };
        if !task.is_drained() {
            match gpu.poll() {
                Ok(Some(completion)) => {
                    self.device_busy_ns = self.device_busy_ns.saturating_add(completion.busy_ns);
                    if let Err(error) = task.complete(0, completion) {
                        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                        {
                            use crate::log::{put, put_hex};
                            let mut line = [0u8; 96];
                            let mut at = put(&mut line, 0, b"ROLE_ENGINE_TASK_COMPLETE code=");
                            at = put_hex(&mut line, at, error as u64);
                            at = put(&mut line, at, b"\n");
                            unsafe { crate::log::write_bytes(&line[..at]) };
                        }
                        return Err(error);
                    }
                }
                Ok(None) => {}
                Err(_error) => {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    {
                        use crate::log::{put, put_hex};
                        let mut line = [0u8; 96];
                        let mut at = put(&mut line, 0, b"ROLE_ENGINE_GPU_POLL code=");
                        at = put_hex(&mut line, at, _error as u64);
                        at = put(&mut line, at, b"\n");
                        unsafe { crate::log::write_bytes(&line[..at]) };
                    }
                    task.quarantine();
                    return Err(Error::Quarantined);
                }
            }
            if let Some(cpu) = cpu.as_mut() {
                match cpu.poll() {
                    Ok(Some(completion)) => {
                        // The CPU ring's occupancy is the Step's too: reading
                        // only device 0 leaves a CPU-only round reporting a
                        // zero, which a policy reads as "the device was idle".
                        self.device_busy_ns =
                            self.device_busy_ns.saturating_add(completion.busy_ns);
                        if let Err(error) = task.complete(1, completion) {
                            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                            {
                                use crate::log::{put, put_hex};
                                let mut line = [0u8; 96];
                                let mut at = put(&mut line, 0, b"ROLE_ENGINE_CPU_COMPLETE code=");
                                at = put_hex(&mut line, at, error as u64);
                                at = put(&mut line, at, b"\n");
                                unsafe { crate::log::write_bytes(&line[..at]) };
                            }
                            return Err(error);
                        }
                    }
                    Ok(None) => {}
                    Err(_error) => {
                        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                        {
                            use crate::log::{put, put_hex};
                            let mut line = [0u8; 96];
                            let mut at = put(&mut line, 0, b"ROLE_ENGINE_CPU_POLL code=");
                            at = put_hex(&mut line, at, _error as u64);
                            at = put(&mut line, at, b"\n");
                            unsafe { crate::log::write_bytes(&line[..at]) };
                        }
                        task.quarantine();
                        return Err(Error::Quarantined);
                    }
                }
            }
        }
        // A route fence finishes its current nodes, not the round. The
        // runtime builds the next part after devices have returned the exact
        // completions, and the next owner pass posts those new nodes.
        let continued = task.continue_round(|serial, completed, nodes| {
            native.continue_round(serial, completed, nodes)
        });
        // The Instance owns the exact original task and immutable batch.
        let Some(proof) = (unsafe { task.retirement() }) else {
            return Ok(false);
        };
        let result = native.retire(proof, output).and(continued);
        if !native.is_idle() {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 96];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_NOT_IDLE code=");
                at = put_hex(&mut line, at, result.err().map_or(0, |e| e as u64));
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            task.quarantine();
            return Err(Error::Quarantined);
        }
        self.task = None;
        result?;
        Ok(true)
    }

    pub(crate) fn post_placement(&mut self, resident: bool) -> Result<u64> {
        if self.placement.is_some() || self.task.is_some() || self.pending.is_some() {
            return Err(Error::State);
        }
        if resident {
            if self.native.is_some() {
                return Err(Error::State);
            }
        } else if self.native.as_ref().is_none_or(|n| !n.is_idle()) {
            return Err(Error::State);
        }
        let last = self.native.as_ref().map_or(0, |n| n.activation_id());
        let ticket = self
            .serial
            .max(last)
            .checked_add(1)
            .ok_or(Error::Capacity)?;
        self.serial = ticket;
        self.placement = Some(Placement {
            request: PlacementRequest { ticket, resident },
            complete: false,
            error: None,
        });
        Ok(ticket)
    }
    pub(crate) fn poll_placement(&mut self, ticket: u64) -> Result<bool> {
        let p = self.placement.as_ref().ok_or(Error::State)?;
        if p.request.ticket != ticket {
            return Err(Error::Stale);
        }
        if let Some(e) = p.error {
            return Err(e);
        }
        if !p.complete {
            return Ok(false);
        }
        self.placement = None;
        Ok(true)
    }
    fn placement_request(&self) -> Option<PlacementRequest> {
        self.placement
            .as_ref()
            .filter(|p| !p.complete && p.error.is_none())
            .map(|p| p.request)
    }
    fn complete_placement(&mut self, ticket: u64, step: &dyn ActivationStep) -> Result<()> {
        let p = self.placement.as_mut().ok_or(Error::State)?;
        if p.request.ticket != ticket
            || p.complete
            || p.error.is_some()
            || step.activation_id() < ticket
            || !step.activation_batch_empty()
            || step.activation_state() != ActivationState::Complete
        {
            return Err(Error::State);
        }
        self.serial = self.serial.max(step.activation_id());
        p.complete = true;
        Ok(())
    }
    fn detach_model(&mut self) -> Result<crate::gpu::channel::Channel<'a>> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.planned_slot = None;
        let native = self.native.take().ok_or(Error::State)?;
        match native.detach() {
            Ok(channel) => {
                self.mixed = false;
                Ok(channel)
            }
            Err((error, native)) => {
                self.native = Some(native);
                Err(error)
            }
        }
    }
    /// Drop the binding and any model, keeping the model's channel for the
    /// rebuild a later `load` performs over the same retained Image stages.
    /// Requires an idle `Gpu` with no Step. A park hands its channel to the
    /// Image owner through `detach_placement_channel`; an unload had no such
    /// hand-back and dropped the channel with the model, so its rebuild found
    /// no channel to hand `Upload::new` (`code=3 phase=body` in
    /// `bench-activation-modelos-qwen-1795077432369153012`).
    pub(crate) fn release_model(&mut self) -> Result<()> {
        if self.task.is_some() || self.native.as_ref().is_some_and(|n| !n.is_idle()) {
            return Err(Error::State);
        }
        // A refusal leaves the channel inside the model's own runtime, where
        // the next `load` finds it again; the Image owner then reports the
        // rebuild's own `State` rather than this pass guessing.
        if self.native.is_some() {
            if let Ok(channel) = self.detach_model() {
                self.released = Some(channel);
            }
        }
        self.native = None;
        self.pending = None;
        self.mixed = false;
        Ok(())
    }
}
impl Default for Gpu<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// Serialized owner data port over the existing Instance and native compiler.
impl<'a> crate::Instance<crate::engine::ModelGpu<'a>> {
    /// The same Instance's requested park/restore, without publishing completion.
    pub fn placement_request(&self) -> Option<PlacementRequest> {
        self.engine.placement_request()
    }
    /// Detach only after the original park request and all Request/output work
    /// drained. Refusal leaves the same model runtime and backing retained.
    pub fn detach_placement_channel(
        &mut self,
        ticket: u64,
    ) -> Result<crate::gpu::channel::Channel<'a>> {
        if self.state() != crate::InstanceState::Parking
            || self.holds_requests()
            || self.placement_ticket() != Some(ticket)
            || self.engine.placement_request()
                != Some(PlacementRequest {
                    ticket,
                    resident: false,
                })
        {
            return Err(Error::State);
        }
        self.engine.detach_model()
    }
    /// Finish a park only with the Image owner's final real retirement Step.
    pub(crate) fn complete_model_park(
        &mut self,
        ticket: u64,
        step: &dyn ActivationStep,
    ) -> Result<()> {
        if self.state() != crate::InstanceState::Parking
            || self.engine.native.is_some()
            || self.placement_ticket() != Some(ticket)
        {
            return Err(Error::State);
        }
        self.engine.complete_placement(ticket, step)?;
        if !self.poll_placement()? {
            return Err(Error::State);
        }
        self.placement_weights(0, 0)?;
        Ok(())
    }
    pub(crate) fn fail_model_placement(&mut self, error: Error) {
        if let Some(p) = self.engine.placement.as_mut() {
            p.error = Some(error);
        }
        let _ = self.poll_placement();
    }
    /// A wake the RAM budget refused before the activation pipeline took it
    /// (`Retained::refuse_wake`): the engine forgets the resident placement
    /// `ticket` and the Instance is `Retained` again (`withdraw_restore`),
    /// not `Failed`, so a later request wakes it.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn refuse_wake(&mut self, ticket: u64) -> Result<()> {
        if self.engine.placement_request()
            != Some(PlacementRequest {
                ticket,
                resident: true,
            })
        {
            return Err(Error::State);
        }
        self.withdraw_restore(ticket)?;
        self.engine.placement = None;
        Ok(())
    }
    /// Bind a newly rebuilt Image to this SAME retained Instance. The original
    /// completed resource Step must match its returned runtime binding.
    pub(crate) fn bind_model_reactivation(
        &mut self,
        binding: Binding<'a>,
        step: &dyn ActivationStep,
        ticket: u64,
    ) -> core::result::Result<(), (Error, Binding<'a>)> {
        if self.state() != crate::InstanceState::Restoring
            || self.placement_ticket() != Some(ticket)
            || self.engine.placement_request()
                != Some(PlacementRequest {
                    ticket,
                    resident: true,
                })
            || !self.engine.can_bind_model()
            || self.step_in_flight()
            || step.activation_id() != binding.activation_id()
            || step.activation_id() < ticket
            || !step.activation_batch_empty()
            || step.activation_state() != ActivationState::Complete
        {
            return Err((Error::State, binding));
        }
        let activation_id = binding.activation_id();
        let native = match binding.load(self.image()) {
            Ok(n) => n,
            Err(pair) => return Err(pair),
        };
        if let Err(error) = self.engine.complete_placement(ticket, step) {
            return Err((error, native.into_binding(activation_id)));
        }
        self.engine.mixed = native.mixed();
        self.engine.native = Some(native);
        // The bound model reads its Instance's policy table from the first Step.
        let table = self.restart_placement();
        crate::engine::objects::Engine::set_placement(&mut self.engine, table);
        if let Err(error) = self.poll_placement() {
            let native = self.engine.native.take().unwrap();
            return Err((error, native.into_binding(activation_id)));
        }
        let bounds = self.image().bounds();
        if let Err(error) = self.placement_weights(bounds.weights_host, bounds.weights_device) {
            let native = self.engine.native.take().unwrap();
            return Err((error, native.into_binding(activation_id)));
        }
        Ok(())
    }

    /// Deliver actual fenced model resources to THIS registered Image Instance.
    /// Readiness follows the exact same activation Step used to admit Binding;
    /// parsing/registering metadata alone cannot reach this boundary. Failure
    /// returns the original resource owner so its recovery remains reachable.
    pub fn bind_model_activation(
        &mut self,
        binding: impl Into<Binding<'a>>,
        step: &dyn ActivationStep,
    ) -> core::result::Result<(), (Error, Binding<'a>)> {
        let binding = binding.into();
        if self.state() != crate::InstanceState::Activating
            || self.step_in_flight()
            || !self.engine.can_bind_model()
            || step.activation_id() != binding.activation_id()
            || !step.activation_batch_empty()
            || step.activation_state() != ActivationState::Complete
        {
            return Err((Error::State, binding));
        }
        let activation_id = binding.activation_id();
        let native = match binding.load(self.image()) {
            Ok(native) => native,
            Err(pair) => return Err(pair),
        };
        if let Err(error) = self.complete_activation(step) {
            // Binding::load creates a fresh Device and no current Program;
            // it has submitted no Op and is safe to return without a fence.
            return Err((error, native.into_binding(activation_id)));
        }
        self.engine.mixed = native.mixed();
        self.engine.native = Some(native);
        // A bound model installs its policy's table before its first Step
        // (design: "Policies produce tables ... the mechanism only reads
        // it"); a control request replaces it between Steps (`set_policy`).
        let table = self.restart_placement();
        crate::engine::objects::Engine::set_placement(&mut self.engine, table);
        Ok(())
    }

    /// Queue original model arguments for the next scheduler-selected Step.
    /// The adapter compares exact normalized Work before publishing a Program.
    /// # Safety
    /// Same initialized operands and retain-through-drain contract as
    /// ModelGpu::queue_round. This is called by the one owner between Steps.
    pub unsafe fn queue_model_round(&mut self, round: Round<'_, 'a>) -> Result<()> {
        if self.step_in_flight() {
            return Err(Error::State);
        }
        self.engine.queue_round(round)
    }
}

#[cfg(test)]
#[path = "step_tests.rs"]
mod tests;
