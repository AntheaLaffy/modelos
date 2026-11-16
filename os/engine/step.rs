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
use crate::model::runtime::{Binding, Native, ProgramInfo, Round};
use core::mem::MaybeUninit;
use crate::{memory::Move, Error, Handle, Result, Work};
use crate::{ActivationState, ActivationStep, Phase};

/// The largest node count one round may publish: every stage the planner can
/// place, since a graph round's Ops follow its stages one for one.
pub const ROUND_NODES: usize = crate::engine::prompt::MAX_STAGES;

/// A half-open interval of batch rows: `first` plus `count` rows, as a Cpu Op
/// indexes the batch. The sum must not overflow; append rejects it when it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub first: u32,
    pub count: u32,
}
/// One same-Program cross-device dependency, carried by the Op that waits.
/// The private address is the producer flag's actual CPU alias in SYS memory; the consumer runs only
/// after that word reaches `value` with acquire ordering. The producer's side
/// is the existing external acquire packet (`launch::acquire_external_pushbuffer`),
/// so both directions of the rendezvous have one definition. `NONE` is the
/// no-dependency case, and is the only valid one with a zero address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Producer {
    pub(crate) address: u64,
    pub(crate) value: u32,
}
/// The other half of the rendezvous: what a CPU Op publishes when its output
/// is visible. A GPU consumer in the same Program acquires this word with
/// `launch::acquire_external_pushbuffer`, which is why the flag must stay
/// below 2^31 through the fenced window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    pub(crate) address: u64,
    pub(crate) value: u32,
}
impl Release {
    /// Build the publish flag for `value` from the word the Op will store to.
    /// Rejects a zero value, a misaligned or out-of-range address, and a word
    /// already at or past `value`.
    /// # Safety
    /// word is the ACTUAL CPU atomic alias of retained coherent storage, not
    /// its GPU VA. Retain it, its mapping and every cooperating data producer
    /// through drainage of all accepted Ops/Steps, including cancel/failure.
    /// Values stay in 0..2^31 with no reset/reuse through that fenced window.
    /// A Release has exactly one producer; its store publishes completion and
    /// cannot replace the Op's separately collected success/failure result.
    pub unsafe fn after_prepare(word: &core::sync::atomic::AtomicU32, value: u32) -> Result<Self> {
        let flag = Self {
            address: word.as_ptr() as u64,
            value,
        };
        flag.validate()?;
        let current = word.load(core::sync::atomic::Ordering::Acquire);
        if current >= value {
            return Err(Error::Invalid);
        }
        Ok(flag)
    }

    /// The no-publish flag: zero address and value, which `is_none` recognizes
    /// and `validate` accepts.
    pub const NONE: Self = Self {
        address: 0,
        value: 0,
    };
    /// True when this is the zero `NONE` value, the only valid flag with a zero
    /// address.
    pub fn is_none(&self) -> bool {
        self.address == 0 && self.value == 0
    }
    /// Same shape the acquire packet requires: aligned, in SYS memory,
    /// non-zero and below 2^31.
    pub fn validate(&self) -> Result<()> {
        if self.is_none() {
            return Ok(());
        }
        if self.address == 0
            || self.address & 3 != 0
            || self.address >= 1 << 57
            || self.value == 0
            || self.value >= 1 << 31
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
impl Producer {
    /// Build the wait flag for `value` from the word the producer will store
    /// to. Rejects a zero value, a misaligned or out-of-range address, and a
    /// word already at or past 2^31.
    /// # Safety
    /// word is the ACTUAL CPU atomic alias of retained coherent storage, not
    /// its GPU VA. Retain it, its mapping and every cooperating data producer
    /// through drainage of all accepted Ops/Steps, including cancel/failure.
    /// Values stay in 0..2^31 with no reset/reuse through that fenced window.
    /// A Release has exactly one producer; its store publishes completion and
    /// cannot replace the Op's separately collected success/failure result.
    pub unsafe fn after_prepare(word: &core::sync::atomic::AtomicU32, value: u32) -> Result<Self> {
        let flag = Self {
            address: word.as_ptr() as u64,
            value,
        };
        flag.validate()?;
        let current = word.load(core::sync::atomic::Ordering::Acquire);
        if current >= 1 << 31 {
            return Err(Error::Invalid);
        }
        Ok(flag)
    }

    /// The no-dependency flag: zero address and value, which `is_none`
    /// recognizes and `validate` accepts.
    pub const NONE: Self = Self {
        address: 0,
        value: 0,
    };
    /// True when this is the zero `NONE` value, the only valid flag with a zero
    /// address.
    pub fn is_none(&self) -> bool {
        self.address == 0 && self.value == 0
    }
    /// A flag a waiting Op can actually observe: four-byte aligned, below the
    /// SYS-memory limit, and non-zero - the acquire packet's circular GEQ
    /// compares against a consumed value, so zero means "no publish".
    pub fn validate(&self) -> Result<()> {
        if self.is_none() {
            return Ok(());
        }
        if self.address == 0
            || self.address & 3 != 0
            || self.address >= 1 << 57
            || self.value == 0
            || self.value >= 1 << 31
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
/// One network frame: the address the selected device queue reads or writes,
/// and its byte length.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub address: u64,
    pub bytes: u32,
}
/// The owner resolves programs, bindings and memory from current Instance
/// state and leases, never from a fixed Image layout or by this graph engine. Network frames may describe transmit or receive work as
/// defined by the selected device queue.
#[derive(Clone, Copy, Debug)]
pub enum Op<'a> {
    /// A recorded Program segment on a GPU device. The owner resolved
    /// `program` and `bindings` from current Instance state; their targets stay
    /// valid until the Op's fence.
    Gpu {
        program: u64,
        segment: u32,
        bindings: u64,
    },
    /// A kernel call on a CPU device, covering `rows` of the current batch.
    Cpu {
        kernel: u64,
        args: u64,
        rows: Rows,
        /// The GPU producer this CPU Op consumes, in the same recorded
        /// Program: a flag address and the value that means "the producer's
        /// output is visible". `Producer::NONE` means no cross-device
        /// dependency. The worker waits on the word before running, so the
        /// owner polls nothing in between.
        producer: Producer,
        /// The flag this Op publishes after its output is visible, so a GPU
        /// consumer in the same Program can acquire it. Zero means this Op
        /// publishes nothing. `release.value` is what the consumer waits for;
        /// the worker stores exactly that, with release ordering, after
        /// `kernels.run` returns.
        release: Release,
    },
    /// A relocation reserves both placements with ObjectMemory::begin_move;
    /// initialization uses copy_range with both existing object leases held.
    /// Keep the plan/leases through every copy, mapping and TLB fence. Drop
    /// the Step before committing a relocation or returning copy leases.
    Move {
        plan: &'a Move,
    },
    /// Remove one drained object's translations. The mapping device retains
    /// the original pin until PTE publication and its actual MMU fence finish.
    Unmap {object:crate::resources::ObjectId,virtual_address:u64,bytes:u64},
    /// Transmit or receive work, as the selected device queue defines it.
    Network {
        frames: &'a [Frame],
    },
}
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
/// Nonzero owner-issued Step ID, never reused while an old completion can arrive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub step: u64,
    pub op: u16,
}
/// Outcome of a post: `Accepted` owes exactly one completion, `Busy` took
/// nothing and may be retried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Posted {
    Accepted,
    Busy,
}
/// A finished Op, as the owner routes it from the device's ring. The ticket
/// must name a posted Op of this Step on that device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub ticket: Ticket,
    /// Even a failed completion fences this Op and releases device ownership.
    pub result: Result<()>,
    /// Nanoseconds the device reports it was busy with this Op, or 0 when it
    /// reports none. Zero means "unknown", never "idle": a device that has no
    /// clock leaves it 0, and so does one that published no timestamp.
    pub busy_ns: u64,
}
/// All calls return promptly. Busy must accept nothing. A post/poll error can
/// leave ownership uncertain: the owner quarantines the affected Step(s).
/// post copies metadata into its queue; referenced buffers live until fenced.
pub trait Device {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted>;
    fn poll(&mut self) -> Result<Option<Completion>>;
}
/// Lifecycle of a Step. `Ready`, `Running` and `Draining` still own memory and
/// leases; `Complete`, `Cancelled` and `Failed` are drained; `Quarantined`
/// keeps every reservation until device recovery.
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

/// N bounds storage, not the graph or policy. Nodes are copied as the owner
/// discovers work; referenced operands/Move plans remain borrowed until fenced.
/// Empty batches are allowed for activation Steps; empty graphs complete at once.
pub struct Step<'a, const N: usize, const B: usize = 0> {
    id: u64,
    nodes: [Option<Node<'a>>; N],
    count: usize,
    sealed: bool,
    batch: &'a [Work],
    owned_batch: [Work; B],
    owned_count: usize,
    states: [State; N],
    flight: usize,
    done: usize,
    cancelled: bool,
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
            failure: None,
            quarantined: false,
        })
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
    pub(crate) fn drained_node(&self, index: u16) -> Result<Node<'a>> {
        if !self.is_drained() {
            return Err(Error::State);
        }
        if index as usize >= self.count {
            return Err(Error::Stale);
        }
        self.nodes[index as usize].ok_or(Error::Stale)
    }
    /// Append one node and return the index later nodes use as a predecessor.
    /// Requires an open Step with storage left and every `after` entry below
    /// the new index; Cpu row ranges and producer/release flags are validated
    /// here, before any worker can observe them.
    pub fn append(&mut self, node: Node<'a>) -> Result<u16> {
        if self.sealed || self.cancelled || self.failure.is_some() || self.quarantined {
            return Err(Error::State);
        }
        if self.count == N || self.count > u16::MAX as usize {
            return Err(Error::Capacity);
        }
        if node.after.iter().any(|p| *p as usize >= self.count) {
            return Err(Error::Invalid);
        }
        if let Op::Cpu {
            rows,
            producer,
            release,
            ..
        } = node.op
        {
            if rows.first.checked_add(rows.count).is_none() {
                return Err(Error::Invalid);
            }
            // Both halves are validated when the Step is built, so a bad
            // flag can never reach the worker's wait or its publish.
            producer.validate()?;
            release.validate()?;
        }
        let at = self.count;
        self.nodes[at] = Some(node);
        self.count += 1;
        Ok(at as u16)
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
            if self.flight != 0 {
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
    /// Accept no further Ops and post nothing new. Ops already in flight still
    /// complete and must be polled until `is_drained`.
    pub fn cancel(&mut self) {
        self.cancelled = true;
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
        if self.cancelled || self.failure.is_some() {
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
        let i = completion.ticket.op as usize;
        if completion.ticket.step != self.id
            || i >= self.count
            || self.nodes[i].unwrap().device != device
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
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct PlacementRequest{pub ticket:u64,pub resident:bool}
struct Placement{request:PlacementRequest,complete:bool,error:Option<Error>}
/// One Instance's model binding and the Step each round compiles through the
/// native Device. A `Gpu` owns at most one Step at a time.
pub struct Gpu<'a> {
    pub(crate) native: Option<Native<'a>>,
    placement:Option<Placement>,
    pending: Option<Binding<'a>>,
    pub(crate) format: u32,
    pub(crate) mixed: bool,
    pub(crate) gather_ns: u64,
    /// Nanoseconds the device reported it was busy with the last Step that
    /// fenced. 0 means it reported none; the owner reads it into
    /// `policy::Observation::busy_ns` at the fence.
    pub(crate) device_busy_ns: u64,
    pub(crate) bounds: Option<crate::Envelope>,
    pub(crate) identity: Option<crate::Identity>,
    pub(crate) name: [u8; 256],
    pub(crate) image_key: u64,
    task: Option<Step<'a, ROUND_NODES>>,
    serial: u64,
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
            placement:None,
            pending: None,
            format: 0,
            mixed: false,
            gather_ns: 0,
            device_busy_ns: 0,
            bounds: None,
            identity: None,
            name: [0; 256],
            image_key: 0,
            task: None,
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
    /// Hold `binding` for the next `load_model`. Requires an idle `Gpu`.
    pub(crate) fn stage_binding(&mut self, binding: Binding<'a>) -> Result<()> {
        if self.native.is_some() || self.pending.is_some() || self.task.is_some() {
            return Err(Error::State);
        }
        self.pending = Some(binding);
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
    pub fn request_version(&self, work: Work) -> Result<crate::memory::state::Version> {
        self.native.as_ref().ok_or(Error::State)?.version(work)
    }
    /// # Safety
    /// The exact known-input KV prefix was restored into this private span and
    /// all data/MMU/visibility users drained in step. No new state copy occurs.
    pub unsafe fn restore_request_prefix(
        &mut self,
        work: Work,
        version: &crate::memory::state::Version,
        step: &dyn crate::ActivationStep,
    ) -> Result<()> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.native
            .as_ref()
            .ok_or(Error::State)?
            .restore(work, version, step)
    }
    /// Cancel the WHOLE current Step logically; accepted device work still drains.
    pub fn cancel_step(&mut self) -> Result<()> {
        self.task.as_mut().ok_or(Error::State)?.cancel();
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
        self.batch = batch;
        self.capacity = capacity;
    }
    /// Compile and post one round over `work`, copied into the bound storage.
    /// Returns whether the round already completed.
    pub(crate) fn post_gpu(&mut self, phase: Phase, work: &[Work]) -> Result<bool> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        if work.is_empty() || work.len() > self.capacity || self.batch.is_null() {
            return Err(Error::Invalid);
        }
        let native = self.native.as_mut().ok_or(Error::State)?;
        self.serial = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        unsafe {
            core::ptr::copy_nonoverlapping(work.as_ptr(), self.batch, work.len());
        }
        let rows = unsafe { core::slice::from_raw_parts_mut(self.batch, work.len()) };
        native.normalize(rows, self.quantum)?;
        let batch: &'a [Work] = rows;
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
        if filled == 0 || filled > ROUND_NODES {
            return Err(Error::Invalid);
        }
        let nodes: &[Node<'static>] = unsafe {
            core::slice::from_raw_parts(buffer.as_ptr().cast::<Node<'static>>(), filled)
        };
        self.count = batch.len();
        self.task = Some(Step::new(self.serial, nodes, batch)?);
        self.task
            .as_mut()
            .unwrap()
            .post_ready(&mut [native.device_mut()])?;
        Ok(false)
    }
    /// Drain the current Step into `output`. Returns whether it completed; a
    /// quarantined device leaves the `Gpu` unusable until it is released.
    pub(crate) fn poll_gpu(&mut self, output: &mut [u32]) -> Result<bool> {
        if output.len() != self.count {
            return Err(Error::Invalid);
        }
        let native = self.native.as_mut().ok_or(Error::State)?;
        let task = self.task.as_mut().ok_or(Error::State)?;
        task.post_ready(&mut [native.device_mut()])?;
        if !task.is_drained() {
            match native.device_mut().poll() {
                Ok(Some(completion)) => {
                    self.device_busy_ns = completion.busy_ns;
                    task.complete(0, completion)?;
                }
                Ok(None) => return Ok(false),
                Err(_) => {
                    task.quarantine();
                    return Err(Error::Quarantined);
                }
            }
        }
        if !task.is_drained() {
            return Ok(false);
        }
        let publish = task.status() == Status::Complete;
        let result = native.retire(task, output, publish);
        if !native.is_idle() {
            task.quarantine();
            return Err(Error::Quarantined);
        }
        self.task = None;
        result?;
        Ok(true)
    }

    pub(crate) fn post_placement(&mut self,resident:bool)->Result<u64>{
        if self.placement.is_some()||self.task.is_some()||self.pending.is_some(){return Err(Error::State)}
        if resident {
            if self.native.is_some(){return Err(Error::State)}
        }else if self.native.as_ref().is_none_or(|n|!n.is_idle()){return Err(Error::State)}
        let last=self.native.as_ref().map_or(0,|n|n.activation_id());
        let ticket=self.serial.max(last).checked_add(1).ok_or(Error::Capacity)?;
        self.serial=ticket;self.placement=Some(Placement{request:PlacementRequest{ticket,resident},complete:false,error:None});Ok(ticket)
    }
    pub(crate) fn poll_placement(&mut self,ticket:u64)->Result<bool>{
        let p=self.placement.as_ref().ok_or(Error::State)?;
        if p.request.ticket!=ticket{return Err(Error::Stale)}
        if let Some(e)=p.error{return Err(e)}
        if !p.complete{return Ok(false)}
        self.placement=None;Ok(true)
    }
    fn placement_request(&self)->Option<PlacementRequest>{self.placement.as_ref().filter(|p|!p.complete&&p.error.is_none()).map(|p|p.request)}
    fn complete_placement(&mut self,ticket:u64,step:&dyn ActivationStep)->Result<()>{
        let p=self.placement.as_mut().ok_or(Error::State)?;
        if p.request.ticket!=ticket||p.complete||p.error.is_some()||step.activation_id()<ticket
            ||!step.activation_batch_empty()||step.activation_state()!=ActivationState::Complete{return Err(Error::State)}
        self.serial=self.serial.max(step.activation_id());p.complete=true;Ok(())
    }
    fn detach_model(&mut self)->Result<crate::gpu::channel::Channel<'a>>{
        if self.task.is_some(){return Err(Error::State)}
        let native=self.native.take().ok_or(Error::State)?;
        match native.detach(){Ok(channel)=>{self.mixed=false;Ok(channel)},Err((error,native))=>{self.native=Some(native);Err(error)}}
    }
    /// Drop the binding and any model. Requires an idle `Gpu` with no Step.
    pub(crate) fn release_model(&mut self) -> Result<()> {
        if self.task.is_some() || self.native.as_ref().is_some_and(|n| !n.is_idle()) {
            return Err(Error::State);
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
    pub fn placement_request(&self)->Option<PlacementRequest>{self.engine.placement_request()}
    /// Detach only after the original park request and all Request/output work
    /// drained. Refusal leaves the same model runtime and backing retained.
    pub fn detach_placement_channel(&mut self,ticket:u64)->Result<crate::gpu::channel::Channel<'a>>{
        if self.state()!=crate::InstanceState::Parking||self.accounting().live!=0||self.step_in_flight()
            ||self.placement_ticket()!=Some(ticket)||self.engine.placement_request()!=Some(PlacementRequest{ticket,resident:false}){return Err(Error::State)}
        self.engine.detach_model()
    }
    /// Finish a park only with the Image owner's final real retirement Step.
    pub(crate) fn complete_model_park(&mut self,ticket:u64,step:&dyn ActivationStep)->Result<()>{
        if self.state()!=crate::InstanceState::Parking||self.engine.native.is_some()||self.placement_ticket()!=Some(ticket){return Err(Error::State)}
        self.engine.complete_placement(ticket,step)?;
        if !self.poll_placement()?{return Err(Error::State)}
        self.placement_weights(0,0)?;Ok(())
    }
    pub(crate) fn fail_model_placement(&mut self,error:Error){
        if let Some(p)=self.engine.placement.as_mut(){p.error=Some(error);}
        let _=self.poll_placement();
    }
    /// Bind a newly rebuilt Image to this SAME retained Instance. The original
    /// completed resource Step must match its returned runtime binding.
    pub(crate) fn bind_model_reactivation(&mut self,binding:Binding<'a>,step:&dyn ActivationStep,ticket:u64)
        ->core::result::Result<(),(Error,Binding<'a>)>{
        if self.state()!=crate::InstanceState::Restoring||self.placement_ticket()!=Some(ticket)
            ||self.engine.placement_request()!=Some(PlacementRequest{ticket,resident:true})
            ||!self.engine.can_bind_model()||self.step_in_flight()||step.activation_id()!=binding.activation_id()
            ||step.activation_id()<ticket||!step.activation_batch_empty()||step.activation_state()!=ActivationState::Complete{return Err((Error::State,binding))}
        let activation_id=binding.activation_id();
        let native=match binding.load(self.image()){Ok(n)=>n,Err(pair)=>return Err(pair)};
        if let Err(error)=self.engine.complete_placement(ticket,step){return Err((error,native.into_binding(activation_id)))}
        self.engine.mixed=native.mixed();self.engine.native=Some(native);
        if let Err(error)=self.poll_placement(){
            let native=self.engine.native.take().unwrap();return Err((error,native.into_binding(activation_id)))
        }
        let bounds=self.image().bounds();
        if let Err(error)=self.placement_weights(bounds.weights_host,bounds.weights_device){
            let native=self.engine.native.take().unwrap();return Err((error,native.into_binding(activation_id)))
        }Ok(())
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
