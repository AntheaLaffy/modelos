// SPDX-License-Identifier: MIT
//! Value boundary for the serving batch planner.
//!
//! R0 keeps both existing policy decisions intact: admission is still
//! `policy::plan`, while a physical Step is still `policy::step_plan`.  The
//! wrappers here name which decision a caller asks for, so later planners do
//! not confuse an output-token allowance with a device-row shape.

use super::{Placement, Plan, Queue, Request, Shape, StepPlan, StepRound};
use crate::{
    memory::state::{CommittedInputs, Version},
    model::program::BindingSlot,
    Error, Handle, Result,
};
use alloc::vec::Vec;

/// Stable identity of one admitted Request in the planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct RequestKey {
    pub session: u64,
    pub request: u32,
    pub slot: u32,
    pub generation: u32,
}

/// Generations whose facts one plan was derived from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PlannerEpoch {
    pub instance: u64,
    pub instance_generation: u64,
    pub activation_generation: u64,
    pub resource_grant: u64,
    pub requirements_generation: u64,
    pub budget_generation: u64,
    pub policy_epoch: u64,
}

#[cfg(feature = "kernel")]
impl PlannerEpoch {
    /// Freeze the identities of the actual C7 grant that covers this shape.
    /// This reads values only; the activation owner remains the sole owner of
    /// reservation, retry and release.
    pub fn from_ready_facts(
        facts: &crate::image::activation::resources::ReadyFacts,
        requirements: &crate::image::activation::resources::Requirements,
        policy_epoch: u64,
    ) -> Result<Self> {
        if !facts.covers_requirements(requirements) {
            return Err(Error::Stale);
        }
        let grant = facts.grant.ok_or(Error::Stale)?;
        Ok(Self {
            instance: facts.instance,
            instance_generation: facts.instance_generation,
            activation_generation: facts.activation_generation,
            resource_grant: grant.identity,
            requirements_generation: grant.plan.requirements.get(),
            budget_generation: grant.plan.budget_generation,
            policy_epoch,
        })
    }
}

/// The kind of useful work one ready Request carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ReadyPhase {
    #[default]
    Prefill,
    Decode,
}

/// Planner-visible Request facts. Every position and Version is committed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ReadyRequest {
    pub key: RequestKey,
    pub phase: ReadyPhase,
    pub position: u32,
    pub known_inputs: u32,
    pub remaining_prompt: u32,
    pub remaining_output: u32,
    pub first_deadline: u64,
    pub token_interval: u64,
    /// Useful progress of the exact next action whose pass costs are listed.
    pub ready_tokens: u32,
    /// Most proposals this action's existing verifier can consume.
    pub max_proposals: u8,
    /// Exact state Version from the retained Request lease.
    pub committed_version: Version,
}

/// Exact cost of one ready action in one model pass.
///
/// C8 supplies these values from the selected shape. C4 never infers model
/// geometry from a useful-token count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PassDemand {
    pub request: RequestKey,
    pub pass: u16,
    pub target_rows: u32,
    pub target_query_work: u64,
    pub proposal_rows: u32,
    pub proposal_query_work: u64,
}

/// One outstanding Step. `S` is the execution component's binding-slot type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightFact<S> {
    pub step: u64,
    pub slot: S,
    pub instance_generation: u64,
    pub writer_version: u64,
}

/// One Instance's immutable planner input for an owner pass.
///
/// `A` is C7's `ReadyFacts`; `S` is C3's `BindingSlot`. Keeping both values
/// generic lets their owners define their proof without a second copy here.
#[derive(Clone, Copy, Debug)]
pub struct ReadySnapshot<'a, A, S> {
    pub admission: &'a A,
    pub epoch: PlannerEpoch,
    pub ready_requests: &'a [ReadyRequest],
    /// Per-pass costs for the ready actions above.
    pub pass_demands: &'a [PassDemand],
    pub in_flight: &'a [InFlightFact<S>],
}

impl<A, S> ReadySnapshot<'_, A, S> {
    /// Whether a later seal still observes the generations this snapshot did.
    pub fn is_current(&self, current: PlannerEpoch) -> bool {
        self.epoch == current
    }
}

#[cfg(feature = "kernel")]
impl<'a, S> ReadySnapshot<'a, crate::image::activation::resources::ReadyFacts, S> {
    /// Build a planner view only from an exact, activation-owned resource
    /// grant. No allocation or activation state transition happens here.
    pub fn from_ready_facts(
        admission: &'a crate::image::activation::resources::ReadyFacts,
        requirements: &crate::image::activation::resources::Requirements,
        policy_epoch: u64,
        ready_requests: &'a [ReadyRequest],
        pass_demands: &'a [PassDemand],
        in_flight: &'a [InFlightFact<S>],
    ) -> Result<Self> {
        Ok(Self {
            admission,
            epoch: PlannerEpoch::from_ready_facts(admission, requirements, policy_epoch)?,
            ready_requests,
            pass_demands,
            in_flight,
        })
    }

    /// Recheck the exact grant and budget generation before sealing this
    /// snapshot. A new activation or policy plan makes the view stale.
    pub fn remains_ready(
        &self,
        current: &crate::image::activation::resources::ReadyFacts,
        requirements: &crate::image::activation::resources::Requirements,
        policy_epoch: u64,
    ) -> bool {
        PlannerEpoch::from_ready_facts(current, requirements, policy_epoch)
            .is_ok_and(|epoch| self.epoch == epoch)
    }
}

/// One pass's independent physical limits.
///
/// Useful token progress is intentionally not stored here: physical rows and
/// attention query work are different capacities, particularly for prompt
/// waves and speculative verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PassLimit {
    pub pass: u16,
    pub physical_rows: u32,
    pub query_work: u64,
    pub per_request_rows: u32,
    pub proposal_rows: u32,
}

/// The independent limits handed to one planner turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBudget<'a> {
    /// Existing model round whose exact pass costs C8 supplied.
    pub round: StepRound,
    /// Logical progress the turn may make.
    pub useful_tokens: u64,
    /// Per-pass kernel/table limits. These do not add into useful tokens.
    pub passes: &'a [PassLimit],
    /// The model's existing prompt-wave bound.
    pub prefill_quantum: u32,
    /// The model's existing shared-round capacity.
    pub batch_slots: u32,
}

/// Measurements used by the speculative adviser. Zero is unknown, not free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SpecCosts {
    pub target_ns_per_row: u64,
    pub draft_ns_per_row: u64,
    pub verify_ns_per_query: u64,
    pub accept_rate_ppm: u32,
}

impl SpecCosts {
    /// Whether one accepted proposal is cheaper than one target row under the
    /// same measured cost model.  Zero is unknown, never free.
    pub(super) fn profitable(&self) -> bool {
        if self.target_ns_per_row == 0
            || self.draft_ns_per_row == 0
            || self.verify_ns_per_query == 0
            || self.accept_rate_ppm == 0
            || self.accept_rate_ppm > 1_000_000
        {
            return false;
        }
        let gain = u128::from(self.target_ns_per_row) * u128::from(self.accept_rate_ppm);
        let spend =
            (u128::from(self.draft_ns_per_row) + u128::from(self.verify_ns_per_query)) * 1_000_000;
        spend < gain
    }
}

/// One selected Request in a batch intent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PlanEntry {
    pub request: RequestKey,
    /// Exact committed state observed when this action became ready.
    pub committed_version: Version,
    pub useful_tokens: u32,
    pub proposals: u8,
}

/// Rows and query work charged to one pass for one selected Request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PassAllocation {
    pub request: RequestKey,
    pub pass: u16,
    pub target_rows: u32,
    pub proposal_rows: u32,
    pub target_query_work: u64,
    pub proposal_query_work: u64,
}

/// An immutable view of a planner result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchIntent<'a> {
    pub epoch: PlannerEpoch,
    pub round: StepRound,
    pub entries: &'a [PlanEntry],
    pub passes: &'a [PassAllocation],
    pub useful_tokens: u64,
    pub physical_rows: u64,
    pub query_work: u64,
    pub proposals: u64,
}

/// A batch whose exact rows are frozen for one charged binding-slot identity.
///
/// This value owns no writer, Mapping or device preparation.  It only keeps
/// the immutable planner view alive until C5 proves the committed inputs and
/// C3 turns the matching unique slot lease into a PreparedStep.
#[must_use]
pub struct PendingStep<'a> {
    intent: BatchIntent<'a>,
    slot: BindingSlot,
}

impl<'a> PendingStep<'a> {
    pub fn intent(&self) -> BatchIntent<'a> {
        self.intent
    }

    pub fn slot(&self) -> BindingSlot {
        self.slot
    }

    /// A later seal must still observe both identities.  This check grants no
    /// state or launch ownership by itself.
    pub fn is_current(&self, epoch: PlannerEpoch, slot: BindingSlot) -> bool {
        self.intent.epoch == epoch && self.slot == slot
    }
}

/// A pending batch whose actual C5 inputs still match the facts C4 planned.
///
/// This borrows the proof through the later C3 bind. It owns no writer,
/// Program, device submission or completion and therefore cannot replace a
/// C3 `PreparedStep`.
#[must_use]
pub struct SealedBatch<'p, 's, 'i> {
    pending: PendingStep<'p>,
    inputs: &'s CommittedInputs<'i>,
}

impl<'p, 's, 'i> SealedBatch<'p, 's, 'i> {
    pub fn intent(&self) -> BatchIntent<'p> {
        self.pending.intent()
    }

    pub fn slot(&self) -> BindingSlot {
        self.pending.slot()
    }

    pub fn inputs(&self) -> &'s CommittedInputs<'i> {
        self.inputs
    }
}

/// Freeze a planned batch against an already charged slot identity.
///
/// No descriptor, table, writer or device state is touched here.  In
/// particular this does not manufacture committed inputs for a new Request or
/// consume a predecessor completion.  Those are checked by `seal` once C5's
/// request-identity query is available.
pub fn prepare_known<'a>(intent: BatchIntent<'a>, slot: BindingSlot) -> Result<PendingStep<'a>> {
    validate_intent(&intent)?;
    if slot.owner() != intent.epoch.instance {
        return Err(Error::Stale);
    }
    Ok(PendingStep { intent, slot })
}

/// Recheck the ready generations and every actual committed input before C3
/// binds a Program. Handle generation, Work request number and Version must
/// all be the exact values the planner observed.
///
/// C3 still performs the final bind and returns its `PreparedStep`; this value
/// only carries C4's immutable intent beside the borrowed C5 proof.
pub fn seal_inputs<'p, 's, 'i>(
    pending: PendingStep<'p>,
    epoch: PlannerEpoch,
    slot: BindingSlot,
    inputs: &'s CommittedInputs<'i>,
) -> Result<SealedBatch<'p, 's, 'i>> {
    if !pending.is_current(epoch, slot) {
        return Err(Error::Stale);
    }
    for entry in pending.intent.entries {
        let handle = Handle {
            slot: entry.request.slot,
            generation: entry.request.generation,
        };
        let (version, _) = inputs
            .for_work(handle, entry.request.request)
            .map_err(|error| match error {
                crate::memory::Error::Invalid => Error::Invalid,
                crate::memory::Error::Stale => Error::Stale,
                crate::memory::Error::Capacity | crate::memory::Error::NoSpace => Error::Capacity,
                crate::memory::Error::Busy => Error::State,
                crate::memory::Error::Uncertain => Error::Quarantined,
            })?;
        if version != entry.committed_version {
            return Err(Error::Stale);
        }
    }
    Ok(SealedBatch { pending, inputs })
}

/// Reusable storage for batch intents.
///
/// Capacity is allocated once when the Instance planner is made. `begin` and
/// `push` only overwrite that allocation, so planning a Step does not grow a
/// second batch arena.
pub struct Planner {
    entries: Vec<PlanEntry>,
    passes: Vec<PassAllocation>,
    entry_limit: usize,
    pass_limit: usize,
    epoch: Option<PlannerEpoch>,
    round: Option<StepRound>,
}

impl Planner {
    pub fn new(entry_limit: usize, pass_limit: usize) -> Result<Self> {
        if entry_limit == 0 || pass_limit == 0 {
            return Err(Error::Invalid);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(entry_limit)
            .map_err(|_| Error::Capacity)?;
        let mut passes = Vec::new();
        passes
            .try_reserve_exact(pass_limit)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            entries,
            passes,
            entry_limit,
            pass_limit,
            epoch: None,
            round: None,
        })
    }

    pub fn capacity(&self) -> (usize, usize) {
        (self.entry_limit, self.pass_limit)
    }

    pub fn begin(&mut self, epoch: PlannerEpoch, round: StepRound) {
        self.entries.clear();
        self.passes.clear();
        self.epoch = Some(epoch);
        self.round = Some(round);
    }

    pub fn push(&mut self, entry: PlanEntry) -> Result<()> {
        if self.epoch.is_none() || self.round.is_none() {
            return Err(Error::State);
        }
        if self
            .entries
            .iter()
            .any(|held| held.request == entry.request)
        {
            return Err(Error::Invalid);
        }
        if self.entries.len() == self.entry_limit {
            return Err(Error::Capacity);
        }
        self.entries.push(entry);
        Ok(())
    }

    pub fn push_pass(&mut self, allocation: PassAllocation) -> Result<()> {
        if self.epoch.is_none() || self.round.is_none() {
            return Err(Error::State);
        }
        if !self
            .entries
            .iter()
            .any(|entry| entry.request == allocation.request)
            || self
                .passes
                .iter()
                .any(|held| held.request == allocation.request && held.pass == allocation.pass)
        {
            return Err(Error::Invalid);
        }
        if self.passes.len() == self.pass_limit {
            return Err(Error::Capacity);
        }
        self.passes.push(allocation);
        Ok(())
    }

    pub fn intent(&self) -> Result<BatchIntent<'_>> {
        let epoch = self.epoch.ok_or(Error::State)?;
        let round = self.round.ok_or(Error::State)?;
        if self.entries.iter().any(|entry| {
            !self
                .passes
                .iter()
                .any(|allocation| allocation.request == entry.request)
        }) {
            return Err(Error::Invalid);
        }
        let useful_tokens = checked_sum(&self.entries, |entry| u64::from(entry.useful_tokens))?;
        let physical_rows = checked_sum(&self.passes, |allocation| {
            u64::from(allocation.target_rows) + u64::from(allocation.proposal_rows)
        })?;
        let query_work = self
            .passes
            .iter()
            .try_fold(0u64, |sum, allocation| {
                sum.checked_add(allocation.target_query_work)?
                    .checked_add(allocation.proposal_query_work)
            })
            .ok_or(Error::Capacity)?;
        let proposals = checked_sum(&self.entries, |entry| u64::from(entry.proposals))?;
        Ok(BatchIntent {
            epoch,
            round,
            entries: &self.entries,
            passes: &self.passes,
            useful_tokens,
            physical_rows,
            query_work,
            proposals,
        })
    }

    /// Select exact ready actions under independent useful-token and per-pass
    /// limits. The snapshot order is the owner's SLO order. No model geometry
    /// is inferred here and no execution or state owner is advanced.
    pub fn plan_next<'a, A, S>(
        &'a mut self,
        ready: &ReadySnapshot<'_, A, S>,
        budget: TokenBudget<'_>,
        costs: &SpecCosts,
    ) -> Result<BatchIntent<'a>> {
        if costs.accept_rate_ppm > 1_000_000 {
            return Err(Error::Invalid);
        }
        validate_snapshot(ready, &budget)?;
        self.begin(ready.epoch, budget.round);
        if budget.useful_tokens == 0 {
            return self.intent();
        }
        let entry_cap = match budget.round {
            StepRound::Slots => usize::try_from(budget.batch_slots).map_err(|_| Error::Capacity)?,
            StepRound::Window | StepRound::Prefill => 1,
        }
        .min(self.entry_limit);
        let mut useful_left = budget.useful_tokens;
        for request in ready.ready_requests {
            if self.entries.len() == entry_cap {
                break;
            }
            let useful = u64::from(request.ready_tokens);
            if useful == 0 || useful > useful_left {
                continue;
            }
            let demands = || {
                ready
                    .pass_demands
                    .iter()
                    .filter(move |demand| demand.request == request.key)
            };
            if !demands().any(|_| true)
                || !demands().all(|demand| self.target_fits(demand, &budget))
            {
                continue;
            }
            self.push(PlanEntry {
                request: request.key,
                committed_version: request.committed_version,
                useful_tokens: request.ready_tokens,
                proposals: 0,
            })?;
            for demand in demands() {
                self.push_pass(PassAllocation {
                    request: request.key,
                    pass: demand.pass,
                    target_rows: demand.target_rows,
                    proposal_rows: 0,
                    target_query_work: demand.target_query_work,
                    proposal_query_work: 0,
                })?;
            }
            useful_left -= useful;
        }
        if costs.profitable() {
            let max = self
                .entries
                .iter()
                .filter_map(|entry| ready_request(ready, entry.request))
                .map(|request| request.max_proposals)
                .max()
                .unwrap_or(0);
            for proposal in 0..max {
                for index in 0..self.entries.len() {
                    let key = self.entries[index].request;
                    let request = ready_request(ready, key).ok_or(Error::Stale)?;
                    if proposal >= request.max_proposals
                        || !ready
                            .pass_demands
                            .iter()
                            .filter(|demand| demand.request == key)
                            .all(|demand| self.proposal_fits(demand, &budget))
                    {
                        continue;
                    }
                    for demand in ready
                        .pass_demands
                        .iter()
                        .filter(|demand| demand.request == key)
                    {
                        let allocation = self
                            .passes
                            .iter_mut()
                            .find(|allocation| {
                                allocation.request == key && allocation.pass == demand.pass
                            })
                            .ok_or(Error::State)?;
                        allocation.proposal_rows = allocation
                            .proposal_rows
                            .checked_add(demand.proposal_rows)
                            .ok_or(Error::Capacity)?;
                        allocation.proposal_query_work = allocation
                            .proposal_query_work
                            .checked_add(demand.proposal_query_work)
                            .ok_or(Error::Capacity)?;
                    }
                    self.entries[index].proposals += 1;
                }
            }
        }
        self.intent()
    }

    fn target_fits(&self, demand: &PassDemand, budget: &TokenBudget<'_>) -> bool {
        let Some(limit) = pass_limit(budget, demand.pass) else {
            return false;
        };
        if demand.target_rows == 0
            || demand.target_rows > limit.per_request_rows
            || demand.target_rows > limit.physical_rows
            || demand.target_query_work > limit.query_work
        {
            return false;
        }
        let Some((rows, _, query)) = self.pass_used(demand.pass) else {
            return false;
        };
        rows.checked_add(u64::from(demand.target_rows))
            .is_some_and(|rows| rows <= u64::from(limit.physical_rows))
            && query
                .checked_add(demand.target_query_work)
                .is_some_and(|query| query <= limit.query_work)
    }

    fn proposal_fits(&self, demand: &PassDemand, budget: &TokenBudget<'_>) -> bool {
        let Some(limit) = pass_limit(budget, demand.pass) else {
            return false;
        };
        if demand.proposal_rows == 0 {
            return false;
        }
        let Some((rows, proposals, query)) = self.pass_used(demand.pass) else {
            return false;
        };
        let Some(own) = self.passes.iter().find(|allocation| {
            allocation.request == demand.request && allocation.pass == demand.pass
        }) else {
            return false;
        };
        let own_rows = u64::from(own.target_rows) + u64::from(own.proposal_rows);
        rows.checked_add(u64::from(demand.proposal_rows))
            .is_some_and(|rows| rows <= u64::from(limit.physical_rows))
            && own_rows
                .checked_add(u64::from(demand.proposal_rows))
                .is_some_and(|rows| rows <= u64::from(limit.per_request_rows))
            && proposals
                .checked_add(u64::from(demand.proposal_rows))
                .is_some_and(|rows| rows <= u64::from(limit.proposal_rows))
            && query
                .checked_add(demand.proposal_query_work)
                .is_some_and(|query| query <= limit.query_work)
    }

    fn pass_used(&self, pass: u16) -> Option<(u64, u64, u64)> {
        self.passes.iter().filter(|a| a.pass == pass).try_fold(
            (0u64, 0u64, 0u64),
            |(rows, proposals, query), allocation| {
                Some((
                    rows.checked_add(u64::from(allocation.target_rows))?
                        .checked_add(u64::from(allocation.proposal_rows))?,
                    proposals.checked_add(u64::from(allocation.proposal_rows))?,
                    query
                        .checked_add(allocation.target_query_work)?
                        .checked_add(allocation.proposal_query_work)?,
                ))
            },
        )
    }
}

fn validate_snapshot<A, S>(
    ready: &ReadySnapshot<'_, A, S>,
    budget: &TokenBudget<'_>,
) -> Result<()> {
    if ready.epoch.instance == 0
        || budget.passes.is_empty()
        || (budget.round == StepRound::Slots && budget.batch_slots == 0)
        || budget.passes.iter().enumerate().any(|(index, limit)| {
            limit.physical_rows == 0
                || limit.per_request_rows == 0
                || budget.passes[..index]
                    .iter()
                    .any(|earlier| earlier.pass == limit.pass)
        })
        || ready
            .ready_requests
            .iter()
            .enumerate()
            .any(|(index, request)| {
                request.key.generation == 0
                    || request.committed_version.checkpoint().is_err()
                    || request.committed_version.position != u64::from(request.position)
                    || request.ready_tokens == 0
                    || match request.phase {
                        ReadyPhase::Prefill => {
                            request.remaining_prompt == 0
                                || request.ready_tokens > request.remaining_prompt
                                || request.ready_tokens > budget.prefill_quantum
                        }
                        ReadyPhase::Decode => {
                            request.remaining_output == 0 || request.ready_tokens != 1
                        }
                    }
                    || ready.ready_requests[..index]
                        .iter()
                        .any(|earlier| earlier.key == request.key)
            })
        || ready.pass_demands.iter().any(|demand| {
            !ready
                .ready_requests
                .iter()
                .any(|request| request.key == demand.request)
                || pass_limit(budget, demand.pass).is_none()
        })
    {
        return Err(Error::Invalid);
    }
    for (index, demand) in ready.pass_demands.iter().enumerate() {
        if ready.pass_demands[..index]
            .iter()
            .any(|earlier| earlier.request == demand.request && earlier.pass == demand.pass)
        {
            return Err(Error::Invalid);
        }
    }
    Ok(())
}

fn pass_limit<'a>(budget: &'a TokenBudget<'_>, pass: u16) -> Option<&'a PassLimit> {
    budget.passes.iter().find(|limit| limit.pass == pass)
}

fn ready_request<'a, A, S>(
    ready: &'a ReadySnapshot<'_, A, S>,
    key: RequestKey,
) -> Option<&'a ReadyRequest> {
    ready
        .ready_requests
        .iter()
        .find(|request| request.key == key)
}

fn validate_intent(intent: &BatchIntent<'_>) -> Result<()> {
    if intent.epoch.instance == 0
        || intent.entries.is_empty()
        || intent.entries.iter().enumerate().any(|(index, entry)| {
            entry.request.generation == 0
                || entry.useful_tokens == 0
                || intent.entries[..index]
                    .iter()
                    .any(|prior| prior.request == entry.request)
                || !intent
                    .passes
                    .iter()
                    .any(|allocation| allocation.request == entry.request)
        })
        || intent.passes.iter().enumerate().any(|(index, allocation)| {
            allocation.target_rows == 0
                || !intent
                    .entries
                    .iter()
                    .any(|entry| entry.request == allocation.request)
                || intent.passes[..index].iter().any(|prior| {
                    prior.request == allocation.request && prior.pass == allocation.pass
                })
        })
    {
        return Err(Error::Invalid);
    }
    let useful_tokens = checked_sum(intent.entries, |entry| u64::from(entry.useful_tokens))?;
    let physical_rows = checked_sum(intent.passes, |allocation| {
        u64::from(allocation.target_rows) + u64::from(allocation.proposal_rows)
    })?;
    let query_work = intent
        .passes
        .iter()
        .try_fold(0u64, |sum, allocation| {
            sum.checked_add(allocation.target_query_work)?
                .checked_add(allocation.proposal_query_work)
        })
        .ok_or(Error::Capacity)?;
    let proposals = checked_sum(intent.entries, |entry| u64::from(entry.proposals))?;
    if (useful_tokens, physical_rows, query_work, proposals)
        != (
            intent.useful_tokens,
            intent.physical_rows,
            intent.query_work,
            intent.proposals,
        )
    {
        return Err(Error::Invalid);
    }
    Ok(())
}

fn checked_sum<T>(entries: &[T], value: impl Fn(&T) -> u64) -> Result<u64> {
    entries
        .iter()
        .try_fold(0u64, |sum, entry| sum.checked_add(value(entry)))
        .ok_or(Error::Capacity)
}

/// The old Step planner's answer together with the exact facts it read.
///
/// It does not claim request identity, resource admission, committed state or
/// a prepared binding. Those values become available only at the later
/// prepare/seal boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegacyStepIntent {
    pub plan: StepPlan,
    pub live: u32,
    pub prompts: u32,
    pub decodes: u32,
    pub left: u32,
}

/// Compatibility entry for the old admission planner.
///
/// Loaded-policy precedence remains at `Instance::plan`; this is the
/// compiled-in fallback it already calls.
pub fn legacy_admission(
    queue: &Queue,
    request: &Request,
    budget: u64,
    chunk_capacity: u64,
) -> Plan {
    super::plan(queue, request, budget, chunk_capacity)
}

/// Compatibility entry for the old physical Step planner.
pub fn legacy_step(
    table: Placement,
    shape: Shape,
    live: u32,
    prompts: u32,
    decodes: u32,
    left: u32,
) -> LegacyStepIntent {
    LegacyStepIntent {
        plan: super::step_plan(table, shape, live, prompts, decodes, left),
        live,
        prompts,
        decodes,
        left,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_admission_is_the_existing_plan_field_for_field() {
        let queues = [
            Queue::default(),
            Queue {
                waiting: 4,
                rows: 12,
                capacity: 6,
            },
            Queue {
                waiting: 9,
                rows: 99,
                capacity: 0,
            },
        ];
        let requests = [
            Request::default(),
            Request {
                request: 7,
                instance: 3,
                deadline: 11,
                work: 0,
            },
            Request {
                request: 8,
                instance: 3,
                deadline: 12,
                work: 32,
            },
        ];
        for queue in queues {
            for request in requests {
                for (budget, chunk) in [(0, 0), (8, 64), (64, 8)] {
                    assert_eq!(
                        legacy_admission(&queue, &request, budget, chunk),
                        super::super::plan(&queue, &request, budget, chunk)
                    );
                }
            }
        }
    }

    #[test]
    fn legacy_step_is_the_existing_round_plan_field_for_field() {
        let shape = Shape {
            window: 8,
            each: 8,
            prefill: 512,
            slots: 16,
        };
        let enabled = Placement {
            prefill: true,
            ..Placement::default()
        };
        for (table, live, prompts, decodes, left) in [
            (enabled, 1, 1, 0, 2048),
            (enabled, 16, 0, 16, 0),
            (enabled, 2, 1, 1, 128),
            (Placement::default(), 1, 1, 0, 2048),
        ] {
            let intent = legacy_step(table, shape, live, prompts, decodes, left);
            assert_eq!(
                intent.plan,
                super::super::step_plan(table, shape, live, prompts, decodes, left)
            );
            assert_eq!(
                (intent.live, intent.prompts, intent.decodes, intent.left),
                (live, prompts, decodes, left)
            );
        }
    }

    #[test]
    fn logical_progress_rows_and_query_work_remain_separate_values() {
        let passes = [PassLimit {
            pass: 2,
            physical_rows: 16,
            query_work: 256,
            per_request_rows: 1,
            proposal_rows: 0,
        }];
        let budget = TokenBudget {
            round: StepRound::Slots,
            useful_tokens: 8192,
            passes: &passes,
            prefill_quantum: 2048,
            batch_slots: 16,
        };
        assert_eq!(budget.useful_tokens, 8192);
        assert_eq!(budget.prefill_quantum, 2048);
        assert_eq!(budget.passes[0].physical_rows, 16);
        assert_eq!(budget.passes[0].query_work, 256);
    }

    #[test]
    fn a_snapshot_borrows_the_other_components_facts_without_copying_them() {
        #[derive(Debug, PartialEq, Eq)]
        struct Admission(u64);
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Slot(u8);
        let admission = Admission(9);
        let epoch = PlannerEpoch {
            instance: 3,
            instance_generation: 4,
            activation_generation: 5,
            policy_epoch: 6,
            ..PlannerEpoch::default()
        };
        let requests = [ReadyRequest {
            key: RequestKey {
                session: 10,
                request: 11,
                slot: 1,
                generation: 2,
            },
            phase: ReadyPhase::Decode,
            committed_version: Version {
                epoch: 12,
                position: 7,
                history: [5, 6],
                valid: 1,
                reserved: 0,
            },
            ..ReadyRequest::default()
        }];
        let demands = [PassDemand {
            request: requests[0].key,
            pass: 2,
            target_rows: 1,
            target_query_work: 7,
            ..PassDemand::default()
        }];
        let flights = [InFlightFact {
            step: 13,
            slot: Slot(1),
            instance_generation: 4,
            writer_version: 12,
        }];
        let snapshot = ReadySnapshot {
            admission: &admission,
            epoch,
            ready_requests: &requests,
            pass_demands: &demands,
            in_flight: &flights,
        };
        assert!(snapshot.is_current(epoch));
        assert_eq!(snapshot.admission, &Admission(9));
        assert_eq!(snapshot.ready_requests[0].key, requests[0].key);
        assert_eq!(snapshot.pass_demands, demands);
        assert_eq!(snapshot.in_flight[0].slot, Slot(1));
        assert!(!snapshot.is_current(PlannerEpoch {
            policy_epoch: 7,
            ..epoch
        }));
    }

    #[cfg(feature = "kernel")]
    #[test]
    fn a_snapshot_tracks_the_exact_resource_grant_and_budget_generation() {
        use crate::{
            image::activation::resources::{
                Dependencies, ReadyFacts, RequirementIdentity, Requirements, ResourceGrant,
                ResourcePlanIdentity,
            },
            memory::Ask,
        };

        const EMPTY: Ask = Ask {
            bytes: 0,
            alignment: 1,
            pieces: false,
        };
        let requirements =
            Requirements::new(RequirementIdentity::new(9).unwrap(), [EMPTY; 7], [EMPTY; 3]);
        let ready = ReadyFacts {
            instance: 3,
            instance_generation: 4,
            activation_generation: 5,
            grant: Some(ResourceGrant {
                identity: 5,
                plan: ResourcePlanIdentity {
                    requirements: requirements.identity(),
                    budget_generation: 6,
                },
                requirements: Some(requirements),
            }),
            unmet: Dependencies::NONE,
        };
        let snapshot: ReadySnapshot<'_, ReadyFacts, u8> =
            ReadySnapshot::from_ready_facts(&ready, &requirements, 7, &[], &[], &[]).unwrap();
        assert_eq!(
            snapshot.epoch,
            PlannerEpoch {
                instance: 3,
                instance_generation: 4,
                activation_generation: 5,
                resource_grant: 5,
                requirements_generation: 9,
                budget_generation: 6,
                policy_epoch: 7,
            }
        );
        assert!(snapshot.remains_ready(&ready, &requirements, 7));

        let mut changed_budget = ready;
        changed_budget
            .grant
            .as_mut()
            .unwrap()
            .plan
            .budget_generation = 8;
        assert!(!snapshot.remains_ready(&changed_budget, &requirements, 7));

        let mut waiting = ready;
        waiting.unmet = Dependencies::STATE;
        assert!(!snapshot.remains_ready(&waiting, &requirements, 7));

        let changed_requirements = Requirements::new(
            RequirementIdentity::new(10).unwrap(),
            [EMPTY; 7],
            [EMPTY; 3],
        );
        assert!(ReadySnapshot::<ReadyFacts, u8>::from_ready_facts(
            &ready,
            &changed_requirements,
            7,
            &[],
            &[],
            &[],
        )
        .is_err());
    }

    #[test]
    fn planner_storage_is_reused_and_intent_totals_are_derived_from_entries() {
        let epoch = PlannerEpoch {
            instance: 7,
            instance_generation: 2,
            activation_generation: 3,
            policy_epoch: 4,
            ..PlannerEpoch::default()
        };
        let mut planner = Planner::new(2, 3).unwrap();
        let entry_storage = planner.entries.as_ptr();
        let pass_storage = planner.passes.as_ptr();
        planner.begin(epoch, StepRound::Slots);
        planner
            .push(PlanEntry {
                request: RequestKey {
                    session: 1,
                    request: 10,
                    slot: 0,
                    generation: 1,
                },
                committed_version: Version::default(),
                useful_tokens: 2,
                proposals: 1,
            })
            .unwrap();
        planner
            .push(PlanEntry {
                request: RequestKey {
                    session: 1,
                    request: 11,
                    slot: 1,
                    generation: 1,
                },
                committed_version: Version::default(),
                useful_tokens: 7,
                proposals: 2,
            })
            .unwrap();
        planner
            .push_pass(PassAllocation {
                request: planner.entries[0].request,
                pass: 2,
                target_rows: 2,
                proposal_rows: 1,
                target_query_work: 3,
                proposal_query_work: 2,
            })
            .unwrap();
        planner
            .push_pass(PassAllocation {
                request: planner.entries[1].request,
                pass: 2,
                target_rows: 9,
                proposal_rows: 2,
                target_query_work: 11,
                proposal_query_work: 2,
            })
            .unwrap();
        let intent = planner.intent().unwrap();
        assert_eq!(intent.epoch, epoch);
        assert_eq!(intent.round, StepRound::Slots);
        assert_eq!(intent.entries.len(), 2);
        assert_eq!(intent.passes.len(), 2);
        assert_eq!(intent.useful_tokens, 9);
        assert_eq!(intent.physical_rows, 14);
        assert_eq!(intent.query_work, 18);
        assert_eq!(intent.proposals, 3);

        planner.begin(epoch, StepRound::Window);
        assert_eq!(planner.entries.as_ptr(), entry_storage, "entry arena");
        assert_eq!(planner.passes.as_ptr(), pass_storage, "pass arena");
        assert!(planner.intent().unwrap().entries.is_empty());
    }

    #[test]
    fn planner_refuses_an_unbegun_duplicate_or_over_capacity_intent() {
        let mut planner = Planner::new(1, 1).unwrap();
        let entry = PlanEntry {
            request: RequestKey {
                session: 1,
                request: 2,
                slot: 3,
                generation: 4,
            },
            ..PlanEntry::default()
        };
        assert_eq!(planner.push(entry), Err(Error::State));
        planner.begin(PlannerEpoch::default(), StepRound::Window);
        planner.push(entry).unwrap();
        assert_eq!(planner.push(entry), Err(Error::Invalid));
        assert_eq!(
            planner.push(PlanEntry {
                request: RequestKey {
                    request: 9,
                    ..entry.request
                },
                ..entry
            }),
            Err(Error::Capacity)
        );
        let pass = PassAllocation {
            request: entry.request,
            pass: 1,
            target_rows: 1,
            ..PassAllocation::default()
        };
        planner.push_pass(pass).unwrap();
        assert_eq!(planner.push_pass(pass), Err(Error::Invalid));
        assert_eq!(Planner::new(0, 1).err(), Some(Error::Invalid));
        assert_eq!(Planner::new(1, 0).err(), Some(Error::Invalid));
    }

    #[test]
    fn every_selected_request_has_an_exact_pass_allocation() {
        let request = RequestKey {
            session: 1,
            request: 2,
            slot: 3,
            generation: 4,
        };
        let mut planner = Planner::new(1, 1).unwrap();
        planner.begin(PlannerEpoch::default(), StepRound::Slots);
        planner
            .push(PlanEntry {
                request,
                committed_version: Version::default(),
                useful_tokens: 1,
                proposals: 0,
            })
            .unwrap();
        assert_eq!(planner.intent(), Err(Error::Invalid));
        assert_eq!(
            planner.push_pass(PassAllocation {
                request: RequestKey {
                    request: 9,
                    ..request
                },
                pass: 0,
                target_rows: 1,
                ..PassAllocation::default()
            }),
            Err(Error::Invalid)
        );
        planner
            .push_pass(PassAllocation {
                request,
                pass: 0,
                target_rows: 1,
                target_query_work: 8,
                ..PassAllocation::default()
            })
            .unwrap();
        let intent = planner.intent().unwrap();
        assert_eq!(intent.physical_rows, 1);
        assert_eq!(intent.query_work, 8);
    }

    fn next_request(slot: u32, max_proposals: u8) -> ReadyRequest {
        ReadyRequest {
            key: RequestKey {
                session: 1,
                request: slot + 10,
                slot,
                generation: 1,
            },
            phase: ReadyPhase::Decode,
            remaining_output: 8,
            ready_tokens: 1,
            max_proposals,
            committed_version: Version {
                epoch: 1,
                position: 0,
                history: [-1, -1],
                valid: 1,
                reserved: 0,
            },
            ..ReadyRequest::default()
        }
    }

    fn profitable() -> SpecCosts {
        SpecCosts {
            target_ns_per_row: 100,
            draft_ns_per_row: 10,
            verify_ns_per_query: 10,
            accept_rate_ppm: 1_000_000,
        }
    }

    #[test]
    fn a_full_target_pass_keeps_all_targets_and_suppresses_proposals() {
        let requests: [ReadyRequest; 16] = core::array::from_fn(|i| next_request(i as u32, 2));
        let demands: [PassDemand; 16] = core::array::from_fn(|i| PassDemand {
            request: requests[i].key,
            pass: 7,
            target_rows: 1,
            target_query_work: 1,
            proposal_rows: 1,
            proposal_query_work: 1,
        });
        let ready = ReadySnapshot {
            admission: &(),
            epoch: PlannerEpoch {
                instance: 1,
                instance_generation: 1,
                activation_generation: 1,
                policy_epoch: 1,
                ..PlannerEpoch::default()
            },
            ready_requests: &requests,
            pass_demands: &demands,
            in_flight: &[] as &[InFlightFact<u8>],
        };
        let limits = [PassLimit {
            pass: 7,
            physical_rows: 16,
            query_work: 64,
            per_request_rows: 3,
            proposal_rows: 16,
        }];
        let mut planner = Planner::new(16, 16).unwrap();
        let intent = planner
            .plan_next(
                &ready,
                TokenBudget {
                    round: StepRound::Slots,
                    useful_tokens: 16,
                    passes: &limits,
                    prefill_quantum: 1,
                    batch_slots: 16,
                },
                &profitable(),
            )
            .unwrap();
        assert_eq!(intent.entries.len(), 16);
        assert_eq!(intent.physical_rows, 16);
        assert_eq!(intent.proposals, 0);
        assert!(intent.entries.iter().all(|entry| entry.proposals == 0));
    }

    #[test]
    fn profitable_proposals_round_robin_only_inside_each_pass_capacity() {
        let requests = [next_request(0, 2), next_request(1, 2)];
        let demands = requests.map(|request| PassDemand {
            request: request.key,
            pass: 3,
            target_rows: 1,
            target_query_work: 1,
            proposal_rows: 1,
            proposal_query_work: 1,
        });
        let ready = ReadySnapshot {
            admission: &(),
            epoch: PlannerEpoch {
                instance: 1,
                instance_generation: 1,
                activation_generation: 1,
                policy_epoch: 1,
                ..PlannerEpoch::default()
            },
            ready_requests: &requests,
            pass_demands: &demands,
            in_flight: &[] as &[InFlightFact<u8>],
        };
        let limits = [PassLimit {
            pass: 3,
            physical_rows: 6,
            query_work: 6,
            per_request_rows: 3,
            proposal_rows: 4,
        }];
        let mut planner = Planner::new(2, 2).unwrap();
        let intent = planner
            .plan_next(
                &ready,
                TokenBudget {
                    round: StepRound::Slots,
                    useful_tokens: 2,
                    passes: &limits,
                    prefill_quantum: 1,
                    batch_slots: 2,
                },
                &profitable(),
            )
            .unwrap();
        assert_eq!(
            intent
                .entries
                .iter()
                .map(|entry| entry.proposals)
                .collect::<alloc::vec::Vec<_>>(),
            [2, 2]
        );
        assert_eq!(intent.physical_rows, 6);
        assert_eq!(intent.query_work, 6);

        let target_only = planner
            .plan_next(
                &ready,
                TokenBudget {
                    round: StepRound::Slots,
                    useful_tokens: 2,
                    passes: &limits,
                    prefill_quantum: 1,
                    batch_slots: 2,
                },
                &SpecCosts::default(),
            )
            .unwrap();
        assert_eq!(target_only.entries.len(), 2);
        assert_eq!(target_only.proposals, 0);
        assert_eq!(target_only.physical_rows, 2);
    }

    #[test]
    fn every_pass_must_fit_before_a_request_is_selected() {
        let requests = [next_request(0, 0), next_request(1, 0)];
        let demands = [
            PassDemand {
                request: requests[0].key,
                pass: 1,
                target_rows: 1,
                ..PassDemand::default()
            },
            PassDemand {
                request: requests[0].key,
                pass: 2,
                target_rows: 1,
                ..PassDemand::default()
            },
            PassDemand {
                request: requests[1].key,
                pass: 1,
                target_rows: 1,
                ..PassDemand::default()
            },
            PassDemand {
                request: requests[1].key,
                pass: 2,
                target_rows: 1,
                ..PassDemand::default()
            },
        ];
        let ready = ReadySnapshot {
            admission: &(),
            epoch: PlannerEpoch {
                instance: 1,
                instance_generation: 1,
                activation_generation: 1,
                policy_epoch: 1,
                ..PlannerEpoch::default()
            },
            ready_requests: &requests,
            pass_demands: &demands,
            in_flight: &[] as &[InFlightFact<u8>],
        };
        let limits = [
            PassLimit {
                pass: 1,
                physical_rows: 2,
                query_work: 0,
                per_request_rows: 1,
                proposal_rows: 0,
            },
            PassLimit {
                pass: 2,
                physical_rows: 1,
                query_work: 0,
                per_request_rows: 1,
                proposal_rows: 0,
            },
        ];
        let mut planner = Planner::new(2, 4).unwrap();
        let intent = planner
            .plan_next(
                &ready,
                TokenBudget {
                    round: StepRound::Slots,
                    useful_tokens: 2,
                    passes: &limits,
                    prefill_quantum: 1,
                    batch_slots: 2,
                },
                &SpecCosts::default(),
            )
            .unwrap();
        assert_eq!(intent.entries.len(), 1);
        assert_eq!(intent.passes.len(), 2);
        assert_eq!(intent.entries[0].request, requests[0].key);
    }

    #[test]
    fn seal_inputs_rechecks_handle_request_version_epoch_and_slot() {
        use crate::memory::{
            state::{kv::KvPool, StepWrites, WriteIntent, WriteKind},
            ObjectMemory, Range, Tier,
        };
        use crate::model::program::StepId;

        let mut memory = ObjectMemory::<16, 32>::new(301);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 4096,
                    bytes: 65536,
                },
            )
            .unwrap();
        let mut pool = KvPool::<8>::allocate(&mut memory, Tier::Ram, 4096, 4096, 32, 4).unwrap();
        let handle = Handle {
            slot: 0,
            generation: 1,
        };
        let lease = pool.reserve(&mut memory, handle, 6, 4, 4).unwrap();
        unsafe { lease.initialize_after_fence() }.unwrap();
        let committed_version = lease.version();

        let epoch = PlannerEpoch {
            instance: 17,
            instance_generation: 2,
            activation_generation: 3,
            resource_grant: 3,
            requirements_generation: 4,
            budget_generation: 5,
            policy_epoch: 6,
        };
        let request = RequestKey {
            session: 5,
            request: 6,
            slot: handle.slot,
            generation: handle.generation,
        };
        let entries = [PlanEntry {
            request,
            committed_version,
            useful_tokens: 1,
            proposals: 0,
        }];
        let passes = [PassAllocation {
            request,
            pass: 9,
            target_rows: 1,
            target_query_work: 11,
            ..PassAllocation::default()
        }];
        let intent = BatchIntent {
            epoch,
            round: StepRound::Slots,
            entries: &entries,
            passes: &passes,
            useful_tokens: 1,
            physical_rows: 1,
            query_work: 11,
            proposals: 0,
        };
        let slot = BindingSlot::new(epoch.instance, 1, 8).unwrap();

        let work = crate::Work {
            handle,
            request: request.request,
            position: committed_version.position as u32,
            token: 7,
            count: 1,
        };
        let id = StepId::reserve().unwrap();
        let intents = [WriteIntent {
            work,
            lease: &lease,
            tokens: &[7],
            kind: WriteKind::AppendOnly,
        }];
        let writes = StepWrites::begin(&id, &intents).unwrap();
        let inputs = CommittedInputs::from_known(&writes).unwrap();

        let sealed =
            seal_inputs(prepare_known(intent, slot).unwrap(), epoch, slot, &inputs).unwrap();
        assert_eq!(sealed.intent(), intent);
        assert_eq!(sealed.slot(), slot);
        assert_eq!(
            sealed.inputs().for_work(handle, request.request).unwrap().0,
            committed_version
        );

        assert_eq!(
            seal_inputs(
                prepare_known(intent, slot).unwrap(),
                PlannerEpoch {
                    policy_epoch: epoch.policy_epoch + 1,
                    ..epoch
                },
                slot,
                &inputs,
            )
            .err(),
            Some(Error::Stale)
        );
        assert_eq!(
            seal_inputs(
                prepare_known(intent, slot).unwrap(),
                epoch,
                BindingSlot::new(epoch.instance, 0, slot.generation()).unwrap(),
                &inputs,
            )
            .err(),
            Some(Error::Stale)
        );

        let stale_entries = [PlanEntry {
            committed_version: Version {
                epoch: committed_version.epoch + 1,
                ..committed_version
            },
            ..entries[0]
        }];
        assert_eq!(
            seal_inputs(
                prepare_known(
                    BatchIntent {
                        entries: &stale_entries,
                        ..intent
                    },
                    slot,
                )
                .unwrap(),
                epoch,
                slot,
                &inputs,
            )
            .err(),
            Some(Error::Stale)
        );

        let foreign = RequestKey {
            request: request.request + 1,
            ..request
        };
        let foreign_entries = [PlanEntry {
            request: foreign,
            ..entries[0]
        }];
        let foreign_passes = [PassAllocation {
            request: foreign,
            ..passes[0]
        }];
        assert_eq!(
            seal_inputs(
                prepare_known(
                    BatchIntent {
                        entries: &foreign_entries,
                        passes: &foreign_passes,
                        ..intent
                    },
                    slot,
                )
                .unwrap(),
                epoch,
                slot,
                &inputs,
            )
            .err(),
            Some(Error::Stale)
        );
    }

    #[test]
    fn prepare_known_freezes_the_existing_intent_for_its_instance_slot() {
        let epoch = PlannerEpoch {
            instance: 17,
            instance_generation: 2,
            activation_generation: 3,
            policy_epoch: 4,
            ..PlannerEpoch::default()
        };
        let request = RequestKey {
            session: 5,
            request: 6,
            slot: 0,
            generation: 7,
        };
        let mut planner = Planner::new(1, 1).unwrap();
        planner.begin(epoch, StepRound::Slots);
        planner
            .push(PlanEntry {
                request,
                committed_version: Version::default(),
                useful_tokens: 1,
                proposals: 0,
            })
            .unwrap();
        planner
            .push_pass(PassAllocation {
                request,
                pass: 9,
                target_rows: 1,
                target_query_work: 11,
                ..PassAllocation::default()
            })
            .unwrap();
        let intent = planner.intent().unwrap();
        let entries = intent.entries.as_ptr();
        let slot = BindingSlot::new(epoch.instance, 1, 8).unwrap();
        let pending = prepare_known(intent, slot).unwrap();
        assert_eq!(pending.intent().entries.as_ptr(), entries);
        assert_eq!(pending.intent().passes[0].pass, 9);
        assert_eq!(pending.slot(), slot);
        assert!(pending.is_current(epoch, slot));
        assert!(!pending.is_current(
            PlannerEpoch {
                policy_epoch: 5,
                ..epoch
            },
            slot
        ));
        assert!(!pending.is_current(epoch, BindingSlot::new(epoch.instance, 0, 8).unwrap()));
    }

    #[test]
    fn prepare_known_refuses_foreign_or_inconsistent_values_without_a_state_proof() {
        let epoch = PlannerEpoch {
            instance: 17,
            instance_generation: 2,
            activation_generation: 3,
            policy_epoch: 4,
            ..PlannerEpoch::default()
        };
        let request = RequestKey {
            session: 5,
            request: 6,
            slot: 0,
            generation: 7,
        };
        let entries = [PlanEntry {
            request,
            committed_version: Version::default(),
            useful_tokens: 1,
            proposals: 0,
        }];
        let passes = [PassAllocation {
            request,
            pass: 9,
            target_rows: 1,
            target_query_work: 11,
            ..PassAllocation::default()
        }];
        let intent = BatchIntent {
            epoch,
            round: StepRound::Slots,
            entries: &entries,
            passes: &passes,
            useful_tokens: 1,
            physical_rows: 1,
            query_work: 11,
            proposals: 0,
        };
        assert_eq!(
            prepare_known(intent, BindingSlot::new(18, 0, 1).unwrap()).err(),
            Some(Error::Stale)
        );
        assert_eq!(
            prepare_known(
                BatchIntent {
                    physical_rows: 2,
                    ..intent
                },
                BindingSlot::new(epoch.instance, 0, 1).unwrap()
            )
            .err(),
            Some(Error::Invalid)
        );
        assert_eq!(
            prepare_known(
                BatchIntent {
                    entries: &[],
                    passes: &[],
                    useful_tokens: 0,
                    physical_rows: 0,
                    query_work: 0,
                    proposals: 0,
                    ..intent
                },
                BindingSlot::new(epoch.instance, 0, 1).unwrap()
            )
            .err(),
            Some(Error::Invalid)
        );
    }
}
