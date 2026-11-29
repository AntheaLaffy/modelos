// SPDX-License-Identifier: MIT
//! Fenced state publication over the existing private KV writer and Version ABI.
use super::{commit_batch, kv::KvLease, transfer::CopyPlan, Commit, Version};
use crate::{
    memory::{prefix::snapshot::Snapshot, Error, Result},
    model::program::{CompletedStep, DrainedProof, StepId},
    Handle, Work,
};
use alloc::vec::Vec;

/// Describes which previous state the bound Program can modify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteKind {
    AppendOnly,
    RecurrentHistory,
    DraftHistory,
}

pub struct WriteIntent<'a> {
    pub work: Work,
    pub lease: &'a KvLease,
    /// Original input rows, in the order the bound Program consumes them.
    pub tokens: &'a [i32],
    pub kind: WriteKind,
}

/// One writer per Request. Dropping this value leaves the original writer
/// pinned. Only completion or a matching drain can resolve it here.
#[must_use]
pub struct StepWrites<'a> {
    step: u64,
    intents: &'a [WriteIntent<'a>],
    status: WriteStatus,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WriteStatus {
    Writing,
    Unknown,
    Settled,
}

impl<'a> StepWrites<'a> {
    pub fn begin(step: &StepId, intents: &'a [WriteIntent<'a>]) -> Result<Self> {
        let mut writes = Self {
            step: step.get(),
            intents: &[],
            status: WriteStatus::Writing,
        };
        writes.extend(step, intents)?;
        Ok(writes)
    }

    /// Add the dependent rows after seal while preserving the known writers.
    /// Holding the unconsumed StepId ensures this happens before preparation.
    /// The final order follows the Step's batch, even if known rows moved.
    pub fn extend(&mut self, step: &StepId, intents: &'a [WriteIntent<'a>]) -> Result<()> {
        self.check_pending(step)?;
        if intents.is_empty() {
            return Err(Error::Invalid);
        }
        for known in self.intents {
            if !intents.iter().any(|intent| {
                intent.work == known.work
                    && core::ptr::eq(intent.lease, known.lease)
                    && intent.tokens == known.tokens
                    && intent.kind == known.kind
            }) {
                return Err(Error::Stale);
            }
        }
        let already_claimed = |handle| self.intents.iter().any(|i| i.work.handle == handle);
        for (index, intent) in intents.iter().enumerate() {
            let work = intent.work;
            if intents[..index]
                .iter()
                .any(|i| i.work.handle == work.handle)
                || intent.lease.handle() != work.handle
                || intent.lease.request() != work.request
                || intent.tokens.len() != work.count as usize
                || intent.tokens.iter().any(|&token| token < 0)
            {
                return Err(Error::Invalid);
            }
            if !already_claimed(work.handle) {
                intent
                    .lease
                    .check_begin(self.step, work.position, work.count)?;
            }
        }
        for intent in intents
            .iter()
            .filter(|intent| !already_claimed(intent.work.handle))
        {
            intent
                .lease
                .begin_write(self.step, intent.work.position, intent.work.count)
                .expect("all writers were validated before claiming any");
        }
        self.intents = intents;
        Ok(())
    }

    /// Give back writers for a candidate discarded before preparation.
    /// The matching StepId is still unconsumed, so no writer reached a device.
    pub fn withdraw(&mut self, step: &StepId) -> Result<()> {
        self.check_pending(step)?;
        self.release_writers();
        Ok(())
    }

    fn check_pending(&self, step: &StepId) -> Result<()> {
        if self.step != step.get()
            || self.status != WriteStatus::Writing
            || self
                .intents
                .iter()
                .any(|intent| intent.lease.writer() != Some(self.step))
        {
            return Err(Error::Stale);
        }
        Ok(())
    }

    fn release_writers(&mut self) {
        for intent in self.intents {
            unsafe { intent.lease.abort_after_fence(self.step) }.expect("proved exclusive writer");
        }
        self.status = WriteStatus::Settled;
    }

    fn check(&self, step: u64, batch: &[Work]) -> Result<()> {
        if self.status != WriteStatus::Writing
            || self.step != step
            || self.intents.len() != batch.len()
            || self
                .intents
                .iter()
                .zip(batch)
                .any(|(intent, work)| intent.work != *work || intent.lease.writer() != Some(step))
        {
            return Err(Error::Stale);
        }
        Ok(())
    }
}

/// Accepted prefix of this Request's consumed input rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptRows {
    pub handle: Handle,
    pub count: u32,
}

struct CommittedRow<'a> {
    lease: &'a KvLease,
    kept: u32,
    version: Version,
}

/// Whole-batch publication of the actual Version for every writing Request.
pub struct CommittedState<'a> {
    step: u64,
    rows: Vec<CommittedRow<'a>>,
}

impl CommittedState<'_> {
    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn version(&self, handle: Handle) -> Result<Version> {
        let row = self
            .rows
            .iter()
            .find(|row| row.lease.handle() == handle)
            .ok_or(Error::Stale)?;
        if row.lease.writer().is_some() || row.lease.version() != row.version {
            return Err(Error::Stale);
        }
        Ok(row.version)
    }
}

/// Publish one canonical batch after the linked Program and all declared
/// transfers/writers finish. Each keep entry follows the corresponding Work.
pub fn commit<'a>(
    done: &CompletedStep<'_>,
    writes: &mut StepWrites<'a>,
    keep: &[KeptRows],
) -> Result<CommittedState<'a>> {
    writes.check(done.id(), done.batch())?;
    if keep.len() != writes.intents.len() {
        return Err(Error::Invalid);
    }
    let count = u32::try_from(keep.len()).map_err(|_| Error::Capacity)?;
    let mut records: Vec<Commit> = Vec::new();
    records
        .try_reserve_exact(keep.len())
        .map_err(|_| Error::Capacity)?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(keep.len())
        .map_err(|_| Error::Capacity)?;
    for (intent, kept) in writes.intents.iter().zip(keep) {
        if kept.handle != intent.work.handle {
            return Err(Error::Stale);
        }
        records.push(
            intent
                .lease
                .commit_item(done.id(), intent.tokens, kept.count)?,
        );
    }
    // The batch and writer match the exact successfully fenced Step. The
    // binder retains immutable consumed rows and any required promotion.
    let rc = unsafe { commit_batch(records.as_ptr(), count) };
    if rc != 0 {
        return Err(if rc == -75 {
            Error::Capacity
        } else {
            Error::Invalid
        });
    }
    for (intent, kept) in writes.intents.iter().zip(keep) {
        unsafe { intent.lease.finish_commit(done.id()) }.expect("proved exclusive writer");
        rows.push(CommittedRow {
            lease: intent.lease,
            kept: kept.count,
            version: intent.lease.version(),
        });
    }
    writes.status = WriteStatus::Settled;
    Ok(CommittedState {
        step: done.id(),
        rows,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortState {
    /// The writer was never posted or only had access to uncommitted rows.
    Unchanged,
    /// The exact restore Step fenced all affected state before release.
    Restored,
    /// A recurrent or draft writer may have modified the live Version's
    /// backing. Keep its writer and pins until actual recovery proves it safe.
    RetainedUnknown,
}

pub fn abort(drained: &DrainedProof<'_>, writes: &mut StepWrites<'_>) -> Result<AbortState> {
    writes.check(drained.id(), drained.batch())?;
    if drained.was_accepted()
        && writes
            .intents
            .iter()
            .any(|intent| intent.kind != WriteKind::AppendOnly)
    {
        writes.status = WriteStatus::Unknown;
        return Ok(AbortState::RetainedUnknown);
    }
    writes.release_writers();
    Ok(AbortState::Unchanged)
}

/// An existing fenced Snapshot and checked original restore copies for one
/// Request whose recurrent or draft state is still isolated.
pub struct RecoverySource<'a> {
    pub handle: Handle,
    pub snapshot: &'a Snapshot,
    pub copies: &'a CopyPlan<'a>,
}

/// Binds actual recovery inputs to a fresh Step. The failed writer stays
/// held until collection of that exact successful restore Step.
#[must_use]
pub struct StateRecovery<'a> {
    failed: u64,
    restore: u64,
    writes: &'a [WriteIntent<'a>],
    sources: &'a [RecoverySource<'a>],
}

impl<'a> StateRecovery<'a> {
    /// # Safety
    /// The binder schedules these exact plans in the restore Step, retaining
    /// them and their Mapping owners until all accepted work drains. Each
    /// Snapshot is from this Request and covers every affected live byte
    /// (including recurrent/history and draft regions). The plans target its
    /// actual canonical storage, including any required mirrors.
    pub unsafe fn prepare(
        id: &StepId,
        writes: &StepWrites<'a>,
        sources: &'a [RecoverySource<'a>],
    ) -> Result<Self> {
        if writes.status != WriteStatus::Unknown || id.get() == writes.step {
            return Err(Error::Stale);
        }
        let proof = Self {
            failed: writes.step,
            restore: id.get(),
            writes: writes.intents,
            sources,
        };
        proof.check_sources()?;
        Ok(proof)
    }

    fn check_sources(&self) -> Result<()> {
        let mut sources = self.sources.iter();
        for intent in self.writes {
            if intent.lease.writer() != Some(self.failed) {
                return Err(Error::Stale);
            }
            if intent.kind == WriteKind::AppendOnly {
                continue;
            }
            let source = sources.next().ok_or(Error::Invalid)?;
            let snapshot = source.snapshot;
            let frame = snapshot.frame();
            if source.handle != intent.work.handle
                || snapshot.version() != intent.lease.version()
                || !source.copies.restores(
                    snapshot.object(),
                    frame.payload,
                    frame.space.payload_bytes,
                )
            {
                return Err(Error::Stale);
            }
        }
        if sources.next().is_some() {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    pub fn finish(
        self,
        done: &CompletedStep<'_>,
        writes: &mut StepWrites<'a>,
    ) -> Result<AbortState> {
        if done.id() != self.restore
            || writes.status != WriteStatus::Unknown
            || writes.step != self.failed
            || !core::ptr::eq(writes.intents, self.writes)
        {
            return Err(Error::Stale);
        }
        self.check_sources()?;
        writes.release_writers();
        Ok(AbortState::Restored)
    }
}

/// Inputs a scheduler can use to seal a Step. A batch can contain both
/// predecessor rows and the new Requests' already leased inputs.
pub struct CommittedInputs<'a> {
    previous: Option<Predecessor<'a>>,
    known: Option<&'a StepWrites<'a>>,
}

struct Predecessor<'a> {
    output: &'a CompletedStep<'a>,
    state: &'a CommittedState<'a>,
}

/// Which actual Step warrants a row. A planner can match a deferred input
/// to the specific Step it waited for, separately from comparing its Version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommittedInputOrigin {
    Known { step: u64 },
    Predecessor { step: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommittedInput {
    pub version: Version,
    pub token: Option<u32>,
    pub origin: CommittedInputOrigin,
}

impl<'a> CommittedInputs<'a> {
    pub fn from_predecessor(
        output: &'a CompletedStep<'_>,
        state: &'a CommittedState<'_>,
    ) -> Result<Self> {
        if output.id() != state.step || output.batch().len() != state.rows.len() {
            return Err(Error::Stale);
        }
        for (work, row) in output.batch().iter().zip(&state.rows) {
            let version = row.lease.version();
            if row.lease.writer().is_some()
                || row.version != version
                || row.lease.handle() != work.handle
                || row.lease.request() != work.request
                || version.position != u64::from(work.position) + u64::from(row.kept)
                || version.checkpoint().is_err()
            {
                return Err(Error::Stale);
            }
        }
        Ok(Self {
            previous: Some(Predecessor { output, state }),
            known: None,
        })
    }

    pub fn from_known(writes: &'a StepWrites<'_>) -> Result<Self> {
        Self {
            previous: None,
            known: None,
        }
        .with_known(writes)
    }

    /// Add already leased inputs for independent Requests. Each Request
    /// has one source across the pending batch.
    pub fn with_known(mut self, writes: &'a StepWrites<'_>) -> Result<Self> {
        if writes.status != WriteStatus::Writing
            || self.known.is_some()
            || self.previous.as_ref().is_some_and(|previous| {
                previous.output.batch().iter().any(|work| {
                    writes
                        .intents
                        .iter()
                        .any(|intent| intent.work.handle == work.handle)
                })
            })
        {
            return Err(Error::Stale);
        }
        self.known = Some(writes);
        Ok(self)
    }

    /// Actual Version and optional next token. A no-output predecessor can
    /// advance state for the next known prompt chunk without sampling.
    pub fn for_request(&self, handle: Handle) -> Result<(Version, Option<u32>)> {
        let input = self.lookup(handle, None)?;
        Ok((input.version, input.token))
    }

    /// Resolve the row only if its Handle generation and Request number are
    /// both the ones the planner observed.
    pub fn for_work(&self, handle: Handle, request: u32) -> Result<(Version, Option<u32>)> {
        let input = self.input_for_work(handle, request)?;
        Ok((input.version, input.token))
    }

    pub fn input_for_work(&self, handle: Handle, request: u32) -> Result<CommittedInput> {
        self.lookup(handle, Some(request))
    }

    fn lookup(&self, handle: Handle, request: Option<u32>) -> Result<CommittedInput> {
        let matches = |work: &Work| {
            work.handle == handle && request.is_none_or(|request| work.request == request)
        };
        if let Some(previous) = &self.previous {
            if let Some(row) = previous.output.batch().iter().position(matches) {
                return Ok(CommittedInput {
                    version: previous.state.version(handle)?,
                    token: previous.output.token(row),
                    origin: CommittedInputOrigin::Predecessor {
                        step: previous.output.id(),
                    },
                });
            }
        }
        let writes = self.known.ok_or(Error::Stale)?;
        let intent = writes
            .intents
            .iter()
            .find(|intent| matches(&intent.work))
            .ok_or(Error::Stale)?;
        let version = intent.lease.version();
        if intent.lease.writer() != Some(writes.step)
            || version.position != u64::from(intent.work.position)
        {
            return Err(Error::Stale);
        }
        Ok(CommittedInput {
            version,
            token: intent.tokens.first().map(|token| *token as u32),
            origin: CommittedInputOrigin::Known { step: writes.step },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        memory::{KvPool, ObjectMemory, Range, Tier},
        model::program::{
            BindingSlot, LaunchOutcome, PreparedStep, StepDeps, StepDeviceSet, StepOutput,
            StepProgress,
        },
        step::{Completion, Node, Op, Posted, Ticket},
        Device,
    };

    struct Queue {
        ticket: Option<Ticket>,
        result: crate::Result<()>,
    }

    impl Device for Queue {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> crate::Result<Posted> {
            assert!(self.ticket.replace(ticket).is_none());
            Ok(Posted::Accepted)
        }

        fn poll(&mut self) -> crate::Result<Option<Completion>> {
            Ok(self.ticket.take().map(|ticket| Completion {
                ticket,
                result: self.result,
                busy_ns: 0,
            }))
        }
    }

    struct Output;
    impl StepOutput for Output {
        fn token(&self, row: usize) -> Option<u32> {
            (row == 0).then_some(31)
        }
    }

    #[test]
    fn kept_rows_publish_a_current_version_and_hybrid_failure_stays_held() {
        let mut memory = ObjectMemory::<16, 32>::new(201);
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
        let lease = pool.reserve(&mut memory, handle, 1, 4, 4).unwrap();
        unsafe { lease.initialize_after_fence() }.unwrap();

        let node = Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        };
        let slot = BindingSlot::new(1, 0, 1).unwrap();
        let batch = [Work {
            handle,
            request: 1,
            position: 0,
            token: 7,
            count: 3,
        }];
        let id = StepId::reserve().unwrap();
        let intents = [WriteIntent {
            work: batch[0],
            lease: &lease,
            tokens: &[7, 8, 9],
            kind: WriteKind::AppendOnly,
        }];
        let mut writes = StepWrites::begin(&id, &intents).unwrap();
        assert_eq!(
            CommittedInputs::from_known(&writes)
                .unwrap()
                .for_request(handle)
                .unwrap()
                .1,
            Some(7)
        );
        let known = CommittedInputs::from_known(&writes).unwrap();
        assert_eq!(known.for_work(handle, 1).unwrap().1, Some(7));
        assert_eq!(known.for_work(handle, 2), Err(Error::Stale));
        let prepared = unsafe {
            PreparedStep::<_, 1>::new(
                id,
                slot,
                &[node],
                &batch,
                StepDeps {
                    resources: (),
                    output: Some(&Output),
                },
            )
        }
        .unwrap();
        let mut queue = Queue {
            ticket: None,
            result: Ok(()),
        };
        let set = StepDeviceSet::new().unwrap();
        let mut devices: [&mut dyn Device; 1] = [&mut queue];
        let mut flight = match unsafe { prepared.launch(&set, &mut devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("expected acceptance"),
        };
        let StepProgress::Complete(done) = unsafe { flight.poll(&set, &mut devices) }.unwrap()
        else {
            panic!("the device delivered the exact success fence");
        };
        let committed = commit(&done, &mut writes, &[KeptRows { handle, count: 2 }]).unwrap();
        let input = CommittedInputs::from_predecessor(&done, &committed).unwrap();
        assert_eq!(input.for_request(handle).unwrap().0.position, 2);
        assert_eq!(input.for_request(handle).unwrap().0.history, [7, 8]);
        assert_eq!(input.for_request(handle).unwrap().1, Some(31));
        assert_eq!(input.for_work(handle, 1).unwrap().1, Some(31));
        assert_eq!(input.for_work(handle, 2), Err(Error::Stale));
        assert_eq!(
            input.for_request(Handle {
                generation: 2,
                ..handle
            }),
            Err(Error::Stale)
        );

        let new_handle = Handle {
            slot: 1,
            generation: 2,
        };
        let new_lease = pool.reserve(&mut memory, new_handle, 2, 4, 4).unwrap();
        unsafe { new_lease.initialize_after_fence() }.unwrap();
        let new_work = Work {
            handle: new_handle,
            request: 2,
            token: 45,
            count: 1,
            position: 0,
        };
        let new_intents = [WriteIntent {
            work: new_work,
            lease: &new_lease,
            tokens: &[45],
            kind: WriteKind::AppendOnly,
        }];
        let abandoned_id = StepId::reserve().unwrap();
        let mut abandoned = StepWrites::begin(&abandoned_id, &new_intents).unwrap();
        assert_eq!(
            abandoned.withdraw(&StepId::reserve().unwrap()),
            Err(Error::Stale)
        );
        assert_eq!(new_lease.writer(), Some(abandoned_id.get()));
        abandoned.withdraw(&abandoned_id).unwrap();
        assert_eq!(new_lease.writer(), None);
        assert_eq!(new_lease.version().position, 0);
        assert!(CommittedInputs::from_known(&abandoned).is_err());
        let next_id = StepId::reserve().unwrap();
        let mut mixed_writes = StepWrites::begin(&next_id, &new_intents).unwrap();
        let continued = Work {
            position: 2,
            count: 1,
            token: 31,
            ..batch[0]
        };
        let mixed_batch = [continued, new_work];
        let mixed_intents = [
            WriteIntent {
                work: continued,
                lease: &lease,
                tokens: &[31],
                kind: WriteKind::AppendOnly,
            },
            WriteIntent { ..new_intents[0] },
        ];
        {
            let mixed = CommittedInputs::from_predecessor(&done, &committed)
                .unwrap()
                .with_known(&mixed_writes)
                .unwrap();
            let previous = mixed.input_for_work(handle, 1).unwrap();
            assert_eq!(
                previous.origin,
                CommittedInputOrigin::Predecessor { step: done.id() }
            );
            assert_eq!(previous.version.position, 2);
            assert_eq!(previous.token, Some(31));
            let known = mixed.input_for_work(new_handle, 2).unwrap();
            assert_eq!(
                known.origin,
                CommittedInputOrigin::Known {
                    step: next_id.get()
                }
            );
            assert_eq!(known.version.position, 0);
            assert_eq!(known.token, Some(45));
            assert_eq!(mixed.input_for_work(new_handle, 1), Err(Error::Stale));
        }
        let other_id = StepId::reserve().unwrap();
        assert_eq!(
            mixed_writes.extend(&other_id, &mixed_intents),
            Err(Error::Stale)
        );
        assert_eq!(
            mixed_writes.extend(&next_id, &mixed_intents[..1]),
            Err(Error::Stale)
        );
        assert_eq!(lease.writer(), None);
        assert_eq!(new_lease.writer(), Some(next_id.get()));
        mixed_writes.extend(&next_id, &mixed_intents).unwrap();
        assert_eq!(lease.writer(), Some(next_id.get()));
        let cancelled = unsafe {
            PreparedStep::<_, 1>::new(
                next_id,
                slot,
                &[node],
                &mixed_batch,
                StepDeps {
                    resources: (),
                    output: None,
                },
            )
        }
        .unwrap()
        .withdraw();
        assert_eq!(
            abort(&cancelled.proof(), &mut mixed_writes),
            Ok(AbortState::Unchanged)
        );
        assert_eq!(lease.writer(), None);
        assert_eq!(new_lease.writer(), None);
        pool.release(&mut memory, new_lease).ok().unwrap();

        let next = StepId::reserve().unwrap();
        let next_batch = [Work {
            position: 2,
            token: 31,
            count: 1,
            ..batch[0]
        }];
        let next_intents = [WriteIntent {
            work: next_batch[0],
            lease: &lease,
            tokens: &[31],
            kind: WriteKind::RecurrentHistory,
        }];
        let mut next_writes = StepWrites::begin(&next, &next_intents).unwrap();
        assert_eq!(input.for_request(handle), Err(Error::Stale));
        let prepared = unsafe {
            PreparedStep::<_, 1>::new(
                next,
                slot,
                &[node],
                &next_batch,
                StepDeps {
                    resources: (),
                    output: None,
                },
            )
        }
        .unwrap();
        let mut failed = Queue {
            ticket: None,
            result: Err(crate::Error::Engine),
        };
        let set = StepDeviceSet::new().unwrap();
        let mut failed_devices: [&mut dyn Device; 1] = [&mut failed];
        let mut failed_flight = match unsafe { prepared.launch(&set, &mut failed_devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("expected acceptance"),
        };
        let StepProgress::Drained(drained) =
            unsafe { failed_flight.poll(&set, &mut failed_devices) }.unwrap()
        else {
            panic!("an error completion fenced the device");
        };
        assert_eq!(
            abort(&drained, &mut next_writes),
            Ok(AbortState::RetainedUnknown)
        );
        assert_eq!(lease.writer(), Some(drained.id()));
        assert!(CommittedInputs::from_predecessor(&done, &committed).is_err());
    }
}
