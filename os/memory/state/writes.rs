// SPDX-License-Identifier: MIT
//! Fenced state publication over the existing private KV writer and Version ABI.
use super::{commit_batch, kv::KvReservation, Commit, Version};
use crate::{
    memory::{Error, Result},
    model::program::{CompletedStep, DrainedProof, StepId},
    Handle, Work,
};
use alloc::vec::Vec;

/// Describes which previous state the bound Program can modify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteKind {
    /// The bound writer uses new rows or private shadow state.
    Private,
    /// A device may change bytes of the committed Version.
    InPlace,
}

pub struct WriteIntent<'a> {
    /// The exact scheduler Work retained by the Step.
    pub work: Work,
    pub lease: &'a KvReservation,
    /// Consumed input rows in Program order, including any known proposals
    /// placed after the Request's planned useful inputs.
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
        if intents.is_empty() {
            return Err(Error::Invalid);
        }
        let step = step.get();
        for (index, intent) in intents.iter().enumerate() {
            let work = intent.work;
            let rows = u32::try_from(intent.tokens.len()).map_err(|_| Error::Capacity)?;
            if intents[..index]
                .iter()
                .any(|i| i.work.handle == work.handle)
                || intent.lease.handle() != work.handle
                || intent.lease.request() != work.request
                || work.count == 0
                || rows < work.count
                || intent.tokens.iter().any(|&token| token < 0)
            {
                return Err(Error::Invalid);
            }
            intent.lease.check_begin(step, work.position, rows)?;
        }
        for intent in intents {
            intent
                .lease
                .begin_write(step, intent.work.position, intent.tokens.len() as u32)
                .expect("all writers were validated before claiming any");
        }
        Ok(Self {
            step,
            intents,
            status: WriteStatus::Writing,
        })
    }

    /// Give back writers for a candidate discarded before preparation.
    /// The matching StepId is still unconsumed, so no writer reached a device.
    pub fn withdraw(&mut self, step: &StepId) -> Result<()> {
        self.check(step.get(), None)?;
        self.release_writers(|_| true);
        self.status = WriteStatus::Settled;
        Ok(())
    }

    fn release_writers(&self, release: impl Fn(WriteKind) -> bool) {
        for intent in self.intents.iter().filter(|intent| release(intent.kind)) {
            unsafe { intent.lease.release_writer_after_fence(self.step) }
                .expect("proved exclusive writer");
        }
    }

    fn check(&self, step: u64, batch: Option<&[Work]>) -> Result<()> {
        if self.status != WriteStatus::Writing
            || self.step != step
            || batch.is_some_and(|batch| self.intents.len() != batch.len())
            || self.intents.iter().enumerate().any(|(index, intent)| {
                intent.lease.writer() != Some(step)
                    || batch.is_some_and(|batch| intent.work != batch[index])
            })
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
    lease: &'a KvReservation,
    version: Version,
}

/// Whole-batch publication of the actual Version for every writing Request.
pub struct CommittedState<'a> {
    first: CommittedRow<'a>,
    remaining: Vec<CommittedRow<'a>>,
}

impl CommittedState<'_> {
    /// Read the batch's Version while the Request still has it and no live writer.
    pub fn version_for(&self, handle: Handle, request: u32) -> Result<Version> {
        let row = core::iter::once(&self.first)
            .chain(&self.remaining)
            .find(|row| row.lease.handle() == handle && row.lease.request() == request)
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
    writes.check(done.id(), Some(done.batch()))?;
    if !done.was_accepted() || keep.len() != writes.intents.len() {
        return Err(Error::Invalid);
    }
    let count = u32::try_from(keep.len()).map_err(|_| Error::Capacity)?;
    let mut prepared = writes.intents.iter().zip(keep).map(|(intent, kept)| {
        if kept.handle != intent.work.handle {
            return Err(Error::Stale);
        }
        intent.lease.commit_item(done.id(), intent.tokens, kept.count)
    });
    let one_record;
    let batch_records;
    let records: &[Commit] = if count == 1 {
        one_record = [prepared.next().expect("one writer")?];
        &one_record
    } else {
        let mut batch = Vec::new();
        batch
            .try_reserve_exact(keep.len())
            .map_err(|_| Error::Capacity)?;
        for record in prepared {
            batch.push(record?);
        }
        batch_records = batch;
        &batch_records
    };
    let mut remaining = Vec::new();
    remaining
        .try_reserve_exact(keep.len().saturating_sub(1))
        .map_err(|_| Error::Capacity)?;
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
    let mut published = writes.intents.iter().map(|intent| {
        unsafe { intent.lease.release_writer_after_fence(done.id()) }
            .expect("proved exclusive writer");
        CommittedRow {
            lease: intent.lease,
            version: intent.lease.version(),
        }
    });
    let first = published.next().expect("a Step with writers has a first row");
    remaining.extend(published);
    writes.status = WriteStatus::Settled;
    Ok(CommittedState {
        first,
        remaining,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortState {
    /// The writer was never posted or only had access to uncommitted rows.
    Unchanged,
    /// A recurrent or draft writer may have modified the live Version's
    /// backing. Keep those writers and pins until actual recovery; the
    /// drained private writers have already been released.
    RetainedUnknown,
}

pub fn abort(drained: &DrainedProof<'_>, writes: &mut StepWrites<'_>) -> Result<AbortState> {
    writes.check(drained.id(), Some(drained.batch()))?;
    if drained.was_accepted()
        && writes
            .intents
            .iter()
            .any(|intent| intent.kind == WriteKind::InPlace)
    {
        writes.release_writers(|kind| kind == WriteKind::Private);
        writes.status = WriteStatus::Unknown;
        return Ok(AbortState::RetainedUnknown);
    }
    writes.release_writers(|_| true);
    writes.status = WriteStatus::Settled;
    Ok(AbortState::Unchanged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        memory::{KvBacking, KvPool, ObjectMemory, Range, Tier},
        model::program::{LaunchOutcome, PreparedStep},
        step::{Completion, Node, Op, Posted, Step, Ticket},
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
        let pool_backing = KvBacking::reserve(&mut memory, Tier::Ram, 4096, 4096, 32, 4).unwrap();
        let mut pool = KvPool::<8>::from_backing(&memory, pool_backing).unwrap();
        let handle = Handle {
            slot: 0,
            generation: 1,
        };
        let lease = pool.reserve(&mut memory, handle, crate::memory::state::KvDemand::new(1, 4, 4).unwrap()).unwrap();
        unsafe { lease.initialize_after_fence() }.unwrap();
        let other_handle = Handle {
            slot: 2,
            generation: 1,
        };
        let other_lease = pool.reserve(&mut memory, other_handle, crate::memory::state::KvDemand::new(3, 4, 4).unwrap()).unwrap();
        unsafe { other_lease.initialize_after_fence() }.unwrap();

        let node = Node {
            device: 0,
            op: Op::Gpu {
                program: 1,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        };
        let batch = [
            Work {
                handle,
                request: 1,
                position: 0,
                token: 7,
                count: 1,
            },
            Work {
                handle: other_handle,
                request: 3,
                position: 0,
                token: 11,
                count: 1,
            },
        ];
        let id = StepId::reserve_after(0).unwrap();
        let intents = [
            WriteIntent {
                work: batch[0],
                lease: &lease,
                tokens: &[7, 8, 9],
                kind: WriteKind::Private,
            },
            WriteIntent {
                work: batch[1],
                lease: &other_lease,
                tokens: &[11],
                kind: WriteKind::Private,
            },
        ];
        let output = [
            core::cell::UnsafeCell::new(31),
            core::cell::UnsafeCell::new(41),
        ];
        let mut writes = StepWrites::begin(&id, &intents).unwrap();
        // The successful verify keeps the original input and one proposal.
        let kept = [
            KeptRows { handle, count: 2 },
            KeptRows {
                handle: other_handle,
                count: 1,
            },
        ];
        let empty_step = Step::<1>::new(id.get(), &[], &batch).unwrap();
        let empty_done = unsafe { empty_step.retirement() }.unwrap().ok().unwrap();
        assert!(matches!(
            commit(&empty_done, &mut writes, &kept),
            Err(Error::Invalid)
        ));
        assert_eq!(lease.version().position, 0);
        assert_eq!(lease.writer(), Some(id.get()));
        let prepared = unsafe {
            PreparedStep::<_, 1>::new(
                id,
                &[node],
                &batch,
                (),
                Some(&output),
            )
        }
        .unwrap();
        let mut queue = Queue {
            ticket: None,
            result: Ok(()),
        };
        let mut devices: [&mut dyn Device; 1] = [&mut queue];
        let mut flight = match unsafe { prepared.launch(&mut devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("expected acceptance"),
        };
        let Some(Ok(done)) = unsafe { flight.poll(&mut devices) }.unwrap() else {
            panic!("the device delivered the exact success fence");
        };
        let committed = commit(&done, &mut writes, &kept).unwrap();
        let previous = committed.version_for(handle, 1).unwrap();
        assert_eq!(previous.position, 2);
        assert_eq!(previous.history, [7, 8]);
        assert_eq!(done.token(0), Some(31));
        assert_eq!(committed.version_for(handle, 2), Err(Error::Stale));
        assert_eq!(
            committed.version_for(
                Handle {
                    generation: 2,
                    ..handle
                },
                1,
            ),
            Err(Error::Stale)
        );

        let new_handle = Handle {
            slot: 1,
            generation: 2,
        };
        let new_lease = pool.reserve(&mut memory, new_handle, crate::memory::state::KvDemand::new(2, 4, 4).unwrap()).unwrap();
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
            kind: WriteKind::Private,
        }];
        let abandoned_id = StepId::reserve_after(0).unwrap();
        let mut abandoned = StepWrites::begin(&abandoned_id, &new_intents).unwrap();
        assert_eq!(
            abandoned.withdraw(&StepId::reserve_after(0).unwrap()),
            Err(Error::Stale)
        );
        assert_eq!(new_lease.writer(), Some(abandoned_id.get()));
        abandoned.withdraw(&abandoned_id).unwrap();
        assert_eq!(new_lease.writer(), None);
        assert_eq!(new_lease.version().position, 0);
        let next_id = StepId::reserve_after(0).unwrap();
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
                kind: WriteKind::Private,
            },
            WriteIntent { ..new_intents[0] },
        ];
        let mut next_writes = StepWrites::begin(&next_id, &mixed_intents).unwrap();
        let mut unposted = unsafe {
            PreparedStep::<_, 1>::new(
                next_id,
                &[node],
                &mixed_batch,
                (),
                None,
            )
            .unwrap()
        };
        let drained = unposted.withdraw();
        assert!(!drained.was_accepted());
        assert_eq!(
            abort(&drained, &mut next_writes),
            Ok(AbortState::Unchanged)
        );
        assert_eq!(lease.writer(), None);
        assert_eq!(new_lease.writer(), None);
        let next = StepId::reserve_after(0).unwrap();
        let next_intents = [
            WriteIntent {
                kind: WriteKind::InPlace,
                ..mixed_intents[0]
            },
            WriteIntent { ..mixed_intents[1] },
        ];
        let private_version = new_lease.version();
        let mut next_writes = StepWrites::begin(&next, &next_intents).unwrap();
        assert_eq!(committed.version_for(handle, 1), Err(Error::Stale));
        let prepared = unsafe {
            PreparedStep::<_, 1>::new(
                next,
                &[node],
                &mixed_batch,
                (),
                None,
            )
        }
        .unwrap();
        let mut failed = Queue {
            ticket: None,
            result: Err(crate::Error::Engine),
        };
        let mut failed_devices: [&mut dyn Device; 1] = [&mut failed];
        let mut failed_flight = match unsafe { prepared.launch(&mut failed_devices) } {
            LaunchOutcome::Accepted(flight) => flight,
            _ => panic!("expected acceptance"),
        };
        let Some(Err(drained)) = unsafe { failed_flight.poll(&mut failed_devices) }.unwrap()
        else {
            panic!("an error completion fenced the device");
        };
        assert_eq!(
            abort(&drained, &mut next_writes),
            Ok(AbortState::RetainedUnknown)
        );
        assert_eq!(lease.writer(), Some(drained.id()));
        assert_eq!(new_lease.writer(), None);
        assert_eq!(new_lease.version(), private_version);
        pool.release(&mut memory, new_lease).ok().unwrap();
        assert_eq!(committed.version_for(handle, 1), Err(Error::Stale));
        assert_eq!(committed.version_for(other_handle, 3).unwrap().position, 1);
        assert_eq!(done.token(1), Some(41));
    }
}
