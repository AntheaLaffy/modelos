// SPDX-License-Identifier: MIT
//! One Engine GPU Op posts one already linked Program on an exclusive Channel.
//! This adapter routes exact Step tickets. It does not build model graphs,
//! publish Versions, wait, allocate, or turn several host posts into one post.
use super::program::{CoherentFlag, Timing};
use super::{
    channel::{Channel, Engine, PUSH_WORD_LIMIT},
    page_tables::Mapping,
};
use crate::resources::{
    Completion, Device, ExecutionError as Error, ExecutionResult as Result, Op, Posted, Producer,
    Release, Rows, Ticket, Work,
};
use crate::{memory::state::transfer::MappedRange, model::experts::ReadyDependency};
use core::cell::UnsafeCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub program: u64,
    pub segment: u32,
    pub bindings: u64,
}
/// A completely prepared Program and its retained operand mappings.
/// Construction is the platform/Program publisher's unsafe boundary. Actual
/// mappings, not nominal VA ranges or cached layout constants, stay borrowed.
pub struct Submission<'a> {
    timing: Option<Timing<'a>>,
    key: Key,
    needs_compute: bool,
    push: u64,
    words: u32,
    release: &'a UnsafeCell<u32>,
    value: u32,
    _mappings: &'a [&'a Mapping],
}
impl<'a> Submission<'a> {
    /// # Safety
    /// Commands and producer sources are initialized at their real CPU/device
    /// aliases and represented by these live mappings in this Channel's space.
    /// QMD/constants and data inputs are initialized before their first reader,
    /// either before post or by the Program's explicit producer dependencies. Cooperating CPU/CE writers may run only through
    /// the Program's explicit SYS release/acquire dependencies. Their producer
    /// Ops and success results belong to the SAME enclosing Step; an ordering
    /// flag is neither a producer-success receipt nor an Op completion.
    /// The linked Program's final SYS-membar release writes `value` to the GPU
    /// alias of `release`, a coherent/uncached CPU alias of a retained Object.
    /// The owner excludes unrelated writers while posted, and retains every
    /// producer, allocation, alias and mapping until all of that Step drains,
    /// including on cancellation,
    /// quarantine or dropping the adapter. A timeout is not a release fence.
    pub unsafe fn new(
        key: Key,
        push: u64,
        words: u32,
        release: &'a UnsafeCell<u32>,
        value: u32,
        mappings: &'a [&'a Mapping],
    ) -> Result<Self> {
        let end = push.checked_add(words as u64 * 4).ok_or(Error::Invalid)?;
        if push & 3 != 0
            || words == 0
            || words >= PUSH_WORD_LIMIT
            || end > 1 << 40
            || !mappings.iter().any(|m| {
                push >= m.virtual_address() && end <= m.virtual_address().saturating_add(m.bytes())
            })
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            timing: None,
            key,
            needs_compute: true,
            push,
            words,
            release,
            value,
            _mappings: mappings,
        })
    }
    /// An original transfer or host-control Program may run on either inherited engine role.
    /// # Safety
    /// All new() contracts hold, and commands contain no compute methods/QMDs.
    pub unsafe fn copy(
        key: Key,
        push: u64,
        words: u32,
        release: &'a UnsafeCell<u32>,
        value: u32,
        mappings: &'a [&'a Mapping],
    ) -> Result<Self> {
        let mut s = Self::new(key, push, words, release, value, mappings)?;
        s.needs_compute = false;
        Ok(s)
    }
    /// Declare a worker's peers using the actual flags consumed by this
    /// already recorded Program. Flag values order access; the Step still
    /// collects the worker result independently.
    /// # Safety
    /// The flags are the Program's declared producer and consumer operands.
    /// Keep their owners and the worker's data/source leases through the
    /// enclosing Step. The worker is the only producer of `release`.
    pub unsafe fn worker_dependency(
        &self,
        producer: Option<&CoherentFlag<'_>>,
        release: Option<&CoherentFlag<'_>>,
        rows: Rows,
    ) -> Result<ReadyDependency> {
        if rows.first.checked_add(rows.count).is_none() {
            return Err(Error::Invalid);
        }
        let bytes = u64::from(self.words) * 4;
        let push = self
            ._mappings
            .iter()
            .find_map(|mapping| {
                self.push
                    .checked_sub(mapping.virtual_address())
                    .and_then(|offset| MappedRange::new(mapping, offset, bytes).ok())
            })
            .ok_or(Error::Stale)?;
        for flag in producer.into_iter().chain(release) {
            let range = flag.range();
            if !range.is_retained_by(self._mappings)
                || range.overlaps(push)
                || self
                    .timing
                    .is_some_and(|timing| range.overlaps(timing.range()))
            {
                return Err(Error::Invalid);
            }
        }
        if producer
            .zip(release)
            .is_some_and(|(ready, done)| ready.range().overlaps(done.range()))
        {
            return Err(Error::Invalid);
        }
        let producer = producer.map_or(Ok(Producer::NONE), |flag| flag.cpu_producer())?;
        let release = release.map_or(Ok(Release::NONE), |flag| flag.cpu_release())?;
        let signal = self.release.get() as u64;
        if producer.address == signal
            || release.address == signal
            || (!producer.is_none() && producer.address == release.address)
        {
            return Err(Error::Invalid);
        }
        Ok(ReadyDependency {
            producer,
            release,
            rows,
        })
    }

    /// Attach the original Program's two reports, never a timer-based fence.
    /// # Safety
    /// The SAME commands write both reports before their final SYS release.
    /// cpu is the real coherent alias; no unrelated writer or reuse is allowed
    /// until that release, including when the Step is cancelled or uncertain.
    pub unsafe fn with_timing(mut self, timing: Timing<'a>) -> Result<Self> {
        let range = timing.range();
        if !self
            ._mappings
            .iter()
            .any(|m| core::ptr::eq(*m, range.mapping()))
            || range.address() < self.push + self.words as u64 * 4
                && self.push < range.address() + range.bytes()
        {
            return Err(Error::Invalid);
        }
        self.timing = Some(timing);
        Ok(self)
    }
    pub fn key(&self) -> Key {
        self.key
    }
    /// Whether the publisher's commands require the inherited compute role.
    /// A copy-only submission can use either role; this grants no channel lease.
    pub fn requires_compute(&self) -> bool {
        self.needs_compute
    }
}
/// Caller-charged ticket metadata; capacity is the actual Channel's FIFO depth.
#[derive(Clone, Copy)]
pub struct Flight {
    step: Option<Ticket>,
    native: u64,
    source: Source,
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    observed: Option<u32>,
}
#[derive(Clone, Copy)]
enum Source {
    Prepared,
    Copy,
    Static(usize),
}
impl Flight {
    pub const FREE: Self = Self {
        step: None,
        native: 0,
        source: Source::Prepared,
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        observed: None,
    };
}

/// Operation metadata ('a) and the original Channel resources ('c) have
/// independent borrows. Admission failure and hand-back preserve 'c exactly.
pub struct GpuDevice<'a, 'c> {
    last_duration_ns: Option<u64>,
    channel: Channel<'c>,
    submissions: &'a [Submission<'a>],
    prepared: Option<Submission<'a>>,
    copy: Option<Submission<'a>>,
    copy_channel: Option<Channel<'c>>,
    flights: &'a mut [Flight],
    quarantined: bool,
}
impl<'a, 'c> GpuDevice<'a, 'c> {
    /// `flights` is exclusive metadata storage from the owner's charged RAM
    /// Object. Admission errors return the original Channel without mutation.
    pub fn new(
        channel: Channel<'c>,
        submissions: &'a [Submission<'a>],
        flights: &'a mut [Flight],
    ) -> core::result::Result<Self, (Error, Channel<'c>)> {
        if channel.in_flight()
            || flights.len() != channel.depth()
            || submissions
                .iter()
                .any(|s| s.needs_compute && channel.engine() != Engine::Compute)
            || submissions
                .iter()
                .enumerate()
                .any(|(i, s)| submissions[..i].iter().any(|old| old.key == s.key))
        {
            return Err((Error::Invalid, channel));
        }
        flights.fill(Flight::FREE);
        Ok(Self {
            last_duration_ns: None,
            channel,
            submissions,
            prepared: None,
            copy: None,
            copy_channel: None,
            flights,
            quarantined: false,
        })
    }
    fn require_drained(&self) -> Result<()> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if self.flights.iter().any(|flight| flight.step.is_some()) || self.channel.in_flight() {
            return Err(Error::State);
        }
        Ok(())
    }

    /// Install the current owner-built Program on this SAME Device. A new
    /// round cannot replace accepted work or an uncertain Channel's resources.
    /// The unsafe Submission publisher retains its model/compiler/storage until
    /// clear_prepared succeeds after the actual final fence.
    pub fn prepare(&mut self, submission: Submission<'a>) -> Result<()> {
        self.require_drained()?;
        if submission.needs_compute && self.channel.engine() != Engine::Compute {
            return Err(Error::Invalid);
        }
        if self.submissions.iter().any(|old| old.key == submission.key)
            || self.copy.as_ref().is_some_and(|s| s.key == submission.key)
        {
            return Err(Error::Invalid);
        }
        self.prepared = Some(submission);
        Ok(())
    }
    /// Retain a separately backed transfer while the current compute Program
    /// is live. Its publisher keeps its own commands, release and operands;
    /// preparing it grants no readiness or completion to either Program.
    pub fn prepare_copy(&mut self, submission: Submission<'a>) -> Result<()> {
        self.require_copy_drained()?;
        if submission.needs_compute
            || self
                .prepared
                .as_ref()
                .is_some_and(|s| s.key == submission.key)
            || self.submissions.iter().any(|s| s.key == submission.key)
        {
            return Err(Error::Invalid);
        }
        self.copy = Some(submission);
        Ok(())
    }
    /// Return the transfer's recording storage only after its exact ticket
    /// has been collected. The compute Program may still be in flight.
    pub fn clear_copy(&mut self) -> Result<()> {
        self.require_copy_drained()?;
        self.copy = None;
        Ok(())
    }
    /// The independent transfer's retained recording, including before post.
    pub fn copy_prepared(&self) -> Option<&Submission<'a>> {
        self.copy.as_ref()
    }
    fn copy_flights(&self) -> impl Iterator<Item = &Flight> {
        self.flights
            .iter()
            .filter(|f| f.step.is_some() && matches!(f.source, Source::Copy))
    }
    pub(super) fn copy_in_flight(&self) -> usize {
        self.copy_flights().count()
    }
    fn require_copy_drained(&self) -> Result<()> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if self.copy_flights().next().is_some() {
            return Err(Error::State);
        }
        Ok(())
    }
    /// The copy-pool adapter retains the original lease and proves the same
    /// private space, exactly as for replace_channel. Compute may remain live.
    pub(super) unsafe fn attach_copy_channel(
        &mut self,
        channel: Channel<'c>,
    ) -> core::result::Result<(), (Error, Channel<'c>)> {
        if let Err(error) = self.require_copy_drained() {
            return Err((error, channel));
        }
        if self.copy_channel.is_some() || channel.in_flight() {
            return Err((Error::State, channel));
        }
        if channel.engine() != Engine::Copy {
            return Err((Error::Invalid, channel));
        }
        self.copy_channel = Some(channel);
        Ok(())
    }
    pub(super) fn take_copy_channel(&mut self) -> Result<Channel<'c>> {
        self.require_copy_drained()?;
        if self.copy_channel.as_ref().is_some_and(|channel| channel.in_flight()) {
            return Err(Error::State);
        }
        self.copy_channel.take().ok_or(Error::State)
    }
    pub fn clear_prepared(&mut self) -> Result<()> {
        self.require_drained()?;
        self.prepared = None;
        Ok(())
    }
    fn select_submission<'s>(
        prepared: &'s Option<Submission<'a>>,
        copy: &'s Option<Submission<'a>>,
        submissions: &'s [Submission<'a>],
        key: Key,
    ) -> Option<(&'s Submission<'a>, Source)> {
        prepared
            .iter()
            .map(|s| (s, Source::Prepared))
            .chain(copy.iter().map(|s| (s, Source::Copy)))
            .chain(submissions.iter().enumerate().map(|(i, s)| (s, Source::Static(i))))
            .find(|(submission, _)| submission.key == key)
    }

    /// Resolve a recorded Step node to the registered original engine role.
    pub(crate) fn requires_compute(&self, key: Key) -> Option<bool> {
        Self::select_submission(&self.prepared, &self.copy, self.submissions, key)
            .map(|(submission, _)| submission.requires_compute())
    }

    /// Device-clock duration from the last fenced Op's valid reports.
    pub fn last_duration_ns(&self) -> Option<u64> {
        self.last_duration_ns
    }
    pub fn depth(&self) -> usize {
        self.flights.len()
    }
    pub fn in_flight(&self) -> usize {
        self.flights.iter().filter(|f| f.step.is_some()).count()
    }
    pub fn release_word(&self) -> (*mut u32, u32) {
        let main = self.channel.release_word();
        if !main.0.is_null() {
            main
        } else {
            self.copy_channel
                .as_ref()
                .map_or(main, Channel::release_word)
        }
    }
    /// The Channel this device drives, borrowed for a caller that must keep
    /// ownership across posts. `into_channel` is the checked hand-back; this is
    /// for the case where something is still in flight and the ring must stay
    /// readable, so it does not consume the device.
    pub fn channel(&self) -> &Channel<'c> {
        &self.channel
    }
    /// The currently retained owner-built Program, before or after its post.
    pub fn prepared(&self) -> Option<&Submission<'a>> {
        self.prepared.as_ref()
    }
    /// Exchange drained channels without replacing this Device or its Step
    /// ticket metadata. Refusal returns the incoming channel unchanged.
    ///
    /// # Safety
    /// Both channels address the SAME retained GPU space as every submission
    /// and mapping. The caller retains the returned channel and all of its
    /// resources until it can be handed back to its original owner. Neither
    /// channel may be leased to another user while this Device owns it.
    pub unsafe fn replace_channel(
        &mut self,
        channel: Channel<'c>,
    ) -> core::result::Result<Channel<'c>, (Error, Channel<'c>)> {
        if let Err(error) = self.require_drained() {
            return Err((error, channel));
        }
        if channel.in_flight() {
            return Err((Error::State, channel));
        }
        if self
            .prepared
            .as_ref()
            .is_some_and(|s| s.needs_compute && channel.engine() != Engine::Compute)
        {
            return Err((Error::Invalid, channel));
        }
        Ok(core::mem::replace(&mut self.channel, channel))
    }
    /// Only actual completion permits returning the Channel to another owner.
    /// An uncertain device still owns every operand; recovery is outside Step.
    pub fn into_channel(self) -> core::result::Result<Channel<'c>, Self> {
        if self.require_drained().is_err() || self.copy_channel.is_some() {
            Err(self)
        } else {
            Ok(self.channel)
        }
    }
}
impl Device for GpuDevice<'_, '_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _batch: &[Work]) -> Result<Posted> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        let key = match *op {
            Op::Gpu {
                program,
                segment,
                bindings,
            } => Key {
                program,
                segment,
                bindings,
            },
            _ => return Err(Error::Invalid),
        };
        if ticket.step == 0 || self.flights.iter().any(|f| f.step == Some(ticket)) {
            return Err(Error::Stale);
        }
        let (submission, source) =
            Self::select_submission(&self.prepared, &self.copy, self.submissions, key)
                .ok_or(Error::Invalid)?;
        // A drained Device can borrow another inherited engine role. Check
        // the actual selected Program again before any device-visible store.
        let channel = match (source, self.copy_channel.as_mut()) {
            (Source::Copy, Some(channel)) => channel,
            _ => &mut self.channel,
        };
        if submission.needs_compute && channel.engine() != Engine::Compute {
            return Err(Error::Invalid);
        }
        let Some(slot) = self.flights.iter().position(|f| f.step.is_none()) else {
            return Ok(Posted::Busy);
        };
        // Post errors precede device visibility. Accepted tickets retire at the final release.
        let native = match unsafe {
            channel.post(
                submission.push,
                submission.words,
                submission.release.get(),
                submission.value,
            )
        } {
            Ok(ticket) => ticket,
            Err(super::Error::Busy) => return Ok(Posted::Busy),
            Err(_error) => {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                crate::log::note(b"ROLE_GPU_POST code=", &[
                    (b"", _error as u64),
                    (b" push=", submission.push),
                    (b" words=", u64::from(submission.words)),
                ]);
                return Err(Error::Engine);
            }
        };
        self.flights[slot] = Flight {
            step: Some(ticket),
            native,
            source,
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            observed: None,
        };
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        if submission.needs_compute && matches!(source, Source::Prepared) {
            let emit = if _batch.iter().any(|work| work.position == 0) { crate::log::note } else { crate::log::defer_note };
            emit(b"ROLE_GPU_POST accepted serial=", &[
                (b"", ticket.step), (b" op=", u64::from(ticket.op)), (b" put=", channel.put().into()),
                (b" native=", native), (b" expected=", submission.value.into()),
                (b" release_cpu=", submission.release.get() as u64),
            ]);
        }
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        for flight in self.flights.iter_mut() {
            let Some(ticket) = flight.step else { continue };
            // While a Copy flight exists, the copy channel cannot be
            // attached or returned. Other flights always use the main channel.
            let channel = match (flight.source, self.copy_channel.as_mut()) {
                (Source::Copy, Some(channel)) => channel,
                _ => &mut self.channel,
            };
            let (released, _observed) = channel.poll(flight.native).map_err(|_| {
                self.quarantined = true;
                Error::Quarantined
            })?;
            let submission = match flight.source {
                Source::Static(i) => self.submissions.get(i),
                Source::Prepared => self.prepared.as_ref(),
                Source::Copy => self.copy.as_ref(),
            };
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            if matches!(flight.source, Source::Prepared)
                && submission.is_some_and(|s| s.needs_compute)
                && flight.observed.replace(_observed) != Some(_observed)
            {
                let emit = if released { crate::log::defer_note } else { crate::log::note };
                emit(b"ROLE_GPU_RELEASE poll serial=", &[
                    (b"", ticket.step), (b" op=", ticket.op.into()), (b" native=", flight.native),
                    (b" observed=", _observed.into()), (b" released=", released.into()),
                ]);
            }
            if released {
                self.last_duration_ns = submission.and_then(|s| s.timing)
                    .and_then(|t| unsafe { t.elapsed_ns_after_fence() });
                *flight = Flight::FREE;
                return Ok(Some(Completion {
                    ticket, result: Ok(()), busy_ns: self.last_duration_ns.unwrap_or(0),
                }));
            }
        }
        Ok(None)
    }
}
