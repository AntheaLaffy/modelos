// SPDX-License-Identifier: MIT
//! Retained hybrid passes and data-only peers in the engine's original Step.
use super::{kv_error, preparation::StepStorage, Native, Readback, RetainedRound};
use crate::{
    qwen3::{
        native::metadata::KvAssignment,
        program::{InputUpload, Product},
    },
    qwen3_5::{self, compile::Recipe, rounds::Rounds, speculation::Speculation, workspace::Buffer},
};
use core::{
    cell::{Cell, UnsafeCell},
    mem::MaybeUninit,
    sync::atomic::{AtomicU32, Ordering},
    task::Poll,
};
use modelos_core::{
    gpu::{
        self,
        program::{CoherentFlag, CopyOperands, CopySlot, Sequence, WorkerCopy},
    },
    memory::state::transfer::MappedRange,
    model::program::{PreparedProgramStep, RetiredStep, SlotLease, StepId},
    step::{Node, Op, Rows},
    Error, Phase, Result, Work,
};
const ROWS: usize = qwen3_5::arch::MTP_TARGET_ROWS as usize;
const FLAGS: usize = 4 * ROWS;
const EMPTY: Work = Work {
    handle: modelos_core::Handle {
        slot: 0,
        generation: 0,
    },
    request: 0,
    position: 0,
    count: 0,
    token: 0,
};
fn invalid(_: gpu::Error) -> Error {
    Error::Invalid
}
fn shape_rows(n: u32) -> Result<u32> {
    if n > 16 {
        qwen3_5::workspace::prompt_rows(n)
    } else {
        qwen3_5::workspace::padded_rows(n)
    }
    .map_err(invalid)
}
struct MtpRound<'a> {
    batch: &'a [Work],
    work: [Work; ROWS],
    serial: u64,
    phase: Phase,
    verify: bool,
    sampled: bool,
    keep: [u32; ROWS],
    answers: [u32; ROWS],
    next: [u32; ROWS],
    states: [Speculation; ROWS],
    prompt: [u32; ROWS],
    capacity: [u32; ROWS],
    known: [&'a [UnsafeCell<u32>]; ROWS],
    assignments: &'a [KvAssignment<'a>],
    target: Option<MappedRange<'a>>,
    previous: Option<MappedRange<'a>>,
    first_draft: u32,
}
impl<'a> MtpRound<'a> {
    fn room(&self, i: usize) -> u32 {
        self.capacity[i] - self.work[i].position - self.keep[i]
    }
    fn proposes(&self, i: usize) -> bool {
        self.work[i].position + self.keep[i] >= self.prompt[i] && self.room(i) >= 2
    }
    fn accept(&mut self, samples: &[u32; ROWS]) -> Result<()> {
        let mut row = 0;
        for i in 0..self.batch.len() {
            let w = self.work[i];
            let keep = if self.verify {
                qwen3_5::rounds::accepted_prefix(
                    &self.states[i].proposals(w.position, w.token)[..w.count as usize - 1],
                    &samples[row..row + w.count as usize],
                )
                .map_err(invalid)?
            } else {
                w.count
            };
            self.keep[i] = keep;
            let at = if self.verify { row } else { i };
            let end = w.position + keep;
            self.states[i].draft_count = 0;
            self.states[i].keep = 0;
            self.states[i].previous = if self.verify { keep } else { 0 };
            if end >= self.prompt[i] {
                self.answers[i] = samples[at];
                self.next[i] = samples[at + if self.verify { keep as usize - 1 } else { 0 }];
                if w.position >= self.prompt[i] {
                    self.states[i].kept_at = w.position;
                    self.states[i].keep = keep;
                    self.states[i].kept[..keep as usize]
                        .copy_from_slice(&samples[at..at + keep as usize]);
                }
            }
            row += w.count as usize;
        }
        Ok(())
    }
    fn second(&mut self, i: usize, sample: u32) {
        if self.proposes(i) {
            self.states[i].drafts_at = self.work[i].position + self.keep[i];
            self.states[i].draft_input = self.next[i];
            self.states[i].draft_count = (self.room(i) - 1).min(2);
            self.states[i].drafts = [self.first_draft, sample];
        }
    }
    fn prime_sample(&self, i: usize) -> bool {
        let w = self.work[i];
        let end = w.position + w.count;
        (self.verify && w.count > 1) || (end >= self.prompt[i] && self.capacity[i] - end >= 2)
    }
    fn second_pass(&self, i: usize) -> bool {
        let w = self.work[i];
        let end = w.position + w.count;
        end < self.capacity[i]
            && ((self.verify && w.count > 1)
                || (end >= self.prompt[i] && self.capacity[i] - end >= 3))
    }
    fn signature(&self) -> (u32, [u64; ROWS]) {
        let mut rows = [0; ROWS];
        for (i, w) in self.work[..self.batch.len()].iter().enumerate() {
            rows[i] = u64::from(w.count)
                | (u64::from(w.position + w.count >= self.prompt[i]) << 32)
                | (u64::from(self.prime_sample(i)) << 33)
                | (u64::from(self.second_pass(i)) << 34)
                | (if w.position == 0 {
                    u64::from(w.handle.slot) + 1
                } else {
                    0
                }) << 40;
        }
        (
            u32::from(self.phase == Phase::Decode) | (u32::from(self.verify) << 1),
            rows,
        )
    }
}
#[derive(Clone, Copy)]
enum Pass {
    Target,
    Prime(usize),
    Second(usize),
}
struct Flight<'a> {
    round: MtpRound<'a>,
    rounds: Rounds<'a>,
    output: &'a [UnsafeCell<i64>],
    output_range: MappedRange<'a>,
    receipt: &'a [UnsafeCell<i64>],
    copy: Option<WorkerCopy<'a, 'a>>,
    lease: Option<gpu::copy::Lease<'a>>,
    operands: *mut CopyOperands,
    max_copies: usize,
    next_peer: usize,
    pending: Option<usize>,
    stages: [Pass; 1 + 2 * ROWS],
    stage_count: usize,
    copy_posts: u32,
    copy_bytes: u64,
}
impl<'a> Flight<'a> {
    fn samples(&self, bank: usize, count: usize) -> Result<[u32; ROWS]> {
        let mut samples = [0; ROWS];
        let cells = self
            .output
            .get(bank * ROWS..bank * ROWS + count)
            .ok_or(Error::Capacity)?;
        Readback::validate_cells(cells, self.rounds.model.facts().vocab)?;
        Readback::read_cells(cells, &mut samples[..count]);
        Ok(samples)
    }
    fn collect(&mut self, index: usize) -> Result<()> {
        match self.stages[index] {
            Pass::Target => {
                let count = if self.round.verify {
                    self.round.work[..self.round.batch.len()]
                        .iter()
                        .map(|w| w.count as usize)
                        .sum()
                } else {
                    self.round.batch.len()
                };
                let samples = if self.round.sampled {
                    self.samples(0, count)?
                } else {
                    [0; ROWS]
                };
                self.round.accept(&samples)?;
                // The target's initial COPY is fenced before this peer. Its
                // now-unused row snapshot becomes the batch-ordered pending
                // input receipt. Later passes upload from the metadata port,
                // not from this snapshot. The CPU peer's real ticket covers
                // these stores as well as accept/keep and selected COPY.
                for (cell, &token) in self.receipt.iter().zip(&self.round.next) {
                    unsafe {
                        core::ptr::write_volatile(cell.get(), i64::from(token));
                    }
                }
            }
            Pass::Prime(i) => {
                let n = self.round.keep[i];
                self.round.first_draft = if self.round.proposes(i) {
                    self.samples(1, if n > 16 { 1 } else { n as usize })?
                        [if n > 16 { 0 } else { n as usize - 1 }]
                } else {
                    0
                };
                if !matches!(self.stages.get(index+1).filter(|_|index+1<self.stage_count),Some(Pass::Second(j)) if *j==i)
                {
                    self.round.second(i, 0);
                }
            }
            Pass::Second(i) => {
                let token = if self.round.proposes(i) && self.round.room(i) >= 3 {
                    self.samples(2, 1)?[0]
                } else {
                    0
                };
                self.round.second(i, token);
            }
        }
        Ok(())
    }
    fn data(&mut self, peer: usize) -> Result<usize> {
        self.collect(peer)?;
        if peer + 1 == self.stage_count {
            return Ok(0);
        }
        let pass = self.stages[peer + 1];
        let (i, prime) = match pass {
            Pass::Prime(i) => (i, true),
            Pass::Second(i) => (i, false),
            Pass::Target => return Err(Error::State),
        };
        let w = self.round.work[i];
        let count = if prime { self.round.keep[i] } else { 1 };
        let position = w.position + if prime { 0 } else { self.round.keep[i] };
        let mut ids = [0; qwen3_5::workspace::PROMPT_WAVE_ROWS as usize];
        for t in 0..count as usize {
            ids[t] = if !prime {
                self.round.first_draft
            } else if t + 1 < count as usize {
                unsafe { core::ptr::read_volatile(self.round.known[i][t + 1].get()) }
            } else {
                self.round.next[i]
            };
        }
        let source = if prime {
            let first: u64 = self.round.work[..i]
                .iter()
                .map(|w| u64::from(w.count))
                .sum();
            self.round
                .target
                .ok_or(Error::State)?
                .sub(
                    first * self.rounds.geometry().hidden_row_bytes(),
                    u64::from(count) * self.rounds.geometry().hidden_row_bytes(),
                )
                .map_err(invalid)?
        } else {
            self.round.previous.ok_or(Error::State)?
        };
        let bank = if prime { 1 } else { 2 };
        let output = self
            .output_range
            .sub((bank * ROWS * 8) as u64, (ROWS * 8) as u64)
            .map_err(invalid)?;
        let draft = unsafe {
            self.rounds.prepare_draft(
                Work {
                    position,
                    count,
                    token: ids[0],
                    ..w
                },
                &self.round.assignments[i..i + 1],
                &ids[..count as usize],
                self.round.serial,
                output,
                shape_rows(if prime { w.count } else { 1 })?,
            )
        }
        .map_err(invalid)?;
        let hidden = draft.hidden;
        self.round.previous = Some(
            draft
                .wave
                .scratch
                .get(Buffer::Hidden)
                .map_err(invalid)?
                .sub(
                    u64::from(count - 1) * self.rounds.geometry().hidden_row_bytes(),
                    self.rounds.geometry().hidden_row_bytes(),
                )
                .map_err(invalid)?,
        );
        let mut copies = 0;
        let operands = self.operands;
        let maximum = self.max_copies;
        let mut append = |command: qwen3_5::commands::Command<'_>| -> gpu::Result<()> {
            let qwen3_5::commands::Command::Copy {
                source,
                destination,
                bytes,
            } = command
            else {
                return Err(gpu::Error::Invalid);
            };
            if copies == maximum {
                return Err(gpu::Error::Bounds);
            }
            unsafe {
                operands.add(copies).write(CopyOperands {
                    source,
                    destination,
                    bytes,
                });
            }
            copies += 1;
            Ok(())
        };
        if prime && self.round.verify {
            self.rounds
                .geometry()
                .promote_mtp(
                    self.rounds.model.schema(),
                    self.rounds.state,
                    &[(w.handle.slot, self.round.keep[i])],
                    &mut append,
                )
                .map_err(invalid)?;
        }
        if source.address() != hidden.address() {
            append(qwen3_5::commands::Command::Copy {
                source: source.address(),
                destination: hidden.address(),
                bytes: u32::try_from(source.bytes()).map_err(|_| Error::Capacity)?,
            })
            .map_err(invalid)?;
        }
        Ok(copies)
    }
}
// The Context owns these AP-facing objects at fixed charged addresses.
pub(crate) struct MtpWorker<'a> {
    queue: UnsafeCell<modelos_core::engine::CpuQueue<1>>,
    mailbox: UnsafeCell<Option<Flight<'a>>>,
    kernel: UnsafeCell<Option<MtpKernel<'a>>>,
    assignment: UnsafeCell<Option<modelos_core::engine::cpu::dispatch::Assignment<'a, 'a>>>,
    stopping: Cell<bool>,
    published: Cell<bool>,
    flags: UnsafeCell<[MaybeUninit<CoherentFlag<'a>>; FLAGS]>,
    flag_refs: UnsafeCell<[MaybeUninit<&'a CoherentFlag<'a>>; FLAGS]>,
    protected: UnsafeCell<[MaybeUninit<MappedRange<'a>>; 8]>,
}
struct MtpKernel<'a> {
    mailbox: &'a UnsafeCell<Option<Flight<'a>>>,
}
impl modelos_core::engine::CpuKernels for MtpKernel<'_> {
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Poll<Result<()>> {
        let result = (|| {
            let flight = unsafe { (&mut *self.mailbox.get()).as_mut() }.ok_or(Error::State)?;
            if args != flight.round.serial
                || kernel != flight.next_peer as u64 + 1
                || rows.first != 0
                || rows.count as usize != flight.round.batch.len()
            {
                return Err(Error::Stale);
            }
            // A refused post retains both the selected metadata and COPY
            // operands. Retrying the same CPU descriptor must not accept or
            // mutate the round a second time.
            if flight.pending.is_none() {
                let count = flight.data(flight.next_peer)?;
                if count != 0 {
                    flight.pending = Some(count);
                }
            }
            if let Some(count) = flight.pending {
                if count != 0 {
                    let operands = unsafe { core::slice::from_raw_parts(flight.operands, count) };
                    match flight.copy.as_mut().ok_or(Error::State)?.post(operands) {
                        Ok(()) => {}
                        Err(gpu::Error::Busy) => return Ok(Poll::Pending),
                        Err(error) => return Err(invalid(error)),
                    }
                    flight.copy_posts += 1;
                    flight.copy_bytes += operands
                        .iter()
                        .map(|copy| u64::from(copy.bytes))
                        .sum::<u64>();
                    flight.pending = Some(0);
                }
                match flight.copy.as_mut().ok_or(Error::State)?.poll() {
                    Poll::Pending => return Ok(Poll::Pending),
                    Poll::Ready(result) => result?,
                }
                flight.pending = None;
            }
            flight.next_peer += 1;
            Ok(Poll::Ready(Ok(())))
        })();
        // Failed metadata cannot release a live GPU consumer. Pending COPY
        // stays the same CPU descriptor; only its exact fence publishes X.
        result.unwrap_or(Poll::Ready(Err(Error::Quarantined)))
    }
}
impl<'a> MtpWorker<'a> {
    pub(crate) const fn new() -> Self {
        Self {
            queue: UnsafeCell::new(modelos_core::engine::CpuQueue::new()),
            mailbox: UnsafeCell::new(None),
            kernel: UnsafeCell::new(None),
            assignment: UnsafeCell::new(None),
            stopping: Cell::new(false),
            published: Cell::new(false),
            flags: UnsafeCell::new([const { MaybeUninit::uninit() }; FLAGS]),
            flag_refs: UnsafeCell::new([const { MaybeUninit::uninit() }; FLAGS]),
            protected: UnsafeCell::new([const { MaybeUninit::uninit() }; 8]),
        }
    }
    pub(crate) unsafe fn bind(
        &'a self,
        _vocab: u32,
    ) -> Result<modelos_core::engine::CpuDevice<'a, 1>> {
        if (*self.assignment.get()).is_some() {
            return Err(Error::State);
        }
        if modelos_core::engine::cpu::dispatch::online_workers() == 0 {
            return Err(Error::Capacity);
        }
        let kernel = (*self.kernel.get()).insert(MtpKernel {
            mailbox: &self.mailbox,
        });
        let (device, assignment) = modelos_core::engine::cpu::dispatch::Assignment::with_kernels(
            &mut *self.queue.get(),
            kernel,
        )?;
        *self.assignment.get() = Some(assignment);
        Ok(device)
    }
    pub(crate) unsafe fn publish(&self) -> Result<()> {
        (&*self.assignment.get())
            .as_ref()
            .ok_or(Error::State)?
            .publish(1)?;
        self.published.set(true);
        #[cfg(all(feature = "kernel", target_os = "none"))]
        modelos_core::platform::processor::wake(1).map_err(|_| Error::Engine)?;
        Ok(())
    }
    pub(crate) fn stop(&self) -> Result<()> {
        if !self.published.get() {
            return Ok(());
        }
        let assignment = unsafe { (&*self.assignment.get()).as_ref() }.ok_or(Error::State)?;
        if !self.stopping.get() {
            unsafe { assignment.stop() }?;
            self.stopping.set(true);
        }
        if assignment.is_stopped() {
            Ok(())
        } else {
            Err(Error::State)
        }
    }
    unsafe fn flags(
        &'a self,
        range: MappedRange<'a>,
        cpu: *mut u8,
        offset: usize,
        count: usize,
    ) -> Result<&'a [&'a CoherentFlag<'a>]> {
        for i in 0..count {
            let atom = &*cpu.add(offset + 4 * i).cast::<AtomicU32>();
            atom.store(0, Ordering::Release);
            let flag = &*(*self.flags.get())[i].write(
                CoherentFlag::after_prepare(
                    range.sub((offset + 4 * i) as u64, 4).map_err(invalid)?,
                    atom,
                    1,
                )
                .map_err(invalid)?,
            );
            (*self.flag_refs.get())[i].write(flag);
        }
        Ok(core::slice::from_raw_parts(
            self.flag_refs.get().cast::<&CoherentFlag>(),
            count,
        ))
    }
    pub(super) fn active(&self) -> bool {
        unsafe { (&*self.mailbox.get()).is_some() }
    }

    unsafe fn reclaim_copy(&self) -> Result<()> {
        let Some(flight) = (&mut *self.mailbox.get()).as_mut() else {
            return Ok(());
        };
        if let Some(copy) = flight.copy.take() {
            match copy.into_parts() {
                Ok((taken, _words)) => flight
                    .lease
                    .as_mut()
                    .ok_or(Error::State)?
                    .restore(taken)
                    .unwrap_or_else(|_| unreachable!("original COPY checkout")),
                Err(copy) => {
                    flight.copy = Some(copy);
                    return Err(Error::Quarantined);
                }
            }
        }
        Ok(())
    }
    unsafe fn clear(&self) -> Result<()> {
        self.reclaim_copy()?;
        if let Some(flight) = (&mut *self.mailbox.get()).as_mut() {
            if let Some(lease) = flight.lease.take() {
                if let Err(lease) = lease.release() {
                    flight.lease = Some(lease);
                    return Err(Error::Quarantined);
                }
            }
        }
        *self.mailbox.get() = None;
        Ok(())
    }
}
impl<'a> Native<'a> {
    pub(super) fn uses_mtp(&self) -> bool {
        self.compiler.hybrid.is_some_and(|r| r.geometry().has_mtp())
    }
    pub(super) fn mtp_rows(&self, work: Work, spare: &mut usize) -> Result<u32> {
        let state = self.compiler.inputs.speculation(work)?;
        let capacity = self
            .compiler
            .inputs
            .reservation(work)?
            .capacity()
            .saturating_sub(1 + work.position);
        let extra = state
            .proposals(work.position, work.token)
            .len()
            .min(*spare)
            .min(capacity.saturating_sub(1) as usize);
        *spare -= extra;
        Ok(1 + extra as u32)
    }
    /// All original passes are recorded before the Step is accepted. Peers
    /// subsequently publish only metadata, keep counts and selected data COPY.
    pub(super) fn prepare_mtp_program(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: StepId,
        plan: (
            modelos_core::engine::policy::batch::PendingStep<'_>,
            SlotLease<'a, 'a>,
        ),
        checkout: &mut dyn FnMut() -> Option<gpu::copy::Lease<'a>>,
    ) -> Result<PreparedProgramStep<'a>> {
        if !self.is_idle() || batch.is_empty() || batch.len() > ROWS {
            return Err(Error::State);
        }
        let worker = self.compiler.mtp_worker.ok_or(Error::State)?;
        if unsafe { (&*worker.mailbox.get()).is_some() } || worker.stopping.get() {
            return Err(Error::State);
        }
        let serial = id.get();
        let result = unsafe { self.prepare_mtp_program_inner(phase, batch, id, plan, checkout) };
        if result.is_err() && self.retained.is_none() && self.device.in_flight() == 0 {
            self.device.clear_prepared()?;
            unsafe { worker.clear() }?;
            for a in self.compiler.inputs.assignments() {
                if a.reservation().writer() == Some(serial) {
                    unsafe { a.reservation().release_writer_after_fence(serial) }
                        .map_err(kv_error)?;
                }
            }
            unsafe { self.compiler.inputs.clear_assignments() };
        }
        result
    }
    unsafe fn prepare_mtp_program_inner(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: StepId,
        (pending, slot): (
            modelos_core::engine::policy::batch::PendingStep<'_>,
            SlotLease<'a, 'a>,
        ),
        checkout: &mut dyn FnMut() -> Option<gpu::copy::Lease<'a>>,
    ) -> Result<PreparedProgramStep<'a>> {
        let worker = self.compiler.mtp_worker.ok_or(Error::State)?;
        let preparation = self.compiler.stable_preparation.ok_or(Error::State)?;
        let rounds = self.compiler.hybrid.ok_or(Error::State)?;
        let mut round = MtpRound {
            batch,
            work: [EMPTY; ROWS],
            serial: id.get(),
            phase,
            verify: false,
            sampled: false,
            keep: [0; ROWS],
            answers: [0; ROWS],
            next: [0; ROWS],
            states: [Speculation::EMPTY; ROWS],
            prompt: [0; ROWS],
            capacity: [0; ROWS],
            known: [&[]; ROWS],
            assignments: &[],
            target: None,
            previous: None,
            first_draft: 0,
        };
        let mut decode = 0;
        for (i, &w) in batch.iter().enumerate() {
            self.compiler.inputs.validate_work(w)?;
            let prompt = self.compiler.inputs.prompt(w)?;
            round.prompt[i] = u32::try_from(prompt.len()).map_err(|_| Error::Capacity)?;
            round.capacity[i] = self.compiler.inputs.reservation(w)?.capacity();
            let rows = pending.target_rows(w.handle, w.request)?;
            if phase == Phase::Decode {
                self.compiler.inputs.stage_candidates(w, rows)?;
                round.verify |= rows > 1;
            } else if rows != w.count {
                return Err(Error::Stale);
            }
            let input = Work { count: rows, ..w };
            round.work[i] = input;
            round.states[i] = self.compiler.inputs.speculation(w)?;
            round.known[i] = self.compiler.inputs.round_tokens(input)?;
            let end = input.position + input.count;
            round.next[i] = prompt.get(end as usize).copied().unwrap_or(0);
            round.sampled |= end >= round.prompt[i];
            decode += u32::from(w.position >= round.prompt[i]);
        }
        let assignments = self
            .compiler
            .inputs
            .prepare_assignments(batch, rounds.kv())?;
        round.assignments = assignments;
        let (readback, output) = preparation.slot_readback(&slot)?;
        if output.len() < ROWS * 3 {
            return Err(Error::Capacity);
        }
        let bank = |i: usize| {
            readback
                .sub((i * ROWS * 8) as u64, (ROWS * 8) as u64)
                .map_err(invalid)
        };
        let mut tokens = [0; ROWS];
        let mut previous = [None; ROWS];
        let mut rows = 0;
        for i in 0..batch.len() {
            if round.verify {
                for cell in round.known[i] {
                    tokens[rows] = core::ptr::read_volatile(cell.get());
                    rows += 1;
                }
                previous[i] = (round.states[i].previous != 0).then_some(round.states[i].previous);
            }
        }
        let mut target = rounds
            .prepare_target(
                &round.work[..batch.len()],
                self.compiler.inputs.words(),
                assignments,
                decode,
                bank(0)?,
                round.verify.then_some(qwen3_5::metadata::Verification {
                    tokens: &tokens[..rows],
                    previous: &previous[..batch.len()],
                }),
                None,
            )
            .map_err(invalid)?;
        let wave = match &mut target.wave {
            qwen3_5::rounds::Recipe::Decode(w) => w,
            qwen3_5::rounds::Recipe::Prompt(p) => &mut p.wave,
        };
        // These kernels already consume valid/total_rows. Pad their launch
        // bound while keeping the same per-Step causal tables and chunk plan.
        if wave.inputs.summary.partition {
            let tile = rounds
                .model
                .compiled()
                .map_err(invalid)?
                .attention(round.verify)
                .map_err(invalid)?
                .1;
            let partials = wave.scratch.rows() * rounds.model.facts().attention_maximum;
            let blocks = partials
                * (rounds.model.facts().query_heads / rounds.model.facts().kv_heads).div_ceil(tile);
            if u64::from(blocks) > wave.inputs.tables.valid.bytes() {
                return Err(Error::Capacity);
            }
            wave.inputs.summary.partial_rows = partials;
            wave.inputs.summary.blocks = blocks;
        }
        round.target = Some(wave.scratch.get(Buffer::MtpTarget).map_err(invalid)?);
        let metadata_bytes = u32::try_from(rounds.metadata.bytes()).map_err(|_| Error::Capacity)?;
        let (source, cpu) = preparation.slot_rows(&slot)?;
        let upload = rounds
            .metadata
            .copy_source_into(source, cpu, metadata_bytes)
            .map_err(invalid)?;
        if cpu.len() < batch.len() * 8 || cpu.as_ptr() as usize % 8 != 0 {
            return Err(Error::Capacity);
        }
        let receipt =
            core::slice::from_raw_parts(cpu.as_ptr().cast::<UnsafeCell<i64>>(), batch.len());
        let mut stages = [Pass::Target; 1 + 2 * ROWS];
        let mut stage_count = 1;
        if batch.len() < ROWS || round.verify {
            for i in 0..batch.len() {
                stages[stage_count] = Pass::Prime(i);
                stage_count += 1;
                if round.second_pass(i) {
                    stages[stage_count] = Pass::Second(i);
                    stage_count += 1;
                }
            }
        }
        let peers = if stage_count == 1 { 1 } else { stage_count - 1 };
        let flag_count = if stage_count == 1 { 0 } else { 2 * peers };
        let max_copies = 2 * rounds.geometry().layer_counts()[0] as usize + 2;
        if max_copies > preparation.worker_copy_max() {
            return Err(Error::Capacity);
        }
        let capacity = rounds.model.facts().batch as usize;
        let layout = StepStorage::new(1 + 2 * capacity, 4 * capacity, max_copies)?;
        let (extra, extra_cpu) = preparation.step_storage(&slot, &layout)?;
        let flags = worker.flags(extra, extra_cpu, layout.flags, flag_count)?;
        let mut port_operands = [CopyOperands {
            source: upload.source.address(),
            destination: upload.destination.address(),
            bytes: metadata_bytes,
        }; ROWS + 1];
        let mut count = 1;
        let mut row = 0;
        for i in 0..batch.len() {
            let w = round.work[i];
            let columns = if round.verify { w.count } else { 1 };
            for column in 0..columns {
                let index = if round.verify {
                    row + column
                } else {
                    row + w.count - 1
                };
                let destination = rounds
                    .geometry()
                    .mtp_row(
                        rounds.model.schema(),
                        rounds.state,
                        w.handle.slot,
                        column,
                        qwen3_5::state::MtpField::TargetHidden,
                    )
                    .map_err(invalid)?;
                port_operands[count] = CopyOperands {
                    source: round.target.unwrap().address()
                        + u64::from(index) * rounds.geometry().hidden_row_bytes(),
                    destination: destination.address(),
                    bytes: destination.bytes() as u32,
                };
                count += 1;
            }
            row += w.count;
        }
        let signature = round.signature();
        // Claim all target writers before preparing any declared draft data.
        for (w, a) in round.work[..batch.len()].iter().zip(assignments) {
            a.reservation()
                .check_begin(round.serial, w.position, w.count)
                .map_err(kv_error)?;
        }
        for (w, a) in round.work[..batch.len()].iter().zip(assignments) {
            a.reservation()
                .begin_write(round.serial, w.position, w.count)
                .map_err(kv_error)?;
        }
        let idle = self.compiler.idle.as_ref().ok_or(Error::State)?;
        let windows = gpu::entry::DriverWindows {
            shared: idle.storage.windows.shared,
            local: idle.storage.windows.local,
        };
        let local = idle.storage.local;
        let program = match preparation.hybrid_program(signature)? {
            Some(program) => program,
            None => {
                preparation.recycle_template();
                let (mut storage, relocations) = preparation.slot_recording_storage(
                    &slot,
                    gpu::entry::DriverWindows {
                        shared: windows.shared,
                        local: windows.local,
                    },
                    local,
                    self.device.channel().views() > 1,
                )?;
                let protected = storage.ranges();
                let timing = storage.timing;
                // Worker flags must be declared before the descriptor-upload
                // packet. Storage::record has already emitted that packet.
                let mut sequence = Sequence::new(
                    &mut *storage.descriptor_bytes,
                    storage.descriptors.address(),
                    &mut *storage.push_words,
                    &storage.windows,
                    &storage.local,
                    storage.signal.address(),
                    storage.value,
                    storage.initialize_context,
                )
                .map_err(invalid)?
                .with_relocations(relocations);
                if !flags.is_empty() {
                    sequence.declare_worker_flags(flags).map_err(invalid)?;
                }
                if let Some(source) = storage.descriptor_source {
                    sequence
                        .upload_descriptors(source.address())
                        .map_err(invalid)?;
                }
                if let Some(timing) = timing {
                    sequence
                        .time_interval(timing.range().address())
                        .map_err(invalid)?;
                }
                let recipe = match &target.wave {
                    qwen3_5::rounds::Recipe::Decode(w) => Recipe::Decode(w),
                    qwen3_5::rounds::Recipe::Prompt(p) => Recipe::Prompt(p),
                };
                let mut ports = [MaybeUninit::<CopySlot>::uninit(); ROWS + 1];
                let (_, used) = rounds
                    .model
                    .append_recipe(
                        recipe,
                        self.compiler.registry,
                        &mut sequence,
                        batch,
                        &round.work[..batch.len()],
                        self.compiler.mappings,
                        round.sampled,
                        Some(InputUpload {
                            source: upload.source,
                            destination: upload.destination,
                            bytes: metadata_bytes,
                        }),
                        true,
                        protected.clone(),
                        readback,
                        &mut ports,
                        if !round.sampled && !flags.is_empty() {
                            Some(flags[0])
                        } else {
                            None
                        },
                    )
                    .map_err(invalid)?;
                if used != count {
                    return Err(Error::State);
                }
                for (peer, pass) in stages[1..stage_count].iter().copied().enumerate() {
                    if peer != 0 || round.sampled {
                        sequence.publish(flags[2 * peer]).map_err(invalid)?;
                    }
                    sequence
                        .wait_external(flags[2 * peer + 1])
                        .map_err(invalid)?;
                    let (i, prime) = match pass {
                        Pass::Prime(i) => (i, true),
                        Pass::Second(i) => (i, false),
                        Pass::Target => unreachable!(),
                    };
                    let w = round.work[i];
                    let sample = round.prime_sample(i);
                    let n = if prime { w.count } else { 1 };
                    let input = Work {
                        position: w.position + if prime { 0 } else { w.count },
                        count: n,
                        token: 0,
                        ..w
                    };
                    let zeros = [0; qwen3_5::workspace::PROMPT_WAVE_ROWS as usize];
                    let mut draft = rounds
                        .prepare_draft(
                            input,
                            &assignments[i..i + 1],
                            &zeros[..n as usize],
                            round.serial,
                            bank(if prime { 1 } else { 2 })?,
                            shape_rows(n)?,
                        )
                        .map_err(invalid)?;
                    if draft.wave.inputs.summary.partition {
                        return Err(Error::State);
                    }
                    let tile = rounds
                        .model
                        .compiled()
                        .map_err(invalid)?
                        .attention(true)
                        .map_err(invalid)?
                        .1;
                    draft.wave.inputs.summary.blocks = (n
                        * (rounds.model.facts().query_heads / rounds.model.facts().kv_heads))
                        .div_ceil(tile);
                    rounds
                        .model
                        .append_recipe(
                            Recipe::Draft(&draft),
                            self.compiler.registry,
                            &mut sequence,
                            batch,
                            core::slice::from_ref(&input),
                            self.compiler.mappings,
                            sample,
                            (!rounds
                                .metadata
                                .source()
                                .same_bytes(rounds.metadata.destination()))
                            .then_some(InputUpload {
                                source: rounds.metadata.source(),
                                destination: rounds.metadata.destination(),
                                bytes: metadata_bytes,
                            }),
                            true,
                            protected.clone(),
                            readback,
                            &mut [],
                            None,
                        )
                        .map_err(invalid)?;
                }
                let recorded = sequence.finish_template().map_err(invalid)?;
                let wave = match &target.wave {
                    qwen3_5::rounds::Recipe::Decode(w) => w,
                    qwen3_5::rounds::Recipe::Prompt(p) => &p.wave,
                };
                let mut architecture = [0; qwen3_5::arch::GRAPH_BYTES];
                let used = qwen3_5::arch::round(
                    rounds.model,
                    &wave.scratch.layout(),
                    round.sampled,
                    &mut architecture,
                )?;
                let graph = modelos_core::model::graph::Graph::parse(&architecture[..used])?
                    .with_shape_classes(
                        qwen3_5::arch::hybrid_shapes(true),
                        qwen3_5::arch::HYBRID_GRAPH_VERSION,
                        qwen3_5::arch::HYBRID_VOCABULARY_ABI,
                    )?;
                let ports = core::slice::from_raw_parts(ports.as_ptr().cast::<CopySlot>(), count);
                let reference = preparation.retain_and_install(
                    &graph,
                    if phase == Phase::Prefill {
                        qwen3_5::arch::HYBRID_PREFILL_CLASS
                    } else if stage_count > 1 {
                        qwen3_5::arch::HYBRID_DECODE_CLASS
                    } else {
                        qwen3_5::arch::HYBRID_FULL_TARGET_CLASS
                    },
                    &recorded,
                    ports,
                    self.compiler.hybrid_backing,
                    &slot,
                    upload.destination,
                    (u32::from(phase == Phase::Decode), row),
                    round.sampled,
                )?;
                preparation.remember_hybrid(signature);
                reference
            }
        };
        let areas = slot.storage();
        let mut lease = None;
        let copy = if stage_count > 1 {
            let ranges = [
                areas.descriptors,
                areas.push,
                areas.signal,
                areas.descriptor_source.ok_or(Error::State)?,
                extra.head(32).map_err(invalid)?,
                extra
                    .sub(layout.flags as u64, (4 * capacity * 4) as u64)
                    .map_err(invalid)?,
                extra
                    .sub(
                        layout.nodes as u64,
                        ((1 + 2 * capacity) * core::mem::size_of::<Node>()) as u64,
                    )
                    .map_err(invalid)?,
                extra
                    .sub(layout.scratch as u64, layout.scratch_bytes as u64)
                    .map_err(invalid)?,
            ];
            for (i, range) in ranges.into_iter().enumerate() {
                (*worker.protected.get())[i].write(range);
            }
            let protected =
                core::slice::from_raw_parts(worker.protected.get().cast::<MappedRange>(), 8);
            let words = core::slice::from_raw_parts_mut(
                extra_cpu.add(layout.commands).cast::<u32>(),
                layout.command_words,
            );
            // Derive every fallible span before acquiring the channel. After
            // take(), bind either installs the mailbox or returns that exact
            // Taken, with no intervening error path that could lose it.
            let commands = extra
                .sub(layout.commands as u64, (layout.command_words * 4) as u64)
                .map_err(invalid)?;
            let release = extra.sub(layout.release as u64, 4).map_err(invalid)?;
            let release_cpu = &*extra_cpu.add(layout.release).cast::<UnsafeCell<u32>>();
            lease = Some(checkout().ok_or(Error::State)?);
            let loan = lease.as_mut().unwrap();
            let taken = loan
                .take()
                .unwrap_or_else(|| unreachable!("fresh COPY checkout"));
            match WorkerCopy::bind(
                taken,
                (commands, words),
                (release, release_cpu),
                self.compiler.hybrid_backing,
                protected,
                max_copies,
            ) {
                Ok(copy) => Some(copy),
                Err((error, taken, _)) => {
                    loan.restore(taken)
                        .unwrap_or_else(|_| unreachable!("original refused COPY checkout"));
                    if let Some(lease) = lease.take() {
                        lease
                            .release()
                            .unwrap_or_else(|_| unreachable!("idle unposted COPY checkout"));
                    }
                    return Err(invalid(error));
                }
            }
        } else {
            None
        };
        *worker.mailbox.get() = Some(Flight {
            round,
            rounds,
            output,
            output_range: readback,
            receipt,
            copy,
            lease,
            operands: extra_cpu.add(layout.operands).cast(),
            max_copies,
            next_peer: 0,
            pending: None,
            stages,
            stage_count,
            copy_posts: 0,
            copy_bytes: 0,
        });
        let bound = preparation.bind_program(
            program,
            slot,
            upload.destination,
            &port_operands[..count],
            gpu::entry::DriverWindows {
                shared: windows.shared,
                local: windows.local,
            },
            local,
            self.device.channel().views() > 1,
            flags,
            (&*worker.mailbox.get()).as_ref().unwrap().round.sampled,
        )?;
        let submission = bound.submission(self.compiler.mappings)?;
        self.device.prepare(submission)?;
        let key = bound.key();
        let destination = extra_cpu.add(layout.nodes).cast::<Node<'a>>();
        destination.write(Node {
            device: 0,
            op: Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: &[],
        });
        for peer in 0..peers {
            let mut node = bound.cpu_peer(
                peer as u64 + 1,
                id.get(),
                Rows {
                    first: 0,
                    count: batch.len() as u32,
                },
                (stage_count > 1).then_some(2 * peer),
                (stage_count > 1).then_some(2 * peer + 1),
            )?;
            if stage_count == 1 {
                node.after = &[0];
            }
            destination.add(peer + 1).write(node);
        }
        let nodes = core::slice::from_raw_parts(destination, peers + 1);
        let scratch = (
            extra
                .sub(layout.scratch as u64, layout.scratch_bytes as u64)
                .map_err(invalid)?,
            core::slice::from_raw_parts_mut(
                extra_cpu.add(layout.scratch).cast(),
                layout.scratch_bytes / 8,
            ),
        );
        let ports = [Some(&self.device), None];
        let sampled = (&*worker.mailbox.get()).as_ref().unwrap().round.sampled;
        let step = bound
            .prepare_step(
                id,
                nodes,
                scratch,
                batch,
                &ports,
                (),
                sampled.then_some(receipt),
            )
            .map_err(|(e, _, _, _)| e)?;
        self.retained = Some(RetainedRound {
            id: (&*worker.mailbox.get()).as_ref().unwrap().round.serial,
            batch,
            product: if sampled {
                Product::Tokens(readback.address())
            } else {
                Product::Hidden(readback.address())
            },
            output: &output[..batch.len()],
        });
        Ok(step)
    }
    pub(super) fn retire_mtp(&mut self, proof: RetiredStep<'_>, out: &mut [u32]) -> Result<()> {
        let worker = self.compiler.mtp_worker.ok_or(Error::State)?;
        let serial = match &proof {
            Ok(done) => done.id(),
            Err(done) => done.id(),
        };
        let flight = unsafe { (&mut *worker.mailbox.get()).as_mut() }.ok_or(Error::State)?;
        let batch = flight.round.batch;
        if serial != flight.round.serial
            || match &proof {
                Ok(done) => done.batch() != batch,
                Err(done) => done.batch() != batch,
            }
            || out.len() != batch.len()
        {
            return Err(Error::Stale);
        }
        let done = match proof {
            Ok(done) => done,
            Err(drained) if !drained.was_accepted() => {
                for a in self.compiler.inputs.assignments() {
                    unsafe { super::abort_kv_for_step(&drained, a.reservation()) }?;
                }
                self.device.clear_prepared()?;
                unsafe { worker.clear() }?;
                self.retained = None;
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(Error::State);
            }
            Err(_) => {
                self.in_place_failed = true;
                return Err(Error::Quarantined);
            }
        };
        if flight.next_peer
            != if flight.stage_count == 1 {
                1
            } else {
                flight.stage_count - 1
            }
        {
            self.in_place_failed = true;
            return Err(Error::Quarantined);
        }
        if flight.stage_count > 1 {
            flight.collect(flight.stage_count - 1)?;
        }
        // Every descriptor has completed, so no AP can still borrow transport
        // words or its mailbox payload. The registration itself stays pinned.
        unsafe { worker.reclaim_copy() }?;
        let flight = unsafe { (&mut *worker.mailbox.get()).as_mut() }.ok_or(Error::State)?;
        unsafe {
            self.compiler.inputs.commit_work(
                &done,
                &flight.round.work[..batch.len()],
                &flight.round.keep[..batch.len()],
            )
        }?;
        for (i, &work) in flight.round.work[..batch.len()].iter().enumerate() {
            self.compiler
                .inputs
                .set_speculation(work, flight.round.states[i])?;
        }
        if batch.len() as u32 > self.fenced_peak.0 {
            self.fenced_peak = (
                batch.len() as u32,
                flight.round.work[..batch.len()]
                    .iter()
                    .map(|w| u64::from(w.count))
                    .sum(),
                serial,
            );
        }
        self.device.clear_prepared()?;
        out.copy_from_slice(&flight.round.answers[..batch.len()]);
        #[cfg(all(feature = "kernel", target_os = "none"))]
        modelos_core::log::defer_note(
            b"ROLE_NATIVE_MTP",
            &[
                (b" serial=", serial),
                (b" verify=", u64::from(flight.round.verify)),
                (
                    b" accepted_inputs=",
                    flight.round.keep[..batch.len()]
                        .iter()
                        .map(|&n| u64::from(n))
                        .sum(),
                ),
                (b" requests=", batch.len() as u64),
                (
                    b" target_rows=",
                    flight.round.work[..batch.len()]
                        .iter()
                        .map(|w| u64::from(w.count))
                        .sum(),
                ),
                (
                    b" prime_rows=",
                    flight.stages[..flight.stage_count]
                        .iter()
                        .filter_map(|p| {
                            if let Pass::Prime(i) = p {
                                Some(u64::from(flight.round.keep[*i]))
                            } else {
                                None
                            }
                        })
                        .sum(),
                ),
                (
                    b" draft_rows=",
                    flight.stages[..flight.stage_count]
                        .iter()
                        .filter(|p| matches!(p, Pass::Second(_)))
                        .count() as u64,
                ),
                (b" cpu_peers=", flight.next_peer as u64),
                (b" copy_posts=", u64::from(flight.copy_posts)),
                (b" copy_bytes=", flight.copy_bytes),
            ],
        );
        unsafe { worker.clear() }?;
        self.retained = None;
        unsafe { self.compiler.inputs.clear_assignments() };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn round<'a>(batch: &'a [Work], count: u32, prompt: u32, capacity: u32) -> MtpRound<'a> {
        let mut work = [EMPTY; ROWS];
        work[0] = Work { count, ..batch[0] };
        let mut result = MtpRound {
            batch,
            work,
            serial: 1,
            phase: Phase::Decode,
            verify: count > 1,
            sampled: true,
            keep: [0; ROWS],
            answers: [0; ROWS],
            next: [0; ROWS],
            states: [Speculation::EMPTY; ROWS],
            prompt: [0; ROWS],
            capacity: [0; ROWS],
            known: [&[]; ROWS],
            assignments: &[],
            target: None,
            previous: None,
            first_draft: 0,
        };
        result.prompt[0] = prompt;
        result.capacity[0] = capacity;
        result
    }
    fn input(position: u32) -> Work {
        Work {
            handle: modelos_core::Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position,
            count: 1,
            token: 100,
        }
    }
    #[test]
    fn accepted_inputs_keep_only_the_matching_prefix_and_exact_cached_answer() {
        // Pure peer data: no device fence, Version or GPU result is emulated.
        let batch = [input(4)];
        let mut r = round(&batch, 3, 2, 8);
        r.states[0].drafts_at = 4;
        r.states[0].draft_input = 100;
        r.states[0].drafts = [101, 102];
        r.states[0].draft_count = 2;
        let mut samples = [0; ROWS];
        samples[..3].copy_from_slice(&[101, 999, 103]);
        r.accept(&samples).unwrap();
        assert_eq!((r.keep[0], r.answers[0], r.next[0]), (2, 101, 999));
        assert_eq!(r.states[0].cached(5, 101), Some(999));
        assert_eq!(r.states[0].cached(5, 102), None);
        r.first_draft = 777;
        r.second(0, 888);
        assert_eq!(r.states[0].proposals(6, 999), &[777]);
        assert!(r.states[0].proposals(6, 100).is_empty());
    }
    #[test]
    fn terminal_budget_omits_a_second_pass_before_recording() {
        let batch = [input(4)];
        let r = round(&batch, 1, 2, 5);
        assert!(!r.prime_sample(0));
        assert!(!r.second_pass(0));
        let ready = round(&batch, 1, 2, 9);
        assert!(ready.prime_sample(0));
        assert!(ready.second_pass(0));
        assert_ne!(ready.signature(), r.signature());
        let mut full = round(&batch, 3, 2, 7);
        assert!(full.prime_sample(0));
        assert!(!full.second_pass(0));
        full.keep[0] = 1;
        full.first_draft = 777;
        full.second(0, 0);
        assert_eq!(full.states[0].draft_count, 1);
    }
    #[test]
    fn nonterminal_prompt_primes_known_inputs_without_a_sample_or_second_pass() {
        let batch = [input(0)];
        let mut r = round(&batch, 128, 256, 260);
        r.phase = Phase::Prefill;
        r.verify = false;
        r.sampled = false;
        r.next[0] = 55;
        assert!(!r.prime_sample(0));
        assert!(!r.second_pass(0));
        r.accept(&[0; ROWS]).unwrap();
        assert_eq!((r.keep[0], r.next[0], r.states[0].keep), (128, 55, 0));
        assert!(!r.proposes(0));
    }
}
