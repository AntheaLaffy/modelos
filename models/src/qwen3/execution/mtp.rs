// SPDX-License-Identifier: MIT
//! Retained hybrid passes and data-only peers in the engine's original Step.
use super::{
    preparation::Geometry,
    read_cells, validate_cells, Native, RetainedRound,
};
use crate::{
    qwen3::{native::metadata::KvAssignment, program::InputUpload},
    qwen3_5::{self, forward::Wave, rounds::Rounds, speculation::Speculation, workspace::Buffer},
};
use crate::activation::preparation::StepStorage;
use core::{
    cell::UnsafeCell,
    mem::MaybeUninit,
    sync::atomic::{AtomicU32, Ordering},
    task::Poll,
};
use modelos_core::{
    gpu::{
        self,
        program::{CoherentFlag, CopyOperands, CopySlot},
    },
    memory::state::transfer::MappedRange,
    model::program::{ProgramStep, CompletedStep, SlotLease, StepId},
    step::{Node, Op, Rows},
    Error, Phase, Result, Work,
};
const ROWS: usize = qwen3_5::arch::MTP_TARGET_ROWS as usize;
const FLAGS: usize = 2;
const PRIME_BANK: usize = 1;
const SECOND_BANK: usize = 1 + ROWS;
const COLUMN_BANK: usize = 1 + 2 * ROWS;
const RECURRENT_BANK: usize = COLUMN_BANK + 1;
const IDENTITY: usize = (RECURRENT_BANK + 1) * ROWS;
const METADATA: usize = IDENTITY + ROWS;
const EMPTY: Work = Work {
    handle: modelos_core::Handle {
        slot: 0,
    },
    request: 0,
    position: 0,
    count: 0,
    token: 0,
};
use qwen3_5::invalid;
struct MtpRound<'a> {
    batch: &'a [Work],
    work: [Work; ROWS],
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
    first_draft: u32,
}
impl<'a> MtpRound<'a> {
    fn room(&self, i: usize) -> u32 {
        self.capacity[i] - self.work[i].position - self.keep[i]
    }
    fn proposes(&self, i: usize) -> bool {
        self.work[i].position + self.keep[i] >= self.prompt[i] && self.room(i) >= 2
    }
    fn accept(&mut self, samples: &[u32; ROWS]) {
        let mut row = 0;
        for i in 0..self.batch.len() {
            let w = self.work[i];
            let keep = if self.verify {
                modelos_core::memory::state::Commit::accepted_prefix(
                    &self.states[i].proposals(w.position, w.token)[..w.count as usize - 1],
                    &samples[row..row + w.count as usize],
                )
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
    /// Recording starts with every target row kept; replay uses the accepted
    /// prefix. Both stage the same shifted tokens into the retained draft shape.
    unsafe fn draft(
        &self,
        rounds: Rounds<'a>,
        i: usize,
        prime: bool,
        output: MappedRange<'a>,
    ) -> Result<(Wave<'a, 'a>, Work)> {
        let w = self.work[i];
        let count = if prime { self.keep[i] } else { 1 };
        let mut ids = [0; qwen3_5::workspace::PROMPT_WAVE_ROWS as usize];
        for (t, token) in ids[..count as usize].iter_mut().enumerate() {
            *token = if !prime {
                self.first_draft
            } else if t + 1 < count as usize {
                unsafe { core::ptr::read_volatile(self.known[i][t + 1].get()) }
            } else {
                self.next[i]
            };
        }
        let input = Work {
            position: w.position + if prime { 0 } else { self.keep[i] },
            count,
            token: ids[0],
            ..w
        };
        let bank = if prime { PRIME_BANK + i } else { SECOND_BANK + i };
        let output = output.sub(
            (bank * ROWS * 8) as u64,
            (ROWS * 8) as u64,
        ).map_err(invalid)?;
        let draft = rounds.prepare(
            core::slice::from_ref(&input),
            &[],
            &self.assignments[i..i + 1],
            0,
            output,
            None,
            Some((&ids[..count as usize], if prime { w.count } else { 1 })),
        ).map_err(invalid)?;
        Ok((draft, input))
    }
    fn signature(&self) -> (u32, [u64; ROWS]) {
        let mut rows = [0; ROWS];
        for (i, w) in self.work[..self.batch.len()].iter().enumerate() {
            rows[i] = u64::from(w.count)
                | (u64::from(w.position + w.count >= self.prompt[i]) << 32)
                | (u64::from(self.prime_sample(i)) << 33)
                | (u64::from(self.second_pass(i)) << 34)
                // Verification records history COPY addresses for this slot
                // and prior accepted column, unlike metadata-driven rows.
                | (if self.verify { u64::from(self.states[i].previous) } else { 0 }) << 35
                | (if self.verify || w.position == 0 {
                    u64::from(w.handle.slot) + 1
                } else {
                    0
                }) << 40;
        }
        (
            u32::from(self.phase == Phase::Decode)
                | (u32::from(self.verify) << 1)
                | (u32::from(self.sampled) << 2),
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
    receipt: &'a [UnsafeCell<i64>],
    selected: &'a [UnsafeCell<i64>],
    stages: [Pass; 1 + 2 * ROWS],
    stage_count: usize,
}
impl<'a> Flight<'a> {
    fn samples(&self, bank: usize, count: usize) -> Result<[u32; ROWS]> {
        let mut samples = [0; ROWS];
        let cells = &self.output[bank * ROWS..bank * ROWS + count];
        validate_cells(cells, self.rounds.model.facts().vocab)?;
        read_cells(cells, &mut samples[..count]);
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
                self.round.accept(&samples);
                for i in 0..self.round.batch.len() {
                    let column = self.round.keep[i] - 1;
                    unsafe {
                        self.selected[i].get().write_volatile(i64::from(column));
                        self.selected[ROWS + i].get().write_volatile(i64::from(
                            self.rounds.geometry().recurrent_slot(self.round.work[i].handle.slot, column),
                        ));
                    }
                }
                // The target's initial COPY is fenced before this peer. Its
                // now-unused row snapshot becomes the batch-ordered pending
                // input receipt. Draft metadata was frozen in this Step's
                // own readback area before launch. The peer's ticket covers
                // these stores as well as accept/keep and the selected indices.
                for (cell, &token) in self.receipt.iter().zip(&self.round.next) {
                    unsafe {
                        core::ptr::write_volatile(cell.get(), i64::from(token));
                    }
                }
            }
            Pass::Prime(i) => {
                let n = self.round.keep[i];
                self.round.first_draft = if self.round.proposes(i) {
                    self.samples(PRIME_BANK + i, if n > 16 { 1 } else { n as usize })?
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
                    self.samples(SECOND_BANK + i, 1)?[0]
                } else {
                    0
                };
                self.round.second(i, token);
            }
        }
        Ok(())
    }

}
/// The Step slot retains both the draft payload and its coherent flag views.
pub(crate) struct MtpFrame<'a> {
    flight: MaybeUninit<Flight<'a>>,
    flags: [MaybeUninit<CoherentFlag<'a>>; FLAGS],
    flag_refs: [MaybeUninit<&'a CoherentFlag<'a>>; FLAGS],
}
impl MtpFrame<'_> {
    pub(crate) fn readback_cells(metadata_bytes: u64) -> Result<u32> {
        u32::try_from(METADATA as u64 + 2 * ROWS as u64 * metadata_bytes.div_ceil(8))
            .map_err(|_| Error::Capacity)
    }
    pub(crate) fn layout(mtp: bool) -> Result<StepStorage> {
        if mtp {
            StepStorage::new::<Self>(2, FLAGS)
        } else {
            StepStorage::new::<()>(1, 0)
        }
    }
}
// The Context owns these AP-facing objects at fixed charged addresses.
pub(crate) struct MtpWorker<'a> {
    queue: UnsafeCell<modelos_core::engine::CpuQueue<1>>,
    mailbox: UnsafeCell<Option<&'a mut Flight<'a>>>,
    kernel: UnsafeCell<Option<MtpKernel<'a>>>,
    assignment: UnsafeCell<Option<modelos_core::engine::cpu::dispatch::Assignment<'a>>>,
}
struct MtpKernel<'a> {
    mailbox: &'a UnsafeCell<Option<&'a mut Flight<'a>>>,
}
impl modelos_core::engine::CpuKernels for MtpKernel<'_> {
    fn run(&mut self, _kernel: u64, _args: u64, _rows: Rows) -> Poll<Result<()>> {
        let result = (|| {
            let flight = unsafe { (&mut *self.mailbox.get()).as_mut() }.ok_or(Error::State)?;
            flight.collect(0)
        })();
        // Failed metadata never releases a GPU consumer: the Op fails and the
        // owner resets.
        Poll::Ready(result.map_err(|_: Error| Error::Engine))
    }
}
impl<'a> MtpWorker<'a> {
    pub(crate) const fn new() -> Self {
        Self {
            queue: UnsafeCell::new(modelos_core::engine::CpuQueue::new()),
            mailbox: UnsafeCell::new(None),
            kernel: UnsafeCell::new(None),
            assignment: UnsafeCell::new(None),
        }
    }
    pub(crate) unsafe fn bind(&'a self) -> Result<modelos_core::engine::CpuDevice<'a, 1>> {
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
        #[cfg(all(feature = "kernel", target_os = "none"))]
        modelos_core::platform::processor::wake(1).map_err(|_| Error::Engine)?;
        Ok(())
    }
    /// Give the AP back after its last completion.
    pub(crate) fn release(&self) -> Result<()> {
        if let Some(assignment) = unsafe { (&*self.assignment.get()).as_ref() } {
            unsafe { assignment.stop() }?;
        }
        Ok(())
    }
    pub(super) fn active(&self) -> bool {
        unsafe { (&*self.mailbox.get()).is_some() }
    }

    unsafe fn clear(&self) {
        if let Some(flight) = (*self.mailbox.get()).take() {
            core::ptr::drop_in_place(flight);
        }
    }
}
impl<'a> Native<'a> {
    pub(super) fn uses_mtp(&self) -> bool {
        self.compiler.hybrid.is_some_and(|r| r.geometry().has_mtp())
    }
    pub(super) fn mtp_rows(&self, work: Work, spare: &mut usize) -> u32 {
        let state = self.compiler.inputs.speculation(work);
        let capacity = self
            .compiler
            .inputs
            .reservation(work)
            .capacity()
            .saturating_sub(1 + work.position);
        let extra = state
            .proposals(work.position, work.token)
            .len()
            .min(*spare)
            .min(capacity.saturating_sub(1) as usize);
        *spare -= extra;
        1 + extra as u32
    }
    /// All original passes are recorded before the Step is accepted. Peers
    /// subsequently publishes only the accepted indices and input receipt.
    pub(super) fn prepare_hybrid_program(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: StepId,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            SlotLease<'a, 'a>,
        ),
    ) -> Result<ProgramStep<'a>> {
        let worker = self.compiler.mtp_worker;
        let serial = id.get();
        let result = unsafe { self.prepare_hybrid_program_inner(phase, batch, id, plan) };
        if result.is_err() && self.retained.is_none() && self.device.in_flight() == 0 {
            self.device.clear_prepared()?;
            if let Some(worker) = worker {
                unsafe { worker.clear() };
            }
            for a in self.compiler.inputs.assignments() {
                if a.reservation().writer() == Some(serial) {
                    unsafe { a.reservation().release_writer_after_fence() };
                }
            }
            unsafe { self.compiler.inputs.clear_assignments() };
        }
        result
    }
    unsafe fn prepare_hybrid_program_inner(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: StepId,
        (intent, slot): (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            SlotLease<'a, 'a>,
        ),
    ) -> Result<ProgramStep<'a>> {
        let mtp = self.uses_mtp();
        let worker = self.compiler.mtp_worker;
        let preparation = self.compiler.stable_preparation;
        let rounds = self.compiler.hybrid.ok_or(Error::State)?;
        let mut round = MtpRound {
            batch,
            work: [EMPTY; ROWS],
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
            first_draft: 0,
        };
        let mut decode = 0;
        for (i, &w) in batch.iter().enumerate() {
            let prompt = self.compiler.inputs.prompt(w);
            round.prompt[i] = prompt.len() as u32;
            round.capacity[i] = self.compiler.inputs.reservation(w).capacity();
            let rows = intent.target_rows(w.handle, w.request)?;
            if phase == Phase::Decode && mtp {
                self.compiler.inputs.stage_candidates(w, rows);
                round.verify |= rows > 1;
            }
            let input = Work { count: rows, ..w };
            round.work[i] = input;
            round.keep[i] = rows;
            if mtp {
                round.states[i] = self.compiler.inputs.speculation(w);
                round.known[i] = self.compiler.inputs.round_tokens(input);
            }
            let end = input.position + input.count;
            round.next[i] = prompt.get(end as usize).copied().unwrap_or(0);
            round.sampled |= end >= round.prompt[i];
            decode += u32::from(w.position >= round.prompt[i]);
        }
        let assignments = self
            .compiler
            .inputs
            .prepare_assignments(batch, rounds.metadata.kv())?;
        round.assignments = assignments;
        let (readback, output) = preparation.slot_readback(&slot)?;
        let bank = |i: usize| {
            readback
                .sub(
                    (i * ROWS * 8) as u64,
                    if mtp {
                        (ROWS * 8) as u64
                    } else {
                        readback.bytes()
                    },
                )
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
        let target = rounds
            .prepare(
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
        let target_hidden = if mtp { Some(target.scratch.get(Buffer::MtpTarget).map_err(invalid)?) } else { None };
        let metadata_bytes = u32::try_from(rounds.metadata.bytes()).map_err(|_| Error::Capacity)?;
        let (source, cpu) = preparation.slot_rows(&slot)?;
        let upload = rounds
            .metadata
            .copy_source_into(source, cpu, metadata_bytes);
        let mut stages = [Pass::Target; 1 + 2 * ROWS];
        let mut stage_count = 1;
        if mtp && (batch.len() < ROWS || round.verify) {
            for i in 0..batch.len() {
                stages[stage_count] = Pass::Prime(i);
                stage_count += 1;
                if round.second_pass(i) {
                    stages[stage_count] = Pass::Second(i);
                    stage_count += 1;
                }
            }
        }
        let flag_count = if stage_count == 1 { 0 } else { FLAGS };
        let layout = MtpFrame::layout(mtp)?;
        let (extra, extra_cpu) = preparation.step_storage(&slot)?;
        let frame = extra_cpu.add(layout.frame).cast::<MtpFrame<'a>>();
        let flags = if mtp {
            let flags = core::ptr::addr_of_mut!((*frame).flags).cast::<CoherentFlag<'a>>();
            let refs = core::ptr::addr_of_mut!((*frame).flag_refs).cast::<&CoherentFlag<'a>>();
            for i in 0..flag_count {
                let atom = &*extra_cpu.add(layout.flags + 4 * i).cast::<AtomicU32>();
                atom.store(0, Ordering::Release);
                let flag = flags.add(i);
                let range = extra.sub((layout.flags + 4 * i) as u64, 4).map_err(invalid)?;
                flag.write(CoherentFlag::after_prepare(range, atom, 1).map_err(invalid)?);
                refs.add(i).write(&*flag);
            }
            core::slice::from_raw_parts(refs, flag_count)
        } else {
            &[]
        };
        let mut port_operands = [CopyOperands {
            source: upload.source.address(),
            destination: upload.destination.address(),
            bytes: metadata_bytes,
        }; ROWS + 1];
        let mut count = 1;
        let mut row = 0;
        for i in 0..if mtp { batch.len() } else { 0 } {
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
                    .mtp_hidden(
                        rounds.state,
                        w.handle.slot,
                        column,
                    )
                    .map_err(invalid)?;
                port_operands[count] = CopyOperands {
                    source: target_hidden.unwrap().address()
                        + u64::from(index) * rounds.geometry().hidden_row_bytes(),
                    destination: destination.address(),
                    bytes: destination.bytes() as u32,
                };
                count += 1;
            }
            row += w.count;
        }
        let signature = round.signature();
        if mtp {
            // Claim all target writers before preparing any declared draft data.
            for (w, a) in round.work[..batch.len()].iter().zip(assignments) {
                a.reservation()
                    .begin_write(id.get(), w.position, w.count);
            }
        }
        let cached = preparation.cached(Geometry::Hybrid(signature.0, signature.1));
        let mut recording = if cached.is_none() {
            preparation.recycle_template();
            Some(preparation.slot_recording_storage(&slot, &self.compiler.storage)?)
        } else { None };
        let mut sequence = recording.as_mut().map(|(storage, relocations)|
            storage.record(Some(&mut **relocations), flags).map_err(invalid)).transpose()?;
        let mut ports = [MaybeUninit::<CopySlot>::uninit(); ROWS + 1];
        if let Some(sequence) = sequence.as_mut() {
            rounds.model.append_recipe(&target, self.compiler.registry, sequence,
                &round.work[..batch.len()], round.sampled,
                Some(InputUpload { source: upload.source, destination: upload.destination, bytes: metadata_bytes }),
                true, readback, &mut ports,
                (!round.sampled && !flags.is_empty()).then(|| flags[0])).map_err(invalid)?;
            if !flags.is_empty() {
                if round.sampled { sequence.publish(flags[0]).map_err(invalid)?; }
                sequence.wait_external(flags[1]).map_err(invalid)?;
            }
        }
        if mtp {
            for i in 0..ROWS { output[IDENTITY + i].get().write(i as i64); }
        }
        let identity = || readback.sub((IDENTITY * 8) as u64, (ROWS * 8) as u64).map_err(invalid);
        let stride = (metadata_bytes as usize).next_multiple_of(8);
        let mut snapshots = 0;
        let mut previous_hidden = None;
        for pass in &stages[1..stage_count] {
            let (i, prime) = match *pass {
                Pass::Prime(i) => (i, true),
                Pass::Second(i) => (i, false),
                Pass::Target => unreachable!(),
            };
            let variants = if round.verify { round.work[i].count } else { 1 };
            let first = METADATA * 8 + snapshots * stride;
            let mut prepared = None;
            for variant in 0..variants {
                round.keep[i] = if round.verify { variant + 1 } else { round.work[i].count };
                prepared = Some(round.draft(rounds, i, prime, readback)?);
                let offset = METADATA * 8 + snapshots * stride;
                let snapshot = readback.sub(offset as u64, u64::from(metadata_bytes)).map_err(invalid)?;
                let cells = core::slice::from_raw_parts(output.as_ptr().cast::<UnsafeCell<u8>>().add(offset), metadata_bytes as usize);
                rounds.metadata.copy_source_into(snapshot, cells, metadata_bytes);
                snapshots += 1;
            }
            let (draft, input) = prepared.unwrap();
            if let Some(sequence) = sequence.as_mut() {
                let column = readback.sub(((COLUMN_BANK * ROWS + i) * 8) as u64, 8).map_err(invalid)?;
                let recurrent = readback.sub(((RECURRENT_BANK * ROWS + i) * 8) as u64, 8).map_err(invalid)?;
                let spec = rounds.model.compiled().map_err(invalid)?.unique(qwen3_5::Op::Embedding).map_err(invalid)?;
                let recipe = rounds.model.schema().recipe().map_err(invalid)?;
                let emit = |sequence: &mut gpu::program::Sequence<'_>, command: qwen3_5::commands::Command<'_>, slot_source: bool| -> gpu::Result<()> {
                    command.record(*rounds.model.binding.directory(), self.compiler.registry, sequence)?;
                    if slot_source { sequence.readback_argument(216, readback, 8)?; }
                    sequence.readback_argument(432, readback, 8)
                };
                let metadata = readback.sub(first as u64, u64::from(variants) * stride as u64).map_err(invalid)?;
                qwen3_5::tensor::embedding(&recipe, spec.program, 1, metadata_bytes / 2, variants,
                    spec.launch_witness().0[0], (stride / 2) as u32,
                    if round.verify { column } else { identity()? }, metadata, rounds.metadata.destination(),
                    &mut |c: qwen3_5::commands::Command<'_>| emit(sequence, c, true)).map_err(invalid)?;
                if prime && round.verify {
                    rounds.model.promote_mtp(rounds.geometry(), rounds.state, input.handle.slot,
                        [column, recurrent], &mut |c: qwen3_5::commands::Command<'_>| emit(sequence, c, false)).map_err(invalid)?;
                }
                let hidden = draft.scratch.get(Buffer::Hidden).map_err(invalid)?;
                let row_bytes = rounds.geometry().hidden_row_bytes();
                let ids = match &draft.round { qwen3_5::forward::Round::Draft { ids, .. } => *ids, _ => unreachable!() };
                if prime {
                    let first: u64 = round.work[..i].iter().map(|w| u64::from(w.count)).sum();
                    sequence.copy(target_hidden.unwrap().address() + first * row_bytes,
                        hidden.address(), (u64::from(input.count) * row_bytes) as u32, None).map_err(invalid)?;
                    if round.verify {
                        let samples = readback.sub(first * 8, u64::from(input.count) * 8).map_err(invalid)?;
                        qwen3_5::tensor::embedding(&recipe, spec.program, input.count, 2, input.count, 1, 4,
                            identity()?, samples, ids, &mut |c: qwen3_5::commands::Command<'_>| emit(sequence, c, true)).map_err(invalid)?;
                    } else if input.position + input.count >= round.prompt[i] {
                        let sample = readback.sub((i * 8) as u64, 8).map_err(invalid)?;
                        let destination = ids.sub(u64::from(input.count - 1) * 4, 4).map_err(invalid)?;
                        qwen3_5::tensor::embedding(&recipe, spec.program, 1, 2, 1, 1, 4,
                            identity()?, sample, destination,
                            &mut |c: qwen3_5::commands::Command<'_>| emit(sequence, c, true)).map_err(invalid)?;
                    }
                } else {
                    qwen3_5::tensor::embedding(&recipe, spec.program, 1, (row_bytes / 2) as u32,
                        round.work[i].count, 1, (row_bytes / 2) as u32,
                        column, previous_hidden.unwrap(), hidden, &mut |c: qwen3_5::commands::Command<'_>| emit(sequence, c, false)).map_err(invalid)?;
                    let rows = if round.work[i].count > 16 { 1 } else { round.work[i].count };
                    let samples = readback.sub(((PRIME_BANK + i) * ROWS * 8) as u64, u64::from(rows) * 8).map_err(invalid)?;
                    qwen3_5::tensor::embedding(&recipe, spec.program, 1, 2, rows, 1, 4,
                        if rows == 1 { identity()? } else { column }, samples, ids,
                        &mut |c: qwen3_5::commands::Command<'_>| emit(sequence, c, true)).map_err(invalid)?;
                }
                previous_hidden = Some(hidden);
                rounds.model.append_recipe(&draft, self.compiler.registry, sequence,
                    core::slice::from_ref(&input), round.prime_sample(i), None, true, readback, &mut [], None).map_err(invalid)?;
            }
        }
        let program = if let Some(sequence) = sequence {
            let recorded = sequence.finish_template().map_err(invalid)?;
            let layout = target.scratch.layout();
            let facts = qwen3_5::arch::facts(&layout);
            let graph = rounds.model.architecture().with_facts(&facts)?
                .with_shape_classes(qwen3_5::arch::hybrid_shapes(mtp));
            let ports = core::slice::from_raw_parts(ports.as_ptr().cast::<CopySlot>(), count);
            preparation.retain_and_install(&graph,
                if phase == Phase::Prefill { qwen3_5::arch::HYBRID_PREFILL_CLASS }
                else if stage_count > 1 || !mtp { qwen3_5::arch::HYBRID_DECODE_CLASS }
                else { qwen3_5::arch::HYBRID_FULL_TARGET_CLASS },
                qwen3_5::arch::mask(layout.is_prompt(), mtp, round.sampled),
                &recorded, ports, &slot, Geometry::Hybrid(signature.0, signature.1))?
        } else { cached.unwrap() };
        if !mtp {
            return self.bind_target_step(program, slot, upload, batch, id, output, round.sampled);
        }
        let receipt =
            core::slice::from_raw_parts(cpu.as_ptr().cast::<UnsafeCell<i64>>(), batch.len());
        let worker = worker.ok_or(Error::State)?;
        let flight = core::ptr::addr_of_mut!((*frame).flight).cast::<Flight<'a>>();
        flight.write(Flight {
            round,
            rounds,
            output,
            receipt,
            selected: &output[COLUMN_BANK * ROWS..IDENTITY],
            stages,
            stage_count,
        });
        *worker.mailbox.get() = Some(&mut *flight);
        let bound = preparation.bind_program(
            program,
            slot,
            &port_operands[..count],
            &self.compiler.storage,
            flags,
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
            after: 0,
        });
        let mut peer = bound.cpu_peer(1, id.get(), Rows { first: 0, count: batch.len() as u32 },
            (stage_count > 1).then_some(0), (stage_count > 1).then_some(1))?;
        if stage_count == 1 { peer.after = 1; }
        destination.add(1).write(peer);
        let nodes = core::slice::from_raw_parts(destination, 2);
        let sampled = (&*worker.mailbox.get()).as_ref().unwrap().round.sampled;
        let step = bound
            .prepare_step(
                id,
                nodes,
                batch,
                (),
                sampled.then_some(receipt),
            )
            .map_err(|(e, _, _, _)| e)?;
        self.retained = Some(RetainedRound {
            batch,
            sampled,
            output: &output[..batch.len()],
        });
        Ok(step)
    }
    pub(super) fn retire_mtp(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let worker = self.compiler.mtp_worker.ok_or(Error::State)?;
        let flight = unsafe { (&mut *worker.mailbox.get()).as_mut() }.ok_or(Error::State)?;
        let batch = flight.round.batch;
        if !proof.succeeded() {
            if proof.was_accepted() {
                self.in_place_failed = true;
                return Err(Error::Engine);
            }
            for a in self.compiler.inputs.assignments() {
                unsafe { a.reservation().release_writer_after_fence() };
            }
            self.device.clear_prepared()?;
            unsafe { worker.clear() };
            self.retained = None;
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(Error::State);
        }
        for index in 1..flight.stage_count {
            flight.collect(index)?;
        }
        unsafe {
            self.compiler.inputs.commit_work(
                &proof,
                &flight.round.work[..batch.len()],
                &flight.round.keep[..batch.len()],
            )
        }?;
        for (i, &work) in flight.round.work[..batch.len()].iter().enumerate() {
            self.compiler
                .inputs
                .set_speculation(work, flight.round.states[i]);
        }
        self.device.clear_prepared()?;
        out.copy_from_slice(&flight.round.answers[..batch.len()]);
        unsafe { worker.clear() };
        self.retained = None;
        unsafe { self.compiler.inputs.clear_assignments() };
        Ok(())
    }
}

#[cfg(test)]
#[path = "mtp_draft_tests.rs"]
mod draft_tests;
#[cfg(test)]
#[path = "mtp_program_tests.rs"]
mod program_tests;

#[cfg(test)]
mod tests {
    use super::*;
    fn round<'a>(batch: &'a [Work], count: u32, prompt: u32, capacity: u32) -> MtpRound<'a> {
        let mut work = [EMPTY; ROWS];
        work[0] = Work { count, ..batch[0] };
        let mut result = MtpRound {
            batch,
            work,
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
        r.accept(&samples);
        assert_eq!((r.keep[0], r.answers[0], r.next[0]), (2, 101, 999));
        assert_eq!(r.states[0].cached(5, 101), Some(999));
        assert_eq!(r.states[0].cached(5, 102), None);
        r.first_draft = 777;
        r.second(0, 888);
        assert_eq!(r.states[0].proposals(6, 999), &[777]);
        assert!(r.states[0].proposals(6, 100).is_empty());
        // A first-row rejection publishes the target, never its old proposal.
        let mut first = round(&batch, 3, 2, 9);
        first.states[0].drafts_at = 4;
        first.states[0].draft_input = 100;
        first.states[0].drafts = [101, 102];
        first.states[0].draft_count = 2;
        samples[..3].copy_from_slice(&[999, 102, 103]);
        first.accept(&samples);
        assert_eq!((first.keep[0], first.answers[0], first.next[0]), (1, 999, 999));
        assert_eq!(first.states[0].cached(5, 999), None);
        // These histories are fixed COPY operands in the retained recipe.
        let original = first.signature();
        first.work[0].handle.slot = 5;
        assert_ne!(first.signature(), original);
        let relocated = first.signature();
        first.states[0].previous = 3;
        assert_ne!(first.signature(), relocated);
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
        r.sampled = true;
        let sampled = r.signature();
        r.sampled = false;
        assert_ne!(r.signature(), sampled);
        r.next[0] = 55;
        assert!(!r.prime_sample(0));
        assert!(!r.second_pass(0));
        r.accept(&[0; ROWS]);
        assert_eq!((r.keep[0], r.next[0], r.states[0].keep), (128, 55, 0));
        assert!(!r.proposes(0));
    }
}
