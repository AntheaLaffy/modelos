// SPDX-License-Identifier: MIT
//! Retained GPU-only hybrid passes in the engine's original Step.
use crate::qwen;
use super::{
    read_cells, Binding, RetainedRound,
};
use crate::{
    qwen3::native::metadata::KvAssignment,
    qwen3_5::{self, forward::Wave, rounds::Rounds, speculation::Speculation, workspace::Buffer},
};
use crate::activation::preparation::StepStorage;
use core::{
    cell::UnsafeCell,
    mem::MaybeUninit,
};
use modelos_core::{
    gpu::{
        self,
        program::{CopyOperands, CopySlot},
    },
    memory::state::transfer::MappedRange,
    model::program::{ProgramStep, CompletedStep, SlotLease},
    step::{Node, Op},
    Error, Phase, Result, Work,
};
pub(crate) const ARGUMENTS: usize = 9; // State bases, sample, length, metadata banks and last draft ID.
const ROWS: usize = qwen::arch::MTP_TARGET_ROWS as usize;
const GREEDY: modelos_core::model::speculation::Greedy = modelos_core::model::speculation::Greedy { batch: ROWS, width: 3, wide: true };
const PRIME_BANK: usize = 1;
const SECOND_BANK: usize = 1 + ROWS;
const COLUMN_BANK: usize = 1 + 2 * ROWS;
const RECURRENT_BANK: usize = COLUMN_BANK + 1;
const NEXT_BANK: usize = RECURRENT_BANK + 1;
const IDENTITY: usize = (NEXT_BANK + 1) * ROWS;
const RECURRENT_TABLE: usize = IDENTITY + ROWS;
const ACCEPTANCE: usize = RECURRENT_TABLE + ROWS * 3;
const METADATA: usize = ACCEPTANCE + GREEDY.cells();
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
    passes: u32, // Recorded pass presence, retained with its fenced output banks.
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
            let keep = self.keep[i];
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
            self.states[i].draft_count = (self.room(i) - 1).min(if self.pass(i, false) { 2 } else { 1 });
            self.states[i].drafts = [self.first_draft, sample];
        }
    }
    fn prime_sample(&self, i: usize) -> bool {
        let w = self.work[i];
        let end = w.position + w.count;
        (self.verify && w.count > 1) || (end >= self.prompt[i] && self.capacity[i] - end >= 2)
    }
    fn pass(&self, i: usize, prime: bool) -> bool {
        self.passes & (1 << (2 * i + usize::from(!prime))) != 0
    }
    /// Recording starts with every target row kept; replay uses the accepted
    /// prefix. Both stage the same shifted tokens into the retained draft shape.
    unsafe fn draft(
        &self,
        rounds: Rounds<'a>,
        i: usize,
        prime: bool,
        output: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        shape_rows: u32,
        scratch_layout: impl FnOnce(u32, Option<(u32, u32)>) -> gpu::Result<qwen3_5::workspace::Layout>,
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
            Some((&ids[..count as usize], shape_rows)),
            cpu,
            scratch_layout,
        ).map_err(invalid)?;
        Ok((draft, input))
    }
    fn template_key(&self, image: modelos_core::resources::ObjectId, prime_rows: &[u32; ROWS]) -> modelos_core::model::graph::TemplateKey {
        let mut dimensions = [0; 20];
        for (i, w) in self.work[..self.batch.len()].iter().enumerate() {
            dimensions[i] = u64::from(if !self.pass(i, true) { 0u32 } else { match prime_rows[i] { 1 => 1, 2..=16 => 16, 17..=128 => 128, _ => 2048 } })
                | (u64::from(w.position + w.count >= self.prompt[i]) << 32)
                | (u64::from(self.pass(i, true) && self.prime_sample(i)) << 33)
                | (u64::from(self.pass(i, false)) << 34)
                | (u64::from(self.pass(i, true)) << 35)
                | (u64::from(w.position == 0) << 40);
        }
        dimensions[ROWS] = u64::from(
            u32::from(self.verify) | (u32::from(self.sampled) << 1)
                | ((self.batch.len() as u32) << 2)
                | (self.work[..self.batch.len()].iter().map(|w| w.count).sum::<u32>() << 8));
        modelos_core::model::graph::TemplateKey {
            image,
            shape: if self.phase == Phase::Decode { crate::qwen::arch::HYBRID_DECODE_CLASS }
                else { crate::qwen::arch::HYBRID_PREFILL_CLASS },
            pass: None, mask: crate::qwen::arch::mask(self.phase != Phase::Decode, self.verify, self.sampled),
            dimensions,
        }
    }
}
pub(crate) struct Flight<'a> {
    round: MtpRound<'a>,
    rounds: Rounds<'a>,
    output: &'a [UnsafeCell<i64>],
    timing: Option<gpu::program::Timing<'a>>,
}
impl<'a> Flight<'a> {
    fn samples(&self, bank: usize, count: usize) -> Result<[u32; ROWS]> {
        let mut samples = [0; ROWS];
        let cells = &self.output[bank * ROWS..bank * ROWS + count];
        read_cells(cells, &mut samples[..count], self.rounds.model.schema().facts().vocab)?;
        Ok(samples)
    }
    fn collect(&mut self) -> Result<()> {
        let count = if self.round.verify {
            self.round.work[..self.round.batch.len()].iter().map(|w| w.count as usize).sum()
        } else { self.round.batch.len() };
        let samples = if self.round.sampled { self.samples(0, count)? } else { [0; ROWS] };
        if self.round.verify {
            for i in 0..self.round.batch.len() {
                // Validate the device return once, after the enclosing GPU fence.
                let column = unsafe { self.output[COLUMN_BANK * ROWS + i].get().read_volatile() };
                if column < 0 || column >= i64::from(self.round.work[i].count) { return Err(Error::Engine); }
                self.round.keep[i] = column as u32 + 1;
            }
        }
        self.round.accept(&samples);
        for i in 0..self.round.batch.len() {
            if self.round.pass(i, true) {
                let n = self.round.keep[i];
                self.round.first_draft = if self.round.proposes(i) {
                    self.samples(PRIME_BANK + i, if n > 16 { 1 } else { n as usize })?
                        [if n > 16 { 0 } else { n as usize - 1 }]
                } else { 0 };
                let second = if self.round.pass(i, false) && self.round.proposes(i) && self.round.room(i) >= 3 {
                    self.samples(SECOND_BANK + i, 1)?[0]
                } else { 0 };
                self.round.second(i, second);
            }
        }
        Ok(())
    }

}
/// The Step slot retains the whole flight until the one GPU fence.
impl Flight<'_> {
    pub(crate) fn copy_ports(geometry: &qwen3_5::state::Layout, batch: usize) -> usize {
        // Metadata publishes a 4 KiB zero source; each cell doubles that prefix.
        let clears: usize = geometry.cell_bytes().into_iter()
            .map(|bytes| 1 + bytes.div_ceil(4096).next_power_of_two().ilog2() as usize).sum();
        1 + 2 * batch + geometry.layer_counts()[0] as usize * (clears + 2 * batch.saturating_sub(1))
            + if geometry.has_mtp() { ROWS + 2 * batch + geometry.layer_counts()[0] as usize * (ROWS + 2 * batch) } else { 0 }
    }
    pub(crate) fn readback_cells(metadata_bytes: u64) -> Result<u32> {
        u32::try_from(METADATA as u64 + 2 * ROWS as u64 * metadata_bytes.div_ceil(8))
            .map_err(|_| Error::Capacity)
    }
    pub(crate) fn layout(mtp: bool) -> StepStorage {
        if mtp { StepStorage::new::<Self>(1) }
        else { StepStorage::new::<()>(1) }
    }
}
impl<'a> Binding<'a> {
    pub(super) fn uses_mtp(&self) -> bool {
        self.compiler.hybrid.is_some_and(|r| r.geometry().has_mtp())
    }
    /// All original passes, acceptance and handoffs are recorded in one GPU node.
    pub(super) fn prepare_hybrid_program(
        &mut self,
        phase: Phase,
        step: modelos_core::step::Step<'a>,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            SlotLease<'a, 'a>,
        ),
    ) -> Result<ProgramStep<'a>> {
        let serial = step.id();
        let (intent, slot) = plan;
        let result = (|| unsafe {
            let batch = step.batch();
            let mtp = self.uses_mtp();
            let preparation = self.compiler.stable_preparation;
            let rounds = self.compiler.hybrid.ok_or(Error::State)?;
            let mut round = MtpRound {
                batch,
                work: [EMPTY; ROWS],
                phase,
                verify: false,
                sampled: false,
                passes: 0,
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
            let mut prime_rows = [0; ROWS];
            for (i, &w) in batch.iter().enumerate() {
                let prompt = self.compiler.inputs.prompt(w);
                round.prompt[i] = prompt.len() as u32;
                round.capacity[i] = self.compiler.inputs.reservation(w).capacity();
                let rows = intent.target_rows(w.handle, w.request)?;
                prime_rows[i] = intent.pass_rows(w.handle, w.request, 1).unwrap_or(0);
                for pass in 1..=2 {
                    round.passes |= u32::from(intent.pass_rows(w.handle, w.request, pass).is_some()) << (2 * i + usize::from(pass - 1));
                }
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
                .prepare_assignments(batch, rounds.metadata.kv)?;
            round.assignments = assignments;
            let aliases = preparation.slot_aliases(&slot)?;
            let (readback, output) = (aliases.storage.readback, &*aliases.readback);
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
            let aliases = preparation.slot_aliases(&slot)?;
            let (source, cpu) = (aliases.storage.rows, &*aliases.rows);
            let mut layouts = heapless::Vec::new();
            let mut scratch_layout = |rows, prompt| preparation.hybrid_layout(rounds.model.schema(), &mut layouts, rows, prompt);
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
                    cpu,
                    &mut scratch_layout,
                )
                .map_err(invalid)?;
            let target_hidden = if mtp { Some(target.scratch.get(Buffer::MtpTarget).map_err(invalid)?) } else { None };
            let metadata_bytes = u32::try_from(rounds.metadata.layout.bytes()).map_err(|_| Error::Capacity)?;
            let upload = CopyOperands { source: source.address(), destination: rounds.metadata.destination.address(), bytes: metadata_bytes };
            let drafts = round.passes != 0;
            let layout = Flight::layout(mtp);
            let (_, extra_cpu) = preparation.step_storage(&slot)?;
            let frame = extra_cpu.add(layout.frame).cast::<Flight<'a>>();
            let capacity = Flight::copy_ports(&rounds.geometry(), batch.len());
            let copy_cpu = extra_cpu.add(layout.bytes).cast::<CopyOperands>();
            copy_cpu.write(upload);
            let mut count = 1;
            rounds.geometry().initialize_rows(rounds.model.schema(), target.initialize_slots,
                rounds.state, target.scratch.get(Buffer::Zeros).map_err(invalid)?, |command| {
                    let gpu::program::Step::Copy { source, destination, bytes } = command else { unreachable!() };
                    copy_cpu.add(count).write(CopyOperands { source, destination, bytes });
                    count += 1;
                    Ok(())
                }).map_err(invalid)?;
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
                    copy_cpu.add(count).write(CopyOperands {
                        source: target_hidden.unwrap().address()
                            + u64::from(index) * rounds.geometry().hidden_row_bytes(),
                        destination: destination.address(),
                        bytes: destination.bytes() as u32,
                    });
                    count += 1;
                }
                row += w.count;
            }
            if round.verify {
                let geometry = rounds.geometry();
                let cell = geometry.cell_bytes()[0];
                for layer in 0..rounds.model.schema().facts().layers {
                    if rounds.model.schema().layer(layer).map_err(invalid)? != qwen3_5::image::Layer::GatedDelta { continue; }
                    let (conv, _) = geometry.gdn(rounds.model.schema(), layer, rounds.state).map_err(invalid)?;
                    let histories = geometry.convolution_histories(rounds.model.schema(), layer, rounds.state).map_err(invalid)?;
                    let addresses = |w: Work, column: u32| {
                        let slot = u64::from(geometry.canonical_slot(w.handle.slot));
                        (conv.address() + slot * cell,
                         histories.address() + (slot * u64::from(geometry.mtp_columns()) + u64::from(column)) * cell)
                    };
                    for i in 0..batch.len() {
                        let previous = round.states[i].previous;
                        let (canonical, history) = addresses(round.work[i], previous.saturating_sub(1));
                        copy_cpu.add(count).write(CopyOperands { source: if previous == 0 { canonical } else { history }, destination: canonical, bytes: cell as u32 });
                        count += 1;
                    }
                    for &w in &round.work[..batch.len()] {
                        for column in 0..w.count {
                            let (canonical, history) = addresses(w, column);
                            copy_cpu.add(count).write(CopyOperands { source: canonical, destination: history, bytes: cell as u32 });
                            count += 1;
                        }
                    }
                    for &w in &round.work[..batch.len()] {
                        let (canonical, history) = addresses(w, 0);
                        copy_cpu.add(count).write(CopyOperands { source: history, destination: canonical, bytes: cell as u32 });
                        count += 1;
                    }
                }
            }
            let arguments = core::slice::from_raw_parts_mut(
                extra_cpu.add(layout.bytes + capacity * (core::mem::size_of::<CopyOperands>() + core::mem::size_of::<CopySlot>())).cast::<u64>(),
                if mtp { ARGUMENTS * batch.len() + rows } else { 0 },
            );
            let mut row = 0;
            for (i, w) in round.work[..if mtp { batch.len() } else { 0 }].iter().enumerate() {
                let geometry = rounds.geometry();
                let slot = u64::from(geometry.canonical_slot(w.handle.slot));
                let [conv, recurrent] = geometry.cell_bytes();
                arguments[ARGUMENTS*i..ARGUMENTS*(i+1)].copy_from_slice(&[
                    rounds.state.address() + slot * conv,
                    rounds.state.address() + slot * u64::from(geometry.mtp_columns()) * conv,
                    rounds.state.address() + slot * recurrent,
                    geometry.mtp_hidden(rounds.state, w.handle.slot, 0).map_err(invalid)?.address(),
                    readback.address() + row as u64 * 8, u64::from(w.count), 0, 0, 0,
                ]);
                if round.verify {
                    arguments[ARGUMENTS*batch.len()+row..ARGUMENTS*batch.len()+row+w.count as usize]
                        .fill(target.inputs.gdn_indices.address() + i as u64 * 4);
                }
                row += w.count as usize;
            }
            if round.sampled && target.scratch.layout().is_prompt() {
                let mut row = 0;
                for (i, w) in round.work[..batch.len()].iter().enumerate() {
                    row += u64::from(w.count);
                    let bytes = rounds.geometry().hidden_row_bytes();
                    copy_cpu.add(count).write(CopyOperands {
                        source: target.scratch.get(Buffer::Hidden).map_err(invalid)?.address() + (row - 1) * bytes,
                        destination: target.scratch.get(Buffer::HeadHidden).map_err(invalid)?.address() + i as u64 * bytes,
                        bytes: bytes as u32,
                    });
                    count += 1;
                }
            }
            let prompt_shape = match &target.round {
                qwen3_5::forward::Round::Prompt(p, _) => Some((p.shape().chunks,
                    p.shape().maximum.div_ceil(rounds.metadata.layout.conv_tokens))),
                _ => None,
            };
            if mtp {
                // Claim all target writers before preparing any declared draft data.
                for (w, a) in round.work[..batch.len()].iter().zip(assignments) {
                    a.reservation()
                        .begin_write(step.id(), w.position, w.count);
                }
            }
            let mut key = round.template_key(preparation.image, &prime_rows);
            key.dimensions[ROWS + 1] = prompt_shape.map_or(0, |(chunks, conv)| u64::from(chunks) | (u64::from(conv) << 32));
            let cached = preparation.cached(&key);
            let mut recording = if cached.is_none() {
                slot.begin_recording();
                Some(preparation.slot_recording_storage(&slot, self.compiler.windows, self.compiler.local)?)
            } else { None };
            let mut sequence = recording.as_mut().map(|(storage, relocations)|
                storage.record(Some(&mut **relocations), &[]));
            let ports = core::slice::from_raw_parts_mut(copy_cpu.add(capacity).cast::<MaybeUninit<CopySlot>>(), capacity);
            if let Some(sequence) = sequence.as_mut() {
                rounds.model.append_recipe(&target, self.compiler.registry, sequence,
                    &round.work[..batch.len()], round.sampled,
                    Some(upload),
                    readback, ports).map_err(invalid)?;
            }
            if mtp {
                for i in 0..ROWS { output[IDENTITY + i].get().write(i as i64); }
                for i in 0..batch.len() {
                    output[COLUMN_BANK * ROWS + i].get().write(i64::from(round.work[i].count - 1));
                    output[NEXT_BANK * ROWS + i].get().write(i64::from(round.next[i]));
                    for column in 0..3 {
                        output[RECURRENT_TABLE + 3*i + column].get().write(i64::from(rounds.geometry().recurrent_slot(round.work[i].handle.slot, column as u32)));
                    }
                }
                if round.verify {
                    let lengths: [u32; ROWS] = core::array::from_fn(|i| round.work[i].count);
                    GREEDY.stage(output.as_ptr().add(ACCEPTANCE).cast::<u8>().cast_mut(), &lengths[..batch.len()], &tokens[..rows]);
                    if let Some(sequence) = sequence.as_mut() {
                        GREEDY.record(self.compiler.registry, sequence,
                            readback.sub((ACCEPTANCE * 8) as u64, (GREEDY.cells()*8) as u64).map_err(invalid)?,
                            bank(0)?, bank(COLUMN_BANK)?, batch.len()).map_err(invalid)?;
                        for argument in (0..64).step_by(8) { sequence.argument(argument, 0, readback.address()).map_err(invalid)?; }
                    }
                }
                if let Some(sequence) = sequence.as_mut() {
                    let spec = rounds.model.compiled().unique(qwen3_5::Op::Embedding).map_err(invalid)?;
                    let recipe = rounds.model.schema().recipe().map_err(invalid)?;
                    let mut row = 0;
                    for i in 0..batch.len() {
                        let index = if round.verify { bank(COLUMN_BANK)?.sub((i*8) as u64,8).map_err(invalid)? }
                            else { readback.sub((IDENTITY*8) as u64,8).map_err(invalid)? };
                        let emit = |sequence: &mut gpu::program::Sequence<'_>, c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| -> gpu::Result<()> {
                            qwen3_5::commands::record(&c, *rounds.model.binding.directory(), self.compiler.registry, sequence)?;
                            for argument in [0,432] { sequence.argument(argument, 0, readback.address())?; }
                            Ok(())
                        };
                        if round.verify {
                            qwen3_5::tensor::embedding(&recipe,spec.program,1,4,3,1,4,index,
                                readback.sub(((RECURRENT_TABLE+3*i)*8) as u64,24).map_err(invalid)?,
                                bank(RECURRENT_BANK)?.sub((i*8) as u64,8).map_err(invalid)?, &mut |c| emit(sequence, c)).map_err(invalid)?;
                            sequence.argument(216, 0, readback.address()).map_err(invalid)?;
                        }
                        if round.work[i].position + round.work[i].count >= round.prompt[i] {
                            let first = if round.verify { row } else { i };
                            let count = if round.verify { round.work[i].count as usize } else { 1 };
                            qwen3_5::tensor::embedding(&recipe,spec.program,1,4,count as u32,1,4,index,
                                readback.sub((first*8) as u64,(count*8) as u64).map_err(invalid)?,
                                bank(NEXT_BANK)?.sub((i*8) as u64,8).map_err(invalid)?, &mut |c| emit(sequence, c)).map_err(invalid)?;
                            if round.verify {
                                sequence.argument(216, (1 + ARGUMENTS*i + 4) as u16, arguments[ARGUMENTS*i + 4]).map_err(invalid)?;
                                sequence.argument(664, (1 + ARGUMENTS*i + 5) as u16, arguments[ARGUMENTS*i + 5]).map_err(invalid)?;
                            } else { sequence.argument(216, 0, readback.address()).map_err(invalid)?; }
                        }
                        row += round.work[i].count as usize;
                    }
                }
            }
            let identity = || readback.sub((IDENTITY * 8) as u64, (ROWS * 8) as u64).map_err(invalid);
            let stride = rounds.metadata.layout.draft_bytes();
            let mut snapshots = 0;
            let mut index_offset = METADATA * 8 + 2 * ROWS * stride;
            let mut previous_hidden = None;
            for (i, w) in batch.iter().enumerate() {
                if round.pass(i, true) {
                    let end = round.work[i].position + round.work[i].count + u32::from(round.pass(i, false));
                    let indices = readback.sub(index_offset as u64, u64::from(end) * 4).map_err(invalid)?;
                    core::ptr::copy_nonoverlapping(round.assignments[i].slots().as_ptr(),
                        output.as_ptr().cast::<u8>().cast_mut().add(index_offset).cast::<u32>(), end as usize);
                    let operands = CopyOperands { source: indices.address(), destination: target.inputs.tables.indices.address(), bytes: end * 4 };
                    copy_cpu.add(count).write(operands);
                    if let Some(sequence) = sequence.as_mut() {
                        ports[count].write(sequence.copy(operands.source, operands.destination, operands.bytes, None).map_err(invalid)?);
                    }
                    count += 1;
                    index_offset += end as usize * 4;
                }
                for prime in [true, false] {
                    let Some(shape_rows) = intent.pass_rows(w.handle, w.request, if prime { 1 } else { 2 }) else { continue; };
                    let variants = if round.verify { round.work[i].count } else { 1 };
                    let first = METADATA * 8 + snapshots * stride;
                    let mut prepared = None;
                    for variant in 0..variants {
                        round.keep[i] = if round.verify { variant + 1 } else { round.work[i].count };
                        let offset = METADATA * 8 + snapshots * stride;
                        let cells = core::slice::from_raw_parts(output.as_ptr().cast::<UnsafeCell<u8>>().add(offset), stride);
                        prepared = Some(round.draft(rounds, i, prime, readback, cells, shape_rows, &mut scratch_layout)?);
                        snapshots += 1;
                    }
                    let (draft, input) = prepared.unwrap();
                    arguments[ARGUMENTS*i + 6 + usize::from(!prime)] = readback.address() + first as u64;
                    let ids = match &draft.round { qwen3_5::forward::Round::Draft { ids, .. } => *ids, _ => unreachable!() };
                    arguments[ARGUMENTS*i + 8] = ids.address() + u64::from(round.work[i].count - 1) * 4;
                    let hidden = draft.scratch.get(Buffer::Hidden).map_err(invalid)?;
                    let row_bytes = rounds.geometry().hidden_row_bytes();
                    if prime {
                        let first: u64 = round.work[..i].iter().map(|w| u64::from(w.count)).sum();
                        copy_cpu.add(count).write(CopyOperands { source: target_hidden.unwrap().address() + first * row_bytes,
                            destination: hidden.address(), bytes: (u64::from(input.count) * row_bytes) as u32 });
                    }
                    let head = usize::from(round.prime_sample(i) && draft.scratch.layout().is_prompt());
                    if head != 0 {
                        copy_cpu.add(count + usize::from(prime)).write(CopyOperands {
                            source: hidden.address() + u64::from(input.count - 1) * row_bytes,
                            destination: draft.scratch.get(Buffer::HeadHidden).map_err(invalid)?.address(), bytes: row_bytes as u32,
                        });
                    }
                    if let Some(sequence) = sequence.as_mut() {
                        let column = readback.sub(((COLUMN_BANK * ROWS + i) * 8) as u64, 8).map_err(invalid)?;
                        let recurrent = readback.sub(((RECURRENT_BANK * ROWS + i) * 8) as u64, 8).map_err(invalid)?;
                        let spec = rounds.model.compiled().unique(qwen3_5::Op::Embedding).map_err(invalid)?;
                        let recipe = rounds.model.schema().recipe().map_err(invalid)?;
                        let emit = |sequence: &mut gpu::program::Sequence<'_>, command: gpu::program::Step<'_, (u32, qwen3_5::Op)>, slot_source: bool| -> gpu::Result<()> {
                            qwen3_5::commands::record(&command, *rounds.model.binding.directory(), self.compiler.registry, sequence)?;
                            if slot_source { sequence.argument(216, 0, readback.address())?; }
                            sequence.argument(432, 0, readback.address())
                        };
                        let metadata = readback.sub(first as u64, u64::from(variants) * stride as u64).map_err(invalid)?;
                        qwen3_5::tensor::embedding(&recipe, spec.program, 1, (stride / 2) as u32, variants,
                            spec.launch_witness().0[0], (stride / 2) as u32,
                            if round.verify { column } else { identity()? }, metadata, rounds.metadata.destination,
                            &mut |c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| emit(sequence, c, false)).map_err(invalid)?;
                        let source = ARGUMENTS*i + 6 + usize::from(!prime);
                        sequence.argument(216, (1 + source) as u16, arguments[source]).map_err(invalid)?;
                        if round.verify { sequence.argument(664, (1 + ARGUMENTS*i + 5) as u16, arguments[ARGUMENTS*i + 5]).map_err(invalid)?; }
                        if prime && round.verify {
                            let mut selected = 0;
                            rounds.model.promote_mtp(rounds.geometry(), rounds.state, input.handle.slot,
                                [column, recurrent], &mut |c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| {
                                    emit(sequence, c, false)?;
                                    let hidden = selected == 2 * rounds.geometry().layer_counts()[0];
                                    let destination = if hidden { 3 } else if selected % 2 == 0 { 0 } else { 2 };
                                    sequence.argument(0, (1 + ARGUMENTS*i + destination) as u16, arguments[ARGUMENTS*i + destination])?;
                                    if hidden || selected % 2 == 0 {
                                        let source = if hidden { 3 } else { 1 };
                                        sequence.argument(216, (1 + ARGUMENTS*i + source) as u16, arguments[ARGUMENTS*i + source])?;
                                    }
                                    selected += 1;
                                    Ok(())
                                }).map_err(invalid)?;
                        }
                        if prime {
                            let first: u64 = round.work[..i].iter().map(|w| u64::from(w.count)).sum();
                            let operands = *copy_cpu.add(count);
                            ports[count].write(sequence.copy(operands.source, operands.destination, operands.bytes, None).map_err(invalid)?);
                            if round.verify {
                                let samples = readback.sub(first * 8, u64::from(input.count) * 8).map_err(invalid)?;
                                qwen3_5::tensor::embedding(&recipe, spec.program, input.count, 2, input.count, 1, 4,
                                    identity()?, samples, ids, &mut |c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| emit(sequence, c, false)).map_err(invalid)?;
                                for (offset, argument) in [(216, 4), (440, 5), (664, 5)] {
                                    sequence.argument(offset, (1 + ARGUMENTS*i + argument) as u16, arguments[ARGUMENTS*i + argument]).map_err(invalid)?;
                                }
                            } else if input.position + input.count >= round.prompt[i] {
                                let sample = readback.sub((i * 8) as u64, 8).map_err(invalid)?;
                                let destination = ids.sub(u64::from(input.count - 1) * 4, 4).map_err(invalid)?;
                                qwen3_5::tensor::embedding(&recipe, spec.program, 1, 2, 1, 1, 4,
                                    identity()?, sample, destination,
                                    &mut |c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| emit(sequence, c, true)).map_err(invalid)?;
                                sequence.argument(0, (1 + ARGUMENTS*i + 8) as u16, arguments[ARGUMENTS*i + 8]).map_err(invalid)?;
                            }
                        } else {
                            qwen3_5::tensor::embedding(&recipe, spec.program, 1, (row_bytes / 2) as u32,
                                round.work[i].count, 1, (row_bytes / 2) as u32,
                                column, previous_hidden.unwrap(), hidden, &mut |c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| emit(sequence, c, false)).map_err(invalid)?;
                            sequence.argument(664, (1 + ARGUMENTS*i + 5) as u16, arguments[ARGUMENTS*i + 5]).map_err(invalid)?;
                            let rows = if round.work[i].count > 16 { 1 } else { round.work[i].count };
                            let samples = readback.sub(((PRIME_BANK + i) * ROWS * 8) as u64, u64::from(rows) * 8).map_err(invalid)?;
                            qwen3_5::tensor::embedding(&recipe, spec.program, 1, 2, rows, 1, 4,
                                if rows == 1 { identity()? } else { column }, samples, ids,
                                &mut |c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| emit(sequence, c, true)).map_err(invalid)?;
                            if round.work[i].count <= 16 { sequence.argument(664, (1 + ARGUMENTS*i + 5) as u16, arguments[ARGUMENTS*i + 5]).map_err(invalid)?; }
                        }
                        previous_hidden = Some(hidden);
                        rounds.model.append_recipe(&draft, self.compiler.registry, sequence,
                            core::slice::from_ref(&input), round.prime_sample(i), None, readback,
                            &mut ports[count + usize::from(prime)..count + usize::from(prime) + head]).map_err(invalid)?;
                    }
                    count += usize::from(prime) + head;
                }
            }
            let port_operands = core::slice::from_raw_parts(copy_cpu, count);
            let program = if let Some(sequence) = sequence {
                let recorded = sequence.finish_template().map_err(invalid)?;
                let ports = core::slice::from_raw_parts(ports.as_ptr().cast::<CopySlot>(), count);
                preparation.retain_and_install(&recorded, ports,
                    key, layouts.into_iter().collect())?
            } else { cached.unwrap() };
            if !mtp {
                return self.bind_target_step(program, slot, &port_operands[..count], step, output, round.sampled);
            }
            let receipt = &output[NEXT_BANK * ROWS..NEXT_BANK * ROWS + batch.len()];
            for i in 0..batch.len() { round.keep[i] = round.work[i].count; }
            let (storage, _) = preparation.slot_recording_storage(&slot, self.compiler.windows, self.compiler.local)?;
            frame.write(Flight { round, rounds, output, timing: storage.timing });
            let bound = modelos_core::model::program::bind(
                program, slot, storage, (&port_operands[..count], arguments), &[],
            )?;
            let submission = bound.submission(self.compiler.mappings);
            self.device.as_mut().unwrap().prepare(submission)?;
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
            let nodes = core::slice::from_raw_parts(destination, 1);
            let sampled = (*frame).round.sampled;
            let step = bound
                .prepare_step(
                    step,
                    nodes,
                    sampled.then_some(receipt),
                )
                .map_err(|(e, _)| e)?;
            self.retained = Some(RetainedRound::Mtp(&mut *frame));
            Ok(step)
        })();
        if result.is_err() && self.retained.is_none() && self.device.as_ref().unwrap().in_flight() == 0 {
            self.device.as_mut().unwrap().clear_prepared()?;
            for a in self.compiler.inputs.assignments() {
                if a.reservation().writer() == Some(serial) {
                    unsafe { a.reservation().release_writer_after_fence() };
                }
            }
            unsafe { self.compiler.inputs.clear_assignments() };
        }
        result
    }
    pub(super) fn retire_mtp(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let Some(RetainedRound::Mtp(flight)) = self.retained.as_mut() else { return Err(Error::State); };
        let batch = flight.round.batch;
        if !proof.succeeded() {
            if proof.was_accepted() {
                self.in_place_failed = true;
                return Err(Error::Engine);
            }
            for a in self.compiler.inputs.assignments() {
                unsafe { a.reservation().release_writer_after_fence() };
            }
            self.device.as_mut().unwrap().clear_prepared()?;
            self.retained = None;
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(Error::State);
        }
        if let Err(error) = flight.collect() {
            self.in_place_failed = true;
            return Err(error);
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
            if work.position >= flight.round.prompt[i] {
                self.compiler.inputs.outcome(work).set(modelos_core::engine::policy::DraftOutcome {
                    rows: if flight.round.verify { work.count } else { 1 },
                    accepted: flight.round.keep[i] - 1,
                    ms: unsafe { flight.timing.and_then(|t| t.elapsed_ns_after_fence()).unwrap_or(0) } as f64 / 1_000_000.0,
                    ..Default::default()
                });
            }
        }
        self.device.as_mut().unwrap().clear_prepared()?;
        out.copy_from_slice(&flight.round.answers[..batch.len()]);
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
    const IMAGE: modelos_core::resources::ObjectId = modelos_core::resources::ObjectId { namespace: 0, slot: 0 };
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
            passes: 3,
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
    fn accepted_device_columns_publish_the_exact_cached_answer() {
        // Owner publication consumes the supplied accepted device column.
        let batch = [input(4)];
        let mut r = round(&batch, 3, 2, 8);
        r.states[0].drafts_at = 4;
        r.states[0].draft_input = 100;
        r.states[0].drafts = [101, 102];
        r.states[0].draft_count = 2;
        let mut samples = [0; ROWS];
        samples[..3].copy_from_slice(&[101, 999, 103]);
        r.keep[0] = 2;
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
        first.keep[0] = 1;
        first.accept(&samples);
        assert_eq!((first.keep[0], first.answers[0], first.next[0]), (1, 999, 999));
        assert_eq!(first.states[0].cached(5, 999), None);
        // Request state bases are bound through the same argument manifest.
        let original = first.template_key(IMAGE, &[3; ROWS]);
        first.work[0].handle.slot = 5;
        assert_eq!(first.template_key(IMAGE, &[3; ROWS]), original);
        let relocated = first.template_key(IMAGE, &[3; ROWS]);
        first.states[0].previous = 3;
        assert_eq!(first.template_key(IMAGE, &[3; ROWS]), relocated);
        let mut fresh = round(&batch, 1, 2, 9);
        fresh.work[0].position = 0;
        fresh.passes = 1;
        let initialized = fresh.template_key(IMAGE, &[3; ROWS]);
        fresh.work[0].handle.slot = 5;
        assert_eq!(fresh.template_key(IMAGE, &[3; ROWS]), initialized, "fresh clears bind their physical rows");
    }
    #[test]
    fn terminal_budget_omits_a_second_pass_before_recording() {
        let batch = [input(4)];
        let mut r = round(&batch, 1, 2, 5);
        r.passes = 1;
        assert!(!r.prime_sample(0));
        assert!(!r.pass(0, false));
        let ready = round(&batch, 1, 2, 9);
        assert!(ready.prime_sample(0));
        assert!(ready.pass(0, false));
        assert_ne!(ready.template_key(IMAGE, &[3; ROWS]), r.template_key(IMAGE, &[3; ROWS]));
        let mut full = round(&batch, 3, 2, 7);
        full.passes = 1;
        assert!(full.prime_sample(0));
        assert!(!full.pass(0, false));
        full.keep[0] = 1;
        full.first_draft = 777;
        full.second(0, 0);
        assert_eq!(full.states[0].draft_count, 1);
    }
    #[test]
    fn draft_shapes_follow_the_frozen_pass_instead_of_target_counts() {
        let batch = [input(0)];
        let r = round(&batch, 3, 2, 16);
        assert_eq!(r.template_key(IMAGE, &[2; ROWS]), r.template_key(IMAGE, &[3; ROWS]));
        assert_ne!(r.template_key(IMAGE, &[1; ROWS]), r.template_key(IMAGE, &[3; ROWS]));
        assert_ne!(r.template_key(IMAGE, &[3; ROWS]), r.template_key(IMAGE, &[128; ROWS]));
    }

    #[test]
    fn target_only_prompt_shapes_keep_the_request_count() {
        let pair = [input(0); 2];
        let triple = [input(0); 3];
        let shape = |batch, counts: &[u32]| {
            let mut r = round(batch, counts[0], 128, 256);
            r.phase = Phase::Prefill;
            r.passes = 0;
            r.verify = false;
            r.sampled = false;
            for (i, &count) in counts.iter().enumerate() {
                r.work[i] = Work { count, ..batch[i] };
                r.prompt[i] = 128;
            }
            r.template_key(IMAGE, &[3; ROWS])
        };
        assert_ne!(shape(&pair, &[2, 2]), shape(&triple, &[1, 1, 2]));
    }

    #[test]
    fn nonterminal_prompt_primes_known_inputs_without_a_sample_or_second_pass() {
        let batch = [input(0)];
        let mut r = round(&batch, 128, 256, 260);
        r.phase = Phase::Prefill;
        r.passes = 1;
        r.verify = false;
        r.sampled = true;
        let sampled = r.template_key(IMAGE, &[3; ROWS]);
        r.sampled = false;
        assert_ne!(r.template_key(IMAGE, &[3; ROWS]), sampled);
        r.next[0] = 55;
        assert!(!r.prime_sample(0));
        assert!(!r.pass(0, false));
        r.keep[0] = 128;
        r.accept(&[0; ROWS]);
        assert_eq!((r.keep[0], r.next[0], r.states[0].keep), (128, 55, 0));
        assert!(!r.proposes(0));
    }
}
