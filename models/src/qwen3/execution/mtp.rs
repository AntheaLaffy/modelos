// SPDX-License-Identifier: MIT
//! Retained GPU-only hybrid passes in the engine's original Step.
use crate::qwen;
use super::{
    read_cells, Binding, RetainedRound,
};
use crate::{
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
    memory::{KvReservation, state::transfer::MappedRange},
    model::program::{ProgramStep, CompletedStep, SlotLease},
    Error, Phase, Result, Work,
};
pub(crate) const ARGUMENTS: usize = 8; // State bases, sample, length and metadata banks.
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
pub(super) struct MtpRound<'a> {
    count: usize,
    pub(super) work: [Work; ROWS],
    phase: Phase,
    verify: bool,
    pub(super) sampled: bool,
    passes: u32, // Recorded pass presence, retained with its fenced output banks.
    keep: [u32; ROWS],
    answers: [u32; ROWS],
    next: [u32; ROWS],
    states: [Speculation; ROWS],
    prompt: [u32; ROWS],
    capacity: [u32; ROWS],
    known: [&'a [UnsafeCell<u32>]; ROWS],
    assignments: &'a [&'a KvReservation],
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
        for i in 0..self.count {
            let w = self.work[i];
            let keep = self.keep[i];
            let at = if self.verify { row } else { i };
            let end = w.position + keep;
            self.states[i].draft_count = 0;
            self.states[i].keep = 0;
            self.states[i].previous = if self.verify && !self.pass(i, true) { keep } else { 0 };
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
    fn template_key(&self, prime_rows: &[u32; ROWS], attention_blocks: u32, partition: bool, copies: usize) -> modelos_core::model::graph::TemplateKey {
        let mut dimensions = [0; 20];
        for i in 0..self.count {
            dimensions[ROWS] += 1 + (u64::from(self.work[i].count) << 8)
                + (u64::from(self.work[i].position == 0) << 40)
                + (u64::from(self.verify && self.states[i].previous != 0) << 48);
            dimensions[i] = u64::from(if self.pass(i, true) { prime_rows[i] } else { 0 })
                | (u64::from(self.pass(i, true) && self.prime_sample(i)) << 32)
                | (u64::from(self.pass(i, false)) << 33)
                | (u64::from(self.pass(i, true) && !self.verify && self.work[i].position + self.work[i].count >= self.prompt[i]) << 34);
        }
        dimensions[ROWS + 2] = attention_blocks.into();
        // The split path changes both launches and the attention destination.
        dimensions[ROWS + 3] = copies as u64 | (u64::from(partition) << 63);
        modelos_core::model::graph::TemplateKey {
            shape: match (self.phase == Phase::Decode, self.passes != 0) {
                (true, true) => crate::qwen::arch::HYBRID_DECODE_CLASS,
                (true, false) => crate::qwen::arch::HYBRID_FULL_TARGET_CLASS,
                (false, true) => crate::qwen::arch::HYBRID_PREFILL_CLASS,
                (false, false) => crate::qwen::arch::HYBRID_PREFILL_TARGET_CLASS,
            },
            mask: crate::qwen::arch::mask(self.phase != Phase::Decode, self.verify, self.sampled),
            dimensions,
        }
    }
}
trait SplitCopies { fn split_copies(&mut self, uploads: usize, hidden: usize, head: usize, logits: usize, sampled_rows: u64); }
impl SplitCopies for modelos_core::model::graph::TemplateKey {
    /// Copy phases run at different graph points, so equal totals with different splits must not share a template.
    /// Bits of the last dimension: copies 0..16 (bounded by `copy_ports`), uploads 16..32, sampled rows 32..48, 5 bits each for hidden, head, logits.
    fn split_copies(&mut self, uploads: usize, hidden: usize, head: usize, logits: usize, sampled_rows: u64) {
        self.dimensions[ROWS + 3] |= (uploads as u64) << 16 | sampled_rows << 32 | (hidden as u64) << 48 | (head as u64) << 53 | (logits as u64) << 58;
    }
}
pub(crate) struct Flight<'a> {
    pub(super) round: MtpRound<'a>,
    rounds: Rounds<'a>,
    output: &'a [UnsafeCell<i64>],
}
#[repr(C)]
struct Prepared<'a> {
    flight: MaybeUninit<Flight<'a>>,
    assignments: [MaybeUninit<&'a KvReservation>; ROWS],
    candidates: [MaybeUninit<UnsafeCell<u32>>; ROWS],
    arguments: &'a [u64],
    indices: u64,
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
            self.round.work[..self.round.count].iter().map(|w| w.count as usize).sum()
        } else { self.round.count };
        let samples = if self.round.sampled { self.samples(0, count)? } else { [0; ROWS] };
        if self.round.verify {
            for i in 0..self.round.count {
                // Validate the device return once, after the enclosing GPU fence.
                let column = unsafe { self.output[COLUMN_BANK * ROWS + i].get().read_volatile() };
                if column < 0 || column >= i64::from(self.round.work[i].count) { return Err(Error::Engine); }
                self.round.keep[i] = column as u32 + 1;
            }
        }
        self.round.accept(&samples);
        for i in 0..self.round.count {
            if self.round.pass(i, true) {
                self.round.first_draft = if self.round.proposes(i) {
                    self.samples(PRIME_BANK + i, 1)?[0]
                } else { 0 };
                let second = if self.round.pass(i, false) && self.round.proposes(i) && self.round.room(i) >= 3 {
                    self.samples(SECOND_BANK + i, 1)?[0]
                } else { 0 };
                self.round.second(i, second);
            }
        }
        Ok(())
    }
    pub(super) fn retire(&mut self, proof: &CompletedStep<'_>, inputs: &mut super::Inputs<'a>, out: &mut [u32]) -> Result<()> {
        self.collect()?;
        let vocab = self.rounds.model.schema().facts().vocab as usize;
        let offset = Flight::readback_cells(self.rounds.metadata.layout.draft_bytes())? as usize * 8;
        for (i, &w) in self.round.work[..self.round.count].iter().enumerate() {
            let sampling = inputs.sampling(w);
            if sampling.is_greedy() || w.position + self.round.keep[i] < self.round.prompt[i] { continue; }
            let logits = unsafe { core::slice::from_raw_parts(self.output.as_ptr().cast::<u8>().add(offset).cast::<f32>().add(i * vocab), vocab) };
            self.round.answers[i] = modelos_core::engine::sample_logits_f32(logits, sampling,
                u64::from(w.position + self.round.keep[i])).ok_or(Error::Invalid)?;
            self.round.states[i] = Speculation::EMPTY;
        }
        let count = self.round.count;
        unsafe {
            inputs.commit_work(
                proof,
                &self.round.work[..count],
                &self.round.keep[..count],
            )
        };
        for (i, &work) in self.round.work[..count].iter().enumerate() {
            inputs.set_speculation(work, self.round.states[i]);
            if work.position >= self.round.prompt[i] {
                inputs.outcome(work).set(modelos_core::engine::policy::DraftOutcome {
                    rows: if self.round.verify { work.count } else { 1 },
                    accepted: self.round.keep[i] - 1,
                    ms: proof.kernel_ns as f64 / 1_000_000.0,
                    ..Default::default()
                });
            }
        }
        out.copy_from_slice(&self.round.answers[..count]);
        Ok(())
    }

}
/// The Step slot retains the whole flight until the one GPU fence.
impl Flight<'_> {
    pub(crate) fn copy_ports(geometry: &qwen3_5::state::Layout, batch: usize) -> usize {
        // The activation retains a 4 KiB zero source; each cell doubles it.
        let clears: usize = geometry.cell_bytes().into_iter()
            .map(|bytes| 1 + bytes.div_ceil(4096).next_power_of_two().ilog2() as usize).sum();
        // Include target-hidden saves and each live Request's head gather.
        6 + 4 * batch + geometry.layer_counts()[0] as usize * (clears + 2 * batch.saturating_sub(1))
            + if geometry.has_mtp() { ROWS + 2 * batch + geometry.layer_counts()[0] as usize * (ROWS + 2 * batch) } else { 0 }
    }
    pub(crate) fn readback_cells(draft_bytes: usize) -> Result<u32> {
        u32::try_from(METADATA as u64 + 2 * ROWS as u64 * draft_bytes.div_ceil(8) as u64)
            .map_err(|_| Error::Capacity)
    }
    pub(crate) fn layout() -> StepStorage {
        StepStorage::new::<Prepared<'_>>()
    }
}
impl<'a> Binding<'a> {

    pub(super) fn speculation(&self, w: Work) -> Speculation {
        if let Some(RetainedRound::Mtp(flight)) = self.retained.as_ref() {
            let r = &flight.round;
            if let Some(i) = r.work[..r.count].iter().position(|old| old.handle == w.handle) {
                let old = r.work[i];
                let next = old.position + if old.position < r.prompt[i] { old.count } else { 1 };
                let room = r.capacity[i] - next;
                if w.position == next {
                    return Speculation { previous: if r.verify && !r.pass(i, true) { next - old.position } else { 0 }, drafts_at: next, draft_input: w.token,
                        draft_count: if next >= r.prompt[i] && r.pass(i, true) && room >= 2 { (room - 1).min(1 + u32::from(r.pass(i, false))) } else { 0 },
                        ..Speculation::EMPTY };
                }
            }
        }
        self.inputs.speculation(w)
    }
    /// Record known rows into this slot without claiming writers or submitting.
    pub(super) fn prepare_hybrid_program(
        &mut self, rounds: Rounds<'a>, phase: Phase, batch: &[Work],
        intent: modelos_core::engine::policy::batch::BatchIntent<'_>, slot: &mut SlotLease<'a, 'a>,
    ) -> Result<()> {
        unsafe {
            let mtp = rounds.layout.has_mtp();
            let preparation = self.stable_preparation;
            let layout = Flight::layout();
            let extra_cpu = slot.aliases().extra.as_mut_ptr().cast::<u8>();
            let prepared = extra_cpu.add(layout.frame).cast::<Prepared<'a>>();
            let frame = core::ptr::addr_of_mut!((*prepared).flight).cast::<Flight<'a>>();
            let assignment_cpu = core::ptr::addr_of_mut!((*prepared).assignments).cast::<&'a KvReservation>();
            let candidates = core::ptr::addr_of_mut!((*prepared).candidates).cast::<UnsafeCell<u32>>();
            let mut candidate = 0;
            let mut round = MtpRound {
                count: batch.len(),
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
            let mut real_indices = 0;
            for (i, (&w, passes)) in batch.iter().zip(intent.request_passes()).enumerate() {
                // The owner retains this reservation through every pass of the Step.
                let reservation = &*(self.inputs.reservation(w) as *const KvReservation);
                assignment_cpu.add(i).write(reservation);
                let prompt = self.inputs.prompt(w);
                round.prompt[i] = prompt.len() as u32;
                round.capacity[i] = reservation.capacity();
                let rows = passes[0].target_rows;
                for pass in passes[1..].iter().filter(|_| self.inputs.sampling(w).is_greedy()) {
                    round.passes |= 1 << (2 * i + usize::from(pass.pass - 1));
                }
                let input = Work { count: rows, ..w };
                round.work[i] = input;
                round.keep[i] = rows;
                if mtp {
                    round.states[i] = self.speculation(w);
                    // A pending selection must restore state even for one input.
                    if phase == Phase::Decode {
                        round.verify |= rows > 1 || round.states[i].previous != 0;
                    }
                    round.known[i] = if w.position < round.prompt[i] {
                        self.inputs.round_tokens(input)
                    } else {
                        let proposals = round.states[i].proposals(w.position, w.token);
                        for (j, token) in core::iter::once(w.token).chain(proposals.iter().copied()).take(rows as usize).enumerate() {
                            candidates.add(candidate + j).write(UnsafeCell::new(token));
                        }
                        let cells = core::slice::from_raw_parts(candidates.add(candidate), rows as usize);
                        candidate += rows as usize;
                        cells
                    };
                }
                let end = input.position + input.count;
                real_indices += end;
                round.next[i] = prompt.get(end as usize).copied().unwrap_or(0);
                round.sampled |= end >= round.prompt[i];
                decode += u32::from(w.position >= round.prompt[i]);
            }
            let assignments = core::slice::from_raw_parts(assignment_cpu, batch.len());
            round.assignments = assignments;
            let aliases = slot.aliases();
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
            };
            let mut tokens = [0; ROWS];
            let mut previous = [None; ROWS];
            let mut rows = 0;
            for i in 0..if round.verify { batch.len() } else { 0 } {
                for cell in round.known[i] {
                    tokens[rows] = core::ptr::read_volatile(cell.get());
                    rows += 1;
                }
                previous[i] = (round.states[i].previous != 0).then_some(round.states[i].previous);
            }
            let (source, cpu) = (aliases.storage.rows, &*aliases.rows);
            let mut scratch_layout = |rows, prompt| {
                let layouts = &mut self.hybrid_layouts;
                if let Some(layout) = layouts.iter().find(|l| l.shape() == (rows, prompt)) {
                    return Ok(*layout);
                }
                let layout = qwen3_5::workspace::Layout::for_shape(rounds.model.schema(), &rounds.model.architecture(), rows, prompt)?;
                layouts.push(layout);
                Ok(layout)
            };
            let (target, written) = rounds
                .prepare(
                    &round.work[..batch.len()],
                    self.inputs.words(),
                    assignments,
                    decode,
                    bank(0),
                    round.verify.then_some(qwen3_5::metadata::Verification {
                        tokens: &tokens[..rows],
                        previous: &previous[..batch.len()],
                    }),
                    None,
                    cpu,
                    &mut scratch_layout,
                )?;
            let index_destination = target.inputs.tables.indices.address();
            let sinks = written.summary.indices - real_indices;
            let index_uploads = self.inputs.index_copies(&round.work[..batch.len()], index_destination,
                round.work[..batch.len()].iter().map(|w| w.position + w.count))
                .chain((sinks != 0).then(|| CopyOperands { source: rounds.metadata.zeros.address(),
                    destination: index_destination + u64::from(real_indices) * 4, bytes: sinks * 4 }));
            let sampled_rows = round.work[..batch.len()].iter().enumerate().fold(0u64, |mask, (i, &w)| mask
                | (u64::from(!self.inputs.sampling(w).is_greedy() && w.position + w.count >= round.prompt[i]) << i));
            let logits_offset = u64::from(Flight::readback_cells(rounds.metadata.layout.draft_bytes())?) * 8;
            let capacity = Flight::copy_ports(&rounds.layout, batch.len());
            let copy_cpu = extra_cpu.add(layout.bytes).cast::<CopyOperands>();
            let mut count = 0;
            for upload in written.uploads(&rounds.metadata.layout, source.address(), rounds.metadata.destination.address()).chain(index_uploads) {
                copy_cpu.add(count).write(upload);
                count += 1;
            }
            let uploads = core::slice::from_raw_parts(copy_cpu, count);
            let target_ports = target.copy_ports(round.sampled, round.passes != 0,
                core::slice::from_raw_parts_mut(copy_cpu.add(count).cast::<MaybeUninit<CopyOperands>>(), capacity - count))?;
            count += target_ports.operands.len();
            let logits_start = count;
            let vocab = rounds.model.schema().facts().vocab;
            let mut row = 0;
            for (i, w) in round.work[..batch.len()].iter().enumerate() {
                if sampled_rows >> i & 1 != 0 {
                    let offset = u64::from(if round.verify { row + w.count - 1 } else { i as u32 }) * u64::from(vocab) * 4;
                    let copy = CopyOperands {
                        source: target.scratch.get(Buffer::LogitsFloat).address() + offset,
                        destination: readback.address() + logits_offset + i as u64 * u64::from(vocab) * 4, bytes: vocab * 4,
                    };
                    // Verification may select strided source rows; merge only adjacent ranges.
                    let previous = core::slice::from_raw_parts_mut(copy_cpu.add(logits_start), count - logits_start).last_mut();
                    if let Some(previous) = previous.filter(|p| p.source + u64::from(p.bytes) == copy.source
                        && p.destination + u64::from(p.bytes) == copy.destination) {
                        previous.bytes += copy.bytes;
                    } else {
                        copy_cpu.add(count).write(copy);
                        count += 1;
                    }
                }
                row += w.count;
            }
            let logits_ports = logits_start..count;
            // Only declared pointer fields are resolved through the current owner's ranges.
            let indices = |w: Work| self.inputs.range.sub(
                (self.inputs.layout.ids + self.inputs.bank(w) * 4) as u64,
                u64::from(self.inputs.reservation(w).capacity()) * 4);
            let ranges = [readback, rounds.workspace, rounds.state, rounds.metadata.destination, rounds.metadata.zeros]
                .into_iter().chain(batch.iter().copied().map(indices)).chain(rounds.model.binding.parts().iter().map(|p|
                    MappedRange::over(p.mapping, p.more, 0, p.source.bytes)));
            let base_ports = if mtp { ARGUMENTS * batch.len() } else { 0 };
            let arguments = core::slice::from_raw_parts_mut(
                extra_cpu.add(layout.bytes + capacity * (core::mem::size_of::<CopyOperands>() + core::mem::size_of::<CopySlot>())).cast::<u64>(),
                base_ports + 5 + batch.len() + rounds.model.binding.parts().len(),
            );
            for (port, range) in ranges.enumerate() { arguments[base_ports + port] = range.address(); }
            let mut row = 0;
            for (i, w) in round.work[..if mtp { batch.len() } else { 0 }].iter().enumerate() {
                let geometry = rounds.layout;
                let slot = u64::from(geometry.canonical_slot(w.handle.slot));
                let [conv, recurrent] = geometry.cell_bytes();
                arguments[ARGUMENTS*i..ARGUMENTS*(i+1)].copy_from_slice(&[
                    rounds.state.address() + slot * conv,
                    rounds.state.address() + slot * u64::from(geometry.mtp_columns()) * conv,
                    rounds.state.address() + slot * recurrent,
                    geometry.mtp_hidden(rounds.state, w.handle.slot, 0).address(),
                    readback.address() + row as u64 * 8, u64::from(w.count), 0, 0,
                ]);
                row += w.count as usize;
            }
            let prompt_shape = match &target.round {
                qwen3_5::forward::Round::Prompt(p, _) => Some((p.shape().chunks,
                    p.shape().maximum.div_ceil(rounds.metadata.layout.conv_tokens))),
                _ => None,
            };
            let ports = core::slice::from_raw_parts_mut(copy_cpu.add(capacity).cast::<MaybeUninit<CopySlot>>(), capacity);
            if mtp {
                for i in 0..ROWS { output[IDENTITY + i].get().write(i as i64); }
                for i in 0..batch.len() {
                    output[COLUMN_BANK * ROWS + i].get().write(i64::from(round.work[i].count - 1));
                    output[NEXT_BANK * ROWS + i].get().write(i64::from(round.next[i]));
                    for column in 0..3 {
                        output[RECURRENT_TABLE + 3*i + column].get().write(i64::from(rounds.layout.recurrent_slot(round.work[i].handle.slot, column as u32)));
                    }
                }
            }
            let stride = rounds.metadata.layout.draft_bytes();
            let mut snapshots = 0;
            let mut drafts = core::array::from_fn::<_, ROWS, _>(|_| [None, None]);
            for (i, passes) in intent.request_passes().enumerate() {
                for pass in passes[1..].iter().filter(|_| self.inputs.sampling(batch[i]).is_greedy()) {
                    let (prime, shape_rows) = (pass.pass == 1, pass.target_rows);
                    let shape_rows = rounds.model.schema().recipe.physical_rows(b"embedding", shape_rows)?;
                    let draft_layout = scratch_layout(shape_rows, (shape_rows > 1).then_some((1, 1)))?;
                    let draft_output = bank(if prime { PRIME_BANK + i } else { SECOND_BANK + i });
                    let variants = if round.verify { round.work[i].count } else { 1 };
                    let first = METADATA * 8 + snapshots * stride;
                    let mut prepared = None;
                    for variant in 0..variants {
                        round.keep[i] = if round.verify { variant + 1 } else { round.work[i].count };
                        let offset = METADATA * 8 + snapshots * stride;
                        let cells = core::slice::from_raw_parts(output.as_ptr().cast::<UnsafeCell<u8>>().add(offset), stride);
                        let count = if prime { round.keep[i] } else { 1 };
                        let known = if prime && count > 1 { &round.known[i][1..count as usize] } else { &[] };
                        let next = if prime { round.next[i] } else { round.first_draft };
                        let input = Work {
                            position: round.work[i].position + if prime { 0 } else { round.keep[i] },
                            count,
                            token: known.first().map_or(next, |cell| cell.get().read_volatile()),
                            ..round.work[i]
                        };
                        let (draft, _) = rounds.prepare(
                            core::slice::from_ref(&input), &[], &assignments[i..i + 1], 0,
                            draft_output, None, Some(qwen3_5::metadata::Draft { known, next, rows: shape_rows }),
                            cells, |_, _| Ok(draft_layout),
                        )?;
                        prepared = Some((draft, input));
                        snapshots += 1;
                    }
                    let (mut draft, input) = prepared.unwrap();
                    draft.inputs.tables.indices = indices(input);
                    arguments[ARGUMENTS*i + 6 + usize::from(!prime)] = readback.address() + first as u64;
                    let ids = match &draft.round { qwen3_5::forward::Round::Draft { ids, .. } => *ids, _ => unreachable!() };
                    let hidden = draft.scratch.get(Buffer::Hidden);
                    let row_bytes = rounds.layout.hidden_row_bytes();
                    if prime {
                        let first = (arguments[ARGUMENTS*i + 4] - readback.address()) / 8;
                        copy_cpu.add(count).write(CopyOperands { source: target.scratch.get(Buffer::MtpTarget).address() + first * row_bytes,
                            destination: hidden.address(), bytes: (u64::from(input.count) * row_bytes) as u32 });
                    }
                    let handoffs = usize::from(prime) * (1 + usize::from(!round.verify && round.work[i].position + round.work[i].count >= round.prompt[i]));
                    if handoffs == 2 {
                        let destination = ids.address() + u64::from(input.count - 1) * 4;
                        copy_cpu.add(count + 1).write(CopyOperands {
                            source: readback.address() + i as u64 * 8, destination, bytes: 4,
                        });
                    }
                    let draft_ports = draft.copy_ports(round.prime_sample(i), false,
                        core::slice::from_raw_parts_mut(copy_cpu.add(count + handoffs).cast::<MaybeUninit<CopyOperands>>(),
                            capacity - count - handoffs))?;
                    let start = count;
                    count += handoffs + draft_ports.operands.len();
                    drafts[i][usize::from(!prime)] = Some((draft, input, first, variants, start, Some(draft_ports)));
                }
            }
            let mut key = round.template_key(&core::array::from_fn(|i| drafts[i][0].as_ref().map_or(0, |d| d.0.scratch.layout.rows())), target.inputs.summary.blocks, target.inputs.summary.partition, count);
            let [hidden, head] = target_ports.phases();
            key.split_copies(uploads.len(), hidden, head, logits_ports.len(), sampled_rows);
            key.dimensions[ROWS + 1] = prompt_shape.map_or(0, |(chunks, conv)| u64::from(chunks) | (u64::from(conv) << 32));
            key.dimensions[ROWS + 2] |= u64::from(rounds.layout.kv_tokens()) << 32;
            let port_operands = core::slice::from_raw_parts(copy_cpu, count);
            let (cached, mut vendor_image) = preparation.template.cached(&key,
                #[cfg(target_os = "linux")] self.vendor.as_mut().map(|v| v as &mut dyn modelos_core::gpu::program::Stream),
                #[cfg(not(target_os = "linux"))] None, None, port_operands)?;
            let mut recording = if cached.is_none() && vendor_image.is_none() {
                slot.begin_recording();
                Some(slot.recording_storage(self.windows.unwrap(), self.local.unwrap()))
            } else { None };
            let sequence = if recording.is_some() || vendor_image.as_ref().is_some_and(|(_, ready)| !*ready) {
                let mut sequence = if let Some((storage, relocations)) = recording.as_mut() {
                    storage.record(&mut **relocations, &[])
                } else {
                    #[cfg(target_os = "linux")]
                    { gpu::program::Sequence::on_stream(self.vendor.as_mut().unwrap(), &[]) }
                    #[cfg(not(target_os = "linux"))]
                    { unreachable!() }
                };
                let frames = &rounds.model.schema().recipe;
                let identity = readback.sub((IDENTITY * 8) as u64, (ROWS * 8) as u64);
                let argument = |port: usize| ((1 + base_ports + port) as u16, arguments[base_ports + port]);
                let record = |sequence: &mut gpu::program::Sequence<'_>, command: gpu::program::Step<'_>, pointers: &mut dyn Iterator<Item = (usize, u16, u64, u64)>, patches: &[(usize, usize)], copy: Option<usize>| -> gpu::Result<Option<CopySlot>> {
                    let copied = match command {
                        gpu::program::Step::Copy { source, destination, bytes } => {
                            let copied = sequence.copy(source, destination, bytes, None, copy)?;
                            if copy.is_none() { sequence.copy_arguments(core::array::from_fn(|_| { let (_, port, base, _) = pointers.next().unwrap(); (port, base) })); }
                            Some(copied)
                        }
                        gpu::program::Step::Kernel { role, parameters, grid, block, shared } => {
                            let program = u32::from_le_bytes(role.get(..4).ok_or(gpu::Error::Invalid)?.try_into().unwrap());
                            let entry = &self.registry.entries[rounds.model.binding.directory().program_ordinal(program) as usize];
                            sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, None, entry.vendor)?;
                            for (offset, port, base, scale) in pointers.filter(|(offset, _, _, _)| !patches.iter().any(|(at, _)| at == offset)) {
                                sequence.argument(offset, port, base, scale)?;
                            }
                            None
                        }
                    };
                    for &(offset, port) in patches { sequence.argument(offset, (1 + port) as u16, arguments[port], 1)?; }
                    Ok(copied)
                };
                let gather = |sequence: &mut gpu::program::Sequence<'_>, shape: [u32; 5], index: MappedRange<'_>, source: MappedRange<'_>, destination: MappedRange<'_>, ports: [usize; 3], patches: &[(usize, usize)]| -> gpu::Result<()> {
                    let [rows, width, count, threads, stride] = shape;
                    frames.stage(b"index_select", 0, |name| Ok(match name {
                        b"rows" => rows, b"columns" => width, b"vocab" => count,
                        b"blocks" => threads, b"stride" => stride, _ => return Err(gpu::Error::Unsupported),
                    }.into()), &[destination.address(), source.address(), index.address()],
                        (&|_| (0, 0), &ports.map(argument)), &mut |step, pointers| record(sequence, step, pointers, patches, None).map(|_| ()))
                };
                let append = |sequence: &mut gpu::program::Sequence<'_>, wave: &Wave<'_, '_>, sample, start: usize, mut bound: qwen3_5::forward::CopyPorts<'_>, copies: &mut [MaybeUninit<CopySlot>], tail: Option<(MappedRange<'_>, usize)>, indices_port: usize| -> gpu::Result<()> {
                    let layout = &wave.scratch.layout;
                    let graph = rounds.model.architecture().with_facts(layout.facts());
                    let mask = if matches!(wave.round, qwen3_5::forward::Round::Draft { .. }) {
                        (1 << qwen::arch::segment::DRAFT) | (u32::from(sample) << qwen::arch::segment::DECODE_SAMPLE)
                    } else { qwen::arch::mask(layout.is_prompt(), true, sample) };
                    modelos_core::model::graph::compose(&graph, wave,
                        0..rounds.model.schema().facts().layers, mask, layout.rows(), (wave.scratch.range.address(), layout.offsets()), gpu::Error::from,
                        |op, layer, _, operands| {
                            if let Some((index, length)) = tail.filter(|_| op == "sample" && wave.scratch.layout.is_prompt()) {
                                let width = rounds.layout.hidden_row_bytes() as u32 / 2;
                                gather(sequence, [1, width, wave.inputs.requests[0].tokens, 1, width], index,
                                    wave.scratch.get(Buffer::Hidden), wave.scratch.get(Buffer::HeadHidden), [1, 1, 0], &[(664, length)])?;
                            }
                            let mut bindings = [(0, 0); modelos_core::model::graph::OPERANDS];
                            for (binding, r) in bindings.iter_mut().zip(operands) {
                                use modelos_core::model::graph::Operand;
                                *binding = argument(match r.kind {
                                    Operand::BUFFER => 1, Operand::STATE => 2,
                                    Operand::LIVE => match r.index { 5 => 4, 6 => 0, 7 => indices_port, 14 => 1, 26..=29 => 2, _ => 3 },
                                    Operand::WEIGHT => {
                                        let tensor = rounds.model.binding.directory().tensor(r.index);
                                        5 + batch.len() + rounds.model.binding.parts().iter().position(|p| p.source.offset <= tensor.offset && tensor.offset < p.source.offset + p.source.bytes).unwrap()
                                    }
                                    _ => continue,
                                });
                            }
                            wave.lower(op, layer, operands, &bindings[..operands.len()], &mut bound, &mut |command, pointers, port| {
                                if let (Some(port), Some(copy)) = (port, record(sequence, command, pointers, &[], port.map(|port| start + port))?) {
                                    copies[start+port].write(copy);
                                }
                                Ok(())
                            })
                        })?;
                    Ok(())
                };
                let mut target_ports = Some(target_ports);
                modelos_core::model::graph::compose_program(&rounds.model.schema().program, |e| e,
                    |name, request, index, bind| {
                        use modelos_core::model::graph::Fragment;
                        let i = request as usize;
                        if index != 0 || i >= batch.len() { return Ok(false); }
                        let present = match name {
                            "target" => true,
                            "accept" | "columns" => mtp && round.verify,
                            "next" => round.verify,
                            "prime_metadata" | "prime_hidden" | "prime" => round.pass(i, true),
                            "prime_ids" => round.pass(i, true) && (round.verify || round.work[i].position + round.work[i].count >= round.prompt[i]),
                            "prime_state" => round.pass(i, true) && round.verify,
                            "second_metadata" | "second_hidden" | "second_ids" | "second" => round.pass(i, false),
                            _ => return Err(Error::Invalid),
                        };
                        if present { bind(Fragment { graph: None, places: &target, context: i, rows: 1, arena: (0, &[]) })?; }
                        Ok(present)
                    },
                    |&i, op, _, _, _| {
                        let column = bank(COLUMN_BANK).sub((i*8) as u64, 8);
                        let recurrent = bank(RECURRENT_BANK).sub((i*8) as u64, 8);
                        let first = if mtp { (arguments[ARGUMENTS*i + 4] - readback.address()) / 8 } else { 0 };
                        let index = if round.verify { column } else { identity.sub(0, 8) };
                        let mut copy = |port: usize| -> gpu::Result<()> {
                            let operands = *copy_cpu.add(port);
                            ports[port].write(sequence.copy(operands.source, operands.destination, operands.bytes, None, Some(port))?);
                            Ok(())
                        };
                        match op {
                            "target" => {
                                for port in 0..uploads.len() { copy(port)?; }
                                append(&mut sequence, &target, round.sampled, uploads.len(), target_ports.take().unwrap(), ports, None, 3)?;
                                for port in logits_ports.clone() {
                                    let operands = *copy_cpu.add(port);
                                    ports[port].write(sequence.copy(operands.source, operands.destination, operands.bytes, None, Some(port))?);
                                }
                                Ok(())
                            }
                            "accept" => {
                                GREEDY.record(self.registry, &mut sequence,
                                    readback.sub((ACCEPTANCE * 8) as u64, (GREEDY.cells()*8) as u64),
                                    bank(0), bank(COLUMN_BANK), batch.len())?;
                                for argument in (0..64).step_by(8) { sequence.argument(argument, (1 + base_ports) as u16, readback.address(), 1)?; }
                                Ok(())
                            }
                            "columns" => gather(&mut sequence, [1,4,3,1,4], index,
                                readback.sub(((RECURRENT_TABLE+3*i)*8) as u64,24), recurrent, [0; 3], &[]).map_err(Into::into),
                            "next" => {
                                let n = u64::from(round.work[i].count);
                                gather(&mut sequence, [1,4,n as u32,1,4], index,
                                    readback.sub(first*8,n*8), bank(NEXT_BANK).sub((i*8) as u64,8), [0; 3],
                                    &[(216, ARGUMENTS*i+4), (664, ARGUMENTS*i+5)]).map_err(Into::into)
                            }
                            _ => {
                                let prime = op.starts_with("prime");
                                let previous_hidden = drafts[i][0].as_ref().map(|d| d.0.scratch.get(Buffer::Hidden));
                                let (draft, input, metadata, variants, port, draft_ports) = drafts[i][usize::from(!prime)].as_mut().unwrap();
                                let ids = match &draft.round { qwen3_5::forward::Round::Draft { ids, .. } => *ids, _ => unreachable!() };
                                let hidden = draft.scratch.get(Buffer::Hidden);
                                let row_bytes = rounds.layout.hidden_row_bytes();
                                let length = ARGUMENTS*i+5;
                                match op {
                                    "prime_metadata" | "second_metadata" => {
                                        let patches = [(216, ARGUMENTS*i+6+usize::from(!prime)), (664, length)];
                                        gather(&mut sequence, [1,(stride/2) as u32,*variants,u32::MAX,(stride/2) as u32], index,
                                            readback.sub(*metadata as u64, u64::from(*variants)*stride as u64), rounds.metadata.destination, [3, 0, 0],
                                            &patches[..1+usize::from(round.verify)]).map_err(Into::into)
                                    }
                                    "prime_state" => {
                                        let mut selected = 0;
                                        rounds.model.promote_mtp(rounds.layout, rounds.state, input.handle.slot, [column,recurrent], target.device.compute_units, [argument(2), argument(0)], &mut |c: gpu::program::Step<'_>, pointers: &mut dyn Iterator<Item = (usize, u16, u64, u64)>| {
                                            let hidden = selected == 2;
                                            let destination = ARGUMENTS*i + if hidden { 3 } else if selected % 2 == 0 { 0 } else { 2 };
                                            let source = ARGUMENTS*i + if hidden { 3 } else { 1 };
                                            let patches = [(0, destination), (216, source)];
                                            record(&mut sequence, c, pointers, &patches[..1+usize::from(hidden || selected % 2 == 0)], None)?;
                                            selected += 1;
                                            Ok(())
                                        }).map_err(Into::into)
                                    }
                                    "prime_hidden" => copy(*port).map_err(Into::into),
                                    "prime_ids" if round.verify => gather(&mut sequence,
                                        [input.count,2,input.count,1,4], identity,
                                        readback.sub(first*8,u64::from(input.count)*8), ids, [3, 0, 0],
                                        &[(216,ARGUMENTS*i+4),(440,length),(664,length)]).map_err(Into::into),
                                    "prime_ids" => copy(*port + 1).map_err(Into::into),
                                    "second_ids" => gather(&mut sequence, [1,2,1,1,4], identity,
                                        bank(PRIME_BANK+i).sub(0,8), ids, [3, 0, 0], &[]).map_err(Into::into),
                                    "second_hidden" => gather(&mut sequence, [1,(row_bytes/2) as u32,round.work[i].count,1,(row_bytes/2) as u32],
                                        column, previous_hidden.unwrap(), hidden, [1, 1, 0], &[(664,length)]).map_err(Into::into),
                                    "prime" | "second" => {
                                        let start = *port + usize::from(prime) * (1 + usize::from(!round.verify && round.work[i].position + round.work[i].count >= round.prompt[i]));
                                        let draft_ports = draft_ports.take().unwrap();
                                        append(&mut sequence, draft, round.prime_sample(i), start, draft_ports, ports,
                                            prime.then_some((column, length)), 5 + i).map_err(Into::into)
                                    }
                                    _ => Err(Error::Invalid),
                                }
                            }
                        }
                    })?;
                Some(sequence)
            } else { None };
            (*prepared).arguments = arguments;
            (*prepared).indices = index_destination;
            let sampled = round.sampled;
            frame.write(Flight { round, rounds, output });
            let program = if let Some(sequence) = sequence {
                let ports = core::slice::from_raw_parts(ports.as_ptr().cast::<CopySlot>(), count);
                preparation.template.finish_recording(sequence, ports, &mut vendor_image, key)?
            } else { cached };
            if vendor_image.is_some() { return Ok(()); }
            slot.program = Some((program.unwrap(), port_operands, sampled));
            Ok(())
        }
    }
    pub(super) fn seal_hybrid_program(
        &mut self, step: modelos_core::step::Step<'a>, slot: SlotLease<'a, 'a>,
    ) -> Result<ProgramStep<'a>> {
        unsafe {
            let cpu = slot.aliases().extra.as_mut_ptr().cast::<u8>();
            let prepared = cpu.add(Flight::layout().frame).cast::<Prepared<'a>>();
            let flight = &mut *(*prepared).flight.as_mut_ptr();
            let round = &mut flight.round;
            let batch = step.batch();
            self.inputs.assigned = round.assignments;
            for (i, &w) in batch.iter().enumerate() {
                round.work[i].token = w.token;
                round.states[i] = self.inputs.speculation(w);
                if flight.rounds.layout.has_mtp() { round.known[i] = self.inputs.round_tokens(round.work[i]); }
            }
            self.inputs.seal_tokens(&round.work[..batch.len()], slot.aliases().rows.as_ptr().cast::<u64>().cast_mut());
            if round.verify {
                let mut tokens = [0; ROWS];
                let mut rows = 0;
                for cell in round.known[..batch.len()].iter().flat_map(|cells| cells.iter()) { tokens[rows] = cell.get().read(); rows += 1; }
                let lengths = round.work.map(|w| w.count);
                GREEDY.stage(flight.output.as_ptr().add(ACCEPTANCE).cast::<u8>().cast_mut(), &lengths[..batch.len()], &tokens[..rows]);
            }
            self.inputs.retain_indices(batch, (*prepared).indices);
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            let receipt = &flight.output[(if round.verify { NEXT_BANK * ROWS } else { 0 })..][..batch.len()];
            self.staged_logits = flight.output.as_ptr().cast::<u8>().add(
                Flight::readback_cells(flight.rounds.metadata.layout.draft_bytes())? as usize * 8).cast();
            let retained = if flight.rounds.layout.has_mtp() { RetainedRound::Mtp(flight) }
                else { RetainedRound::Target { sampled: round.sampled } };
            self.bind_program_step(slot, step, receipt, &|port| (*prepared).arguments[port], retained)
        }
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
            count: batch.len(),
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
        // Prime promotion leaves canonical state ready for the next target.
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
        assert_eq!((r.keep[0], r.answers[0], r.next[0], r.states[0].previous), (2, 101, 999, 0));
        assert_eq!(r.states[0].cached(5, 101), Some(999));
        assert_eq!(r.states[0].cached(5, 102), None);
        r.first_draft = 777;
        r.second(0, 888);
        assert_eq!(r.states[0].proposals(6, 999), &[777]);
        assert!(r.states[0].proposals(6, 100).is_empty());
        // Without a prime, the next target still selects the accepted column.
        let mut first = round(&batch, 3, 2, 9); first.passes = 0;
        first.states[0].drafts_at = 4;
        first.states[0].draft_input = 100;
        first.states[0].drafts = [101, 102];
        first.states[0].draft_count = 2;
        samples[..3].copy_from_slice(&[999, 102, 103]);
        first.keep[0] = 1;
        first.accept(&samples);
        assert_eq!((first.keep[0], first.answers[0], first.next[0], first.states[0].previous), (1, 999, 999, 1));
        assert_eq!(first.states[0].cached(5, 999), None);
        let original = first.template_key(&[16; ROWS], 1, false, 100);
        assert!([(1, false, 99), (2, false, 100), (1, true, 100)].into_iter().all(|(blocks, partition, copies)| first.template_key(&[16; ROWS], blocks, partition, copies) != original));
        first.work[0].handle.slot = 5;
        assert_eq!(first.template_key(&[16; ROWS], 1, false, 100), original);
        first.states[0].previous = 3;
        assert_eq!(first.template_key(&[16; ROWS], 1, false, 100), original);
        first.states[0].previous = 0;
        assert_ne!(first.template_key(&[16; ROWS], 1, false, 100), original);
        let key = |u, h, p, l| { let mut k = original.clone(); k.split_copies(u, h, p, l, 0); k };
        assert!([(2, 2, 0, 0), (3, 0, 1, 0), (3, 1, 0, 1)].into_iter().all(|(u, h, p, l)| key(u, h, p, l) != key(3, 1, 0, 0)));
        let mut fresh = round(&batch, 1, 2, 9);
        (fresh.work[0].position, fresh.passes) = (0, 1);
        let initialized = fresh.template_key(&[16; ROWS], 1, false, 100);
        fresh.work[0].handle.slot = 5;
        assert_eq!(fresh.template_key(&[16; ROWS], 1, false, 100), initialized, "fresh clears bind their physical rows");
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
        assert_ne!(ready.template_key(&[16; ROWS], 1, false, 100), r.template_key(&[16; ROWS], 1, false, 100));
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
        assert_ne!(r.template_key(&[128; ROWS], 1, false, 100), r.template_key(&[2048; ROWS], 1, false, 100));
        assert_ne!(r.template_key(&[1; ROWS], 1, false, 100), r.template_key(&[16; ROWS], 1, false, 100));
        assert_ne!(r.template_key(&[16; ROWS], 1, false, 100), r.template_key(&[128; ROWS], 1, false, 100));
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
            r.template_key(&[16; ROWS], 1, false, 100)
        };
        assert_ne!(shape(&pair, &[2, 2]), shape(&triple, &[1, 1, 2]));
        assert_eq!(shape(&[input(0), input(1)], &[2, 2]), shape(&[input(1), input(0)], &[2, 2]));
    }

    #[test]
    fn nonterminal_prompt_primes_known_inputs_without_a_sample_or_second_pass() {
        let batch = [input(0)];
        let mut r = round(&batch, 128, 129, 129);
        r.phase = Phase::Prefill;
        r.passes = 1;
        r.verify = false;
        r.sampled = true;
        let sampled = r.template_key(&[16; ROWS], 1, false, 100);
        r.prompt[0] = 128;
        assert_ne!(r.template_key(&[16; ROWS], 1, false, 100), sampled);
        r.prompt[0] = 129; r.sampled = false; r.next[0] = 55;
        assert!(!r.prime_sample(0));
        assert!(!r.pass(0, false));
        r.keep[0] = 128;
        r.accept(&[0; ROWS]);
        assert_eq!((r.keep[0], r.next[0], r.states[0].keep), (128, 55, 0));
        assert!(!r.proposes(0));
    }
}
