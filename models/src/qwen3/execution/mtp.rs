// SPDX-License-Identifier: MIT
//! Retained GPU-only hybrid passes in the engine's original Step.
extern crate alloc;
use crate::qwen;
use super::{
    read_cells, Binding, RetainedRound, Source,
};
use crate::{
    qwen3::native::metadata::KvAssignment,
    qwen3_5::{self, forward::Wave, rounds::Rounds, speculation::Speculation, workspace::Buffer},
};
use crate::activation::preparation::{ProgramImage, StepStorage};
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
        for i in 0..self.count {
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
        let known = if prime && count > 1 { &self.known[i][1..count as usize] } else { &[] };
        let next = if prime { self.next[i] } else { self.first_draft };
        let input = Work {
            position: w.position + if prime { 0 } else { self.keep[i] },
            count,
            token: known.first().map_or(next, |cell| unsafe { cell.get().read_volatile() }),
            ..w
        };
        let bank = if prime { PRIME_BANK + i } else { SECOND_BANK + i };
        let output = output.sub(
            (bank * ROWS * 8) as u64,
            (ROWS * 8) as u64,
        );
        let (draft, _) = rounds.prepare(
            core::slice::from_ref(&input),
            &[],
            &self.assignments[i..i + 1],
            0,
            output,
            None,
            Some(qwen3_5::metadata::Draft { known, next, rows: shape_rows }),
            cpu,
            scratch_layout,
        )?;
        Ok((draft, input))
    }
    fn template_key(&self, image: modelos_core::resources::ObjectId, prime_rows: &[u32; ROWS]) -> modelos_core::model::graph::TemplateKey {
        let mut dimensions = [0; 20];
        for (i, w) in self.work[..self.count].iter().enumerate() {
            dimensions[i] = u64::from(if !self.pass(i, true) { 0u32 } else { prime_rows[i] })
                | (u64::from(w.position + w.count >= self.prompt[i]) << 32)
                | (u64::from(self.pass(i, true) && self.prime_sample(i)) << 33)
                | (u64::from(self.pass(i, false)) << 34)
                | (u64::from(self.pass(i, true)) << 35)
                | (u64::from(w.position == 0) << 40);
        }
        dimensions[ROWS] = u64::from(
            u32::from(self.verify) | (u32::from(self.sampled) << 1)
                | ((self.count as u32) << 2)
                | (self.work[..self.count].iter().map(|w| w.count).sum::<u32>() << 8));
        modelos_core::model::graph::TemplateKey {
            image,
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
pub(crate) struct Flight<'a> {
    pub(super) round: MtpRound<'a>,
    rounds: Rounds<'a>,
    output: &'a [UnsafeCell<i64>],
    pub(super) timing: Option<gpu::program::Timing<'a>>,
}
#[repr(C)]
struct Prepared<'a> {
    flight: MaybeUninit<Flight<'a>>,
    assignments: [MaybeUninit<KvAssignment<'a>>; ROWS],
    candidates: [UnsafeCell<u32>; ROWS],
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
        // The activation retains a 4 KiB zero source; each cell doubles it.
        let clears: usize = geometry.cell_bytes().into_iter()
            .map(|bytes| 1 + bytes.div_ceil(4096).next_power_of_two().ilog2() as usize).sum();
        // The full target-hidden save and the head's zero-padding copies are ports too.
        let padding = 1 + (ROWS as u64 * geometry.hidden_row_bytes()).div_ceil(4096).next_power_of_two().ilog2() as usize;
        6 + padding + 3 * batch + geometry.layer_counts()[0] as usize * (clears + 2 * batch.saturating_sub(1))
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
                    return Speculation { previous: if r.verify { next - old.position } else { 0 }, drafts_at: next, draft_input: w.token,
                        draft_count: if next >= r.prompt[i] && r.pass(i, true) && room >= 2 { (room - 1).min(1 + u32::from(r.pass(i, false))) } else { 0 },
                        ..Speculation::EMPTY };
                }
            }
        }
        self.compiler.inputs.speculation(w)
    }
    /// Record known rows into this slot without claiming writers or submitting.
    pub(super) fn prepare_hybrid_program(
        &mut self, rounds: Rounds<'a>, phase: Phase, batch: &[Work],
        intent: modelos_core::engine::policy::batch::BatchIntent<'_>, slot: &mut SlotLease<'a, 'a>,
    ) -> Result<()> {
        unsafe {
            let mtp = rounds.geometry().has_mtp();
            let preparation = self.compiler.stable_preparation;
            let layout = Flight::layout();
            let (_, extra_cpu) = preparation.step_storage(slot)?;
            let prepared = extra_cpu.add(layout.frame).cast::<Prepared<'a>>();
            let frame = core::ptr::addr_of_mut!((*prepared).flight).cast::<Flight<'a>>();
            let assignment_cpu = core::ptr::addr_of_mut!((*prepared).assignments).cast::<KvAssignment<'a>>();
            for (i, &w) in batch.iter().enumerate() {
                assignment_cpu.add(i).write(self.compiler.inputs.assignment(w, rounds.metadata.kv));
            }
            let assignments = core::slice::from_raw_parts(assignment_cpu, batch.len());
            core::ptr::addr_of_mut!((*prepared).candidates).write(core::array::from_fn(|_| UnsafeCell::new(0)));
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
            let mut prime_rows = [0; ROWS];
            for (i, (&w, passes)) in batch.iter().zip(intent.request_passes()).enumerate() {
                let prompt = self.compiler.inputs.prompt(w);
                round.prompt[i] = prompt.len() as u32;
                round.capacity[i] = self.compiler.inputs.reservation(w).capacity();
                let rows = passes[0].target_rows;
                for pass in &passes[1..] {
                    round.passes |= 1 << (2 * i + usize::from(pass.pass - 1));
                }
                if phase == Phase::Decode && mtp {
                    round.verify |= rows > 1;
                }
                let input = Work { count: rows, ..w };
                round.work[i] = input;
                round.keep[i] = rows;
                if mtp {
                    round.states[i] = self.speculation(w);
                    round.known[i] = if w.position < round.prompt[i] {
                        self.compiler.inputs.round_tokens(input)
                    } else {
                        let state = self.speculation(w);
                        let proposals = state.proposals(w.position, w.token);
                        for (j, token) in core::iter::once(w.token).chain(proposals.iter().copied()).take(rows as usize).enumerate() {
                            candidates.add(candidate + j).write(UnsafeCell::new(token));
                        }
                        let cells = core::slice::from_raw_parts(candidates.add(candidate), rows as usize);
                        candidate += rows as usize;
                        cells
                    };
                }
                let end = input.position + input.count;
                round.next[i] = prompt.get(end as usize).copied().unwrap_or(0);
                round.sampled |= end >= round.prompt[i];
                decode += u32::from(w.position >= round.prompt[i]);
            }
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
            for i in 0..batch.len() {
                if round.verify {
                    for cell in round.known[i] {
                        tokens[rows] = core::ptr::read_volatile(cell.get());
                        rows += 1;
                    }
                    previous[i] = (round.states[i].previous != 0).then_some(round.states[i].previous);
                }
            }
            let aliases = slot.aliases();
            let (source, cpu) = (aliases.storage.rows, &*aliases.rows);
            let mut scratch_layout = |rows, prompt| {
                let layouts = &mut *preparation.hybrid_layouts.get();
                if let Some(layout) = layouts.iter().find(|l| l.shape() == (rows, prompt)) {
                    return Ok(*layout);
                }
                let layout = qwen3_5::workspace::Layout::for_shape(rounds.model.schema(), rows, prompt)?;
                layouts.push(layout);
                Ok(layout)
            };
            let (target, written) = rounds
                .prepare(
                    &round.work[..batch.len()],
                    self.compiler.inputs.words(),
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
            let real_indices = round.work[..batch.len()].iter().map(|w| w.position + w.count).sum::<u32>();
            let sinks = written.summary.indices - real_indices;
            let index_uploads = self.compiler.inputs.index_copies(&round.work[..batch.len()], index_destination, 4,
                round.work[..batch.len()].iter().map(|w| w.position + w.count))
                .chain((sinks != 0).then(|| CopyOperands { source: rounds.metadata.zeros.address(),
                    destination: index_destination + u64::from(real_indices) * 4, bytes: sinks * 4 }));
            let target_hidden = if mtp { Some(target.scratch.get(Buffer::MtpTarget)) } else { None };
            let capacity = Flight::copy_ports(&rounds.geometry(), batch.len());
            let copy_cpu = extra_cpu.add(layout.bytes).cast::<CopyOperands>();
            let mut count = 0;
            for upload in written.uploads(&rounds.metadata.layout, source.address(), rounds.metadata.destination.address()).chain(index_uploads) {
                copy_cpu.add(count).write(upload);
                count += 1;
            }
            let uploads = core::slice::from_raw_parts(copy_cpu, count);
            let target_ports = target.copy_ports(round.sampled,
                core::slice::from_raw_parts_mut(copy_cpu.add(count).cast::<MaybeUninit<CopyOperands>>(), capacity - count))?;
            count += target_ports.operands.len();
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
                    geometry.mtp_hidden(rounds.state, w.handle.slot, 0)?.address(),
                    readback.address() + row as u64 * 8, u64::from(w.count), 0, 0, 0,
                ]);
                if round.verify {
                    arguments[ARGUMENTS*batch.len()+row..ARGUMENTS*batch.len()+row+w.count as usize]
                        .fill(target.inputs.gdn_indices.address() + i as u64 * 4);
                }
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
                        output[RECURRENT_TABLE + 3*i + column].get().write(i64::from(rounds.geometry().recurrent_slot(round.work[i].handle.slot, column as u32)));
                    }
                }
            }
            let stride = rounds.metadata.layout.draft_bytes();
            let mut snapshots = 0;
            let mut indices_ports = [None; ROWS];
            let mut drafts = core::array::from_fn::<_, ROWS, _>(|_| [None, None]);
            for (i, passes) in intent.request_passes().enumerate() {
                if round.pass(i, true) {
                    let end = round.work[i].position + round.work[i].count + u32::from(round.pass(i, false));
                    let inputs = &self.compiler.inputs;
                    let indices = inputs.range.sub((inputs.layout.ids + inputs.bank(round.work[i]) * 4) as u64, u64::from(end) * 4);
                    let operands = CopyOperands { source: indices.address(), destination: target.inputs.tables.indices.address(), bytes: if batch.len() == 1 { 4 } else { end * 4 } };
                    copy_cpu.add(count).write(operands);
                    indices_ports[i] = Some(count);
                    count += 1;
                }
                for pass in &passes[1..] {
                    let (prime, shape_rows) = (pass.pass == 1, pass.target_rows);
                    let shape_rows = if shape_rows > 16 { qwen3_5::workspace::prompt_rows(shape_rows)? } else { qwen3_5::workspace::padded_rows(shape_rows)? };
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
                    if prime { prime_rows[i] = draft.scratch.rows(); }
                    arguments[ARGUMENTS*i + 6 + usize::from(!prime)] = readback.address() + first as u64;
                    let ids = match &draft.round { qwen3_5::forward::Round::Draft { ids, .. } => *ids, _ => unreachable!() };
                    arguments[ARGUMENTS*i + 8] = ids.address() + u64::from(round.work[i].count - 1) * 4;
                    let hidden = draft.scratch.get(Buffer::Hidden);
                    let row_bytes = rounds.geometry().hidden_row_bytes();
                    if prime {
                        let first: u64 = round.work[..i].iter().map(|w| u64::from(w.count)).sum();
                        copy_cpu.add(count).write(CopyOperands { source: target_hidden.unwrap().address() + first * row_bytes,
                            destination: hidden.address(), bytes: (u64::from(input.count) * row_bytes) as u32 });
                    }
                    let draft_ports = draft.copy_ports(round.prime_sample(i),
                        core::slice::from_raw_parts_mut(copy_cpu.add(count + usize::from(prime)).cast::<MaybeUninit<CopyOperands>>(),
                            capacity - count - usize::from(prime)))?;
                    let head = draft_ports.operands.len();
                    drafts[i][usize::from(!prime)] = Some((draft, input, first, variants, count, Some(draft_ports)));
                    count += usize::from(prime) + head;
                }
            }
            let mut key = round.template_key(preparation.image, &prime_rows);
            key.dimensions[ROWS + 1] = prompt_shape.map_or(0, |(chunks, conv)| u64::from(chunks) | (u64::from(conv) << 32));
            let cache = &mut *preparation.cache.get();
            let at = cache.iter().position(|(shape, _)| *shape == key);
            #[cfg(target_os = "linux")]
            let at = if at.is_none() && self.vendor.is_some() {
                let at = cache.len();
                cache.push((key, ProgramImage::Vendor { key: at as u64 + 1, copies: alloc::vec::Vec::new() }));
                Some(at)
            } else { at };
            let (cached, vendor_image): (_, Option<(usize, bool)>) = match at.map(|at| (at, &cache[at].1)) {
                Some((_, ProgramImage::Native(program))) => (Some(&**program), None),
                #[cfg(target_os = "linux")]
                Some((at, ProgramImage::Vendor { key, .. })) => (None, Some((at, self.vendor.as_mut().unwrap().select(*key, None)?))),
                _ => (None, None),
            };
            let mut recording = if cached.is_none() && vendor_image.is_none() {
                slot.begin_recording();
                Some(preparation.slot_recording_storage(&slot, self.compiler.windows.unwrap(), self.compiler.local.unwrap()))
            } else { None };
            let sequence = if recording.is_some() || vendor_image.is_some_and(|(_, ready)| !ready) {
                let mut sequence = if let Some((storage, relocations)) = recording.as_mut() {
                    storage.record(&mut **relocations, &[])
                } else {
                    #[cfg(target_os = "linux")]
                    { gpu::program::Sequence::on_stream(self.vendor.as_mut().unwrap()) }
                    #[cfg(not(target_os = "linux"))]
                    { unreachable!() }
                };
                let spec = rounds.model.schema().compiled().unique(qwen3_5::Op::Embedding)?;
                let frames = &rounds.model.schema().recipe;
                let identity = readback.sub((IDENTITY * 8) as u64, (ROWS * 8) as u64);
                let record = |sequence: &mut gpu::program::Sequence<'_>, command: gpu::program::Step<'_, (u32, qwen3_5::Op)>, fixed: &[usize]| -> gpu::Result<()> {
                    qwen3_5::commands::record(&command, *rounds.model.binding.directory(), self.compiler.registry, sequence)?;
                    for &argument in fixed { sequence.argument(argument, 0, readback.address()); }
                    sequence.argument(432, 0, readback.address());
                    Ok(())
                };
                let gather = |sequence: &mut gpu::program::Sequence<'_>, shape: [u32; 5], index, source, destination, fixed: &[usize], patches: &[(usize, usize)]| -> gpu::Result<()> {
                    let [rows, width, count, threads, stride] = shape;
                    qwen3_5::tensor::embedding(&frames, spec.program, rows, width, count, threads, stride,
                        index, source, destination, &mut |c| record(sequence, c, fixed))?;
                    for &(offset, port) in patches { sequence.argument(offset, (1 + port) as u16, arguments[port]); }
                    Ok(())
                };
                let append = |sequence: &mut gpu::program::Sequence<'_>, wave: &Wave<'_, '_>, sample, start: usize, mut bound: qwen3_5::forward::CopyPorts<'_>, copies: &mut [MaybeUninit<CopySlot>]| -> gpu::Result<()> {
                    let mut convolution = 0;
                    let requests = wave.inputs.requests;
                    let histories: usize = requests.iter().map(|q| q.tokens as usize).sum();
                    let layout = wave.scratch.layout();
                    let facts = qwen::arch::hybrid_facts(&layout);
                    let graph = rounds.model.architecture().with_facts(&facts);
                    let mask = match wave.round {
                        qwen3_5::forward::Round::Draft { .. } => qwen::arch::draft_mask(sample),
                        _ => qwen::arch::mask(layout.is_prompt(), true, sample),
                    };
                    sequence.append(|sequence| modelos_core::model::graph::compose(&graph, &wave,
                        0..rounds.model.schema().facts().layers, mask, layout.rows(), wave.scratch.arena(), gpu::Error::from,
                        |op, layer, _, operands| wave.lower(op, layer, operands, &mut bound, &mut |command, port| {
                            let copied = qwen3_5::commands::record(&command, *rounds.model.binding.directory(), self.compiler.registry, sequence)?;
                            if let Some(port) = port { copies[start+port].write(copied.unwrap()); }
                            if let gpu::program::Step::Kernel { role: (_, op), .. } = command {
                                if wave.inputs.verification.is_some() && op == qwen3_5::Op::Convolution {
                                    let index = convolution % histories;
                                    let request = requests.iter().scan(0, |end, q| { *end += q.tokens as usize; Some(*end) }).position(|end| index < end).unwrap();
                                    sequence.argument(64, (1 + ARGUMENTS*requests.len() + index) as u16, wave.inputs.gdn_indices.address() + request as u64*4);
                                    convolution += 1;
                                }
                                if op == qwen3_5::Op::ArgMax { sequence.argument(crate::qwen3::native::model::ARGMAX_OUTPUT_OFFSET, 0, readback.address()); }
                            }
                            Ok(())
                        })) )?;
                    Ok(())
                };
                let mut target_ports = Some(target_ports);
                modelos_core::model::graph::compose_program(&rounds.model.schema().program, |e| e,
                    |name, request, index| {
                        use modelos_core::model::graph::Fragment;
                        let i = request as usize;
                        if index != 0 || i >= batch.len() { return Ok(None); }
                        let present = match name {
                            "target" => true,
                            "accept" | "columns" => mtp && round.verify,
                            "next" => round.verify && round.work[i].position + round.work[i].count >= round.prompt[i],
                            "indices" | "prime_metadata" | "prime_hidden" | "prime" => round.pass(i, true),
                            "prime_state" => round.pass(i, true) && round.verify,
                            "prime_ids" => round.pass(i, true) && (round.verify || round.work[i].position + round.work[i].count >= round.prompt[i]),
                            "second_metadata" | "second_hidden" | "second_ids" | "second" => round.pass(i, false),
                            _ => return Err(Error::Invalid),
                        };
                        Ok(present.then_some(Fragment { graph: None, places: &target, context: i, rows: 1, arena: 0 }))
                    },
                    |&i, op, _, _, _| {
                        let column = bank(COLUMN_BANK).sub((i*8) as u64, 8);
                        let recurrent = bank(RECURRENT_BANK).sub((i*8) as u64, 8);
                        let first: u64 = round.work[..i].iter().map(|w| u64::from(w.count)).sum();
                        let index = if round.verify { column } else { identity.sub(0, 8) };
                        let mut copy = |port: usize| -> gpu::Result<()> {
                            let operands = *copy_cpu.add(port);
                            ports[port].write(sequence.copy(operands.source, operands.destination, operands.bytes, None)?);
                            Ok(())
                        };
                        match op {
                            "target" => {
                                for port in 0..uploads.len() { copy(port)?; }
                                append(&mut sequence, &target, round.sampled, uploads.len(), target_ports.take().unwrap(), ports).map_err(Into::into)
                            }
                            "accept" => {
                                GREEDY.record(self.compiler.registry, &mut sequence,
                                    readback.sub((ACCEPTANCE * 8) as u64, (GREEDY.cells()*8) as u64),
                                    bank(0), bank(COLUMN_BANK), batch.len())?;
                                for argument in (0..64).step_by(8) { sequence.argument(argument, 0, readback.address()); }
                                Ok(())
                            }
                            "columns" => gather(&mut sequence, [1,4,3,1,4], index,
                                readback.sub(((RECURRENT_TABLE+3*i)*8) as u64,24), recurrent, &[0,216], &[]).map_err(Into::into),
                            "next" => {
                                let n = u64::from(round.work[i].count);
                                gather(&mut sequence, [1,4,n as u32,1,4], index,
                                    readback.sub(first*8,n*8), bank(NEXT_BANK).sub((i*8) as u64,8),
                                    &[0], &[(216, ARGUMENTS*i+4), (664, ARGUMENTS*i+5)]).map_err(Into::into)
                            }
                            "indices" => copy(indices_ports[i].unwrap()).map_err(Into::into),
                            _ => {
                                let prime = op.starts_with("prime");
                                let previous_hidden = drafts[i][0].as_ref().map(|d| d.0.scratch.get(Buffer::Hidden));
                                let (draft, input, metadata, variants, port, draft_ports) = drafts[i][usize::from(!prime)].as_mut().unwrap();
                                let ids = match &draft.round { qwen3_5::forward::Round::Draft { ids, .. } => *ids, _ => unreachable!() };
                                let hidden = draft.scratch.get(Buffer::Hidden);
                                let row_bytes = rounds.geometry().hidden_row_bytes();
                                let length = ARGUMENTS*i+5;
                                match op {
                                    "prime_metadata" | "second_metadata" => {
                                        let patches = [(216, ARGUMENTS*i+6+usize::from(!prime)), (664, length)];
                                        gather(&mut sequence, [1,(stride/2) as u32,*variants,spec.launch_witness().0[0],(stride/2) as u32], index,
                                            readback.sub(*metadata as u64, u64::from(*variants)*stride as u64), rounds.metadata.destination,
                                            &[], &patches[..1+usize::from(round.verify)]).map_err(Into::into)
                                    }
                                    "prime_state" => {
                                        let mut selected = 0;
                                        rounds.model.promote_mtp(rounds.geometry(), rounds.state, input.handle.slot, [column,recurrent], &mut |c: gpu::program::Step<'_, (u32, qwen3_5::Op)>| {
                                            record(&mut sequence, c, &[])?;
                                            let hidden = selected == 2 * rounds.geometry().layer_counts()[0];
                                            let destination = ARGUMENTS*i + if hidden { 3 } else if selected % 2 == 0 { 0 } else { 2 };
                                            sequence.argument(0, (1+destination) as u16, arguments[destination]);
                                            if hidden || selected % 2 == 0 {
                                                let source = ARGUMENTS*i + if hidden { 3 } else { 1 };
                                                sequence.argument(216, (1+source) as u16, arguments[source]);
                                            }
                                            selected += 1;
                                            Ok(())
                                        }).map_err(Into::into)
                                    }
                                    "prime_hidden" => copy(*port).map_err(Into::into),
                                    "prime_ids" | "second_ids" => {
                                        let (n, source, destination, index) = if !prime {
                                            let n = if round.work[i].count > 16 { 1 } else { round.work[i].count };
                                            (n, bank(PRIME_BANK+i).sub(0,u64::from(n)*8), ids, if n == 1 { identity } else { column })
                                        } else if round.verify {
                                            (input.count, readback.sub(first*8,u64::from(input.count)*8), ids, identity)
                                        } else { (1, readback.sub((i*8) as u64,8), ids.sub(u64::from(input.count-1)*4,4), identity) };
                                        if prime && round.verify {
                                            gather(&mut sequence, [input.count,2,n,1,4], index, source, destination, &[],
                                                &[(216,ARGUMENTS*i+4),(440,length),(664,length)]).map_err(Into::into)
                                        } else {
                                            let patches = if prime { &[(0,ARGUMENTS*i+8)][..] }
                                                else if round.work[i].count <= 16 { &[(664,length)][..] } else { &[] };
                                            gather(&mut sequence, [1,2,n,1,4], index, source, destination, &[216], patches).map_err(Into::into)
                                        }
                                    }
                                    "second_hidden" => gather(&mut sequence, [1,(row_bytes/2) as u32,round.work[i].count,1,(row_bytes/2) as u32],
                                        column, previous_hidden.unwrap(), hidden, &[], &[(664,length)]).map_err(Into::into),
                                    "prime" | "second" => {
                                        let start = *port + usize::from(prime);
                                        let draft_ports = draft_ports.take().unwrap();
                                        append(&mut sequence, draft, round.prime_sample(i), start, draft_ports, ports).map_err(Into::into)
                                    }
                                    _ => Err(Error::Invalid),
                                }
                            }
                        }
                    })?;
                Some(sequence)
            } else { None };
            let port_operands = core::slice::from_raw_parts(copy_cpu, count);
            #[cfg(target_os = "linux")]
            if let Some((at, ready)) = vendor_image {
                let ProgramImage::Vendor { copies, .. } = &mut (&mut *preparation.cache.get())[at].1 else { unreachable!() };
                if let Some(sequence) = sequence {
                    sequence.finish_stream()?;
                    copies.clear();
                    copies.extend_from_slice(core::slice::from_raw_parts(ports.as_ptr().cast::<CopySlot>(), count));
                }
                if ready {
                    for (copy, binding) in port_operands.iter().zip(copies.iter()) {
                        self.vendor.as_mut().unwrap().patch(binding.stream_index(), *copy)?;
                    }
                }
                (*prepared).arguments = arguments;
                (*prepared).indices = index_destination;
                frame.write(Flight { round, rounds, output, timing: None });
                return Ok(());
            }
            let program = if let Some(sequence) = sequence {
                let recorded = sequence.finish_template()?;
                let ports = core::slice::from_raw_parts(ports.as_ptr().cast::<CopySlot>(), count);
                preparation.retain_and_install(&recorded, ports, key)?
            } else { cached.unwrap() };
            slot.program = Some((program, port_operands, round.sampled));
            (*prepared).arguments = arguments;
            (*prepared).indices = index_destination;
            frame.write(Flight { round, rounds, output, timing: None });
            Ok(())
        }
    }
    pub(super) fn seal_hybrid_program(
        &mut self, step: modelos_core::step::Step<'a>, slot: SlotLease<'a, 'a>,
    ) -> Result<ProgramStep<'a>> {
        unsafe {
            let preparation = self.compiler.stable_preparation;
            let (_, cpu) = preparation.step_storage(&slot)?;
            let prepared = cpu.add(Flight::layout().frame).cast::<Prepared<'a>>();
            let flight = &mut *(*prepared).flight.as_mut_ptr();
            let round = &mut flight.round;
            let batch = step.batch();
            self.compiler.inputs.assigned = round.assignments;
            for (i, &w) in batch.iter().enumerate() {
                round.work[i].token = w.token;
                round.states[i] = self.compiler.inputs.speculation(w);
                if flight.rounds.geometry().has_mtp() { round.known[i] = self.compiler.inputs.round_tokens(round.work[i]); }
            }
            self.compiler.inputs.seal_tokens(&round.work[..batch.len()], slot.aliases().rows.as_ptr().cast::<u64>().cast_mut());
            if round.verify {
                let mut tokens = [0; ROWS];
                let mut rows = 0;
                for cell in round.known[..batch.len()].iter().flat_map(|cells| cells.iter()) { tokens[rows] = cell.get().read(); rows += 1; }
                let lengths = round.work.map(|w| w.count);
                GREEDY.stage(flight.output.as_ptr().add(ACCEPTANCE).cast::<u8>().cast_mut(), &lengths[..batch.len()], &tokens[..rows]);
            }
            self.compiler.inputs.retain_indices(batch, (*prepared).indices);
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            let receipt = &flight.output[(if round.verify { NEXT_BANK * ROWS } else { 0 })..][..batch.len()];
            let retained = if flight.rounds.geometry().has_mtp() { RetainedRound::Mtp(flight) }
                else { RetainedRound::Target { sampled: round.sampled } };
            self.bind_program_step(slot, step, receipt, (*prepared).arguments, retained)
        }
    }
    pub(super) fn retire_mtp(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let Some(RetainedRound::Mtp(flight)) = self.retained.as_mut() else { return Err(Error::State); };
        let count = flight.round.count;
        if !proof.succeeded() {
            self.compiler.inputs.retain_indices(&[], 0);
            if proof.was_accepted() {
                self.in_place_failed = true;
                return Err(Error::Engine);
            }
            for a in self.compiler.inputs.assigned {
                unsafe { a.reservation().release_writer_after_fence() };
            }
            self.clear_prepared()?;
            self.retained = None;
            self.compiler.inputs.assigned = &[];
            return Err(Error::State);
        }
        if let Err(error) = flight.collect() {
            self.in_place_failed = true;
            return Err(error);
        }
        unsafe {
            self.compiler.inputs.commit_work(
                &proof,
                &flight.round.work[..count],
                &flight.round.keep[..count],
            )
        };
        for (i, &work) in flight.round.work[..count].iter().enumerate() {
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
        out.copy_from_slice(&flight.round.answers[..count]);
        self.clear_prepared()?;
        self.retained = None;
        self.compiler.inputs.assigned = &[];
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
        let original = first.template_key(IMAGE, &[16; ROWS]);
        first.work[0].handle.slot = 5;
        assert_eq!(first.template_key(IMAGE, &[16; ROWS]), original);
        let relocated = first.template_key(IMAGE, &[16; ROWS]);
        first.states[0].previous = 3;
        assert_eq!(first.template_key(IMAGE, &[16; ROWS]), relocated);
        let mut fresh = round(&batch, 1, 2, 9);
        fresh.work[0].position = 0;
        fresh.passes = 1;
        let initialized = fresh.template_key(IMAGE, &[16; ROWS]);
        fresh.work[0].handle.slot = 5;
        assert_eq!(fresh.template_key(IMAGE, &[16; ROWS]), initialized, "fresh clears bind their physical rows");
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
        assert_ne!(ready.template_key(IMAGE, &[16; ROWS]), r.template_key(IMAGE, &[16; ROWS]));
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
        assert_ne!(r.template_key(IMAGE, &[128; ROWS]), r.template_key(IMAGE, &[2048; ROWS]));
        assert_ne!(r.template_key(IMAGE, &[1; ROWS]), r.template_key(IMAGE, &[16; ROWS]));
        assert_ne!(r.template_key(IMAGE, &[16; ROWS]), r.template_key(IMAGE, &[128; ROWS]));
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
            r.template_key(IMAGE, &[16; ROWS])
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
        let sampled = r.template_key(IMAGE, &[16; ROWS]);
        r.sampled = false;
        assert_ne!(r.template_key(IMAGE, &[16; ROWS]), sampled);
        r.next[0] = 55;
        assert!(!r.prime_sample(0));
        assert!(!r.pass(0, false));
        r.keep[0] = 128;
        r.accept(&[0; ROWS]);
        assert_eq!((r.keep[0], r.next[0], r.states[0].keep), (128, 55, 0));
        assert!(!r.proposes(0));
    }
}
