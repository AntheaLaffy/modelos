// SPDX-License-Identifier: MIT
//! MTP passes on the existing native Step and GPU device. No post/poll loop.
//! The engine Work stays fixed; candidate rows are metadata over its leases.
use super::{kv_error, Native};
use core::{cell::UnsafeCell, task::Poll};
use crate::{
    qwen3::program::Product,
    qwen3_5::{self, rounds::Recipe, workspace::Buffer},
};
use crate::qwen3_5::speculation::Speculation;
use modelos_core::{
    gpu::execution::Key,
    memory::state::transfer::MappedRange,
    model::RoundStage,
    step::{Node, Op},
    Error, Phase, Result, Work,
};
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Target,
    Prime {
        request: usize,
        first: u32,
        count: u32,
    },
    Second {
        request: usize,
    },
    Done,
}
pub(super) struct MtpRound<'a> {
    batch: &'a [Work],
    serial: u64,
    phase: Phase,
    work: [Work; 16],
    whole_work: [Work; 16],
    whole_engine: [usize; 16],
    whole_keep: [u32; 16],
    whole_active: usize,
    first: usize,
    engine: [usize; 16],
    active: usize,
    verify: bool,
    sampled: bool,
    keep: [u32; 16],
    answers: [u32; 16],
    next_input: [u32; 16],
    // The same Step owns these decisions until its real Commit. CPU peers can
    // update them without borrowing the movable compiler or its input broker.
    speculation: [Speculation; 16],
    prompt_tokens: [u32; 16],
    capacity: [u32; 16],
    next_prompt: [u32; 16],
    // Immutable for each target/prime frontier, with the same lifetime as its
    // Request lease. UnsafeCell permits Commit only after the peers drained.
    assignments: &'a [crate::qwen3::native::metadata::KvAssignment<'a>],
    known_inputs: [&'a [UnsafeCell<u32>]; 16],
    first_draft: u32,
    pass: Pass,
    target: Option<MappedRange<'a>>,
    previous_hidden: Option<MappedRange<'a>>,
    promote: bool,
}
/// Rows of one MTP round: its Requests' inputs and the proposals it verifies.
const ROUND_ROWS: usize = qwen3_5::arch::MTP_TARGET_ROWS as usize;
// The Image already carries the large-row tensor projections. Prime uses
// those over known shifted inputs; verification still has sixteen rows.
const PRIME_ROWS: u32 = qwen3_5::workspace::PROMPT_WAVE_ROWS;
fn prime_rows(remaining: u32) -> u32 {
    remaining.min(PRIME_ROWS)
}
fn prime_sample(count: u32) -> (usize, usize) {
    if count > ROUND_ROWS as u32 {
        (1, 0)
    } else {
        (count as usize, count as usize - 1)
    }
}

/// Whether a round's prime and draft passes feed a round that verifies them.
/// The next round verifies a proposal in a row beside its Requests' own inputs
/// (`spare` in `prepare_mtp_inner`), and a round of `ROUND_ROWS` Requests has
/// no such row. A verifying round's first draft pass also promotes its kept
/// histories (`promote`), so that pass runs whatever the Request count.
fn drafts_read(requests: usize, promote: bool) -> bool {
    promote || requests < ROUND_ROWS
}

fn view<'a>(range: MappedRange<'a>, first: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if first
        .checked_add(bytes)
        .is_none_or(|end| end > range.bytes())
    {
        return Err(Error::Capacity);
    }
    range.sub(first, bytes).map_err(|_| Error::Invalid)
}
fn node(key: Key) -> Node<'static> {
    Node {
        device: 0,
        op: Op::Gpu {
            program: key.program,
            segment: key.segment,
            bindings: key.bindings,
        },
        after: &[],
    }
}
impl<'a> MtpRound<'a> {
    fn new(batch: &'a [Work], serial: u64, phase: Phase) -> Self {
        Self {
            batch,
            serial,
            phase,
            work: [EMPTY; 16],
            whole_work: [EMPTY; 16],
            whole_engine: [0; 16],
            whole_keep: [0; 16],
            whole_active: 0,
            first: 0,
            engine: [0; 16],
            active: 0,
            verify: false,
            sampled: false,
            keep: [0; 16],
            answers: [0; 16],
            next_input: [0; 16],
            speculation: [Speculation::EMPTY; 16],
            prompt_tokens: [0; 16],
            capacity: [0; 16],
            next_prompt: [0; 16],
            assignments: &[],
            known_inputs: [&[]; 16],
            first_draft: 0,
            pass: Pass::Target,
            target: None,
            previous_hidden: None,
            promote: false,
        }
    }
    /// Decide accepted rows from the original target's fenced samples.
    /// Only this round's data changes; the broker publishes it after Commit.
    fn accept_target(&mut self, samples: &[u32; 16]) -> Result<()> {
        let mut row = 0;
        for i in 0..self.active {
            let w = self.work[i];
            let index = self.first + i;
            let prompt_tokens = self.prompt_tokens[index];
            let keep = if self.verify {
                let state = self.speculation[index];
                qwen3_5::rounds::accepted_prefix(
                    &state.proposals(w.position, w.token)[..w.count as usize - 1],
                    &samples[row..row + w.count as usize],
                )
                .map_err(|_| Error::Invalid)?
            } else {
                w.count
            };
            self.keep[i] = keep;
            self.whole_keep[self.first + i] += keep;
            let end = w.position + keep;
            let mut state = self.speculation[index];
            state.draft_count = 0;
            state.keep = 0;
            if end >= prompt_tokens {
                let at = if self.verify { row } else { i };
                self.answers[self.engine[i]] = samples[at];
                self.next_input[i] =
                    samples[at + if self.verify { keep as usize - 1 } else { 0 }];
                if w.position >= prompt_tokens {
                    state.kept_at = w.position;
                    state.keep = keep;
                    state.kept[..keep as usize].copy_from_slice(&samples[at..at + keep as usize]);
                }
            } else {
                self.next_input[i] = self.next_prompt[i];
            }
            state.previous = if self.verify { keep } else { 0 };
            self.speculation[index] = state;
            row += w.count as usize;
        }
        self.promote = self.verify;
        if drafts_read(self.whole_active, self.promote) {
            self.pass = Pass::Prime {
                request: 0,
                first: 0,
                count: 0,
            };
        } else {
            // Every Request's speculation was emptied above, so the next
            // round samples one input each and this target pass carries the
            // round: 16-request rounds of the 27B ran 33 fenced Steps for one
            // token a Request (17.59 s for 128 tokens at 16 requests against
            // 3.295 s on 11-22 without MTP rounds,
            // bench-qwen38-27b-nvfp4-modelos-1795908279658329773).
            self.advance(self.active.saturating_sub(1));
        }
        Ok(())
    }
    fn prime_proposes(&self, request: usize, first: u32, count: u32) -> bool {
        let w = self.work[request];
        let end = w.position + self.keep[request];
        let index = self.first + request;
        first + count == self.keep[request]
            && end >= self.prompt_tokens[index]
            && self.capacity[index] - end >= 2
    }
    fn accept_prime(
        &mut self, request: usize, first: u32, count: u32, samples: &[u32; 16],
    ) -> Result<()> {
        if first + count < self.keep[request] {
            self.pass = Pass::Prime {
                request,
                first: first + count,
                count: 0,
            };
            return Ok(());
        }
        let w = self.work[request];
        let end = w.position + self.keep[request];
        let remaining = self.capacity[self.first + request] - end;
        if self.prime_proposes(request, first, count) {
            let (_, last) = prime_sample(count);
            self.first_draft = samples[last];
            if remaining >= 3 {
                self.pass = Pass::Second { request };
                return Ok(());
            }
            self.keep_drafts(request, &[self.first_draft])?;
        }
        self.advance(request);
        Ok(())
    }
    fn keep_drafts(&mut self, request: usize, drafts: &[u32]) -> Result<()> {
        let w = self.work[request];
        let index = self.first + request;
        let state = &mut self.speculation[index];
        if drafts.len() > state.drafts.len() { return Err(Error::Capacity); }
        state.drafts_at = w.position + self.keep[request];
        state.draft_input = self.next_input[request];
        state.draft_count = drafts.len() as u32;
        state.drafts[..drafts.len()].copy_from_slice(drafts);
        Ok(())
    }
    /// Select shifted known inputs and the true hidden source using only this
    /// round. The worker needs no reference to Native, Compiler or Inputs.
    fn prepare_draft(
        &mut self,
        rounds: qwen3_5::rounds::Rounds<'a>,
        output: MappedRange<'a>,
        ids: &mut [u32],
    ) -> Result<(
        qwen3_5::mtp::Draft<'a, 'a>,
        Option<crate::qwen3::program::InputUpload<'a>>,
        MappedRange<'a>,
    )> {
        let row_bytes = rounds.geometry().hidden_row_bytes();
        let (request, work, source) = match self.pass {
            Pass::Prime { request, first, .. } => {
                let w = *self
                    .work
                    .get(request)
                    .filter(|_| request < self.active)
                    .ok_or(Error::State)?;
                let remaining = self.keep[request].checked_sub(first).ok_or(Error::State)?;
                let count = prime_rows(remaining);
                if count == 0 || ids.len() < count as usize {
                    return Err(Error::Capacity);
                }
                let known = self.known_inputs[request];
                if known.len() != w.count as usize || self.keep[request] > w.count {
                    return Err(Error::Stale);
                }
                for t in 0..count {
                    let index = first + t + 1;
                    ids[t as usize] = if index < self.keep[request] {
                        // Target publication and its real H producer precede
                        // this peer. These exact input rows remain reserved.
                        unsafe { core::ptr::read_volatile(known[index as usize].get()) }
                    } else {
                        self.next_input[request]
                    };
                }
                let target = self.target.ok_or(Error::State)?;
                let source = view(
                    target,
                    u64::from(self.row(request) + first) * row_bytes,
                    u64::from(count) * row_bytes,
                )?;
                self.pass = Pass::Prime {
                    request,
                    first,
                    count,
                };
                Ok((
                    request,
                    Work {
                        position: w.position + first,
                        count,
                        token: ids[0],
                        ..w
                    },
                    source,
                ))
            }
            Pass::Second { request } => {
                let w = *self
                    .work
                    .get(request)
                    .filter(|_| request < self.active)
                    .ok_or(Error::State)?;
                *ids.first_mut().ok_or(Error::Capacity)? = self.first_draft;
                Ok((
                    request,
                    Work {
                        position: w.position + self.keep[request],
                        count: 1,
                        token: self.first_draft,
                        ..w
                    },
                    self.previous_hidden.ok_or(Error::State)?,
                ))
            }
            _ => Err(Error::State),
        }?;
        let index = self.first.checked_add(request).ok_or(Error::Capacity)?;
        let assignment = self.assignments.get(index..index + 1).ok_or(Error::State)?;
        // The matching Step still owns these exact reservations. The GPU's
        // declared H/X boundary excludes prior metadata readers before reuse.
        let (draft, upload) = unsafe {
            rounds.prepare_draft(
                work,
                assignment,
                &ids[..work.count as usize],
                self.serial,
                output,
            )
        }
        .map_err(|_| Error::Invalid)?;
        self.previous_hidden = Some(view(
            draft
                .wave
                .scratch
                .get(Buffer::Hidden)
                .map_err(|_| Error::Invalid)?,
            u64::from(work.count - 1) * row_bytes,
            row_bytes,
        )?);
        Ok((draft, upload, source))
    }
    pub(super) fn retains(&self, handle: modelos_core::Handle) -> bool {
        self.batch.iter().any(|work| work.handle == handle)
    }
    fn key(&self, program: u64) -> Key {
        Key {
            program,
            segment: self.phase as u32,
            bindings: self.serial,
        }
    }
    fn advance(&mut self, request: usize) {
        self.pass = if request + 1 < self.active {
            Pass::Prime {
                request: request + 1,
                first: 0,
                count: 0,
            }
        } else if self.phase == Phase::Prefill
            && self.whole_work[..self.whole_active]
                .iter()
                .zip(self.whole_keep)
                .any(|(work, keep)| work.count > keep)
        {
            Pass::Target
        } else {
            Pass::Done
        };
    }
    // A Step's budget is logical rows. Each fenced target pass uses only
    // original matrix shapes and primes its true hidden before scratch reuse.
    fn target(&mut self, rows: u32) {
        self.first = self.whole_work[..self.whole_active]
            .iter()
            .zip(self.whole_keep)
            .position(|(work, keep)| work.count > keep)
            .expect("a target pass has unconsumed inputs");
        self.active = 0;
        let mut left = rows;
        for i in self.first..self.whole_active {
            if left == 0 {
                break;
            }
            let mut work = self.whole_work[i];
            work.position += self.whole_keep[i];
            work.count = (work.count - self.whole_keep[i]).min(left);
            self.work[self.active] = work;
            self.engine[self.active] = self.whole_engine[i];
            left -= work.count;
            self.active += 1;
        }
        self.keep.fill(0);
    }
    fn row(&self, request: usize) -> u32 {
        self.work[..request].iter().map(|w| w.count).sum()
    }
}
/// The hybrid Context retains the queue, kernel and round independently
/// of the movable Native compiler. No AP can discover them after stop ack.
pub(crate) struct MtpWorker<'a> {
    queue: UnsafeCell<modelos_core::engine::CpuQueue<1>>,
    mailbox: UnsafeCell<Option<(MtpRound<'a>, &'a [UnsafeCell<i64>])>>,
    kernel: UnsafeCell<Option<MtpKernel<'a>>>,
    assignment: UnsafeCell<Option<modelos_core::engine::cpu::dispatch::Assignment<'a, 'a>>>,
    stopping: core::cell::Cell<bool>,
    published: core::cell::Cell<bool>,
}
struct MtpKernel<'a> {
    mailbox: &'a UnsafeCell<Option<(MtpRound<'a>, &'a [UnsafeCell<i64>])>>,
    vocab: u32,
}
impl modelos_core::engine::CpuKernels for MtpKernel<'_> {
    fn run(&mut self, kernel: u64, args: u64, rows: modelos_core::step::Rows) -> Poll<Result<()>> {
        // Only the AP accesses round data between this descriptor's post and
        // completion. Its producer is the same Step's collected target Op.
        let (round, output) = unsafe { (&mut *self.mailbox.get()).as_mut() }.ok_or(Error::State)?;
        if kernel != 1
            || args != round.serial
            || rows.first != 0
            || rows.count as usize != round.active
            || output.len() != round.active
            || round.pass != Pass::Target
        {
            return Poll::Ready(Err(Error::Stale));
        }
        super::Readback::validate_cells(output, self.vocab)?;
        let mut samples = [0; 16];
        super::Readback::read_cells(output, &mut samples[..round.active]);
        round.accept_target(&samples)?;
        Poll::Ready(if round.pass == Pass::Done { Ok(()) } else { Err(Error::State) })
    }
}
impl<'a> MtpWorker<'a> {
    pub(crate) const fn new() -> Self {
        Self {
            queue: UnsafeCell::new(modelos_core::engine::CpuQueue::new()),
            mailbox: UnsafeCell::new(None),
            kernel: UnsafeCell::new(None),
            assignment: UnsafeCell::new(None),
            stopping: core::cell::Cell::new(false),
            published: core::cell::Cell::new(false),
        }
    }
    /// # Safety
    /// This charged Context remains pinned until the AP acknowledges stop.
    /// Publication is performed separately after the Runtime owns the port.
    pub(crate) unsafe fn bind(
        &'a self,
        vocab: u32,
    ) -> Result<modelos_core::engine::CpuDevice<'a, 1>> {
        if (*self.assignment.get()).is_some() {
            return Err(Error::State);
        }
        if modelos_core::engine::cpu::dispatch::online_workers() == 0 {
            return Err(Error::Capacity);
        }
        let kernel = (*self.kernel.get()).insert(MtpKernel {
            mailbox: &self.mailbox,
            vocab,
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
    /// Only after all Step receipts drained. Refusal keeps the same Runtime
    /// and charged Context until the actual AP acknowledgement arrives.
    pub(crate) fn stop(&self) -> Result<()> {
        if !self.published.get() {
            return Ok(());
        }
        let Some(assignment) = (unsafe { &*self.assignment.get() }).as_ref() else {
            return Ok(());
        };
        if !self.stopping.get() {
            unsafe { assignment.stop() }?;
            self.stopping.set(true);
        }
        if !assignment.is_stopped() {
            return Err(Error::State);
        }
        Ok(())
    }
    /// # Safety
    /// The owner has no live old Step/CPU reader. The exact output cells and
    /// Request assignments are retained until the same Step retires.
    pub(crate) unsafe fn prepare_target(
        &self,
        inputs: &super::Inputs<'a>,
        batch: &'a [Work],
        serial: u64,
        output: &'a [UnsafeCell<i64>],
    ) -> Result<()> {
        if (*self.mailbox.get()).is_some()
            || self.stopping.get()
            || batch.len() != ROUND_ROWS
            || output.len() != batch.len()
        {
            return Err(Error::State);
        }
        let mut round = MtpRound::new(batch, serial, Phase::Decode);
        round.active = batch.len();
        round.whole_active = batch.len();
        round.sampled = true;
        for (i, &work) in batch.iter().enumerate() {
            if work.count != 1 {
                return Err(Error::Invalid);
            }
            round.work[i] = work;
            round.whole_work[i] = work;
            round.engine[i] = i;
            round.whole_engine[i] = i;
            round.speculation[i] = inputs.speculation(work)?;
            round.prompt_tokens[i] =
                u32::try_from(inputs.prompt(work)?.len()).map_err(|_| Error::Capacity)?;
            round.capacity[i] = inputs.reservation(work)?.capacity();
        }
        *self.mailbox.get() = Some((round, output));
        Ok(())
    }
    /// # Safety
    /// The owner collected this exact Step's successful retirement, including
    /// its CPU peer. AP mailbox access has ended for this descriptor.
    pub(crate) unsafe fn completed(&self, serial: u64, batch: &[Work]) -> Result<&[Speculation]> {
        let (round, _) = unsafe { (&*self.mailbox.get()).as_ref() }.ok_or(Error::State)?;
        if round.serial != serial || round.batch != batch || round.pass != Pass::Done {
            return Err(Error::Stale);
        }
        Ok(&round.speculation[..round.active])
    }
    /// # Safety
    /// Actual Step completion or unaccepted withdrawal excludes all AP readers.
    pub(crate) unsafe fn clear(&self) {
        *self.mailbox.get() = None;
    }
}
impl<'a> Native<'a> {
    /// A bounded frontier receipt for the first round of each binding. The
    /// normal per-round ring may not flush before a long request is stopped.
    fn note_first_mtp(&self, label: &[u8], round: &MtpRound<'_>) {
        let Some(rounds) = self.compiler.hybrid else {
            return;
        };
        let kv = rounds.kv();
        // Mapping count alone does not distinguish fragmented one-tier KV
        // from mixed backing. Read each retained Object's actual aperture.
        #[cfg(all(feature = "kernel", target_os = "none"))]
        let backing = unsafe {
            modelos_core::platform::objects::with_memory(|memory| {
                let mut bytes = [0u64; 3];
                for mapping in core::iter::once(kv.mapping()).chain(kv.more().iter().copied()) {
                    let at = match memory.get(mapping.object()) {
                        Ok(object) if object.location.tier == modelos_core::memory::Tier::Vram => 0,
                        Ok(object) if object.location.tier == modelos_core::memory::Tier::Ram => 1,
                        _ => 2,
                    };
                    bytes[at] = bytes[at].saturating_add(mapping.bytes());
                }
                bytes
            })
        };
        #[cfg(not(all(feature = "kernel", target_os = "none")))]
        let backing = [0u64; 3];
        modelos_core::log::note(
            label,
            &[
                (b" key=", rounds.model.facts().key),
                (b" serial=", round.serial),
                (b" phase=", round.phase as u64),
                (b" kv_bytes=", kv.bytes()),
                (b" kv_maps=", 1 + kv.more().len() as u64),
                (b" kv_vram=", backing[0]),
                (b" kv_ram=", backing[1]),
                (b" kv_unknown=", backing[2]),
                (b" first_position=", round.whole_work[0].position as u64),
                (b" requests=", round.whole_active as u64),
                (
                    b" accepted_inputs=",
                    round.whole_keep[..round.whole_active]
                        .iter()
                        .map(|&n| u64::from(n))
                        .sum(),
                ),
            ],
        );
    }
    /// Later prompt Steps must remain observable after the binding's first
    /// Step retired. Decode and the initial prompt keep their original log.
    fn note_prompt_frontier(&self, label: &[u8], serial: u64, work: &[Work], accepted: u64) {
        let Some(first) = work.first().filter(|w| w.position != 0) else {
            return;
        };
        modelos_core::log::note(
            label,
            &[
                (b" now_ns=", modelos_core::platform::envelope::now_ns()),
                (b" key=", self.compiler.model.facts().key),
                (b" serial=", serial),
                (b" request=", u64::from(first.request)),
                (b" position=", u64::from(first.position)),
                (b" inputs=", work.iter().map(|w| u64::from(w.count)).sum()),
                (b" accepted=", accepted),
                (b" requests=", work.len() as u64),
            ],
        );
    }
    pub(super) fn uses_mtp(&self) -> bool {
        self.compiler.hybrid.is_some_and(|r| r.geometry().has_mtp())
    }
    pub(super) fn prepare_mtp(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if phase == Phase::Prefill {
            self.note_prompt_frontier(b"ROLE_NATIVE_MTP_PROMPT preparing", serial, batch, 0);
        }
        let result = self.prepare_mtp_inner(phase, batch, serial, nodes);
        if result.is_ok() && phase == Phase::Prefill {
            // This is CPU preparation, not a device post or fence.
            self.note_prompt_frontier(b"ROLE_NATIVE_MTP_PROMPT prepared", serial, batch, 0);
        }
        if result.is_ok() && self.first_mtp.is_none() {
            if let Some(round) = self.mtp.as_ref() {
                self.first_mtp = Some((serial, false));
                // Prepared does not claim a device post or completion.
                self.note_first_mtp(b"ROLE_NATIVE_MTP_FIRST prepared", round);
            }
        }
        if result.is_err()
            && self.current.is_none()
            && self.device.in_flight() == 0
            && !self.device.channel().in_flight()
        {
            unsafe { self.compiler.inputs.clear_assignments() };
            if self.compiler.idle.is_none() {
                self.in_place_failed = true;
            }
        }
        result
    }
    fn prepare_mtp_inner(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if !self.is_idle() || batch.is_empty() || batch.len() > ROUND_ROWS {
            return Err(Error::State);
        }
        let rounds = self.compiler.hybrid.ok_or(Error::State)?;
        let mut round = MtpRound::new(batch, serial, phase);
        let mut extend = false;
        for (i, &work) in batch.iter().enumerate() {
            self.compiler.inputs.validate_work(work)?;
            let prompt = self.compiler.inputs.prompt(work)?;
            if (work.position as usize) < prompt.len() {
                extend = true;
            } else {
                if extend {
                    return Err(Error::Invalid);
                }
            }
            round.speculation[round.active] = self.compiler.inputs.speculation(work)?;
            round.prompt_tokens[round.active] = u32::try_from(prompt.len()).map_err(|_| Error::Capacity)?;
            round.capacity[round.active] = self.compiler.inputs.reservation(work)?.capacity();
            round.engine[round.active] = i;
            round.work[round.active] = work;
            round.active += 1;
            round.sampled |= self.compiler.inputs.needs_sample(work)?;
        }
        if (phase == Phase::Prefill) != extend {
            return Err(Error::Invalid);
        }
        if nodes.is_empty() {
            return Err(Error::Capacity);
        }
        let original = round.work;
        let mut spare = ROUND_ROWS - round.active;
        // Mixed EXTEND consumes one pending decode input per running Request,
        // as SGLang's mix_with_running does. Its canonical GDN state is already
        // committed; the following pure-decode round can verify proposals.
        if phase == Phase::Decode {
            for i in 0..round.active {
                let work = original[i];
                let state = round.speculation[i];
                // The final sampled answer is returned without consuming it.
                // Keep state within the emitted sequence even when proposals
                // reach the Request's remaining output budget.
                let capacity =
                    self.compiler.inputs.reservation(work)?.capacity() - 1 - work.position;
                let proposals = state.proposals(work.position, work.token);
                let count = 1 + proposals
                    .len()
                    .min(spare)
                    .min(capacity.saturating_sub(1) as usize);
                self.compiler.inputs.stage_candidates(work, count as u32)?;
                round.speculation[i].staged_at = work.position;
                round.speculation[i].staged = count as u32;
                round.work[i].count = count as u32;
                spare -= count - 1;
                round.verify |= count > 1;
            }
        }
        let assignments = unsafe {
            self.compiler
                .inputs
                .prepare_assignments(&original[..round.active], rounds.kv())
        }?;
        round.assignments = assignments;
        round.whole_work = round.work;
        round.whole_engine = round.engine;
        round.whole_active = round.active;
        let compiled = self.compile_mtp_target(&mut round, None)?;
        let submission = unsafe { compiled.owner_submission(self.compiler.mappings) }?;
        for (w, a) in round.whole_work[..round.whole_active]
            .iter()
            .zip(assignments)
        {
            a.reservation()
                .check_begin(serial, w.position, w.count)
                .map_err(kv_error)?;
        }
        for (w, a) in round.whole_work[..round.whole_active]
            .iter()
            .zip(assignments)
        {
            a.reservation()
                .begin_write(serial, w.position, w.count)
                .expect("validated target writer");
        }
        let key = round.key(rounds.model.facts().key);
        self.current = Some(compiled);
        self.mtp = Some(round);
        if let Err(error) = self.device.prepare(submission) {
            for a in assignments {
                unsafe { a.reservation().release_writer_after_fence(serial) }.expect("not posted");
            }
            self.compiler.idle = Some(unsafe { self.current.take().unwrap().into_idle() });
            self.mtp = None;
            unsafe { self.compiler.inputs.clear_assignments() };
            return Err(error);
        }
        nodes[0] = node(key);
        Ok(1)
    }
    fn compile_mtp_target(
        &mut self,
        round: &mut MtpRound<'a>,
        step: Option<u64>,
    ) -> Result<super::Compiled<'a, 'a>> {
        let rounds = self.compiler.hybrid.ok_or(Error::State)?;
        round.target(
            rounds
                .model
                .facts()
                .rows
                .min(qwen3_5::workspace::PROMPT_WAVE_ROWS),
        );
        round.sampled = false;
        let mut decode_rows = 0;
        let mut tokens = [0; 16];
        let mut previous = [None; 16];
        let mut row = 0;
        for (i, &work) in round.work[..round.active].iter().enumerate() {
            let end = work.position.checked_add(work.count).ok_or(Error::Capacity)?;
            round.known_inputs[i] = unsafe { self.compiler.inputs.round_tokens(work) }?;
            round.next_prompt[i] = self.compiler.inputs.prompt(work)?.get(end as usize).copied().unwrap_or(0);
            round.sampled |= self.compiler.inputs.needs_sample(work)?;
            if work.position as usize >= self.compiler.inputs.prompt(work)?.len() {
                decode_rows += 1;
            }
            if round.verify {
                let state = round.speculation[round.first + i];
                previous[i] = (state.previous != 0).then_some(state.previous);
                let base = work.handle.slot as usize * self.compiler.inputs.sequence()
                    + work.position as usize;
                tokens[row..row + work.count as usize].copy_from_slice(
                    &self.compiler.inputs.words()[base..base + work.count as usize],
                );
                row += work.count as usize;
            }
        }
        let assignments =
            &self.compiler.inputs.assignments()[round.first..round.first + round.active];
        let prepared = unsafe {
            rounds.prepare_target(
                &round.work[..round.active],
                self.compiler.inputs.words(),
                assignments,
                decode_rows,
                self.compiler.readback.range,
                if round.verify {
                    Some(qwen3_5::metadata::Verification {
                        tokens: &tokens[..row],
                        previous: &previous[..round.active],
                    })
                } else {
                    None
                },
                step,
            )
        }
        .map_err(|_| Error::Invalid)?;
        round.target = Some(
            match &prepared.wave {
                Recipe::Decode(w) => w.scratch.get(Buffer::MtpTarget),
                Recipe::Prompt(w) => w.wave.scratch.get(Buffer::MtpTarget),
            }
            .map_err(|_| Error::Invalid)?,
        );
        let mut idle = self.compiler.idle.take().ok_or(Error::State)?;
        if self.device.channel().views() > 1 {
            idle.storage.initialize_context = true;
        }
        let key = round.key(rounds.model.facts().key);
        let c = &self.compiler;
        let compiled = match &prepared.wave {
            Recipe::Decode(w) => rounds.model.prepare_wave(
                w,
                c.registry,
                idle,
                key,
                round.batch,
                &round.work[..round.active],
                c.mappings,
                round.sampled,
                prepared.upload,
            ),
            Recipe::Prompt(w) => rounds.model.prepare_prompt(
                w,
                c.registry,
                idle,
                key,
                round.batch,
                &round.work[..round.active],
                c.mappings,
                round.sampled,
                prepared.upload,
            ),
        }
        .map_err(|_| Error::Invalid)?;
        Ok(compiled)
    }
    pub(super) fn mtp_open(&self) -> bool {
        self.mtp.as_ref().is_some_and(|r| r.pass != Pass::Done)
    }
    fn read_mtp_pass(&self, count: usize, out: &mut [u32; 16]) -> Result<()> {
        let Product::Tokens(address) = self.current.as_ref().ok_or(Error::State)?.product() else {
            return Err(Error::State);
        };
        self.compiler
            .readback
            .validate(address, count, self.compiler.model.facts().vocab)?;
        self.compiler
            .readback
            .read_validated(address, &mut out[..count]);
        Ok(())
    }
    pub(super) fn continue_mtp(
        &mut self,
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let Some(mut round) = self.mtp.take() else {
            return Ok(RoundStage::COMPLETE);
        };
        let result = (|| {
            if serial != round.serial
                || self.device.in_flight() != 0
                || self.device.channel().in_flight()
            {
                return Err(Error::State);
            }
            match round.pass {
                Pass::Target => {
                    if self.first_mtp == Some((serial, false)) {
                        self.first_mtp = Some((serial, true));
                        // The original owner calls continue only after collecting
                        // this target's device ticket; no polling or timer proof.
                        self.note_first_mtp(b"ROLE_NATIVE_MTP_FIRST target_collected", &round);
                    }
                    if round.phase == Phase::Prefill
                        && round.whole_keep[..round.whole_active]
                            .iter()
                            .all(|&n| n == 0)
                    {
                        // continue_mtp is entered only after collecting the
                        // original target ticket. Later prime work still owns
                        // this same Step; this is not its retirement.
                        self.note_prompt_frontier(
                            b"ROLE_NATIVE_MTP_PROMPT target_collected",
                            serial,
                            &round.whole_work[..round.whole_active],
                            0,
                        );
                    }
                    let mut samples = [0; 16];
                    if round.sampled {
                        let count = if round.verify {
                            round.work[..round.active].iter().map(|w| w.count as usize).sum()
                        } else { round.active };
                        self.read_mtp_pass(count, &mut samples)?;
                    }
                    round.accept_target(&samples)?;
                }
                Pass::Prime {
                    request,
                    first,
                    count,
                } => {
                    let mut samples = [0; 16];
                    if round.prime_proposes(request, first, count) {
                        self.read_mtp_pass(prime_sample(count).0, &mut samples)?;
                    }
                    round.accept_prime(request, first, count, &samples)?;
                },
                Pass::Second { request } => {
                    let mut samples = [0; 16];
                    self.read_mtp_pass(1, &mut samples)?;
                    round.keep_drafts(request, &[round.first_draft, samples[0]])?;
                    round.advance(request);
                }
                Pass::Done => return Ok(RoundStage::COMPLETE),
            }
            if round.pass == Pass::Done {
                return Ok(RoundStage::COMPLETE);
            }
            if nodes.is_empty() {
                return Err(Error::Capacity);
            }
            self.device.clear_prepared()?;
            let mut idle = unsafe { self.current.take().ok_or(Error::State)?.into_idle() };
            idle.storage.initialize_context = self.device.channel().views() > 1;
            let rounds = self.compiler.hybrid.ok_or(Error::State)?;
            if round.pass == Pass::Target {
                self.compiler.idle = Some(idle);
                let compiled = self.compile_mtp_target(&mut round, Some(serial))?;
                let submission = unsafe { compiled.owner_submission(self.compiler.mappings) }?;
                self.current = Some(compiled);
                self.device.prepare(submission)?;
                nodes[0] = node(round.key(rounds.model.facts().key));
                return Ok(RoundStage {
                    nodes: 1,
                    sealed: false,
                });
            }
            let mut ids = [0; PRIME_ROWS as usize];
            let (draft, upload, source) = round.prepare_draft(
                rounds, self.compiler.readback.range, &mut ids,
            )?;
            let mut keeps = [(0, 0); 16];
            let promote = if round.promote {
                for (i, item) in keeps[..round.active].iter_mut().enumerate() {
                    *item = (round.work[i].handle.slot, round.keep[i]);
                }
                round.promote = false;
                &keeps[..round.active]
            } else {
                &[]
            };
            // Known prompt fragments still fill every MTP KV row. Only a
            // terminal fragment with room for a proposal needs the lm_head.
            let sample = match round.pass {
                Pass::Prime {
                    request,
                    first,
                    count,
                } => round.prime_proposes(request, first, count),
                Pass::Second { .. } => true,
                _ => return Err(Error::State),
            };
            let key = round.key(rounds.model.facts().key);
            let c = &self.compiler;
            let compiled = rounds
                .model
                .prepare_draft(
                    &draft,
                    c.registry,
                    idle,
                    key,
                    round.batch,
                    c.mappings,
                    upload,
                    promote,
                    source,
                    sample,
                )
                .map_err(|_| Error::Invalid)?;
            let submission = unsafe { compiled.owner_submission(c.mappings) }?;
            self.current = Some(compiled);
            self.device.prepare(submission)?;
            nodes[0] = node(key);
            Ok(RoundStage {
                nodes: 1,
                sealed: false,
            })
        })();
        self.mtp = Some(round);
        if result.is_err() {
            self.in_place_failed = true;
        }
        result
    }
    pub(super) fn retire_mtp(
        &mut self,
        proof: modelos_core::model::program::RetiredStep<'_>,
        out: &mut [u32],
    ) -> Result<()> {
        let round = self.mtp.as_ref().ok_or(Error::State)?;
        let (serial, batch) = match &proof {
            Ok(done) => (done.id(), done.batch()),
            Err(drained) => (drained.id(), drained.batch()),
        };
        if round.batch != batch || round.serial != serial || out.len() != round.batch.len() {
            return Err(Error::Stale);
        }
        let done = match proof {
            Ok(done) => done,
            Err(drained) if !drained.was_accepted() => {
                // Every writer was claimed before launch, but no device or
                // CPU peer accepted this preparation. Its real withdrawal
                // proof permits returning these unchanged reservations.
                let abort = self.compiler.inputs.assignments().iter().try_for_each(|a| unsafe {
                    super::abort_kv_for_step(&drained, a.reservation())
                });
                if let Err(error) = abort.and_then(|()| self.device.clear_prepared()) {
                    self.in_place_failed = true;
                    return Err(error);
                }
                if let Some(current) = self.current.take() {
                    self.compiler.idle = Some(unsafe { current.into_idle() });
                }
                // The round borrows the actual assignment records. Release
                // it before those initialized records are cleared.
                self.mtp = None;
                unsafe { self.compiler.inputs.clear_assignments() };
                return Err(Error::State);
            }
            Err(_) => {
                self.in_place_failed = true;
                return Err(Error::Quarantined);
            }
        };
        if round.pass != Pass::Done {
            self.in_place_failed = true;
            return Err(Error::Quarantined);
        }
        if let Err(error) = unsafe {
            self.compiler.inputs.commit_work(
                &done,
                &round.whole_work[..round.whole_active],
                &round.whole_keep[..round.whole_active],
            )
        } {
            self.in_place_failed = true;
            return Err(error);
        }
        for (&work, &state) in round.whole_work[..round.whole_active]
            .iter().zip(&round.speculation[..round.whole_active])
        {
            self.compiler.inputs.set_speculation(work, state)?;
        }
        out.copy_from_slice(&round.answers[..out.len()]);
        self.device.clear_prepared()?;
        if let Some(current) = self.current.take() {
            let mut idle = unsafe { current.into_idle() };
            idle.storage.initialize_context = false;
            self.compiler.idle = Some(idle);
        }
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            use modelos_core::log::{put, put_hex, ring};
            let mut line = [0u8; 192];
            let mut at = put(&mut line, 0, b"ROLE_NATIVE_MTP serial=");
            at = put_hex(&mut line, at, round.serial);
            at = put(&mut line, at, b" verify=");
            at = put_hex(&mut line, at, u64::from(round.verify));
            at = put(&mut line, at, b" accepted_inputs=");
            at = put_hex(
                &mut line,
                at,
                round.whole_keep[..round.whole_active]
                    .iter()
                    .map(|&n| u64::from(n))
                    .sum(),
            );
            at = put(&mut line, at, b" requests=");
            at = put_hex(&mut line, at, round.whole_active as u64);
            at = put(&mut line, at, b"\n");
            ring::record(&line[..at]);
        }
        if self
            .first_mtp
            .is_some_and(|(first, _)| first == round.serial)
        {
            // All producing passes drained and the canonical Commit succeeded.
            self.note_first_mtp(b"ROLE_NATIVE_MTP_FIRST retired", round);
        }
        if round.phase == Phase::Prefill {
            self.note_prompt_frontier(
                b"ROLE_NATIVE_MTP_PROMPT retired",
                round.serial,
                &round.whole_work[..round.whole_active],
                round.whole_keep[..round.whole_active]
                    .iter()
                    .map(|&n| u64::from(n))
                    .sum(),
            );
        }
        self.mtp = None;
        unsafe { self.compiler.inputs.clear_assignments() };
        Ok(())
    }
}

#[cfg(test)]
mod round_rows_tests {
    use super::{drafts_read, prime_rows, prime_sample, PRIME_ROWS, ROUND_ROWS};

    #[test]
    fn target_peer_checks_its_step_and_accepts_the_fenced_samples() {
        // Host arithmetic fixture; these cells emulate data after a target
        // fence and do not establish a GPU or AP publication receipt.
        use super::{MtpKernel, MtpRound, Pass, Poll};
        use core::cell::UnsafeCell;
        use modelos_core::{engine::CpuKernels, step::Rows, Error, Phase};
        let batch = core::array::from_fn::<_, ROUND_ROWS, _>(|i| modelos_core::Work {
            handle: modelos_core::Handle { slot: i as u32, generation: 1 },
            request: i as u32 + 1, position: 4, count: 1, token: 5
        });
        let output = core::array::from_fn::<_, ROUND_ROWS, _>(|i| UnsafeCell::new(i as i64 + 10));
        let mut round = MtpRound::new(&batch, 7, Phase::Decode);
        round.work = batch;
        round.whole_work = batch;
        round.active = ROUND_ROWS;
        round.whole_active = ROUND_ROWS;
        round.prompt_tokens.fill(4);
        round.capacity.fill(20);
        for i in 0..ROUND_ROWS { round.engine[i] = i; round.speculation[i].draft_count = 2; }
        let mailbox = UnsafeCell::new(Some((round, &output[..])));
        let mut kernel = MtpKernel { mailbox: &mailbox, vocab: 100 };
        let rows = Rows { first: 0, count: ROUND_ROWS as u32 };
        assert_eq!(kernel.run(1, 8, rows), Poll::Ready(Err(Error::Stale)));
        unsafe { *output[0].get() = -1; }
        assert_eq!(kernel.run(1, 7, rows), Poll::Ready(Err(Error::Engine)));
        unsafe { *output[0].get() = 10; }
        assert_eq!(kernel.run(1, 7, rows), Poll::Ready(Ok(())));
        let (round, _) = unsafe { (&*mailbox.get()).as_ref().unwrap() };
        assert_eq!(round.pass, Pass::Done);
        assert_eq!(round.whole_keep, [1; ROUND_ROWS]);
        for i in 0..ROUND_ROWS {
            assert_eq!(round.answers[i], i as u32 + 10);
            assert_eq!(round.speculation[i].draft_count, 0);
            assert_eq!(round.speculation[i].previous, 0);
        }
        assert_eq!(kernel.run(1, 7, rows), Poll::Ready(Err(Error::Stale)));
    }

    #[test]
    fn a_round_of_sixteen_requests_reads_no_draft_unless_it_promotes() {
        assert!(!drafts_read(ROUND_ROWS, false));
        assert!(drafts_read(ROUND_ROWS, true));
        assert!(drafts_read(ROUND_ROWS - 1, false));
        assert!(drafts_read(1, false));
    }
    #[test]
    fn prime_covers_shifted_prompt_rows_in_large_waves_and_reads_only_the_tail() {
        for keep in [1, 2, 16, 17, 127, 128, 129, 2048, 2049, 4096] {
            let mut first = 0;
            let mut passes = 0;
            let mut shifted = 0;
            while first < keep {
                let count = prime_rows(keep - first);
                assert!(count > 0 && count <= PRIME_ROWS);
                let (samples, last) = prime_sample(count);
                assert_eq!(last, samples - 1);
                assert_eq!(samples, if count > 16 { 1 } else { count as usize });
                for row in first + 1..=first + count {
                    shifted += 1;
                    assert_eq!(row, shifted, "shifted inputs remain gap-free and ordered");
                }
                first += count;
                passes += 1;
            }
            assert_eq!(shifted, keep);
            assert_eq!(passes, keep.div_ceil(PRIME_ROWS));
        }
        assert_eq!(prime_rows(2048), 2048);
        assert_eq!(prime_rows(2049), 2048);
        assert_eq!(prime_sample(128), (1, 0));
    }
}
