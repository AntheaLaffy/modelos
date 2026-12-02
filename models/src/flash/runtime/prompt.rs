// SPDX-License-Identifier: MIT
//! Prompt and window rounds on the owner's open Step. Only recording plans
//! live here: every GPU Program uses the OS composer, and a prompt chunk's
//! routing-dependent work is its worker's (`prompt_body`).
use super::*;
use crate::flash::{
    arch::segment as S,
    expert::CpuExchange,
    native_moe::{DeclaredGroups, GroupTables, GroupWork},
    program::{flag_of, locate},
    vocabulary::{ExpertOp, GroupPlan, Part},
    walk::MAX_LAYERS,
};
use core::{cell::UnsafeCell, mem::MaybeUninit, sync::atomic::AtomicU32};
use modelos_core::{
    gpu::program::{CoherentFlag, CopyOperands},
    resources::{Move, Producer, Release}, memory::state::transfer::MappedRange, model::RoundStage,
};
pub(crate) use prompt_body::PromptBody;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// A window's prelude, every layer, PLE and head in one Program, beside
    /// the walk.
    Body,
    BodyComplete,
    NativeCommit,
    NativeFront,
    NativeDraft,
    NativeComplete,
    NativeRestore,
    NativeSave,
    /// A prompt chunk's every layer in one Program, beside its worker.
    Prompt,
    Mtp,
    Done,
    NativeReset,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ProgramShape {
    rows: u32,
    self_commit: bool,
    capacity: u32,
    setup: bool,
    groups: [Option<(usize, u32, u32)>; MAX_REQUESTS],
}
pub(super) struct CachedProgram<'a> {
    pass: usize,
    shape: ProgramShape,
    bank: &'a modelos_core::image::BankBinding<'a>,
    initialize: bool,
    program: Option<Compiled<'a, 'a>>,
}
pub(super) enum ProgramCommands<'a> {
    Fresh,
    Spare(Storage<'a>),
    Full,
}
impl Phase {
    fn retained(self, device_plan: bool) -> Option<usize> {
        match self {
            Self::NativeFront => Some(0),
            Self::NativeDraft => Some(1),
            Self::Body => Some(if device_plan { 4 } else { 2 }),
            Self::NativeCommit => Some(3),
            Self::Mtp => Some(5),
            Self::Prompt => Some(6),
            _ => None,
        }
    }
}
pub(super) struct PromptRound<'a> {
    batch: &'a [Work],
    banked: Option<native_batch::NativeBatch>,
    device_plan: bool,
    operands: &'a [&'a Mapping],
    request: usize,
    bank: usize,
    rows: u32,
    position: u32,
    inputs: Option<PromptInputs<'a>>,
    window: Option<NativeWindowFrame<'a>>,
    native_tail: Option<window::NativeTail<'a>>,
    owned: bool,
    reset: bool,
    copies: [(u64, u64, u64); MAX_COPIES],
    copied: usize,
    /// Next reset descriptor to record; readiness still comes from the Step.
    reset_at: usize,
    phase: Phase,
    layer: u32,
    sequence: u32,
    /// Active E-9 slice in the current prompt chunk.
    mtp: u32,
    mtp_end: u32,
    /// Source E-9 batches in the activation's existing charged scratch.
    draft: Option<DraftRound<'a>>,
}
/// A stage's prelude COPY, in the host frame: the operands the owner writes
/// (a zero-byte entry ends them), the flag the declared Move raises when they
/// are done, and the Move. The stage's Program waits for the flag.
pub(super) struct PreludeCopies {
    list: UnsafeCell<[CopyOperands; MAX_COPIES + 1]>,
    done: AtomicU32,
    declared: Move,
}
fn node(nodes: &mut [Node<'static>], device: usize, op: Op<'static>) -> Result<RoundStage> {
    *nodes.first_mut().ok_or(Error::Capacity)? = Node {
        device,
        op,
        after: 0,
    };
    Ok(RoundStage {
        nodes: 1,
        sealed: false,
    })
}
impl<'a> FlashSlot<'a> {
    /// Stage `copies` for this Program's COPY Move: the operands, the flag
    /// the Program waits on and the declared Move. None when there are none.
    fn prelude_copies(
        &self,
        copies: &[(u64, u64, u64)],
    ) -> Result<(CoherentFlag<'a>, *const Move)> {
        let c = self.composition.ok_or(Error::State)?;
        let span = c.host(HostBuffer::Prelude)?;
        let at = unsafe { c.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
        let flag = unsafe {
            let list = (*at).list.get().cast::<CopyOperands>();
            for (k, &(source, destination, bytes)) in copies.iter().enumerate() {
                list.add(k).write(CopyOperands {
                    source,
                    destination,
                    bytes: u32::try_from(bytes).map_err(|_| Error::Capacity)?,
                });
            }
            list.add(copies.len())
                .write(CopyOperands { source: 0, destination: 0, bytes: 0 });
            core::ptr::addr_of_mut!((*at).done).write(AtomicU32::new(u32::from(copies.is_empty())));
            let done = &*core::ptr::addr_of!((*at).done);
            core::ptr::addr_of_mut!((*at).declared).write(
                Move::EMPTY
                    .gated(Producer::NONE, Release::after_prepare(done, 1)?)
                    .listed(list as u64, MAX_COPIES as u32 + 1),
            );
            CoherentFlag::after_prepare(
                span.sub(core::mem::offset_of!(PreludeCopies, done) as u64, 4)
                    .map_err(|_| Error::Invalid)?,
                done,
                1,
            )
            .map_err(|_| Error::Invalid)?
        };
        Ok((flag, unsafe { core::ptr::addr_of!((*at).declared) }))
    }
    /// Capability only; the owner's policy still chooses this Step's round.
    pub(super) fn composed_rows(&self) -> u32 {
        let Some(request) = self.requests.iter().flatten().next() else {
            return 0;
        };
        let mut work = request.work;
        work.position = request.frontier;
        work.count = 1;
        if self
            .composed_for(&[work], modelos_core::engine::policy::StepRound::Prefill, self.single_request(&[work]))
            .unwrap_or(false)
        {
            self.composition.unwrap().layout().rows
        } else {
            0
        }
    }
    /// Compose initial or resumed prompt prefixes with known next tokens.
    /// A window supplies the final input's sampling.
    pub(super) fn composed_for(
        &self,
        batch: &[Work],
        round: modelos_core::engine::policy::StepRound,
        single: bool,
    ) -> Result<bool> {
        if self.native.is_some()
            || !single
            || round != modelos_core::engine::policy::StepRound::Prefill
            || self.composition.is_none()
            || self.resident.is_none()
            || self.cpu.is_none()
            || self.filler.is_none()
        {
            return Ok(false);
        }
        let work = batch[0];
        let r = self.requests[self.slot(work)?]
            .as_ref()
            .ok_or(Error::State)?;
        let bank = match r.bank {
            Some(bank) if self.uploaded.get() => bank,
            None if r.frontier == 0 => 0,
            _ => return Ok(false),
        };
        let Some(binding) = self.state_bank(bank) else {
            return Ok(false);
        };
        Ok(self.model().prompt_bank_supported(binding)?
            && work.position == r.frontier
            && work.count != 0
            && work.count <= self.composition.unwrap().layout().rows
            && r.frontier as usize + (work.count as usize) < r.count)
    }
    /// Prepare row data for the Instance's retained Programs. Prompt, window
    /// and slots differ in their input tables, not in round ownership.
    pub(super) fn prepare_round(
        &mut self,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        single: bool,
    ) -> Result<usize> {
        let prompt = self.composed_for(batch, self.planned, single)?;
        let solo = single && self.planned != modelos_core::engine::policy::StepRound::Slots;
        let plan = if prompt {
            None
        } else {
            Some(self.native_row_plan(batch, solo)?.ok_or(Error::Capacity)?)
        };
        let started = now_ns();
        let work = plan.as_ref().map_or(batch[0], |p| p.first().work);
        let request = self.slot(work)?;
        let retained = self.requests[request].as_ref().ok_or(Error::State)?;
        let reset = retained.bank.is_none();
        let bank = plan
            .as_ref()
            .map_or(retained.bank.unwrap_or(0), |p| p.first().bank);
        let frame = self.native_execution.ok_or(Error::State)?;
        let owned = !prompt
            || reset
            || frame
                .saved_for(bank as u32)
                .map(|saved| saved.version)
                .or_else(|| frame.version(bank as u32))
                .is_some_and(|v| v.position == u64::from(work.position));
        if !owned {
            frame.untracked()?;
            for bank in 0..frame.layout().banks {
                frame.history().stage(bank, &[]);
            }
        }
        let c = self.composition.ok_or(Error::State)?;
        let operands = unsafe {
            c.retain_mappings(
                self.mappings,
                self.pool_mappings.map_or(&[], |maps| maps.get()),
            )
        }?;
        if let Some(plan) = plan.as_ref() {
            for group in plan.groups[..plan.count].iter().flatten() {
                self.history_inputs(group.request, group.bank, group.work.position)?;
            }
        } else if owned {
            self.history_inputs(request, bank, work.position)?;
        }
        let inputs = if prompt {
            Some(unsafe {
                c.prompt_inputs(
                    self.model(),
                    &retained.prompt[..retained.count],
                    work.position,
                    work.count,
                )
            }?)
        } else {
            None
        };
        let window = plan
            .as_ref()
            .map(|plan| unsafe {
                frame.window_rows(
                    self.model(),
                    &plan.tokens[..plan.rows as usize],
                    &plan.positions[..plan.rows as usize],
                    solo && plan.rows == 1,
                )
            })
            .transpose()?;
        let (rows, ple) = if let Some(window) = window.as_ref() {
            let plan = plan.as_ref().unwrap();
            let inputs = unsafe {
                window.inputs().prepare_ple_with(
                    self.model(),
                    plan.previous[..plan.rows as usize].iter().copied(),
                )
            }?;
            (plan.rows, (inputs.ple_rows, inputs.ple_output))
        } else {
            let inputs = inputs.as_ref().unwrap();
            (work.count, (inputs.ple_rows, inputs.ple_output))
        };
        let native_tail = if solo && !prompt {
            Some(window::NativeTail {
                frame: unsafe { frame.mtp(self.model(), Work { count: 1, ..work }) }?,
                input: None,
                drafts: plan.as_ref().unwrap().drafts,
                keep: 0,
                caught: 0,
                generated: 0,
                known: (work.position as usize) < retained.count,
                lookup: plan.as_ref().unwrap().lookup,
                started,
            })
        } else {
            None
        };
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let copied = if reset && !owned {
            self.round_copies(None, &[bank], &mut copies)?
        } else {
            0
        };
        if modelos_core::log::trace::ON && window.is_some() {
            modelos_core::log::trace::positions(
                b"TRACE_STEP serial=",
                &[
                    (b"", serial),
                    (b" position=", u64::from(work.position)),
                    (b" rows=", u64::from(rows)),
                    (b" bank=", bank as u64),
                    (b" reset=", u64::from(reset)),
                ],
            );
            unsafe { modelos_core::log::trace::step_objects(serial, operands) };
        }
        let filler = self.filler.ok_or(Error::State)?;
        let decode = plan
            .as_ref()
            .is_some_and(|p| p.groups[..p.count].iter().flatten().any(|g| !g.known));
        filler.open_round(solo && !prompt, decode, prompt);
        self.serial = serial;
        let mut r = PromptRound {
            batch,
            banked: plan.filter(|_| !solo),
            device_plan: false,
            operands,
            request,
            bank,
            rows,
            position: work.position,
            inputs,
            window,
            native_tail,
            owned,
            reset,
            copies,
            copied,
            reset_at: 0,
            phase: Phase::Done,
            layer: 0,
            sequence: 0,
            mtp: 0,
            mtp_end: 0,
            draft: None,
        };
        // The worker drives PLE reads; layer 0 waits before it releases layer 1.
        unsafe { filler.start_prompt_inputs(ple.0, ple.1) }?;
        let stage = if r.owned {
            self.native_begin_state(&mut r, nodes)
        } else if r.window.is_some() {
            self.native_body(&mut r, nodes)
        } else {
            if r.reset {
                self.uploaded.set(true);
            }
            self.prompt_body(&mut r, nodes)
        };
        match stage {
            Ok(stage) => {
                self.native = Some(r);
                if solo && !prompt {
                    self.lookup = None;
                }
                Ok(stage.nodes)
            }
            Err(error) => {
                self.reclaim_prompt_program()?;
                unsafe { filler.finish_prompt_inputs() }?;
                Err(error)
            }
        }
    }

    /// The chunk's next MTP Program: at most `MTP_ROWS` rows, whole groups,
    /// in Strata's group order; Done once every needed group has run.
    fn prompt_mtp(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if let Some(draft) = r.draft.as_mut() {
            if let Some(batch) = draft.next() {
                r.mtp = batch.first;
                r.mtp_end = batch.first + batch.rows;
                r.phase = Phase::Mtp;
                return self.prompt_program(r, 1 << S::MTP, nodes);
            }
            r.phase = Phase::Done;
            return Ok(RoundStage::COMPLETE);
        }
        Err(Error::State)
    }
    /// Called only after the actual GPU prefix fenced (or whole Step drained).
    pub(in crate::flash::runtime) fn reclaim_prompt_program(&mut self) -> Result<()> {
        if self.program.is_some() {
            self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
            let program = self.program.take().unwrap();
            let index = self.cached_program.take().ok_or(Error::State)?;
            self.retained_programs[index].program = Some(program);
        }
        Ok(())
    }
    fn prompt_program(
        &mut self,
        round: &mut PromptRound<'a>,
        segments: u32,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        round.sequence += 1;
        let mut staged = [(0u64, 0u64, 0u64); MAX_COPIES];
        let mut count = 0;
        if matches!(round.phase, Phase::NativeFront | Phase::NativeDraft) {
            // The complete MTP Program publishes its counter.
            if round.phase == Phase::NativeDraft {
                let tail = round.native_tail.as_ref().ok_or(Error::State)?;
                let frame = tail.frame.as_ref().ok_or(Error::State)?;
                let counter = frame.counter_copy().map_err(|_| Error::Invalid)?;
                staged[..counter.len()].copy_from_slice(&counter);
                count = counter.len();
            }
        } else if segments & (1 << S::PRELUDE) != 0
            || matches!(
                round.phase,
                Phase::NativeSave | Phase::NativeRestore | Phase::NativeReset
            )
        {
            staged[..round.copied].copy_from_slice(&round.copies[..round.copied]);
            count = round.copied;
        }
        let (copied, copy_plan) = self.prelude_copies(&staged[..count])?;
        if matches!(round.phase, Phase::NativeSave | Phase::NativeRestore | Phase::NativeReset) {
            return node(nodes, 2, Op::Move { plan: unsafe { &*copy_plan } });
        }
        let copied = Some(&copied);
        let draft_batch = round.draft.as_ref().map(|draft| -> modelos_core::gpu::Result<_> {
            let weights = self.model().prompt().weights();
            let tensor = |role| -> modelos_core::gpu::Result<MappedRange<'a>> {
                let w = weights
                    .draft_tensor(role)
                    .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                let count = u64::from(w.ne0) * u64::from(w.ne1);
                let (address, bytes) = match w.kind {
                    0 => (w.data, count * 4),
                    30 => (w.data, count * 2),
                    8 => {
                        let b = (0..weights.blocks())
                            .map(|i| weights.block(i))
                            .find(|b| b.as_ref().is_ok_and(|b| b.kind == 8))
                            .ok_or(modelos_core::gpu::Error::Missing)?
                            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                        if count % u64::from(b.elements) != 0 {
                            return Err(modelos_core::gpu::Error::Invalid);
                        }
                        (w.native, count / u64::from(b.elements) * u64::from(b.bytes))
                    }
                    _ => return Err(modelos_core::gpu::Error::Unsupported),
                };
                crate::flash::program::locate(round.operands, address, bytes)
            };

                let mut tensors = [tensor(0)?; 10];
                for (i, t) in tensors.iter_mut().enumerate().skip(1) {
                    *t = tensor(i as u32)?;
                }
                let batch = unsafe {
                    draft.prepare(
                        crate::flash::mtp::Batch {
                            first: round.mtp,
                            rows: round.mtp_end - round.mtp,
                            position: round.position + round.mtp,
                        },
                        tensors,
                    )
                }
                .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                Ok(batch)
        }).transpose().map_err(|_| Error::Invalid)?;
        let pass = round.phase.retained(round.device_plan).ok_or(Error::State)?;
        let shape = ProgramShape {
            rows: draft_batch.as_ref().map_or_else(|| if matches!(round.phase, Phase::NativeFront | Phase::NativeDraft) { 1 } else { round.rows }, |batch| batch.work[0].count),
            capacity: draft_batch.as_ref().map_or(0, |batch| batch.capacity),
            setup: draft_batch.as_ref().is_some_and(|batch| batch.segments & (1 << S::MTP_SETUP) != 0),
            self_commit: (pass >= 2)
                && round.window.is_some_and(|window| window.self_commits()),
            groups: core::array::from_fn(|i| round.banked.as_ref().filter(|_| pass >= 2).and_then(|plan| {
                plan.groups[i].map(|group| (group.bank, group.first, group.rows))
            })),
        };
        let bank = self.state_bank(round.bank).ok_or(Error::State)?;
        let mut group_table = [crate::flash::vocabulary::BankGroup { bank, first: 0, rows: 0 }; MAX_REQUESTS];
        let groups = round.banked.as_ref().map(|plan| {
            for (slot, group) in group_table.iter_mut().zip(plan.groups[..plan.count].iter().flatten()) {
                *slot = crate::flash::vocabulary::BankGroup {
                    bank: self.state_bank(group.bank).unwrap(), first: group.first, rows: group.rows,
                };
            }
            crate::flash::vocabulary::BankGroups::new(&group_table[..plan.count], round.rows)
        });
        // Records change between Steps; the retained Commit only reads them.
        if round.phase == Phase::NativeCommit {
            let c = self.composition.ok_or(Error::State)?;
            let window = round.window.ok_or(Error::State)?;
            if let (Some(plan), Some(groups)) = (round.banked.as_ref(), groups) {
                let keeps = core::array::from_fn::<_, MAX_REQUESTS, _>(|i| plan.groups[i].map_or(0, |g| g.rows));
                unsafe { window.prepare_banked_commit(groups, &keeps[..plan.count], c) }?;
            } else {
                unsafe { window.prepare_commit(round.native_tail.as_ref().ok_or(Error::State)?.keep, c) }?;
            }
        }
        if self.program.is_none() {
            let initialize = self.storage.as_ref().ok_or(Error::State)?.initialize_context;
            let index = self.retained_programs.iter().position(|entry| {
                entry.pass == pass && entry.shape == shape && core::ptr::eq(entry.bank, bank)
                    && entry.initialize == initialize
            }).unwrap_or_else(|| {
                self.retained_programs.push(CachedProgram {
                    pass, shape, bank, initialize, program: None,
                });
                self.retained_programs.len() - 1
            });
            self.cached_program = Some(index);
            self.program = self.retained_programs[index].program.take();
        }
        if self.program.is_some() {
            if let Some(batch) = draft_batch.as_ref() {
                unsafe { self.program.as_mut().unwrap().rebind_mtp_inputs(batch.ports[0], batch.ports[1]) }
                    .map_err(|_| Error::Invalid)?;
            }
        }
        if self.program.is_some() && matches!(round.phase, Phase::NativeFront | Phase::NativeDraft) {
            // MTP rebinds the existing recorded next-input COPY ports.
            let tail = round.native_tail.as_ref().ok_or(Error::State)?;
            let input = tail.input.ok_or(Error::State)?;
            unsafe {
                self.program
                    .as_mut()
                    .unwrap()
                    .rebind_mtp_inputs(input.token, input.residual)
            }
            .map_err(|_| Error::Invalid)?;
        }
        if self.program.is_none() {
            let c = self.composition.ok_or(Error::State)?;
            let key = Key {
                program: self.serial.max(1),
                segment: round.sequence,
                bindings: 0,
            };
            let bank = self.state_bank(round.bank).ok_or(Error::State)?;
            let registry = self.registry;
            let held = {
                let mut storage = match core::mem::replace(&mut self.command_pools[pass], ProgramCommands::Full) {
                    ProgramCommands::Spare(storage) => storage,
                    ProgramCommands::Fresh => unsafe {
                        self.native_execution.ok_or(Error::State)?
                            .program_storage(pass, self.storage.as_ref().ok_or(Error::State)?)
                    }?,
                    ProgramCommands::Full => return Err(Error::Capacity),
                };
                storage.initialize_context = self.storage.as_ref().ok_or(Error::State)?.initialize_context;
                storage
            };
            let mut storage = Some(held);
            // Group operands are recording metadata; replay only supplies table data.
            let model = self.model();
            let layers = if matches!(round.phase, Phase::Body | Phase::Prompt) {
                model.experts().layers() as usize
            } else { 0 };
            let (roles, plan) = (model.live().roles, model.live().plan);
            let operands = round.operands;
            let port = |va, bytes| locate(operands, va, bytes).map_err(|_| Error::Invalid);
            let table = |i: usize| port(plan.arrays[i], plan.sizes[i]);
            let tables = if layers == 0 { None } else { Some(if round.window.is_some() {
                GroupTables {
                    counts: table(0)?, starts: table(1)?, destinations: table(2)?,
                    tokens: table(3)?, pointers: table(4)?,
                }
            } else {
                GroupTables {
                    counts: c.host(HostBuffer::GroupCounts)?,
                    starts: c.host(HostBuffer::GroupStarts)?,
                    destinations: c.host(HostBuffer::Identity)?,
                    tokens: c.host(HostBuffer::Source)?,
                    pointers: c.host(HostBuffer::GroupPointers)?,
                }
            }) };
            let flag = |va, layer: usize| {
                flag_of(operands, va, layer as u32 + 1).map_err(|_| Error::Invalid)
            };
            let mut flags: [MaybeUninit<[CoherentFlag<'a>; 3]>; MAX_LAYERS] =
                [const { MaybeUninit::uninit() }; MAX_LAYERS];
            let mut declared: [MaybeUninit<DeclaredGroups<'a, 'a>>; MAX_LAYERS] =
                [const { MaybeUninit::uninit() }; MAX_LAYERS];
            for l in 0..layers {
                flags[l].write([
                    flag(roles.seq.va, l)?,
                    flag(roles.flag_a.va, l)?,
                    flag(roles.flag.va, l)?,
                ]);
                declared[l].write(
                    unsafe { DeclaredGroups::new(model, l as u32, round.rows, tables.unwrap()) }
                        .map_err(|_| Error::Invalid)?,
                );
            }
            // Every element below `layers` is initialized above; none needs Drop.
            let flags = unsafe {
                core::slice::from_raw_parts(flags.as_ptr().cast::<[CoherentFlag<'a>; 3]>(), layers)
            };
            let declared = unsafe {
                core::slice::from_raw_parts(declared.as_ptr().cast::<DeclaredGroups<'a, 'a>>(), layers)
            };
            let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; MAX_LAYERS] =
                [const { MaybeUninit::uninit() }; MAX_LAYERS];
            for (l, groups) in declared.iter().enumerate() {
                // The groups write the routed rows into the walk's `ymiss`,
                // beside the CPU share; the combine reads them both there.
                let work = match round.window {
                    Some(window) => window.layer(l as u32)?.group_work(port(roles.ymiss.va, roles.ymiss.bytes)?)?,
                    None => GroupWork {
                        mixed: c.buffer(crate::flash::arch::buffer::EXPERT_Q81, round.rows)?,
                        hidden: c.device(DeviceBuffer::QuantizedHidden)?,
                        output: c.host(HostBuffer::Routed)?,
                        staged: false, sub16: true,
                    },
                };
                ops[l].write(ExpertOp::Native { groups, work });
            }
            let ops = unsafe {
                core::slice::from_raw_parts(ops.as_ptr().cast::<ExpertOp<'_, 'a, 'a>>(), layers)
            };
            let mut plans: [MaybeUninit<GroupPlan<'_, 'a, 'a>>; MAX_LAYERS] =
                [const { MaybeUninit::uninit() }; MAX_LAYERS];
            for l in 0..layers {
                let [h, tables, x_ready] = &flags[l];
                plans[l].write(GroupPlan {
                    layer: l as u32,
                    device_plan: round.device_plan,
                    table: c.host(HostBuffer::GroupCounts)?,
                    routed: if round.window.is_some() { port(roles.ymiss.va, roles.ymiss.bytes)? } else { c.host(HostBuffer::Routed)? },
                    slots: c.host(HostBuffer::Slots)?,
                    ops: core::slice::from_ref(&ops[l]),
                    exchange: Some(CpuExchange {
                        input: if round.window.is_some() { port(roles.x.va, roles.x.bytes)? } else { c.host(HostBuffer::Input)? },
                        h,
                        tables,
                        x: x_ready,
                    }),
                    join: Some(unsafe { c.join_policy(l as u32) }?),
                });
            }
            let plans = unsafe {
                core::slice::from_raw_parts(plans.as_ptr().cast::<GroupPlan<'_, 'a, 'a>>(), layers)
            };
            let compiled = if matches!(round.phase, Phase::NativeFront | Phase::NativeDraft) {
                (|| {
                    let tail = round
                        .native_tail
                        .as_ref()
                        .ok_or(modelos_core::gpu::Error::Invalid)?;
                    let frame = tail
                        .frame
                        .as_ref()
                        .ok_or(modelos_core::gpu::Error::Invalid)?;
                    let input = tail.input.ok_or(modelos_core::gpu::Error::Invalid)?;
                    // The advancing MTP row is recording input metadata. The
                    // enclosing Step retains its complete batch independently.
                    frame.compile(
                        self.model(),
                        input,
                        bank,
                        registry,
                        &mut storage,
                        key,
                        round.batch,
                        self.mappings,
                        round.phase == Phase::NativeDraft,
                        copied,
                    )
                })()
            } else if let Some(window) = round.window {
                let mut compile = |parts: &[Option<Part<'_>>]| {
                    let banks = match groups {
                        Some(groups) => crate::flash::vocabulary::StateBanks::Groups(
                            if round.phase == Phase::NativeCommit {
                                groups.for_commit(window.layout().capacity)
                            } else {
                                groups
                            },
                        ),
                        None => crate::flash::vocabulary::StateBanks::One(bank),
                    };
                    self.model().compile_graph(
                        parts.iter().flatten(),
                        round.rows,
                        plans,
                        banks,
                        None,
                        registry,
                        &mut storage,
                        key,
                        round.batch,
                        round.batch,
                        round.operands,
                        copied,
                    )
                };
                match round.phase {
                    Phase::NativeCommit => (|| {
                        let commit = |places| Part {
                            graph: window.commit(),
                            layers: 0..self.model().experts().layers(),
                            segments,
                            arena: window.inputs().arena().address(),
                            places,
                        };
                        let places = window.places(c, Stage::Commit { banked: groups.is_some() });
                        compile(&[Some(commit(places))])
                    })(),
                    // The body: the prelude, every layer, the PLE projection
                    // after layer 0 and the head, in one Program the walk
                    // runs beside.
                    _ => (|| {
                        let roles = self.model().live().roles;
                        let body = window.places(
                            c,
                            Stage::Body {
                                ids: (roles.ids.va, roles.ids.bytes),
                            },
                        );
                        let head = window.places(c, Stage::Head);
                        let prelude = window.places(c, Stage::Inputs);
                        let mut parts: [Option<Part<'_>>; 3 + crate::flash::walk::MAX_LAYERS] =
                            [const { None }; 3 + crate::flash::walk::MAX_LAYERS];
                        parts[0] = Some(Part {
                            graph: window.inputs().graph(),
                            layers: 0..1,
                            segments: 1 << S::PRELUDE,
                            arena: window.inputs().arena().address(),
                            places: prelude,
                        });
                        let segments = segments & !(1 << S::PRELUDE);
                        let count = self.model().experts().layers() as usize;
                        if count > crate::flash::walk::MAX_LAYERS {
                            return Err(modelos_core::gpu::Error::Bounds);
                        }
                        for layer in 0..count as u32 {
                            let frame = window
                                .layer(layer)
                                .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                            let at = 1 + layer as usize + usize::from(layer > 0);
                            parts[at] = Some(Part {
                                graph: frame.graph(),
                                layers: layer..layer + 1,
                                segments,
                                arena: frame
                                    .arena()
                                    .map_err(|_| modelos_core::gpu::Error::Invalid)?
                                    .address(),
                                places: body,
                            });
                        }
                        parts[2] = Some(Part {
                            graph: window.ple(),
                            layers: 1..2,
                            segments: 1 << S::ATTENTION,
                            arena: window.ple_arena().address(),
                            places: head,
                        });
                        parts[count + 2] = Some(Part {
                            graph: window.head(),
                            layers: 0..1,
                            segments: 1 << S::HEAD,
                            arena: window.head_arena().address(),
                            places: head,
                        });
                        compile(&parts)
                    })(),
                }
            } else if let Some(batch) = draft_batch.as_ref() {
                    self.model().compile_graph(
                        &[Part {
                            graph: &batch.graph,
                            layers: 0..1,
                            segments: batch.segments,
                            arena: batch.arena.address(),
                            places: crate::flash::vocabulary::PlanPlaces::new(batch),
                        }],
                        batch.work[0].count,
                        &[],
                        crate::flash::vocabulary::StateBanks::One(bank),
                        None,
                        registry,
                        &mut storage,
                        key,
                        batch.work,
                        batch.work,
                        round.operands,
                        None,
                    )
            } else {
                (|| {
                    let inputs = round
                        .inputs
                        .as_ref()
                        .ok_or(modelos_core::gpu::Error::Invalid)?;
                    // A prompt body is every layer, each its own part; the
                    // prelude rides in layer 0's.
                    let layers = 0..self.model().experts().layers();
                    let mut parts: [Option<Part<'_>>; crate::flash::walk::MAX_LAYERS] =
                        [const { None }; crate::flash::walk::MAX_LAYERS];
                    for layer in layers {
                        *parts
                            .get_mut(layer as usize)
                            .ok_or(modelos_core::gpu::Error::Bounds)? = Some(Part {
                            graph: &c.graph,
                            layers: layer..layer + 1,
                            segments: if layer != 0 {
                                segments & !(1 << S::PRELUDE)
                            } else {
                                segments
                            },
                            arena: c.arena.address(),
                            places: crate::flash::vocabulary::PlanPlaces::new(c),
                        });
                    }
                    self.model().compile_graph(
                        parts.iter().flatten(),
                        round.rows,
                        plans,
                        crate::flash::vocabulary::StateBanks::One(bank),
                        Some(inputs.positions),
                        registry,
                        &mut storage,
                        key,
                        round.batch,
                        round.batch,
                        round.operands,
                        copied,
                    )
                })()
            };
            let compiled = match compiled {
                Ok(p) => p,
                Err(error) => {
                    note(
                        b"ROLE_GRAPH_COMPOSED compile_error serial=",
                        &[
                            (b"", self.serial),
                            (b" layer=", u64::from(round.layer)),
                            (b" segments=", u64::from(segments)),
                            (b" sequence=", u64::from(round.sequence)),
                            (b" cause=", error as u64),
                        ],
                    );
                    self.command_pools[pass] = storage.map_or(ProgramCommands::Full, ProgramCommands::Spare);
                    self.cached_program = None;
                    return Err(Error::Invalid);
                }
            };
            let (compiled, spare) = unsafe { compiled.retain_commands() };
            self.command_pools[pass] = spare.map_or(ProgramCommands::Full, ProgramCommands::Spare);
            self.program = Some(compiled);
        }
        let op = self.program.as_ref().ok_or(Error::State)?.op();
        let prepared = (|| {
            let submission = unsafe {
                self.program
                    .as_ref()
                    .unwrap()
                    .submission(round.operands)
            }
            .inspect_err(|error| {
                note(
                    b"ROLE_GRAPH_COMPOSED submission_error serial=",
                    &[
                        (b"", self.serial),
                        (b" layer=", u64::from(round.layer)),
                        (b" sequence=", u64::from(round.sequence)),
                        (b" code=", *error as u64),
                    ],
                );
            })
            .map_err(|_| Error::Invalid)?;
            self.device
                .as_mut()
                .ok_or(Error::State)?
                .prepare(submission)
        })();
        if let Err(error) = prepared {
            note(
                b"ROLE_GRAPH_COMPOSED prepare_error serial=",
                &[
                    (b"", self.serial),
                    (b" layer=", u64::from(round.layer)),
                    (b" sequence=", u64::from(round.sequence)),
                    (b" code=", error as u64),
                ],
            );
            let program = self.program.take().ok_or(Error::State)?;
            let index = self.cached_program.take().ok_or(Error::State)?;
            self.retained_programs[index].program = Some(program);
            return Err(error);
        }
        let stage = node(nodes, 0, op)?;
        if count != 0 {
            *nodes.get_mut(1).ok_or(Error::Capacity)? = Node {
                device: 2,
                op: Op::Move { plan: unsafe { &*copy_plan } },
                after: 0,
            };
            Ok(RoundStage { nodes: 2, sealed: false })
        } else {
            Ok(stage)
        }
    }
    pub(super) fn continue_prompt(
        &mut self,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let keep_mtp_program = self.native.as_ref().is_some_and(|round| {
            round.banked.is_none()
                && round
                    .native_tail
                    .as_ref()
                    .is_some_and(|tail| match round.phase {
                        Phase::NativeDraft => tail.generated + 1 < tail.drafts,
                        Phase::NativeFront => {
                            let fronts = tail.keep - u32::from(tail.drafts != 0);
                            tail.caught + 1 < fronts
                        }
                        _ => false,
                    })
        });
        if keep_mtp_program {
            // The previous GPU reader completed. MTP rebinds its COPY ports.
            self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
        } else {
            self.reclaim_prompt_program()?;
        }
        let mut r = self.native.take().ok_or(Error::State)?;
        let phase = r.phase;
        let result = (|| {
            match r.phase {
                Phase::NativeRestore => self.native_restored(&mut r, nodes),
                Phase::NativeReset => self.native_reset(&mut r, nodes),
                Phase::NativeSave => self.native_saved(&mut r, nodes),
                Phase::Body if r.banked.is_some() => {
                    r.phase = Phase::NativeCommit;
                    self.prompt_program(&mut r, 1 << S::COMMIT, nodes)
                }
                Phase::Body if r.native_tail.is_some() => self.native_after_head(&mut r, nodes),
                Phase::Body => {
                    r.phase = Phase::BodyComplete;
                    Ok(RoundStage::COMPLETE)
                }
                Phase::NativeCommit if r.banked.is_some() => self.native_batch_front(&mut r, nodes),
                Phase::NativeCommit => self.native_next_mtp(&mut r, nodes),
                Phase::NativeFront if r.banked.is_some() => {
                    r.banked.as_mut().unwrap().front += 1;
                    self.native_batch_front(&mut r, nodes)
                }
                Phase::NativeFront => {
                    r.native_tail.as_mut().ok_or(Error::State)?.caught += 1;
                    self.native_next_mtp(&mut r, nodes)
                }
                Phase::NativeDraft => {
                    let tail = r.native_tail.as_mut().ok_or(Error::State)?;
                    unsafe {
                        tail.frame
                            .as_ref()
                            .ok_or(Error::State)?
                            .collect_output(tail.generated)?;
                    }
                    tail.generated += 1;
                    self.native_next_mtp(&mut r, nodes)
                }
                Phase::BodyComplete | Phase::NativeComplete => Ok(RoundStage::COMPLETE),
                Phase::Prompt => {
                    // The worker's Op completed.
                        // The draft's prompt rows read the last layer's output.
                    r.layer = self.model().experts().layers() - 1;
                    {
                        if !self.model().composed_draft_declared()? {
                            r.phase = Phase::Done;
                            return Ok(RoundStage::COMPLETE);
                        }
                        let window = self.model().live().window_cells(self.model().slot_data)?;
                        let prompt = self.requests[r.request].as_ref().ok_or(Error::State)?.count as u64;
                        let first_needed = if window > 0 {
                            prompt.saturating_sub(window.saturating_add(64))
                        } else { 0 };
                        // Activation owns a full context-sized draft pool for
                        // each bank, so every chunk uses the same E-9 recipe.
                        let options = self.model().prompt().weights().draft_options().ok_or(Error::State)?;
                        let c = self.composition.ok_or(Error::State)?;
                        r.draft = unsafe { c.draft_round(self.model(), r.batch[0], first_needed, options, None) }?;
                        if r.draft.is_none() {
                            r.phase = Phase::Done;
                            return Ok(RoundStage::COMPLETE);
                        }
                        self.prompt_mtp(&mut r, nodes)
                    }
                }
                Phase::Mtp => self.prompt_mtp(&mut r, nodes),
                Phase::Done => Ok(RoundStage::COMPLETE),
            }
        })();
        if let Err(error) = result {
            note(
                b"ROLE_GRAPH_COMPOSED continue_error serial=",
                &[
                    (b"", self.serial),
                    (b" phase=", phase as u64),
                    (b" layer=", u64::from(r.layer)),
                    (b" code=", error as u64),
                ],
            );
        }
        self.native = Some(r);
        result
    }
    pub(super) fn retire_prompt(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let publish = proof.succeeded();
        self.reclaim_prompt_program()?;
        let r = self.native.as_mut().ok_or(Error::State)?;
        unsafe { self.filler.ok_or(Error::State)?.finish_prompt_inputs() }?;
        if r.device_plan {
            let model = self.model.ok_or(Error::State)?;
            let error = ram_view(self.mappings, model.live().roles.plan_err.va, 4)?;
            if unsafe { &*error.cast::<AtomicU32>() }.swap(0, core::sync::atomic::Ordering::AcqRel) != 0 {
                return Err(Error::Engine);
            }
        }
        if publish && r.owned && r.banked.is_some() {
            self.publish_native_batch(out)?;
        } else if publish && r.owned {
            let tokens = if let Some(window) = r.window {
                let keep = r.native_tail.as_ref().ok_or(Error::State)?.keep;
                &window.inputs().tokens()[..keep as usize]
            } else {
                r.inputs.as_ref().ok_or(Error::State)?.tokens
            };
            native_state::publish(
                r,
                self.requests[r.request].as_mut().ok_or(Error::State)?,
                self.native_execution.ok_or(Error::State)?,
                self.model.ok_or(Error::State)?.image().description().vocab,
                out,
            )?;
            if let Some(frame) = self.native_execution {
                frame.history().append(r.bank as u32, tokens);
            }
            if let Some(tail) = r.native_tail.as_ref().filter(|t| !t.known) {
                self.draft_outcome = Some(modelos_core::engine::policy::DraftOutcome {
                    flags: u32::from(tail.lookup.is_some()),
                    rows: r.rows,
                    accepted: tail.keep - 1,
                    matched: tail.lookup.unwrap_or(0) as u32,
                    ms: now_ns().saturating_sub(tail.started) as f64 / 1e6,
                });
                self.alone_windows += 1;
            }
        } else if publish {
            let request = self.requests[r.request].as_mut().ok_or(Error::State)?;
            let end = r.position + r.rows;
            request.bank = Some(r.bank);
            request.frontier = end;
            request.draft_count = 0;
            request.drafts_at = end;
            out[0] = request.prompt[end as usize];
        }
        let r = self.native.as_ref().ok_or(Error::State)?;
        let decode = r.banked.as_ref().map_or_else(
            || r.native_tail.as_ref().is_some_and(|t| !t.known),
            |p| p.groups[..p.count].iter().flatten().any(|g| !g.known),
        );
        self.native = None;
        if let Some(filler) = self.filler {
            unsafe { filler.grow() };
            filler.land_swaps(decode);
        }
        Ok(())
    }
}



#[path = "prompt_body.rs"]
mod prompt_body;

#[path = "window.rs"]
mod window;

#[path = "native_batch.rs"]
pub(super) mod native_batch;
#[path = "native_state.rs"]
mod native_state;
