// SPDX-License-Identifier: MIT
//! Routing-dependent prompt continuation on the owner's existing open Step.
//! Only recording plans live here: every GPU Program uses the OS composer,
//! and sources/CPU Experts use the existing accepted walk Ops.
use super::*;
use crate::flash::{
    arch::segment as S,
    expert::{ExpertBlob, GroupInput, MixedGroup},
    mmq,
    vocabulary::{ExpertOp, GroupPlan, JoinPolicy, MtpRows},
    walk::{
        prompt::{GroupRows, Summary, GROUP},
        PromptCompute, PromptFill, PromptRows, PromptSource,
    },
};
use core::mem::MaybeUninit;
use modelos_core::{memory::state::transfer::MappedRange, model::RoundStage};
const EXPERTS: usize = super::super::walk::MAX_MISSES;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Inputs,
    Prelude,
    Ple,
    Head,
    BodyComplete,
    NativeCommit,
    NativeFront,
    NativeDraft,
    NativeComplete,
    NativeRestore,
    NativeSave,
    ConversationSave,
    Route,
    RoutePlan,
    JoinRows,
    ScanSource,
    ScanStage,
    ScanCompute,
    GroupSource,
    GroupGpu,
    CpuSource,
    CpuCompute,
    Tail,
    Mtp,
    Done,
    NativeReset,
}
/// Resume after exactly the Experts held by a prefetched CPU source.
/// Route tables stay immutable until the same Step's canonical Commit.
fn cpu_source_end(start: usize, experts: &[u32], claimed: usize) -> Result<usize> {
    if claimed == 0 {
        return Err(Error::Invalid);
    }
    let first = experts.partition_point(|&e| (e as usize) < start);
    experts.get(first.checked_add(claimed - 1).ok_or(Error::State)?)
        .map(|&e| e as usize + 1).ok_or(Error::State)
}

#[derive(Clone, Copy)]
struct Transfer {
    ring: usize,
    count: usize,
}
pub(super) struct PromptRound<'a> {
    batch: &'a [Work],
    banked: Option<native_batch::NativeBatch>,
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
    /// Submitted for this layer; only the Step's actual GPU completion grants readiness.
    shared_issued: bool,
    summary: Summary,
    group: usize,
    cpu: usize,
    group_rows: Option<GroupRows>,
    source: Option<PromptSource>,
    fill: Option<PromptFill>,
    ring: usize,
    transfer: Option<Transfer>,
    staged: Option<usize>,
    compute: Option<PromptCompute>,
    sequence: u32,
    scan_first: u32,
    scan_quantized: bool,
    /// The layer's published policy view, set on first use. It borrows the
    /// same fenced table for every group of the layer; `layer` names the
    /// layer it belongs to so a stale view is never used.
    policy: Option<(u32, JoinPolicy<'a>)>,
    /// The next chunk row the MTP phase drafts, the end of the current MTP
    /// Program, and Strata's `first_needed` for this prompt.
    mtp: u32,
    mtp_end: u32,
    first_needed: u64,
    /// Source E-9 batches in the activation's existing charged scratch.
    draft: Option<DraftRound<'a>>,
    conversation_saves: [Option<super::checkpoints::save::ConversationSave<'a>>; MAX_REQUESTS],
    conversation_next: usize,
    after_save: Option<Phase>,
}
fn node(nodes: &mut [Node<'static>], device: usize, op: Op<'static>) -> Result<RoundStage> {
    *nodes.first_mut().ok_or(Error::Capacity)? = Node {
        device,
        op,
        after: &[],
    };
    Ok(RoundStage {
        nodes: 1,
        sealed: false,
    })
}
fn view<'a>(range: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    range.sub(offset, bytes).map_err(|_| Error::Invalid)
}
/// Host reference for the former private split. Production uses the policy
/// writer: first occurrence orders missed Experts; only warm
/// mapped members of the table-selected final PCIe share go to the GPU.
#[cfg(test)]
fn cpu_assignment(
    ids: &[i32],
    on_cpu: &mut [bool],
    pcie: u32,
    room: usize,
    mut resident: impl FnMut(u32) -> Result<bool>,
    mut warm: impl FnMut(u32) -> bool,
) -> Result<()> {
    if on_cpu.len() > EXPERTS || pcie > 256 {
        return Err(Error::Invalid);
    }
    let mut seen = [false; EXPERTS];
    let mut misses = [0u32; EXPERTS];
    let mut count = 0;
    on_cpu.fill(false);
    for &id in ids {
        let e = usize::try_from(id).map_err(|_| Error::Invalid)?;
        if e >= on_cpu.len() {
            return Err(Error::Invalid);
        }
        if seen[e] {
            continue;
        }
        seen[e] = true;
        if !resident(e as u32)? {
            misses[count] = e as u32;
            count += 1;
            on_cpu[e] = true;
        }
    }
    let share = count * pcie as usize >> 8;
    let mut chosen = 0;
    for &expert in &misses[count - share..count] {
        if chosen == room {
            break;
        }
        if warm(expert) {
            on_cpu[expert as usize] = false;
            chosen += 1;
        }
    }
    Ok(())
}
/// The route worker reuses the existing charged E-9 metadata scratch.
/// Main-layer routes finish before E-9 constructs its graph there. No worker
/// borrows the movable PromptRound or the Runtime's device owner.
struct RoutePlan<'a> {
    composition: &'a Composition<'a>,
    native_ids: Option<*const i32>,
    writer: JoinWriter,
    resident: [bool; EXPERTS],
    probe: [bool; EXPERTS],
    pcie: u32,
    room: usize,
    layer: u32,
    rows: u32,
    serial: u64,
    policy: Option<JoinPolicy<'a>>,
    summary: Summary,
    on_cpu: [bool; EXPERTS],
    // Probe groups and the CPU tail partition this one actual source list.
    source_ids: [u32; EXPERTS],
    group_ends: [usize; 1 + EXPERTS.div_ceil(GROUP)],
    gpu_sources: usize,
    source_count: usize,
    // Probe groups or physical Scan intervals, including empty intervals.
    groups: [Option<GroupRows>; EXPERTS.div_ceil(GROUP)],
}
impl Composition<'_> {
    /// Execute the route kernel on the original accepted CPU queue.
    /// # Safety
    /// `args` names an initialized RoutePlan in this Step's charged scratch.
    /// Its route producer fenced, all previous table readers drained, and
    /// scratch/model aliases remain exclusive and pinned until CPU completion.
    pub(crate) unsafe fn run_prompt_route(
        args: u64,
        rows: modelos_core::resources::Rows,
    ) -> Result<()> {
        use modelos_core::model::join::{Strategy, Target};
        let task = &mut *(args as *mut RoutePlan<'_>);
        if rows.first != 0 || rows.count != task.rows {
            return Err(Error::Invalid);
        }
        let c = task.composition;
        let g = c.layout();
        if let Some(ids) = task.native_ids {
            let ids = core::slice::from_raw_parts(ids, task.rows as usize * g.top_k as usize);
            c.import_routes(task.rows, ids)?;
        }
        let resident = &task.resident;
        let probe = &task.probe;
        let writer = task.writer;
        let policy = unsafe {
            c.publish_join(task.layer, task.rows, task.serial, |ids, out| {
                let result = writer(
                    ids,
                    &resident[..g.experts as usize],
                    &probe[..g.experts as usize],
                    task.pcie,
                    task.room,
                    out,
                );
                if let Err(error) = result {
                    note(
                        b"ROLE_GRAPH_COMPOSED join_error layer=",
                        &[
                            (b"", u64::from(task.layer)),
                            (b" code=", error as u64),
                            (b" first_id=", ids.first().copied().unwrap_or(-1) as u64),
                            (b" last_id=", ids.last().copied().unwrap_or(-1) as u64),
                        ],
                    );
                }
                result
            })
        }?;
        task.policy = Some(policy);
        match policy.table.strategy {
            Strategy::Resident => return Ok(()),
            Strategy::Probe | Strategy::Scan => {}
        }
        let (ids, mut tables) = unsafe { c.routing(task.rows, g.top_k, g.experts) }?;
        policy
            .table
            .cpu_mask(ids, &mut task.on_cpu[..g.experts as usize])?;
        task.summary = tables.build(ids, g.top_k, &task.on_cpu[..g.experts as usize])?;
        if policy.table.strategy == Strategy::Scan {
            if task.summary.cpu_rows != 0 {
                return Err(Error::State);
            }
            for &e in &tables.order[..task.summary.experts] {
                if policy.table.target(e)? != Target::Probe {
                    return Err(Error::State);
                }
            }
            for first in (0..g.experts).step_by(GROUP) {
                let count = (g.experts - first).min(GROUP as u32);
                task.groups[first as usize / GROUP] =
                    tables.scan_group(task.summary, first, count)?;
            }
        } else {
            let mut used = 0;
            for group in 0..task.summary.groups() {
                let rows = task.summary.group(&tables, group)?;
                task.groups[group] = Some(rows);
                for &expert in &tables.order[rows.first..rows.first + rows.experts] {
                    match policy.table.target(expert)? {
                        Target::Probe => {
                            task.source_ids[used] = expert;
                            used += 1;
                        }
                        Target::Resident => {}
                        Target::Cpu => return Err(Error::State),
                    }
                }
                task.group_ends[group + 1] = used;
            }
            task.gpu_sources = used;
            for expert in 0..g.experts as usize {
                if task.on_cpu[expert] && tables.counts[expert] != 0 {
                    task.source_ids[used] = expert as u32;
                    used += 1;
                }
            }
            task.source_count = used;
        }
        Ok(())
    }
}

impl<'a> FlashSlot<'a> {
    /// Compose initial or resumed prompt prefixes with known next tokens.
    /// A window supplies the final input's sampling.
    pub(super) fn composed_prefix(&self, batch: &[Work]) -> Result<bool> {
        self.composed_for(batch, self.planned)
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
            .composed_for(&[work], modelos_core::engine::policy::StepRound::Prefill)
            .unwrap_or(false)
        {
            self.composition.unwrap().layout().rows
        } else {
            0
        }
    }
    fn composed_for(
        &self,
        batch: &[Work],
        round: modelos_core::engine::policy::StepRound,
    ) -> Result<bool> {
        if self.native.is_some()
            || self.round.is_some()
            || batch.len() != 1
            || self.requests.iter().flatten().count() != 1
            || round != modelos_core::engine::policy::StepRound::Prefill
            || self.composition.is_none()
            || self.resident.is_none()
            || self.cpu.is_none()
        {
            return Ok(false);
        }
        let Some(filler) = self.filler else {
            return Ok(false);
        };
        if self.model().image().graphs.count() != 0 && !self.model().composed_draft_declared()? {
            return Ok(false);
        }
        // Captured fallbacks keep their original group-sized pool. A native
        // Resident source is held by the normal Join/Source owner and needs
        // no RAM-tier slot. Misses still acquire their actual source there.
        if self.model().image().graphs.count() != 0
            && (filler.state().slots < GROUP as u32 || !filler.ready())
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
            && r.packet_cursor == 0
            && work.position == r.frontier
            && work.count != 0
            && work.count <= self.composition.unwrap().layout().rows
            && (r.frontier as usize)
                .checked_add(work.count as usize)
                .is_some_and(|end| end < r.count))
    }
    pub(super) fn prepare_prompt(
        &mut self,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if nodes.is_empty()
            || self.program.is_some()
            || self.native.is_some()
            || self.round.is_some()
            || self.restore_needed.is_some()
        {
            return Err(Error::State);
        }
        let work = *batch.first().ok_or(Error::Invalid)?;
        let request = self.slot(work)?;
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        let reset = r.bank.is_none();
        let bank = r.bank.unwrap_or(0);
        if reset && r.frontier != 0 {
            return Err(Error::State);
        }
        let owned = self.native_execution.is_some_and(|frame| {
            reset
                || frame
                    .saved_for(bank as u32)
                    .map(|s| s.version)
                    .or_else(|| frame.version(bank as u32))
                    .is_some_and(|v| v.position == u64::from(work.position))
        });
        if !owned {
            self.native_untracked()?;
        }
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        if !self
            .model()
            .prompt_bank_supported(self.state_bank(bank).ok_or(Error::State)?)?
        {
            return Err(Error::Invalid);
        }
        self.state_bank(bank).ok_or(Error::State)?;
        let end = work
            .position
            .checked_add(work.count)
            .ok_or(Error::Capacity)? as usize;
        if work.position != r.frontier || end >= r.count {
            return Err(Error::Invalid);
        }
        let c = self.composition.ok_or(Error::State)?;
        let operands = unsafe {
            c.retain_mappings(
                self.mappings,
                self.pool_mappings.map_or(&[], |maps| maps.get()),
            )
        }?;
        let inputs = unsafe {
            c.prompt_inputs(
                self.model(),
                &r.prompt[..r.count],
                work.position,
                work.count,
            )
        }?;
        if owned {
            self.conversation_writing(request, bank, work.position)?;
        }
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let copied = if reset && !owned {
            self.round_copies(None, &[0], &mut copies)?
        } else {
            0
        };
        let filler = self.filler.ok_or(Error::State)?;
        filler.open_round(false, false);
        let source = unsafe {
            filler.prepare_prompt_inputs(self.model(), inputs.ple_rows, inputs.ple_output)
        }?;
        self.native = Some(PromptRound {
            batch,
            banked: None,
            operands,
            request,
            bank,
            rows: work.count,
            position: work.position,
            inputs: Some(inputs),
            window: None,
            native_tail: None,
            owned,
            reset,
            copies,
            copied,
            reset_at: 0,
            phase: Phase::Inputs,
            layer: 0,
            shared_issued: false,
            summary: Summary {
                experts: 0,
                gpu_rows: 0,
                cpu_rows: 0,
            },
            group: 0,
            cpu: 0,
            group_rows: None,
            source: Some(source),
            fill: None,
            ring: 0,
            transfer: None,
            staged: None,
            compute: None,
            sequence: 0,
            scan_first: 0,
            scan_quantized: false,
            mtp: 0,
            mtp_end: 0,
            first_needed: 0,
            draft: None,
            conversation_saves: [const { None }; MAX_REQUESTS],
            conversation_next: 0,
            after_save: None,
            policy: None,
        });
        self.serial = serial;
        note(
            b"ROLE_GRAPH_COMPOSED prepared serial=",
            &[
                (b"", serial),
                (b" position=", u64::from(work.position)),
                (b" rows=", u64::from(work.count)),
            ],
        );
        node(nodes, 1, source.op())?;
        Ok(1)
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
                return self.prompt_program(r, 1 << S::MTP, &[], nodes);
            }
            r.phase = Phase::Done;
            return Ok(RoundStage::COMPLETE);
        }
        if r.mtp >= r.rows {
            r.phase = Phase::Done;
            return Ok(RoundStage::COMPLETE);
        }
        let width = self.model().mtp_group_rows().max(1);
        let span = (MTP_ROWS / width).max(1) * width;
        r.mtp_end = r.mtp.saturating_add(span).min(r.rows);
        r.phase = Phase::Mtp;
        let stage = self.prompt_program(r, 1 << S::MTP, &[], nodes)?;
        r.mtp = r.mtp_end;
        Ok(stage)
    }
    /// Called only after the actual GPU prefix fenced (or whole Step drained).
    pub(in crate::flash::runtime) fn reclaim_prompt_program(&mut self) -> Result<()> {
        if self.program.is_some() {
            self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
            let pass = self.native.as_ref().and_then(|round| {
                self.native_execution?.layout().mtp?;
                match round.phase {
                    Phase::NativeFront => Some(0),
                    Phase::NativeDraft => Some(1),
                    _ => None,
                }
            });
            let program = self.program.take().unwrap();
            if let Some(pass) = pass {
                self.mtp_programs[pass] = Some(program);
            } else {
                self.storage = Some(program.into_storage());
            }
        }
        Ok(())
    }
    fn prompt_program(
        &mut self,
        round: &mut PromptRound<'a>,
        segments: u32,
        plans: &[GroupPlan<'_, 'a, 'a>],
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        round.sequence = round.sequence.checked_add(1).ok_or(Error::Capacity)?;
        let pass = self.native_execution.and_then(|frame| {
            frame.layout().mtp?;
            match round.phase {
                Phase::NativeFront => Some(0),
                Phase::NativeDraft => Some(1),
                _ => None,
            }
        });
        if self.program.is_none() {
            if let Some(pass) = pass {
                let bank = self.state_bank(round.bank).ok_or(Error::State)?;
                let initialize = self
                    .storage
                    .as_ref()
                    .ok_or(Error::State)?
                    .initialize_context;
                if let Some(program) = self.mtp_programs[pass].take() {
                    if program.bank.is_some_and(|bound| core::ptr::eq(bound, bank))
                        && program.storage.initialize_context == initialize
                    {
                        self.program = Some(program);
                    } else {
                        self.mtp_storage[pass] = Some(program.into_storage());
                    }
                }
            }
        }
        if self.program.is_some() {
            if self.device.as_ref().ok_or(Error::State)?.in_flight() != 0 {
                return Err(Error::State);
            }
            if round.window.is_some() && matches!(round.phase, Phase::GroupGpu | Phase::ScanCompute) {
                // Native membership and Scan intervals change fixed table
                // data only, including short groups. Both ring halves and
                // resident backing remain the same declared operands.
                if segments != 1 << S::GROUPS {
                    return Err(Error::State);
                }
            } else {
                let tail = round.native_tail.as_ref().ok_or(Error::State)?;
                let input = tail.input.ok_or(Error::State)?;
                if !matches!(round.phase, Phase::NativeFront | Phase::NativeDraft) {
                    return Err(Error::State);
                }
                unsafe {
                    self.program
                        .as_mut()
                        .unwrap()
                        .rebind_mtp_inputs(input.token, input.residual)
                }
                .map_err(|_| Error::Invalid)?;
            }
        } else {
            let c = self.composition.ok_or(Error::State)?;
            let key = Key {
                program: self.serial.max(1),
                segment: round.sequence,
                bindings: self.activation_id,
            };
            let bank = self.state_bank(round.bank).ok_or(Error::State)?;
            let registry = self.registry.ok_or(Error::State)?;
            let mut storage = if let Some(pass) = pass {
                match self.mtp_storage[pass].take() {
                    Some(mut storage) => {
                        storage.initialize_context = self
                            .storage
                            .as_ref()
                            .ok_or(Error::State)?
                            .initialize_context;
                        storage
                    }
                    None => unsafe {
                        self.native_execution
                            .ok_or(Error::State)?
                            .mtp_storage(pass, self.storage.as_ref().ok_or(Error::State)?)
                    }?,
                }
            } else {
                self.storage.take().ok_or(Error::State)?
            };
            let keep = Keep::snapshot(&mut storage);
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
                        storage,
                        key,
                        round.batch,
                        if pass.is_some() {
                            self.mappings
                        } else {
                            round.operands
                        },
                        round.phase == Phase::NativeDraft,
                    )
                })()
            } else if let Some(window) = round.window {
                let first_bank = self.state_bank(round.bank).ok_or(Error::State)?;
                let mut group_table = [crate::flash::vocabulary::BankGroup {
                    bank: first_bank,
                    first: 0,
                    rows: 0,
                }; MAX_REQUESTS];
                let groups = if let Some(plan) = round.banked.as_ref() {
                    for (slot, group) in group_table
                        .iter_mut()
                        .zip(plan.groups[..plan.count].iter().flatten())
                    {
                        *slot = crate::flash::vocabulary::BankGroup {
                            bank: self.state_bank(group.bank).ok_or(Error::State)?,
                            first: group.first,
                            rows: group.rows,
                        };
                    }
                    Some(
                        crate::flash::vocabulary::BankGroups::new(
                            &group_table[..plan.count],
                            round.rows,
                        )
                        .map_err(|_| Error::Invalid)?,
                    )
                } else {
                    None
                };
                let compile =
                    |graph, layers, arena, places: &dyn modelos_core::model::graph::Places| {
                        if let Some(groups) = groups {
                            let groups = if round.phase == Phase::NativeCommit {
                                groups.for_commit(window.layout().capacity)?
                            } else {
                                groups
                            };
                            return self.model().compile_graph(
                                graph,
                                layers,
                                segments,
                                round.rows,
                                arena,
                                places,
                                plans,
                                &[],
                                crate::flash::vocabulary::StateBanks::Groups(groups),
                                None,
                                registry,
                                storage,
                                key,
                                round.batch,
                                round.batch,
                                round.operands,
                                if segments & (1 << S::PRELUDE) != 0
                                    || matches!(
                                        round.phase,
                                        Phase::NativeSave
                                            | Phase::NativeReset
                                            | Phase::NativeRestore
                                            | Phase::ConversationSave
                                    )
                                {
                                    &round.copies[..round.copied]
                                } else {
                                    &[]
                                },
                                MtpRows::all(round.rows),
                            );
                        }
                        self.model().compile_graph(
                            graph,
                            layers,
                            segments,
                            round.rows,
                            arena,
                            places,
                            plans,
                            &[],
                            crate::flash::vocabulary::StateBanks::One(bank),
                            None,
                            registry,
                            storage,
                            key,
                            round.batch,
                            round.batch,
                            round.operands,
                            if segments & (1 << S::PRELUDE) != 0
                                || matches!(
                                    round.phase,
                                    Phase::NativeSave
                                        | Phase::NativeRestore
                                        | Phase::ConversationSave
                                        | Phase::NativeReset
                                )
                            {
                                &round.copies[..round.copied]
                            } else {
                                &[]
                            },
                            MtpRows::all(round.rows),
                        )
                    };
                match round.phase {
                    Phase::NativeSave
                    | Phase::NativeRestore
                    | Phase::ConversationSave
                    | Phase::NativeReset => compile(
                        window.inputs().graph(),
                        0..1,
                        window.inputs().arena().address(),
                        &window.inputs().places(c),
                    ),
                    Phase::Prelude => compile(
                        window.inputs().graph(),
                        0..1,
                        window.inputs().arena().address(),
                        &window.inputs().places(c),
                    ),
                    Phase::Ple => compile(
                        window.ple(),
                        1..2,
                        window.ple_arena().address(),
                        &window.head_places(c),
                    ),
                    Phase::NativeCommit => (|| {
                        if let (Some(plan), Some(groups)) = (round.banked.as_ref(), groups) {
                            let mut keeps = [0; MAX_REQUESTS];
                            for (n, g) in plan.groups[..plan.count].iter().flatten().enumerate() {
                                keeps[n] = g.rows;
                            }
                            let (places, _) = unsafe {
                                window.prepare_banked_commit(groups, &keeps[..plan.count], c)
                            }
                            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                            return compile(
                                window.commit(),
                                0..self.model().experts().layers(),
                                window.inputs().arena().address(),
                                &places,
                            );
                        }
                        let keep = round
                            .native_tail
                            .as_ref()
                            .ok_or(modelos_core::gpu::Error::Invalid)?
                            .keep;
                        let places = unsafe { window.prepare_commit(keep, c) }
                            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                        compile(
                            window.commit(),
                            0..self.model().experts().layers(),
                            window.inputs().arena().address(),
                            &places,
                        )
                    })(),
                    Phase::Head => compile(
                        window.head(),
                        0..1,
                        window.head_arena().address(),
                        &window.head_places(c),
                    ),
                    _ => (|| {
                        let layer = window
                            .layer(round.layer)
                            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                        let places = window
                            .places(round.layer, c)
                            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                        compile(
                            layer.graph(),
                            round.layer..round.layer + 1,
                            layer
                                .arena()
                                .map_err(|_| modelos_core::gpu::Error::Invalid)?
                                .address(),
                            &places,
                        )
                    })(),
                }
            } else if let Some(draft) = round
                .draft
                .as_ref()
                .filter(|_| round.phase != Phase::ConversationSave)
            {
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
                // Planning and recording share the same failure cleanup: Keep
                // below restores the sole retained recording allocation.
                (|| {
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
                    self.model().compile_graph(
                        &batch.graph,
                        0..1,
                        batch.segments,
                        batch.work[0].count,
                        batch.arena.address(),
                        &batch,
                        &[],
                        &[],
                        crate::flash::vocabulary::StateBanks::One(bank),
                        None,
                        registry,
                        storage,
                        key,
                        batch.work,
                        batch.work,
                        round.operands,
                        &[],
                        crate::flash::vocabulary::MtpRows::all(batch.work[0].count),
                    )
                })()
            } else {
                (|| {
                    let inputs = round
                        .inputs
                        .as_ref()
                        .ok_or(modelos_core::gpu::Error::Invalid)?;
                    self.model().compile_graph(
                        &c.graph,
                        round.layer..round.layer + 1,
                        segments,
                        round.rows,
                        c.arena.address(),
                        c,
                        plans,
                        inputs.tokens,
                        crate::flash::vocabulary::StateBanks::One(bank),
                        Some(inputs.positions),
                        registry,
                        storage,
                        key,
                        round.batch,
                        round.batch,
                        round.operands,
                        if segments & (1 << S::PRELUDE) != 0
                            || matches!(
                                round.phase,
                                Phase::NativeSave
                                    | Phase::NativeRestore
                                    | Phase::ConversationSave
                                    | Phase::NativeReset
                            )
                        {
                            &round.copies[..round.copied]
                        } else {
                            &[]
                        },
                        MtpRows {
                            first: round.mtp,
                            end: round.mtp_end,
                            first_needed: round.first_needed,
                        },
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
                    if let Some(pass) = pass {
                        self.mtp_storage[pass] = Some(unsafe { keep.restore() });
                    } else {
                        self.storage = Some(unsafe { keep.restore() });
                    }
                    return Err(Error::Invalid);
                }
            };
            self.program = Some(compiled);
        }
        let op = self.program.as_ref().ok_or(Error::State)?.op();
        let prepared = (|| {
            let submission = unsafe {
                self.program
                    .as_ref()
                    .unwrap()
                    .owner_submission(round.operands)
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
            if let Some(pass) = pass {
                self.mtp_programs[pass] = Some(program);
            } else {
                self.storage = Some(program.into_storage());
            }
            return Err(error);
        }
        node(nodes, 0, op)
    }
    /// The layer's published policy view. `publish_join` fenced it for this
    /// layer, so every group in the layer records the same table; a new layer
    /// takes a fresh view in `prompt_plan` (and `Tail` drops the old one).
    fn layer_policy(&self, round: &PromptRound<'a>) -> Result<JoinPolicy<'a>> {
        match round.policy {
            Some((layer, policy)) if layer == round.layer => Ok(policy),
            _ => Err(Error::State),
        }
    }
    fn prompt_plan(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let model = self.model();
        let c = self.composition.ok_or(Error::State)?;
        let g = c.layout();
        if g.experts as usize > EXPERTS || round.draft.is_some() {
            return Err(Error::Capacity);
        }
        let cache = self.resident.as_ref().ok_or(Error::State)?;
        let filler = self.filler.ok_or(Error::State)?;
        let mut resident = [false; EXPERTS];
        let mut probe = [false; EXPERTS];
        for e in 0..g.experts as usize {
            resident[e] = cache.slot(round.layer, e as u32)?.is_some();
            probe[e] = filler.prompt_gpu_source(round.layer, e as u32, round.operands);
        }
        let scratch = c.host(HostBuffer::MtpBatch)?;
        let pointer = unsafe { c.host_pointer(HostBuffer::MtpBatch).cast::<RoutePlan<'a>>() };
        if scratch.bytes() < core::mem::size_of::<RoutePlan<'a>>() as u64
            || pointer.align_offset(core::mem::align_of::<RoutePlan<'a>>()) != 0
        {
            return Err(Error::Capacity);
        }
        let native_ids = if let Some(window) = round.window {
            Some(unsafe {
                window.layer(round.layer)?.host_pointer(NativeHost::RouteIds).cast::<i32>() as *const i32
            })
        } else {
            None
        };
        // The previous GPU Op fenced. This CPU Op is the sole writer until
        // collected; E-9 does not initialize this same scratch until Tail.
        unsafe {
            pointer.write(RoutePlan {
                composition: c,
                native_ids,
                writer: self.join_writer,
                resident,
                probe,
                pcie: filler.prompt_pcie(),
                room: (model.live().plan.staging_cap as usize).min(64),
                layer: round.layer,
                rows: round.rows,
                serial: self.serial,
                policy: None,
                summary: round.summary,
                on_cpu: [false; EXPERTS],
                source_ids: [0; EXPERTS],
                group_ends: [0; 1 + EXPERTS.div_ceil(GROUP)],
                gpu_sources: 0,
                source_count: 0,
                groups: [None; EXPERTS.div_ceil(GROUP)],
            });
        }
        round.phase = Phase::RoutePlan;
        node(
            nodes,
            1,
            Op::Cpu {
                kernel: super::super::walk::PROMPT_ROUTE,
                args: pointer as u64,
                rows: modelos_core::resources::Rows { first: 0, count: round.rows },
                producer: modelos_core::step::Producer::NONE,
                release: modelos_core::step::Release::NONE,
            },
        )
    }
    fn prompt_next(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let model = self.model();
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let filler = self.filler.ok_or(Error::State)?;
        if round.group < round.summary.groups() {
            let c = self.composition.ok_or(Error::State)?;
            let rows = match self.layer_policy(round)?.table.strategy {
                modelos_core::model::join::Strategy::Resident => {
                    // JOIN_ROWS produces this order on the GPU after the route
                    // worker. Probe/Scan metadata already came from that worker.
                    let (_, tables) = unsafe { c.routing(round.rows, g.top_k, g.experts) }?;
                    round.summary.group(&tables, round.group)?
                }
                modelos_core::model::join::Strategy::Probe => {
                    self.route_sources(round)?.groups[round.group].ok_or(Error::State)?
                }
                modelos_core::model::join::Strategy::Scan => return Err(Error::State),
            };
            round.group_rows = Some(rows);
            let missing = self.group_sources(round, round.group)?.len();
            if round.staged.is_some() {
                return self.native_group_after_stage(round, nodes);
            }
            if round.window.is_none()
                && round.group == 0
                && round.summary.experts != 0
                && round.summary.cpu_rows == 0
                && self.route_sources(round)?.gpu_sources == 0
            {
                return self.prompt_gpu_layer(round, nodes);
            }
            // No empty source Op or pool claim for a resident-only interval.
            // Keep the original shared Expert, even without a source peer.
            if missing == 0
                && (round.window.is_some() || self.route_sources(round)?.gpu_sources == 0)
            {
                if round.window.is_some() && !round.shared_issued {
                    round.phase = Phase::GroupSource;
                    let stage = self.prompt_program(round, 1 << S::SHARED, &[], nodes)?;
                    round.shared_issued = true;
                    return Ok(stage);
                }
                return self.native_group_after_stage(round, nodes);
            }
            // A resident layer's fill is claimed once, at its first group;
            // every later group names its own Experts in that same fill.
            if round.window.is_none() && round.fill.is_some() {
                if missing == 0 {
                    return self.native_group_after_stage(round, nodes);
                }
                if round.source.is_some() {
                    return Err(Error::State);
                }
                round.phase = Phase::GroupSource;
                return self.prepare_transfer(round, round.ring, missing, true, nodes);
            }
            if let Some(source) = round.source {
                round.fill = Some(unsafe { filler.claim_prompt_source(source) }?);
                round.source = None;
                return self.native_group_after_stage(round, nodes);
            }
            // A streaming layer prefetches its next group while the current
            // one computes (`next_native_source`); its fill stays per group.
            // A resident layer has nothing to overlap, so one request covers
            // every miss of the layer on as many reader lanes as exist.
            let source = if round.group == 0 && round.window.is_none() {
                let plan = self.route_sources(round)?;
                unsafe {
                    filler.prepare_prompt_source(
                        model,
                        round.layer,
                        &plan.source_ids[..plan.gpu_sources],
                        round.rows,
                    )
                }?
            } else if round.group == 0 {
                unsafe {
                    filler.prepare_prompt_source(
                        model,
                        round.layer,
                        self.group_sources(round, round.group)?,
                        round.rows,
                    )
                }?
            } else {
                round.source.ok_or(Error::State)?
            };
            round.source = Some(source);
            round.phase = Phase::GroupSource;
            return self.prompt_source(round, source, nodes);
        }
        // The layer's whole CPU share is one request, as the walk's step
        // makes one: its blobs go out together on every lane of the weight
        // reader, and one CPU Op computes them all. A share the last GPU
        // group already prefetched (`next_native_source`) is that request.
        if round.cpu < g.experts as usize {
            if let Some(source) = round.source {
                let fill = unsafe { filler.claim_prompt_source(source) }?;
                round.cpu = cpu_source_end(round.cpu, self.cpu_sources(round)?, fill.count())?;
                round.fill = Some(fill);
                round.source = None;
                return self.prompt_cpu_compute(round, nodes);
            }
            let share = self.cpu_share(round)?;
            round.cpu = share.last().map_or(g.experts as usize, |&e| e as usize + 1);
            if !share.is_empty() {
                let source = unsafe {
                    filler.prepare_prompt_source(model, round.layer, share, round.rows)
                }?;
                round.source = Some(source);
                round.phase = Phase::CpuSource;
                return self.prompt_source(round, source, nodes);
            }
        }
        self.prompt_tail(round, nodes)
    }
    /// The accepted route writer owns these immutable source lists until Tail
    /// constructs E-9 in the same scratch. No per-group owner regrouping.
    fn route_sources(&self, round: &PromptRound<'a>) -> Result<&'a RoutePlan<'a>> {
        let c = self.composition.ok_or(Error::State)?;
        let plan = unsafe { &*c.host_pointer(HostBuffer::MtpBatch).cast::<RoutePlan<'a>>() };
        if plan.layer != round.layer || plan.serial != self.serial || round.policy.is_none() {
            return Err(Error::Stale);
        }
        Ok(plan)
    }
    fn group_sources(&self, round: &PromptRound<'a>, group: usize) -> Result<&'a [u32]> {
        let plan = self.route_sources(round)?;
        if self.layer_policy(round)?.table.strategy == modelos_core::model::join::Strategy::Resident {
            return Ok(&[]);
        }
        let ends = plan.group_ends.get(group..group + 2).ok_or(Error::Invalid)?;
        Ok(&plan.source_ids[ends[0]..ends[1]])
    }
    fn cpu_sources(&self, round: &PromptRound<'a>) -> Result<&'a [u32]> {
        let plan = self.route_sources(round)?;
        Ok(&plan.source_ids[plan.gpu_sources..plan.source_count])
    }
    /// Apply C6's actual pool prefix to the worker's ordered CPU tail. The
    /// admitted prefix can be one Expert; unrouted IDs never enter this list.
    pub(super) fn cpu_share(&self, round: &PromptRound<'a>) -> Result<&'a [u32]> {
        let sources = self.cpu_sources(round)?;
        let first = sources.partition_point(|&e| (e as usize) < round.cpu);
        let sources = &sources[first..];
        if sources.is_empty() {
            return Ok(sources);
        }
        let limit = self.filler.ok_or(Error::State)?
            .prompt_source_prefix(round.layer, sources)?;
        if limit == 0 {
            return Err(Error::Capacity);
        }
        Ok(&sources[..limit])
    }
    fn prompt_cpu_compute(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let c = self.composition.ok_or(Error::State)?;
        let task = unsafe {
            self.filler.ok_or(Error::State)?.prepare_prompt_compute(
                self.model(),
                round.fill.ok_or(Error::State)?,
                if let Some(window) = round.window {
                    window.layer(round.layer)?.cpu_rows()
                } else {
                    PromptRows {
                        ids: c.host_pointer(HostBuffer::RouteIds).cast(),
                        slots: c.host_pointer(HostBuffer::Slots).cast(),
                        input: c.host_pointer(HostBuffer::Input).cast(),
                        output: c.host_pointer(HostBuffer::Routed).cast(),
                        rows: round.rows,
                    }
                },
            )
        }?;
        round.compute = Some(task);
        round.phase = Phase::CpuCompute;
        node(nodes, 1, task.op())
    }
    fn prompt_route(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        round.phase = Phase::Route;
        round.shared_issued = round.window.is_none();
        let segments = (1 << S::ATTENTION)
            | (1 << S::ROUTE)
            | (1 << S::INPUT)
            | if round.shared_issued {
                1 << S::SHARED
            } else {
                0
            };
        self.prompt_program(round, segments, &[], nodes)
    }
    fn prompt_source(
        &mut self,
        round: &mut PromptRound<'a>,
        source: PromptSource,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if round.window.is_none() || round.shared_issued {
            return node(nodes, 1, source.op());
        }
        // Strata publishes the route before its shared Expert. Filling weights
        // writes only RAM pool slots; shared work and the Expert quantizer read
        // the held native layer arena. Both must fence before Expert compute.
        node(nodes.get_mut(1..).ok_or(Error::Capacity)?, 1, source.op())?;
        let mut stage = self.prompt_program(round, 1 << S::SHARED, &[], nodes)?;
        round.shared_issued = true;
        stage.nodes = 2;
        Ok(stage)
    }
    fn prompt_tail(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let policy = self.layer_policy(round)?;
        let c = self.composition.ok_or(Error::State)?;
        round.phase = Phase::Tail;
        let plan = GroupPlan {
            layer: round.layer,
            table: c.host(HostBuffer::Bounds)?,
            routed: if let Some(window) = round.window {
                window.layer(round.layer)?.host(NativeHost::Routed)?
            } else {
                c.host(HostBuffer::Routed)?
            },
            slots: c.host(HostBuffer::Slots)?,
            ops: &[],
            exchange: None,
            join: Some(policy),
        };
        let segments = (1 << S::EXPERTS)
            | if round.window.is_some() && !round.shared_issued {
                1 << S::SHARED
            } else {
                0
            };
        let stage = self.prompt_program(round, segments, &[plan], nodes)?;
        round.shared_issued = true;
        Ok(stage)
    }
    /// A layer whose every group is resident needs no RAM fill and no ring:
    /// its groups differ only in their own weight interval and row range, so
    /// they lower into one Program (`docs/design.md` §5 R3, resident first).
    fn prompt_gpu_layer(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        const GROUPS_MAX: usize = EXPERTS / GROUP;
        let model = self.model();
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let groups = round.summary.groups();
        if groups == 0 || groups > GROUPS_MAX {
            return Err(Error::Invalid);
        }
        let policy = self.layer_policy(round)?;
        let c = self.composition.ok_or(Error::State)?;
        let gate_up = c.device(DeviceBuffer::GateUpWeights)?;
        let down = c.device(DeviceBuffer::DownWeights)?;
        let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; 1 + 3 * GROUPS_MAX] =
            [const { MaybeUninit::uninit() }; 1 + 3 * GROUPS_MAX];
        let mut inputs: [[MaybeUninit<GroupInput<'_, 'a, 'a>>; GROUP]; GROUPS_MAX] =
            unsafe { MaybeUninit::uninit().assume_init() };
        let mut blobs: [[MaybeUninit<ExpertBlob<'a, 'a>>; GROUP]; GROUPS_MAX] =
            unsafe { MaybeUninit::uninit().assume_init() };
        ops[0].write(ExpertOp::Quantize(c.expert_input(round.layer, round.rows)?));
        let mut used = 1;
        for group in 0..groups {
            let rows;
            {
                let (_, tables) = unsafe { c.routing(round.rows, g.top_k, g.experts) }?;
                rows = match policy.table.strategy {
                    modelos_core::model::join::Strategy::Resident => round.summary.group(&tables, group)?,
                    modelos_core::model::join::Strategy::Probe => {
                        self.route_sources(round)?.groups[group].ok_or(Error::State)?
                    }
                    modelos_core::model::join::Strategy::Scan => return Err(Error::State),
                };
                for (i, &expert) in tables.order[rows.first..rows.first + rows.experts]
                    .iter().enumerate()
                {
                    if policy.table.target(expert)? != modelos_core::model::join::Target::Resident {
                        return Err(Error::State);
                    }
                    let blob = unsafe {
                        self.resident.as_ref().ok_or(Error::State)?.blob(round.layer, expert)
                    }?.ok_or(Error::State)?;
                    blobs[group][i].write(blob);
                    inputs[group][i].write(GroupInput::Resident(unsafe { &*blobs[group][i].as_ptr() }));
                }
            }
            let b = c.expert_group(model, round.layer, round.rows, rows)?;
            let group_inputs = unsafe {
                core::slice::from_raw_parts(
                    inputs[group].as_ptr().cast::<GroupInput<'_, 'a, 'a>>(),
                    rows.experts,
                )
            };
            for (phase, product) in [(mmq::Phase::GateUp, b.gate_up), (mmq::Phase::Down, b.down)] {
                ops[used].write(ExpertOp::Mixed(MixedGroup {
                    layer: round.layer,
                    phase,
                    inputs: group_inputs,
                    gate_up,
                    down,
                    product,
                }));
                used += 1;
                if phase == mmq::Phase::GateUp {
                    ops[used].write(ExpertOp::Hidden(b.hidden));
                    used += 1;
                }
            }
        }
        // The plan records own no resources; every element of its prefix is
        // initialized and only retained Mappings escape the recording.
        let ops = unsafe {
            core::slice::from_raw_parts(ops.as_ptr().cast::<ExpertOp<'_, 'a, 'a>>(), used)
        };
        let plan = GroupPlan {
            layer: round.layer,
            table: c.host(HostBuffer::Bounds)?,
            routed: if let Some(window) = round.window {
                window.layer(round.layer)?.host(NativeHost::Routed)?
            } else {
                c.host(HostBuffer::Routed)?
            },
            slots: c.host(HostBuffer::Slots)?,
            ops,
            exchange: None,
            join: Some(policy),
        };
        round.group = groups - 1;
        round.phase = Phase::GroupGpu;
        self.prompt_program(round, 1 << S::GROUPS, &[plan], nodes)
    }
    pub(super) fn service_prompt(
        &mut self,
        step: &dyn os_model::RoundStep,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if nodes.is_empty()
            || !matches!(
                step.status(),
                modelos_core::resources::Status::Ready | modelos_core::resources::Status::Running
            )
            || self.native.is_none()
        {
            return Ok(0);
        }
        if step.step_id() != self.serial {
            return Err(Error::Stale);
        }
        let mut round = self.native.take().ok_or(Error::State)?;
        let result = self.service_transfer(&mut round, step, nodes);
        // A refused copy still owns its claimed source until the same Step
        // drains. Retain it for the owner's existing abort/quarantine path.
        self.native = Some(round);
        result
    }
    pub(super) fn continue_prompt(
        &mut self,
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if serial != self.serial {
            return Err(Error::Stale);
        }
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
        let keep_group_program = self.native.as_ref().is_some_and(|round| {
            round.window.is_some()
                && match round.phase {
                    Phase::GroupGpu => round.group + 1 < round.summary.groups(),
                    Phase::ScanCompute => {
                        round.scan_first + (GROUP as u32) < self.model().experts().experts()
                    }
                    // A real grouped Program survives source-only/CE stages and
                    // empty Scan intervals. Initial SHARED work has no group view.
                    Phase::ScanSource | Phase::ScanStage => round.group_rows.is_some(),
                    _ => false,
                }
        });
        if keep_mtp_program || keep_group_program {
            // The previous GPU reader completed. MTP rebinds its COPY ports;
            // native groups update only their fixed tables before resubmission.
            self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
        } else {
            self.reclaim_prompt_program()?;
        }
        let mut r = self.native.take().ok_or(Error::State)?;
        let phase = r.phase;
        // The stage that fenced, then the owner's own time to the next one:
        // the round's times its retirement line prints.
        let entered = self.filler.map_or(0, |filler| filler.stage_fenced());
        let result = (|| {
            if !self.finish_transfer(&mut r)? {
                return Ok(RoundStage::PENDING);
            }
            let filler = self.filler.ok_or(Error::State)?;
            match r.phase {
                Phase::Inputs => {
                    unsafe { filler.finish_prompt_inputs(r.source.ok_or(Error::State)?) }?;
                    r.source = None;
                    if r.owned {
                        return self.native_begin_state(&mut r, nodes);
                    }
                    if r.window.is_some() {
                        r.phase = Phase::Prelude;
                        return self.prompt_program(&mut r, 1 << S::PRELUDE, &[], nodes);
                    }
                    r.phase = Phase::Route;
                    r.shared_issued = true;
                    self.prompt_program(
                        &mut r,
                        (1 << S::PRELUDE)
                            | (1 << S::ATTENTION)
                            | (1 << S::ROUTE)
                            | (1 << S::INPUT)
                            | (1 << S::SHARED),
                        &[],
                        nodes,
                    )
                }
                Phase::NativeRestore => self.native_restored(&mut r, nodes),
                Phase::NativeReset => self.native_reset(&mut r, nodes),
                Phase::NativeSave => self.native_saved(&mut r, nodes),
                Phase::ConversationSave => {
                    r.phase = r.after_save.take().ok_or(Error::State)?;
                    Ok(RoundStage::COMPLETE)
                }
                Phase::Prelude if r.owned => self.native_save(&mut r, nodes),
                Phase::Prelude | Phase::Ple => {
                    self.uploaded.set(true);
                    self.prompt_route(&mut r, nodes)
                }
                Phase::Head if r.banked.is_some() => {
                    r.phase = Phase::NativeCommit;
                    self.prompt_program(&mut r, 1 << S::COMMIT, &[], nodes)
                }
                Phase::Head if r.native_tail.is_some() => self.native_after_head(&mut r, nodes),
                Phase::Head => {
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
                Phase::Route => {
                    if r.reset {
                        self.uploaded.set(true);
                    }
                    if r.layer == 0 {
                        filler.first_routing();
                    }
                    self.prompt_plan(&mut r, nodes)
                }
                Phase::RoutePlan => {
                    // continue_round runs only after this exact CPU Op was
                    // collected. Do not read worker output from mailbox state.
                    let c = self.composition.ok_or(Error::State)?;
                    let task = unsafe {
                        &*c.host_pointer(HostBuffer::MtpBatch).cast::<RoutePlan<'a>>()
                    };
                    let policy = task.policy.ok_or(Error::State)?;
                    r.group = 0;
                    r.cpu = 0;
                    r.policy = Some((r.layer, policy));
                    r.summary = task.summary;
                    r.scan_first = 0;
                    r.scan_quantized = false;
                    r.group_rows = None;
                    match policy.table.strategy {
                        modelos_core::model::join::Strategy::Resident => {
                            r.phase = Phase::JoinRows;
                            let segments = (1 << S::JOIN_ROWS)
                                | if r.window.is_some() && !r.shared_issued {
                                    1 << S::SHARED
                                } else {
                                    0
                                };
                            let stage = self.prompt_program(&mut r, segments, &[], nodes)?;
                            r.shared_issued = true;
                            Ok(stage)
                        }
                        modelos_core::model::join::Strategy::Probe => {
                            self.prompt_next(&mut r, nodes)
                        }
                        modelos_core::model::join::Strategy::Scan => {
                            self.prompt_scan_source(&mut r, nodes)
                        }
                    }
                }
                Phase::JoinRows => {
                    let policy = self.layer_policy(&r)?;
                    let c = self.composition.ok_or(Error::State)?;
                    let (summary, order) = unsafe { c.device_routing(r.rows) }?;
                    r.summary = summary;
                    // Resident requires the device's entire routed set to be
                    // backed by resident weights. Never silently change strategy.
                    if summary.cpu_rows != 0 {
                        return Err(Error::State);
                    }
                    for &e in &order[..summary.experts] {
                        if policy.table.target(e)? != modelos_core::model::join::Target::Resident {
                            return Err(Error::State);
                        }
                    }
                    self.prompt_next(&mut r, nodes)
                }
                Phase::ScanSource => self.prompt_scan_stage(&mut r, nodes),
                Phase::ScanStage => self.prompt_scan_after_stage(&mut r, nodes),
                Phase::ScanCompute => {
                    if r.staged.is_some() || r.source.is_some() {
                        r.scan_first += GROUP as u32;
                        self.prompt_scan_stage(&mut r, nodes)
                    } else {
                        self.prompt_tail(&mut r, nodes)
                    }
                }
                Phase::GroupSource => {
                    // The source claimed here carries the layer's fill until
                    // the layer's last GPU group ends it; a later group finds
                    // its own Experts already landed.
                    if r.source.is_some() && r.fill.is_none() {
                        r.fill = Some(unsafe {
                            filler.claim_prompt_source(r.source.ok_or(Error::State)?)
                        }?);
                        r.source = None;
                    }
                    self.native_group_after_stage(&mut r, nodes)
                }
                Phase::GroupGpu => {
                    r.group += 1;
                    // A streaming group's fill ended at its own copy fence
                    // (`finish_transfer`), so this only meets a resident
                    // layer's fill, at its last GPU group.
                    if let Some(fill) = r.fill.take() {
                        if r.window.is_some() || r.group == r.summary.groups() {
                            unsafe { filler.end_prompt(fill) }?;
                        } else {
                            r.fill = Some(fill);
                        }
                    }
                    self.prompt_next(&mut r, nodes)
                }
                Phase::CpuSource => {
                    r.fill =
                        Some(unsafe { filler.claim_prompt_source(r.source.ok_or(Error::State)?) }?);
                    r.source = None;
                    self.prompt_cpu_compute(&mut r, nodes)
                }
                Phase::CpuCompute => {
                    unsafe { filler.retire_prompt_compute(r.compute.ok_or(Error::State)?) }?;
                    r.compute = None;
                    unsafe { filler.end_prompt(r.fill.ok_or(Error::State)?) }?;
                    r.fill = None;
                    self.prompt_next(&mut r, nodes)
                }
                Phase::Tail => {
                    let layers = self
                        .model()
                        .prompt()
                        .weights()
                        .geometry()
                        .map_err(|_| Error::Invalid)?
                        .layers;
                    if r.layer + 1 < layers {
                        r.layer += 1;
                        r.policy = None;
                        if r.layer == 1 && r.window.is_some() {
                            r.phase = Phase::Ple;
                            return self.prompt_program(&mut r, 1 << S::ATTENTION, &[], nodes);
                        }
                        self.prompt_route(&mut r, nodes)
                    } else {
                        if r.window.is_some() {
                            r.phase = Phase::Head;
                            return self.prompt_program(&mut r, 1 << S::HEAD, &[], nodes);
                        }
                        if self.model().image().graphs.count() == 0
                            && !self.model().composed_draft_declared()?
                        {
                            r.phase = Phase::Done;
                            return Ok(RoundStage::COMPLETE);
                        }
                        // Strata's MtpDrafter::prefill: cells at or before
                        // prompt_len - window - 64 never enter the drafter's
                        // window again, and their groups are skipped.
                        let window = self.model().draft_window_cells()?;
                        let prompt =
                            self.requests[r.request].as_ref().ok_or(Error::State)?.count as u64;
                        r.first_needed = if window > 0 && prompt > 0 {
                            prompt.saturating_sub(window.saturating_add(64))
                        } else {
                            0
                        };
                        if let Some(options) = self.model().prompt().weights().draft_options() {
                            let raw = self.model().state()?;
                            let pool = crate::flash::state::draft_pool(raw)?;
                            // The current append recipe binds the resident Q8
                            // pool. Streamed rings need the original host mirror
                            // operands and continue to use the captured fallback.
                            if pool.physical_slots >= pool.logical_pages {
                                let c = self.composition.ok_or(Error::State)?;
                                match unsafe {
                                    c.draft_round(
                                        self.model(),
                                        r.batch[0],
                                        r.first_needed,
                                        options,
                                        None,
                                    )
                                } {
                                    Ok(Some(draft)) => r.draft = Some(draft),
                                    Ok(None) => {
                                        r.phase = Phase::Done;
                                        return Ok(RoundStage::COMPLETE);
                                    }
                                    Err(Error::Capacity) => {} // source's small-region fallback
                                    Err(error) => return Err(error),
                                }
                            }
                        }
                        let width = u64::from(self.model().mtp_group_rows().max(1));
                        let before = r.first_needed.saturating_sub(u64::from(r.position));
                        let skipped = if before >= width {
                            ((before - width) / width + 1) * width
                        } else {
                            0
                        };
                        r.mtp = u32::try_from(skipped).unwrap_or(u32::MAX).min(r.rows);
                        self.prompt_mtp(&mut r, nodes)
                    }
                }
                Phase::Mtp => self.prompt_mtp(&mut r, nodes),
                Phase::Done => Ok(RoundStage::COMPLETE),
            }
        })();
        let result = match result {
            Ok(stage)
                if stage.sealed
                    && r.owned
                    && r.conversation_next < r.banked.as_ref().map_or(1, |p| p.count) =>
            {
                self.conversation_save_round(&mut r, nodes)
            }
            other => other,
        };
        if self.serial == 1 && phase != r.phase {
            note(
                b"ROLE_GRAPH_COMPOSED phase serial=",
                &[
                    (b"", self.serial),
                    (b" from=", phase as u64),
                    (b" to=", r.phase as u64),
                    (b" layer=", u64::from(r.layer)),
                    (b" group=", r.group as u64),
                    (b" cpu=", r.cpu as u64),
                ],
            );
        }
        if let Err(error) = result {
            note(
                b"ROLE_GRAPH_COMPOSED continue_error serial=",
                &[
                    (b"", self.serial),
                    (b" phase=", phase as u64),
                    (b" layer=", u64::from(r.layer)),
                    (b" group=", r.group as u64),
                    (b" cpu=", r.cpu as u64),
                    (b" code=", error as u64),
                ],
            );
        }
        if let Some(filler) = self.filler {
            filler.stage_planned(entered);
            // A retained allocation alone is not an issued GPU stage: Scan
            // can keep it while an actual source-only CPU Op or CE runs.
            if result.is_ok() && self.device.as_ref().is_some_and(|d| d.prepared().is_some()) {
                filler.stage_issued();
            }
        }
        self.native = Some(r);
        result
    }
    pub(super) fn retire_prompt(&mut self, proof: RetiredStep<'_>, out: &mut [u32]) -> Result<()> {
        let (serial, batch) = match &proof {
            Ok(done) => (done.id(), done.batch()),
            Err(drained) => (drained.id(), drained.batch()),
        };
        if serial != self.serial || batch != self.native.as_ref().ok_or(Error::State)?.batch {
            return Err(Error::Stale);
        }
        let publish = proof.is_ok();
        self.reclaim_prompt_program()?;
        let r = self.native.as_mut().ok_or(Error::State)?;
        // Abort uses the same Step drain as success. Only now may the copy
        // bank or its RAM source be returned, even when compute failed first.
        if r.transfer.is_some() {
            self.device.as_mut().ok_or(Error::State)?.clear_copy()?;
            r.transfer = None;
        }
        let filler = self.filler.ok_or(Error::State)?;
        if let Some(task) = r.compute {
            unsafe { filler.retire_prompt_compute(task) }?;
            r.compute = None;
        }
        if let Some(source) = r.source {
            unsafe { filler.abandon_prompt_source(source) }?;
            r.source = None;
        }
        if let Some(fill) = r.fill {
            unsafe { filler.end_prompt(fill) }?;
            r.fill = None;
        }
        if out.len() != r.batch.len()
            || publish && r.phase != Phase::Done && !(r.owned && r.phase == Phase::NativeComplete)
        {
            return Err(Error::State);
        }
        if publish && r.owned && r.banked.is_some() {
            self.publish_native_batch(out)?;
        } else if publish && r.owned {
            let pending_key = if let Some(cache) = self.conversation.as_ref() {
                let frame = self.native_execution.ok_or(Error::State)?;
                let before = frame.saved_for(r.bank as u32).ok_or(Error::State)?.version;
                let tokens = if let Some(window) = r.window {
                    let keep = r.native_tail.as_ref().ok_or(Error::State)?.keep;
                    &window.inputs().tokens()[..keep as usize]
                } else {
                    r.inputs.as_ref().ok_or(Error::State)?.tokens
                };
                Some(unsafe { cache.consumed_inputs(r.bank as u32, before, tokens) }?)
            } else {
                None
            };
            native_state::publish(
                r,
                self.requests[r.request].as_mut().ok_or(Error::State)?,
                self.native_execution.ok_or(Error::State)?,
                self.model.ok_or(Error::State)?.image().description().vocab,
                out,
            )?;
            if let Some(key) = pending_key {
                self.conversation.as_mut().unwrap().consumed(key);
            }
            if let Some(tail) = r.native_tail.as_ref().filter(|t| !t.known) {
                self.draft_outcome = Some(modelos_core::engine::policy::DraftOutcome {
                    lookup: tail.lookup.is_some(),
                    rows: r.rows as usize,
                    accepted: tail.keep as usize - 1,
                    matched: tail.lookup.unwrap_or(0),
                    ms: now_ns().saturating_sub(tail.started) as f64 / 1e6,
                });
                self.alone_windows += 1;
            }
        } else if publish {
            let request = self.requests[r.request].as_mut().ok_or(Error::State)?;
            let end = r.position.checked_add(r.rows).ok_or(Error::Capacity)?;
            if end as usize >= request.count {
                return Err(Error::State);
            }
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
        // Every `prompt_program` call is one fenced Step; `sequence` counts
        // them, so the round's stage count is the number to drive down.
        let stages = u64::from(r.sequence);
        self.retire_conversation_save(&proof)?;
        self.native = None;
        // The round's walk time beside its retirement, as the graph path's
        // `ROLE_GRAPH_ROUND checks` line gave it: where a composed round's
        // time goes (planning, waiting for fills, the CPU share, the GPU).
        let f = self.filler.map(|filler| filler.state()).unwrap_or_default();
        note(
            b"ROLE_GRAPH_COMPOSED retired serial=",
            &[
                (b"", self.serial),
                (b" published=", u64::from(publish)),
                (b" decode=", u64::from(decode)),
                (b" now_us=", now_ns() / 1000),
                (b" plan_us=", f.spent_plan / 1000),
                (b" fill_us=", f.spent_fill / 1000),
                (b" compute_us=", f.spent_compute / 1000),
                (b" gpu_us=", f.spent_gpu / 1000),
                (b" first_us=", f.spent_first / 1000),
                (b" reads=", f.reads),
                (b" stages=", stages),
            ],
        );
        if let Some(filler) = self.filler {
            unsafe { filler.grow() };
            filler.land_swaps(decode);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;

#[path = "scan.rs"]
mod scan;

#[path = "group_stream.rs"]
mod group_stream;

#[path = "window.rs"]
mod window;

#[path = "checkpoint_round.rs"]
mod checkpoint_round;
#[path = "native_batch.rs"]
pub(super) mod native_batch;
#[path = "native_state.rs"]
mod native_state;

#[cfg(test)]
mod cpu_source_cursor_tests {
    use super::*;
    #[test]
    fn prefetched_cpu_sources_resume_after_their_last_expert_without_skipping_rows() {
        // The route writer excluded GPU IDs and the zero-row CPU Expert2.
        let sources = [0, 3, 4, 5, 7];
        assert_eq!(cpu_source_end(0, &sources, 2), Ok(4));
        assert_eq!(cpu_source_end(4, &sources, 2), Ok(6));
        assert_eq!(cpu_source_end(6, &sources, 1), Ok(8));
        assert_eq!(cpu_source_end(6, &sources, 2), Err(Error::State));
    }
}
