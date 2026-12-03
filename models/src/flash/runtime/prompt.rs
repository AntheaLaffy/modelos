// SPDX-License-Identifier: MIT
//! Prompt and window rounds on the owner's open Step. Only recording plans
//! live here: every GPU Program uses the OS composer, and a prompt chunk's
//! routing-dependent work is its worker's (`prompt_body`).
use super::*;
use crate::activation::preparation::retention_error;
use crate::flash::{
    expert::CpuExchange,
    native_moe::{DeclaredGroups, GroupTables, GroupWork},
    vocabulary::{BankGroup, BankGroups, GroupPlan, PlanPlaces, Vocabulary},
    walk::MAX_LAYERS,
};
use core::{cell::UnsafeCell, mem::MaybeUninit, sync::atomic::AtomicU32};
use modelos_core::{
    image::retained_range,
    gpu::program::{CoherentFlag, CopyOperands},
    memory::state::transfer::MappedRange,
    resources::{Move, Producer, Release},
};
pub(crate) use prompt_body::PromptBody;
pub(super) struct PromptRound<'a> {
    groups: [Option<native_batch::Group>; MAX_REQUESTS],
    answers: [u32; MAX_REQUESTS],
    captured: Option<(u32, modelos_core::image::GraphTemplate<'a>, (usize, usize))>,
    device_plan: bool,
    operands: &'a [&'a Mapping],
    bank: usize,
    rows: u32,
    inputs: NativeInputFrame<'a>,
    window: Option<NativeWindowFrame<'a>>,
    native_tail: Option<window::NativeTail<'a>>,
    sequence: u32,
    /// Source E-9 batches in the activation's existing charged scratch.
    draft: Option<DraftRound<'a>>,
    fronts: [Option<(NativeMtpFrame<'a>, NativeMtpInput<'a>, &'a modelos_core::image::BankBinding<'a>, Option<u32>)>; MAX_WINDOW],
}
impl PromptRound<'_> {
    fn template_key(&self, image: modelos_core::resources::ObjectId) -> modelos_core::model::graph::TemplateKey {
        let draft = self.native_tail.as_ref().map_or_else(|| self.draft.as_ref()
            .map_or((0, 0), |draft| (draft.capacity, draft.rows)), |tail| (tail.generated, 0));
        let mode = if self.window.is_none() { 2 } else { u64::from(self.device_plan) };
        let mut key = modelos_core::model::graph::TemplateKey {
            image, shape: crate::flash::arch::EXECUTION_CLASS,
            mask: u32::MAX, dimensions: [0; 20],
        };
        key.dimensions[..4].copy_from_slice(&[u64::from(self.rows),
            u64::from(draft.0) | (u64::from(draft.1) << 32),
            self.captured.map_or(0, |entry| u64::from(entry.0) + 1),
            u64::from(self.window.is_some_and(|w| w.self_commits())) | (mode << 1)
                | (u64::from(self.native_tail.is_some()) << 3)]);
        // The total determines the first group's width. Remaining widths select
        // the original per-group MMVF ABI and PLE/recurrence command topology.
        for (i, group) in self.groups.iter().enumerate().skip(1).filter_map(|(i, g)| Some((i, g.as_ref()?))) {
            key.dimensions[4 + i] = u64::from(group.rows);
        }
        key
    }
}
/// A stage's prelude COPY, in the host frame: the operands the owner writes
/// (a zero-byte entry ends them), the flag the declared Move raises when they
/// are done, and the Move. The stage's Program waits for the flag.
#[repr(C)]
pub(super) struct PreludeCopies {
    done: AtomicU32,
    declared: Move,
    list: UnsafeCell<[CopyOperands; 0]>,
}
impl<'a> Composition<'a> {
    /// Stage the COPY Move and its flag. Empty preludes wait on zero;
    /// nonempty preludes wait on the COPY completion's release of one.
    pub(super) fn prelude_copies(
        &self,
        fill: impl FnOnce(&mut [CopyOperands]) -> Result<usize>,
    ) -> Result<(CoherentFlag<'a>, *const Move)> {
        let span = self.host(HostBuffer::Prelude);
        let at = unsafe { self.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
        let capacity = (span.bytes() as usize - core::mem::size_of::<PreludeCopies>())
            / core::mem::size_of::<CopyOperands>();
        let flag = unsafe {
            let list = (*at).list.get().cast::<CopyOperands>();
            let count = fill(core::slice::from_raw_parts_mut(list, capacity - 1))?;
            list.add(count)
                .write(CopyOperands { source: 0, destination: 0, bytes: 0 });
            core::ptr::addr_of_mut!((*at).done).write(AtomicU32::new(0));
            let done = &*core::ptr::addr_of!((*at).done);
            core::ptr::addr_of_mut!((*at).declared).write(
                Move::EMPTY
                    .gated(Producer::NONE, Release::after_prepare(done, 1)?)
                    .listed(list as u64, (count + 1) as u32),
            );
            CoherentFlag::after_prepare(
                span.sub(core::mem::offset_of!(PreludeCopies, done) as u64, 4),
                u32::from(count != 0),
            )
        };
        Ok((flag, unsafe { core::ptr::addr_of!((*at).declared) }))
    }
}
impl<'a> FlashSlot<'a> {
    /// Compose initial or resumed prompt prefixes with known next tokens.
    /// A window supplies the final input's sampling.
    pub(super) fn composed_for(
        &self,
        batch: &[Work],
        round: modelos_core::engine::policy::StepRound,
    ) -> Result<Option<usize>> {
        if round != modelos_core::engine::policy::StepRound::Prefill {
            return Ok(None);
        }
        let work = batch[0];
        let r = self.requests[work.handle.slot as usize]
            .as_ref()
            .ok_or(Error::State)?;
        let Some(bank) = r.select_bank(self.native_execution.layout().banks as usize, |bank|
            self.requests.iter().flatten().any(|r| r.bank == Some(bank))) else {
            return Ok(None);
        };
        let Some(binding) = self.state_bank(bank) else {
            return Ok(None);
        };
        Ok((self.model.prompt_bank_supported(binding)?
            && work.count != 0
            && work.count <= self.composition.layout().rows
            && work.position as usize + (work.count as usize) < r.count).then_some(bank))
    }
    /// Prepare row data for the Instance's retained Programs. Prompt, window
    /// and slots share one charged input table and round ownership.
    pub(super) fn prepare_round(
        &mut self,
        step: &mut Step<'a>,
        plan: modelos_core::engine::policy::batch::BatchIntent<'_>,
        slot: modelos_core::model::program::SlotLease<'a, 'a>,
    ) -> Result<os_model::program::BoundProgram<'a, 'a, 'a>> {
        let batch = step.batch();
        let serial = step.id();
        let prompt_bank = self.composed_for(batch, plan.round)?;
        let prompt = prompt_bank.is_some();
        let solo = self.single_request(batch) && plan.round != modelos_core::engine::policy::StepRound::Slots;
        let plan = if prompt {
            None
        } else {
            let key = plan.entries[0].request;
            let target_rows = plan.target_rows(key.handle, key.request).unwrap();
            let drafts = plan.pass_rows(key.handle, key.request, 1).map_or(0, |rows| rows - target_rows);
            Some(self.native_row_plan(batch, solo, target_rows, drafts)?.ok_or(Error::Capacity)?)
        };
        let started = now_ns();
        let work = plan.as_ref().map_or(batch[0], |p| p.groups[0].unwrap().work);
        let request = work.handle.slot as usize;
        let retained = self.requests[request].as_ref().ok_or(Error::State)?;
        let reset = retained.bank.is_none();
        let bank = plan
            .as_ref()
            .map_or_else(|| prompt_bank.unwrap(), |p| p.groups[0].unwrap().bank);
        let frame = self.native_execution;
        let c = self.composition;
        let operands = c.operand_mappings();
        let (inputs, window) = if let Some(plan) = plan.as_ref() {
            let window = unsafe {
                frame.window_rows(&plan.tokens[..plan.rows as usize],
                    &plan.positions[..plan.rows as usize], solo && plan.rows == 1)
            }?;
            (*window.inputs(), Some(window))
        } else {
            (unsafe { c.prompt_inputs(self.model, &retained.prompt[..retained.count],
                work.position, work.count) }?, None)
        };
        let rows = inputs.rows();
        let ple = unsafe { inputs.prepare_ple_with((0..rows).map(|row| {
            plan.as_ref().map_or_else(|| {
                let at = work.position + row;
                core::array::from_fn(|i| at.checked_sub(2 - i as u32)
                    .map_or(-1, |p| retained.prompt[p as usize] as i32))
            }, |plan| plan.previous[row as usize])
        })) };
        let mut native_tail = if solo && !prompt {
            Some(window::NativeTail {
                parts: [const { None }; MAX_WINDOW],
                keep: rows,
                generated: 0,
                known: (work.position as usize) < retained.count,
                lookup: plan.as_ref().unwrap().lookup,
                started,
            })
        } else {
            None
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
        self.serial = serial;
        let draft = if prompt && self.model.composed_draft_declared()? {
            let window = self.model.live().window_cells(self.model.slot_data)?;
            let first_needed = if window > 0 { (retained.count as u64).saturating_sub(window.saturating_add(64)) } else { 0 };
            unsafe { c.draft_round(self.model, work, first_needed, self.model.prompt().weights().draft_options().unwrap(), None) }?
        } else { None };
        let mut fronts = [const { None }; MAX_WINDOW];
        if let (Some(plan), Some(window)) = (plan.as_ref(), window) {
            for group in plan.groups[..plan.count].iter().flatten() {
                for j in 0..group.rows {
                    if solo && !group.known && plan.drafts != 0 && j + 1 == group.rows { break; }
                    let row = group.first + j;
                    let (position, input) = NativeMtpInput::from_target(&window, row)?;
                    let known = if group.known && j + 1 < group.rows {
                        Some(plan.tokens[(row + 1) as usize])
                    } else { group.answer };
                    let Some(frame) = (unsafe { frame.mtp(Work {
                        position, token: known.unwrap_or(group.work.token), count: 1, ..group.work
                    }, row, 0) })? else { break };
                    // Unknown next tokens stay at the valid owner input until
                    // the GPU head publishes their IDs into the retained token bank.
                    let input = frame.seed_input(input.residual)?;
                    fronts[row as usize] = Some((frame, input, self.state_bank(group.bank).unwrap(), known));
                }
            }
        }
        if let Some(tail) = native_tail.as_mut().filter(|tail| !tail.known) {
            for draft in 0..plan.as_ref().unwrap().drafts {
                let Some(part) = (unsafe { frame.mtp(Work {
                    position: work.position + draft, count: 1, ..work
                }, rows + draft, draft) })? else { break };
                tail.parts[draft as usize] = Some(part);
                tail.generated += 1;
            }
        }
        let captured = if solo && bank == 0 { unsafe { &*frame.captured.get() }.get((rows - 1) as usize).copied().flatten() } else { None };
        let mut groups = plan.as_ref().map_or([None; MAX_REQUESTS], |plan| plan.groups);
        if prompt {
            groups[0] = Some(native_batch::Group {
                work, index: 0, bank, first: 0, rows, known: true, reset,
                answer: Some(retained.prompt[(work.position + rows) as usize]),
            });
        }
        let mut r = PromptRound {
            groups,
            answers: plan.as_ref().map_or([0; MAX_REQUESTS], |plan| plan.answers),
            captured,
            device_plan: captured.is_none() && !prompt && self.filler.is_some_and(|filler|
                filler.resident.get() == self.model.experts().layers() * self.model.experts().experts())
                && (0..self.model.experts().layers()).all(|layer| unsafe {
                    c.join_bank().layer(layer).strategy == modelos_core::model::join::Strategy::Resident
                }),
            operands,
            bank,
            rows,
            inputs,
            window,
            native_tail,
            sequence: 0,
            draft,
            fronts,
        };
        filler.open_round(solo && !prompt, decode);
        // The worker drives PLE reads; layer 0 waits before it releases layer 1.
        let ple_output = if captured.is_some() {
            let role = self.model.live().roles.ple;
            host_view(self.model, operands, role.va, role.bytes)?.cast()
        } else { ple.ple_output };
        unsafe { filler.start_prompt_inputs(ple.ple_rows, ple_output) }?;
        // Both producers are bound before the Step's first COPY.
        let prepared = self.prepare_prompt_program(&mut r, slot)
            .and_then(|bound| {
                let appended = self.prompt_program(&mut r, step).and_then(|(layers, seq, flag)| {
                    if r.window.is_some() { self.native_body(&mut r, step, layers, seq, flag) }
                    else { self.prompt_body(&mut r, step, layers, seq, flag) }
                });
                match appended {
                    Ok(()) => Ok(bound),
                    Err(error) => {
                        self.device.as_mut().unwrap().clear_prepared()?;
                        Err(error)
                    }
                }
            });
        match prepared {
            Ok(bound) => {
                self.native = Some(r);
                if solo && !prompt {
                    self.lookup = None;
                }
                Ok(bound)
            }
            Err(error) => {
                unsafe { filler.finish_prompt_inputs() }?;
                Err(error)
            }
        }
    }

    /// Record and bind the compute while the owner still prepares the Step.
    /// All reset COPY dependencies belong to the same initial Step.
    fn prepare_prompt_program(&mut self, round: &mut PromptRound<'a>, slot: modelos_core::model::program::SlotLease<'a, 'a>) -> Result<os_model::program::BoundProgram<'a, 'a, 'a>> {
        let counter = round.native_tail.as_ref().and_then(|tail| tail.parts[0].as_ref())
            .map(NativeMtpFrame::counter_copy).transpose()?;
        let c = self.composition;
        let (copied, _) = c.prelude_copies(|copies| {
            let mut count = self.native_bank_state(round, copies)?;
            if let Some(counter) = counter {
                copies[count..count + counter.len()].copy_from_slice(&counter);
                count += counter.len();
            }
            Ok(count)
        })?;
        let bank = self.state_bank(round.bank).ok_or(Error::State)?;
        let mut group_table = [BankGroup { bank, first: 0, rows: round.rows }; MAX_REQUESTS];
        let count = round.groups.iter().flatten().count();
        for (slot, group) in group_table.iter_mut().zip(round.groups.iter().flatten()) {
            *slot = BankGroup {
                bank: self.state_bank(group.bank).unwrap(), first: group.first, rows: group.rows,
            };
        }
        let banks = BankGroups::new(&group_table[..count], round.rows);
        let schema = self.model.slot_schema(0)?;
        let arguments = |port: usize| {
            let ranges = schema.ranges() as usize;
            let group = round.groups.iter().flatten().find(|g| g.first as usize == port / ranges).unwrap();
            schema.select(group.bank as u32).range((port % ranges) as u32).1
        };
        if let Some(window) = round.window {
            let known = round.native_tail.as_ref().map(|tail| tail.known);
            let seeds = core::array::from_fn(|row| round.fronts[row].as_ref().map(|front| (front.1.token, front.3)));
            unsafe { window.prepare_acceptance(known, seeds) };
            if let Some(tail) = &round.native_tail {
                unsafe { window.prepare_tail(&tail.parts) }?;
            }
        }
        // Slots consume their full rows; solo GPU acceptance precedes the
        // same Program's Commit suffix.
        if let Some(window) = round.window.filter(|_| round.native_tail.is_none()) {
            let keeps = round.groups.map(|group| group.map_or(0, |g| g.rows));
            unsafe { window.prepare_banked_commit(banks, &keeps[..count], self.composition) }?;
        }
        let frame = self.native_execution;
        let preparation = frame.preparation();
        let (mut commands, relocations) = unsafe { preparation.slot_recording_storage(&slot, self.windows, self.local) }?;
        let model = self.model;
        let layers = model.experts().layers() as usize;
        let roles = model.live().roles;
        let operands = round.operands;
        let (start, count) = round.captured.map_or((0, 0), |entry| entry.2);
        let workers = unsafe {
            frame.program_workers(3 * layers, [Ok(copied)], start..start + count)
        }?;
        let copied = Some(workers[3 * layers]);
        let key = round.template_key(preparation.image);
        let cached = unsafe { preparation.cached(&key) };
        let mut batches = Vec::new();
        let copies = unsafe { core::slice::from_raw_parts_mut(
            self.composition.host_pointer(HostBuffer::MtpCopies).cast::<CopyOperands>(),
            self.composition.layout().capacity.div_ceil(64) as usize * 2,
        ) };
        let mut copy_count = 0;
        if let Some(draft) = &round.draft {
            for batch in draft.batches.clone() {
                copies[copy_count..copy_count + 2].copy_from_slice(&unsafe { draft.prepare(batch) });
                copy_count += 2;
                if cached.is_none() { batches.push(draft.record(batch, self.model, round.operands)?); }
            }
        }
        let copies = &copies[..copy_count];
        let installed = if let Some(installed) = cached {
            installed
        } else {
            unsafe { slot.begin_recording((&*preparation.cache.get()).iter().map(|(_, program)| program)) };
            let c = self.composition;
            let registry = self.registry;
            // Group operands are recording metadata; replay only supplies table data.
            let plan = model.live().plan;
            let port = |va, bytes| retained_range(operands, va, bytes).map_err(|_| Error::Invalid);
            let table = |i: usize| port(plan.arrays[i], plan.sizes[i]);
            let tables = if layers == 0 { None } else { Some(if round.window.is_some() {
                GroupTables {
                    counts: table(0)?, starts: table(1)?, destinations: table(2)?,
                    tokens: table(3)?, pointers: table(4)?,
                }
            } else {
                GroupTables {
                    counts: c.host(HostBuffer::GroupCounts),
                    starts: c.host(HostBuffer::GroupStarts),
                    destinations: c.host(HostBuffer::Identity),
                    tokens: c.host(HostBuffer::Source),
                    pointers: c.host(HostBuffer::GroupPointers),
                }
            }) };
            let mut declared: [MaybeUninit<DeclaredGroups<'a, 'a>>; MAX_LAYERS] =
                [const { MaybeUninit::uninit() }; MAX_LAYERS];
            for l in 0..layers {
                declared[l].write(
                    unsafe { DeclaredGroups::new(model, l as u32, round.rows, tables.unwrap()) }
                        .map_err(|_| Error::Invalid)?,
                );
            }
            // Every element below `layers` is initialized above; none needs Drop.
            let declared = unsafe {
                core::slice::from_raw_parts(declared.as_ptr().cast::<DeclaredGroups<'a, 'a>>(), layers)
            };
            let mut plans: [MaybeUninit<GroupPlan<'_, 'a, 'a>>; MAX_LAYERS] =
                [const { MaybeUninit::uninit() }; MAX_LAYERS];
            let mixed = if round.window.is_none() && layers != 0 {
                let mut offsets = [0; modelos_core::model::graph::MAX_BUFFERS];
                c.graph.layout(round.rows, &mut offsets)?;
                let buffer = crate::flash::arch::buffer::EXPERT_Q81;
                Some(c.arena.sub(offsets[buffer as usize], c.graph.buffer_bytes(buffer, round.rows)?))
            } else { None };
            for (l, groups) in declared.iter().enumerate() {
                // The groups write the routed rows into the walk's `ymiss`,
                // beside the CPU share; the combine reads them both there.
                let work = match round.window {
                    Some(window) => window.layer(l as u32)?.group_work(port(roles.ymiss.va, roles.ymiss.bytes)?)?,
                    None => GroupWork {
                        mixed: mixed.unwrap(),
                        hidden: c.device(DeviceBuffer::QuantizedHidden),
                        output: c.host(HostBuffer::Routed),
                        staged: false, sub16: true,
                    },
                };
                let [h, tables, x_ready] = workers[3*l..3*l+3] else { unreachable!() };
                plans[l].write(GroupPlan {
                    layer: l as u32,
                    device_plan: round.device_plan,
                    table: c.host(HostBuffer::GroupCounts),
                    routed: if round.window.is_some() { port(roles.ymiss.va, roles.ymiss.bytes)? } else { c.host(HostBuffer::Routed) },
                    slots: c.host(HostBuffer::Slots),
                    groups,
                    work,
                    exchange: Some(CpuExchange {
                        input: if round.window.is_some() { port(roles.x.va, roles.x.bytes)? } else { c.host(HostBuffer::Input) },
                        h,
                        tables,
                        x: x_ready,
                    }),
                    join: Some(unsafe { c.join_policy(l as u32) }),
                });
            }
            let plans = unsafe {
                core::slice::from_raw_parts(plans.as_ptr().cast::<GroupPlan<'_, 'a, 'a>>(), layers)
            };
            let fronts = round.fronts.iter().flatten().map(|(frame, input, bank, _)| {
                let group = round.groups.iter().flatten().find(|g| g.bank as u32 == bank.selected()).unwrap();
                Ok((frame, frame.places(model, operands, *input)?,
                    [BankGroup { bank: *bank, first: group.first, rows: 1 }]))
            }).collect::<Result<Vec<_>>>()?;
            let tails = round.native_tail.iter().flat_map(|tail| tail.parts.iter().flatten())
                .map(|frame| Ok((frame, frame.places(model, operands, frame.chain_input()?)?)))
                .collect::<Result<Vec<_>>>()?;
            let draft_graph = round.draft.as_ref().map(|draft|
                crate::flash::arch::draft_graph(model, draft.options, true, &draft.facts)).transpose()?;
            let recipe = modelos_core::model::graph::Graph::parse(model.architecture(
                14 + 2 * layers as u32 + u32::from(round.window.is_some()))?)?;
            let mut sequence = commands.record(Some(relocations), workers);
            if let Some(flag) = copied { sequence.wait_external(flag).map_err(retention_error)?; }
            if let (Some((_, template, _)), Some(window)) = (round.captured, round.window) {
                sequence.import_captured(template, |role| {
                    window.inputs().live(role).map_err(|_| modelos_core::gpu::Error::Invalid)?
                        .map(|range| range.address()).ok_or(modelos_core::gpu::Error::Missing)
                }, |sequence| window.captured_outputs(model, registry, operands, sequence))
                    .map_err(retention_error)?;
            }
            let mut compiled = Vec::new();
            sequence.append(|sequence| modelos_core::model::graph::compose_program(
                &recipe, modelos_core::gpu::Error::from,
                |name, layer, index| {
                    use modelos_core::model::graph::Fragment;
                    let mut selected_banks = banks;
                    let (graph, arena, rows, mut places) = match name {
                        "prompt" if index == 0 => (Some(c.graph), c.arena.address(), round.rows, PlanPlaces::new(c)),
                        "draft_setup" | "draft" => {
                            let Some(batch) = batches.get(if name == "draft_setup" { 0 } else { index })
                                .filter(|_| name != "draft_setup" || index == 0) else { return Ok(None) };
                            (draft_graph, batch.arena.address(), batch.rows, PlanPlaces::new(batch))
                        }
                        "front" => {
                            let Some((frame, places, group)) = fronts.get(index) else { return Ok(None) };
                            selected_banks = BankGroups::new(group, 1);
                            (Some(*frame.graph()), frame.arena().map_err(|_| modelos_core::gpu::Error::Invalid)?.address(),
                                1, PlanPlaces::new(places))
                        }
                        "tail" => {
                            let Some((frame, places)) = tails.get(index) else { return Ok(None) };
                            (Some(*frame.graph()), frame.arena().map_err(|_| modelos_core::gpu::Error::Invalid)?.address(),
                                1, PlanPlaces::new(places))
                        }
                        _ => {
                            let Some(window) = round.window.as_ref().filter(|_| index == 0 && round.captured.is_none())
                                else { return Ok(None) };
                            let (graph, arena, stage) = match name {
                                "inputs" => (Some(*window.inputs().graph()), window.inputs().arena().address(), Stage::Inputs),
                                "layer" => {
                                    let frame = window.layer(layer).map_err(|_| modelos_core::gpu::Error::Invalid)?;
                                    (Some(*frame.graph()), frame.arena().address(), Stage::Body { ids: (roles.ids.va, roles.ids.bytes) })
                                }
                                "ple" => (Some(*window.ple()), window.ple_arena().address(), Stage::Head),
                                "head" => (Some(*window.head()), window.head_arena().address(), Stage::Head),
                                "acceptance" => (None, 0, Stage::Head),
                                "commit" if !window.self_commits() => {
                                    let banked = round.native_tail.is_none();
                                    if banked { selected_banks = banks.for_commit(window.layout().capacity); }
                                    (Some(*window.commit()), window.inputs().arena().address(), Stage::Commit { banked })
                                }
                                "commit" => return Ok(None),
                                _ => return Err(modelos_core::gpu::Error::Unsupported),
                            };
                            (graph, arena, round.rows, window.places(c, stage))
                        }
                    };
                    places.plans = plans;
                    Ok(Some(Fragment { graph, arena, rows, places, context: selected_banks }))
                },
                |banks, op, layer, rows, operands| {
                    if op == "acceptance" {
                        round.window.unwrap().record_acceptance(model, registry, sequence)
                    } else {
                        Vocabulary { model, banks: *banks, operands: round.operands, registry, plans,
                            positions: round.window.is_none().then(|| unsafe { round.inputs.coherent_positions() }) }
                            .emit(sequence, op, layer, rows, operands, &mut compiled)
                    }
                },
            )).map_err(retention_error)?;
            let recorded = sequence.finish_template().map_err(retention_error)?;
            unsafe { preparation.retain_and_install(&recorded,
                &compiled[..copies.len()], key) }?
        };
        let bound = unsafe {
            modelos_core::model::program::bind(installed, slot, commands, (copies, &arguments), workers)
        }?;
        let prepared = self.device.as_mut().ok_or(Error::State)?
            .prepare(unsafe { bound.submission(round.operands) });
        if let Err(error) = prepared {
            note(
                b"ROLE_GRAPH_COMPOSED prepare_error serial=",
                &[
                    (b"", self.serial),
                    (b" sequence=", u64::from(round.sequence)),
                    (b" code=", error as u64),
                ],
            );
            return Err(error);
        }
        Ok(bound)
    }
    fn prompt_program(
        &mut self,
        round: &mut PromptRound<'a>,
        step: &mut Step<'a>,
    ) -> Result<(usize, &'a AtomicU32, &'a AtomicU32)> {
        let layers = self.model.experts().layers() as usize;
        if layers == 0 || layers > MAX_LAYERS {
            return Err(Error::Capacity);
        }
        let [seq, flag, flag_a, flag_b] = self.native_execution.flags.get()
            .map(|pointer| unsafe { &*pointer });
        // Every reader of the last body fenced; both workers count from zero.
        for word in [seq, flag, flag_a, flag_b] {
            word.store(0, core::sync::atomic::Ordering::Release);
        }
        round.sequence += 1;
        let prelude = unsafe { &*self.composition.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
        step.append(Node {
            device: 0,
            op: Op::Gpu,
            after: 0,
        })?;
        if unsafe { (*prelude.list.get().cast::<CopyOperands>()).bytes } != 0 {
            step.append(Node {
                device: 2,
                op: Op::Move { plan: &prelude.declared },
                after: 0,
            })?;
        }
        Ok((layers, seq, flag))
    }
    pub(super) fn retire_prompt(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let publish = proof.succeeded();
        self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
        let r = self.native.as_mut().ok_or(Error::State)?;
        if publish {
            if let (Some(window), Some(tail)) = (r.window.filter(|window| !window.self_commits()), r.native_tail.as_mut()) {
                tail.keep = window.accepted_keep()?;
            }
        }
        unsafe { self.filler.ok_or(Error::State)?.finish_prompt_inputs() }?;
        if r.device_plan {
            let model = self.model;
            let error = host_view(model, self.mappings, model.live().roles.plan_err.va, 4)?;
            if unsafe { &*error.cast::<AtomicU32>() }.swap(0, core::sync::atomic::Ordering::AcqRel) != 0 {
                return Err(Error::Engine);
            }
        }
        if publish {
            self.publish_native_batch(out)?;
            let r = self.native.as_ref().ok_or(Error::State)?;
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
        }
        let r = self.native.as_ref().ok_or(Error::State)?;
        let decode = r.groups.iter().flatten().any(|g| !g.known);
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
#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
