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
    class: modelos_core::model::graph::ShapeClassId,
    groups: [Option<native_batch::Group>; MAX_REQUESTS],
    captured: Option<(u32, modelos_core::image::GraphTemplate<'a>, (usize, usize))>,
    device_plan: bool,
    operands: &'a [&'a Mapping],
    inputs: NativeInputFrame<'a>,
    window: Option<NativeWindowFrame<'a>>,
    native_tail: Option<window::NativeTail<'a>>,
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
            image, shape: self.class,
            mask: u32::MAX, dimensions: [0; 20],
        };
        key.dimensions[..4].copy_from_slice(&[u64::from(self.inputs.rows()),
            u64::from(draft.0) | (u64::from(draft.1) << 32),
            self.captured.map_or(0, |entry| u64::from(entry.0) + 1),
            u64::from(self.window.is_some_and(|w| w.self_commits())) | (mode << 1)
                | (u64::from(self.native_tail.is_some()) << 3)]);
        key
    }
}
/// A stage's prelude COPY, in the host frame: the operands the owner writes
/// and their actual count, the flag raised by the declared Move, and the Move.
/// The stage's Program waits for the flag.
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
            let count = fill(core::slice::from_raw_parts_mut(list, capacity))?;
            core::ptr::addr_of_mut!((*at).done).write(AtomicU32::new(0));
            let done = &*core::ptr::addr_of!((*at).done);
            core::ptr::addr_of_mut!((*at).declared).write(
                Move::EMPTY
                    .gated(Producer::NONE, Release::after_prepare(done, 1))
                    .listed(list as u64, count as u32),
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
    /// Prepare row data for the Instance's retained Programs. Prompt, window
    /// and slots share one charged input table and round ownership.
    pub(super) fn prepare_round(
        &mut self,
        step: &mut Step<'a>,
        plan: modelos_core::engine::policy::batch::BatchIntent<'_>,
        slot: modelos_core::model::program::SlotLease<'a, 'a>,
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::ProgramBinding<'a, 'a, 'a>> {
        use modelos_core::engine::policy::StepRound;
        let batch = step.batch();
        let serial = step.id();
        let prompt = plan.round == StepRound::Prefill;
        let solo = plan.round == StepRound::Window;
        let plan = if prompt {
            None
        } else {
            let passes = plan.request_passes().next().unwrap();
            let target_rows = passes[0].target_rows;
            let drafts = passes.get(1).map_or(0, |p| p.target_rows - target_rows);
            Some(self.native_row_plan(batch, solo, target_rows, drafts)?.ok_or(Error::Capacity)?)
        };
        let started = now_ns();
        let work = plan.as_ref().map_or(batch[0], |p| p.groups[0].unwrap().work);
        let request = work.handle.slot as usize;
        let retained = self.requests[request].as_ref().ok_or(Error::State)?;
        let reset = retained.bank.is_none();
        let bank = match plan.as_ref() {
            Some(p) => p.groups[0].unwrap().bank,
            None => retained.select_bank(self.native_execution.layout().banks as usize, |bank|
                self.requests.iter().flatten().any(|r| r.bank == Some(bank))).ok_or(Error::Capacity)?,
        };
        let frame = self.native_execution;
        let c = self.composition;
        let operands = c.operand_mappings();
        let (inputs, window) = if let Some(plan) = plan.as_ref() {
            let layout = frame.layout;
            let window = unsafe {
                NativeWindowFrame::initialize_rows(&layout.window,
                    frame.inputs.stage(&plan.tokens[..plan.rows as usize], layout.window.capacity,
                        plan.positions[..plan.rows as usize].iter().copied())?, solo && plan.rows == 1,
                    frame.cpu(layout.window_host), frame.host.sub(layout.window_host.offset, layout.window_host.bytes),
                    frame.workspace.sub(layout.window_device.offset, layout.window_device.bytes))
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
        let mut native_tail = if solo {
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
        let filler = self.filler;
        let decode = plan
            .as_ref()
            .is_some_and(|p| p.groups.iter().flatten().any(|g| !g.known));
        self.serial = serial;
        let draft = if prompt && self.model.composed_draft_declared()? {
            let window = self.model.live().window_cells(self.model.slot_data)?;
            let first_needed = if window > 0 { (retained.count as u64).saturating_sub(window.saturating_add(64)) } else { 0 };
            unsafe { c.draft_round(self.model, work, first_needed, self.model.prompt().weights().draft_options().unwrap()) }?
        } else { None };
        let mut fronts = [const { None }; MAX_WINDOW];
        if let (Some(plan), Some(window)) = (plan.as_ref(), window) {
            for group in plan.groups.iter().flatten() {
                for j in 0..group.rows {
                    if solo && !group.known && plan.drafts != 0 && j + 1 == group.rows { break; }
                    let row = group.first + j;
                    let (position, input) = NativeMtpInput::from_target(&window, row)?;
                    let known = if group.known && j + 1 < group.rows {
                        Some(plan.tokens[(row + 1) as usize])
                    } else { group.answer };
                    let Some(frame) = (unsafe { frame.mtp(Work {
                        position, token: known.unwrap_or(group.work.token), count: 1, ..group.work
                    }, row, 0) }) else { break };
                    // Unknown next tokens stay at the valid owner input until
                    // the GPU head publishes their IDs into the retained token bank.
                    let input = frame.seed_input(input.residual);
                    fronts[row as usize] = Some((frame, input, self.state_bank(group.bank).unwrap(), known));
                }
            }
        }
        if let Some(tail) = native_tail.as_mut().filter(|tail| !tail.known) {
            for draft in 0..plan.as_ref().unwrap().drafts {
                let Some(part) = (unsafe { frame.mtp(Work {
                    position: work.position + draft, count: 1, ..work
                }, rows + draft, draft) }) else { break };
                tail.parts[draft as usize] = Some(part);
                tail.generated += 1;
            }
        }
        let captured = if solo && bank == 0 { unsafe { &*frame.captured.get() }.get((rows - 1) as usize).copied().flatten() } else { None };
        let mut groups = plan.as_ref().map_or([None; MAX_REQUESTS], |plan| plan.groups);
        if prompt {
            groups[0] = Some(native_batch::Group {
                work, bank, first: 0, rows, known: true, reset,
                answer: Some(retained.prompt[(work.position + rows) as usize]),
            });
        }
        let mut r = PromptRound {
            class: if prompt { crate::flash::arch::PREFILL_CLASS }
                else if solo { crate::flash::arch::EXECUTION_CLASS } else { crate::flash::arch::SLOTS_CLASS },
            groups,
            captured,
            device_plan: captured.is_none() && !prompt
                && filler.resident.get() == self.model.experts().layers() * self.model.experts().experts()
                && (0..self.model.experts().layers()).all(|layer| unsafe {
                    c.join_bank().layer(layer).strategy == modelos_core::model::join::Strategy::Resident
                }),
            operands,
            inputs,
            window,
            native_tail,
            draft,
            fronts,
        };
        filler.open_round(solo, decode);
        // The worker drives PLE reads; layer 0 waits before it releases layer 1.
        let ple_output = if captured.is_some() {
            unsafe { core::slice::from_raw_parts_mut(self.native_execution.readbacks.get()[0].cast(),
                self.model.live().roles.ple.bytes as usize / 4) }
        } else { ple.ple_output };
        unsafe { filler.start_prompt_inputs(ple.ple_rows, ple_output) }?;
        // Both producers are bound before the Step's first COPY.
        let prepared = self.prepare_prompt_program(&mut r, slot)
            .and_then(|bound| {
                let appended = self.prompt_program(step, checkout).and_then(|(layers, seq, flag)| {
                    if r.window.is_some() { self.native_body(&mut r, step, layers, seq, flag) }
                    else { self.prompt_body(&mut r, step, layers, seq, flag, checkout) }
                });
                match appended {
                    Ok(()) => Ok(bound),
                    Err(error) => {
                        self.clear_program()?;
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
                let _ = self.release_copy();
                unsafe { filler.finish_prompt_inputs() }?;
                Err(error)
            }
        }
    }

    /// Record and bind the compute while the owner still prepares the Step.
    /// All reset COPY dependencies belong to the same initial Step.
    fn prepare_prompt_program(&mut self, round: &mut PromptRound<'a>, slot: modelos_core::model::program::SlotLease<'a, 'a>) -> Result<os_model::program::ProgramBinding<'a, 'a, 'a>> {
        let c = self.composition;
        let (copied, _) = c.prelude_copies(|copies| {
            let mut count = self.native_bank_state(round, copies)?;
            if let Some(frame) = round.native_tail.as_ref().and_then(|tail| tail.parts[0].as_ref()) {
                copies[count] = CopyOperands {
                    source: frame.host.sub(frame.layout.zero.offset, frame.layout.zero.bytes).address(),
                    destination: frame.device.sub(frame.layout.counter.offset, frame.layout.counter.bytes).address(),
                    bytes: 4,
                };
                count += 1;
            }
            Ok(count)
        })?;
        let bank = self.state_bank(round.groups[0].unwrap().bank).ok_or(Error::State)?;
        let mut group_table = [BankGroup { bank, first: 0, rows: round.inputs.rows() }; MAX_REQUESTS];
        let count = round.groups.iter().flatten().count();
        for (slot, group) in group_table.iter_mut().zip(round.groups.iter().flatten()) {
            *slot = BankGroup {
                bank: self.state_bank(group.bank).unwrap(), first: group.first, rows: group.rows,
            };
        }
        let banks = BankGroups::new(&group_table[..count], round.inputs.rows());
        let arguments = |port| banks.argument(self.model, port);
        if let Some(window) = round.window {
            let known = round.native_tail.as_ref().map(|tail| tail.known);
            let seeds = core::array::from_fn(|row| round.fronts[row].as_ref().map(|front| (front.1.token, front.3)));
            unsafe { window.prepare_acceptance(known, seeds) };
            if let Some(tail) = &round.native_tail {
                unsafe { window.prepare_tail(&tail.parts) };
            }
        }
        // Slots consume their full rows; solo GPU acceptance precedes the
        // same Program's Commit suffix.
        if let Some(window) = round.window.filter(|_| round.native_tail.is_none()) {
            let keeps = round.groups.map(|group| group.map_or(0, |g| g.rows));
            unsafe { window.prepare_banked_commit(banks, &keeps[..count]) }?;
        }
        let frame = self.native_execution;
        let preparation = frame.preparation();
        let (mut commands, relocations) = unsafe { preparation.slot_recording_storage(&slot, self.windows, self.local) };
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
        let mut vendor_image: Option<(usize, bool)> = None;
        #[cfg(target_os = "linux")]
        if let Some(vendor) = self.vendor.as_mut() {
            use crate::activation::preparation::ProgramImage;
            let cache = unsafe { &mut *preparation.cache.get() };
            let at = cache.iter().position(|(shape, _)| *shape == key).unwrap_or_else(|| {
                let at = cache.len();
                cache.push((key, ProgramImage::Vendor { key: at as u64 + 1, copies: Vec::new() }));
                at
            });
            let ProgramImage::Vendor { key, .. } = &cache[at].1 else { unreachable!() };
            vendor_image = Some((at, unsafe { vendor.select(*key, copied) }?));
        }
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
                if cached.is_none() { batches.push(draft.record(batch, self.model, round.operands)); }
            }
        }
        let copies = &copies[..copy_count];
        let installed = if let Some(installed) = cached {
            Some(installed)
        } else if vendor_image.is_some_and(|(_, ready)| ready) { None } else {
            slot.begin_recording();
            let c = self.composition;
            let registry = self.registry;
            // Recording shares the live group tables; replay binds current row data.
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
                    unsafe { DeclaredGroups::new(model, l as u32, round.inputs.rows(), tables.unwrap()) },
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
                c.graph.layout(round.inputs.rows(), &mut offsets)?;
                let buffer = crate::flash::arch::buffer::EXPERT_Q81;
                Some(c.arena.sub(offsets[buffer as usize], c.graph.buffer_bytes(buffer, round.inputs.rows())?))
            } else { None };
            for (l, groups) in declared.iter().enumerate() {
                // The groups write the routed rows into the walk's `ymiss`,
                // beside the CPU share; the combine reads them both there.
                let work = match round.window {
                    Some(window) => {
                        let frame = window.layer(l as u32)?;
                        GroupWork {
                            mixed: frame.buffer(frame.layout.ports.expert_q81)?,
                            hidden: frame.device.sub(frame.layout.hidden.offset, frame.layout.hidden.bytes),
                            output: port(roles.ymiss.va, roles.ymiss.bytes)?,
                            staged: false, sub16: true,
                        }
                    },
                    None => GroupWork {
                        mixed: mixed.unwrap(),
                        hidden: c.device(DeviceBuffer::QuantizedHidden),
                        output: c.host(HostBuffer::Routed),
                        staged: false, sub16: true,
                    },
                };
                let [h, tables, x_ready] = workers[3*l..3*l+3] else { unreachable!() };
                plans[l].write(GroupPlan {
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
                    join: unsafe { c.join_policy(l as u32) },
                });
            }
            let plans = unsafe {
                core::slice::from_raw_parts(plans.as_ptr().cast::<GroupPlan<'_, 'a, 'a>>(), layers)
            };
            let fronts = round.fronts.iter().enumerate().filter_map(|(row, front)| front.as_ref()
                .map(|(frame, input, bank, _)| frame.places(model, operands, *input)
                    .map(|places| (frame, places, [BankGroup { bank: *bank, first: row as u32, rows: 1 }]))))
                .collect::<Result<Vec<_>>>()?;
            let tails = round.native_tail.iter().flat_map(|tail| tail.parts.iter().flatten())
                .map(|frame| Ok((frame, frame.places(model, operands, frame.chain_input())?)))
                .collect::<Result<Vec<_>>>()?;
            let draft_graph = round.draft.as_ref().map(|draft|
                crate::flash::arch::draft_graph(model, draft.options, true, &draft.facts)).transpose()?;
            let mut sequence = if vendor_image.is_some() {
                #[cfg(target_os = "linux")]
                { modelos_core::gpu::program::Sequence::on_stream(self.vendor.as_mut().unwrap()) }
                #[cfg(not(target_os = "linux"))]
                { unreachable!() }
            } else { commands.record(relocations, workers) };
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
                &model.programs[usize::from(round.window.is_some())], modelos_core::gpu::Error::from,
                |name, layer, index| {
                    use modelos_core::model::graph::Fragment;
                    let mut selected_banks = banks;
                    let (graph, arena, rows, mut places) = match name {
                        "prompt" if index == 0 => (Some(c.graph), c.arena.address(), round.inputs.rows(), PlanPlaces::new(c)),
                        "draft_setup" | "draft" => {
                            let Some(batch) = batches.get(if name == "draft_setup" { 0 } else { index })
                                .filter(|_| name != "draft_setup" || index == 0) else { return Ok(None) };
                            (draft_graph, batch.arena.address(), batch.rows, PlanPlaces::new(batch))
                        }
                        "front" => {
                            let Some((frame, places, group)) = fronts.get(index) else { return Ok(None) };
                            selected_banks = BankGroups::new(group, 1);
                            (Some(*frame.graph()), frame.arena().address(),
                                1, PlanPlaces::new(places))
                        }
                        "tail" => {
                            let Some((frame, places)) = tails.get(index) else { return Ok(None) };
                            (Some(*frame.graph()), frame.arena().address(),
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
                            (graph, arena, round.inputs.rows(), PlanPlaces::window(c, window, stage))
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
                            input: round.inputs.live(crate::flash::vocabulary::PLE_INPUT).map_err(|_| modelos_core::gpu::Error::Invalid)?,
                            positions: round.window.is_none().then(|| unsafe { round.inputs.coherent_positions() }) }
                            .emit(sequence, op, layer, rows, operands, &mut compiled)
                    }
                },
            )).map_err(retention_error)?;
            if let Some((at, _)) = vendor_image {
                sequence.finish_stream().map_err(retention_error)?;
                let crate::activation::preparation::ProgramImage::Vendor { copies: bindings, .. } =
                    &mut unsafe { &mut *preparation.cache.get() }[at].1 else { unreachable!() };
                bindings.extend_from_slice(&compiled[..copies.len()]);
                None
            } else {
                let recorded = sequence.finish_template().map_err(retention_error)?;
                Some(unsafe { preparation.retain_and_install(&recorded,
                    &compiled[..copies.len()], key) }?)
            }
        };
        #[cfg(target_os = "linux")]
        if let Some((at, ready)) = vendor_image {
            if ready {
                let crate::activation::preparation::ProgramImage::Vendor { copies: bindings, .. } =
                    &unsafe { &*preparation.cache.get() }[at].1 else { unreachable!() };
                for (binding, copy) in bindings.iter().zip(copies) {
                    unsafe { self.vendor.as_mut().unwrap().patch(binding.stream_index(), *copy) }?;
                }
            }
            return Ok(os_model::program::ProgramBinding::Vendor(slot));
        }
        let bound = unsafe {
            modelos_core::model::program::bind(installed.unwrap(), slot, commands, (copies, &arguments), workers)
        }?;
        let prepared = self.device.as_mut().ok_or(Error::State)?
            .prepare(unsafe { bound.submission(round.operands) });
        if let Err(error) = prepared {
            note(
                b"ROLE_GRAPH_COMPOSED prepare_error serial=",
                &[
                    (b"", self.serial),
                    (b" code=", error as u64),
                ],
            );
            return Err(error);
        }
        Ok(os_model::program::ProgramBinding::Native(bound))
    }
    fn prompt_program(
        &mut self,
        step: &mut Step<'a>,
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<(usize, &'a AtomicU32, &'a AtomicU32)> {
        let layers = self.model.experts().layers() as usize;
        let [seq, flag, flag_a, flag_b] = self.native_execution.flags.get()
            .map(|pointer| unsafe { &*pointer });
        // Every reader of the last body fenced; both workers count from zero.
        for word in [seq, flag, flag_a, flag_b] {
            word.store(0, core::sync::atomic::Ordering::Release);
        }
        let prelude = unsafe { &*self.composition.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
        step.append(Node {
            device: 0,
            op: Op::Gpu,
            after: 0,
        })?;
        if prelude.declared.list().1 != 0 {
            self.borrow_copy(checkout)?;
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
        self.clear_program()?;
        let r = self.native.as_mut().ok_or(Error::State)?;
        if publish {
            if let (Some(window), Some(tail)) = (r.window.filter(|window| !window.self_commits()), r.native_tail.as_mut()) {
                tail.keep = window.accepted_keep()?;
            }
        }
        unsafe { self.filler.finish_prompt_inputs() }?;
        if r.device_plan {
            let error = self.native_execution.readbacks.get()[1];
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
                    rows: r.inputs.rows(),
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
        self.filler.land_swaps(decode);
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
