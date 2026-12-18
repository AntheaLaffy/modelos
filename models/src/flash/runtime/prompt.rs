// SPDX-License-Identifier: MIT
//! Prompt and window rounds on the owner's open Step. Only recording plans
//! live here: every GPU Program uses the OS composer, and a prompt chunk's
//! routing-dependent work is its worker's (`prompt_body`).
use super::*;
use crate::flash::{
    native_moe::GroupTables,
    vocabulary::{BankGroup, BankGroups, GroupPlan, JoinPolicy, PlanPlaces, Vocabulary},
    walk::MAX_LAYERS,
};
use core::{cell::UnsafeCell, mem::MaybeUninit, sync::atomic::AtomicU32};
use modelos_core::{
    image::retained_range,
    gpu::program::{CoherentFlag, CopyOperands},
    resources::{Move, Producer, Release},
};
pub(crate) use prompt_body::PromptBody;
pub(super) struct PromptRound<'a> {
    pub(super) groups: &'a mut [BankGroup<'a>],
    captured: Option<(u32, modelos_core::image::GraphTemplate<'a>, (usize, usize))>,
    pub(super) resident: bool,
    pub(super) device_plan: bool,
    operands: &'a [&'a Mapping],
    pub(super) inputs: NativeInputFrame<'a>,
    pub(super) window: Option<NativeWindowFrame<'a>>,
    pub(super) native_tail: Option<window::NativeTail<'a>>,
    /// Source E-9 batches in the activation's existing charged scratch.
    draft: Option<DraftRound<'a>>,
    fronts: [Option<(NativeMtpFrame<'a>, NativeMtpInput<'a>, &'a modelos_core::image::BankBinding<'a>, Option<u32>)>; MAX_WINDOW],
}
/// Candidate rows and stable source references, owned by the leased slot.
pub(super) struct PreparedRound<'a> {
    pub(super) plan: native_batch::NativeBatch<'a>,
    pub(super) draft: Option<DraftRound<'a>>,
    pub(super) captured: Option<(u32, modelos_core::image::GraphTemplate<'a>, (usize, usize))>,
    pub(super) window: Option<NativeWindowFrame<'a>>,
    pub(super) key: modelos_core::model::graph::TemplateKey,
}
/// A stage's prelude COPY, in the host frame: the operands the owner writes
/// and their actual count, the flag raised by the declared Move, and the Move.
/// The stage's Program waits for the flag.
#[repr(C)]
pub(super) struct PreludeCopies {
    pub(super) done: AtomicU32,
    pub(super) declared: Move,
    list: UnsafeCell<[CopyOperands; 0]>,
}
impl<'a> Composition<'a> {
    /// Stage the COPY Move and its flag. Empty preludes wait on zero;
    /// nonempty preludes wait on the COPY completion's release of one.
    pub(super) fn prelude_copies(
        &self,
        fill: impl FnOnce(&mut [CopyOperands]) -> Result<usize>,
    ) -> Result<CoherentFlag<'a>> {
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
        Ok(flag)
    }
}
impl<'a> FlashSlot<'a> {
    /// Seal against the predecessor's committed tokens and the published Join table.
    pub(super) fn seal_round(
        &mut self, step: &mut Step<'a>, slot: os_model::program::SlotLease<'a, 'a>,
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::BoundProgram<'a, 'a, 'a>> {
        let cpu = unsafe { slot.aliases().extra.as_mut_ptr().cast::<u8>() };
        let PreparedRound { plan, draft, captured, window, key } = unsafe {
            &mut *cpu.add(crate::activation::preparation::StepStorage::new::<PreparedRound<'_>>().frame).cast::<PreparedRound<'a>>()
        };
        let draft = draft.take();
        let captured = *captured;
        let prompt = key.shape == crate::flash::arch::PREFILL_CLASS;
        let solo = key.shape == crate::flash::arch::EXECUTION_CLASS;
        let serial = step.id();
        let started = now_ns();
        for group in plan.groups[..plan.count].iter_mut().filter(|g| !prompt && !g.known) {
            let retained = self.requests[group.work.handle.slot as usize].as_ref().unwrap();
            // Only the preceding Step's returned tokens/history were unknown.
            group.work.token = retained.prompt[group.work.position as usize];
            let mut previous = core::array::from_fn(|i| group.work.position.checked_sub(2 - i as u32)
                .map_or(-1, |at| retained.prompt[at as usize] as i32));
            for row in group.first..group.first + group.rows {
                let token = if row == group.first { group.work.token }
                    else if plan.lookup.is_some() { plan.tokens[row as usize] } else { retained.drafts[(row - group.first - 1) as usize] };
                plan.tokens[row as usize] = token;
                plan.previous[row as usize] = previous;
                previous = [previous[1], token as i32];
            }
        }
        let group = plan.groups[0];
        let (work, bank, reset) = (group.work, group.bank, group.reset);
        let retained = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let frame = self.native_execution;
        let c = self.composition;
        let resident = captured.is_none()
            && self.filler.resident.get() == self.model.experts().layers() * self.model.experts().experts()
            && (0..self.model.experts().layers()).all(|layer| unsafe {
                c.join_bank().layer(layer).strategy == modelos_core::model::join::Strategy::Resident
            });
        let device_plan = resident && !prompt;
        let mut key = *key;
        key.dimensions[3] |= u64::from(resident) << 5;
        let operands = c.operand_mappings();
        let window = *window;
        let inputs = if let Some(window) = window {
            unsafe { window.inputs.stage(&plan.tokens[..plan.rows as usize], frame.layout.window.capacity,
                plan.positions[..plan.rows as usize].iter().copied()) }
        } else {
            unsafe { c.inputs.stage(&retained.prompt[work.position as usize..(work.position + work.count) as usize],
                c.layout().capacity, work.position..work.position + work.count) }
        };
        let rows = inputs.rows();
        let (ple_rows, ple_output) = unsafe { inputs.prepare_ple_with((0..rows).map(|row| if prompt {
            core::array::from_fn(|i| (work.position + row).checked_sub(2 - i as u32)
                .map_or(-1, |p| retained.prompt[p as usize] as i32))
        } else { plan.previous[row as usize] })) };
        let mut native_tail = solo.then(|| window::NativeTail {
            parts: [const { None }; MAX_WINDOW],
            keep: rows,
            generated: 0,
            known: group.known,
            lookup: plan.lookup,
            started,
        });
        if modelos_core::log::trace::ON {
            modelos_core::log::trace::positions(
                b"TRACE_STEP serial=",
                &[
                    (b"", serial),
                    (b" position=", u64::from(work.position)),
                    (b" rows=", u64::from(rows)),
                    (b" bank=", u64::from(bank.selected())),
                    (b" reset=", u64::from(reset)),
                    (b" pool_ns=", self.filler.fills.pool_ns.load(core::sync::atomic::Ordering::Relaxed)),
                    (b" pool_jobs=", self.filler.fills.pool_jobs.load(core::sync::atomic::Ordering::Relaxed)),
                    (b" resident=", u64::from(self.filler.resident.get())),
                ],
            );
            unsafe { modelos_core::log::trace::step_objects(serial, operands) };
        }
        let filler = self.filler;
        let decode = plan.groups[..plan.count].iter().any(|g| !g.known);
        let mut fronts = [const { None }; MAX_WINDOW];
        if let Some(window) = window {
            let residual = window.inputs.residual()?;
            let stride = residual.bytes() / u64::from(rows);
            for group in plan.groups[..plan.count].iter() {
                for j in 0..group.rows {
                    if solo && !group.known && plan.drafts != 0 && j + 1 == group.rows { break; }
                    let row = group.first + j;
                    let position = plan.positions[row as usize];
                    let known = if group.known && j + 1 < group.rows {
                        Some(plan.tokens[(row + 1) as usize])
                    } else { group.answer };
                    let Some(frame) = (unsafe { frame.mtp(Work {
                        position, token: known.unwrap_or(group.work.token), count: 1, ..group.work
                    }, row, 0) }) else { break };
                    // Unknown next tokens stay at the valid owner input until
                    // the GPU head publishes their IDs into the retained token bank.
                    let input = frame.seed_input(residual.sub(u64::from(row) * stride, stride));
                    fronts[row as usize] = Some((frame, input, group.bank, known));
                }
            }
        }
        if let Some(tail) = native_tail.as_mut().filter(|tail| !tail.known) {
            for draft in 0..plan.drafts {
                let Some(part) = (unsafe { frame.mtp(Work {
                    position: work.position + draft, count: 1, ..work
                }, rows + draft, draft) }) else { break };
                tail.parts[draft as usize] = Some(part);
                tail.generated += 1;
            }
        }
        let r = PromptRound {
            groups: &mut plan.groups[..plan.count], captured, resident, device_plan,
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
        } else { ple_output };
        unsafe { filler.start_prompt_inputs(ple_rows, ple_output) }
            .inspect_err(|error| note(b"ROLE_FLASH_PREPARE site=", &[(b"", 2), (b" code=", *error as u64)]))?;
        let bound = self.prepare_prompt_program(&r, slot, key)
            .inspect_err(|error| note(b"ROLE_FLASH_PREPARE site=", &[(b"", 3), (b" code=", *error as u64)]))
            .and_then(|bound| {
                self.prompt_program(step, checkout).inspect_err(|error| note(b"ROLE_FLASH_PREPARE site=", &[(b"", 4), (b" code=", *error as u64)])).and_then(|(layers, flag)| {
                    if r.window.is_some() {
                        // The walk waits for layer 0 and releases the last layer;
                        // it raises each intermediate layer's flag itself.
                        let rows = modelos_core::resources::Rows { first: if r.device_plan { 0 } else { layers as u32 }, count: r.inputs.rows() };
                        let release = unsafe {
                            Release::after_prepare(flag, if r.device_plan { 1 } else { layers as u32 })
                        };
                        step.append(Node {
                            device: 1,
                            op: Op::Cpu { kernel: crate::flash::walk::ROUND, args: step.id(), rows, producer: Producer::NONE, release },
                            after: 0,
                        });
                        if !r.device_plan { self.assist(step); }
                        Ok(())
                    } else {
                        self.prompt_body(r.inputs.rows(), step, layers, flag, checkout).inspect_err(|error| note(b"ROLE_FLASH_PREPARE site=", &[(b"", 5), (b" code=", *error as u64)]))
                    }
                })
                .or_else(|error| { self.clear_program()?; Err(error) })?;
                Ok(bound)
            }).or_else(|error| {
                let _ = self.release_copy();
                unsafe { filler.finish_prompt_inputs() }?;
                Err(error)
            })?;
        for group in r.groups.iter() {
            self.requests[group.work.handle.slot as usize].as_ref().unwrap().reservation.begin_write(group.work.position);
        }
        self.native = Some(r);
        if solo { self.lookup = None; }
        Ok(bound)
    }

    /// Record and bind the compute while the owner still prepares the Step.
    /// All reset COPY dependencies belong to the same initial Step.
    fn prepare_prompt_program(&mut self, round: &PromptRound<'a>, slot: modelos_core::model::program::SlotLease<'a, 'a>, mut key: modelos_core::model::graph::TemplateKey) -> Result<os_model::program::BoundProgram<'a, 'a, 'a>> {
        let c = self.composition;
        let positions = round.inputs.live(crate::flash::vocabulary::NATIVE_WINDOW_STEPS)?.unwrap();
        if round.window.is_none() {
            key.dimensions[4] = u64::from(unsafe { round.inputs.position_rows(positions) }.score_reach());
        }
        let copied = c.prelude_copies(|copies| {
            let mut count = 0;
            for group in round.groups.iter().filter(|group| group.reset) {
                for copy in self.model.native_state().ok_or(Error::Invalid)?.reset(group.bank.selected()) {
                    copies[count] = copy?;
                    count += 1;
                }
            }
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
        let sampled = if round.captured.is_none() && round.window.is_some() { self.sampled_rows(round.groups) } else { 0 };
        key.dimensions[5] = u64::from(sampled);
        let count = round.groups.len();
        let banks = BankGroups::new(round.groups, round.inputs.rows());
        let model = self.model;
        let schema = model.slot_schema(0);
        let ranges = schema.ranges() as usize;
        let arguments = |port: usize| {
            let (row, field) = ((port / (ranges + 7)) as u32, port % (ranges + 7));
            if field < ranges { schema.select(round.groups[round.groups.partition_point(|g| g.first <= row) - 1].bank.selected()).range(field as u32).1 }
            else { banks.row_value(row, field - ranges, model) }
        };
        if let Some(window) = round.window {
            let known = round.native_tail.as_ref().map(|tail| tail.known);
            let seeds = core::array::from_fn(|row| round.fronts[row].as_ref().map(|front| (front.1.token, front.3)));
            unsafe { window.prepare_acceptance(known, seeds, round.native_tail.as_ref().map(|tail| &tail.parts)) };
        }
        // Known inputs consume every row; only verification needs GPU acceptance.
        if let Some(window) = round.window.filter(|w| !w.self_commit && round.native_tail.as_ref().map_or(true, |tail| tail.known)) {
            let keeps = core::array::from_fn::<_, MAX_REQUESTS, _>(|i| round.groups.get(i).map_or(0, |g| g.rows));
            unsafe { window.prepare_banked_commit(banks, &keeps[..count]) }?;
        }
        let frame = self.native_execution;
        let preparation = frame.preparation;
        let (mut commands, relocations) = unsafe { slot.recording_storage(self.windows, self.local) };
        let layers = model.experts().layers() as usize;
        let roles = model.live().roles;
        let operands = round.operands;
        let (start, count) = round.captured.map_or((0, 0), |entry| entry.2);
        let workers = unsafe {
            frame.program_workers(3 * layers, [Ok(copied)], start + count)
        }?;
        let copied = Some(&workers[3 * layers]);
        let copies = unsafe { core::slice::from_raw_parts_mut(
            self.composition.host_pointer(HostBuffer::MtpCopies).cast::<CopyOperands>(),
            self.composition.layout().capacity.div_ceil(64) as usize * 2,
        ) };
        let mut copy_count = 0;
        if let Some(draft) = &round.draft {
            let tokens = &self.requests[round.groups[0].work.handle.slot as usize].as_ref().unwrap().prompt;
            for batch in draft.batches.clone() {
                copies[copy_count..copy_count + 2].copy_from_slice(&unsafe {
                    draft.prepare(batch, &tokens[batch.position as usize + 1..=(batch.position + batch.rows) as usize])
                });
                copy_count += 2;
            }
        }
        let copies = &copies[..copy_count];
        let (cached, mut vendor_image) = unsafe { preparation.template.cached(&key,
            #[cfg(target_os = "linux")] self.vendor.as_mut().map(|v| v as &mut dyn modelos_core::gpu::program::Stream),
            #[cfg(not(target_os = "linux"))] None, copied, copies) }?;
        let installed = if let Some(installed) = cached {
            Some(installed)
        } else if vendor_image.as_ref().is_some_and(|(_, ready)| *ready) { None } else {
            slot.begin_recording();
            let c = self.composition;
            let registry = self.registry;
            // Recording shares the live group tables; replay binds current row data.
            let plan = model.live().plan;
            let port = |va, bytes| retained_range(operands, va, bytes).map_err(|_| Error::Invalid);
            // Resident layers reuse idle staging until their final combine;
            // E-9 only reuses this region after the prompt body drains on GPU.
            let routed = if round.window.is_none() { c.device(DeviceBuffer::Routed) } else if round.resident {
                c.device(DeviceBuffer::StreamRing).head(u64::from(round.inputs.rows())
                    * u64::from(model.live().top_k) * u64::from(model.prompt().weights().geometry().n) * 4)
            } else { port(roles.ymiss.va, roles.ymiss.bytes)? };
            let group_table = if round.device_plan {
                c.device(DeviceBuffer::StreamRing).sub(routed.bytes(), roles.plan.bytes)
            } else if round.window.is_some() { port(roles.plan.va, roles.plan.bytes)? }
                else { c.host(HostBuffer::GroupCounts) };
            let table = |i: usize| group_table.sub(plan.arrays[i] - roles.plan.va, plan.sizes[i]);
            let tables = if layers == 0 { None } else { Some(if round.window.is_some() {
                GroupTables {
                    counts: table(0), starts: table(1), destinations: table(2),
                    tokens: table(3), pointers: table(4),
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
            let mut plans: [MaybeUninit<GroupPlan<'_, 'a>>; MAX_LAYERS] =
                [const { MaybeUninit::uninit() }; MAX_LAYERS];
            // Graphs without retained row layouts are placed once for this recording.
            let layout = |graph: &modelos_core::model::graph::Graph<'_>, rows| -> Result<_> {
                let mut offsets = [0; modelos_core::model::graph::MAX_BUFFERS];
                graph.layout(rows, &mut offsets, &mut [0; modelos_core::model::graph::MAX_BUFFERS])?;
                Ok(offsets)
            };
            let prompt_offsets = round.window.is_none().then(|| layout(&c.graph, round.inputs.rows())).transpose()?;
            let mixed = if round.window.is_none() && layers != 0 {
                let buffer = crate::flash::arch::buffer::EXPERT_Q81;
                Some(c.arena.sub(prompt_offsets.as_ref().unwrap()[buffer as usize], c.graph.buffer_bytes(buffer, round.inputs.rows())?))
            } else { None };
            for l in 0..layers {
                let (mixed, hidden) = match round.window {
                    Some(window) => {
                        let frame = window.layer(l as u32);
                        (frame.buffer(frame.layout.ports.expert_q81, window.inputs.rows(), window.self_commit)?,
                            frame.device.sub(frame.layout.hidden.offset, frame.layout.hidden.bytes))
                    },
                    None => (mixed.unwrap(), c.device(DeviceBuffer::QuantizedHidden)),
                };
                let (strategy, targets) = c.join_ranges(l as u32);
                plans[l].write(GroupPlan {
                    resident: round.resident, device_plan: round.device_plan,
                    table: group_table, routed,
                    slots: c.host(HostBuffer::Slots),
                    groups: tables.unwrap(),
                    mixed, hidden,
                    exchange: Some(if round.window.is_some() { port(roles.x.va, roles.x.bytes)? } else { c.host(HostBuffer::Input) }),
                    join: JoinPolicy { strategy, targets },
                });
            }
            let plans = unsafe {
                core::slice::from_raw_parts(plans.as_ptr().cast::<GroupPlan<'_, 'a>>(), layers)
            };
            let tensors = if round.fronts.iter().any(Option::is_some)
                || round.native_tail.iter().any(|tail| tail.parts.iter().any(Option::is_some)) {
                let mut tensors = [model.draft_tensor(0, operands)?; 10];
                for (i, tensor) in tensors.iter_mut().enumerate().skip(1) {
                    *tensor = model.draft_tensor(i as u32, operands)?;
                }
                Some(tensors)
            } else { None };
            let draft_facts = round.draft.as_ref().map(|draft|
                crate::flash::arch::draft_facts(model, draft.capacity, c.layout().units)).transpose()?;
            let draft_graph = draft_facts.as_ref().map(|facts|
                crate::flash::arch::draft_graph(model, model.prompt().weights().draft_options().unwrap(), true, facts)).transpose()?;
            let draft_offsets = round.draft.iter().flat_map(|draft| draft.batches.clone())
                .map(|batch| layout(&draft_graph.unwrap(), batch.rows)).collect::<Result<Vec<_>>>()?;
            let mtp_offsets = round.fronts.iter().flatten().next().map(|front| &front.0)
                .or_else(|| round.native_tail.as_ref().and_then(|tail| tail.parts.iter().flatten().next()))
                .map(|frame| layout(&frame.graph, 1)).transpose()?;
            let mut sequence = if vendor_image.is_some() {
                #[cfg(target_os = "linux")]
                { modelos_core::gpu::program::Sequence::on_stream(self.vendor.as_mut().unwrap(), workers) }
                #[cfg(not(target_os = "linux"))]
                { unreachable!() }
            } else { commands.record(relocations, workers) };
            sequence.wait_external(3 * layers)?;
            if let (Some((_, template, _)), Some(window)) = (round.captured, round.window) {
                sequence.import_captured(template, |role| {
                    window.inputs.live(role).map_err(|_| modelos_core::gpu::Error::Invalid)?
                        .map(|range| range.address()).ok_or(modelos_core::gpu::Error::Missing)
                }, |sequence| window.captured_outputs(model, registry, operands, sequence))?;
            }
            let mut compiled = Vec::new();
            modelos_core::model::graph::compose_program(
                &model.programs[usize::from(round.window.is_some())], modelos_core::gpu::Error::from,
                |name, layer, index, bind| {
                    use modelos_core::model::graph::Fragment;
                    let mut selected_banks = banks;
                    let (batch, mtp);
                    let mut group = None;
                    let (graph, arena, rows, mut places) = match name {
                        "prompt" if index == 0 => (Some(c.graph), (c.arena.address(), &prompt_offsets.as_ref().unwrap()[..]), round.inputs.rows(), PlanPlaces::new(c)),
                        "draft_setup" | "draft" => {
                            if name == "draft_setup" && index != 0 { return Ok(false); }
                            let Some(draft) = &round.draft else { return Ok(false) };
                            let Some(rows) = draft.batches.clone().nth(index) else { return Ok(false) };
                            batch = draft.record(rows, model, operands);
                            (draft_graph, (batch.arena.address(), &draft_offsets[index][..]), batch.rows, PlanPlaces::new(&batch))
                        }
                        "front" => {
                            let Some((row, (frame, input, bank, _))) = round.fronts.iter().enumerate()
                                .filter_map(|(row, front)| front.as_ref().map(|front| (row, front))).nth(index) else { return Ok(false) };
                            group = Some([BankGroup::new(*bank, row as u32, 1)]);
                            mtp = frame.places(tensors.as_ref().unwrap(), *input);
                            (Some(frame.graph), (frame.arena().address(), &mtp_offsets.as_ref().unwrap()[..]),
                                1, PlanPlaces::new(&mtp))
                        }
                        "tail" => {
                            let Some(frame) = round.native_tail.as_ref().and_then(|tail| tail.parts.iter().flatten().nth(index)) else { return Ok(false) };
                            mtp = frame.places(tensors.as_ref().unwrap(), frame.chain_input());
                            (Some(frame.graph), (frame.arena().address(), &mtp_offsets.as_ref().unwrap()[..]),
                                1, PlanPlaces::new(&mtp))
                        }
                        _ => {
                            let Some(window) = round.window.as_ref().filter(|_| index == 0 && round.captured.is_none())
                                else { return Ok(false) };
                            let (graph, arena, stage) = match name {
                                "inputs" => (Some(*window.inputs.graph()), (window.inputs.arena().address(), window.inputs.offsets()), Stage::Inputs),
                                "layer" => {
                                    let frame = window.layer(layer);
                                    (Some(*frame.graph(window.self_commit)), (frame.arena().address(), frame.offsets(window.self_commit)), Stage::Body { ids: (roles.ids.va, roles.ids.bytes) })
                                }
                                "ple" => (Some(*window.ple()), (window.ple_arena.address(), window.ple_offsets()), Stage::Head),
                                "head" => (Some(window.layout.graphs[1]), (window.head_arena.address(), &window.layout.offsets[1][..]), Stage::Head),
                                "acceptance" => (None, (0, &[][..]), Stage::Head),
                                "commit" if !window.self_commit => {
                                    let banked = round.native_tail.is_none();
                                    if banked { selected_banks.commit_stride = Some(window.layout.capacity + 2); }
                                    (Some(window.layout.graphs[2]), (window.inputs.arena().address(), &[][..]), Stage::Commit { banked })
                                }
                                "commit" => return Ok(false),
                                _ => return Err(modelos_core::gpu::Error::Unsupported),
                            };
                            (graph, arena, round.inputs.rows(), PlanPlaces::window(c, window, stage))
                        }
                    };
                    places.plans = plans;
                    bind(Fragment { graph, arena, rows, places: &places, context: (selected_banks, group) })?;
                    Ok(true)
                },
                |(banks, group), op, layer, rows, operands| {
                    let banks = group.as_ref().map_or(*banks, |group| BankGroups::new(group, 1));
                    if op == "acceptance" {
                        round.window.unwrap().record_acceptance(model, registry, &mut sequence)
                    } else {
                        Vocabulary { model, banks, operands: round.operands, registry, plans, patch_copies: round.window.is_none(),
                            input: round.inputs.live(crate::flash::vocabulary::PLE_INPUT).map_err(|_| modelos_core::gpu::Error::Invalid)?,
                            positions: round.window.is_none().then(|| unsafe { round.inputs.position_rows(positions) }) }
                            .emit(&mut sequence, op, layer, rows, operands, &mut compiled)?;
                        Ok(())
                    }
                },
            )?;
            if let Some(window) = round.window.filter(|_| round.captured.is_none()) {
                // Acceptance and MTP have consumed the known-token seeds.
                // Reuse those cells for the actual sampled logits, under this Step's fence.
                let indexed = registry.role(model.prompt.program_role(crate::flash::native_commit::COPY_KEY))?;
                let logits = window.head_arena.address() + window.layout.offsets[1][crate::flash::arch::decode_head_buffer::LOGITS as usize];
                for row in 0..round.inputs.rows() {
                    let parameters = crate::flash::native_commit::CopyIndexed {
                        output: window.target_host.address() + u64::from(window.layout.capacity + row) * 4,
                        input: logits + u64::from(row) * u64::from(model.image().description().vocab) * 4,
                        elements: 1, index: window.target_host.address() + u64::from(row) * 4, stride: 1,
                    }.parameters();
                    sequence.kernel(indexed.resources(), indexed.template(), parameters.bytes(), [1,1,1], [256,1,1], 0, None, indexed.vendor)?;
                }
                // Rows drawn on the host: their whole FP32 logits row, under this Step's fence.
                let bytes = u64::from(model.image().description().vocab) * 4;
                for row in (0..MAX_WINDOW as u64).filter(|row| sampled >> row & 1 != 0) {
                    sequence.copy(logits + row * bytes, window.logits_host.address() + row * bytes, bytes as u32, None, None)?;
                }
            }
            unsafe { preparation.template.finish_recording(sequence, &compiled[..copies.len()], &mut vendor_image, key) }?
        };
        if vendor_image.is_some() {
            return Ok(os_model::program::BoundProgram::vendor(slot));
        }
        let bound = unsafe {
            modelos_core::model::program::bind(installed.unwrap(), slot, commands, (copies, &arguments), workers)
        }?;
        self.device.as_mut().ok_or(Error::State)?.prepare(unsafe { bound.submission(round.operands) });
        Ok(bound)
    }
    fn prompt_program(
        &mut self,
        step: &mut Step<'a>,
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<(usize, &'a AtomicU32)> {
        let layers = self.model.experts().layers() as usize;
        let [seq, flag, flag_a, flag_b] = self.native_execution.flags.get()
            .map(|pointer| unsafe { &*pointer });
        // Every reader of the last body fenced; both workers count from zero.
        for word in [seq, flag, flag_a, flag_b] {
            word.store(0, core::sync::atomic::Ordering::Release);
        }
        self.filler.fills.walked.store(0, core::sync::atomic::Ordering::Release);
        let prelude = unsafe { &*self.composition.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
        step.append(Node {
            device: 0,
            op: Op::Gpu,
            after: 0,
        });
        if prelude.declared.list().1 != 0 {
            self.borrow_copy(checkout)?;
            step.append(Node {
                device: 2,
                op: Op::Move { plan: &prelude.declared },
                after: 0,
            });
        }
        Ok((layers, flag))
    }
}



#[path = "prompt_body.rs"]
mod prompt_body;

#[path = "window.rs"]
pub(super) mod window;

#[path = "native_batch.rs"]
pub(super) mod native_batch;
#[path = "native_state.rs"]
mod native_state;
#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
