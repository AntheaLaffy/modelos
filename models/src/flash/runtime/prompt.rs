// SPDX-License-Identifier: MIT
//! Prompt and window rounds on the owner's open Step. Only recording plans
//! live here: every GPU Program uses the OS composer, and a prompt chunk's
//! routing-dependent work is its worker's (`prompt_body`).
use super::*;
use crate::flash::{
    expert::CpuExchange,
    native_moe::{DeclaredGroups, GroupTables, GroupWork},
    vocabulary::{BankGroup, BankGroups, GroupPlan, PlanPlaces, Vocabulary},
    walk::MAX_LAYERS,
};
use core::{cell::UnsafeCell, mem::MaybeUninit, sync::atomic::AtomicU32};
use modelos_core::{
    image::{retained_range, activation::resources::ProgramImage},
    gpu::program::{CoherentFlag, CopyOperands, CopySlot},
    memory::state::transfer::MappedRange,
    resources::{Move, Producer, Release},
};
pub(crate) use prompt_body::PromptBody;
pub(super) struct PromptRound<'a> {
    groups: [Option<native_batch::Group>; MAX_REQUESTS],
    captured: Option<(u32, modelos_core::image::GraphTemplate<'a>, (usize, usize))>,
    device_plan: bool,
    operands: &'a [&'a Mapping],
    inputs: NativeInputFrame<'a>,
    pub(super) window: Option<NativeWindowFrame<'a>>,
    native_tail: Option<window::NativeTail<'a>>,
    /// Source E-9 batches in the activation's existing charged scratch.
    draft: Option<DraftRound<'a>>,
    fronts: [Option<(NativeMtpFrame<'a>, NativeMtpInput<'a>, &'a modelos_core::image::BankBinding<'a>, Option<u32>)>; MAX_WINDOW],
}
/// Candidate rows and stable source references, owned by the leased slot.
pub(super) struct PreparedRound<'a> {
    plan: native_batch::NativeBatch,
    draft: Option<DraftRound<'a>>,
    captured: Option<(u32, modelos_core::image::GraphTemplate<'a>, (usize, usize))>,
    round: modelos_core::engine::policy::StepRound,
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
    pub(super) fn next_drafts(&self, work: Work) -> Option<u32> {
        let r = self.native.as_ref()?;
        let g = r.groups.iter().flatten().find(|g| g.work.handle == work.handle)?;
        (work.position == g.work.position + if g.known { g.rows } else { 1 }).then(||
            r.native_tail.as_ref().map_or(0, |tail| if tail.generated == self.model.live().draft.max_drafts { tail.generated } else { 0 }))
    }
    pub(super) fn prepare_rows(
        &self, batch: &[Work], intent: modelos_core::engine::policy::batch::BatchIntent<'_>,
        slot: &os_model::program::SlotLease<'a, 'a>,
    ) -> Result<()> {
        use modelos_core::engine::policy::StepRound;
        let prompt = intent.round == StepRound::Prefill;
        let solo = intent.round == StepRound::Window;
        let passes = intent.request_passes().next().unwrap();
        let plan = self.native_row_plan(batch, intent.round, passes[0].target_rows,
            passes.get(1).map_or(0, |p| p.target_rows - passes[0].target_rows))?;
        let work = plan.groups[0].unwrap().work;
        let retained = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let draft = if prompt && self.model.composed_draft_declared() {
            let window = self.model.window_cells;
            let first_needed = if window > 0 { (retained.count as u64).saturating_sub(window.saturating_add(64)) } else { 0 };
            unsafe { self.composition.draft_round(self.model, work, first_needed) }?
        } else { None };
        let frame = self.native_execution;
        let captured = if solo && plan.groups[0].unwrap().bank == 0 {
            unsafe { &*frame.captured.get() }.get((plan.rows - 1) as usize).copied().flatten()
        } else { None };
        unsafe {
            let cpu = slot.aliases().extra.as_mut_ptr().cast::<u8>();
            cpu.add(crate::activation::preparation::StepStorage::new::<PreparedRound<'_>>().frame)
                .cast::<PreparedRound<'a>>().write(PreparedRound { plan, draft, captured, round: intent.round });
        }
        Ok(())
    }
    /// Seal against the predecessor's committed tokens and the published Join table.
    pub(super) fn seal_round(
        &mut self, step: &mut Step<'a>, slot: os_model::program::SlotLease<'a, 'a>,
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::BoundProgram<'a, 'a, 'a>> {
        use modelos_core::engine::policy::StepRound;
        let cpu = unsafe { slot.aliases().extra.as_mut_ptr().cast::<u8>() };
        let PreparedRound { mut plan, draft, captured, round } = unsafe {
            cpu.add(crate::activation::preparation::StepStorage::new::<PreparedRound<'_>>().frame).cast::<PreparedRound<'a>>().read()
        };
        let prompt = round == StepRound::Prefill;
        let solo = round == StepRound::Window;
        let serial = step.id();
        let started = now_ns();
        for group in plan.groups.iter_mut().flatten().filter(|g| !prompt && !g.known) {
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
        let group = plan.groups[0].unwrap();
        let (work, bank, reset) = (group.work, group.bank, group.reset);
        let retained = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let frame = self.native_execution;
        let c = self.composition;
        let device_plan = captured.is_none() && !prompt
            && self.filler.resident.get() == self.model.experts().layers() * self.model.experts().experts()
            && (0..self.model.experts().layers()).all(|layer| unsafe {
                c.join_bank().layer(layer).strategy == modelos_core::model::join::Strategy::Resident
            });
        let generated = if solo && !plan.groups[0].unwrap().known && frame.layout.mtp.is_some() { plan.drafts } else { 0 };
        let draft_shape = if solo { (generated, 0) } else { draft.as_ref().map_or((0, 0), |d| (d.capacity, d.rows)) };
        let mut key = modelos_core::model::graph::TemplateKey {
            image: frame.preparation().image,
            shape: if prompt { crate::flash::arch::PREFILL_CLASS } else if solo { crate::flash::arch::EXECUTION_CLASS } else { crate::flash::arch::SLOTS_CLASS },
            mask: u32::MAX, dimensions: [0; 20],
        };
        key.dimensions[..4].copy_from_slice(&[u64::from(plan.rows),
            u64::from(draft_shape.0) | (u64::from(draft_shape.1) << 32),
            captured.map_or(0, |entry| u64::from(entry.0) + 1),
            u64::from(solo && plan.rows == 1) | ((if prompt { 2 } else { u64::from(device_plan) }) << 1)
                | (u64::from(solo) << 3) | (u64::from(solo && plan.rows > 1 && plan.groups[0].unwrap().known) << 4)]);
        let operands = c.operand_mappings();
        let (inputs, window) = if !prompt {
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
            (unsafe { c.prompt_inputs(self.model, &retained.prompt[..retained.count], work.position, work.count) }?, None)
        };
        let rows = inputs.rows();
        let ple = unsafe { inputs.prepare_ple_with((0..rows).map(|row| if prompt {
            core::array::from_fn(|i| (work.position + row).checked_sub(2 - i as u32)
                .map_or(-1, |p| retained.prompt[p as usize] as i32))
        } else { plan.previous[row as usize] })) };
        let mut native_tail = if solo {
            Some(window::NativeTail {
                parts: [const { None }; MAX_WINDOW],
                keep: rows,
                generated: 0,
                known: (work.position as usize) < retained.count,
                lookup: plan.lookup,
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
        let decode = plan.groups.iter().flatten().any(|g| !g.known);
        self.serial = serial;
        let mut fronts = [const { None }; MAX_WINDOW];
        if let Some(window) = window {
            let residual = window.inputs().residual()?;
            let stride = residual.bytes() / u64::from(rows);
            for group in plan.groups.iter().flatten() {
                for j in 0..group.rows {
                    if solo && !group.known && plan.drafts != 0 && j + 1 == group.rows { break; }
                    let row = group.first + j;
                    let position = plan.positions[row as usize];
                    let input = NativeMtpInput { residual: residual.sub(u64::from(row) * stride, stride),
                        token: window.target_host.sub(u64::from(row) * 4, 4) };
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
            for draft in 0..plan.drafts {
                let Some(part) = (unsafe { frame.mtp(Work {
                    position: work.position + draft, count: 1, ..work
                }, rows + draft, draft) }) else { break };
                tail.parts[draft as usize] = Some(part);
                tail.generated += 1;
            }
        }
        let r = PromptRound {
            groups: plan.groups, captured, device_plan,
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
        let prepared = self.prepare_prompt_program(&r, slot, key)
            .and_then(|bound| {
                let appended = self.prompt_program(step, checkout).and_then(|(layers, seq, flag)| {
                    if r.window.is_some() {
                        // The walk waits for layer 0 and releases the last layer;
                        // it raises each intermediate layer's flag itself.
                        let rows = modelos_core::resources::Rows { first: 0, count: r.inputs.rows() };
                        let producer = if r.device_plan { Producer::NONE } else {
                            unsafe { Producer::after_prepare(seq, 1) }
                        };
                        let release = unsafe {
                            Release::after_prepare(flag, if r.device_plan { 1 } else { layers as u32 })
                        };
                        self.walk_round = self.walk_round.wrapping_add(1);
                        let args = u64::from(self.walk_round) << 16 | if r.device_plan { 0 } else { layers as u64 };
                        step.append(Node {
                            device: 1,
                            op: Op::Cpu { kernel: crate::flash::walk::ROUND, args, rows, producer, release },
                            after: 0,
                        })?;
                        if !r.device_plan { self.assist(step, args)?; }
                        Ok(())
                    } else { self.prompt_body(r.inputs.rows(), step, layers, flag, checkout) }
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
                for group in r.groups.iter().flatten() {
                    self.request(group.work)?.reservation.begin_write(serial, group.work.position);
                }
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
    fn prepare_prompt_program(&mut self, round: &PromptRound<'a>, slot: modelos_core::model::program::SlotLease<'a, 'a>, key: modelos_core::model::graph::TemplateKey) -> Result<os_model::program::BoundProgram<'a, 'a, 'a>> {
        let c = self.composition;
        let copied = c.prelude_copies(|copies| {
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
            unsafe { window.prepare_acceptance(known, seeds, round.native_tail.as_ref().map(|tail| &tail.parts)) };
        }
        // Known inputs consume every row; only verification needs GPU acceptance.
        if let Some(window) = round.window.filter(|w| !w.self_commits() && round.native_tail.as_ref().map_or(true, |tail| tail.known)) {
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
        let cached = unsafe { preparation.cached(&key, {
            #[cfg(target_os = "linux")] { self.vendor.is_some() }
            #[cfg(not(target_os = "linux"))] { false }
        }) };
        let (cached, mut vendor_image): (_, Option<(&mut Vec<CopySlot>, bool)>) = match cached {
            Some((_, ProgramImage::Native(program))) => (Some(&**program), None),
            #[cfg(target_os = "linux")]
            Some((at, ProgramImage::Vendor(bindings))) =>
                (None, Some((bindings, unsafe { self.vendor.as_mut().unwrap().select(at as u64 + 1, copied) }?))),
            _ => (None, None),
        };
        let copies = unsafe { core::slice::from_raw_parts_mut(
            self.composition.host_pointer(HostBuffer::MtpCopies).cast::<CopyOperands>(),
            self.composition.layout().capacity.div_ceil(64) as usize * 2,
        ) };
        let mut copy_count = 0;
        if let Some(draft) = &round.draft {
            for batch in draft.batches.clone() {
                copies[copy_count..copy_count + 2].copy_from_slice(&unsafe { draft.prepare(batch) });
                copy_count += 2;
            }
        }
        let copies = &copies[..copy_count];
        let installed = if let Some(installed) = cached {
            Some(installed)
        } else if vendor_image.as_ref().is_some_and(|(_, ready)| *ready) { None } else {
            slot.begin_recording();
            let batches: Vec<_> = round.draft.iter().flat_map(|draft| draft.batches.clone()
                .map(move |batch| draft.record(batch, model, operands))).collect();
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
            let tensors = if round.fronts.iter().any(Option::is_some)
                || round.native_tail.iter().any(|tail| tail.parts.iter().any(Option::is_some)) {
                let mut tensors = [model.draft_tensor(0, operands)?; 10];
                for (i, tensor) in tensors.iter_mut().enumerate().skip(1) {
                    *tensor = model.draft_tensor(i as u32, operands)?;
                }
                Some(tensors)
            } else { None };
            let fronts: Vec<_> = round.fronts.iter().enumerate().filter_map(|(row, front)| front.as_ref()
                .map(|(frame, input, bank, _)| (frame, frame.places(tensors.as_ref().unwrap(), *input),
                    [BankGroup { bank: *bank, first: row as u32, rows: 1 }])))
                .collect();
            let tails = round.native_tail.iter().flat_map(|tail| tail.parts.iter().flatten())
                .map(|frame| (frame, frame.places(tensors.as_ref().unwrap(), frame.chain_input())))
                .collect::<Vec<_>>();
            let draft_facts = round.draft.as_ref().map(|draft|
                crate::flash::arch::draft_facts(model, draft.capacity, c.layout().units)).transpose()?;
            let draft_graph = draft_facts.as_ref().map(|facts|
                crate::flash::arch::draft_graph(model, model.prompt().weights().draft_options().unwrap(), true, facts)).transpose()?;
            // Graphs without retained row layouts are placed once for this recording.
            let layout = |graph: &modelos_core::model::graph::Graph<'_>, rows| -> Result<_> {
                let mut offsets = [0; modelos_core::model::graph::MAX_BUFFERS];
                graph.layout(rows, &mut offsets)?;
                Ok(offsets)
            };
            let prompt_offsets = round.window.is_none().then(|| layout(&c.graph, round.inputs.rows())).transpose()?;
            let draft_offsets = batches.iter().map(|batch| layout(&draft_graph.unwrap(), batch.rows)).collect::<Result<Vec<_>>>()?;
            let mtp_offsets = fronts.first().map(|(frame, _, _)| *frame).or_else(|| tails.first().map(|(frame, _)| *frame))
                .map(|frame| layout(frame.graph(), 1)).transpose()?;
            let head_offsets = round.window.as_ref().map(|window| layout(window.head(), round.inputs.rows())).transpose()?;
            let mut sequence = if vendor_image.is_some() {
                #[cfg(target_os = "linux")]
                { modelos_core::gpu::program::Sequence::on_stream(self.vendor.as_mut().unwrap()) }
                #[cfg(not(target_os = "linux"))]
                { unreachable!() }
            } else { commands.record(relocations, workers) };
            if let Some(flag) = copied { sequence.wait_external(flag)?; }
            if let (Some((_, template, _)), Some(window)) = (round.captured, round.window) {
                sequence.import_captured(template, |role| {
                    window.inputs().live(role).map_err(|_| modelos_core::gpu::Error::Invalid)?
                        .map(|range| range.address()).ok_or(modelos_core::gpu::Error::Missing)
                }, |sequence| window.captured_outputs(model, registry, operands, sequence))?;
            }
            let mut compiled = Vec::new();
            sequence.append(|sequence| modelos_core::model::graph::compose_program(
                &model.programs[usize::from(round.window.is_some())], modelos_core::gpu::Error::from,
                |name, layer, index| {
                    use modelos_core::model::graph::Fragment;
                    let mut selected_banks = banks;
                    let (graph, arena, rows, mut places) = match name {
                        "prompt" if index == 0 => (Some(c.graph), (c.arena.address(), &prompt_offsets.as_ref().unwrap()[..]), round.inputs.rows(), PlanPlaces::new(c)),
                        "draft_setup" | "draft" => {
                            let Some(batch) = batches.get(if name == "draft_setup" { 0 } else { index })
                                .filter(|_| name != "draft_setup" || index == 0) else { return Ok(None) };
                            (draft_graph, (batch.arena.address(), &draft_offsets[if name == "draft_setup" { 0 } else { index }][..]), batch.rows, PlanPlaces::new(batch))
                        }
                        "front" => {
                            let Some((frame, places, group)) = fronts.get(index) else { return Ok(None) };
                            selected_banks = BankGroups::new(group, 1);
                            (Some(*frame.graph()), (frame.arena().address(), &mtp_offsets.as_ref().unwrap()[..]),
                                1, PlanPlaces::new(places))
                        }
                        "tail" => {
                            let Some((frame, places)) = tails.get(index) else { return Ok(None) };
                            (Some(*frame.graph()), (frame.arena().address(), &mtp_offsets.as_ref().unwrap()[..]),
                                1, PlanPlaces::new(places))
                        }
                        _ => {
                            let Some(window) = round.window.as_ref().filter(|_| index == 0 && round.captured.is_none())
                                else { return Ok(None) };
                            let (graph, arena, stage) = match name {
                                "inputs" => (Some(*window.inputs().graph()), (window.inputs().arena().address(), window.inputs().offsets()), Stage::Inputs),
                                "layer" => {
                                    let frame = window.layer(layer).map_err(|_| modelos_core::gpu::Error::Invalid)?;
                                    (Some(*frame.graph()), (frame.arena().address(), &frame.offsets[..]), Stage::Body { ids: (roles.ids.va, roles.ids.bytes) })
                                }
                                "ple" => (Some(*window.ple()), (window.ple_arena().address(), window.ple_offsets()), Stage::Head),
                                "head" => (Some(*window.head()), (window.head_arena().address(), &head_offsets.as_ref().unwrap()[..]), Stage::Head),
                                "acceptance" => (None, (0, &[][..]), Stage::Head),
                                "commit" if !window.self_commits() => {
                                    let banked = round.native_tail.is_none();
                                    if banked { selected_banks = banks.for_commit(window.layout().capacity); }
                                    (Some(*window.commit()), (window.inputs().arena().address(), &[][..]), Stage::Commit { banked })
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
            ))?;
            if let Some((bindings, _)) = vendor_image.as_mut() {
                sequence.finish_stream()?;
                bindings.extend_from_slice(&compiled[..copies.len()]);
                None
            } else {
                let recorded = sequence.finish_template()?;
                Some(unsafe { preparation.retain_and_install(&recorded,
                    &compiled[..copies.len()], key) }?)
            }
        };
        #[cfg(target_os = "linux")]
        if let Some((bindings, ready)) = vendor_image {
            if ready {
                for (binding, copy) in bindings.iter().zip(copies) {
                    unsafe { self.vendor.as_mut().unwrap().patch(binding.stream_index(), *copy) }?;
                }
            }
            return Ok(os_model::program::BoundProgram::vendor(slot));
        }
        let bound = unsafe {
            modelos_core::model::program::bind(installed.unwrap(), slot, commands, (copies, &arguments), workers)
        }?;
        self.device.as_mut().ok_or(Error::State)?.prepare(unsafe { bound.submission(round.operands) })?;
        Ok(bound)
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
        self.clear_program()?;
        unsafe { self.filler.finish_prompt_inputs() }?;
        if proof.succeeded() {
            let r = self.native.as_mut().ok_or(Error::State)?;
            if let (Some(window), Some(tail)) = (r.window.filter(|window| !window.self_commits()), r.native_tail.as_mut()) {
                tail.keep = window.accepted_keep()?;
            }
            if r.device_plan {
                let error = self.native_execution.readbacks.get()[1];
                if unsafe { &*error.cast::<AtomicU32>() }.swap(0, core::sync::atomic::Ordering::AcqRel) != 0 {
                    return Err(Error::Engine);
                }
            }
            self.publish_native_batch(&proof, out)?;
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
        for group in r.groups.iter().flatten() {
            unsafe { self.request(group.work)?.reservation.release_writer_after_fence() };
        }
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
