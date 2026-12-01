// SPDX-License-Identifier: MIT
//! Native body adapter for the existing composed-round controller. Sources,
//! Join, CPU Ops, recording storage and drainage stay on the same open Step.
use super::*;
use modelos_core::model::graph::Places;
pub(super) struct NativeTail<'a> {
    pub(super) frame: Option<NativeMtpFrame<'a>>,
    pub(super) input: Option<NativeMtpInput<'a>>,
    pub(super) drafts: u32,
    pub(super) keep: u32,
    pub(super) caught: u32,
    pub(super) generated: u32,
    pub(super) known: bool,
    pub(super) lookup: Option<usize>,
    pub(super) started: u64,
}
impl<'a> FlashSlot<'a> {
    pub(super) unsafe fn prepare_native_body_grouped(
        &mut self,
        frame: NativeWindowFrame<'a>,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        owned: bool,
        banked: Option<native_batch::NativeBatch>,
    ) -> Result<usize> {
        if nodes.is_empty()
            || self.program.is_some()
            || self.native.is_some()
            || self.round.is_some()
        {
            return Err(Error::State);
        }
        if !owned {
            self.native_untracked()?;
        }
        let work = if let Some(plan) = banked.as_ref() {
            plan.first().work
        } else {
            *batch
                .first()
                .filter(|_| batch.len() == 1)
                .ok_or(Error::Invalid)?
        };
        let request = self.slot(work)?;
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        // The engine publishes Work.token only when an output is emitted.
        // Known prompt rows, including their final sampled input, come from
        // this Request's retained immutable tokens throughout prefill.
        let token = if (work.position as usize) < r.count {
            r.prompt[work.position as usize]
        } else {
            work.token
        };
        if (!owned && frame.inputs().rows() != work.count)
            || frame.inputs().position() != work.position
            || frame.inputs().tokens().first().copied() != Some(token)
        {
            return Err(Error::Invalid);
        }
        if work.position != r.frontier || r.packet_cursor != 0 {
            return Err(Error::State);
        }
        let reset = banked
            .as_ref()
            .map_or(r.bank.is_none(), |p| p.first().reset);
        let bank = banked
            .as_ref()
            .map_or(r.bank.unwrap_or(0), |p| p.first().bank);
        if reset && r.frontier != 0 {
            return Err(Error::State);
        }
        self.state_bank(bank).ok_or(Error::State)?;
        self.resident.as_ref().ok_or(Error::State)?;
        let c = self.composition.ok_or(Error::State)?;
        let operands = c.retain_mappings(
            self.mappings,
            self.pool_mappings.map_or(&[], |maps| maps.get()),
        )?;
        let previous = core::array::from_fn(|i| {
            work.position
                .checked_sub(2 - i as u32)
                .map_or(-1, |at| r.prompt[at as usize] as i32)
        });
        let inputs = if let Some(plan) = banked.as_ref() {
            frame.inputs().prepare_ple_with(
                self.model(),
                plan.previous[..plan.rows as usize].iter().copied(),
            )?
        } else {
            frame.inputs().prepare_ple(self.model(), previous)?
        };
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let copied = if reset && !owned {
            self.round_copies(None, &[0], &mut copies)?
        } else {
            0
        };
        let filler = self.filler.ok_or(Error::State)?;
        filler.open_round(false, false, false);
        let source =
            filler.prepare_prompt_inputs(self.model(), inputs.ple_rows, inputs.ple_output)?;
        if modelos_core::log::trace::ON {
            // The diagnostic trace (off by default): this Step's window, then
            // every Object its Programs read or write through its operands.
            modelos_core::log::trace::positions(
                b"TRACE_STEP serial=",
                &[
                    (b"", serial),
                    (b" owner=", self.activation_id),
                    (b" position=", u64::from(work.position)),
                    (b" rows=", u64::from(frame.inputs().rows())),
                    (b" bank=", bank as u64),
                    (b" reset=", u64::from(reset)),
                ],
            );
            modelos_core::log::trace::step_objects(serial, self.activation_id, operands);
        }
        self.native = Some(PromptRound {
            batch,
            banked,
            operands,
            request,
            bank,
            rows: frame.inputs().rows(),
            position: work.position,
            inputs: None,
            window: Some(frame),
            native_tail: None,
            owned,
            reset,
            copies,
            copied,
            reset_at: 0,
            phase: Phase::Inputs,
            layer: 0,
            group: 0,
            cpu: 0,
            group_rows: None,
            source: Some(source),
            fill: None,
            ring: 0,
            transfer: None,
            staged: false,
            compute: None,
            sequence: 0,
            quantized: false,
            mtp: 0,
            mtp_end: 0,
            first_needed: 0,
            draft: None,
            conversation_saves: [const { None }; MAX_REQUESTS],
            conversation_next: 0,
            after_save: None,
        });
        self.serial = serial;
        node(nodes, 1, source)?;
        Ok(1)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn prepare_native_window_inner(
        &mut self,
        window: NativeWindowFrame<'a>,
        mtp: Option<NativeMtpFrame<'a>>,
        drafts: u32,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        owned: bool,
    ) -> Result<usize> {
        let work = *batch
            .first()
            .filter(|_| batch.len() == 1)
            .ok_or(Error::Invalid)?;
        let r = self.requests[self.slot(work)?]
            .as_ref()
            .ok_or(Error::State)?;
        let known = (work.position as usize) < r.count;
        if drafts > MAX_WINDOW as u32
            || mtp.as_ref().is_none_or(|f| drafts > f.layout().outputs) && drafts != 0
            || known
                && (work.position as usize)
                    .checked_add(work.count as usize)
                    .is_none_or(|end| end > r.count)
        {
            return Err(Error::Invalid);
        }
        let n = self.prepare_native_body_grouped(window, batch, serial, nodes, owned, None)?;
        self.native.as_mut().ok_or(Error::State)?.native_tail = Some(NativeTail {
            frame: mtp,
            input: None,
            drafts,
            keep: 0,
            caught: 0,
            generated: 0,
            known,
            lookup: None,
            started: now_ns(),
        });
        self.filler.ok_or(Error::State)?.open_round(true, !known, false);
        Ok(n)
    }
    pub(super) fn native_after_head(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let window = r.window.ok_or(Error::State)?;
        let tail = r.native_tail.as_mut().ok_or(Error::State)?;
        tail.keep = if tail.known {
            r.rows
        } else {
            // Target readback is fenced; the inputs are one target input then the verified drafts.
            let vocab = self.model().image().description().vocab;
            crate::verify::accepted_prefix(&window.inputs().tokens()[1..], unsafe {
                window.target_tokens(vocab)
            }?)
            .map_err(|_| Error::Invalid)?
        };
        if window.self_commits() {
            self.native_next_mtp(r, nodes)
        } else {
            r.phase = Phase::NativeCommit;
            self.prompt_program(r, 1 << S::COMMIT, &[], nodes)
        }
    }
    pub(super) fn native_next_mtp(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let window = r.window.ok_or(Error::State)?;
        let tail = r.native_tail.as_mut().ok_or(Error::State)?;
        let fronts = if tail.drafts == 0 {
            tail.keep
        } else {
            tail.keep - 1
        };
        if tail.frame.is_none() || tail.caught >= fronts && tail.generated >= tail.drafts {
            r.phase = Phase::NativeComplete;
            return Ok(RoundStage::COMPLETE);
        }
        let front = tail.caught < fronts;
        let row = if front { tail.caught } else { tail.keep - 1 };
        let mut frame = tail.frame.take().ok_or(Error::State)?;
        let (position, input) = if front || tail.generated == 0 {
            NativeMtpInput::from_target(&window, row)?
        } else {
            (
                r.position
                    .checked_add(tail.keep - 1)
                    .and_then(|p| p.checked_add(tail.generated))
                    .ok_or(Error::Capacity)?,
                frame.chain_input()?,
            )
        };
        // Work.token is admission metadata. The explicit GPU target/chain
        // token view is authoritative for the original embedding branch.
        let request = self.requests[r.request].as_ref().ok_or(Error::State)?;
        let next = r
            .position
            .checked_add(row)
            .and_then(|p| p.checked_add(1))
            .ok_or(Error::Capacity)?;
        let known_next =
            (tail.known && (front || tail.generated == 0) && (next as usize) < request.count)
                .then(|| request.prompt[next as usize]);
        let token = match known_next {
            Some(token) => token,
            None => unsafe { window.target_tokens(self.model().image().description().vocab) }?
                [row as usize],
        };
        let work = Work {
            position,
            token,
            count: 1,
            ..r.batch[0]
        };
        frame =
            unsafe { frame.advance(self.model(), work, if front { 0 } else { tail.generated }) }?;
        tail.input = Some(if known_next.is_some() {
            frame.seed_input(input.residual)?
        } else {
            input
        });
        tail.frame = Some(frame);
        r.phase = if front {
            Phase::NativeFront
        } else {
            Phase::NativeDraft
        };
        self.prompt_program(r, u32::MAX, &[], nodes)
    }
    /// The window's body as one Program beside the walk (docs/design.md §5,
    /// "Flash expert dependencies"): each layer publishes its routing and
    /// expert input on `seq`, its groups wait on `flag_a` for the walk's
    /// tables and its combine on `flag` for the CPU share, each at the
    /// layer's step + 1. The walk is one Op for every layer and each helper
    /// one Op, as in a captured window.
    pub(super) fn native_body(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        use crate::flash::{
            expert::CpuExchange,
            native_moe::{DeclaredGroups, GroupTables, GroupWork},
            program::{flag_of, locate},
            walk::{ASSIST, MAX_LAYERS, ROUND},
        };
        use core::sync::atomic::{AtomicU32, Ordering};
        use modelos_core::{
            gpu::program::CoherentFlag,
            model::MAX_CACHE_CHUNKS,
            resources::{Producer, Release, Rows},
        };
        let model = self.model();
        let layers = model.experts().layers() as usize;
        let helpers = self.cpu.as_ref().map_or(0, CpuRings::helpers);
        if layers == 0 || layers > MAX_LAYERS || nodes.len() < 2 + helpers {
            return Err(Error::Capacity);
        }
        let window = r.window.ok_or(Error::State)?;
        let c = self.composition.ok_or(Error::State)?;
        let (roles, plan) = (model.live().roles, model.live().plan);
        let mappings = self.mappings;
        let word = |va| -> Result<&'a AtomicU32> {
            Ok(unsafe { &*ram_view(mappings, va, 4)?.cast::<AtomicU32>() })
        };
        if r.reset {
            self.uploaded.set(true);
        }
        // Every reader of the last body fenced; the walk counts from zero.
        for va in [roles.seq.va, roles.flag.va, roles.flag_a.va, roles.flag_b.va] {
            word(va)?.store(0, Ordering::Release);
        }
        let operands = r.operands;
        let port = |va, bytes| locate(operands, va, bytes).map_err(|_| Error::Invalid);
        let x = port(roles.x.va, roles.x.bytes)?;
        let ymiss = port(roles.ymiss.va, roles.ymiss.bytes)?;
        let table = |i: usize| port(plan.arrays[i], plan.sizes[i]);
        let tables = GroupTables {
            counts: table(0)?,
            starts: table(1)?,
            destinations: table(2)?,
            tokens: table(3)?,
            pointers: table(4)?,
        };
        let mut sources: [MaybeUninit<MappedRange<'a>>; MAX_CACHE_CHUNKS + 1] =
            [const { MaybeUninit::uninit() }; MAX_CACHE_CHUNKS + 1];
        let resident = self
            .resident
            .as_ref()
            .ok_or(Error::State)?
            .fixed_ranges(&mut sources[..MAX_CACHE_CHUNKS])?;
        // Routing selects either half without changing the retained command.
        sources[resident].write(c.device(DeviceBuffer::StreamRing)?);
        let sources = unsafe {
            core::slice::from_raw_parts(sources.as_ptr().cast::<MappedRange<'a>>(), resident + 1)
        };
        let flag = |va, layer: usize| {
            flag_of(operands, va, layer as u32 + 1).map_err(|_| Error::Invalid)
        };
        let mut flags: [MaybeUninit<[CoherentFlag<'a>; 3]>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        let mut groups: [MaybeUninit<DeclaredGroups<'_, 'a, 'a>>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        for l in 0..layers {
            flags[l].write([
                flag(roles.seq.va, l)?,
                flag(roles.flag_a.va, l)?,
                flag(roles.flag.va, l)?,
            ]);
            groups[l].write(
                unsafe { DeclaredGroups::new(model, l as u32, r.rows, sources, tables) }
                    .map_err(|_| Error::Invalid)?,
            );
        }
        // Every element below `layers` is initialized above; none needs Drop.
        let flags = unsafe {
            core::slice::from_raw_parts(flags.as_ptr().cast::<[CoherentFlag<'a>; 3]>(), layers)
        };
        let groups = unsafe {
            core::slice::from_raw_parts(groups.as_ptr().cast::<DeclaredGroups<'_, 'a, 'a>>(), layers)
        };
        let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        for (l, groups) in groups.iter().enumerate() {
            // The groups write the routed rows into the walk's `ymiss`,
            // beside the CPU share; the combine reads them both there.
            let work = GroupWork {
                output: ymiss,
                ..window.layer(l as u32)?.group_work(false, true)?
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
                table: c.host(HostBuffer::Bounds)?,
                routed: ymiss,
                slots: c.host(HostBuffer::Slots)?,
                ops: core::slice::from_ref(&ops[l]),
                exchange: Some(CpuExchange {
                    input: x,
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
        r.phase = Phase::Body;
        let mut stage = self.prompt_program(
            r,
            (1 << S::ATTENTION)
                | (1 << S::ROUTE)
                | (1 << S::INPUT)
                | (1 << S::SHARED)
                | (1 << S::GROUPS)
                | (1 << S::EXPERTS),
            plans,
            nodes,
        )?;
        // The walk's Op waits for layer 0's doorbell and its release is the
        // last layer's `flag`; it raises each layer's `flag` itself.
        let rows = Rows { first: 0, count: r.rows };
        let producer = unsafe { Producer::after_prepare(word(roles.seq.va)?, 1) }?;
        let release = unsafe { Release::after_prepare(word(roles.flag.va)?, layers as u32) }?;
        self.walk_round = self.walk_round.wrapping_add(1);
        let args = u64::from(self.walk_round) << 16 | layers as u64;
        nodes[1] = Node {
            device: 1,
            op: Op::Cpu { kernel: ROUND, args, rows, producer, release },
            gated: false,
        };
        for (j, node) in nodes[2..2 + helpers].iter_mut().enumerate() {
            *node = Node {
                device: 1,
                op: Op::Cpu {
                    kernel: ASSIST,
                    args: (j as u64) << 48 | args,
                    rows: Rows { first: 0, count: 1 },
                    producer: Producer::NONE,
                    release: Release::NONE,
                },
                gated: false,
            };
        }
        stage.nodes = 2 + helpers;
        Ok(stage)
    }
}

/// A body's per-layer places, with the walk's Live `ids` port standing
/// where a layer's frame keeps its routing readback: the walk reads every
/// layer's routing there. The routed rows come from each layer's plan.
pub(super) struct BodyPlaces<'p> {
    pub(super) inner: &'p dyn Places,
    pub(super) ids: (u64, u64),
}
impl Places for BodyPlaces<'_> {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        self.inner.weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        self.inner.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        let (address, bytes) = self.inner.live(layer, role)?;
        if role != crate::flash::vocabulary::ROUTE_READBACK {
            return Ok((address, bytes));
        }
        if self.ids.1 < bytes {
            return Err(Error::Capacity);
        }
        Ok((self.ids.0, bytes))
    }
}
