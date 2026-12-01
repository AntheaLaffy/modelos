// SPDX-License-Identifier: MIT
//! A prompt chunk's every layer as one Program beside one CPU worker
//! (docs/design.md §5 B, "Flash expert dependencies"). Each layer's part
//! publishes its routing readback and expert input on `seq`. The worker, one
//! Op on the walk's AP, plans the layer's Join and groups, asks for its
//! missed blobs, has the owner COPY the PCIe share into the ring, records the
//! routed groups into the layer's reserved run and raises `flag_a`, then
//! computes the CPU share; its `flag` releases the layer's combine.
use super::*;
use crate::flash::{
    expert::{CpuExchange, ExpertBlob, Gather, Group},
    program::{flag_of, locate},
    walk::{prompt::GROUP, Share, Walk, MAX_LAYERS, MAX_MISSES, PROMPT},
};
use core::{
    cell::Cell,
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
};
use modelos_core::{
    gpu::{
        entry::DriverWindows,
        launch::LocalStorage,
        program::WorkerRun,
    },
    model::join::Target,
    resources::{Producer, Release, Rows},
};

/// Ring blobs one layer's PCIe share fills: the ring's two intervals.
const RING: usize = 2 * GROUP;

/// What the worker reads and the one COPY handshake with the owner. It lives
/// in the composition's charged E-9 scratch from the body's preparation
/// until the Step drains; only its atomics and `runs` change meanwhile.
pub(crate) struct PromptBody<'a> {
    composition: &'a Composition<'a>,
    model: &'a Model<'a>,
    registry: Registry<'a>,
    windows: DriverWindows,
    local: LocalStorage,
    /// The CPU alias of the Program's descriptor staging, which the GPU
    /// reads in place.
    stage: *mut u8,
    /// Each layer's reserved groups run, set while the Program records.
    runs: [Cell<Option<WorkerRun>>; MAX_LAYERS],
    resident: *const ResidentSources<'a, 'a>,
    filler: &'a crate::flash::walk::Filler,
    operands: &'a [&'a Mapping],
    batch: &'a [Work],
    rows: u32,
    layers: u32,
    pcie: u32,
    room: usize,
    walked: AtomicU32,
    /// The worker asks for its PCIe share (`layer + 1`), `copy_count` pool
    /// blobs at `copy_sources`; the owner answers in `copy_done` once its
    /// COPY fenced, or in `copy_failed` once it cannot.
    copy_request: AtomicU32,
    copy_done: AtomicU32,
    copy_failed: AtomicU32,
    copy_count: AtomicU32,
    copy_sources: [AtomicU64; RING],
}

/// The owner's COPY of a requested PCIe share: the layer, the next blob and
/// the Step node of the batch in flight.
#[derive(Clone, Copy)]
pub(super) struct Copying {
    layer: u32,
    next: usize,
    node: usize,
}

impl PromptBody<'_> {
    pub(crate) fn progress(&self) -> (u32, u32) {
        (self.walked.load(Ordering::Acquire), self.layers)
    }
    pub(crate) fn advance(&self, walked: u32) {
        self.walked.store(walked, Ordering::Release);
    }
    /// One layer on the walk's AP, after its doorbell.
    ///
    /// # Safety
    /// The layer's route readback and expert input are visible (`seq`), and
    /// its groups and combine wait for this step's `flag_a` and `flag`.
    pub(crate) unsafe fn step(&self, walk: &mut Walk<'_>, layer: u32) -> Result<()> {
        let c = self.composition;
        let g = c.layout();
        let experts = g.experts as usize;
        if experts > MAX_MISSES {
            return Err(Error::Capacity);
        }
        let cache = &*self.resident;
        let mut resident = [false; MAX_MISSES];
        let mut probe = [false; MAX_MISSES];
        for e in 0..experts {
            resident[e] = cache.slot(layer, e as u32)?.is_some();
            probe[e] = self.filler.prompt_gpu_source(layer, e as u32, self.operands);
        }
        let policy = c.publish_join(
            layer,
            self.rows,
            &resident[..experts],
            &probe[..experts],
            self.pcie,
            self.room,
            &[],
        )?;
        let (ids, mut tables) = c.routing(self.rows, g.top_k, g.experts)?;
        let mut on_cpu = [false; MAX_MISSES];
        policy.table.cpu_mask(ids, &mut on_cpu[..experts])?;
        let summary = tables.build(ids, g.top_k, &on_cpu[..experts])?;
        // The PCIe share in group order, then the CPU share.
        let mut sources = [0u32; MAX_MISSES];
        let mut gpu = 0;
        for group in 0..summary.groups() {
            let rows = summary.group(&tables, group)?;
            for &expert in &tables.order[rows.first..rows.first + rows.experts] {
                match policy.table.target(expert)? {
                    Target::Probe => {
                        *sources.get_mut(gpu).ok_or(Error::Capacity)? = expert;
                        gpu += 1;
                    }
                    Target::Resident => {}
                    _ => return Err(Error::State),
                }
            }
        }
        let mut count = gpu;
        for expert in 0..experts {
            if on_cpu[expert] && tables.counts[expert] != 0 {
                sources[count] = expert as u32;
                count += 1;
            }
        }
        if gpu > RING {
            return Err(Error::Capacity);
        }
        // One request holds the PCIe share and as much of the CPU share as
        // the pool takes beside it.
        let first = walk.claimable(layer, &sources[..count])?;
        if first < gpu {
            return Err(Error::Capacity);
        }
        if first != 0 {
            walk.prompt_fill(layer, &sources[..first])?;
        }
        if gpu != 0 {
            for k in 0..gpu {
                self.copy_sources[k].store(walk.filled_gpu(layer, k)?, Ordering::Relaxed);
            }
            self.copy_count.store(gpu as u32, Ordering::Relaxed);
            self.copy_request.store(layer + 1, Ordering::Release);
            while self.copy_done.load(Ordering::Acquire) < layer + 1 {
                if self.copy_failed.load(Ordering::Acquire) != 0 {
                    return Err(Error::Engine);
                }
                core::hint::spin_loop();
            }
        }
        self.record(layer, &summary, &tables, &sources[..gpu], policy)?;
        walk.prompt_groups_ready(layer);
        let share = Share {
            ids: c.host_pointer(HostBuffer::RouteIds).cast(),
            slots: Some(c.host_pointer(HostBuffer::Slots).cast()),
            x: c.host_pointer(HostBuffer::Input).cast(),
            ymiss: c.host_pointer(HostBuffer::Routed).cast(),
            tokens: self.rows as usize,
            pairs: ids.len(),
        };
        for k in gpu..first {
            walk.prompt_compute(layer, k, share)?;
        }
        let mut at = first;
        while at < count {
            let n = walk.claimable(layer, &sources[at..count])?;
            if n == 0 {
                return Err(Error::Capacity);
            }
            walk.prompt_fill(layer, &sources[at..at + n])?;
            for k in 0..n {
                walk.prompt_compute(layer, k, share)?;
            }
            at += n;
        }
        Ok(())
    }
    /// Record the layer's original quantize and gather/MMQ groups into its
    /// reserved run: resident blobs in place, the PCIe share in the ring.
    unsafe fn record(
        &self,
        layer: u32,
        summary: &crate::flash::walk::prompt::Summary,
        tables: &crate::flash::walk::prompt::Tables<'_>,
        streamed: &[u32],
        policy: crate::flash::vocabulary::JoinPolicy<'_>,
    ) -> Result<()> {
        let (c, model) = (self.composition, self.model);
        let run = self.runs.get(layer as usize).and_then(Cell::get).ok_or(Error::State)?;
        let (at, bytes) = run.region();
        let region = core::slice::from_raw_parts_mut(self.stage.add(at), bytes);
        let ring = c.device(DeviceBuffer::StreamRing)?;
        let blob_bytes = model.experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
        let (gate_up, down) = (
            c.device(DeviceBuffer::GateUpWeights)?,
            c.device(DeviceBuffer::DownWeights)?,
        );
        let input = c.expert_input(layer, self.rows)?;
        let invalid = |_| modelos_core::gpu::Error::Invalid;
        run.record(region, &self.windows, &self.local, |sequence| {
            let mut sink = |call: crate::flash::program::Call<'_>| {
                model.record_call(self.registry, &mut *sequence, call)
            };
            model.quantize_calls(&input, self.batch, &mut sink)?;
            for group in 0..summary.groups() {
                let rows = summary.group(tables, group).map_err(invalid)?;
                let mut blobs: [core::mem::MaybeUninit<ExpertBlob<'_, '_>>; GROUP] =
                    [const { core::mem::MaybeUninit::uninit() }; GROUP];
                let order = &tables.order[rows.first..rows.first + rows.experts];
                for (blob, &expert) in blobs.iter_mut().zip(order) {
                    blob.write(match policy.table.target(expert).map_err(invalid)? {
                        Target::Resident => (*self.resident)
                            .blob(layer, expert)
                            .map_err(invalid)?
                            .ok_or(modelos_core::gpu::Error::Invalid)?,
                        Target::Probe => {
                            let at = streamed
                                .iter()
                                .position(|&e| e == expert)
                                .ok_or(modelos_core::gpu::Error::Invalid)?;
                            ExpertBlob::after_transfer(
                                model,
                                layer,
                                expert,
                                ring.sub(at as u64 * blob_bytes, blob_bytes)?,
                            )?
                        }
                        Target::Cpu => return Err(modelos_core::gpu::Error::Invalid),
                    });
                }
                // Every blob below `rows.experts` is initialized above.
                let blobs = core::slice::from_raw_parts(
                    blobs.as_ptr().cast::<ExpertBlob<'_, '_>>(),
                    rows.experts,
                );
                let b = c.expert_group(model, layer, self.rows, rows).map_err(invalid)?;
                let gather = |phase| Gather { layer, phase, blobs, gate_up, down };
                model.group_calls(
                    &Group { gather: gather(crate::flash::mmq::Phase::GateUp), product: b.gate_up },
                    self.batch,
                    &mut sink,
                )?;
                model.hidden_calls(&b.hidden, self.batch, &mut sink)?;
                model.group_calls(
                    &Group { gather: gather(crate::flash::mmq::Phase::Down), product: b.down },
                    self.batch,
                    &mut sink,
                )?;
            }
            Ok(())
        })
        .map(drop)
        .map_err(|_| Error::Invalid)
    }
}

impl<'a> FlashSlot<'a> {
    /// The chunk's layers as one Program, the worker as the one CPU Op
    /// beside it. The prelude rides in layer 0's part.
    pub(super) fn prompt_body(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        use crate::flash::arch::segment as S;
        let model = self.model();
        let layers = model.experts().layers() as usize;
        if layers == 0 || layers > MAX_LAYERS || nodes.len() < 2 {
            return Err(Error::Capacity);
        }
        let c = self.composition.ok_or(Error::State)?;
        let roles = model.live().roles;
        let mappings = self.mappings;
        let word = |va| -> Result<&'a AtomicU32> {
            Ok(unsafe { &*ram_view(mappings, va, 4)?.cast::<AtomicU32>() })
        };
        // Every reader of the last body fenced; the worker counts from zero.
        for va in [roles.seq.va, roles.flag.va, roles.flag_a.va, roles.flag_b.va] {
            word(va)?.store(0, Ordering::Release);
        }
        let registry = self.registry.ok_or(Error::State)?;
        let storage = self.storage.as_mut().ok_or(Error::State)?;
        let (windows, local) = (storage.windows, storage.local);
        let stage = storage.descriptor_bytes.as_mut_ptr();
        // The run's worst case: the input quantize, then for every group a
        // gather, MMQ and fixup each way and the hidden activation's two.
        let bank = registry.largest_constant_bank().ok_or(Error::Invalid)?;
        let kernels = 1 + 8 * (model.experts().experts() as usize).div_ceil(GROUP);
        let run_bytes = 512 + kernels * (bank.next_multiple_of(256) + 512);
        let scratch = c.host(HostBuffer::MtpBatch)?;
        let pointer = unsafe { c.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>() };
        if scratch.bytes() < core::mem::size_of::<PromptBody<'a>>() as u64
            || pointer.align_offset(core::mem::align_of::<PromptBody<'a>>()) != 0
        {
            return Err(Error::Capacity);
        }
        let filler = self.filler.ok_or(Error::State)?;
        // The previous GPU Op fenced; E-9 does not use this scratch until
        // after the body.
        unsafe {
            pointer.write(PromptBody {
                composition: c,
                model,
                registry,
                windows,
                local,
                stage,
                runs: [const { Cell::new(None) }; MAX_LAYERS],
                resident: self.resident.as_ref().ok_or(Error::State)?,
                filler,
                operands: r.operands,
                batch: r.batch,
                rows: r.rows,
                layers: layers as u32,
                pcie: filler.prompt_pcie(),
                room: (model.live().plan.staging_cap as usize).min(64),
                walked: AtomicU32::new(0),
                copy_request: AtomicU32::new(0),
                copy_done: AtomicU32::new(0),
                copy_failed: AtomicU32::new(0),
                copy_count: AtomicU32::new(0),
                copy_sources: [const { AtomicU64::new(0) }; RING],
            });
        }
        let body: &'a PromptBody<'a> = unsafe { &*pointer };
        let operands = r.operands;
        let flag = |va, layer: usize| {
            flag_of(operands, va, layer as u32 + 1).map_err(|_| Error::Invalid)
        };
        let mut flags: [MaybeUninit<[CoherentFlag<'a>; 3]>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        for l in 0..layers {
            flags[l].write([
                flag(roles.seq.va, l)?,
                flag(roles.flag_a.va, l)?,
                flag(roles.flag.va, l)?,
            ]);
            ops[l].write(ExpertOp::Worker { run: &body.runs[l], bytes: run_bytes });
        }
        // Every element below `layers` is initialized above; none needs Drop.
        let flags = unsafe {
            core::slice::from_raw_parts(flags.as_ptr().cast::<[CoherentFlag<'a>; 3]>(), layers)
        };
        let ops = unsafe {
            core::slice::from_raw_parts(ops.as_ptr().cast::<ExpertOp<'_, 'a, 'a>>(), layers)
        };
        let mut plans: [MaybeUninit<GroupPlan<'_, 'a, 'a>>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        for l in 0..layers {
            let [h, tables, x] = &flags[l];
            plans[l].write(GroupPlan {
                layer: l as u32,
                table: c.host(HostBuffer::Bounds)?,
                routed: c.host(HostBuffer::Routed)?,
                slots: c.host(HostBuffer::Slots)?,
                ops: core::slice::from_ref(&ops[l]),
                exchange: Some(CpuExchange { input: c.host(HostBuffer::Input)?, h, tables, x }),
                join: Some(unsafe { c.join_policy(l as u32) }?),
            });
        }
        let plans = unsafe {
            core::slice::from_raw_parts(plans.as_ptr().cast::<GroupPlan<'_, 'a, 'a>>(), layers)
        };
        r.phase = Phase::Prompt;
        let mut stage = self.prompt_program(
            r,
            (1 << S::PRELUDE)
                | (1 << S::ATTENTION)
                | (1 << S::ROUTE)
                | (1 << S::SHARED)
                | (1 << S::GROUPS)
                | (1 << S::EXPERTS),
            plans,
            nodes,
        )?;
        r.body = Some(body);
        // The worker waits for layer 0's doorbell and its release is the
        // last layer's `flag`; it raises each layer's `flag` itself.
        let producer = unsafe { Producer::after_prepare(word(roles.seq.va)?, 1) }?;
        let release = unsafe { Release::after_prepare(word(roles.flag.va)?, layers as u32) }?;
        nodes[1] = Node {
            device: 1,
            op: Op::Cpu {
                kernel: PROMPT,
                args: pointer as u64,
                rows: Rows { first: 0, count: r.rows },
                producer,
                release,
            },
            gated: false,
        };
        stage.nodes = 2;
        Ok(stage)
    }
    /// The owner's half of the PCIe share: once the worker asked, COPY its
    /// pool blobs into the ring, a ring interval at a time, and answer it
    /// when the last COPY fenced.
    pub(super) fn service_copy(
        &mut self,
        r: &mut PromptRound<'a>,
        step: &modelos_core::step::Step<'_>,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        let Some(body) = r.body else {
            return Ok(0);
        };
        let live = matches!(
            step.status(),
            modelos_core::resources::Status::Ready | modelos_core::resources::Status::Running
        );
        let copying = r.copying;
        if let Some(c) = copying {
            if step.completed_node(c.node as u16).is_err() {
                return Ok(0);
            }
            self.device.as_mut().ok_or(Error::State)?.clear_copy()?;
            if c.next == body.copy_count.load(Ordering::Relaxed) as usize {
                r.copying = None;
                body.copy_done.store(c.layer + 1, Ordering::Release);
                return Ok(0);
            }
        }
        let request = body.copy_request.load(Ordering::Acquire);
        if copying.is_none() && (request == 0 || request <= body.copy_done.load(Ordering::Acquire)) {
            r.copying = None;
            return Ok(0);
        }
        if !live || nodes.is_empty() {
            // Nothing more posts: the worker must not wait for it.
            body.copy_failed.store(1, Ordering::Release);
            r.copying = None;
            return Ok(0);
        }
        let (layer, next) = copying.map_or((request - 1, 0), |c| (c.layer, c.next));
        let count = body.copy_count.load(Ordering::Relaxed) as usize;
        let end = count.min(next + GROUP);
        let bytes = self.model().experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
        let c = self.composition.ok_or(Error::State)?;
        let mut sources: [MaybeUninit<MappedRange<'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        for (k, source) in (next..end).zip(sources.iter_mut()) {
            let address = body.copy_sources[k].load(Ordering::Relaxed);
            source.write(locate(r.operands, address, bytes).map_err(|_| Error::Invalid)?);
        }
        // Every source below `end - next` is initialized above.
        let sources = unsafe {
            core::slice::from_raw_parts(sources.as_ptr().cast::<MappedRange<'a>>(), end - next)
        };
        r.sequence = r.sequence.checked_add(1).ok_or(Error::Capacity)?;
        let key = Key { program: self.serial.max(1), segment: r.sequence, bindings: 0 };
        let destination = view(c.stream_ring(next / GROUP)?, 0, (end - next) as u64 * bytes)?;
        let op = unsafe {
            c.prepare_copy(
                self.device.as_mut().ok_or(Error::State)?,
                sources,
                destination,
                r.operands,
                key,
                1,
            )
        };
        let op = match op {
            Ok(op) => op,
            Err(error) => {
                body.copy_failed.store(1, Ordering::Release);
                return Err(error);
            }
        };
        r.copying = Some(Copying { layer, next: end, node: step.node_range().end });
        node(nodes, 0, op).map(|stage| stage.nodes)
    }
}
