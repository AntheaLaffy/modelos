// SPDX-License-Identifier: MIT
//! A prompt chunk's every layer as one Program beside one CPU worker
//! (docs/design.md §5 B, "Flash expert dependencies"). Each layer's part
//! publishes its routing readback and expert input on `seq`. The worker, one
//! Op on the walk's AP, plans the layer's Join and groups, asks for its
//! missed blobs, writes the PCIe share's operands for the layer's declared
//! COPY Move and waits for its release, writes the routed groups' table (blob
//! address, entry range) and raises `flag_a`, then computes the CPU share; its
//! `flag` releases the combine. The Program holds one quantize and one grouped
//! GU and down launch a layer, recorded once, which read only that table.
use super::*;
use crate::flash::{
    expert::CpuExchange,
    native_moe::{DeclaredGroups, GroupTables, GroupWork},
    program::flag_of,
    walk::{prompt::GROUP, Share, Walk, MAX_LAYERS, MAX_MISSES, PROMPT},
};
use core::{
    cell::UnsafeCell,
    sync::atomic::{AtomicU32, Ordering},
};
use modelos_core::{
    gpu::{
        copy::Lease,
        program::CopyOperands,
    },
    model::join::Target,
    resources::{Move, Producer, Release, Rows},
};

/// The most entries one group holds: the grouped kernels stage this many
/// rows of activations.
const GROUP_ENTRIES: usize = 8;
/// Ring blobs one layer's PCIe share fills: the ring's two intervals.
const RING: usize = 2 * GROUP;

/// What the worker reads and its COPY channel. It lives in the composition's
/// charged E-9 scratch from the body's preparation until the Step drains;
/// only `walked` and the worker's COPY handshake change meanwhile.
pub(crate) struct PromptBody<'a> {
    composition: &'a Composition<'a>,
    model: &'a Model<'a>,
    resident: *const ResidentSources<'a, 'a>,
    filler: &'a crate::flash::walk::Filler,
    operands: &'a [&'a Mapping],
    rows: u32,
    layers: u32,
    pcie: u32,
    room: usize,
    walked: AtomicU32,
    /// The PCIe share's COPY operands: the worker writes them and raises
    /// `asked` to the layer; the layer's declared Move reads them, copies,
    /// and its release raises `copied`. Unused when the policy sends no
    /// share over PCIe (`pcie` is 0).
    list: UnsafeCell<[CopyOperands; RING]>,
    asked: AtomicU32,
    copied: AtomicU32,
    moves: [Move; MAX_LAYERS],
}

impl<'a> PromptBody<'a> {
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
        for &expert in &tables.order[..summary.experts] {
            match policy.table.target(expert)? {
                Target::Probe => {
                    *sources.get_mut(gpu).ok_or(Error::Capacity)? = expert;
                    gpu += 1;
                }
                Target::Resident => {}
                _ => return Err(Error::State),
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
            walk.fill(layer, &sources[..first])?;
        }
        if self.pcie != 0 {
            let list = &mut *self.list.get();
            if gpu != 0 {
                let bytes = self.model.experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
                let ring = c.device(DeviceBuffer::StreamRing)?.address();
                for (k, copy) in list[..gpu].iter_mut().enumerate() {
                    *copy = CopyOperands {
                        source: walk.filled_gpu(layer, k)?,
                        destination: ring + k as u64 * bytes,
                        bytes: u32::try_from(bytes).map_err(|_| Error::Capacity)?,
                    };
                }
            }
            if let Some(end) = list.get_mut(gpu) {
                end.bytes = 0;
            }
            self.asked.store(layer + 1, Ordering::Release);
            while self.copied.load(Ordering::Acquire) <= layer {
                core::hint::spin_loop();
            }
        }
        self.write_groups(layer, &summary, &tables, &sources[..gpu], policy)?;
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
            walk.fill(layer, &sources[at..at + n])?;
            for k in 0..n {
                walk.prompt_compute(layer, k, share)?;
            }
            at += n;
        }
        Ok(())
    }
    /// Write the layer's group table: one entry per eight rows of a GPU
    /// Expert, naming its blob (resident in place, or in the ring), in the
    /// Experts' ascending order. The launches read it after `flag_a`.
    unsafe fn write_groups(
        &self,
        layer: u32,
        summary: &crate::flash::walk::prompt::Summary,
        tables: &crate::flash::walk::prompt::Tables<'_>,
        streamed: &[u32],
        policy: crate::flash::vocabulary::JoinPolicy<'_>,
    ) -> Result<()> {
        let (c, model) = (self.composition, self.model);
        let ring = c.device(DeviceBuffer::StreamRing)?;
        let blob_bytes = model.experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
        let pointers = c.host_pointer(HostBuffer::GroupPointers).cast::<u64>();
        let starts = c.host_pointer(HostBuffer::GroupStarts).cast::<u32>();
        let mut groups = 0;
        for &expert in &tables.order[..summary.experts] {
            let address = match policy.table.target(expert)? {
                Target::Resident => (*self.resident)
                    .blob(layer, expert)?
                    .ok_or(Error::Invalid)?
                    .address(),
                Target::Probe => {
                    let at = streamed.iter().position(|&e| e == expert).ok_or(Error::Invalid)?;
                    ring.sub(at as u64 * blob_bytes, blob_bytes)
                        .map_err(|_| Error::Invalid)?
                        .address()
                }
                Target::Cpu => return Err(Error::Invalid),
            };
            let first = tables.offsets[expert as usize];
            for start in (first..first + tables.counts[expert as usize]).step_by(GROUP_ENTRIES) {
                pointers.add(groups).write(address);
                starts.add(groups).write(start);
                groups += 1;
            }
        }
        starts.add(groups).write(summary.gpu_rows);
        c.host_pointer(HostBuffer::GroupCounts).cast::<u32>().write(groups as u32);
        Ok(())
    }
}

impl<'a> FlashSlot<'a> {
    /// The Instance's COPY channel: taken from the pool at its first round and
    /// kept until detach, so a Move declared in any Step finds its device.
    pub(in crate::flash::runtime) fn hold_copy(
        &mut self,
        checkout: &mut dyn FnMut() -> Option<Lease<'a>>,
    ) -> Result<()> {
        if self.copy.is_some() {
            return Ok(());
        }
        // A slot with no composition frame runs no Moves.
        let Some(c) = self.composition else {
            return Ok(());
        };
        let mut lease = match self.copy_lease.take() {
            Some(lease) => lease,
            None => checkout().ok_or(Error::State)?,
        };
        let taken = lease.take().ok_or(Error::State)?;
        self.copy = Some(unsafe { c.worker_copy(taken) }?);
        self.copy_lease = Some(lease);
        Ok(())
    }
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
        let scratch = c.host(HostBuffer::MtpBatch)?;
        let pointer = unsafe { c.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>() };
        if scratch.bytes() < core::mem::size_of::<PromptBody<'a>>() as u64
            || pointer.align_offset(core::mem::align_of::<PromptBody<'a>>()) != 0
        {
            return Err(Error::Capacity);
        }
        let filler = self.filler.ok_or(Error::State)?;
        let pcie = filler.prompt_pcie();
        // The previous GPU Op fenced; E-9 does not use this scratch until
        // after the body.
        unsafe {
            pointer.write(PromptBody {
                composition: c,
                model,
                resident: self.resident.as_ref().ok_or(Error::State)?,
                filler,
                operands: r.operands,
                rows: r.rows,
                layers: layers as u32,
                pcie,
                room: (model.live().plan.staging_cap as usize).min(64),
                walked: AtomicU32::new(0),
                list: UnsafeCell::new([CopyOperands { source: 0, destination: 0, bytes: 0 }; RING]),
                asked: AtomicU32::new(0),
                copied: AtomicU32::new(0),
                moves: [const { Move::EMPTY }; MAX_LAYERS],
            });
            // Each layer's COPY waits for the worker's `asked` and publishes `copied`.
            if pcie != 0 {
                for l in 0..layers {
                    let declared = Move::EMPTY
                        .gated(
                            Producer::after_prepare(&(*pointer).asked, l as u32 + 1)?,
                            Release::after_prepare(&(*pointer).copied, l as u32 + 1)?,
                        )
                        .listed((*pointer).list.get() as u64, RING as u32);
                    core::ptr::addr_of_mut!((*pointer).moves[l]).write(declared);
                }
            }
        }
        let body: &'a PromptBody<'a> = unsafe { &*pointer };
        let operands = r.operands;
        let flag = |va, layer: usize| {
            flag_of(operands, va, layer as u32 + 1).map_err(|_| Error::Invalid)
        };
        let tables = GroupTables {
            counts: c.host(HostBuffer::GroupCounts)?,
            starts: c.host(HostBuffer::GroupStarts)?,
            destinations: c.host(HostBuffer::Identity)?,
            tokens: c.host(HostBuffer::Source)?,
            pointers: c.host(HostBuffer::GroupPointers)?,
        };
        let mut flags: [MaybeUninit<[CoherentFlag<'a>; 3]>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        let mut groups: [MaybeUninit<DeclaredGroups<'a, 'a>>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        for l in 0..layers {
            flags[l].write([
                flag(roles.seq.va, l)?,
                flag(roles.flag_a.va, l)?,
                flag(roles.flag.va, l)?,
            ]);
            groups[l].write(
                unsafe { DeclaredGroups::new(model, l as u32, r.rows, tables) }
                    .map_err(|_| Error::Invalid)?,
            );
        }
        // Every element below `layers` is initialized above; none needs Drop.
        let flags = unsafe {
            core::slice::from_raw_parts(flags.as_ptr().cast::<[CoherentFlag<'a>; 3]>(), layers)
        };
        let groups = unsafe {
            core::slice::from_raw_parts(groups.as_ptr().cast::<DeclaredGroups<'a, 'a>>(), layers)
        };
        let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        for (l, groups) in groups.iter().enumerate() {
            let work = GroupWork {
                mixed: c.buffer(crate::flash::arch::buffer::EXPERT_Q81, r.rows)?,
                hidden: c.device(DeviceBuffer::QuantizedHidden)?,
                output: c.host(HostBuffer::Routed)?,
                staged: false,
                sub16: true,
            };
            ops[l].write(ExpertOp::Native { groups, work });
        }
        let ops = unsafe {
            core::slice::from_raw_parts(ops.as_ptr().cast::<ExpertOp<'_, 'a, 'a>>(), layers)
        };
        let mut plans: [MaybeUninit<GroupPlan<'_, 'a, 'a>>; MAX_LAYERS] =
            [const { MaybeUninit::uninit() }; MAX_LAYERS];
        for l in 0..layers {
            let [h, tables, x] = &flags[l];
            plans[l].write(GroupPlan {
                layer: l as u32,
                device_plan: false,
                table: c.host(HostBuffer::GroupCounts)?,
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
            after: 0,
        };
        stage.nodes = 2;
        if pcie != 0 {
            for l in 0..layers {
                // Safety: `moves` lives in the scratch through the Step's drainage.
                let plan = unsafe { &*core::ptr::addr_of!(body.moves[l]) };
                *nodes.get_mut(2 + l).ok_or(Error::Capacity)? =
                    Node { device: 2, op: Op::Move { plan }, after: 0 };
            }
            stage.nodes = 2 + layers;
        }
        Ok(stage)
    }
}
