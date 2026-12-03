// SPDX-License-Identifier: MIT
//! A prompt chunk's every layer as one Program beside the CPU walk and helpers
//! (docs/design.md §5 B, "Flash expert dependencies"). Each layer's part
//! publishes its routing readback and expert input on `seq`. The worker, one
//! Op on the walk's AP, reads the layer's Join and groups, asks for its
//! missed blobs, writes the PCIe share's operands for the layer's declared
//! COPY Move and waits for its release, writes the routed groups' table (blob
//! address, entry range) and raises `flag_a`, then shares CPU Experts; its
//! `flag` releases the combine. The Program holds one quantize and one grouped
//! GU and down launch a layer, recorded once, which read only that table.
use super::*;
use crate::flash::{
    walk::{prompt::GROUP, Share, Walk, MAX_LAYERS, MAX_MISSES, PROMPT},
};
use core::{
    cell::{Cell, UnsafeCell},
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
/// charged binding frame through every Step; row data and the worker's
/// COPY handshake change only after the preceding Step drains.
pub(crate) struct PromptBody<'a> {
    composition: &'a Composition<'a>,
    model: &'a Model<'a>,
    resident: ResidentSources<'a>,
    rows: Cell<u32>,
    layers: u32,
    pcie: Cell<bool>,
    walked: &'a core::sync::atomic::AtomicU64,
    /// The PCIe share's COPY operands: the worker writes them and raises
    /// `asked` to the layer; the layer's declared Move reads them, copies,
    /// and its release raises `copied`. Unused when the policy sends no
    /// share over PCIe (`pcie` is false).
    list: UnsafeCell<[CopyOperands; RING]>,
    pub(super) asked: AtomicU32,
    copied: AtomicU32,
    moves: [Move; MAX_LAYERS],
}

impl<'a> PromptBody<'a> {
    /// Bind once in the pinned frame, before any Step can read its worker.
    pub(in crate::flash::runtime) unsafe fn bind(model: &'a Model<'a>, c: &'a Composition<'a>, resident: ResidentSources<'a>, filler: &'a crate::flash::walk::Filler) {
        let pointer = c.host_pointer(HostBuffer::MtpBatch).cast::<Self>();
        core::ptr::addr_of_mut!((*pointer).composition).write(c);
        core::ptr::addr_of_mut!((*pointer).model).write(model);
        core::ptr::addr_of_mut!((*pointer).resident).write(resident);
        core::ptr::addr_of_mut!((*pointer).rows).write(Cell::new(0));
        core::ptr::addr_of_mut!((*pointer).layers).write(model.experts().layers());
        core::ptr::addr_of_mut!((*pointer).pcie).write(Cell::new(false));
        core::ptr::addr_of_mut!((*pointer).walked).write(&filler.fills.walked);
        core::ptr::addr_of_mut!((*pointer).list).write(UnsafeCell::new(
            [CopyOperands { source: 0, destination: 0, bytes: 0 }; RING]));
        core::ptr::addr_of_mut!((*pointer).asked).write(AtomicU32::new(0));
        core::ptr::addr_of_mut!((*pointer).copied).write(AtomicU32::new(0));
        core::ptr::addr_of_mut!((*pointer).moves).write(core::array::from_fn(|l| {
            Move::EMPTY.gated(
                Producer::after_prepare(&(*pointer).asked, l as u32 + 1),
                Release::after_prepare(&(*pointer).copied, l as u32 + 1),
            ).listed((*pointer).list.get() as u64, 0)
        }));
    }
    pub(crate) fn progress(&self) -> (u32, u32) {
        ((self.walked.load(Ordering::Acquire) & 0xffff) as u32, self.layers)
    }
    pub(crate) fn advance(&self, walked: u32) {
        self.walked.store((self.walked.load(Ordering::Relaxed) & !0xffff) | u64::from(walked), Ordering::Release);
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
        let policy = c.join_policy(layer);
        let (ids, mut tables) = c.routing(self.rows.get());
        let summary = tables.build(ids, g.top_k, policy.table, false)?;
        // The PCIe share in group order, then the CPU share.
        let mut sources = [0u32; MAX_MISSES];
        let mut gpu = 0;
        for &expert in &tables.order[..summary.experts] {
            if policy.table.target(expert) == Target::Probe {
                *sources.get_mut(gpu).ok_or(Error::Capacity)? = expert;
                gpu += 1;
            }
        }
        let mut count = gpu;
        for expert in 0..experts {
            if policy.table.target(expert as u32) == Target::Cpu && tables.counts[expert] != 0 {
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
        if self.pcie.get() {
            let list = &mut *self.list.get();
            if gpu != 0 {
                let bytes = self.model.experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
                let ring = c.device(DeviceBuffer::StreamRing).address();
                for (k, copy) in list[..gpu].iter_mut().enumerate() {
                    *copy = CopyOperands {
                        source: walk.filled_gpu(layer, k)?,
                        destination: ring + k as u64 * bytes,
                        bytes: u32::try_from(bytes).map_err(|_| Error::Capacity)?,
                    };
                }
            }
            self.moves[layer as usize].set_list_len(gpu as u32);
            self.asked.store(layer + 1, Ordering::Release);
            while self.copied.load(Ordering::Acquire) <= layer {
                modelos_core::platform::wait::mos_role_wait_word(self.copied.as_ptr(), layer + 1, 4096);
            }
        }
        self.write_groups(layer, &summary, &tables, policy)?;
        walk.prompt_groups_ready(layer);
        let share = Share {
            source: tables.source.as_ptr(), offsets: tables.offsets.as_ptr(),
            counts: tables.counts.as_ptr(), destinations: tables.identity.as_ptr(),
            x: c.host_pointer(HostBuffer::Input).cast(),
            ymiss: c.host_pointer(HostBuffer::Routed).cast(),
        };
        walk.share(layer, gpu..first, share)?;
        let mut at = first;
        while at < count {
            let n = walk.claimable(layer, &sources[at..count])?;
            if n == 0 {
                return Err(Error::Capacity);
            }
            walk.fill(layer, &sources[at..at + n])?;
            walk.share(layer, 0..n, share)?;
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
        policy: crate::flash::vocabulary::JoinPolicy<'_>,
    ) -> Result<()> {
        let (c, model) = (self.composition, self.model);
        let ring = c.device(DeviceBuffer::StreamRing);
        let blob_bytes = model.experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
        let pointers = c.host_pointer(HostBuffer::GroupPointers).cast::<u64>();
        let starts = c.host_pointer(HostBuffer::GroupStarts).cast::<u32>();
        let mut groups = 0;
        let mut streamed = 0;
        for &expert in &tables.order[..summary.experts] {
            let address = if policy.table.target(expert) == Target::Probe {
                let address = ring.address() + streamed * blob_bytes;
                streamed += 1;
                address
            } else {
                self.resident.blob(layer, expert).ok_or(Error::State)?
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
    /// Borrow the Step's COPY channel until its accepted work drains.
    pub(in crate::flash::runtime) fn borrow_copy(
        &mut self,
        checkout: &mut dyn FnMut() -> Option<Lease<'a>>,
    ) -> Result<()> {
        if self.copy.is_some() {
            return Ok(());
        }
        let c = self.composition;
        let mut lease = match self.copy_lease.take() {
            Some(lease) => lease,
            None => checkout().ok_or(Error::State)?,
        };
        let taken = lease.take().ok_or(Error::State)?;
        self.copy = Some(unsafe { c.worker_copy(taken) });
        self.copy_lease = Some(lease);
        Ok(())
    }
    /// Return the original channel only after every accepted COPY completed.
    pub(in crate::flash::runtime) fn release_copy(&mut self) -> Result<()> {
        if let Some(copy) = self.copy.take() {
            match copy.into_device() {
                Ok(device) => unsafe {
                    self.copy_lease.as_mut().ok_or(Error::State)?
                        .restore(device.into_channel().ok().ok_or(Error::State)?)
                },
                Err(copy) => {
                    self.copy = Some(copy);
                    return Err(Error::State);
                }
            }
        }
        if let Some(lease) = self.copy_lease.take() {
            if let Err(lease) = unsafe { lease.release() } {
                self.copy_lease = Some(lease);
                return Err(Error::State);
            }
        }
        Ok(())
    }
    /// The chunk's layers as one Program, the worker as the one CPU Op
    /// beside it. The prelude rides in layer 0's part.
    pub(super) fn prompt_body(
        &mut self,
        r: &mut PromptRound<'a>,
        step: &mut Step<'a>,
        layers: usize,
        seq: &'a AtomicU32,
        flag: &'a AtomicU32,
        checkout: &mut dyn FnMut() -> Option<Lease<'a>>,
    ) -> Result<()> {
        let c = self.composition;
        let pointer = unsafe { c.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>() };
        let pcie = (0..layers as u32).any(|layer| unsafe {
            let table = c.join_bank().layer(layer);
            (0..table.entries() as u32).any(|key| table.target(key) == Target::Probe)
        });
        // Every reader of the preceding Step drained; fixed COPY descriptors stay bound.
        let body: &'a PromptBody<'a> = unsafe { &*pointer };
        body.rows.set(r.rows);
        body.pcie.set(pcie);
        self.walk_round = self.walk_round.wrapping_add(1);
        let args = u64::from(self.walk_round) << 16 | layers as u64;
        body.walked.store(args & !0xffff, Ordering::Release);
        for word in [&body.asked, &body.copied] {
            word.store(0, Ordering::Release);
        }
        // The worker waits for layer 0's doorbell and its release is the
        // last layer's `flag`; it raises each layer's `flag` itself.
        let producer = unsafe { Producer::after_prepare(seq, 1) };
        let release = unsafe { Release::after_prepare(flag, layers as u32) };
        step.append(Node {
            device: 1,
            op: Op::Cpu {
                kernel: PROMPT,
                args: pointer as u64,
                rows: Rows { first: 0, count: r.rows },
                producer,
                release,
            },
            after: 0,
        })?;
        self.assist(step, args)?;
        if pcie {
            self.borrow_copy(checkout)?;
            for l in 0..layers {
                // Safety: `moves` stays in the binding frame through Step drainage.
                let plan = unsafe { &*core::ptr::addr_of!(body.moves[l]) };
                step.append(Node { device: 2, op: Op::Move { plan }, after: 0 })?;
            }
        }
        Ok(())
    }
}
