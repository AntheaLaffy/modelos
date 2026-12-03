// SPDX-License-Identifier: MIT
//! A prompt chunk's every layer as one Program beside the CPU walk and helpers
//! (docs/design.md §5 B, "Flash expert dependencies"). Each layer's part
//! publishes its routing readback and expert input on `seq`. The worker, one
//! Op on the walk's AP, reads the layer's Join and groups, writes the
//! kept PCIe sources' operands and routed groups' table, drives the leased
//! COPY device to completion and raises `flag_a`, then shares CPU Experts; its
//! `flag` releases the combine. The Program holds one quantize and one grouped
//! GU and down launch a layer, recorded once, which read only that table.
use super::*;
use crate::flash::{
    walk::{prompt::GROUP, Share, Walk, PROMPT},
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
    resources::{Device, Move, Posted, Producer, Release, Rows, Ticket},
};

/// The most entries one group holds: the grouped kernels stage this many
/// rows of activations.
const GROUP_ENTRIES: usize = 8;
/// Ring blobs one layer's PCIe share fills: the ring's two intervals.
const RING: usize = 2 * GROUP;

/// Worker inputs and the Step's original COPY device in its charged binding
/// frame. Only drained Steps may replace the row data or return the device.
pub(crate) struct PromptBody<'a> {
    composition: &'a Composition<'a>,
    model: &'a Model<'a>,
    resident: ResidentSources<'a>,
    rows: Cell<u32>,
    layers: u32,
    pcie: Cell<bool>,
    walked: &'a core::sync::atomic::AtomicU64,
    // The owner lends its original device before posting, and takes it back
    // only after the worker Op (including every COPY completion) drains.
    pub(in crate::flash::runtime) copy: UnsafeCell<Option<modelos_core::gpu::device::mover::Mover<'a, 'a>>>,
    #[cfg(target_os = "linux")]
    pub(in crate::flash::runtime) vendor_copy: UnsafeCell<Option<crate::linux::VendorCopy<'a>>>,
    ticket: Cell<Ticket>,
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
        core::ptr::addr_of_mut!((*pointer).copy).write(UnsafeCell::new(None));
        #[cfg(target_os = "linux")]
        core::ptr::addr_of_mut!((*pointer).vendor_copy).write(UnsafeCell::new(None));
        core::ptr::addr_of_mut!((*pointer).ticket).write(Cell::new(Ticket { step: 0, op: 0 }));
    }
    /// The source worker alone drives this Step's retained COPY device.
    pub(super) unsafe fn copy(&self, plan: &Move) -> Result<()> {
        let mut device = (*self.copy.get()).as_mut().map(|copy| copy as &mut dyn Device);
        #[cfg(target_os = "linux")]
        if let Some(copy) = (*self.vendor_copy.get()).as_mut() { device = Some(copy); }
        let device = device.ok_or(Error::State)?;
        if device.post(self.ticket.get(), &Op::Move { plan }, &[])? != Posted::Accepted {
            return Err(Error::State);
        }
        loop {
            if let Some(done) = device.poll()? { return done.result; }
            core::hint::spin_loop();
        }
    }
    /// Run reset COPY before waiting for the Program's first route doorbell.
    pub(crate) unsafe fn prepare(&self) -> Result<()> {
        let prelude = &*self.composition.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>();
        if prelude.declared.list().1 != 0 && prelude.done.load(Ordering::Acquire) == 0 {
            self.copy(&prelude.declared)?;
            prelude.done.store(1, Ordering::Release);
        }
        Ok(())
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
        let policy = c.join_bank().layer(layer);
        let (ids, mut tables) = c.routing(self.rows.get());
        let summary = tables.build(ids, g.top_k, policy, false)?;
        let order = &tables.order[..summary.experts];
        let (gpu_order, cpu) = order.split_at(summary.gpu_experts);
        let ring = c.device(DeviceBuffer::StreamRing).address();
        let blob_bytes = self.model.experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
        let pointers = c.host_pointer(HostBuffer::GroupPointers).cast::<u64>();
        let starts = c.host_pointer(HostBuffer::GroupStarts).cast::<u32>();
        let (mut groups, mut gpu) = (0, 0);
        let mut list = [CopyOperands { source: 0, destination: 0, bytes: 0 }; RING];
        // Prepare COPY and group operands in the grouping's GPU order.
        for &expert in gpu_order {
            let address = if policy.target(expert) == Target::Probe {
                let address = ring + gpu as u64 * blob_bytes;
                if self.pcie.get() {
                    *list.get_mut(gpu).ok_or(Error::Capacity)? = CopyOperands {
                        source: walk.pool_gpu(layer, expert).ok_or(Error::State)?,
                        destination: address,
                        bytes: u32::try_from(blob_bytes).map_err(|_| Error::Capacity)?,
                    };
                }
                gpu += 1;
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
        if gpu > RING {
            return Err(Error::Capacity);
        }
        if self.pcie.get() {
            self.copy(&Move::EMPTY.listed(list.as_ptr() as u64, gpu as u32))?;
        }
        walk.prompt_groups_ready(layer);
        let share = Share {
            source: tables.source.as_ptr(), offsets: tables.offsets.as_ptr(),
            counts: tables.counts.as_ptr(), destinations: tables.identity.as_ptr(),
            x: c.host_pointer(HostBuffer::Input).cast(),
            ymiss: c.host_pointer(HostBuffer::Routed).cast(),
        };
        // The same source stream serves prompt and captured workers. Scan's
        // order includes unrouted keys; only keys with rows do arithmetic.
        walk.dispatch(layer, cpu, share)?;
        Ok(())
    }
}

impl<'a> FlashSlot<'a> {
    /// Borrow the Step's COPY channel until its accepted work drains.
    pub(in crate::flash::runtime) fn borrow_copy(
        &mut self,
        checkout: &mut dyn FnMut() -> Option<Lease<'a>>,
    ) -> Result<()> {
        let c = self.composition;
        let body = unsafe { &*c.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>() };
        #[cfg(target_os = "linux")]
        if unsafe { (*body.vendor_copy.get()).is_some() } { return Ok(()); }
        if unsafe { (*body.copy.get()).is_some() } { return Ok(()); }
        let mut lease = match self.copy_lease.take() {
            Some(lease) => lease,
            None => checkout().ok_or(Error::State)?,
        };
        let taken = lease.take().ok_or(Error::State)?;
        unsafe {
            let frame = c.host(HostBuffer::CopyCommands);
            let command_bytes = frame.bytes() - 4;
            let pointer = c.host_pointer(HostBuffer::CopyCommands);
            let words = core::slice::from_raw_parts_mut(
                pointer.cast::<u32>(),
                command_bytes as usize / 4,
            );
            let commands = frame.sub(0, command_bytes);
            let release = frame.sub(command_bytes, 4);
            let completion = &*pointer.add(command_bytes as usize).cast::<UnsafeCell<u32>>();
            *body.copy.get() = Some(modelos_core::gpu::device::mover::Mover::bind(
                taken.channel,
                (commands, words),
                (release, completion),
            ));
        }
        self.copy_lease = Some(lease);
        Ok(())
    }
    /// Return the original channel only after every accepted COPY completed.
    pub(in crate::flash::runtime) fn release_copy(&mut self) -> Result<()> {
        let body = unsafe { &*self.composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>() };
        if let Some(copy) = unsafe { (*body.copy.get()).take() } {
            match copy.into_device() {
                Ok(device) => unsafe {
                    self.copy_lease.as_mut().ok_or(Error::State)?
                        .restore(device.into_channel().ok().ok_or(Error::State)?)
                },
                Err(copy) => {
                    unsafe { *body.copy.get() = Some(copy); }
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
        rows: u32,
        step: &mut Step<'a>,
        layers: usize,
        flag: &'a AtomicU32,
        checkout: &mut dyn FnMut() -> Option<Lease<'a>>,
    ) -> Result<()> {
        let c = self.composition;
        let pointer = unsafe { c.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>() };
        let pcie = (0..layers as u32).any(|layer| unsafe {
            let table = c.join_bank().layer(layer);
            table.pcie != 0 && table.room != 0
                && (0..table.entries() as u32).any(|key| table.target(key) == Target::Probe)
        });
        // Every reader of the preceding Step drained.
        let body: &'a PromptBody<'a> = unsafe { &*pointer };
        body.rows.set(rows);
        body.pcie.set(pcie);
        self.walk_round = self.walk_round.wrapping_add(1);
        let args = u64::from(self.walk_round) << 16 | layers as u64;
        body.walked.store(args & !0xffff, Ordering::Release);
        // The worker waits for layer 0's doorbell and its release is the
        // last layer's `flag`; it raises each layer's `flag` itself.
        let prelude = unsafe { &*c.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
        if pcie || prelude.declared.list().1 != 0 {
            self.borrow_copy(checkout)?;
        }
        body.ticket.set(Ticket { step: step.id(), op: step.node_count() as u16 });
        let release = unsafe { Release::after_prepare(flag, layers as u32) };
        step.append(Node {
            device: 1,
            op: Op::Cpu {
                kernel: PROMPT,
                args: pointer as u64,
                rows: Rows { first: 0, count: rows },
                producer: Producer::NONE,
                release,
            },
            after: 0,
        })?;
        self.assist(step, args)?;
        Ok(())
    }
}
