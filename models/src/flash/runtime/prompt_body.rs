// SPDX-License-Identifier: MIT
//! A prompt chunk's every layer as one Program beside the CPU walk and helpers
//! (docs/design.md §5 B, "Flash expert dependencies"). Each layer's part
//! publishes its routing readback and expert input on `seq`. The worker, one
//! Op on the walk's AP, reads the layer's Join and groups, writes the
//! kept PCIe sources' operands and routed groups' table, polls the leased
//! COPY device across AP turns and raises `flag_a`, then shares CPU Experts; its
//! `flag` releases the combine. The Program holds one quantize and one grouped
//! GU and down launch a layer, recorded once, which read only that table.
use super::*;
use crate::flash::{
    walk::{prompt::{GROUP, Summary}, Share, Walk, PROMPT},
};
use core::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{fence, AtomicU32, Ordering},
};
use modelos_core::{
    gpu::{
        copy::Lease,
        program::CopyOperands,
    },
    model::join::Target,
    resources::{Device, Move, Producer, Release, Rows, Ticket},
};

/// Ring blobs one layer's PCIe share fills: the ring's two intervals.
const RING: usize = 2 * GROUP;

/// Worker inputs and the Step's original COPY device in its charged binding
/// frame. Only drained Steps may replace the row data or return the device.
pub(crate) struct PromptBody<'a> {
    composition: &'a Composition<'a>,
    model: &'a Model<'a>,
    resident: ResidentSources<'a>,
    // The owner lends its original device before posting, and takes it back
    // only after the worker Op (including every COPY completion) drains.
    pub(in crate::flash::runtime) copy: UnsafeCell<Option<modelos_core::gpu::device::mover::Mover<'a, 'a>>>,
    #[cfg(target_os = "linux")]
    pub(in crate::flash::runtime) vendor_copy: UnsafeCell<Option<crate::linux::VendorCopy<'a>>>,
    pub(crate) ticket: Cell<Ticket>,
    // Some(n) owes n source copies; Some(0) awaits CPU; None owes the CPU-tail COPY.
    pub(crate) groups: Cell<Option<(Summary, Option<u32>)>>,
}

impl<'a> PromptBody<'a> {
    /// Bind once in the pinned frame, before any Step can read its worker.
    pub(in crate::flash::runtime) unsafe fn bind(model: &'a Model<'a>, c: &'a Composition<'a>, resident: ResidentSources<'a>) {
        let pointer = c.host_pointer(HostBuffer::MtpBatch).cast::<Self>();
        core::ptr::addr_of_mut!((*pointer).composition).write(c);
        core::ptr::addr_of_mut!((*pointer).model).write(model);
        core::ptr::addr_of_mut!((*pointer).resident).write(resident);
        core::ptr::addr_of_mut!((*pointer).copy).write(UnsafeCell::new(None));
        #[cfg(target_os = "linux")]
        core::ptr::addr_of_mut!((*pointer).vendor_copy).write(UnsafeCell::new(None));
        core::ptr::addr_of_mut!((*pointer).ticket).write(Cell::new(Ticket { step: 0, op: 0 }));
        core::ptr::addr_of_mut!((*pointer).groups).write(Cell::new(None));
    }
    /// The source worker alone drives this Step's retained COPY device.
    pub(super) unsafe fn copy(&self, plan: &Move) -> Result<bool> {
        let device = (*self.copy.get()).as_mut().map(|copy| copy as &mut dyn Device);
        #[cfg(target_os = "linux")]
        let device = (*self.vendor_copy.get()).as_mut().map(|copy| copy as &mut dyn Device).or(device);
        let device = device.ok_or(Error::State)?;
        // Busy means this same ticket is already posted; only poll it again.
        device.post(self.ticket.get(), &Op::Move { plan }, &[])?;
        device.poll()?.map_or(Ok(false), |done| done.result.map(|()| true))
    }
    /// One layer on the walk's AP, after its doorbell.
    ///
    /// # Safety
    /// The layer's route readback and expert input are visible (`seq`), and
    /// its groups and combine wait for this step's `flag_a` and `flag`.
    pub(crate) unsafe fn step(&self, walk: &mut Walk<'_>, layer: u32, rows: u32) -> Result<bool> {
        let c = self.composition;
        let g = c.layout();
        let policy = c.join_bank().layer(layer);
        let list = (&*c.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>()).list.get().cast::<CopyOperands>();
        let cached = self.groups.get();
        let (summary, gpu) = if let Some(groups) = cached { groups } else {
            let (ids, mut tables) = c.routing(rows);
            let summary = tables.build(ids, g.top_k, policy, false)?;
            let ring = c.device(DeviceBuffer::StreamRing).address();
            let blob_bytes = self.model.experts().format(layer).map_err(|_| Error::Invalid)?.bytes;
            let pointers = c.host_pointer(HostBuffer::GroupPointers).cast::<u64>();
            let starts = c.host_pointer(HostBuffer::GroupStarts).cast::<u32>();
            let (mut groups, mut gpu) = (0, 0);
            let list = core::slice::from_raw_parts_mut(list, RING);
            // Prelude COPY drained; reuse its charged list through this layer's fence.
            for &expert in &tables.order[..summary.gpu_experts] {
                let address = if policy.target(expert) == Target::Probe {
                    let address = ring + gpu as u64 * blob_bytes;
                    *list.get_mut(gpu).ok_or(Error::Capacity)? = CopyOperands {
                        source: (&*walk.fills).source.tier.kept_gpu(layer, expert).ok_or(Error::State)?.0,
                        destination: address,
                        bytes: u32::try_from(blob_bytes).map_err(|_| Error::Capacity)?,
                    };
                    gpu += 1;
                    address
                } else {
                    self.resident.blob(layer, expert).ok_or(Error::State)?
                };
                if tables.counts[expert as usize] == 0 { continue; }
                pointers.add(groups).write(address);
                starts.add(groups).write(tables.offsets[expert as usize]);
                groups += 1;
            }
            starts.add(groups).write(summary.gpu_rows);
            c.host_pointer(HostBuffer::GroupCounts).cast::<u32>().write(groups as u32);
            (summary, Some(gpu as u32))
        };
        let cpu = core::slice::from_raw_parts(c.host_pointer(HostBuffer::Order).cast::<u32>()
            .add(summary.gpu_experts), summary.experts - summary.gpu_experts);
        let share = Share {
            x: c.host_pointer(HostBuffer::Input).cast(),
            ymiss: c.host_pointer(HostBuffer::Routed).cast(), ..walk.window()
        };
        if cached.is_none() {
            if summary.cpu_rows != 0 { walk.open_inputs(rows); }
            walk.dispatch = (!cpu.is_empty()).then(|| (&*walk.fills).begin_dispatch(layer, cpu, share))
                .transpose()?.map(|(n, request, started)| (0, n, request, Some(started)));
            self.groups.set(Some((summary, gpu)));
        }
        if let Some(gpu) = gpu {
            if gpu != 0 && !self.copy(&Move::EMPTY.listed(list as u64, gpu))? {
                // The source board is already published. This AP can share its
                // ready CPU rows just like the helpers while COPY progresses.
                walk.take();
                return Ok(false);
            }
            self.groups.set(Some((summary, Some(0))));
            fence(Ordering::SeqCst);
            (*walk.flag_a).store(layer + 1, Ordering::Release);
            if !walk.dispatch(layer, cpu, share)? { return Ok(false); }
            let bytes = self.model.experts().format(layer).map_err(|_| Error::Invalid)?.n as u64 * 4;
            list.write(CopyOperands {
                source: c.host(HostBuffer::Routed).address() + u64::from(summary.gpu_rows) * bytes,
                destination: c.device(DeviceBuffer::Routed).address() + u64::from(summary.gpu_rows) * bytes,
                bytes: (u64::from(summary.cpu_rows) * bytes) as u32,
            });
            self.groups.set(Some((summary, None)));
        }
        if summary.cpu_rows != 0 && !self.copy(&Move::EMPTY.listed(list as u64, 1))? { return Ok(false); }
        self.groups.set(None);
        Ok(true)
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
            None => checkout().ok_or(Error::State)
                .inspect_err(|error| note(b"ROLE_FLASH_PREPARE site=", &[(b"", 6), (b" code=", *error as u64)]))?,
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
        if let Some(lease) = self.copy_lease.take() {
            let released = match unsafe { (*body.copy.get()).take() } {
                Some(copy) => unsafe { copy.release(lease) }.map_err(|(copy, lease)| {
                    unsafe { *body.copy.get() = Some(copy); }
                    lease
                }),
                None => unsafe { lease.release() },
            };
            released.map_err(|lease| { self.copy_lease = Some(lease); Error::State })?;
        }
        Ok(())
    }
    /// The chunk's layers as one Program, the worker as the one CPU Op
    /// beside the Step's declared prelude Move.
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
        let copying = (0..layers as u32).any(|layer| unsafe {
            c.join_bank().layer(layer).split.iter().any(|&target| target != Target::Resident)
        });
        // Every reader of the preceding Step drained.
        let body: &'a PromptBody<'a> = unsafe { &*pointer };
        body.groups.set(None);
        // The worker waits for layer 0's doorbell and its release is the
        // last layer's `flag`; it raises each layer's `flag` itself.
        if copying {
            self.borrow_copy(checkout)?;
        }
        body.ticket.set(Ticket { step: step.id(), op: step.node_count() as u16 });
        let release = unsafe { Release::after_prepare(flag, layers as u32) };
        step.append(Node {
            device: 1,
            op: Op::Cpu {
                kernel: PROMPT,
                args: pointer as u64,
                rows: Rows { first: layers as u32, count: rows },
                producer: Producer::NONE,
                release,
            },
            after: 0,
        });
        self.assist(step);
        Ok(())
    }
}
