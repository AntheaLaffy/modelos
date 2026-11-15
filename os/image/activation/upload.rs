// SPDX-License-Identifier: MIT
//! Original immutable tensor payloads -> real VRAM through the SAME private
//! Space, inherited Channel, CAB5 builder, GpuDevice and whole activation Step.
use super::body::{Body, LoadedPart};
use crate::{
    engine::{Device, Node, Op, Status, Step},
    gpu::{
        dma::{self, DmaCopy},
        execution::{Flight, GpuDevice, Key, Submission},
        page_tables::Mapping,
    },
    image::{NativePart, MappedPart},
    memory::{self, Kind, ObjectId, Tier},
    platform::{
        gpu::{
            channels::Taken,
            space::{Mapped, Pending, Reservation, Space},
        },
        objects::{self, RamBuffer},
    },
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};
// Weights and rotary each need a source and destination, plus command RAM.
// These are format roles, never Request, prompt, model or module capacities.
const MAPS: usize = 5;
struct Slot {
    id: Option<ObjectId>,
    reservation: Option<Reservation>,
    pending: Option<Pending>,
    mapped: Option<Mapped>,
}
fn layout(at: usize, n: usize, a: usize) -> Result<(usize, usize)> {
    let start = at
        .checked_add(a - 1)
        .map(|v| v & !(a - 1))
        .ok_or(Error::Capacity)?;
    Ok((
        start,
        start
            .checked_add(n)
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?,
    ))
}
/// Retains all accepted work and every partial allocation/map on failure.
/// No Drop resets channels, frees backing or publishes initialized tensors.
#[must_use = "Retain tensor upload owners through the whole actual Step or reset"]
pub struct Upload<'c> {
    parts: [LoadedPart; 2],
    metadata: Option<RamBuffer>,
    command: Option<RamBuffer>,
    slots: *mut Slot,
    refs: *mut &'static Mapping,
    copies: *mut DmaCopy,
    flights: *mut Flight,
    copy_count: usize,
    depth: usize,
    taken: Option<Taken<'c>>,
    device: Option<GpuDevice<'static, 'c>>,
    step: Option<Step<'static, 1, 0>>,
    mapped: usize,
    id: u64,
    queue: u32,
    rm_handle: u32,
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    failed: Option<Error>,
    mmu_error: Option<memory::Error>,
    done: bool,
    started: u64,
}
impl<'c> Upload<'c> {
    /// Borrow only the body's already fenced immutable original payloads, and
    /// consume one actual inherited channel exactly once. Failure returns its
    /// SAME owner, including allocations made before refusal.
    /// # Safety
    /// Serialized first activation; no model work has started in this Space.
    /// Retain Body, Space, original RAM/pins and this owner through all readers.
    pub unsafe fn new(
        body: &Body,
        taken: Taken<'c>,
        space: &mut Space<'_>,
        now: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>, Option<Taken<'c>>)> {
        let parts = match (body.part(NativePart::Weights), body.part(NativePart::Rotary)) {
            (Ok(w), Ok(r)) => [w, r],
            _ => return Err((Error::State, None, Some(taken))),
        };
        let id = match body.next_step_id() {
            Ok(id) if id != 0 && id < u64::MAX => id,
            _ => return Err((Error::Capacity, None, Some(taken))),
        };
        let depth = taken.channel.depth();
        let queue = taken.id;
        let rm_handle = taken.rm_handle;
        let compute = taken.compute;
        let mut this = Self {
            parts,
            metadata: None,
            command: None,
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            copies: ptr::null_mut(),
            flights: ptr::null_mut(),
            copy_count: 0,
            depth,
            taken: Some(taken),
            device: None,
            step: None,
            mapped: 0,
            id,
            queue,
            rm_handle,
            compute,
            failed: None,
            mmu_error: None,
            done: false,
            started: now,
        };
        match this.prepare(space) {
            Ok(()) => Ok(this),
            Err(e) => {
                this.failed = Some(e);
                Err((e, Some(this), None))
            }
        }
    }
    unsafe fn prepare(&mut self, space: &mut Space<'_>) -> Result<()> {
        let count = self.parts.iter().try_fold(0usize, |n, p| {
            let chunks = p.source.bytes.div_ceil(u32::MAX as u64);
            n.checked_add(usize::try_from(chunks).map_err(|_| Error::Capacity)?)
                .ok_or(Error::Capacity)
        })?;
        let words = count
            .checked_mul(11)
            .and_then(|n| n.checked_add(6))
            .filter(|n| *n < (1 << 21))
            .ok_or(Error::Capacity)?;
        let command_bytes = words
            .checked_mul(4)
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(4095))
            .map(|n| n & !4095)
            .ok_or(Error::Capacity)?;
        let (slots, end) = layout(0, MAPS * size_of::<Slot>(), align_of::<Slot>())?;
        let (refs, end) = layout(end, MAPS * size_of::<&Mapping>(), align_of::<&Mapping>())?;
        let (copies, end) = layout(
            end,
            count
                .checked_mul(size_of::<DmaCopy>())
                .ok_or(Error::Capacity)?,
            align_of::<DmaCopy>(),
        )?;
        let (flights, end) = layout(
            end,
            self.depth
                .checked_mul(size_of::<Flight>())
                .ok_or(Error::Capacity)?,
            align_of::<Flight>(),
        )?;
        self.metadata = Some(
            RamBuffer::allocate(
                4,
                end as u64,
                align_of::<Slot>().max(align_of::<Flight>()) as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        let base = self.metadata.as_ref().unwrap().pointer();
        self.slots = base.add(slots).cast();
        self.refs = base.add(refs).cast();
        self.copies = base.add(copies).cast();
        self.flights = base.add(flights).cast();
        self.copy_count = count;
        for i in 0..MAPS {
            self.slots.add(i).write(Slot {
                id: None,
                reservation: None,
                pending: None,
                mapped: None,
            });
        }
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        self.command =
            Some(RamBuffer::allocate(4, command_bytes as u64, 4096).map_err(|_| Error::Capacity)?);
        // Distinct original RAM Objects and newly charged VRAM Objects. Never
        // fabricate a Mapping or infer a GPU alias from a physical/CPU pointer.
        for i in 0..MAPS {
            let (id, bytes, alignment) = if i == 4 {
                let c = self.command.as_ref().unwrap();
                (c.object(), c.physical().bytes, 4096)
            } else {
                let p = &self.parts[i / 2];
                let bytes = p.owner.physical().bytes;
                let id = if i & 1 == 0 {
                    p.object()
                } else {
                    match space.allocate(Kind::Tensor, Tier::Vram, bytes, 2 << 20) {
                        Ok(id) => id,
                        Err(e) => {
                            self.mmu_error = Some(e);
                            return Err(Error::Capacity);
                        }
                    }
                };
                (id, bytes, 2 << 20)
            };
            let slot = &mut *self.slots.add(i);
            slot.id = Some(id);
            match space.reserve(bytes, alignment) {
                Ok(r) => slot.reservation = Some(r),
                Err(e) => {
                    self.mmu_error = Some(e);
                    return Err(Error::Capacity);
                }
            }
        }
        Ok(())
    }
    /// One new map, one pending MMU fence, or one original GPU Step action per
    /// existing owner pass. Busy retains its exact ticket; timeout is quarantine.
    pub fn poll(&mut self, space: &mut Space<'_>, now: u64) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let result = unsafe { self.advance(space) };
        if let Err(e) = result {
            self.failed = Some(e);
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        result
    }
    unsafe fn advance(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if self.mapped < MAPS {
            let slot = &mut *self.slots.add(self.mapped);
            if let Some(pending) = slot.pending.take() {
                match pending.finish(space) {
                    Ok(m) => {
                        slot.mapped = Some(m);
                        self.mapped += 1;
                    }
                    Err((memory::Error::Busy, p)) => slot.pending = Some(p),
                    Err((e, p)) => {
                        slot.pending = Some(p);
                        self.mmu_error = Some(e);
                        return Err(Error::Engine);
                    }
                }
            } else {
                let r = slot.reservation.take().ok_or(Error::State)?;
                match space.map(slot.id.ok_or(Error::State)?, r) {
                    Ok(p) => slot.pending = Some(p),
                    Err((e, r)) => {
                        slot.reservation = Some(r);
                        self.mmu_error = Some(e);
                        return Err(Error::Engine);
                    }
                }
            }
            return Ok(false);
        }
        if self.step.is_none() {
            self.prepare_step()?;
        }
        let step = self.step.as_mut().unwrap();
        let device = self.device.as_mut().ok_or(Error::State)?;
        if let Some(c) = device.poll()? {
            step.complete(0, c)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [device])?;
            return Ok(false);
        }
        let n = step.drained_node(0)?;
        if step.id() != self.id
            || !step.batch().is_empty()
            || n.device != 0
            || !matches!(n.op,Op::Gpu{program,segment:0,bindings}if program==self.id&&bindings==self.id)
        {
            return Err(Error::Stale);
        }
        self.done = true;
        Ok(true)
    }
    unsafe fn prepare_step(&mut self) -> Result<()> {
        for i in 0..MAPS {
            let mapping: &'static Mapping = (*self.slots.add(i))
                .mapped
                .as_ref()
                .ok_or(Error::State)?
                .mapping();
            self.refs.add(i).write(mapping);
        }
        let maps = core::slice::from_raw_parts(self.refs, MAPS);
        let command = self.command.as_ref().unwrap();
        let signal_offset = command.physical().bytes - 4;
        let signal = &*command
            .pointer()
            .add(signal_offset as usize)
            .cast::<UnsafeCell<u32>>();
        ptr::write_volatile(signal.get(), 0);
        let release = maps[4].virtual_address() + signal_offset;
        let mut at = 0;
        for i in 0..2 {
            let mut offset = 0;
            let part = &self.parts[i];
            while offset < part.source.bytes {
                let bytes = (part.source.bytes - offset).min(u32::MAX as u64) as u32;
                self.copies.add(at).write(DmaCopy {
                    source: maps[2 * i].virtual_address() + part.offset() + offset,
                    destination: maps[2 * i + 1].virtual_address() + offset,
                    release,
                    value: 1,
                    bytes,
                });
                offset += bytes as u64;
                at += 1;
            }
        }
        if at != self.copy_count {
            return Err(Error::State);
        }
        let out = core::slice::from_raw_parts_mut(
            command.pointer().cast::<u32>(),
            signal_offset as usize / 4,
        );
        let words = dma::batch(
            core::slice::from_raw_parts(self.copies, self.copy_count),
            out,
        )
        .map_err(|_| Error::Invalid)?;
        let key = Key {
            program: self.id,
            segment: 0,
            bindings: self.id,
        };
        let submission = Submission::copy(
            key,
            maps[4].virtual_address(),
            words as u32,
            signal,
            1,
            maps,
        )?;
        let Taken {
            id,
            rm_handle,
            compute,
            channel,
        } = self.taken.take().ok_or(Error::State)?;
        let device = match GpuDevice::new(
            channel,
            &[],
            core::slice::from_raw_parts_mut(self.flights, self.depth),
        ) {
            Ok(d) => d,
            Err((e, channel)) => {
                self.taken = Some(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                });
                return Err(e);
            }
        };
        // Install the device before the last fallible setup so refusal retains the
        // exact channel and all potential writers; no completion is guessed.
        self.device = Some(device);
        self.device.as_mut().unwrap().prepare(submission)?;
        self.step = Some(Step::new(
            self.id,
            &[Node {
                device: 0,
                op: Op::Gpu {
                    program: self.id,
                    segment: 0,
                    bindings: self.id,
                },
                after: &[],
            }],
            &[],
        )?);
        Ok(())
    }
    /// Exact initialized VRAM payload mappings only after the complete CE Step.
    /// Code/modules/KV/inputs/Instance Binding are still separate activation work.
    pub fn tensor_parts(&self) -> Result<[MappedPart<'static>; 2]> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        unsafe {
            Ok([
                MappedPart {
                    source: self.parts[0].source,
                    mapping: (*self.slots.add(1)).mapped.as_ref().unwrap().mapping(),
                },
                MappedPart {
                    source: self.parts[1].source,
                    mapping: (*self.slots.add(3)).mapped.as_ref().unwrap().mapping(),
                },
            ])
        }
    }
    /// Exact hardware-fence failure, separate from the Step-level error.
    pub fn mmu_error(&self) -> Option<memory::Error> {
        self.mmu_error
    }
    /// Current map index for a retained hardware refusal diagnostic.
    pub fn map_index(&self) -> usize {
        self.mapped
    }
    /// Explicit original OS queue identity; not an RM handle or model ordinal.
    pub fn queue_id(&self) -> u32 {
        self.queue
    }
    /// The original completed Step, for composing the remaining activation.
    pub fn completed_step(&self) -> Result<&Step<'static, 1, 0>> {
        if !self.done {
            return Err(Error::State);
        }
        self.step.as_ref().ok_or(Error::State)
    }
    /// Return the same inherited Channel only after all actual accepted work.
    pub fn take_channel(&mut self) -> Result<Taken<'c>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        let device = self.device.take().ok_or(Error::State)?;
        let rm_handle = self.rm_handle;
        let compute = self.compute;
        match device.into_channel() {
            Ok(channel) => Ok(Taken {
                id: self.queue,
                rm_handle,
                compute,
                channel,
            }),
            Err(d) => {
                self.device = Some(d);
                Err(Error::State)
            }
        }
    }
}
