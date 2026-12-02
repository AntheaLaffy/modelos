// SPDX-License-Identifier: MIT
//! `Op::Move` on a GPU channel's copy engine. A Move is Memory's plan between
//! two objects this owner has mapped (`ObjectMemory::copy_range`), the same
//! plan a disk read or a tier move posts. The mover finds both ends' VAs in
//! its mappings, encodes the plan as CAB5 linear copies of at most `chunk`
//! bytes (`gpu::dma::encode_batch`), and fences it by that batch's one SYS release.
//! One Move is in flight at a time: a Step's Move nodes run one after another,
//! each posted on the fence of the one before.
use crate::{
    gpu::{
        dma::{self, DmaCopy},
        channel::Channel,
        execution::{Flight, GpuDevice, Key, Submission},
        page_tables::Mapping,
    },
    memory::{CoherentRam, Location, MemoryRegion},
    platform::objects,
    resources::{
        execution::{Error, Result},
        Completion, Device, Op, Posted, Ticket, Work,
    },
};
use core::{cell::UnsafeCell, ptr};

pub struct Mover<'a, 'c> {
    device: GpuDevice<'a, 'c>,
    live: &'a [&'a Mapping],
    /// A later stage's mappings its Moves resolve through as well
    /// (Resources' restore spans), beside the creator's own.
    extra: &'a [&'a Mapping],
    commands: &'a mut [u32],
    push: MemoryRegion<&'a Mapping>,
    signal: &'a UnsafeCell<u32>,
    release: u64,
    copies: &'a mut [DmaCopy],
    key: Key,
    chunk: u64,
    posted: bool,
    /// A stage's own prepared Program (Code's module upload), installed on
    /// the channel's device when its `Op::Gpu` node posts.
    gpu: Option<Submission<'a>>,
    /// That Program is installed and waits only for the channel.
    gpu_installed: bool,
}
impl<'a, 'c> Mover<'a, 'c> {
    /// A mover on `channel` over `command`, a coherent RAM region whose last
    /// word is the release signal; the push buffer sits at `push` in `live`.
    ///
    /// # Safety
    /// `flights` and `copies` are exclusive storage that outlives the mover;
    /// the rest as `new`.
    pub unsafe fn over_command(
        command: &MemoryRegion<CoherentRam>,
        channel: Channel<'c>,
        flights: &'a mut [Flight],
        live: &'a [&'a Mapping],
        copies: &'a mut [DmaCopy],
        push: u64,
        key: Key,
        chunk: u64,
    ) -> Self {
        let offset = command.physical().bytes - 4;
        let signal = &*command.pointer().add(offset as usize).cast::<UnsafeCell<u32>>();
        let commands =
            core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), offset as usize / 4);
        let device = GpuDevice::new(channel, &[], flights);
        Self::new(device, live, commands, push, signal, push + offset, copies, key, chunk)
    }
    /// A mover over `device`.
    ///
    /// # Safety
    /// `commands` is the CPU alias of command storage mapped at `push` in
    /// `live`, holding at least 17 words; `copies` holds one copy at least;
    /// `release` is 4-aligned and `chunk` fits a `u32`; `signal` is the
    /// coherent CPU alias of the word mapped at `release`, written by nothing
    /// else while a Move is posted; every object a posted Move names stays
    /// mapped in `live` until its fence.
    pub unsafe fn new(
        device: GpuDevice<'a, 'c>,
        live: &'a [&'a Mapping],
        commands: &'a mut [u32],
        push: u64,
        signal: &'a UnsafeCell<u32>,
        release: u64,
        copies: &'a mut [DmaCopy],
        key: Key,
        chunk: u64,
    ) -> Self {
        let push = live
            .iter()
            .find_map(|map| {
                let offset = push.checked_sub(map.virtual_address())?;
                MemoryRegion::mapped(map, offset, (commands.len() as u64) * 4).ok()
            })
            // The owner places the push buffer inside one of `live`'s Mappings.
            .unwrap();
        Self {
            device,
            live,
            extra: &[],
            commands,
            push,
            signal,
            release,
            copies,
            key,
            chunk,
            posted: false,
            gpu: None,
            gpu_installed: false,
        }
    }
    /// Name the mappings later Moves resolve through: a stage maps its
    /// sources as their loads fence, so the set grows (the same storage,
    /// a longer prefix).
    pub fn set_live(&mut self, live: &'a [&'a Mapping]) {
        self.live = live;
    }
    /// Name a later stage's mappings, which its Moves resolve through
    /// beside the creator's.
    pub fn set_extra(&mut self, extra: &'a [&'a Mapping]) {
        self.extra = extra;
    }
    /// Hold a stage's prepared Program for its `Op::Gpu` node.
    pub fn prepare_gpu(&mut self, submission: Submission<'a>) {
        self.gpu = Some(submission);
    }
    /// Whether a Move is in flight.
    pub fn in_flight(&self) -> bool {
        self.posted
    }
    /// The channel's device back, once no Move is in flight.
    pub fn into_device(self) -> core::result::Result<GpuDevice<'a, 'c>, Self> {
        if self.posted {
            Err(self)
        } else {
            Ok(self.device)
        }
    }
    /// The VA of `location..+bytes` through the first mapping whose object
    /// holds all of it.
    fn region(&self, location: Location, bytes: u64) -> Result<MemoryRegion<&'a Mapping>> {
        let (map, inside) = self
            .live
            .iter()
            .chain(self.extra.iter())
            .find_map(|map| {
                // Select the mapping that contains the physical span before
                // projecting its VA; region construction does not search mappings.
                let object = unsafe { objects::with_memory(|m| m.get(map.object())) }.ok()?;
                let inside = location
                    .address
                    .checked_sub(object.location.address + map.object_offset())?;
                (object.location.tier == location.tier && inside + bytes <= map.bytes())
                    .then_some((*map, inside))
            })
            .ok_or(Error::Invalid)?;
        MemoryRegion::mapped(map, inside, bytes).map_err(|_| Error::Invalid)
    }
}
impl Device for Mover<'_, '_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _batch: &[Work]) -> Result<Posted> {
        if self.posted {
            return Ok(Posted::Busy);
        }
        let plan = match *op {
            Op::Move { plan } => plan,
            Op::Gpu { .. } => {
                // A stage's own Program on the same channel: installed
                // once, then posted like any Program Op.
                if !self.gpu_installed {
                    let submission = self.gpu.take().ok_or(Error::State)?;
                    self.device.prepare(submission)?;
                    self.gpu_installed = true;
                }
                let posted = self.device.post(ticket, op, &[])?;
                if posted == Posted::Accepted {
                    self.posted = true;
                    self.gpu_installed = false;
                }
                return Ok(posted);
            }
            _ => return Err(Error::Invalid),
        };
        let object = plan.object();
        let source = self.region(object.location, object.bytes)?;
        let destination = self.region(plan.destination(), object.bytes)?;
        let (mut count, mut offset) = (0usize, 0u64);
        while offset < object.bytes {
            let bytes = (object.bytes - offset).min(self.chunk) as u32;
            *self.copies.get_mut(count).ok_or(Error::Capacity)? = DmaCopy {
                source: source.address() + offset,
                destination: destination.address() + offset,
                release: self.release,
                bytes,
                value: 1,
            };
            count += 1;
            offset += u64::from(bytes);
        }
        let words =
            dma::encode_batch(self.copies[..count].iter().copied(), false, self.commands)
                .map_err(|_| Error::Capacity)?;
        // The release word is ours until this Move's fence (`new`'s contract).
        unsafe { ptr::write_volatile(self.signal.get(), 0) };
        let push = MemoryRegion::mapped(
            self.push.mapping(),
            self.push.address() - self.push.mapping().virtual_address(),
            (words as u64) * 4,
        )
        .map_err(|_| Error::Invalid)?;
        let submission = unsafe { Submission::copy(self.key, push, self.signal, 1, self.live) };
        self.device.prepare(submission)?;
        let op = Op::Gpu {
            program: self.key.program,
            segment: self.key.segment,
            bindings: self.key.bindings,
        };
        match self.device.post(ticket, &op, &[])? {
            Posted::Accepted => {
                self.posted = true;
                Ok(Posted::Accepted)
            }
            Posted::Busy => {
                self.device.clear_prepared()?;
                Ok(Posted::Busy)
            }
        }
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        let completion = self.device.poll()?;
        if completion.is_some() {
            self.posted = false;
            self.device.clear_prepared()?;
        }
        Ok(completion)
    }
}

#[cfg(test)]
#[path = "mover_tests.rs"]
mod tests;
