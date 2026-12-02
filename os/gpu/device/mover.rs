// SPDX-License-Identifier: MIT
//! `Op::Move` on a GPU channel's copy engine. A Move is Memory's plan between
//! two mapped objects or the operand list its CPU producer wrote. The same
//! device handles disk uploads, tier moves and worker COPY. It finds object VAs in
//! its mappings, encodes the plan as CAB5 linear copies of at most `chunk`
//! bytes (`gpu::dma::encode_batch`), and fences it by that batch's one SYS release.
//! One Move is in flight at a time: a Step's Move nodes run one after another,
//! each posted on the fence of the one before.
use crate::{
    gpu::{
        dma::{self, DmaCopy},
        channel::Channel,
        execution::{GpuDevice, Submission},
        program::CopyOperands,
        page_tables::Mapping,
    },
    memory::{state::transfer::MappedRange, CoherentRam, Location, MemoryRegion},
    platform::objects,
    resources::{
        execution::{Error, Result},
        Completion, Device, Op, Posted, Ticket, Work,
    },
};
use core::cell::UnsafeCell;

#[must_use = "Retain the COPY device through the Step's drainage"]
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
    chunk: u64,
    /// A Move with no transfers still owes the Step one completion.
    empty: Option<Ticket>,
    /// A stage's own prepared Program (Code's module upload), installed on
    /// the channel's device when its `Op::Gpu` node posts.
    gpu: Option<Submission<'a>>,
    /// That Program is installed and waits only for the channel.
    gpu_installed: bool,
}
impl<'a, 'c> Mover<'a, 'c> {
    /// Bind a producer-written operand list to an idle independent COPY channel.
    ///
    /// # Safety
    /// The command and release mappings are the corresponding CPU/GPU aliases
    /// in this channel's space. Keep them, the producer and its operands through
    /// Step drainage; no other writer may use this staging before it drains.
    pub unsafe fn bind(
        channel: Channel<'c>,
        (commands, words): (MappedRange<'a>, &'a mut [u32]),
        (release, signal): (MappedRange<'a>, &'a UnsafeCell<u32>),
    ) -> Self {
        Self {
            device: GpuDevice::new(channel),
            live: &[],
            extra: &[],
            push: commands.commands(0, words.len()),
            commands: words,
            signal,
            release: release.address(),
            copies: &mut [],
            chunk: 0,
            empty: None,
            gpu: None,
            gpu_installed: false,
        }
    }
    /// A mover on `channel` over `command`, a coherent RAM region whose last
    /// word is the release signal; the push buffer sits at `push` in `live`.
    ///
    /// # Safety
    /// `copies` is exclusive storage that outlives the mover;
    /// the rest as `new`.
    pub unsafe fn over_command(
        command: &MemoryRegion<CoherentRam>,
        channel: Channel<'c>,
        live: &'a [&'a Mapping],
        copies: &'a mut [DmaCopy],
        push: u64,
        chunk: u64,
    ) -> Self {
        let offset = command.physical().bytes - 4;
        let signal = &*command.pointer().add(offset as usize).cast::<UnsafeCell<u32>>();
        let commands =
            core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), offset as usize / 4);
        let device = GpuDevice::new(channel);
        Self::new(device, live, commands, push, signal, push + offset, copies, chunk)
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
        chunk: u64,
    ) -> Self {
        let push = live
            .iter()
            .find_map(|map| {
                let offset = push.checked_sub(map.virtual_address())?;
                (offset < map.bytes()).then(|| MemoryRegion::mapped(map, offset, (commands.len() as u64) * 4))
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
            chunk,
            empty: None,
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
        self.empty.is_some() || self.device.in_flight() != 0
    }
    /// The channel's device back, once no Move is in flight.
    pub fn into_device(self) -> core::result::Result<GpuDevice<'a, 'c>, Self> {
        if self.in_flight() {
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
        Ok(MemoryRegion::mapped(map, inside, bytes))
    }
}
impl Device for Mover<'_, '_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _batch: &[Work]) -> Result<Posted> {
        if self.in_flight() {
            return Ok(Posted::Busy);
        }
        let plan = match *op {
            Op::Move { plan } => plan,
            Op::Gpu { .. } => {
                // A stage's own Program on the same channel: installed
                // once, then posted like any Program Op.
                if !self.gpu_installed {
                    self.device.prepare(self.gpu.take().ok_or(Error::State)?)?;
                    self.gpu_installed = true;
                }
                let posted = self.device.post(ticket, op, &[])?;
                if posted == Posted::Accepted {
                    self.gpu_installed = false;
                }
                return Ok(posted);
            }
            _ => return Err(Error::Invalid),
        };
        let (list, capacity) = plan.list();
        // The Step's producer dependency fenced before post reads this list.
        let list = (list != 0).then(|| unsafe {
            core::slice::from_raw_parts(list as *const CopyOperands, capacity as usize)
        });
        let count = if let Some(list) = list {
            list.iter().position(|copy| copy.bytes == 0).unwrap_or(list.len())
        } else {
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
            count
        };
        if count == 0 {
            self.empty = Some(ticket);
            return Ok(Posted::Accepted);
        }
        let copies = (0..count).map(|at| match list {
            Some(list) => list[at].with_release(self.release, 1),
            None => self.copies[at],
        });
        let words = dma::encode_batch(copies, false, self.commands).map_err(|_| Error::Capacity)?;
        // Channel resets the coherent release before publishing accepted commands.
        match unsafe { self.device.channel.post(
            ticket, self.push.address(), words as u32, self.signal.get(), 1,
        ) } {
            Ok(()) => Ok(Posted::Accepted),
            Err(crate::gpu::Error::Busy) => Ok(Posted::Busy),
            Err(_) => Err(Error::Engine),
        }
    }

    fn poll(&mut self) -> Result<Option<Completion>> {
        let completion = match self.empty.take() {
            Some(ticket) => Some(Completion { ticket, result: Ok(()), busy_ns: 0 }),
            None => self.device.poll()?,
        };
        if completion.is_some() {
            self.device.clear_prepared()?;
        }
        Ok(completion)
    }
}

#[cfg(test)]
#[path = "mover_tests.rs"]
mod tests;
