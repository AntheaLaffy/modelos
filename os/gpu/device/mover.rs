// SPDX-License-Identifier: MIT
//! `Op::Move` on a GPU channel's copy engine. A Move is Memory's plan between
//! two objects this owner has mapped (`ObjectMemory::copy_range`), the same
//! plan a disk read or a tier move posts. The mover finds both ends' VAs in
//! its mappings, encodes the plan as CAB5 linear copies of at most `chunk`
//! bytes (`gpu::dma::batch`), and fences it by that batch's one SYS release.
//! One Move is in flight at a time: a Step's Move nodes run one after another,
//! each posted on the fence of the one before.
use crate::{
    gpu::{dma::{self, DmaCopy}, execution::{GpuDevice, Key, Submission}, page_tables::Mapping},
    memory::Location,
    platform::objects,
    resources::{Completion, Device, ExecutionError as Error, ExecutionResult as Result, Op, Posted, Ticket, Work},
};
use core::{cell::UnsafeCell, ptr};

pub struct Mover<'a, 'c> {
    device: GpuDevice<'a, 'c>,
    live: &'a [&'a Mapping],
    commands: &'a mut [u32],
    push: u64,
    signal: &'a UnsafeCell<u32>,
    release: u64,
    copies: &'a mut [DmaCopy],
    key: Key,
    chunk: u64,
    posted: bool,
}
impl<'a, 'c> Mover<'a, 'c> {
    /// A mover over `device`, refused (and the device handed back) when its
    /// storage cannot hold one copy.
    ///
    /// # Safety
    /// `commands` is the CPU alias of command storage mapped at `push` in
    /// `live`; `signal` is the coherent CPU alias of the word mapped at
    /// `release`, written by nothing else while a Move is posted; every object
    /// a posted Move names stays mapped in `live` until its fence.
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
    ) -> core::result::Result<Self, (Error, GpuDevice<'a, 'c>)> {
        if chunk == 0 || chunk > u64::from(u32::MAX) || release & 3 != 0 || copies.is_empty() || commands.len() < 17 {
            return Err((Error::Invalid, device));
        }
        Ok(Self { device, live, commands, push, signal, release, copies, key, chunk, posted: false })
    }
    /// Name the mappings later Moves resolve through: a stage maps its
    /// sources as their loads fence, so the set grows (the same storage,
    /// a longer prefix).
    pub fn set_live(&mut self, live: &'a [&'a Mapping]) {
        self.live = live;
    }
    /// Whether a Move is in flight.
    pub fn in_flight(&self) -> bool {
        self.posted
    }
    /// The channel's device back, once no Move is in flight.
    pub fn into_device(self) -> core::result::Result<GpuDevice<'a, 'c>, Self> {
        if self.posted { Err(self) } else { Ok(self.device) }
    }
    /// The VA of `location..+bytes` through the first mapping whose object
    /// holds all of it.
    fn address(&self, location: Location, bytes: u64) -> Result<u64> {
        for map in self.live {
            // Serialized owner: the object table is read between its own posts.
            let Ok(object) = (unsafe { objects::with_memory(|m| m.get(map.object())) }) else { continue };
            if object.location.tier != location.tier {
                continue;
            }
            let Some(offset) = location.address.checked_sub(object.location.address) else { continue };
            let Some(inside) = offset.checked_sub(map.object_offset()) else { continue };
            if inside < map.bytes() && bytes <= map.bytes() - inside {
                return Ok(map.virtual_address() + inside);
            }
        }
        Err(Error::Invalid)
    }
}
impl Device for Mover<'_, '_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _batch: &[Work]) -> Result<Posted> {
        let Op::Move { plan } = *op else { return Err(Error::Invalid) };
        if self.posted {
            return Ok(Posted::Busy);
        }
        let object = plan.object();
        let source = self.address(object.location, object.bytes)?;
        let destination = self.address(plan.destination(), object.bytes)?;
        let (mut count, mut offset) = (0usize, 0u64);
        while offset < object.bytes {
            let bytes = (object.bytes - offset).min(self.chunk) as u32;
            *self.copies.get_mut(count).ok_or(Error::Capacity)? = DmaCopy {
                source: source + offset,
                destination: destination + offset,
                release: self.release,
                bytes,
                value: 1,
            };
            count += 1;
            offset += u64::from(bytes);
        }
        if count == 0 {
            return Err(Error::Invalid);
        }
        let words = dma::batch(&self.copies[..count], self.commands).map_err(|_| Error::Capacity)?;
        // The release word is ours until this Move's fence (`new`'s contract).
        unsafe { ptr::write_volatile(self.signal.get(), 0) };
        let submission = unsafe { Submission::copy(self.key, self.push, words as u32, self.signal, 1, self.live)? };
        self.device.prepare(submission)?;
        let op = Op::Gpu { program: self.key.program, segment: self.key.segment, bindings: self.key.bindings };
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
