// SPDX-License-Identifier: MIT
//! `Op::Move` on a GPU channel's copy engine reads owner-retained COPY
//! operands after its producer dependency fences.
//! The same device handles disk uploads, tier moves and worker COPY, and fences
//! each encoded batch by its one SYS release.
//! One Move is in flight at a time: a Step's Move nodes run one after another,
//! each posted on the fence of the one before.
use crate::{
    gpu::{
        dma,
        channel::Channel,
        execution::{GpuDevice, Submission},
        program::CopyOperands,
        page_tables::Mapping,
    },
    memory::{state::transfer::MappedRange, CoherentRam, MemoryRegion, Tier},
    resources::{
        execution::{Error, Result},
        Completion, Device, Op, Posted, Ticket, Work,
    },
};
use core::{borrow::BorrowMut, cell::UnsafeCell, marker::PhantomData};

#[must_use = "Retain the COPY device through the Step's drainage"]
pub struct Mover<'a, 'c, D = GpuDevice<'a, 'c>> {
    device: D,
    _channel: PhantomData<&'c ()>,
    commands: &'a mut [u32],
    push: MemoryRegion<&'a Mapping>,
    signal: &'a UnsafeCell<u32>,
    release: u64,
    /// A Move with no transfers still owes the Step one completion.
    empty: Option<Ticket>,
    /// A stage's own prepared Program (Code's module upload), installed on
    /// the channel's device when its `Op::Gpu` node posts.
    gpu: Option<Submission<'a>>,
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
        Self::with_device(GpuDevice::new(channel), (commands, words), (release, signal))
    }
    /// Bind COPY staging to the owner's existing device or its leased channel.
    ///
    /// # Safety
    /// The same mapping, alias and retention contract as `bind` applies.
    pub unsafe fn with_device<D: BorrowMut<GpuDevice<'a, 'c>>>(
        device: D,
        (commands, words): (MappedRange<'a>, &'a mut [u32]),
        (release, signal): (MappedRange<'a>, &'a UnsafeCell<u32>),
    ) -> Mover<'a, 'c, D> {
        Mover {
            device,
            _channel: PhantomData,
            push: commands.commands(0, words.len()),
            commands: words,
            signal,
            release: release.address(),
            empty: None,
            gpu: None,
        }
    }
    /// Bind the owner's mapped command RAM, whose last word is its release.
    ///
    /// # Safety
    /// The command mapping and CPU alias name this same retained RAM Object.
    /// Keep it and every operand's backing through Step drainage, as for `bind`.
    pub unsafe fn over_command<D: BorrowMut<GpuDevice<'a, 'c>>>(
        command: &MemoryRegion<CoherentRam>,
        device: D,
        mapping: &'a Mapping,
    ) -> Mover<'a, 'c, D> {
        let offset = command.physical().bytes - 4;
        let signal = &*command.pointer().add(offset as usize).cast::<UnsafeCell<u32>>();
        let commands =
            core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), offset as usize / 4);
        Self::with_device(
            device,
            (MappedRange::new(mapping, 0, offset), commands),
            (MappedRange::new(mapping, offset, 4), signal),
        )
    }
    /// Hold a stage's prepared Program for its `Op::Gpu` node.
    pub fn prepare_gpu(&mut self, submission: Submission<'a>) {
        self.gpu = Some(submission);
    }
    /// The channel's device back, once no Move is in flight.
    pub fn into_device(self) -> core::result::Result<GpuDevice<'a, 'c>, Self> {
        if self.in_flight() { Err(self) } else { Ok(self.device) }
    }
}
impl<'a, 'c, D: BorrowMut<GpuDevice<'a, 'c>>> Mover<'a, 'c, D> {
    /// Whether a Move is in flight.
    pub fn in_flight(&self) -> bool {
        self.empty.is_some() || self.device.borrow().in_flight() != 0
    }
}
impl<'a, 'c, D: BorrowMut<GpuDevice<'a, 'c>>> Device for Mover<'a, 'c, D> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _batch: &[Work]) -> Result<Posted> {
        if self.in_flight() {
            return Ok(Posted::Busy);
        }
        let plan = match *op {
            Op::Move { plan } => plan,
            Op::Gpu => {
                // A stage's own Program on the same channel: installed
                // once, then posted like any Program Op.
                if let Some(submission) = self.gpu.take() {
                    self.device.borrow_mut().prepare(submission)?;
                }
                return self.device.borrow_mut().post(ticket, op, &[]);
            }
            _ => return Err(Error::Invalid),
        };
        let (list, capacity) = plan.list();
        // The Step's producer dependency fenced before post reads this list.
        let list = if capacity == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(list as *const CopyOperands, capacity as usize) }
        };
        let count = list.iter().position(|copy| copy.bytes == 0).unwrap_or(list.len());
        if count == 0 {
            self.empty = Some(ticket);
            return Ok(Posted::Accepted);
        }
        let copies = list[..count].iter().map(|copy| copy.with_release(self.release, 1));
        let words = dma::encode_batch(copies, false, self.commands).map_err(|_| Error::Capacity)?;
        // Channel resets the coherent release before publishing accepted commands.
        let started = unsafe { crate::platform::envelope::role_now_ns() };
        match unsafe { self.device.borrow_mut().channel.post(
            ticket, self.push.address(), words as u32, self.signal.get(), 1,
        ) } {
            Ok(()) => {
                let bytes = if plan.object().location.tier == Tier::Ram && plan.destination().tier == Tier::Vram {
                    list[..count].iter().map(|copy| u64::from(copy.bytes)).sum()
                } else { 0 };
                self.device.borrow_mut().copying = Some((started, bytes));
                Ok(Posted::Accepted)
            },
            Err(crate::gpu::Error::Busy) => Ok(Posted::Busy),
            Err(_) => Err(Error::Engine),
        }
    }

    fn poll(&mut self) -> Result<Option<Completion>> {
        let mut completion = match self.empty.take() {
            Some(ticket) => Some(Completion { ticket, result: Ok(()), busy_ns: 0 }),
            None => self.device.borrow_mut().poll()?,
        };
        if let Some(done) = &mut completion {
            if let Some((started, bytes)) = self.device.borrow_mut().copying.take() {
                done.busy_ns = unsafe { crate::platform::envelope::role_now_ns() }.saturating_sub(started);
                if started != 0 && done.busy_ns != 0 && bytes != 0 {
                    let rate = (u128::from(bytes) * 1_000_000_000 / u128::from(done.busy_ns)) as u64;
                    let channel = &mut self.device.borrow_mut().channel;
                    channel.link = channel.link.max(rate);
                }
            }
            self.device.borrow_mut().clear_prepared()?;
        }
        Ok(completion)
    }
}

#[cfg(test)]
#[path = "mover_tests.rs"]
mod tests;
