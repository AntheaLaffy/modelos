// SPDX-License-Identifier: MIT
//! One original host-control Program/Step on an inherited idle copy channel.
//! The existing activation owner ticks this; no second device or service loop.
use crate::{
    gpu::{
        access,
        device::{channels::Taken, space::Space},
        execution::{Flight, GpuDevice, Key, Submission},
        page_tables::Mapping,
    },
    image::activation::retirement::Allocation,
    platform::objects::RamBuffer,
    resources::{Device, Op, Status},
    step::{Node, Step},
    Error, Result,
};
use core::{cell::UnsafeCell, mem::size_of, ptr};
const KEY: Key = Key {
    program: 0xc365,
    segment: 0,
    bindings: 1,
};
/// All physical owners remain here on failure; DMA storage is never dropped.
pub(crate) struct Clear {
    frame: Option<RamBuffer>,
    mapping: Allocation,
    taken: Option<Taken<'static>>,
    device: Option<GpuDevice<'static, 'static>>,
    step: Option<Step<'static, 1, 0>>,
    version: Option<u64>,
    sequence: u64,
    depth: usize,
    failed: Option<Error>,
}
impl Clear {
    pub(crate) fn new(taken: Taken<'static>) -> Self {
        let depth = taken.channel.depth();
        Self {
            frame: None,
            mapping: Allocation::new(),
            taken: Some(taken),
            device: None,
            step: None,
            version: None,
            sequence: 0,
            depth,
            failed: None,
        }
    }
    pub(crate) fn failed(&self) -> Option<Error> {
        self.failed
    }
    /// # Safety
    /// Stationary owner (Box), serialized with this same Space and channels.
    pub(crate) unsafe fn poll(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let result = self.advance(space);
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }
    unsafe fn advance(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if let Some(step) = self.step.as_mut() {
            let device = self.device.as_mut().ok_or(Error::State)?;
            if let Some(done) = device.poll()? {
                step.complete(0, done)?;
            }
            if let Some(error) = step.failure() {
                return Err(error);
            }
            if step.status() != Status::Complete {
                step.post_ready(&mut [device])?;
                return Ok(false);
            }
            device.clear_prepared()?;
            self.step = None;
            let version = self.version.take().ok_or(Error::State)?;
            return space
                .arm_counter_notifications(version)
                .map_err(|_| Error::Engine);
        }
        let (version, active) = space.counter_epoch().map_err(|_| Error::Engine)?;
        if active {
            return Ok(false);
        }
        let version = version.ok_or(Error::Capacity)?;
        if self.frame.is_none() {
            let taken = self.taken.as_ref().ok_or(Error::State)?;
            let allocation = space
                .channel_allocation(taken.rm_handle)
                .map_err(|_| Error::Engine)?
                .ok_or(Error::State)?;
            if !allocation.privileged_methods() {
                return Err(Error::Invalid);
            }
            let bytes = 4096usize
                .checked_add(
                    taken
                        .channel
                        .depth()
                        .checked_mul(size_of::<Flight>())
                        .ok_or(Error::Capacity)?,
                )
                .and_then(|bytes| bytes.checked_add(size_of::<&Mapping>()))
                .ok_or(Error::Capacity)?;
            let bytes = bytes.checked_add(4095).ok_or(Error::Capacity)? & !4095;
            self.frame =
                Some(RamBuffer::allocate(4, bytes as u64, 4096).map_err(|_| Error::Capacity)?);
            let frame = self.frame.as_ref().unwrap();
            self.mapping.id = Some(frame.object());
            self.mapping.reservation = Some(
                space
                    .reserve_object(frame.object(), 4096)
                    .map_err(|_| Error::Capacity)?,
            );
        }
        if self.mapping.mapped.is_none()
            && !self.mapping.map_step(space).map_err(|_| Error::Engine)?
        {
            return Ok(false);
        }
        if !space
            .pause_counter_notifications()
            .map_err(|_| Error::Engine)?
        {
            return Ok(false);
        }
        let cpu = self.frame.as_ref().unwrap().pointer();
        let map: &'static Mapping =
            &*(self.mapping.mapped.as_ref().unwrap().mapping() as *const Mapping);
        let va = map.virtual_address();
        let signal: &'static UnsafeCell<u32> = &*cpu.add(256).cast();
        ptr::write_volatile(signal.get(), 0);
        let words = access::clear_program(va + 256, 1).map_err(|_| Error::Invalid)?;
        ptr::copy_nonoverlapping(words.as_ptr(), cpu.cast(), words.len());
        let depth = self.depth;
        if self.device.is_none() {
            let maps = cpu
                .add(4096 + depth * size_of::<Flight>())
                .cast::<&'static Mapping>();
            maps.write(map);
            let flight_pointer = cpu.add(4096).cast::<Flight>();
            for at in 0..depth {
                flight_pointer.add(at).write(Flight::FREE);
            }
            let flights: &'static mut [Flight] =
                core::slice::from_raw_parts_mut(flight_pointer, depth);
            let taken = self.taken.take().ok_or(Error::State)?;
            match GpuDevice::new(taken.channel, &[], flights) {
                Ok(device) => self.device = Some(device),
                Err((error, channel)) => {
                    self.taken = Some(Taken {
                        channel,
                        id: taken.id,
                        rm_handle: taken.rm_handle,
                        compute: taken.compute,
                    });
                    return Err(error);
                }
            }
        }
        let maps: &'static [&'static Mapping] =
            core::slice::from_raw_parts(cpu.add(4096 + depth * size_of::<Flight>()).cast(), 1);
        let submission = Submission::copy(KEY, va, words.len() as u32, signal, 1, maps)?;
        self.device.as_mut().unwrap().prepare(submission)?;
        self.sequence = self.sequence.checked_add(1).ok_or(Error::Capacity)?;
        self.version = Some(version);
        self.step = Some(Step::new(
            self.sequence,
            &[Node {
                device: 0,
                op: Op::Gpu {
                    program: KEY.program,
                    segment: KEY.segment,
                    bindings: KEY.bindings,
                },
                after: &[],
            }],
            &[],
        )?);
        self.step
            .as_mut()
            .unwrap()
            .post_ready(&mut [self.device.as_mut().unwrap()])?;
        Ok(false)
    }
}
