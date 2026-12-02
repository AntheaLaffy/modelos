// SPDX-License-Identifier: MIT
//! One original host-control Program/Step on an inherited idle copy channel.
//! The existing activation owner ticks this; no second device or service loop.
use crate::{
    gpu::{
        access,
        device::{
            channels::Taken,
            slots::{Inflight, SlotDevice},
            space::Space,
        },
        execution::{Flight, GpuDevice, Key, Submission},
        page_tables::Mapping,
    },
    image::activation::retirement::Allocation,
    memory::{CoherentRam, MemoryRegion},
    resources::{Device, Op, SlotBatch, Status},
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
    frame: Option<MemoryRegion<CoherentRam>>,
    mapping: Allocation,
    taken: Option<Taken<'static>>,
    device: Option<GpuDevice<'static, 'static>>,
    step: Option<Step<'static>>,
    /// The Step's Map Op while the MMU device holds it.
    map: Inflight,
    /// The Step already carries this epoch's clear Op.
    clearing: bool,
    sequence: u64,
    depth: usize,
    meta: (u32, u32, Option<crate::gpu::bootstrap::topology::Compute>),
    failed: Option<Error>,
}

#[cfg(test)]
#[path = "counter_clear_tests.rs"]
mod tests;
impl Clear {
    pub(crate) fn new(taken: Taken<'static>) -> Self {
        let depth = taken.channel.depth();
        let meta = (taken.id, taken.rm_handle, taken.compute);
        Self {
            frame: None,
            mapping: Allocation::new(),
            taken: Some(taken),
            device: None,
            step: None,
            map: None,
            clearing: false,
            sequence: 0,
            depth,
            meta,
            failed: None,
        }
    }
    pub(crate) fn failed(&self) -> Option<Error> {
        self.failed
    }
    /// The charged command frame stays here while an idle context is lent to
    /// other work. A later context must fit that frame's actual ticket storage.
    pub(crate) fn can_bind(&self, taken: &Taken<'static>) -> bool {
        self.failed.is_none()
            && self.step.is_none()
            && self.device.is_none()
            && self.taken.is_none()
            && (self.frame.is_none() || taken.channel.depth() <= self.depth)
    }
    pub(crate) fn bind(&mut self, taken: Taken<'static>) {
        if self.frame.is_none() {
            self.depth = taken.channel.depth();
        }
        self.meta = (taken.id, taken.rm_handle, taken.compute);
        self.taken = Some(taken);
    }
    /// A clear Step, failure or uncollected native receipt keeps ownership.
    /// Frame/mappings remain retained for the next counter epoch.
    pub(crate) fn take_idle(&mut self) -> Option<Taken<'static>> {
        if self.failed.is_some() || self.step.is_some() {
            return None;
        }
        if let Some(taken) = self.taken.take() {
            if taken.channel.in_flight() {
                self.taken = Some(taken);
                return None;
            }
            return Some(taken);
        }
        let mut device = self.device.take()?;
        if device.clear_prepared().is_err() {
            self.device = Some(device);
            return None;
        }
        match device.into_channel() {
            Ok(channel) => Some(Taken {
                id: self.meta.0,
                rm_handle: self.meta.1,
                compute: self.meta.2,
                channel,
            }),
            Err(device) => {
                self.device = Some(device);
                None
            }
        }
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
            let mut slots = SlotDevice {
                inflight: &mut self.map,
                space: &mut *space,
            };
            if let Some(done) = slots.poll()? {
                step.complete(0, done)?;
            }
            if let Some(device) = self.device.as_mut() {
                if let Some(done) = device.poll()? {
                    step.complete(1, done)?;
                }
            }
            if let Some(error) = step.failure() {
                return Err(error);
            }
            if !self.clearing && self.mapping.mapped.is_some() {
                if !slots
                    .space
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
                let words = access::clear_program(va + 256, 1);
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
                    let taken = self.taken.take().ok_or(Error::State)?;
                    let flights: &'static mut [Flight] =
                        core::slice::from_raw_parts_mut(flight_pointer, taken.channel.depth());
                    self.device = Some(GpuDevice::new(taken.channel, &[], flights));
                }
                let maps: &'static [&'static Mapping] = core::slice::from_raw_parts(
                    cpu.add(4096 + depth * size_of::<Flight>()).cast(),
                    1,
                );
                let offset = va - maps[0].virtual_address();
                let push =
                    crate::memory::MemoryRegion::mapped(maps[0], offset, (words.len() as u64) * 4)
                        .map_err(|_| Error::Invalid)?;
                let submission = Submission::copy(KEY, push, signal, 1, maps);
                self.device.as_mut().unwrap().prepare(submission)?;
                slots.space.begin_counter_clear();
                step.append(Node {
                    device: 1,
                    op: Op::Gpu {
                        program: KEY.program,
                        segment: KEY.segment,
                        bindings: KEY.bindings,
                    },
                    gated: false,
                })?;
                step.seal()?;
                self.clearing = true;
            }
            if step.status() != Status::Complete {
                match self.device.as_mut() {
                    Some(device) => step.post_ready(&mut [&mut slots, device])?,
                    None => step.post_ready(&mut [&mut slots])?,
                };
                return Ok(false);
            }
            self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
            self.step = None;
            self.clearing = false;
            return space
                .arm_counter_notifications()
                .map_err(|_| Error::Engine);
        }
        if space.counter_armed() {
            return Ok(false);
        }
        if self.frame.is_none() {
            let taken = self.taken.as_ref().ok_or(Error::State)?;
            let bytes = 4096
                + taken.channel.depth() * size_of::<Flight>()
                + size_of::<&Mapping>();
            let bytes = (bytes + 4095) & !4095;
            self.frame =
                Some(MemoryRegion::allocate(4, bytes as u64, 4096).map_err(|_| Error::Capacity)?);
            let frame = self.frame.as_ref().unwrap();
            self.mapping.id = Some(frame.object());
            self.mapping.reservation = Some(
                space
                    .reserve_object(frame.object(), 4096)
                    .map_err(|_| Error::Capacity)?,
            );
        }
        self.sequence += 1;
        let mut step = Step::open(self.sequence, &[])?;
        step.append(Node {
            device: 0,
            op: Op::Map {
                batch: SlotBatch::new(&mut self.mapping, 0, 1),
            },
            gated: false,
        })?;
        step.post_ready(&mut [&mut SlotDevice {
            inflight: &mut self.map,
            space,
        }])?;
        self.step = Some(step);
        Ok(false)
    }
}
