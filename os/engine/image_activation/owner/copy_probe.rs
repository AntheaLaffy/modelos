// SPDX-License-Identifier: MIT
//! One timed copy on an inherited copy-engine channel over a mapping in the
//! owner's Space, posted once the GPU is attached. It measures the link rate
//! and, by fencing, shows the channel reaches the owner's private Space before
//! any `Move` runs there. The probe's buffer and mapping stay with the owner.
use super::Owner;
use crate::{
    engine::{Device, Node, Op, Status, Step},
    gpu::{
        device::{channels::Taken, space::Space},
        dma::{self, DmaCopy},
        execution::{Flight, GpuDevice, Key, Submission},
        page_tables::Mapping,
    },
    image::activation::retirement::Allocation,
    platform::envelope,
    memory::{CoherentRam, MemoryRegion},
};
use core::{
    cell::UnsafeCell,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};

static REQUESTED: AtomicBool = AtomicBool::new(false);

/// Ask the owner's next pass to post the probe.
pub(crate) fn request() {
    REQUESTED.store(true, Ordering::Release);
}

const PAGE: u64 = 4096;
/// The timed copy that measures the link: RAM to RAM through the copy
/// engine crosses PCIe once each way.
const TIMED: u64 = 32 << 20;
/// Four pages (the command page at 2, the signal page at 3), then the source
/// and destination of the timed copy.
const BYTES: u64 = 4 * PAGE + 2 * TIMED;
/// The longest the probe waits for its fence.
const PATIENCE_NS: u64 = 1_000_000_000;
const KEY: Key = Key {
    program: 0xC0B4,
    segment: 0,
    bindings: 1,
};

pub(super) struct CopyProbe {
    buffer: MemoryRegion<CoherentRam>,
    slot: Allocation,
    taken: Option<Taken<'static>>,
    /// The channel's queue, handle and compute, to hand it on whole.
    meta: (u32, u32, Option<crate::gpu::bootstrap::topology::Compute>),
    device: Option<GpuDevice<'static, 'static>>,
    step: Option<Step<'static>>,
    started: u64,
    done: bool,
    /// The device's flights and the submission's mapping list: the device
    /// borrows them, so they are declared after it and drop after it.
    flights: alloc::vec::Vec<Flight>,
    maps: Option<alloc::boxed::Box<[&'static Mapping; 1]>>,
}

impl CopyProbe {
    /// One pass: map, post, poll. `Some(())` once the copy fenced and the
    /// link rate is recorded.
    unsafe fn advance(&mut self, space: &mut Space<'_>, now: u64) -> crate::Result<Option<()>> {
        if self.slot.mapped.is_none()
            && !crate::image::activation::retirement::map_all(&mut self.slot, 0..1, space)
                .map_err(|_| crate::Error::Engine)?
        {
            return Ok(None);
        }
        if self.step.is_none() {
            self.started = now;
            self.post()?;
        }
        let device = self.device.as_mut().ok_or(crate::Error::State)?;
        let step = self.step.as_mut().ok_or(crate::Error::State)?;
        if let Some(completion) = device.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            if now.saturating_sub(self.started) > PATIENCE_NS {
                return Err(crate::Error::Engine);
            }
            step.post_ready(&mut [device])?;
            return Ok(None);
        }
        let elapsed = now.saturating_sub(self.started).max(1);
        let rate = TIMED * 1_000_000_000 / elapsed;
        crate::gpu::set_link_rate(rate);
        crate::log::note(b"ROLE_COPY_PROBE link bytes=", &[(b"", TIMED as u64), (b" elapsed_ns=", elapsed as u64), (b" bytes_per_s=", rate as u64)]);
        Ok(Some(()))
    }
    /// Post the timed copy (offsets into the probe's mapping) on the taken
    /// channel.
    unsafe fn post(&mut self) -> crate::Result<()> {
        let map: &'static Mapping = &*(self
            .slot
            .mapped
            .as_ref()
            .ok_or(crate::Error::State)?
            .mapping() as *const Mapping);
        let va = map.virtual_address();
        let cpu = self.buffer.pointer();
        let signal: &'static UnsafeCell<u32> = &*cpu.add(3 * PAGE as usize).cast();
        ptr::write_volatile(signal.get(), 0);
        let copy = [DmaCopy {
            source: va + 4 * PAGE,
            destination: va + 4 * PAGE + TIMED,
            release: va + 3 * PAGE,
            value: 1,
            bytes: TIMED as u32,
        }];
        let out = core::slice::from_raw_parts_mut(
            cpu.add(2 * PAGE as usize).cast::<u32>(),
            PAGE as usize / 4,
        );
        let words = dma::batch(&copy, out).map_err(|_| crate::Error::Invalid)?;
        let maps: &'static [&'static Mapping] =
            &*(&**self.maps.insert(alloc::boxed::Box::new([map])) as *const [&'static Mapping]);
        let push = crate::memory::MemoryRegion::mapped(map, 2 * PAGE, (words as u64) * 4)
            .map_err(|_| crate::Error::Invalid)?;
        let submission = Submission::copy(KEY, push, signal, 1, maps);
        let Taken { channel, .. } = self.taken.take().ok_or(crate::Error::State)?;
        self.flights = (0..channel.depth()).map(|_| Flight::FREE).collect();
        let flights: &'static mut [Flight] =
            core::slice::from_raw_parts_mut(self.flights.as_mut_ptr(), self.flights.len());
        let device = self.device.insert(GpuDevice::new(channel, &[], flights));
        device.prepare(submission)?;
        self.step = Some(Step::new(
            1,
            &[Node {
                device: 0,
                op: Op::Gpu {
                    program: KEY.program,
                    segment: KEY.segment,
                    bindings: KEY.bindings,
                },
                gated: false,
            }],
            &[],
        )?);
        Ok(())
    }
}

impl Owner {
    /// Post the copy probe when the control plane asked, then poll it to its
    /// fence and log what it found.
    pub(super) unsafe fn service_copy_probe(&mut self) {
        if self.copy_probe.is_none() {
            if !REQUESTED.swap(false, Ordering::AcqRel) {
                return;
            }
            match self.start_copy_probe() {
                Ok(probe) => {
                    self.copy_probe = Some(probe);
                    crate::log::note(b"ROLE_COPY_PROBE posted", &[]);
                }
                Err(code) => {
                    crate::log::note(b"ROLE_COPY_PROBE refused code=", &[(b"", code as u64)]);
                }
            }
            return;
        }
        let (Some(probe), Some(Ok(space))) = (self.copy_probe.as_mut(), self.gpu_space.as_mut())
        else {
            return;
        };
        if probe.done {
            return;
        }
        let now = envelope::role_now_ns();
        match probe.advance(space, now) {
            Ok(None) => {}
            Ok(Some(())) => {
                probe.done = true;
                // Hand the SAME fenced context back to the shared owner,
                // for model transfers, prefix migration or HOST control.
                let mut lent = false;
                if let Some(mut device) = probe.device.take() {
                    if device.clear_prepared().is_ok() {
                        match device.into_channel() {
                            Ok(channel) => {
                                let (id, rm_handle, compute) = probe.meta;
                                lent = self
                                    .copies
                                    .return_probe(Taken {
                                        id,
                                        rm_handle,
                                        compute,
                                        channel,
                                    })
                                    .is_ok();
                            }
                            Err(device) => probe.device = Some(device),
                        }
                    } else {
                        probe.device = Some(device);
                    }
                }
                crate::log::note(
                    b"ROLE_COPY_PROBE fenced elapsed_ns=",
                    &[(b"", now.saturating_sub(probe.started)), (b" returned_to_pool=", lent as u64)],
                );
            }
            Err(code) => {
                probe.done = true;
                crate::log::note(b"ROLE_COPY_PROBE failed code=", &[(b"", code as u64), (b" elapsed_ns=", now.saturating_sub(probe.started) as u64)]);
            }
        }
    }
    unsafe fn start_copy_probe(&mut self) -> crate::Result<CopyProbe> {
        let Some(Ok(space)) = self.gpu_space.as_mut() else {
            return Err(crate::Error::State);
        };
        let mut taken = Some(self.copies.take_probe().ok_or(crate::Error::Capacity)?);
        let result = (|| {
            let t = taken.as_ref().unwrap();
            let meta = (t.id, t.rm_handle, t.compute);
            let buffer = MemoryRegion::allocate(4, BYTES, PAGE).map_err(|_| crate::Error::Capacity)?;
            let mut slot = Allocation::new();
            slot.id = Some(buffer.object());
            slot.reservation = Some(
                space
                    .reserve_object(buffer.object(), PAGE)
                    .map_err(|_| crate::Error::Capacity)?,
            );
            Ok(CopyProbe {
                buffer,
                slot,
                taken: taken.take(),
                meta,
                device: None,
                step: None,
                started: envelope::role_now_ns(),
                done: false,
                flights: alloc::vec::Vec::new(),
                maps: None,
            })
        })();
        if result.is_err() {
            if let Some(taken) = taken {
                self.copies.return_probe(taken)?;
            }
        }
        result
    }
}
