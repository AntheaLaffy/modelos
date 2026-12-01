// SPDX-License-Identifier: MIT
//! One copy on an inherited copy-engine channel (`COPY4`, then `COPY5`) over
//! a mapping in the owner's Space, posted once the GPU is attached (and on
//! `POST /modelos/control/probe/copy`). It answers whether those channels
//! see the owner's private Space before any `Move` runs there
//! (docs/design-status.md parts 8 and 12): a copy that fences with the
//! source's bytes lends its channel to the prompt checkpoints' shadows
//! (`memory::tier::CopyEngine`); any other answer keeps them copying to
//! RAM directly. The buffer and its mapping stay with the owner.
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
    log::puts,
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
/// Source page, destination page, command page, signal page.
/// The timed copy that measures the link: RAM to RAM through the copy
/// engine crosses PCIe once each way.
const TIMED: u64 = 32 << 20;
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
    step: Option<Step<'static, 1>>,
    started: u64,
    done: bool,
    /// When the timed copy was posted, once the page copy matched.
    timed: Option<u64>,
}

impl CopyProbe {
    fn pattern(i: usize) -> u8 {
        (i as u8) ^ 0x5a
    }
    /// One pass: map, post, poll. `Some(true)` once the copy fenced and the
    /// destination page holds the source page's bytes.
    unsafe fn advance(&mut self, space: &mut Space<'_>, now: u64) -> crate::Result<Option<bool>> {
        if self.slot.mapped.is_none()
            && !self
                .slot
                .map_step(space)
                .map_err(|_| crate::Error::Engine)?
        {
            return Ok(None);
        }
        if self.step.is_none() {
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
                source: va,
                destination: va + PAGE,
                release: va + 3 * PAGE,
                value: 1,
                bytes: PAGE as u32,
            }];
            let out = core::slice::from_raw_parts_mut(
                cpu.add(2 * PAGE as usize).cast::<u32>(),
                PAGE as usize / 4,
            );
            let words = dma::batch(&copy, out).map_err(|_| crate::Error::Invalid)?;
            let maps: &'static [&'static Mapping] =
                alloc::boxed::Box::leak(alloc::boxed::Box::new([map]));
            let push = crate::memory::MemoryRegion::mapped(map, 2 * PAGE, (words as u64) * 4)
                .map_err(|_| crate::Error::Invalid)?;
            let submission = Submission::copy(KEY, push, signal, 1, maps)?;
            let Taken { channel, .. } = self.taken.take().ok_or(crate::Error::State)?;
            let flights: &'static mut [Flight] = (0..channel.depth())
                .map(|_| Flight::FREE)
                .collect::<alloc::vec::Vec<_>>()
                .leak();
            let mut device = match GpuDevice::new(channel, &[], flights) {
                Ok(device) => device,
                Err((error, channel)) => {
                    let (id, rm_handle, compute) = self.meta;
                    self.taken = Some(Taken {
                        id,
                        rm_handle,
                        compute,
                        channel,
                    });
                    return Err(error);
                }
            };
            device.prepare(submission)?;
            self.device = Some(device);
            self.step = Some(Step::new(
                1,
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
        }
        let device = self.device.as_mut().ok_or(crate::Error::State)?;
        let step = self.step.as_mut().ok_or(crate::Error::State)?;
        if let Some(completion) = device.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            if now.saturating_sub(self.started) > PATIENCE_NS {
                return Err(crate::Error::Quarantined);
            }
            step.post_ready(&mut [device])?;
            return Ok(None);
        }
        if let Some(posted) = self.timed {
            let elapsed = now.saturating_sub(posted).max(1);
            let rate = TIMED * 1_000_000_000 / elapsed;
            crate::gpu::set_link_rate(rate);
            puts(c"ROLE_COPY_PROBE link bytes=");
            envelope::role_hex(TIMED);
            puts(c" elapsed_ns=");
            envelope::role_hex(elapsed);
            puts(c" bytes_per_s=");
            envelope::role_hex(rate);
            puts(c"\n");
            return Ok(Some(true));
        }
        let cpu = self.buffer.pointer();
        let same = (0..PAGE as usize)
            .all(|i| ptr::read_volatile(cpu.add(PAGE as usize + i)) == Self::pattern(i));
        if !same {
            return Ok(Some(false));
        }
        // The link's rate, as Strata probes it at start: one timed copy of
        // `TIMED` bytes on the same channel. A copy that cannot post leaves
        // the rate unmeasured and the channel's answer as it is.
        match self.post_timed(now) {
            Ok(()) => Ok(None),
            Err(_) => Ok(Some(true)),
        }
    }
    unsafe fn post_timed(&mut self, now: u64) -> crate::Result<()> {
        let map: &'static Mapping = &*(self
            .slot
            .mapped
            .as_ref()
            .ok_or(crate::Error::State)?
            .mapping() as *const Mapping);
        let va = map.virtual_address();
        let cpu = self.buffer.pointer();
        let signal: &'static UnsafeCell<u32> = &*cpu.add(3 * PAGE as usize).cast();
        let copy = [DmaCopy {
            source: va + 4 * PAGE,
            destination: va + 4 * PAGE + TIMED,
            release: va + 3 * PAGE,
            value: 2,
            bytes: TIMED as u32,
        }];
        let out = core::slice::from_raw_parts_mut(
            cpu.add(2 * PAGE as usize).cast::<u32>(),
            PAGE as usize / 4,
        );
        let words = dma::batch(&copy, out).map_err(|_| crate::Error::Invalid)?;
        let maps: &'static [&'static Mapping] =
            alloc::boxed::Box::leak(alloc::boxed::Box::new([map]));
        let push = crate::memory::MemoryRegion::mapped(map, 2 * PAGE, (words as u64) * 4)
            .map_err(|_| crate::Error::Invalid)?;
        let submission = Submission::copy(KEY, push, signal, 2, maps)?;
        let device = self.device.as_mut().ok_or(crate::Error::State)?;
        device.clear_prepared().map_err(|_| crate::Error::State)?;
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
                after: &[],
            }],
            &[],
        )?);
        self.timed = Some(now);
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
                    puts(c"ROLE_COPY_PROBE posted\n");
                }
                Err(code) => {
                    puts(c"ROLE_COPY_PROBE refused code=");
                    envelope::role_hex(code as u64);
                    puts(c"\n");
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
            Ok(Some(same)) => {
                probe.done = true;
                puts(if same {
                    c"ROLE_COPY_PROBE fenced same=1 elapsed_ns="
                } else {
                    c"ROLE_COPY_PROBE fenced same=0 elapsed_ns="
                });
                envelope::role_hex(now.saturating_sub(probe.started));
                // Hand the SAME fenced context back to the shared owner,
                // for model transfers, prefix migration or HOST control.
                let mut lent = false;
                if same {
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
                }
                puts(if lent {
                    c" returned_to_pool=1\n"
                } else {
                    c" returned_to_pool=0\n"
                });
            }
            Err(code) => {
                probe.done = true;
                puts(c"ROLE_COPY_PROBE failed code=");
                envelope::role_hex(code as u64);
                puts(c" elapsed_ns=");
                envelope::role_hex(now.saturating_sub(probe.started));
                puts(c"\n");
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
            let cpu = buffer.pointer();
            for i in 0..PAGE as usize {
                cpu.add(i).write(CopyProbe::pattern(i));
            }
            ptr::write_bytes(cpu.add(PAGE as usize), 0, 3 * PAGE as usize);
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
                timed: None,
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
