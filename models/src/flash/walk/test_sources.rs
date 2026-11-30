// SPDX-License-Identifier: MIT
//! Charged source pool used by the public Flash runtime controls.
extern crate std;
use super::*;
use modelos_core::{memory::{ObjectMemory, Range}, platform::objects};
use std::{alloc::{alloc_zeroed, dealloc, Layout}, sync::{Mutex, MutexGuard}};
static SERIAL: Mutex<()> = Mutex::new(());

type Memory = ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>;
pub(crate) struct Pool<'a> {
    filler: &'a Filler,
    prior: Option<Memory>,
    allocation: Layout,
    pointer: *mut u8,
    pub range: Range,
    _serial: MutexGuard<'static, ()>,
}
impl Pool<'_> {
    pub fn bind_gpu(&self, address: u64) {
        self.filler.fills.gpu_chunks[0].store(address, Ordering::Release);
    }
}
impl Drop for Pool<'_> {
    fn drop(&mut self) {
        unsafe {
            self.filler.tier.retire().unwrap();
            objects::with_memory(|m| *m = self.prior.take().unwrap());
            dealloc(self.pointer, self.allocation);
        }
    }
}
impl Filler {
    pub(crate) unsafe fn test_source_pool<'a>(
        &'a self,
        model: &super::super::Model<'_>,
    ) -> Pool<'a> {
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let stride = (0..model.experts().layers())
            .map(|l| model.experts().format(l).unwrap().bytes)
            .max()
            .unwrap()
            .next_multiple_of(4096);
        let allocation =
            Layout::from_size_align((stride * 16 + (4 << 20)) as usize, 2 << 20).unwrap();
        let pointer = alloc_zeroed(allocation);
        assert!(!pointer.is_null());
        let prior =
            objects::with_memory(|m| core::mem::replace(m, Memory::new(objects::NAMESPACE)));
        objects::add_ram(Range {
            address: pointer as u64,
            bytes: allocation.size() as u64,
        })
        .unwrap();
        self.tier
            .adopt(
                modelos_core::memory::tier::Sizing {
                    stride,
                    layers: model.experts().layers(),
                    experts: model.experts().experts(),
                    minimum_slots: 16,
                },
                &mut [],
            )
            .unwrap();
        assert_eq!(self.tier.slots(), POOL_CHUNK as u32);
        let range = Range {
            address: self.tier.slot_address(0).unwrap() as u64,
            bytes: self.tier.chunk(0).unwrap().1,
        };
        Pool {
            filler: self,
            prior: Some(prior),
            allocation,
            pointer,
            range,
            _serial: serial,
        }
    }
    pub(crate) unsafe fn test_run_prompt_source(&self, args: u64) -> core::task::Poll<Result<()>> {
        let fills = &self.fills;
        let progress = fills.source.run(fills, args);
        if progress.is_ready() || !self.ready() || fills.count.load(Ordering::Acquire) == 0 {
            return progress;
        }
        let generation = fills.requested.load(Ordering::Acquire);
        let layer = fills.layer.load(Ordering::Relaxed);
        let count = fills.count.load(Ordering::Relaxed);
        // Same real tier pinning; only the source payload I/O is emulated.
        self.tier.reshuffle(generation);
        let result = self.assign(layer, count);
        if result.is_err() {
            fills.failed.store(1, Ordering::Relaxed);
        }
        self.release(count, result.is_err());
        fills.filled.store(generation, Ordering::Release);
        fills.quiet.store(generation, Ordering::Release);
        let completion = fills.source.run(fills, args);
        assert!(completion.is_ready());
        assert!(count > 0 && count <= self.tier.slots());
        if result.is_ok() {
            for i in 0..count as usize {
                assert_eq!(
                    self.tier
                        .slot_of(layer, fills.entries[i].load(Ordering::Relaxed)),
                    Some(fills.slots[i].load(Ordering::Relaxed))
                );
            }
        }
        completion
    }
}
