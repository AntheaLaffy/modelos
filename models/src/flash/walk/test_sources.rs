// SPDX-License-Identifier: MIT
//! Actual RAM-tier assignments for the host source controller fixtures. Disk
//! payloads and CE writes stay emulated; no Expert arithmetic is provided.
extern crate std;
use super::*;
use modelos_core::{
    memory::{ObjectMemory, Range},
    platform::objects,
};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    sync::{Mutex, MutexGuard},
};
static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn automatic_prefill_borrows_rows_until_the_source_drains() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let filler = Filler::new();
            let rows: std::vec::Vec<u32> = (0..32768 * super::super::ple::HEADS as u32).collect();
            let mut output = [0f32; super::super::ple::HEAD_DIM];
            // The copied legacy storage cannot hold the actual auto chunk.
            assert_eq!(
                filler.begin_ple(&rows, output.as_mut_ptr()),
                Err(Error::Capacity)
            );
            filler.ple_base.set(4096);
            unsafe { filler.start_ple(rows.as_ptr(), rows.len(), output.as_mut_ptr()) }.unwrap();
            assert_eq!(filler.ple_count.get() as usize, rows.len());
            assert_eq!(filler.ple_selected.get(), rows.as_ptr());
            assert_eq!(
                unsafe { filler.ple_selected.get().add(rows.len() - 1).read() },
                rows[rows.len() - 1]
            );
            let source = filler
                .fills
                .source
                .stage_ple(filler.fills.ple_round.load(Ordering::Acquire), 32768)
                .unwrap();
            assert!(unsafe { filler.finish_prompt_inputs(source) }.is_err());
            // Cancelling a staged source releases the borrow without starting I/O.
            unsafe { filler.abandon_prompt_source(source) }.unwrap();
            assert!(filler.ple_selected.get().is_null());
            assert_eq!(filler.ple_count.get(), 0);
            let small = [7, 11, 13];
            filler.begin_ple(&small, output.as_mut_ptr()).unwrap();
            assert!(filler.ple_selected.get().is_null());
            assert_eq!(unsafe { &(&*filler.ple_rows.get())[..small.len()] }, small);
        })
        .unwrap()
        .join()
        .unwrap();
}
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
        self.test_pool(model, 16, 16, 4 << 20)
    }
    pub(super) unsafe fn test_seed_pool<'a>(&'a self, model: &super::super::Model<'_>) -> Pool<'a> {
        self.test_pool(model, 3, 1, modelos_core::memory::tier::POOL_RESERVE)
    }
    unsafe fn test_pool<'a>(
        &'a self,
        model: &super::super::Model<'_>,
        slots: u64,
        minimum_slots: u32,
        reserve: u64,
    ) -> Pool<'a> {
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let stride = (0..model.experts().layers())
            .map(|l| model.experts().format(l).unwrap().bytes)
            .max()
            .unwrap()
            .next_multiple_of(4096);
        let allocation =
            Layout::from_size_align((stride * slots + reserve) as usize, 2 << 20).unwrap();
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
                    minimum_slots,
                },
                &self.addresses(),
            )
            .unwrap();
        assert_eq!(self.tier.slots(), POOL_CHUNK as u32);
        let range = Range {
            address: self.fills.chunks[0].load(Ordering::Acquire),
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
    pub(crate) unsafe fn test_run_prompt_source(&self, args: u64) -> Result<()> {
        if !self.ready() || self.fills.source.ple_staged() {
            return self.run_prompt_source(args);
        }
        let fills = &self.fills;
        let before = fills.requested.load(Ordering::Acquire);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| fills.source.run(fills, args));
            while fills.requested.load(Ordering::Acquire) == before {
                if worker.is_finished() {
                    return worker.join().unwrap();
                }
                std::thread::yield_now();
            }
            let generation = fills.requested.load(Ordering::Acquire);
            let layer = fills.layer.load(Ordering::Relaxed);
            let count = fills.count.load(Ordering::Relaxed);
            // Same assignment sequence as the original owner reader. Only
            // payload I/O is emulated, after the real tier pins its slots.
            self.tier.reshuffle(generation);
            let result = self.assign(layer, count);
            if result.is_err() {
                fills.failed.store(1, Ordering::Relaxed);
            }
            self.release(count, result.is_err());
            fills.filled.store(generation, Ordering::Release);
            fills.quiet.store(generation, Ordering::Release);
            let completion = worker.join().unwrap();
            // Validate only after the worker drained, including fixture errors.
            assert!(count > 0 && count <= self.tier.slots());
            for i in 0..count as usize {
                let expert = fills.entries[i].load(Ordering::Relaxed);
                if result.is_ok() {
                    assert_eq!(
                        self.tier.slot_of(layer, expert),
                        Some(fills.slots[i].load(Ordering::Relaxed))
                    );
                }
            }
            completion
        })
    }
}
