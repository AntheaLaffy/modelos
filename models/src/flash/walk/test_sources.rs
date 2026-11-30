// SPDX-License-Identifier: MIT
//! Actual RAM-tier assignments for the host source controller fixtures. Disk
//! payloads and CE writes stay emulated; no Expert arithmetic is provided.
extern crate std;
use super::*;
use modelos_core::{
    image::FileRange,
    memory::{tier::resident::SlotReads, ObjectMemory, Range},
    platform::objects,
};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    sync::{Mutex, MutexGuard},
    vec::Vec,
};
static SERIAL: Mutex<()> = Mutex::new(());

/// The original weight reader's queue depth (`disk::weights::LANES`, one
/// read in flight a lane). Reads land only as the test lets them, the newest
/// first, as lanes finish out of order; a landed part's bytes are written.
struct Lanes {
    pending: Vec<(FileRange, *mut u8, u32)>,
    posted: Vec<(u64, usize)>,
    ready: usize,
    most: usize,
}
const DEPTH: usize = 4;
impl SlotReads for Lanes {
    unsafe fn landed(&mut self) -> Result<Option<u32>> {
        if self.ready == 0 {
            return Ok(None);
        }
        let Some((source, to, tag)) = self.pending.pop() else {
            return Ok(None);
        };
        self.ready -= 1;
        core::ptr::write_bytes(to, 0xa5, source.bytes as usize);
        Ok(Some(tag))
    }
    fn free(&self) -> bool {
        self.pending.len() < DEPTH
    }
    fn busy(&self) -> bool {
        !self.pending.is_empty()
    }
    unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
        if !self.free() {
            return Ok(false);
        }
        self.pending.push((source, to, tag));
        self.posted.push((source.offset, to as usize));
        self.most = self.most.max(self.pending.len());
        Ok(true)
    }
}

#[test]
fn a_steps_missed_blobs_are_read_together_at_the_readers_depth() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            let input =
                crate::flash::runtime::tests::physical_parts().expect("Workspace Flash parts");
            let model = super::super::Model::parse(&input).unwrap();
            assert!(model.experts().experts() > 40);
            let filler = Filler::new();
            let _pool = filler.test_source_pool(&model);
            let fills = &filler.fills;
            let layer = 1;
            // One step's five missed Experts, in the walk's order.
            let experts = [9, 2, 31, 4, 17];
            let request = fills.begin(layer, &experts).unwrap();
            let mut lanes = Lanes {
                pending: Vec::new(),
                posted: Vec::new(),
                ready: 0,
                most: 0,
            };
            // One pass: the request takes its five slots and every lane.
            let served = filler.serve_request(&model, &mut lanes).unwrap();
            assert!(served.begun.is_some() && !served.published);
            assert_eq!(filler.need_count.get(), 5);
            assert_eq!(
                lanes.pending.len(),
                DEPTH,
                "the step's blobs share the lanes"
            );
            assert_eq!(fills.complete(request), Ok(false));
            // Each pass lands what finished and refills the lanes it freed.
            let mut passes = 0;
            while !fills.complete(request).unwrap() {
                lanes.ready += 2;
                filler.land(&mut lanes).unwrap();
                let served = filler.serve_request(&model, &mut lanes).unwrap();
                assert!(served.begun.is_none());
                passes += 1;
                assert!(passes < 32);
            }
            assert_eq!(lanes.posted.len(), 15, "three parts a blob, each read once");
            assert_eq!(lanes.most, DEPTH, "never more than the reader's lanes");
            assert!(lanes.pending.is_empty());
            // The results keep the request's order: entry k is its k-th
            // Expert, in the slot the tier holds it in, and that Expert's
            // three parts were read into that slot.
            for (k, &expert) in experts.iter().enumerate() {
                assert_eq!(fills.entries[k].load(Ordering::Relaxed), expert);
                let slot = fills.slots[k].load(Ordering::Relaxed);
                assert_eq!(filler.tier.slot_of(layer, expert), Some(slot));
                let base = filler.slot_address(slot).unwrap() as usize;
                for part in model.expert_parts(layer, expert).unwrap() {
                    assert!(lanes
                        .posted
                        .contains(&(part.logical, base + part.destination as usize)));
                }
            }
            // The next step names two held blobs and one new: it claims the
            // two slots, and only the new blob is read.
            lanes.ready = 0;
            let before = lanes.posted.len();
            let next = fills.begin(layer, &[4, 40, 9]).unwrap();
            let served = filler.serve_request(&model, &mut lanes).unwrap();
            assert!(served.begun.is_some() && !served.published);
            assert_eq!(filler.need_count.get(), 1);
            assert_eq!(lanes.pending.len(), 3);
            lanes.ready = 3;
            filler.land(&mut lanes).unwrap();
            assert!(filler.serve_request(&model, &mut lanes).unwrap().published);
            assert_eq!(fills.complete(next), Ok(true));
            assert_eq!(lanes.posted.len(), before + 3);
            for (k, expert) in [4, 40, 9].into_iter().enumerate() {
                assert_eq!(fills.entries[k].load(Ordering::Relaxed), expert);
                assert_eq!(
                    filler.tier.slot_of(layer, expert),
                    Some(fills.slots[k].load(Ordering::Relaxed))
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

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
                &mut [],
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

#[test]
fn ple_rows_share_the_original_reader_depth_and_keep_their_output_indices() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            struct Rows {
                pending: Vec<(FileRange, *mut u8, u32)>,
                budget: usize,
                refuse: bool,
                posted: usize,
                most: usize,
            }
            impl SlotReads for Rows {
                fn free(&self) -> bool {
                    self.pending.len() < DEPTH
                }
                fn busy(&self) -> bool {
                    !self.pending.is_empty()
                }
                unsafe fn read(&mut self, range: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
                    if self.refuse {
                        self.refuse = false;
                        return Ok(false);
                    }
                    assert!(self.free());
                    self.pending.push((range, to, tag));
                    self.posted += 1;
                    self.most = self.most.max(self.pending.len());
                    Ok(true)
                }
                unsafe fn landed(&mut self) -> Result<Option<u32>> {
                    if self.budget == 0 {
                        return Ok(None);
                    }
                    let Some((range, to, tag)) = self.pending.pop() else {
                        return Ok(None);
                    };
                    self.budget -= 1;
                    let row = (range.offset - 4096) / crate::flash::ple::ROW_BYTES;
                    for block in 0..5 {
                        to.add(block * 18).cast::<u16>().write_unaligned(0x3c00);
                        core::ptr::write_bytes(to.add(block * 18 + 2), row as u8, 16);
                    }
                    Ok(Some(tag))
                }
            }
            let filler = Filler::new();
            filler.ple_base.set(4096);
            let rows: Vec<u32> = (0..11).map(|i| i * 7 + 1).collect();
            let mut output = std::vec![12345.; rows.len()*crate::flash::ple::HEAD_DIM];
            filler
                .start_ple(rows.as_ptr(), rows.len(), output.as_mut_ptr())
                .unwrap();
            let mut disk = Rows {
                pending: Vec::new(),
                budget: 0,
                refuse: true,
                posted: 0,
                most: 0,
            };
            assert!(filler.serve_ple(&mut disk).unwrap());
            assert_eq!(filler.ple_next.get(), 0, "refusal retains the same row");
            assert!(filler.serve_ple(&mut disk).unwrap());
            assert_eq!(disk.pending.len(), DEPTH, "use every existing reader lane");
            assert_eq!(filler.ple_cursor.get(), 0);
            assert!(output.iter().all(|v| *v == 12345.));
            // Complete the newest row first, retain other writers, and refill
            // only its freed destination. No earlier row is falsely decoded.
            disk.budget = 1;
            filler.land(&mut disk).unwrap();
            assert_eq!(filler.ple_cursor.get(), 1);
            assert!(output[..3 * crate::flash::ple::HEAD_DIM]
                .iter()
                .all(|v| *v == 12345.));
            assert!(filler.serve_ple(&mut disk).unwrap());
            while filler.ple_cursor.get() < rows.len() as u32 {
                disk.budget = 1;
                filler.land(&mut disk).unwrap();
                filler.serve_ple(&mut disk).unwrap();
            }
            assert!(!disk.busy());
            assert_eq!(disk.posted, rows.len());
            assert_eq!(disk.most, DEPTH);
            assert_eq!(filler.inflight.get(), 0);
            for (at, row) in rows.iter().enumerate() {
                let mut raw = [0u8; 128];
                for block in 0..5 {
                    raw[block * 18..block * 18 + 2].copy_from_slice(&0x3c00u16.to_ne_bytes());
                    raw[block * 18 + 2..block * 18 + 18].fill(*row as u8);
                }
                let mut expected = [0f32; crate::flash::ple::HEAD_DIM];
                crate::flash::ple::dequant(&raw, &mut expected);
                assert_eq!(
                    &output[at * expected.len()..(at + 1) * expected.len()],
                    &expected
                );
            }
            assert_eq!(filler.fills.ple_ready.load(Ordering::Acquire), 0);
            assert_eq!(
                filler.fills.ple_quiet.load(Ordering::Acquire),
                0,
                "row completion alone does not publish the source generation"
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn ple_service_progresses_cached_io_and_yields_with_original_writers_retained() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            for quantum in [1u64, 600_000] {
                let filler = Filler::new();
                filler.ple_base.set(4096);
                let rows: Vec<u32> = (0..80).collect();
                let mut output = std::vec![12345.;rows.len()*crate::flash::ple::HEAD_DIM];
                filler
                    .start_ple(rows.as_ptr(), rows.len(), output.as_mut_ptr())
                    .unwrap();
                let mut disk = Lanes {
                    pending: Vec::new(),
                    posted: Vec::new(),
                    ready: usize::MAX,
                    most: 0,
                };
                let mut time = 0u64;
                let mut clock = || {
                    time += quantum;
                    time
                };
                let waiting = filler.pump_ple(&mut disk, &mut clock).unwrap();
                if quantum == 1 {
                    assert!(
                        !waiting,
                        "cached reads can progress without another global owner turn"
                    );
                    assert_eq!(filler.ple_cursor.get(), 80);
                } else {
                    assert!(
                        waiting,
                        "the service quantum yields before reading the whole request"
                    );
                    assert!(filler.ple_cursor.get() > 0 && filler.ple_cursor.get() < 80);
                    assert!(
                        disk.busy(),
                        "accepted writes and their row indices survive the yield"
                    );
                    assert!(filler.ple_pending.iter().any(|row| row.get().is_some()));
                    assert_eq!(filler.inflight.get(), 1);
                    assert_eq!(filler.fills.ple_quiet.load(Ordering::Acquire), 0);
                    while filler.pump_ple(&mut disk, &mut clock).unwrap() {}
                }
                assert!(!disk.busy());
                assert_eq!(filler.ple_cursor.get(), 80);
                assert_eq!(disk.posted.len(), 80, "every original row is issued once");
                assert_eq!(filler.fills.ple_ready.load(Ordering::Acquire), 0);
                assert_eq!(
                    filler.fills.ple_quiet.load(Ordering::Acquire),
                    0,
                    "the production reader-drain path, not the quantum, publishes quiet"
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn cpu_source_prefix_preserves_kept_other_layer_blobs_when_the_full_share_cannot_fit() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            let input =
                crate::flash::runtime::tests::physical_parts().expect("Workspace Flash parts");
            let model = super::super::Model::parse(&input).unwrap();
            let filler = Filler::new();
            let _pool = filler.test_seed_pool(&model);
            let mut slots = [0u32; 3];
            let mut need = [0usize; 3];
            filler
                .tier
                .assign(0, &[0], &mut slots[..1], &mut need)
                .unwrap();
            let hot = slots[0];
            filler.tier.release(&slots[..1], &[], false);
            filler.tier.keep(hot).unwrap();
            let entries = [0u32, 1, 2];
            assert_eq!(filler.prompt_source_prefix(1, &entries), Ok(2));
            assert_eq!(filler.tier.slot_of(0, 0), Some(hot));
            assert!(filler.tier.kept(hot));
            assert_eq!(filler.tier.available(), 2);
            assert!(filler.tier.slots() > 3, "rounded table span includes unheld slots");
            let requested = filler.fills.requested.load(Ordering::Acquire);
            assert_eq!(
                filler.prepare_prompt_source(&model, 1, &entries, 1),
                Err(Error::Capacity),
                "reject before staging a request that cannot hold all its sources"
            );
            assert!(filler.fills.source.idle());
            assert_eq!(filler.fills.requested.load(Ordering::Acquire), requested);
            assert_eq!(filler.tier.available(), 2, "refusal claims no partial pins");
            // Kept hits and repeated names need no extra transient slots.
            // A free-slot count alone would incorrectly reject this source.
            let source = filler
                .prepare_prompt_source(&model, 0, &[1, 0, 0, 2], 1)
                .unwrap();
            filler.abandon_prompt_source(source).unwrap();
            assert!(filler.fills.source.idle());
            assert_eq!(filler.tier.available(), 2);
            // Former whole-share request fits total slot count but cannot
            // replace the kept alias. Retain its real partial assignment pins.
            assert_eq!(
                filler.tier.assign(1, &entries, &mut slots, &mut need),
                Err(Error::Capacity)
            );
            filler.tier.release(&slots[..2], &need[..2], true);
            let mut at = 0;
            let mut seen = Vec::new();
            while at < entries.len() {
                let count = filler.prompt_source_prefix(1, &entries[at..]).unwrap();
                assert!(count > 0);
                let selected = &entries[at..at + count];
                let reads = filler
                    .tier
                    .assign(1, selected, &mut slots[..count], &mut need)
                    .unwrap();
                // The source stays pinned until this batch's real consumers
                // finish; only then can the following batch reuse its slots.
                assert_eq!(filler.tier.retire(), Err(Error::State));
                seen.extend_from_slice(selected);
                filler.tier.release(&slots[..count], &need[..reads], false);
                at += count;
            }
            assert_eq!(seen, entries);
            assert!(filler.tier.kept(hot));
            assert_eq!(filler.tier.slot_of(0, 0), Some(hot));
            assert_eq!(
                filler.prompt_source_prefix(0, &[1, 0, 2]),
                Ok(3),
                "a requested kept hit consumes no transient slot"
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn expert_service_pumps_cached_reads_and_yields_without_releasing_pending_sources() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            let input =
                crate::flash::runtime::tests::physical_parts().expect("Workspace Flash parts");
            let model = super::super::Model::parse(&input).unwrap();
            for (quantum, blocked) in [(1u64, false), (600_000, false), (600_000, true)] {
                let filler = Filler::new();
                let _pool = filler.test_source_pool(&model);
                let request = filler.fills.begin(1, &[9, 2, 31, 4, 17]).unwrap();
                let mut disk = Lanes {
                    pending: Vec::new(),
                    posted: Vec::new(),
                    ready: if blocked { 0 } else { usize::MAX },
                    most: 0,
                };
                let mut time = 0u64;
                let mut clock = || {
                    time += quantum;
                    time
                };
                let first = filler.pump_request(&model, &mut disk, &mut clock).unwrap();
                assert!(
                    first.begun.is_some(),
                    "retain the assignment receipt across the pump"
                );
                if quantum == 1 {
                    assert!(
                        first.published,
                        "cached parts need no global owner turn between batches"
                    );
                } else {
                    assert!(!first.published);
                    assert!(!filler.fills.complete(request).unwrap());
                    assert!(disk.busy());
                    assert_eq!(filler.tier.retire(), Err(Error::State));
                    if blocked {
                        assert_eq!(filler.landed.get(), 0);
                        assert_eq!(disk.pending.len(), DEPTH);
                        assert_eq!(disk.posted.len(), DEPTH);
                    }
                    // Only actual landed writes can finish this yielded source.
                    disk.ready = usize::MAX;
                    let next = filler.pump_request(&model, &mut disk, || 0).unwrap();
                    assert!(next.begun.is_none());
                    assert!(next.published);
                }
                assert!(filler.fills.complete(request).unwrap());
                assert!(!disk.busy());
                assert_eq!(
                    disk.posted.len(),
                    15,
                    "each original part is issued exactly once"
                );
                assert_eq!(disk.most, DEPTH);
                assert_eq!(filler.landed.get(), 15);
                assert_eq!(
                    filler.fills.quiet.load(Ordering::Acquire),
                    0,
                    "the owner's original final drain still publishes quiet"
                );
                let idle = filler.pump_request(&model, &mut disk, || 0).unwrap();
                assert!(!idle.published && idle.begun.is_none());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn source_refusal_drains_accepted_writers_before_failed_cpu_completion() {
    use modelos_core::{
        engine::{CpuKernels, CpuQueue},
        step::{Device, Node, Op, Release, Status, Step},
    };
    struct Refusing(Lanes);
    impl SlotReads for Refusing {
        unsafe fn landed(&mut self) -> Result<Option<u32>> {
            self.0.landed()
        }
        fn free(&self) -> bool {
            self.0.free()
        }
        fn busy(&self) -> bool {
            self.0.busy()
        }
        unsafe fn read(&mut self, range: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
            if self.0.posted.len() == 2 {
                return Err(Error::Capacity);
            }
            self.0.read(range, to, tag)
        }
    }
    struct Source<'a>(&'a Fills);
    impl CpuKernels for Source<'_> {
        fn run(&mut self, kernel: u64, args: u64, _: Rows) -> core::task::Poll<Result<()>> {
            assert_eq!(kernel, PROMPT_SOURCE);
            self.0.source.run(self.0, args)
        }
    }
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            let input =
                crate::flash::runtime::tests::physical_parts().expect("Workspace Flash parts");
            let model = super::super::Model::parse(&input).unwrap();
            for ple in [false, true] {
                for cancel in [false, true] {
                    let filler = Filler::new();
                    let _pool = filler.test_source_pool(&model);
                    let free = filler.tier.available();
                    let rows = [0; crate::flash::ple::HEADS];
                    let mut output = std::vec![17.; rows.len() * crate::flash::ple::HEAD_DIM];
                    let source = if ple {
                        filler.ple_base.set(4096);
                        filler
                            .prepare_prompt_inputs(&model, &rows, output.as_mut_ptr())
                            .unwrap()
                    } else {
                        filler.prepare_prompt_source(&model, 1, &[9, 2], 1).unwrap()
                    };
                    let release = AtomicU32::new(0);
                    let mut op = source.op();
                    let Op::Cpu { release: flag, .. } = &mut op else {
                        unreachable!()
                    };
                    *flag = Release::after_prepare(&release, 11).unwrap();
                    let nodes = [Node {
                        device: 0,
                        op,
                        after: &[],
                    }];
                    let mut step = Step::<1>::new(81, &nodes, &[]).unwrap();
                    let mut queue = CpuQueue::<1>::new();
                    let (device, mut worker) = queue.split().unwrap();
                    let mut cpu = crate::flash::runtime::CpuRings::new(
                        device,
                        [const { None }; MAX_HELPERS],
                        &filler,
                        &model,
                    );
                    let mut kernel = Source(&filler.fills);
                    assert_eq!(step.post_ready(&mut [&mut cpu]), Ok(1));
                    assert!(!worker.run_one(&mut kernel));
                    let generation = filler.fills.requested.load(Ordering::Acquire);
                    let mut reader = Refusing(Lanes {
                        pending: Vec::new(),
                        posted: Vec::new(),
                        ready: 0,
                        most: 0,
                    });
                    // The real source pump accepts two writes before read three refuses.
                    let result = if ple {
                        filler.pump_ple(&mut reader, || 0).map(|_| ())
                    } else {
                        filler.pump_request(&model, &mut reader, || 0).map(|_| ())
                    };
                    assert_eq!(result, Err(Error::Capacity));
                    assert_eq!(reader.0.pending.len(), 2);
                    filler.finish_source_pass(result, reader.busy());
                    assert_eq!(filler.fills.failed.load(Ordering::Acquire), 1);
                    if !ple {
                        assert_ne!(filler.serving.get(), 0);
                        assert_eq!(filler.tier.available(), free - 2);
                        assert_eq!(filler.tier.retire(), Err(Error::State));
                    }
                    if cancel {
                        step.cancel();
                    }
                    for remaining in [1, 0] {
                        assert!(!worker.run_one(&mut kernel));
                        assert!(
                            cpu.poll().unwrap().is_none(),
                            "source refusal is not transport uncertainty"
                        );
                        assert_eq!(release.load(Ordering::Acquire), 0);
                        assert!(!step.is_drained());
                        reader.0.ready = 1;
                        filler.land(&mut reader).unwrap();
                        assert_eq!(reader.0.pending.len(), remaining);
                        filler.finish_source_pass(Ok(()), reader.busy());
                        if remaining != 0 && !ple {
                            assert_eq!(filler.tier.available(), free - 2);
                            assert_eq!(filler.tier.retire(), Err(Error::State));
                        }
                    }
                    assert!(!reader.busy());
                    assert_eq!(
                        reader.0.posted.len(),
                        2,
                        "failure cannot issue a replacement write"
                    );
                    assert_eq!(filler.tier.available(), free);
                    assert_eq!(filler.serving.get(), 0);
                    let quiet = if ple {
                        filler.fills.ple_quiet.load(Ordering::Acquire)
                    } else {
                        filler.fills.quiet.load(Ordering::Acquire)
                    };
                    assert_eq!(
                        quiet,
                        if ple {
                            filler.fills.ple_round.load(Ordering::Acquire)
                        } else {
                            generation
                        }
                    );
                    assert!(worker.run_one(&mut kernel));
                    assert_eq!(release.load(Ordering::Acquire), 11);
                    let completed = cpu.poll().unwrap().unwrap();
                    assert_eq!(completed.result, Err(Error::Engine));
                    step.complete(0, completed).unwrap();
                    assert!(step.is_drained());
                    assert_eq!(step.status(), Status::Failed(Error::Engine));
                    assert!(cpu.poll().unwrap().is_none());
                    filler.abandon_prompt_source(source).unwrap();
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
