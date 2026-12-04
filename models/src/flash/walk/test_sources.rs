// SPDX-License-Identifier: MIT
//! A charged source pool and the prompt PCIe source rule (check 27).
extern crate std;
use super::*;
use modelos_core::{memory::{tier::seed::{budget, return_surplus}, Range}, platform::objects};
pub(crate) struct Pool<'a> {
    filler: &'a Filler,
    _memory: objects::HostPool,
    pub range: Range,
}
impl Pool<'_> {
    pub fn bind_gpu(&self, address: u64) {
        self.filler.fills.source.tier.set_gpu(0, address);
    }
}
impl Drop for Pool<'_> {
    fn drop(&mut self) {
        unsafe {
            self.filler.fills.source.tier.retire().unwrap();
        }
    }
}
impl Filler {
    /// A charged pool of one chunk for `layers` x `experts` blobs of
    /// `stride` bytes.
    pub(crate) unsafe fn test_source_pool(&self, stride: u64, layers: u32, experts: u32) -> Pool<'_> {
        let memory = objects::HostPool::new(((stride + 4096) * 16 + (4 << 20)) as usize);
        let grant = modelos_core::model::experts::ExpertRequirements::new(0, &modelos_core::memory::tier::Sizing {
            blobs: [stride as u32; modelos_core::memory::tier::MAX_LAYERS], layers, experts, minimum_slots: 16,
        }, 0, None).unwrap();
        let mut pins: std::vec::Vec<_> = grant.backings().iter().map(|b|
            Some(MemoryRegion::allocate(modelos_core::memory::Kind::Expert, b.bytes, b.alignment).unwrap())).collect();
        self.fills.source.tier.adopt(&grant, &mut pins).unwrap();
        assert_eq!(self.fills.source.tier.slots(), POOL_CHUNK as u32);
        let range = Range {
            address: self.fills.source.tier.slot_address(0).unwrap() as u64,
            bytes: self.fills.source.tier.chunk(0).unwrap().1,
        };
        Pool {
            filler: self,
            _memory: memory,
            range,
        }
    }
}
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

/// Device check 27: a prompt chunk's planner put a blob an earlier chunk's
/// fill had read (held, not kept) on the PCIe share; after the layer's fill
/// the worker found no GPU address for it, failed, and left the layer's
/// `flag_a` unpublished, so the Program waited forever. The planner and
/// the worker's copy now take the same kept rule.
#[test]
fn a_blob_an_earlier_fill_read_is_a_pcie_source_only_once_kept() {
    const GPU: u64 = 0x7a_0000_0000;
    const STRIDE: u64 = 4096;
    let filler = Filler::new();
    let pool = unsafe { filler.test_source_pool(STRIDE, 2, 8) };
    let mut owner = support::Owner::new();
    let alias = owner.map(GPU, pool.range.bytes);
    // The earlier chunk's request for layer 1 reads Expert 3 into a slot
    // the clock may later hand to another key.
    let source = &filler.fills.source;
    let (counts, offsets, pairs, computed) = ([17, 0, 2, 3, 4, 5, 6, 0], [0; 9], [0; 1], &[const { AtomicU32::new(0) }; 8]);
    let (n, request, _) = filler.fills.begin_dispatch(1, &[0, 1, 2, 3, 4, 5, 6, 7], Share {
        counts: counts.as_ptr(), offsets: offsets.as_ptr(), source: pairs.as_ptr(),
        destinations: pairs.as_ptr(), x: core::ptr::null(), ymiss: core::ptr::null_mut(),
    }).unwrap();
    // The source request and helper board are published before collection.
    assert_eq!((n, source.requested.load(Ordering::Acquire), filler.fills.board.load(Ordering::Acquire), filler.fills.board_jobs.load(Ordering::Relaxed)), (8, request, 1 << 32, 20));
    assert!((0..8).all(|expert| source.tier.slot_of(1, expert) == Some(source.slots[expert as usize].load(Ordering::Relaxed))));
    source.ready[7].store(3, Ordering::Release);
    filler.fills.take(1, |_, _, _, _, _| panic!("unrouted rows do no arithmetic"));
    filler.fills.take(0, |_, _, _, _, _| unreachable!());
    assert_eq!((filler.fills.board_done.load(Ordering::Acquire), source.ready[0].load(Ordering::Acquire)), (1, 0));
    for ready in &source.ready[..7] { ready.store(3, Ordering::Release); }
    let board = &filler.fills as *const Fills as usize;
    let start = &std::sync::Barrier::new(4);
    let compute = &|_: u32, _: usize, e: i32, _: Share, batch: Rows| { let bits = ((1 << batch.count) - 1) << batch.first; assert_eq!(computed[e as usize].fetch_or(bits, Ordering::Relaxed) & bits, 0); Ok(()) };
    std::thread::scope(|scope| {
        for _ in 0..4 { scope.spawn(move || { start.wait(); unsafe { &*(board as *const Fills) }.take(1, compute); }); }
    });
    filler.fills.take(1, compute);
    assert_eq!((filler.fills.board_done.load(Ordering::Acquire), core::array::from_fn::<_, 8, _>(|i| computed[i].load(Ordering::Relaxed))), (10, counts.map(|n| (1 << n) - 1)));
    assert!(source.ready[..n].iter().all(|entry| entry.load(Ordering::Acquire) == 3 | modelos_core::model::experts::source::READING));
    source.tier.release(&source.slots[..n], &[], false);
    source.filled.store(request, Ordering::Release);
    source.quiet.store(request, Ordering::Release);
    let slot = filler.fills.source.tier.slot_of(1, 3).unwrap();
    assert!(!filler.fills.source.tier.kept(slot));
    assert_eq!(filler.fills.source.tier.kept_gpu(1, 3), None);
    let eligible = || modelos_core::engine::policy::abi::Join::fact(filler.sources().1, 1, 3);
    assert!(!eligible());
    // Kept, it is read in place at its slot's GPU alias.
    filler.fills.source.tier.keep(slot);
    assert_eq!(filler.fills.source.tier.kept_gpu(1, 3), None);
    pool.bind_gpu(alias.virtual_address());
    assert!(eligible());
    assert_eq!(
        filler.fills.source.tier.kept_gpu(1, 3),
        Some((GPU + 512 + u64::from(slot) * (STRIDE + 4096), STRIDE))
    );
    assert_eq!(filler.fills.source.requested.load(Ordering::Relaxed), 1);
    // Removing a fenced alias hides a kept source immediately.
    pool.bind_gpu(0);
    assert!(!eligible());
    assert_eq!(filler.fills.source.tier.kept_gpu(1, 3), None);
    pool.bind_gpu(alias.virtual_address());
    assert!(filler.fills.source.tier.kept_gpu(1, 3).is_some());
    // Placement may return kept inputs after the tier hook and before Join.
    assert_eq!(return_surplus(&filler.fills.source.tier, budget(&filler.fills.source.tier, 0), |_| 0), 1);
    assert_eq!(filler.fills.source.tier.kept_gpu(1, 3), None);
    assert!(!eligible());
    // The returned slot can be overwritten without reviving the old fact.
    let slots = [AtomicU32::new(0)];
    let mut need = [0];
    filler.fills.source.tier.set_lru(true);
    for expert in 0..8 {
        filler.fills.source.tier.assign([expert].into_iter(), &slots, &mut need).unwrap();
        filler.fills.source.tier.release(&slots, &need, false);
    }
    assert!(!eligible());
    pool.bind_gpu(0);
    owner.retire(alias);
}

#[test]
fn resident_replacement_publishes_only_after_the_swap_fence() {
    use modelos_core::engine::policy::abi::Join;
    let filler = Filler::new();
    let mut table = [0i32, -1];
    filler.fills.resident_view.set(Some(unsafe { ResidentSources::after_activation(0, 2,
        core::slice::from_raw_parts(table.as_ptr().cast(), table.len()), &[0; 1], 1) }));
    filler.resident.set(1);
    unsafe { Join::set_fact(&mut *filler.resident_sources.get(), 0, 0, true); }
    let pending = Swap { layer: 0, incoming: 1, outgoing: 0, slot: 0, round: 1, gain: 0.0 };
    filler.fills.pending[0].set(pending);
    filler.fills.pending_state[0].store(1, Ordering::Release);
    assert_eq!(filler.land_swaps(false), 0);
    assert!(Join::fact(filler.sources().0, 0, 0));
    assert!(!Join::fact(filler.sources().0, 0, 1));
    filler.fills.pending_state[0].store(2, Ordering::Release);
    assert_eq!(filler.land_swaps(false), 1);
    assert!(!Join::fact(filler.sources().0, 0, 0));
    assert!(Join::fact(filler.sources().0, 0, 1));
    assert_eq!(filler.resident.get(), 1);
    assert_eq!(table, [-1, 0]);
}

#[test]
fn ple_reads_only_selected_rows_and_keeps_out_of_order_destinations() {
    use modelos_core::memory::tier::resident::SlotReads;
    struct Reader { pending: std::vec::Vec<u32>, offsets: std::vec::Vec<u64> }
    impl SlotReads for Reader {
        unsafe fn landed(&mut self) -> Result<Option<u32>> { Ok(self.pending.pop()) }
        fn busy(&self) -> bool { !self.pending.is_empty() }
        unsafe fn read(&mut self, source: FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
            if self.pending.len() == 2 { return Ok(false); }
            assert_eq!(source.bytes, super::super::ple::ROW_BYTES);
            self.offsets.push(source.offset);
            let code = ((source.offset - 4096) / source.bytes) as u8 & 15;
            let row = core::slice::from_raw_parts_mut(to.pointer().add(offset as usize), source.bytes as usize);
            for block in row.chunks_exact_mut(18) {
                block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                block[2..].fill(code | code << 4);
            }
            self.pending.push(tag);
            Ok(true)
        }
    }
    let filler = Filler::new();
    let _pool = unsafe { filler.test_source_pool(4096, 1, 8) };
    filler.ple_base.set(4096);
    let mut reader = Reader { pending: std::vec::Vec::new(), offsets: std::vec::Vec::new() };
    let rows = [[7, 0], [7, 3], [8, 2], [13, 1], [13, 4]];
    let mut out = [99.; 5 * super::super::ple::HEAD_DIM];
    unsafe {
        *filler.ple_raw.get() = Some(MemoryRegion::allocate(modelos_core::memory::Kind::Tensor, (PLE_LANES * PLE_STRIDE) as u64, 512).unwrap());
        while objects::with_memory(|m| m.allocate(modelos_core::memory::Kind::Program, modelos_core::memory::Tier::Ram, 1, 1)).is_ok() {}
        assert!(objects::with_memory(|memory| memory.stats(modelos_core::memory::Tier::Ram).free_bytes) > (PLE_LANES * PLE_STRIDE) as u64);
        filler.start_prompt_inputs(&rows, &mut out).unwrap();
        assert_eq!(filler.fills.poll_ple(), core::task::Poll::Pending);
        assert!(filler.serve_ple(&mut reader).unwrap());
        assert!(out.iter().all(|&value| value == 99.));
        while let Some(tag) = reader.landed().unwrap() { filler.land_ple(tag).unwrap(); }
        assert!(filler.serve_ple(&mut reader).unwrap());
        while let Some(tag) = reader.landed().unwrap() { filler.land_ple(tag).unwrap(); }
        assert!(!filler.serve_ple(&mut reader).unwrap());
        filler.finish_ple_pass(Ok(()), reader.busy());
        assert_eq!(filler.fills.poll_ple(), core::task::Poll::Ready(Ok(())));
    }
    assert_eq!(reader.offsets, [7u32, 8, 13].map(|row| 4096 + u64::from(row) * super::super::ple::ROW_BYTES));
    for (row, expected) in out.chunks_exact(super::super::ple::HEAD_DIM).zip([-10., 69., 1., -10., 69.]) {
        assert!(row.iter().all(|&value| value == expected));
    }
    unsafe { filler.release_reader().unwrap(); }
}
