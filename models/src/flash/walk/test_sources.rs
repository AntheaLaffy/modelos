// SPDX-License-Identifier: MIT
//! A charged source pool and the prompt PCIe source rule (check 27).
extern crate std;
use super::*;
use modelos_core::{memory::{tier::seed::{budget, return_surplus}, ObjectMemory, Range}, platform::objects};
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
        self.filler.tier.set_gpu(0, address);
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
    /// A charged pool of one chunk for `layers` x `experts` blobs of
    /// `stride` bytes.
    pub(crate) unsafe fn test_source_pool(&self, stride: u64, layers: u32, experts: u32) -> Pool<'_> {
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let allocation =
            Layout::from_size_align(((stride + 4096) * 16 + (4 << 20)) as usize, 2 << 20).unwrap();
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
                    blobs: [stride as u32; modelos_core::memory::tier::MAX_LAYERS],
                    layers,
                    experts,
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
    /// One served request for `experts` of `layer`, with no read: the
    /// owner's assignment and release, then the request published filled.
    fn test_serve(&self, layer: u32, experts: &[u32]) {
        let request = self.fills.begin(layer, experts).unwrap();
        self.assign(layer, experts.len() as u32).unwrap();
        self.release(experts.len() as u32, false);
        self.fills.filled.store(request.fence, Ordering::Release);
        self.fills.quiet.store(request.fence, Ordering::Release);
    }
}

#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn pending_expert_reads_keep_their_assignments_between_owner_passes() {
    use modelos_core::memory::tier::resident::SlotReads;
    struct Reader {
        pending: std::vec::Vec<u32>,
        posted: std::vec::Vec<FileRange>,
        ready: bool,
    }
    impl SlotReads for Reader {
        unsafe fn landed(&mut self) -> Result<Option<u32>> {
            Ok(if self.ready { self.pending.pop() } else { None })
        }
        fn free(&self) -> bool { self.pending.len() < 2 }
        fn busy(&self) -> bool { !self.pending.is_empty() }
        unsafe fn read(&mut self, source: FileRange, _: &MemoryRegion<CoherentRam>, _: u64, tag: u32) -> Result<bool> {
            assert!(self.free());
            self.posted.push(source);
            self.pending.push(tag);
            Ok(true)
        }
    }
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = super::super::Model::parse(&data).unwrap();
    let filler = Filler::new();
    let _pool = unsafe { filler.test_source_pool(model.experts().format(0).unwrap().bytes,
        1, model.experts().experts()) };
    let mut reader = Reader { pending: std::vec::Vec::new(),
        posted: std::vec::Vec::new(), ready: false };
    let request = filler.fills.begin(0, &[2, 1]).unwrap();
    unsafe {
        filler.land(&mut reader).unwrap();
        assert!(!filler.serve_request(&model, &mut reader).unwrap());
        let slots = [2, 1].map(|expert| filler.tier.slot_of(0, expert).unwrap());
        assert_eq!(reader.posted.len(), 2);
        assert!(!filler.fills.complete(request).unwrap());
        // The disk has completed nothing: return with the same writers,
        // source cursor and request fence, without reposting any part.
        filler.land(&mut reader).unwrap();
        assert!(!filler.serve_request(&model, &mut reader).unwrap());
        assert_eq!(reader.posted.len(), 2);
        assert_eq!(filler.cursor.get(), 2);
        assert_eq!(filler.serving.get(), request.fence);
        assert_eq!([2, 1].map(|expert| filler.tier.slot_of(0, expert).unwrap()), slots);
        reader.ready = true;
        for _ in 0..3 {
            filler.land(&mut reader).unwrap();
            filler.serve_request(&model, &mut reader).unwrap();
        }
        assert!(filler.fills.complete(request).unwrap());
        assert!(!reader.busy());
        let expected: std::vec::Vec<_> = [2, 1].into_iter().flat_map(|expert|
            model.expert_parts(0, expert).unwrap().map(|part| (part.logical, part.bytes))).collect();
        assert_eq!(reader.posted.iter().map(|r| (r.offset, r.bytes)).collect::<std::vec::Vec<_>>(), expected);
        filler.finish_source_pass(Ok(()), reader.busy());
        assert_eq!(filler.fills.quiet.load(Ordering::Acquire), request.fence);
        let next = filler.fills.begin(0, &[2, 1]).unwrap();
        assert!(filler.serve_request(&model, &mut reader).unwrap());
        assert!(filler.fills.complete(next).unwrap());
        assert_eq!(reader.posted.len(), 6, "completed sources stay available to the next request");
    }
}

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
    filler.test_serve(1, &[3]);
    let slot = filler.tier.slot_of(1, 3).unwrap();
    assert!(!filler.tier.kept(slot));
    assert_eq!(filler.tier.kept_gpu(1, 3), None);
    let eligible = || modelos_core::engine::policy::abi::Join::fact(filler.sources().1, 1, 3);
    assert!(!eligible());
    // Kept, it is read in place at its slot's GPU alias.
    filler.tier.keep(slot);
    assert_eq!(filler.tier.kept_gpu(1, 3), None);
    pool.bind_gpu(alias.virtual_address());
    assert!(eligible());
    filler.test_serve(1, &[3]);
    assert_eq!(
        filler.tier.kept_gpu(1, 3),
        Some((GPU + 512 + u64::from(slot) * (STRIDE + 4096), STRIDE))
    );
    // Removing a fenced alias hides a kept source immediately.
    pool.bind_gpu(0);
    assert!(!eligible());
    assert_eq!(filler.tier.kept_gpu(1, 3), None);
    pool.bind_gpu(alias.virtual_address());
    assert!(filler.tier.kept_gpu(1, 3).is_some());
    // Placement may return kept inputs after the tier hook and before Join.
    assert_eq!(return_surplus(&filler.tier, budget(&filler.tier, 0), |_| 0), 1);
    assert_eq!(filler.tier.kept_gpu(1, 3), None);
    assert!(!eligible());
    // The returned slot can be overwritten without reviving the old fact.
    let slots = [AtomicU32::new(0)];
    let mut need = [0];
    filler.tier.set_lru(true);
    for expert in 0..8 {
        filler.tier.assign(0, [expert].into_iter(), &slots, &mut need).unwrap();
        filler.tier.release(&slots, &need, false);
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
    filler.fills.residency_at.store(table.as_mut_ptr() as u64, Ordering::Relaxed);
    filler.fills.geometry.store(1u64 << 32 | 2, Ordering::Relaxed);
    filler.fills.cache_filled.store(1, Ordering::Relaxed);
    filler.resident.set(1);
    unsafe { Join::set_fact(&mut *filler.resident_sources.get(), 0, 0, true); }
    let pending = Pending { layer: 0, incoming: 1, outgoing: 0, slot: 0, landed: false };
    filler.fills.pending[0].store(pending.pack(), Ordering::Release);
    assert_eq!(filler.land_swaps(false), 0);
    assert!(Join::fact(filler.sources().0, 0, 0));
    assert!(!Join::fact(filler.sources().0, 0, 1));
    filler.fills.pending[0].store(Pending { landed: true, ..pending }.pack(), Ordering::Release);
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
        fn free(&self) -> bool { self.pending.len() < 2 }
        fn busy(&self) -> bool { !self.pending.is_empty() }
        unsafe fn read(&mut self, source: FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
            assert_eq!((self.free(), source.bytes), (true, super::super::ple::ROW_BYTES));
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
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = super::super::Model::parse(&data).unwrap();
    let mut reader = Reader { pending: std::vec::Vec::new(), offsets: std::vec::Vec::new() };
    let rows = [7, 13, 8];
    let mut out = [99.; 3 * super::super::ple::HEAD_DIM];
    unsafe {
        filler.prepare_seed(&model, &[]).unwrap();
        assert!(filler.poll_seed(&model, &mut reader).unwrap());
        while objects::with_memory(|m| m.allocate(modelos_core::memory::Kind::Program, modelos_core::memory::Tier::Ram, 1, 1)).is_ok() {}
        assert!(objects::free_bytes() > (PLE_LANES * PLE_STRIDE) as u64);
        filler.start_ple(rows.as_ptr(), rows.len(), out.as_mut_ptr()).unwrap();
        assert_eq!(filler.fills.poll_ple(), core::task::Poll::Pending);
        assert!(filler.serve_ple(&mut reader).unwrap());
        assert!(out.iter().all(|&value| value == 99.));
        filler.land(&mut reader).unwrap();
        assert!(filler.serve_ple(&mut reader).unwrap());
        filler.land(&mut reader).unwrap();
        assert!(!filler.serve_ple(&mut reader).unwrap());
        filler.finish_source_pass(Ok(()), reader.busy());
        assert_eq!(filler.fills.poll_ple(), core::task::Poll::Ready(Ok(())));
    }
    assert_eq!(reader.offsets, rows.map(|row| 4096 + u64::from(row) * super::super::ple::ROW_BYTES));
    for (row, expected) in out.chunks_exact(super::super::ple::HEAD_DIM).zip([-10., 69., 1.]) {
        assert!(row.iter().all(|&value| value == expected));
    }
    unsafe { filler.release_reader().unwrap(); }
}
