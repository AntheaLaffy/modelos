// SPDX-License-Identifier: MIT
//! Two Instances over one ObjectMemory, with no GPU: the shared scene of
//! R14c (docs/todo.md, "R14c's 27B wakes during Flash's prefill").
//!
//! A is graph-like: its RAM tier pool (`memory::tier::RamTier`) is mapped for
//! the simulated GPU (`gpu::simulated`) through the real `PageTables`, and the
//! GPU reader records each chunk's checksum when its map fences. B is
//! native-like: RAM-evicted before A adopts, so its body's RAM is held back
//! for its wake, then woken: its body is read into RAM in Body's own pieces
//! (`RamBuffer::allocate(4, .., granule)`), every page written as the disk
//! read writes it, until no RAM is left; then it asks for RAM reclaim, which
//! shrinks A's live pool through `Completed::shrink_pool`'s own sequence.
//! After every event each chunk the reader still maps must still be A's live
//! Object, overlap no other Object, and hold the bytes the reader recorded.
extern crate std;
use crate::{
    gpu::{
        page_tables::{Mapping, PageTables, Quiescent},
        simulated::Mmu,
    },
    memory::{
        tier::{self, shrink_step, ChunkAddresses, RamTier, Shrink, Sizing},
        AddressLease, AddressReservations, Location, Object, ObjectId, Range, Tier,
    },
    platform::objects::{self, HostPool, RamBuffer},
};
use core::sync::atomic::{AtomicU64, Ordering};
use std::{format, string::String, vec::Vec};

const MIB: u64 = 1 << 20;
const PAGE: u64 = 4096;
/// Body pieces are large-page aligned (`page_tables::backing_geometry`).
const GRANULE: u64 = 2 * MIB;
/// B's largest body piece (a real one spans up to 512 MiB).
const PIECE: u64 = 128 * MIB;
/// A's Expert stride: a pool chunk of `POOL_CHUNK` slots is 4 MiB.
const STRIDE: u64 = 16 << 10;
const LAYERS: u32 = 4;
const EXPERTS: u32 = 512;
/// RAM past the tier's own reserve, which A's pool and B's reserve share.
const SPARE: u64 = 20 * MIB;
/// What B's body held when it was RAM-evicted: its wake reserve.
const WAKE: u64 = 4 * MIB;
/// The page-table root, in device memory the simulated MMU's words stand for.
const ROOT: Location = Location {
    tier: Tier::Vram,
    address: 0x1000,
};
const STEPS: u32 = 24;

/// The wake reserve is one static: leave it as the owner's first pass finds it.
struct WakeReserve;
impl Drop for WakeReserve {
    fn drop(&mut self) {
        tier::reserve_for_wakes(0);
    }
}
/// One of A's pool chunks as the GPU reader maps it.
struct Chunk {
    mapping: Mapping,
    va: AddressLease,
    object: ObjectId,
    range: Range,
    sum: u64,
}
/// A request of A's walk in flight: its slots are pinned until release.
struct Request {
    slots: [u32; 8],
    need: [usize; 8],
    needed: usize,
}
struct World {
    tier: RamTier,
    cpu: [AtomicU64; tier::POOL_CHUNKS],
    gpu: [AtomicU64; tier::POOL_CHUNKS],
    tables: PageTables<64>,
    mmu: Mmu,
    vas: AddressReservations<64>,
    /// The reader's maps, a prefix of the pool's chunks as `Residency` maps.
    maps: Vec<Chunk>,
    /// A's chunks given back, which B may take.
    given: Vec<Range>,
    shrinking: Option<(usize, bool)>,
    shrunk: usize,
    body: Vec<RamBuffer>,
    reused: bool,
    _wakes: WakeReserve,
    _pool: HostPool,
}
impl World {
    fn new() -> Self {
        let pool = HostPool::new((tier::POOL_RESERVE + SPARE) as usize);
        let managed = Range {
            address: 1 << 32,
            bytes: 1 << 32,
        };
        unsafe {
            objects::with_memory(|m| {
                m.add_range(
                    Tier::Vram,
                    Range {
                        address: 2 * MIB,
                        bytes: 62 * MIB,
                    },
                )
            })
        }
        .unwrap();
        // B was loaded first, parked and RAM-evicted (r14c lines 55-57):
        // its body's RAM is free and held back for its wake.
        tier::reserve_for_wakes(WAKE);
        Self {
            tier: RamTier::new(),
            cpu: core::array::from_fn(|_| AtomicU64::new(0)),
            gpu: core::array::from_fn(|_| AtomicU64::new(0)),
            tables: PageTables::new_in(ROOT, managed, Tier::Vram).unwrap(),
            mmu: Mmu::default(),
            vas: AddressReservations::new(managed).unwrap(),
            maps: Vec::new(),
            given: Vec::new(),
            shrinking: None,
            shrunk: 0,
            body: Vec::new(),
            reused: false,
            _wakes: WakeReserve,
            _pool: pool,
        }
    }
    fn addresses(&self) -> ChunkAddresses<'_> {
        ChunkAddresses {
            cpu: &self.cpu,
            gpu: &self.gpu,
        }
    }
    fn present(&self) -> usize {
        (0..tier::POOL_CHUNKS)
            .take_while(|&index| self.tier.chunk(index).is_some())
            .count()
    }
    /// A adopts its pool from the RAM left beside B's wake reserve, the
    /// seed fills every slot, and each chunk is mapped for the GPU in place
    /// (`Completed::map_pool`); the GPU then has its address.
    fn adopt_a(&mut self) -> usize {
        let sizing = Sizing {
            stride: STRIDE,
            layers: LAYERS,
            experts: EXPERTS,
            minimum_slots: 16,
        };
        unsafe { self.tier.adopt(sizing, &self.addresses()) }.expect("A's pool");
        let chunks = self.present();
        for index in 0..chunks {
            let (_, bytes) = self.tier.chunk(index).unwrap();
            let at = self.cpu[index].load(Ordering::Acquire) as *mut u64;
            for word in 0..bytes / 8 {
                unsafe {
                    at.add(word as usize)
                        .write(0xa_u64 << 60 | (index as u64) << 40 | word)
                };
            }
        }
        for index in 0..chunks {
            self.map(index);
        }
        chunks
    }
    fn map(&mut self, index: usize) {
        let (object, bytes) = self.tier.chunk(index).unwrap();
        let va = self.vas.reserve(bytes, GRANULE).unwrap();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let pending = unsafe {
            objects::with_memory(|m| {
                self.tables
                    .map_part(m, &mut self.mmu, object, 0, bytes, va.range.address, &quiet)
            })
        }
        .unwrap();
        let mapping = pending
            .finish(&mut self.tables, &mut self.mmu)
            .ok()
            .unwrap();
        let address = unsafe { objects::with_memory(|m| m.get(object)) }
            .unwrap()
            .location
            .address;
        let range = Range { address, bytes };
        let sum = self.read(va.range.address, range).unwrap();
        self.gpu[index].store(va.range.address, Ordering::Release);
        self.maps.push(Chunk {
            mapping,
            va,
            object,
            range,
            sum,
        });
    }
    /// The simulated GPU reads `range.bytes` at `va`: each page through its
    /// PTE, which must land on `range`, folded into one checksum.
    fn read(&self, va: u64, range: Range) -> Result<u64, String> {
        let mut sum = 0xcbf2_9ce4_8422_2325u64;
        for offset in (0..range.bytes).step_by(PAGE as usize) {
            let (at, words) = unsafe { self.mmu.read_page(ROOT, va + offset) }
                .ok_or_else(|| format!("va {:#x} has no RAM PTE", va + offset))?;
            if at.address != range.address + offset {
                return Err(format!(
                    "va {:#x} reaches {:#x}, not {:#x}",
                    va + offset,
                    at.address,
                    range.address + offset
                ));
            }
            for &word in words {
                sum = (sum ^ word).wrapping_mul(0x100_0000_01b3);
            }
        }
        Ok(sum)
    }
    /// Every chunk the reader still maps is A's live Object where it was
    /// mapped, overlaps no other live Object, and holds its recorded bytes.
    fn verify(&self) -> Result<(), String> {
        let live: Vec<Object> = unsafe { objects::with_memory(|m| m.objects().collect()) };
        for (index, chunk) in self.maps.iter().enumerate() {
            match self.tier.chunk(index) {
                Some((object, _)) if object == chunk.object => {}
                other => {
                    return Err(format!(
                        "chunk {index} is mapped but A's pool holds {other:?}"
                    ))
                }
            }
            let object = live
                .iter()
                .find(|o| o.id == chunk.object)
                .ok_or_else(|| format!("chunk {index}'s Object was freed while mapped"))?;
            if object.location.tier != Tier::Ram || object.location.address != chunk.range.address {
                return Err(format!(
                    "chunk {index} moved to {:?} while mapped",
                    object.location
                ));
            }
            let end = chunk.range.address + chunk.range.bytes;
            if let Some(other) = live.iter().find(|o| {
                o.id != chunk.object
                    && o.location.tier == Tier::Ram
                    && o.location.address < end
                    && chunk.range.address < o.location.address + o.bytes
            }) {
                return Err(format!(
                    "chunk {index} ({:#x}+{:#x}) is reallocated to {:?}",
                    chunk.range.address, chunk.range.bytes, other
                ));
            }
            if self.read(chunk.va.range.address, chunk.range)? != chunk.sum {
                return Err(format!("chunk {index}'s bytes changed while mapped"));
            }
        }
        Ok(())
    }
    fn check(&self, event: &str) {
        if let Err(error) = self.verify() {
            panic!("after {event}: {error}");
        }
    }
    /// A Step of A's walk begins: the pool may grow between Rounds
    /// (`Walk::grow`), and the request's missed Experts take slots, which
    /// the request pins until it is released.
    fn begin(&mut self, step: u32) -> Request {
        unsafe { self.tier.grow(&self.addresses()) };
        self.tier.reshuffle(step + 1);
        let entries: [u32; 8] = core::array::from_fn(|i| (step * 37 + i as u32 * 61) % EXPERTS);
        let mut request = Request {
            slots: [0; 8],
            need: [0; 8],
            needed: 0,
        };
        request.needed = self
            .tier
            .assign(
                step % LAYERS,
                &entries,
                &mut request.slots,
                &mut request.need,
            )
            .unwrap();
        request
    }
    /// The Step ends: each missed blob lands in its slot (A's own write,
    /// which the reader then depends on), the GPU reads the mapped pool,
    /// and the request is released.
    fn finish(&mut self, request: Request, step: u32) {
        for &k in &request.need[..request.needed] {
            let slot = request.slots[k];
            let at = self
                .tier
                .slot_address(slot, &self.addresses())
                .expect("a pinned slot keeps its chunk")
                .cast::<u64>();
            for word in 0..STRIDE / 8 {
                unsafe {
                    at.add(word as usize)
                        .write(0xf_u64 << 60 | u64::from(step) << 40 | u64::from(slot) << 16 | word)
                };
            }
            let index = slot as usize / tier::POOL_CHUNK;
            if let Some(chunk) = self.maps.get(index) {
                let sum = self.read(chunk.va.range.address, chunk.range).unwrap();
                self.maps[index].sum = sum;
            }
        }
        self.check("A's Step reads its mapped pool");
        self.tier
            .release(&request.slots, &request.need[..request.needed], false);
    }
    /// One pass of B's Body: its next piece of RAM, every page written as
    /// its disk read writes it. With no RAM left it asks for RAM reclaim
    /// (`Retained::request_ram_reclaim`): a live neighbour's pool past its
    /// share gives chunks back first (`Completed::start_shrink`).
    fn wake_pass(&mut self) {
        let largest =
            unsafe { objects::with_memory(|m| m.largest_free_aligned(Tier::Ram, GRANULE)) }
                .unwrap();
        let piece = PIECE.min(largest & !(GRANULE - 1));
        let buffer = match piece {
            0 => None,
            _ => unsafe { RamBuffer::allocate(4, piece, GRANULE) }.ok(),
        };
        let Some(buffer) = buffer else {
            if self.shrinking.is_none() {
                self.shrinking = self.tier.surplus().map(|keep| (keep, false));
            }
            return;
        };
        let range = buffer.physical();
        for offset in (0..piece).step_by(PAGE as usize) {
            unsafe {
                buffer
                    .pointer()
                    .add(offset as usize)
                    .cast::<u64>()
                    .write(0xb_u64 << 60 | (range.address + offset))
            };
        }
        self.reused |= self.given.iter().any(|given| {
            given.address < range.address + range.bytes
                && range.address < given.address + given.bytes
        });
        self.body.push(buffer);
    }
    /// One owner pass of `Completed::shrink_pool` over A's pool, in
    /// `shrink_step`'s order: the tier stops naming the chunks only between
    /// A's Steps; each map retires through the page tables and its MMU fence
    /// (the Step `Residency::retire_to` posts); only then is a chunk's RAM
    /// given back.
    fn shrink_pass(&mut self, idle: bool) {
        let Some((keep, detached)) = self.shrinking else {
            return;
        };
        match shrink_step(keep, detached, self.maps.len(), self.present()) {
            Shrink::Detach => {
                if idle {
                    self.shrinking = unsafe { self.tier.detach(keep, &self.addresses()) }
                        .then_some((keep, true));
                }
            }
            Shrink::Unmap(index) => {
                let chunk = self.maps.pop().unwrap();
                assert_eq!(index, self.maps.len());
                let quiet = unsafe { Quiescent::after_work_fence() };
                let pending = unsafe {
                    objects::with_memory(|m| {
                        self.tables.unmap(m, &mut self.mmu, chunk.mapping, &quiet)
                    })
                }
                .ok()
                .unwrap();
                unsafe {
                    objects::with_memory(|m| pending.finish(m, &mut self.tables, &mut self.mmu))
                }
                .ok()
                .unwrap();
                self.vas.release(chunk.va.ticket).unwrap();
            }
            Shrink::Free(index) => {
                let (object, bytes) = self.tier.chunk(index).unwrap();
                let address = unsafe { objects::with_memory(|m| m.get(object)) }
                    .unwrap()
                    .location
                    .address;
                unsafe { self.tier.give_back(index) }.unwrap();
                self.given.push(Range { address, bytes });
            }
            Shrink::Done => {
                self.shrinking = None;
                self.shrunk += 1;
            }
        }
    }
    /// The run ran the whole interaction: the shrink finished, B's body
    /// took RAM A's pool gave back, and A still maps what it kept.
    fn ran(&self, chunks: usize) {
        assert!(chunks >= 3, "A's pool has chunks to give back: {chunks}");
        assert!(self.shrunk >= 1, "the pool shrink ran to its end");
        assert!(self.reused, "B's body took RAM A's pool gave back");
        assert!(!self.maps.is_empty() && self.maps.len() < chunks);
        assert!(self.body.len() > 8, "B's body took the free RAM");
    }
}

/// R14c: the 27B wakes while Flash prefills. B's body reads, the reclaim it
/// asks for and A's pool shrink all interleave with A's Steps.
#[test]
fn a_wake_during_the_neighbours_steps_frees_no_mapped_pool_byte() {
    let mut world = World::new();
    let chunks = world.adopt_a();
    world.check("A's pool is mapped");
    for step in 0..STEPS {
        let request = world.begin(step);
        world.check("A's Step begins");
        world.wake_pass();
        world.check("B's body read beside A's Step");
        world.shrink_pass(false);
        world.check("a shrink pass beside A's Step");
        world.finish(request, step);
        world.wake_pass();
        world.check("B's body read between A's Steps");
        world.shrink_pass(true);
        world.check("a shrink pass between A's Steps");
    }
    world.ran(chunks);
}

/// R14g: the 27B's request is sent only after Flash completes, so B wakes
/// with A idle and its pool still mapped.
#[test]
fn a_wake_after_the_neighbour_finished_frees_no_mapped_pool_byte() {
    let mut world = World::new();
    let chunks = world.adopt_a();
    for step in 0..STEPS {
        let request = world.begin(step);
        world.check("A's Step begins");
        world.finish(request, step);
    }
    // The oracle sees a byte the reader did not record.
    let at = world.maps[0].range.address as *mut u64;
    let word = unsafe { at.read() };
    unsafe { at.write(!word) };
    assert!(world.verify().is_err());
    unsafe { at.write(word) };
    world.check("A finished");
    for _ in 0..2 * STEPS {
        world.wake_pass();
        world.check("B's body read after A finished");
        world.shrink_pass(true);
        world.check("a shrink pass after A finished");
    }
    world.ran(chunks);
}
