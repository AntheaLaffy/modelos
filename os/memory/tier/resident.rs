// SPDX-License-Identifier: MIT
//! The Experts an Image keeps resident from activation on: its in-place
//! cache, chunks of whole slots at 2 MiB-aligned offsets in the model's own
//! layout (`Model::cache_chunk`). The first `vram` chunks live in VRAM and
//! fill through one reused RAM staging chunk; the rest are RAM chunks the GPU
//! reads in place. It is the same tier service as the Expert pool and the
//! prefix frames: the activation holds one, fills it from the weight disk and
//! uploads its VRAM chunks; this module owns the layout, the chunks' RAM and
//! which slot lands where.

/// The most chunks a model's in-place expert cache has: each a run of whole
/// slots at a 2 MiB-aligned VA, because one 16 GB extent is more than the
/// guest's RAM has contiguous (`graph-native-route-r29`: `Capacity`). The
/// tier, the activation and the model all size their tables by it.
pub const MAX_CACHE_CHUNKS: usize = 64;
/// One contiguous mapping of resident slots. Offsets are relative to the
/// cache's VA; slot payload addresses come from the same model's table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheChunk {
    pub first: u32,
    pub slots: u32,
    pub offset: u64,
    pub bytes: u64,
}
impl CacheChunk {
    pub const EMPTY: Self = Self {
        first: 0,
        slots: 0,
        offset: 0,
        bytes: 0,
    };
}
/// One part of a cache blob: `bytes` at `logical` on the weight source disk,
/// placed `destination` bytes into the blob.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CachePart {
    pub logical: u64,
    pub bytes: u64,
    pub destination: u64,
}

/// What fills a chunk's slots: tagged reads of the original weight source
/// disk (`disk::weights::ReadLanes` in the activation). Each accepted tag
/// comes back once after payload delivery; tags are retained caller metadata,
/// not a second device identity. One owner uses the reader through drainage.
pub trait SlotReads {
    /// The tag of a read whose payload is at its destination, if any.
    /// # Safety
    /// Owner core.
    unsafe fn landed(&mut self) -> crate::Result<Option<u32>>;
    /// Whether a lane can take another read.
    fn free(&self) -> bool;
    /// Whether any read is in flight.
    fn busy(&self) -> bool;
    /// Begin reading `source` to `to`; false when no lane is free.
    /// # Safety
    /// `to` retains sector padding around the payload at `offset`. Nothing
    /// touches the rounded destination until landed; the owner retains it.
    unsafe fn read(
        &mut self,
        source: crate::image::FileRange,
        to: &crate::memory::MemoryRegion<crate::memory::CoherentRam>,
        offset: u64,
        tag: u32,
    ) -> crate::Result<bool>;
}

pub use tier::Resident;
mod tier {
    use super::{CacheChunk, CachePart, SlotReads, MAX_CACHE_CHUNKS};
    use crate::{
        image::FileRange,
        gpu::program::CopyOperands,
        memory::{CoherentRam, MemoryRegion, Tier},
        platform::objects,
        Error, Result,
    };

    const LARGE: u64 = 2 << 20;

    /// The resident Experts of one activation.
    pub struct Resident {
        layout: [CacheChunk; MAX_CACHE_CHUNKS],
        wanted: usize,
        vram: usize,
        active: usize,
        chunks: [Option<MemoryRegion<CoherentRam>>; MAX_CACHE_CHUNKS],
        staging: Option<MemoryRegion<CoherentRam>>,
    }
    impl Resident {
        pub const fn new() -> Self {
            Self {
                layout: [CacheChunk::EMPTY; MAX_CACHE_CHUNKS],
                wanted: 0,
                vram: 0,
                active: 0,
                chunks: [const { None }; MAX_CACHE_CHUNKS],
                staging: None,
            }
        }
        /// Append a chunk from the model's constructed cache layout.
        /// The declaration loop is bounded by MAX_CACHE_CHUNKS.
        pub fn push(&mut self, chunk: CacheChunk) {
            self.layout[self.wanted] = chunk;
            self.wanted += 1;
        }
        /// The chunks the model's layout names.
        pub fn wanted_chunks(&self) -> usize {
            self.wanted
        }
        /// Chunk `index`'s `(bytes, offset)` in the layout.
        pub fn target(&self, index: usize) -> Option<(u64, u64)> {
            let chunk = self.layout.get(index).filter(|_| index < self.wanted)?;
            Some((chunk.bytes, chunk.offset))
        }
        /// Place the largest prefix accepted by the common VRAM budget.
        /// The original lifecycle owner retains every returned ID in `objects`,
        /// including a partial prefix if a later request cannot be admitted.
        pub fn place(
            &self,
            objects: &mut [Option<crate::memory::ObjectId>; MAX_CACHE_CHUNKS],
            mut place: impl FnMut(u64) -> Option<crate::memory::ObjectId>,
        ) -> Result<(usize, u64)> {
            let mut count = 0;
            let mut bytes = 0u64;
            for (chunk, target) in self.layout[..self.wanted].iter().zip(objects.iter_mut()) {
                let rounded = chunk.bytes.checked_next_multiple_of(LARGE).ok_or(Error::Capacity)?;
                let total = bytes.checked_add(rounded).ok_or(Error::Capacity)?;
                let Some(object) = place(rounded) else { break };
                *target = Some(object);
                count += 1;
                bytes = total;
            }
            Ok((count, bytes))
        }
        /// Cache chunk mappings in layout order, followed by the one reused
        /// staging mapping when there is a VRAM prefix.
        pub fn mapping_count(&self) -> usize {
            self.active + usize::from(self.vram != 0)
        }
        pub fn mapping(
            &self,
            index: usize,
            cache_va: u64,
            vram: &[Option<crate::memory::ObjectId>; MAX_CACHE_CHUNKS],
        ) -> Result<crate::image::activation::residency::Part> {
            use crate::image::activation::residency::Part;
            if index == self.active && self.vram != 0 {
                let staging = self.staging.as_ref().ok_or(Error::State)?;
                return Ok(Part {
                    object: staging.object(),
                    offset: 0,
                    bytes: staging.bytes(),
                    va: 0,
                });
            }
            let (object, bytes, at) = if index < self.vram {
                let object = vram[index].ok_or(Error::State)?;
                let (bytes, at) = self.target(index).ok_or(Error::State)?;
                (object, bytes, at)
            } else {
                self.chunk(index).ok_or(Error::State)?
            };
            Ok(Part {
                object,
                offset: 0,
                bytes,
                va: if cache_va == 0 {
                    0
                } else {
                    cache_va.checked_add(at).ok_or(Error::Capacity)?
                },
            })
        }
        /// Bind a GPU-only cache to the actual fenced mappings chosen by the
        /// VA broker. Slot order and each chunk's physical packing stay fixed;
        /// only its offset from the first actual address changes.
        pub fn bind_mappings(
            &mut self,
            vram: &[Option<crate::memory::ObjectId>; MAX_CACHE_CHUNKS],
            mappings: &[&crate::gpu::page_tables::Mapping],
        ) -> Option<u64> {
            if self.active == 0 {
                return None;
            }
            let mut addresses = [0u64; MAX_CACHE_CHUNKS];
            for (i, address) in addresses[..self.active].iter_mut().enumerate() {
                let object = vram[i].unwrap();
                *address = mappings
                    .iter()
                    .find(|m| m.object() == object)
                    .unwrap()
                    .virtual_address();
            }
            let base = *addresses[..self.active].iter().min().unwrap();
            for (chunk, address) in self.layout[..self.active].iter_mut().zip(addresses) {
                chunk.offset = address - base;
            }
            Some(base)
        }
        pub fn layout(&self) -> &[CacheChunk] {
            &self.layout[..self.active]
        }
        /// Use the same placed VRAM prefix and reusable staging buffer;
        /// `ram` controls whether the remaining chunks are read in place.
        /// # Safety
        /// The serialized activation owner, once, with the prefix placed by place().
        pub unsafe fn prepare_with_ram(
            &mut self,
            vram: usize,
            reserve: u64,
            ram: bool,
        ) -> Result<()> {
            if vram != 0 {
                let bytes = self.layout[..vram]
                    .iter()
                    .map(|chunk| chunk.bytes)
                    .max()
                    .ok_or(Error::Invalid)?;
                let bytes = bytes.checked_next_multiple_of(LARGE).ok_or(Error::Capacity)?;
                self.staging =
                    Some(MemoryRegion::allocate(crate::memory::Kind::Expert, bytes, LARGE)?);
            }
            self.vram = vram;
            self.active = vram;
            for c in vram..if ram { self.wanted } else { vram } {
                let bytes = self.layout[c]
                    .bytes
                    .checked_next_multiple_of(LARGE)
                    .ok_or(Error::Capacity)?;
                let free = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
                if free < bytes.saturating_add(reserve) {
                    break;
                }
                let Ok(buffer) = MemoryRegion::allocate(crate::memory::Kind::Expert, bytes, LARGE) else {
                    break;
                };
                self.chunks[c] = Some(buffer);
                self.active += 1;
            }
            Ok(())
        }
        /// One resident VRAM chunk's initialization on the original memory
        /// table. The mappings retain the actual Object pins.
        /// # Safety
        /// The staging reads fenced. Retain these exact mappings/backings and
        /// exclude staging writes/target readers until the Move drains.
        pub unsafe fn movement(
            &self,
            index: usize,
            cache_va: u64,
            mappings: &[&crate::gpu::page_tables::Mapping],
        ) -> (crate::memory::Move, impl Iterator<Item = CopyOperands>) {
            let chunk = self.layout[index];
            let stage = self.staging().unwrap();
            let source = mappings.iter().find(|m| m.object() == stage).unwrap();
            let target = mappings
                .iter()
                .find(|m| m.virtual_address() == cache_va + chunk.offset)
                .unwrap();
            (objects::with_memory(|memory| {
                memory.copy_range(
                    &MemoryRegion::mapped(source, 0, chunk.bytes),
                    &mut MemoryRegion::mapped(target, 0, chunk.bytes),
                )
            }), CopyOperands::chunks(source.virtual_address(), target.virtual_address(), chunk.bytes, u32::MAX as u64))
        }
        /// The chunks placed: the VRAM ones and the RAM ones that fit.
        pub fn active(&self) -> usize {
            self.active
        }
        /// The chunks placed in VRAM.
        pub fn vram(&self) -> usize {
            self.vram
        }
        /// The slots the placed prefix holds in the model's consecutive layout.
        pub fn slots(&self) -> u32 {
            self.layout[..self.active].last().map_or(0, |chunk| chunk.first + chunk.slots)
        }
        /// RAM chunk `index`: its object, bytes and offset.
        pub fn chunk(&self, index: usize) -> Option<(crate::memory::ObjectId, u64, u64)> {
            let buffer = self.chunks.get(index)?.as_ref()?;
            let chunk = self.layout.get(index).filter(|_| index < self.active)?;
            Some((buffer.object(), chunk.bytes, chunk.offset))
        }
        /// The staging chunk VRAM chunks fill through.
        pub fn staging(&self) -> Option<crate::memory::ObjectId> {
            self.staging.as_ref().map(MemoryRegion::object)
        }
        /// Every RAM buffer this tier holds.
        pub fn buffers(&self) -> impl Iterator<Item = &MemoryRegion<CoherentRam>> {
            self.chunks.iter().flatten().chain(self.staging.iter())
        }
        /// True when it holds no RAM.
        pub fn is_empty(&self) -> bool {
            self.buffers().next().is_none()
        }
        /// Retire one RAM buffer; false when none was left.
        ///
        /// # Safety
        /// No reader, Move or GPU alias still borrows the buffers.
        pub unsafe fn retire_next(&mut self) -> Result<bool> {
            for chunk in self
                .chunks
                .iter_mut()
                .chain(core::iter::once(&mut self.staging))
            {
                if chunk.is_some() {
                    MemoryRegion::retire_slot(chunk)?;
                    return Ok(true);
                }
            }
            Ok(false)
        }
        /// Fill chunk `index` from the weight disk on the reader's lanes, three
        /// parts a slot (`parts`), each at its slot's offset (`offset`). True once
        /// every part landed. The caller keeps `cursor` and `landed` across calls
        /// and reuses the staging chunk only after its upload's fence.
        ///
        /// # Safety
        /// The serialized activation owner; nothing reads the chunk until true.
        pub unsafe fn fill(
            &self,
            index: usize,
            cursor: &mut u32,
            landed: &mut u32,
            reader: &mut impl SlotReads,
            parts: impl Fn(u32, &mut [CachePart; 3]) -> Result<usize>,
            offset: impl Fn(u32) -> Result<u64>,
        ) -> Result<bool> {
            let layout = self.layout[index];
            let (first, slots) = (layout.first, layout.slots);
            let target = if index < self.vram {
                self.staging.as_ref()
            } else {
                self.chunks[index].as_ref()
            }
            .ok_or(Error::State)?;
            while reader.landed()?.is_some() {
                *landed += 1;
            }
            while *cursor < slots * 3 && reader.free() {
                let slot = first + *cursor / 3;
                let mut blob = [CachePart::default(); 3];
                parts(slot, &mut blob)?;
                let part = blob[(*cursor % 3) as usize];
                let at = offset(slot)? - layout.offset + part.destination;
                let posted = reader.read(
                    FileRange {
                        offset: part.logical,
                        bytes: part.bytes,
                    },
                    target, at,
                    *cursor,
                )?;
                if !posted {
                    break;
                }
                *cursor += 1;
            }
            Ok(*landed == slots * 3 && *cursor == slots * 3 && !reader.busy())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::{gpu::{page_tables::{PageTables, Quiescent}, simulated::Mmu},
            memory::{Kind, Location, Range}};
        extern crate std;

        struct Reads(Option<(FileRange, *mut u8, u32)>);
        impl SlotReads for Reads {
            unsafe fn landed(&mut self) -> Result<Option<u32>> {
                Ok(self.0.take().map(|(source, to, tag)| {
                    to.write_bytes(source.offset as u8, source.bytes as usize);
                    tag
                }))
            }
            fn free(&self) -> bool { self.0.is_none() }
            fn busy(&self) -> bool { self.0.is_some() }
            unsafe fn read(&mut self, source: FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
                if !self.free() { return Ok(false); }
                self.0 = Some((source, to.pointer().add(offset as usize), tag));
                Ok(true)
            }
        }

        #[test]
        fn the_layout_holds_the_pushed_chunks_in_order_and_no_slots_until_placed() {
            let mut tier = Resident::new();
            assert_eq!((tier.wanted_chunks(), tier.target(0), tier.slots()), (0, None, 0));
            assert!(tier.is_empty());
            tier.push(CacheChunk { first: 0, slots: 2, offset: 0, bytes: 100 });
            tier.push(CacheChunk { first: 2, slots: 3, offset: 4 << 20, bytes: 200 });
            assert_eq!(tier.wanted_chunks(), 2);
            assert_eq!(tier.target(0), Some((100, 0)));
            assert_eq!(tier.target(1), Some((200, 4 << 20)));
            assert_eq!(tier.target(2), None);
            assert!(tier.layout().is_empty());
            assert_eq!((tier.active(), tier.vram(), tier.slots()), (0, 0, 0));
        }

        #[test]
        fn place_rounds_each_chunk_up_to_2_mib_and_stops_at_the_first_refusal() {
            let _pool = objects::HostPool::new(20 << 20);
            unsafe {
                objects::with_memory(|m| m.add_range(Tier::Vram,
                    Range { address: LARGE, bytes: 16 << 20 })).unwrap();
                let mut tier = Resident::new();
                for (first, offset, bytes) in [(0, 0, 100), (1, 2 << 20, LARGE + 1), (2, 6 << 20, 5)] {
                    tier.push(CacheChunk { first, slots: 1, offset, bytes });
                }
                let mut asked = std::vec::Vec::new();
                let mut placed = [None; MAX_CACHE_CHUNKS];
                let (count, bytes) = tier.place(&mut placed, |bytes| {
                    asked.push(bytes);
                    (asked.len() < 3).then(|| objects::with_memory(|m| m.allocate(
                        Kind::Expert, Tier::Vram, bytes, LARGE)).unwrap())
                }).unwrap();
                assert_eq!((count, bytes), (2, 3 * LARGE));
                assert_eq!(asked, [LARGE, 2 * LARGE, LARGE]);
                assert!(placed[0].is_some() && placed[1].is_some() && placed[2].is_none());
                for object in placed.into_iter().flatten() {
                    objects::with_memory(|m| m.free(object)).unwrap();
                }
            }
        }

        #[test]
        fn place_reports_capacity_when_a_chunk_size_overflows_when_rounded() {
            let mut tier = Resident::new();
            tier.push(CacheChunk { first: 0, slots: 1, offset: 0, bytes: u64::MAX });
            let mut placed = [None; MAX_CACHE_CHUNKS];
            assert!(matches!(tier.place(&mut placed, |_| None), Err(Error::Capacity)));
            let mut tier = Resident::new();
            tier.push(CacheChunk { first: 0, slots: 1, offset: 0, bytes: 100 });
            assert_eq!(tier.place(&mut placed, |_| None).unwrap(), (0, 0));
        }

        #[test]
        fn resident_payload_and_moves_use_the_original_backings_and_actual_maps() {
            for vram in [1usize, 2] {
                let _pool = objects::HostPool::new(20 << 20);
                unsafe {
                    objects::with_memory(|m| m.add_range(Tier::Vram,
                        Range { address: LARGE, bytes: 16 << 20 })).unwrap();
                    let mut tier = Resident::new();
                    for (first, slots, offset, bytes) in [
                        (0, 1, 0, 4 << 20), (1, 2, 4 << 20, LARGE),
                        (3, 2, 6 << 20, LARGE),
                    ] {
                        tier.push(CacheChunk { first, slots, offset, bytes });
                    }
                    let mut placed = [None; MAX_CACHE_CHUNKS];
                    let mut count = 0;
                    tier.place(&mut placed, |bytes| {
                        count += 1;
                        (count <= vram).then(|| objects::with_memory(|m| m.allocate(
                            Kind::Expert, Tier::Vram,
                            bytes + if count == 2 { LARGE } else { 0 }, LARGE)).unwrap())
                    }).unwrap();
                    tier.prepare_with_ram(vram, 0, vram == 1).unwrap();
                    assert_eq!(tier.active(), if vram == 1 { 3 } else { 2 });
                    assert_eq!(tier.mapping_count(), tier.active() + 1);
                    let mut tables = PageTables::<64>::new(
                        Location { tier: Tier::Vram, address: 0x80000 },
                        Range { address: 0x4000000, bytes: 32 << 20 },
                    );
                    let mut mmu = Mmu::default();
                    let quiet = Quiescent::after_work_fence();
                    let mut mappings = std::vec::Vec::new();
                    for (i, target) in placed.iter().take(vram).enumerate() {
                        let part = tier.target(i).unwrap();
                        let mapping = objects::with_memory(|m| tables.map_part(
                            m, &mut mmu, target.unwrap(), if i == 1 { LARGE } else { 0 },
                            part.0, if i == 0 { 0x4800000 } else { 0x4000000 }, &quiet,
                        )).ok().unwrap().finish(&mut tables, &mut mmu).ok().unwrap();
                        mappings.push(mapping);
                    }
                    let refs: std::vec::Vec<_> = mappings.iter().collect();
                    let base = if vram == 2 {
                        let base = tier.bind_mappings(&placed, &refs).unwrap();
                        assert_eq!((base, tier.layout()[0].offset), (0x4000000, 8 << 20));
                        base
                    } else { 0x4800000 };
                    mappings.push(objects::with_memory(|m| tables.map(
                        m, &mut mmu, tier.staging().unwrap(), 0x5000000, &quiet,
                    )).ok().unwrap().finish(&mut tables, &mut mmu).ok().unwrap());
                    let refs: std::vec::Vec<_> = mappings.iter().collect();
                    let mut offsets = [0u64; 5];
                    for chunk in tier.layout() {
                        for slot in chunk.first..chunk.first + chunk.slots {
                            offsets[slot as usize] = chunk.offset + u64::from(slot - chunk.first) * 64;
                        }
                    }
                    for index in 0..tier.active() {
                        let (mut cursor, mut landed) = (0, 0);
                        let mut reads = Reads(None);
                        while !tier.fill(index, &mut cursor, &mut landed, &mut reads,
                            |slot, out| {
                                *out = core::array::from_fn(|part| CachePart {
                                    logical: u64::from(slot * 3) + part as u64,
                                    bytes: 16, destination: part as u64 * 16,
                                });
                                Ok(3)
                            }, |slot| Ok(offsets[slot as usize])).unwrap() {}
                        let target = if index < vram { tier.staging.as_ref().unwrap() }
                            else { tier.chunks[index].as_ref().unwrap() };
                        let chunk = tier.layout()[index];
                        for slot in chunk.first..chunk.first + chunk.slots {
                            let at = offsets[slot as usize] - chunk.offset;
                            for part in 0..3 {
                                assert_eq!(core::slice::from_raw_parts(
                                    target.pointer().add(at as usize + part * 16), 16),
                                    &[(slot * 3 + part as u32) as u8; 16]);
                            }
                        }
                        if index < vram {
                            let (movement, mut copies) = tier.movement(index, base, &refs);
                            let copy = copies.next().unwrap();
                            assert_eq!(copy.bytes as u64, chunk.bytes);
                            assert!(copies.next().is_none());
                            assert_eq!(copy.destination, base + chunk.offset);
                            assert_eq!(copy.source, refs.iter().find(|m| m.object() == tier.staging().unwrap()).unwrap().virtual_address());
                            let mut destination = objects::with_memory(|m|
                                m.get(placed[index].unwrap()).unwrap().location);
                            destination.address += if index == 1 { LARGE } else { 0 };
                            assert_eq!(movement.destination(), destination);
                            assert_eq!(movement.object().id, tier.staging().unwrap());
                            assert_eq!(movement.object().bytes, chunk.bytes);
                        }
                    }
                    for mapping in mappings.into_iter().rev() {
                        objects::with_memory(|m| tables.unmap(m, &mut mmu, mapping, &quiet)
                            .ok().unwrap().finish(&mut tables, &mut mmu).ok().unwrap().release(m));
                    }
                    while tier.retire_next().unwrap() {}
                    for object in placed.into_iter().flatten() {
                        objects::with_memory(|m| m.free(object)).unwrap();
                    }
                    assert!(objects::with_memory(|m| m.objects().all(|o| o.kind == Kind::Program)));
                }
            }
        }
    }
}
