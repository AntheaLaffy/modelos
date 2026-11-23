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

#[cfg(feature = "kernel")]
#[path = "resident/copy.rs"]
mod copy;
#[cfg(feature = "kernel")]
#[path = "resident/stream.rs"]
mod stream;
#[cfg(feature = "kernel")]
pub use stream::{Stream, StreamIo};
#[cfg(feature = "kernel")]
pub use tier::{Resident, SlotReads};
#[cfg(feature = "kernel")]
mod tier {
    use super::{CacheChunk, CachePart, MAX_CACHE_CHUNKS};
    use crate::{
        image::FileRange,
        memory::Tier,
        platform::objects::{self, RamBuffer},
        Error, Result,
    };

    const LARGE: u64 = 2 << 20;

    /// What fills a chunk's slots: reads of the weight source disk that come
    /// back by tag (the activation's, nodes of its one Step:
    /// `disk::weights::StepReader`).
    pub trait SlotReads {
        /// The tag of a read whose payload is at its destination, if any.
        /// # Safety
        /// Owner core.
        unsafe fn landed(&mut self) -> Result<Option<u32>>;
        /// Whether a lane can take another read.
        fn free(&self) -> bool;
        /// Whether any read is in flight.
        fn busy(&self) -> bool;
        /// Begin reading `source` to `to`; false when no lane is free.
        /// # Safety
        /// `to` holds `source.bytes` and nothing reads them until landed.
        unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool>;
    }

    /// The resident Experts of one activation.
    pub struct Resident {
        layout: [CacheChunk; MAX_CACHE_CHUNKS],
        wanted: usize,
        wanted_slots: u32,
        vram: usize,
        active: usize,
        slots: u32,
        chunks: [Option<RamBuffer>; MAX_CACHE_CHUNKS],
        staging: Option<RamBuffer>,
    }
    impl Resident {
        pub const fn new() -> Self {
            Self {
                layout: [CacheChunk::EMPTY; MAX_CACHE_CHUNKS],
                wanted: 0,
                wanted_slots: 0,
                vram: 0,
                active: 0,
                slots: 0,
                chunks: [const { None }; MAX_CACHE_CHUNKS],
                staging: None,
            }
        }
        /// Admit the model's next chunk: consecutive slots after the last one,
        /// a 2 MiB-aligned offset past its end, within the cache's `total` slots.
        pub fn admit(&mut self, chunk: CacheChunk, total: u32) -> Result<()> {
            let end = self
                .wanted
                .checked_sub(1)
                .map_or(0, |last| self.layout[last].offset + self.layout[last].bytes);
            if self.wanted == MAX_CACHE_CHUNKS
                || chunk.first != self.wanted_slots
                || chunk.slots == 0
                || chunk.bytes == 0
                || chunk.offset < end
                || chunk.offset % LARGE != 0
                || chunk
                    .first
                    .checked_add(chunk.slots)
                    .is_none_or(|n| n > total)
                || chunk.offset.checked_add(chunk.bytes).is_none()
            {
                return Err(Error::Invalid);
            }
            self.layout[self.wanted] = chunk;
            self.wanted += 1;
            self.wanted_slots += chunk.slots;
            Ok(())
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
                let rounded =
                    chunk.bytes.checked_add(LARGE - 1).ok_or(Error::Capacity)? & !(LARGE - 1);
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
                return Ok(Part {
                    object: self.staging().ok_or(Error::State)?,
                    offset: 0,
                    bytes: self.staging_bytes().ok_or(Error::State)?,
                    va: 0,
                });
            }
            if index >= self.active {
                return Err(Error::Invalid);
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
        ) -> Result<Option<u64>> {
            if self.active == 0 {
                return Ok(None);
            }
            if self.active != self.vram {
                return Err(Error::State);
            }
            let mut addresses = [0u64; MAX_CACHE_CHUNKS];
            for (i, chunk) in self.layout[..self.active].iter().enumerate() {
                let object = vram[i].ok_or(Error::State)?;
                let mapping = mappings
                    .iter()
                    .find(|m| {
                        m.object() == object && m.object_offset() == 0 && m.bytes() >= chunk.bytes
                    })
                    .ok_or(Error::State)?;
                addresses[i] = mapping.virtual_address();
            }
            let base = *addresses[..self.active].iter().min().ok_or(Error::State)?;
            for (chunk, address) in self.layout[..self.active].iter_mut().zip(addresses) {
                chunk.offset = address - base;
            }
            Ok(Some(base))
        }
        pub fn layout(&self) -> &[CacheChunk] {
            &self.layout[..self.active]
        }
        /// Place the first `vram` chunks in VRAM through one reusable staging
        /// chunk, then as many of the rest in RAM as leave `reserve` free.
        ///
        /// # Safety
        /// The serialized activation owner.
        pub unsafe fn prepare(&mut self, vram: usize, reserve: u64) -> Result<()> {
            self.prepare_with_ram(vram, reserve, true)
        }
        /// Use the same placed VRAM prefix and reusable staging buffer;
        /// `ram` controls whether the remaining chunks are read in place.
        /// # Safety
        /// The serialized activation owner.
        pub unsafe fn prepare_with_ram(
            &mut self,
            vram: usize,
            reserve: u64,
            ram: bool,
        ) -> Result<()> {
            if vram > self.wanted || self.active != 0 {
                return Err(Error::State);
            }
            if vram != 0 {
                let bytes = self.layout[..vram]
                    .iter()
                    .map(|chunk| chunk.bytes)
                    .max()
                    .ok_or(Error::Invalid)?;
                let bytes = bytes.checked_add(LARGE - 1).ok_or(Error::Capacity)? & !(LARGE - 1);
                self.staging =
                    Some(RamBuffer::allocate(2, bytes, LARGE).map_err(|_| Error::Capacity)?);
            }
            self.vram = vram;
            self.active = vram;
            self.slots = self.layout[..vram].iter().map(|chunk| chunk.slots).sum();
            for c in vram..if ram { self.wanted } else { vram } {
                let bytes = self.layout[c]
                    .bytes
                    .checked_add(LARGE - 1)
                    .ok_or(Error::Capacity)?
                    & !(LARGE - 1);
                let free = objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
                if free < bytes.saturating_add(reserve) {
                    break;
                }
                let Ok(buffer) = RamBuffer::allocate(2, bytes, LARGE) else {
                    break;
                };
                self.chunks[c] = Some(buffer);
                self.slots += self.layout[c].slots;
                self.active += 1;
            }
            Ok(())
        }
        /// Transfer metadata over this exact placed group. A retained wake
        /// skips its already-resident payload, without another fill or upload.
        pub fn stream(&self, resident: bool) -> super::Stream {
            super::Stream::new(self.active, self.vram, resident)
        }
        /// One resident VRAM chunk's initialization on the original memory
        /// table. The mappings supply actual current-generation Object pins.
        /// # Safety
        /// The staging reads fenced. Retain these exact mappings/backings and
        /// exclude staging writes/target readers until the Move drains.
        pub unsafe fn movement(
            &self,
            index: usize,
            cache_va: u64,
            mappings: &[&crate::gpu::page_tables::Mapping],
        ) -> Result<crate::memory::Move> {
            if index >= self.active || index >= self.vram {
                return Err(Error::State);
            }
            let stage = self.staging().ok_or(Error::State)?;
            objects::with_memory(|memory| {
                super::copy::plan(memory, stage, self.layout[index], cache_va, mappings)
            })
        }
        /// The chunks placed: the VRAM ones and the RAM ones that fit.
        pub fn active(&self) -> usize {
            self.active
        }
        /// The chunks placed in VRAM.
        pub fn vram(&self) -> usize {
            self.vram
        }
        /// The slots the placed chunks hold.
        pub fn slots(&self) -> u32 {
            self.slots
        }
        /// RAM chunk `index`: its object, bytes and offset.
        pub fn chunk(&self, index: usize) -> Option<(crate::memory::ObjectId, u64, u64)> {
            let buffer = self.chunks.get(index)?.as_ref()?;
            let chunk = self.layout.get(index).filter(|_| index < self.active)?;
            Some((buffer.object(), chunk.bytes, chunk.offset))
        }
        /// The staging chunk VRAM chunks fill through.
        pub fn staging(&self) -> Option<crate::memory::ObjectId> {
            self.staging.as_ref().map(RamBuffer::object)
        }
        /// That staging chunk's extent.
        pub fn staging_bytes(&self) -> Option<u64> {
            self.staging.as_ref().map(|b| b.physical().bytes)
        }
        /// Every RAM buffer this tier holds.
        pub fn buffers(&self) -> impl Iterator<Item = &RamBuffer> {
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
                    objects::retire_buffer(chunk).map_err(|_| Error::State)?;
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
            if index >= self.active {
                return Err(Error::State);
            }
            let layout = self.layout[index];
            let (first, slots) = (layout.first, layout.slots);
            let target = if index < self.vram {
                self.staging.as_ref()
            } else {
                self.chunks[index].as_ref()
            }
            .ok_or(Error::State)?;
            while let Some(tag) = reader.landed()? {
                if tag >= slots * 3 {
                    return Err(Error::Stale);
                }
                *landed = landed.checked_add(1).ok_or(Error::Capacity)?;
            }
            while *cursor < slots * 3 && reader.free() {
                let slot = first + *cursor / 3;
                let mut blob = [CachePart::default(); 3];
                if parts(slot, &mut blob)? != 3 {
                    return Err(Error::Invalid);
                }
                let part = blob[(*cursor % 3) as usize];
                let base = offset(slot)?
                    .checked_sub(layout.offset)
                    .ok_or(Error::Invalid)?;
                let end = if slot + 1 < first + slots {
                    offset(slot + 1)?
                        .checked_sub(layout.offset)
                        .ok_or(Error::Invalid)?
                } else {
                    layout.bytes
                };
                let at = base.checked_add(part.destination).ok_or(Error::Capacity)?;
                if part.bytes == 0
                    || end > layout.bytes
                    || base >= end
                    || at
                        .checked_add(part.bytes)
                        .is_none_or(|n| n > end || n > target.physical().bytes)
                {
                    return Err(Error::Invalid);
                }
                let posted = reader.read(
                    FileRange {
                        offset: part.logical,
                        bytes: part.bytes,
                    },
                    target.pointer().add(at as usize),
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
        use crate::Error;
        extern crate std;
        use crate::memory::{Kind, ObjectMemory, Range};
        struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    objects::with_memory(|m| *m = self.0.take().unwrap());
                }
            }
        }
        #[test]
        fn gpu_only_cache_binds_actual_noncontiguous_mappings_before_the_original_move() {
            use crate::gpu::page_tables::{PageTables, Quiescent};
            use crate::memory::tier::resident::copy::tests::Mmu;
            use crate::memory::Location;
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (20 << 20) / 8].into_boxed_slice();
            unsafe {
                let _restore = Restore(Some(objects::with_memory(|m| {
                    core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
                })));
                objects::add_ram(Range {
                    address: backing.as_mut_ptr() as u64,
                    bytes: (backing.len() * 8) as u64,
                })
                .unwrap();
                objects::with_memory(|m| {
                    m.add_range(
                        Tier::Vram,
                        Range {
                            address: 2 << 20,
                            bytes: 16 << 20,
                        },
                    )
                })
                .unwrap();
                let mut tier = Resident::new();
                for i in 0..3 {
                    tier.admit(
                        CacheChunk {
                            first: i,
                            slots: 1,
                            offset: u64::from(i) * (2 << 20),
                            bytes: 2 << 20,
                        },
                        3,
                    )
                    .unwrap();
                }
                let mut placed = [None; MAX_CACHE_CHUNKS];
                let mut count = 0;
                tier.place(&mut placed, |bytes| {
                    count += 1;
                    (count <= 2).then(|| {
                        objects::with_memory(|m| m.allocate(Kind::Expert, Tier::Vram, bytes, LARGE))
                            .unwrap()
                    })
                })
                .unwrap();
                tier.prepare_with_ram(2, 0, false).unwrap();
                assert_eq!((tier.active(), tier.vram(), tier.slots()), (2, 2, 2));
                assert!(
                    tier.chunks.iter().all(Option::is_none),
                    "CPU misses do not allocate a second resident RAM cache"
                );
                assert_eq!(tier.mapping(0, 0, &placed).unwrap().va, 0);
                assert_eq!(
                    tier.mapping(1, 0, &placed).unwrap().va,
                    0,
                    "even a later chunk has no invented VA"
                );
                let mut tables = PageTables::<64>::new(
                    Location {
                        tier: Tier::Vram,
                        address: 0x80000,
                    },
                    Range {
                        address: 0x4000000,
                        bytes: 32 << 20,
                    },
                )
                .unwrap();
                let mut mmu = Mmu::default();
                let quiet = Quiescent::after_work_fence();
                let first = objects::with_memory(|m| {
                    tables.map(m, &mut mmu, placed[0].unwrap(), 0x4800000, &quiet)
                })
                .ok()
                .unwrap()
                .finish(&mut tables, &mut mmu)
                .ok()
                .unwrap();
                let second = objects::with_memory(|m| {
                    tables.map(m, &mut mmu, placed[1].unwrap(), 0x4000000, &quiet)
                })
                .ok()
                .unwrap()
                .finish(&mut tables, &mut mmu)
                .ok()
                .unwrap();
                assert!(tier.bind_mappings(&placed, &[&first]).is_err());
                assert_eq!(
                    tier.layout()[0].offset,
                    0,
                    "a missing map cannot publish half a layout"
                );
                let base = tier
                    .bind_mappings(&placed, &[&second, &first])
                    .unwrap()
                    .unwrap();
                assert_eq!(base, second.virtual_address());
                assert_eq!(
                    (tier.layout()[0].offset, tier.layout()[1].offset),
                    (8 << 20, 0)
                );
                let stage = objects::with_memory(|m| {
                    tables.map(m, &mut mmu, tier.staging().unwrap(), 0x5000000, &quiet)
                })
                .ok()
                .unwrap()
                .finish(&mut tables, &mut mmu)
                .ok()
                .unwrap();
                let mappings = [&first, &second, &stage];
                for (i, target) in [placed[0].unwrap(), placed[1].unwrap()]
                    .into_iter()
                    .enumerate()
                {
                    let movement = tier.movement(i, base, &mappings).unwrap();
                    assert_eq!(movement.object().id, tier.staging().unwrap());
                    assert_eq!(
                        movement.destination(),
                        objects::with_memory(|m| m.get(target).unwrap().location)
                    );
                    assert_eq!(movement.object().bytes, 2 << 20);
                }
                for mapping in [stage, second, first] {
                    objects::with_memory(|m| {
                        tables
                            .unmap(m, &mut mmu, mapping, &quiet)
                            .ok()
                            .unwrap()
                            .finish(m, &mut tables, &mut mmu)
                            .ok()
                            .unwrap()
                    });
                }
                while tier.retire_next().unwrap() {}
                for object in placed.into_iter().flatten() {
                    objects::with_memory(|m| m.free(object)).unwrap();
                }
                // Hardware page-table Objects live until device reset; all
                // cache and reusable staging Objects have retired.
                assert!(objects::with_memory(|m| m
                    .objects()
                    .all(|o| o.kind == Kind::Program)));
            }
        }
        #[test]
        fn placed_prefix_and_ram_suffix_keep_layout_fill_and_one_stage_together() {
            struct Reads(Option<u32>);
            impl SlotReads for Reads {
                unsafe fn landed(&mut self) -> Result<Option<u32>> {
                    Ok(self.0.take())
                }
                fn free(&self) -> bool {
                    self.0.is_none()
                }
                fn busy(&self) -> bool {
                    self.0.is_some()
                }
                unsafe fn read(
                    &mut self,
                    source: FileRange,
                    to: *mut u8,
                    tag: u32,
                ) -> Result<bool> {
                    if self.0.is_some() {
                        return Ok(false);
                    }
                    to.write_bytes(source.offset as u8, source.bytes as usize);
                    self.0 = Some(tag);
                    Ok(true)
                }
            }
            let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut backing = std::vec![0u64; (20 << 20)/8].into_boxed_slice();
            unsafe {
                let _restore = Restore(Some(objects::with_memory(|m| {
                    core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
                })));
                objects::add_ram(Range {
                    address: backing.as_mut_ptr() as u64,
                    bytes: (backing.len() * 8) as u64,
                })
                .unwrap();
                objects::with_memory(|m| {
                    m.add_range(
                        Tier::Vram,
                        Range {
                            address: 2 << 20,
                            bytes: 16 << 20,
                        },
                    )
                })
                .unwrap();
                let mut tier = Resident::new();
                for chunk in [
                    CacheChunk {
                        first: 0,
                        slots: 1,
                        offset: 0,
                        bytes: 3 << 20,
                    },
                    CacheChunk {
                        first: 1,
                        slots: 2,
                        offset: 4 << 20,
                        bytes: 1 << 20,
                    },
                    CacheChunk {
                        first: 3,
                        slots: 3,
                        offset: 6 << 20,
                        bytes: 2 << 20,
                    },
                ] {
                    tier.admit(chunk, 6).unwrap();
                }
                let mut placed = [None; MAX_CACHE_CHUNKS];
                let mut requests = std::vec::Vec::new();
                let summary = tier
                    .place(&mut placed, |bytes| {
                        requests.push(bytes);
                        if requests.len() > 1 {
                            return None;
                        }
                        Some(
                            objects::with_memory(|m| {
                                m.allocate(Kind::Expert, Tier::Vram, bytes, LARGE)
                            })
                            .unwrap(),
                        )
                    })
                    .unwrap();
                assert_eq!(summary, (1, 4 << 20));
                assert_eq!(
                    requests,
                    [4 << 20, 2 << 20],
                    "stop at the first rejected chunk"
                );
                assert!(placed[1..].iter().all(Option::is_none));
                tier.prepare(summary.0, 0).unwrap();
                assert_eq!((tier.active(), tier.vram(), tier.slots()), (3, 1, 6));
                assert_eq!(tier.mapping_count(), 4);
                let base = 0x8000000;
                for index in 0..3 {
                    let mapping = tier.mapping(index, base, &placed).unwrap();
                    let (bytes, at) = tier.target(index).unwrap();
                    assert_eq!(
                        (mapping.offset, mapping.bytes, mapping.va),
                        (0, bytes, base + at)
                    );
                    assert_eq!(
                        mapping.object,
                        if index == 0 {
                            placed[0].unwrap()
                        } else {
                            tier.chunk(index).unwrap().0
                        }
                    );
                }
                let stage = tier.mapping(3, base, &placed).unwrap();
                assert_eq!(
                    (stage.object, stage.bytes, stage.va),
                    (tier.staging().unwrap(), 4 << 20, 0)
                );
                assert!(tier.mapping(4, base, &placed).is_err());
                assert!(tier.mapping(1, u64::MAX, &placed).is_err());
                // Exercise the original three-part filler on the actual
                // reusable stage and both RAM suffix owners.
                let slot_offsets = [
                    0,
                    4 << 20,
                    (4 << 20) + (1 << 19),
                    6 << 20,
                    (6 << 20) + (1 << 19),
                    7 << 20,
                ];
                for chunk in 0..3 {
                    let mut reads = Reads(None);
                    let (mut cursor, mut landed) = (0, 0);
                    let mut done = false;
                    for _ in 0..20 {
                        done = tier
                            .fill(
                                chunk,
                                &mut cursor,
                                &mut landed,
                                &mut reads,
                                |slot, parts| {
                                    for (n, part) in parts.iter_mut().enumerate() {
                                        *part = CachePart {
                                            logical: (slot * 3 + n as u32) as u64,
                                            bytes: 16,
                                            destination: n as u64 * 16,
                                        };
                                    }
                                    Ok(3)
                                },
                                |slot| Ok(slot_offsets[slot as usize]),
                            )
                            .unwrap();
                        if done {
                            break;
                        }
                    }
                    assert!(done);
                    let target = if chunk == 0 {
                        tier.staging.as_ref().unwrap()
                    } else {
                        tier.chunks[chunk].as_ref().unwrap()
                    };
                    for slot in tier.layout[chunk].first
                        ..tier.layout[chunk].first + tier.layout[chunk].slots
                    {
                        let at = slot_offsets[slot as usize] - tier.layout[chunk].offset;
                        for part in 0..3 {
                            assert_eq!(
                                *target.pointer().add(at as usize + part * 16),
                                (slot * 3 + part as u32) as u8
                            );
                        }
                    }
                }
                while tier.retire_next().unwrap() {}
                objects::with_memory(|m| m.free(placed[0].unwrap())).unwrap();
                assert!(objects::with_memory(|m| m.objects().next().is_none()));
            }
        }
        #[test]
        fn chunks_are_admitted_in_slot_order_at_aligned_offsets_past_the_last() {
            let mut tier = Resident::new();
            tier.admit(
                CacheChunk {
                    first: 0,
                    slots: 4,
                    offset: 0,
                    bytes: 3 << 20,
                },
                10,
            )
            .unwrap();
            // The next chunk starts at the next slot, past the last chunk's end.
            assert_eq!(
                tier.admit(
                    CacheChunk {
                        first: 3,
                        slots: 2,
                        offset: 4 << 20,
                        bytes: 1 << 20
                    },
                    10
                ),
                Err(Error::Invalid)
            );
            assert_eq!(
                tier.admit(
                    CacheChunk {
                        first: 4,
                        slots: 2,
                        offset: 2 << 20,
                        bytes: 1 << 20
                    },
                    10
                ),
                Err(Error::Invalid)
            );
            assert_eq!(
                tier.admit(
                    CacheChunk {
                        first: 4,
                        slots: 2,
                        offset: 5 << 19,
                        bytes: 1 << 20
                    },
                    10
                ),
                Err(Error::Invalid)
            );
            assert_eq!(
                tier.admit(
                    CacheChunk {
                        first: 4,
                        slots: 7,
                        offset: 4 << 20,
                        bytes: 1 << 20
                    },
                    10
                ),
                Err(Error::Invalid)
            );
            tier.admit(
                CacheChunk {
                    first: 4,
                    slots: 6,
                    offset: 4 << 20,
                    bytes: 1 << 20,
                },
                10,
            )
            .unwrap();
            assert_eq!(
                (tier.wanted_chunks(), tier.target(1)),
                (2, Some((1 << 20, 4 << 20)))
            );
            assert_eq!(tier.target(2), None);
            assert!(tier.is_empty());
        }
    }
}
