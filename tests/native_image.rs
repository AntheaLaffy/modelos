// SPDX-License-Identifier: MIT
//! Current immutable Images and real ObjectMemory/PTE mapping ownership.
//! Hardware completion is emulated; no tensor payload or GPU work is read.
use image::{FileRange, MappedPart, NativeBinding, NativeHeader};
use memory::{Error, Kind, Location, ObjectMemory, Range, Tier};
use modelos_core::{
    gpu::page_tables::{Hardware, Mapping, PageTables, Quiescent},
    image, memory,
};
use modelos_models::qwen3;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
};
#[path = "support/paths.rs"]
mod paths;
fn current(model: &str) -> (NativeHeader, Vec<u8>) {
    let path = paths::present(paths::native_image(model));
    let mut f = File::open(path).unwrap();
    let size = f.metadata().unwrap().len();
    let mut page = [0; 4096];
    f.read_exact(&mut page).unwrap();
    assert!(NativeHeader::parse(&page, size - 4096).is_err());
    let header = NativeHeader::parse(&page, size).unwrap();
    let span = header.directory();
    let mut data = vec![0; span.bytes as usize];
    f.seek(SeekFrom::Start(span.offset)).unwrap();
    f.read_exact(&mut data).unwrap();
    (header, data)
}
#[derive(Default)]
struct Mmu {
    words: BTreeMap<(u32, u64), u64>,
    ready: bool,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, p: Location) -> Result<u64, Error> {
        Ok(*self.words.get(&(p.tier as u32, p.address)).unwrap_or(&0))
    }
    fn write(&mut self, p: Location, v: u64) -> Result<(), Error> {
        self.words.insert((p.tier as u32, p.address), v);
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> Result<u64, Error> {
        Ok(1)
    }
    fn completed(&mut self, _: &u64) -> Result<bool, Error> {
        Ok(self.ready)
    }
}
struct Owner {
    memory: ObjectMemory<128, 128>,
    tables: PageTables<96>,
    hw: Mmu,
    q: Quiescent,
}
impl Owner {
    fn new() -> Self {
        let mut memory = ObjectMemory::new(77);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    bytes: 32 << 20,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 0x200000,
                    bytes: 40 << 30,
                },
            )
            .unwrap();
        Self {
            memory,
            tables: PageTables::new_in(
                Location {
                    tier: Tier::Vram,
                    address: 0x1000,
                },
                Range {
                    address: 0x100000000,
                    bytes: 1 << 40,
                },
                Tier::Ram,
            )
            .unwrap(),
            hw: Mmu::default(),
            q: unsafe { Quiescent::after_work_fence() },
        }
    }
    fn map(&mut self, va: u64, bytes: u64) -> Mapping {
        let id = self
            .memory
            .allocate(Kind::Tensor, Tier::Vram, (bytes + 4095) & !4095, 2 << 20)
            .unwrap();
        self.alias(id, va)
    }
    fn alias(&mut self, id: memory::ObjectId, va: u64) -> Mapping {
        self.hw.ready = false;
        let pending = self
            .tables
            .map(&mut self.memory, &mut self.hw, id, va, &self.q)
            .unwrap();
        let (error, pending) = pending
            .finish(&mut self.tables, &mut self.hw)
            .err()
            .unwrap();
        assert_eq!(error, Error::Busy);
        self.hw.ready = true;
        pending.finish(&mut self.tables, &mut self.hw).ok().unwrap()
    }
    fn unmap(&mut self, mapping: Mapping) {
        let pending = self
            .tables
            .unmap(&mut self.memory, &mut self.hw, mapping, &self.q)
            .ok()
            .unwrap();
        pending
            .finish(&mut self.memory, &mut self.tables, &mut self.hw)
            .ok()
            .unwrap();
    }
}
#[test]
fn both_images_bind_their_own_layers_and_retain_exact_mapping_generations() {
    for (name, hidden, layers) in [("0.6b", 1024, 28), ("8b", 4096, 36)] {
        let (header, data) = current(name);
        let directory = header.bind(&data).unwrap();
        let mut owner = Owner::new();
        let envelope = directory.envelope().unwrap();
        let disk = std::fs::metadata(paths::present(paths::native_image(name)))
            .unwrap()
            .len();
        assert_eq!(envelope.bytes, disk);
        assert_ne!(envelope.bytes, data.len() as u64);
        assert_eq!(envelope.key, directory.metadata().key);
        assert_eq!(header.envelope(&data).unwrap(), envelope);
        let weights = owner.map(0x100000000, header.weights().bytes);
        let rotary = owner.map(0x1000000000, header.rotary().bytes);
        let id = weights.object();
        {
            let parts = [
                MappedPart {
                    more: &[],
                    source: header.weights(),
                    mapping: &weights,
                },
                MappedPart {
                    more: &[],
                    source: header.rotary(),
                    mapping: &rotary,
                },
            ];
            let model = qwen3::Model::bind(NativeBinding::new(directory, &parts).unwrap()).unwrap();
            assert_eq!(
                (model.facts().hidden, model.facts().layers),
                (hidden, layers)
            );
            assert_eq!(model.layer(layers - 1).unwrap().qkv.source.columns, hidden);
            assert_ne!(
                model.layer(0).unwrap().qkv.address,
                model.layer(layers - 1).unwrap().qkv.address
            );
            assert!(model.layer(layers).is_err());
            assert_eq!(model.embedding().unwrap().source.rows, model.facts().vocab);
            assert_eq!(owner.memory.free(id), Err(Error::Busy));
            for i in 0..directory.metadata().program_count {
                let p = directory.program(i).unwrap();
                assert_eq!(model.program(p.role).unwrap().offset, p.offset);
            }
        }
        // These owners cannot be moved into unmap while the model's borrow
        // remains live. After both actual MMU fences, the allocation can retire.
        owner.unmap(weights);
        owner.memory.free(id).unwrap();
        let rid = rotary.object();
        owner.unmap(rotary);
        owner.memory.free(rid).unwrap();
        assert_eq!(owner.memory.get(id), Err(Error::Missing));
        assert!(header.bind(&data[..data.len() - 1]).is_err());
    }
}
#[test]
fn a_mixed_large_page_tail_is_valid_but_a_foreign_alias_is_not_a_contiguous_tensor() {
    let (header, data) = current("0.6b");
    let directory = header.bind(&data).unwrap();
    let source = header.weights();
    let split = (source.bytes / 2) & !((2 << 20) - 1);
    let mut owner = Owner::new();
    let a = owner.map(0x100000000, split);
    let b = owner.map(a.virtual_address() + split, source.bytes - split);
    let alias = owner.alias(b.object(), 0x2000000000);
    let rope = owner.map(0x1000000000, header.rotary().bytes);
    let bind = |b: &Mapping| {
        let parts = [
            MappedPart {
                more: &[],
                source: FileRange {
                    bytes: split,
                    ..source
                },
                mapping: &a,
            },
            MappedPart {
                more: &[],
                source: FileRange {
                    offset: source.offset + split,
                    bytes: source.bytes - split,
                },
                mapping: b,
            },
            MappedPart {
                more: &[],
                source: header.rotary(),
                mapping: &rope,
            },
        ];
        NativeBinding::new(directory, &parts).is_ok()
    };
    assert!(bind(&b));
    assert!(!bind(&alias));
    assert!(b.granule_bytes() == 2 << 20); // a 4KiB tail need not be a whole large leaf
}

#[test]
fn opaque_inputs_keep_byte_extents_and_leave_arithmetic_shape_to_the_model() {
    let (header, mut data) = current("0.6b");
    let directory = header.bind(&data).unwrap();
    let original = directory.tensor(0).unwrap();
    let original = (original.offset, original.bytes);
    let at = directory.metadata().tensors as usize;
    // Change only this in-memory directory fixture, never the retained Image.
    data[at + 24..at + 32].fill(0);
    data[at + 32..at + 36].copy_from_slice(&image::RAW_BYTES.to_le_bytes());
    let raw = header.bind(&data).unwrap().tensor(0).unwrap();
    assert_eq!((raw.offset, raw.bytes), original);
    assert_eq!((raw.rows, raw.columns, raw.dtype), (0, 0, image::RAW_BYTES));
    assert!(qwen3::validate(&header.bind(&data).unwrap()).is_err());
    data[at + 24..at + 28].copy_from_slice(&1u32.to_le_bytes());
    assert!(header.bind(&data).is_err());
    data[at + 24..at + 28].fill(0);
    data[at + 32..at + 36].copy_from_slice(&3u32.to_le_bytes());
    assert!(header.bind(&data).is_err());
}

#[test]
fn readonly_inline_raw_bytes_are_owned_by_the_same_bounded_directory() {
    let (old, mut data) = current("0.6b");
    let tensor_at = old.bind(&data).unwrap().metadata().tensors as usize;
    assert!(old.bind(&data).unwrap().tensor_inline(0).unwrap().is_none());
    let payload = [0, 0xff, b'H', b'O', b'S', b'T', 0, 0xfe];
    let inline = data.len() as u32;
    data.extend_from_slice(&payload);
    let total = data.len() as u64;
    data[16..24].copy_from_slice(&total.to_le_bytes());
    data[tensor_at + 4..tensor_at + 8].copy_from_slice(&1u32.to_le_bytes());
    data[tensor_at + 16..tensor_at + 24].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    data[tensor_at + 24..tensor_at + 32].fill(0);
    data[tensor_at + 32..tensor_at + 36].copy_from_slice(&image::RAW_BYTES.to_le_bytes());
    data[tensor_at + 36..tensor_at + 40].copy_from_slice(&inline.to_le_bytes());
    let mut stream = File::open(paths::present(paths::native_image("0.6b"))).unwrap();
    let mut page = [0; 4096];
    stream.read_exact(&mut page).unwrap();
    let locator = page.windows(8).position(|s| s == b"MOSDESC1").unwrap();
    let bytes = (old.directory().offset + total + 4095) & !4095;
    page[16..24].copy_from_slice(&bytes.to_le_bytes());
    page[locator + 16..locator + 24].copy_from_slice(&total.to_le_bytes());
    let header = NativeHeader::parse(&page, bytes).unwrap();
    let d = header.bind(&data).unwrap();
    assert_eq!(d.tensor_inline(0).unwrap().unwrap(), payload);
    let name = d.tensor(0).unwrap().name;
    let span = d.tensor_inline_named(name).unwrap().unwrap();
    assert_eq!(span.as_ptr(), data[inline as usize..].as_ptr());
    assert!(d.tensor_inline(1).unwrap().is_none());
    let mut bad = data.clone();
    bad[tensor_at..tensor_at + 4].copy_from_slice(&(inline + 1).to_le_bytes());
    assert!(
        header.bind(&bad).is_err(),
        "Opaque bytes cannot supply a tensor name"
    );
    let mut bad = data.clone();
    bad[tensor_at + 36..tensor_at + 40].copy_from_slice(&(inline + 1).to_le_bytes());
    assert!(header.bind(&bad).is_err());
    let mut bad = data.clone();
    bad[tensor_at + 32..tensor_at + 36].copy_from_slice(&0u32.to_le_bytes());
    assert!(header.bind(&bad).is_err());
    let mut bad = data.clone();
    bad[tensor_at + 4..tensor_at + 8].copy_from_slice(&2u32.to_le_bytes());
    assert!(header.bind(&bad).is_err());
}
