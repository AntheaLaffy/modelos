// SPDX-License-Identifier: MIT
//! Current immutable Images and real ObjectMemory/PTE mapping ownership.
//! Hardware completion is emulated; no tensor payload or GPU work is read.
#[path = "support/gpu_program.rs"]
mod support;
use modelos_models::qwen;
use image::{MappedPart, NativeBinding};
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
            ),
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
            .finish(&mut self.tables, &mut self.hw)
            .ok()
            .unwrap()
            .release(&mut self.memory);
    }
}
#[test]
fn both_images_bind_their_own_layers_and_retain_exact_mapping_generations() {
    for (name, hidden, layers) in [("0.6b", 1024, 28), ("8b", 4096, 36)] {
        let _lease = paths::image_lease();
        let (bytes, ranges, data, _) = support::current(&paths::present(paths::native_image(name)));
        let mut file = File::open(paths::native_image(name)).unwrap();
        let mut tail = [0; 512];
        file.seek(SeekFrom::End(-512)).unwrap(); file.read_exact(&mut tail).unwrap();
        assert!(image::Directory::directory_range(&tail, bytes - 4096).is_err());
        let directory = image::NativeDirectory::embedded(&data, bytes).unwrap();
        let mut owner = Owner::new();
        let envelope = directory.envelope();
        let disk = std::fs::metadata(paths::present(paths::native_image(name)))
            .unwrap()
            .len();
        assert_eq!(envelope.bytes, disk);
        assert_ne!(envelope.bytes, data.len() as u64);
        assert_eq!(envelope.key, directory.metadata().key);
        let weights = owner.map(0x100000000, ranges[0].bytes);
        let rotary = owner.map(0x1000000000, ranges[1].bytes);
        let id = weights.object();
        {
            let parts = [
                MappedPart {
                    more: &[],
                    source: ranges[0],
                    mapping: &weights,
                },
                MappedPart {
                    more: &[],
                    source: ranges[1],
                    mapping: &rotary,
                },
            ];
            let model = qwen::binding::Model::bind_dense(NativeBinding::new(directory, &parts)).unwrap();
            assert_eq!(
                (model.binding.directory().metadata().hidden, model.binding.directory().metadata().layers),
                (hidden, layers)
            );
            assert_eq!(model.layer(layers - 1).unwrap().qkv.source.columns, hidden);
            assert_ne!(
                model.layer(0).unwrap().qkv.address,
                model.layer(layers - 1).unwrap().qkv.address
            );
            assert!(model.layer(layers).is_err());
            assert_eq!(model.binding.tensor_named(b"model.embed_tokens.weight").unwrap().source.rows, model.binding.directory().metadata().vocab);
            assert_eq!(owner.memory.free(id), Err(Error::Busy));
            for i in 0..directory.metadata().program_count {
                let p = directory.program(i).unwrap();
                assert_eq!(model.binding.directory().program_named(p.role).unwrap().offset, p.offset);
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
        assert!(image::NativeDirectory::embedded(&data[..data.len() - 1], bytes).is_err());
    }
}
#[test]
fn opaque_inputs_keep_byte_extents() {
    let (bytes, ranges, mut data, _) = support::current(&paths::present(paths::native_image("0.6b")));
    let directory = image::NativeDirectory::embedded(&data, bytes).unwrap();
    let original = directory.tensor(0).unwrap();
    let original = (original.offset, original.bytes);
    let at = directory.metadata().tensors as usize;
    // Change only this in-memory directory fixture, never the retained Image.
    data[at + 24..at + 32].fill(0);
    data[at + 32..at + 36].copy_from_slice(&image::RAW_BYTES.to_le_bytes());
    let raw = image::NativeDirectory::embedded(&data, bytes).unwrap().tensor(0).unwrap();
    assert_eq!((raw.offset, raw.bytes), original);
    assert_eq!((raw.rows, raw.columns, raw.dtype), (0, 0, image::RAW_BYTES));
}

#[test]
fn the_directory_refuses_zero_kv_heads_but_accepts_a_tensor_spanning_parts() {
    let (bytes, ranges, mut data, _) = support::current(&paths::present(paths::native_image("0.6b")));
    let at = image::NativeDirectory::embedded(&data, bytes).unwrap().metadata().tensors as usize;
    let weights = ranges[0];
    let mut bad = data.clone();
    bad[52..56].fill(0);
    assert!(image::NativeDirectory::embedded(&bad, bytes).is_err());
    data[at + 8..at + 16].copy_from_slice(&(weights.offset + weights.bytes - 8).to_le_bytes());
    data[at + 16..at + 24].copy_from_slice(&16u64.to_le_bytes());
    assert!(image::NativeDirectory::embedded(&data, bytes).is_ok());
}

#[test]
fn readonly_inline_raw_bytes_are_owned_by_the_same_bounded_directory() {
    let (bytes, _, mut data, _) = support::current(&paths::present(paths::native_image("0.6b")));
    let tensor_at = image::NativeDirectory::embedded(&data, bytes).unwrap().metadata().tensors as usize;
    assert!(image::NativeDirectory::embedded(&data, bytes).unwrap().tensor_inline(0).unwrap().is_none());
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
    let d = image::NativeDirectory::embedded(&data, bytes).unwrap();
    assert_eq!(d.tensor_inline(0).unwrap().unwrap(), payload);
    let name = d.tensor(0).unwrap().name;
    let span = d.tensor_inline_named(name).unwrap().unwrap();
    assert_eq!(span.as_ptr(), data[inline as usize..].as_ptr());
    assert!(d.tensor_inline(1).unwrap().is_none());
    let mut bad = data.clone();
    bad[tensor_at..tensor_at + 4].copy_from_slice(&(inline + 1).to_le_bytes());
    assert!(
        image::NativeDirectory::embedded(&bad, bytes).is_err(),
        "Opaque bytes cannot supply a tensor name"
    );
    let mut bad = data.clone();
    bad[tensor_at + 36..tensor_at + 40].copy_from_slice(&(inline + 1).to_le_bytes());
    assert!(image::NativeDirectory::embedded(&bad, bytes).is_err());
    let mut bad = data.clone();
    bad[tensor_at + 32..tensor_at + 36].copy_from_slice(&0u32.to_le_bytes());
    assert!(image::NativeDirectory::embedded(&bad, bytes).is_err());
    let mut bad = data.clone();
    bad[tensor_at + 4..tensor_at + 8].copy_from_slice(&2u32.to_le_bytes());
    assert!(image::NativeDirectory::embedded(&bad, bytes).is_err());
}
