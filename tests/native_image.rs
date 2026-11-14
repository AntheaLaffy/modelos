// SPDX-License-Identifier: MIT
//! Cross-module admission against the current immutable model disks. Only
//! their header/directory are read; GPU mappings below are CPU fixture values.
#[path = "../os/mem/identity.rs"] mod memory;
#[path = "../os/dev/gpu/mapping.rs"] pub mod mapping;
mod gpu { pub mod device { pub use crate::mapping; } }
#[path = "../os/image/mod.rs"] mod image;
#[path = "../models/qwen3/mod.rs"] mod qwen3;
use std::{fs::File, io::{Read, Seek, SeekFrom}};
use image::{NativeHeader, NativeBinding, MappedPart, FileRange};
use mapping::MappingView;
use memory::ObjectId;
fn current(model: &str) -> (NativeHeader, Vec<u8>) {
    let path = format!("/workspaces/modelos/assets/qwen3-{model}-native-image-runtime-v3-r1/image.bin");
    let mut f = File::open(path).unwrap();
    let size = f.metadata().unwrap().len();
    let mut page = [0; 4096]; f.read_exact(&mut page).unwrap();
    assert!(NativeHeader::parse(&page, size - 4096).is_err());
    let header = NativeHeader::parse(&page, size).unwrap();
    let span = header.directory();
    let mut data = vec![0; span.bytes as usize];
    f.seek(SeekFrom::Start(span.offset)).unwrap(); f.read_exact(&mut data).unwrap();
    (header, data)
}
fn map(slot: u32, va: u64, bytes: u64) -> MappingView {
    MappingView {object:ObjectId {namespace:9, slot, generation:1},
        va, bytes:(bytes+4095)&!4095, granule:4096, ticket:u64::from(slot)+1}
}
#[test]
fn both_current_images_bind_dynamic_layers_and_original_programs() {
    for (name, hidden, layers) in [("0.6b", 1024, 28), ("8b", 4096, 36)] {
        let (header, data) = current(name);
        let directory = header.bind(&data).unwrap();
        assert_eq!((directory.metadata().hidden, directory.metadata().layers), (hidden, layers));
        let weights = map(0, 0x100000000, header.weights().bytes);
        let rotary = map(1, 0x1000000000, header.rotary().bytes);
        let parts = [MappedPart {source:header.weights(), mapping:&weights},
            MappedPart {source:header.rotary(), mapping:&rotary}];
        let model = qwen3::Model::bind(NativeBinding::new(directory, &parts).unwrap()).unwrap();
        let first = model.layer(0).unwrap(); let last = model.layer(layers-1).unwrap();
        assert_ne!(first.qkv.address, last.qkv.address);
        assert_eq!(last.qkv.source.columns, hidden);
        assert!(model.layer(layers).is_err());
        assert_eq!(model.embedding().unwrap().source.rows, model.facts().vocab);
        for i in 0..directory.metadata().program_count {
            let p = directory.program(i).unwrap();
            assert!(!p.entry.is_empty());
            assert_eq!(model.program(p.role).unwrap().offset, p.offset);
        }
        let plan = image::ActivationPlan::new(header);
        assert_eq!(plan.loads()[0].source, header.weights());
        assert!(header.bind(&data[..data.len()-1]).is_err());
    }
}
#[test]
fn partitioned_weights_require_complete_contiguous_va_and_retained_mapping() {
    let (header, data) = current("0.6b"); let directory = header.bind(&data).unwrap();
    let source = header.weights();
    let split = (source.bytes / 2) & !4095;
    let a = map(0, 0x100000000, split);
    let mut b = map(1, a.va+split, source.bytes-split);
    let rope = map(2, 0x1000000000, header.rotary().bytes);
    let bind = |b: &MappingView| {
        let parts = [MappedPart {source:FileRange {bytes:split, ..source}, mapping:&a},
            MappedPart {source:FileRange {offset:source.offset+split, bytes:source.bytes-split}, mapping:b},
            MappedPart {source:header.rotary(), mapping:&rope}];
        NativeBinding::new(directory, &parts).is_ok()
    };
    assert!(bind(&b));
    // Move the second physical part to a non-contiguous GPU alias. A tensor
    // crossing the split must fail; nothing may guess a canonical bank0 VA.
    b.va += 4096; assert!(!bind(&b)); b.va -= 4096;
    b.object.generation=0; assert!(!bind(&b)); b.object.generation=1;
    b.ticket=0; assert!(!bind(&b));
}

fn main() {
    fn decode() -> Result<(), Box<dyn std::error::Error>> {
        let mut args=std::env::args().skip(1);
        let path=args.next().ok_or("missing Image")?;
        let mut f=File::open(path)?; let size=f.metadata()?.len();
        let mut page=[0;4096]; f.read_exact(&mut page)?;
        let header=NativeHeader::parse(&page,size).map_err(|_| "invalid header")?;
        let span=header.directory(); let mut data=vec![0;span.bytes as usize];
        f.seek(SeekFrom::Start(span.offset))?; f.read_exact(&mut data)?;
        let directory=header.bind(&data).map_err(|_| "invalid directory")?;
        if args.next().as_deref()==Some("--qwen") { qwen3::validate(&directory).map_err(|_| "invalid Qwen tensors")?; }
        let h=directory.metadata();
        println!("{} {} {} {} {}",h.family,h.layers,h.hidden,h.batch,h.tensor_count);
        Ok(())
    }
    if let Err(e)=decode() { eprintln!("{e}"); std::process::exit(2); }
}
