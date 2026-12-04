// SPDX-License-Identifier: MIT
//! A native model published as a graph Image: the directory parses, the one
//! factory binds the model from the Live part before any bank is mapped, and
//! the layout queries the owner makes at that point answer.
use modelos_core::{image::{Directory, NativeBinding}, model::Factory};
use std::{io::{Read, Seek, SeekFrom}, path::PathBuf};

#[path = "support/paths.rs"]
mod paths;

#[test]
fn a_native_model_binds_from_a_graph_directory_before_its_banks_are_mapped() {
    // The context is built by value before it moves into its charged frame.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(bind)
        .unwrap()
        .join()
        .unwrap();
}

fn bind() {
    let path = std::env::var_os("MODELOS_GRAPH_NATIVE_IMAGE")
        .map_or_else(|| paths::native_image("0.6b"), PathBuf::from);
    if !path.exists() { return; }
    let _lease = paths::image_lease();
    let mut file = std::fs::File::open(path).unwrap();
    let total = file.metadata().unwrap().len();
    file.seek(SeekFrom::End(-512)).unwrap();
    let mut tail = [0; 512];
    file.read_exact(&mut tail).unwrap();
    let range = Directory::directory_range(&tail, total).unwrap();
    file.seek(SeekFrom::Start(range.offset)).unwrap();
    let mut metadata = vec![0; range.bytes as usize];
    file.read_exact(&mut metadata).unwrap();
    let directory = Directory::from_suffix(&metadata, total).unwrap();
    let retained = directory.retained_range().unwrap();
    assert!(retained.bytes < 200 << 20, "no weight or rotary mirror in metadata");
    assert!(retained.offset > directory.tensors.extent(1).unwrap().offset);
    file.seek(SeekFrom::Start(retained.offset)).unwrap();
    let mut bytes = vec![0; retained.bytes as usize];
    file.read_exact(&mut bytes).unwrap();
    let directory = Directory::from_suffix(&bytes, total).unwrap();
    assert_eq!(directory.initializer_bytes(), total);
    assert!(directory.data(directory.tensors.extent(0).unwrap().offset, 1).is_err());
    let payload = directory.program_payload();
    println!("initializer_bytes={total} directory_bytes={} retained_bytes={} retained_offset={}",
        range.bytes, retained.bytes, retained.offset);
    let native = directory.native.expect("native directory in the Live part");
    let factory = &modelos_models::activation::FACTORY;
    let layout = factory.native_layout(&native).unwrap();
    let storage = unsafe { std::alloc::alloc_zeroed(layout) };
    let model = unsafe {
        factory
            .bind_native(NativeBinding::new(native, &[]), std::slice::from_raw_parts_mut(storage, layout.size()))
            .unwrap()
    };
    assert_eq!(model.facts().key, directory.description().key);
    let listed = native.programs();
    assert_eq!(native.programs().count(), native.metadata().program_count as usize);
    assert!(model.kernel_bindings().is_empty());
    for (index, got) in listed.enumerate() {
        assert_eq!(got, native.program(index as u32));
        let module = payload.module(got);
        assert_eq!(&module[..4], b"\x7fELF");
        modelos_core::gpu::Cubin::parse(module).unwrap();
    }
    assert!(model.state_layout().is_ok());
}
