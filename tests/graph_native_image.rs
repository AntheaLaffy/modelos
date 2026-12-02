// SPDX-License-Identifier: MIT
//! A native model published as a graph Image: the directory parses, the one
//! factory binds the model from the Live part before any bank is mapped, and
//! the layout queries the owner makes at that point answer.
use modelos_core::{image::Directory, model::Factory};
use std::{io::{Read, Seek, SeekFrom}, path::PathBuf};

fn staged() -> Option<PathBuf> {
    let path = std::env::var_os("MODELOS_GRAPH_NATIVE_IMAGE")
        .map_or_else(|| "/local-nvme/staging/qwen3-0.6b/image.bin".into(), PathBuf::from);
    path.exists().then_some(path)
}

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
    let Some(path) = staged() else { return };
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
    let payload = directory.program_payload().unwrap();
    println!("initializer_bytes={total} directory_bytes={} retained_bytes={} retained_offset={}",
        range.bytes, retained.bytes, retained.offset);
    let native = directory.native().unwrap().expect("native directory in the Live part");
    let factory = &modelos_models::activation::FACTORY;
    let layout = factory.graph_layout(&directory).unwrap();
    let storage = unsafe { std::alloc::alloc_zeroed(layout) };
    let model = unsafe {
        factory
            .bind_graph(&directory, std::slice::from_raw_parts_mut(storage, layout.size()))
            .unwrap()
    };
    assert_eq!(model.facts().key, directory.description().key);
    let count = model.kernel_bindings(None).unwrap();
    assert_eq!(count, native.metadata().program_count as usize);
    let mut listed = vec![
        modelos_core::image::Program {
            role: b"",
            entry: b"",
            offset: 0,
            bytes: 0,
            max_sequences: 0,
            dynamic_shared: 0,
            function_only: false,
            origin: None,
        };
        count
    ];
    assert_eq!(model.kernel_bindings(Some(&mut listed)).unwrap(), count);
    for (got, want) in listed.iter().zip(native.programs()) {
        assert_eq!(*got, want.unwrap());
        let module = payload.module(*got).unwrap();
        assert_eq!(&module[..4], b"\x7fELF");
        modelos_core::gpu::Cubin::parse(module).unwrap();
    }
    assert!(model.state_layout().is_ok());
}
