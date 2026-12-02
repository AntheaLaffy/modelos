// SPDX-License-Identifier: MIT
//! A native model published as a graph Image: the directory parses, the one
//! factory binds the model from the Live part before any bank is mapped, and
//! the layout queries the owner makes at that point answer.
use modelos_core::{image::Directory, model::Factory};
use std::path::PathBuf;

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
    let bytes = std::fs::read(path).unwrap();
    let directory = Directory::parse(&bytes).unwrap();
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
    }
    assert!(model.state_layout().is_ok());
}
