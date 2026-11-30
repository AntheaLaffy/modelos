// SPDX-License-Identifier: MIT
//! Actual Image-selected Factory routing; no device execution evidence.
use modelos_core::{
    image::{MappedPart, NativeBinding},
    model::Factory as _,
};
use modelos_models::activation::FACTORY;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;

#[test]
#[ignore = "actual sole 27B Image; composition factory routing, CPU metadata/MMU fixture only"]
fn composition_factory_binds_the_actual_hybrid_image_contract() {
    let (header, raw, _) = hybrid_input::input();
    let total = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let h = modelos_core::image::NativeHeader::parse(&header, total).unwrap();
    let directory = h.bind(&raw).unwrap();
    let layout = FACTORY
        .native_layout(&directory)
        .unwrap_or_else(|error| panic!("composition native_layout: {error:?}"));
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000, h.weights().bytes);
    let rotary = owner.map(0x1000000000, h.rotary().bytes);
    let parts = [
        MappedPart {
            more: &[],
            source: h.weights(),
            mapping: &weights,
        },
        MappedPart {
            more: &[],
            source: h.rotary(),
            mapping: &rotary,
        },
    ];
    let pointer = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!pointer.is_null());
    let storage = unsafe { std::slice::from_raw_parts_mut(pointer, layout.size()) };
    let model =
        unsafe { FACTORY.bind_native(NativeBinding::new(directory, &parts).unwrap(), storage) }
            .unwrap_or_else(|error| panic!("composition bind_native: {error:?}"));
    let f = model.facts();
    let expected = directory.metadata();
    assert_eq!(
        (f.key, f.hidden, f.layers, f.vocab, f.batch, f.rows),
        (
            expected.key,
            expected.hidden,
            expected.layers,
            expected.vocab,
            expected.batch,
            expected.rows
        )
    );
    let schema = modelos_models::qwen3_5::image::Schema::parse(
        directory
            .tensor_inline_named(b"modelos.qwen3_5")
            .unwrap()
            .unwrap(),
        directory,
    )
    .unwrap();
    let tokens = if schema.mtp().unwrap().is_some() {
        f.sequence.min(f.rows)
    } else {
        f.kv_slots - 1
    };
    let expected_state =
        modelos_models::qwen3_5::state::Layout::for_tokens(&schema, tokens).unwrap();
    let state = model.state_layout().unwrap();
    assert_eq!(state.kv_bytes, expected_state.bytes());
    let shape = modelos_models::qwen3_5::arch::HYBRID_DECODE_CLASS;
    let preparation = model
        .preparation_layout_before_code(shape, state, 4096, 1)
        .unwrap();
    assert!(preparation.is_some());
    if let Some(layout) = preparation {
        assert_eq!(
            layout.worker_copy_max,
            if expected_state.has_mtp() {
                2 * expected_state.layer_counts()[0] as usize + 2
            } else {
                0
            }
        );
        layout.validate_worker_copy().unwrap();
    }
    let graph = model
        .execution_graph(shape)
        .expect("the shared binding exposes the fixed hybrid decode graph");
    assert_eq!(graph.shape().passes[0].rows, 16);
    assert!(model
        .execution_graph(modelos_core::model::graph::ShapeClassId(u32::MAX))
        .is_err());
    unsafe { model.retire() };
    owner.retire(weights);
    owner.retire(rotary);
    unsafe { std::alloc::dealloc(pointer, layout) };
}

#[test]
fn composition_factory_admits_qwen3_without_the_hybrid_tensor() {
    use std::io::{Read, Seek, SeekFrom};
    // Read only the existing Image directory; tensor payload and GPU execution
    // are outside this routing regression.
    let path = paths::present(paths::native_image("0.6b"));
    let mut file = std::fs::File::open(path).unwrap();
    let mut header = [0; 4096];
    file.read_exact(&mut header).unwrap();
    let h =
        modelos_core::image::NativeHeader::parse(&header, file.metadata().unwrap().len()).unwrap();
    let extent = h.directory();
    let mut raw = vec![0; extent.bytes as usize];
    file.seek(SeekFrom::Start(extent.offset)).unwrap();
    file.read_exact(&mut raw).unwrap();
    let directory = h.bind(&raw).unwrap();
    assert!(
        directory.tensor_inline_named(b"modelos.qwen3_5").is_err(),
        "the absent optional schema is a lookup error"
    );
    modelos_models::qwen3::validate(&directory).unwrap();
    let factory = &modelos_models::activation::FACTORY;
    let layout = factory
        .native_layout(&directory)
        .expect("Qwen3 remains routable without the hybrid schema");
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000, h.weights().bytes);
    let rotary = owner.map(0x1000000000, h.rotary().bytes);
    let parts = [
        MappedPart {
            more: &[],
            source: h.weights(),
            mapping: &weights,
        },
        MappedPart {
            more: &[],
            source: h.rotary(),
            mapping: &rotary,
        },
    ];
    let pointer = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!pointer.is_null());
    let storage = unsafe { std::slice::from_raw_parts_mut(pointer, layout.size()) };
    let model =
        unsafe { factory.bind_native(NativeBinding::new(directory, &parts).unwrap(), storage) }
            .expect("the same optional-schema routing applies during binding");
    assert_eq!(
        (
            model.facts().key,
            model.facts().hidden,
            model.facts().layers
        ),
        (directory.metadata().key, 1024, 28)
    );
    unsafe { model.retire() };
    owner.retire(weights);
    owner.retire(rotary);
    unsafe { std::alloc::dealloc(pointer, layout) };
}
