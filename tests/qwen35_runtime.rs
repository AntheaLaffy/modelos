// SPDX-License-Identifier: MIT
//! Actual Image-selected Factory routing; no device execution evidence.
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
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
    let h = source_input::InputHeader::parse(&header, total).unwrap();
    let directory = h.bind(&raw).unwrap();
    let layout = FACTORY.native_layout(&directory).expect("composition native_layout");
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
        unsafe { FACTORY.bind_native(NativeBinding::new(directory, &parts), storage) }
            .unwrap_or_else(|error| panic!("composition bind_native: {error:?}"));
    let f = model.facts();
    let expected = directory.metadata();
    assert_eq!(
        (f.key, f.hidden, f.layers, f.vocab, f.batch, f.rows),
        (expected.key, expected.hidden, expected.layers, expected.vocab, expected.batch, expected.rows)
    );
    let schema = modelos_models::qwen3_5::image::Schema::parse(
        directory
            .tensor_inline_named(b"modelos.qwen3_5")
            .unwrap()
            .unwrap(),
        directory,
    )
    .unwrap();
    let tokens = f.sequence.min(f.rows);
    let expected_state =
        modelos_models::qwen3_5::state::Layout::for_tokens(&schema, tokens).unwrap();
    let state = model.state_layout().unwrap();
    assert_eq!(state.kv_bytes, expected_state.bytes());
    let shape = modelos_models::qwen::arch::HYBRID_DECODE_CLASS;
    let kv = modelos_core::memory::state::layout::KvLayout::over(model, state).unwrap();
    let tail = kv.tail().expect("hybrid attention and MTP demand planes");
    assert_eq!(tail.planes(), 2 * (expected_state.layer_counts()[1] as u64 + 1));
    assert_eq!(tail.head(0).0, 0);
    assert!(tail.head(0).1 > state.kv_prefix);
    assert_eq!(tail.touch(state.kv_prefix - 1), None);
    assert!(kv.backing().unwrap() < kv.va_bytes().unwrap());
    assert!(tail.extents() <= modelos_core::platform::objects::OBJECTS as u64);
    println!("hybrid_prefix={} heads={} va={} planes={} extents={}", state.kv_prefix, tail.head_bytes(), kv.va_bytes().unwrap(), tail.planes(), tail.extents());
    let preparation = model.preparation_layout(shape, state, 4096).unwrap();
    assert!(preparation.is_some());
    if let Some(layout) = preparation {
        assert_eq!(layout.worker_copy_max, 0);
    }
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
    let lease = paths::image_lease();
    let mut header = [0; 4096];
    file.read_exact(&mut header).unwrap();
    let h =
        source_input::InputHeader::parse(&header, file.metadata().unwrap().len()).unwrap();
    let extent = h.directory();
    let mut raw = vec![0; extent.bytes as usize];
    file.seek(SeekFrom::Start(extent.offset)).unwrap();
    file.read_exact(&mut raw).unwrap();
    drop(lease);
    let directory = h.bind(&raw).unwrap();
    assert!(
        directory.tensor_inline_named(b"modelos.qwen3_5").is_err(),
        "the absent optional schema is a lookup error"
    );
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
        unsafe { factory.bind_native(NativeBinding::new(directory, &parts), storage) }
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
