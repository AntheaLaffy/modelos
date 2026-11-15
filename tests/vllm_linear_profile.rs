use modelos_core::models::qwen3::native as native;
#[path="support/native_dimensions.rs"]
mod dimensions;
// SPDX-License-Identifier: MIT
use native::{
    vllm_linear::{Entry, Linear, Stage},
    Error,
};
fn linear(stage: Stage, rows: u32) -> Linear {
    Linear {dimensions:dimensions::original(),
        stage,
        rows,
        input: 0x100000000,
        weight: 0x200000000,
        output: 0x300000000,
    }
}
#[test]
fn observed_entry_and_geometry_for_fresh_shapes() {
    use Entry::*;
    use Stage::*;
    // Independent original launch witnesses; no geometry derived from builder.
    for (stage, rows, entry, grid, block, shared) in [
        (Qkv, 1, Gemv128, [1536, 1, 1], [32, 4, 1], 528),
        (Output, 1, Gemv64, [1024, 1, 1], [16, 4, 1], 272),
        (GateUp, 1, Gemv128, [6144, 1, 1], [32, 4, 1], 528),
        (Down, 1, Gemv128, [1024, 1, 1], [32, 4, 1], 528),
        (Head, 1, Gemv64, [37984, 1, 1], [16, 4, 1], 272),
        (Qkv, 16, Wmma16, [8, 48, 1], [32, 1, 1], 16896),
        (Output, 16, Wmma16, [8, 32, 1], [32, 1, 1], 16896),
        (GateUp, 16, Wmma16, [8, 192, 1], [32, 1, 1], 16896),
        (Down, 16, Wmma16, [8, 32, 1], [32, 1, 1], 16896),
        (Qkv, 2048, TensorQkv, [64, 12, 1], [128, 1, 1], 81920),
        (Output, 2048, TensorOther, [256, 4, 1], [128, 1, 1], 73728),
        (GateUp, 2048, TensorOther, [256, 24, 1], [128, 1, 1], 73728),
        (Down, 2048, TensorOther, [256, 4, 1], [128, 1, 1], 73728),
    ] {
        let p = linear(stage, rows).build().unwrap();
        assert_eq!(
            (p.entry, p.grid, p.block, p.dynamic_shared),
            (entry, grid, block, shared)
        );
        let (iat, wat, oat) = match entry {
            Gemv64 | Gemv128 => (16, 0, 32),
            Wmma16 => (280, 288, 304),
            _ => (344, 352, 368),
        };
        // Remap all live bindings; no captured pointer/scalar can leak in.
        let mut fresh = linear(stage, rows);
        fresh.input += 0x4000;
        fresh.weight += 0x8000;
        fresh.output += 0xc000;
        let q = fresh.build().unwrap();
        for (at, value) in [(iat, fresh.input), (wat, fresh.weight), (oat, fresh.output)] {
            assert_eq!(&q.parameters()[at..at + 8], value.to_le_bytes());
        }
    }
}
#[test]
fn unsupported_shapes_and_invalid_full_spans_fail_before_emission() {
    for rows in [0, 2049, u32::MAX] {
        assert!(matches!(
            linear(Stage::Qkv, rows).build(),
            Err(Error::Unsupported)
        ));
    }
    for rows in [2, 8, 15, 17, 43, 128, 2047] {
        assert_eq!(linear(Stage::Qkv,rows).build().unwrap().entry,Entry::TensorOther);
    }
    for rows in [2, 43, 128, 2048] {
        assert!(matches!(
            linear(Stage::Head, rows).build(),
            Err(Error::Unsupported)
        ));
    }
    for field in 0..3 {
        for invalid in [0, 0x100000001] {
            let mut x = linear(Stage::Qkv, 1);
            match field {
                0 => x.input = invalid,
                1 => x.weight = invalid,
                _ => x.output = invalid,
            };
            assert!(matches!(x.build(), Err(Error::Invalid)));
        }
        let mut x = linear(Stage::Qkv, 1);
        match field {
            0 => x.input = (1 << 57) - 16,
            1 => x.weight = (1 << 57) - 16,
            _ => x.output = (1 << 57) - 16,
        };
        assert!(matches!(x.build(), Err(Error::Bounds)));
    }
}

#[test]
fn image_dimensions_drive_the_original_argument_fields_and_overflow_rejects() {
    let mut input=linear(Stage::Qkv,1);
    input.dimensions=native::vllm_linear::Dimensions{
        hidden:1024,query:2048,kv:1024,intermediate:3072,vocabulary:151936};
    let launch=input.build().unwrap();
    assert_eq!((launch.grid,launch.block),([1024,1,1],[32,4,1]));
    let p=launch.parameters();
    assert_eq!(u32::from_le_bytes(p[68..72].try_into().unwrap()),4096);
    assert_eq!(u32::from_le_bytes(p[72..76].try_into().unwrap()),1024);
    input.dimensions.kv=u32::MAX;
    assert!(matches!(input.build(),Err(Error::Bounds)));
}
