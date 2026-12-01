// SPDX-License-Identifier: MIT
//! Original FP8 byte banks and owned Mapping extents, without GPU arithmetic.
use modelos_core::gpu::Cubin;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::linear::{Gemv, Quantization};
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
fn matrix() -> modelos_core::gpu::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(recipe::matrix);
    modelos_core::gpu::program::Recipe::parse(&BYTES).unwrap()
}
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[path = "support/capture_views.rs"]
mod views;
struct Fixture {
    rows: u32,
    quant: Quantization,
    gemv: Gemv,
    views: Vec<(u64, u64)>,
    launches: Vec<([u32; 3], [u32; 3], u32, Vec<u8>)>,
}
fn fixture() -> Fixture {
    read_fixture(include_bytes!("fixtures/qwen35-fp8.bin"))
}
fn read_fixture(mut data: &[u8]) -> Fixture {
    assert_eq!(&data[..8], b"MOSFP801");
    data = &data[8..];
    fn word(p: &mut &[u8]) -> u32 {
        let v = u32::from_le_bytes(p[..4].try_into().unwrap());
        *p = &p[4..];
        v
    }
    fn wide(p: &mut &[u8]) -> u64 {
        let v = u64::from_le_bytes(p[..8].try_into().unwrap());
        *p = &p[8..];
        v
    }
    let rows = word(&mut data);
    let quant = Quantization {
        columns: word(&mut data),
        input_stride: word(&mut data),
        block_columns: word(&mut data),
        threads: word(&mut data),
        minimum_bits: word(&mut data),
        maximum_bits: word(&mut data),
    };
    let gemv = Gemv {
        inner: word(&mut data),
        columns: word(&mut data),
        output_tile: word(&mut data),
        threads: word(&mut data),
        shared: word(&mut data),
    };
    let views = (0..6).map(|_| (wide(&mut data), wide(&mut data))).collect();
    let launches = (0..2)
        .map(|_| {
            let grid = core::array::from_fn(|_| word(&mut data));
            let block = core::array::from_fn(|_| word(&mut data));
            let shared = word(&mut data);
            let bytes = word(&mut data) as usize;
            let p = data[..bytes].to_vec();
            data = &data[bytes..];
            (grid, block, shared, p)
        })
        .collect();
    assert!(data.is_empty());
    Fixture {
        rows,
        quant,
        gemv,
        views,
        launches,
    }
}
#[test]
fn original_b1_quant_and_gemv_match_every_parameter_byte_and_launch_dimension() {
    let f = fixture();
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &f.views);
    let v = views::capture_views(&maps, &f.views);
    let calls = [
        f.quant.build(&matrix(), f.rows, v[0], v[1], v[2]).unwrap(),
        f.gemv.build(&matrix(), v[1], v[3], v[4], v[5]).unwrap(),
    ];
    for (call, (grid, block, shared, data)) in calls.iter().zip(&f.launches) {
        assert_eq!(
            (&call.grid, &call.block, call.shared),
            (grid, block, *shared)
        );
        assert_eq!(call.parameters(), data);
    }
}
#[test]
fn b16_quantization_uses_source_stride_for_both_input_and_output_extents() {
    let mut f = fixture();
    f.quant.input_stride = f.quant.columns + 16;
    let n = (15 * f.quant.input_stride as u64) + f.quant.columns as u64;
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, 4 << 20);
    let input = MappedRange::new(&map, 0, n * 2).unwrap();
    let out = MappedRange::new(&map, 1 << 20, n).unwrap();
    let scale = MappedRange::new(&map, 2 << 20, 4).unwrap();
    let call = f.quant.build(&matrix(), 16, input, out, scale).unwrap();
    assert_eq!(call.grid, [16, 1, 1]);

}
#[test]
#[ignore = "set MODELOS_FP8_CAPTURE to original capture directory; run with --include-ignored"]
fn original_cubins_admit_both_source_parameter_layouts() {
    let root = std::path::PathBuf::from(
        std::env::var_os("MODELOS_FP8_CAPTURE").expect("original capture directory"),
    );
    let f = fixture();
    for (line, (_, _, _, data)) in include_str!("fixtures/qwen35-fp8-modules.txt")
        .lines()
        .zip(&f.launches)
    {
        let (file, name) = line.split_once('\t').unwrap();
        let bytes = std::fs::read(root.join(file)).unwrap();
        let kernel = Cubin::parse(&bytes).unwrap().kernel(name).unwrap();
        assert_eq!(kernel.parameter_bytes as usize, data.len());
        assert_eq!(
            kernel.parameters().map(|p| p.unwrap()).count(),
            if name == "_static_quant_fp8" { 9 } else { 4 }
        );
    }
}

#[test]
#[ignore = "set MODELOS_FP8_BINDINGS to the original complete FP8 bank; run with --include-ignored"]
fn every_original_b1_fp8_projection_reconstructs_its_argument_banks() {
    let bytes = std::fs::read(
        std::env::var_os("MODELOS_FP8_BINDINGS").expect("original complete FP8 bank"),
    )
    .unwrap();
    assert_eq!(&bytes[..8], b"MOSFP8B1");
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let mut raw = &bytes[12..];
    assert!(count > 0);
    for _ in 0..count {
        let size = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
        let f = read_fixture(&raw[4..4 + size]);
        raw = &raw[4 + size..];
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &f.views);
        let v = views::capture_views(&maps, &f.views);
        let calls = [
            f.quant.build(&matrix(), f.rows, v[0], v[1], v[2]).unwrap(),
            f.gemv.build(&matrix(), v[1], v[3], v[4], v[5]).unwrap(),
        ];
        for (call, (grid, block, shared, reference)) in calls.iter().zip(&f.launches) {
            assert_eq!(
                (&call.grid, &call.block, call.shared),
                (grid, block, *shared)
            );
            assert_eq!(call.parameters(), reference);
        }
    }
    assert!(raw.is_empty());
}

/// The published 27B Image carries the compiler's record byte for byte, and
/// the original B1 frames built from the Image's own record match the capture.
#[test]
fn the_published_27b_image_recipe_is_the_compilers_record_and_reproduces_the_capture() {
    let (page, directory, _) = hybrid_input::published_input();
    let header = modelos_core::image::NativeHeader::parse(
        &page,
        u64::from_le_bytes(page[16..24].try_into().unwrap()),
    )
    .unwrap();
    let carried = header
        .bind(&directory)
        .unwrap()
        .tensor_inline_named(b"modelos.recipe")
        .unwrap()
        .expect("the Image carries modelos.recipe");
    assert!(carried == &recipe::matrix()[..], "the Image's recipe differs from the compiler's record");
    let image = modelos_core::gpu::program::Recipe::parse(carried).unwrap();
    let f = fixture();
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &f.views);
    let v = views::capture_views(&maps, &f.views);
    let calls = [
        f.quant.build(&image, f.rows, v[0], v[1], v[2]).unwrap(),
        f.gemv.build(&image, v[1], v[3], v[4], v[5]).unwrap(),
    ];
    for (call, (grid, block, shared, data)) in calls.iter().zip(&f.launches) {
        assert_eq!((&call.grid, &call.block, call.shared), (grid, block, *shared));
        assert_eq!(call.parameters(), data);
    }
}
