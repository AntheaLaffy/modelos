// SPDX-License-Identifier: MIT
//! Original FP8 matrix/quantizer arguments and reset data flow, without GPU math.
use modelos_core::gpu::Error;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::{
    fp8_matrix::{Operands, Template},
    linear::Quantization,
};
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
fn matrix() -> modelos_core::gpu::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(recipe::matrix);
    modelos_core::gpu::program::Recipe::parse(&BYTES).unwrap()
}
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
struct Fixture {
    frame: Vec<u8>,
    rows: u32,
    quant: Quantization,
    views: Vec<(u64, u64)>,
    qgrid: [u32; 3],
    qblock: [u32; 3],
    qshared: u32,
    qreference: Vec<u8>,
    reference: Vec<u8>,
}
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
fn bank() -> Vec<Fixture> {
    let data = std::fs::read(
        std::env::var_os("MODELOS_FP8_MATRIX_BINDINGS").expect("original FP8 matrix bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSF8B01");
    let mut p = &data[8..];
    let count = word(&mut p);
    let f = (0..count)
        .map(|_| {
            let n = word(&mut p) as usize;
            let frame = p[..n].to_vec();
            p = &p[n..];
            let rows = word(&mut p);
            let quant = Quantization {
                columns: word(&mut p),
                input_stride: word(&mut p),
                block_columns: word(&mut p),
                threads: word(&mut p),
                minimum_bits: word(&mut p),
                maximum_bits: word(&mut p),
            };
            let views = (0..8).map(|_| (wide(&mut p), wide(&mut p))).collect();
            let qgrid = core::array::from_fn(|_| word(&mut p));
            let qblock = core::array::from_fn(|_| word(&mut p));
            let qshared = word(&mut p);
            let qreference = p[..56].to_vec();
            let reference = p[56..56 + 736].to_vec();
            p = &p[56 + 736..];
            Fixture {
                frame,
                rows,
                quant,
                views,
                qgrid,
                qblock,
                qshared,
                qreference,
                reference,
            }
        })
        .collect();
    assert!(p.is_empty());
    f
}
fn operands<'a>(v: &[MappedRange<'a>]) -> Operands<'a> {
    Operands {
        input: v[0],
        weight: v[1],
        output: v[2],
        input_scale: v[3],
        weight_scale: v[4],
        workspace: v[5],
        zeros: v[6],
    }
}
fn u32_at(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn u64_at(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
#[test]
#[ignore = "set MODELOS_FP8_MATRIX_BINDINGS to original source bank; run with --include-ignored"]
fn every_original_matrix_and_quantizer_matches_normalized_bytes_and_launches() {
    let f = bank();
    assert!(!f.is_empty());
    let mut bytes = 0;
    let mut resets = 0;
    for f in &f {
        let template = Template::parse(&f.frame).unwrap();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &f.views);
        let v = views::capture_views(&maps, &f.views);
        let c = template.bind(operands(&v)).unwrap();
        let q = f.quant.build(&matrix(), f.rows, v[7], v[0], v[3]).unwrap();
        assert_eq!(c.invocation.parameters(), f.reference);
        assert_eq!(q.parameters(), f.qreference);
        assert_eq!((q.grid, q.block, q.shared), (f.qgrid, f.qblock, f.qshared));
        let triple = |at| core::array::from_fn(|i| u32_at(&f.frame, at + 4 * i));
        assert_eq!(
            (c.invocation.grid, c.invocation.block, c.invocation.shared),
            (triple(44), triple(56), u32_at(&f.frame, 68))
        );
        assert_eq!(c.reset.source, v[6].address());
        assert_eq!(c.reset.destination, v[5].address() + u64_at(&f.frame, 84));
        assert_eq!(c.reset.bytes, u32_at(&f.frame, 72));
        assert_eq!(template.shape().rows, f.rows);
        bytes += q.parameters().len() + c.invocation.parameters().len();
        resets += c.reset.bytes;
    }
    println!(
        "original FP8 matrices={} argument_bytes={bytes} reset_bytes={resets} differences=0",
        f.len()
    );
}
#[test]
#[ignore = "set MODELOS_FP8_MATRIX_BINDINGS to original source bank; run with --include-ignored"]
fn relocated_buffers_change_only_nine_known_sites_and_reset_extent() {
    for f in bank() {
        let template = Template::parse(&f.frame).unwrap();
        let relocated: Vec<_> = f
            .views
            .iter()
            .enumerate()
            .map(|(i, &(_, n))| (0x400000000 + i as u64 * (1 << 30), n))
            .collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &relocated);
        let v = views::capture_views(&maps, &relocated);
        let c = template.bind(operands(&v)).unwrap();
        let mut expected = f.reference.clone();
        for i in 0..9 {
            let at = 92 + i * 24;
            let role = u32_at(&f.frame, at) as usize;
            let site = u32_at(&f.frame, at + 4) as usize;
            let offset = u64_at(&f.frame, at + 16);
            expected[site..site + 8].copy_from_slice(&(v[role].address() + offset).to_le_bytes());
        }
        assert_eq!(c.invocation.parameters(), expected);
        assert_eq!(c.reset.destination, v[5].address() + u64_at(&f.frame, 84));
        // Emulate the native zero-source copy over a guarded slice. Only the
        // original memset footprint changes; surrounding bytes stay live.
        let n = c.reset.bytes as usize;
        let mut arena = vec![0x5a; n + 32];
        let zeros = vec![0; n];
        arena[16..16 + n].copy_from_slice(&zeros);
        assert_eq!(&arena[..16], &[0x5a; 16]);
        assert!(arena[16..16 + n].iter().all(|&v| v == 0));
        assert_eq!(&arena[16 + n..], &[0x5a; 16]);
        for role in [0, 1, 2, 3, 4, 5, 6] {
            let mut short = views::capture_views(&maps, &relocated);
            short[role] =
                MappedRange::new(short[role].mapping(), 0, short[role].bytes() - 1).unwrap();
            assert!(
                matches!(template.bind(operands(&short)), Err(Error::Bounds)),
                "role {role}"
            );
        }
    }
}
#[test]
#[ignore = "set MODELOS_FP8_MATRIX_BINDINGS to original source bank; run with --include-ignored"]
fn malformed_shape_pointer_patch_or_reset_cannot_escape_the_declared_objects() {
    let f = bank().remove(0);
    for end in [0, 8, 92, 308, f.frame.len() - 1] {
        assert!(Template::parse(&f.frame[..end]).is_err());
    }
    let mut bad = f.frame.clone();
    bad[84..92].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(Template::parse(&bad).is_err());
    let mut bad = f.frame.clone();
    bad[32..36].copy_from_slice(&0u32.to_le_bytes());
    assert!(Template::parse(&bad).is_err());
    let mut bad = f.frame.clone();
    bad[92 + 16..92 + 24].copy_from_slice(&1u64.to_le_bytes());
    assert!(Template::parse(&bad).is_err());
    let mut bad = f.frame.clone();
    bad[308] = 1;
    assert!(Template::parse(&bad).is_err());
}
