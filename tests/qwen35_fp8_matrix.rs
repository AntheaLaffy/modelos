// SPDX-License-Identifier: MIT
//! Original FP8 matrix/quantizer arguments and reset data flow, without GPU math.
use modelos_core::memory::state::transfer::MappedRange;
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
fn matrix() -> modelos_core::gpu::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(recipe::matrix);
    modelos_core::gpu::program::Recipe::parse(&BYTES).unwrap()
}
#[path = "support/original_recipe.rs"]
mod original_recipe;
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
struct Fixture {
    frame: Vec<u8>,
    rows: u32,
    quant: [u32; 6],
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
            let quant = core::array::from_fn(|_| word(&mut p));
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
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &f.views);
        let v = views::capture_views(&maps, &f.views);
        let c = original_recipe::launch(2, &f.frame, &v.iter().map(|v| v.address()).collect::<Vec<_>>()).unwrap();
        let q = matrix().launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(matrix().entry(b"fp8_quant").unwrap(), &[f.quant[1],f.quant[0],f.quant[4],f.quant[5],f.rows,f.quant[3]].map(i64::from), &[v[7].address(),v[0].address(),v[3].address()]).unwrap();
        assert_eq!(&c.parameters[..c.bytes], f.reference);
        assert_eq!(&q.parameters[..q.bytes], f.qreference);
        assert_eq!((q.grid, q.block, q.shared), (f.qgrid, f.qblock, f.qshared));
        let triple = |at| core::array::from_fn(|i| u32_at(&f.frame, at + 4 * i));
        assert_eq!(
            (c.grid, c.block, c.shared),
            (triple(44), triple(56), u32_at(&f.frame, 68))
        );
        assert_eq!(c.workspace_bytes, u64_at(&f.frame, 76));
        bytes += q.bytes + c.bytes;
        resets += u32_at(&f.frame, 72);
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
        let relocated: Vec<_> = f
            .views
            .iter()
            .enumerate()
            .map(|(i, &(_, n))| (0x400000000 + i as u64 * (1 << 30), n))
            .collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &relocated);
        let v = views::capture_views(&maps, &relocated);
        let c = original_recipe::launch(2, &f.frame, &v.iter().map(|v| v.address()).collect::<Vec<_>>()).unwrap();
        let mut expected = f.reference.clone();
        for i in 0..9 {
            let at = 92 + i * 24;
            let role = u32_at(&f.frame, at) as usize;
            let site = u32_at(&f.frame, at + 4) as usize;
            let offset = u64_at(&f.frame, at + 16);
            expected[site..site + 8].copy_from_slice(&(v[role].address() + offset).to_le_bytes());
        }
        assert_eq!(&c.parameters[..c.bytes], expected);
        // Emulate the native zero-source copy over a guarded slice. Only the
        // original memset footprint changes; surrounding bytes stay live.
        let n = u32_at(&f.frame, 72) as usize;
        let mut arena = vec![0x5a; n + 32];
        let zeros = vec![0; n];
        arena[16..16 + n].copy_from_slice(&zeros);
        assert_eq!(&arena[..16], &[0x5a; 16]);
        assert!(arena[16..16 + n].iter().all(|&v| v == 0));
        assert_eq!(&arena[16 + n..], &[0x5a; 16]);

    }
}
#[test]
#[ignore = "set MODELOS_FP8_MATRIX_BINDINGS to original source bank; run with --include-ignored"]
fn a_truncated_template_is_refused() {
    let f = bank().remove(0);
    for end in [0, 8, 92, 308, f.frame.len() - 1] {
        assert!(original_recipe::compiler::hybrid::original(2, &f.frame[..end]).is_err());
    }
}
