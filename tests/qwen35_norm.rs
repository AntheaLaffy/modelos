// SPDX-License-Identifier: MIT
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::program::Recipe;
use modelos_models::qwen3_5::norm::{Kind, Norm};
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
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
#[test]
#[ignore = "set MODELOS_NORM_BINDINGS to original norm bank; run with --include-ignored"]
fn all_original_norm_arguments_and_launches_match() {
    let data = std::fs::read(
        std::env::var_os("MODELOS_NORM_BINDINGS").expect("original norm source bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSNRM01");
    let bytes = recipe::matrix();
    let mut p = &data[8..];
    let count = word(&mut p);
    assert!(count > 0);
    for _ in 0..count {
        let kind = if word(&mut p) == 0 {
            Kind::Rms
        } else {
            Kind::Residual
        };
        let rows = word(&mut p);
        let norm = Norm {
            columns: word(&mut p),
            rows_per_cta: word(&mut p),
            threads: word(&mut p),
            shared: word(&mut p),
            epsilon_bits: word(&mut p),
        };
        let objects: Vec<_> = (0..3).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let grid = core::array::from_fn(|_| word(&mut p));
        let block = core::array::from_fn(|_| word(&mut p));
        let shared = word(&mut p);
        let c = norm.build(&Recipe::parse(&bytes).unwrap(), rows, kind, [v[0], v[1], v[2]]).unwrap();
        assert_eq!(c.parameters(), &p[..52]);
        p = &p[52..];
        assert_eq!((c.grid, c.block, c.shared), (grid, block, shared));
    }
    assert!(p.is_empty());
    println!(
        "original CuTe norms={count} parameter_bytes={} differences=0",
        count * 52
    );
}
#[test]
fn dynamic_rows_follow_two_row_ctas_and_keep_full_residual_views() {
    let objects = [
        (0x400000000, 17 * 5120 * 2),
        (0x500000000, 17 * 5120 * 2),
        (0x600000000, 5120 * 2),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let bytes = recipe::matrix();
    let norm = Norm {
        columns: 5120,
        rows_per_cta: 2,
        threads: 128,
        shared: 40976,
        epsilon_bits: 1e-6f32.to_bits(),
    };
    for rows in [1, 16, 17] {
        let c = norm
            .build(&Recipe::parse(&bytes).unwrap(), rows, Kind::Residual, [v[0], v[1], v[2]])
            .unwrap();
        assert_eq!(c.grid, [rows.div_ceil(2), 1, 1]);
        for at in [8, 24, 40] {
            assert_eq!(&c.parameters()[at..at + 8], &(rows as u64).to_le_bytes());
        }
    }

}
