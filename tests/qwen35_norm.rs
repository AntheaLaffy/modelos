// SPDX-License-Identifier: MIT
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
use modelos_core::gpu::program::Recipe;
use modelos_models::qwen3_5::norm::Kind;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
fn image_recipe() -> Vec<u8> {
    let (page,directory,_) = hybrid_input::input();
    let h = source_input::InputHeader::parse(&page,u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    h.bind(&directory).unwrap().tensor_inline_named(b"modelos.recipe").unwrap().unwrap().to_vec()
}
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
    let bytes = image_recipe();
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
        let norm: [u32;5] = core::array::from_fn(|_| word(&mut p));
        let objects: Vec<_> = (0..3).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let grid = core::array::from_fn(|_| word(&mut p));
        let block = core::array::from_fn(|_| word(&mut p));
        let shared = word(&mut p);
        let image = Recipe::parse(&bytes).unwrap();
        let entry = match kind {Kind::Rms => b"hybrid_rms_norm" as &[u8],Kind::Residual => b"hybrid_add_rms_norm"};
        let c = image.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(image.entry(entry).unwrap(), &[rows,norm[0],norm[4]].map(i64::from), &v.iter().map(|v|v.address()).collect::<Vec<_>>()).unwrap();
        assert_eq!(&c.parameters[..c.bytes], &p[..52]);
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
    let bytes = image_recipe();
    let image = Recipe::parse(&bytes).unwrap();
    for rows in [1, 16, 17] {
        let c = image.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(image.entry(b"hybrid_add_rms_norm").unwrap(), &[rows,5120,1e-6f32.to_bits()].map(i64::from), &v.iter().map(|v|v.address()).collect::<Vec<_>>()).unwrap();
        assert_eq!(c.grid, [rows.div_ceil(2), 1, 1]);
        for at in [8, 24, 40] {
            assert_eq!(&c.parameters[at..at + 8], &(rows as u64).to_le_bytes());
        }
    }

}
