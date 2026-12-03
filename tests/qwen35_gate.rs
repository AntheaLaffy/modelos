// SPDX-License-Identifier: MIT
use modelos_core::gpu::program::{Recipe, MAX_PARAMETERS};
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
#[ignore = "set MODELOS_GATE_BINDINGS to original serving/linear bank; run with --include-ignored"]
fn original_gate_packets_use_shape_specific_factories_for_decode_and_prefill() {
    let bytes = recipe::matrix();
    let recipe = modelos_core::gpu::program::Recipe::parse(&bytes).unwrap();
    let data =
        std::fs::read(std::env::var_os("MODELOS_GATE_BINDINGS").expect("original gate bank"))
            .unwrap();
    assert_eq!(&data[..8], b"MOSBA001");
    let mut p = &data[8..];
    let count = word(&mut p);
    assert!(count > 0);
    let mut bytes = 0;
    for _ in 0..count {
        let rows = word(&mut p);
        let columns = word(&mut p);
        let inner = word(&mut p);
        let splits = word(&mut p);
        let n = word(&mut p);
        let objects: Vec<_> = (0..n).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let source_shared = u32::from_le_bytes(p[24..28].try_into().unwrap());
        let tensor = u32::from_le_bytes(p[28..32].try_into().unwrap()) == 440;
        let tv: &[u8] = if source_shared == 81920 { b"gemm_t256x64_k32" } else { b"gemm_t128x64_k64" };
        let wv: &[u8] = if source_shared == 33792 { b"gemm_w32_k128" } else { b"gemm" };
        let addresses: Vec<_> = v.iter().map(|v| v.address()).collect();
        let args = [rows.into(), columns.into(), inner.into(), splits.into(), if n == 5 { addresses[4] as i64 } else { 0 }];
        let entry = if rows == 1 { &b"gemv128"[..] } else if tensor || n == 5 { tv } else { wv };
        let first = if rows == 1 {
            recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(entry).unwrap(), &[1, columns.into(), inner.into(), 32, 4], &addresses[..3])
        } else {
            recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(entry).unwrap(), &args,
                &[addresses[0], addresses[1], addresses[2], if n == 4 {addresses[3]} else {addresses[2]}])
        }.unwrap();
        let mut done = vec![first];
        if n == 4 {
            done.push(recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(b"splitk").unwrap(),
                &[rows.into(), columns.into(), inner.into(), splits.into(), if tensor {32} else {16}], &[addresses[3], addresses[2]]).unwrap());
        }
        for call in done {
            let (parameters, grid, block, shared) = (&call.parameters[..call.bytes], call.grid, call.block, call.shared);
            let expected_grid = core::array::from_fn(|_| word(&mut p));
            let expected_block = core::array::from_fn(|_| word(&mut p));
            let expected_shared = word(&mut p);
            let n = word(&mut p) as usize;
            assert_eq!(
                (grid, block, shared),
                (expected_grid, expected_block, expected_shared)
            );
            assert!(
                parameters == &p[..n],
                "shape {rows}x{columns}x{inner} byte differences {:?}",
                parameters
                    .iter()
                    .zip(&p[..n])
                    .enumerate()
                    .filter_map(|(i, (a, b))| (a != b).then_some((i, *a, *b)))
                    .take(16)
                    .collect::<Vec<_>>()
            );
            p = &p[n..];
            bytes += n;
        }
    }
    assert!(p.is_empty());
    println!("original gate projections={count} parameter_bytes={bytes} differences=0");
}
#[test]
fn matrix_recipe_uses_actual_split_extent() {
    let bytes = recipe::matrix();
    let recipe = Recipe::parse(&bytes).unwrap();
    let addresses = [0x400000000, 0x500000000, 0x600000000, 0x700000000];
    let multiply = recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(b"gemm").unwrap(), &[16, 96, 5120, 17, 0], &addresses).unwrap();
    let reduce = recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(b"splitk").unwrap(), &[16, 96, 5120, 17, 16], &[addresses[3], addresses[2]]).unwrap();
    assert_eq!(multiply.grid, [8, 1, 16]);
    assert_eq!(reduce.grid, [3, 1, 1]);
    assert_eq!(multiply.workspace_bytes, 16 * 96 * 16 * 2);
}
