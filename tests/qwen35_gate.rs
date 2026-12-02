// SPDX-License-Identifier: MIT
use modelos_core::gpu::program::Step;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::{
        gate::{Buffers, Projection},
    Op,
};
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
fn buffers<'a>(v: &[MappedRange<'a>]) -> Buffers<'a> {
    Buffers {
        input: v[0],
        weight: v[1],
        output: v[2],
    }
}
type Call = (Vec<u8>, [u32; 3], [u32; 3], u32);
fn sink(out: &mut Vec<Call>) -> impl FnMut(Step<'_, (u32, Op)>) -> modelos_core::gpu::Result<()> + '_ {
    |command| {
        let Step::Kernel { parameters, grid, block, shared, .. } = command else { panic!("a projection records kernels only") };
        out.push((parameters.to_vec(), grid, block, shared));
        Ok(())
    }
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
        let projection = Projection { columns, inner };
        let source_shared = u32::from_le_bytes(p[24..28].try_into().unwrap());
        let tensor = u32::from_le_bytes(p[28..32].try_into().unwrap()) == 440;
        let tv: &[u8] = if source_shared == 81920 { b"gemm_t256x64_k32" } else { b"gemm_t128x64_k64" };
        let wv: &[u8] = if source_shared == 33792 { b"gemm_w32_k128" } else { b"gemm" };
        let done = if rows == 1 {
            { let mut out = Vec::new(); projection.vector(&recipe, 0, buffers(&v), &mut sink(&mut out)).unwrap(); out }
        } else if n == 5 {
            { let mut out = Vec::new(); projection.serial(&recipe, rows, splits, tv, 0, buffers(&v), v[4], &mut sink(&mut out)).unwrap(); out }
        } else if n == 3 {
            { let mut out = Vec::new(); projection.direct(&recipe, rows, wv, 0, buffers(&v), &mut sink(&mut out)).unwrap(); out }
        } else if tensor {
            { let mut out = Vec::new(); projection.split(&recipe, rows, splits, (Op::GateTensor, tv), 32, [0, 0], buffers(&v), v[3], &mut sink(&mut out)).unwrap(); out }
        } else {
            { let mut out = Vec::new(); projection.split(&recipe, rows, splits, (Op::GateMatrix, wv), 16, [0, 0], buffers(&v), v[3], &mut sink(&mut out)).unwrap(); out }
        };
        for (parameters, grid, block, shared) in done {
            let expected_grid = core::array::from_fn(|_| word(&mut p));
            let expected_block = core::array::from_fn(|_| word(&mut p));
            let expected_shared = word(&mut p);
            let n = word(&mut p) as usize;
            assert_eq!(
                (grid, block, shared),
                (expected_grid, expected_block, expected_shared)
            );
            assert!(
                parameters == p[..n],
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
fn matrix_uses_actual_split_extent_and_rejects_short_owned_workspace() {
    let bytes = recipe::matrix();
    let recipe = modelos_core::gpu::program::Recipe::parse(&bytes).unwrap();
    let objects = [
        (0x400000000, 16 * 5120 * 2),
        (0x500000000, 96 * 5120 * 2),
        (0x600000000, 16 * 96 * 2),
        (0x700000000, 16 * 96 * 16 * 2),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let p = Projection {
        columns: 96,
        inner: 5120,
    };
    let entry = (Op::GateMatrix, &b"gemm"[..]);
    let done = { let mut out = Vec::new(); p.split(&recipe, 16, 17, entry, 16, [0, 0], buffers(&v), v[3], &mut sink(&mut out)).unwrap(); out };
    assert_eq!(done[0].1, [8, 1, 16]);
    assert_eq!(done[1].1, [3, 1, 1]);
    let short = MappedRange::new(v[3].mapping(), 0, 16 * 96 * 16 * 2 - 1);
    assert!(p.split(&recipe, 16, 17, entry, 16, [0, 0], buffers(&v), short, &mut |_| Ok(())).is_err());
}
