// SPDX-License-Identifier: MIT
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3::native::{gemm::WmmaVariant, tensor_gemm::Variant};
use modelos_models::qwen3_5::gate::{Buffers, Projection};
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
#[test]
#[ignore = "set MODELOS_GATE_BINDINGS to original serving/linear bank; run with --include-ignored"]
fn original_gate_packets_use_shape_specific_factories_for_decode_and_prefill() {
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
        let tv = if source_shared == 81920 {
            Variant::Tile256x64K32FourStage
        } else {
            Variant::Tile128x64K64ThreeStage
        };
        let wv = if source_shared == 33792 {
            WmmaVariant::Tile32K128TwoStage
        } else {
            WmmaVariant::Tile16K128TwoStage
        };
        let calls: Vec<_> = if rows == 1 {
            let c = projection.vector(buffers(&v)).unwrap();
            vec![(c.parameters().to_vec(), c.grid, c.block, c.shared)]
        } else if n == 5 {
            let c = projection
                .tensor_serial(rows, splits, tv, buffers(&v), v[4])
                .unwrap();
            vec![(c.parameters().to_vec(), c.grid, c.block, c.shared)]
        } else if n == 3 {
            let c = projection.direct(rows, wv, buffers(&v)).unwrap();
            vec![(c.parameters().to_vec(), c.grid, c.block, c.shared)]
        } else if tensor {
            let c = projection
                .tensor_variant(rows, splits, tv, buffers(&v), v[3], 32)
                .unwrap();
            vec![
                (
                    c.multiply.parameters().to_vec(),
                    c.multiply.grid,
                    c.multiply.block,
                    c.multiply.shared,
                ),
                (
                    c.reduction.parameters().to_vec(),
                    c.reduction.grid,
                    c.reduction.block,
                    c.reduction.shared,
                ),
            ]
        } else {
            let c = projection
                .matrix_variant(rows, splits, wv, buffers(&v), v[3])
                .unwrap();
            vec![
                (
                    c.multiply.parameters().to_vec(),
                    c.multiply.grid,
                    c.multiply.block,
                    c.multiply.shared,
                ),
                (
                    c.reduction.parameters().to_vec(),
                    c.reduction.grid,
                    c.reduction.block,
                    c.reduction.shared,
                ),
            ]
        };
        for (parameters, grid, block, shared) in calls {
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
    let c = p.matrix(16, 17, buffers(&v), v[3]).unwrap();
    assert_eq!(c.workspace_bytes, 16 * 96 * 16 * 2);
    assert_eq!(c.multiply.grid, [8, 1, 16]);
    assert_eq!(c.reduction.grid, [3, 1, 1]);
    let short = MappedRange::new(v[3].mapping(), 0, c.workspace_bytes - 1).unwrap();
    assert!(p.matrix(16, 17, buffers(&v), short).is_err());
    assert!(p.matrix(16, 1, buffers(&v), v[3]).is_err());
}
