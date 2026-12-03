// SPDX-License-Identifier: MIT
//! Dense projections use admitted production entries, including their
//! split-K continuation. No GPU submission or source-capture match claimed.
extern crate std;
use super::*;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;

#[test]
fn dense_projection_accepts_stream_rows_and_original_kernel_abis() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = super::super::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let g = model.prompt().weights().geometry().unwrap();
                // Exercise the generic lowering on an actual registered type. E-9
                // additionally needs Q8_0 rows in this same table; the current parts
                // catalogue contains only the main routed Experts' types.
                let kind = model.prompt().mmq(0).unwrap().kind;
                let weights = model.prompt().weights();
                let block = (0..weights.blocks())
                    .map(|i| weights.block(i).unwrap())
                    .find(|b| b.kind == kind)
                    .unwrap();
                let mut owner = Owner::new();
                let arena = owner.map(0xa000000000, 256 << 20);
                for (rows, columns) in [
                    (3, g.n),
                    (64, g.n),
                    (model.prompt().chunk() * g.hc, g.n),
                    (2949, g.kv_heads * g.head_dim),
                ] {
                    let mut used = 0;
                    let mut take = |bytes| {
                        let start = (used + 255) & !255;
                        used = start + bytes;
                        MappedRange::new(&arena, start, bytes)
                    };
                    let matrix_bytes =
                        u64::from(columns) * u64::from(g.n / block.elements) * u64::from(block.bytes);
                    let plan = model
                        .select_mmq_shape(kind, columns, 1, rows, 170, matrix_bytes)
                        .unwrap();
                    let buffers = ProductBuffers {
                        weights: take(matrix_bytes + 4096),
                        quantized: take(q8_bytes(rows, g.n).unwrap()),
                        bounds: take(8),
                        identity: take(u64::from(rows) * 4),
                        output: take(u64::from(rows) * u64::from(columns) * 4),
                        fixup: if plan.fixup {
                            Some(take(plan.fixup_bytes))
                        } else {
                            None
                        },
                    };
                    let p = Dense {
                        kind,
                        rows,
                        columns,
                        depth: g.n,
                        units: 170,
                        buffers,
                    };
                    let mut count = 0;
                    model
                        .dense_calls(registry, &p, &mut |call| {
                            let entry = model.prompt().kernel(crate::flash::runtime::tests::call_index(&model, &call)).unwrap().unwrap();
                            let module = model.prompt().module(entry.module).unwrap();
                            let kernel = gpu::Cubin::parse(module)
                                .unwrap()
                                .kernel(entry.name)
                                .unwrap();
                            let params: std::vec::Vec<_> =
                                kernel.parameters().map(|p| p.unwrap()).collect();
                            let end = params
                                .iter()
                                .map(|p| usize::from(p.offset) + usize::from(p.bytes))
                                .max()
                                .unwrap();
                            assert_eq!(call.parameters.len(), end, "{}", entry.name);
                            for parameter in params {
                                assert!(
                                    usize::from(parameter.offset) + usize::from(parameter.bytes)
                                        <= call.parameters.len()
                                );
                            }
                            assert!(!call.grid.contains(&0));
                            assert_eq!(
                                call.block.iter().product::<u32>(),
                                if count == 0 {
                                    plan.entry.threads
                                } else {
                                    plan.entry.threads / 2
                                }
                            );
                            count += 1;
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(count, if plan.fixup { 2 } else { 1 });
                    // The owner supplies operand ownership; the typed view still
                    // bounds the storage consumed by the original ABI.
                    let mut overlapping = p;
                    overlapping.buffers.output = overlapping.buffers.quantized;
                    assert_eq!(
                        model.dense_calls(registry, &overlapping, &mut |_| Ok(())).is_ok(),
                        overlapping.buffers.output.bytes() >= u64::from(rows) * u64::from(columns) * 4
                    );
                    assert_eq!(
                        model.dense_calls(registry, &overlapping, &mut |_| Ok(())).is_ok(),
                        overlapping.buffers.output.bytes() >= u64::from(rows) * u64::from(columns) * 4
                    );
                }
                owner.retire(arena);
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
