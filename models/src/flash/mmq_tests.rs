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
                let g = model.prompt().weights().geometry();
                // Exercise the generic lowering on an actual registered type. E-9
                // additionally needs Q8_0 rows in this same table; the current parts
                // catalogue contains only the main routed Experts' types.
                let kind = model.prompt().mmq(0).kind;
                let weights = model.prompt().weights();
                let block = (0..weights.blocks())
                    .map(|i| weights.block(i))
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
                    let (selected, _) = model.recipe.select(b"mmq", &[kind.into(), columns.into(), rows.into()], 170).unwrap();
                    let plan = model.recipe.launch_frame::<256>(selected, &[rows.into(), columns.into(), g.n.into(), block.elements.into(), block.bytes.into(), 170], &[0; 7]).unwrap();
                    let buffers = ProductBuffers {
                        weights: take(matrix_bytes + 4096),
                        quantized: take(q8_bytes(rows, g.n).unwrap()),
                        bounds: take(8),
                        identity: take(u64::from(rows) * 4),
                        output: take(u64::from(rows) * u64::from(columns) * 4),
                        fixup: if plan.workspace_bytes != 0 {
                            Some(take(plan.workspace_bytes))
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
            let crate::flash::program::Command::Kernel { role: (_, _cluster, ..), parameters, grid, block, shared: _ } = call else { panic!("kernel") };
                            let entry = model.prompt().kernel(crate::flash::runtime::tests::call_index(&model, &call)).unwrap();
                            let module = model.prompt().module(entry.module);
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
                            assert_eq!((parameters.len(), grid[0]), (end, plan.grid[0]), "{}", entry.name);
                            assert_eq!(
                                block.iter().product::<u32>(),
                                if count == 0 {
                                    plan.block.iter().product::<u32>()
                                } else {
                                    plan.block.iter().product::<u32>() / 2
                                }
                            );
                            count += 1;
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(count, if plan.workspace_bytes != 0 { 2 } else { 1 });
                    // The owner supplies operand extents and ownership;
                    // lowering consumes the selected views without rechecking.
                    let mut overlapping = p;
                    overlapping.buffers.output = MappedRange::new(
                        &arena, 0, u64::from(rows) * u64::from(columns) * 4);
                    assert!(model.dense_calls(registry, &overlapping, &mut |_| Ok(())).is_ok());
                }
                owner.retire(arena);
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
