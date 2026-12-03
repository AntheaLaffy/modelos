// SPDX-License-Identifier: MIT
//! Native decode ABI comparison; no kernel upload or GPU arithmetic.
extern crate std;
use super::*;
use crate::flash;
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
use std::{vec, vec::Vec};
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;

type Launch = (u32, Vec<u8>, [u32; 3], [u32; 3], u32);
struct Probe<'a, 'image> {
    model: &'a Model<'image>,
    registry: crate::flash::program::Registry<'a>,
    operands: &'a [&'a Mapping],
    calls: RefCell<Vec<Launch>>,
}
impl Probe<'_, '_> {
    fn emit(&self, op: &str, _: u32, rows: u32, operands: &[Resolved]) -> modelos_core::Result<()> {
        let registry = self.registry;
        let range = |i: usize| {
            modelos_core::image::retained_range(self.operands, operands[i].value, operands[i].bytes).unwrap()
        };
        let mut sink = |call: Call<'_>| {
            self.calls.borrow_mut().push((
                crate::flash::runtime::tests::call_index(self.model, &call),
                call.parameters.to_vec(),
                call.grid,
                call.block,
                call.shared,
            ));
            Ok(())
        };
        match op {
            // Input-copy launches have their separate captured-Program test.
            "mapped_i32" => Ok(()),
            "native_embedding" => self
                .model
                .native_embedding_calls(&NativeEmbedding {
                        rows,
                        tokens: range(0),
                        embeddings: range(1),
                    },
                    self.model.entry_role(registry, NATIVE_EMBEDDING).unwrap(),
                    self.operands,
                    &mut sink,
                )
                .map_err(|_| modelos_core::Error::Invalid),
            "broadcast_streams" => self
                .model
                .broadcast_calls(&Broadcast {
                        rows,
                        embeddings: range(0),
                        residual: range(1),
                    },
                    self.model.entry_role(registry, BROADCAST_STREAMS).unwrap(),
                    &mut sink,
                )
                .map_err(|_| modelos_core::Error::Invalid),
            _ => panic!("unexpected prelude operation {op}"),
        }
    }
}
struct Ports<'a>(&'a Model<'a>);
impl Places for Ports<'_> {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        panic!("weight views are resolved by the native recipe")
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        panic!("prelude reads no recurrent state")
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let p = &self.0.live().roles;
        let p = match role {
            flash::vocabulary::NATIVE_WINDOW_TOKENS => p.tok,
            flash::vocabulary::NATIVE_WINDOW_STEPS => p.step,
            flash::vocabulary::NATIVE_WINDOW_POSITIONS => p.pos,
            _ => panic!("unexpected prelude port {role}"),
        };
        Ok((p.va, p.bytes))
    }
}

#[test]
fn native_decode_prelude_arguments_match_the_captured_launches() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use flash::arch::{self, window_input as B};
            let data = flash::runtime::tests::physical_parts().expect("Workspace Flash parts");
            let model = Model::parse(&data).unwrap();
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
                let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
                unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
                let mut owner = Owner::new();
                let g = model.prompt().weights().geometry().unwrap();
                let weight = model.prompt().weights().global(0).unwrap();
                let block = (0..model.prompt().weights().blocks())
                    .map(|i| model.prompt().weights().block(i).unwrap())
                    .find(|b| b.kind == weight.kind)
                    .unwrap();
                let table_base = weight.native & !4095;
                let table_bytes =
                    u64::from(g.n / block.elements) * u64::from(block.bytes) * u64::from(weight.ne1);
                let table = owner.map(table_base, weight.native - table_base + table_bytes);
                let controls = model.image().controls();
                let params = |address: u64, bytes: u64| -> &[u8] {
                    for i in 0..controls.maps() {
                        let alias = controls.alias(i).unwrap();
                        let bank = controls.bank(alias.bank).unwrap();
                        if address < alias.va || address + bytes > alias.va + bank.bytes {
                            continue;
                        }
                        let offset = address - alias.va;
                        for j in bank.first..bank.first + bank.count {
                            let span = controls.span(j).unwrap();
                            if span.offset <= offset && offset + bytes <= span.offset + span.bytes {
                                assert_eq!(span.kind, 1);
                                let at = (span.source + offset - span.offset) as usize;
                                return &data[at..at + bytes as usize];
                            }
                        }
                    }
                    panic!("captured parameters have their typed initializer")
                };
                for index in 0..model.image().graphs.count() {
                    let reference = model.image().graphs.get(index).unwrap();
                    if reference.kind() != modelos_core::image::TEMPLATE_WINDOW {
                        continue;
                    }
                    let rows = reference.rows();
                    let graph = Graph::parse(model.architecture(5).unwrap()).unwrap();
                    let facts = [model.live().max_tokens, graph.fact(1).unwrap(), graph.fact(2).unwrap(), graph.fact(3).unwrap()].map(u32::to_le_bytes);
                    let graph = graph.with_facts(&facts);
                    let mut offsets = [0; MAX_BUFFERS];
                    let extent = graph.layout(rows, &mut offsets).unwrap();
                    let arena = owner.map(0x9000000000, extent.next_multiple_of(2 << 20));
                    let mappings = [&table, &arena];
                    let probe = Probe {
                        model: &model, registry,
                        operands: &mappings,
                        calls: RefCell::new(Vec::new()),
                    };
                    assert_eq!(
                        graph::compose(
                            &graph,
                            &Ports(&model),
                            0..1,
                            1 << arch::segment::PRELUDE,
                            rows,
                            arena.virtual_address(),
                            core::convert::identity,
                            |op, layer, rows, operands| probe.emit(op, layer, rows, operands),
                        )
                        .unwrap(),
                        5
                    );
                    let calls = probe.calls.borrow();
                    assert_eq!(calls.len(), 2);
                    let mut launches: Vec<_> = (0..reference.qmds())
                        .filter_map(|i| {
                            let w = reference.qmd(i).unwrap().words;
                            (w[39] != 0 && w[40] & 65535 != 0 && w[41] & 65535 != 0)
                                .then(|| (reference.rank(i).unwrap(), w))
                        })
                        .collect();
                    launches.sort_by_key(|(rank, _)| *rank);
                    for (i, size) in [48, 28].into_iter().enumerate() {
                        let w = &launches[3 + i].1;
                        let cb0 = (u64::from(w[42]) << 6) | (u64::from(w[43] & 0x7ffff) << 38);
                        let mut expected = params(cb0 + 0x380, size).to_vec();
                        let embeddings = arena.virtual_address() + offsets[B::EMBEDDINGS as usize];
                        if i == 0 {
                            expected[24..32].copy_from_slice(
                                &(arena.virtual_address() + offsets[B::TOKENS as usize]).to_le_bytes(),
                            );
                            expected[40..48].copy_from_slice(&embeddings.to_le_bytes());
                        } else {
                            expected[..8].copy_from_slice(&embeddings.to_le_bytes());
                            expected[8..16].copy_from_slice(
                                &(arena.virtual_address() + offsets[B::RESIDUAL as usize])
                                    .to_le_bytes(),
                            );
                        }
                        assert_eq!(
                            calls[i],
                            (
                                model.prompt().kernel_role([NATIVE_EMBEDDING, BROADCAST_STREAMS][i]).unwrap().unwrap(),
                                expected,
                                [w[39], w[40] & 65535, w[41] & 65535],
                                [w[34] & 65535, w[34] >> 16, w[35] & 255],
                                0
                            ),
                            "window rows{rows}, native recipe{i}"
                        );
                    }
                    drop(calls);
                    drop(probe);
                    owner.retire(arena);
                }
                owner.retire(table);
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
