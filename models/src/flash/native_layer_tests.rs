// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::model::graph::{self, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;

#[test]
fn one_native_layer_graph_connects_both_attention_backends_and_retained_commit_inputs() {
    struct Ports;
    impl Places for Ports {
        fn weight(&self, _: u32, _: u32) -> Result<(u64, u64)> {
            unreachable!()
        }
        fn state(&self, _: u32) -> Result<(u64, u64)> {
            unreachable!()
        }
        fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
            Ok((0xe000000000 + u64::from(role) * (64 << 20), 64 << 20))
        }
    }
    #[derive(Default)]
    struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
    impl Trace {
        fn emit(&self, op: &str, _: u32, _: u32, operands: &[Resolved]) -> Result<()> {
            self.0.borrow_mut().push((op.into(), operands.to_vec()));
            Ok(())
        }
    }
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let g = model.prompt().weights().geometry().unwrap();
            for layer in 0..g.layers {
                for rows in 1..=8 {
                    for hits in [false, true] {
                        for commit in [false, true] {
                            if commit && rows != 1 {
                                continue;
                            }
                            let mut bytes = std::vec![0;GRAPH_BYTES];
                            let (n, ports) =
                                decode_layer(&model, layer, commit, hits, &mut bytes).unwrap();
                            let graph = Graph::parse(&bytes[..n]).unwrap();
                            assert_eq!(graph.facts(), 0);
                            let mut offsets = [0; MAX_BUFFERS];
                            let arena = 0xd000000000;
                            graph.layout(rows, &mut offsets).unwrap();
                            let addr = |id: u32| arena + offsets[id as usize];
                            let trace = Trace::default();
                            graph::compose(
                                &graph,
                                &Ports,
                                layer..layer + 1,
                                u32::MAX,
                                rows,
                                arena,
                                core::convert::identity,
                                |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                            )
                            .unwrap();
                            let calls = trace.0.borrow();
                            let hc: Vec<_> = calls
                                .iter()
                                .enumerate()
                                .filter(|(_, c)| c.0 == "native_hc")
                                .collect();
                            assert_eq!(hc.len(), 2);
                            let attn = &hc[0].1 .1;
                            let ffn = &hc[1].1 .1;
                            let ffn_at = hc[1].0;
                            assert_eq!(attn[0].value, 0);
                            assert_eq!(attn[1].value, u64::from(layer > 1));
                            assert_eq!(ffn[0].value, 1);
                            assert_eq!(ffn[1].value, 1);
                            assert_eq!(ffn[2].value, attn[2].value);
                            assert_eq!(ffn[9].value, attn[5].value);
                            if layer > 1 {
                                assert_eq!(
                                    attn[8].value,
                                    Ports.live(layer, V::NATIVE_BLOCK_OUTPUT).unwrap().0
                                );
                                assert_eq!(
                                    attn[9].value,
                                    Ports.live(layer, V::NATIVE_INJECTION).unwrap().0
                                );
                            }
                            let first_quant = &calls
                                .iter()
                                .find(|(op, _)| op == "native_quantize")
                                .unwrap()
                                .1;
                            assert_eq!(first_quant[0].value, attn[6].value);
                            let attention_output = &calls[..ffn_at]
                                .iter()
                                .rev()
                                .find(|(op, _)| op == "native_mmvq")
                                .unwrap()
                                .1;
                            assert_eq!(ffn[8].value, attention_output[2].value);
                            let find =
                                |op: &str| &calls.iter().find(|(name, _)| name == op).unwrap().1;
                            assert_eq!(addr(ports.combined), find("native_combine")[3].value);
                            assert_eq!(addr(ports.injection), ffn[5].value);
                            assert_eq!(
                                addr(ports.expert_q81),
                                find("native_expert_quantize")[1].value
                            );
                            assert_eq!(addr(ports.route_ids), find("native_router")[1].value);
                            assert_eq!(addr(ports.route_weights), find("native_router")[2].value);
                            if layer % g.attention_interval == g.attention_interval - 1 {
                                assert!(ports.gdn_commit.is_none());
                                let ids = ports.qsa_commit.unwrap();
                                assert_eq!(graph.buffers(), 38);
                                assert_eq!(addr(ids[0]), find("native_qsa_index")[0].value);
                                assert_eq!(addr(ids[1]), find("native_qsa_index")[4].value);
                            } else {
                                assert!(ports.qsa_commit.is_none());
                                let ids = ports.gdn_commit.unwrap();
                                let gdn = find("native_gdn_phase");
                                assert_eq!(graph.buffers(), 32);
                                assert_eq!(addr(ids[0]), gdn[1].value);
                                assert_eq!(addr(ids[1]), gdn[4].value);
                                for (id, operand, columns) in [
                                    (ids[2], 5, g.hv),
                                    (ids[3], 6, g.hv),
                                    (ids[4], 2, g.zv),
                                    (ids[5], 7, g.zv),
                                ] {
                                    assert_eq!(addr(id), gdn[operand].value);
                                    assert_eq!(
                                        graph.buffer_bytes(id, rows).unwrap(),
                                        u64::from(rows) * u64::from(columns) * 4
                                    );
                                }
                                assert_eq!(
                                    gdn[3].value,
                                    if commit {
                                        Ports.live(layer, V::GDN_KEEP).unwrap().0
                                    } else {
                                        0
                                    }
                                );
                            }
                            let writes: Vec<_> = calls
                                .iter()
                                .filter(|(op, _)| op == "native_hc_write")
                                .collect();
                            assert_eq!(
                                writes.len(),
                                usize::from(layer == 0 || layer + 1 == g.layers)
                            );
                            if let Some(write) = writes.first() {
                                assert_eq!(write.1[0].value, attn[2].value);
                                assert_eq!(write.1[1].value, addr(ports.combined));
                                assert_eq!(write.1[2].value, addr(ports.injection));
                            }
                            // Route can fence and run Join before groups, using the exact
                            // same attention result and arena as the full layer graph.
                            let route = Trace::default();
                            graph::compose(
                                &graph,
                                &Ports,
                                layer..layer + 1,
                                1 << segment::ROUTE,
                                rows,
                                arena,
                                core::convert::identity,
                                |op, layer, rows, operands| route.emit(op, layer, rows, operands),
                            )
                            .unwrap();
                            assert_eq!(route.0.borrow()[0].1[8].value, ffn[8].value);
                            assert_eq!(route.0.borrow().last().unwrap().0, "route_readback");
                        }
                    }
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
