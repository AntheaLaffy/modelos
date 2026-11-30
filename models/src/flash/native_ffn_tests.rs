// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
#[test]
fn expert_input_quantizer_keeps_original_i64_abi_and_separate_image() {
    let source = super::tests::source();
    let calls: Vec<_> = source
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "expert_quantize")
        .collect();
    assert_eq!(calls.len(), 5);
    assert_eq!(core::mem::size_of::<ExpertQuantize>(), 24);
    for call in calls {
        let raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let args = crate::flash::record::<ExpertQuantize>(&raw, 0).unwrap();
        assert_eq!(args.parameters().bytes(), raw);
        assert_eq!(args.elements, call["rows"].as_u64().unwrap() * 2560);
        assert!(call["name"]
            .as_str()
            .unwrap()
            .ends_with(EXPERT_QUANTIZE_KEY));
        assert_eq!(
            call["grid"],
            serde_json::json!([args.elements.div_ceil(256), 1, 1])
        );
        assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
    }
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = support::Owner::new();
            let input = owner.map(0xdd00000000, 8 * 2560 * 4);
            let output = owner.map(0xdd01000000, 8 * 80 * 36);
            let maps = [&input, &output];
            for rows in 1..=8 {
                let p = crate::flash::native_mmvq::QuantizeInput {
                    inputs: 2560,
                    rows,
                    input: MappedRange::new(&input, 0, input.bytes()).unwrap(),
                    output: MappedRange::new(&output, 0, output.bytes()).unwrap(),
                };
                let mut count = 0;
                model
                    .native_expert_quantize_calls(&p, &[], &maps, &mut |c| {
                        let args = crate::flash::record::<ExpertQuantize>(c.parameters, 0).unwrap();
                        assert_eq!(args.input, input.virtual_address());
                        assert_eq!(args.output, output.virtual_address());
                        assert_eq!(args.elements, u64::from(rows) * 2560);
                        assert_eq!(c.grid, [rows * 10, 1, 1]);
                        assert_eq!(c.block, [256, 1, 1]);
                        assert_eq!(
                            c.index,
                            model
                                .prompt()
                                .kernel_role(EXPERT_QUANTIZE_KEY)
                                .unwrap()
                                .unwrap()
                        );
                        count += 1;
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(count, 1);
                let mut noop = |_: crate::flash::program::Call<'_>| -> Result<()> {
                    panic!("invalid Expert input emitted")
                };
                assert!(model
                    .native_expert_quantize_calls(&p, &[], &maps[..1], &mut noop)
                    .is_err());
                assert!(model
                    .native_expert_quantize_calls(&p, &[p.output], &maps, &mut noop)
                    .is_err());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
#[test]
fn native_ffn_graph_connects_original_stages_across_existing_join_split_points() {
    use crate::flash::{
        arch::{self, decode_ffn_buffer as B, segment as S},
        vocabulary as V,
    };
    use core::cell::RefCell;
    use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
    struct Ports;
    impl Places for Ports {
        fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
            unreachable!()
        }
        fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
            unreachable!()
        }
        fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
            Ok((0xe000000000 + u64::from(role) * (64 << 20), 64 << 20))
        }
    }
    #[derive(Default)]
    struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
    impl Trace {
        fn emit(
            &self,
            op: &str,
            _: u32,
            _: u32,
            operands: &[Resolved],
        ) -> modelos_core::Result<()> {
            self.0.borrow_mut().push((op.into(), operands.to_vec()));
            Ok(())
        }
    }
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = crate::flash::Model::parse(&data).unwrap();
    for layer in 0..model.experts().layers() {
        for rows in 1..=8 {
            for hits in [false, true] {
                let mut raw = std::vec![0;arch::GRAPH_BYTES];
                let n = arch::decode_ffn(&model, layer, hits, &mut raw).unwrap();
                let graph = Graph::parse(&raw[..n]).unwrap();
                let mut offsets = [0; MAX_BUFFERS];
                graph.layout(rows, &mut offsets).unwrap();
                let trace = Trace::default();
                let arena = 0xd000000000;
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
                let find = |op: &str| &calls.iter().find(|(name, _)| name == op).unwrap().1;
                let mixed = find("native_hc")[6].value;
                assert_eq!(find("native_hc")[0].value, 1);
                assert_eq!(find("native_hc")[1].value, 1);
                assert_eq!(
                    find("native_hc")[2].value,
                    Ports.live(layer, V::NATIVE_RESIDUAL).unwrap().0
                );
                assert_eq!(
                    find("native_hc")[8].value,
                    Ports.live(layer, V::NATIVE_BLOCK_OUTPUT).unwrap().0
                );
                assert_eq!(
                    find("native_hc")[9].value,
                    Ports.live(layer, V::NATIVE_INJECTION).unwrap().0
                );
                let router = find("native_router");
                assert_eq!(router[0].value, arena + offsets[B::LOGITS as usize]);
                assert_eq!(find("route_readback")[0].value, router[1].value);
                let join = find(modelos_core::model::join::OPERATION);
                assert_eq!(join[1].value, find("route_readback")[1].value);
                assert_eq!((join[4].value, join[5].value), (10, 512));
                assert_eq!(find("native_expert_input")[0].value, mixed);
                let shared_q = find("native_quantize");
                let expert_q = find("native_expert_quantize");
                assert_eq!(shared_q[0].value, mixed);
                assert_eq!(expert_q[0].value, mixed);
                assert_ne!(shared_q[1].value, expert_q[1].value);
                assert_eq!(expert_q[1].value, arena + offsets[B::EXPERT_Q81 as usize]);
                let projections: Vec<_> = calls
                    .iter()
                    .filter(|(op, _)| op == "native_mmvq")
                    .map(|(_, o)| o)
                    .collect();
                assert_eq!(projections.len(), 3);
                assert_eq!(projections[0][0].value, shared_q[1].value);
                assert_eq!(projections[1][0].value, shared_q[1].value);
                let hidden = find("native_shared_swiglu");
                assert_eq!(hidden[0].value, projections[0][2].value);
                assert_eq!(hidden[1].value, projections[1][2].value);
                assert_eq!(projections[2][0].value, hidden[2].value);
                let scale = find("native_shared_scale");
                assert_eq!(scale[1].value, projections[2][2].value);
                let combine = find("native_combine");
                assert_eq!(combine[1].value, router[2].value);
                assert_eq!(combine[2].value, scale[1].value);
                assert_eq!(combine[4].value, u64::from(hits));
                assert_eq!(find("expert_groups")[1].value, join[2].value);
                assert_eq!(find("expert_groups")[2].value, join[3].value);
                let boundary = layer == 0 || layer + 1 == model.experts().layers();
                assert_eq!(
                    calls
                        .iter()
                        .filter(|(op, _)| op == "native_hc_write")
                        .count(),
                    usize::from(boundary)
                );
                if boundary {
                    let write = find("native_hc_write");
                    assert_eq!(write[0].value, find("native_hc")[2].value);
                    assert_eq!(write[1].value, combine[3].value);
                    assert_eq!(write[2].value, find("native_hc")[5].value);
                }
                // Routing can fence before the host's Join plan exists; the remaining
                // segments keep the same arena addresses and contain no second walk.
                let route = Trace::default();
                graph::compose(
                    &graph,
                    &Ports,
                    layer..layer + 1,
                    1 << S::ROUTE,
                    rows,
                    arena,
                    core::convert::identity,
                    |op, layer, rows, operands| route.emit(op, layer, rows, operands),
                )
                .unwrap();
                assert_eq!(route.0.borrow().last().unwrap().0, "route_readback");
                let rest = Trace::default();
                graph::compose(
                    &graph,
                    &Ports,
                    layer..layer + 1,
                    (1 << S::SHARED) | (1 << S::GROUPS) | (1 << S::EXPERTS),
                    rows,
                    arena,
                    core::convert::identity,
                    |op, layer, rows, operands| rest.emit(op, layer, rows, operands),
                )
                .unwrap();
                assert_eq!(rest.0.borrow().first().unwrap().0, "native_expert_input");
                assert_eq!(
                    rest.0
                        .borrow()
                        .iter()
                        .find(|(op, _)| op == "native_expert_quantize")
                        .unwrap()
                        .1[1]
                        .value,
                    expert_q[1].value
                );
            }
        }
    }
}
