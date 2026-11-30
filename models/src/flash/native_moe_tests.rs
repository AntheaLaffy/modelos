// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;

pub(super) fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
c=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(c['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=c['prefill_kernel_modules'])
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 calls=list(a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(256))))
 route=next(v for v in calls if 'native_router_cu' in v['name'])
 projection=next(v for v in calls if 'bf16_f32_mmvf' in v['name'] and v['values'] and v['values'][3 if 'multi_kernel' in v['name'] else 2]==route['values'][0])
 start=next(i for i,v in enumerate(calls) if v['qmd']>route['qmd'] and '27native_quantize_q8_1_kernelE' in v['name'])
 shared=[('shared'+str(i),v) for i,v in enumerate(calls[start:start+7])]
 expert_quantize=next(v for v in calls[start+7:] if '20quantize_q8_1_kernelE' in v['name'])
 for kind,v in [('projection',projection),('route',route)]+shared+[('expert_quantize',expert_quantize)]:
  pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
  size=max(off+n for _,off,n in v['layout']);raw=a.parameter_bytes(pub,v['constant0']+0x380,size)
  out.append(dict(rows=rows,kind=kind,name=v['name'],parameters=list(raw),grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}

#[test]
fn native_router_keeps_original_single_and_multi_arguments() {
    let source = source();
    let calls = source.as_array().unwrap();
    assert_eq!(
        calls
            .iter()
            .filter(|v| v["kind"] == "projection" || v["kind"] == "route")
            .count(),
        10
    );
    for c in calls.iter().filter(|c| c["kind"] == "route") {
        let rows = c["rows"].as_u64().unwrap() as u32;
        let raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let mut padded = raw.clone();
        padded.resize(32, 0);
        let mut args = crate::flash::record::<Route>(&padded, 0).unwrap();
        args.rows = rows;
        assert_eq!(args.parameters().unwrap().bytes(), raw);
        assert!(c["name"]
            .as_str()
            .unwrap()
            .ends_with(router_key(rows).unwrap()));
        assert_eq!(c["grid"], serde_json::json!([1, 1, 1]));
        assert_eq!(c["block"], serde_json::json!([32, 8, 1]));
    }
}

#[test]
fn native_router_graph_uses_learned_bf16_weights_and_retained_ids() {
    moe_graph(false);
}
#[test]
fn native_shared_graph_uses_original_quantized_projections_and_scalar_gate() {
    moe_graph(true);
}
fn moe_graph(shared: bool) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            use core::cell::RefCell;
            use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let g = model.prompt().weights().geometry().unwrap();
            let mut owner = support::Owner::new();
            let input = owner.map(0xb800000000, 8 * 2560 * 4);
            struct Ports<'a>(&'a Mapping);
            impl Places for Ports<'_> {
                fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                    assert_eq!(role, crate::flash::vocabulary::GDN_MIXED);
                    Ok((self.0.virtual_address(), 8 * 2560 * 4))
                }
            }
            struct Slice<'m, 'a, 'image> {
                model: &'m crate::flash::Model<'image>,
                maps: &'m [&'a Mapping],
                calls: RefCell<Vec<(Vec<u8>, [u32; 3], [u32; 3])>>,
            }
            impl Slice<'_, '_, '_> {
                fn emit(
                    &self,
                    op: &str,
                    layer: u32,
                    rows: u32,
                    o: &[Resolved],
                ) -> modelos_core::Result<()> {
                    let range = |i: usize| {
                        crate::flash::program::locate(self.maps, o[i].value, o[i].bytes).unwrap()
                    };
                    let mut sink = |c: crate::flash::program::Call<'_>| {
                        self.calls
                            .borrow_mut()
                            .push((c.parameters.to_vec(), c.grid, c.block));
                        Ok(())
                    };
                    let result = match op {
                        "native_quantize" => self.model.native_quantize_calls(
                            &crate::flash::native_mmvq::QuantizeInput {
                                inputs: o[2].value as u32,
                                rows,
                                input: range(0),
                                output: range(1),
                            },
                            self.model
                                .prompt()
                                .kernel_role(crate::flash::native_mmvq::QUANTIZE_KEY)
                                .unwrap()
                                .unwrap(),
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_mmvq" => self.model.native_mmvq_calls(
                            &crate::flash::native_mmvq::Projection {
                                weight: crate::flash::linear::WeightId::Layer {
                                    layer,
                                    role: o[3].value as u32,
                                },
                                rows,
                                input: range(0),
                                interleaved: None,
                                output: range(2),
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_shared_swiglu" => self.model.native_shared_swiglu_calls(
                            &SwigluInput {
                                rows,
                                gate: range(0),
                                up: range(1),
                                output: range(2),
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_shared_scale" => self.model.native_shared_scale_calls(
                            &ScaleInput {
                                rows,
                                scalar: range(0),
                                output: range(1),
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_mmvf" => self.model.native_mmvf_calls(
                            &crate::flash::native_mmvf::Read {
                                weight: crate::flash::linear::WeightId::Layer {
                                    layer,
                                    role: o[2].value as u32,
                                },
                                rows,
                                input: range(0),
                                output: range(1),
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_router" => self.model.native_router_calls(
                            &RouterInput {
                                rows,
                                logits: range(0),
                                ids: range(1),
                                weights: range(2),
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        _ => unreachable!(),
                    };
                    result.map_err(|_| modelos_core::Error::Invalid)
                }
            }
            for layer in 0..g.layers {
                let w = model.prompt().weights().tensor(layer, 27).unwrap();
                let mut spans = Vec::new();
                for role in if shared { 28..32 } else { 27..28 } {
                    let w = model.prompt().weights().tensor(layer, role).unwrap();
                    let (address, bytes) = if w.kind == 30 {
                        (w.data, u64::from(w.ne0) * u64::from(w.ne1.max(1)) * 2)
                    } else {
                        let b = (0..model.prompt().weights().blocks())
                            .map(|i| model.prompt().weights().block(i).unwrap())
                            .find(|b| b.kind == w.kind)
                            .unwrap();
                        (
                            w.native,
                            u64::from(w.ne0 / b.elements) * u64::from(w.ne1) * u64::from(b.bytes),
                        )
                    };
                    spans.push((address & !4095, (address + bytes).next_multiple_of(4096)));
                }
                spans.sort();
                let mut merged: Vec<(u64, u64)> = Vec::new();
                for (a, b) in spans {
                    if let Some(last) = merged.last_mut().filter(|last| a <= last.1) {
                        last.1 = last.1.max(b);
                    } else {
                        merged.push((a, b));
                    }
                }
                let weight_maps: Vec<_> = merged
                    .into_iter()
                    .map(|(a, b)| owner.map(a, b - a))
                    .collect();
                for rows in 1..=8 {
                    let mut bytes = std::vec![0;crate::flash::arch::GRAPH_BYTES];
                    let n = if shared {
                        crate::flash::arch::decode_shared(&model, layer, &mut bytes)
                    } else {
                        crate::flash::arch::decode_router(&model, layer, &mut bytes)
                    }
                    .unwrap();
                    let graph = Graph::parse(&bytes[..n]).unwrap();
                    let mut offsets = [0; MAX_BUFFERS];
                    let n = graph.layout(rows, &mut offsets).unwrap();
                    let arena = owner.map(0xa000000000, n);
                    let mut maps: Vec<_> = weight_maps.iter().collect();
                    maps.extend([&input, &arena]);
                    let slice = Slice {
                        model: &model,
                        maps: &maps,
                        calls: RefCell::new(Vec::new()),
                    };
                    assert_eq!(
                        graph::compose(
                            &graph,
                            &Ports(&input),
                            layer..layer + 1,
                            1 << if shared {
                                crate::flash::arch::segment::SHARED
                            } else {
                                crate::flash::arch::segment::ROUTE
                            },
                            rows,
                            arena.virtual_address(),
                            core::convert::identity,
                            |op, layer, rows, operands| slice.emit(op, layer, rows, operands),
                        )
                        .unwrap(),
                        if shared { 7 } else { 2 }
                    );
                    let calls = slice.calls.borrow();
                    if shared {
                        check_shared(
                            &model,
                            layer,
                            rows,
                            &calls,
                            input.virtual_address(),
                            arena.virtual_address(),
                            &offsets,
                        );
                        drop(calls);
                        owner.retire(arena);
                        continue;
                    }
                    assert_eq!(calls.len(), 2);
                    let expected = crate::flash::native_mmvf::Projection {
                        input: input.virtual_address(),
                        input_stride: u64::from(g.n),
                        weight: w.data,
                        output: arena.virtual_address() + offsets[0],
                        output_stride: u64::from(g.experts),
                        inputs: g.n,
                        rows,
                    }
                    .parameters()
                    .unwrap();
                    assert_eq!(calls[0].0, expected.bytes());
                    assert_eq!(calls[0].1, [512, 1, 1]);
                    assert_eq!(calls[0].2, [256, 1, 1]);
                    let route = Route {
                        logits: arena.virtual_address() + offsets[0],
                        ids: arena.virtual_address() + offsets[1],
                        weights: arena.virtual_address() + offsets[2],
                        rows,
                    };
                    assert_eq!(calls[1].0, route.parameters().unwrap().bytes());
                    if layer == 0 && [1, 2, 4, 5, 6].contains(&rows) {
                        for (i, kind, pointers) in [
                            (
                                0,
                                "projection",
                                if rows == 1 {
                                    &[0, 8, 16][..]
                                } else {
                                    &[0, 16, 24][..]
                                },
                            ),
                            (1, "route", &[0, 8, 16][..]),
                        ] {
                            let c = source()
                                .as_array()
                                .unwrap()
                                .iter()
                                .find(|c| c["kind"] == kind && c["rows"] == rows)
                                .unwrap();
                            let mut raw: Vec<u8> = c["parameters"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|v| v.as_u64().unwrap() as u8)
                                .collect();
                            for &at in pointers {
                                raw[at..at + 8].copy_from_slice(&calls[i].0[at..at + 8]);
                            }
                            assert_eq!(raw, calls[i].0);
                            assert_eq!(c["grid"], serde_json::json!(calls[i].1));
                            assert_eq!(c["block"], serde_json::json!(calls[i].2));
                        }
                    }
                    drop(calls);
                    owner.retire(arena);
                }
                for weight in weight_maps {
                    owner.retire(weight);
                }
            }
            owner.retire(input);
        })
        .unwrap()
        .join()
        .unwrap();
}

fn check_shared(
    model: &crate::flash::Model<'_>,
    layer: u32,
    rows: u32,
    calls: &[(Vec<u8>, [u32; 3], [u32; 3])],
    mixed: u64,
    arena: u64,
    offsets: &[u64],
) {
    use crate::flash::native_mmvq as native;
    assert_eq!(calls.len(), 7);
    let at = |i: usize| arena + offsets[i];
    let g = model.prompt().weights().geometry().unwrap();
    let mut raw = calls[0].0.clone();
    raw.resize(core::mem::size_of::<native::Quantize>(), 0);
    let q = crate::flash::record::<native::Quantize>(&raw, 0).unwrap();
    assert_eq!((q.input, q.output, q.elements), (mixed, at(0), rows * g.n));
    for (i, role, input, output) in [(1, 29, 0, 1), (2, 30, 0, 2), (4, 31, 3, 4)] {
        let w = model.prompt().weights().tensor(layer, role).unwrap();
        let warp_rows = model
            .prompt()
            .native_mmvq_for(w.kind, rows, w.ne1)
            .unwrap()
            .unwrap();
        assert_eq!(warp_rows, 0);
        let selection = native::Selection::new(
            crate::flash::PromptNativeMmvq {
                kind: w.kind,
                columns: rows,
                outputs: w.ne1,
                warp_rows,
            },
            w.ne0,
        )
        .unwrap();
        let args = selection
            .parameters(
                native::Dot {
                    weights: w.native,
                    input: at(input),
                    output: at(output),
                    inputs: w.ne0,
                    outputs: w.ne1,
                },
                None,
            )
            .unwrap();
        assert_eq!(calls[i].0, args.bytes());
        assert_eq!(calls[i].1, selection.grid);
        assert_eq!(calls[i].2, selection.block);
    }
    let w = model.prompt().weights().tensor(layer, 28).unwrap();
    assert_eq!(w.ne1.max(1), 1);
    let args = crate::flash::native_mmvf::Projection {
        input: mixed,
        input_stride: u64::from(g.n),
        weight: w.data,
        output: at(5),
        output_stride: 1,
        inputs: g.n,
        rows,
    }
    .parameters()
    .unwrap();
    assert_eq!(calls[5].0, args.bytes());
    let mut raw = calls[3].0.clone();
    raw.resize(core::mem::size_of::<SwigluQuantize>(), 0);
    let swiglu = crate::flash::record::<SwigluQuantize>(&raw, 0).unwrap();
    assert_eq!(
        (swiglu.gate, swiglu.up, swiglu.output, swiglu.elements),
        (at(1), at(2), at(3), rows * g.ff)
    );
    let mut raw = calls[6].0.clone();
    raw.resize(core::mem::size_of::<SigmoidScale>(), 0);
    let scale = crate::flash::record::<SigmoidScale>(&raw, 0).unwrap();
    assert_eq!(
        (scale.output, scale.scalar, scale.vectors),
        (at(4), at(5), g.n / 4)
    );
    if layer == 0 && [1, 2, 4, 5, 6].contains(&rows) {
        for (i, pointers) in [
            (0, &[0, 8][..]),
            (1, &[0, 8, 16][..]),
            (2, &[0, 8, 16][..]),
            (3, &[0, 8, 16][..]),
            (4, &[0, 8, 16][..]),
            (
                5,
                if rows == 1 {
                    &[0, 8, 16][..]
                } else {
                    &[0, 16, 24][..]
                },
            ),
            (6, &[0, 8][..]),
        ] {
            let kind = std::format!("shared{i}");
            let original = source()
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["rows"] == rows && v["kind"] == kind)
                .unwrap();
            let mut raw: Vec<u8> = original["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            for &at in pointers {
                raw[at..at + 8].copy_from_slice(&calls[i].0[at..at + 8]);
            }
            assert_eq!(raw, calls[i].0, "{kind}, rows{rows}");
            assert_eq!(original["grid"], serde_json::json!(calls[i].1));
            assert_eq!(original["block"], serde_json::json!(calls[i].2));
        }
    }
}
