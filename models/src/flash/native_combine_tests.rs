// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;

fn source() -> &'static serde_json::Value {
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
 for ident in ('add_hits_kernel','combine_k10_vec4'):
  call=next(v for v in a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(256))) if ident in v['name'])
  pub=next(v for v in p['publications'] if v['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  out.append(dict(rows=rows,name=call['name'],parameters=list(raw),layout=call['layout'],grid=call['grid'],block=call['block'],hit=ident=='add_hits_kernel'))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}
#[test]
fn native_combine_argument_data_keeps_original_hit_add_and_vector_sum() {
    assert_eq!(core::mem::size_of::<AddHits>(), 40);
    assert_eq!(core::mem::size_of::<Combine>(), 40);
    let calls = source().as_array().unwrap();
    assert_eq!(calls.len(), 10);
    for call in calls {
        let mut raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let original = raw.len();
        raw.resize(40, 0);
        if call["hit"] == true {
            let args = crate::flash::record::<AddHits>(&raw, 0).unwrap();
            assert_eq!(args.parameters().bytes(), &raw[..original]);
            assert_eq!(args.width, 2560);
            assert!(call["name"].as_str().unwrap().ends_with(ADD_KEY));
            assert_eq!(
                call["grid"],
                serde_json::json!([8, call["rows"].as_u64().unwrap() * 10, 1])
            );
            assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
        } else {
            let args = crate::flash::record::<Combine>(&raw, 0).unwrap();
            assert_eq!(args.parameters().bytes(), &raw[..original]);
            assert_eq!(args.vectors, 640);
            assert!(call["name"].as_str().unwrap().ends_with(COMBINE_KEY));
            assert_eq!(call["grid"], serde_json::json!([5, call["rows"], 1]));
            assert_eq!(call["block"], serde_json::json!([128, 1, 1]));
        }
        for (i, field) in call["layout"].as_array().unwrap().iter().enumerate() {
            assert_eq!(field[1], serde_json::json!(i * 8));
            assert_eq!(
                field[2],
                serde_json::json!(if call["hit"] == true && i == 4 { 4 } else { 8 })
            );
        }
    }
}
#[test]
fn native_combine_graph_preserves_hit_to_parts_dependency_and_shared_sum() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = support::Owner::new();
            use crate::flash::vocabulary as V;
            let ports: Vec<_> = [
                (V::ROUTED_OUTPUT, 80 * 2560 * 4),
                (V::NATIVE_ROUTE_WEIGHTS, 80 * 4),
                (V::NATIVE_SHARED, 8 * 2560 * 4),
                (V::NATIVE_HITS, 80 * 2560 * 4),
                (V::NATIVE_HIT_DESTINATIONS, 80 * 4),
                (V::NATIVE_HIT_COUNT, 4),
            ]
            .into_iter()
            .enumerate()
            .map(|(i, (role, bytes))| (role, owner.map(0xda00000000 + i as u64 * (2 << 20), bytes)))
            .collect();
            struct Ports<'a>(&'a [(u32, Mapping)]);
            impl Places for Ports<'_> {
                fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                    let m = &self.0.iter().find(|(r, _)| *r == role).unwrap().1;
                    Ok((m.virtual_address(), m.bytes()))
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
                    _: u32,
                    rows: u32,
                    o: &[Resolved],
                ) -> modelos_core::Result<()> {
                    assert_eq!(op, "native_combine");
                    let range = |i: usize| {
                        crate::flash::program::locate(self.maps, o[i].value, o[i].bytes).unwrap()
                    };
                    self.model
                        .native_combine_calls(
                            &CombineInput {
                                rows,
                                parts: range(0),
                                weights: range(1),
                                shared: range(2),
                                output: range(3),
                                hits: if o[4].value != 0 {
                                    Some(Hits {
                                        output: range(5),
                                        destinations: range(6),
                                        count: range(7),
                                    })
                                } else {
                                    None
                                },
                            },
                            &[],
                            self.maps,
                            &mut |c: crate::flash::program::Call<'_>| {
                                self.calls.borrow_mut().push((
                                    c.parameters.to_vec(),
                                    c.grid,
                                    c.block,
                                ));
                                Ok(())
                            },
                        )
                        .map_err(|_| modelos_core::Error::Invalid)
                }
            }
            for layer in [0, 47] {
                for rows in 1..=8 {
                    for hits in [false, true] {
                        let mut bytes = std::vec![0;crate::flash::arch::GRAPH_BYTES];
                        let n = crate::flash::arch::decode_combine(&model, layer, hits, &mut bytes)
                            .unwrap();
                        let graph = Graph::parse(&bytes[..n]).unwrap();
                        let mut offsets = [0; MAX_BUFFERS];
                        let arena =
                            owner.map(0xdc00000000, graph.layout(rows, &mut offsets).unwrap());
                        let mut maps: Vec<_> = ports.iter().map(|(_, m)| m).collect();
                        maps.push(&arena);
                        let slice = Slice {
                            model: &model,
                            maps: &maps,
                            calls: RefCell::new(Vec::new()),
                        };
                        assert_eq!(
                            graph::compose(
                                &graph,
                                &Ports(&ports),
                                layer..layer + 1,
                                1 << crate::flash::arch::segment::EXPERTS,
                                rows,
                                arena.virtual_address(),
                                core::convert::identity,
                                |op, layer, rows, operands| slice.emit(op, layer, rows, operands),
                            )
                            .unwrap(),
                            1
                        );
                        let calls = slice.calls.borrow();
                        assert_eq!(calls.len(), if hits { 2 } else { 1 });
                        let last = calls.last().unwrap();
                        let sum = crate::flash::record::<Combine>(&last.0, 0).unwrap();
                        assert_eq!(sum.parts, ports[0].1.virtual_address());
                        assert_eq!(sum.weights, ports[1].1.virtual_address());
                        assert_eq!(sum.shared, ports[2].1.virtual_address());
                        assert_eq!(sum.output, arena.virtual_address() + offsets[0]);
                        assert_eq!(sum.vectors, 640);
                        assert_eq!(last.1, [5, rows, 1]);
                        assert_eq!(last.2, [128, 1, 1]);
                        if hits {
                            let mut raw = calls[0].0.clone();
                            raw.resize(40, 0);
                            let add = crate::flash::record::<AddHits>(&raw, 0).unwrap();
                            assert_eq!(add.parts, sum.parts);
                            assert_eq!(add.hits, ports[3].1.virtual_address());
                            assert_eq!(add.destinations, ports[4].1.virtual_address());
                            assert_eq!(add.count, ports[5].1.virtual_address());
                            assert_eq!(add.width, 2560);
                            assert_eq!(calls[0].1, [8, rows * 10, 1]);
                            assert_eq!(calls[0].2, [256, 1, 1]);
                        }
                        drop(calls);
                        owner.retire(arena);
                    }
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
