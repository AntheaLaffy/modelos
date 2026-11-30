// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved};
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
 ordinals=set(range(256))|set(range(p['qmds']-256,p['qmds']))
 for call in a.invocations(p['name'],tolerate_missing=True,ordinals=ordinals):
  if 'native_gr_postops_cu' not in call['name'] or '4postE' not in call['name']:continue
  pub=next(v for v in p['publications'] if v['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  out.append(dict(rows=rows,name=call['name'],parameters=list(raw),layout=call['layout'],grid=call['grid'],block=call['block']))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}
#[test]
fn native_boundary_write_matches_original_post_at_both_boundaries() {
    assert_eq!(core::mem::size_of::<Post>(), 48);
    let calls = source().as_array().unwrap();
    assert_eq!(calls.len(), 10);
    for call in calls {
        let mut raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let bytes = raw.len();
        assert_eq!(bytes, 44);
        raw.resize(48, 0);
        let args = crate::flash::record::<Post>(&raw, 0).unwrap();
        assert_eq!(args.parameters().bytes(), &raw[..bytes]);
        assert_eq!(args.residual, args.output);
        assert_eq!(
            (args.width, args.streams, args.scale),
            (2560, 4, 0.25f32.to_bits())
        );
        assert!(call["name"].as_str().unwrap().ends_with(POST_KEY));
        assert_eq!(call["grid"], serde_json::json!([40, call["rows"], 1]));
        assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
        for (i, p) in call["layout"].as_array().unwrap().iter().enumerate() {
            assert_eq!(
                p[1],
                serde_json::json!(if i < 4 { i * 8 } else { 32 + (i - 4) * 4 })
            );
            assert_eq!(p[2], serde_json::json!(if i < 4 { 8 } else { 4 }));
        }
    }
}
#[test]
fn native_boundary_graph_writes_residual_in_place_with_four_wide_injection() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = support::Owner::new();
            let residual = owner.map(0xde00000000, 8 * 4 * 2560 * 4);
            let value = owner.map(0xde01000000, 8 * 2560 * 4);
            let injection = owner.map(0xde02000000, 8 * 4 * 4);
            let maps = [&residual, &value, &injection];
            struct Ports<'a>([&'a Mapping; 3]);
            impl Places for Ports<'_> {
                fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                    use crate::flash::vocabulary as V;
                    let m = self.0[match role {
                        V::NATIVE_RESIDUAL => 0,
                        V::NATIVE_BLOCK_OUTPUT => 1,
                        V::NATIVE_INJECTION => 2,
                        _ => unreachable!(),
                    }];
                    Ok((m.virtual_address(), m.bytes()))
                }
            }
            struct Slice<'m, 'a, 'image> {
                model: &'m Model<'image>,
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
                    assert_eq!(op, "native_hc_write");
                    let range =
                        |i: usize| program::locate(self.maps, o[i].value, o[i].bytes).unwrap();
                    self.model
                        .native_hc_write_calls(
                            &Write {
                                rows,
                                residual: range(0),
                                value: range(1),
                                injection: range(2),
                            },
                            &[],
                            self.maps,
                            &mut |c| {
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
                    let mut bytes = std::vec![0;crate::flash::arch::GRAPH_BYTES];
                    let n = crate::flash::arch::decode_boundary_write(&model, layer, &mut bytes)
                        .unwrap();
                    let graph = Graph::parse(&bytes[..n]).unwrap();
                    assert_eq!(graph.buffers(), 0);
                    let slice = Slice {
                        model: &model,
                        maps: &maps,
                        calls: RefCell::new(Vec::new()),
                    };
                    assert_eq!(
                        graph::compose(
                            &graph,
                            &Ports(maps),
                            layer..layer + 1,
                            1 << crate::flash::arch::segment::EXPERTS,
                            rows,
                            0,
                            core::convert::identity,
                            |op, layer, rows, operands| slice.emit(op, layer, rows, operands),
                        )
                        .unwrap(),
                        1
                    );
                    let calls = slice.calls.borrow();
                    assert_eq!(calls.len(), 1);
                    let mut raw = calls[0].0.clone();
                    raw.resize(48, 0);
                    let p = crate::flash::record::<Post>(&raw, 0).unwrap();
                    assert_eq!(p.residual, residual.virtual_address());
                    assert_eq!(p.output, p.residual);
                    assert_eq!(p.value, value.virtual_address());
                    assert_eq!(p.injection, injection.virtual_address());
                    assert_eq!((p.width, p.streams, p.scale), (2560, 4, 0.25f32.to_bits()));
                    assert_eq!(calls[0].1, [40, rows, 1]);
                    assert_eq!(calls[0].2, [256, 1, 1]);
                    let mut work = Write {
                        rows,
                        residual: MappedRange::new(&residual, 0, residual.bytes()).unwrap(),
                        value: MappedRange::new(&value, 0, value.bytes()).unwrap(),
                        injection: MappedRange::new(&injection, 0, injection.bytes()).unwrap(),
                    };
                    let mut noop =
                        |_: Call<'_>| -> Result<()> { panic!("invalid boundary write emitted") };
                    assert!(model
                        .native_hc_write_calls(&work, &[], &maps[..2], &mut noop)
                        .is_err());
                    assert!(model
                        .native_hc_write_calls(&work, &[work.residual], &maps, &mut noop)
                        .is_err());
                    work.injection =
                        MappedRange::new(&injection, 0, u64::from(rows) * 16 - 4).unwrap();
                    assert!(model
                        .native_hc_write_calls(&work, &[], &maps, &mut noop)
                        .is_err());
                    work.injection = work.residual;
                    assert!(model
                        .native_hc_write_calls(&work, &[], &maps, &mut noop)
                        .is_err());
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
