// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self, arch::segment, mtp::tensor as W, vocabulary as V,
    linear::WeightId,
    native_mmvf, native_mmvq, native_moe, native_mtp_experts,
    program::Command,
};
use core::cell::RefCell;
use modelos_core::{
    gpu::page_tables::Mapping,
    model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS},
};
use std::vec::Vec;
const COMBINE_KEY: u32 = 279;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(||{
        crate::flash::runtime::tests::original_capture(r#"
from kernels.capture.image.ext4 import Ext4
from kernels.capture.image.metadata import source_arguments
from models.flash.weights import draft_weights,Placement,DRAFT,DRAFT_REST
m=json.loads(Path(recipe['manifest']).read_text());profile=json.loads(Path(recipe['prefill_state']).read_text())
o=json.loads(Path(m['source_catalog']).with_name('catalog.json').read_text())['objects']
w,_=draft_weights(Ext4(m['source_pack']),o,Placement(m),source_arguments(m['source_run']),profile['draft_qsa'],remaining=True)
t=dict(zip(DRAFT+DRAFT_REST,w));ptr=lambda n:max(t[n][:2])
def kind(c):
 n,v=c['name'],c['values']
 if v is None:return None
 if 'native_quantize_q8_1_kernel' in n:return 'q81'
 if 'native_small_mmvq_kernel' in n:
  for k,p in [('gate','mlp.shared_expert.gate_proj.weight'),('up','mlp.shared_expert.up_proj.weight'),('down','mlp.shared_expert.down_proj.weight')]:
   if v[0]==ptr(p):return k
 if 'native_swiglu_quantize_q8_1_kernel' in n:return 'swiglu'
 if 'bf16_f32_mmvf_kernel' in n:
  if v[1]==ptr('mlp.shared_expert_gate.weight'):return 'scalar'
  if v[1]==ptr('mlp.gate.weight'):return 'router'
 if 'sigmoid_scale_rows_vec4_kernel' in n:return 'scale'
 if '5routeEPKfPiPf' in n:return 'route'
 for k,s in [('resident','group_resident_kernel'),('quant','27quantize_q8_0_scaled_kernel'),('gu','gu_grouped_t_kernel'),('swiglu0','swiglu_quantize_q8_0_scaled_kernel'),('down0','down_grouped_t_kernel'),('combine','combine_k10_vec4')]:
  if s in n:return k
expected=['q81','gate','up','swiglu','down','scalar','scale','router','route','resident','quant','gu','swiglu0','down0','combine']
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-draft-'):continue
 cs=a.invocations(p['name'],tolerate_missing=True)
 for i,c in enumerate(cs):
  if kind(c)!='gate' or i==0 or kind(cs[i-1])!='q81':continue
  group=[]
  for d in cs[i-1:]:
   k=kind(d)
   if k is None:break
   pub=next(v for v in p['publications'] if v['seq']==d['publication'])
   size=max(at+n for _,at,n in d['layout']);raw=a.parameter_bytes(pub,d['constant0']+0x380,size)
   group.append(dict(kind=k,name=d['name'],parameters=list(raw),grid=d['grid'],block=d['block']))
   if k=='combine':break
  if [c['kind'] for c in group]==expected:out.append(group)
print(json.dumps(out))
"#)
    })
}
struct Port<'a>(&'a Mapping);
impl Places for Port<'_> {
    fn weight(&self, _: u32, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        assert_eq!(role, V::GDN_MIXED);
        Ok((self.0.virtual_address(), self.0.bytes()))
    }
}
use crate::flash::runtime::tests::{ObservedCall as Observed, observe_call as observe};
struct Trace<'m, 'a, 'image> {
    model: &'m Model<'image>,
    registry: crate::flash::program::Registry<'m>,
    maps: &'m [&'a Mapping],
    calls: RefCell<Vec<Observed>>,
}
impl Trace<'_, '_, '_> {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> Result<()> {
        let registry = self.registry;
        let r = |i: usize| modelos_core::image::retained_range(self.maps, o[i].value, o[i].bytes).unwrap();
        let role = |key| self.model.entry(registry, key).unwrap();
        let mut sink = |c: Command<'_>| {
            let crate::flash::program::Command::Kernel { role: (_, cluster, ..), parameters, grid, block, shared } = c else { panic!("kernel") };
            assert_eq!(shared, 0);
            assert!(cluster.is_none());
            self.calls.borrow_mut().push(observe(self.model, c));
            Ok(())
        };
        let result = match op {
            "native_quantize" => self.model.native_quantize_calls(&native_mmvq::QuantizeInput {
                    inputs: o[2].value as u32,
                    rows,
                    input: r(0),
                    output: r(1),
                },
                role(native_mmvq::QUANTIZE_KEY),
                &mut sink,
            ),
            "native_mmvq" => {
                assert_eq!(o[4].value, 1);
                self.model.native_mmvq_calls(registry,
                    &native_mmvq::Projection {
                        weight: WeightId::Global {
                            role: o[3].value as u32,
                        },
                        rows,
                        input: r(0),
                        interleaved: None,
                        output: r(2),
                    },
                    self.maps,
                    &mut sink,
                )
            }
            "native_mmvf" => {
                assert_eq!(o[3].value, 1);
                self.model.native_mmvf_calls(registry,
                    &native_mmvf::Read {
                        weight: WeightId::Global {
                            role: o[2].value as u32,
                        },
                        rows,
                        input: r(0),
                        output: r(1),
                    },
                    self.maps,
                    &mut sink,
                )
            }
            "native_shared_swiglu" => self.model.native_shared_swiglu_calls(registry,
                &native_moe::SwigluInput {
                    rows,
                    gate: r(0),
                    up: r(1),
                    output: r(2),
                },
                &mut sink,
            ),
            "native_shared_scale" => self.model.native_shared_scale_calls(registry,
                &native_moe::ScaleInput {
                    rows,
                    scalar: r(0),
                    output: r(1),
                },
                &mut sink,
            ),
            "native_router" => self.model.native_router_calls(registry,
                &native_moe::RouterInput {
                    rows,
                    logits: r(0),
                    ids: r(1),
                    weights: r(2),
                },
                &mut sink,
            ),
            "native_mtp_experts" => self.model.native_mtp_experts_calls(registry,
                &native_mtp_experts::Buffers {
                    rows,
                    mixed: r(0),
                    ids: r(1),
                    tables: native_moe::GroupTables {
                        pointers: r(2),
                        starts: r(3),
                        counts: r(4),
                        tokens: r(5),
                        destinations: r(6),
                    },
                    input_blocks: r(7),
                    input_scales: r(8),
                    scratch: r(9),
                    parts: r(10),
                },
                self.maps,
                &mut sink,
            ),
            "native_combine" => {
                let calls = V::tests::observe(&V::Vocabulary {
                    model: self.model, registry, operands: self.maps,
                    banks: V::BankGroups::new(&[], rows), plans: &[], positions: None, input: None, patch_copies: false,
                }, op, 0, rows, o, COMBINE_KEY);
                self.calls.borrow_mut().extend(calls);
                Ok(())
            }
            _ => unreachable!(),
        };
        result.map_err(|_| Error::Invalid)
    }
}
fn assets(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let g = w.geometry();
    let first = w.draft_tensor(W::EMBEDDING).unwrap().native;
    let last = w.draft_tensor(W::HIDDEN_NORM).unwrap().data + u64::from(g.n) * u64::from(g.hc) * 4;
    let pool = w.draft_experts().unwrap();
    std::vec![
        owner.map(first, last - first),
        owner.map(pool.data, u64::from(pool.ne0))
    ]
}
const SEGMENTS: u32 = (1 << segment::SHARED)
    | (1 << segment::ROUTE)
    | (1 << segment::GROUPS)
    | (1 << segment::EXPERTS);

#[test]
fn mtp_ffn_graph_connects_original_router_shared_and_resident_s2_calls() {
    std::thread::Builder::new().stack_size(16<<20).spawn(||{
        let data=flash::runtime::tests::physical_parts().unwrap();let mut model=Model::parse(&data).unwrap();
        model.prompt=flash::Prompt::parse(catalogue::load()).unwrap();
        crate::flash::runtime::tests::with_entries(&model, |registry| {
            let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
            let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
            unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
            let mut owner=Owner::new();let weights=assets(&model,&mut owner);
            let mixed=owner.map(0xb800000000,2560*4);
            let graph=Graph::parse(model.architecture(9 + 2 * model.prompt().weights().geometry().layers).unwrap()).unwrap();let mut offsets=[0;MAX_BUFFERS];let size=graph.layout(1,&mut offsets).unwrap();
            let arena=owner.map(0xb900000000,size);let mut maps:Vec<_>=weights.iter().collect();maps.extend([&mixed,&arena]);
            let trace=Trace{model:&model,registry,maps:&maps,calls:RefCell::new(Vec::new())};
            assert_eq!(graph::compose(
                &graph,
                &Port(&mixed),
                0..1,
                SEGMENTS,
                1,
                (arena.virtual_address(), &offsets),
                core::convert::identity,
                |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
            ).unwrap(),11);
            let actual=trace.calls.borrow();assert_eq!(actual.len(),15);let mut groups=0;
            for group in source().as_array().unwrap() {
                for (a,c) in actual.iter().zip(group.as_array().unwrap()) {
                    let mut raw:Vec<u8>=serde_json::from_value(c["parameters"].clone()).unwrap();
                    let ptrs:&[usize]=match c["kind"].as_str().unwrap() {
                        "q81"|"scale"=>&[0,8],"gate"|"up"|"down"=>&[8,16],"swiglu"|"route"=>&[0,8,16],
                        "scalar"|"router"=>&[0,16],"resident"=>&[0,32,40,48,56,64],"quant"=>&[0,8,16],
                        "gu"|"down0"=>&[0,8,16,24,32,40,48],"swiglu0"=>&[0,16,24],"combine"=>&[0,8,16,24],_=>unreachable!(),
                    };
                    for &at in ptrs {raw[at..at+8].copy_from_slice(&a.bytes[at..at+8]);}
                    assert_eq!(raw,a.bytes,"{}",c["kind"]);assert_eq!(c["grid"],serde_json::json!(a.grid));assert_eq!(c["block"],serde_json::json!(a.block));
                    let name=model.prompt().kernel(a.role).unwrap().unwrap().name;
                    let key=match c["kind"].as_str().unwrap() {"q81"=>native_mmvq::QUANTIZE_KEY,"swiglu"=>native_moe::SWIGLU_KEY,"scale"=>native_moe::SCALE_KEY,
                        "scalar"|"router"=>native_mmvf::key(1).unwrap(),"route"=>native_moe::router_key(1).unwrap(),"resident"=>native_mtp_experts::RESIDENT_KEY,
                        "quant"=>native_mtp_experts::QUANTIZE_KEY,"gu"=>native_mtp_experts::GU_KEY,"swiglu0"=>native_mtp_experts::SWIGLU_KEY,"down0"=>native_mtp_experts::DOWN_KEY,
                        "combine"=>COMBINE_KEY,_=>if c["kind"]=="down" {225} else {224}};
                    assert!(name.ends_with(crate::flash::runtime::tests::kernel_name(key)));assert!(c["name"].as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(key)));
                }groups+=1;
            }
            assert!(groups>0);std::println!("Original complete MTP FFN sequences: {groups}");
            assert!(offsets[15]>offsets[14]);
            assert_ne!(offsets[3],offsets[6]);
            assert_eq!(graph.buffer(11).element,4);
        });
    }).unwrap().join().unwrap();
}
