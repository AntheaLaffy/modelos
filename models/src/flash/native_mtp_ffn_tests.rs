// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self,
    linear::WeightId,
    native_mmvf, native_mmvq, native_moe, native_mtp_experts,
    program::{self, Call, Registry},
};
use core::cell::{RefCell, UnsafeCell};
use modelos_core::{
    gpu::{
        entry::DriverWindows, execution::Key, launch::LocalStorage, page_tables::Mapping,
        program::Storage,
    },
    image::{BankBinding, FileRange, ProgramPayload},
    memory::{state::transfer::MappedRange, Tier},
    model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS},
    Handle, Work,
};
use std::vec::Vec;
const COMBINE_KEY: &str = "16combine_k10_vec4EPK6float4PKfS4_PS2_l";
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(||{
        let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from kernels.capture.image.ext4 import Ext4
from kernels.capture.image.metadata import source_arguments
from models.flash.weights import draft_weights,Placement,DRAFT,DRAFT_REST
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
m=json.loads(Path(recipe['manifest']).read_text());profile=json.loads(Path(recipe['prefill_state']).read_text())
o=json.loads(Path(m['source_catalog']).with_name('catalog.json').read_text())['objects']
w,_=draft_weights(Ext4(m['source_pack']),o,Placement(m),source_arguments(m['source_run']),profile['draft_qsa'],remaining=True)
t=dict(zip(DRAFT+DRAFT_REST,w));ptr=lambda n:max(t[n][:2])
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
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
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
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
struct Observed {
    role: u32,
    bytes: Vec<u8>,
    grid: [u32; 3],
    block: [u32; 3],
}
struct Trace<'m, 'a, 'image> {
    model: &'m Model<'image>,
    maps: &'m [&'a Mapping],
    calls: RefCell<Vec<Observed>>,
}
impl Trace<'_, '_, '_> {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> Result<()> {
        let r = |i: usize| program::locate(self.maps, o[i].value, o[i].bytes).unwrap();
        let role = |key| self.model.prompt().kernel_role(key).unwrap().unwrap();
        let mut sink = |c: Call<'_>| {
            assert_eq!(c.shared, 0);
            assert!(c.cluster.is_none());
            self.calls.borrow_mut().push(Observed {
                role: c.index,
                bytes: c.parameters.to_vec(),
                grid: c.grid,
                block: c.block,
            });
            Ok(())
        };
        let result = match op {
            "native_quantize" => self.model.native_quantize_calls(
                &native_mmvq::QuantizeInput {
                    inputs: o[2].value as u32,
                    rows,
                    input: r(0),
                    output: r(1),
                },
                role(native_mmvq::QUANTIZE_KEY),
                &[],
                self.maps,
                &mut sink,
            ),
            "native_mmvq" => {
                assert_eq!(o[4].value, 1);
                self.model.native_mmvq_calls(
                    &native_mmvq::Projection {
                        weight: WeightId::Global {
                            role: o[3].value as u32,
                        },
                        rows,
                        input: r(0),
                        interleaved: None,
                        output: r(2),
                    },
                    &[],
                    self.maps,
                    &mut sink,
                )
            }
            "native_mmvf" => {
                assert_eq!(o[3].value, 1);
                self.model.native_mmvf_calls(
                    &native_mmvf::Read {
                        weight: WeightId::Global {
                            role: o[2].value as u32,
                        },
                        rows,
                        input: r(0),
                        output: r(1),
                    },
                    &[],
                    self.maps,
                    &mut sink,
                )
            }
            "native_shared_swiglu" => self.model.native_shared_swiglu_calls(
                &native_moe::SwigluInput {
                    rows,
                    gate: r(0),
                    up: r(1),
                    output: r(2),
                },
                &[],
                self.maps,
                &mut sink,
            ),
            "native_shared_scale" => self.model.native_shared_scale_calls(
                &native_moe::ScaleInput {
                    rows,
                    scalar: r(0),
                    output: r(1),
                },
                &[],
                self.maps,
                &mut sink,
            ),
            "native_router" => self.model.native_router_calls(
                &native_moe::RouterInput {
                    rows,
                    logits: r(0),
                    ids: r(1),
                    weights: r(2),
                },
                &[],
                self.maps,
                &mut sink,
            ),
            "native_mtp_experts" => self.model.native_mtp_experts_calls(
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
                &[],
                self.maps,
                &mut sink,
            ),
            "native_combine" => self.model.native_combine_calls(
                &native_moe::CombineInput {
                    rows,
                    parts: r(0),
                    weights: r(1),
                    shared: r(2),
                    output: r(3),
                    hits: None,
                },
                &[],
                self.maps,
                &mut sink,
            ),
            _ => unreachable!(),
        };
        result.map_err(|_| Error::Invalid)
    }
}
fn assets(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let g = w.geometry().unwrap();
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
        model.prompt=flash::Prompt::parse(catalogue::load()).unwrap();let mut owner=Owner::new();let weights=assets(&model,&mut owner);
        let mixed=owner.map(0xb800000000,2560*4);let mut bytes=std::vec![0;GRAPH_BYTES];let n=draft_ffn(&model,&mut bytes).unwrap();
        let graph=Graph::parse(&bytes[..n]).unwrap();let mut offsets=[0;MAX_BUFFERS];let size=graph.layout(1,&mut offsets).unwrap();
        let arena=owner.map(0xb900000000,size);let mut maps:Vec<_>=weights.iter().collect();maps.extend([&mixed,&arena]);
        let trace=Trace{model:&model,maps:&maps,calls:RefCell::new(Vec::new())};
        assert_eq!(graph::compose(
            &graph,
            &Port(&mixed),
            0..1,
            SEGMENTS,
            1,
            arena.virtual_address(),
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
                    "combine"=>COMBINE_KEY,_=>if c["kind"]=="down" {"24native_small_mmvq_kernelINS1_8Q80BlockELi8ELb1EEEvPKT_PKNS1_8Q81BlockEPfii"} else {"24native_small_mmvq_kernelINS1_8Q80BlockELi8ELb0EEEvPKT_PKNS1_8Q81BlockEPfii"}};
                assert!(name.ends_with(key));assert!(c["name"].as_str().unwrap().ends_with(key));
            }groups+=1;
        }
        assert!(groups>0);std::println!("Original complete MTP FFN sequences: {groups}");
        use draft_ffn_buffer as B;
        assert!(offsets[B::ROUTED_SCALES as usize]>offsets[B::ROUTED_Q80 as usize]);
        assert_ne!(offsets[B::SHARED_Q81 as usize],offsets[B::HIDDEN_Q81 as usize]);
        assert_eq!(graph.buffer(B::COUNTS).unwrap().element,4);
    }).unwrap().join().unwrap();
}

#[test]
fn mtp_ffn_compiles_in_the_common_vocabulary_with_retained_assets_and_segments() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            let cold = catalogue::load();
            model.prompt = flash::Prompt::parse(cold).unwrap();
            let mut owner = Owner::new();
            let weights = assets(&model, &mut owner);
            let mixed = owner.map(0xb800000000, 2560 * 4);
            let mut raw = std::vec![0;GRAPH_BYTES];
            let n = draft_ffn(&model, &mut raw).unwrap();
            let graph = Graph::parse(&raw[..n]).unwrap();
            let size = graph.layout(1, &mut [0; MAX_BUFFERS]).unwrap();
            let arena = owner.map(0xb900000000, size);
            let keys = [
                native_mmvq::QUANTIZE_KEY,
                native_mmvf::key(1).unwrap(),
                native_moe::router_key(1).unwrap(),
                native_moe::SWIGLU_KEY,
                native_moe::SCALE_KEY,
                native_mtp_experts::RESIDENT_KEY,
                native_mtp_experts::QUANTIZE_KEY,
                native_mtp_experts::GU_KEY,
                native_mtp_experts::SWIGLU_KEY,
                native_mtp_experts::DOWN_KEY,
                COMBINE_KEY,
            ];
            let mut extra: Vec<_> = keys
                .iter()
                .map(|k| model.prompt().kernel_role(k).unwrap().unwrap())
                .collect();
            for inputs in [640, 2560] {
                let s = native_mmvq::Selection::new(
                    flash::PromptNativeMmvq {
                        kind: 8,
                        columns: 1,
                        outputs: 2560,
                        warp_rows: 0,
                    },
                    inputs,
                )
                .unwrap();
                extra.push(
                    model
                        .prompt()
                        .kernel_role(s.symbol.as_str())
                        .unwrap()
                        .unwrap(),
                );
            }
            let flash_registry::Modules {
                modules,
                code,
                indices,
                mut templates,
                max_local,
            } = flash_registry::modules_with(&model, &mut owner, &extra);
            let frame = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
            let windows = DriverWindows {
                shared: 0x5000000000,
                local: 0x5800000000,
            };
            let payload = ProgramPayload::new(
                FileRange {
                    offset: model.image().prompt_offset(),
                    bytes: cold.len() as u64,
                },
                cold,
            )
            .unwrap();
            let (entries, functions) = flash_registry::register_payload(
                &model,
                &indices,
                &modules,
                &code,
                &mut templates,
                frame.virtual_address(),
                &windows,
                payload,
            );
            let (_, n) = LocalStorage::requirements(max_local, 512).unwrap();
            let local_map = owner.map(0x6000000000, n);
            let local = LocalStorage {
                address: local_map.virtual_address(),
                bytes: local_map.bytes(),
                bytes_per_thread: max_local,
                tpc_slots: 512,
            };
            let mut maps: Vec<_> = weights.iter().chain(code.iter()).collect();
            maps.extend([&frame, &local_map, &mixed, &arena]);
            let bank = BankBinding::new(modelos_core::memory::Bank::identity(), &[]).unwrap();
            let batch = [Work {
                handle: Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 1,
                position: 7,
                token: 7,
                count: 1,
            }];
            for (segments, count) in [
                (SEGMENTS, 15),
                (1 << segment::SHARED, 7),
                (1 << segment::ROUTE, 2),
                (1 << segment::GROUPS, 5),
                (1 << segment::EXPERTS, 1),
            ] {
                let mut descriptor_bytes = std::vec![0;1<<20];
                let mut push_words = std::vec![0;1024];
                let signal = UnsafeCell::new(0);
                let p = model
                    .compile_graph(
                        &graph,
                        0..1,
                        segments,
                        1,
                        arena.virtual_address(),
                        &Port(&mixed),
                        &[],
                        &[],
                        crate::flash::vocabulary::StateBanks::One(&bank),
                        None,
                        Registry {
                            entries: &entries,
                            functions: &functions,
                        },
                        Storage {
                            descriptors: MappedRange::new(&frame, 0, 1 << 20).unwrap(),
                            descriptor_source: None,
                            descriptor_bytes: &mut descriptor_bytes,
                            push: MappedRange::new(&frame, 1 << 20, 4096).unwrap(),
                            push_words: &mut push_words,
                            signal: MappedRange::new(&frame, (1 << 20) + 4096, 4).unwrap(),
                            signal_cpu: &signal,
                            value: 91,
                            windows: DriverWindows {
                                shared: windows.shared,
                                local: windows.local,
                            },
                            local,
                            timing: None,
                            initialize_context: true,
                        },
                        Key {
                            program: 1,
                            segment: segments,
                            bindings: 1,
                        },
                        &batch,
                        &batch,
                        &maps,
                        &[],
                        crate::flash::vocabulary::MtpRows::all(1),
                    )
                    .unwrap();
                assert_eq!(p.recording().kernels, count);
                assert!(unsafe { p.submission(&maps) }.is_ok());
                assert!(unsafe { p.submission(&maps[..maps.len() - 1]) }.is_err());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
