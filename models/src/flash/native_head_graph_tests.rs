// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self, arch, linear::WeightId, native_hc, native_mmvq,
    program::{self, Registry},
};
use core::cell::{RefCell, UnsafeCell};
use modelos_core::{
    Work,
    gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage},
};
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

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
for rows in [1,2,4,5,6]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 for v in a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(p['qmds']-12,p['qmds']))):
  name=v['name']
  if 'native_quantize_q8_1_kernel' in name:kind='quantize'
  elif 'native_q8_1_interleave_kernel' in name:kind='interleave'
  elif 'native_q6_k_mmvq_kernel' in name or 'native_mmvq_il_kernel' in name and 'IlQ6K' in name:kind='dot'
  elif 'sampler_greedy_cluster_kernel' in name:kind='pick'
  else:continue
  pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
  size=max(at+n for _,at,n in v['layout'])
  raw=a.parameter_bytes(pub,v['constant0']+0x380,size)
  out.append(dict(rows=rows,kind=kind,name=name,parameters=list(raw),layout=v['layout'],grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}

struct Ports<'a>(&'a Mapping);
impl Places for Ports<'_> {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        assert_eq!(role, flash::vocabulary::MTP_RESIDUAL);
        Ok((self.0.virtual_address(), self.0.bytes()))
    }
}
struct Observed {
    role: u32,
    parameters: Vec<u8>,
    grid: [u32; 3],
    block: [u32; 3],
    cluster: Option<modelos_core::gpu::launch::Cluster>,
}
struct Slice<'m, 'a, 'image> {
    model: &'m Model<'image>,
    maps: &'m [&'a Mapping],
    calls: RefCell<Vec<Observed>>,
}
impl Slice<'_, '_, '_> {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> modelos_core::Result<()> {
        let range = |i: usize| program::locate(self.maps, o[i].value, o[i].bytes).unwrap();
        let role = |key| self.model.prompt().kernel_role(key).unwrap().unwrap();
        let mut sink = |c: Call<'_>| {
            self.calls.borrow_mut().push(Observed {
                role: c.index,
                parameters: c.parameters.to_vec(),
                grid: c.grid,
                block: c.block,
                cluster: c.cluster,
            });
            Ok(())
        };
        let result = match op {
            "native_head_mix" => self.model.native_head_mix_calls(
                &Mix {
                    rows,
                    residual: range(0),
                    low: range(1),
                    scales: range(2),
                    mixed: range(3),
                    scratch: range(4),
                },
                &[],
                self.maps,
                &mut sink,
            ),
            "native_quantize" => self.model.native_quantize_calls(
                &native_mmvq::QuantizeInput {
                    rows,
                    inputs: o[2].value as u32,
                    input: range(0),
                    output: range(1),
                },
                role(native_mmvq::QUANTIZE_KEY),
                &[],
                self.maps,
                &mut sink,
            ),
            "native_interleave" if rows == 1 => Ok(()),
            "native_interleave" => self.model.native_interleave_calls(
                &native_mmvq::InterleaveInput {
                    rows,
                    inputs: o[2].value as u32,
                    input: range(0),
                    output: range(1),
                },
                role(native_mmvq::INTERLEAVE_KEY),
                &[],
                self.maps,
                &mut sink,
            ),
            "native_mmvq" => {
                assert_eq!(o[4].value, 1, "head uses the typed global matrix");
                self.model.native_mmvq_calls(
                    &native_mmvq::Projection {
                        rows,
                        weight: WeightId::Global {
                            role: o[3].value as u32,
                        },
                        input: range(0),
                        interleaved: Some(range(1)),
                        output: range(2),
                    },
                    &[],
                    self.maps,
                    &mut sink,
                )
            }
            "native_greedy" => self.model.native_greedy_calls(
                &Pick {
                    rows,
                    logits: range(0),
                    ids: range(1),
                    vocabulary: o[2].value as u32,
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

fn weights(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let mut spans = Vec::new();
    for role in 1..=3 {
        let t = w.global(role).unwrap();
        let n = u64::from(t.ne0) * u64::from(t.ne1.max(1)) * if t.kind == 0 { 4 } else { 2 };
        spans.push((t.data & !4095, (t.data + n).next_multiple_of(4096)));
    }
    let h = w.head_tensor(Tensor::Full).unwrap();
    let b = (0..w.blocks())
        .map(|i| w.block(i).unwrap())
        .find(|b| b.kind == h.kind)
        .unwrap();
    let n = u64::from(h.ne0 / b.elements) * u64::from(h.ne1) * u64::from(b.bytes);
    spans.push((h.native & !4095, (h.native + n).next_multiple_of(4096)));
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut().filter(|last| lo <= last.1) {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
        .into_iter()
        .map(|(lo, hi)| owner.map(lo, hi - lo))
        .collect()
}

#[test]
fn full_native_head_connects_original_calls_and_preserves_residuals() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use arch::decode_head_buffer as B;
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = Owner::new();
            let weights = weights(&model, &mut owner);
            let residual = owner.map(0xb800000000, 8 * 10240 * 4);
            let mut bytes = std::vec![0;arch::GRAPH_BYTES];
            let n = arch::decode_head(&model, &mut bytes).unwrap();
            let graph = Graph::parse(&bytes[..n]).unwrap();
            for rows in 1..=8 {
                let mut offsets = [0; MAX_BUFFERS];
                let n = graph.layout(rows, &mut offsets).unwrap();
                let arena = owner.map(0xa000000000, n);
                let mut maps: Vec<_> = weights.iter().collect();
                maps.extend([&residual, &arena]);
                let slice = Slice {
                    model: &model,
                    maps: &maps,
                    calls: RefCell::new(Vec::new()),
                };
                assert_eq!(
                    graph::compose(
                        &graph,
                        &Ports(&residual),
                        0..1,
                        1 << arch::segment::HEAD,
                        rows,
                        arena.virtual_address(),
                        core::convert::identity,
                        |op, layer, rows, operands| slice.emit(op, layer, rows, operands),
                    )
                    .unwrap(),
                    5
                );
                let calls = slice.calls.borrow();
                assert_eq!(calls.len(), if rows == 1 { 5 } else { 6 });
                for i in 0..rows as usize {
                    let r = flash::record::<native_hc::Row>(
                        &calls[0].parameters,
                        (i * native_hc::ROW_BYTES) as u64,
                    )
                    .unwrap();
                    assert!(!r.apply);
                    assert_eq!(
                        (r.inject, r.previous_output, r.previous_injection),
                        (0, 0, 0)
                    );
                    assert_eq!(
                        r.mixed,
                        arena.virtual_address() + offsets[B::MIXED as usize] + i as u64 * 2560 * 4
                    );
                }
                let pick = flash::record::<Greedy>(&calls.last().unwrap().parameters, 0).unwrap();
                assert_eq!(
                    (pick.vocabulary, pick.logits, pick.ids),
                    (
                        248320,
                        arena.virtual_address() + offsets[B::LOGITS as usize],
                        arena.virtual_address() + offsets[B::IDS as usize]
                    )
                );
                assert_eq!(calls.last().unwrap().cluster.unwrap().dimensions, [8, 1, 1]);
                if [1, 2, 4, 5, 6].contains(&rows) {
                    let expected: Vec<_> = source()
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|c| c["rows"] == rows)
                        .collect();
                    assert_eq!(expected.len(), calls.len() - 2);
                    for (expected, actual) in expected.into_iter().zip(&calls[2..]) {
                        assert_eq!(
                            model.prompt().kernel(actual.role).unwrap().unwrap().name,
                            expected["name"].as_str().unwrap()
                        );
                        let mut raw: Vec<u8> =
                            serde_json::from_value(expected["parameters"].clone()).unwrap();
                        let pointers: &[usize] = match expected["kind"].as_str().unwrap() {
                            "quantize" => &[0, 8],
                            "interleave" => &[0, 8, 16, 24],
                            "dot" if rows == 1 => &[8, 16],
                            "dot" => &[8, 16, 24],
                            "pick" => &[0, 16],
                            _ => unreachable!(),
                        };
                        for &at in pointers {
                            raw[at..at + 8].copy_from_slice(&actual.parameters[at..at + 8]);
                        }
                        for field in expected["layout"].as_array().unwrap() {
                            let at = field[1].as_u64().unwrap() as usize;
                            let n = field[2].as_u64().unwrap() as usize;
                            assert_eq!(&raw[at..at + n], &actual.parameters[at..at + n]);
                        }
                        let grid = if expected["kind"] == "pick" {
                            [1, rows, 1]
                        } else {
                            actual.grid
                        };
                        assert_eq!(expected["grid"], serde_json::json!(grid));
                        assert_eq!(expected["block"], serde_json::json!(actual.block));
                    }
                }
                drop(calls);
                drop(slice);
                drop(maps);
                owner.retire(arena);
            }
            owner.retire(residual);
            for w in weights {
                owner.retire(w);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn full_head_compiles_through_original_entry_registry_and_retains_mappings() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use modelos_core::image::{BankBinding, FileRange, ProgramPayload};
            use modelos_core::{gpu::program::Storage, memory::Tier, Handle};
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = Owner::new();
            let weights = weights(&model, &mut owner);
            let mut extra = Vec::new();
            let prompt = model.prompt();
            let head = prompt.weights().head_tensor(Tensor::Full).unwrap();
            for rows in 1..=8 {
                let selection = native_mmvq::Selection::new(
                    flash::PromptNativeMmvq {
                        kind: head.kind,
                        columns: rows,
                        outputs: head.ne1,
                        warp_rows: prompt
                            .native_mmvq_for(head.kind, rows, head.ne1)
                            .unwrap()
                            .unwrap(),
                    },
                    head.ne0,
                )
                .unwrap();
                for key in [
                    native_hc::down_key(rows).unwrap(),
                    native_hc::up_key(rows).unwrap(),
                    native_mmvq::QUANTIZE_KEY,
                    native_mmvq::INTERLEAVE_KEY,
                    selection.symbol.as_str(),
                    GREEDY_KEY,
                ] {
                    extra.push(prompt.kernel_role(key).unwrap().unwrap());
                }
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
                    bytes: catalogue::load().len() as u64,
                },
                catalogue::load(),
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
            let residual = owner.map(0xb800000000, 8 * 10240 * 4);
            let mut bytes = std::vec![0;arch::GRAPH_BYTES];
            let n = arch::decode_head(&model, &mut bytes).unwrap();
            let graph = Graph::parse(&bytes[..n]).unwrap();
            let bank = BankBinding::new(modelos_core::memory::Bank::identity(), &[]).unwrap();
            for rows in 1..=8 {
                let n = graph.layout(rows, &mut [0; MAX_BUFFERS]).unwrap();
                let arena = owner.map(0xa000000000, n);
                let mut operands: Vec<_> = weights.iter().chain(code.iter()).collect();
                operands.extend([&frame, &local_map, &residual, &arena]);
                let work = [Work {
                    handle: Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position: 7,
                    token: 7,
                    count: rows,
                }];
                let mut stage = std::vec![0;1<<20];
                let mut push = std::vec![0;1024];
                let signal = UnsafeCell::new(0);
                let p = model
                    .compile_graph(
                        &graph,
                        0..1,
                        1 << arch::segment::HEAD,
                        rows,
                        arena.virtual_address(),
                        &Ports(&residual),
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
                            descriptor_bytes: &mut stage,
                            push: MappedRange::new(&frame, 1 << 20, 4096).unwrap(),
                            push_words: &mut push,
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
                            segment: rows,
                            bindings: 1,
                        },
                        &work,
                        &work,
                        &operands,
                        &[],
                        crate::flash::vocabulary::MtpRows::all(rows),
                    )
                    .unwrap();
                assert_eq!(p.recording().kernels, if rows == 1 { 5 } else { 6 });
                assert!(unsafe { p.submission(&operands) }.is_ok());
                assert!(unsafe { p.submission(&operands[..operands.len() - 1]) }.is_err());
                drop(p);
                drop(operands);
                owner.retire(arena);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
