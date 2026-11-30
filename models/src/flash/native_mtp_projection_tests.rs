// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self,
    mtp::tensor as W,
    program::{Program, Registry},
    Model,
};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage},
    image::{FileRange, ProgramPayload},
    memory::Tier,
    Handle, Work,
};
use std::{collections::BTreeSet, vec::Vec};
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

#[test]
fn solo_mtp_q8_projections_keep_original_plain_abi_and_geometry() {
    let output=std::process::Command::new("python3").current_dir("/workspaces/repository")
        .arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-'):continue
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or 'native_small_mmvq_kernelINS1_8Q80Block' not in c['name']:continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,32)
  out.append(dict(name=c['name'],values=c['values'],parameters=list(raw),grid=c['grid'],block=c['block']))
print(json.dumps(out))
"#).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let calls: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let mut shapes = BTreeSet::new();
    for c in calls.as_array().unwrap() {
        let v: Vec<u64> = serde_json::from_value(c["values"].clone()).unwrap();
        let dot = Dot {
            weights: v[0],
            input: v[1],
            output: v[2],
            inputs: v[3] as u32,
            outputs: v[4] as u32,
        };
        let s = Selection::new(
            PromptNativeMmvq {
                kind: 8,
                columns: 1,
                outputs: dot.outputs,
                warp_rows: 0,
            },
            dot.inputs,
        )
        .unwrap();
        assert_eq!(s.layout, Layout::Plain);
        assert!(c["name"].as_str().unwrap().contains(s.symbol.as_str()));
        let raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
        assert_eq!(s.parameters(dot, None).unwrap().bytes(), raw);
        assert_eq!(c["grid"], serde_json::json!(s.grid));
        assert_eq!(c["block"], serde_json::json!(s.block));
        shapes.insert((dot.inputs, dot.outputs));
    }
    assert_eq!(
        shapes,
        [
            (640, 2560),
            (2560, 512),
            (2560, 640),
            (2560, 2560),
            (2560, 12288),
            (6144, 2560)
        ]
        .into_iter()
        .collect()
    );
    // Large multi-column Q8_0 still needs the original wrapper's per-card
    // choice; this change admits only the unconditional single-column path.
    for inputs in [2560, 6144] {
        for columns in 2..=8 {
            assert!(Selection::new(
                PromptNativeMmvq {
                    kind: 8,
                    columns,
                    outputs: 2560,
                    warp_rows: 0
                },
                inputs
            )
            .is_err());
        }
    }
    assert!(Selection::new(
        PromptNativeMmvq {
            kind: 20,
            columns: 1,
            outputs: 2560,
            warp_rows: 0
        },
        2560
    )
    .is_err());
}

#[test]
fn all_mtp_q8_matrices_compile_through_the_original_entry_registry() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            let cold = catalogue::load();
            model.prompt = flash::Prompt::parse(cold).unwrap();
            let w = model.prompt().weights();
            let first = w.draft_tensor(W::EMBEDDING).unwrap().native;
            let g = w.geometry().unwrap();
            let last =
                w.draft_tensor(W::HIDDEN_NORM).unwrap().data + u64::from(g.n) * u64::from(g.hc) * 4;
            let mut owner = Owner::new();
            let pool = owner.map(first, last - first);
            let arena = owner.map(0xb800000000, 1 << 20);
            let tensors = [
                W::EMBEDDING,
                W::HIDDEN,
                W::KEY,
                W::VALUE,
                W::SHARED_DOWN,
                W::SHARED_GATE,
                W::SHARED_UP,
                W::OUTPUT,
                W::QUERY,
            ];
            let extra: Vec<_> = tensors
                .iter()
                .map(|&role| {
                    let t = w.draft_tensor(role).unwrap();
                    let s = Selection::new(
                        PromptNativeMmvq {
                            kind: 8,
                            columns: 1,
                            outputs: t.ne1,
                            warp_rows: 0,
                        },
                        t.ne0,
                    )
                    .unwrap();
                    model
                        .prompt()
                        .kernel_role(s.symbol.as_str())
                        .unwrap()
                        .unwrap()
                })
                .collect();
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
            let mut maps: Vec<_> = code.iter().collect();
            maps.extend([&frame, &local_map, &pool, &arena]);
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
            for tensor in tensors {
                let t = w.draft_tensor(tensor).unwrap();
                let projection = Projection {
                    weight: WeightId::Global {
                        role: w.draft_global(tensor).unwrap(),
                    },
                    rows: 1,
                    input: MappedRange::new(&arena, 0, q8_bytes(t.ne0, 1).unwrap()).unwrap(),
                    interleaved: None,
                    output: MappedRange::new(&arena, 65536, u64::from(t.ne1) * 4).unwrap(),
                };
                let private = [
                    MappedRange::new(&frame, 0, 1 << 20).unwrap(),
                    MappedRange::new(&frame, 1 << 20, 4096).unwrap(),
                    MappedRange::new(&frame, (1 << 20) + 4096, 4).unwrap(),
                ];
                let mut calls = 0;
                model
                    .native_mmvq_calls(&projection, &private, &maps, &mut |_| {
                        calls += 1;
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(calls, 1);
                let mut descriptor_bytes = std::vec![0;1<<20];
                let mut push_words = std::vec![0;1024];
                let signal = UnsafeCell::new(0);
                let registry = Registry {
                    entries: &entries,
                    functions: &functions,
                };
                let program: Program<'_, '_> = model
                    .record_sequence(
                        registry,
                        Storage {
                            descriptors: private[0],
                            descriptor_source: None,
                            descriptor_bytes: &mut descriptor_bytes,
                            push: private[1],
                            push_words: &mut push_words,
                            signal: private[2],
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
                            segment: tensor,
                            bindings: 1,
                        },
                        &batch,
                        &maps,
                        |sequence| {
                            model.native_mmvq_calls(&projection, &private, &maps, &mut |call| {
                                model.record_call(registry, sequence, call)
                            })
                        },
                    )
                    .unwrap();
                assert_eq!(program.recording().kernels, 1);
                assert!(unsafe { program.submission(&maps) }.is_ok());
                let without_pool: Vec<_> = maps
                    .iter()
                    .copied()
                    .filter(|m| !core::ptr::eq(*m, &pool))
                    .collect();
                assert!(unsafe { program.submission(&without_pool) }.is_err());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
