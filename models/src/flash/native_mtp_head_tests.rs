// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{self, native_head::Tensor, program::Registry};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage},
    image::{FileRange, ProgramPayload},
    memory::Tier,
    Handle, Work,
};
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
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
keys=('row_top_prob_split_kernel','map_ids_kernel','mtp_select_kernel')
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-draft-'):continue
 calls=[]
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or not any(k in c['name'] for k in keys):continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  size=max(at+n for _,at,n in c['layout']);raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  calls.append(dict(name=c['name'],values=c['values'],parameters=list(raw),layout=c['layout'],grid=c['grid'],block=c['block']))
 out.extend(calls[i:i+3] for i in range(0,len(calls),3))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(), "{}", std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}

fn encoded(index: usize, v: &[u64]) -> Vec<u8> {
    match index {
        0 => TopProbability {
            logits: v[0],
            vocabulary: v[1] as u32,
            ids: v[2],
            probabilities: v[3],
            scratch: v[4],
        }
        .parameters()
        .bytes()
        .to_vec(),
        1 => MapIds {
            ids: v[0],
            vocabulary: v[1],
            rows: v[2] as u32,
        }
        .parameters()
        .bytes()
        .to_vec(),
        _ => Select {
            residual: v[0],
            stride: v[1],
            ids: v[2],
            row: v[3],
            next_residual: v[4],
            next_token: v[5],
            output: v[6],
            draft: v[7] as u32,
            probabilities: v[8],
            output_probability: v[9],
        }
        .parameters()
        .bytes()
        .to_vec(),
    }
}
fn padding(index: usize, raw: &mut [u8]) {
    match index {
        0 => raw[12..16].fill(0),
        2 => raw[60..64].fill(0),
        _ => {}
    }
}
const KEYS: [&str; 3] = [PROBABILITY_KEY, MAP_KEY, SELECT_KEY];

#[test]
fn original_mtp_head_tail_arguments_and_registered_layouts() {
    let p = flash::Prompt::parse(catalogue::load()).unwrap();
    assert_eq!(TOP_ROW_BYTES, 144);
    let layouts: &[&[(u16, u16)]] = &[
        &[(0, 8), (8, 4), (16, 8), (24, 8), (32, 8)],
        &[(0, 8), (8, 8), (16, 4)],
        &[
            (0, 8),
            (8, 8),
            (16, 8),
            (24, 8),
            (32, 8),
            (40, 8),
            (48, 8),
            (56, 4),
            (64, 8),
            (72, 8),
        ],
    ];
    for (key, layout) in KEYS.into_iter().zip(layouts) {
        let role = p.kernel_role(key).unwrap().unwrap();
        let e = p.kernel(role).unwrap().unwrap();
        let c = modelos_core::gpu::Cubin::parse(p.module(e.module).unwrap()).unwrap();
        let k = c.kernel(e.name).unwrap();
        let mut actual: Vec<_> = k
            .parameters()
            .map(|v| {
                let v = v.unwrap();
                (v.offset, v.bytes)
            })
            .collect();
        actual.sort();
        assert_eq!(actual, *layout);
    }
    let mut counts = [0; 3];
    for group in source().as_array().unwrap() {
        let group = group.as_array().unwrap();
        assert_eq!(group.len(), 3);
        for (i, c) in group.iter().enumerate() {
            assert!(c["name"].as_str().unwrap().ends_with(KEYS[i]));
            let v: Vec<u64> = serde_json::from_value(c["values"].clone()).unwrap();
            let mut raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
            padding(i, &mut raw);
            assert_eq!(encoded(i, &v), raw);
            let (grid, threads) = match i {
                0 => ([8, 1, 1], 128),
                1 => ([1, 1, 1], 64),
                _ => ([1, 1, 1], 256),
            };
            assert_eq!(c["grid"], serde_json::json!(grid));
            assert_eq!(c["block"], serde_json::json!([threads, 1, 1]));
            match i {
                0 => assert_eq!(v[1], 58963),
                1 => assert_eq!(v[2], 1),
                _ => assert_eq!(v[1], 10240),
            };
            counts[i] += 1;
        }
    }
    assert!(counts.iter().all(|&n| n > 0));
    std::println!("Original MTP probability/map/select calls: {counts:?}");
}

fn tail(arena: &Mapping, rows: u32, draft: u32) -> Tail<'_> {
    let r = |at, n| MappedRange::new(arena, at, n).unwrap();
    Tail {
        rows,
        draft,
        logits: r(0, 64 * 58963 * 4),
        ids: r(16 << 20, 64 * 4),
        probabilities: r((16 << 20) + 4096, 64 * 4),
        scratch: r((16 << 20) + 8192, 64 * TOP_ROW_BYTES),
        residual: r(17 << 20, 64 * 10240 * 4),
        row: r(20 << 20, 4),
        next_residual: r(21 << 20, 10240 * 4),
        next_token: r(22 << 20, 4),
        output: r((22 << 20) + 4096, 64),
        output_probability: r((22 << 20) + 8192, 64),
    }
}
fn vocabulary(model: &Model<'_>, owner: &mut Owner) -> Mapping {
    let w = model
        .prompt()
        .weights()
        .head_tensor(Tensor::Vocabulary)
        .unwrap();
    owner.map(w.data, u64::from(w.ne0) * 4)
}
fn short(r: MappedRange<'_>) -> MappedRange<'_> {
    MappedRange::new(r.mapping(), r.address() - r.mapping().virtual_address(), 1).unwrap()
}

#[test]
fn mapped_mtp_head_tail_keeps_source_order_and_residual_with_all_operands() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = Owner::new();
            let vocab = vocabulary(&model, &mut owner);
            let arena = owner.map(0xb800000000, 24 << 20);
            let maps = [&vocab, &arena];
            for group in source().as_array().unwrap() {
                let group = group.as_array().unwrap();
                let j = group[2]["values"][7].as_u64().unwrap() as u32;
                let p = tail(&arena, 1, j);
                let mut observed = Vec::new();
                model
                    .native_mtp_head_tail_calls(&p, &[], &maps, &mut |c| {
                        observed.push((c.index, c.parameters.to_vec(), c.grid, c.block));
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(observed.len(), 3);
                for (i, (a, c)) in observed.iter().zip(group).enumerate() {
                    assert!(model
                        .prompt()
                        .kernel(a.0)
                        .unwrap()
                        .unwrap()
                        .name
                        .ends_with(KEYS[i]));
                    let mut raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
                    padding(i, &mut raw);
                    let relocate: &[usize] = match i {
                        0 => &[0, 16, 24, 32],
                        1 => &[0],
                        _ => &[0, 16, 24, 32, 40, 48, 64, 72],
                    };
                    for &at in relocate {
                        raw[at..at + 8].copy_from_slice(&a.1[at..at + 8]);
                    }
                    assert_eq!(raw, a.1);
                    assert_eq!(c["grid"], serde_json::json!(a.2));
                    assert_eq!(c["block"], serde_json::json!(a.3));
                }
            }
            let p = tail(&arena, 1, 0);
            for q in [
                Tail { rows: 0, ..p },
                Tail { rows: 65, ..p },
                Tail {
                    ids: short(p.ids),
                    ..p
                },
                Tail {
                    scratch: short(p.scratch),
                    ..p
                },
                Tail {
                    row: short(p.row),
                    ..p
                },
                Tail {
                    next_residual: short(p.next_residual),
                    ..p
                },
                Tail {
                    next_token: short(p.next_token),
                    ..p
                },
                Tail {
                    output: short(p.output),
                    ..p
                },
                Tail {
                    probabilities: p.ids,
                    ..p
                },
                Tail {
                    next_residual: p.residual,
                    ..p
                },
                Tail {
                    output_probability: p.output,
                    ..p
                },
                Tail { draft: 16, ..p },
            ] {
                let mut count = 0;
                assert!(model
                    .native_mtp_head_tail_calls(&q, &[], &maps, &mut |_| {
                        count += 1;
                        Ok(())
                    })
                    .is_err());
                assert_eq!(count, 0);
            }
            let mut count = 0;
            assert!(model
                .native_mtp_head_tail_calls(&p, &[p.scratch], &maps, &mut |_| {
                    count += 1;
                    Ok(())
                })
                .is_err());
            assert_eq!(count, 0);
            let mut count = 0;
            assert!(model
                .native_mtp_head_tail_calls(&p, &[], &maps[..1], &mut |_| {
                    count += 1;
                    Ok(())
                })
                .is_err());
            assert_eq!(count, 0);
            for rows in [1, 8, 64] {
                let p = tail(&arena, rows, 15);
                let mut count = 0;
                model
                    .native_mtp_head_tail_calls(&p, &[], &maps, &mut |_| {
                        count += 1;
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(count, 3);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn mtp_head_tail_compiles_original_entries_and_retains_host_outputs() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            let cold = catalogue::load();
            model.prompt = flash::Prompt::parse(cold).unwrap();
            let mut owner = Owner::new();
            let vocab = vocabulary(&model, &mut owner);
            let arena = owner.map(0xb800000000, 24 << 20);
            let host = owner.map_in(Tier::Ram, 0xb900000000, 8192);
            let extra: Vec<_> = KEYS
                .iter()
                .map(|k| model.prompt().kernel_role(k).unwrap().unwrap())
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
            maps.extend([&frame, &local_map, &vocab, &arena, &host]);
            for rows in 1..=8 {
                let p = Tail {
                    output: MappedRange::new(&host, 0, 64).unwrap(),
                    output_probability: MappedRange::new(&host, 4096, 64).unwrap(),
                    ..tail(&arena, rows, 3)
                };
                let batch = [Work {
                    handle: Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position: 7,
                    token: 7,
                    count: rows,
                }];
                let mut descriptor_bytes = std::vec![0;1<<20];
                let mut push_words = std::vec![0;1024];
                let signal = UnsafeCell::new(0);
                let storage = Storage {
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
                };
                let private = [storage.descriptors, storage.push, storage.signal];
                assert_eq!(model.validate_work(&batch).unwrap(), p.rows);
                let registry = Registry {
                    entries: &entries,
                    functions: &functions,
                };
                let program = model
                    .record_sequence(
                        registry,
                        storage,
                        Key {
                            program: 1,
                            segment: 0,
                            bindings: 1,
                        },
                        &batch,
                        &maps,
                        |sequence| {
                            model.native_mtp_head_tail_calls(&p, &private, &maps, &mut |call| {
                                model.record_call(registry, sequence, call)
                            })
                        },
                    )
                    .unwrap();
                assert_eq!(program.recording().kernels, 3);
                assert!(unsafe { program.submission(&maps) }.is_ok());
                assert!(unsafe { program.submission(&maps[..maps.len() - 1]) }.is_err());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
