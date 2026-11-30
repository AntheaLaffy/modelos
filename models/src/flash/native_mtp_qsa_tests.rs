// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{self, native_qsa, program::Registry, state};
use core::cell::UnsafeCell;
use modelos_core::image::Part;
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
gamma=w[(DRAFT+DRAFT_REST).index('self_attn.q_norm.weight')][0]
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
out=[]
def kind(c):
 n=c['name']
 if 'norm_rope_kernel' in n and c['values'][2]==gamma:return 'norm'
 if 'fwht256_kernel' in n:return 'fwht'
 if 'attn_chunk_kernel_pre75' in n:return 'chunk'
 if 'attn_merge_v2_kernel' in n:return 'merge'
 if '4gateEPKfS3_Pfii' in n:return 'gate'
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-draft-'):continue
 calls=a.invocations(p['name'],tolerate_missing=True)
 for i,c in enumerate(calls):
  if c['values'] is None or kind(c)!='norm':continue
  group=[]
  for d in calls[i:]:
   if d['values'] is None:break
   k=kind(d)
   if k is None:continue
   pub=next(v for v in p['publications'] if v['seq']==d['publication'])
   size=max(at+n for _,at,n in d['layout'])
   raw=a.parameter_bytes(pub,d['constant0']+0x380,size)
   group.append(dict(kind=k,name=d['name'],parameters=list(raw),grid=d['grid'],block=d['block']))
   if k=='gate':break
  if [d['kind'] for d in group]==['norm','fwht','chunk','merge','fwht','gate']:out.append(group)
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}
fn state_maps(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let schema = model.slot_schema(0).unwrap();
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let (_, address, bytes) = schema.range(i).unwrap();
                owner.map(address, bytes)
            })
            .collect();
    }
    let mut regions = Vec::new();
    state::visit_access_regions(model.image().part(Part::State).unwrap().unwrap(), |_, r| {
        regions.push(r);
        Ok(())
    })
    .unwrap();
    let t = &model.image().tensors;
    (0..t.maps())
        .filter_map(|i| {
            let a = t.alias(i).unwrap();
            let b = t.bank(a.bank).unwrap();
            regions
                .iter()
                .any(|r| a.va <= r.address && r.address < a.va + b.bytes)
                .then(|| owner.map(a.va, b.bytes))
        })
        .collect()
}
fn weights(model: &Model<'_>, owner: &mut Owner, states: &[Mapping]) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let g = w.geometry().unwrap();
    let r = w.state().unwrap().rotary;
    let gamma = w.draft_tensor(flash::mtp::tensor::QUERY_NORM).unwrap();
    let mut spans = Vec::new();
    for (at, bytes) in [
        (gamma.data, u64::from(g.head_dim) * 4),
        (r.cos, u64::from(r.max_pos) * u64::from(g.rope_dims / 2) * 4),
        (r.sin, u64::from(r.max_pos) * u64::from(g.rope_dims / 2) * 4),
    ] {
        spans.push((at & !4095, (at + bytes).next_multiple_of(4096)));
    }
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut().filter(|last| lo <= last.1) {
            last.1 = last.1.max(hi)
        } else {
            merged.push((lo, hi))
        }
    }
    merged
        .into_iter()
        .filter(|&(lo, hi)| {
            !states
                .iter()
                .any(|m| m.virtual_address() <= lo && hi <= m.virtual_address() + m.bytes())
        })
        .map(|(lo, hi)| owner.map(lo, hi - lo))
        .collect()
}
fn buffers<'a, 'b>(
    model: &Model<'_>,
    capacity: u32,
    bank: &'b BankBinding<'a>,
    arena: &'a Mapping,
) -> Buffers<'a, 'b> {
    let g = model.prompt().weights().geometry().unwrap();
    let n = u64::from(g.heads) * u64::from(g.head_dim) * 4;
    let mut off = 0;
    let mut take = |bytes| {
        let r = MappedRange::new(arena, off, bytes).unwrap();
        off = (off + bytes).next_multiple_of(256);
        r
    };
    Buffers {
        capacity,
        bank,
        query_gate: take(n * 2),
        positions: take(u64::from(g.heads) * 4),
        query: take(n),
        steps: take(16),
        ids: take(u64::from(capacity) * 4),
        scratch: take(
            native_qsa::attention_scratch_floats(g.heads, g.head_dim, capacity).unwrap() * 4,
        ),
        attention: take(n),
        output: take(n),
    }
}
fn short(r: MappedRange<'_>) -> MappedRange<'_> {
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        r.bytes() - 1,
    )
    .unwrap()
}
struct Observed {
    role: u32,
    bytes: Vec<u8>,
    grid: [u32; 3],
    block: [u32; 3],
}
fn observe(c: Call<'_>) -> Observed {
    assert!(c.cluster.is_none());
    assert_eq!(c.shared, 0);
    Observed {
        role: c.index,
        bytes: c.parameters.to_vec(),
        grid: c.grid,
        block: c.block,
    }
}

#[test]
fn mtp_attention_keeps_dense_source_operands_and_checks_all_bindings_before_launch() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = Owner::new();
            let states = state_maps(&model, &mut owner);
            let state_refs: Vec<_> = states.iter().collect();
            let bank = unsafe {
                BankBinding::after_activation(model.slot_schema(0).unwrap(), &state_refs)
            }
            .unwrap();
            let weight_maps = weights(&model, &mut owner, &states);
            let arena = owner.map(0xb800000000, 8 << 20);
            let mut maps = state_refs.clone();
            maps.extend(weight_maps.iter());
            maps.push(&arena);
            let p = buffers(&model, 8192, &bank, &arena);
            let mut calls = Vec::new();
            model
                .native_mtp_attention_calls(&p, &[], &maps, &mut |c| {
                    calls.push(observe(c));
                    Ok(())
                })
                .unwrap();
            assert_eq!(calls.len(), 6);
            let mut groups = 0;
            for group in source().as_array().unwrap() {
                for (i, c) in group.as_array().unwrap().iter().enumerate() {
                    let mut raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
                    let a = &calls[i];
                    let (pointers, padding): (&[usize], &[usize]) =
                        match c["kind"].as_str().unwrap() {
                            "norm" => (&[0, 24, 72, 80, 88, 96], &[12, 68, 108]),
                            "fwht" => (&[0, 8], &[]),
                            "chunk" => (
                                &[0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 112, 120, 128],
                                &[108],
                            ),
                            "merge" => (&[0, 8, 16, 32, 40], &[28]),
                            _ => (&[0, 8, 16], &[]),
                        };
                    for &at in pointers {
                        let old = flash::record::<u64>(&raw, at as u64).unwrap();
                        let new = flash::record::<u64>(&a.bytes, at as u64).unwrap();
                        if old == 0 {
                            assert_eq!(new, 0)
                        } else {
                            raw[at..at + 8].copy_from_slice(&new.to_le_bytes());
                        }
                    }
                    for &at in padding {
                        raw[at..at + 4].copy_from_slice(&a.bytes[at..at + 4]);
                    }
                    assert_eq!(raw, a.bytes, "{}", c["kind"]);
                    assert_eq!(c["grid"], serde_json::json!(a.grid));
                    assert_eq!(c["block"], serde_json::json!(a.block));
                    let keys = [
                        native_qsa::norm_rope_key(true),
                        native_qsa::FWHT_KEY,
                        native_qsa::chunks_key(1).unwrap(),
                        native_qsa::MERGE_KEY,
                        native_qsa::FWHT_KEY,
                        native_qsa::GATE_KEY,
                    ];
                    // Original modules may have different compiler-private
                    // namespace tags; the typed kernel/template suffix is ABI.
                    assert!(model
                        .prompt()
                        .kernel(a.role)
                        .unwrap()
                        .unwrap()
                        .name
                        .ends_with(keys[i]));
                    assert!(c["name"].as_str().unwrap().ends_with(keys[i]));
                }
                groups += 1;
            }
            assert!(groups > 0);
            std::println!("Original dense MTP attention sequences: {groups}");
            let s = state::draft_pool(model.image().part(Part::State).unwrap().unwrap()).unwrap();
            let chunk = flash::record::<Chunks>(&calls[2].bytes, 0).unwrap();
            assert_eq!(
                (chunk.capacity, chunk.chunks, chunk.scratch_stride),
                (8192, 128, 792640)
            );
            assert_eq!(
                chunk.pools.storage.key_q8,
                model
                    .slot_schema(bank.selected())
                    .unwrap()
                    .address(s.key, 4)
                    .unwrap()
            );
            assert_eq!(
                chunk.pools.page_table,
                model
                    .slot_schema(bank.selected())
                    .unwrap()
                    .address(s.page_table_va, 4)
                    .unwrap()
            );
            let mut bad = Vec::new();
            bad.push(Buffers { capacity: 0, ..p });
            bad.push(Buffers {
                query: short(p.query),
                ..p
            });
            bad.push(Buffers {
                positions: short(p.positions),
                ..p
            });
            bad.push(Buffers {
                ids: short(p.ids),
                ..p
            });
            bad.push(Buffers {
                scratch: short(p.scratch),
                ..p
            });
            bad.push(Buffers {
                query: p.attention,
                ..p
            });
            bad.push(Buffers {
                output: p.query_gate,
                ..p
            });
            for q in bad {
                let mut count = 0;
                assert!(model
                    .native_mtp_attention_calls(&q, &[], &maps, &mut |_| {
                        count += 1;
                        Ok(())
                    })
                    .is_err());
                assert_eq!(count, 0);
            }
            let mut count = 0;
            assert!(model
                .native_mtp_attention_calls(&p, &[p.scratch], &maps, &mut |_| {
                    count += 1;
                    Ok(())
                })
                .is_err());
            assert_eq!(count, 0);
            let mut count = 0;
            assert!(model
                .native_mtp_attention_calls(&p, &[], &maps[..maps.len() - 1], &mut |_| {
                    count += 1;
                    Ok(())
                })
                .is_err());
            assert_eq!(count, 0);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn dense_mtp_attention_compiles_with_both_original_rotation_settings() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let cold = catalogue::load();
            for rotate in [true, false] {
                let mut payload_bytes = cold.to_vec();
                // Existing Prompt/weight header ABI, modifying only the original
                // deployment flag for this metadata-only branch test.
                let at = flash::record::<u64>(cold, 80).unwrap() as usize + 44;
                let flags = flash::record::<u32>(cold, at as u64).unwrap();
                payload_bytes[at..at + 4]
                    .copy_from_slice(&(if rotate { flags | 2 } else { flags & !2 }).to_le_bytes());
                let mut model = Model::parse(&data).unwrap();
                model.prompt = flash::Prompt::parse(&payload_bytes).unwrap();
                let mut owner = Owner::new();
                let states = state_maps(&model, &mut owner);
                let state_refs: Vec<_> = states.iter().collect();
                let bank = unsafe {
                    BankBinding::after_activation(model.slot_schema(0).unwrap(), &state_refs)
                }
                .unwrap();
                let weight_maps = weights(&model, &mut owner, &states);
                let arena = owner.map(0xb800000000, 8 << 20);
                let extra: Vec<_> = [
                    native_qsa::norm_rope_key(true),
                    native_qsa::FWHT_KEY,
                    native_qsa::chunks_key(1).unwrap(),
                    native_qsa::MERGE_KEY,
                    native_qsa::GATE_KEY,
                ]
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
                        bytes: payload_bytes.len() as u64,
                    },
                    &payload_bytes,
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
                let mut maps = state_refs.clone();
                maps.extend(weight_maps.iter());
                maps.extend(code.iter());
                maps.extend([&frame, &local_map, &arena]);
                for capacity in [64, 1027, 8192] {
                    let p = buffers(&model, capacity, &bank, &arena);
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
                    assert_eq!(model.validate_work(&batch).unwrap(), 1);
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
                                segment: capacity,
                                bindings: 1,
                            },
                            &batch,
                            &maps,
                            |sequence| {
                                model.native_mtp_attention_calls(&p, &private, &maps, &mut |call| {
                                    model.record_call(registry, sequence, call)
                                })
                            },
                        )
                        .unwrap();
                    assert_eq!(program.recording().kernels, if rotate { 6 } else { 4 });
                    assert!(unsafe { program.submission(&maps) }.is_ok());
                    assert!(unsafe { program.submission(&maps[..maps.len() - 1]) }.is_err());
                    assert!(unsafe { program.submission(&maps[state_refs.len()..]) }.is_err());
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
