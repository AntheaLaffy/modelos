// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{self, native_qsa, state};
use modelos_core::image::Part;
use std::vec::Vec;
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
gamma=w[(DRAFT+DRAFT_REST).index('self_attn.q_norm.weight')][0]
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
"#)
    })
}
fn state_maps(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let schema = model.slot_schema(0);
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let (_, address, bytes) = schema.range(i);
                owner.map(address, bytes)
            })
            .collect();
    }
    let mut regions = Vec::new();
    crate::flash::state::Shape::parse(model.image().part(Part::State).unwrap().unwrap()).unwrap().visit_access_regions(|_, r| {
        regions.push(r);
        Ok(())
    })
    .unwrap();
    let t = &model.image().tensors;
    (0..t.maps())
        .filter_map(|i| {
            let a = t.alias(i);
            let b = t.bank(a.bank);
            regions
                .iter()
                .any(|r| a.va <= r.address && r.address < a.va + b.bytes)
                .then(|| owner.map(a.va, b.bytes))
        })
        .collect()
}
fn weights(model: &Model<'_>, owner: &mut Owner, states: &[Mapping]) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let g = w.geometry();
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
    let g = model.prompt().weights().geometry();
    let n = u64::from(g.heads) * u64::from(g.head_dim) * 4;
    let mut off = 0;
    let mut take = |bytes| {
        let r = MappedRange::new(arena, off, bytes);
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
use crate::flash::runtime::tests::{ObservedCall as Observed, observe_call as observe};


#[test]
fn mtp_attention_keeps_original_dense_source_operands() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
                let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
                unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
                let mut owner = Owner::new();
                let states = state_maps(&model, &mut owner);
                let state_refs: Vec<_> = states.iter().collect();
                let bank = unsafe {
                    BankBinding::after_activation(model.slot_schema(0), &state_refs, None)
                };
                let weight_maps = weights(&model, &mut owner, &states);
                let arena = owner.map(0xb800000000, 8 << 20);
                let mut maps = state_refs.clone();
                maps.extend(weight_maps.iter());
                maps.push(&arena);
                let p = buffers(&model, 8192, &bank, &arena);
                let mut calls = Vec::new();
                model
                    .native_mtp_attention_calls(registry, &p, &maps, &mut |c| {
            let crate::flash::program::Command::Kernel { role: (_, cluster, ..), parameters, grid, block, shared } = c else { panic!("kernel") };
                        assert!(cluster.is_none());
                        assert_eq!(shared, 0);
                        calls.push(observe(&model, c));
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
                            let old = unsafe { modelos_core::image::record::<u64>(&raw, at as u64) }.unwrap();
                            let new = unsafe { modelos_core::image::record::<u64>(&a.bytes, at as u64) }.unwrap();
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
                            .ends_with(crate::flash::runtime::tests::kernel_name(keys[i])));
                        assert!(c["name"].as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(keys[i])));
                    }
                    groups += 1;
                }
                assert!(groups > 0);
                std::println!("Original dense MTP attention sequences: {groups}");
                let s = crate::flash::state::Shape::parse(model.image().part(Part::State).unwrap().unwrap()).unwrap().draft_pool();
                let wide = |at: usize| u64::from_le_bytes(calls[2].bytes[at..at + 8].try_into().unwrap());
                let word = |at: usize| u32::from_le_bytes(calls[2].bytes[at..at + 4].try_into().unwrap());
                assert_eq!(
                    (word(140), word(136), wide(144)),
                    (8192, 128, 792640)
                );
                assert_eq!(
                    wide(24),
                    model
                        .slot_schema(bank.selected())
                        .address(s.key)
                        .unwrap()
                );
                assert_eq!(
                    wide(72),
                    model
                        .slot_schema(bank.selected())
                        .address(s.page_table_va)
                        .unwrap()
                );
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
