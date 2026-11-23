// SPDX-License-Identifier: MIT
//! Original retained ELF argument extents, including by-value structures.
extern crate std;
use super::*;
use std::vec::Vec;

#[path = "../../../tests/support/gpu_program.rs"]
mod support;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
    let source=std::process::Command::new("python3").current_dir("/workspaces/repository")
      .arg("-c").arg(r#"
import json,re,struct
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from models.flash.programs import NATIVE_QSA_KERNELS,modules,functions
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
names=sorted({row[0] for candidates in a.found.values() for row in candidates})
registered=[]
for role,space,ident,targs,*source in NATIVE_QSA_KERNELS:
 pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
 matches=[n for n in names if pattern.search(n) and source[0] in n]
 assert len(matches)==1,(role,matches)
 registered+=matches
kinds={'native_rope_cu':'norm','native_qsa_indexer_cu':'index','block_scores_multi_kernel':'scores',
       'block_topk_cluster_kernel':'topk','fwht256_kernel':'fwht','kv_append_q8_kernel':'kv',
       'attn_chunk_kernel_pre75':'chunks','attn_merge_v2_kernel':'merge','native_qsa_cu':'gate'}
out=[];clusters=[];index_calls=[];prepare_calls=[];attention_calls=[];projection_calls=[]
for rows in [1,2,4,5,6]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 invocations=list(a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(1024))))
 score=next(c for c in invocations if 'block_scores_multi_kernel' in c['name'])
 kv=next(c for c in invocations if 'kv_append_q8_kernel' in c['name'])
 query=next(c['values'][0] for c in invocations if 'attn_chunk_kernel_pre75' in c['name'])
 merge=next(c for c in invocations if 'attn_merge_v2_kernel' in c['name'])
 index=next(c for c in invocations if 'native_qsa_indexer_cu' in c['name'])
 targets={index['values'][0]:23,score['values'][2]:24}
 for c in invocations:
  name=c['name'];v=c['values']
  if v is None or 'bf16_f32_mmvf' not in name:continue
  output=v[3] if 'multi_kernel' in name else v[2]
  role=targets.get(output)
  if role is None or any(v['rows']==rows and v['role']==role for v in projection_calls):continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  size=max(off+n for _,off,n in c['layout'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  if raw is not None:projection_calls.append(dict(rows=rows,role=role,name=name,values=v,parameters=list(raw),grid=c['grid'],block=c['block']))
 for c in invocations:
  name=c['name'];v=c['values']
  if v is None:continue
  kind=next((kind for key,kind in kinds.items() if key in name and kind in ('chunks','merge','gate')),None)
  if 'fwht256_kernel' in name and v[0]==merge['values'][5]:kind='attention_fwht'
  if kind is not None and not any(v['rows']==rows and v['kind']==kind for v in attention_calls):
   pub=next(v for v in p['publications'] if v['seq']==c['publication'])
   size=max(off+n for _,off,n in c['layout'])
   raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
   if raw is not None:attention_calls.append(dict(rows=rows,kind=kind,parameters=list(raw),grid=c['grid'],block=c['block']))
 for c in invocations:
  kind=None;v=c['values'];name=c['name']
  if v is None:continue
  if 'native_rope_cu' in name:
   if v[3]==kv['values'][6]:kind='key_norm'
   if v[3]==query:kind='query_norm'
  if 'fwht256_kernel' in name:
   if v[0]==kv['values'][6]:kind='key_fwht'
   if v[0]==kv['values'][7]:kind='value_fwht'
   if v[0]==query:kind='query_fwht'
  if c is kv:kind='kv'
  if kind is not None and not any(v['rows']==rows and v['kind']==kind for v in prepare_calls):
   pub=next(v for v in p['publications'] if v['seq']==c['publication'])
   size=max(off+n for _,off,n in c['layout'])
   raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
   if raw is not None:prepare_calls.append(dict(rows=rows,kind=kind,parameters=list(raw),grid=c['grid'],block=c['block']))
 for c in invocations:
  if ('native_rope_cu' in c['name'] and c['values'][3]==score['values'][2]) or any(k in c['name'] for k in ('native_qsa_indexer_cu','block_scores_multi_kernel','block_topk_cluster_kernel')):
   kind='index_norm' if 'native_rope_cu' in c['name'] else next(kind for key,kind in kinds.items() if key in c['name'])
   if not any(v['rows']==rows and v['kind']==kind for v in index_calls):
    pub=next(v for v in p['publications'] if v['seq']==c['publication'])
    size=max(off+n for _,off,n in c['layout'])
    raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
    if raw is not None:index_calls.append(dict(rows=rows,kind=kind,parameters=list(raw),grid=c['grid'],block=c['block'],layout=c['layout']))
  kind=next((kind for key,kind in kinds.items() if key in c['name']),None)
  if kind is None or kind in seen:continue
  pub=next((v for v in p['publications'] if v['seq']==c['publication']),None)
  size=max(off+n for _,off,n in c['layout'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  if raw is None:continue
  seen.add(kind)
  out.append(dict(rows=rows,kind=kind,name=c['name'],layout=c['layout'],parameters=list(raw)))
  if kind=='topk':
   q=struct.unpack_from('<96I',a.qmds,p['qmd_offset']+c['qmd']*392+8)
   bank=a.parameter_bytes(pub,c['constant0'],0x380)
   clusters.append(dict(rows=rows,qmd=list(q),bank=list(bank),parameters=list(raw)))
name=next(n for n in registered if 'block_topk_cluster_kernel' in n)
m,= [m for m in modules(recipe['prefill_executable']) if name in functions(m)]
raw=Path(recipe['prefill_executable']).read_bytes()
offset=raw.index(m)
print(json.dumps(dict(calls=out,registered=registered,clusters=clusters,index_calls=index_calls,prepare_calls=prepare_calls,attention_calls=attention_calls,projection_calls=projection_calls,
 module=dict(path=recipe['prefill_executable'],offset=offset,bytes=len(m),name=name))))
"#).output().unwrap();
    assert!(
        source.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&source.stderr)
    );
    serde_json::from_slice(&source.stdout).unwrap()
    })
}

#[test]
fn native_qsa_arguments_retain_original_tables_pools_and_row_arrays() {
    assert_eq!(core::mem::size_of::<RopeTable>(), 24);
    assert_eq!(core::mem::size_of::<Scaling>(), 24);
    assert_eq!(core::mem::size_of::<NormRope>(), 112);
    assert_eq!(core::mem::size_of::<IndexAppend>(), 144);
    assert_eq!(core::mem::size_of::<ScoreRows>(), 136);
    assert_eq!(core::mem::size_of::<Scores>(), 200);
    assert_eq!(core::mem::size_of::<HostPools>(), 64);
    assert_eq!(core::mem::size_of::<Pools>(), 72);
    assert_eq!(core::mem::size_of::<KvAppend>(), 152);
    assert_eq!(core::mem::size_of::<Chunks>(), 152);
    assert_eq!(core::mem::size_of::<Merge>(), 56);
    let source = source();
    let registered: Vec<_> = source["registered"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(registered.len(), 21);
    for tab in [false, true] {
        for key in [
            norm_rope_key(tab),
            index_append_key(tab),
            kv_append_key(tab),
        ] {
            assert_eq!(
                registered.iter().filter(|n| n.ends_with(key)).count(),
                1,
                "{key}"
            );
        }
    }
    for mode in 0..4 {
        assert_eq!(
            registered
                .iter()
                .filter(|n| n.ends_with(chunks_key(mode).unwrap()))
                .count(),
            1
        );
    }
    assert!(chunks_key(4).is_err());
    for key in [MERGE_KEY, SCORES_KEY, TOPK_KEY, GATE_KEY, SNAPSHOT_KEY] {
        assert_eq!(
            registered.iter().filter(|n| n.ends_with(key)).count(),
            1,
            "{key}"
        );
    }
    for rows in 1..=6 {
        assert_eq!(
            registered
                .iter()
                .filter(|n| n.ends_with(index_projection_key(rows).unwrap()))
                .count(),
            1
        );
    }
    assert!(index_projection_key(0).is_err());
    assert!(index_projection_key(9).is_err());
    let calls = source["calls"].as_array().unwrap();
    assert_eq!(calls.len(), 45);
    for call in calls {
        let raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let mut padded = raw.clone();
        padded.resize(256, 0);
        let name = call["name"].as_str().unwrap();
        let kind = call["kind"].as_str().unwrap();
        let (key, encoded) = match kind {
            "norm" => (
                norm_rope_key(true),
                crate::flash::record::<NormRope>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            "index" => (
                index_append_key(true),
                crate::flash::record::<IndexAppend>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            "scores" => {
                assert!(raw[56] <= 1);
                (
                    SCORES_KEY,
                    crate::flash::record::<Scores>(&padded, 0)
                        .unwrap()
                        .parameters(),
                )
            }
            "topk" => (
                TOPK_KEY,
                crate::flash::record::<TopK>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            "fwht" => (
                FWHT_KEY,
                crate::flash::record::<Fwht>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            "kv" => (
                kv_append_key(true),
                crate::flash::record::<KvAppend>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            "chunks" => (
                chunks_key(1).unwrap(),
                crate::flash::record::<Chunks>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            "merge" => (
                MERGE_KEY,
                crate::flash::record::<Merge>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            "gate" => (
                GATE_KEY,
                crate::flash::record::<Gate>(&padded, 0)
                    .unwrap()
                    .parameters(),
            ),
            _ => unreachable!(),
        };
        assert!(name.ends_with(key), "{name} != {key}");
        assert_eq!(raw.len(), encoded.bytes().len(), "{name}");
        for field in call["layout"].as_array().unwrap() {
            let offset = field[1].as_u64().unwrap() as usize;
            let size = field[2].as_u64().unwrap() as usize;
            // Original by-value C++ structures end with four padding bytes.
            let size = match (kind, offset, size) {
                ("norm", 88, 24) | ("index", 120, 24) => 20,
                ("scores", 64, 136) => 132,
                _ => size,
            };
            assert_eq!(
                &raw[offset..offset + size],
                &encoded.bytes()[offset..offset + size],
                "{name} argument at {offset}"
            );
        }
    }
}

#[test]
fn generated_qsa_cluster_uses_original_geometry_builtins_and_one_recorder() {
    use modelos_core::gpu::{
        cubin::{align, Cubin},
        entry::{self, DriverWindows},
        launch::{self, Cluster, LocalStorage},
        program::Sequence,
    };
    use std::io::{Read, Seek, SeekFrom};
    let source = source();
    let m = &source["module"];
    let mut file = std::fs::File::open(m["path"].as_str().unwrap()).unwrap();
    file.seek(SeekFrom::Start(m["offset"].as_u64().unwrap()))
        .unwrap();
    let mut module = std::vec![0;m["bytes"].as_u64().unwrap() as usize];
    file.read_exact(&mut module).unwrap();
    let cubin = Cubin::parse(&module).unwrap();
    let name = m["name"].as_str().unwrap();
    let requirements = entry::requirements(cubin, name).unwrap();
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x6000000000,
    };
    let mut template = std::vec![0;requirements.constant0_bytes];
    let prepared = entry::template(
        cubin,
        name,
        0x400000000,
        0x510000000,
        &mut template,
        &windows,
    )
    .unwrap();
    let score_name = source["registered"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .find(|n| n.ends_with(SCORES_KEY))
        .unwrap();
    let score_requirements = entry::requirements(cubin, score_name).unwrap();
    let mut score_template = std::vec![0;score_requirements.constant0_bytes];
    let score_entry = entry::template(
        cubin,
        score_name,
        0x400000000,
        0x510000000,
        &mut score_template,
        &windows,
    )
    .unwrap();
    let local_bytes = prepared
        .local_bytes
        .max(score_entry.local_bytes)
        .max(256)
        .next_multiple_of(16);
    let local = LocalStorage {
        address: 0x700000000,
        bytes: LocalStorage::requirements(local_bytes, 512).unwrap().1,
        bytes_per_thread: local_bytes,
        tpc_slots: 512,
    };
    assert_eq!(source["clusters"].as_array().unwrap().len(), 5);
    for c in source["clusters"].as_array().unwrap() {
        let original: Vec<u32> = c["qmd"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let original_bank: Vec<u8> = c["bank"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let parameters: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let word = |at| u32::from_le_bytes(original_bank[at..at + 4].try_into().unwrap());
        let cluster = Cluster {
            dimensions: [
                original[64] & 63,
                original[64] >> 8 & 63,
                original[64] >> 16 & 63,
            ],
        };
        assert_eq!(cluster.dimensions, [8, 1, 1]);
        let grid = [
            original[39] * cluster.dimensions[0],
            (original[40] & 65535) * cluster.dimensions[1],
            (original[41] & 65535) * cluster.dimensions[2],
        ];
        let block = [original[34] & 65535, original[34] >> 16, original[35] & 255];
        let shared = word(0x2ac);
        assert_eq!(prepared.shared_section_bytes + shared, word(0x2bc));
        let mut stage = std::vec![0u32;4096];
        // The shared recorder only encodes unpublished host staging here;
        // no code/operand upload, GPU lease or hardware evidence is claimed.
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(stage.as_mut_ptr().cast::<u8>(), stage.len() * 4)
        };
        let mut push = [0u32; 256];
        let base = 0x510000000;
        let mut sequence = Sequence::new(
            bytes,
            base,
            &mut push,
            &windows,
            &local,
            0x520000000,
            7,
            true,
        )
        .unwrap();
        let scores = source["calls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["kind"] == "scores" && v["rows"] == c["rows"])
            .unwrap();
        let score_args: Vec<u8> = scores["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        sequence
            .kernel(
                &score_entry,
                &score_template,
                &score_args,
                [256, 1, 1],
                [256, 1, 1],
                0,
            )
            .unwrap();
        sequence
            .kernel_cluster(
                &prepared,
                &template,
                &parameters,
                grid,
                block,
                shared,
                cluster,
            )
            .unwrap();
        let recorded = sequence.finish().unwrap();
        assert_eq!((recorded.kernels, recorded.roots), (2, 1));
        let q0 = align(score_entry.constant0_bytes, 256).unwrap();
        let bank1 = align(q0 + 384, 256).unwrap();
        let q1 = align(bank1 + prepared.constant0_bytes, 256).unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[q0 + 16..q0 + 20].try_into().unwrap()) >> 23 & 7,
            2
        );
        for (bank, qmd) in [(bank1, q1)] {
            for index in [4, 39, 40, 41, 64, 65, 66, 67] {
                let generated = u32::from_le_bytes(
                    bytes[qmd + index * 4..qmd + index * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let mask = if index == 4 { 0x3f80_0000 } else { u32::MAX };
                assert_eq!(generated & mask, original[index] & mask, "QMD word{index}");
            }
            for (start, end) in [(0x200, 0x220), (0x2a0, 0x2c0), (0x360, 0x37c)] {
                assert_eq!(
                    &bytes[bank + start..bank + end],
                    &original_bank[start..end],
                    "CB0 {start:x}"
                );
            }
            assert_eq!(
                &bytes[bank + prepared.parameter_base as usize
                    ..bank + prepared.parameter_base as usize + parameters.len()],
                parameters
            );
        }
        let next = u32::from_le_bytes(bytes[q0 + 48..q0 + 52].try_into().unwrap());
        assert_eq!(next, ((base + q1 as u64) >> 8) as u32);
    }
}

#[test]
fn native_index_graph_binds_bank_state_and_retains_commit_inputs() {
    qsa_graph(0);
}
#[test]
fn native_prepare_graph_binds_q8_pools_and_preserves_query_gate_rows() {
    qsa_graph(1);
}
#[test]
fn native_attention_graph_uses_selected_q8_cache_and_undoes_value_rotation() {
    qsa_graph(2);
}
#[test]
fn native_qsa_graph_connects_all_projections_and_retains_commit_frame() {
    qsa_graph(3);
}
fn qsa_graph(phase: u32) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            use core::cell::RefCell;
            use modelos_core::{
                gpu::page_tables::Mapping,
                model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS},
            };
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            let catalogue = catalogue();
            model.prompt = crate::flash::Prompt::parse(&catalogue).unwrap();
            let role = |key| model.prompt().kernel_role(key).unwrap().unwrap();
            let mut owner = support::Owner::new();
            let schema = model.slot_schema(0).unwrap();
            let raw = model
                .image()
                .part(modelos_core::image::Part::State)
                .unwrap()
                .unwrap();
            let state_maps: Vec<_> = if schema.ranges() != 0 {
                (0..schema.ranges())
                    .map(|i| {
                        let r = schema.range(i).unwrap();
                        owner.map(r.selected, r.bytes)
                    })
                    .collect()
            } else {
                let mut regions = Vec::new();
                crate::flash::state::visit_access_regions(raw, |_, r| {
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
            };
            let state_refs: Vec<_> = state_maps.iter().collect();
            let bank =
                unsafe { modelos_core::image::BankBinding::after_activation(schema, &state_refs) }
                    .unwrap();
            let g = model.prompt().weights().geometry().unwrap();
            let layers: Vec<_> = (0..g.layers)
                .filter(|l| l % g.attention_interval == g.attention_interval - 1)
                .collect();
            let mut spans = Vec::new();
            for &layer in &layers {
                for role in 17..=26 {
                    let w = model.prompt().weights().tensor(layer, role).unwrap();
                    let (address, bytes) = if role <= 20 {
                        let b = (0..model.prompt().weights().blocks())
                            .map(|i| model.prompt().weights().block(i).unwrap())
                            .find(|b| b.kind == w.kind)
                            .unwrap();
                        (
                            w.native,
                            u64::from(w.ne0 / b.elements) * u64::from(w.ne1) * u64::from(b.bytes),
                        )
                    } else {
                        (
                            w.data,
                            u64::from(w.ne0)
                                * u64::from(w.ne1.max(1))
                                * if w.kind == 30 { 2 } else { 4 },
                        )
                    };
                    spans.push((address & !4095, (address + bytes).next_multiple_of(4096)));
                }
            }
            let rotary = model.prompt().weights().state().unwrap().rotary;
            let table_bytes = u64::from(rotary.max_pos) * u64::from(g.rope_dims / 2) * 4;
            for address in [rotary.cos, rotary.sin] {
                spans.push((
                    address & !4095,
                    (address + table_bytes).next_multiple_of(4096),
                ));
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
            let weights: Vec<_> = merged
                .into_iter()
                .filter(|&(a, b)| {
                    !state_maps
                        .iter()
                        .any(|m| m.virtual_address() <= a && b <= m.virtual_address() + m.bytes())
                })
                .map(|(a, b)| owner.map(a, b - a))
                .collect();
            let inputs = owner.map(0xb800000000, 2 << 20);
            struct Ports<'a>(&'a Mapping, u32);
            impl Places for Ports<'_> {
                fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                    use crate::flash::vocabulary::*;
                    let (at, n) = match role {
                        QSA_INDEX_KEY => (0, 8 * 128 * 4),
                        QSA_INDEX_QUERY => (65536, 8 * 512 * 4),
                        QSA_INDEX_STEPS => (131072, 8 * 4 * 4),
                        QSA_INDEX_POSITIONS => (196608, 8 * 4 * 4),
                        QSA_KEY => (262144, 8 * 512 * 4),
                        QSA_VALUE => (327680, 8 * 512 * 4),
                        QSA_QUERY_GATE => (393216, 8 * 12288 * 4),
                        QSA_KEY_POSITIONS => (if self.1 == 1 { 917504 } else { 851968 }, 8 * 2 * 4),
                        QSA_QUERY_POSITIONS => (917504, 8 * 24 * 4),
                        QSA_QUERY => (1 << 20, 8 * 6144 * 4),
                        QSA_IDS => (3 << 19, 8 * 2051 * 4),
                        GDN_MIXED => (7 << 18, 8 * 2560 * 4),
                        _ => unreachable!(),
                    };
                    Ok((self.0.virtual_address() + at, n))
                }
            }
            struct Recorded {
                parameters: Vec<u8>,
                grid: [u32; 3],
                block: [u32; 3],
                shared: u32,
                cluster: Option<modelos_core::gpu::launch::Cluster>,
            }
            struct Slice<'m, 'a, 'image> {
                model: &'m crate::flash::Model<'image>,
                bank: &'m modelos_core::image::BankBinding<'a>,
                maps: &'m [&'a Mapping],
                calls: RefCell<Vec<Recorded>>,
                parameter_bytes: &'m RefCell<std::collections::BTreeMap<u32, usize>>,
            }
            impl graph::Vocabulary for Slice<'_, '_, '_> {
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
                    let role = |key| self.model.prompt().kernel_role(key).unwrap().unwrap();
                    let mut sink = |c: crate::flash::program::Call<'_>| {
                        let mut descriptors = self.parameter_bytes.borrow_mut();
                        let bytes = *descriptors.entry(c.index).or_insert_with(|| {
                            let declared = self.model.prompt().kernel(c.index).unwrap().unwrap();
                            let module = self.model.prompt().module(declared.module).unwrap();
                            let cubin = modelos_core::gpu::cubin::Cubin::parse(module).unwrap();
                            cubin.kernel(declared.name).unwrap().parameter_bytes as usize
                        });
                        assert_eq!(bytes, c.parameters.len(), "catalogue role{}", c.index);
                        self.calls.borrow_mut().push(Recorded {
                            parameters: c.parameters.to_vec(),
                            grid: c.grid,
                            block: c.block,
                            shared: c.shared,
                            cluster: c.cluster,
                        });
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
                            role(crate::flash::native_mmvq::QUANTIZE_KEY),
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_interleave" if rows == 1 => Ok(()),
                        "native_interleave" => self.model.native_interleave_calls(
                            &crate::flash::native_mmvq::InterleaveInput {
                                inputs: o[2].value as u32,
                                rows,
                                input: range(0),
                                output: range(1),
                            },
                            role(crate::flash::native_mmvq::INTERLEAVE_KEY),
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
                                interleaved: Some(range(1)),
                                output: range(2),
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_qsa_index_projection" => {
                            self.model.native_qsa_index_projection_calls(
                                &IndexProjectionInput {
                                    layer,
                                    rows,
                                    role: o[2].value as u32,
                                    input: range(0),
                                    output: range(1),
                                },
                                &[],
                                self.maps,
                                &mut sink,
                            )
                        }
                        "native_qsa_attention" => self.model.native_qsa_attention_calls(
                            &AttentionInput {
                                layer,
                                rows,
                                bank: self.bank,
                                query: range(0),
                                query_gate: range(1),
                                steps: range(2),
                                ids: range(3),
                                scratch: range(4),
                                attention: range(5),
                                output: range(6),
                            },
                            [
                                role(chunks_key(1).unwrap()),
                                role(MERGE_KEY),
                                role(FWHT_KEY),
                                role(GATE_KEY),
                            ],
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_qsa_kv" => self.model.native_qsa_kv_calls(
                            &KvInput {
                                layer,
                                rows,
                                bank: self.bank,
                                key: range(0),
                                value: range(1),
                                steps: range(2),
                                positions: range(3),
                            },
                            [
                                role(norm_rope_key(true)),
                                role(FWHT_KEY),
                                role(kv_append_key(true)),
                            ],
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_qsa_query" => self.model.native_qsa_query_calls(
                            &QueryInput {
                                layer,
                                rows,
                                query_gate: range(0),
                                positions: range(1),
                                output: range(2),
                            },
                            [role(norm_rope_key(true)), role(FWHT_KEY)],
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_qsa_index" => self.model.native_qsa_index_calls(
                            &IndexInput {
                                layer,
                                rows,
                                bank: self.bank,
                                key: range(0),
                                query: range(1),
                                steps: range(2),
                                positions: range(3),
                                snapshot: range(4),
                                scores: range(5),
                                ids: range(6),
                            },
                            [
                                role(SNAPSHOT_KEY),
                                role(index_append_key(true)),
                                role(norm_rope_key(true)),
                                role(SCORES_KEY),
                                role(TOPK_KEY),
                            ],
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        _ => unreachable!(),
                    };
                    result.map_err(|_| modelos_core::Error::Invalid)
                }
            }
            let original = source();
            assert_eq!(original["index_calls"].as_array().unwrap().len(), 20);
            let parameter_bytes = RefCell::new(std::collections::BTreeMap::new());
            for layer in layers {
                for rows in 1..=8 {
                    let mut bytes = std::vec![0;crate::flash::arch::GRAPH_BYTES];
                    let n = match phase {
                        0 => crate::flash::arch::decode_qsa_index(&model, layer, &mut bytes),
                        1 => crate::flash::arch::decode_qsa_prepare(&model, layer, &mut bytes),
                        2 => crate::flash::arch::decode_qsa_attention(&model, layer, &mut bytes),
                        3 => crate::flash::arch::decode_qsa(&model, layer, &mut bytes),
                        _ => unreachable!(),
                    }
                    .unwrap();
                    let graph = Graph::parse(&bytes[..n]).unwrap();
                    let mut offsets = [0; MAX_BUFFERS];
                    let n = graph.layout(rows, &mut offsets).unwrap();
                    let arena = owner.map(0xa000000000, n);
                    let mut maps = state_refs.clone();
                    maps.extend(weights.iter());
                    maps.extend([&inputs, &arena]);
                    let slice = Slice {
                        model: &model,
                        bank: &bank,
                        maps: &maps,
                        calls: RefCell::new(Vec::new()),
                        parameter_bytes: &parameter_bytes,
                    };
                    assert_eq!(
                        graph::compose(
                            &graph,
                            &slice,
                            &Ports(&inputs, rows),
                            layer..layer + 1,
                            1 << crate::flash::arch::segment::ATTENTION,
                            rows,
                            arena.virtual_address()
                        )
                        .unwrap(),
                        if phase == 3 {
                            14
                        } else if phase == 1 {
                            2
                        } else {
                            1
                        }
                    );
                    let calls = slice.calls.borrow();
                    if phase == 3 {
                        check_full(
                            &model,
                            layer,
                            rows,
                            &calls
                                .iter()
                                .map(|c| (c.parameters.as_slice(), c.grid, c.block))
                                .collect::<Vec<_>>(),
                            inputs.virtual_address(),
                            arena.virtual_address(),
                            &offsets,
                            raw,
                        );
                        drop(calls);
                        owner.retire(arena);
                        continue;
                    }
                    if phase == 2 {
                        check_attention(
                            &model,
                            layer,
                            rows,
                            &calls
                                .iter()
                                .map(|c| (c.parameters.as_slice(), c.grid, c.block))
                                .collect::<Vec<_>>(),
                            inputs.virtual_address(),
                            arena.virtual_address(),
                            &offsets,
                            raw,
                        );
                        drop(calls);
                        owner.retire(arena);
                        continue;
                    }
                    if phase == 1 {
                        check_prepare(
                            &model,
                            layer,
                            rows,
                            &calls
                                .iter()
                                .map(|c| (c.parameters.as_slice(), c.grid, c.block))
                                .collect::<Vec<_>>(),
                            inputs.virtual_address(),
                            arena.virtual_address(),
                            raw,
                        );
                        drop(calls);
                        owner.retire(arena);
                        continue;
                    }
                    assert_eq!(calls.len(), 5);
                    let snapshot =
                        crate::flash::record::<Snapshot>(&calls[0].parameters, 0).unwrap();
                    let append =
                        crate::flash::record::<IndexAppend>(&calls[1].parameters, 0).unwrap();
                    let norm = crate::flash::record::<NormRope>(&calls[2].parameters, 0).unwrap();
                    let score = crate::flash::record::<Scores>(&calls[3].parameters, 0).unwrap();
                    let top = crate::flash::record::<TopK>(&calls[4].parameters, 0).unwrap();
                    let state =
                        crate::flash::state::qsa_layer(raw, layer / g.attention_interval).unwrap();
                    assert_eq!(
                        snapshot.input,
                        schema.address(state.running.tail, 1536).unwrap()
                    );
                    assert_eq!(
                        (snapshot.output, snapshot.vectors),
                        (arena.virtual_address() + offsets[0], 96)
                    );
                    assert_eq!(
                        (append.tail, append.input),
                        (snapshot.input, inputs.virtual_address())
                    );
                    assert_eq!(
                        append.block_positions,
                        schema.address(state.running.block_position, 4).unwrap()
                    );
                    assert_eq!(
                        append.pooled,
                        schema
                            .address(
                                state.running.pooled,
                                u64::from(state.running.pooled_rows) * 512
                            )
                            .unwrap()
                    );
                    assert_eq!((append.steps, append.position_stride), (rows, 4));
                    assert_eq!(
                        (norm.input, norm.output),
                        (
                            inputs.virtual_address() + 65536,
                            inputs.virtual_address() + 65536
                        )
                    );
                    assert_eq!(score.query, norm.output);
                    assert_eq!(score.pooled, append.pooled);
                    assert_eq!(score.dead, append.dead);
                    assert_eq!(
                        (score.rows, score.max_blocks, top.max_blocks),
                        (rows, u64::from(state.running.pooled_rows), score.max_blocks)
                    );
                    assert_eq!(score.steps, append.positions);
                    assert_eq!(top.steps, score.steps);
                    assert_eq!(top.scores, score.output);
                    assert_eq!(top.capacity, u64::from(g.idx_top_k + 3));
                    assert_eq!(top.output, arena.virtual_address() + offsets[2]);
                    assert_eq!(calls[4].cluster.unwrap().dimensions, [8, 1, 1]);
                    assert_eq!(calls[4].shared, score.max_blocks.div_ceil(8) as u32 * 4);
                    // Rebind only pointer fields. All scalar arguments, structure
                    // members and launch geometry retain the original verifier ABI.
                    if layer == g.attention_interval - 1 && [1, 2, 4, 5, 6].contains(&rows) {
                        let mut bindings = std::collections::BTreeMap::new();
                        for (i, kind, pointers) in [
                            (1, "index", &[0, 8, 32, 48, 56, 64, 72, 112, 120, 128][..]),
                            (2, "index_norm", &[0, 16, 24, 72, 80, 88, 96][..]),
                            (3, "scores", &[0, 8, 16, 24, 48][..]),
                            (4, "topk", &[0, 8, 32][..]),
                        ] {
                            let c = original["index_calls"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .find(|v| v["rows"] == rows && v["kind"] == kind)
                                .unwrap();
                            let mut raw: Vec<u8> = c["parameters"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|v| v.as_u64().unwrap() as u8)
                                .collect();
                            for &at in pointers {
                                let old = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
                                let new = u64::from_le_bytes(
                                    calls[i].parameters[at..at + 8].try_into().unwrap(),
                                );
                                if old == 0 {
                                    assert_eq!(new, 0);
                                } else {
                                    if let Some(previous) = bindings.insert(old, new) {
                                        assert_eq!(previous, new);
                                    }
                                    raw[at..at + 8].copy_from_slice(&new.to_le_bytes());
                                }
                            }
                            let padding = match kind {
                                "index" => 140,
                                "index_norm" => 108,
                                "scores" => 196,
                                _ => raw.len(),
                            };
                            assert_eq!(
                                &raw[..padding],
                                &calls[i].parameters[..padding],
                                "{kind}, rows{rows}"
                            );
                            // OriginalPrograms exposes QMD cluster counts;
                            // Call carries CTA counts for CUDA's builtin grid.
                            let mut grid: [u32; 3] =
                                serde_json::from_value(c["grid"].clone()).unwrap();
                            if kind == "topk" {
                                grid[0] *= 8;
                            }
                            assert_eq!(calls[i].grid, grid);
                            assert_eq!(serde_json::json!(calls[i].block), c["block"]);
                        }
                    }
                    // Aliased commit inputs must fail before any launch is emitted.
                    let key = crate::flash::program::locate(
                        &maps,
                        inputs.virtual_address(),
                        u64::from(rows) * 128 * 4,
                    )
                    .unwrap();
                    let query =
                        crate::flash::program::locate(&maps, norm.input, u64::from(rows) * 512 * 4)
                            .unwrap();
                    let steps =
                        crate::flash::program::locate(&maps, score.steps, u64::from(rows) * 16)
                            .unwrap();
                    let positions =
                        crate::flash::program::locate(&maps, norm.positions, u64::from(rows) * 16)
                            .unwrap();
                    let mut count = 0;
                    assert!(model
                        .native_qsa_index_calls(
                            &IndexInput {
                                layer,
                                rows,
                                bank: &bank,
                                key,
                                query,
                                steps,
                                positions,
                                snapshot: crate::flash::program::locate(&maps, key.address(), 1536)
                                    .unwrap(),
                                scores: crate::flash::program::locate(
                                    &maps,
                                    score.output,
                                    u64::from(rows) * score.max_blocks * 4
                                )
                                .unwrap(),
                                ids: crate::flash::program::locate(
                                    &maps,
                                    top.output,
                                    u64::from(rows) * top.capacity * 4
                                )
                                .unwrap(),
                            },
                            [
                                role(SNAPSHOT_KEY),
                                role(index_append_key(true)),
                                role(norm_rope_key(true)),
                                role(SCORES_KEY),
                                role(TOPK_KEY)
                            ],
                            &[],
                            &maps,
                            &mut |_| {
                                count += 1;
                                Ok(())
                            }
                        )
                        .is_err());
                    assert_eq!(count, 0);
                    owner.retire(arena);
                }
            }
            owner.retire(inputs);
            for m in weights {
                owner.retire(m);
            }
            for m in state_maps {
                owner.retire(m);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

fn check_prepare(
    model: &crate::flash::Model<'_>,
    layer: u32,
    rows: u32,
    calls: &[(&[u8], [u32; 3], [u32; 3])],
    inputs: u64,
    query: u64,
    state_raw: &[u8],
) {
    assert_eq!(calls.len(), 6);
    let decode_norm = |i: usize| crate::flash::record::<NormRope>(calls[i].0, 0).unwrap();
    let kn = decode_norm(0);
    let qn = decode_norm(4);
    let kv = crate::flash::record::<KvAppend>(calls[3].0, 0).unwrap();
    let g = model.prompt().weights().geometry().unwrap();
    let state = crate::flash::state::qsa_layer(state_raw, layer / g.attention_interval).unwrap();
    let schema = model.slot_schema(0).unwrap();
    assert_eq!(
        (kn.input, kn.output, kv.current_key),
        (inputs + 262144, inputs + 262144, inputs + 262144)
    );
    assert_eq!(kv.current_value, inputs + 327680);
    assert_eq!(kv.steps, inputs + 131072);
    assert_eq!(
        kn.positions,
        inputs + if rows == 1 { 917504 } else { 851968 }
    );
    assert_eq!(qn.positions, inputs + 917504);
    assert_eq!((qn.input, qn.output), (inputs + 393216, query));
    for (actual, address, bytes) in [
        (kv.key, state.pool.key, 1),
        (kv.value, state.pool.value, 1),
        (kv.key_scale, state.pool.key_scale, 2),
        (kv.value_scale, state.pool.value_scale, 2),
        (kv.page_table, state.pool.page_table_va, 4),
    ] {
        assert_eq!(actual, schema.address(address, bytes).unwrap());
    }
    assert_eq!(
        kn.gamma,
        model.prompt().weights().tensor(layer, 22).unwrap().data
    );
    assert_eq!(
        qn.gamma,
        model.prompt().weights().tensor(layer, 21).unwrap().data
    );
    for (i, address, vectors) in [
        (1, kn.output, rows * 2),
        (2, kv.current_value, rows * 2),
        (5, query, rows * 24),
    ] {
        let mut raw = calls[i].0.to_vec();
        raw.resize(32, 0);
        let fwht = crate::flash::record::<Fwht>(&raw, 0).unwrap();
        assert_eq!(
            (fwht.input, fwht.output, fwht.rows, fwht.scale),
            (address, address, u64::from(vectors), 0x3d800000)
        );
    }
    let original = source();
    assert_eq!(original["prepare_calls"].as_array().unwrap().len(), 30);
    if layer != g.attention_interval - 1 || ![1, 2, 4, 5, 6].contains(&rows) {
        return;
    }
    let mut bindings = std::collections::BTreeMap::new();
    for (i, kind, pointers) in [
        (0, "key_norm", &[0, 16, 24, 72, 80, 88, 96][..]),
        (1, "key_fwht", &[0, 8][..]),
        (2, "value_fwht", &[0, 8][..]),
        (
            3,
            "kv",
            &[
                0, 8, 16, 24, 32, 40, 48, 56, 80, 88, 96, 104, 112, 120, 128, 136,
            ][..],
        ),
        (4, "query_norm", &[0, 16, 24, 72, 80, 88, 96][..]),
        (5, "query_fwht", &[0, 8][..]),
    ] {
        let c = original["prepare_calls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["rows"] == rows && v["kind"] == kind)
            .unwrap();
        let mut raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        for &at in pointers {
            let old = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
            let new = u64::from_le_bytes(calls[i].0[at..at + 8].try_into().unwrap());
            if old == 0 {
                assert_eq!(new, 0);
            } else {
                if let Some(previous) = bindings.insert(old, new) {
                    assert_eq!(previous, new);
                }
                raw[at..at + 8].copy_from_slice(&new.to_le_bytes());
            }
        }
        let size = if kind.ends_with("norm") {
            108
        } else {
            raw.len()
        };
        assert_eq!(&raw[..size], &calls[i].0[..size], "{kind}, rows{rows}");
        assert_eq!(serde_json::json!(calls[i].1), c["grid"]);
        assert_eq!(serde_json::json!(calls[i].2), c["block"]);
    }
}

fn check_attention(
    model: &crate::flash::Model<'_>,
    layer: u32,
    rows: u32,
    calls: &[(&[u8], [u32; 3], [u32; 3])],
    inputs: u64,
    arena: u64,
    offsets: &[u64],
    raw_state: &[u8],
) {
    assert_eq!(calls.len(), 4);
    let part = crate::flash::record::<Chunks>(calls[0].0, 0).unwrap();
    let merge = crate::flash::record::<Merge>(calls[1].0, 0).unwrap();
    let mut padded = calls[2].0.to_vec();
    padded.resize(32, 0);
    let fwht = crate::flash::record::<Fwht>(&padded, 0).unwrap();
    let gate = crate::flash::record::<Gate>(calls[3].0, 0).unwrap();
    let g = model.prompt().weights().geometry().unwrap();
    let s = crate::flash::state::qsa_layer(raw_state, layer / g.attention_interval)
        .unwrap()
        .pool;
    let bank = model.slot_schema(0).unwrap();
    assert_eq!(part.query, inputs + (1 << 20));
    assert_eq!(part.ids, inputs + (3 << 19));
    assert_eq!(part.steps, inputs + 131072);
    for (actual, address) in [
        (part.pools.storage.key_q8, s.key),
        (part.pools.storage.value_q8, s.value),
        (part.pools.storage.key_scale, s.key_scale),
        (part.pools.storage.value_scale, s.value_scale),
        (part.pools.page_table, s.page_table_va),
    ] {
        assert_eq!(actual, bank.address(address, 4).unwrap());
    }
    assert_eq!(
        (
            part.pools.storage.key_f16,
            part.pools.storage.value_f16,
            part.pools.storage.key_q4,
            part.pools.storage.value_q4
        ),
        (0, 0, 0, 0)
    );
    let capacity = g.idx_top_k + 3;
    let chunks = capacity.div_ceil(64);
    let stride = attention_scratch_floats(g.heads, g.head_dim, capacity).unwrap();
    assert_eq!(
        (part.capacity, part.chunks, part.scratch_stride),
        (capacity, chunks, stride)
    );
    assert_eq!(part.accumulators, arena + offsets[0]);
    assert_eq!(
        part.maxima,
        part.accumulators + u64::from(chunks) * u64::from(g.heads) * u64::from(g.head_dim) * 4
    );
    assert_eq!(
        part.sums,
        part.maxima + u64::from(chunks) * u64::from(g.heads) * 4
    );
    assert_eq!(
        (
            merge.accumulators,
            merge.maxima,
            merge.sums,
            merge.steps,
            merge.scratch_stride
        ),
        (
            part.accumulators,
            part.maxima,
            part.sums,
            part.steps,
            part.scratch_stride
        )
    );
    assert_eq!(
        (merge.output, fwht.input, fwht.output, gate.attention),
        (
            arena + offsets[1],
            arena + offsets[1],
            arena + offsets[1],
            arena + offsets[1]
        )
    );
    assert_eq!(
        (fwht.rows, fwht.scale),
        (u64::from(rows) * u64::from(g.heads), 0x3d800000)
    );
    assert_eq!(
        (gate.query_gate, gate.output, gate.heads, gate.dimension),
        (
            inputs + 393216,
            arena + offsets[2],
            rows * g.heads,
            g.head_dim
        )
    );
    let source = source();
    assert_eq!(source["attention_calls"].as_array().unwrap().len(), 20);
    if layer != g.attention_interval - 1 || ![1, 2, 4, 5, 6].contains(&rows) {
        return;
    }
    let mut bindings = std::collections::BTreeMap::new();
    for (i, kind, pointers) in [
        (
            0,
            "chunks",
            &[0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 112, 120, 128][..],
        ),
        (1, "merge", &[0, 8, 16, 32, 40][..]),
        (2, "attention_fwht", &[0, 8][..]),
        (3, "gate", &[0, 8, 16][..]),
    ] {
        let c = source["attention_calls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["rows"] == rows && v["kind"] == kind)
            .unwrap();
        let mut raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        for &at in pointers {
            let old = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
            let new = u64::from_le_bytes(calls[i].0[at..at + 8].try_into().unwrap());
            if old == 0 {
                assert_eq!(new, 0);
            } else {
                if let Some(previous) = bindings.insert(old, new) {
                    assert_eq!(previous, new);
                }
                raw[at..at + 8].copy_from_slice(&new.to_le_bytes());
            }
        }
        assert_eq!(raw, calls[i].0, "{kind}, rows{rows}");
        assert_eq!(serde_json::json!(calls[i].1), c["grid"]);
        assert_eq!(serde_json::json!(calls[i].2), c["block"]);
    }
}

#[test]
fn original_index_projection_arguments_retain_single_and_exact_multi_abis() {
    let source = source();
    let calls = source["projection_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 10);
    for c in calls {
        let v = &c["values"];
        let get = |i: usize| v[i].as_u64().unwrap();
        let rows = c["rows"].as_u64().unwrap() as u32;
        let columns = if c["role"] == 23 { 128 } else { 512 };
        let args = if rows == 1 {
            IndexProjection {
                input: get(0),
                weight: get(1),
                output: get(2),
                inputs: get(3) as u32,
                rows,
                ..IndexProjection::default()
            }
        } else {
            IndexProjection {
                input: get(0),
                input_stride: get(1),
                weight: get(2),
                output: get(3),
                output_stride: get(4),
                inputs: get(5) as u32,
                rows,
            }
        };
        assert!(c["name"]
            .as_str()
            .unwrap()
            .ends_with(index_projection_key(rows).unwrap()));
        assert_eq!(args.inputs, 2560);
        let raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        assert_eq!(args.parameters().unwrap().bytes(), raw);
        assert_eq!(c["grid"], serde_json::json!([columns, 1, 1]));
        assert_eq!(c["block"], serde_json::json!([256, 1, 1]));
    }
}

fn check_full(
    model: &crate::flash::Model<'_>,
    layer: u32,
    rows: u32,
    calls: &[(&[u8], [u32; 3], [u32; 3])],
    inputs: u64,
    arena: u64,
    offsets: &[u64],
    state_raw: &[u8],
) {
    use crate::flash::{arch::decode_qsa_buffer::*, native_mmvq as native};
    assert_eq!(calls.len(), if rows == 1 { 23 } else { 25 });
    let at = |i: u32| arena + offsets[i as usize];
    let g = model.prompt().weights().geometry().unwrap();
    let j = if rows == 1 { 1 } else { 2 };
    let mut quantized = calls[0].0.to_vec();
    quantized.resize(core::mem::size_of::<native::Quantize>(), 0);
    let q0 = crate::flash::record::<native::Quantize>(&quantized, 0).unwrap();
    assert_eq!(
        (q0.input, q0.output, q0.elements),
        (inputs + (7 << 18), at(MIXED_QUANTIZED), rows * g.n)
    );
    for (i, role, buffer) in [(j, 23, INDEX_KEY), (j + 1, 24, INDEX_QUERY)] {
        let w = model.prompt().weights().tensor(layer, role).unwrap();
        let args = IndexProjection {
            input: q0.input,
            input_stride: u64::from(g.n),
            weight: w.data,
            output: at(buffer),
            output_stride: u64::from(w.ne1),
            inputs: g.n,
            rows,
        };
        assert_eq!(args.parameters().unwrap().bytes(), calls[i].0);
        assert_eq!(calls[i].1, [w.ne1, 1, 1]);
        assert_eq!(calls[i].2, [256, 1, 1]);
    }
    for (i, role, input, il, output) in [
        (j + 2, 18, MIXED_QUANTIZED, MIXED_INTERLEAVED, KEY),
        (j + 3, 19, MIXED_QUANTIZED, MIXED_INTERLEAVED, VALUE),
        (j + 8, 17, MIXED_QUANTIZED, MIXED_INTERLEAVED, QUERY_GATE),
        (
            calls.len() - 1,
            20,
            GATED_QUANTIZED,
            GATED_INTERLEAVED,
            OUTPUT,
        ),
    ] {
        let w = model.prompt().weights().tensor(layer, role).unwrap();
        let warp_rows = model
            .prompt()
            .native_mmvq_for(w.kind, rows, w.ne1)
            .unwrap()
            .unwrap();
        let binding = crate::flash::PromptNativeMmvq {
            kind: w.kind,
            columns: rows,
            outputs: w.ne1,
            warp_rows,
        };
        let selected = native::Selection::new(binding, w.ne0).unwrap();
        let il = if rows == 1 {
            None
        } else {
            Some(native::Interleave::new(at(input), at(il), w.ne0, rows).unwrap())
        };
        let parameters = selected
            .parameters(
                native::Dot {
                    weights: w.native,
                    input: at(input),
                    output: at(output),
                    inputs: w.ne0,
                    outputs: w.ne1,
                },
                il.as_ref(),
            )
            .unwrap();
        assert_eq!(calls[i].0, parameters.bytes());
        assert_eq!(calls[i].1, selected.grid);
        assert_eq!(calls[i].2, selected.block);
    }
    let kn = crate::flash::record::<NormRope>(calls[j + 4].0, 0).unwrap();
    let kv = crate::flash::record::<KvAppend>(calls[j + 7].0, 0).unwrap();
    let qn = crate::flash::record::<NormRope>(calls[j + 9].0, 0).unwrap();
    let snapshot = crate::flash::record::<Snapshot>(calls[j + 11].0, 0).unwrap();
    let append = crate::flash::record::<IndexAppend>(calls[j + 12].0, 0).unwrap();
    let norm = crate::flash::record::<NormRope>(calls[j + 13].0, 0).unwrap();
    let score = crate::flash::record::<Scores>(calls[j + 14].0, 0).unwrap();
    let top = crate::flash::record::<TopK>(calls[j + 15].0, 0).unwrap();
    let part = crate::flash::record::<Chunks>(calls[j + 16].0, 0).unwrap();
    let merge = crate::flash::record::<Merge>(calls[j + 17].0, 0).unwrap();
    let gate = crate::flash::record::<Gate>(calls[j + 19].0, 0).unwrap();
    assert_eq!(
        (kn.input, kn.output, kv.current_key),
        (at(KEY), at(KEY), at(KEY))
    );
    assert_eq!(kv.current_value, at(VALUE));
    assert_eq!((qn.input, qn.output), (at(QUERY_GATE), at(QUERY)));
    assert_eq!(
        (append.input, norm.input, norm.output, score.query),
        (
            at(INDEX_KEY),
            at(INDEX_QUERY),
            at(INDEX_QUERY),
            at(INDEX_QUERY)
        )
    );
    assert_eq!(
        (snapshot.output, append.tail),
        (at(SNAPSHOT), snapshot.input)
    );
    assert_eq!((score.output, top.scores), (at(SCORES), at(SCORES)));
    assert_eq!(
        (top.output, part.ids, part.query),
        (at(IDS), at(IDS), at(QUERY))
    );
    assert_eq!(
        (part.accumulators, merge.accumulators),
        (at(SCRATCH), at(SCRATCH))
    );
    assert_eq!(
        (merge.output, gate.attention),
        (at(ATTENTION), at(ATTENTION))
    );
    assert_eq!((gate.query_gate, gate.output), (at(QUERY_GATE), at(GATED)));
    let mut quantized = calls[j + 20].0.to_vec();
    quantized.resize(core::mem::size_of::<native::Quantize>(), 0);
    let quant = crate::flash::record::<native::Quantize>(&quantized, 0).unwrap();
    assert_eq!(
        (quant.input, quant.output, quant.elements),
        (at(GATED), at(GATED_QUANTIZED), rows * g.heads * g.head_dim)
    );
    assert_eq!(
        (
            kv.steps,
            append.positions,
            score.steps,
            top.steps,
            part.steps,
            merge.steps
        ),
        (
            inputs + 131072,
            inputs + 131072,
            inputs + 131072,
            inputs + 131072,
            inputs + 131072,
            inputs + 131072
        )
    );
    let s = crate::flash::state::qsa_layer(state_raw, layer / g.attention_interval).unwrap();
    let bank = model.slot_schema(0).unwrap();
    assert_eq!(snapshot.input, bank.address(s.running.tail, 1536).unwrap());
    assert_eq!(
        part.pools.page_table,
        bank.address(s.pool.page_table_va, 4).unwrap()
    );
    assert_eq!(part.pools.storage.key_q8, kv.key);
    assert_eq!(part.pools.storage.value_q8, kv.value);
}

/// Exercise the production encoder and retained original modules in memory.
/// This fixture can add newly declared entries while the canonical producer
/// queues behind a running guest; it writes no second catalogue/build file.
fn catalogue() -> &'static [u8] {
    static CATALOGUE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    CATALOGUE.get_or_init(|| {
        let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import re,sys
from pathlib import Path
from models.flash.prompt import HEADER,MODULE,ENTRY,MMQ,QUANTIZE,NATIVE_HEADER,NATIVE_MMVQ,encode
from models.flash.programs import NATIVE_QSA_KERNELS,functions
from tools.paths import paths,build_locks
with build_locks(paths['build']):
 raw=Path('/workspaces/core/mtp-build/capture/flash-8k/flash-prompt-modules.bin').read_bytes()
h=HEADER.unpack_from(raw)
modules=[raw[a:a+n] for a,n in (MODULE.unpack_from(raw,h[8]+i*MODULE.size) for i in range(h[4]))]
entries=[]
for i in range(h[5]):
 m,n=ENTRY.unpack_from(raw,h[9]+i*ENTRY.size)
 entries.append((m,None if m==0xffffffff else raw[n:raw.index(b'\0',n)].decode('ascii')))
names={n for _,n in entries}
found=None
for _,space,ident,targs,source in NATIVE_QSA_KERNELS:
 pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
 if any(n and pattern.search(n) and source in n for n in names):continue
 if found is None:found=[functions(m) for m in modules]
 matches=[(m,n) for m,fs in enumerate(found) for n in fs if pattern.search(n) and source in n]
 assert len(matches)==1,(ident,targs,matches)
 entries.append(matches[0]);names.add(matches[0][1])
if len(entries)==h[5]:sys.stdout.buffer.write(raw)
else:
 mmq=[MMQ.unpack_from(raw,h[10]+i*MMQ.size) for i in range(h[6])]
 quantize=[QUANTIZE.unpack_from(raw,h[11]+i*QUANTIZE.size) for i in range(h[7])]
 count,at,device,_=NATIVE_HEADER.unpack_from(raw,HEADER.size)
 native=dict(device_class=device,rows=[NATIVE_MMVQ.unpack_from(raw,at+i*NATIVE_MMVQ.size) for i in range(count)])
 sys.stdout.buffer.write(encode(modules,entries,mmq,quantize,nv_module=h[14],nv_asm=h[15],chunk=h[16],parallel=h[17],
     weights=raw[h[18]:h[18]+h[19]],native_mmvq=native))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        output.stdout
    })
}
