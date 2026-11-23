// SPDX-License-Identifier: MIT
//! Original retained ELF argument extents, including by-value structures.
extern crate std;
use super::*;
use std::vec::Vec;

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
    let source=std::process::Command::new("python3").current_dir("/workspaces/repository")
      .arg("-c").arg(r#"
import json,re
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from models.flash.programs import NATIVE_QSA_KERNELS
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
out=[]
for rows in [1,2,4,5,6]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 for c in a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(1024))):
  kind=next((kind for key,kind in kinds.items() if key in c['name']),None)
  if kind is None or kind in seen:continue
  pub=next((v for v in p['publications'] if v['seq']==c['publication']),None)
  size=max(off+n for _,off,n in c['layout'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  if raw is None:continue
  seen.add(kind)
  out.append(dict(rows=rows,kind=kind,name=c['name'],layout=c['layout'],parameters=list(raw)))
print(json.dumps(dict(calls=out,registered=registered)))
"#).output().unwrap();
    assert!(
        source.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&source.stderr)
    );
    let source: serde_json::Value = serde_json::from_slice(&source.stdout).unwrap();
    let registered: Vec<_> = source["registered"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(registered.len(), 14);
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
    for key in [MERGE_KEY, SCORES_KEY, TOPK_KEY, GATE_KEY] {
        assert_eq!(
            registered.iter().filter(|n| n.ends_with(key)).count(),
            1,
            "{key}"
        );
    }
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
