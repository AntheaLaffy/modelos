// SPDX-License-Identifier: MIT
//! Original retained ELF argument extents, including by-value structures.
extern crate std;
use super::*;
use std::vec::Vec;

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
out=[];clusters=[]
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
  if kind=='topk':
   q=struct.unpack_from('<96I',a.qmds,p['qmd_offset']+c['qmd']*392+8)
   bank=a.parameter_bytes(pub,c['constant0'],0x380)
   clusters.append(dict(rows=rows,qmd=list(q),bank=list(bank),parameters=list(raw)))
name=next(n for n in registered if 'block_topk_cluster_kernel' in n)
m,= [m for m in modules(recipe['prefill_executable']) if name in functions(m)]
raw=Path(recipe['prefill_executable']).read_bytes()
offset=raw.index(m)
print(json.dumps(dict(calls=out,registered=registered,clusters=clusters,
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
