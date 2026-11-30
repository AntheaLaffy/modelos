// SPDX-License-Identifier: MIT
//! Original window parameters and ELF layouts; no GPU execution or values.
extern crate std;
use super::*;
use std::vec::Vec;


#[test]
fn verifier_gdn_arguments_retain_the_original_groups_tail_and_solo_keep() {
    assert_eq!(core::mem::size_of::<Conv>(), 56);
    assert_eq!(core::mem::size_of::<Ab>(), 72);
    assert_eq!(core::mem::size_of::<Groups>(), GROUP_BYTES);
    assert_eq!(core::mem::size_of::<Step>(), STEP_BYTES);
    assert_eq!(core::mem::offset_of!(Step, groups), 112);
    let source = std::process::Command::new("python3")
        .current_dir("/workspaces/repository").arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
out=[]
for rows in [1,2,4,5,6]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 for c in a.invocations(p['name'],ordinals=set(range(64))):
  kind=next((k for k in ['gdn_ab_multi','gdn_conv_l2_multi','gdn_step_norm_multi'] if k in c['name']),None)
  if kind is None or kind in seen:continue
  seen.add(kind)
  size=max(off+n for _,off,n in c['layout'])
  pub=next((v for v in p['publications'] if v['seq']==c['publication']),None)
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  out.append(dict(rows=rows,kind=kind,name=c['name'],layout=c['layout'],parameters=list(raw),grid=c['grid'],block=c['block']))
names=sorted({r[0] for rows in a.found.values() for r in rows if 'verify_kernels_cu' in r[0] and 'gdn_' in r[0]})
print(json.dumps(dict(calls=out,names=names)))
"#).output().unwrap();
    assert!(
        source.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&source.stderr)
    );
    let source: serde_json::Value = serde_json::from_slice(&source.stdout).unwrap();
    let names: Vec<_> = source["names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    for rows in 1..=8 {
        assert_eq!(
            names
                .iter()
                .filter(|n| n.ends_with(ab_key(rows).unwrap()))
                .count(),
            1
        );
    }
    assert!(ab_key(0).is_err());
    assert!(ab_key(9).is_err());
    assert_eq!(names.iter().filter(|n| n.ends_with(CONV_KEY)).count(), 1);
    for all in [false, true] {
        for q8 in [false, true] {
            assert_eq!(
                names
                    .iter()
                    .filter(|n| n.ends_with(step_key(all, q8)))
                    .count(),
                1
            );
        }
    }
    let calls = source["calls"].as_array().unwrap();
    assert_eq!(calls.len(), 15);
    for c in calls {
        let rows = c["rows"].as_u64().unwrap() as u32;
        let raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let mut padded = raw.clone();
        padded.resize(STEP_BYTES, 0);
        let name = c["name"].as_str().unwrap();
        let actual = match c["kind"].as_str().unwrap() {
            "gdn_ab_multi" => {
                let p = crate::flash::record::<Ab>(&padded, 0).unwrap();
                assert_eq!((p.hidden, p.heads, p.rows), (2560, 48, rows));
                assert!(name.ends_with(ab_key(rows).unwrap()));
                assert_eq!(c["grid"], serde_json::json!([48, 1, 1]));
                assert_eq!(c["block"], serde_json::json!([64, 1, 1]));
                p.parameters().bytes().to_vec()
            }
            "gdn_conv_l2_multi" => {
                let p = crate::flash::record::<Conv>(&padded, 0).unwrap();
                assert_eq!((p.channels, p.qk_heads, p.first), (10240, 32, 0));
                assert_eq!(p.commit, rows == 1);
                assert!(name.ends_with(CONV_KEY));
                assert_eq!(c["grid"], serde_json::json!([80, rows, 1]));
                assert_eq!(c["block"], serde_json::json!([128, 1, 1]));
                p.parameters().bytes().to_vec()
            }
            "gdn_step_norm_multi" => {
                let p = crate::flash::record::<Step>(&padded, 0).unwrap();
                assert_eq!(
                    (
                        p.channels,
                        p.key_heads,
                        p.value_heads,
                        p.rows,
                        p.first_output
                    ),
                    (10240, 16, 48, rows, 0)
                );
                assert_eq!(p.keep != 0, rows == 1);
                assert_eq!(p.groups.count, 0);
                assert_eq!(p.q8_output, 0);
                assert!(name.ends_with(step_key(rows != 1, false)));
                assert_eq!(c["grid"], serde_json::json!([48, 1, 1]));
                assert_eq!(c["block"], serde_json::json!([128, 4, 1]));
                p.parameters().bytes().to_vec()
            }
            _ => unreachable!(),
        };
        assert_eq!(raw.len(), actual.len());
        for f in c["layout"].as_array().unwrap() {
            let offset = f[1].as_u64().unwrap() as usize;
            let bytes = f[2].as_u64().unwrap() as usize;
            // GdnGroups' final four bytes are structure alignment padding.
            let end = if offset == 112 {
                offset + GROUP_BYTES - 4
            } else {
                offset + bytes
            };
            assert_eq!(
                &raw[offset..end],
                &actual[offset..end],
                "{name} field at{offset}"
            );
        }
    }
}

#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use core::cell::RefCell;
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::state::transfer::MappedRange,
    model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS},
};
