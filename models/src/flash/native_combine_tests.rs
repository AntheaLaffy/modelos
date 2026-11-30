// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;

#[path = "../../../tests/support/gpu_program.rs"]
mod support;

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
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 for ident in ('add_hits_kernel','combine_k10_vec4'):
  call=next(v for v in a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(256))) if ident in v['name'])
  pub=next(v for v in p['publications'] if v['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  out.append(dict(rows=rows,name=call['name'],parameters=list(raw),layout=call['layout'],grid=call['grid'],block=call['block'],hit=ident=='add_hits_kernel'))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}
#[test]
fn native_combine_argument_data_keeps_original_hit_add_and_vector_sum() {
    assert_eq!(core::mem::size_of::<AddHits>(), 40);
    assert_eq!(core::mem::size_of::<Combine>(), 40);
    let calls = source().as_array().unwrap();
    assert_eq!(calls.len(), 10);
    for call in calls {
        let mut raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let original = raw.len();
        raw.resize(40, 0);
        if call["hit"] == true {
            let args = crate::flash::record::<AddHits>(&raw, 0).unwrap();
            assert_eq!(args.parameters().bytes(), &raw[..original]);
            assert_eq!(args.width, 2560);
            assert!(call["name"].as_str().unwrap().ends_with(ADD_KEY));
            assert_eq!(
                call["grid"],
                serde_json::json!([8, call["rows"].as_u64().unwrap() * 10, 1])
            );
            assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
        } else {
            let args = crate::flash::record::<Combine>(&raw, 0).unwrap();
            assert_eq!(args.parameters().bytes(), &raw[..original]);
            assert_eq!(args.vectors, 640);
            assert!(call["name"].as_str().unwrap().ends_with(COMBINE_KEY));
            assert_eq!(call["grid"], serde_json::json!([5, call["rows"], 1]));
            assert_eq!(call["block"], serde_json::json!([128, 1, 1]));
        }
        for (i, field) in call["layout"].as_array().unwrap().iter().enumerate() {
            assert_eq!(field[1], serde_json::json!(i * 8));
            assert_eq!(
                field[2],
                serde_json::json!(if call["hit"] == true && i == 4 { 4 } else { 8 })
            );
        }
    }
}
