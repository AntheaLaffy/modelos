// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;

#[path = "../../../tests/support/gpu_program.rs"]
mod support;

pub(super) fn source() -> &'static serde_json::Value {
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
 calls=list(a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(256))))
 route=next(v for v in calls if 'native_router_cu' in v['name'])
 projection=next(v for v in calls if 'bf16_f32_mmvf' in v['name'] and v['values'] and v['values'][3 if 'multi_kernel' in v['name'] else 2]==route['values'][0])
 start=next(i for i,v in enumerate(calls) if v['qmd']>route['qmd'] and '27native_quantize_q8_1_kernelE' in v['name'])
 shared=[('shared'+str(i),v) for i,v in enumerate(calls[start:start+7])]
 expert_quantize=next(v for v in calls[start+7:] if '20quantize_q8_1_kernelE' in v['name'])
 for kind,v in [('projection',projection),('route',route)]+shared+[('expert_quantize',expert_quantize)]:
  pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
  size=max(off+n for _,off,n in v['layout']);raw=a.parameter_bytes(pub,v['constant0']+0x380,size)
  out.append(dict(rows=rows,kind=kind,name=v['name'],parameters=list(raw),grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}

#[test]
fn native_router_keeps_original_single_and_multi_arguments() {
    let source = source();
    let calls = source.as_array().unwrap();
    assert_eq!(
        calls
            .iter()
            .filter(|v| v["kind"] == "projection" || v["kind"] == "route")
            .count(),
        10
    );
    for c in calls.iter().filter(|c| c["kind"] == "route") {
        let rows = c["rows"].as_u64().unwrap() as u32;
        let raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let mut padded = raw.clone();
        padded.resize(32, 0);
        let mut args = crate::flash::record::<Route>(&padded, 0).unwrap();
        args.rows = rows;
        assert_eq!(args.parameters().unwrap().bytes(), raw);
        assert!(c["name"]
            .as_str()
            .unwrap()
            .ends_with(router_key(rows).unwrap()));
        assert_eq!(c["grid"], serde_json::json!([1, 1, 1]));
        assert_eq!(c["block"], serde_json::json!([32, 8, 1]));
    }
}

#[test]
fn resident_plan_arguments_follow_the_kernels_signature() {
    let a = ResidentPlan {
        ids: 1,
        entries: 2,
        top_k: 3,
        residency: 4,
        experts: 5,
        cache_base: 6,
        offsets: 7,
        blob: 8,
        plan: 9,
        capacity: 10,
        plan_err: 11,
    }
    .parameters();
    let word = |at: usize| u64::from_le_bytes(a.bytes()[at..at + 8].try_into().unwrap());
    assert_eq!(a.bytes().len(), 96);
    assert_eq!([word(0), word(16), word(32), word(40), word(48), word(56), word(64), word(72), word(88)], [1, 4, 6, 7, 8, 9, 10, 0, 11]);
    assert_eq!(&a.bytes()[8..16], &[2, 0, 0, 0, 3, 0, 0, 0]);
    assert_eq!(&a.bytes()[24..28], &[5, 0, 0, 0]);
}
