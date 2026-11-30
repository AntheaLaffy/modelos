// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;


fn encoded(key: &str, v: &[u64]) -> Vec<u8> {
    match key {
        RESIDENT_KEY => Resident {
            ids: v[0],
            hits: v[1] as u32,
            top_k: v[2] as u32,
            pool: v[3],
            blob_bytes: v[4],
            pointers: v[5],
            starts: v[6],
            counts: v[7],
            destinations: v[8],
            tokens: v[9],
        }
        .parameters()
        .bytes()
        .to_vec(),
        QUANTIZE_KEY => QuantizeScaled {
            input: v[0],
            blocks_out: v[1],
            scales: v[2],
            blocks: v[3],
        }
        .parameters()
        .bytes()
        .to_vec(),
        GU_KEY => GateUp {
            pointers: v[0],
            starts: v[1],
            counts: v[2],
            tokens: v[3],
            input: v[4],
            scales: v[5],
            output: v[6],
            capacity: v[7] as u32,
        }
        .parameters()
        .bytes()
        .to_vec(),
        SWIGLU_KEY => SwiGluScaled {
            gate_up: v[0],
            pairs: v[1],
            blocks_out: v[2],
            scales: v[3],
        }
        .parameters()
        .bytes()
        .to_vec(),
        DOWN_KEY => Down {
            pointers: v[0],
            starts: v[1],
            counts: v[2],
            destinations: v[3],
            input: v[4],
            scales: v[5],
            output: v[6],
        }
        .parameters()
        .bytes()
        .to_vec(),
        _ => panic!("unexpected original kernel"),
    }
}

pub(super) fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
    let output=std::process::Command::new("python3").current_dir("/workspaces/repository")
        .arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
keys=('group_resident_kernel','quantize_q8_0_scaled_kernel','gu_grouped_t_kernel',
      'swiglu_quantize_q8_0_scaled_kernel','down_grouped_t_kernel')
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-draft-'):continue
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or not any(k in c['name'] for k in keys):continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  size=max(off+n for _,off,n in c['layout'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  out.append(dict(program=p['name'],name=c['name'],values=c['values'],parameters=list(raw),
   layout=c['layout'],grid=c['grid'],block=c['block']))
print(json.dumps(out))
"#).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
    })
}

#[test]
fn resident_s2_arguments_match_every_retained_mtp_draft() {
    let calls = source();
    let keys = [RESIDENT_KEY, QUANTIZE_KEY, GU_KEY, SWIGLU_KEY, DOWN_KEY];
    let mut counts = [0; 5];
    for c in calls.as_array().unwrap() {
        let index = keys
            .iter()
            .position(|k| c["name"].as_str().unwrap().ends_with(k))
            .unwrap();
        let v: Vec<u64> = serde_json::from_value(c["values"].clone()).unwrap();
        let raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
        let bytes = encoded(keys[index], &v);
        assert_eq!(bytes, raw);
        let (grid, threads) = match index {
            0 => {
                assert_eq!((v[1], v[2], v[4]), (10, 10, BLOB_BYTES));
                ([1, 1, 1], 128)
            }
            1 => {
                assert_eq!(v[3], u64::from(EMBEDDING / 32));
                ([v[3].div_ceil(4) as u32, 1, 1], 128)
            }
            2 => {
                assert_eq!(v[7], 10);
                ([2 * FF / 32, v[7] as u32, 1], 256)
            }
            3 => {
                assert_eq!(v[1], 10 * u64::from(FF));
                ([(v[1] / 32).div_ceil(8) as u32, 1, 1], 256)
            }
            _ => ([EMBEDDING / 64, 10, 1], 256),
        };
        assert_eq!(c["grid"], serde_json::json!(grid));
        assert_eq!(c["block"], serde_json::json!([threads, 1, 1]));
        counts[index] += 1;
    }
    assert_eq!(counts, [18; 5]);
}
