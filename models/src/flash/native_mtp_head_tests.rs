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

fn vocabulary(model: &Model<'_>, owner: &mut Owner) -> Mapping {
    let w = model
        .prompt()
        .weights()
        .head_tensor(Tensor::Vocabulary)
        .unwrap();
    owner.map(w.data, u64::from(w.ne0) * 4)
}
