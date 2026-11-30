// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self,
    mtp::tensor as W,
    program::{Program, Registry},
    Model,
};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage},
    image::{FileRange, ProgramPayload},
    memory::Tier,
    Handle, Work,
};
use std::{collections::BTreeSet, vec::Vec};

#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

#[test]
fn solo_mtp_q8_projections_keep_original_plain_abi_and_geometry() {
    let output=std::process::Command::new("python3").current_dir("/workspaces/repository")
        .arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-'):continue
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or 'native_small_mmvq_kernelINS1_8Q80Block' not in c['name']:continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,32)
  out.append(dict(name=c['name'],values=c['values'],parameters=list(raw),grid=c['grid'],block=c['block']))
print(json.dumps(out))
"#).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let calls: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let mut shapes = BTreeSet::new();
    for c in calls.as_array().unwrap() {
        let v: Vec<u64> = serde_json::from_value(c["values"].clone()).unwrap();
        let dot = Dot {
            weights: v[0],
            input: v[1],
            output: v[2],
            inputs: v[3] as u32,
            outputs: v[4] as u32,
        };
        let s = Selection::new(
            PromptNativeMmvq {
                kind: 8,
                columns: 1,
                outputs: dot.outputs,
                warp_rows: 0,
            },
            dot.inputs,
        )
        .unwrap();
        assert_eq!(s.layout, Layout::Plain);
        assert!(c["name"].as_str().unwrap().contains(s.symbol.as_str()));
        let raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
        assert_eq!(s.parameters(dot, None).unwrap().bytes(), raw);
        assert_eq!(c["grid"], serde_json::json!(s.grid));
        assert_eq!(c["block"], serde_json::json!(s.block));
        shapes.insert((dot.inputs, dot.outputs));
    }
    assert_eq!(
        shapes,
        [
            (640, 2560),
            (2560, 512),
            (2560, 640),
            (2560, 2560),
            (2560, 12288),
            (6144, 2560)
        ]
        .into_iter()
        .collect()
    );
    // Large multi-column Q8_0 still needs the original wrapper's per-card
    // choice; this change admits only the unconditional single-column path.
    for inputs in [2560, 6144] {
        for columns in 2..=8 {
            assert!(Selection::new(
                PromptNativeMmvq {
                    kind: 8,
                    columns,
                    outputs: 2560,
                    warp_rows: 0
                },
                inputs
            )
            .is_err());
        }
    }
    assert!(Selection::new(
        PromptNativeMmvq {
            kind: 20,
            columns: 1,
            outputs: 2560,
            warp_rows: 0
        },
        2560
    )
    .is_err());
}
