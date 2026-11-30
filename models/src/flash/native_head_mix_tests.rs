// SPDX-License-Identifier: MIT
extern crate std;

#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use super::*;
use crate::flash::{self, native_hc};
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;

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
 calls=a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(p['qmds']-24,p['qmds'])))
 v=[v for v in calls if 'gr_up_v4_kernel' in v['name']][-1]
 pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
 raw=a.parameter_bytes(pub,v['constant0']+0x380,1376)
 out.append(dict(rows=rows,name=v['name'],parameters=list(raw),grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}

fn source_bytes(rows: u32) -> Vec<u8> {
    source()
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["rows"] == rows)
        .unwrap()["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect()
}

#[test]
fn final_mixer_source_has_global_weights_and_no_injection_or_write() {
    let data = flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let weights = model.prompt().weights();
    let globals = [1, 2, 3].map(|role| weights.global(role).unwrap());
    for rows in [1, 2, 4, 5, 6] {
        let raw = source_bytes(rows);
        for i in 0..rows {
            let p =
                flash::record::<native_hc::Row>(&raw, u64::from(i) * native_hc::ROW_BYTES as u64)
                    .unwrap();
            assert!(!p.apply);
            assert_eq!(
                (p.norm, p.down, p.up),
                (globals[0].data, globals[1].data, globals[2].data)
            );
            assert_eq!(
                (
                    p.inject,
                    p.injection_out,
                    p.previous_output,
                    p.previous_injection
                ),
                (0, 0, 0, 0)
            );
            assert_eq!(
                (
                    p.q8_down,
                    p.q8_up,
                    p.q8_inject,
                    p.q8_mixed,
                    p.q8_count,
                    p.down_scale,
                    p.up_scale
                ),
                (0, 0, 0, 0, 0, 0, 0)
            );
        }
        assert_eq!(
            flash::record::<u32>(
                &raw,
                (native_hc::MAX_ROWS * native_hc::ROW_BYTES + 8) as u64
            )
            .unwrap(),
            rows
        );
    }
}

struct Ports<'a>(&'a Mapping);
impl Places for Ports<'_> {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        assert_eq!(role, flash::vocabulary::MTP_RESIDUAL);
        Ok((self.0.virtual_address(), self.0.bytes()))
    }
}
struct Slice<'m, 'a, 'image> {
    model: &'m Model<'image>,
    maps: &'m [&'a Mapping],
    calls: RefCell<Vec<(Vec<u8>, [u32; 3], [u32; 3], u32)>>,
}
impl Slice<'_, '_, '_> {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> modelos_core::Result<()> {
        assert_eq!(op, "native_head_mix");
        let range = |i: usize| flash::program::locate(self.maps, o[i].value, o[i].bytes).unwrap();
        self.model
            .native_head_mix_calls(
                &Mix {
                    rows,
                    residual: range(0),
                    low: range(1),
                    scales: range(2),
                    mixed: range(3),
                    scratch: range(4),
                },
                &[],
                self.maps,
                &mut |c| {
                    self.calls.borrow_mut().push((
                        c.parameters.to_vec(),
                        c.grid,
                        c.block,
                        c.shared,
                    ));
                    Ok(())
                },
            )
            .map_err(|_| modelos_core::Error::Invalid)
    }
}
