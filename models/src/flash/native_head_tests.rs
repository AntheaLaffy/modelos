// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn greedy_parameters_match_original_full_and_draft_heads() {
    let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
c=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(c['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=c['prefill_kernel_modules'])
out=[]
for p in a.programs['programs']:
 if p['name'].startswith('window-'):ordinals=set(range(p['qmds']-12,p['qmds']))
 elif p['name'].startswith('mtp-draft-'):ordinals=None
 else:continue
 for v in a.invocations(p['name'],tolerate_missing=True,ordinals=ordinals):
  if 'sampler_greedy_cluster_kernel' not in v['name']:continue
  pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
  raw=a.parameter_bytes(pub,v['constant0']+0x380,24)
  out.append(dict(program=p['name'],name=v['name'],parameters=list(raw),layout=v['layout'],grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let calls: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let calls = calls.as_array().unwrap();
    let mut full = 0;
    let mut draft = 0;
    for c in calls {
        let raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let args = crate::flash::record::<Greedy>(&raw, 0).unwrap();
        let actual = args.parameters();
        // CUDA's four padding bytes between the int and pointer are unnamed.
        assert_eq!(&actual.bytes()[..12], &raw[..12]);
        assert_eq!(&actual.bytes()[16..], &raw[16..]);
        assert_eq!(
            c["layout"],
            serde_json::json!([[0, 0, 8], [1, 8, 4], [2, 16, 8]])
        );
        assert!(c["name"].as_str().unwrap().ends_with(GREEDY_KEY));
        if c["program"].as_str().unwrap().starts_with("window-") {
            assert_eq!(args.vocabulary, 248320);
            full += 1;
        } else {
            assert_eq!(args.vocabulary, 58963);
            draft += 1;
        }
        assert_eq!(c["grid"][0], 1, "QMD grid counts clusters, not CTAs");
        assert_eq!(c["block"], serde_json::json!([1024, 1, 1]));
    }
    assert_eq!(full, 5);
    assert!(draft >= 5);

    let prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
    let role = prompt.kernel_role(GREEDY_KEY).unwrap().unwrap();
    let e = prompt.kernel(role).unwrap().unwrap();
    let cubin = modelos_core::gpu::Cubin::parse(prompt.module(e.module).unwrap()).unwrap();
    let k = cubin.kernel(e.name).unwrap();
    let mut fields: Vec<_> = k
        .parameters()
        .map(|p| {
            let p = p.unwrap();
            (p.offset, p.bytes)
        })
        .collect();
    fields.sort();
    assert_eq!(fields, [(0, 8), (8, 4), (16, 8)]);
}
