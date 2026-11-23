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

#[test]
fn greedy_calls_retain_cluster_geometry_and_admit_only_bound_operands() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = support::Owner::new();
            let logits = owner.map(0xb800000000, 8 * 248320 * 4);
            let ids = owner.map(0xb900000000, 4096);
            let private = owner.map(0xba00000000, 4096);
            fn range(m: &Mapping) -> MappedRange<'_> {
                MappedRange::new(m, 0, m.bytes()).unwrap()
            }
            let operands = [&logits, &ids, &private];
            let mut calls = Vec::new();
            let mut sink = |c: Call<'_>| {
                calls.push((
                    c.index,
                    c.parameters.to_vec(),
                    c.grid,
                    c.block,
                    c.shared,
                    c.cluster,
                ));
                Ok(())
            };
            for vocabulary in [248320, 58963] {
                for rows in 1..=8 {
                    model
                        .native_greedy_calls(
                            &Pick {
                                rows,
                                vocabulary,
                                logits: range(&logits),
                                ids: range(&ids),
                            },
                            &[range(&private)],
                            &operands,
                            &mut sink,
                        )
                        .unwrap();
                }
            }
            drop(sink);
            for (i, c) in calls.iter().enumerate() {
                let rows = (i % 8) as u32 + 1;
                let vocabulary = if i < 8 { 248320 } else { 58963 };
                assert_eq!(
                    c.0,
                    model.prompt().kernel_role(GREEDY_KEY).unwrap().unwrap()
                );
                let p = crate::flash::record::<Greedy>(&c.1, 0).unwrap();
                assert_eq!(
                    (p.logits, p.vocabulary, p.ids),
                    (logits.virtual_address(), vocabulary, ids.virtual_address())
                );
                assert_eq!(c.2, [8, rows, 1]);
                assert_eq!(c.3, [1024, 1, 1]);
                assert_eq!(c.4, 0);
                assert_eq!(c.5.unwrap().dimensions, [8, 1, 1]);
            }
            let mut emitted = 0;
            let mut refused = |_: Call<'_>| {
                emitted += 1;
                Ok(())
            };
            let valid = || Pick {
                rows: 2,
                vocabulary: 248320,
                logits: range(&logits),
                ids: range(&ids),
            };
            let alias = Pick {
                ids: range(&logits),
                ..valid()
            };
            assert_eq!(
                model.native_greedy_calls(&alias, &[], &operands, &mut refused),
                Err(Error::Invalid)
            );
            let private_write = Pick {
                ids: range(&private),
                ..valid()
            };
            assert_eq!(
                model.native_greedy_calls(
                    &private_write,
                    &[range(&private)],
                    &operands,
                    &mut refused
                ),
                Err(Error::Invalid)
            );
            assert_eq!(
                model.native_greedy_calls(&valid(), &[], &[&logits], &mut refused),
                Err(Error::Invalid)
            );
            let short = Pick {
                logits: MappedRange::new(&logits, 0, 4).unwrap(),
                ..valid()
            };
            assert_eq!(
                model.native_greedy_calls(&short, &[], &operands, &mut refused),
                Err(Error::Bounds)
            );
            let unaligned = Pick {
                ids: MappedRange::new(&ids, 1, 16).unwrap(),
                ..valid()
            };
            assert_eq!(
                model.native_greedy_calls(&unaligned, &[], &operands, &mut refused),
                Err(Error::Invalid)
            );
            for rows in [0, 65536] {
                assert_eq!(
                    model.native_greedy_calls(
                        &Pick { rows, ..valid() },
                        &[],
                        &operands,
                        &mut refused
                    ),
                    Err(Error::Invalid)
                );
            }
            assert_eq!(emitted, 0);
        })
        .unwrap()
        .join()
        .unwrap();
}
