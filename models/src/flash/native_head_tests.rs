// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;

#[test]
fn greedy_parameters_match_original_full_and_draft_heads() {
    let calls = crate::flash::runtime::tests::original_capture(r#"
c=recipe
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
"#);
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
        let args = unsafe { modelos_core::image::record::<Greedy>(&raw, 0) }.unwrap();
        let actual = args.parameters();
        // CUDA's four padding bytes between the int and pointer are unnamed.
        assert_eq!(&actual.bytes()[..12], &raw[..12]);
        assert_eq!(&actual.bytes()[16..], &raw[16..]);
        assert_eq!(
            c["layout"],
            serde_json::json!([[0, 0, 8], [1, 8, 4], [2, 16, 8]])
        );
        assert!(c["name"].as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(GREEDY_KEY)));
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
    let role = GREEDY_KEY;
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
