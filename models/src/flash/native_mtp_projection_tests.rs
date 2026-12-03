// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::collections::BTreeSet;
use std::vec::Vec;

#[test]
fn solo_mtp_q8_projections_keep_original_plain_abi_and_geometry() {
    let calls = crate::flash::runtime::tests::original_capture(r#"
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-'):continue
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or 'native_small_mmvq_kernelINS1_8Q80Block' not in c['name']:continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,32)
  out.append(dict(name=c['name'],values=c['values'],parameters=list(raw),grid=c['grid'],block=c['block']))
print(json.dumps(out))
"#);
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
        let prompt = crate::flash::Prompt::parse(crate::flash::runtime::tests::catalogue::load()).unwrap();
        let s = prompt.native_mmvq_for(8, dot.inputs, 1, dot.outputs).unwrap().unwrap();
        assert_eq!(s.layout, 0);
        assert!(c["name"].as_str().unwrap().contains(crate::flash::runtime::tests::kernel_name(s.kernel)));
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
    let prompt = crate::flash::Prompt::parse(crate::flash::runtime::tests::catalogue::load()).unwrap();
    for inputs in [2560, 6144] {
        for columns in 1..=8 {
            let s = prompt.native_mmvq_for(8, inputs, columns, 2560).unwrap().unwrap();
            assert_eq!(s.layout, u32::from(columns > 1));
            assert_eq!(s.block, [32, 4, 1]);
        }
    }
}
