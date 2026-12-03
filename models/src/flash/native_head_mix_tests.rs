// SPDX-License-Identifier: MIT
extern crate std;

use crate::flash::{self, native_hc, Model};
use std::vec::Vec;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        crate::flash::runtime::tests::original_capture(r#"
c=recipe
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 calls=a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(p['qmds']-24,p['qmds'])))
 v=[v for v in calls if 'gr_up_v4_kernel' in v['name']][-1]
 pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
 raw=a.parameter_bytes(pub,v['constant0']+0x380,1376)
 out.append(dict(rows=rows,name=v['name'],parameters=list(raw),grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#)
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
    let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
    let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
    unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
    let weights = model.prompt().weights();
    let globals = [1, 2, 3].map(|role| weights.global(role).unwrap());
    for rows in [1, 2, 4, 5, 6] {
        let raw = source_bytes(rows);
        for i in 0..rows {
            let p =
                unsafe { modelos_core::image::record::<native_hc::Row>(&raw, u64::from(i) * native_hc::ROW_BYTES as u64) }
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
            unsafe { modelos_core::image::record::<u32>(
                &raw,
                (native_hc::MAX_ROWS * native_hc::ROW_BYTES + 8) as u64
            ) }
            .unwrap(),
            rows
        );
    }
}
