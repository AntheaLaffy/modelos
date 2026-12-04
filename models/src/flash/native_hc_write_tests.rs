// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        crate::flash::runtime::tests::original_capture(r#"
c=recipe
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 ordinals=set(range(256))|set(range(p['qmds']-256,p['qmds']))
 for call in a.invocations(p['name'],tolerate_missing=True,ordinals=ordinals):
  if 'native_gr_postops_cu' not in call['name'] or '4postE' not in call['name']:continue
  pub=next(v for v in p['publications'] if v['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  out.append(dict(rows=rows,name=call['name'],parameters=list(raw),layout=call['layout'],grid=call['grid'],block=call['block']))
print(json.dumps(out))
"#)
    })
}
#[test]
fn native_boundary_write_matches_original_post_at_both_boundaries() {
    assert_eq!(core::mem::size_of::<Post>(), 48);
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = crate::flash::Model::parse(&data).unwrap();
    crate::flash::runtime::tests::with_entries(&model, |registry| {
    let calls = source().as_array().unwrap();
    assert_eq!(calls.len(), 10);
    for call in calls {
        let mut raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let bytes = raw.len();
        assert_eq!(bytes, 44);
        raw.resize(48, 0);
        let args = unsafe { modelos_core::image::record::<Post>(&raw, 0) }.unwrap();
        model.ordinary_calls(registry, "native_hc_write", 0, call["rows"].as_u64().unwrap() as u32,
            &[args.residual, args.value, args.injection], &[], &mut |step| {
                let crate::flash::program::Command::Kernel { parameters, .. } = step else { panic!("kernel") };
                assert_eq!(parameters, &raw[..bytes]); Ok(())
            }).unwrap();
        assert_eq!(args.residual, args.output);
        assert_eq!(
            (args.width, args.streams, args.scale),
            (2560, 4, 0.25f32.to_bits())
        );
        assert!(call["name"].as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(POST_KEY)));
        assert_eq!(call["grid"], serde_json::json!([40, call["rows"], 1]));
        assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
        for (i, p) in call["layout"].as_array().unwrap().iter().enumerate() {
            assert_eq!(
                p[1],
                serde_json::json!(if i < 4 { i * 8 } else { 32 + (i - 4) * 4 })
            );
            assert_eq!(p[2], serde_json::json!(if i < 4 { 8 } else { 4 }));
        }
    }
    });
}
