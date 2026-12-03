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
 call=next(v for v in a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(256))) if 'combine_k10_vec4' in v['name'])
 pub=next(v for v in p['publications'] if v['seq']==call['publication'])
 size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
 out.append(dict(rows=rows,name=call['name'],parameters=list(raw),layout=call['layout'],grid=call['grid'],block=call['block']))
print(json.dumps(out))
"#)
    })
}
#[test]
fn native_combine_argument_data_keeps_the_original_vector_sum() {
    assert_eq!(core::mem::size_of::<Combine>(), 40);
    let calls = source().as_array().unwrap();
    assert_eq!(calls.len(), 5);
    for call in calls {
        let mut raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let original = raw.len();
        raw.resize(40, 0);
        let args = unsafe { modelos_core::image::record::<Combine>(&raw, 0) }.unwrap();
        assert_eq!(args.parameters().bytes(), &raw[..original]);
        assert_eq!(args.vectors, 640);
        assert!(call["name"].as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(COMBINE_KEY)));
        assert_eq!(call["grid"], serde_json::json!([5, call["rows"], 1]));
        assert_eq!(call["block"], serde_json::json!([128, 1, 1]));
        for (i, field) in call["layout"].as_array().unwrap().iter().enumerate() {
            assert_eq!(field[1], serde_json::json!(i * 8));
            assert_eq!(
                field[2],
                serde_json::json!(8)
            );
        }
    }
}
