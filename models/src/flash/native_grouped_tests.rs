// SPDX-License-Identifier: MIT
//! Original grouped Expert layout/ELF conformance; this is host argument data,
//! not a receipt that pointer tables or Expert blobs have been transferred.
extern crate std;
use super::*;
use std::vec::Vec;


fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        crate::flash::runtime::tests::original_capture(r#"
import json,re,struct
from models.flash.programs import NATIVE_MOE_KERNELS
c=recipe
names=sorted({v[0] for candidates in a.found.values() for v in candidates})
registered=[]
for role,space,ident,targs,origin in NATIVE_MOE_KERNELS:
 if not role.startswith('native_grouped'):continue
 pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
 matches=[n for n in names if pattern.search(n) and origin in n]
 assert len(matches)==1,(role,matches)
 registered+=matches
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 for call in a.invocations(p['name'],tolerate_missing=True):
  phase=next((phase for key,phase in (('native_gu_swiglu_kernel','gu'),('native_down_multi_kernel','down')) if key in call['name']),None)
  if phase is None:continue
  pub=next(pub for pub in p['publications'] if pub['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  if raw is None:continue
  gu,down=struct.unpack_from('<II',raw,40)
  key=(phase,gu,down,call['grid'][1])
  if key in seen:continue
  seen.add(key)
  out.append(dict(rows=rows,phase=phase,name=call['name'],parameters=list(raw),layout=call['layout'],grid=call['grid'],block=call['block']))
print(json.dumps(dict(calls=out,registered=registered)))
"#)
    })
}
#[test]
fn original_grouped_argument_data_retains_layout_and_both_entry_maps() {
    assert_eq!(core::mem::size_of::<ExpertLayout>(), 88);
    assert_eq!(core::mem::size_of::<Grouped>(), 136);
    assert_eq!(core::mem::offset_of!(Grouped, layout), 40);
    assert_eq!(core::mem::offset_of!(Grouped, output), 128);
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = crate::flash::Model::parse(&data).unwrap();
    let layouts: Vec<_> = (0..model.experts().layers())
        .map(|l| ExpertLayout::from_format(&model.experts().format(l).unwrap()))
        .collect();
    let source = source();
    let registered = source["registered"].as_array().unwrap();
    assert_eq!(registered.len(), 11);
    for kind in [18, 21, 22] {
        for staged in [false, true] {
            let key = grouped_gu_key(kind, staged).unwrap();
            assert_eq!(
                registered
                    .iter()
                    .filter(|v| v.as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(key)))
                    .count(),
                1
            );
        }
    }
    assert_eq!(
        registered
            .iter()
            .filter(|v| v
                .as_str()
                .unwrap()
                .ends_with(crate::flash::runtime::tests::kernel_name(grouped_gu_key(23, false).unwrap())))
            .count(),
        1
    );
    for kind in [20, 42] {
        for sub16 in [false, true] {
            let key = grouped_down_key(kind, sub16).unwrap();
            assert_eq!(
                registered
                    .iter()
                    .filter(|v| v.as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(key)))
                    .count(),
                1
            );
        }
    }
    let calls = source["calls"].as_array().unwrap();
    assert!(!calls.is_empty());
    for call in calls {
        let raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let args = unsafe { modelos_core::image::record::<Grouped>(&raw, 0) }.unwrap();
        let layout = layouts
            .iter()
            .find(|l| (l.gu_type, l.down_type) == (args.layout.gu_type, args.layout.down_type))
            .unwrap();
        assert_eq!(*layout, args.layout);
        let encoded = args.parameters();
        assert_eq!(encoded.bytes().len(), raw.len());
        // C++ alignment padding before d_signs is not an argument value.
        assert_eq!(&encoded.bytes()[..116], &raw[..116]);
        assert_eq!(&encoded.bytes()[120..], &raw[120..]);
        let name = call["name"].as_str().unwrap();
        let flag = name.contains("ELb1EEE");
        let key = if call["phase"] == "gu" {
            grouped_gu_key(args.layout.gu_type, flag).unwrap()
        } else {
            grouped_down_key(args.layout.down_type, flag).unwrap()
        };
        assert!(name.ends_with(crate::flash::runtime::tests::kernel_name(key)), "{name} != {key}");
        assert_eq!(
            call["block"],
            serde_json::json!([if call["phase"] == "gu" { 512 } else { 256 }, 1, 1])
        );
        for field in call["layout"].as_array().unwrap() {
            let at = field[1].as_u64().unwrap() as usize;
            let bytes = field[2].as_u64().unwrap() as usize;
            assert_eq!(
                (at, bytes),
                match field[0].as_u64().unwrap() {
                    0 => (0, 8),
                    1 => (8, 8),
                    2 => (16, 8),
                    3 => (24, 8),
                    4 => (32, 8),
                    5 => (40, 88),
                    6 => (128, 8),
                    _ => unreachable!(),
                }
            );
        }
    }
}
