// SPDX-License-Identifier: MIT
//! Original window parameters and ELF layouts; no GPU execution or values.
extern crate std;
use super::*;
use std::vec::Vec;
use crate::flash::{runtime::tests as runtime, vocabulary as V};
use modelos_core::{image::{bank_binding::Bank, BankBinding}, model::graph::Resolved};
#[path = "../../../tests/support/gpu_program.rs"]
mod support;


#[test]
fn verifier_gdn_arguments_retain_the_original_groups_tail_and_solo_keep() {
    assert_eq!(core::mem::size_of::<Groups>(), GROUP_BYTES);
    let source = crate::flash::runtime::tests::original_capture(r#"
out=[]
for rows in [1,2,4,5,6]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 for c in a.invocations(p['name'],ordinals=set(range(64))):
  kind=next((k for k in ['gdn_ab_multi','gdn_conv_l2_multi','gdn_step_norm_multi'] if k in c['name']),None)
  if kind is None or kind in seen:continue
  seen.add(kind)
  size=max(off+n for _,off,n in c['layout'])
  pub=next((v for v in p['publications'] if v['seq']==c['publication']),None)
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  out.append(dict(rows=rows,kind=kind,name=c['name'],layout=c['layout'],parameters=list(raw),grid=c['grid'],block=c['block']))
names=sorted({r[0] for rows in a.found.values() for r in rows if 'verify_kernels_cu' in r[0] and 'gdn_' in r[0]})
print(json.dumps(dict(calls=out,names=names)))
"#);
    let names: Vec<_> = source["names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    for rows in 1..=8 {
        assert_eq!(
            names
                .iter()
                .filter(|n| n.ends_with(crate::flash::runtime::tests::kernel_name(ab_key(rows).unwrap())))
                .count(),
            1
        );
    }
    assert!(ab_key(0).is_err());
    assert!(ab_key(9).is_err());
    assert_eq!(names.iter().filter(|n| n.ends_with(crate::flash::runtime::tests::kernel_name(CONV_KEY))).count(), 1);
    for all in [false, true] {
        for q8 in [false, true] {
            assert_eq!(
                names
                    .iter()
                    .filter(|n| n.ends_with(crate::flash::runtime::tests::kernel_name(step_key(all, q8))))
                    .count(),
                1
            );
        }
    }
    std::thread::Builder::new().stack_size(16 << 20).spawn(move || {
        let data = runtime::physical_parts().unwrap();
        let mut model = crate::flash::Model::parse(&data).unwrap();
        model.prompt = crate::flash::Prompt::parse(runtime::catalogue::load()).unwrap();
        runtime::with_entries(&model, |registry| {
            let mut owner = support::Owner::new();
            let g = model.prompt().weights().geometry();
            let spans = [(11,g.n*g.hv,2), (12,g.n*g.hv,2), (13,g.conv*g.channels().unwrap(),4), (14,g.s,4), (15,g.hv,4), (16,g.hv,4)]
                .map(|(role,n,width)| { let at = model.prompt().weights().tensor(0,role).unwrap().data; (at, at+u64::from(n)*width) });
            let start = spans.iter().map(|s| s.0).min().unwrap() & !4095;
            let end = spans.iter().map(|s| s.1).max().unwrap().next_multiple_of(4096);
            let weights = owner.map(start, end-start);
            let (state, bytes) = model.state().unwrap().gdn_layer(0);
            let state_map = owner.map(state & !4095, (state + bytes).next_multiple_of(4096) - (state & !4095));
            let arena = owner.map(0xb800000000, 4 << 20);
            let maps = [&weights, &state_map, &arena];
            let bank = unsafe { BankBinding::after_activation(Bank::new(&[], 1, 0).unwrap(), &maps, None) };
            let calls = source["calls"].as_array().unwrap();
            assert_eq!(calls.len(), 15);
            for c in calls {
                let rows = c["rows"].as_u64().unwrap() as u32;
                let raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
                let (phase, key, fields): (_, _, &[(usize, usize)]) = match c["kind"].as_str().unwrap() {
                    "gdn_ab_multi" => (1, ab_key(rows).unwrap(), &[(56,68)]),
                    "gdn_conv_l2_multi" => (0, CONV_KEY, &[(32,49)]),
                    "gdn_step_norm_multi" => (2, step_key(rows != 1, false), &[(16,20),(56,60),(72,84),(96,100),(104,112)]),
                    _ => unreachable!(),
                };
                let groups = [V::BankGroup::new(&bank, 0, rows)];
                let vocabulary = V::Vocabulary { model: &model, registry, operands: &maps,
                    banks: V::BankGroups::new(&groups, rows), plans: &[], positions: None, input: None, patch_copies: false };
                let mut o: [_; 9] = core::array::from_fn(|i| Resolved { kind: 0,
                    value: arena.virtual_address() + i as u64 * (256 << 10), bytes: 256 << 10 });
                o[3].bytes = if rows == 1 { 4 } else { 0 };
                o[8] = Resolved { kind: 0, value: phase, bytes: 0 };
                let actual = V::tests::observe(&vocabulary, "native_gdn_phase", 0, rows, &o, key);
                assert_eq!(actual.len(), if phase == 0 { rows as usize } else { 1 });
                let a = &actual[0];
                assert_eq!(raw.len(), a.bytes.len());
                for &(start, end) in fields { assert_eq!(&raw[start..end], &a.bytes[start..end]); }
                assert!(c["name"].as_str().unwrap().ends_with(runtime::kernel_name(key)));
                assert_eq!(c["block"], serde_json::json!(a.block));
                assert_eq!(a.grid, match phase { 0 => [80,1,1], 1 => [48,1,1], _ => [48,rows,1] });
                if phase == 2 {
                    let table = unsafe { modelos_core::image::record::<Groups>(&a.bytes, 112) }.unwrap();
                    assert_eq!(table.count, rows as i32);
                    for row in 0..rows as usize {
                        assert_eq!(table.state[row], state);
                        assert_eq!(table.keep[row] != 0, rows == 1);
                        assert_eq!((table.first[row], table.rows[row]), (row as i32, i32::from(row == 0) * rows as i32));
                    }
                }
            }
        });
    }).unwrap().join().unwrap();
}
