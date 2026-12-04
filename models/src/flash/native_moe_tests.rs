// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
use crate::flash::{runtime::tests as runtime, vocabulary as V};
use modelos_core::model::graph::Resolved;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;


pub(super) fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        crate::flash::runtime::tests::original_capture(r#"
c=recipe
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 calls=list(a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(256))))
 route=next(v for v in calls if 'native_router_cu' in v['name'])
 projection=next(v for v in calls if 'bf16_f32_mmvf' in v['name'] and v['values'] and v['values'][3 if 'multi_kernel' in v['name'] else 2]==route['values'][0])
 start=next(i for i,v in enumerate(calls) if v['qmd']>route['qmd'] and '27native_quantize_q8_1_kernelE' in v['name'])
 shared=[('shared'+str(i),v) for i,v in enumerate(calls[start:start+7])]
 expert_quantize=next(v for v in calls[start+7:] if '20quantize_q8_1_kernelE' in v['name'])
 for kind,v in [('projection',projection),('route',route)]+shared+[('expert_quantize',expert_quantize)]:
  pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
  size=max(off+n for _,off,n in v['layout']);raw=a.parameter_bytes(pub,v['constant0']+0x380,size)
  out.append(dict(rows=rows,kind=kind,name=v['name'],parameters=list(raw),grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#)
    })
}

#[test]
fn native_router_keeps_original_single_and_multi_arguments() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        let data = runtime::physical_parts().unwrap();
        let mut model = crate::flash::Model::parse(&data).unwrap();
        model.prompt = crate::flash::Prompt::parse(runtime::catalogue::load()).unwrap();
        runtime::with_entries(&model, |registry| {
            let mut owner = support::Owner::new();
            let arena = owner.map(0xb800000000, 1 << 20);
            let maps = [&arena];
            let vocabulary = V::Vocabulary { model: &model, registry, operands: &maps,
                banks: V::BankGroups::new(&[], 8), plans: &[], positions: None, input: None, patch_copies: false };
            let operands: [_; 3] = core::array::from_fn(|i| Resolved { kind: 0,
                value: arena.virtual_address() + i as u64 * 4096, bytes: 4096 });
            let source = source();
            let calls = source.as_array().unwrap();
            assert_eq!(calls.iter().filter(|v| v["kind"] == "projection" || v["kind"] == "route").count(), 10);
            for c in calls.iter().filter(|c| c["kind"] == "route") {
                let rows = c["rows"].as_u64().unwrap() as u32;
                let mut raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
                let calls = V::tests::observe(&vocabulary, "native_router", 0, rows, &operands, router_key(rows).unwrap());
                let actual = &calls[0];
                for i in 0..3 { raw[i*8..i*8+8].copy_from_slice(&operands[i].value.to_le_bytes()); }
                assert_eq!(raw, actual.bytes);
                assert!(c["name"].as_str().unwrap().ends_with(runtime::kernel_name(actual.role)));
                assert_eq!(c["grid"], serde_json::json!(actual.grid));
                assert_eq!(c["block"], serde_json::json!(actual.block));
            }
            let g = model.prompt().weights().geometry();
            let live = model.live();
            for layer in [0, g.layers - 1] {
                for rows in [1, 8] {
                    let calls = V::tests::observe(&vocabulary, "resident_plan", layer, rows, &operands[..1], RESIDENT_PLAN_KEY);
                    let bytes = &calls[0].bytes;
                    let word = |at: usize| u64::from_le_bytes(bytes[at..at+8].try_into().unwrap());
                    assert_eq!(bytes.len(), 96);
                    assert_eq!([word(0), word(16), word(32), word(40), word(48), word(56), word(64), word(72), word(88)],
                        [operands[0].value, live.residency.va + u64::from(layer) * u64::from(g.experts) * 4, live.plan.cache_base,
                        live.residency.offsets_va(), live.plan.cache_blob, live.roles.plan.va, u64::from(live.plan.cap), 0, live.roles.plan_err.va]);
                    assert_eq!(word(8), u64::from(rows * g.top_k) | u64::from(g.top_k) << 32);
                    assert_eq!(word(24), u64::from(g.experts));
                    assert_eq!(word(80), 0);
                    assert_eq!((calls[0].grid, calls[0].block), ([1,1,1], [128,1,1]));
                }
            }
        });
    }).unwrap().join().unwrap();
}
