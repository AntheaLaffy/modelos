// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self,
    native_moe::GroupTables,
    program::Call,
    Model,
};
use modelos_core::{gpu::page_tables::Mapping, memory::state::transfer::MappedRange};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;

fn buffers(rows: u32, arena: &Mapping) -> Buffers<'_> {
    let layout = ScratchLayout::new(rows).unwrap();
    let hits = u64::from(layout.hits);
    let blocks = u64::from(rows) * u64::from(EMBEDDING / 32);
    let mut offset = 0;
    let mut take = |bytes| {
        let r = MappedRange::new(arena, offset, bytes);
        offset = (offset + bytes).next_multiple_of(256);
        r
    };
    Buffers {
        rows,
        mixed: take(u64::from(rows) * u64::from(EMBEDDING) * 4),
        ids: take(hits * 4),
        tables: GroupTables {
            pointers: take(hits * 8),
            starts: take((hits + 1) * 4),
            counts: take(8),
            tokens: take(hits * 4),
            destinations: take(hits * 4),
        },
        input_blocks: take(blocks * 34),
        input_scales: take(blocks * 4),
        scratch: take(layout.bytes),
        parts: take(hits * u64::from(EMBEDDING) * 4),
    }
}
use crate::flash::runtime::tests::{ObservedCall as Observed, observe_call as observe};

fn pointer(c: &Observed, at: u64) -> u64 {
    unsafe { modelos_core::image::record::<u64>(&c.bytes, at) }.unwrap()
}
#[test]
fn mapped_s2_calls_keep_original_dataflow_and_refuse_unbound_operands() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let source = crate::flash::runtime::tests::original_capture(r#"
keys=('group_resident_kernel','quantize_q8_0_scaled_kernel','gu_grouped_t_kernel',
      'swiglu_quantize_q8_0_scaled_kernel','down_grouped_t_kernel')
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-draft-'):continue
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or not any(k in c['name'] for k in keys):continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  size=max(off+n for _,off,n in c['layout'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  out.append(dict(program=p['name'],name=c['name'],values=c['values'],parameters=list(raw),
   layout=c['layout'],grid=c['grid'],block=c['block']))
print(json.dumps(out))
"#);
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
                let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
                unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
                let asset = model.prompt().weights().draft_experts().unwrap();
                let mut owner = Owner::new();
                let pool = owner.map(asset.data, u64::from(asset.ne0));
                let arena = owner.map(0xb800000000, 2 << 20);
                let maps = [&pool, &arena];
                let keys = [RESIDENT_KEY, QUANTIZE_KEY, GU_KEY, SWIGLU_KEY, DOWN_KEY];
                for rows in 1..=8 {
                    let p = buffers(rows, &arena);
                    let l = ScratchLayout::new(rows).unwrap();
                    let mut calls = Vec::new();
                    model
                        .native_mtp_experts_calls(registry, &p, &maps, &mut |c| {
                            assert!(c.cluster.is_none());
                            calls.push(observe(&model, c));
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(calls.len(), 5);
                    for (c, key) in calls.iter().zip(keys) {
                        assert_eq!(c.role, key);
                        assert_eq!(c.shared, 0);
                    }
                    assert_eq!(pointer(&calls[0], 16), asset.data);
                    assert_eq!(pointer(&calls[0], 24), BLOB_BYTES);
                    assert_eq!(
                        unsafe { modelos_core::image::record::<u32>(&calls[0].bytes, 8) }.unwrap(),
                        rows * 10
                    );
                    assert_eq!(pointer(&calls[1], 24), u64::from(rows) * 80);
                    assert_eq!(pointer(&calls[2], 32), pointer(&calls[1], 8));
                    assert_eq!(pointer(&calls[2], 40), pointer(&calls[1], 16));
                    assert_eq!(pointer(&calls[2], 48), pointer(&calls[3], 0));
                    assert_eq!(pointer(&calls[3], 8), u64::from(rows) * 10 * u64::from(FF));
                    assert_eq!(
                        pointer(&calls[3], 16),
                        p.scratch.address() + l.hidden_offset
                    );
                    assert_eq!(
                        pointer(&calls[3], 24),
                        p.scratch.address() + l.scales_offset
                    );
                    assert_eq!(pointer(&calls[4], 32), pointer(&calls[3], 16));
                    assert_eq!(pointer(&calls[4], 40), pointer(&calls[3], 24));
                    assert_eq!(pointer(&calls[4], 48), p.parts.address());
                    assert_eq!(
                        calls.iter().map(|c| c.grid).collect::<Vec<_>>(),
                        [
                            [1, 1, 1],
                            [20 * rows, 1, 1],
                            [40, 10 * rows, 1],
                            [25 * rows, 1, 1],
                            [40, 10 * rows, 1]
                        ]
                    );
                    assert_eq!(
                        calls.iter().map(|c| c.block).collect::<Vec<_>>(),
                        [
                            [128, 1, 1],
                            [128, 1, 1],
                            [256, 1, 1],
                            [256, 1, 1],
                            [256, 1, 1]
                        ]
                    );
                    if rows == 1 {
                        let mut counts = [0; 5];
                        for c in source.as_array().unwrap() {
                            let index = keys
                                .iter()
                                .position(|k| c["name"].as_str().unwrap().ends_with(crate::flash::runtime::tests::kernel_name(*k)))
                                .unwrap();
                            counts[index] += 1;
                            let mut raw: Vec<u8> =
                                serde_json::from_value(c["parameters"].clone()).unwrap();
                            let pointers: &[usize] = match index {
                                0 => &[0, 5, 6, 7, 8, 9],
                                1 => &[0, 1, 2],
                                2 => &[0, 1, 2, 3, 4, 5, 6],
                                3 => &[0, 2, 3],
                                _ => &[0, 1, 2, 3, 4, 5, 6],
                            };
                            for field in c["layout"].as_array().unwrap() {
                                if pointers.contains(&(field[0].as_u64().unwrap() as usize)) {
                                    let at = field[1].as_u64().unwrap() as usize;
                                    raw[at..at + 8].copy_from_slice(&calls[index].bytes[at..at + 8]);
                                }
                            }
                            // Preserve all scalar bits and the immutable pool pointer;
                            // relocate only named activation/table/output operands.
                            assert_eq!(raw, calls[index].bytes);
                            assert_eq!(c["grid"], serde_json::json!(calls[index].grid));
                            assert_eq!(c["block"], serde_json::json!(calls[index].block));
                        }
                        assert_eq!(counts, [18; 5]);
                    }
                    for q in [
                        Buffers { rows: 0, ..p },
                        Buffers { rows: 9, ..p },
                    ] {
                        let mut count = 0;
                        assert!(model.native_mtp_experts_calls(registry, &q, &maps, &mut |_| {
                            count += 1;
                            Ok(())
                        }).is_err());
                        assert_eq!(count, 0);
                    }
                    for operands in [&maps[..], &maps[..1], &maps[1..]] {
                        let accepted = operands.iter().any(|m| core::ptr::eq(*m, &pool));
                        let mut count = 0;
                        let result = model.native_mtp_experts_calls(registry, &p, operands, &mut |_| {
                            count += 1;
                            Ok(())
                        });
                        assert_eq!(result.is_ok(), accepted);
                        assert_eq!(count, if accepted { 5 } else { 0 });
                    }
                }
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
