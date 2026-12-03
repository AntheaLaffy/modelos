use modelos_core::memory::state::transfer::MappedRange;
// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::native_hc::{ReadBuffers, Tensors};
use crate::flash::{
    self,
    mtp::tensor as W,
    native_hc::{Row, MAX_ROWS, MULTI_BYTES, PARAMETERS, ROW_BYTES},
};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(||{
        crate::flash::runtime::tests::original_capture(r#"
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-draft-'):continue
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or not any(k in c['name'] for k in ('gr_down_v4_kernel','gr_up_v4_kernel')):continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,1376)
  out.append(dict(name=c['name'],parameters=list(raw),grid=c['grid'],block=c['block']))
print(json.dumps(out))
"#)
    })
}
fn buffers<'a>(phase: u32, rows: u32, previous: bool, arena: &'a Mapping) -> ReadBuffers<'a> {
    let r = u64::from(rows);
    let mut offset = 0;
    let mut take = |bytes| {
        let p = MappedRange::new(arena, offset, bytes);
        offset = (offset + bytes).next_multiple_of(256);
        p
    };
    let residual = take(r * 10240 * 4);
    let low = take(r * 320 * 4);
    let scales = take(r * 4 * 4);
    let injection = if phase == 2 {
        None
    } else {
        Some(take(r * 4 * 4))
    };
    let mixed = take(r * 2560 * 4);
    let scratch = take(r * 4 * 2 * (320 + 4) * 4 + r * 4 * 4);
    let previous = previous.then(|| (take(r * 2560 * 4), take(r * 4 * 4)));
    ReadBuffers {
            rows,
            residual,
            low,
            scales,
            injection,
            mixed,
            scratch,
            previous,
    }
}
use crate::flash::runtime::tests::{ObservedCall as Observed, observe_call as observe};
fn emit(registry: Registry<'_>, model: &Model<'_>, phase: u32, p: &ReadBuffers<'_>, maps: &[&Mapping], sink: &mut dyn FnMut(Call<'_>) -> gpu::Result<()>) -> gpu::Result<()> {
    let base = [W::HC_NORM, W::FFN_NORM, W::MIXER_NORM][phase as usize];
    let tensor = |r| model.prompt().weights().draft_tensor(r).unwrap();
    let roles = [crate::flash::native_hc::down_key(p.rows)?, crate::flash::native_hc::up_key(p.rows)?]
        .map(|key| model.entry_role(registry, key).unwrap());
    model.native_hc_bound_calls(p, Tensors { norm: tensor(base), down: tensor(base+1), up: tensor(base+2), inject: match phase { 0 => Some(tensor(W::ATTENTION_INJECT)), 1 => Some(tensor(W::FFN_INJECT)), _ => None } }, roles, maps, sink)
}
fn calls(registry: Registry<'_>, model: &Model<'_>, phase: u32, p: &ReadBuffers<'_>, maps: &[&Mapping]) -> Vec<Observed> {
    let mut out = Vec::new();
    emit(registry, model, phase, p, maps, &mut |c| {
            assert!(c.cluster.is_none());
            out.push(observe(model, c));
            Ok(())
        })
        .unwrap();
    out
}
fn dense_pool(model: &Model<'_>, owner: &mut Owner) -> Mapping {
    let w = model.prompt().weights();
    let g = w.geometry().unwrap();
    let first = w.draft_tensor(W::EMBEDDING).unwrap().native;
    let last = w.draft_tensor(W::HIDDEN_NORM).unwrap().data + u64::from(g.n) * u64::from(g.hc) * 4;
    owner.map(first, last - first)
}

#[test]
fn mtp_hc_uses_own_source_tensors_and_checks_pending_writes_before_emission() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
                let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
                unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
                let mut owner = Owner::new();
                let pool = dense_pool(&model, &mut owner);
                let arena = owner.map(0xb800000000, 2 << 20);
                let maps = [&pool, &arena];
                let w = model.prompt().weights();
                let phases = [
                    (0, W::HC_NORM),
                    (1, W::FFN_NORM),
                    (2, W::MIXER_NORM),
                ];
                let mut found = [0; 3];
                for c in source().as_array().unwrap() {
                    let mut raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
                    assert_eq!(raw.len(), PARAMETERS);
                    let norm = unsafe { modelos_core::image::record::<u64>(&raw, 40) }.unwrap();
                    let index = phases
                        .iter()
                        .position(|(_, r)| w.draft_tensor(*r).unwrap().data == norm)
                        .unwrap();
                    let rows = unsafe { modelos_core::image::record::<u32>(&raw, (MAX_ROWS * ROW_BYTES + 8) as u64) }.unwrap();
                    let p = buffers(phases[index].0, rows, raw[16] != 0, &arena);
                    let actual = calls(registry, &model, phases[index].0, &p, &maps);
                    let at = if c["name"].as_str().unwrap().contains("gr_down_v4_kernel") {
                        0
                    } else {
                        1
                    };
                    let a = &actual[at];
                    for i in 0..rows as usize {
                        let base = i * ROW_BYTES;
                        for off in [0, 8, 24, 32, 80, 88, 96, 104] {
                            raw[base + off..base + off + 8]
                                .copy_from_slice(&a.bytes[base + off..base + off + 8]);
                        }
                        // Original unnamed C++ padding is not part of the ABI.
                        for (off, n) in [(0, 16), (16, 1), (24, 48), (72, 4), (80, 88)] {
                            assert_eq!(
                                &raw[base + off..base + off + n],
                                &a.bytes[base + off..base + off + n]
                            );
                        }
                    }
                    for off in [MAX_ROWS * ROW_BYTES, MULTI_BYTES, MULTI_BYTES + 8] {
                        raw[off..off + 8].copy_from_slice(&a.bytes[off..off + 8]);
                    }
                    assert_eq!(
                        &raw[MAX_ROWS * ROW_BYTES..MAX_ROWS * ROW_BYTES + 12],
                        &a.bytes[MAX_ROWS * ROW_BYTES..MAX_ROWS * ROW_BYTES + 12]
                    );
                    assert_eq!(&raw[MULTI_BYTES..], &a.bytes[MULTI_BYTES..]);
                    assert_eq!(c["grid"], serde_json::json!(a.grid));
                    assert_eq!(c["block"], serde_json::json!(a.block));
                    found[index] += 1;
                }
                assert!(found.iter().all(|n| *n > 0));
                std::println!("Original MTP HC launches by attention/FFN/output phase: {found:?}");
                for (phase, _) in phases {
                    for rows in 1..=8 {
                        for previous in [false, true] {
                            let p = buffers(phase, rows, previous, &arena);
                            let a = calls(registry, &model, phase, &p, &maps);
                            assert_eq!(a.len(), 2);
                            assert_eq!(a[0].grid, [21, 4, 1]);
                            assert_eq!(a[1].grid, [160, 1, 1]);
                            assert_eq!((a[0].shared, a[1].shared), (rows * 2560 * 4, 0));
                            for i in 0..rows as usize {
                                let r =
                                    unsafe { modelos_core::image::record::<Row>(&a[0].bytes, (i * ROW_BYTES) as u64) }.unwrap();
                                assert_eq!(r.apply, previous);
                                assert_eq!(r.residual_out, r.residual);
                                assert_eq!(
                                    r.residual,
                                    p.residual.address() + i as u64 * 10240 * 4
                                );
                                assert_eq!(r.inject == 0, phase == 2);
                                assert_eq!(r.injection_out == 0, phase == 2);
                            }
                            if phase != 2 {
                                let missing = ReadBuffers { injection: None, ..p };
                                let mut emitted = 0;
                                assert!(emit(registry, &model, phase, &missing, &maps, &mut |_| {
                                    emitted += 1;
                                    Ok(())
                                }).is_err());
                                assert_eq!(emitted, 0);
                            } else {
                                // The source may pass dummy_inj_ to a no-injection
                                // mixer. It is unused and can alias another output.
                                let dummy = ReadBuffers { injection: Some(p.scales), ..p };
                                let a = calls(registry, &model, phase, &dummy, &maps);
                                assert_eq!(unsafe { modelos_core::image::record::<Row>(&a[0].bytes, 0) }.unwrap().inject, 0);
                            }
                            for operands in [&maps[..], &maps[..1], &maps[1..]] {
                                let accepted = operands.iter().any(|m| core::ptr::eq(*m, &pool));
                                let mut emitted = 0;
                                let result = emit(registry, &model, phase, &p, operands, &mut |_| {
                                    emitted += 1;
                                    Ok(())
                                });
                                assert_eq!(result.is_ok(), accepted);
                                assert_eq!(emitted, if accepted { 2 } else { 0 });
                            }
                        }
                    }
                }
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
