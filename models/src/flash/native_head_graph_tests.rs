// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self, arch,
    linear::WeightId,
    native_hc, native_mmvq,
};
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        crate::flash::runtime::tests::original_capture(r#"
c=recipe
out=[]
for rows in [1,2,4,5,6]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 for v in a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(p['qmds']-12,p['qmds']))):
  name=v['name']
  if 'native_quantize_q8_1_kernel' in name:kind='quantize'
  elif 'native_q8_1_interleave_kernel' in name:kind='interleave'
  elif 'native_q6_k_mmvq_kernel' in name or 'native_mmvq_il_kernel' in name and 'IlQ6K' in name:kind='dot'
  elif 'sampler_greedy_cluster_kernel' in name:kind='pick'
  else:continue
  pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
  size=max(at+n for _,at,n in v['layout'])
  raw=a.parameter_bytes(pub,v['constant0']+0x380,size)
  out.append(dict(rows=rows,kind=kind,name=name,parameters=list(raw),layout=v['layout'],grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#)
    })
}

struct Ports<'a>(&'a Mapping);
impl Places for Ports<'_> {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        match role {
            flash::vocabulary::MTP_RESIDUAL => Ok((self.0.virtual_address(), self.0.bytes())),
            flash::vocabulary::NATIVE_TARGET_IDS => Ok((0xc000000000, 8 * 4)),
            _ => unreachable!(),
        }
    }
}
use crate::flash::runtime::tests::{ObservedCall as Observed, observe_call as observe};
struct Slice<'m, 'a, 'image> {
    model: &'m Model<'image>,
    registry: crate::flash::program::Registry<'m>,
    maps: &'m [&'a Mapping],
    calls: RefCell<Vec<Observed>>,
}
impl Slice<'_, '_, '_> {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> modelos_core::Result<()> {
        let registry = self.registry;
        let range = |i: usize| modelos_core::image::retained_range(self.maps, o[i].value, o[i].bytes).unwrap();
        let role = |key| self.model.entry_role(registry, key).unwrap();
        let mut sink = |c: Call<'_>| {
            self.calls.borrow_mut().push(observe(self.model, c));
            Ok(())
        };
        let result = match op {
            "native_head_mix" => self.model.native_head_mix_calls(registry,
                &Mix {
                    rows,
                    residual: range(0),
                    low: range(1),
                    scales: range(2),
                    mixed: range(3),
                    scratch: range(4),
                },
                self.maps,
                &mut sink,
            ),
            "native_quantize" => self.model.native_quantize_calls(&native_mmvq::QuantizeInput {
                    rows,
                    inputs: o[2].value as u32,
                    input: range(0),
                    output: range(1),
                },
                role(native_mmvq::QUANTIZE_KEY),
                &mut sink,
            ),
            "native_interleave" if rows == 1 => Ok(()),
            "native_interleave" => native_mmvq::Interleave::new(
                range(0).address(), range(1).address(),
                o[2].value as u32, rows,
            )
            .and_then(|i| {
                sink(i.parameters().call(role(native_mmvq::INTERLEAVE_KEY),
                    [i.elements.div_ceil(256), 1, 1],
                ))
            }),
            "native_mmvq" => {
                assert_eq!(o[4].value, 1, "head uses the typed global matrix");
                self.model.native_mmvq_calls(registry,
                    &native_mmvq::Projection {
                        rows,
                        weight: WeightId::Global {
                            role: o[3].value as u32,
                        },
                        input: range(0),
                        interleaved: Some(range(1)),
                        output: range(2),
                    },
                    self.maps,
                    &mut sink,
                )
            }
            "native_greedy" => self.model.native_greedy_calls(registry,
                &Pick {
                    rows,
                    logits: range(0),
                    ids: range(1),
                    vocabulary: o[2].value as u32,
                },
                &mut sink,
            ),
            _ => unreachable!(),
        };
        result.map_err(|_| modelos_core::Error::Invalid)
    }
}

fn weights(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let mut spans = Vec::new();
    for role in 1..=3 {
        let t = w.global(role).unwrap();
        let n = u64::from(t.ne0) * u64::from(t.ne1.max(1)) * if t.kind == 0 { 4 } else { 2 };
        spans.push((t.data & !4095, (t.data + n).next_multiple_of(4096)));
    }
    let h = w.head_tensor(Tensor::Full).unwrap();
    let b = (0..w.blocks())
        .map(|i| w.block(i).unwrap())
        .find(|b| b.kind == h.kind)
        .unwrap();
    let n = u64::from(h.ne0 / b.elements) * u64::from(h.ne1) * u64::from(b.bytes);
    spans.push((h.native & !4095, (h.native + n).next_multiple_of(4096)));
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut().filter(|last| lo <= last.1) {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
        .into_iter()
        .map(|(lo, hi)| owner.map(lo, hi - lo))
        .collect()
}

#[test]
fn full_native_head_connects_original_calls_and_preserves_residuals() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use arch::decode_head_buffer as B;
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
                let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
                unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
                let mut owner = Owner::new();
                let weights = weights(&model, &mut owner);
                let residual = owner.map(0xb800000000, 8 * 10240 * 4);
                let graph = Graph::parse(model.architecture(6).unwrap()).unwrap();
                for rows in 1..=8 {
                    let mut offsets = [0; MAX_BUFFERS];
                    let n = graph.layout(rows, &mut offsets).unwrap();
                    let arena = owner.map(0xa000000000, n);
                    let mut maps: Vec<_> = weights.iter().collect();
                    maps.extend([&residual, &arena]);
                    let slice = Slice {
                        model: &model, registry,
                        maps: &maps,
                        calls: RefCell::new(Vec::new()),
                    };
                    assert_eq!(
                        graph::compose(
                            &graph,
                            &Ports(&residual),
                            0..1,
                            1 << arch::segment::HEAD,
                            rows,
                            arena.virtual_address(),
                            core::convert::identity,
                            |op, layer, rows, operands| {
                                if op == "mapped_i32" {
                                    assert_eq!(operands[0].value, arena.virtual_address() + offsets[B::IDS as usize]);
                                    assert_eq!(operands[1].value, 0xc000000000);
                                    assert_eq!(operands[0].bytes, u64::from(rows) * 4);
                                    Ok(())
                                } else { slice.emit(op, layer, rows, operands) }
                            },
                        )
                        .unwrap(),
                        6
                    );
                    let calls = slice.calls.borrow();
                    assert_eq!(calls.len(), if rows == 1 { 5 } else { 6 });
                    for i in 0..rows as usize {
                        let r = unsafe { modelos_core::image::record::<native_hc::Row>(
                            &calls[0].bytes,
                            (i * native_hc::ROW_BYTES) as u64,
                        ) }
                        .unwrap();
                        assert!(!r.apply);
                        assert_eq!(
                            (r.inject, r.previous_output, r.previous_injection),
                            (0, 0, 0)
                        );
                        assert_eq!(
                            r.mixed,
                            arena.virtual_address() + offsets[B::MIXED as usize] + i as u64 * 2560 * 4
                        );
                    }
                    let pick = unsafe { modelos_core::image::record::<Greedy>(&calls.last().unwrap().bytes, 0) }.unwrap();
                    assert_eq!(
                        (pick.vocabulary, pick.logits, pick.ids),
                        (
                            248320,
                            arena.virtual_address() + offsets[B::LOGITS as usize],
                            arena.virtual_address() + offsets[B::IDS as usize]
                        )
                    );
                    assert_eq!(calls.last().unwrap().cluster.unwrap().dimensions, [8, 1, 1]);
                    if [1, 2, 4, 5, 6].contains(&rows) {
                        let expected: Vec<_> = source()
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter(|c| c["rows"] == rows)
                            .collect();
                        assert_eq!(expected.len(), calls.len() - 2);
                        for (expected, actual) in expected.into_iter().zip(&calls[2..]) {
                            assert_eq!(
                                model.prompt().kernel(actual.role).unwrap().unwrap().name,
                                expected["name"].as_str().unwrap()
                            );
                            let mut raw: Vec<u8> =
                                serde_json::from_value(expected["parameters"].clone()).unwrap();
                            let pointers: &[usize] = match expected["kind"].as_str().unwrap() {
                                "quantize" => &[0, 8],
                                "interleave" => &[0, 8, 16, 24],
                                "dot" if rows == 1 => &[8, 16],
                                "dot" => &[8, 16, 24],
                                "pick" => &[0, 16],
                                _ => unreachable!(),
                            };
                            for &at in pointers {
                                raw[at..at + 8].copy_from_slice(&actual.bytes[at..at + 8]);
                            }
                            for field in expected["layout"].as_array().unwrap() {
                                let at = field[1].as_u64().unwrap() as usize;
                                let n = field[2].as_u64().unwrap() as usize;
                                assert_eq!(&raw[at..at + n], &actual.bytes[at..at + n]);
                            }
                            let grid = if expected["kind"] == "pick" {
                                [1, rows, 1]
                            } else {
                                actual.grid
                            };
                            assert_eq!(expected["grid"], serde_json::json!(grid));
                            assert_eq!(expected["block"], serde_json::json!(actual.block));
                        }
                    }
                    drop(calls);
                    drop(slice);
                    drop(maps);
                    owner.retire(arena);
                }
                owner.retire(residual);
                for w in weights {
                    owner.retire(w);
                }
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
