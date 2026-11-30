// SPDX-License-Identifier: MIT
//! Original window parameters and ELF layouts; no GPU execution or values.
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;

#[test]
fn verifier_gdn_arguments_retain_the_original_groups_tail_and_solo_keep() {
    assert_eq!(core::mem::size_of::<Conv>(), 56);
    assert_eq!(core::mem::size_of::<Ab>(), 72);
    assert_eq!(core::mem::size_of::<Groups>(), GROUP_BYTES);
    assert_eq!(core::mem::size_of::<Step>(), STEP_BYTES);
    assert_eq!(core::mem::offset_of!(Step, groups), 112);
    let source = std::process::Command::new("python3")
        .current_dir("/workspaces/repository").arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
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
"#).output().unwrap();
    assert!(
        source.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&source.stderr)
    );
    let source: serde_json::Value = serde_json::from_slice(&source.stdout).unwrap();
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
                .filter(|n| n.ends_with(ab_key(rows).unwrap()))
                .count(),
            1
        );
    }
    assert!(ab_key(0).is_err());
    assert!(ab_key(9).is_err());
    assert_eq!(names.iter().filter(|n| n.ends_with(CONV_KEY)).count(), 1);
    for all in [false, true] {
        for q8 in [false, true] {
            assert_eq!(
                names
                    .iter()
                    .filter(|n| n.ends_with(step_key(all, q8)))
                    .count(),
                1
            );
        }
    }
    let calls = source["calls"].as_array().unwrap();
    assert_eq!(calls.len(), 15);
    for c in calls {
        let rows = c["rows"].as_u64().unwrap() as u32;
        let raw: Vec<u8> = c["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let mut padded = raw.clone();
        padded.resize(STEP_BYTES, 0);
        let name = c["name"].as_str().unwrap();
        let actual = match c["kind"].as_str().unwrap() {
            "gdn_ab_multi" => {
                let p = crate::flash::record::<Ab>(&padded, 0).unwrap();
                assert_eq!((p.hidden, p.heads, p.rows), (2560, 48, rows));
                assert!(name.ends_with(ab_key(rows).unwrap()));
                assert_eq!(c["grid"], serde_json::json!([48, 1, 1]));
                assert_eq!(c["block"], serde_json::json!([64, 1, 1]));
                p.parameters().bytes().to_vec()
            }
            "gdn_conv_l2_multi" => {
                let p = crate::flash::record::<Conv>(&padded, 0).unwrap();
                assert_eq!((p.channels, p.qk_heads, p.first), (10240, 32, 0));
                assert_eq!(p.commit, rows == 1);
                assert!(name.ends_with(CONV_KEY));
                assert_eq!(c["grid"], serde_json::json!([80, rows, 1]));
                assert_eq!(c["block"], serde_json::json!([128, 1, 1]));
                p.parameters().bytes().to_vec()
            }
            "gdn_step_norm_multi" => {
                let p = crate::flash::record::<Step>(&padded, 0).unwrap();
                assert_eq!(
                    (
                        p.channels,
                        p.key_heads,
                        p.value_heads,
                        p.rows,
                        p.first_output
                    ),
                    (10240, 16, 48, rows, 0)
                );
                assert_eq!(p.keep != 0, rows == 1);
                assert_eq!(p.groups.count, 0);
                assert_eq!(p.q8_output, 0);
                assert!(name.ends_with(step_key(rows != 1, false)));
                assert_eq!(c["grid"], serde_json::json!([48, 1, 1]));
                assert_eq!(c["block"], serde_json::json!([128, 4, 1]));
                p.parameters().bytes().to_vec()
            }
            _ => unreachable!(),
        };
        assert_eq!(raw.len(), actual.len());
        for f in c["layout"].as_array().unwrap() {
            let offset = f[1].as_u64().unwrap() as usize;
            let bytes = f[2].as_u64().unwrap() as usize;
            // GdnGroups' final four bytes are structure alignment padding.
            let end = if offset == 112 {
                offset + GROUP_BYTES - 4
            } else {
                offset + bytes
            };
            assert_eq!(
                &raw[offset..end],
                &actual[offset..end],
                "{name} field at{offset}"
            );
        }
    }
}

#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use core::cell::RefCell;
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::state::transfer::MappedRange,
    model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS},
};

#[test]
fn native_gdn_graph_binds_selected_state_and_retains_projection_inputs() {
    gdn_graph(false);
}
#[test]
fn native_gdn_graph_connects_original_projections_and_retains_commit_inputs() {
    gdn_graph(true);
}
fn gdn_graph(full: bool) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            // The retained captured State uses its original weight views;
            // the shared helper pairs those with the current modules. Native
            // relative-source binding is exercised by the owned fixtures.
            let catalogue = if full { catalogue::load() } else { &[] };
            if full {
                model.prompt = crate::flash::Prompt::parse(catalogue).unwrap();
            }

            let mut owner = support::Owner::new();
            let schema = model.slot_schema(0).unwrap();
            let state_maps: Vec<_> = if schema.ranges() != 0 {
                (0..schema.ranges())
                    .map(|i| {
                        let (_, address, bytes) = schema.range(i).unwrap();
                        owner.map(address, bytes)
                    })
                    .collect()
            } else {
                let raw = model
                    .image()
                    .part(modelos_core::image::Part::State)
                    .unwrap()
                    .unwrap();
                let mut regions = Vec::new();
                crate::flash::state::visit_access_regions(raw, |_, r| {
                    regions.push(r);
                    Ok(())
                })
                .unwrap();
                let t = &model.image().tensors;
                (0..t.maps())
                    .filter_map(|i| {
                        let a = t.alias(i).unwrap();
                        let b = t.bank(a.bank).unwrap();
                        regions
                            .iter()
                            .any(|r| a.va <= r.address && r.address < a.va + b.bytes)
                            .then(|| owner.map(a.va, b.bytes))
                    })
                    .collect()
            };
            let state_refs: Vec<_> = state_maps.iter().collect();
            let bank =
                unsafe { modelos_core::image::BankBinding::after_activation(schema, &state_refs) }
                    .unwrap();
            let geometry = model.prompt().weights().geometry().unwrap();
            let layers: Vec<_> = if full {
                (0..geometry.layers)
                    .filter(|l| l % geometry.attention_interval != geometry.attention_interval - 1)
                    .collect()
            } else {
                std::vec![0]
            };
            let mut spans = Vec::new();
            for &layer in &layers {
                for role in (if full { 8 } else { 11 })..=16 {
                    let w = model.prompt().weights().tensor(layer, role).unwrap();
                    let (address, n) = if role <= 10 {
                        let block = (0..model.prompt().weights().blocks())
                            .map(|i| model.prompt().weights().block(i).unwrap())
                            .find(|b| b.kind == w.kind)
                            .unwrap();
                        (
                            w.native,
                            u64::from(w.ne0 / block.elements)
                                * u64::from(w.ne1)
                                * u64::from(block.bytes),
                        )
                    } else {
                        (
                            w.data,
                            u64::from(w.ne0)
                                * u64::from(w.ne1.max(1))
                                * if w.kind == 0 { 4 } else { 2 },
                        )
                    };
                    spans.push((address & !4095, (address + n).next_multiple_of(4096)));
                }
            }
            spans.sort();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for (a, b) in spans {
                if let Some(last) = merged.last_mut().filter(|last| a <= last.1) {
                    last.1 = last.1.max(b);
                } else {
                    merged.push((a, b));
                }
            }
            let weights: Vec<_> = merged
                .into_iter()
                .map(|(a, b)| owner.map(a, b - a))
                .collect();
            let inputs = owner.map_in(modelos_core::memory::Tier::Ram, 0xb800000000, 4 << 20);
            struct Ports<'a>(&'a Mapping);
            impl Places for Ports<'_> {
                fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                    use crate::flash::vocabulary::*;
                    let (at, n) = match role {
                        GDN_MIXED => (0, 8 * 2560 * 4),
                        GDN_QKV => (1 << 20, 8 * 10240 * 4),
                        GDN_Z => (2 << 20, 8 * 6144 * 4),
                        GDN_KEEP => (3 << 20, 4),
                        _ => unreachable!(),
                    };
                    Ok((self.0.virtual_address() + at, n))
                }
            }
            struct Slice<'m, 'a, 'image> {
                model: &'m crate::flash::Model<'image>,
                bank: &'m modelos_core::image::BankBinding<'a>,
                maps: &'m [&'a Mapping],
                calls: RefCell<Vec<(u32, Vec<u8>, [u32; 3], [u32; 3])>>,
            }
            impl Slice<'_, '_, '_> {
                fn emit(
                    &self,
                    op: &str,
                    layer: u32,
                    rows: u32,
                    o: &[Resolved],
                ) -> modelos_core::Result<()> {
                    let range = |i: usize| {
                        crate::flash::program::locate(self.maps, o[i].value, o[i].bytes).unwrap()
                    };
                    use crate::flash::native_mmvq as native;
                    let role = |key| self.model.prompt().kernel_role(key).unwrap().unwrap();
                    let mut sink = |c: crate::flash::program::Call<'_>| {
                        self.calls.borrow_mut().push((
                            c.index,
                            c.parameters.to_vec(),
                            c.grid,
                            c.block,
                        ));
                        Ok(())
                    };
                    let result = match op {
                        "native_quantize" => self.model.native_quantize_calls(
                            &native::QuantizeInput {
                                inputs: o[2].value as u32,
                                rows,
                                input: range(0),
                                output: range(1),
                            },
                            role(native::QUANTIZE_KEY),
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_interleave" if rows == 1 => Ok(()),
                        "native_interleave" => self.model.native_interleave_calls(
                            &native::InterleaveInput {
                                inputs: o[2].value as u32,
                                rows,
                                input: range(0),
                                output: range(1),
                            },
                            role(native::INTERLEAVE_KEY),
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_mmvq" => self.model.native_mmvq_calls(
                            &native::Projection {
                                weight: crate::flash::linear::WeightId::Layer {
                                    layer,
                                    role: o[3].value as u32,
                                },
                                rows,
                                input: range(0),
                                interleaved: Some(range(1)),
                                output: range(2),
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        "native_gdn" | "native_gdn_phase" => self.model.native_gdn_phase_calls(
                            &Read {
                                layer,
                                rows,
                                bank: self.bank,
                                mixed: range(0),
                                qkv: range(1),
                                z: range(2),
                                keep: if o[3].bytes == 0 {
                                    None
                                } else {
                                    Some(range(3))
                                },
                                convolved: range(4),
                                gate: range(5),
                                beta: range(6),
                                output: range(7),
                            },
                            if self.model.prompt().native_mmvq_rows() == 0 {
                                [0, 1, 2]
                            } else {
                                [
                                    role(ab_key(rows).unwrap()),
                                    role(CONV_KEY),
                                    role(step_key(o[3].bytes == 0, false)),
                                ]
                            },
                            if op == "native_gdn" {
                                Phase::All
                            } else {
                                match o[8].value {
                                    0 => Phase::Convolution,
                                    1 => Phase::Gates,
                                    2 => Phase::Recurrence,
                                    _ => unreachable!(),
                                }
                            },
                            &[],
                            self.maps,
                            &mut sink,
                        ),
                        _ => unreachable!(),
                    };
                    result.map_err(|_| modelos_core::Error::Invalid)
                }
            }
            for layer in layers {
                for rows in 1..=8 {
                    for self_commit in [false, true] {
                        let mut bytes = std::vec![0;crate::flash::arch::GRAPH_BYTES];
                        let n = if full {
                            crate::flash::arch::decode_gdn(&model, layer, self_commit, &mut bytes)
                        } else {
                            crate::flash::arch::decode_gdn_suffix(
                                &model,
                                layer,
                                self_commit,
                                &mut bytes,
                            )
                        }
                        .unwrap();
                        let graph = Graph::parse(&bytes[..n]).unwrap();
                        let mut offsets = [0; MAX_BUFFERS];
                        let n = graph.layout(rows, &mut offsets).unwrap();
                        let arena = owner.map(0xa000000000, n);
                        let mut maps: Vec<_> = state_refs.clone();
                        maps.extend(weights.iter());
                        maps.extend([&inputs, &arena]);
                        let slice = Slice {
                            model: &model,
                            bank: &bank,
                            maps: &maps,
                            calls: RefCell::new(Vec::new()),
                        };
                        let result = graph::compose(
                            &graph,
                            &Ports(&inputs),
                            layer..layer + 1,
                            1 << crate::flash::arch::segment::ATTENTION,
                            rows,
                            arena.virtual_address(),
                            core::convert::identity,
                            |op, layer, rows, operands| slice.emit(op, layer, rows, operands),
                        );
                        if self_commit && rows != 1 {
                            assert!(result.is_err());
                            assert_eq!(slice.calls.borrow().len(), if full { 3 } else { 0 });
                        } else {
                            assert_eq!(result.unwrap(), if full { 10 } else { 1 });
                            let all_calls = slice.calls.borrow();
                            assert_eq!(
                                all_calls.len(),
                                if full {
                                    if rows == 1 {
                                        8
                                    } else {
                                        10
                                    }
                                } else {
                                    3
                                }
                            );
                            let start = if full {
                                if rows == 1 {
                                    2
                                } else {
                                    3
                                }
                            } else {
                                0
                            };
                            let calls = if full {
                                [
                                    &all_calls[start + 1],
                                    &all_calls[start],
                                    &all_calls[start + 3],
                                ]
                            } else {
                                [&all_calls[0], &all_calls[1], &all_calls[2]]
                            };
                            let ab = crate::flash::record::<Ab>(
                                &{
                                    let mut b = calls[0].1.clone();
                                    b.resize(72, 0);
                                    b
                                },
                                0,
                            )
                            .unwrap();
                            let conv = crate::flash::record::<Conv>(
                                &{
                                    let mut b = calls[1].1.clone();
                                    b.resize(56, 0);
                                    b
                                },
                                0,
                            )
                            .unwrap();
                            let step = crate::flash::record::<Step>(&calls[2].1, 0).unwrap();
                            assert_eq!(
                                (ab.rows, ab.mixed, ab.alpha_weight),
                                (
                                    rows,
                                    inputs.virtual_address(),
                                    model.prompt().weights().tensor(layer, 11).unwrap().data
                                )
                            );
                            assert_eq!(
                                conv.qkv,
                                if full {
                                    arena.virtual_address() + offsets[2]
                                } else {
                                    inputs.virtual_address() + (1 << 20)
                                }
                            );
                            assert_eq!(conv.commit, self_commit);
                            assert_eq!(
                                step.keep,
                                if self_commit {
                                    inputs.virtual_address() + (3 << 20)
                                } else {
                                    0
                                }
                            );
                            assert_eq!(
                                conv.history,
                                step.state
                                    + model.prompt().weights().state().unwrap().gdn_conv_offset
                            );
                            assert_eq!(
                                step.z,
                                if full {
                                    arena.virtual_address() + offsets[3]
                                } else {
                                    inputs.virtual_address() + (2 << 20)
                                }
                            );
                            assert_eq!(step.convolved, conv.output);
                            assert_eq!(step.gate, ab.gate);
                            assert_eq!(step.beta, ab.beta);
                            assert_eq!(
                                step.output,
                                arena.virtual_address() + offsets[if full { 7 } else { 3 }]
                            );
                            if full {
                                for (index, output, weight_role) in
                                    [(start - 1, conv.qkv, 8), (start + 2, step.z, 9)]
                                {
                                    let call = &all_calls[index];
                                    let name = model.prompt().kernel(call.0).unwrap().unwrap().name;
                                    let at = if name.contains("native_mmvq_il_kernel") {
                                        24
                                    } else {
                                        16
                                    };
                                    let y =
                                        u64::from_le_bytes(call.1[at..at + 8].try_into().unwrap());
                                    assert_eq!(y, output);
                                    let weight =
                                        u64::from_le_bytes(call.1[..8].try_into().unwrap());
                                    assert_eq!(
                                        weight,
                                        model
                                            .prompt()
                                            .weights()
                                            .tensor(layer, weight_role)
                                            .unwrap()
                                            .native
                                    );
                                }
                                // The output quantizer consumes the recurrence result;
                                // the final projection writes this frame's output.
                                let q =
                                    crate::flash::record::<crate::flash::native_mmvq::Quantize>(
                                        &{
                                            let mut b = all_calls[start + 4].1.clone();
                                            b.resize(24, 0);
                                            b
                                        },
                                        0,
                                    )
                                    .unwrap();
                                assert_eq!(
                                    (q.input, q.output),
                                    (step.output, arena.virtual_address() + offsets[8])
                                );
                                let last = all_calls.last().unwrap();
                                let il = model
                                    .prompt()
                                    .kernel(last.0)
                                    .unwrap()
                                    .unwrap()
                                    .name
                                    .contains("native_mmvq_il_kernel");
                                let y = u64::from_le_bytes(
                                    last.1[if il { 24..32 } else { 16..24 }].try_into().unwrap(),
                                );
                                assert_eq!(y, arena.virtual_address() + offsets[10]);
                            }
                            assert_eq!((calls[0].2, calls[0].3), ([48, 1, 1], [64, 1, 1]));
                            assert_eq!((calls[1].2, calls[1].3), ([80, rows, 1], [128, 1, 1]));
                            assert_eq!((calls[2].2, calls[2].3), ([48, 1, 1], [128, 4, 1]));
                            assert_eq!(step.groups.count, 0);
                            // A projection input cannot be overwritten by a GDN result.
                            let at = |i: u32| {
                                MappedRange::new(
                                    &arena,
                                    offsets[i as usize],
                                    graph.buffer_bytes(i, rows).unwrap(),
                                )
                                .unwrap()
                            };
                            let bad = Read {
                                layer,
                                rows,
                                bank: &bank,
                                mixed: MappedRange::new(&inputs, 0, u64::from(rows) * 2560 * 4)
                                    .unwrap(),
                                qkv: MappedRange::new(
                                    &inputs,
                                    1 << 20,
                                    u64::from(rows) * 10240 * 4,
                                )
                                .unwrap(),
                                z: MappedRange::new(&inputs, 2 << 20, u64::from(rows) * 6144 * 4)
                                    .unwrap(),
                                keep: None,
                                convolved: at(if full { 4 } else { 0 }),
                                gate: at(if full { 5 } else { 1 }),
                                beta: at(if full { 6 } else { 2 }),
                                output: MappedRange::new(&inputs, 0, u64::from(rows) * 6144 * 4)
                                    .unwrap(),
                            };
                            assert!(model
                                .native_gdn_calls(&bad, [0, 1, 2], &[], &maps, &mut |_| Ok(()))
                                .is_err());
                        }
                        drop(slice);
                        drop(maps);
                        owner.retire(arena);
                    }
                }
            }
            drop(bank);
            drop(state_refs);
            for m in weights.into_iter().chain(state_maps).chain([inputs]) {
                owner.retire(m);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
