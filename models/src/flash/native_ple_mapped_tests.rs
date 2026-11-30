// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{self, program::Registry};
use modelos_core::{
    Work,
    gpu::{execution::Key, program::Storage},
    image::Part,
};
const COPY_KEY: &str = crate::flash::native_qsa::SNAPSHOT_KEY;
// The retained reader labels this loaded vector-copy head as scalar copy.
// Original copy_from_mapped defines its actual 16-byte unit.
const SOURCE_NORM_LABEL: &str = "17weighted_rms_normILi256EEEvPKfS4_Pfif";
const SOURCE_COPY_LABEL: &str = "15copy_i32_kernelEPiPKil";
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
fn state_maps(model: &Model<'_>, owner: &mut support::Owner) -> Vec<Mapping> {
    let schema = model.slot_schema(0).unwrap();
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let (_, address, bytes) = schema.range(i).unwrap();
                owner.map(address, bytes)
            })
            .collect();
    }
    let (at, bytes) =
        flash::state::ple_history(model.image().part(Part::State).unwrap().unwrap()).unwrap();
    let lo = at & !4095;
    std::vec![owner.map(lo, (at + bytes).next_multiple_of(4096) - lo)]
}
fn weights(model: &Model<'_>, owner: &mut support::Owner, states: &[Mapping]) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let mut spans = Vec::new();
    for role in 32..=36 {
        let t = w.tensor(1, role).unwrap();
        let bytes = u64::from(t.ne0) * u64::from(t.ne1.max(1)) * if t.kind == 0 { 4 } else { 2 };
        spans.push((t.data & !4095, (t.data + bytes).next_multiple_of(4096)));
    }
    let at = w.state().unwrap().ple_conv;
    spans.push((at & !4095, (at + 4 * 4 * 2560 * 2).next_multiple_of(4096)));
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans {
        if let Some(last) = merged.last_mut().filter(|last| a <= last.1) {
            last.1 = last.1.max(b);
        } else {
            merged.push((a, b));
        }
    }
    merged
        .into_iter()
        .filter(|&(a, b)| {
            !states
                .iter()
                .any(|m| m.virtual_address() <= a && b <= m.virtual_address() + m.bytes())
        })
        .map(|(a, b)| owner.map(a, b - a))
        .collect()
}
fn buffers<'a, 'b>(rows: u32, bank: &'b BankBinding<'a>, arena: &'a Mapping) -> Buffers<'a, 'b> {
    let n = 2560 * 4;
    let d = 4 * n;
    let mut offset = 0;
    let mut take = |bytes| {
        let r = MappedRange::new(arena, offset, bytes).unwrap();
        offset = (offset + bytes).next_multiple_of(256);
        r
    };
    Buffers {
        rows,
        bank,
        input: take(u64::from(rows) * n),
        residual: take(u64::from(rows) * d),
        key: take(u64::from(rows) * d),
        value: take(u64::from(rows) * n),
        key_norm: take(d),
        normalized: take(d),
        gate: take(16),
        gated: take(d),
        conv: take(d),
        snapshots: take(u64::from(rows) * 9 * d),
    }
}
fn short(r: MappedRange<'_>) -> MappedRange<'_> {
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        r.bytes() - 1,
    )
    .unwrap()
}
struct Observed {
    name: std::string::String,
    bytes: Vec<u8>,
    grid: [u32; 3],
    block: [u32; 3],
}
fn observe(model: &Model<'_>, c: Call<'_>) -> Observed {
    assert!(c.cluster.is_none());
    assert_eq!(c.shared, 0);
    Observed {
        name: model.prompt().kernel(c.index).unwrap().unwrap().name.into(),
        bytes: c.parameters.to_vec(),
        grid: c.grid,
        block: c.block,
    }
}
fn scalar_bytes(name: &str, bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let offsets: &[usize] = if name.contains("bf16_f32_mmvf_multi_kernel") {
        &[0, 16, 24]
    } else if name.ends_with(CONV_KEY) {
        &[0, 8, 16, 24, 32, 40, 48]
    } else if name.ends_with(ADVANCE_KEY)
        || name.ends_with(COPY_KEY)
        || name.ends_with(SOURCE_COPY_LABEL)
    {
        &[0, 8]
    } else {
        &[0, 8, 16]
    };
    for &at in offsets {
        out[at..at + 8].fill(0);
    }
    out
}
#[test]
fn mapped_native_ple_preserves_original_projections_history_order_and_all_operand_leases() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = support::Owner::new();
            let states = state_maps(&model, &mut owner);
            let state_refs: Vec<_> = states.iter().collect();
            let bank = unsafe {
                BankBinding::after_activation(model.slot_schema(0).unwrap(), &state_refs)
            }
            .unwrap();
            let learned = weights(&model, &mut owner, &states);
            let arena = owner.map(0xb800000000, 8 << 20);
            let mut maps = state_refs.clone();
            maps.extend(learned.iter());
            maps.push(&arena);
            let source: serde_json::Value = serde_json::from_slice(
                &std::fs::read(catalogue::source_path(
                    "/workspaces/.agent-state/lanes/ws/dev/flash-compose/native-ple-source.json",
                ))
                .unwrap(),
            )
            .unwrap();
            for rows in 1..=8 {
                let p = buffers(rows, &bank, &arena);
                let mut calls = Vec::new();
                model
                    .native_ple_calls(&p, &[], &maps, &mut |c| {
                        calls.push(observe(&model, c));
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(calls.len(), 2 + 8 * rows as usize);
                let history =
                    flash::state::ple_history(model.image().part(Part::State).unwrap().unwrap())
                        .unwrap()
                        .0;
                for row in 0..rows as usize {
                    let c = &calls[2 + 8 * row..2 + 8 * (row + 1)];
                    for (v, key) in c.iter().zip([
                        NORM_KEY,
                        NORM_KEY,
                        GATE_KEY,
                        BROADCAST_KEY,
                        NORM_KEY,
                        CONV_KEY,
                        ADVANCE_KEY,
                        COPY_KEY,
                    ]) {
                        assert!(v.name.ends_with(key));
                    }
                    let norm0 = crate::flash::record::<Norm>(&c[0].bytes, 0).unwrap();
                    let norm1 = crate::flash::record::<Norm>(&c[1].bytes, 0).unwrap();
                    let norm2 = crate::flash::record::<Norm>(&c[4].bytes, 0).unwrap();
                    assert_eq!(norm0.input, p.key.address() + row as u64 * 4 * 2560 * 4);
                    assert_eq!(
                        norm1.input,
                        p.residual.address() + row as u64 * 4 * 2560 * 4
                    );
                    assert_eq!(norm1.output, norm2.output);
                    assert_eq!(norm2.input, p.gated.address());
                    let conv = crate::flash::record::<ConvResidual>(&c[5].bytes, 0).unwrap();
                    let advance = crate::flash::record::<Advance>(&c[6].bytes, 0).unwrap();
                    let copy =
                        crate::flash::record::<crate::flash::native_qsa::Snapshot>(&c[7].bytes, 0)
                            .unwrap();
                    assert_eq!(conv.history, history);
                    assert_eq!(conv.hidden, conv.result);
                    assert_eq!(advance.history, history);
                    assert_eq!(advance.normalized, conv.normalized);
                    assert_eq!(copy.input, history);
                    assert_eq!(copy.vectors, 9 * 4 * 2560 / 4);
                    assert_eq!(
                        copy.output,
                        p.snapshots.address() + row as u64 * copy.vectors * 16
                    );
                }
                if let Some(window) = source
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|w| w["rows"].as_u64() == Some(u64::from(rows)))
                {
                    let raw = window["calls"].as_array().unwrap();
                    let first = raw
                        .iter()
                        .find(|c| {
                            c["name"]
                                .as_str()
                                .unwrap()
                                .ends_with(flash::native_hc::POST_KEY)
                        })
                        .unwrap()["qmd"]
                        .as_u64()
                        .unwrap();
                    let end = raw
                        .iter()
                        .find(|c| {
                            c["qmd"].as_u64().unwrap() > first
                                && c["name"].as_str().unwrap().contains("fused_gr_cu")
                        })
                        .unwrap()["qmd"]
                        .as_u64()
                        .unwrap();
                    // The multi-row source projects PLE before layer 0's
                    // boundary write; neither product reads that residual.
                    let mut original: Vec<_> = raw
                        .iter()
                        .filter(|c| {
                            c["qmd"].as_u64().unwrap() < end
                                && c["name"]
                                    .as_str()
                                    .unwrap()
                                    .ends_with(native_mmvf::key(rows).unwrap())
                                && [2560, 10240].contains(&c["grid"][0].as_u64().unwrap())
                        })
                        .collect();
                    assert_eq!(original.len(), 2);
                    original.extend(raw.iter().filter(|c| {
                        c["qmd"].as_u64().unwrap() > first
                            && c["qmd"].as_u64().unwrap() < end
                            && [
                                NORM_KEY,
                                GATE_KEY,
                                BROADCAST_KEY,
                                CONV_KEY,
                                ADVANCE_KEY,
                                SOURCE_COPY_LABEL,
                                SOURCE_NORM_LABEL,
                            ]
                            .iter()
                            .any(|key| c["name"].as_str().unwrap().ends_with(key))
                    }));
                    assert_eq!(original.len(), calls.len());
                    for (actual, expected) in calls.iter().zip(original) {
                        let raw: Vec<u8> = expected["parameters"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|b| b.as_u64().unwrap() as u8)
                            .collect();
                        let source_name = expected["name"].as_str().unwrap();
                        if source_name != SOURCE_COPY_LABEL
                            && !source_name.ends_with(SOURCE_COPY_LABEL)
                            && !source_name.ends_with(SOURCE_NORM_LABEL)
                        {
                            assert_eq!(actual.name, source_name);
                        }
                        assert_eq!(
                            scalar_bytes(&actual.name, &actual.bytes),
                            scalar_bytes(&actual.name, &raw)
                        );
                        assert_eq!(serde_json::json!(actual.grid), expected["grid"]);
                        assert_eq!(serde_json::json!(actual.block), expected["block"]);
                    }
                }
                for which in 0..10 {
                    let mut bad = p;
                    match which {
                        0 => bad.input = short(p.input),
                        1 => bad.residual = short(p.residual),
                        2 => bad.key = short(p.key),
                        3 => bad.value = short(p.value),
                        4 => bad.key_norm = short(p.key_norm),
                        5 => bad.normalized = short(p.normalized),
                        6 => bad.gate = short(p.gate),
                        7 => bad.gated = short(p.gated),
                        8 => bad.conv = short(p.conv),
                        _ => bad.snapshots = short(p.snapshots),
                    }
                    let mut emitted = 0;
                    assert!(model
                        .native_ple_calls(&bad, &[], &maps, &mut |_| {
                            emitted += 1;
                            Ok(())
                        })
                        .is_err());
                    assert_eq!(emitted, 0);
                }
            }
            let p = buffers(8, &bank, &arena);
            let missing: Vec<_> = maps
                .iter()
                .copied()
                .filter(|m| !core::ptr::eq(*m, &learned[0]))
                .collect();
            let mut emitted = 0;
            assert!(model
                .native_ple_calls(&p, &[], &missing, &mut |_| {
                    emitted += 1;
                    Ok(())
                })
                .is_err());
            assert!(model
                .native_ple_calls(&p, &[p.snapshots], &maps, &mut |_| {
                    emitted += 1;
                    Ok(())
                })
                .is_err());
            assert!(model
                .native_ple_calls(
                    &Buffers {
                        key: p.residual,
                        ..p
                    },
                    &[],
                    &maps,
                    &mut |_| {
                        emitted += 1;
                        Ok(())
                    }
                )
                .is_err());
            assert_eq!(emitted, 0);
        })
        .unwrap()
        .join()
        .unwrap();
}

use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod registry;
#[test]
fn native_ple_graph_records_original_entries_with_charged_history_snapshots() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use core::cell::UnsafeCell;
            use modelos_core::{
                gpu::{entry::DriverWindows, launch::LocalStorage},
                image::{FileRange, ProgramPayload},
                memory::Tier,
                model::graph::{Graph, Places, MAX_BUFFERS},
                Handle,
            };
            let data = flash::runtime::tests::physical_parts().unwrap();
            let payload_bytes = catalogue::load();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(payload_bytes).unwrap();
            let mut owner = Owner::new();
            let states = state_maps(&model, &mut owner);
            let refs: Vec<_> = states.iter().collect();
            let bank =
                unsafe { BankBinding::after_activation(model.slot_schema(0).unwrap(), &refs) }
                    .unwrap();
            let learned = weights(&model, &mut owner, &states);
            let arena = owner.map(0xb800000000, 8 << 20);
            let residual = owner.map(0xb900000000, 8 * 4 * 2560 * 4);
            let source = owner.map_in(Tier::Ram, 0xb700000000, 8 * 2560 * 4);
            let mut extra = Vec::new();
            for rows in 1..=8 {
                extra.push(
                    model
                        .prompt()
                        .kernel_role(native_mmvf::key(rows).unwrap())
                        .unwrap()
                        .unwrap(),
                );
            }
            for key in [
                NORM_KEY,
                GATE_KEY,
                BROADCAST_KEY,
                CONV_KEY,
                ADVANCE_KEY,
                crate::flash::native_qsa::SNAPSHOT_KEY,
            ] {
                extra.push(model.prompt().kernel_role(key).unwrap().unwrap());
            }
            let registry::Modules {
                modules,
                code,
                indices,
                mut templates,
                max_local,
            } = registry::modules_with(&model, &mut owner, &extra);
            let command = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 32768);
            let windows = DriverWindows {
                shared: 0x5000000000,
                local: 0x5800000000,
            };
            let payload = ProgramPayload::new(
                FileRange {
                    offset: model.image().prompt_offset(),
                    bytes: payload_bytes.len() as u64,
                },
                payload_bytes,
            )
            .unwrap();
            let (entries, functions) = registry::register_payload(
                &model,
                &indices,
                &modules,
                &code,
                &mut templates,
                command.virtual_address(),
                &windows,
                payload,
            );
            let (_, n) = LocalStorage::requirements(max_local, 512).unwrap();
            let local_map = owner.map(0x6000000000, n);
            let local = LocalStorage {
                address: local_map.virtual_address(),
                bytes: local_map.bytes(),
                bytes_per_thread: max_local,
                tpc_slots: 512,
            };
            let mut maps = refs.clone();
            maps.extend(learned.iter());
            maps.extend(code.iter());
            maps.extend([&arena, &residual, &source, &command, &local_map]);
            let mut raw = [0; flash::arch::GRAPH_BYTES];
            let n = flash::arch::decode_ple(&model, &mut raw).unwrap();
            let graph = Graph::parse(&raw[..n]).unwrap();
            struct Ports<'a> {
                source: &'a Mapping,
                residual: &'a Mapping,
            }
            impl Places for Ports<'_> {
                fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
                    unreachable!()
                }
                fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
                    assert_eq!(layer, 1);
                    let m = match role {
                        flash::vocabulary::PLE_INPUT => self.source,
                        flash::vocabulary::NATIVE_RESIDUAL => self.residual,
                        _ => unreachable!(),
                    };
                    Ok((m.virtual_address(), m.bytes()))
                }
            }
            let places = Ports {
                source: &source,
                residual: &residual,
            };
            for rows in [1, 3, 8] {
                let batch = [Work {
                    handle: Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position: 7,
                    token: 7,
                    count: rows,
                }];
                let mut descriptor_bytes = std::vec![0;1<<20];
                let mut push_words = std::vec![0;4096];
                let signal = UnsafeCell::new(0);
                let program = model
                    .compile_graph(
                        &graph,
                        1..2,
                        1 << flash::arch::segment::ATTENTION,
                        rows,
                        arena.virtual_address(),
                        &places,
                        &[],
                        &[],
                        crate::flash::vocabulary::StateBanks::One(&bank),
                        None,
                        Registry {
                            entries: &entries,
                            functions: &functions,
                        },
                        Storage {
                            descriptors: MappedRange::new(&command, 0, 1 << 20).unwrap(),
                            descriptor_source: None,
                            descriptor_bytes: &mut descriptor_bytes,
                            push: MappedRange::new(&command, 1 << 20, 16384).unwrap(),
                            push_words: &mut push_words,
                            signal: MappedRange::new(&command, (1 << 20) + 16384, 4).unwrap(),
                            signal_cpu: &signal,
                            value: 91,
                            windows: DriverWindows {
                                shared: windows.shared,
                                local: windows.local,
                            },
                            local,
                            timing: None,
                            initialize_context: true,
                        },
                        Key {
                            program: 1,
                            segment: rows,
                            bindings: 1,
                        },
                        &batch,
                        &batch,
                        &maps,
                        &[],
                        crate::flash::vocabulary::MtpRows::all(rows),
                    )
                    .unwrap();
                assert_eq!(program.recording().kernels, 3 + 8 * rows);
                assert_eq!(program.recording().roots, 1);
                let mut offsets = [0; MAX_BUFFERS];
                graph.layout(rows, &mut offsets).unwrap();
                assert_eq!(
                    graph
                        .buffer_bytes(flash::arch::decode_ple_buffer::SNAPSHOTS, rows)
                        .unwrap(),
                    u64::from(rows) * 9 * 4 * 2560 * 4
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
