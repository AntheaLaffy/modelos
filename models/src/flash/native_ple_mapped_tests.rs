// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash;
use modelos_core::image::{BankBinding, Part};
const COPY_KEY: u32 = crate::flash::native_qsa::SNAPSHOT_KEY;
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
    let schema = model.slot_schema(0);
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let (_, address, bytes) = schema.range(i);
                owner.map(address, bytes)
            })
            .collect();
    }
    let (at, bytes) =
        crate::flash::state::Shape::parse(model.image().part(Part::State).unwrap().unwrap()).unwrap().ple_history();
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
fn buffers(rows: u32, arena: &Mapping) -> Buffers<'_> {
    let n = 2560 * 4;
    let d = 4 * n;
    let mut offset = 0;
    let mut take = |bytes| {
        let r = MappedRange::new(arena, offset, bytes);
        offset = (offset + bytes).next_multiple_of(256);
        r
    };
    Buffers {
        rows,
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
use crate::flash::runtime::tests::{ObservedCall as Observed, observe_call as observe};
fn scalar_bytes(name: &str, bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let offsets: &[usize] = if name.contains("bf16_f32_mmvf_multi_kernel") {
        &[0, 16, 24]
    } else if name.ends_with(crate::flash::runtime::tests::kernel_name(CONV_KEY)) {
        &[0, 8, 16, 24, 32, 40, 48]
    } else if name.ends_with(crate::flash::runtime::tests::kernel_name(ADVANCE_KEY))
        || name.ends_with(crate::flash::runtime::tests::kernel_name(COPY_KEY))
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
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let name = |call: &Observed| model.prompt().kernel(call.role).unwrap().unwrap().name;
                let mut owner = support::Owner::new();
                let states = state_maps(&model, &mut owner);
                let state_refs: Vec<_> = states.iter().collect();
                let bank = unsafe {
                    BankBinding::after_activation(model.slot_schema(0), &state_refs, None)
                };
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
                    let p = buffers(rows, &arena);
                    let mut calls = Vec::new();
                    model
                        .native_ple_banked_calls(registry, &p, crate::flash::vocabulary::BankGroups::new(&[crate::flash::vocabulary::BankGroup { bank: &bank, first: 0, rows }], rows), &maps, &mut |c| {
            let crate::flash::program::Command::Kernel { role: (_, cluster, ..), parameters, grid, block, shared } = c else { panic!("kernel") };
                            assert!(cluster.is_none());
                            assert_eq!(shared, 0);
                            calls.push(observe(&model, c));
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(calls.len(), 2 + 8 * rows as usize);
                    let history =
                        crate::flash::state::Shape::parse(model.image().part(Part::State).unwrap().unwrap()).unwrap().ple_history()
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
                            assert!(name(v).ends_with(crate::flash::runtime::tests::kernel_name(key)));
                        }
                        let norm0 = unsafe { modelos_core::image::record::<Norm>(&c[0].bytes, 0) }.unwrap();
                        let norm1 = unsafe { modelos_core::image::record::<Norm>(&c[1].bytes, 0) }.unwrap();
                        let norm2 = unsafe { modelos_core::image::record::<Norm>(&c[4].bytes, 0) }.unwrap();
                        assert_eq!(norm0.input, p.key.address() + row as u64 * 4 * 2560 * 4);
                        assert_eq!(
                            norm1.input,
                            p.residual.address() + row as u64 * 4 * 2560 * 4
                        );
                        assert_eq!(norm1.output, norm2.output);
                        assert_eq!(norm2.input, p.gated.address());
                        let conv = unsafe { modelos_core::image::record::<ConvResidual>(&c[5].bytes, 0) }.unwrap();
                        let advance = unsafe { modelos_core::image::record::<Advance>(&c[6].bytes, 0) }.unwrap();
                        let copy =
                            unsafe { modelos_core::image::record::<crate::flash::native_qsa::Snapshot>(&c[7].bytes, 0) }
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
                                    .ends_with(crate::flash::runtime::tests::kernel_name(flash::native_hc::POST_KEY))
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
                                        .ends_with(crate::flash::runtime::tests::kernel_name(native_mmvf::key(rows).unwrap()))
                                    && [2560, 10240].contains(&c["grid"][0].as_u64().unwrap())
                            })
                            .collect();
                        assert_eq!(original.len(), 2);
                        original.extend(raw.iter().filter(|c| {
                            c["qmd"].as_u64().unwrap() > first
                                && c["qmd"].as_u64().unwrap() < end
                                && [
                                    crate::flash::runtime::tests::kernel_name(NORM_KEY),
                                    crate::flash::runtime::tests::kernel_name(GATE_KEY),
                                    crate::flash::runtime::tests::kernel_name(BROADCAST_KEY),
                                    crate::flash::runtime::tests::kernel_name(CONV_KEY),
                                    crate::flash::runtime::tests::kernel_name(ADVANCE_KEY),
                                    SOURCE_COPY_LABEL,
                                    SOURCE_NORM_LABEL,
                                ]
                                .iter()
                                .any(|key| c["name"].as_str().unwrap().ends_with(*key))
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
                                assert_eq!(name(actual), source_name);
                            }
                            assert_eq!(
                                scalar_bytes(name(actual), &actual.bytes),
                                scalar_bytes(name(actual), &raw)
                            );
                            assert_eq!(serde_json::json!(actual.grid), expected["grid"]);
                            assert_eq!(serde_json::json!(actual.block), expected["block"]);
                        }
                    }
                }
                let p = buffers(8, &arena);
                let missing: Vec<_> = maps
                    .iter()
                    .copied()
                    .filter(|m| !core::ptr::eq(*m, &learned[0]))
                    .collect();
                let mut emitted = 0;
                assert!(model
                    .native_ple_banked_calls(registry, &p, crate::flash::vocabulary::BankGroups::new(&[crate::flash::vocabulary::BankGroup { bank: &bank, first: 0, rows: 8 }], 8), &missing, &mut |_| {
                        emitted += 1;
                        Ok(())
                    })
                    .is_err());
                assert_eq!(emitted, 0);
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
