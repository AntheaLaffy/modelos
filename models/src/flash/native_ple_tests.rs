// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
fn decode<T: Copy>(raw: &[u8]) -> T {
    let mut padded = raw.to_vec();
    padded.resize(core::mem::size_of::<T>(), 0);
    crate::flash::record(&padded, 0).unwrap()
}
#[test]
fn original_native_ple_parameters_and_registered_entries_cover_the_layer_boundary() {
    let raw = std::fs::read(
        "/workspaces/.agent-state/lanes/ws/codex/flash-compose/native-ple-source.json",
    )
    .unwrap();
    let source: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let mut counts = [0; 5];
    for window in source.as_array().unwrap() {
        let calls = window["calls"].as_array().unwrap();
        let first = calls
            .iter()
            .find(|c| {
                c["name"]
                    .as_str()
                    .unwrap()
                    .ends_with(crate::flash::native_hc::POST_KEY)
            })
            .unwrap()["qmd"]
            .as_u64()
            .unwrap();
        let last = calls
            .iter()
            .find(|c| {
                c["qmd"].as_u64().unwrap() > first
                    && c["name"].as_str().unwrap().contains("fused_gr_cu")
            })
            .unwrap()["qmd"]
            .as_u64()
            .unwrap();
        for call in calls
            .iter()
            .filter(|c| c["qmd"].as_u64().unwrap() > first && c["qmd"].as_u64().unwrap() < last)
        {
            let name = call["name"].as_str().unwrap();
            let raw: Vec<u8> = call["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            let (index, parameters, layout, grid, block) = if name.ends_with(NORM_KEY) {
                let p: Norm = decode(&raw);
                assert_eq!(p.columns, 2560);
                (
                    0,
                    p.parameters(),
                    serde_json::json!([[0, 0, 8], [1, 8, 8], [2, 16, 8], [3, 24, 4], [4, 28, 4]]),
                    4,
                    1024,
                )
            } else if name.ends_with(GATE_KEY) {
                let p: Gate = decode(&raw);
                (
                    1,
                    p.parameters(),
                    serde_json::json!([[0, 0, 8], [1, 8, 8], [2, 16, 8], [3, 24, 4]]),
                    4,
                    512,
                )
            } else if name.ends_with(BROADCAST_KEY) {
                let p: Broadcast = decode(&raw);
                (
                    2,
                    p.parameters(),
                    serde_json::json!([[0, 0, 8], [1, 8, 8], [2, 16, 8]]),
                    40,
                    256,
                )
            } else if name.ends_with(CONV_KEY) {
                let p: ConvResidual = decode(&raw);
                assert_eq!(p.hidden, p.result);
                (
                    3,
                    p.parameters(),
                    serde_json::json!([
                        [0, 0, 8],
                        [1, 8, 8],
                        [2, 16, 8],
                        [3, 24, 8],
                        [4, 32, 8],
                        [5, 40, 8],
                        [6, 48, 8]
                    ]),
                    40,
                    256,
                )
            } else if name.ends_with(ADVANCE_KEY) {
                let p: Advance = decode(&raw);
                (
                    4,
                    p.parameters(),
                    serde_json::json!([[0, 0, 8], [1, 8, 8]]),
                    40,
                    256,
                )
            } else {
                continue;
            };
            counts[index] += 1;
            assert_eq!(parameters.bytes(), raw);
            assert_eq!(call["layout"], layout);
            assert_eq!(call["grid"], serde_json::json!([grid, 1, 1]));
            assert_eq!(call["block"], serde_json::json!([block, 1, 1]));
        }
    }
    assert_eq!(counts, [54, 18, 18, 18, 18]);
    let prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
    for (key, bytes) in [
        (NORM_KEY, 32),
        (GATE_KEY, 28),
        (BROADCAST_KEY, 24),
        (CONV_KEY, 56),
        (ADVANCE_KEY, 16),
    ] {
        let role = prompt.kernel_role(key).unwrap().unwrap();
        let entry = prompt.kernel(role).unwrap().unwrap();
        let cubin = modelos_core::gpu::Cubin::parse(prompt.module(entry.module).unwrap()).unwrap();
        let kernel = cubin.kernel(entry.name).unwrap();
        assert_eq!(
            kernel
                .parameters()
                .map(|p| {
                    let p = p.unwrap();
                    u32::from(p.offset) + u32::from(p.bytes)
                })
                .max()
                .unwrap(),
            bytes
        );
    }
}
