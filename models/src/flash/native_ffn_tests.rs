// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
#[test]
fn expert_input_quantizer_keeps_original_i64_abi_and_separate_image() {
    let source = super::tests::source();
    let calls: Vec<_> = source
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "expert_quantize")
        .collect();
    assert_eq!(calls.len(), 5);
    for call in calls {
        let raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let args = unsafe { modelos_core::image::record::<[u64; 3]>(&raw, 0) }.unwrap();
        assert_eq!(raw.len(), 24);
        assert_eq!(args[2], call["rows"].as_u64().unwrap() * 2560);
        assert!(call["name"]
            .as_str()
            .unwrap()
            .ends_with(crate::flash::runtime::tests::kernel_name(EXPERT_QUANTIZE_KEY)));
        assert_eq!(
            call["grid"],
            serde_json::json!([args[2].div_ceil(256), 1, 1])
        );
        assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
    }
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            crate::flash::runtime::tests::with_entries(&model, |registry| {
                let mut owner = support::Owner::new();
                let input = owner.map(0xdd00000000, 8 * 2560 * 4);
                let output = owner.map(0xdd01000000, 8 * 80 * 36);
                for rows in 1..=8 {
                    use crate::flash::vocabulary as V;
                    use modelos_core::model::graph::Resolved;
                    let maps = [&input, &output];
                    let vocabulary = V::Vocabulary { model: &model, registry, operands: &maps,
                        banks: V::BankGroups::new(&[], rows), plans: &[], positions: None, input: None, patch_copies: false };
                    let operands = [Resolved { kind: 0, value: input.virtual_address(), bytes: input.bytes() },
                        Resolved { kind: 0, value: output.virtual_address(), bytes: output.bytes() },
                        Resolved { kind: 0, value: 2560, bytes: 0 }];
                    let calls = V::tests::observe(&vocabulary, "native_expert_quantize", 0, rows, &operands, EXPERT_QUANTIZE_KEY);
                    assert_eq!(calls.len(), 1);
                    let call = &calls[0];
                    let args = unsafe { modelos_core::image::record::<[u64; 3]>(&call.bytes, 0) }.unwrap();
                    assert_eq!(args[0], input.virtual_address());
                    assert_eq!(args[1], output.virtual_address());
                    assert_eq!(args[2], u64::from(rows) * 2560);
                    assert_eq!(call.grid, [rows * 10, 1, 1]);
                    assert_eq!(call.block, [256, 1, 1]);
                    assert_eq!((call.role, call.cluster, call.shared), (EXPERT_QUANTIZE_KEY, None, 0));
                }
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
