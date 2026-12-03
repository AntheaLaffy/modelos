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
    assert_eq!(core::mem::size_of::<ExpertQuantize>(), 24);
    for call in calls {
        let raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let args = unsafe { modelos_core::image::record::<ExpertQuantize>(&raw, 0) }.unwrap();
        assert_eq!(args.parameters().bytes(), raw);
        assert_eq!(args.elements, call["rows"].as_u64().unwrap() * 2560);
        assert!(call["name"]
            .as_str()
            .unwrap()
            .ends_with(EXPERT_QUANTIZE_KEY));
        assert_eq!(
            call["grid"],
            serde_json::json!([args.elements.div_ceil(256), 1, 1])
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
                    let p = crate::flash::native_mmvq::QuantizeInput {
                        inputs: 2560,
                        rows,
                        input: MappedRange::new(&input, 0, input.bytes()),
                        output: MappedRange::new(&output, 0, output.bytes()),
                    };
                    let mut count = 0;
                    model
                        .native_expert_quantize_calls(registry, &p, &mut |c| {
                            let args = unsafe { modelos_core::image::record::<ExpertQuantize>(c.parameters, 0) }.unwrap();
                            assert_eq!(args.input, input.virtual_address());
                            assert_eq!(args.output, output.virtual_address());
                            assert_eq!(args.elements, u64::from(rows) * 2560);
                            assert_eq!(c.grid, [rows * 10, 1, 1]);
                            assert_eq!(c.block, [256, 1, 1]);
                            assert_eq!(
                                crate::flash::runtime::tests::call_index(&model, &c),
                                model
                                    .prompt()
                                    .kernel_role(EXPERT_QUANTIZE_KEY)
                                    .unwrap()
                                    .unwrap()
                            );
                            count += 1;
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(count, 1);
                    let mut noop = |_: crate::flash::program::Call<'_>| -> Result<()> { Ok(()) };
                    assert!(model.native_expert_quantize_calls(registry, &p, &mut noop).is_ok());
                    assert!(model.native_expert_quantize_calls(registry, &p, &mut noop).is_ok());
                }
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
