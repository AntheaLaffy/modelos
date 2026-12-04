// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
#[test]
fn rows_pick_single_multi_or_generic_entry_and_reject_the_rest() {
    assert!(crate::flash::runtime::tests::kernel_name(key(1).unwrap()).contains("mmvf_kernel"));
    assert!(!crate::flash::runtime::tests::kernel_name(key(1).unwrap()).contains("multi"));
    for rows in 2..=6 {
        let name = crate::flash::runtime::tests::kernel_name(key(rows).unwrap());
        assert!(name.contains(&std::format!("ILi256ELi{rows}ELb1E")));
    }
    assert_eq!(key(7).unwrap(), key(8).unwrap());
    assert!(crate::flash::runtime::tests::kernel_name(key(7).unwrap()).contains("ELi8ELb0E"));
    assert!(matches!(key(0), Err(Error::Invalid)));
    assert!(matches!(key(9), Err(Error::Invalid)));
}
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
#[test]
fn single_and_multi_row_calls_use_original_arguments_and_reject_unsupported_rows() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        let data = crate::flash::runtime::tests::physical_parts().unwrap();
        let mut model = crate::flash::Model::parse(&data).unwrap();
        model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
        crate::flash::runtime::tests::with_entries(&model, |registry| {
            let (_owner, weights) = crate::flash::runtime::tests::mapped_weights(&model);
            let maps: std::vec::Vec<_> = weights.iter().collect();
            unsafe { model.prompt().weights().bind(&maps) }.unwrap();
            let w = model.prompt().weights().tensor(1, 32).unwrap();
            let outputs = w.ne1.max(1);
            let mut owner = support::Owner::new();
            let input = owner.map(0xb800000000, 8 * u64::from(w.ne0) * 4);
            let output = owner.map(0xb900000000, 8 * u64::from(outputs) * 4);
            for rows in 0..=9 {
                let mut calls = 0;
                let result = model.native_mmvf_calls(registry, &Read {
                    weight: WeightId::Layer { layer: 1, role: 32 }, rows,
                    input: MappedRange::new(&input, 0, input.bytes()),
                    output: MappedRange::new(&output, 0, output.bytes()),
                }, &maps, &mut |call| {
            let crate::flash::program::Command::Kernel { role: (_, cluster, ..), parameters, grid, block, shared } = call else { panic!("kernel") };
                    let b = parameters;
                    let wide = |at| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
                    let word = |at| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
                    assert_eq!(wide(0), input.virtual_address());
                    if rows == 1 {
                        assert_eq!((b.len(), wide(8), wide(16), word(24)),
                            (28, w.data, output.virtual_address(), w.ne0));
                    } else {
                        assert_eq!((b.len(), wide(8), wide(16)), (48, u64::from(w.ne0), w.data));
                        assert_eq!((wide(24), wide(32), word(40), word(44)),
                            (output.virtual_address(), u64::from(outputs), w.ne0, rows));
                    }
                    assert_eq!(grid, [outputs, 1, 1]);
                    assert_eq!(block, [256, 1, 1]);
                    assert_eq!(crate::flash::runtime::tests::call_index(&model, &call),
                        key(rows).unwrap());
                    calls += 1; Ok(())
                });
                if (1..=8).contains(&rows) { result.unwrap(); assert_eq!(calls, 1); }
                else { assert!(matches!(result, Err(Error::Invalid))); assert_eq!(calls, 0); }
            }
        });
    }).unwrap().join().unwrap();
}
