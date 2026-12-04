// SPDX-License-Identifier: MIT
//! The Prompt part is parsed once at its boundary; its row readers, kernel
//! lookup and quantize mapping run over the real physical parts.
extern crate std;
use super::*;
use crate::flash::Model;
use std::vec::Vec;

fn with_prompt(check: impl FnOnce(&Prompt<'_>) + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            check(model.prompt());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn parse_roundtrips_the_part_and_refuses_a_damaged_header() {
    with_prompt(|prompt| {
        let bytes: Vec<u8> = prompt.data.to_vec();
        let again = Prompt::parse(&bytes).unwrap();
        assert_eq!(again.header.modules, prompt.header.modules);
        assert_eq!(again.kernels(), prompt.kernels());
        assert_eq!(again.mmq_rows(), prompt.mmq_rows());
        assert_eq!(again.chunk(), prompt.chunk());

        let mut magic = bytes.clone();
        magic[0] ^= 1;
        assert!(matches!(Prompt::parse(&magic), Err(Error::Invalid)));
        let mut version = bytes.clone();
        version[8] = 9;
        assert!(matches!(Prompt::parse(&version), Err(Error::Invalid)));
        // The recorded length must equal the part's length.
        assert!(matches!(
            Prompt::parse(&bytes[..bytes.len() - 1]),
            Err(Error::Invalid)
        ));
        assert!(matches!(Prompt::parse(&bytes[..8]), Err(Error::Invalid)));
    });
}

#[test]
fn module_rows_resolve_inside_the_part() {
    with_prompt(|prompt| {
        for n in 0..prompt.header.modules {
            let m = prompt.module_source(n).unwrap();
            assert_eq!(prompt.module(n).unwrap().len() as u64, m.bytes);
        }
    });
}

#[test]
fn kernel_ordinals_retain_their_declared_module_and_name() {
    with_prompt(|prompt| {
        let mut named = 0;
        for index in 0..prompt.kernels() {
            let Some(entry) = prompt.kernel(index).unwrap() else {
                continue;
            };
            assert!(entry.module < prompt.header.modules);
            named += 1;
            let module = modelos_core::gpu::Cubin::parse(prompt.module(entry.module).unwrap()).unwrap();
            assert!(module.kernel(entry.name).is_ok());
        }
        assert!(named > 0);
        assert!(prompt.kernel(u32::MAX).is_err());
    });
}

#[test]
fn quantize_rows_map_the_unused_marker_to_none() {
    with_prompt(|prompt| {
        for n in 0..prompt.header.quantize {
            for kernel in prompt.quantize(n).unwrap().into_iter().flatten() {
                assert!(kernel < prompt.kernels());
            }
        }
        // A row index past the table runs off the part and is refused.
        assert!(prompt.quantize(u32::MAX).is_err());
    });
}

#[test]
fn native_mmvq_lookup_finds_each_row_or_nothing() {
    with_prompt(|prompt| {
        for n in 0..prompt.native.count {
            let row = prompt.native_mmvq(n).unwrap();
            let found = prompt.native_mmvq_for(row.kind, row.inputs, row.columns, row.outputs);
            // Lookup retains the complete selected entry and launch.
            if let Ok(found) = found {
                assert_eq!(found, Some(row));
            }
        }
        assert_eq!(prompt.native_mmvq_for(u32::MAX, u32::MAX, u32::MAX, u32::MAX).unwrap(), None);
    });
}
