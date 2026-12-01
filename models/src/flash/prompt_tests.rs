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
        assert_eq!(again.modules(), prompt.modules());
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
fn row_readers_refuse_an_index_past_their_table() {
    with_prompt(|prompt| {
        assert!(prompt.module_source(prompt.modules()).is_err());
        assert!(prompt.module(prompt.modules()).is_err());
        assert!(prompt.kernel(prompt.kernels()).is_err());
        assert!(prompt.mmq(prompt.mmq_rows()).is_err());
        assert!(prompt.quantize(prompt.quantize_rows()).is_err());
        assert!(prompt.native_mmvq(prompt.native_mmvq_rows()).is_err());
        for n in 0..prompt.modules() {
            let m = prompt.module_source(n).unwrap();
            assert_eq!(prompt.module(n).unwrap().len() as u64, m.bytes);
        }
    });
}

#[test]
fn kernel_names_resolve_to_one_declared_entry() {
    with_prompt(|prompt| {
        let mut named = 0;
        for index in 0..prompt.kernels() {
            let Some(entry) = prompt.kernel(index).unwrap() else {
                continue;
            };
            assert!(entry.module < prompt.modules());
            named += 1;
            // A declared name finds a kernel with the same module and name.
            let found = prompt.kernel_role(entry.name).unwrap().unwrap();
            let same = prompt.kernel(found).unwrap().unwrap();
            assert_eq!((same.module, same.name), (entry.module, entry.name));
        }
        assert!(named > 0);
        assert_eq!(
            prompt.kernel_role("no such kernel symbol in the part").unwrap(),
            None
        );
    });
}

#[test]
fn quantize_rows_map_the_unused_marker_to_none() {
    with_prompt(|prompt| {
        for n in 0..prompt.quantize_rows() {
            for kernel in prompt.quantize(n).unwrap().into_iter().flatten() {
                assert!(kernel < prompt.kernels());
            }
        }
    });
}

#[test]
fn native_mmvq_lookup_finds_each_row_or_nothing() {
    with_prompt(|prompt| {
        assert_eq!(
            prompt.native_mmvq_device_class().is_some(),
            prompt.header.version == 6
        );
        for n in 0..prompt.native_mmvq_rows() {
            let row = prompt.native_mmvq(n).unwrap();
            let found = prompt.native_mmvq_for(row.kind, row.columns, row.outputs);
            // A key present twice is refused; a unique key returns its rows.
            if let Ok(found) = found {
                assert_eq!(found, Some(row.warp_rows));
            }
        }
        assert_eq!(prompt.native_mmvq_for(u32::MAX, u32::MAX, u32::MAX).unwrap(), None);
    });
}
