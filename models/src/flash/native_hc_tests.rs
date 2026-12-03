// SPDX-License-Identifier: MIT
//! ABI/layout evidence from original window parameter blocks, no GPU launch.
extern crate std;
use super::*;
use crate::flash::{self, Model};
use modelos_core::gpu::Cubin;
use std::vec::Vec;

#[test]
fn fused_rows_and_multi_tail_match_the_original_cubin_and_captured_windows() {
    assert_eq!(core::mem::size_of::<Row>(), ROW_BYTES);
    let data = flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let module = std::fs::read(
        "/workspaces/build/core-strata/runs/20261111T074843Z-matrix/kernels/module-352-48.cubin",
    )
    .unwrap();
    let cubin = Cubin::parse(&module).unwrap();
    let mut loaded = std::vec![0; cubin.image_bytes().unwrap()];
    cubin.load_with(&mut loaded, 0, |_| None).unwrap();
    let source=cubin.kernel("_ZN6strata7kernels44_GLOBAL__N__4a361e29_11_fused_gr_cu_ba228eea17gr_down_v4_kernelILi6ELb1ELb0ELi2EEEvNS1_7GrMultiEPfS4_").unwrap();
    let mut fields: Vec<_> = source
        .parameters()
        .map(|p| {
            let p = p.unwrap();
            (p.offset as usize, p.bytes as usize)
        })
        .collect();
    fields.sort();
    assert_eq!(
        fields,
        [(0, MULTI_BYTES), (MULTI_BYTES, 8), (MULTI_BYTES + 8, 8)]
    );
    let image = model.image();
    let controls = image.controls();
    let captured_parameters = |address: u64| -> &[u8] {
        for i in 0..controls.maps() {
            let a = controls.alias(i).unwrap();
            let b = controls.bank(a.bank).unwrap();
            if address < a.va || address + PARAMETERS as u64 > a.va + b.bytes {
                continue;
            }
            let offset = address - a.va;
            for j in b.first..b.first + b.count {
                let s = controls.span(j).unwrap();
                if s.offset <= offset && offset + PARAMETERS as u64 <= s.offset + s.bytes {
                    assert_eq!(s.kind, 1);
                    let at = (s.source + offset - s.offset) as usize;
                    return &data[at..at + PARAMETERS];
                }
            }
        }
        panic!("original parameter initializer")
    };
    let mut programs = std::fs::File::open(
        "/workspaces/modelos/jobs/item9-flash-agent-8k-20261123/family/programs/programs.bin",
    )
    .unwrap();
    use std::io::{Read, Seek, SeekFrom};
    let mut found = 0;
    for i in 0..image.graphs.count() {
        let t = image.graphs.get(i).unwrap();
        if t.kind() != modelos_core::image::TEMPLATE_WINDOW {
            continue;
        }
        let heads:Vec<_>=[0,1].iter().map(|pdl| {
            let name=std::format!("_ZN6strata7kernels44_GLOBAL__N__4a361e29_11_fused_gr_cu_ba228eea17gr_down_v4_kernelILi{}ELb1ELb{}ELi2EEEvNS1_7GrMultiEPfS4_",t.rows(),pdl);
            let entry=cubin.kernel(&name).unwrap();
            let at=cubin.section_offset(entry.text.index).unwrap().checked_add(entry.entry_offset).unwrap();
            &loaded[at..at+96]
        }).collect();
        // PDL and ordinary entries share this argument ABI. This fixture
        // admits neither launch variant and tests their row data only.
        let q = (0..t.qmds())
            .map(|i| t.qmd(i).unwrap().words)
            .find(|q| {
                let program = (u64::from(q[32]) << 4) | (u64::from(q[33] & 0x1fffff) << 36);
                (0..image.program_aliases()).any(|i| {
                    let a = image.alias(i).unwrap();
                    let b = image.bank(a.bank).unwrap();
                    if program < a.va || program + 96 > a.va + b.bytes {
                        return false;
                    }
                    programs
                        .seek(SeekFrom::Start(b.source + program - a.va))
                        .unwrap();
                    let mut code = [0; 96];
                    programs.read_exact(&mut code).unwrap();
                    heads.iter().any(|head| code == *head)
                })
            })
            .expect("original v4 down ABI");
        let cb0 = (u64::from(q[42]) << 6) | (u64::from(q[43] & 0x7ffff) << 38);
        let raw = captured_parameters(cb0 + 0x380);
        let mut rows = Vec::new();
        for i in 0..t.rows() as usize {
            assert!(raw[i * ROW_BYTES + 16] <= 1);
            rows.push(unsafe { modelos_core::image::record::<Row>(raw, (i * ROW_BYTES) as u64) }.unwrap());
        }
        let normalized = unsafe { modelos_core::image::record::<u64>(raw, (MAX_ROWS * ROW_BYTES) as u64) }.unwrap();
        assert_eq!(
            unsafe { modelos_core::image::record::<u32>(raw, (MAX_ROWS * ROW_BYTES + 8) as u64) }.unwrap(),
            t.rows()
        );
        let part = unsafe { modelos_core::image::record::<u64>(raw, MULTI_BYTES as u64) }.unwrap();
        let squares = unsafe { modelos_core::image::record::<u64>(raw, (MULTI_BYTES + 8) as u64) }.unwrap();
        let args = parameters(&rows, normalized, part, squares).unwrap();
        assert_eq!(args.bytes().len(), PARAMETERS);
        for i in 0..rows.len() {
            let base = i * ROW_BYTES;
            // C++ struct padding is unnamed, including bool's seven bytes.
            for (offset, size) in [(0, 16), (16, 1), (24, 48), (72, 4), (80, 88)] {
                assert_eq!(
                    &args.bytes()[base + offset..base + offset + size],
                    &raw[base + offset..base + offset + size]
                );
            }
        }
        assert_eq!(
            &args.bytes()[MAX_ROWS * ROW_BYTES..MAX_ROWS * ROW_BYTES + 12],
            &raw[MAX_ROWS * ROW_BYTES..MAX_ROWS * ROW_BYTES + 12]
        );
        assert_eq!(&args.bytes()[MULTI_BYTES..], &raw[MULTI_BYTES..]);
        found += 1;
    }
    assert_eq!(found, 5, "all retained window widths1/2/4/5/6");
    assert!(parameters(&[], 0, 0, 0).is_err());
}

fn word_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
fn wide_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

#[test]
fn parameters_pad_unused_rows_and_put_the_row_count_before_the_tail_pointers() {
    let row = Row {
        residual: 0x11,
        residual_out: 0x22,
        apply: true,
        eps: 7,
        up_scale: 0x99,
        ..Row::default()
    };
    let parameters = parameters(&[row, Row::default()], 0xaa, 0xbb, 0xcc).unwrap();
    let bytes = parameters.bytes();
    assert_eq!(bytes.len(), PARAMETERS);
    assert_eq!(wide_at(bytes, 0), 0x11);
    assert_eq!(wide_at(bytes, 8), 0x22);
    assert_eq!(bytes[16], 1);
    assert_eq!(bytes[ROW_BYTES], 0, "the second row stays zeroed");
    assert!(bytes[ROW_BYTES..MAX_ROWS * ROW_BYTES].iter().all(|b| *b == 0));
    assert_eq!(wide_at(bytes, ROW_BYTES - 8), 0x99);
    let tail = MAX_ROWS * ROW_BYTES;
    assert_eq!(wide_at(bytes, tail), 0xaa);
    assert_eq!(word_at(bytes, tail + 8), 2);
    assert_eq!(wide_at(bytes, MULTI_BYTES), 0xbb);
    assert_eq!(wide_at(bytes, MULTI_BYTES + 8), 0xcc);
}

#[test]
fn parameters_accept_one_to_eight_rows_only() {
    assert!(matches!(
        parameters(&[], 0, 0, 0),
        Err(Error::Invalid)
    ));
    let rows = [Row::default(); MAX_ROWS + 1];
    assert!(parameters(&rows[..MAX_ROWS], 0, 0, 0).is_ok());
    assert!(matches!(
        parameters(&rows, 0, 0, 0),
        Err(Error::Invalid)
    ));
}

#[test]
fn entry_keys_cover_one_to_eight_rows_and_share_the_eight_row_variant() {
    for rows in 1..=8 {
        assert!(crate::flash::runtime::tests::kernel_name(down_key(rows).unwrap()).contains("gr_down_v4_kernel"));
        assert!(crate::flash::runtime::tests::kernel_name(up_key(rows).unwrap()).contains("gr_up_v4_kernel"));
    }
    assert_ne!(down_key(1).unwrap(), down_key(2).unwrap());
    assert_eq!(down_key(7).unwrap(), down_key(8).unwrap());
    assert_eq!(up_key(7).unwrap(), up_key(8).unwrap());
    for rows in [0, 9] {
        assert!(matches!(down_key(rows), Err(Error::Invalid)));
        assert!(matches!(up_key(rows), Err(Error::Invalid)));
    }
}

#[test]
fn post_parameters_are_the_four_pointers_then_three_words() {
    let post = Post {
        residual: 1,
        value: 2,
        injection: 3,
        output: 4,
        width: 5,
        streams: 6,
        scale: 0.25f32.to_bits(),
    };
    let parameters = post.parameters();
    let bytes = parameters.bytes();
    assert_eq!(bytes.len(), 44);
    for (i, want) in [1, 2, 3, 4].into_iter().enumerate() {
        assert_eq!(wide_at(bytes, i * 8), want);
    }
    assert_eq!(word_at(bytes, 32), 5);
    assert_eq!(word_at(bytes, 36), 6);
    assert_eq!(f32::from_bits(word_at(bytes, 40)), 0.25);
}
