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
            let a = controls.alias(i);
            let b = controls.bank(a.bank);
            if address < a.va || address + PARAMETERS as u64 > a.va + b.bytes {
                continue;
            }
            let offset = address - a.va;
            for j in b.first..b.first + b.count {
                let s = controls.span(j);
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
            .map(|i| t.qmd(i).words)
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
        assert_eq!(
            unsafe { modelos_core::image::record::<u32>(raw, (MAX_ROWS * ROW_BYTES + 8) as u64) }.unwrap(),
            t.rows()
        );
        let part = unsafe { modelos_core::image::record::<u64>(raw, MULTI_BYTES as u64) }.unwrap();
        let r = rows[0];
        model.recipe.stage(b"native_hc", 0, |name| Ok(match name {
            b"rows" => i64::from(t.rows()), b"previous" => i64::from(r.apply),
            b"eps" => i64::from(r.eps), b"injected" => i64::from(r.inject != 0),
            _ => unreachable!(),
        }), &[r.residual, r.low, r.scales, r.injection_out, r.mixed, part,
             r.previous_output, r.previous_injection, r.norm, r.down, r.up, r.inject],
        &mut |step, _| {
            let modelos_core::gpu::program::Step::Kernel { parameters, .. } = step else { panic!("kernel") };
            for i in 0..rows.len() {
                for (offset, bytes) in [(0,16),(16,1),(40,32),(72,4),(80,88)] {
                    let at = i * ROW_BYTES + offset;
                    assert_eq!(&parameters[at..at+bytes], &raw[at..at+bytes]);
                }
            }
            if r.apply {
                for i in 0..rows.len() {
                    let at = i * ROW_BYTES + 24;
                    assert_eq!(&parameters[at..at+16], &raw[at..at+16]);
                }
            }
            let tail = MAX_ROWS * ROW_BYTES;
            assert_eq!(&parameters[tail..tail+12], &raw[tail..tail+12]);
            assert_eq!(&parameters[MULTI_BYTES..], &raw[MULTI_BYTES..]);
            Ok(())
        }).unwrap();
        found += 1;
    }
    assert_eq!(found, 5, "all retained window widths1/2/4/5/6");
    let g = model.prompt().weights().geometry();
    let addresses: Vec<_> = (1..=15).map(|i| i * 0x100000u64).collect();
    for rows in [1, 32, 33, 129] {
        for separate in [0, 1] {
            model.recipe.stage(b"hc_read", 0, |name| Ok(match name {
                b"rows" => rows, b"eps" => i64::from(g.eps.to_bits()),
                b"normalized" => 0, b"injected" => 1, b"separate" => separate,
                _ => unreachable!(),
            }), &addresses, &mut |step, _| {
                let modelos_core::gpu::program::Step::Kernel { role, parameters, grid, block, shared } = step else { panic!("kernel") };
                if [44,46].contains(&u32::from_le_bytes(role[..4].try_into().unwrap())) {
                    let output = u64::from_le_bytes(parameters[296..304].try_into().unwrap());
                    let (x,w,n,k,stride) = if output == addresses[3] { (2,12,g.lr,g.n*g.hc,g.lr) }
                        else if output == addresses[5] { (4,13,g.n*g.hc,g.lr,g.n*g.hc) }
                        else { assert_eq!(output, addresses[10]); (2,14,g.hc,g.n*g.hc,8) };
                    let (_, reference) = crate::flash::linear::Matrix {
                        precision: crate::flash::linear::Precision::Bf16, rows: rows as u32,
                        columns: n, depth: k, input: addresses[x], input_stride: k,
                        weight: addresses[w], output, output_stride: stride, accumulate: false,
                    }.build();
                    assert_eq!((parameters,grid,block,shared), (reference.bytes(),reference.grid,reference.block,reference.shared));
                }
                Ok(())
            }).unwrap();
        }
    }
}
