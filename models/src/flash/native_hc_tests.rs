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
    let parameters = |address: u64| -> &[u8] {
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
            let at=entry.program_offset().unwrap();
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
        let raw = parameters(cb0 + 0x380);
        let mut rows = Vec::new();
        for i in 0..t.rows() as usize {
            assert!(raw[i * ROW_BYTES + 16] <= 1);
            rows.push(flash::record::<Row>(raw, (i * ROW_BYTES) as u64).unwrap());
        }
        let normalized = flash::record::<u64>(raw, (MAX_ROWS * ROW_BYTES) as u64).unwrap();
        assert_eq!(
            flash::record::<u32>(raw, (MAX_ROWS * ROW_BYTES + 8) as u64).unwrap(),
            t.rows()
        );
        let part = flash::record::<u64>(raw, MULTI_BYTES as u64).unwrap();
        let squares = flash::record::<u64>(raw, (MULTI_BYTES + 8) as u64).unwrap();
        let args = Parameters::new(&rows, normalized, part, squares).unwrap();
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
    assert!(Parameters::new(&[], 0, 0, 0).is_err());
}

#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use core::cell::RefCell;
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS},
};
struct Ports<'a>(&'a Model<'a>);
impl Places for Ports<'_> {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        use flash::vocabulary::*;
        let r = match role {
            NATIVE_WINDOW_TOKENS => self.0.live().roles.tok,
            NATIVE_WINDOW_STEPS => self.0.live().roles.step,
            NATIVE_WINDOW_POSITIONS => self.0.live().roles.pos,
            _ => unreachable!(),
        };
        Ok((r.va, r.bytes))
    }
}
struct Slice<'a, 'b> {
    model: &'a Model<'b>,
    maps: &'a [&'a modelos_core::gpu::page_tables::Mapping],
    operations: RefCell<Vec<std::string::String>>,
    calls: RefCell<Vec<(Vec<u8>, [u32; 3], [u32; 3], u32)>>,
}
impl Slice<'_, '_> {
    fn emit(&self, op: &str, layer: u32, rows: u32, o: &[Resolved]) -> modelos_core::Result<()> {
        self.operations.borrow_mut().push(op.into());
        // The preceding five operations have their separate original-window
        // comparison. This fixture isolates the new graph's HC slice.
        if op != "native_hc" {
            return Ok(());
        }
        let range = |i: usize| program::locate(self.maps, o[i].value, o[i].bytes).unwrap();
        assert_eq!((o[0].value, o[1].value), (0, 0));
        self.model
            .native_hc_calls(
                &Read {
                    layer,
                    half: Half::Attention,
                    rows,
                    residual: range(2),
                    low: range(3),
                    scales: range(4),
                    injection: range(5),
                    mixed: range(6),
                    scratch: range(7),
                    previous: None,
                },
                [0, 1],
                self.maps,
                &mut |c| {
                    self.calls.borrow_mut().push((
                        c.parameters.to_vec(),
                        c.grid,
                        c.block,
                        c.shared,
                    ));
                    Ok(())
                },
            )
            .map_err(|_| modelos_core::Error::Invalid)
    }
}
