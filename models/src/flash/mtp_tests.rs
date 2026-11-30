// SPDX-License-Identifier: MIT
//! E-9 graph/production-ABI evidence; these host fixtures do not submit a GPU
//! Program or claim that the current Image registers every E-9 entry.
extern crate std;
use super::*;
use crate::flash::{self, arch, program::Call, Model};
use core::cell::RefCell;
use modelos_core::{
    gpu,
    memory::state::transfer::MappedRange,
    model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS},
};
use std::{string::String, vec, vec::Vec};
#[path = "../../../tests/support/gpu_program.rs"]
mod support;

struct Inputs {
    rows: u32,
    n: u32,
    hc: u32,
}
impl Places for Inputs {
    fn weight(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        Ok((0xb000000000 + u64::from(role) * (32 << 20), 32 << 20))
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        panic!("cache bindings belong to the selected bank")
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        use flash::vocabulary::*;
        let bytes = match role {
            MTP_NEXT_TOKENS => u64::from(self.rows) * 4,
            MTP_RESIDUAL => u64::from(self.rows) * u64::from(self.n) * u64::from(self.hc) * 4,
            MTP_BOUNDS => 16,
            MTP_MMQ_FIXUP => 32 << 20,
            _ => panic!("unexpected E-9 port"),
        };
        Ok((0xc000000000 + u64::from(role) * (256 << 20), bytes))
    }
}
#[derive(Default)]
struct Stages(RefCell<Vec<(String, u32, Vec<Resolved>)>>);
impl Stages {
    fn emit(&self, op: &str, _: u32, rows: u32, operands: &[Resolved]) -> modelos_core::Result<()> {
        self.0
            .borrow_mut()
            .push((op.into(), rows, operands.to_vec()));
        Ok(())
    }
}
#[test]
fn e9_graph_keeps_capacity_and_exact_branch_rows() {
    let data = flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let g = model.prompt().weights().geometry().unwrap();
    for stream in [false, true] {
        let mut bytes = vec![0; arch::GRAPH_BYTES];
        let used = arch::draft_kv(
            &model,
            2949,
            170,
            Options {
                hidden_per_stream: stream,
                rotate_cache: true,
            },
            &mut bytes,
        )
        .unwrap();
        let graph = Graph::parse(&bytes[..used]).unwrap();
        let mut previous = None;
        for rows in [2949, 64, 3] {
            let mut offsets = [0; MAX_BUFFERS];
            let extent = graph.layout(rows, &mut offsets).unwrap();
            assert_eq!(
                *previous.get_or_insert((extent, offsets)),
                (extent, offsets)
            );
            let stages = Stages::default();
            let inputs = Inputs {
                rows,
                n: g.n,
                hc: g.hc,
            };
            assert_eq!(
                graph::compose(
                    &graph,
                    &inputs,
                    0..1,
                    (1 << arch::segment::MTP_SETUP) | (1 << arch::segment::MTP),
                    rows,
                    0xa000000000,
                    core::convert::identity,
                    |op, layer, rows, operands| stages.emit(op, layer, rows, operands),
                )
                .unwrap(),
                14
            );
            let calls = stages.0.borrow();
            assert_eq!(
                calls.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(),
                [
                    "mtp_identity",
                    "mtp_inputs",
                    "native_embedding",
                    "mtp_rms",
                    "mtp_projection",
                    "mtp_hidden",
                    "mtp_rms",
                    "mtp_projection",
                    "mtp_add",
                    "mtp_hc",
                    "mtp_projection",
                    "mtp_projection",
                    "mtp_rms",
                    "mtp_cache"
                ]
            );
            assert_eq!(calls[0].2[0].value, u64::from(2949 * g.hc));
            let projected: Vec<_> = calls
                .iter()
                .filter(|c| c.0 == "mtp_projection")
                .map(|c| (u64::from(c.1) * c.2[0].value, c.2[1].value))
                .collect();
            assert_eq!(
                projected,
                [
                    (u64::from(rows), u64::from(g.n)),
                    (u64::from(rows * g.hc), u64::from(g.n)),
                    (u64::from(rows), u64::from(g.kv_heads * g.head_dim)),
                    (u64::from(rows), u64::from(g.kv_heads * g.head_dim))
                ]
            );
            let norm = &calls[6].2;
            assert_eq!(
                (norm[2].value, norm[3].value, norm[4].value),
                if stream {
                    (u64::from(g.n), u64::from(g.hc), u64::from(g.hc))
                } else {
                    (u64::from(g.n * g.hc), 1, 1)
                }
            );
            assert_eq!(calls[1].2[0].bytes, u64::from(rows) * 4);
            assert_eq!(
                calls[5].2[0].bytes,
                u64::from(rows) * u64::from(g.n * g.hc) * 4
            );
            assert_eq!(
                graph
                    .buffer_bytes(arch::draft_buffer::QUANTIZED, rows)
                    .unwrap(),
                mmq::q8_bytes(2949 * g.hc, g.n).unwrap()
            );
        }
    }
}

fn abi(kernel: gpu::cubin::Kernel<'_>, call: &Call<'_>) {
    let end = kernel
        .parameters()
        .map(|p| {
            let p = p.unwrap();
            usize::from(p.offset) + usize::from(p.bytes)
        })
        .max()
        .unwrap();
    assert_eq!(call.parameters.len(), end);
}
#[test]
fn e9_hc_uses_explicit_up_and_original_abis_at_partial_and_large_rows() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use arch::draft_buffer as B;
            let data = flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let mut graph_bytes = vec![0; arch::GRAPH_BYTES];
            let used = arch::draft_kv(
                &model,
                64,
                170,
                Options {
                    hidden_per_stream: false,
                    rotate_cache: true,
                },
                &mut graph_bytes,
            )
            .unwrap();
            let graph = Graph::parse(&graph_bytes[..used]).unwrap();
            let mut offsets = [0; MAX_BUFFERS];
            let extent = graph.layout(64, &mut offsets).unwrap();
            let mut owner = support::Owner::new();
            let arena = owner.map(
                0xa000000000,
                (extent + (32 << 20)).next_multiple_of(2 << 20),
            );
            let at = extent.next_multiple_of(256);
            let norm = MappedRange::new(&arena, at, 40960).unwrap();
            let down = MappedRange::new(&arena, at + (1 << 20), 6553600).unwrap();
            let up = MappedRange::new(&arena, at + (9 << 20), 6553600).unwrap();
            let view = |index| {
                MappedRange::new(
                    &arena,
                    offsets[index as usize],
                    graph.buffer_bytes(index, 64).unwrap(),
                )
                .unwrap()
            };
            for rows in [1, 3, 6, 64] {
                let p = Hc {
                    rows,
                    residual: view(B::RESIDUAL),
                    norm,
                    down,
                    up,
                    scales: view(B::SCALES),
                    normalized: view(B::NORMALIZED),
                    low: view(B::LOW),
                    low_bf16: view(B::LOW_BF16),
                    gated: view(B::GATED),
                    mixed: view(B::MIXED),
                    mixed_f16: view(B::MIXED_F16),
                };
                let mut entries = Vec::new();
                model
                    .mtp_hc_calls(&p, &[], &[&arena], &mut |call| {
                        let entry = model.prompt().kernel(call.index).unwrap().unwrap();
                        let module = model.prompt().module(entry.module).unwrap();
                        abi(
                            gpu::Cubin::parse(module)
                                .unwrap()
                                .kernel(entry.name)
                                .unwrap(),
                            &call,
                        );
                        entries.push(call.index);
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(
                    entries,
                    [
                        1,
                        flash::linear::BF16_NARROW,
                        2,
                        flash::linear::BF16_WIDE,
                        3
                    ]
                );
                let invalid = Hc {
                    mixed: p.residual,
                    ..p
                };
                assert!(model
                    .mtp_hc_calls(&invalid, &[], &[&arena], &mut |_| Ok(()))
                    .is_err());
            }
            owner.retire(arena);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn e9_add_matches_the_same_original_launch_in_the_draft_reference() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let reference = (0..model.image().graphs.count())
                .map(|i| model.image().graphs.get(i).unwrap())
                .find(|t| t.kind() == modelos_core::image::TEMPLATE_DRAFT_PROMPT)
                .unwrap();
            let rows = reference.rows();
            let original = std::fs::read("/workspaces/build/core-strata/runs/20261111T074843Z-matrix/kernels/module-352-88.cubin").unwrap();
            let entry = gpu::Cubin::parse(&original).unwrap().kernel(
                "_ZN6strata7kernels50_GLOBAL__N__f2d4ec6a_17_verify_kernels_cu_54ee8a6928add_streams_broadcast_kernelEPKfS3_Pfli").unwrap();
            let at = entry.program_file_offset().unwrap();
            let head = &original[at..at+96];
            use std::io::{Read, Seek, SeekFrom};
            let mut programs = std::fs::File::open("/workspaces/modelos/jobs/item9-flash-agent-8k-20261123/family/programs/programs.bin").unwrap();
            let q = (0..reference.qmds()).map(|i| reference.qmd(i).unwrap().words).find(|q| {
                let program = (u64::from(q[32])<<4)|(u64::from(q[33]&0x1fffff)<<36);
                (0..model.image().program_aliases()).any(|i| {
                    let alias = model.image().alias(i).unwrap();
                    let bank = model.image().bank(alias.bank).unwrap();
                    if program<alias.va || program+96>alias.va+bank.bytes {return false;}
                    let at = bank.source+program-alias.va;
                    let mut recorded=[0;96];
                    programs.seek(SeekFrom::Start(at)).unwrap();
                    programs.read_exact(&mut recorded).unwrap();
                    recorded==head
                })
            }).expect("the captured drafter invokes the original add_streams");
            let cb0 = (u64::from(q[42]) << 6) | (u64::from(q[43] & 0x7ffff) << 38);
            let controls = model.image().controls();
            let mut expected = None;
            for i in 0..controls.maps() {
                let alias = controls.alias(i).unwrap();
                let bank = controls.bank(alias.bank).unwrap();
                let address = cb0 + 0x380;
                if address < alias.va || address + 36 > alias.va + bank.bytes {
                    continue;
                }
                let offset = address - alias.va;
                for i in bank.first..bank.first + bank.count {
                    let span = controls.span(i).unwrap();
                    if span.offset <= offset && offset + 36 <= span.offset + span.bytes {
                        assert_eq!(span.kind, 1);
                        let at = (span.source + offset - span.offset) as usize;
                        expected = Some(data[at..at + 36].to_vec());
                    }
                }
            }
            let mut expected = expected.expect("typed captured parameters");
            let mut owner = support::Owner::new();
            let arena = owner.map(0xa000000000, 2 << 20);
            let hidden = MappedRange::new(&arena, 0, u64::from(rows) * 10240 * 4).unwrap();
            let embedded = MappedRange::new(&arena, 1 << 19, u64::from(rows) * 2560 * 4).unwrap();
            let residual = MappedRange::new(&arena, 1 << 20, u64::from(rows) * 10240 * 4).unwrap();
            for (i, r) in [hidden, embedded, residual].iter().enumerate() {
                expected[i * 8..i * 8 + 8].copy_from_slice(&r.address().to_le_bytes());
            }
            // This is an ABI ordinal before catalogue admission, as in the
            // native-prelude fixture. It is not a made-up uploaded Entry.
            model
                .mtp_add_calls(
                    rows,
                    hidden,
                    embedded,
                    residual,
                    0,
                    &[],
                    &[&arena],
                    &mut |call| {
                        abi(entry, &call);
                        assert_eq!(call.parameters, expected);
                        assert_eq!(call.grid, [q[39], q[40] & 65535, q[41] & 65535]);
                        assert_eq!(call.block, [q[34] & 65535, q[34] >> 16, q[35] & 255]);
                        Ok(())
                    },
                )
                .unwrap();
            owner.retire(arena);
        })
        .unwrap()
        .join()
        .unwrap();
}
