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
    kv_heads: u32,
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
            NATIVE_WINDOW_POSITIONS => u64::from(self.rows) * u64::from(self.kv_heads) * 4,
            NATIVE_WINDOW_STEPS => u64::from(self.rows) * 16,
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
        let used = arch::draft_prefix_graph(
            &model,
            2949,
            170,
            Options {
                hidden_per_stream: stream,
                rotate_cache: true,
            },
            true,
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
                kv_heads: g.kv_heads,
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
                13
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
                    "native_mtp_cache"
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
