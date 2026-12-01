// SPDX-License-Identifier: MIT
//! The architecture graphs an Image carries as its `modelos.arch` record.
//! The dense Qwen3 graph is the one-row, one-request decode of the Image's
//! geometry: the embedding and metadata stages, the per-layer stages, then the
//! final norm, select, head and sample. The runtime supplies each round's rows,
//! requests and outputs as the graph's facts.
use modelos_core::model::graph::{Operand, Writer};

const fn live(index: u32) -> Operand {
    Operand {
        kind: Operand::LIVE,
        index,
    }
}
const fn weight(index: u32) -> Operand {
    Operand {
        kind: Operand::WEIGHT,
        index,
    }
}
/// Dense stages in order. The live ports are IDS 0 through VALUE 25 and the
/// weights EMBEDDING 0 through DOWN 10, as the dense runtime numbers them.
const DENSE: [(&str, &[Operand]); 15] = [
    ("embedding", &[live(0), live(8), weight(0)]),
    ("metadata", &[live(3), live(6), live(7)]),
    ("input_norm", &[live(8), live(9), weight(3)]),
    ("qkv", &[live(9), weight(4), live(10), live(16)]),
    (
        "attention",
        &[
            live(10),
            weight(5),
            weight(6),
            live(20),
            live(1),
            live(24),
            live(25),
            live(2),
            live(4),
            live(5),
            live(6),
            live(7),
            live(14),
            live(15),
            live(11),
            live(23),
        ],
    ),
    ("output", &[live(11), weight(7), live(9), live(16)]),
    ("post_norm", &[live(9), live(8), weight(8)]),
    ("gate_up", &[live(9), weight(9), live(12), live(16)]),
    ("activation", &[live(12), live(13)]),
    ("down", &[live(13), weight(10), live(9), live(16)]),
    ("residual", &[]), // residual addition is fused into the next norm
    ("final_norm", &[live(9), live(8), weight(1)]),
    ("select", &[live(9), live(17)]),
    ("head", &[live(17), weight(2), live(18), live(16)]),
    ("sample", &[live(18), live(21), live(22), live(19)]),
];

pub fn dense(
    layers: u32,
    hidden: u32,
    intermediate: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
) -> Vec<u8> {
    let mut w = Writer::<9, 0, 15, 256>::new([
        layers,
        1,
        hidden,
        intermediate,
        query_heads,
        kv_heads,
        head_dim,
        1,
        1,
    ]);
    for (i, (op, operands)) in DENSE.into_iter().enumerate() {
        let (first, last, every, residues, segment) = match i {
            0 | 1 => (0, 0, 0, 0, 0),
            2..=10 => (0, layers - 1, 1, 1, 0),
            11 => (layers, layers, 0, 0, 0),
            _ => (layers, layers, 0, 0, 1),
        };
        w.stage(op, first, last, every, residues, segment, operands)
            .unwrap();
    }
    let mut out = vec![0; 8 << 10];
    let n = w.finish(&mut out).unwrap();
    out.truncate(n);
    out
}
