// SPDX-License-Identifier: MIT
//! The architecture graphs an Image carries as its `modelos.arch` record.
//! The dense Qwen3 graph is the one-row, one-request decode of the Image's
//! geometry: the embedding and metadata stages, the per-layer stages, then the
//! final norm, select, head and sample. The runtime supplies each round's rows,
//! requests and outputs as the graph's facts.
use modelos_core::model::graph::{Operand, Term, Writer};
use modelos_models::qwen::{arch::segment as seg, binding::{Model, Hybrid}};
use modelos_models::qwen3_5::{
    image::Layer,
    workspace::{Buffer, Layout, COUNT},
};

/// Dense stages in order. The live ports are IDS 0 through VALUE 25 and the
/// weights EMBEDDING 0 through DOWN 10, as the dense runtime numbers them.
const DENSE: [(&str, &[Operand]); 15] = [
    ("embedding", &[Operand::live(0), Operand::live(8), Operand::weight(0)]),
    ("metadata", &[Operand::live(3), Operand::live(6), Operand::live(7)]),
    ("input_norm", &[Operand::live(8), Operand::live(9), Operand::weight(3)]),
    ("qkv", &[Operand::live(9), Operand::weight(4), Operand::live(10), Operand::live(16)]),
    (
        "attention",
        &[
            Operand::live(10),
            Operand::weight(5),
            Operand::weight(6),
            Operand::live(20),
            Operand::live(1),
            Operand::live(24),
            Operand::live(25),
            Operand::live(2),
            Operand::live(4),
            Operand::live(5),
            Operand::live(6),
            Operand::live(7),
            Operand::live(14),
            Operand::live(15),
            Operand::live(11),
            Operand::live(23),
        ],
    ),
    ("output", &[Operand::live(11), Operand::weight(7), Operand::live(9), Operand::live(16)]),
    ("post_norm", &[Operand::live(9), Operand::live(8), Operand::weight(8)]),
    ("gate_up", &[Operand::live(9), Operand::weight(9), Operand::live(12), Operand::live(16)]),
    ("activation", &[Operand::live(12), Operand::live(13)]),
    ("down", &[Operand::live(13), Operand::weight(10), Operand::live(9), Operand::live(16)]),
    ("residual", &[]), // residual addition is fused into the next norm
    ("final_norm", &[Operand::live(9), Operand::live(8), Operand::weight(1)]),
    ("select", &[Operand::live(9), Operand::live(17)]),
    ("head", &[Operand::live(17), Operand::weight(2), Operand::live(18), Operand::live(16)]),
    ("sample", &[Operand::live(18), Operand::live(21), Operand::live(22), Operand::live(19)]),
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

/// The hybrid graph holds every stage variant; a round's mask (`arch::mask`)
/// selects the segments it visits. Buffer extents are facts: the owner-charged
/// workspace of `layout`, which a round replaces with its own.
pub fn hybrid(model: &Model<'_, Hybrid<'_>>, layout: &Layout) -> Vec<u8> {
    use Buffer::*;
    enum A {
        V(Buffer),
        S,
        L(u32),
    }
    use A::{L, S, V};
    let mut facts = [0; COUNT + 1];
    for b in Buffer::ALL {
        facts[b as usize] = u32::try_from(layout.buffer_bytes(b)).unwrap();
    }
    facts[COUNT] = layout.rows();
    let mut w = Writer::<{ COUNT + 1 }, COUNT, 32, 2048>::new(facts);
    let order = Buffer::ALL;
    for (i, b) in order.into_iter().enumerate() {
        let dims = [Term::fact(b as u32), Term::constant(1), Term::constant(1)];
        w.buffer(i as u32, b.name(), 1, dims).unwrap();
    }
    let mut stage = |op: &str, segment: u32, first, last, every, residues| {
        let args: &[A] = match (op, segment) {
            ("embedding", _) => &[S, L(0), L(5), V(Residual)],
            ("final_norm", seg::MTP_NORM) => &[V(Residual), V(Hidden), V(MtpTarget), S],
            ("input_norm" | "final_norm", _) => &[V(Residual), V(Hidden)],
            ("gated_delta", seg::PROMPT_MIXING) => &[
                V(Hidden),
                V(Packed),
                V(GateBa),
                V(Qkv),
                V(Value),
                V(Normalized),
                S,
                L(5),
                L(8),
                L(9),
                L(10),
                L(11),
                L(12),
            ],
            ("gated_delta", _) => &[
                V(Hidden),
                V(Packed),
                V(GateBa),
                V(Qkv),
                V(Value),
                V(Normalized),
                S,
                L(5),
                L(2),
            ],
            ("attention", _) => &[
                V(Hidden),
                V(Packed),
                V(Query),
                V(Key),
                V(Gate),
                V(KeyFp8),
                V(ValueFp8),
                V(Attention),
                V(Normalized),
                S,
                L(5),
                L(1),
                L(3),
                L(7),
            ],
            ("feed_forward", _) => &[
                V(Residual),
                V(Hidden),
                V(GateUp),
                V(Activation),
                V(QuantFp4),
                V(ScaleFp4),
                L(5),
                L(4),
            ],
            ("draft", _) => &[S, L(13), L(14)],
            ("sample", seg::PROMPT_SAMPLE) => &[
                V(Hidden),
                V(HeadHidden),
                V(Logits),
                V(LogitsFloat),
                V(SamplePartial),
                V(Semaphores),
                L(5),
                L(6),
                L(10),
            ],
            ("sample", _) => &[
                V(Hidden),
                V(HeadHidden),
                V(Logits),
                V(LogitsFloat),
                V(SamplePartial),
                V(Semaphores),
                L(5),
                L(6),
            ],
            _ => unreachable!(),
        };
        let operands: Vec<Operand> = args
            .iter()
            .map(|a| match a {
                S => Operand {
                    kind: Operand::STATE,
                    index: 0,
                },
                L(index) => Operand::live(*index),
                V(b) => Operand {
                    kind: Operand::BUFFER,
                    index: order.iter().position(|p| p == b).unwrap() as u32,
                },
            })
            .collect();
        w.stage(op, first, last, every, residues, segment, &operands)
            .unwrap();
    };
    let layers = model.schema().facts().layers;
    let last = layers - 1;
    stage("embedding", seg::COMMON, 0, 0, 0, 0);
    stage("input_norm", seg::COMMON, 0, last, 1, 1);
    for first in (0..layers).step_by(32) {
        let end = last.min(first + 31);
        let mut masks = [0u32; 2];
        for layer in first..=end {
            let kind = match model.schema().layer(layer).unwrap() {
                Layer::GatedDelta => 0,
                Layer::Attention => 1,
            };
            masks[kind] |= 1 << (layer - first);
        }
        if masks[0] != 0 {
            stage("gated_delta", seg::DECODE_MIXING, first, end, 32, masks[0]);
            stage("gated_delta", seg::PROMPT_MIXING, first, end, 32, masks[0]);
        }
        if masks[1] != 0 {
            stage("attention", seg::COMMON, first, end, 32, masks[1]);
        }
    }
    stage("feed_forward", seg::COMMON, 0, last, 1, 1);
    stage("final_norm", seg::NORM, last, last, 0, 0);
    stage("final_norm", seg::MTP_NORM, last, last, 0, 0);
    stage("draft", seg::DRAFT, last, last, 0, 0);
    stage("sample", seg::DECODE_SAMPLE, last, last, 0, 0);
    stage("sample", seg::PROMPT_SAMPLE, last, last, 0, 0);
    let mut out = vec![0; 16 << 10];
    let n = w.finish(&mut out).unwrap();
    out.truncate(n);
    out
}
