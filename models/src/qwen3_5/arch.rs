// SPDX-License-Identifier: MIT
//! Native hybrid architecture data for the OS's one graph composer.
use super::{
    image,
    workspace::{Buffer as B, Layout, COUNT},
    Model,
};
use modelos_core::{
    model::graph::{Graph, Operand, PassShape, ShapeClass, ShapeClassId, Term, Writer},
    Error, Result,
};

pub(crate) const GRAPH_BYTES: usize = 16 << 10;
pub(crate) const HYBRID_GRAPH_VERSION: u64 = 3;
pub(crate) const HYBRID_VOCABULARY_ABI: u32 = 1;
pub const HYBRID_DECODE_CLASS: ShapeClassId = ShapeClassId(1);
pub(crate) const HYBRID_FULL_TARGET_CLASS: ShapeClassId = ShapeClassId(2);
pub(crate) const HYBRID_PREFILL_CLASS: ShapeClassId = ShapeClassId(3);
pub(crate) const MTP_TARGET_ROWS: u32 = 16;
const HYBRID_DECODE_PASS: [PassShape; 1] = [PassShape {
    id: 0,
    rows: MTP_TARGET_ROWS,
    segments: 1,
}];
const HYBRID_MTP_PASSES: [PassShape; 3] = [
    HYBRID_DECODE_PASS[0],
    PassShape {
        id: 1,
        rows: super::workspace::PROMPT_WAVE_ROWS,
        segments: 1,
    },
    PassShape {
        id: 2,
        rows: 1,
        segments: 1,
    },
];
const HYBRID_PREFILL_TARGET: [PassShape; 1] = [PassShape {
    id: 0,
    rows: super::workspace::PROMPT_WAVE_ROWS,
    segments: 1,
}];
const HYBRID_SHAPE: [ShapeClass<'static>; 2] = [
    ShapeClass {
        id: HYBRID_DECODE_CLASS,
        passes: &HYBRID_DECODE_PASS,
    },
    ShapeClass {
        id: HYBRID_PREFILL_CLASS,
        passes: &HYBRID_PREFILL_TARGET,
    },
];
const HYBRID_PREFILL_PASSES: [PassShape; 3] = [
    HYBRID_PREFILL_TARGET[0],
    HYBRID_MTP_PASSES[1],
    HYBRID_MTP_PASSES[2],
];
const HYBRID_MTP_SHAPE: [ShapeClass<'static>; 3] = [
    ShapeClass {
        id: HYBRID_DECODE_CLASS,
        passes: &HYBRID_MTP_PASSES,
    },
    ShapeClass {
        id: HYBRID_FULL_TARGET_CLASS,
        passes: &HYBRID_DECODE_PASS,
    },
    ShapeClass {
        id: HYBRID_PREFILL_CLASS,
        passes: &HYBRID_PREFILL_PASSES,
    },
];

pub(crate) fn hybrid_shapes(mtp: bool) -> &'static [ShapeClass<'static>] {
    if mtp {
        &HYBRID_MTP_SHAPE
    } else {
        &HYBRID_SHAPE
    }
}
pub(crate) const OPERATIONS: [&str; 7] = [
    "embedding",
    "input_norm",
    "gated_delta",
    "attention",
    "feed_forward",
    "final_norm",
    "sample",
];
pub(super) const ROWS: u32 = COUNT as u32;
pub(super) mod live {
    pub const IDS: u32 = 0;
    pub const POSITIONS: u32 = 1;
    pub const GDN_INDICES: u32 = 2;
    pub const STORE_INDICES: u32 = 3;
    pub const EXPERT_MASK: u32 = 4;
    pub const ZEROS: u32 = 5;
    pub const TOKENS: u32 = 6;
    pub const KV_INDICES: u32 = 7;
    pub const PROMPT_INDICES: u32 = 8;
    pub const PROMPT_INITIAL: u32 = 9;
    pub const PROMPT_INDPTR: u32 = 10;
    pub const PROMPT_CHUNKS: u32 = 11;
    pub const PROMPT_OFFSETS: u32 = 12;
}
#[derive(Clone, Copy)]
pub(super) enum Argument {
    Buffer(B),
    State,
    Live(u32),
}
/// Main stage edges and external live ports. Internal matrix/attention
/// scratch uses the same graph-declared Layout, through the existing builders.
pub(super) fn arguments(op: &str, prompt: bool, mtp: bool) -> &'static [Argument] {
    use live::*;
    use Argument::{Buffer as V, Live as L, State};
    match op {
        "embedding" => &[State, L(IDS), L(ZEROS), V(B::Residual)],
        "final_norm" if mtp => &[V(B::Residual), V(B::Hidden), V(B::MtpTarget), State],
        "input_norm" | "final_norm" => &[V(B::Residual), V(B::Hidden)],
        "gated_delta" if prompt => &[
            V(B::Hidden),
            V(B::Packed),
            V(B::GateBa),
            V(B::Qkv),
            V(B::Value),
            V(B::Normalized),
            State,
            L(ZEROS),
            L(PROMPT_INDICES),
            L(PROMPT_INITIAL),
            L(PROMPT_INDPTR),
            L(PROMPT_CHUNKS),
            L(PROMPT_OFFSETS),
        ],
        "gated_delta" => &[
            V(B::Hidden),
            V(B::Packed),
            V(B::GateBa),
            V(B::Qkv),
            V(B::Value),
            V(B::Normalized),
            State,
            L(ZEROS),
            L(GDN_INDICES),
        ],
        "attention" => &[
            V(B::Hidden),
            V(B::Packed),
            V(B::Query),
            V(B::Key),
            V(B::Gate),
            V(B::KeyFp8),
            V(B::ValueFp8),
            V(B::Attention),
            V(B::Normalized),
            State,
            L(ZEROS),
            L(POSITIONS),
            L(STORE_INDICES),
            L(KV_INDICES),
        ],
        "feed_forward" => &[
            V(B::Residual),
            V(B::Hidden),
            V(B::GateUp),
            V(B::Activation),
            V(B::QuantFp4),
            V(B::ScaleFp4),
            L(ZEROS),
            L(EXPERT_MASK),
        ],
        "sample" if prompt => &[
            V(B::Hidden),
            V(B::HeadHidden),
            V(B::Logits),
            V(B::LogitsFloat),
            V(B::SamplePartial),
            V(B::Semaphores),
            L(ZEROS),
            L(TOKENS),
            L(PROMPT_INDPTR),
        ],
        "sample" => &[
            V(B::Hidden),
            V(B::Logits),
            V(B::LogitsFloat),
            V(B::SamplePartial),
            V(B::Semaphores),
            L(ZEROS),
            L(TOKENS),
        ],
        _ => &[],
    }
}
/// One shape class, with the existing owner-charged workspace's byte extents.
/// Decode/prompt row padding and head/chunk geometry remain the source's.
pub fn round(model: &Model<'_>, layout: &Layout, sample: bool, out: &mut [u8]) -> Result<usize> {
    let mut facts = [0; COUNT + 1];
    for b in B::ALL {
        facts[b as usize] = u32::try_from(layout.buffer_bytes(b)).map_err(|_| Error::Capacity)?;
    }
    facts[ROWS as usize] = layout.rows();
    let mut w = Writer::<{ COUNT + 1 }, COUNT, 32, 2048>::new(facts);
    let order = layout.graph_order();
    for (i, b) in order.into_iter().enumerate() {
        w.buffer(
            i as u32,
            b.name(),
            1,
            [Term::fact(b as u32), Term::constant(1), Term::constant(1)],
        )?;
    }
    let layers = model.facts().layers;
    let last = layers.checked_sub(1).ok_or(Error::Invalid)?;
    let mut stage = |op: &str, first, last, every, residues| -> Result<()> {
        let mut operands = [Operand::default(); modelos_core::model::graph::OPERANDS];
        let args = arguments(
            op,
            layout.is_prompt(),
            model.schema().mtp().map_err(|_| Error::Invalid)?.is_some(),
        );
        for (o, arg) in operands.iter_mut().zip(args) {
            *o = match *arg {
                Argument::Buffer(b) => Operand {
                    kind: Operand::BUFFER,
                    index: order.iter().position(|&p| p == b).ok_or(Error::Invalid)? as u32,
                },
                Argument::State => Operand {
                    kind: Operand::STATE,
                    index: 0,
                },
                Argument::Live(index) => Operand {
                    kind: Operand::LIVE,
                    index,
                },
            };
        }
        w.stage(op, first, last, every, residues, 0, &operands[..args.len()])
    };
    stage("embedding", 0, 0, 0, 0)?;
    stage("input_norm", 0, last, 1, 1)?;
    // Actual Image layer kinds, including non-periodic layouts, in blocks
    // of32 matching StageSpec's residue mask. No model pattern is guessed.
    for first in (0..layers).step_by(32) {
        let end = last.min(first + 31);
        let mut masks = [0u32; 2];
        for layer in first..=end {
            let kind = match model.schema().layer(layer).map_err(|_| Error::Invalid)? {
                image::Layer::GatedDelta => 0,
                image::Layer::Attention => 1,
            };
            masks[kind] |= 1 << (layer - first);
        }
        for (op, mask) in ["gated_delta", "attention"].into_iter().zip(masks) {
            if mask != 0 {
                stage(op, first, end, 32, mask)?;
            }
        }
    }
    stage("feed_forward", 0, last, 1, 1)?;
    stage("final_norm", last, last, 0, 0)?;
    if sample {
        stage("sample", last, last, 0, 0)?;
    }
    w.finish(out)
}
pub(super) fn validate_rows(graph: &Graph<'_>, rows: u32) -> Result<()> {
    if graph.fact(ROWS)? != rows {
        return Err(Error::Invalid);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn mtp_shape_declares_target_prime_and_second_capacity() {
        let plain = super::hybrid_shapes(false)[0];
        assert_eq!(
            plain.passes,
            &[modelos_core::model::graph::PassShape {
                id: 0,
                rows: super::MTP_TARGET_ROWS,
                segments: 1,
            }]
        );

        let prefill = super::hybrid_shapes(false)[1];
        assert_eq!(prefill.id, super::HYBRID_PREFILL_CLASS);
        assert_eq!(
            prefill.passes[0].rows,
            crate::qwen3_5::workspace::PROMPT_WAVE_ROWS
        );
        let mtp = super::hybrid_shapes(true)[0];
        assert_eq!(mtp.passes.len(), 3);
        assert_eq!(mtp.passes[0].rows, super::MTP_TARGET_ROWS);
        assert_eq!(
            mtp.passes[1].rows,
            crate::qwen3_5::workspace::PROMPT_WAVE_ROWS
        );
        assert_eq!(mtp.passes[2].rows, 1);
    }
}
