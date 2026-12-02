// SPDX-License-Identifier: MIT
//! Dense Qwen architecture data over the owner's existing Tensor ports.
use crate::qwen3::native::model::ForwardConfig;
use crate::qwen3_5::workspace::{Buffer as B, Layout, COUNT};
use modelos_core::model::graph::{PassShape, ShapeClass, ShapeClassId};

/// One complete dense sampled round. Each immutable recording has exact
/// phase/row geometry. After its last ticket retires, the same charged cache
/// can record another geometry; incompatible recordings are never rebound.
pub const DENSE_SAMPLE_CLASS: ShapeClassId = ShapeClassId(1);
const DENSE_SAMPLE_PASSES: [PassShape; 1] = [PassShape {
    id: 0,
    rows: 1,
    // Segment zero is the transformer and segment one is select/head/sample.
    segments: 0b11,
}];
const DENSE_SHAPES: [ShapeClass<'static>; 1] = [ShapeClass {
    id: DENSE_SAMPLE_CLASS,
    passes: &DENSE_SAMPLE_PASSES,
}];

pub(crate) fn dense_shapes() -> &'static [ShapeClass<'static>] {
    &DENSE_SHAPES
}
/// The graph's facts for one round: the Image's geometry, then the round's
/// requests and outputs. The structure itself is the Image's `modelos.arch`.
pub(crate) fn dense_facts(config: &ForwardConfig, outputs: u32) -> [[u8; 4]; 9] {
    [
        config.layer_count,
        config.rows,
        config.hidden_size,
        config.intermediate_size,
        config.query_heads,
        config.kv_heads,
        config.head_dim,
        config.outputs,
        outputs,
    ]
    .map(u32::to_le_bytes)
}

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
        rows: crate::qwen3_5::workspace::PROMPT_WAVE_ROWS,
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
    rows: crate::qwen3_5::workspace::PROMPT_WAVE_ROWS,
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
/// Segments of the Image's hybrid graph. A round visits the segments its
/// mask names: the common stages, the decode or prompt mixing and sampling
/// variants, the plain or MTP final norm, and the draft block.
pub mod segment {
    pub const COMMON: u32 = 0;
    pub const DECODE_MIXING: u32 = 1;
    pub const PROMPT_MIXING: u32 = 2;
    pub const NORM: u32 = 3;
    pub const MTP_NORM: u32 = 4;
    pub const DECODE_SAMPLE: u32 = 5;
    pub const PROMPT_SAMPLE: u32 = 6;
    pub const DRAFT: u32 = 7;
}
pub fn mask(prompt: bool, mtp: bool, sample: bool) -> u32 {
    use segment::*;
    let mut mask = 1 << COMMON;
    mask |= 1 << if prompt { PROMPT_MIXING } else { DECODE_MIXING };
    mask |= 1 << if mtp { MTP_NORM } else { NORM };
    if sample {
        mask |= 1 << if prompt { PROMPT_SAMPLE } else { DECODE_SAMPLE };
    }
    mask
}
/// A draft round: the MTP block, then the decode sampling stage when it samples.
pub fn draft_mask(sample: bool) -> u32 {
    use segment::*;
    (1 << DRAFT) | (u32::from(sample) << DECODE_SAMPLE)
}
/// The graph's facts for one round: its workspace's buffer extents, then rows.
pub fn hybrid_facts(layout: &Layout) -> [[u8; 4]; COUNT + 1] {
    let mut facts = [[0; 4]; COUNT + 1];
    for b in B::ALL {
        facts[b as usize] = (layout.buffer_bytes(b) as u32).to_le_bytes();
    }
    facts[COUNT] = layout.rows().to_le_bytes();
    facts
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
