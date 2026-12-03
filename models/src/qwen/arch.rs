// SPDX-License-Identifier: MIT
//! Dense Qwen architecture data over the owner's existing Tensor ports.
use crate::qwen3::native::model::ForwardConfig;
use crate::qwen3_5::workspace::{Buffer as B, Layout, COUNT};
use modelos_core::model::graph::ShapeClassId;

/// One dense graph. Original scalar row/output and decode-prefix ABIs select
/// supported recordings; extend query lengths are table data within each
/// 64-row launch tile. Context resources stay fixed within the preparation.
pub const DENSE_SAMPLE_CLASS: ShapeClassId = ShapeClassId(1);
/// The graph's facts for one round: the Image's geometry, then the round's
/// requests and outputs. The structure itself is the Image's `modelos.arch`.
pub(crate) fn dense_facts(config: &ForwardConfig, outputs: u32) -> [[u8; 4]; 10] {
    let dim = f64::from(config.head_dim);
    let mut root = dim;
    for _ in 0..32 {
        root = (root + dim / root) * 0.5;
    }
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
        ((1.0 / root) as f32).to_bits(),
    ]
    .map(u32::to_le_bytes)
}

pub const HYBRID_DECODE_CLASS: ShapeClassId = ShapeClassId(1);
pub(crate) const HYBRID_FULL_TARGET_CLASS: ShapeClassId = ShapeClassId(2);
pub(crate) const HYBRID_PREFILL_CLASS: ShapeClassId = ShapeClassId(3);
pub(crate) const MTP_TARGET_ROWS: u32 = 16;
pub(crate) const HYBRID_PREFILL_TARGET_CLASS: ShapeClassId = ShapeClassId(4);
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

