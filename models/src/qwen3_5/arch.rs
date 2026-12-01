// SPDX-License-Identifier: MIT
//! Native hybrid architecture data for the OS's one graph composer.
use super::workspace::{Buffer as B, Layout, COUNT};
use modelos_core::{
    model::graph::{PassShape, ShapeClass, ShapeClassId},
    Error, Result,
};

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
pub fn facts(layout: &Layout) -> Result<[[u8; 4]; COUNT + 1]> {
    let mut facts = [[0; 4]; COUNT + 1];
    for b in B::ALL {
        let bytes = u32::try_from(layout.buffer_bytes(b)).map_err(|_| Error::Capacity)?;
        facts[b as usize] = bytes.to_le_bytes();
    }
    facts[COUNT] = layout.rows().to_le_bytes();
    Ok(facts)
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
