// SPDX-License-Identifier: MIT
//! Dense Qwen architecture data over the owner's existing Tensor ports.
use super::native::model::ForwardConfig;
use modelos_core::{
    model::graph::{PassShape, ShapeClass, ShapeClassId},
};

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
pub(crate) fn facts(config: &ForwardConfig, outputs: u32) -> [[u8; 4]; 9] {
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
