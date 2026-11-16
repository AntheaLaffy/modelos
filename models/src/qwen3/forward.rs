// SPDX-License-Identifier: MIT
//! One Qwen transformer forward order. Original native and paged entry ABIs
//! lower these Ops using the selected Image's kernel table and live operands.
//! This module neither records addresses nor owns device work or state.
use super::native::{Error, Result};

/// Semantic forward operations. A fused admitted entry may implement adjacent
/// math within one operation; its adapter cannot reorder the transformer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Embedding,
    Metadata,
    InputNorm,
    Qkv,
    Attention,
    Output,
    PostNorm,
    GateUp,
    Activation,
    Down,
    Residual,
    FinalNorm,
    Select,
    Head,
    Sample,
}
const LAYER: [Op; 9] = [
    Op::InputNorm,
    Op::Qkv,
    Op::Attention,
    Op::Output,
    Op::PostNorm,
    Op::GateUp,
    Op::Activation,
    Op::Down,
    Op::Residual,
];
/// Compose one block from the same order used by a complete forward.
/// Adapters stage privately; a failed Op aborts the entire caller's Program.
pub(crate) fn layer(mut lower: impl FnMut(Op) -> Result<()>) -> Result<()> {
    for op in LAYER {
        lower(op)?;
    }
    Ok(())
}
/// Compose exactly the Image's layer count, then its selected output tail.
/// The final argument is meaningful only for layer Ops. Continuation adapters
/// omit selection/head/sampling without omitting any causal forward operation.
pub fn compose(layers: usize, mut lower: impl FnMut(Op, usize) -> Result<()>) -> Result<()> {
    if layers == 0 {
        return Err(Error::Invalid);
    }
    lower(Op::Embedding, 0)?;
    lower(Op::Metadata, 0)?;
    for index in 0..layers {
        layer(|op| lower(op, index))?;
    }
    for op in [Op::FinalNorm, Op::Select, Op::Head, Op::Sample] {
        lower(op, layers)?;
    }
    Ok(())
}
