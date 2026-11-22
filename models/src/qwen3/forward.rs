// SPDX-License-Identifier: MIT
//! Names of the dense Qwen vocabulary. The OS composes the architecture graph;
//! original native entry ABIs lower its Ops using the selected Image's ports.
#[cfg(not(target_os = "none"))]
use super::native::{Error, Result};
pub use super::vocabulary::compose;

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
impl Op {
    pub const ALL: [Self; 15] = [
        Self::Embedding,
        Self::Metadata,
        Self::InputNorm,
        Self::Qkv,
        Self::Attention,
        Self::Output,
        Self::PostNorm,
        Self::GateUp,
        Self::Activation,
        Self::Down,
        Self::Residual,
        Self::FinalNorm,
        Self::Select,
        Self::Head,
        Self::Sample,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Metadata => "metadata",
            Self::InputNorm => "input_norm",
            Self::Qkv => "qkv",
            Self::Attention => "attention",
            Self::Output => "output",
            Self::PostNorm => "post_norm",
            Self::GateUp => "gate_up",
            Self::Activation => "activation",
            Self::Down => "down",
            Self::Residual => "residual",
            Self::FinalNorm => "final_norm",
            Self::Select => "select",
            Self::Head => "head",
            Self::Sample => "sample",
        }
    }
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }
}
#[cfg(not(target_os = "none"))]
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
#[cfg(not(target_os = "none"))]
fn layer(mut lower: impl FnMut(Op) -> Result<()>) -> Result<()> {
    for op in LAYER {
        lower(op)?;
    }
    Ok(())
}
/// Former operation walk, only for independent host command comparisons.
#[cfg(not(target_os = "none"))]
pub(crate) fn reference(
    layers: usize,
    mut lower: impl FnMut(Op, usize) -> Result<()>,
) -> Result<()> {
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
