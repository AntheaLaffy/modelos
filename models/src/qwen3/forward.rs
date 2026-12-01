// SPDX-License-Identifier: MIT
//! Names of the dense Qwen vocabulary. The OS composes the architecture graph;
//! original native entry ABIs lower its Ops using the selected Image's ports.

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
