// SPDX-License-Identifier: MIT
//! The layer kinds a Flash prompt pass places, and one layer's identity.
//!
//! These are architecture facts, not runtime ones: the Image's geometry says
//! how deep the model is and how often full attention appears, and each layer
//! kind is one of the mechanisms it selects. They live with the Flash model,
//! and the prompt planner in `engine::prompt` names them.

/// Which mechanism a layer runs. The recurrence layers differ: one attention
/// layer in every `attention_interval` is the full-attention (QSA) one, the
/// rest are the gated (GDN) ones, and layer 1 also carries the PLE block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layer {
    /// Embedding lookup, the graph's root.
    Embed,
    /// The PLE block, which only layer 1 carries.
    Ple,
    /// A gated recurrence layer.
    Gdn,
    /// A full-attention layer.
    Qsa,
    /// The Expert walk that reads the routing a layer produced.
    Expert,
}

/// One layer's identity and its program's ordinal in the Image.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stage {
    pub layer: u32,
    pub kind: Layer,
    /// Program ordinal within the Image's program table.
    pub program: u64,
}
