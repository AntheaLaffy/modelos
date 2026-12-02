// SPDX-License-Identifier: MIT
//! Flash's rounds as architecture graphs (`modelos_core::model::graph`),
//! read from the Image directory: the data the OS's one
//! composer walks (design.md §5 "Per-model code", quotes 171 and 399).
//!
//! The directory holds the complete prompt, E-9 and native attention/head
//! declarations. Only row capacity and unit-count facts vary at recording;
//! native fragments are copied into the common Writer's charged assembly
//! storage. Kernel ABI lowering remains in `flash::vocabulary`.
use super::Model;
use modelos_core::model::graph::{Operand, ShapeClassId};
use modelos_core::{Error, Result};

/// Charged assembly scratch for one declared Flash graph fragment.
pub const GRAPH_BYTES: usize = 16 << 10;
/// The Image's complete Flash execution graph at its declared row capacity.
pub const EXECUTION_CLASS: ShapeClassId = ShapeClassId(1);
/// The Image prompt graph declares ATTENTION through WINDOW_JOIN.
pub const EXECUTION_SEGMENTS: u32 = (1 << (segment::WINDOW_JOIN + 1)) - 1;

/// The graph's buffers, in order.
pub mod buffer {
    pub const RESIDUAL: u32 = 0;
    pub const SCALES: u32 = 1;
    pub const NORMALIZED: u32 = 2;
    pub const LOW_RANK: u32 = 3;
    pub const LOW_RANK_BF16: u32 = 4;
    pub const GATED: u32 = 5;
    pub const MIXED: u32 = 6;
    pub const MIXED_BF16: u32 = 7;
    pub const MIXED_F16: u32 = 8;
    pub const MIXED_LOW: u32 = 9;
    pub const INJECTION: u32 = 10;
    pub const QKV: u32 = 11;
    pub const Z: u32 = 12;
    pub const AB: u32 = 13;
    pub const GATE: u32 = 14;
    pub const BETA: u32 = 15;
    pub const CONVOLVED: u32 = 16;
    pub const VALUE: u32 = 17;
    pub const VALUE_F16: u32 = 18;
    /// The attention half's output, GDN's or QSA's, which the write adds.
    pub const OUTPUT: u32 = 19;
    pub const SCRATCH: u32 = 20;
    pub const CHUNKS: u32 = 21;
    pub const KEYS: u32 = 22;
    pub const VALUES: u32 = 23;
    pub const QUERY_GATE: u32 = 24;
    pub const QUERY: u32 = 25;
    pub const INDEX_KEY: u32 = 26;
    pub const INDEX_QUERY: u32 = 27;
    pub const SCORES: u32 = 28;
    pub const IDS: u32 = 29;
    pub const ATTENTION: u32 = 30;
    pub const ATTENTION_F16: u32 = 31;
    /// The router's logits, and the Experts and weights each row takes.
    pub const LOGITS: u32 = 32;
    pub const ROUTE_IDS: u32 = 33;
    pub const ROUTE_WEIGHTS: u32 = 34;
    pub const SHARED_GATE: u32 = 35;
    pub const SHARED_UP: u32 = 36;
    pub const SHARED_HIDDEN: u32 = 37;
    pub const SHARED_OUTPUT: u32 = 38;
    pub const SHARED_SCALAR: u32 = 39;
    pub const EMBEDDINGS: u32 = 40;
    pub const PLE_KEY: u32 = 41;
    pub const PLE_QUERY: u32 = 42;
    /// The Experts' input, quantized to Q8_1 rows for the grouped kernels.
    pub const EXPERT_Q81: u32 = 43;
}

/// The routed Expert group, with its layer supplied by the stage instance.
pub const EXPERT_GROUP: u32 = 0;

pub(super) const fn b(index: u32) -> Operand {
    Operand {
        kind: Operand::BUFFER,
        index,
    }
}
pub(super) const fn c(value: u32) -> Operand {
    Operand {
        kind: Operand::CONSTANT,
        index: value,
    }
}
/// The segments of a prompt pass's layer: the attention half, then the
/// feed-forward read and the router, whose result the host reads before the
/// Experts' segment is composed.
pub mod segment {
    pub const ATTENTION: u32 = 0;
    pub const ROUTE: u32 = 1;
    /// Independent of routing; can run while the host groups Experts.
    pub const SHARED: u32 = 2;
    /// Routed/shared sum and HC write, after every group has fenced.
    pub const EXPERTS: u32 = 3;
    /// Embedding and PLE, once before layer 0.
    pub const PRELUDE: u32 = 4;
    /// The decode head's output mixer. Prefill/MTP consume RESIDUAL directly
    /// and do not select this segment (Strata Prefill::run_impl/draft_kv).
    pub const HEAD: u32 = 5;
    /// Draft prompt K/V from raw final residuals and known next-token rows.
    pub const MTP: u32 = 6;
    /// One or more routed groups, separately recordable for bounded sources.
    pub const GROUPS: u32 = 7;
    /// CPU input mirror, selected by an owner that may run CPU Experts.
    pub const INPUT: u32 = 8;
    /// Host-readable Join declaration after route readback, before groups.
    pub const JOIN: u32 = 9;
    /// Captured windows use their actual Live routing-key port.
    pub const WINDOW_JOIN: u32 = 11;
    /// E-9's capacity-sized identity rows, once before its first batch.
    pub const MTP_SETUP: u32 = 12;
    /// Accepted-prefix state writes, before CPU Version publication.
    pub const COMMIT: u32 = 13;
}

/// Input buffers of the decode graph. Positions retain the Verifier's full
/// window capacity even when a round uses fewer rows: the query, key and
/// index positions are three planes whose origins use that capacity.
pub mod window_input {
    pub const TOKENS: u32 = 0;
    pub const STEPS: u32 = 1;
    pub const POSITIONS: u32 = 2;
    pub const EMBEDDINGS: u32 = 3;
    pub const RESIDUAL: u32 = 4;
}

/// Decode's input copies, native embedding and stream broadcast. The two
/// compute stages name original kernels in the registered Image vocabulary.
pub fn decode_prelude(model: &Model<'_>, max_rows: u32, out: &mut [u8]) -> Result<usize> {
    let bytes = graph_bytes(model, 5, out)?;
    out[32..36].copy_from_slice(&max_rows.to_le_bytes());
    Ok(bytes)
}

/// A native GDN layer's frame. QKV and convolved rows remain owned until
/// verification Commit consumes them; different layers need distinct frames.
pub mod decode_gdn_buffer {
    pub const MIXED_QUANTIZED: u32 = 0;
    pub const MIXED_INTERLEAVED: u32 = 1;
    pub const QKV: u32 = 2;
    pub const Z: u32 = 3;
    pub const CONVOLVED: u32 = 4;
    pub const GATE: u32 = 5;
    pub const BETA: u32 = 6;
    pub const VALUE: u32 = 7;
    pub const VALUE_QUANTIZED: u32 = 8;
    pub const VALUE_INTERLEAVED: u32 = 9;
    pub const OUTPUT: u32 = 10;
}

/// The original native GDN sequence from actual mixed rows through the
/// output projection. HC supplies GDN_MIXED; only the solo keep word is Live.
/// The caller retains this layer's frame through verification Commit.
pub fn decode_gdn(
    model: &Model<'_>, layer: u32, self_commit: bool, out: &mut [u8],
) -> Result<usize> {
    graph_bytes(model, 7 + layer * 3 + u32::from(self_commit), out)
}

/// E-9's reusable prompt-region buffers. Their capacity is independent of
/// an active batch's rows, including its final partial batch.
pub mod draft_buffer {
    pub const TOKENS: u32 = 0;
    pub const EMBEDDINGS: u32 = 1;
    pub const EMBEDDED: u32 = 2;
    pub const HIDDEN: u32 = 3;
    pub const PROJECTED: u32 = 4;
    pub const RESIDUAL: u32 = 5;
    pub const GATED: u32 = 6;
    pub const NORMALIZED: u32 = 7;
    pub const LOW: u32 = 8;
    pub const LOW_BF16: u32 = 9;
    pub const SCALES: u32 = 10;
    pub const MIXED: u32 = 11;
    pub const MIXED_F16: u32 = 12;
    pub const KEY: u32 = 13;
    pub const VALUE: u32 = 14;
    pub const QUANTIZED: u32 = 15;
    pub const IDENTITY: u32 = 16;
    pub const BOUNDS: u32 = 17;
}

/// Facts for the Image's E-9 declaration; only capacity and compute units
/// vary with the retained batch, while geometry comes from the same Image.
pub fn draft_facts(model: &Model<'_>, capacity: u32, units: u32) -> Result<[[u8; 4]; 9]> {
    let g = model.geometry();
    let wide = g.n.checked_mul(g.hc).ok_or(Error::Capacity)?;
    let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Capacity)?;
    let streams = capacity.checked_mul(g.hc).ok_or(Error::Capacity)?;
    let quantized = super::mmq::q8_bytes(streams, g.n).map_err(|_| Error::Capacity)?;
    Ok([capacity, g.n, g.hc, wide, g.lr, kv,
        u32::try_from(quantized).map_err(|_| Error::Capacity)?, streams, units].map(u32::to_le_bytes))
}

/// The Image holds each hidden-normalization form, with and without cache
/// writes. Replacing facts never regenerates stages, operands or buffer specs.
pub fn draft_graph<'a>(
    model: &Model<'a>, options: super::mtp::Options, include_cache: bool,
    facts: &'a [[u8; 4]; 9],
) -> Result<modelos_core::model::graph::Graph<'a>> {
    let index = 1 + u32::from(options.hidden_per_stream) * 2 + u32::from(include_cache);
    modelos_core::model::graph::Graph::parse(model.architecture(index)?)?.with_facts(facts)
}

/// Per-layer native QSA frame. Raw index keys and the tail snapshot remain
/// retained through Commit; other layers must not reuse this frame meanwhile.
pub mod decode_qsa_buffer {
    pub const MIXED_QUANTIZED: u32 = 0;
    pub const MIXED_INTERLEAVED: u32 = 1;
    pub const INDEX_KEY: u32 = 2;
    pub const INDEX_QUERY: u32 = 3;
    pub const KEY: u32 = 4;
    pub const VALUE: u32 = 5;
    pub const QUERY_GATE: u32 = 6;
    pub const QUERY: u32 = 7;
    pub const SNAPSHOT: u32 = 8;
    pub const SCORES: u32 = 9;
    pub const IDS: u32 = 10;
    pub const SCRATCH: u32 = 11;
    pub const ATTENTION: u32 = 12;
    pub const GATED: u32 = 13;
    pub const GATED_QUANTIZED: u32 = 14;
    pub const GATED_INTERLEAVED: u32 = 15;
    pub const OUTPUT: u32 = 16;
}
/// Native QSA from the HC mixed rows through the original output projection.
/// Only mixed rows and published Step/position planes are external operands.
pub fn decode_qsa(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    graph_bytes(model, 9 + layer * 3, out)
}

/// A native head's frame, separate from the retained final residuals.
pub mod decode_head_buffer {
    pub const LOW: u32 = 0;
    pub const SCALES: u32 = 1;
    pub const MIXED: u32 = 2;
    pub const SCRATCH: u32 = 3;
    pub const QUANTIZED: u32 = 4;
    pub const INTERLEAVED: u32 = 5;
    pub const LOGITS: u32 = 6;
    pub const IDS: u32 = 7;
}

/// Original final mixer, native head projection and greedy pick. Row
/// selection comes from the Image's original-library MMVQ binding.
pub fn decode_head(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    graph_bytes(model, 6, out)
}

/// Copy a declared fragment into the caller's charged assembly storage.
/// Native layer/front assembly uses the common graph Writer's port binding.
pub(super) fn graph_bytes(model: &Model<'_>, index: u32, out: &mut [u8]) -> Result<usize> {
    let graph = model.architecture(index)?;
    let destination = out.get_mut(..graph.len()).ok_or(Error::Capacity)?;
    destination.copy_from_slice(graph);
    Ok(graph.len())
}
