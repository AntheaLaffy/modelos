// SPDX-License-Identifier: MIT
//! The layer kinds a Flash prompt pass places, and one layer's identity.
//!
//! These are architecture facts, not runtime ones: the Image's geometry says
//! how deep the model is and how often full attention appears, and each layer
//! kind is one of the mechanisms it selects. They live with the Flash model,
//! and the prompt planner in `engine::prompt` names them.
use modelos_core::{Error, Result};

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

/// The stages one prompt pass places, from the Image's own geometry.
///
/// The placement is the engine's: `engine::prompt::stages` is what the
/// prompt pass turns into nodes, so a model planner reading the same list
/// cannot disagree with it about a pass's stages. This maps it into the
/// model's own names, so a builder can match on `Layer` rather than on a
/// bare number.
pub fn stages(
    geometry: &super::weights::Geometry,
    prefix: u64,
    out: &mut [Stage],
) -> Result<usize> {
    // The engine's stages are its own type; the caller's buffer holds this
    // module's, so one plan buffer stands between them and is no wider than
    // the Step the pass will be placed in.
    let mut planned = [modelos_core::engine::prompt::Stage {
        layer: 0,
        program: 0,
        kind: 0,
    }; modelos_core::engine::prompt::MAX_STAGES];
    let count = modelos_core::engine::prompt::stages(
        geometry.layers,
        geometry.attention_interval,
        prefix,
        &mut planned,
    )
    .map_err(|_| Error::Invalid)?;
    if out.len() < count {
        return Err(Error::Capacity);
    }
    for (slot, stage) in out.iter_mut().zip(&planned[..count]) {
        *slot = Stage {
            layer: stage.layer,
            kind: layer(stage.kind)?,
            program: stage.program,
        };
    }
    Ok(count)
}

/// The engine's kind number as the mechanism it names.
pub fn layer(kind: u8) -> Result<Layer> {
    Ok(match kind {
        0 => Layer::Embed,
        1 => Layer::Ple,
        2 => Layer::Gdn,
        3 => Layer::Qsa,
        4 => Layer::Expert,
        _ => return Err(Error::Invalid),
    })
}

/// The buffer `stages` needs for a geometry: one Embed and one Expert per
/// layer, one PLE, and one recurrence (QSA or GDN) per layer.
pub fn stages_capacity(geometry: &super::weights::Geometry) -> usize {
    (geometry.layers as usize)
        .saturating_mul(2)
        .saturating_add(2)
}
