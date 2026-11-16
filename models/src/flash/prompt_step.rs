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

/// The stages one prompt pass places, from the Image's own geometry.
///
/// Layer 0 carries the embedding and the PLE block before its own
/// recurrence; every `attention_interval`-th layer, by the builders' own
/// `layer % interval == interval - 1`, is the full-attention one; every
/// layer's Expert walk follows the recurrence that wrote its routing. Ordinals are
/// the Image's program table, so a planner needs nothing else to name each
/// stage's program. The caller passes the buffer, as the rest of the model
/// crate does: no allocation here.
pub fn stages(geometry: &super::weights::Geometry, prefix: u64, out: &mut [Stage]) -> Result<usize, i32> {
    if geometry.layers == 0 || geometry.attention_interval == 0 || prefix == 0 {
        return Err(-22);
    }
    let mut program = prefix;
    let mut at = 0;
    let mut push = |layer: u32, kind: Layer, program: &mut u64| -> Result<(), i32> {
        if at == out.len() {
            return Err(-28);
        }
        out[at] = Stage { layer, kind, program: *program };
        at += 1;
        *program = program.checked_add(1).ok_or(-28)?;
        Ok(())
    };
    // The builders' own convention (`flash::qsa`, `flash::gdn`): a layer is
    // the full-attention one when `layer % interval == interval - 1`, and the
    // Image numbers its layers from zero.
    for layer in 0..geometry.layers {
        if layer == 0 {
            push(layer, Layer::Embed, &mut program)?;
            push(layer, Layer::Ple, &mut program)?;
        }
        if layer % geometry.attention_interval == geometry.attention_interval - 1 {
            push(layer, Layer::Qsa, &mut program)?;
        } else {
            push(layer, Layer::Gdn, &mut program)?;
        }
        push(layer, Layer::Expert, &mut program)?;
    }
    Ok(at)
}

/// The buffer `stages` needs for a geometry: one Embed and one Expert per
/// layer, one PLE, and one recurrence (QSA or GDN) per layer.
pub fn stages_capacity(geometry: &super::weights::Geometry) -> usize {
    (geometry.layers as usize).saturating_mul(3).saturating_add(1)
}
