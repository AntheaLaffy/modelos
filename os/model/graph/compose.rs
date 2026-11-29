// SPDX-License-Identifier: MIT
//! Walk the architecture graph over an Instance's bound operands.

use super::schema::{Graph, Operand, ShapeClassId, MAX_BUFFERS, OPERANDS};
use crate::{Error, Result};

/// An operand as the composer resolved it for one layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    pub kind: u32,
    /// A buffer's, weight's, state's or port's device address; a fact's value.
    pub value: u64,
    /// Its bytes (0 for a fact).
    pub bytes: u64,
}

/// The kernel vocabulary a graph's stages name. A model registers its
/// operations here once; the composer stays the same for every model.
pub trait Vocabulary {
    /// Emit operation `op`'s launches for `layer` and a round of `rows`,
    /// into the round the vocabulary is recording; the launches' form is the
    /// vocabulary's own.
    fn emit(&self, op: &str, layer: u32, rows: u32, operands: &[Resolved]) -> Result<()>;
}

/// What `compose` asks of the Instance: where a weight role of a layer, a
/// state group and a layer's Live role are.
pub trait Places {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)>;
    fn state(&self, group: u32) -> Result<(u64, u64)>;
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)>;
}

/// Compose one round: for each layer in `layers` (a whole pass, or the layers
/// one Step runs), each stage that applies to
/// it, in the graph's order, resolved against the arena at `arena` (laid out
/// by `layout` for the same `rows`) and `places`, emitted through
/// `vocabulary`. Only stages whose segment has its bit set in `segments` run.
/// Stages with `every` 0 run once at their layer. Returns how
/// many stage instances were emitted.
pub fn compose(
    graph: &Graph<'_>,
    vocabulary: &dyn Vocabulary,
    places: &dyn Places,
    layers: core::ops::Range<u32>,
    segments: u32,
    rows: u32,
    arena: u64,
) -> Result<usize> {
    if rows == 0 || layers.is_empty() {
        return Err(Error::Invalid);
    }
    let mut offsets = [0u64; MAX_BUFFERS];
    graph.layout(rows, &mut offsets)?;
    let mut emitted = 0usize;
    for layer in layers {
        for i in 0..graph.stages() {
            let s = graph.stage(i)?;
            if !s.applies(layer) || (segments >> s.segment) & 1 == 0 {
                continue;
            }
            let mut resolved = [Resolved::default(); OPERANDS];
            for (r, o) in resolved.iter_mut().zip(&s.operands[..s.count as usize]) {
                let (value, bytes) = match o.kind {
                    Operand::BUFFER => (
                        arena
                            .checked_add(offsets[o.index as usize])
                            .ok_or(Error::Capacity)?,
                        graph.buffer_bytes(o.index, rows)?,
                    ),
                    Operand::WEIGHT => places.weight(layer, o.index)?,
                    Operand::STATE => places.state(o.index)?,
                    Operand::LIVE => places.live(layer, o.index)?,
                    Operand::CONSTANT => (u64::from(o.index), 0),
                    _ => (u64::from(graph.fact(o.index)?), 0),
                };
                *r = Resolved {
                    kind: o.kind,
                    value,
                    bytes,
                };
            }
            vocabulary.emit(
                graph.name(s.op)?,
                layer,
                rows,
                &resolved[..s.count as usize],
            )?;
            emitted += 1;
        }
    }
    Ok(emitted)
}

/// Compose the fixed geometry of a predeclared shape pass. The caller
/// supplies its original vocabulary, operand bindings and layer range.
pub fn compose_pass(
    graph: &Graph<'_>,
    class: ShapeClassId,
    pass: u16,
    vocabulary: &dyn Vocabulary,
    places: &dyn Places,
    layers: core::ops::Range<u32>,
    arena: u64,
) -> Result<usize> {
    let shape = graph.shape_class(class)?;
    let pass = shape
        .passes
        .iter()
        .find(|shape_pass| shape_pass.id == pass)
        .ok_or(Error::Invalid)?;
    compose(
        graph,
        vocabulary,
        places,
        layers,
        pass.segments,
        pass.rows,
        arena,
    )
}
