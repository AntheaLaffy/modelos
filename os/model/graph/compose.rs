// SPDX-License-Identifier: MIT
//! Walk the architecture graph over an Instance's bound operands.

use super::schema::{Graph, Operand, PassShape, ShapeClassId, StageSpec, MAX_BUFFERS, OPERANDS};
use crate::{
    gpu::{self, program::Sequence},
    Error, Result,
};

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
    walk(
        graph,
        places,
        layers,
        segments,
        rows,
        arena,
        core::convert::identity,
        |op, layer, rows, operands| vocabulary.emit(op, layer, rows, operands),
    )
}

fn walk<E>(
    graph: &Graph<'_>,
    places: &dyn Places,
    layers: core::ops::Range<u32>,
    segments: u32,
    rows: u32,
    arena: u64,
    graph_error: impl Fn(Error) -> E,
    mut emit: impl FnMut(&str, u32, u32, &[Resolved]) -> core::result::Result<(), E>,
) -> core::result::Result<usize, E> {
    if rows == 0 || layers.is_empty() {
        return Err(graph_error(Error::Invalid));
    }
    let mut buffers = [(0, 0); MAX_BUFFERS];
    graph
        .visit_layout(rows, |index, offset, bytes| {
            buffers[index] = (offset, bytes)
        })
        .map_err(&graph_error)?;
    visit_stages(graph, layers, segments, &graph_error, |layer, s| {
        let mut resolved = [Resolved::default(); OPERANDS];
        for (r, o) in resolved.iter_mut().zip(&s.operands[..s.count as usize]) {
            let (value, bytes) = match o.kind {
                Operand::BUFFER => {
                    let (offset, bytes) = buffers[o.index as usize];
                    let address = arena
                        .checked_add(offset)
                        .filter(|start| start.checked_add(bytes).is_some())
                        .ok_or_else(|| graph_error(Error::Capacity))?;
                    (address, bytes)
                }
                Operand::WEIGHT => places.weight(layer, o.index).map_err(&graph_error)?,
                Operand::STATE => places.state(o.index).map_err(&graph_error)?,
                Operand::LIVE => places.live(layer, o.index).map_err(&graph_error)?,
                Operand::CONSTANT => (u64::from(o.index), 0),
                _ => (u64::from(graph.fact(o.index).map_err(&graph_error)?), 0),
            };
            *r = Resolved {
                kind: o.kind,
                value,
                bytes,
            };
        }
        emit(
            graph.name(s.op).map_err(&graph_error)?,
            layer,
            rows,
            &resolved[..s.count as usize],
        )?;
        Ok(())
    })
}

fn visit_stages<E>(
    graph: &Graph<'_>,
    layers: core::ops::Range<u32>,
    segments: u32,
    graph_error: impl Fn(Error) -> E,
    mut visit: impl FnMut(u32, StageSpec) -> core::result::Result<(), E>,
) -> core::result::Result<usize, E> {
    let mut selected = 0;
    for layer in layers {
        for i in 0..graph.stages() {
            let stage = graph.stage(i).map_err(&graph_error)?;
            if stage.applies(layer) && (segments >> stage.segment) & 1 != 0 {
                visit(layer, stage)?;
                selected += 1;
            }
        }
    }
    Ok(selected)
}

/// Inspect the weight, state and Live roles required by a declared pass.
/// The declaration supplies roles in graph order, including repetitions.
/// The caller supplies actual mappings and may consolidate shared roles.
pub fn visit_declared_ports(
    graph: &Graph<'_>,
    class: ShapeClassId,
    pass: u16,
    layers: core::ops::Range<u32>,
    mut port: impl FnMut(u32, Operand) -> Result<()>,
) -> Result<()> {
    let pass = declared_pass(graph, class, pass)?;
    if layers.is_empty() {
        return Err(Error::Invalid);
    }
    visit_stages(
        graph,
        layers,
        pass.segments,
        core::convert::identity,
        |layer, stage| {
            for &operand in &stage.operands[..stage.count as usize] {
                if matches!(
                    operand.kind,
                    Operand::WEIGHT | Operand::STATE | Operand::LIVE
                ) {
                    port(layer, operand)?;
                }
            }
            Ok(())
        },
    )?;
    Ok(())
}

fn declared_pass(graph: &Graph<'_>, class: ShapeClassId, pass: u16) -> Result<PassShape> {
    graph
        .shape_class(class)?
        .passes
        .iter()
        .copied()
        .find(|shape| shape.id == pass)
        .ok_or(Error::Invalid)
}

fn recording_error(error: Error) -> gpu::Error {
    match error {
        Error::Capacity => gpu::Error::Bounds,
        _ => gpu::Error::Invalid,
    }
}

/// Append ordered stages to one Program using the supplied operand bindings.
/// The caller can append other regions and encode their dependencies before
/// sealing the Program.
/// A resolution or emission error prevents the Sequence from being sealed.
#[allow(clippy::too_many_arguments)]
pub fn append_recorded_region<'a>(
    sequence: &mut Sequence<'a>,
    graph: &Graph<'_>,
    places: &dyn Places,
    layers: core::ops::Range<u32>,
    segments: u32,
    rows: u32,
    arena: u64,
    mut emit: impl FnMut(&mut Sequence<'a>, &str, u32, u32, &[Resolved]) -> gpu::Result<()>,
) -> gpu::Result<usize> {
    sequence.append(|sequence| {
        walk(
            graph,
            places,
            layers,
            segments,
            rows,
            arena,
            recording_error,
            |op, layer, rows, operands| emit(sequence, op, layer, rows, operands),
        )
    })
}
