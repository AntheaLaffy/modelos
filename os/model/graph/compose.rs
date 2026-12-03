// SPDX-License-Identifier: MIT
//! Walk the architecture graph over an Instance's bound operands.

use super::schema::{Graph, Operand, StageSpec, MAX_BUFFERS, OPERANDS};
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

/// What `compose` asks of the Instance: where a layer's Live role is, and
/// optionally a weight role of a layer or a state group.
pub trait Places {
    fn weight(&self, _layer: u32, _role: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _group: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)>;
}

impl<P: Places + ?Sized> Places for &P {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        (**self).weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        (**self).state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        (**self).live(layer, role)
    }
}

/// Resolve each selected stage in layer order and emit its operands.
/// The arena must use the graph's layout for the same number of rows.
/// Returns the number of emitted stage instances.
#[allow(clippy::too_many_arguments)]
pub fn compose<E>(
    graph: &Graph<'_>,
    places: &(impl Places + ?Sized),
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
        .visit_layout(rows, |index, span| {
            buffers[index] = (arena + span.start, span.end - span.start);
        })
        .map_err(&graph_error)?;
    let mut resolved = [Resolved::default(); OPERANDS];
    visit(graph, layers, segments, &graph_error, |op, layer, s| {
        let resolved = &mut resolved[..s.count as usize];
        for (r, o) in resolved.iter_mut().zip(&s.operands) {
            let (value, bytes) = match o.kind {
                Operand::BUFFER => buffers[o.index as usize],
                Operand::WEIGHT => places.weight(layer, o.index).map_err(&graph_error)?,
                Operand::STATE => places.state(o.index).map_err(&graph_error)?,
                Operand::LIVE => places.live(layer, o.index).map_err(&graph_error)?,
                Operand::CONSTANT => (u64::from(o.index), 0),
                _ => (u64::from(graph.fact_value(o.index)), 0),
            };
            *r = Resolved {
                kind: o.kind,
                value,
                bytes,
            };
        }
        emit(op, layer, rows, resolved)
    })
}

/// Visit the selected operations in their declared layer and segment order.
pub fn visit<E>(
    graph: &Graph<'_>,
    layers: core::ops::Range<u32>,
    segments: u32,
    graph_error: impl Fn(Error) -> E,
    mut emit: impl FnMut(&str, u32, &StageSpec) -> core::result::Result<(), E>,
) -> core::result::Result<usize, E> {
    let mut selected = 0;
    for layer in layers {
        for stage in graph.stage_records() {
            if stage.applies(layer) && (segments >> stage.segment) & 1 != 0 {
                emit(graph.name(stage.op).map_err(&graph_error)?, layer, &stage)?;
                selected += 1;
            }
        }
    }
    Ok(selected)
}

/// A fragment's actual Instance bindings. Architecture order and selection
/// come from the Image's program recipe, independently of these addresses.
pub struct Fragment<'a, P, C> {
    pub graph: Option<Graph<'a>>,
    pub places: P,
    pub context: C,
    pub rows: u32,
    pub arena: u64,
}

/// Compose an ordered Image recipe. Each record names a bound fragment,
/// selects its inclusive layer interval and carries its segment bit mask.
/// The binding index enumerates repeated inputs (for example draft batches);
/// None ends that record. A binding without a graph is a vocabulary operation.
pub fn compose_program<'a, E, P: Places, C>(
    recipe: &Graph<'_>,
    graph_error: impl Fn(Error) -> E,
    mut bind: impl FnMut(&str, u32, usize) -> core::result::Result<Option<Fragment<'a, P, C>>, E>,
    mut emit: impl FnMut(&C, &str, u32, u32, &[Resolved]) -> core::result::Result<(), E>,
) -> core::result::Result<(), E> {
    for stage in recipe.stage_records() {
        let op = recipe.name(stage.op).map_err(&graph_error)?;
        let mut index = 0;
        while let Some(fragment) = bind(op, stage.first, index)? {
            if let Some(graph) = fragment.graph {
                compose(&graph, &fragment.places, stage.first..stage.last + 1,
                    stage.segment, fragment.rows, fragment.arena, &graph_error,
                    |op, layer, rows, operands| emit(&fragment.context, op, layer, rows, operands))?;
            } else {
                emit(&fragment.context, op, stage.first, fragment.rows, &[])?;
            }
            index += 1;
        }
    }
    Ok(())
}
