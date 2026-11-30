// SPDX-License-Identifier: MIT
//! Walk the architecture graph over an Instance's bound operands.

use super::schema::{Graph, Operand, MAX_BUFFERS, OPERANDS};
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

/// What `compose` asks of the Instance: where a weight role of a layer, a
/// state group and a layer's Live role are.
pub trait Places {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)>;
    fn state(&self, group: u32) -> Result<(u64, u64)>;
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)>;
}

/// Resolve each selected stage in layer order and emit its operands.
/// The arena must use the graph's layout for the same number of rows.
/// Returns the number of emitted stage instances.
#[allow(clippy::too_many_arguments)]
pub fn compose<E>(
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
    let mut selected = 0;
    for layer in layers {
        for i in 0..graph.stages() {
            let s = graph.stage(i).map_err(&graph_error)?;
            if !s.applies(layer) || (segments >> s.segment) & 1 == 0 {
                continue;
            }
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
            selected += 1;
        }
    }
    Ok(selected)
}
