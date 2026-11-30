// SPDX-License-Identifier: MIT
//! Resolve graph operands directly into the Program recorder.
use super::Sequence;
use crate::{
    gpu,
    model::graph::{compose, Graph, Places, Resolved},
    Error,
};

/// Append ordered stages to one Program using the supplied operand bindings.
/// The caller can append other regions and encode their dependencies before
/// sealing the Program.
/// A resolution or emission error prevents the Sequence from being sealed.
#[allow(clippy::too_many_arguments)]
pub fn compose_program<'a>(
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
        compose(
            graph,
            places,
            layers,
            segments,
            rows,
            arena,
            |error| match error {
                Error::Capacity => gpu::Error::Bounds,
                _ => gpu::Error::Invalid,
            },
            |op, layer, rows, operands| emit(sequence, op, layer, rows, operands),
        )
    })
}
