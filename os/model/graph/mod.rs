// SPDX-License-Identifier: MIT
//! A model's architecture as data, and the one composer that turns it into
//! launches (design.md §5 "Per-model code", quotes 171 and 399).
//!
//! An Image carries its graph: the facts its sizes are made of (hidden width,
//! layer count, ...), the intermediate buffers a round uses, and the stages a
//! layer runs, each naming an operation from a kernel vocabulary and the
//! operands it reads and writes. The OS knows no model: `compose` walks the
//! stages for every layer they apply to, resolves each operand to an address,
//! and passes the resolved operands to the operation emitter.
//! Lowerers that already retain native operands share the same walker through visit.
//! Shapes declare the geometry for each pass over registered operations.

mod compose;
mod schema;

pub use compose::{compose, compose_program, visit, Fragment, Places, Resolved};
pub use schema::{
    place, BufferSpec, Graph, Operand, PassShape, ShapeClass, ShapeClassId, StageSpec,
    TemplateKey, Term, Writer, MAX_BUFFERS, OPERANDS,
};

#[cfg(test)]
mod tests;
