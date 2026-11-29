// SPDX-License-Identifier: MIT
//! A model's architecture as data, and the one composer that turns it into
//! launches (design.md §5 "Per-model code", quotes 171 and 399).
//!
//! An Image carries its graph: the facts its sizes are made of (hidden width,
//! layer count, ...), the intermediate buffers a round uses, and the stages a
//! layer runs, each naming an operation from a kernel vocabulary and the
//! operands it reads and writes. The OS knows no model: `compose` walks the
//! stages for every layer they apply to, resolves each operand to an address,
//! and asks the vocabulary to emit the operation's launches into one sink.
//! Shapes declare the geometry for each pass over registered operations.

mod compose;
mod schema;

pub use compose::{
    append_recorded_region, compose, compose_at, compose_pass, compose_recorded_pass,
    visit_declared_ports, Places, Resolved, Vocabulary,
};
pub use schema::{
    BufferSpec, Graph, Header, Operand, PassShape, ShapeClass, ShapeClassId, StageSpec,
    TemplateKey, Term, Writer, MAGIC, MAX_BUFFERS, OPERANDS,
};

#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;
