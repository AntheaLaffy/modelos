// SPDX-License-Identifier: MIT
//! OS-owned architecture interfaces. Models implement these ports; engine
//! scheduling and Image resource owners depend only on this contract.
pub mod runtime;
/// Image-owned initialization and executable-supplied model factory.
pub mod activation;

/// The architecture adapter presented by an Image's typed factory.
pub use activation::{BindFailure, Cache, CachePart, ExecutionLayout, Factory, Model, StateLayout};
#[cfg(feature = "kernel")]
pub use crate::image::activation::graph_body::WeightReader;
/// Retained runtime borrowing and exact Step/round publication.
pub use runtime::{Binding, CheckpointLayout, DrainedStep, ProgramInfo, Round, RoundSchema, Runtime, StateCopy};
