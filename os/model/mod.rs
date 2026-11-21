// SPDX-License-Identifier: MIT
//! OS-owned architecture interfaces. Models implement these ports; engine
//! scheduling and Image resource owners depend only on this contract.
pub mod runtime;
/// Image-owned initialization and executable-supplied model factory.
pub mod activation;

/// The architecture adapter presented by an Image's typed factory.
pub use activation::{BindFailure, Cache, CacheChunk, CachePart, MAX_CACHE_CHUNKS, ExecutionLayout, Factory, Model, StateLayout};
/// Retained runtime borrowing and exact Step/round publication.
pub use runtime::{Binding, CheckpointLayout, DrainedStep, ProgramInfo, Round, RoundSchema, Runtime, StateCopy};
