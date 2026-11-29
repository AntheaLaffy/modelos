// SPDX-License-Identifier: MIT
//! OS-owned architecture interfaces. Models implement these ports; engine
//! scheduling and Image resource owners depend only on this contract.
/// Image-owned initialization and executable-supplied model factory.
pub mod activation;
/// The C6 expert seam: placement, source leases and C7's requirement value.
pub mod experts;
/// A model's architecture as data, and the one composer (design.md §5).
pub mod graph;
pub mod join;
mod preparation;
pub mod program;
pub mod runtime;

/// The architecture adapter presented by an Image's typed factory.
pub use activation::{
    BindFailure, Cache, CacheChunk, CachePart, ExecutionLayout, Factory, Model, PreparationLayout,
    PreparationRegion, PreparationSlotLayout, StateLayout, MAX_CACHE_CHUNKS, PREPARATION_SLOTS,
};
pub use preparation::{
    PreparationAlias, PreparationBinding, PreparationHandoff, PreparationSlot,
    PreparationSlotParts, PreparationTemplate, ProgramBindingIdentity,
};
/// Retained runtime borrowing and exact Step/round publication.
pub use runtime::{
    Binding, CheckpointLayout, DrainedStep, HistoryWrites, ModelGraphBinding, ProgramInfo, Round,
    RoundSchema, RoundStage, RoundStep, Runtime, StateContract, StateCopy,
};
