// SPDX-License-Identifier: MIT
//! Overlap and unified row policy.
//!
//! The public surface is the C4 planning contract. Storage, validation and
//! capacity accounting remain private to the component.

mod implementation;

pub use implementation::{
    prepare_known, seal_inputs, BatchIntent, InFlightFact, PassAllocation, PassDemand, PassLimit,
    PendingStep, PlanEntry, Planner, PlannerEpoch, ReadyPhase, ReadyRequest, ReadySnapshot,
    SealedBatch, SpecCosts, TokenBudget,
};

// Removed with the C7 caller recorded in design-1129/ask-q27-to-refactor2.md.
pub use implementation::{legacy_step, LegacyStepIntent};
