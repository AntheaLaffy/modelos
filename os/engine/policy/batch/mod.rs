// SPDX-License-Identifier: MIT
//! Overlap and unified row policy.
//!
//! The public surface is the C4 planning contract. Storage, validation and
//! capacity accounting remain private to the component.

mod implementation;

pub use implementation::{
    prepare_known, seal, BatchIntent, InFlightFact, PassAllocation, PassDemand, PassLimit,
    PendingStep, PlanEntry, Planner, PlannerEpoch, ReadyPhase, ReadyRequest, ReadySnapshot,
    RequestKey, SealedBatch, SpecCosts, TokenBudget,
};
