// SPDX-License-Identifier: MIT
//! Overlap and unified row policy.
//!
//! The public surface is the C4 planning contract. Storage, validation and
//! capacity accounting remain private to the component.

mod implementation;

pub use implementation::{
    BatchIntent, PassDemand, PassLimit, PlanEntry, Planner,
    ReadyRequest, ReadySnapshot, RequestKey, RowPolicy, TokenBudget,
};
