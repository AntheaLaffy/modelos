// SPDX-License-Identifier: MIT
//! Resource admission and activation lifecycle.
//!
//! This module exports the C7 value contract. The activation owner and its
//! preparation/retention machinery remain private implementation leaves.

use super::{body, code, retirement};

mod owner;
mod plan;
mod prepare;

pub use owner::Resources;
pub(crate) use owner::{mapping_progress, Growth, KvLayout, ReservedState};
pub use plan::{
    resource_plan, ActivationProgress, AdmissionReservation, BudgetTable, Dependencies,
    ExpertCapacity, ReadyFacts, RequirementIdentity, Requirements, ResourceGrant, ResourcePlan,
    ResourcePlanIdentity, RoomFacts,
};
