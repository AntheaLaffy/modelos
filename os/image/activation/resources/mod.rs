// SPDX-License-Identifier: MIT
//! Resource admission and activation lifecycle.
//!
//! This module exports the C7 value contract. The activation owner and its
//! preparation/retention machinery remain private implementation leaves.

use super::{body, code, retirement};

mod experts;
mod owner;
mod plan;
mod prepare;

pub(crate) use owner::{mapping_progress, Growth, ReservedState, Resources};
pub use plan::{resource_plan, BudgetTable, Requirements, ResourcePlan};
pub use prepare::TemplateSources;
