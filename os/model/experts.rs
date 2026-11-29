// SPDX-License-Identifier: MIT
//! The C6 expert seam: placement per layer, source leases, the dependency a
//! worker publishes, the observed counters and the requirement C7 charges.
//!
//! Nothing here selects a strategy, allocates a slot, posts a copy or
//! executes work. `join` resolves the policy table into an `ExpertPlan`;
//! `memory::tier` owns pool slots; `resources::Op` carries `Producer` and
//! `Release`. This module is the value seam between them.
pub use super::join::{
    Backing, Counters, ExpertCompletion, ExpertPlan, ExpertRequirements, ReadyDependency, Region,
    RegionRole, SourceLeases, MAX_EXPERTS,
};
