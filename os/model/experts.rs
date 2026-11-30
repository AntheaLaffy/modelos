// SPDX-License-Identifier: MIT
//! The C6 expert seam: the dependency a worker publishes and the requirement
//! C7 charges.
//!
//! Nothing here selects a strategy, allocates a slot, posts a copy or
//! executes work. `memory::tier` owns pool slots; `resources::Op` carries
//! `Producer` and `Release`. This module is the value seam between them.
pub use super::join::{Backing, ExpertRequirements, ReadyDependency, Region, RegionRole};
