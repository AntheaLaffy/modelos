// SPDX-License-Identifier: MIT
//! Versioned model state. No device access, allocation or transport.
//! The runtime assembles this module once; GPU transfers consume its interface.
pub mod abi;
mod checkpoint;
mod commit;
mod banks;
pub use banks::{Bank,mos_checkpoint_bank_validate,mos_checkpoint_bank_project};
pub use checkpoint::{Qsa, Shape, Region, Q8, Layout, SchemaInfo, SchemaWorkspace, LiveMap,
    mos_checkpoint_running_plan, mos_checkpoint_q8_plan, mos_checkpoint_state_plan,
    mos_checkpoint_schema_info, mos_checkpoint_schema_bind, mos_checkpoint_schema_workspace,
    mos_checkpoint_schema_plan, mos_checkpoint_map_plan, mos_checkpoint_maps_bind, mos_checkpoint_initial_maps_bind};
pub use commit::{Version, Commit, mos_commit_initialize, mos_commit_clone, mos_commit_batch};
pub(crate) use checkpoint::{add, extent, mul, overlap, storage};
#[cfg(test)]
#[path="tests/commit.rs"]
mod tests;
