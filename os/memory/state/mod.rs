// SPDX-License-Identifier: MIT
//! Versioned model state. No device access, allocation or transport.
//! The runtime assembles this module once; GPU transfers consume its interface.
pub mod abi;
mod banks;
mod checkpoint;
mod commit;
pub use banks::{Bank, BankRange};
pub(crate) use checkpoint::{add, mul};
pub use checkpoint::{
    gdn_layer, mos_checkpoint_initial_maps_bind, mos_checkpoint_map_plan, mos_checkpoint_maps_bind,
    mos_checkpoint_q8_plan, mos_checkpoint_running_plan, mos_checkpoint_schema_bind,
    mos_checkpoint_schema_info, mos_checkpoint_schema_plan, mos_checkpoint_schema_workspace,
    mos_checkpoint_state_plan, ple_history, qsa_layer, running_bytes, running_extents, Layout, LiveMap, Qsa,
    QsaSchema, Region, SchemaInfo, SchemaWorkspace, Shape, Q8,
};
pub use commit::{commit_batch, copy_version, initialize, Commit, Version};
#[cfg(test)]
#[path = "tests/commit.rs"]
mod tests;

/// Safe sizing view over the one canonical schema decoder. This describes
/// bytes and ranges only; it neither copies state nor proves a Commit fence.
pub fn schema_workspace(raw: &[u8], prefix: u64, tokens: u64) -> Result<SchemaWorkspace, i32> {
    let mut out = SchemaWorkspace::default();
    let rc = unsafe {
        mos_checkpoint_schema_workspace(raw.as_ptr(), raw.len() as u64, prefix, tokens, &mut out)
    };
    if rc == 0 {
        Ok(out)
    } else {
        Err(rc)
    }
}

/// Actual private KV reservations and canonical fenced append progress.
pub mod kv;
