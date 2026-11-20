// SPDX-License-Identifier: MIT
//! Versioned model state. No device access, allocation or transport.
//! The runtime assembles this module once; GPU transfers consume its interface.
pub mod abi;
mod banks;
mod checked;
mod commit;
pub use banks::{Bank, BankRange, BankError};
pub(crate) use checked::{add, mul};
pub use abi::{Region, SchemaWorkspace};
pub use commit::{commit_batch, copy_version, initialize, Commit, Version};
#[cfg(test)]
#[path = "tests/commit.rs"]
mod tests;

/// Actual private KV reservations and canonical fenced append progress.
pub mod kv;

/// Checked state copy plans over original Mapping owners; no device polling loop.
pub mod transfer;
