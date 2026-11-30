// SPDX-License-Identifier: MIT
//! Versioned model state. No device access, allocation or transport.
//! The runtime assembles this module once; GPU transfers consume its interface.
pub mod abi;
mod banks;
mod checked;
mod commit;
pub mod layout;
pub mod prefix;
mod writes;

pub use abi::{Region, SchemaWorkspace, Version};
pub use banks::{Bank, BankError, BankRange};
pub use commit::{commit_batch, copy_version, initialize, Commit};
pub use kv::KvDemand;
pub use writes::{
    abort, commit, AbortState, CommittedInput, CommittedInputOrigin, CommittedInputs,
    CommittedState, KeptRows, RecoverySource, StateRecovery, StepWrites, WriteIntent, WriteKind,
};
#[cfg(test)]
#[path = "tests/commit.rs"]
mod tests;

/// Actual private KV reservations and canonical fenced append progress.
pub mod kv;

/// Checked state copy plans over original Mapping owners; no device polling loop.
pub mod transfer;
