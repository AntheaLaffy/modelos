// SPDX-License-Identifier: MIT
//! Qwen3 architecture facts and composition over the selected Image.
mod binding;
pub use binding::{validate, Layer, Model};
pub mod native;

pub(crate) mod program;

/// Owner-retained Qwen input, compiler and readback ports for the common Step engine.
pub mod execution;

pub mod arch;
/// One transformer Op order over admitted original kernel factories.
pub(crate) mod forward;
mod vocabulary;

/// Exact private KV snapshot projection; transfers remain Engine-owned.
pub mod checkpoint;
