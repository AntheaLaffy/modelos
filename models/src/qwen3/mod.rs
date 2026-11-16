// SPDX-License-Identifier: MIT
//! Qwen3 architecture facts and composition over the selected Image.
mod binding;
pub use binding::{validate, Model, Layer};
pub mod native;

pub mod program;

/// Owner-retained Qwen input, compiler and readback ports for the common Step engine.
pub mod execution;

/// One transformer Op order over admitted original kernel factories.
pub mod forward;

/// Exact private KV snapshot projection; transfers remain Engine-owned.
pub mod checkpoint;
