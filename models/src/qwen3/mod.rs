// SPDX-License-Identifier: MIT
//! Qwen3 architecture facts and composition over the selected Image.
pub(crate) mod binding;
pub use binding::Layer;
pub mod native;

pub(crate) mod program;

/// Owner-retained Qwen input, compiler and readback ports for the common Step engine.
pub mod execution;
