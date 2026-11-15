// SPDX-License-Identifier: MIT
//! Qwen3 architecture facts and composition over the selected Image.
mod binding;
pub use binding::{validate, Model, Layer};
pub mod native;

pub mod program;
