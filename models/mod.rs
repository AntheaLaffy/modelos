// SPDX-License-Identifier: MIT
//! Architecture adapters consume the public Image interface.
pub mod qwen3;
pub mod flash;

/// Model dispatch at the shared Instance/Step boundary.
pub mod runtime;

/// Image-selected resource and argument ports for the shared activation owner.
pub mod activation;
