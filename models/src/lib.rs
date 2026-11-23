// SPDX-License-Identifier: MIT
//! Model semantics and Program builders over the OS Image, Memory and GPU ports.
//! The executable supplies activation::FACTORY to the architecture-free OS entry.
#![no_std]
pub mod flash;
pub mod qwen3;
pub mod qwen3_5;
pub mod verify;

/// Image-selected resource and argument ports for the shared activation owner.
pub mod activation;
