// SPDX-License-Identifier: MIT
//! Link the actual Rust directory implementation into host C ABI fixtures.
#[path = "../mod.rs"]
mod image;

#[path = "../../mem/identity.rs"]
mod memory;

#[path = "../../../models/mod.rs"]
mod models;
