// SPDX-License-Identifier: MIT
//! Static archive boundary for the sole OS crate. No second object table,
//! owner loop, model adapter or device implementation is compiled here.
#![no_std]
pub use modelos_core::*;
