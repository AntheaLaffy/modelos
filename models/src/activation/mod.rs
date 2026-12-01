// SPDX-License-Identifier: MIT
//! Shared native and graph model registration.

mod implementation;
pub(crate) mod preparation;

pub use implementation::{Models, FACTORY, MAX_CACHE_CHUNKS, MAX_CACHE_SLOTS};

pub(crate) use implementation::FlashContext;
