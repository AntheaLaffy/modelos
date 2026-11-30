// SPDX-License-Identifier: MIT
//! Shared native and graph model registration.

mod implementation;

pub use implementation::{
    Arguments, Metadata, Models, Qwen, FACTORY, MAX_CACHE_CHUNKS, MAX_CACHE_SLOTS,
};

#[cfg(test)]
pub(crate) use implementation::FlashContext;
