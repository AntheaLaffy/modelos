// SPDX-License-Identifier: MIT
//! Per-slot row data on the existing native round and Memory Commit path.
use super::*;

#[derive(Clone, Copy)]
pub(in crate::flash::runtime) struct NativeBatch<'a> {
    pub(in crate::flash::runtime) groups: [super::BankGroup<'a>; MAX_REQUESTS],
    pub(in crate::flash::runtime) count: usize,
    pub(in crate::flash::runtime) rows: u32,
    pub(in crate::flash::runtime) tokens: [u32; MAX_WINDOW],
    pub(in crate::flash::runtime) positions: [u32; MAX_WINDOW],
    pub(in crate::flash::runtime) previous: [[i32; 2]; MAX_WINDOW],
    pub(in crate::flash::runtime) drafts: u32,
    pub(in crate::flash::runtime) lookup: Option<usize>,
}

#[cfg(test)]
#[path = "native_batch_tests.rs"]
pub(in crate::flash::runtime) mod tests;
