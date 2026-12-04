// SPDX-License-Identifier: MIT
//! Per-slot row data on the existing native round and Memory Commit path.
use super::*;

#[derive(Clone, Copy)]
pub(in crate::flash::runtime) struct Group {
    pub work: Work,
    pub bank: usize,
    pub first: u32,
    pub rows: u32,
    pub known: bool,
    pub answer: Option<u32>,
    pub reset: bool,
}
#[derive(Clone, Copy)]
pub(in crate::flash::runtime) struct NativeBatch {
    pub(in crate::flash::runtime) groups: [Option<Group>; MAX_REQUESTS],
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
