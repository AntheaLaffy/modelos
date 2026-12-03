// SPDX-License-Identifier: MIT
//! Slot views and charged host scratch derived from one immutable Image.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slots {
    pub count: u32,
    pub ranges: u32,
    pub port_va: u64,
    pub port_bytes: u64,
    pub rows: u32,
    pub(super) flags: u32,
}
