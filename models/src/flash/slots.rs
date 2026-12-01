// SPDX-License-Identifier: MIT
//! Slot views and charged host scratch derived from one immutable Image.
use super::live::Live;
use modelos_core::{Error, Result};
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
pub(super) fn bank<'a>(
    data: &'a [u8],
    l: &Live,
    slot: u32,
) -> Result<modelos_core::memory::Bank<'a>> {
    modelos_core::memory::Bank::new(
        data.get(
            l.slots.rows as usize
                ..data
                    .len()
                    .checked_sub(l.extension_bytes()?)
                    .ok_or(Error::Invalid)?,
        )
        .ok_or(Error::Invalid)?,
        l.slots.count,
        slot,
    )
    .map_err(|_| Error::Invalid)
}
