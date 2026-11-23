// SPDX-License-Identifier: MIT
//! Slot views and charged host scratch derived from one immutable Image.
use super::live::Live;
use core::mem::size_of;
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
pub(super) fn validate(data: &[u8], l: &Live) -> Result<()> {
    let s = l.slots;
    let count = u64::from(s.count);
    let ranges = u64::from(s.ranges);
    let words = count.checked_add(1).ok_or(Error::Invalid)?;
    let bytes = ranges
        .checked_mul(words)
        .and_then(|n| n.checked_mul(8))
        .ok_or(Error::Invalid)?;
    if count == 0
        || s.flags != 0
        || s.rows as usize != size_of::<Live>()
        || (s.rows as u64)
            .checked_add(bytes)
            .and_then(|n| n.checked_add(l.extension_bytes().ok()? as u64))
            != Some(data.len() as u64)
        || (ranges == 0 && (count != 1 || s.port_bytes != 0))
        || (s.port_bytes == 0 && s.port_va != 0)
        || (s.port_bytes != 0 && s.port_bytes < count.checked_mul(8).ok_or(Error::Invalid)?)
    {
        return Err(Error::Invalid);
    }
    if s.port_bytes != 0
        && (s.port_va == 0
            || s.port_va & 3 != 0
            || s.port_va >= 1 << 47
            || s.port_bytes > (1 << 47) - s.port_va)
    {
        return Err(Error::Invalid);
    }
    let bank = bank(data, l, 0)?;
    for slot in 0..s.count {
        let selected = bank.select(slot).map_err(|_| Error::Invalid)?;
        for row in 0..selected.ranges() {
            let range = selected.range(row).map_err(|_| Error::Invalid)?;
            if range.bytes & 4095 != 0
                || range.selected & 4095 != 0
                || range.selected >= 1 << 47
                || range.bytes > (1 << 47) - range.selected
            {
                return Err(Error::Invalid);
            }
        }
    }
    Ok(())
}
pub(super) fn bank<'a>(
    data: &'a [u8],
    l: &Live,
    slot: u32,
) -> Result<modelos_core::memory::Bank<'a>> {
    bank_for(data, l, slot)
}
fn bank_for<'a>(data: &'a [u8], l: &Live, slot: u32) -> Result<modelos_core::memory::Bank<'a>> {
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
