// SPDX-License-Identifier: MIT
//! The ONE Blackwell PRAMIN window mechanism, shared by bootstrap byte stores
//! and post-boot MMU table access. Caller serializes the actual BAR selector.
use super::{Error, Result};
use crate::platform::mmio::Registers;
use core::sync::atomic::{fence, Ordering};
const SELECT: u64 = 0x10fd40;
const WINDOW: u64 = 0x700000;
fn extent(capacity: u64, address: u64, bytes: usize) -> Result<()> {
    if capacity == 0
        || capacity > 1 << 48
        || bytes > 4096
        || address
            .checked_add(bytes as u64)
            .is_none_or(|end| end > capacity)
    {
        return Err(Error::Bounds);
    }
    Ok(())
}
fn selected<R: Registers, T>(r: &mut R, run: impl FnOnce(&mut R) -> Result<T>) -> Result<T> {
    let saved = r.read32(SELECT)?;
    let result = run(r);
    // Even a failed transfer tries to restore the owner's selector. Any error
    // still propagates as unknown ownership; no success/fence is fabricated.
    let restore = (|| {
        r.write32(SELECT, saved)?;
        if r.read32(SELECT)? == saved {
            Ok(())
        } else {
            Err(Error::Invalid)
        }
    })();
    match (result, restore) {
        (Ok(v), Ok(())) => Ok(v),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}
fn select<R: Registers>(r: &mut R, at: u64) -> Result<()> {
    let value = (at >> 16) as u32;
    r.write32(SELECT, value)?;
    if r.read32(SELECT)? != value {
        return Err(Error::Invalid);
    }
    Ok(())
}
pub(crate) fn read<R: Registers>(
    r: &mut R,
    capacity: u64,
    address: u64,
    out: &mut [u8],
) -> Result<()> {
    extent(capacity, address, out.len())?;
    selected(r, |r| {
        let mut i = 0;
        while i < out.len() {
            let at = address + i as u64;
            if i == 0 || at & 65535 == 0 {
                select(r, at)?;
            }
            let lane = (at & 3) as usize;
            let n = (4 - lane).min(out.len() - i);
            let word = r.read32(WINDOW + (at & 65535 & !3))?.to_le_bytes();
            out[i..i + n].copy_from_slice(&word[lane..lane + n]);
            i += n;
        }
        Ok(())
    })
}
pub(crate) fn write<R: Registers>(
    r: &mut R,
    capacity: u64,
    address: u64,
    bytes: &[u8],
) -> Result<()> {
    extent(capacity, address, bytes.len())?;
    selected(r, |r| {
        let mut i = 0;
        while i < bytes.len() {
            let at = address + i as u64;
            if i == 0 || at & 65535 == 0 {
                select(r, at)?;
            }
            let lane = (at & 3) as usize;
            let n = (4 - lane).min(bytes.len() - i);
            let register = WINDOW + (at & 65535 & !3);
            let mut word = if n == 4 {
                [0; 4]
            } else {
                r.read32(register)?.to_le_bytes()
            };
            word[lane..lane + n].copy_from_slice(&bytes[i..i + n]);
            r.write32(register, u32::from_le_bytes(word))?;
            i += n;
        }
        fence(Ordering::SeqCst);
        r.read32(WINDOW)?;
        Ok(()) // PRAMIN itself drains writes before restoring selector.
    })
}
