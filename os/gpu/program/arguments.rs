// SPDX-License-Identifier: MIT
//! The original CB0 layout used to relocate a recorded kernel.
use crate::gpu::{Error, Result};
use core::num::NonZeroUsize;

/// Offsets in the original encoder's descriptor image.
#[derive(Clone, Copy)]
pub(super) struct KernelSite {
    pub(super) bank: usize,
    pub(super) bank_bytes: usize,
    pub(super) start: usize,
    pub(super) bytes: usize,
    pub(super) qmd: usize,
    pub(super) next: Option<NonZeroUsize>,
}

impl KernelSite {
    /// Validate the finished QMD and resolve its link once before retaining it.
    pub(super) fn seal(&mut self, descriptors: &[u8], base: u64, signal: u64) -> Result<()> {
        let (qmd, next) = seal_qmd(descriptors, self.qmd, base, signal)?;
        let constant0 = constant0_address(qmd);
        if constant0 != base.checked_add(self.bank as u64).ok_or(Error::Bounds)? {
            return Err(Error::Invalid);
        }
        let read_pointer = |at| {
            u64::from_le_bytes(
                descriptors[self.bank + at..self.bank + at + 8]
                    .try_into()
                    .unwrap(),
            )
        };
        let arguments = self.start..self.start + self.bytes;
        let bank = self.bank..self.bank + self.bank_bytes;
        if bank.end > self.qmd
            || bank.len() < 0x380
            || arguments.start < bank.start + 0x380
            || arguments.end > bank.end
            || read_pointer(0x110) != constant0
            || read_pointer(0x348)
                != base
                    .checked_add(arguments.start as u64)
                    .ok_or(Error::Bounds)?
            || read_pointer(0x350)
                != base
                    .checked_add(arguments.end as u64)
                    .ok_or(Error::Bounds)?
        {
            return Err(Error::Invalid);
        }
        self.next = next;
        Ok(())
    }
}

pub(super) fn constant0_address(qmd: &[[u8; 4]]) -> u64 {
    (u64::from(u32::from_le_bytes(qmd[42])) << 6)
        | (u64::from(u32::from_le_bytes(qmd[43]) & 0x7ffff) << 38)
}

/// Verify a recorded QMD's slot release and resolve its optional chain link.
pub(super) fn seal_qmd(
    descriptors: &[u8],
    offset: usize,
    base: u64,
    signal: u64,
) -> Result<(&[[u8; 4]], Option<NonZeroUsize>)> {
    let qmd = descriptors
        .get(offset..offset + 384)
        .ok_or(Error::Bounds)?
        .as_chunks::<4>()
        .0;
    let word = |at: usize| u32::from_le_bytes(qmd[at]);
    let release = u64::from(word(15)) | (u64::from(word(16) & 0x1ffffff) << 32);
    if (word(14) >> 20) & 15 != 5 || word(10) & (1 << 24) != 0 || release != signal {
        return Err(Error::Invalid);
    }
    let next = if word(10) & (1 << 16) == 0 {
        if word(9) & 1 == 0 {
            return Err(Error::Invalid);
        }
        None
    } else {
        let next = (u64::from(word(12)) << 8)
            .checked_sub(base)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(Error::Bounds)?;
        if next <= offset || next.checked_add(384).is_none_or(|end| end > descriptors.len()) {
            return Err(Error::Invalid);
        }
        NonZeroUsize::new(next)
    };
    Ok((qmd, next))
}
