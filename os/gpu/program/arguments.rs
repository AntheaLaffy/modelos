// SPDX-License-Identifier: MIT
//! Declared argument updates to the original CB0 ABI of a recorded kernel.
#[cfg(test)]
use crate::gpu::Parameter;
use crate::gpu::{Error, Result};
use core::ops::Range;

/// The parameter area emitted by the existing kernel recorder. Select
/// individual parameters from the original entry's CUBIN metadata.
#[derive(Clone, Copy)]
pub(crate) struct KernelArguments {
    pub(super) bank: usize,
    pub(super) bank_bytes: usize,
    pub(super) start: usize,
    pub(super) bytes: usize,
    pub(super) qmd: usize,
    pub(super) entry: [u32; 2],
    pub(super) constant0: [u32; 2],
}

/// Actual locations in the original encoder's finished descriptor image.
/// Each offset is relative to the descriptor arena, independent of GPU VA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct KernelLayout {
    pub qmd: usize,
    pub constant0: Range<usize>,
    pub parameters: Range<usize>,
    pub next: Option<usize>,
}

fn qmd_word(qmd: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(qmd[at * 4..at * 4 + 4].try_into().unwrap())
}

impl KernelArguments {
    #[cfg(test)]
    pub(crate) fn declare(self, parameter: Parameter) -> Result<ArgumentSlot> {
        let offset = usize::from(parameter.offset);
        let bytes = usize::from(parameter.bytes);
        if bytes == 0 || offset + bytes > self.bytes {
            return Err(Error::Arguments);
        }
        Ok(ArgumentSlot {
            bank: self,
            offset,
            bytes,
        })
    }

    fn checked_qmd(self, descriptors: &[u8]) -> Result<&[u8]> {
        let qmd = descriptors
            .get(self.qmd..self.qmd + 384)
            .ok_or(Error::Bounds)?;
        if [qmd_word(qmd, 32), qmd_word(qmd, 33)] != self.entry
            || [qmd_word(qmd, 42), qmd_word(qmd, 43)] != self.constant0
        {
            return Err(Error::Invalid);
        }
        Ok(qmd)
    }

    pub(super) fn layout(self, descriptors: &[u8], base: u64, signal: u64) -> Result<KernelLayout> {
        let qmd = self.checked_qmd(descriptors)?;
        let word = |at| qmd_word(qmd, at);
        let constant0 = (u64::from(word(42)) << 6) | (u64::from(word(43) & 0x7ffff) << 38);
        let release = u64::from(word(15)) | (u64::from(word(16) & 0x1ffffff) << 32);
        if (word(14) >> 20) & 15 != 5
            || word(10) & (1 << 24) != 0
            || constant0 != base.checked_add(self.bank as u64).ok_or(Error::Bounds)?
            || release != signal
        {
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
            if next <= self.qmd
                || next
                    .checked_add(384)
                    .is_none_or(|end| end > descriptors.len())
            {
                return Err(Error::Invalid);
            }
            Some(next)
        };
        Ok(KernelLayout {
            qmd: self.qmd,
            constant0: bank,
            parameters: arguments,
            next,
        })
    }
}

/// A declared parameter in one QMD's argument bank. The binder keeps the
/// actual code and operand Mapping owners and checks their semantics.
#[derive(Clone, Copy)]
pub(crate) struct ArgumentSlot {
    bank: KernelArguments,
    offset: usize,
    bytes: usize,
}

impl ArgumentSlot {
    pub(super) fn patch(self, data: &[u8], descriptors: &mut [u8]) -> Result<()> {
        if data.len() != self.bytes {
            return Err(Error::Arguments);
        }
        let range = self.check(descriptors)?;
        descriptors[range].copy_from_slice(data);
        Ok(())
    }

    /// Reuse the original range while expecting the relocated CB0 pointer.
    pub(super) fn at_base(mut self, descriptor_base: u64) -> Result<Self> {
        let address = descriptor_base
            .checked_add(self.bank.bank as u64)
            .ok_or(Error::Bounds)?;
        if address == 0 || address & 63 != 0 || address >= 1 << 40 {
            return Err(Error::Invalid);
        }
        self.bank.constant0[0] = (address >> 6) as u32;
        self.bank.constant0[1] = (self.bank.constant0[1] & !0x7ffff) | (address >> 38) as u32;
        Ok(self)
    }

    pub(super) fn check(self, descriptors: &[u8]) -> Result<Range<usize>> {
        self.bank.checked_qmd(descriptors)?;
        let start = self.bank.start + self.offset;
        let end = start + self.bytes;
        if end > self.bank.qmd {
            return Err(Error::Bounds);
        }
        Ok(start..end)
    }
}
