// SPDX-License-Identifier: MIT
//! Declared argument updates to the original CB0 ABI of a recorded kernel.
use crate::gpu::{Error, Parameter, Result};
use core::ops::Range;

/// The parameter area emitted by the existing kernel recorder. Select
/// individual parameters from the original entry's CUBIN metadata.
#[derive(Clone, Copy)]
pub struct KernelArguments {
    pub(super) start: usize,
    pub(super) bytes: usize,
    pub(super) qmd: usize,
    pub(super) entry: [u32; 2],
    pub(super) constant0: [u32; 2],
}

impl KernelArguments {
    pub fn declare(self, parameter: Parameter) -> Result<ArgumentSlot> {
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
}

/// A declared parameter in one QMD's argument bank. The binder keeps the
/// actual code and operand Mapping owners and checks their semantics.
#[derive(Clone, Copy)]
pub struct ArgumentSlot {
    bank: KernelArguments,
    offset: usize,
    bytes: usize,
}

impl ArgumentSlot {
    pub fn patch(self, data: &[u8], descriptors: &mut [u8]) -> Result<()> {
        if data.len() != self.bytes {
            return Err(Error::Arguments);
        }
        let range = self.check(descriptors)?;
        descriptors[range].copy_from_slice(data);
        Ok(())
    }

    pub(super) fn check(self, descriptors: &[u8]) -> Result<Range<usize>> {
        let qmd = descriptors
            .get(self.bank.qmd..self.bank.qmd + 384)
            .ok_or(Error::Bounds)?;
        // These fixed words name the entry and its CB0. Scheduling and tail
        // fence fields can differ after the original chain has been sealed.
        let word = |at: usize| u32::from_le_bytes(qmd[at * 4..at * 4 + 4].try_into().unwrap());
        if [word(32), word(33)] != self.bank.entry || [word(42), word(43)] != self.bank.constant0 {
            return Err(Error::Invalid);
        }
        let start = self.bank.start + self.offset;
        let end = start + self.bytes;
        if end > self.bank.qmd {
            return Err(Error::Bounds);
        }
        Ok(start..end)
    }
}
