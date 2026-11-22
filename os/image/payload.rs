// SPDX-License-Identifier: MIT
//! Original module bytes already materialized by the activation Step.
//! This view neither submits a read nor owns a transport or polling loop.
use super::{Error, Result};
use super::{FileRange, NativeDirectory, Program};
/// Original Native Image payload roles; physical ranges are read from its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativePart {
    Weights,
    Rotary,
    Programs,
}

#[derive(Clone, Copy)]
pub struct ProgramPayload<'a> {
    source: FileRange,
    data: &'a [u8],
}
impl<'a> ProgramPayload<'a> {
    pub fn new(source: FileRange, data: &'a [u8]) -> Result<Self> {
        if source.bytes == 0
            || source.bytes != data.len() as u64
            || source.offset.checked_add(source.bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self { source, data })
    }
    pub fn module(&self, program: Program<'_>) -> Result<&'a [u8]> {
        let start = program
            .offset
            .checked_sub(self.source.offset)
            .ok_or(Error::Invalid)?;
        let end = start.checked_add(program.bytes).ok_or(Error::Invalid)?;
        let start = usize::try_from(start).map_err(|_| Error::Invalid)?;
        let end = usize::try_from(end).map_err(|_| Error::Invalid)?;
        self.data.get(start..end).ok_or(Error::Invalid)
    }
    pub fn validate(&self, directory: &NativeDirectory<'_>) -> Result<()> {
        for i in 0..directory.metadata().program_count {
            self.module(directory.program(i)?)?;
        }
        Ok(())
    }
}
