// SPDX-License-Identifier: MIT
//! Decoder for retained capture sources. Every published Image uses Directory.
use modelos_core::image::{record, Error, FileRange, Header, NativeDirectory, Result};
use core::mem::size_of;
const INVALID: Error = Error::Invalid;
fn extent(at: u64, bytes: u64, file_bytes: u64) -> bool {
    bytes != 0 && at <= file_bytes && bytes <= file_bytes - at
}
#[repr(C, packed)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct InputEnvelope {
    magic: [u8; 8],
    version: u32,
    header_bytes: u32,
    bytes: u64,
    weights: FileRange,
    rotary: FileRange,
    program_range: FileRange,
    reserved_weights: [u8; 32],
    reserved_rope: [u8; 32],
    reserved_programs: [u8; 32],
    tensors: u32,
    programs: u32,
    attention_backend: u32,
    attention_maximum: u32,
    reserved_numerical: [u8; 32],
}
#[repr(C, packed)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct InputLocator {
    magic: [u8; 8],
    range: FileRange,
    version: u32,
    reserved: u32,
}
#[derive(Clone, Copy)]
pub struct InputHeader {
    raw: InputEnvelope,
    directory: InputLocator,
}
impl InputHeader {
    pub fn parse(page: &[u8], disk_bytes: u64) -> Result<Self> {
        if page.len() != 4096 {
            return Err(INVALID);
        }
        let h: InputEnvelope = unsafe { record(page, 0) }?;
        if h.magic != *b"MOSNAT01"
            || h.version != 3
            || h.header_bytes != 4096
            || h.bytes != disk_bytes
            || disk_bytes & 4095 != 0
            || h.tensors == 0
            || h.programs == 0
            || !extent(h.weights.offset, h.weights.bytes, disk_bytes)
            || !extent(h.rotary.offset, h.rotary.bytes, disk_bytes)
            || !extent(h.program_range.offset, h.program_range.bytes, disk_bytes)
            || h.reserved_weights != [0; 32]
            || h.reserved_rope != [0; 32]
            || h.reserved_programs != [0; 32]
            || h.reserved_numerical != [0; 32]
        {
            return Err(INVALID);
        }
        let d: InputLocator = unsafe { record(page, size_of::<InputEnvelope>() as u64) }?;
        if d.magic != *b"MOSDESC1"
            || d.version != 1
            || d.reserved != 0
            || d.range.bytes < size_of::<Header>() as u64
            || d.range.bytes > u32::MAX as u64
            || !extent(d.range.offset, d.range.bytes, disk_bytes)
        {
            return Err(INVALID);
        }
        Ok(Self { raw: h, directory: d })
    }
    pub fn directory(&self) -> FileRange {
        self.directory.range
    }
    pub fn weights(&self) -> FileRange {
        self.raw.weights
    }
    pub fn rotary(&self) -> FileRange {
        self.raw.rotary
    }
    pub fn programs(&self) -> FileRange {
        self.raw.program_range
    }
    pub fn bind<'a>(&self, directory: &'a [u8]) -> Result<NativeDirectory<'a>> {
        if directory.len() as u64 != self.directory.range.bytes {
            return Err(INVALID);
        }
        NativeDirectory::embedded(directory, self.raw.bytes)
    }
}
