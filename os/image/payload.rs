// SPDX-License-Identifier: MIT
//! Original module bytes already materialized by the activation Step.
//! This view neither submits a read nor owns a transport or polling loop.
use super::{FileRange, Program};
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
    pub fn new(source: FileRange, data: &'a [u8]) -> Self {
        Self { source, data }
    }
    pub fn module(&self, program: Program<'_>) -> &'a [u8] {
        let start = (program.offset - self.source.offset) as usize;
        &self.data[start..start + program.bytes as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn program(offset: u64, bytes: u64) -> Program<'static> {
        Program {
            role: b"role",
            entry: b"entry",
            offset,
            bytes,
            max_sequences: 1,
            dynamic_shared: 0,
            function_only: false,
            origin: None,
        }
    }
    #[test]
    fn a_program_module_is_the_slice_at_its_file_offset() {
        let data: [u8; 32] = core::array::from_fn(|i| i as u8);
        let payload = ProgramPayload::new(FileRange { offset: 1000, bytes: 32 }, &data);
        assert_eq!(payload.module(program(1000, 32)), &data[..]);
        assert_eq!(payload.module(program(1008, 8)), &data[8..16]);
        assert_eq!(payload.module(program(1032, 0)), &[] as &[u8]);
    }
}
