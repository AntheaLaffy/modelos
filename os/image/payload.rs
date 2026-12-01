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
    fn a_payload_view_must_cover_exactly_the_bytes_it_names() {
        let data = [0u8; 16];
        assert!(ProgramPayload::new(FileRange { offset: 4096, bytes: 16 }, &data).is_ok());
        assert!(ProgramPayload::new(FileRange { offset: 4096, bytes: 0 }, &[]).is_err());
        assert!(ProgramPayload::new(FileRange { offset: 4096, bytes: 15 }, &data).is_err());
        assert!(ProgramPayload::new(FileRange { offset: 4096, bytes: 17 }, &data).is_err());
        assert!(ProgramPayload::new(FileRange { offset: u64::MAX - 8, bytes: 16 }, &data).is_err());
    }
    #[test]
    fn a_program_module_is_the_slice_at_its_file_offset() {
        let data: [u8; 32] = core::array::from_fn(|i| i as u8);
        let payload = ProgramPayload::new(FileRange { offset: 1000, bytes: 32 }, &data).unwrap();
        assert_eq!(payload.module(program(1000, 32)).unwrap(), &data[..]);
        assert_eq!(payload.module(program(1008, 8)).unwrap(), &data[8..16]);
        assert_eq!(payload.module(program(1032, 0)).unwrap(), &[] as &[u8]);
        // Before the view, past its end, and offset or length overflow.
        assert!(payload.module(program(999, 4)).is_err());
        assert!(payload.module(program(1028, 5)).is_err());
        assert!(payload.module(program(1033, 0)).is_err());
        assert!(payload.module(program(1000, u64::MAX)).is_err());
        assert!(payload.module(program(u64::MAX, 2)).is_err());
    }
    #[test]
    fn a_payload_validates_only_when_it_holds_every_program_module() {
        let data = super::super::tests::directory_bytes(|_, _, _| {});
        let directory = super::super::tests::native_header().bind(&data).unwrap();
        let bytes = [0u8; 4096];
        let whole = ProgramPayload::new(FileRange { offset: 12288, bytes: 4096 }, &bytes).unwrap();
        assert!(whole.validate(&directory).is_ok());
        // Programs sit at 12288..12352 and 12352..12416: a view ending between them is short.
        let short = ProgramPayload::new(FileRange { offset: 12288, bytes: 80 }, &bytes[..80]).unwrap();
        assert!(short.validate(&directory).is_err());
        // A view starting after the first program does not hold it.
        let late = ProgramPayload::new(FileRange { offset: 12352, bytes: 64 }, &bytes[..64]).unwrap();
        assert!(late.validate(&directory).is_err());
    }
}
