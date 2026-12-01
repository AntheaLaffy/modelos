// SPDX-License-Identifier: MIT
//! Borrowed model recipes lowered to the existing common Sequence recorder.
//! No upload, scheduling, queue, polling, Work ownership or execution loop.
use super::{Invocation, Op};
use modelos_core::{
    gpu::{program::{CopySlot, Sequence}, Error, Result},
    image::{modules::Registry, NativeDirectory},
};
pub struct Kernel<'a> {
    pub program: u32,
    pub op: Op,
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
pub enum Command<'a> {
    Kernel(Kernel<'a>),
    Copy {
        source: u64,
        destination: u64,
        bytes: u32,
    },
}
impl Command<'_> {
    /// The caller retains the same Image, uploaded registry and every data
    /// Mapping through the Step fence. A refused build is never submitted.
    pub fn record(
        &self,
        directory: NativeDirectory<'_>,
        registry: Registry<'_>,
        sequence: &mut Sequence<'_>,
    ) -> Result<Option<CopySlot>> {
        match self {
            Self::Copy {
                source,
                destination,
                bytes,
            } => {
                sequence.copy(*source, *destination, *bytes, None).map(Some)
            }
            Self::Kernel(k) => {
                let source = directory.program(k.program).map_err(|_| Error::Invalid)?;
                let entry = registry
                    .entries
                    .iter()
                    .find(|e| e.source() == source)
                    .ok_or(Error::Missing)?;
                if entry.resources().parameter_bytes as usize != k.parameters.len() {
                    return Err(Error::Arguments);
                }
                sequence.kernel(
                    entry.resources(),
                    entry.template(),
                    k.parameters,
                    k.grid,
                    k.block,
                    k.shared,
                    None,
                ).map(|_| None)
            }
        }
    }
}
pub(super) fn emit<const N: usize>(
    program: u32,
    call: &Invocation<N, Op>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    sink(Command::Kernel(Kernel {
        program,
        op: call.op,
        parameters: call.parameters(),
        grid: call.grid,
        block: call.block,
        shared: call.shared,
    }))
}
