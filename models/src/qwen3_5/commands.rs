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
                registry
                    .find(|s| s == source)?
                    .launch(sequence, k.parameters, k.grid, k.block, k.shared, None)
                    .map(|_| None)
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

/// Evaluate an Image stage and translate its program/op tags into this
/// architecture's commands. The row suffix selects an exact original shape.
pub(super) fn stage(
    recipe: &modelos_core::gpu::program::Recipe<'_>, name: &[u8], rows: u32,
    cores: u32, input: impl Fn(&[u8]) -> Result<i64>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    let mut key = [0; 64];
    key[..name.len()].copy_from_slice(name);
    key[name.len()..name.len()+4].copy_from_slice(&rows.to_le_bytes());
    recipe.stage(&key[..name.len()+4], cores, input, &[], &mut |step| {
        use modelos_core::gpu::program::Step;
        match step {
            Step::Copy { source, destination, bytes } => sink(Command::Copy { source, destination, bytes }),
            Step::Kernel { role, launch } => {
                let program = u32::from_le_bytes(role.get(..4).ok_or(Error::Invalid)?.try_into().unwrap());
                let op = Op::from_word(u32::from_le_bytes(role.get(4..8).ok_or(Error::Invalid)?.try_into().unwrap()))?;
                super::gate::record(program, op, launch, sink)
            }
        }
    })
}
