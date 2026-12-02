// SPDX-License-Identifier: MIT
//! Borrowed model recipes lowered to the existing common Sequence recorder.
//! No upload, scheduling, queue, polling, Work ownership or execution loop.
use super::{Invocation, Op};
use modelos_core::{
    gpu::{program::{CopySlot, Sequence, Step}, Error, Result},
    image::{modules::Registry, NativeDirectory},
};
/// Resolve the model's program tag at the common Sequence recorder.
pub fn record(
    step: &Step<'_, (u32, Op)>,
    directory: NativeDirectory<'_>,
    registry: Registry<'_>,
    sequence: &mut Sequence<'_>,
) -> Result<Option<CopySlot>> {
    match step {
        Step::Copy { source, destination, bytes } =>
            sequence.copy(*source, *destination, *bytes, None).map(Some),
        Step::Kernel { role: (program, _), parameters, grid, block, shared } => {
            let source = directory.program(*program).map_err(|_| Error::Invalid)?;
            registry.find(|s| s == source)?
                .launch(sequence, parameters, *grid, *block, *shared, None)
                .map(|_| None)
        }
    }
}
pub(super) fn emit<const N: usize>(
    program: u32,
    call: &Invocation<N, Op>,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    sink(Step::Kernel {
        role: (program, call.op), parameters: call.parameters(),
        grid: call.grid, block: call.block, shared: call.shared,
    })
}

/// Evaluate an Image stage, decoding its model program/op tags.
pub(super) fn stage(
    recipe: &modelos_core::gpu::program::Recipe<'_>, name: &[u8], rows: u32,
    cores: u32, input: impl Fn(&[u8]) -> Result<i64>,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    let mut key = [0; 64];
    key[..name.len()].copy_from_slice(name);
    key[name.len()..name.len()+4].copy_from_slice(&rows.to_le_bytes());
    recipe.stage(&key[..name.len()+4], cores, input, &[], &mut |step| match step {
        Step::Copy { source, destination, bytes } => sink(Step::Copy { source, destination, bytes }),
        Step::Kernel { role, parameters, grid, block, shared } => {
            let program = u32::from_le_bytes(role.get(..4).ok_or(Error::Invalid)?.try_into().unwrap());
            let op = Op::from_word(u32::from_le_bytes(role.get(4..8).ok_or(Error::Invalid)?.try_into().unwrap()))?;
            sink(Step::Kernel { role: (program, op), parameters, grid, block, shared })
        }
    })
}
