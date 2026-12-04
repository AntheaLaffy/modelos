// SPDX-License-Identifier: MIT
//! Borrowed model recipes lowered to the existing common Sequence recorder.
//! No upload, scheduling, queue, polling, Work ownership or execution loop.
use modelos_core::{
    gpu::{program::{CopySlot, Sequence, Step}, Error, Result},
    image::{modules::Registry, NativeDirectory},
};
/// Resolve the Recipe's program ordinal at the common Sequence recorder.
pub fn record(
    step: &Step<'_>,
    directory: NativeDirectory<'_>,
    registry: Registry<'_>,
    sequence: &mut Sequence<'_>,
    patch: Option<usize>,
) -> Result<Option<CopySlot>> {
    match step {
        Step::Copy { source, destination, bytes } =>
            sequence.copy(*source, *destination, *bytes, None, patch).map(Some),
        Step::Kernel { role, parameters, grid, block, shared } => {
            let program = u32::from_le_bytes(role.get(..4).ok_or(Error::Invalid)?.try_into().unwrap());
            let entry = &registry.entries[directory.program_ordinal(program) as usize];
            sequence.kernel(entry.resources(), entry.template(), parameters, *grid, *block, *shared, None, entry.vendor).map(|_| None)
        }
    }
}
