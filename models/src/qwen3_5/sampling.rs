// SPDX-License-Identifier: MIT
//! Original PyTorch FP32 ArgMax, including its required semaphore reset.
use super::{commands::Command, gate::record, Op};
use modelos_core::gpu::{program::Recipe, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub struct Device {
    pub compute_units: u32,
    pub max_threads_per_sm: u32,
}
#[allow(clippy::too_many_arguments)]
pub fn build(
    recipe: &Recipe<'_>,
    program: u32,
    rows: u32,
    vocab: u32,
    device: Device,
    logits: MappedRange<'_>,
    partial: MappedRange<'_>,
    semaphores: MappedRange<'_>,
    tokens: MappedRange<'_>,
    zeros: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    let args = [rows.into(), vocab.into(), device.compute_units.into(), device.max_threads_per_sm.into()];
    let addresses = [logits.address(), tokens.address(), partial.address(), semaphores.address()];
    let l = recipe.launch(recipe.entry(b"argmax")?, &args, &addresses)?;
    if partial.bytes() < l.workspace_bytes || semaphores.bytes() < l.semaphore_bytes || zeros.bytes() < l.semaphore_bytes {
        return Err(Error::Bounds);
    }
    if l.semaphore_bytes != 0 {
        let bytes = u32::try_from(l.semaphore_bytes).map_err(|_| Error::Bounds)?;
        sink(Command::Copy { source: zeros.address(), destination: semaphores.address(), bytes })?;
    }
    record(program, Op::ArgMax, &l, sink)
}
