// SPDX-License-Identifier: MIT
//! Original PyTorch FP32 ArgMax, including its required semaphore reset.
use modelos_core::gpu::program::{Step, MAX_PARAMETERS};
use super::Op;
use modelos_core::gpu::{program::Recipe, Result};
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
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    let args = [rows.into(), vocab.into(), device.compute_units.into(), device.max_threads_per_sm.into()];
    let addresses = [logits.address(), tokens.address(), partial.address(), semaphores.address()];
    let l = recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(b"argmax")?, &args, &addresses)?;
    if l.semaphore_bytes != 0 {
        sink(Step::Copy { source: zeros.address(), destination: semaphores.address(), bytes: l.semaphore_bytes as u32 })?;
    }
    sink(Step::Kernel {
        role: (program, Op::ArgMax),
        parameters: &l.parameters[..l.bytes],
        grid: l.grid,
        block: l.block,
        shared: l.shared,
    })
}
