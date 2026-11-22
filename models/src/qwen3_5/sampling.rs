// SPDX-License-Identifier: MIT
//! Original PyTorch FP32 ArgMax, including its required semaphore reset.
use super::{Invocation, Op};
use crate::qwen3::native::tensor::{TensorKernel, ARGMAX};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub struct Device {
    pub compute_units: u32,
    pub max_threads_per_sm: u32,
}
pub struct Sampling {
    pub call: Invocation<1064>,
    pub reset: Option<(u64, u64, u32)>,
}
pub fn build(
    rows: u32,
    vocab: u32,
    device: Device,
    logits: MappedRange<'_>,
    partial: MappedRange<'_>,
    semaphores: MappedRange<'_>,
    tokens: MappedRange<'_>,
    zeros: MappedRange<'_>,
) -> Result<Sampling> {
    let logits_bytes = (rows as u64)
        .checked_mul(vocab as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or(Error::Bounds)?;
    if logits.bytes() < logits_bytes || tokens.bytes() < rows as u64 * 8 {
        return Err(Error::Bounds);
    }
    let args = TensorKernel {
        kind: ARGMAX,
        rows,
        device_cores: device.compute_units,
        max_threads_per_sm: device.max_threads_per_sm,
        input: logits.address(),
        output: tokens.address(),
        weight: 0,
        workspace: partial.address(),
        semaphores: semaphores.address(),
        hidden_size: 1,
        vocab_size: vocab,
    }
    .build()?;
    if partial.bytes() < args.workspace_bytes
        || semaphores.bytes() < args.semaphore_bytes
        || zeros.bytes() < args.semaphore_bytes
    {
        return Err(Error::Bounds);
    }
    Ok(Sampling {
        call: Invocation {
            op: Op::ArgMax,
            data: args.data,
            used: 1064,
            grid: args.grid,
            block: args.block,
            shared: args.dynamic_shared,
        },
        reset: if args.semaphore_bytes == 0 {
            None
        } else {
            Some((
                zeros.address(),
                semaphores.address(),
                u32::try_from(args.semaphore_bytes).map_err(|_| Error::Bounds)?,
            ))
        },
    })
}
