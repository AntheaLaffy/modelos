// SPDX-License-Identifier: MIT
//! Original PyTorch index-select and Image-time MTP input geometry.
use modelos_core::gpu::program::{Step, MAX_PARAMETERS};
use super::Op;
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;
/// Original indexSelectSmallIndex<int64,uint32,2,2,-2>. Its inner grid
/// policy is supplied by the original source/Image, while row count is live.
#[allow(clippy::too_many_arguments)]
pub fn embedding(
    recipe: &Recipe<'_>,
    program: u32,
    rows: u32,
    columns: u32,
    vocab: u32,
    blocks: u32,
    source_stride: u32,
    indices: MappedRange<'_>,
    weight: MappedRange<'_>,
    output: MappedRange<'_>,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    let args = [rows.into(), columns.into(), vocab.into(), blocks.into()];
    let addresses = [output.address(), weight.address(), indices.address()];
    let mut launch = recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(b"embedding")?, &args, &addresses)?;
    // Original TensorInfo source row stride, measured in BF16 storage elements.
    launch.parameters[324..328].copy_from_slice(&source_stride.to_le_bytes());
    sink(Step::Kernel {
        role: (program, Op::Embedding),
        parameters: &launch.parameters[..launch.bytes],
        grid: launch.grid,
        block: launch.block,
        shared: launch.shared,
    })
}

/// Original MTP input geometry used to publish the Image stage.
pub struct MtpInput {
    pub hidden: u32,
    pub vocabulary: u32,
    pub threads: u32,
    pub shared: u32,
}
