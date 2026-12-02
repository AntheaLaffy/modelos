// SPDX-License-Identifier: MIT
//! Shared original PyTorch embedding and SGLang dense SiLU call factories.
use super::{commands::Command, gate::{frame_at, record}, Invocation, Op};
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;
pub fn silu(
    recipe: &Recipe<'_>,
    rows: u32,
    columns: u32,
    input: MappedRange<'_>,
    output: MappedRange<'_>,
) -> Result<Invocation<96, Op>> {
    let l = recipe.launch(recipe.entry(b"silu")?, &[rows.into(), columns.into()], &[input.address(), output.address()])?;
    let mut data = [0; 96];
    data[..l.bytes].copy_from_slice(&l.parameters[..l.bytes]);
    Ok(Invocation { op: Op::SiluMul, data, used: l.bytes, grid: l.grid, block: l.block, shared: l.shared })
}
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
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    let args = [rows.into(), columns.into(), vocab.into(), blocks.into()];
    let addresses = [output.address(), weight.address(), indices.address()];
    let mut launch = recipe.launch(recipe.entry(b"embedding")?, &args, &addresses)?;
    // Original TensorInfo source row stride, measured in BF16 storage elements.
    launch.parameters[324..328].copy_from_slice(&source_stride.to_le_bytes());
    record(program, Op::Embedding, &launch, sink)
}

/// Original MTP embedding lookup, two Gemma norms and hidden concatenation.
/// Hidden/vocabulary and launch resources come from its source specialization.
pub struct MtpInput {
    pub hidden: u32,
    pub vocabulary: u32,
    pub threads: u32,
    pub shared: u32,
}
pub struct MtpInputBuffers<'a> {
    pub ids: MappedRange<'a>,
    pub embedding: MappedRange<'a>,
    pub embedding_norm: MappedRange<'a>,
    pub hidden: MappedRange<'a>,
    pub hidden_norm: MappedRange<'a>,
    pub concat: MappedRange<'a>,
}
impl MtpInput {
    /// The selected original entry consumes int32 IDs and BF16 operands.
    /// Its two output pointers are halves of one row-strided concatenation,
    /// not two independently allocated dense output matrices.
    pub fn build(&self, recipe: &Recipe<'_>, rows: u32, b: MtpInputBuffers<'_>) -> Result<Invocation<96, Op>> {
        let half = b.concat.address() + self.hidden as u64 * 2;
        let addresses = [
            b.ids.address(),
            b.embedding.address(),
            b.embedding_norm.address(),
            b.hidden.address(),
            b.hidden_norm.address(),
            b.concat.address(),
            half,
        ];
        frame_at(recipe, b"mtp_input", Op::Embedding, &[rows.into()], &addresses, ([rows * 2, 1, 1], [self.threads, 1, 1], self.shared))
    }
}
