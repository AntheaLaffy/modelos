// SPDX-License-Identifier: MIT
//! Shared original PyTorch embedding and SGLang dense SiLU call factories.
use super::{commands::Command, gate::record, Invocation, Op};
use crate::qwen3::native::helpers::silu_arguments;
use modelos_core::gpu::{program::Recipe, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
pub fn silu(
    rows: u32,
    columns: u32,
    input: MappedRange<'_>,
    output: MappedRange<'_>,
) -> Result<Invocation<96, Op>> {
    let args = silu_arguments(rows, columns, input.address(), output.address())?;
    let mut data = [0; 96];
    data[..64].copy_from_slice(&args.data[..64]);
    Ok(Invocation {
        op: Op::SiluMul,
        data,
        used: 64,
        grid: args.grid,
        block: args.block,
        shared: args.dynamic_shared,
    })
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
    indices: MappedRange<'_>,
    weight: MappedRange<'_>,
    output: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    let args = [rows.into(), columns.into(), vocab.into(), blocks.into()];
    let addresses = [output.address(), weight.address(), indices.address()];
    record(program, Op::Embedding, &recipe.launch(recipe.entry(b"embedding")?, &args, &addresses)?, sink)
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
    pub fn build(&self, rows: u32, b: MtpInputBuffers<'_>) -> Result<Invocation<96, Op>> {
        let mut call = Invocation {
            op: Op::Embedding,
            data: [0; 96],
            used: 80,
            grid: [rows * 2, 1, 1],
            block: [self.threads, 1, 1],
            shared: self.shared,
        };
        let addresses = [
            b.ids.address(),
            b.embedding.address(),
            b.embedding_norm.address(),
            b.hidden.address(),
            b.hidden_norm.address(),
            b.concat.address(),
            (b.concat.address() + self.hidden as u64 * 2),
        ];
        // All seven pointer alignments are part of this witnessed Triton
        // specialization (tt.divisibility16), including the second half.
        if addresses.iter().any(|p| p % 16 != 0) {
            return Err(Error::Bounds);
        }
        for (i, address) in addresses.into_iter().enumerate() {
            call.wide(i * 8, address);
        }
        call.word(56, rows);
        call.word(60, rows);
        Ok(call)
    }
}
