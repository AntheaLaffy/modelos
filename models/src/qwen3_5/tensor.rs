// SPDX-License-Identifier: MIT
//! Shared original PyTorch embedding and SGLang dense SiLU call factories.
use super::{Invocation, Op};
use crate::qwen3::native::{
    helpers::silu_arguments,
    tensor::{TensorKernel, EMBEDDING},
};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
fn bytes(v: MappedRange<'_>, elements: u64, width: u64) -> Result<()> {
    if elements.checked_mul(width).is_none_or(|n| n > v.bytes()) {
        return Err(Error::Bounds);
    }
    Ok(())
}
pub fn silu(
    rows: u32,
    columns: u32,
    input: MappedRange<'_>,
    output: MappedRange<'_>,
) -> Result<Invocation> {
    bytes(input, rows as u64 * columns as u64, 4)?;
    bytes(output, rows as u64 * columns as u64, 2)?;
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
pub fn embedding(
    rows: u32,
    columns: u32,
    vocab: u32,
    blocks: u32,
    indices: MappedRange<'_>,
    weight: MappedRange<'_>,
    output: MappedRange<'_>,
) -> Result<Invocation<672>> {
    if blocks == 0 {
        return Err(Error::Bounds);
    }
    bytes(indices, rows as u64, 8)?;
    bytes(weight, columns as u64 * vocab as u64, 2)?;
    bytes(output, rows as u64 * columns as u64, 2)?;
    let args = TensorKernel {
        kind: EMBEDDING,
        rows,
        device_cores: 0,
        max_threads_per_sm: 0,
        input: indices.address(),
        output: output.address(),
        weight: weight.address(),
        workspace: 0,
        semaphores: 0,
        hidden_size: columns,
        vocab_size: vocab,
    }
    .build()?;
    let mut data = [0; 672];
    data.copy_from_slice(&args.data[..672]);
    Ok(Invocation {
        op: Op::Embedding,
        data,
        used: 672,
        grid: [blocks, 1, 1],
        block: args.block,
        shared: args.dynamic_shared,
    })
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
    pub fn build(&self, rows: u32, b: MtpInputBuffers<'_>) -> Result<Invocation> {
        if rows == 0
            || rows > i32::MAX as u32 / 2
            || self.hidden == 0
            || self.hidden % 8 != 0
            || self.vocabulary == 0
            || self.vocabulary > i32::MAX as u32
            || self.threads == 0
            || self.threads > 1024
        {
            return Err(Error::Invalid);
        }
        let matrix = (rows as u64)
            .checked_mul(self.hidden as u64)
            .ok_or(Error::Bounds)?;
        bytes(b.ids, rows as u64, 4)?;
        bytes(b.embedding, self.hidden as u64 * self.vocabulary as u64, 2)?;
        bytes(b.embedding_norm, self.hidden as u64, 2)?;
        bytes(b.hidden, matrix, 2)?;
        bytes(b.hidden_norm, self.hidden as u64, 2)?;
        bytes(b.concat, matrix, 4)?;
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
            b.concat
                .address()
                .checked_add(self.hidden as u64 * 2)
                .ok_or(Error::Bounds)?,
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
