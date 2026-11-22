// SPDX-License-Identifier: MIT
//! Installed SGLang strided Q/K/V materialization, before original L2 calls.
//! This leaf retains no scratch allocation, queue, ownership or runtime state.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy, Debug)]
pub struct Strides {
    pub token: u32,
    pub head: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Materialization {
    pub key_heads: u32,
    pub value_heads: u32,
    pub dimension: u32,
    pub token_tile: u32,
    pub threads: u32,
    pub shared: u32,
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Bounds)
}
impl Materialization {
    /// Both key dimensions equal dimension and all feature strides equal one
    /// in this original specialization. Output tensors are token-major BF16.
    /// The caller supplies separate dense outputs and retains all six views
    /// through the same Step as their two subsequent original L2 readers.
    pub fn build(
        &self,
        tokens: u32,
        strides: [Strides; 3],
        inputs: [MappedRange<'_>; 3],
        outputs: [MappedRange<'_>; 3],
    ) -> Result<Invocation> {
        if [
            tokens,
            self.key_heads,
            self.value_heads,
            self.dimension,
            self.token_tile,
            self.threads,
        ]
        .contains(&0)
            || tokens > i32::MAX as u32
            || self.dimension > 512
            || self.threads > 1024
            || self.threads % 32 != 0
        {
            return Err(Error::Invalid);
        }
        let heads = [self.key_heads, self.key_heads, self.value_heads];
        let mut call = Invocation {
            op: Op::PrefillQkv,
            grid: [
                tokens.div_ceil(self.token_tile),
                self.key_heads
                    .checked_add(self.value_heads)
                    .ok_or(Error::Bounds)?,
                1,
            ],
            block: [self.threads, 1, 1],
            shared: self.shared,
            data: [0; 96],
            used: 96,
        };
        for i in 0..3 {
            let s = strides[i];
            if s.token == 0 || s.head == 0 || s.token > i32::MAX as u32 || s.head > i32::MAX as u32
            {
                return Err(Error::Invalid);
            }
            let width = (self.dimension as u64)
                .checked_add(mul(heads[i] as u64 - 1, s.head as u64)?)
                .ok_or(Error::Bounds)?;
            let input = mul(
                mul(tokens as u64 - 1, s.token as u64)?
                    .checked_add(width)
                    .ok_or(Error::Bounds)?,
                2,
            )?;
            let output = mul(
                mul(mul(tokens as u64, heads[i] as u64)?, self.dimension as u64)?,
                2,
            )?;
            if inputs[i].bytes() < input
                || outputs[i].bytes() < output
                || inputs[i].address() % 2 != 0
                || outputs[i].address() % 2 != 0
            {
                return Err(Error::Bounds);
            }
            call.wide(i * 8, inputs[i].address());
            call.wide((i + 3) * 8, outputs[i].address());
            call.word(48 + i * 8, s.token);
            call.word(52 + i * 8, s.head);
        }
        call.word(72, tokens);
        // Offset76 is alignment padding; the two original scratch slots80/88
        // stay null. No source pointer, CUDA handle or context enters the call.
        Ok(call)
    }
}
