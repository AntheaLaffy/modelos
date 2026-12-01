// SPDX-License-Identifier: MIT
//! Installed SGLang strided Q/K/V materialization, before original L2 calls.
//! This leaf retains no scratch allocation, queue, ownership or runtime state.
use super::{Invocation, Op};
use modelos_core::gpu::{program::Recipe, Result};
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
impl Materialization {
    /// Both key dimensions equal dimension and all feature strides equal one
    /// in this original specialization. Output tensors are token-major BF16.
    /// The caller supplies separate dense outputs and retains all six views
    /// through the same Step as their two subsequent original L2 readers.
    pub fn build(
        &self,
        recipe: &Recipe<'_>,
        tokens: u32,
        strides: [Strides; 3],
        inputs: [MappedRange<'_>; 3],
        outputs: [MappedRange<'_>; 3],
    ) -> Result<Invocation<96, Op>> {
        let mut args = [i64::from(tokens); 7];
        for (i, s) in strides.iter().enumerate() {
            args[1 + 2 * i] = s.token.into();
            args[2 + 2 * i] = s.head.into();
        }
        let v = [inputs[0], inputs[1], inputs[2], outputs[0], outputs[1], outputs[2]].map(|v| v.address());
        let l = recipe.launch(recipe.entry(b"prefill_qkv")?, &args, &v)?;
        let mut data = [0; 96];
        data[..l.bytes].copy_from_slice(&l.parameters[..l.bytes]);
        Ok(Invocation {
            op: Op::PrefillQkv,
            grid: [tokens.div_ceil(self.token_tile), self.key_heads + self.value_heads, 1],
            block: [self.threads, 1, 1],
            shared: self.shared,
            data,
            used: l.bytes,
        })
    }
}
