// SPDX-License-Identifier: MIT
//! SGLang StoreKVCacheParams over FP8 rows and the owner's page assignments.
use super::{Invocation, Op};
use super::gate::frame;
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub enum Index {
    I32,
    I64,
}
pub struct Store {
    /// Compile-time row widths and cooperating threads of the original entry.
    pub key_bytes: u32,
    pub value_bytes: u32,
    pub threads: u32,
    /// Original launch policy supplies the CTA warp count from live batch/SMs.
    pub block_warps: u32,
    pub index: Index,
}
pub struct Strides {
    pub key: u64,
    pub value: u64,
    pub key_cache: u64,
    pub value_cache: u64,
    /// Element stride, unlike the four byte strides above.
    pub indices: u64,
}
pub struct Buffers<'a> {
    pub key: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub key_cache: MappedRange<'a>,
    pub value_cache: MappedRange<'a>,
    pub indices: MappedRange<'a>,
}
impl Store {
    /// Indices are staged from the same retained KV reservation, in [0,slots).
    /// The kernel asserts that range and skips the reserved sink. Caller owns
    /// these assignments and retains every view through the common completion.
    pub fn build(
        &self,
        recipe: &Recipe<'_>,
        rows: u32,
        slots: u64,
        reserved_skip: i64,
        s: Strides,
        b: Buffers<'_>,
    ) -> Result<Invocation<104, Op>> {
        let args = [s.key, s.value, s.key_cache, s.value_cache, s.indices, rows.into(), slots, reserved_skip as u64].map(|v| v as i64);
        let grid = [(rows * (self.threads / 32)).div_ceil(self.block_warps), 1, 1];
        frame(recipe, b"kv_store_fp8", Op::KvStore, &args, &[b.key, b.value, b.key_cache, b.value_cache, b.indices], (grid, [32, self.block_warps, 1], 0))
    }
}
