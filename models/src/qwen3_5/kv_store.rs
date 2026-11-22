// SPDX-License-Identifier: MIT
//! SGLang StoreKVCacheParams over FP8 rows and the owner's page assignments.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub enum Index {
    I32,
    I64,
}
impl Index {
    fn bytes(self) -> u64 {
        match self {
            Self::I32 => 4,
            Self::I64 => 8,
        }
    }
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
fn span(rows: u64, stride: u64, width: u64) -> Result<u64> {
    if rows == 0 || stride < width {
        return Err(Error::Bounds);
    }
    (rows - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(width))
        .filter(|&n| n <= i64::MAX as u64)
        .ok_or(Error::Bounds)
}
impl Store {
    /// Indices are staged from the same retained KV reservation, in [0,slots).
    /// The kernel asserts that range and skips the reserved sink. Caller owns
    /// these assignments and retains every view through the common completion.
    pub fn build(
        &self,
        rows: u32,
        slots: u64,
        reserved_skip: i64,
        s: Strides,
        b: Buffers<'_>,
    ) -> Result<Invocation<104>> {
        if rows == 0
            || slots == 0
            || slots > i64::MAX as u64
            || reserved_skip < -1
            || reserved_skip >= 0 && reserved_skip as u64 >= slots
            || ![1, 2, 4, 8].contains(&self.block_warps)
            || self.threads == 0
            || self.threads % 32 != 0
            || self.threads > 1024
        {
            return Err(Error::Bounds);
        }
        let splits = self.threads / 32;
        if self.key_bytes == 0
            || self.value_bytes == 0
            || self.key_bytes % splits != 0
            || self.value_bytes % splits != 0
            || self.key_bytes % 16 != 0
            || self.value_bytes % 16 != 0
        {
            return Err(Error::Unsupported);
        }
        let index_stride = s
            .indices
            .checked_mul(self.index.bytes())
            .ok_or(Error::Bounds)?;
        let ranges = [b.key, b.value, b.key_cache, b.value_cache, b.indices];
        let sizes = [
            span(rows as u64, s.key, self.key_bytes as u64)?,
            span(rows as u64, s.value, self.value_bytes as u64)?,
            span(slots, s.key_cache, self.key_bytes as u64)?,
            span(slots, s.value_cache, self.value_bytes as u64)?,
            span(rows as u64, index_stride, self.index.bytes())?,
        ];
        for (i, view) in ranges.into_iter().enumerate() {
            let alignment = if i == 4 { self.index.bytes() } else { 16 };
            if view.bytes() < sizes[i] || view.address() % alignment != 0 {
                return Err(Error::Bounds);
            }
        }
        for stride in [s.key, s.value, s.key_cache, s.value_cache] {
            if stride % 16 != 0 || stride > i64::MAX as u64 {
                return Err(Error::Bounds);
            }
        }
        let warps = rows.checked_mul(splits).ok_or(Error::Bounds)?;
        let mut p = Invocation {
            op: Op::KvStore,
            grid: [warps.div_ceil(self.block_warps), 1, 1],
            block: [32, self.block_warps, 1],
            shared: 0,
            data: [0; 104],
            used: 104,
        };
        for (i, view) in ranges.into_iter().enumerate() {
            p.wide(i * 8, view.address());
        }
        for (i, stride) in [s.key, s.value, s.key_cache, s.value_cache, s.indices]
            .into_iter()
            .enumerate()
        {
            p.wide(40 + i * 8, stride);
        }
        p.word(80, rows);
        p.wide(88, slots);
        p.wide(96, reserved_skip as u64);
        Ok(p)
    }
}
