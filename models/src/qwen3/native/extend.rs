// SPDX-License-Identifier: MIT
//! Unmodified SGLang Triton causal extend-attention ABI: BF16 Q16/KV8,
//! head128, PAGE_SIZE1, block64x128, prefix and new-token stages enabled.
//! The owner supplies each current Request's query/prefix indptr and slots.
use crate::qwen3::native::{Error, Result};
#[repr(C)]
pub struct ExtendAttention {
    pub rows: u32,
    pub requests: u32,
    pub max_extend: u32,
    pub new_kv_stride: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub q: u64,
    pub new_k: u64,
    pub new_v: u64,
    pub output: u64,
    pub k: u64,
    pub v: u64,
    pub qo: u64,
    pub indptr: u64,
    pub indices: u64,
}
pub struct ExtendLaunch {
    pub parameters: [u8; 192],
    pub grid: [u32; 3],
}
impl ExtendAttention {
    /// qo is i64[requests+1], indptr is i32[requests+1], indices are i64
    /// physical cache-slot indices for only the retained prefix. New K/V
    /// rows remain separate views of this Step's packed QKV. The owner checks
    /// all metadata contents and complete extents before publishing the Step.
    pub fn build(&self) -> Result<ExtendLaunch> {
        let q = self
            .query_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let kv = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let packed = q
            .checked_add(kv.checked_mul(2).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        if self.head_dim == 0
            || self.kv_heads == 0
            || self.query_heads % self.kv_heads != 0
            || self.rows == 0
            || self.rows as u64 * packed as u64 > i32::MAX as u64
            || self.requests == 0
            || self.requests > self.rows
            || self.max_extend == 0
            || self.max_extend > self.rows
            || self.max_extend > 65535 * 64
            || self.new_kv_stride < kv
            || self.new_kv_stride % self.head_dim != 0
            || self.new_kv_stride > i32::MAX as u32 / self.rows
        {
            return Err(Error::Invalid);
        }
        let pointers = [
            self.q,
            self.new_k,
            self.new_v,
            self.output,
            self.k,
            self.v,
            self.qo,
            self.indptr,
            self.indices,
        ];
        for (&pointer, alignment) in pointers.iter().zip([16, 16, 16, 16, 16, 16, 8, 4, 8]) {
            if pointer == 0 || pointer >= 1 << 57 || pointer & (alignment - 1) != 0 {
                return Err(Error::Invalid);
            }
        }
        let mut p = [0u8; 192];
        for (i, value) in pointers.into_iter().enumerate() {
            p[i * 8..i * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (i, value) in [
            crate::qwen3::native::attention::scale(self.head_dim).to_bits(),
            1f32.to_bits(),
            1f32.to_bits(),
            self.query_heads / self.kv_heads,
            packed,
            self.head_dim,
            self.new_kv_stride,
            self.head_dim,
            self.new_kv_stride,
            self.head_dim,
            q,
            self.head_dim,
            0,
            0,
            kv,
            self.head_dim,
            kv,
            self.head_dim,
            kv,
            kv,
            kv,
            kv,
            self.requests,
            0,
            0,
            0,
        ]
        .into_iter()
        .enumerate()
        {
            p[72 + 4 * i..76 + 4 * i].copy_from_slice(&value.to_le_bytes());
        }
        // Trailing compiler profile/global scratch parameters stay NULL.
        Ok(ExtendLaunch {
            parameters: p,
            grid: [
                self.requests,
                self.query_heads,
                self.max_extend.div_ceil(64),
            ],
        })
    }
}
