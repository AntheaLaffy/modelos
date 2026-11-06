// SPDX-License-Identifier: MIT
//! Unmodified SGLang Triton causal extend-attention ABI: BF16 Q16/KV8,
//! head128, PAGE_SIZE1, block64x128, prefix and new-token stages enabled.
//! The owner supplies each current Request's query/prefix indptr and slots.
use crate::{Error, Result};
#[repr(C)]
pub struct ExtendAttention {
    pub rows: u32,
    pub requests: u32,
    pub max_extend: u32,
    pub new_kv_stride: u32,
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
        if self.rows == 0
            || self.rows > i32::MAX as u32 / 4096
            || self.requests == 0
            || self.requests > 64
            || self.requests > self.rows
            || self.max_extend == 0
            || self.max_extend > self.rows
            || self.max_extend > 65535 * 64
            || self.new_kv_stride < 1024
            || self.new_kv_stride % 128 != 0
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
            0x3db504f3,
            1f32.to_bits(),
            1f32.to_bits(),
            2,
            4096,
            128,
            self.new_kv_stride,
            128,
            self.new_kv_stride,
            128,
            2048,
            128,
            0,
            0,
            1024,
            128,
            1024,
            128,
            1024,
            1024,
            1024,
            1024,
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
            grid: [self.requests, 16, self.max_extend.div_ceil(64)],
        })
    }
}
