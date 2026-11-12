// SPDX-License-Identifier: MIT
//! CPU argument construction for unchanged vLLM production entries.
//! No device code, captured address replay, or runtime kernel selection.
use crate::{Error, Result};

pub const FLASH_KV_ENTRY: &str = "_ZN4vllm30reshape_and_cache_flash_kernelI13__nv_bfloat16S1_LNS_18Fp8KVCacheDataTypeE0EEEvPKT_S5_PT0_S7_PKlllllliiiPKfSB_i";
pub const FLASH_KV_RANGES: [[u32; 2]; 16] = [
    [0, 8],
    [8, 8],
    [16, 8],
    [24, 8],
    [32, 8],
    [40, 8],
    [48, 8],
    [56, 8],
    [64, 8],
    [72, 8],
    [80, 4],
    [84, 4],
    [88, 4],
    [96, 8],
    [104, 8],
    [112, 4],
];

/// BF16 input views and LBNHC cache with interleaved K/V head vectors.
/// Strides are in elements. The owner supplies valid object extents/leases,
/// and i64 slots that are negative for padding or index allocated cache blocks.
/// This descriptor does not inspect device slot contents or allocate KV.
#[derive(Clone, Copy)]
pub struct FlashKvCache {
    pub rows: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub key: u64,
    pub value: u64,
    pub cache: u64,
    pub slots: u64,
    pub key_stride: u64,
    pub value_stride: u64,
    pub k_scale: u64,
    pub v_scale: u64,
}

pub struct FlashKvLaunch {
    pub parameters: [u8; 120],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl FlashKvLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        let &[at, size] = FLASH_KV_RANGES.get(index).ok_or(Error::Arguments)?;
        Ok(&self.parameters[at as usize..(at + size) as usize])
    }
}

fn extent(pointer: u64, bytes: u64, alignment: u64) -> Result<()> {
    if pointer == 0 || pointer & (alignment - 1) != 0 {
        return Err(Error::Invalid);
    }
    if pointer.checked_add(bytes).ok_or(Error::Bounds)? > 1 << 57 {
        return Err(Error::Bounds);
    }
    Ok(())
}

impl FlashKvCache {
    /// Matches vLLM 5df63a720 csrc/cache_kernels.cu's auto/BF16 launch.
    /// LBNHC uses block/page/head strides, not SGLang's PAGE_SIZE=1 layout.
    /// Scale pointers are retained, with kv_scale_stride=0; this entry's auto
    /// specialization does not apply quantization. Use only FLASH_KV_ENTRY.
    pub fn build(&self) -> Result<FlashKvLaunch> {
        if self.rows == 0
            || self.rows > i32::MAX as u32
            || self.kv_heads == 0
            || self.kv_heads > i32::MAX as u32
            || self.head_dim == 0
            || self.head_dim > i32::MAX as u32
            || self.block_size == 0
            || self.block_size > i32::MAX as u32
        {
            return Err(Error::Invalid);
        }
        let width = u64::from(self.kv_heads) * u64::from(self.head_dim);
        if width > i32::MAX as u64 {
            return Err(Error::Bounds);
        }
        for (pointer, stride) in [(self.key, self.key_stride), (self.value, self.value_stride)] {
            if stride < width || stride > i64::MAX as u64 {
                return Err(Error::Invalid);
            }
            let elements = u64::from(self.rows - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(width))
                .ok_or(Error::Bounds)?;
            extent(pointer, elements.checked_mul(2).ok_or(Error::Bounds)?, 16)?;
        }
        let head_stride = 2 * u64::from(self.head_dim);
        let page_stride = 2 * width;
        let block_stride = page_stride
            .checked_mul(u64::from(self.block_size))
            .ok_or(Error::Bounds)?;
        extent(
            self.cache,
            block_stride.checked_mul(2).ok_or(Error::Bounds)?,
            16,
        )?;
        extent(self.slots, u64::from(self.rows) * 8, 8)?;
        for pointer in [self.k_scale, self.v_scale] {
            extent(pointer, 4, 4)?;
        }
        let mut p = [0u8; 120];
        for (at, value) in [
            (0, self.key),
            (8, self.value),
            (16, self.cache),
            (24, self.cache + 2 * u64::from(self.head_dim)),
            (32, self.slots),
            (40, block_stride),
            (48, page_stride),
            (56, head_stride),
            (64, self.key_stride),
            (72, self.value_stride),
            (96, self.k_scale),
            (104, self.v_scale),
        ] {
            p[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (at, value) in [
            (80, self.kv_heads),
            (84, self.head_dim),
            (88, self.block_size),
        ] {
            p[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        Ok(FlashKvLaunch {
            parameters: p,
            grid: [self.rows, 1, 1],
            block: [width.min(512) as u32, 1, 1],
            dynamic_shared: 0,
        })
    }
}
