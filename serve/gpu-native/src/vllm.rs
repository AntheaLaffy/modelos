// SPDX-License-Identifier: MIT
//! CPU argument construction for unchanged vLLM production entries.
//! No device code, captured address replay, or runtime kernel selection.
use crate::{Error, Result};

pub const FLASH_KV_ENTRY: &str = "_ZN4vllm30reshape_and_cache_flash_kernelI13__nv_bfloat16S1_LNS_18Fp8KVCacheDataTypeE0EEEvPKT_S5_PT0_S7_PKlllllliiiPKfSB_i";
pub const SILU_ENTRY: &str = "triton_poi_fused_mul_silu_slice_1";
pub const SILU_CUBIN_SHA256: &str =
    "f209bc95fb30952ca0be17cb4834d98f722e7d83231bd3c1a882498d3156c532";
pub const RMS0_ENTRY: &str = "triton_red_fused_fused_add_rms_norm_0";
pub const RMS0_CUBIN_SHA256: &str =
    "0d0d2a7cefa464ee613011c812907deea506f4e053d2d567a4f2ab9cfe21ac25";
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
    // ELF parameter extent ends with i32 at112:116. Host aggregate/capture
    // alignment to120 is NOT part of the original entry's flat parameter ABI.
    pub parameters: [u8; 116],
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
        let mut p = [0u8; 116];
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

/// Arguments for the pinned original Qwen3-8B Inductor entries above.
/// Scratch/profile pointers are unused and NULL in these admitted entries.
/// The owner must match both symbol and cubin SHA before dispatch.
pub struct TritonLaunch {
    pub parameters: [u8; 64],
    pub ranges: [[u32; 2]; 8],
    pub count: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl TritonLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        if index >= self.count as usize {
            return Err(Error::Arguments);
        }
        let &[at, size] = self.ranges.get(index).ok_or(Error::Arguments)?;
        let end = at.checked_add(size).ok_or(Error::Bounds)?;
        self.parameters
            .get(at as usize..end as usize)
            .ok_or(Error::Bounds)
    }
}

/// Packed BF16 gate/up rows, each with the original entry's 12288 channels.
/// Input/output require complete distinct leases; this only builds arguments.
#[derive(Clone, Copy)]
pub struct SiluMul {
    pub rows: u32,
    pub gate_up: u64,
    pub output: u64,
}
impl SiluMul {
    pub fn build(&self) -> Result<TritonLaunch> {
        let elements = u64::from(self.rows) * 12288;
        if elements == 0 || elements > i32::MAX as u64 {
            return Err(Error::Invalid);
        }
        extent(self.gate_up, elements * 4, 16)?;
        extent(self.output, elements * 2, 16)?;
        let mut p = [0u8; 64];
        p[..8].copy_from_slice(&self.gate_up.to_le_bytes());
        p[8..16].copy_from_slice(&self.output.to_le_bytes());
        p[16..20].copy_from_slice(&(elements as u32).to_le_bytes());
        Ok(TritonLaunch {
            parameters: p,
            ranges: [
                [0, 8],
                [8, 8],
                [16, 4],
                [24, 8],
                [32, 8],
                [0, 0],
                [0, 0],
                [0, 0],
            ],
            count: 5,
            grid: [elements.div_ceil(512) as u32, 1, 1],
            block: [256, 1, 1],
            dynamic_shared: 0,
        })
    }
}

/// Four original BF16 buffer operands for RMS0_ENTRY, in its exact ABI order.
/// Operand2 is its 4096-element weight. Operands0/1/3 span rows*4096 elements.
/// The owner retains the producer's aliases, mutations and state versions;
/// this descriptor neither allocates buffers nor changes those side effects.
#[derive(Clone, Copy)]
pub struct RmsNorm0 {
    pub rows: u32,
    pub operands: [u64; 4],
}
impl RmsNorm0 {
    pub fn build(&self) -> Result<TritonLaunch> {
        let elements = u64::from(self.rows) * 4096;
        if elements == 0 || elements > i32::MAX as u64 {
            return Err(Error::Invalid);
        }
        let mut p = [0u8; 64];
        for (index, &pointer) in self.operands.iter().enumerate() {
            extent(
                pointer,
                if index == 2 { 4096 * 2 } else { elements * 2 },
                16,
            )?;
            p[index * 8..index * 8 + 8].copy_from_slice(&pointer.to_le_bytes());
        }
        p[32..36].copy_from_slice(&self.rows.to_le_bytes());
        p[36..40].copy_from_slice(&4096u32.to_le_bytes());
        Ok(TritonLaunch {
            parameters: p,
            ranges: [
                [0, 8],
                [8, 8],
                [16, 8],
                [24, 8],
                [32, 4],
                [36, 4],
                [40, 8],
                [48, 8],
            ],
            count: 8,
            grid: [self.rows, 1, 1],
            block: [256, 1, 1],
            dynamic_shared: 32,
        })
    }
}
