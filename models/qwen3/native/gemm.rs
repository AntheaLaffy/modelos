// SPDX-License-Identifier: MIT
//! Fresh cuBLAS CUTLASS-WMMA 16x16x128 TN/align8 arguments for Qwen linears.
//! Offsets are the witnessed 360-byte ABI, not a captured parameter template.
//! CUTLASS UniversalParamsBase and iterator parameters define the arithmetic.
use crate::models::qwen3::native::{Error, Result};

pub const WMMA_PARAMETER_BYTES: usize = 360;
pub const WMMA_DYNAMIC_SHARED: u32 = 16896;
#[derive(Clone, Copy)]
pub enum WmmaVariant {
    Tile16K128TwoStage,
    Tile32K128TwoStage,
    Tile32K64TwoStage,
    Tile16K128OneStage,
}
impl WmmaVariant {
    /// Tile and iterator facts of the loaded library entry, shared with dispatch.
    pub fn layout(self) -> (u32,u32,u32,i64,i64,[i64;8],u32,u32) {
        match self {
                Self::Tile16K128TwoStage => (
                    16,
                    16,
                    128,
                    4i64,
                    28i64,
                    [2i64, 16, -14, -14, 32, 0, 32, 32],
                    32,
                    16896,
                ),
                Self::Tile32K128TwoStage => (
                    32,
                    32,
                    128,
                    16,
                    48,
                    [2, 8, -6, -6, 32, 32, 64, 64],
                    128,
                    33792,
                ),
                Self::Tile32K64TwoStage => (
                    32,
                    32,
                    64,
                    32,
                    32,
                    [2, 8, -6, -6, 32, 32, 64, 64],
                    128,
                    17408,
                ),
                Self::Tile16K128OneStage => (
                    16,
                    16,
                    128,
                    4,
                    28,
                    [2, 16, -14, -14, 32, 0, 32, 32],
                    32,
                    8704,
                ),
            
        }
    }
}

#[repr(C)]
pub struct WmmaGemm {
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub splits: u32,
    pub input: u64,
    pub weight: u64,
    pub source: u64,
    pub output: u64,
}
pub struct WmmaLaunch {
    pub parameters: [u8; WMMA_PARAMETER_BYTES],
    pub grid: [u32; 3],
    /// This 16x16 WMMA entry has exactly one warp per CTA. Extra warps
    /// would execute the same warp tile and race its shared staging/output.
    pub block: [u32; 3],
    pub workspace_bytes: u64,
    pub dynamic_shared: u32,
}
fn word(p: &mut [u8; 360], at: usize, value: u32) {
    p[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn wide(p: &mut [u8; 360], at: usize, value: u64) {
    p[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
impl WmmaGemm {
    /// BF16 row-major X times row-major W transposed, alpha=1, beta=0.
    /// Qwen dimensions are N>=96 divisible by16, K divisible by64. Rows are
    /// selected from the live batch/prefill extent, not captured bucket IDs.
    /// Splits>1 writes BF16 partial matrices; run the matching reduction after
    /// its work fence. The owner must supply that workspace as output.
    pub fn build(&self) -> Result<WmmaLaunch> {
        self.build_variant(WmmaVariant::Tile16K128TwoStage)
    }
    pub fn build_variant(&self, variant: WmmaVariant) -> Result<WmmaLaunch> {
        let (tile_m, tile_n, tile_k, delta, steps, epilogue, threads, dynamic_shared) =
            variant.layout();
        let (m, n, k, splits) = (self.rows, self.columns, self.inner, self.splits);
        if m == 0
            || m > i32::MAX as u32
            || n < 96
            || n % 16 != 0
            || n > i32::MAX as u32
            || k == 0
            || k % 64 != 0
            || k > i32::MAX as u32
            || splits == 0
            || splits > 65535
        {
            return Err(Error::Unsupported);
        }
        for address in [self.input, self.weight, self.source, self.output] {
            if address == 0 || address & 15 != 0 || address >= 1 << 57 {
                return Err(Error::Invalid);
            }
        }
        let tiled_m = m.div_ceil(tile_m);
        let tiled_n = n.div_ceil(tile_n);
        let log = if tiled_n >= 6 {
            3
        } else if tiled_n >= 3 {
            2
        } else if tiled_n >= 2 {
            1
        } else {
            0
        };
        let swizzle = 1 << log;
        let grid_x = tiled_m.checked_mul(swizzle).ok_or(Error::Bounds)?;
        let grid_y = tiled_n.div_ceil(swizzle);
        if grid_x > i32::MAX as u32 || grid_y > 65535 {
            return Err(Error::Bounds);
        }
        let k_size = ((k as u64 + splits as u64 - 1) / splits as u64 + 63) & !63;
        let tiled_k = (k as u64 + k_size - 1) / k_size;
        let stride_d = if splits > 1 { m as u64 * n as u64 } else { 0 };
        let workspace_bytes = stride_d
            .checked_mul(tiled_k)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)?;
        let mut p = [0; 360];
        for (at, value) in [
            (0, m),
            (4, n),
            (8, k),
            (12, tiled_m),
            (16, tiled_n),
            (20, tiled_k as u32),
            (24, log),
            (28, u32::from(splits > 1)),
            (32, splits),
            (36, k_size as u32),
        ] {
            word(&mut p, at, value);
        }
        wide(&mut p, 40, stride_d);
        // Both A(row-major) and B(column-major) advance along contiguous K.
        for base in [56, 88] {
            wide(&mut p, base, k as u64);
            wide(&mut p, base + 8, (delta * k as i64) as u64);
            wide(
                &mut p,
                base + 16,
                (2 * tile_k as i64 - steps * k as i64) as u64,
            );
            wide(&mut p, base + 24, 2 * tile_k as u64);
        }
        // Epilogue row/group/cluster increments, in bytes of BF16 output.
        for base in [120, 184] {
            for (i, multiple) in epilogue.into_iter().enumerate() {
                wide(&mut p, base + i * 8, (multiple * n as i64) as u64);
            }
        }
        word(&mut p, 248, 1.0f32.to_bits());
        // The cuBLAS epilogue applies FMAX(value, threshold): QNaN is its
        // neutral (no-ReLU) threshold. Zero would clamp negative products.
        word(&mut p, 256, 0x7fc0_0000);
        // p260..264 is C++ alignment padding before the alpha_ptr at264,
        // not a BF16 bound. Leave it zero rather than import host stack bytes.
        // Host scalar mode leaves beta and inactive scalar/gather pointers0.
        for (at, address) in [
            (280, self.input),
            (288, self.weight),
            (296, self.source),
            (304, self.output),
        ] {
            wide(&mut p, at, address);
        }
        Ok(WmmaLaunch {
            parameters: p,
            grid: [grid_x, grid_y, tiled_k as u32],
            block: [threads, 1, 1],
            workspace_bytes,
            dynamic_shared,
        })
    }
}

/// The matching cuBLASLt BF16 split-K reduction, scalar host mode. The
/// companion WMMA writes partials to `output`; reduction writes `source`.
/// Its actual split count is computed from K, never copied from the request.
pub struct SplitKLaunch {
    pub parameters: [u8; 224],
    pub grid: [u32; 3],
}
impl SplitKLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        match index {
            0 => Ok(&self.parameters[..60]),
            1..=20 => Ok(&self.parameters[56 + 8 * index..64 + 8 * index]),
            _ => Err(Error::Arguments),
        }
    }
}
impl WmmaGemm {
    pub fn reduction(&self) -> Result<SplitKLaunch> {
        let wmma = self.build()?;
        if self.splits <= 1 {
            return Err(Error::Unsupported);
        }
        let stride = self.rows as u64 * self.columns as u64;
        let gy = (self.rows + 15) / 16;
        // The binary indexes partials with signed 32-bit IMAD and has a
        // 32-column x16-row block. Preserve those actual arithmetic bounds.
        if stride * wmma.grid[2] as u64 > i32::MAX as u64 || gy > 65535 {
            return Err(Error::Bounds);
        }
        let mut p = [0u8; 224];
        for (i, v) in [
            1.0f32.to_bits(),
            0,
            self.columns,
            self.rows,
            self.columns,
            self.columns,
            self.columns,
            self.columns,
            1,
            stride as u32,
            wmma.grid[2],
            0,
            0,
            0,
            1,
        ]
        .into_iter()
        .enumerate()
        {
            p[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (at, v) in [
            (64, self.output),
            (72, self.source),
            (80, self.source),
            (88, self.source),
        ] {
            p[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        // p44=0 selects inline alpha/beta at p0/p4. Device scalar pointers
        // p96/p104 stay NULL, rather than keeping unused captured host-stack
        // addresses. Optional bias/scale/aux pointers are disabled and NULL.
        Ok(SplitKLaunch {
            parameters: p,
            grid: [(self.columns + 31) / 32, gy, 1],
        })
    }
}
