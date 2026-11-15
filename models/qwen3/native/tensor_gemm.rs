// SPDX-License-Identifier: MIT
//! Source CUTLASS tensor-op Params for ordinary cuBLAS BF16 linears.
//! UniversalParamsBase and iterator constructors define every live field.
use crate::models::qwen3::native::{Error, Result};
#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Kind {
    Qkv,
    Output,
    GateUp,
    Down,
}
#[derive(Clone, Copy)]
pub enum Variant {
    Tile128x128K32FourStage,
    Tile256x128K32ThreeStage,
    Tile64x64K32TenStage,
    Tile64x64K64SixStage,
    Tile64x64K32SixStage,
    Tile128x64K64ThreeStage,
    Tile128x64K32SixStage,
    Tile64x128K64ThreeStage,
    Tile128x256K32ThreeStage,
    Tile64x256K32FourStage,
}
impl Variant {
    /// Tile and iterator facts of the loaded library entry, shared with dispatch.
    pub fn layout(self) -> (u32,u32,u32,i64,i64,[i64;8],u32,u32) {
        match self {
            Self::Tile128x128K32FourStage => (
                128u32,
                128u32,
                32u32,
                48i64,
                48i64,
                [2i64, 4, -2, -2, 16, 128, 256, 32],
                128,
                65536,
            ),
            Self::Tile256x128K32ThreeStage => (
                256,
                128,
                32,
                16,
                48,
                [2, 4, 2, 2, 16, 128, 256, 32],
                256,
                73728,
            ),
            Self::Tile64x64K32TenStage => (
                64,
                64,
                32,
                16,
                16,
                [2, 8, 2, 2, 16, 64, 128, 32],
                128,
                81920,
            ),
            Self::Tile64x64K64SixStage => (
                64,
                64,
                64,
                24,
                24,
                [2, 8, 2, 2, 16, 64, 128, 32],
                128,
                98304,
            ),
            Self::Tile64x64K32SixStage => (
                64,
                64,
                32,
                16,
                16,
                [2, 8, 2, 2, 16, 64, 128, 32],
                128,
                49152,
            ),
            Self::Tile128x64K64ThreeStage => (
                128,
                64,
                64,
                24,
                56,
                [2, 4, -2, -2, 16, 64, 128, 32],
                128,
                73728,
            ),
            Self::Tile128x64K32SixStage => (
                128,
                64,
                32,
                16,
                48,
                [2, 4, -2, -2, 16, 64, 128, 32],
                128,
                73728,
            ),
            Self::Tile64x128K64ThreeStage => (
                64,
                128,
                64,
                56,
                24,
                [2, 8, 2, 2, 16, 128, 256, 32],
                128,
                73728,
            ),
            Self::Tile64x256K32FourStage => (
                64, 256, 32, 112, 16,
                [2, 8, -6, -6, 16, 384, 512, 64],
                128, 81920,
            ),
            Self::Tile128x256K32ThreeStage => (
                128,
                256,
                32,
                48,
                16,
                [2, 4, -2, -2, 16, 384, 512, 64],
                256,
                73728,
            ),
        
        }
    }
}

#[repr(C)]
pub struct TensorGemm {
    pub kind: Kind,
    pub rows: u32,
    pub input: u64,
    pub weight: u64,
    pub output: u64,
}
pub struct TensorMatrix {
    pub variant: Variant,
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub splits: u32,
    pub input: u64,
    pub weight: u64,
    pub source: u64,
    pub output: u64,
    /// Nonzero selects serial split-K into output, with owner-zeroed GPU
    /// semaphores. Zero selects the ordinary parallel partials/reduction.
    pub semaphore: u64,
}
pub struct TensorLaunch {
    pub parameters: [u8; 440],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
    pub workspace_bytes: u64,
    pub semaphore_bytes: u64,
}
fn word(p: &mut [u8; 440], at: usize, v: u32) {
    p[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn wide(p: &mut [u8; 440], at: usize, v: i64) {
    p[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
impl TensorGemm {
    pub fn build(&self) -> Result<TensorLaunch> {
        let (n, k, variant) = match self.kind {
            Kind::Qkv => (4096, 1024, Variant::Tile128x128K32FourStage),
            Kind::Output => (1024, 2048, Variant::Tile64x64K32TenStage),
            Kind::GateUp => (6144, 1024, Variant::Tile256x128K32ThreeStage),
            Kind::Down => (1024, 3072, Variant::Tile64x64K64SixStage),
        };
        TensorMatrix {
            variant,
            rows: self.rows,
            columns: n,
            inner: k,
            splits: 1,
            input: self.input,
            weight: self.weight,
            source: self.output,
            output: self.output,
            semaphore: 0,
        }
        .build()
    }
}
impl TensorMatrix {
    /// BF16 X times W-transpose, alpha1/beta0. Split-K writes BF16 partials;
    /// run the matching source reduction after its GPU fence. The owner holds
    /// every complete input/output/workspace extent through the final release.
    pub fn build(&self) -> Result<TensorLaunch> {
        // Name dimensions are cuBLAS N x M. Entries use CUTLASS row-major A,
        // column-major B, eight-element accesses and source output thread maps.
        let (tn, tm, tk, step_a, step_b, epi, threads, shared) = self.variant.layout();
        let (m, n, k, splits) = (self.rows, self.columns, self.inner, self.splits);
        if m == 0
            || n < 96
            || n % 16 != 0
            || k == 0
            || k % 64 != 0
            || splits == 0
            || splits > 65535
            || u64::from(m) * u64::from(n) > i32::MAX as u64
            || u64::from(m) * u64::from(k) > i32::MAX as u64
            || u64::from(n) * u64::from(k) > i32::MAX as u64
        {
            return Err(Error::Invalid);
        }
        for p in [self.input, self.weight, self.source, self.output] {
            if p == 0 || p & 15 != 0 || p >= 1 << 57 {
                return Err(Error::Invalid);
            }
        }
        let tiled_m = m.div_ceil(tm);
        let tiled_n = n.div_ceil(tn);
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
        let k_size = (u64::from(k).div_ceil(u64::from(splits)) + 63) & !63;
        let tiled_k = u64::from(k).div_ceil(k_size);
        let serial = self.semaphore != 0;
        if serial && (splits <= 1 || self.semaphore & 3 != 0 || self.semaphore >= 1 << 57) {
            return Err(Error::Invalid);
        }
        let stride = if splits > 1 && !serial {
            u64::from(m) * u64::from(n)
        } else {
            0
        };
        if tiled_n.div_ceil(swizzle) > 65535
            || tiled_k > 65535
            || stride * tiled_k > i32::MAX as u64
        {
            return Err(Error::Bounds);
        }
        let mut p = [0u8; 440];
        for (at, v) in [
            (0, m),
            (4, n),
            (8, k),
            (12, tiled_m),
            (16, tiled_n),
            (20, tiled_k as u32),
            (24, log),
            (28, u32::from(splits > 1 && !serial)),
            (32, splits),
            (36, k_size as u32),
        ] {
            word(&mut p, at, v);
        }
        wide(&mut p, 40, stride as i64);
        wide(&mut p, 48, self.semaphore as i64);
        for (base, steps) in [(56, step_a), (88, step_b)] {
            for (off, v) in [
                (0, i64::from(k)),
                (8, i64::from(k) * if tk == 32 { 16 } else { 8 }),
                (16, 2 * i64::from(tk) - steps * i64::from(k)),
                (24, 2 * i64::from(tk)),
            ] {
                wide(&mut p, base + off, v);
            }
        }
        for base in [120, 184] {
            for (i, multiple) in epi.into_iter().enumerate() {
                wide(&mut p, base + 8 * i, multiple * i64::from(n));
            }
        }
        // Neutral (no-ReLU) BF16 QNaN bound, scalar host alpha1/beta0. All
        // inactive device scalar/batch/gather modes and pointers stay zero.
        word(&mut p, 312, 1f32.to_bits());
        word(&mut p, 336, 0x7fff);
        for (i, address) in [self.input, self.weight, self.source, self.output]
            .into_iter()
            .enumerate()
        {
            p[344 + 8 * i..352 + 8 * i].copy_from_slice(&address.to_le_bytes());
        }
        Ok(TensorLaunch {
            parameters: p,
            grid: [tiled_m * swizzle, tiled_n.div_ceil(swizzle), tiled_k as u32],
            block: [threads, 1, 1],
            dynamic_shared: shared,
            workspace_bytes: stride * tiled_k * 2,
            semaphore_bytes: if serial {
                u64::from(tiled_m) * u64::from(tiled_n) * 4
            } else {
                0
            },
        })
    }
}
