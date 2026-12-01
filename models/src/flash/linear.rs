// SPDX-License-Identifier: MIT
//! Original Flash CUTLASS BF16/F16 projection and GGUF dequant launch data.
//! No GPU implementation, allocation, upload, host wait, policy or Commit.
use super::{program::Call, Model};
use modelos_core::gpu::{self};
use modelos_core::memory::state::transfer::MappedRange;
type Result<T> = gpu::Result<T>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightId {
    Layer { layer: u32, role: u32 },
    Global { role: u32 },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Bf16,
    F16,
}
/// Original registered library indices, independent of model geometry.
pub const BF16_WIDE: u32 = 44;
pub const F16_WIDE: u32 = 45;
pub const BF16_NARROW: u32 = 46;
pub const F16_NARROW: u32 = 47;
pub struct Matrix {
    pub precision: Precision,
    pub rows: u32,
    pub columns: u32,
    pub depth: u32,
    pub input: u64,
    pub input_stride: u32,
    pub weight: u64,
    pub output: u64,
    pub output_stride: u32,
    pub accumulate: bool,
}
pub struct Launch {
    pub index: u32,
    pub parameters: [u8; 360],
    pub grid: [u32; 3],
    pub shared: u32,
}
impl Launch {
    pub(super) fn call(&self) -> Call<'_> {
        Call {
            index: self.index,
            parameters: &self.parameters,
            grid: self.grid,
            block: [128, 1, 1],
            shared: self.shared,
            cluster: None,
        }
    }
}
fn span(address: u64, bytes: u64, alignment: u64) -> Result<()> {
    if address == 0
        || bytes == 0
        || address & (alignment - 1) != 0
        || address.checked_add(bytes).is_none_or(|end| end > 1 << 57)
    {
        Err(gpu::Error::Bounds)
    } else {
        Ok(())
    }
}
fn strided(rows: u32, stride: u32, width: u32, bytes: u64) -> Result<u64> {
    if rows == 0 || width == 0 || stride < width {
        return Err(gpu::Error::Invalid);
    }
    (u64::from(rows - 1) * u64::from(stride) + u64::from(width))
        .checked_mul(bytes)
        .ok_or(gpu::Error::Bounds)
}
impl Matrix {
    /// The original library's unsplit float32 epilogue. Tensor row strides are
    /// current owner data; padding and both unused fields are canonical zero.
    pub fn build(&self) -> Result<Launch> {
        let (m, n, k) = (self.rows, self.columns, self.depth);
        let (x, w, y) = (self.input, self.weight, self.output);
        if [m, n, k].contains(&0)
            || [m, n, k, self.input_stride, self.output_stride]
                .iter()
                .any(|&v| v > i32::MAX as u32)
            || k % 8 != 0
            || self.input_stride % 8 != 0
            || self.output_stride % 4 != 0
        {
            return Err(gpu::Error::Invalid);
        }
        let input_bytes = strided(m, self.input_stride, k, 2)?;
        let output_bytes = strided(m, self.output_stride, n, 4)?;
        span(x, input_bytes, 16)?;
        span(w, u64::from(k) * u64::from(n) * 2, 16)?;
        span(y, output_bytes, 16)?;
        let narrow = n % 128 != 0;
        let (tn, asteps, bsteps, shared) = if narrow {
            (64, 24, 24, 98304)
        } else {
            (128, 24, 56, 73728)
        };
        let tm = m.div_ceil(64);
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
        let swizzle = 1u32 << log;
        let gx = tm.checked_mul(swizzle).ok_or(gpu::Error::Bounds)?;
        let mut p = [0u8; 360];
        for (at, value) in [
            (0, m),
            (4, n),
            (8, k),
            (12, tm),
            (16, tiled_n),
            (20, 1),
            (24, log),
            (32, 1),
            (36, k.div_ceil(64) * 64),
            (248, 0x3f800000),
            (252, if self.accumulate { 0x3f800000 } else { 0 }),
            (256, u32::MAX),
        ] {
            p[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (at, value) in [
            (56, i64::from(self.input_stride)),
            (64, 8 * i64::from(self.input_stride)),
            (72, 128 - asteps * i64::from(self.input_stride)),
            (80, 128),
            (88, i64::from(k)),
            (96, 8 * i64::from(k)),
            (104, 128 - bsteps * i64::from(k)),
            (112, 128),
        ] {
            p[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (i, scale) in [4i64, 8, -4, -4, 32, 128, 256, 64].into_iter().enumerate() {
            let value = scale * i64::from(self.output_stride);
            for at in [120 + 8 * i, 184 + 8 * i] {
                p[at..at + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        for (at, value) in [(280, x), (288, w), (296, y), (304, y)] {
            p[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        let index = match (self.precision, narrow) {
            (Precision::Bf16, false) => BF16_WIDE,
            (Precision::Bf16, true) => BF16_NARROW,
            (Precision::F16, false) => F16_WIDE,
            (Precision::F16, true) => F16_NARROW,
        };
        Ok(Launch {
            index,
            parameters: p,
            grid: [gx, tiled_n.div_ceil(swizzle), 1],
            shared,
        })
    }
}
/// BF16 optionally retains the low half; quantized weights use the original
/// format dequantizer and a caller-owned complete FP16 scratch matrix.
pub enum Input<'a> {
    Bf16 {
        high: MappedRange<'a>,
        low: Option<MappedRange<'a>>,
    },
    QuantizedF16 {
        input: MappedRange<'a>,
        scratch: MappedRange<'a>,
    },
}
pub struct Projection<'a> {
    pub weight: WeightId,
    pub rows: u32,
    pub input_stride: u32,
    pub output_stride: u32,
    pub input: Input<'a>,
    pub output: MappedRange<'a>,
}
impl<'image> Model<'image> {
    /// Validate and emit into the SAME open recorder. Composite architecture
    /// stages reuse this, without temporary Programs or separate submissions.
    pub(super) fn projection_calls(
        &self,
        p: &Projection<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let w = match p.weight {
            WeightId::Layer { layer, role } => weights.tensor(layer, role),
            WeightId::Global { role } => weights.global(role),
        }
        .map_err(|_| gpu::Error::Invalid)?;
        let n = w.ne1.max(1);
        let k = w.ne0;

        let matrix = |precision, x, weight, accumulate| {
            Matrix {
                precision,
                rows: p.rows,
                columns: n,
                depth: k,
                input: x,
                input_stride: p.input_stride,
                weight,
                output: p.output.address(),
                output_stride: p.output_stride,
                accumulate,
            }
            .build()
        };
        match p.input {
            Input::Bf16 { high, low } => {
                let first = matrix(Precision::Bf16, high.address(), w.data, false)?;
                let second = if let Some(low) = low {
                    Some(matrix(Precision::Bf16, low.address(), w.data, true)?)
                } else {
                    None
                };
                sink(first.call())?;
                if let Some(second) = second {
                    sink(second.call())?;
                }
                Ok(())
            }
            Input::QuantizedF16 { input, scratch } => {
                let block = (0..weights.blocks())
                    .map(|i| weights.block(i))
                    .find(|b| b.as_ref().is_ok_and(|b| b.kind == w.kind))
                    .ok_or(gpu::Error::Unsupported)?
                    .map_err(|_| gpu::Error::Invalid)?;
                if k == 0 || k % block.elements != 0 || k % 32 != 0 {
                    return Err(gpu::Error::Invalid);
                }
                let stride = u64::from(k / block.elements) * u64::from(block.bytes);

                let index = match w.kind {
                    8 => 60,
                    12 => 58,
                    13 => 59,
                    14 => 61,
                    20 => 63,
                    23 => 62,
                    _ => return Err(gpu::Error::Unsupported),
                };
                let mut args = [0u8; 56];
                for (i, v) in [
                    w.native,
                    stride,
                    0,
                    u64::from(n),
                    u64::from(k / 32),
                    u64::from(k),
                    scratch.address(),
                ]
                .into_iter()
                .enumerate()
                {
                    args[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
                }
                let groups = u64::from(n) * u64::from(k / 32);
                let grid = u32::try_from(groups.div_ceil(256)).map_err(|_| gpu::Error::Bounds)?;
                let gemm = matrix(Precision::F16, input.address(), scratch.address(), false)?;
                {
                    sink(Call {
                        index,
                        parameters: &args,
                        grid: [grid, 1, 1],
                        block: [256, 1, 1],
                        shared: 0,
                        cluster: None,
                    })?;
                    sink(gemm.call())
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn matrix(precision: Precision, rows: u32, columns: u32, accumulate: bool) -> Matrix {
        Matrix {
            precision,
            rows,
            columns,
            depth: 64,
            input: 0x1000,
            input_stride: 64,
            weight: 0x20000,
            output: 0x400000,
            output_stride: columns,
            accumulate,
        }
    }
    fn with(edit: impl FnOnce(&mut Matrix)) -> Result<Launch> {
        let mut m = matrix(Precision::Bf16, 64, 128, false);
        edit(&mut m);
        m.build()
    }
    fn word(l: &Launch, at: usize) -> u32 {
        u32::from_le_bytes(l.parameters[at..at + 4].try_into().unwrap())
    }
    #[test]
    fn library_index_follows_precision_and_column_width() {
        for (precision, columns, index) in [
            (Precision::Bf16, 256, BF16_WIDE),
            (Precision::F16, 256, F16_WIDE),
            (Precision::Bf16, 192, BF16_NARROW),
            (Precision::F16, 192, F16_NARROW),
        ] {
            let l = matrix(precision, 64, columns, false).build().unwrap();
            assert_eq!(l.index, index);
        }
        let wide = matrix(Precision::Bf16, 64, 256, false).build().unwrap();
        let narrow = matrix(Precision::Bf16, 64, 192, false).build().unwrap();
        assert_eq!((wide.shared, narrow.shared), (73728, 98304));
    }
    #[test]
    fn grid_tiles_rows_by_64_and_columns_by_tile_width() {
        let l = matrix(Precision::Bf16, 65, 128, false).build().unwrap();
        assert_eq!((word(&l, 0), word(&l, 4), word(&l, 8)), (65, 128, 64));
        assert_eq!((word(&l, 12), word(&l, 16)), (2, 1));
        assert_eq!(l.grid, [2, 1, 1]);
        // Six column tiles swizzle by eight: grid x multiplies, grid y divides.
        let l = matrix(Precision::Bf16, 64, 768, false).build().unwrap();
        assert_eq!(word(&l, 16), 6);
        assert_eq!(word(&l, 24), 3);
        assert_eq!(l.grid, [8, 1, 1]);
    }
    #[test]
    fn accumulate_selects_beta_and_addresses_are_recorded() {
        let first = matrix(Precision::Bf16, 64, 128, false).build().unwrap();
        let second = matrix(Precision::Bf16, 64, 128, true).build().unwrap();
        assert_eq!((word(&first, 248), word(&first, 252)), (0x3f800000, 0));
        assert_eq!(word(&second, 252), 0x3f800000);
        assert_eq!(
            u64::from_le_bytes(first.parameters[280..288].try_into().unwrap()),
            0x1000
        );
        assert_eq!(
            u64::from_le_bytes(first.parameters[304..312].try_into().unwrap()),
            0x400000
        );
        let call = first.call();
        assert_eq!((call.block, call.index), ([128, 1, 1], first.index));
    }
    #[test]
    fn shapes_and_spans_outside_the_kernel_contract_are_rejected() {
        assert!(with(|_| {}).is_ok());
        let invalid: [fn(&mut Matrix); 7] = [
            |m| m.rows = 0,
            |m| m.columns = 0,
            |m| m.depth = 60,
            |m| m.input_stride = 68,
            |m| m.output_stride = 130,
            |m| m.input_stride = 32,
            |m| m.depth = u32::MAX - 7,
        ];
        for edit in invalid {
            assert_eq!(with(edit).err(), Some(gpu::Error::Invalid));
        }
        let bounds: [fn(&mut Matrix); 4] = [
            |m| m.input = 0,
            |m| m.weight = 0x20008,
            |m| m.output = 0x400004,
            |m| m.output = 1 << 57,
        ];
        for edit in bounds {
            assert_eq!(with(edit).err(), Some(gpu::Error::Bounds));
        }
    }
}
