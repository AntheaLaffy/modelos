// SPDX-License-Identifier: MIT
//! Original Flash CUTLASS BF16/F16 projection and GGUF dequant launch data.
//! No GPU implementation, allocation, upload, host wait, policy or Commit.
use super::{
    program::{self, Call, Program, Registry},
    Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        execution::Key,
        page_tables::Mapping,
        program::{overlap, Storage},
    },
    Work,
};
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
    #[allow(clippy::too_many_arguments)]
    pub fn compile_projection<'a>(
        &'a self,
        p: &Projection<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if p.rows == 0 || p.rows > self.prompt().chunk() || self.validate_work(batch)? != p.rows {
            return Err(gpu::Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.projection_calls(p, operands, &private, sink)
        })
    }
    /// Validate and emit into the SAME open recorder. Composite architecture
    /// stages reuse this, without temporary Programs or separate submissions.
    pub(super) fn projection_calls(
        &self,
        p: &Projection<'_>,
        operands: &[&Mapping],
        private: &[MappedRange<'_>],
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
        let weight_elements = u64::from(k)
            .checked_mul(u64::from(n))
            .ok_or(gpu::Error::Bounds)?;
        let half_bytes = weight_elements.checked_mul(2).ok_or(gpu::Error::Bounds)?;
        let input_bytes = strided(p.rows, p.input_stride, k, 2)?;
        let output_bytes = strided(p.rows, p.output_stride, n, 4)?;
        if p.output.bytes() < output_bytes {
            return Err(gpu::Error::Bounds);
        }
        let out = MappedRange::new(
            p.output.mapping(),
            p.output.address() - p.output.mapping().virtual_address(),
            output_bytes,
        )?;
        let check = |range: MappedRange<'_>| -> Result<()> {
            if !operands.iter().any(|&m| core::ptr::eq(m, range.mapping()))
                || private.iter().any(|&r| overlap(r, range))
            {
                return Err(gpu::Error::Invalid);
            }
            Ok(())
        };
        check(out)?;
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
                if high.bytes() < input_bytes {
                    return Err(gpu::Error::Bounds);
                }
                check(high)?;
                let weight = program::locate(operands, w.data, half_bytes)?;
                check(weight)?;
                if overlap(out, high) || overlap(out, weight) {
                    return Err(gpu::Error::Invalid);
                }
                let first = matrix(Precision::Bf16, high.address(), w.data, false)?;
                let second = if let Some(low) = low {
                    if low.bytes() < input_bytes {
                        return Err(gpu::Error::Bounds);
                    }
                    check(low)?;
                    if overlap(low, out) || overlap(low, high) {
                        return Err(gpu::Error::Invalid);
                    }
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
                if input.bytes() < input_bytes {
                    return Err(gpu::Error::Bounds);
                }
                check(input)?;
                check(scratch)?;
                let elements = u64::from(k) * u64::from(n);
                if scratch.bytes() < elements.checked_mul(2).ok_or(gpu::Error::Bounds)? {
                    return Err(gpu::Error::Bounds);
                }
                let block = (0..weights.blocks())
                    .map(|i| weights.block(i))
                    .find(|b| b.as_ref().is_ok_and(|b| b.kind == w.kind))
                    .ok_or(gpu::Error::Unsupported)?
                    .map_err(|_| gpu::Error::Invalid)?;
                if k == 0 || k % block.elements != 0 || k % 32 != 0 {
                    return Err(gpu::Error::Invalid);
                }
                let stride = u64::from(k / block.elements) * u64::from(block.bytes);
                let weight = program::locate(
                    operands,
                    w.native,
                    stride.checked_mul(u64::from(n)).ok_or(gpu::Error::Bounds)?,
                )?;
                check(weight)?;
                if [input, weight]
                    .iter()
                    .any(|&r| overlap(r, out) || overlap(r, scratch))
                    || overlap(out, scratch)
                {
                    return Err(gpu::Error::Invalid);
                }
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
