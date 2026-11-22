// SPDX-License-Identifier: MIT
//! Original PyTorch KV division/conversion and SGLang FP32 logit casting.
use super::{Invocation, Op};
use crate::qwen3::native::tensor::integer_divider;
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
fn view(v: MappedRange<'_>, bytes: u64, align: u64) -> Result<u64> {
    if bytes == 0 || v.bytes() < bytes || v.address() % align != 0 {
        return Err(Error::Bounds);
    }
    Ok(v.address())
}
fn span(rows: u32, stride: u32, columns: u32) -> Result<u64> {
    if rows == 0 || columns == 0 || stride < columns {
        return Err(Error::Bounds);
    }
    (rows as u64 - 1)
        .checked_mul(stride as u64)
        .and_then(|n| n.checked_add(columns as u64))
        .ok_or(Error::Bounds)
}
pub struct Divide {
    pub columns: u32,
    pub input_stride: u32,
    pub output_stride: u32,
}
impl Divide {
    /// The original BF16/BF16/F32 binary functor rounds its result to BF16.
    /// A separate original conversion follows. Source may be strided and
    /// output dense, avoiding a new strided FP8-copy specialization at B16.
    pub fn build(
        &self,
        rows: u32,
        input: MappedRange<'_>,
        scale: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation<656>> {
        let n = rows
            .checked_mul(self.columns)
            .filter(|&n| n > 0 && n <= i32::MAX as u32)
            .ok_or(Error::Bounds)?;
        let in_span = span(rows, self.input_stride, self.columns)?
            .checked_mul(2)
            .ok_or(Error::Bounds)?;
        let out_span = span(rows, self.output_stride, self.columns)?
            .checked_mul(2)
            .ok_or(Error::Bounds)?;
        if in_span > i32::MAX as u64 || out_span > i32::MAX as u64 {
            return Err(Error::Bounds);
        }
        let input = view(input, in_span, 2)?;
        let output = view(output, out_span, 2)?;
        let scale = view(scale, 4, 4)?;
        let flat =
            rows == 1 || self.input_stride == self.columns && self.output_stride == self.columns;
        // OffsetCalculator<3,uint32_t>: dims,25 IntDividers,25x3 byte strides.
        // The lambda then holds data[3], an empty functor, and dtype[3].
        let mut p = Invocation {
            op: Op::KvDivide,
            data: [0; 656],
            used: 656,
            grid: [n.div_ceil(512), 1, 1],
            block: [128, 1, 1],
            shared: 0,
        };
        p.word(0, n);
        p.word(8, if flat { 1 } else { 2 });
        for (dim, size) in (if flat { [n, 0] } else { [self.columns, rows] })
            .into_iter()
            .enumerate()
        {
            if size == 0 {
                continue;
            }
            for (i, v) in integer_divider(size)?.into_iter().enumerate() {
                p.word(12 + dim * 12 + i * 4, v);
            }
            let strides = if dim == 0 {
                [2, 2, 0]
            } else {
                [
                    self.output_stride.checked_mul(2).ok_or(Error::Bounds)?,
                    self.input_stride.checked_mul(2).ok_or(Error::Bounds)?,
                    0,
                ]
            };
            for (i, v) in strides.into_iter().enumerate() {
                p.word(312 + dim * 12 + i * 4, v);
            }
        }
        p.wide(616, output);
        p.wide(624, input);
        p.wide(632, scale);
        p.data[641..644].copy_from_slice(&[15, 15, 6]); // c10 BF16/BF16/Float
        Ok(p)
    }
}
pub struct Float8 {
    pub threads: u32,
    pub items_per_thread: u32,
}
impl Float8 {
    /// Original ConvertToFloat8E4M3fnOp<BF16>, vector4, over dense buffers.
    pub fn build(
        &self,
        elements: u32,
        input: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation> {
        let work = self
            .threads
            .checked_mul(self.items_per_thread)
            .filter(|&n| n > 0)
            .ok_or(Error::Bounds)?;
        if elements == 0
            || elements as u64 * 2 > i32::MAX as u64
            || self.threads == 0
            || self.threads > 1024
        {
            return Err(Error::Bounds);
        }
        let input = view(input, elements as u64 * 2, 8)?;
        let output = view(output, elements as u64, 4)?;
        let mut p = Invocation {
            op: Op::KvFloat8,
            data: [0; 96],
            used: 24,
            grid: [elements.div_ceil(work), 1, 1],
            block: [self.threads, 1, 1],
            shared: 0,
        };
        p.word(0, elements);
        p.wide(8, output);
        p.wide(16, input);
        // Empty conversion functor plus alignment padding has no live data.
        Ok(p)
    }
}
pub struct Logits {
    pub columns: u32,
    pub tile: u32,
    pub threads: u32,
    pub shared: u32,
}
impl Logits {
    /// Original softcap kernel's CAST_TO_FP32=true/APPLY_SOFTCAP=false entry.
    pub fn build(
        &self,
        rows: u32,
        input_stride: u32,
        output_stride: u32,
        input: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation> {
        if self.tile == 0
            || self.threads == 0
            || self.threads > 1024
            || input_stride > i32::MAX as u32
            || output_stride > i32::MAX as u32
        {
            return Err(Error::Bounds);
        }
        let input = view(
            input,
            span(rows, input_stride, self.columns)?
                .checked_mul(2)
                .ok_or(Error::Bounds)?,
            2,
        )?;
        let output = view(
            output,
            span(rows, output_stride, self.columns)?
                .checked_mul(4)
                .ok_or(Error::Bounds)?,
            4,
        )?;
        let flat = input_stride == self.columns && output_stride == self.columns;
        let columns = if flat {
            rows.checked_mul(self.columns).ok_or(Error::Bounds)?
        } else {
            self.columns
        };
        if columns > i32::MAX as u32 {
            return Err(Error::Bounds);
        }
        let mut p = Invocation {
            op: Op::LogitsFloat32,
            data: [0; 96],
            used: 48,
            grid: [columns.div_ceil(self.tile), if flat { 1 } else { rows }, 1],
            block: [self.threads, 1, 1],
            shared: self.shared,
        };
        p.wide(0, input);
        p.word(8, columns);
        p.word(12, if flat { columns } else { input_stride });
        p.wide(16, output);
        p.word(24, if flat { columns } else { output_stride });
        Ok(p)
    }
}
