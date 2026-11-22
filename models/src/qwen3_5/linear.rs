// SPDX-License-Identifier: MIT
//! Original static FP8 quantization and SM120 single-row GEMV call layouts.
//! Tensor transforms and scale values come from the original loaded Image.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
fn view(v: MappedRange<'_>, bytes: u64, align: u64) -> Result<u64> {
    if bytes == 0 || bytes > v.bytes() || v.address() % align != 0 {
        return Err(Error::Bounds);
    }
    Ok(v.address())
}
#[derive(Clone, Copy)]
pub struct Quantization {
    pub columns: u32,
    pub input_stride: u32,
    pub block_columns: u32,
    pub threads: u32,
    pub minimum_bits: u32,
    pub maximum_bits: u32,
}
impl Quantization {
    /// One CTA per row, as `_static_quant_fp8` emits. The role binding must
    /// select its BF16-input, static scale, no-repeat-scale specialization.
    /// The caller retains these views through the enclosing Step's fence.
    pub fn build(
        &self,
        rows: u32,
        input: MappedRange<'_>,
        output: MappedRange<'_>,
        scale: MappedRange<'_>,
    ) -> Result<Invocation> {
        let s = self;
        let lo = f32::from_bits(s.minimum_bits);
        let hi = f32::from_bits(s.maximum_bits);
        if rows == 0
            || s.columns == 0
            || s.columns > s.block_columns
            || s.input_stride < s.columns
            || s.input_stride > i32::MAX as u32
            || s.columns > i32::MAX as u32
            || s.threads == 0
            || s.threads > 1024
            || !lo.is_finite()
            || !hi.is_finite()
            || lo >= hi
        {
            return Err(Error::Invalid);
        }
        let input_bytes = ((rows - 1) as u64)
            .checked_mul(s.input_stride as u64)
            .and_then(|n| n.checked_add(s.columns as u64))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)?;
        let input = view(input, input_bytes, 2)?;
        let output = view(output, input_bytes / 2, 1)?;
        let scale = view(scale, 4, 4)?;
        let mut call = Invocation {
            op: Op::Fp8Quant,
            data: [0; 96],
            used: 56,
            grid: [rows, 1, 1],
            block: [s.threads, 1, 1],
            shared: 0,
        };
        call.wide(0, input);
        call.wide(8, output);
        call.wide(16, scale);
        call.word(24, s.input_stride);
        call.word(28, s.columns);
        call.word(32, s.minimum_bits);
        call.word(36, s.maximum_bits);
        // The two null Triton scratch arguments occupy offsets40 and48.
        Ok(call)
    }
}
#[derive(Clone, Copy)]
pub struct Gemv {
    pub inner: u32,
    pub columns: u32,
    pub output_tile: u32,
    pub threads: u32,
    pub shared: u32,
}
impl Gemv {
    /// Exactly one row for the source GEMV; a batched matrix uses its own
    /// selected original GEMM entry, not repeated single-row launches.
    /// `alpha` is the original post-load per-tensor product, kept as data.
    pub fn build(
        &self,
        input: MappedRange<'_>,
        weight: MappedRange<'_>,
        alpha: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation> {
        let s = self;
        if s.inner == 0
            || s.columns == 0
            || s.output_tile == 0
            || s.threads == 0
            || s.threads > 1024
        {
            return Err(Error::Invalid);
        }
        let x = view(input, s.inner as u64, 16)?;
        let w = view(
            weight,
            (s.inner as u64)
                .checked_mul(s.columns as u64)
                .ok_or(Error::Bounds)?,
            16,
        )?;
        let a = view(alpha, 4, 4)?;
        let y = view(output, s.columns as u64 * 2, 2)?;
        let mut call = Invocation {
            op: Op::Fp8Gemv,
            data: [0; 96],
            used: 32,
            grid: [
                s.columns / s.output_tile + u32::from(s.columns % s.output_tile != 0),
                1,
                1,
            ],
            block: [s.threads, 1, 1],
            shared: s.shared,
        };
        // Source entry order is output, input, weight, alpha.
        for (i, p) in [y, x, w, a].into_iter().enumerate() {
            call.wide(i * 8, p);
        }
        Ok(call)
    }
}
