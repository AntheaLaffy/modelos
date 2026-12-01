// SPDX-License-Identifier: MIT
//! Original static FP8 quantization and SM120 single-row GEMV call layouts.
//! Tensor transforms and scale values come from the original loaded Image.
use super::{Invocation, Op};
use super::gate::frame;
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;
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
        recipe: &Recipe<'_>,
        rows: u32,
        input: MappedRange<'_>,
        output: MappedRange<'_>,
        scale: MappedRange<'_>,
    ) -> Result<Invocation<96, Op>> {
        let args = [self.input_stride, self.columns, self.minimum_bits, self.maximum_bits].map(i64::from);
        frame(recipe, b"fp8_quant", Op::Fp8Quant, &args, &[input, output, scale], ([rows, 1, 1], [self.threads, 1, 1], 0))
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
        recipe: &Recipe<'_>,
        input: MappedRange<'_>,
        weight: MappedRange<'_>,
        alpha: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation<96, Op>> {
        // Source entry order is output, input, weight, alpha.
        let grid = [self.columns.div_ceil(self.output_tile), 1, 1];
        frame(recipe, b"fp8_gemv", Op::Fp8Gemv, &[], &[output, input, weight, alpha], (grid, [self.threads, 1, 1], self.shared))
    }
}
