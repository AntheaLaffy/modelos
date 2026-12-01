// SPDX-License-Identifier: MIT
//! Original PyTorch KV division/conversion and SGLang FP32 logit casting.
use super::{Invocation, Op};
use super::gate::frame;
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;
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
        recipe: &Recipe<'_>,
        rows: u32,
        input: MappedRange<'_>,
        scale: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation<656, Op>> {
        let args = [rows.into(), self.columns.into(), self.input_stride.into(), self.output_stride.into()];
        let grid = [(rows * self.columns).div_ceil(512), 1, 1];
        frame(recipe, b"kv_divide", Op::KvDivide, &args, &[output, input, scale], (grid, [128, 1, 1], 0))
    }
}
pub struct Float8 {
    pub threads: u32,
    pub items_per_thread: u32,
}
impl Float8 {
    /// Original ConvertToFloat8E4M3fnOp<BF16>, vector4, over dense buffers.
    pub fn build(&self, recipe: &Recipe<'_>, elements: u32, input: MappedRange<'_>, output: MappedRange<'_>) -> Result<Invocation<96, Op>> {
        let grid = [elements.div_ceil(self.threads * self.items_per_thread), 1, 1];
        frame(recipe, b"float8", Op::KvFloat8, &[elements.into()], &[output, input], (grid, [self.threads, 1, 1], 0))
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
        recipe: &Recipe<'_>,
        rows: u32,
        input_stride: u32,
        output_stride: u32,
        input: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation<96, Op>> {
        let flat = input_stride == self.columns && output_stride == self.columns;
        let columns = if flat { rows * self.columns } else { self.columns };
        let (input_stride, output_stride) = if flat { (columns, columns) } else { (input_stride, output_stride) };
        let grid = [columns.div_ceil(self.tile), if flat { 1 } else { rows }, 1];
        let args = [columns.into(), input_stride.into(), output_stride.into()];
        frame(recipe, b"logits_cast", Op::LogitsFloat32, &args, &[input, output], (grid, [self.threads, 1, 1], self.shared))
    }
}
