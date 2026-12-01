// SPDX-License-Identifier: MIT
//! Exact original SM120 nvjet shape templates and fresh admitted tensor views.
//! The common entry binder supplies CB0's self address for inline TMA readers.
use super::{image::word, Invocation, Op};
use modelos_core::gpu::{program::{KernelRecipe, ParameterPatch}, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
const HEADER: usize = 64;
const PARAMETERS: usize = 640;
const POINTERS: [(usize, usize); 8] = [
    (0, 72),
    (0, 192),
    (1, 64),
    (1, 128),
    (2, 80),
    (2, 88),
    (3, 584),
    (4, 592),
];
#[derive(Clone, Copy)]
pub struct Template<'a> {
    data: &'a [u8],
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
impl<'a> Template<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() != HEADER + PARAMETERS
            || data.get(..8) != Some(b"MOSNVJ01")
            || word(data, 8)? != 1
            || word(data, 12)? as usize != data.len()
            || word(data, 56)? as usize != PARAMETERS
            || word(data, 60)? != 1
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            data,
            rows: word(data, 16)?,
            columns: word(data, 20)?,
            inner: word(data, 24)?,
            shared: word(data, 28)?,
            grid: [word(data, 32)?, word(data, 36)?, word(data, 40)?],
            block: [word(data, 44)?, word(data, 48)?, word(data, 52)?],
        })
    }
    /// Quantized input, original FP8 weight, BF16 output, original weight scale,
    /// original input scale. The source uses beta=0 and requires no workspace:
    /// its lone workspace load is overwritten before any register consumer.
    /// These exact source shapes are selected as templates, never interpolated.
    pub fn build(&self, views: [MappedRange<'_>; 5]) -> Result<Invocation<640, Op>> {
        KernelRecipe {
            parameters: &self.data[HEADER..],
            patches: POINTERS.map(|(operand, offset)| ParameterPatch {
                operand, offset, bytes: 0, addend: 0, alignment: 1,
            }),
            grid: self.grid, block: self.block, shared: self.shared,
        }.bind(Op::Fp8Nvjet, &views)
    }
}
