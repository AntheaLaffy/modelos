// SPDX-License-Identifier: MIT
//! Original SM120 blockscaled parameter templates and named operand views.
//! CUTLASS defines the descriptor geometry; the Image producer removes host
//! padding and addresses. This leaf only relocates the six explicit operands.
use super::{image::{wide, word}, Invocation, Op};
use modelos_core::gpu::{program::{KernelRecipe, ParameterPatch}, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

const HEADER: usize = 88;
const PATCH_BYTES: usize = 16;
/// By-value parameter extent of the original SM120 blockscaled entry ABI.
pub const PARAMETER_BYTES: usize = 2304;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub tile: [u32; 3],
    pub swapped: bool,
}
pub struct Template<'a> {
    recipe: KernelRecipe<'a, 6>,
    shape: Shape,
}
pub struct Operands<'a> {
    pub input: MappedRange<'a>,
    pub weight: MappedRange<'a>,
    pub input_scale: MappedRange<'a>,
    pub weight_scale: MappedRange<'a>,
    pub alpha: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
impl<'a> Template<'a> {
    /// Model-private metadata carried as Image data, not another Image or
    /// runtime format. The source producer owns the kernel specialization.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSFP4P1"[..]) || word(data, 8)? != 1 {
            return Err(Error::Invalid);
        }
        if data.len() != HEADER + 6 * PATCH_BYTES + PARAMETER_BYTES {
            return Err(Error::Bounds);
        }
        let parameters_at = HEADER + 6 * PATCH_BYTES;
        let triple = |at| -> Result<[u32; 3]> {
            Ok([word(data, at)?, word(data, at + 4)?, word(data, at + 8)?])
        };
        let dims = triple(32)?;
        let tile = triple(44)?;
        let swap = word(data, 56)?;
        let grid = triple(60)?;
        let block = triple(72)?;
        let parameters = &data[parameters_at..];
        let mut patches = [ParameterPatch { operand: 0, offset: 0, bytes: 0, addend: 0, alignment: 1 }; 6];
        for i in 0..6 {
            let at = HEADER + i * PATCH_BYTES;
            let role = word(data, at)? as usize;
            *patches.get_mut(role).ok_or(Error::Bounds)? = ParameterPatch {
                operand: role,
                offset: word(data, at + 4)? as usize,
                bytes: wide(data, at + 8)?,
                addend: 0,
                alignment: if role == 4 { 4 } else { 16 },
            };
        }
        Ok(Self {
            recipe: KernelRecipe { parameters, patches, grid, block, shared: word(data, 84)? },
            shape: Shape {
                rows: dims[0],
                columns: dims[1],
                inner: dims[2],
                tile,
                swapped: swap != 0,
            },
        })
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    /// Views borrow the one owner's mappings. Their allocations and the Image
    /// entry must remain retained by the enclosing Step through its fence.
    /// Geometry is unchanged; a different shape selects its own original entry.
    pub fn bind(&self, operands: Operands<'_>) -> Result<Invocation<PARAMETER_BYTES, Op>> {
        let views = [
            operands.input,
            operands.weight,
            operands.input_scale,
            operands.weight_scale,
            operands.alpha,
            operands.output,
        ];
        self.recipe.bind(Op::Fp4Gemm, &views)
    }
}
