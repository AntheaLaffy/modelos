// SPDX-License-Identifier: MIT
//! Original cuBLAS FP8 XMMA shape templates and required workspace reset.
//! Every address comes from the one owner's mappings. Scalar/live-field
//! provenance belongs to the Image's original SASS/ELF producer.
use super::{image::{wide, word}, Invocation, Op};
use modelos_core::gpu::{
    program::{KernelBinding, KernelRecipe, ParameterPatch, Sequence},
    Error, Result,
};
use modelos_core::memory::state::transfer::MappedRange;
const HEADER: usize = 92;
const PATCH_BYTES: usize = 24;
pub const PARAMETER_BYTES: usize = 736;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
}
pub struct Template<'a> {
    recipe: KernelRecipe<'a, 9>,
    shape: Shape,
    workspace_bytes: u64,
    reset_offset: u64,
    reset_bytes: u32,
}
pub struct Operands<'a> {
    pub input: MappedRange<'a>,
    pub weight: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub input_scale: MappedRange<'a>,
    pub weight_scale: MappedRange<'a>,
    pub workspace: MappedRange<'a>,
    /// Immutable zero bytes retained by the same Step, initialized by its
    /// Image/data owner. They may not alias writable operands/private storage.
    pub zeros: MappedRange<'a>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reset {
    pub source: u64,
    pub destination: u64,
    pub bytes: u32,
}
pub struct Call {
    pub invocation: Invocation<PARAMETER_BYTES, Op>,
    pub reset: Reset,
}
impl<'a> Template<'a> {
    /// Model-private template metadata, carried in the existing Image. It
    /// contains no captured VA; all nine known address sites are normalized.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSF8P01"[..]) || word(data, 8)? != 1 {
            return Err(Error::Invalid);
        }
        let at = HEADER + 9 * PATCH_BYTES;
        if data.len() != at + PARAMETER_BYTES {
            return Err(Error::Bounds);
        }
        let shape = Shape { rows: word(data, 32)?, columns: word(data, 36)?, inner: word(data, 40)? };
        let grid = [word(data, 44)?, word(data, 48)?, word(data, 52)?];
        let block = [word(data, 56)?, word(data, 60)?, word(data, 64)?];
        let mut patches = [ParameterPatch { operand: 0, offset: 0, bytes: 0, addend: 0, alignment: 1 }; 9];
        for (i, patch) in patches.iter_mut().enumerate() {
            let p = HEADER + i * PATCH_BYTES;
            let operand = word(data, p)? as usize;
            *patch = ParameterPatch {
                operand,
                offset: word(data, p + 4)? as usize,
                bytes: wide(data, p + 8)?,
                addend: wide(data, p + 16)?,
                alignment: if operand == 3 || operand == 4 { 4 } else { 16 },
            };
        }
        Ok(Self {
            recipe: KernelRecipe { parameters: &data[at..], patches, grid, block, shared: word(data, 68)? },
            shape,
            workspace_bytes: wide(data, 76)?,
            reset_offset: wide(data, 84)?,
            reset_bytes: word(data, 72)?,
        })
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }
    /// Caller retains every operand through completion and excludes physical
    /// aliases with zeros, commands and code, as the common recorder requires.
    pub fn bind(&self, b: Operands<'_>) -> Result<Call> {
        if b.zeros.bytes() < self.reset_bytes as u64 {
            return Err(Error::Bounds);
        }
        let zeros = b.zeros.address();
        let workspace = b.workspace.address();
        let views = [
            b.input,
            b.weight,
            b.output,
            b.input_scale,
            b.weight_scale,
            b.workspace,
        ];
        let invocation = self.recipe.bind(Op::Fp8Gemm, &views)?;
        Ok(Call {
            invocation,
            reset: Reset {
                source: zeros,
                destination: workspace
                    .checked_add(self.reset_offset)
                    .ok_or(Error::Bounds)?,
                bytes: self.reset_bytes,
            },
        })
    }
}
impl Call {
    /// Match the original zero-fill footprint before the XMMA entry, using
    /// the existing ordered copy path. No GPU kernel, queue or owner is added.
    pub fn record(&self, entry: &KernelBinding<'_>, sequence: &mut Sequence<'_>) -> Result<()> {
        if entry.resources().parameter_bytes as usize != PARAMETER_BYTES {
            return Err(Error::Arguments);
        }
        sequence.copy(self.reset.source, self.reset.destination, self.reset.bytes, None)?;
        self.invocation.record(entry, sequence)
    }
}
