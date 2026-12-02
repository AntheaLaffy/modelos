// SPDX-License-Identifier: MIT
//! Original cuBLAS FP8 XMMA shape templates and required workspace reset.
//! Every address comes from the one owner's mappings. Scalar/live-field
//! provenance belongs to the Image's original SASS/ELF producer.
use super::{image::{wide, word}, Invocation, Op};
use modelos_core::gpu::{
    program::{KernelRecipe, ParameterPatch, Sequence},
    Error, Result,
};
use modelos_core::image::modules::Entry;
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
    pub fn record(&self, entry: &Entry<'_>, sequence: &mut Sequence<'_>) -> Result<()> {
        sequence.copy(self.reset.source, self.reset.destination, self.reset.bytes, None)?;
        self.invocation.record(entry, sequence)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::{vec, vec::Vec};

    fn put(data: &mut [u8], at: usize, v: u32) {
        data[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_wide(data: &mut [u8], at: usize, v: u64) {
        data[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn image() -> Vec<u8> {
        let mut d = vec![0u8; HEADER + 9 * PATCH_BYTES + PARAMETER_BYTES];
        d[..8].copy_from_slice(b"MOSF8P01");
        put(&mut d, 8, 1);
        for (at, v) in [(32, 64), (36, 128), (40, 256), (44, 2), (48, 3), (52, 4), (56, 32), (60, 5), (64, 6), (68, 4096), (72, 512)] {
            put(&mut d, at, v);
        }
        put_wide(&mut d, 76, 1 << 20);
        put_wide(&mut d, 84, 2048);
        for i in 0..9 {
            let p = HEADER + i * PATCH_BYTES;
            put(&mut d, p, i as u32);
            put(&mut d, p + 4, 8 * i as u32);
            put_wide(&mut d, p + 8, 8);
            put_wide(&mut d, p + 16, 100 + i as u64);
        }
        d
    }

    #[test]
    fn parse_reads_shape_geometry_workspace_and_patches() {
        let d = image();
        let t = Template::parse(&d).unwrap();
        assert_eq!(t.shape(), Shape { rows: 64, columns: 128, inner: 256 });
        assert_eq!(t.workspace_bytes(), 1 << 20);
        assert_eq!((t.reset_offset, t.reset_bytes), (2048, 512));
        assert_eq!((t.recipe.grid, t.recipe.block, t.recipe.shared), ([2, 3, 4], [32, 5, 6], 4096));
        assert_eq!(t.recipe.parameters.len(), PARAMETER_BYTES);
        for (i, p) in t.recipe.patches.iter().enumerate() {
            assert_eq!((p.operand, p.offset, p.bytes, p.addend), (i, 8 * i, 8, 100 + i as u64));
            // Only the two scale operands are four-byte aligned.
            assert_eq!(p.alignment, if i == 3 || i == 4 { 4 } else { 16 });
        }
    }

    #[test]
    fn parse_rejects_a_bad_magic_a_bad_version_and_a_wrong_length() {
        let mut d = image();
        d[0] = b'X';
        assert!(matches!(Template::parse(&d), Err(Error::Invalid)));
        let mut d = image();
        put(&mut d, 8, 2);
        assert!(matches!(Template::parse(&d), Err(Error::Invalid)));
        let mut d = image();
        d.push(0);
        assert!(matches!(Template::parse(&d), Err(Error::Bounds)));
        let mut d = image();
        d.pop();
        assert!(matches!(Template::parse(&d), Err(Error::Bounds)));
        assert!(Template::parse(&[]).is_err());
    }
}
