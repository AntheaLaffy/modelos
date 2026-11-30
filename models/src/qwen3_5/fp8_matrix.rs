// SPDX-License-Identifier: MIT
//! Original cuBLAS FP8 XMMA shape templates and required workspace reset.
//! Every address comes from the one owner's mappings. Scalar/live-field
//! provenance belongs to the Image's original SASS/ELF producer.
use super::{Invocation, Op};
use modelos_core::gpu::{
    program::{KernelBinding, Sequence},
    Error, Result,
};
use modelos_core::memory::state::transfer::MappedRange;
const HEADER: usize = 92;
const PATCH_BYTES: usize = 24;
pub const PARAMETER_BYTES: usize = 736;
const SITES: [(usize, usize); 9] = [
    (0, 0),
    (8, 1),
    (16, 2),
    (48, 2),
    (72, 3),
    (80, 4),
    (376, 5),
    (392, 5),
    (400, 5),
];
#[derive(Clone, Copy)]
struct Patch {
    role: usize,
    offset: usize,
    bytes: u64,
    addend: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
}
pub struct Template<'a> {
    parameters: &'a [u8],
    patches: [Patch; 9],
    shape: Shape,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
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
    pub invocation: Invocation<PARAMETER_BYTES>,
    pub reset: Reset,
}
fn word(data: &[u8], at: usize) -> Result<u32> {
    let v = data
        .get(at..at.checked_add(4).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)?;
    Ok(u32::from_le_bytes(v.try_into().map_err(|_| Error::Bounds)?))
}
fn wide(data: &[u8], at: usize) -> Result<u64> {
    let v = data
        .get(at..at.checked_add(8).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)?;
    Ok(u64::from_le_bytes(v.try_into().map_err(|_| Error::Bounds)?))
}
impl<'a> Template<'a> {
    /// Model-private template metadata, carried in the existing Image. It
    /// contains no captured VA; all nine known address sites are normalized.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSF8P01"[..]) || word(data, 8)? != 1 {
            return Err(Error::Invalid);
        }
        let at = HEADER + 9 * PATCH_BYTES;
        if word(data, 12)? as usize != PARAMETER_BYTES
            || word(data, 16)? != 9
            || word(data, 20)? as usize != HEADER
            || word(data, 24)? as usize != at
            || word(data, 28)? as usize != at + PARAMETER_BYTES
            || data.len() != at + PARAMETER_BYTES
        {
            return Err(Error::Bounds);
        }
        let shape = Shape {
            rows: word(data, 32)?,
            columns: word(data, 36)?,
            inner: word(data, 40)?,
        };
        let grid = [word(data, 44)?, word(data, 48)?, word(data, 52)?];
        let block = [word(data, 56)?, word(data, 60)?, word(data, 64)?];
        let workspace_bytes = wide(data, 76)?;
        let reset_offset = wide(data, 84)?;
        let reset_bytes = word(data, 72)?;
        if shape.rows == 0
            || shape.columns == 0
            || shape.inner == 0
            || grid.contains(&0)
            || block.contains(&0)
            || reset_bytes == 0
            || reset_offset
                .checked_add(reset_bytes as u64)
                .is_none_or(|n| n > workspace_bytes)
        {
            return Err(Error::Bounds);
        }
        let parameters = &data[at..];
        if word(parameters, 156)? != shape.rows
            || word(parameters, 160)? != shape.columns
            || word(parameters, 164)? != shape.inner
        {
            return Err(Error::Invalid);
        }
        for (offset, stride) in [
            (168, shape.inner),
            (176, shape.inner),
            (184, shape.columns),
            (192, shape.columns),
        ] {
            if wide(parameters, offset)? != stride as u64 {
                return Err(Error::Invalid);
            }
        }
        for offset in [24, 32, 40, 88] {
            if wide(parameters, offset)? != 0 {
                return Err(Error::Invalid);
            }
        }
        let output = (shape.rows as u64)
            .checked_mul(shape.columns as u64)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)?;
        let sizes = [
            shape.rows as u64 * shape.inner as u64,
            shape.inner as u64 * shape.columns as u64,
            output,
            4,
            4,
            workspace_bytes,
        ];
        let mut patches = [Patch {
            role: 0,
            offset: 0,
            bytes: 0,
            addend: 0,
        }; 9];
        for (i, &(offset, role)) in SITES.iter().enumerate() {
            let p = HEADER + i * PATCH_BYTES;
            let addend = wide(data, p + 16)?;
            if word(data, p)? as usize != role
                || word(data, p + 4)? as usize != offset
                || wide(data, p + 8)? != sizes[role]
                || addend >= sizes[role]
                || (role != 5 && addend != 0)
                || wide(parameters, offset)? != 0
            {
                return Err(Error::Invalid);
            }
            patches[i] = Patch {
                role,
                offset,
                bytes: sizes[role],
                addend,
            };
        }
        if patches[7].addend != reset_offset
            || patches[8].addend < reset_offset
            || patches[8].addend >= reset_offset + reset_bytes as u64
        {
            return Err(Error::Bounds);
        }
        Ok(Self {
            parameters,
            patches,
            shape,
            grid,
            block,
            shared: word(data, 68)?,
            workspace_bytes,
            reset_offset,
            reset_bytes,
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
        let mut invocation = Invocation {
            op: Op::Fp8Gemm,
            data: [0; PARAMETER_BYTES],
            used: PARAMETER_BYTES,
            grid: self.grid,
            block: self.block,
            shared: self.shared,
        };
        invocation.data.copy_from_slice(self.parameters);
        for p in self.patches {
            let v = views[p.role];
            let alignment = if p.role == 3 || p.role == 4 { 4 } else { 16 };
            if v.bytes() < p.bytes || v.address() % alignment != 0 {
                return Err(Error::Bounds);
            }
            invocation.wide(
                p.offset,
                v.address().checked_add(p.addend).ok_or(Error::Bounds)?,
            );
        }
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
