// SPDX-License-Identifier: MIT
//! Original SM120 blockscaled parameter templates and named operand views.
//! CUTLASS defines the descriptor geometry; the Image producer removes host
//! padding and addresses. This leaf only relocates the six explicit operands.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

const HEADER: usize = 88;
const PATCH_BYTES: usize = 16;
/// By-value parameter extent of the original SM120 blockscaled entry ABI.
pub const PARAMETER_BYTES: usize = 2304;
#[derive(Clone, Copy)]
struct Patch {
    offset: usize,
    bytes: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub tile: [u32; 3],
    pub swapped: bool,
}
pub struct Template<'a> {
    parameters: &'a [u8],
    patches: [Patch; 6],
    shape: Shape,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
}
pub struct Operands<'a> {
    pub input: MappedRange<'a>,
    pub weight: MappedRange<'a>,
    pub input_scale: MappedRange<'a>,
    pub weight_scale: MappedRange<'a>,
    pub alpha: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
fn word(data: &[u8], at: usize) -> Result<u32> {
    let bytes = data
        .get(at..at.checked_add(4).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)?;
    Ok(u32::from_le_bytes(
        bytes.try_into().map_err(|_| Error::Bounds)?,
    ))
}
fn wide(data: &[u8], at: usize) -> Result<u64> {
    let bytes = data
        .get(at..at.checked_add(8).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)?;
    Ok(u64::from_le_bytes(
        bytes.try_into().map_err(|_| Error::Bounds)?,
    ))
}
impl<'a> Template<'a> {
    /// Model-private metadata carried as Image data, not another Image or
    /// runtime format. The source producer owns the kernel specialization.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSFP4P1"[..]) || word(data, 8)? != 1 {
            return Err(Error::Invalid);
        }
        let bytes = word(data, 12)? as usize;
        let count = word(data, 16)? as usize;
        let patch_at = word(data, 20)? as usize;
        let parameters_at = word(data, 24)? as usize;
        let total = word(data, 28)? as usize;
        if bytes != PARAMETER_BYTES
            || count != 6
            || patch_at != HEADER
            || parameters_at != HEADER + 6 * PATCH_BYTES
            || total != parameters_at + bytes
            || total != data.len()
        {
            return Err(Error::Bounds);
        }
        let triple = |at| -> Result<[u32; 3]> {
            Ok([word(data, at)?, word(data, at + 4)?, word(data, at + 8)?])
        };
        let dims = triple(32)?;
        let tile = triple(44)?;
        let swap = word(data, 56)?;
        let grid = triple(60)?;
        let block = triple(72)?;
        if dims.contains(&0)
            || tile.contains(&0)
            || grid.contains(&0)
            || block.contains(&0)
            || swap > 1
        {
            return Err(Error::Invalid);
        }
        let parameters = &data[parameters_at..];
        let mut patches = [Patch {
            offset: 0,
            bytes: 0,
        }; 6];
        let mut seen = 0u8;
        for i in 0..count {
            let at = patch_at + i * PATCH_BYTES;
            let role = word(data, at)? as usize;
            let offset = word(data, at + 4)? as usize;
            let bytes = wide(data, at + 8)?;
            if role >= 6
                || seen & (1 << role) != 0
                || bytes == 0
                || offset % 8 != 0
                || offset > PARAMETER_BYTES - 8
            {
                return Err(Error::Bounds);
            }
            if wide(parameters, offset)? != 0 {
                return Err(Error::Invalid);
            }
            for p in &patches[..] {
                if p.bytes != 0 && p.offset == offset {
                    return Err(Error::Invalid);
                }
            }
            patches[role] = Patch { offset, bytes };
            seen |= 1 << role;
        }
        Ok(Self {
            parameters,
            patches,
            shape: Shape {
                rows: dims[0],
                columns: dims[1],
                inner: dims[2],
                tile,
                swapped: swap != 0,
            },
            grid,
            block,
            shared: word(data, 84)?,
        })
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    /// Views borrow the one owner's mappings. Their allocations and the Image
    /// entry must remain retained by the enclosing Step through its fence.
    /// Geometry is unchanged; a different shape selects its own original entry.
    pub fn bind(&self, operands: Operands<'_>) -> Result<Invocation<PARAMETER_BYTES>> {
        let views = [
            operands.input,
            operands.weight,
            operands.input_scale,
            operands.weight_scale,
            operands.alpha,
            operands.output,
        ];
        let mut call = Invocation {
            op: Op::Fp4Gemm,
            data: [0; PARAMETER_BYTES],
            used: PARAMETER_BYTES,
            grid: self.grid,
            block: self.block,
            shared: self.shared,
        };
        call.data.copy_from_slice(self.parameters);
        for (role, (view, patch)) in views.into_iter().zip(self.patches).enumerate() {
            let alignment = if role == 4 { 4 } else { 16 };
            if view.bytes() < patch.bytes || view.address() % alignment != 0 {
                return Err(Error::Bounds);
            }
            call.wide(patch.offset, view.address());
        }
        Ok(call)
    }
}
