// SPDX-License-Identifier: MIT
//! BF16 projections through the Image's recipe frames of the original cuBLAS
//! entries. A recipe entry is named for its program; callers pick the program.
use modelos_core::gpu::program::Step;
use super::Op;
use modelos_core::gpu::{program::Launch, Error, Result};
pub(super) fn record(
    program: u32,
    op: Op,
    l: &Launch,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    sink(Step::Kernel {
        role: (program, op),
        parameters: &l.parameters[..l.bytes],
        grid: l.grid,
        block: l.block,
        shared: l.shared,
    })
}
/// The recipe entry of a specialization's WMMA or tensor variant.
pub fn matrix_entry(spec: &super::specialization::Spec) -> Result<&'static [u8]> {
    match (spec.op, spec.constants()[5]) {
        (Op::GateMatrix, 0) => Ok(b"gemm"),
        (Op::GateMatrix, 1) => Ok(b"gemm_w32_k128"),
        (Op::GateTensor, 0) => Ok(b"gemm_t128x64_k64"),
        _ => Err(Error::Unsupported),
    }
}
