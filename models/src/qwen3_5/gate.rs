// SPDX-License-Identifier: MIT
//! BF16 projections through the Image's recipe frames of the original cuBLAS
//! entries. A recipe entry is named for its program; callers pick the program.
use modelos_core::gpu::program::{Step, MAX_PARAMETERS};
use super::Op;
use modelos_core::gpu::{program::{Launch, Recipe}, Error, Result};
pub struct Projection {
    pub columns: u32,
    pub inner: u32,
}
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
impl Projection {
    /// The semaphore cells a serial call of `entry` needs for `rows`.
    pub fn semaphore_bytes(&self, recipe: &Recipe<'_>, entry: &[u8], rows: u32) -> Result<u64> {
        let args = [rows.into(), self.columns.into(), self.inner.into(), 2, 4];
        Ok(recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(entry)?, &args, &[0; 4])?.semaphore_bytes)
    }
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
