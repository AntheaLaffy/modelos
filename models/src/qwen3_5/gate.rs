// SPDX-License-Identifier: MIT
//! BF16 projections through the Image's recipe frames of the original cuBLAS
//! entries. A recipe entry is named for its program; callers pick the program.
use modelos_core::gpu::program::{Step, MAX_PARAMETERS};
use super::Op;
use modelos_core::gpu::{program::{Launch, Recipe}, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
pub struct Projection {
    pub columns: u32,
    pub inner: u32,
}
pub struct Buffers<'a> {
    pub input: MappedRange<'a>,
    pub weight: MappedRange<'a>,
    pub output: MappedRange<'a>,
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
/// One launch of the Image's frame `entry` over the operands' addresses, with
/// the specialization's grid, block and shared size.
pub(super) fn frame<const N: usize>(
    recipe: &Recipe<'_>,
    entry: &[u8],
    op: Op,
    args: &[i64],
    operands: &[MappedRange<'_>],
    shape: ([u32; 3], [u32; 3], u32),
) -> Result<super::Invocation<N, Op>> {
    let mut at = [0; 24];
    for (slot, v) in at.iter_mut().zip(operands) {
        *slot = v.address();
    }
    frame_at(recipe, entry, op, args, &at[..operands.len()], shape)
}
/// The same with raw addresses, for operands that may be absent (address zero).
pub(super) fn frame_at<const N: usize>(
    recipe: &Recipe<'_>,
    entry: &[u8],
    op: Op,
    args: &[i64],
    addresses: &[u64],
    (grid, block, shared): ([u32; 3], [u32; 3], u32),
) -> Result<super::Invocation<N, Op>> {
    let mut values = [0; 39];
    for (at, value) in values.iter_mut().zip(grid.into_iter().chain(block).chain([shared])) { *at = i64::from(value); }
    values[7..7+args.len()].copy_from_slice(args);
    let l = recipe.launch_frame::<N>(recipe.entry(entry)?, &values[..7+args.len()], addresses)?;
    Ok(super::Invocation { op, data: l.parameters, used: l.bytes, grid: l.grid, block: l.block, shared: l.shared })
}
impl Projection {
    fn launch(&self, recipe: &Recipe<'_>, entry: &[u8], rows: u32, splits: u32, last: u64, addresses: &[u64]) -> Result<Launch> {
        let args = [rows.into(), self.columns.into(), self.inner.into(), splits.into(), last as i64];
        recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(entry)?, &args, addresses)
    }
    pub fn vector(
        &self,
        recipe: &Recipe<'_>,
        program: u32,
        b: Buffers<'_>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let args = [1, self.columns.into(), self.inner.into(), 32, 4];
        let addresses = [b.input.address(), b.weight.address(), b.output.address()];
        let l = recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(b"gemv128")?, &args, &addresses)?;
        record(program, Op::GateVector, &l, sink)
    }
    /// The unsplit call writes the final output directly.
    pub fn direct(
        &self,
        recipe: &Recipe<'_>,
        rows: u32,
        entry: &[u8],
        program: u32,
        b: Buffers<'_>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let (input, weight, output) = (b.input.address(), b.weight.address(), b.output.address());
        let l = self.launch(recipe, entry, rows, 1, 0, &[input, weight, output, output])?;
        record(program, Op::GateMatrix, &l, sink)
    }
    /// Parallel split-K: the matrix call into the workspace, then the
    /// reduction into the output. The workspace and output must not alias.
    #[allow(clippy::too_many_arguments)]
    pub fn split(
        &self,
        recipe: &Recipe<'_>,
        rows: u32,
        splits: u32,
        (op, entry): (Op, &[u8]),
        reduction_rows: u32,
        programs: [u32; 2],
        b: Buffers<'_>,
        workspace: MappedRange<'_>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let (input, weight, output) = (b.input.address(), b.weight.address(), b.output.address());
        let multiply = self.launch(recipe, entry, rows, splits, 0, &[input, weight, output, workspace.address()])?;
        let args = [rows.into(), self.columns.into(), self.inner.into(), splits.into(), reduction_rows.into()];
        let reduction = recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(b"splitk")?, &args, &[workspace.address(), output])?;
        record(programs[0], op, &multiply, sink)?;
        record(programs[1], Op::GateReduction, &reduction, sink)
    }
    /// Serial split-K writes the final output; the owner zeroes and retains
    /// every semaphore cell through the Step's fence.
    #[allow(clippy::too_many_arguments)]
    pub fn serial(
        &self,
        recipe: &Recipe<'_>,
        rows: u32,
        splits: u32,
        entry: &[u8],
        program: u32,
        b: Buffers<'_>,
        semaphore: MappedRange<'_>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let (input, weight, output) = (b.input.address(), b.weight.address(), b.output.address());
        let l = self.launch(recipe, entry, rows, splits, semaphore.address(), &[input, weight, output, output])?;
        record(program, Op::GateTensor, &l, sink)
    }
    /// The semaphore cells a serial call of `entry` needs for `rows`.
    pub fn semaphore_bytes(&self, recipe: &Recipe<'_>, entry: &[u8], rows: u32) -> Result<u64> {
        Ok(self.launch(recipe, entry, rows, 2, 4, &[0; 4])?.semaphore_bytes)
    }
    /// The shape-specific library entry of a specialization and its reduction.
    pub fn emit(
        &self,
        recipe: &Recipe<'_>,
        rows: u32,
        spec: super::specialization::Spec,
        b: Buffers<'_>,
        workspace: MappedRange<'_>,
        reduction: u32,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let entry = matrix_entry(&spec)?;
        self.split(recipe, rows, spec.constants()[2], (spec.op, entry), 16, [spec.program, reduction], b, workspace, sink)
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
