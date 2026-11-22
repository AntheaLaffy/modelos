// SPDX-License-Identifier: MIT
//! BF16 projections through the shared original cuBLAS factories.
use super::{Invocation, Op};
use crate::qwen3::native::{
    gemm::{WmmaGemm, WmmaVariant},
    gemv::Gemv,
    tensor_gemm::{TensorMatrix, Variant},
};
use modelos_core::gpu::{Error, Result};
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
pub struct Matrix<const N: usize = 360> {
    pub multiply: Invocation<N>,
    pub reduction: Invocation<224>,
    pub workspace_bytes: u64,
}
fn extent(view: MappedRange<'_>, elements: u64) -> Result<()> {
    let bytes = elements.checked_mul(2).ok_or(Error::Bounds)?;
    if view.bytes() < bytes {
        return Err(Error::Bounds);
    }
    Ok(())
}
impl Projection {
    fn buffers(&self, rows: u32, b: &Buffers<'_>) -> Result<()> {
        extent(b.input, rows as u64 * self.inner as u64)?;
        extent(b.weight, self.columns as u64 * self.inner as u64)?;
        extent(b.output, rows as u64 * self.columns as u64)
    }
    pub fn vector(&self, b: Buffers<'_>) -> Result<Invocation<152>> {
        self.buffers(1, &b)?;
        let call = Gemv {
            columns: self.columns,
            inner: self.inner,
            lanes: 32,
            reserved: 0,
            input: b.input.address(),
            weight: b.weight.address(),
            output: b.output.address(),
        }
        .build_128()?;
        Ok(Invocation {
            op: Op::GateVector,
            data: call.parameters,
            used: 152,
            grid: call.grid,
            block: call.block,
            shared: call.dynamic_shared,
        })
    }
    /// Original unsplit BF16 call writes the final output directly.
    pub fn direct(
        &self,
        rows: u32,
        variant: WmmaVariant,
        b: Buffers<'_>,
    ) -> Result<Invocation<360>> {
        self.buffers(rows, &b)?;
        let call = WmmaGemm {
            rows,
            columns: self.columns,
            inner: self.inner,
            splits: 1,
            input: b.input.address(),
            weight: b.weight.address(),
            source: b.output.address(),
            output: b.output.address(),
        }
        .build_variant(variant)?;
        Ok(Invocation {
            op: Op::GateMatrix,
            data: call.parameters,
            used: 360,
            grid: call.grid,
            block: call.block,
            shared: call.dynamic_shared,
        })
    }
    /// Match the original two-stage WMMA/split-K pair; no repeated GEMVs.
    /// Source and workspace are BF16; their retained mappings must not alias.
    pub fn matrix(
        &self,
        rows: u32,
        splits: u32,
        b: Buffers<'_>,
        workspace: MappedRange<'_>,
    ) -> Result<Matrix> {
        self.matrix_variant(rows, splits, WmmaVariant::Tile16K128TwoStage, b, workspace)
    }
    pub fn matrix_variant(
        &self,
        rows: u32,
        splits: u32,
        variant: WmmaVariant,
        b: Buffers<'_>,
        workspace: MappedRange<'_>,
    ) -> Result<Matrix> {
        self.buffers(rows, &b)?;
        let shape = WmmaGemm {
            rows,
            columns: self.columns,
            inner: self.inner,
            splits,
            input: b.input.address(),
            weight: b.weight.address(),
            source: b.output.address(),
            output: workspace.address(),
        };
        let multiply = shape.build_variant(variant)?;
        let reduction = shape.reduction()?;
        if workspace.bytes() < multiply.workspace_bytes {
            return Err(Error::Bounds);
        }
        Ok(Matrix {
            workspace_bytes: multiply.workspace_bytes,
            multiply: Invocation {
                op: Op::GateMatrix,
                data: multiply.parameters,
                used: 360,
                grid: multiply.grid,
                block: multiply.block,
                shared: multiply.dynamic_shared,
            },
            reduction: Invocation {
                op: Op::GateReduction,
                data: reduction.parameters,
                used: 224,
                grid: reduction.grid,
                block: [32, 16, 1],
                shared: 0,
            },
        })
    }
    pub fn tensor(
        &self,
        rows: u32,
        splits: u32,
        b: Buffers<'_>,
        workspace: MappedRange<'_>,
    ) -> Result<Matrix<440>> {
        self.tensor_variant(
            rows,
            splits,
            Variant::Tile128x64K64ThreeStage,
            b,
            workspace,
            16,
        )
    }
    /// Original serial split-K writes the final output and requires the owner
    /// to zero and retain every semaphore cell through the Step's fence.
    pub fn tensor_serial(
        &self,
        rows: u32,
        splits: u32,
        variant: Variant,
        b: Buffers<'_>,
        semaphore: MappedRange<'_>,
    ) -> Result<Invocation<440>> {
        self.buffers(rows, &b)?;
        let call = TensorMatrix {
            variant,
            rows,
            columns: self.columns,
            inner: self.inner,
            splits,
            input: b.input.address(),
            weight: b.weight.address(),
            source: b.output.address(),
            output: b.output.address(),
            semaphore: semaphore.address(),
        }
        .build()?;
        if semaphore.bytes() < call.semaphore_bytes {
            return Err(Error::Bounds);
        }
        Ok(Invocation {
            op: Op::GateTensor,
            data: call.parameters,
            used: 440,
            grid: call.grid,
            block: call.block,
            shared: call.dynamic_shared,
        })
    }
    pub fn tensor_variant(
        &self,
        rows: u32,
        splits: u32,
        variant: Variant,
        b: Buffers<'_>,
        workspace: MappedRange<'_>,
        reduction_rows: u32,
    ) -> Result<Matrix<440>> {
        self.buffers(rows, &b)?;
        let multiply = TensorMatrix {
            variant,
            rows,
            columns: self.columns,
            inner: self.inner,
            splits,
            input: b.input.address(),
            weight: b.weight.address(),
            source: b.output.address(),
            output: workspace.address(),
            semaphore: 0,
        }
        .build()?;
        let mut reduction = WmmaGemm {
            rows,
            columns: self.columns,
            inner: self.inner,
            splits,
            input: b.input.address(),
            weight: b.weight.address(),
            source: b.output.address(),
            output: workspace.address(),
        }
        .reduction()?;
        // The original parallel reduction host launch policy is
        // part of the observed specialization, separate from its 32x16 block.
        if reduction_rows == 0 {
            return Err(Error::Invalid);
        }
        reduction.grid[1] = rows.div_ceil(reduction_rows);
        if reduction.grid[1] > 65535 || workspace.bytes() < multiply.workspace_bytes {
            return Err(Error::Bounds);
        }
        Ok(Matrix {
            workspace_bytes: multiply.workspace_bytes,
            multiply: Invocation {
                op: Op::GateTensor,
                data: multiply.parameters,
                used: 440,
                grid: multiply.grid,
                block: multiply.block,
                shared: multiply.dynamic_shared,
            },
            reduction: Invocation {
                op: Op::GateReduction,
                data: reduction.parameters,
                used: 224,
                grid: reduction.grid,
                block: [32, 16, 1],
                shared: 0,
            },
        })
    }
    /// Original shape-specific library entry plus its original reduction.
    pub fn emit(
        &self,
        rows: u32,
        spec: super::specialization::Spec,
        b: Buffers<'_>,
        workspace: MappedRange<'_>,
        reduction: u32,
        sink: &mut impl FnMut(super::commands::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let c = spec.constants();
        if c[..2] != [self.columns, self.inner] {
            return Err(Error::Invalid);
        }
        match spec.op {
            Op::GateMatrix => {
                let variant = match c[5] {
                    0 => WmmaVariant::Tile16K128TwoStage,
                    1 => WmmaVariant::Tile32K128TwoStage,
                    _ => return Err(Error::Unsupported),
                };
                let call = self.matrix_variant(rows, c[2], variant, b, workspace)?;
                super::commands::emit(spec.program, &call.multiply, sink)?;
                super::commands::emit(reduction, &call.reduction, sink)
            }
            Op::GateTensor if c[5] == 0 => {
                let call = self.tensor(rows, c[2], b, workspace)?;
                super::commands::emit(spec.program, &call.multiply, sink)?;
                super::commands::emit(reduction, &call.reduction, sink)
            }
            _ => Err(Error::Unsupported),
        }
    }
}
