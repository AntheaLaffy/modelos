// SPDX-License-Identifier: MIT
//! BF16 GDN gate projection through the shared original cuBLAS factories.
use modelos_core::gpu::{checkpoint::MappedRange,Error,Result};
use crate::qwen3::native::{gemv::Gemv,gemm::WmmaGemm};
use super::{Invocation,Op};
pub struct Projection {pub columns:u32,pub inner:u32}
pub struct Buffers<'a> {pub input:MappedRange<'a>,pub weight:MappedRange<'a>,pub output:MappedRange<'a>}
pub struct Matrix {
    pub multiply:Invocation<360>,pub reduction:Invocation<224>,pub workspace_bytes:u64,
}
fn extent(view:MappedRange<'_>,elements:u64)->Result<()> {
    let bytes=elements.checked_mul(2).ok_or(Error::Bounds)?;
    if view.bytes()<bytes {return Err(Error::Bounds);} Ok(())
}
impl Projection {
    fn buffers(&self,rows:u32,b:&Buffers<'_>)->Result<()> {
        extent(b.input,rows as u64*self.inner as u64)?;
        extent(b.weight,self.columns as u64*self.inner as u64)?;
        extent(b.output,rows as u64*self.columns as u64)
    }
    pub fn vector(&self,b:Buffers<'_>)->Result<Invocation<152>> {
        self.buffers(1,&b)?;
        let call=Gemv {columns:self.columns,inner:self.inner,lanes:32,reserved:0,
            input:b.input.address(),weight:b.weight.address(),output:b.output.address()}.build_128()?;
        Ok(Invocation {op:Op::GateVector,data:call.parameters,used:152,grid:call.grid,block:call.block,shared:call.dynamic_shared})
    }
    /// Match the original two-stage WMMA/split-K pair; no repeated GEMVs.
    /// Source and workspace are BF16; their retained mappings must not alias.
    pub fn matrix(&self,rows:u32,splits:u32,b:Buffers<'_>,workspace:MappedRange<'_>)->Result<Matrix> {
        self.buffers(rows,&b)?;
        let shape=WmmaGemm {rows,columns:self.columns,inner:self.inner,splits,
            input:b.input.address(),weight:b.weight.address(),source:b.output.address(),output:workspace.address()};
        let multiply=shape.build()?;let reduction=shape.reduction()?;
        if workspace.bytes()<multiply.workspace_bytes {return Err(Error::Bounds);}
        Ok(Matrix {workspace_bytes:multiply.workspace_bytes,
            multiply:Invocation {op:Op::GateMatrix,data:multiply.parameters,used:360,grid:multiply.grid,block:multiply.block,shared:multiply.dynamic_shared},
            reduction:Invocation {op:Op::GateReduction,data:reduction.parameters,used:224,grid:reduction.grid,block:[32,16,1],shared:0}})
    }
}
