// SPDX-License-Identifier: MIT
//! Shared original PyTorch embedding and SGLang dense SiLU call factories.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::{Error,Result};
use crate::qwen3::native::{helpers::silu_arguments,tensor::{TensorKernel,EMBEDDING}};
use super::{Invocation,Op};
fn bytes(v:MappedRange<'_>,elements:u64,width:u64)->Result<()> {
    if elements.checked_mul(width).is_none_or(|n|n>v.bytes()) {return Err(Error::Bounds);} Ok(())
}
pub fn silu(rows:u32,columns:u32,input:MappedRange<'_>,output:MappedRange<'_>)->Result<Invocation> {
    bytes(input,rows as u64*columns as u64,4)?;bytes(output,rows as u64*columns as u64,2)?;
    let args=silu_arguments(rows,columns,input.address(),output.address())?;
    let mut data=[0;96];data[..64].copy_from_slice(&args.data[..64]);
    Ok(Invocation {op:Op::SiluMul,data,used:64,grid:args.grid,block:args.block,shared:args.dynamic_shared})
}
/// Original indexSelectSmallIndex<int64,uint32,2,2,-2>. Its inner grid
/// policy is supplied by the original source/Image, while row count is live.
pub fn embedding(rows:u32,columns:u32,vocab:u32,blocks:u32,indices:MappedRange<'_>,weight:MappedRange<'_>,output:MappedRange<'_>)->Result<Invocation<672>> {
    if blocks==0 {return Err(Error::Bounds);}
    bytes(indices,rows as u64,8)?;bytes(weight,columns as u64*vocab as u64,2)?;bytes(output,rows as u64*columns as u64,2)?;
    let args=TensorKernel {kind:EMBEDDING,rows,device_cores:0,max_threads_per_sm:0,input:indices.address(),output:output.address(),
        weight:weight.address(),workspace:0,semaphores:0,hidden_size:columns,vocab_size:vocab}.build()?;
    let mut data=[0;672];data.copy_from_slice(&args.data[..672]);
    Ok(Invocation {op:Op::Embedding,data,used:672,grid:[blocks,1,1],block:args.block,shared:args.dynamic_shared})
}
