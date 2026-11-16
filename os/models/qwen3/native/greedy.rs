// SPDX-License-Identifier: MIT
//! CPU composition of original LM-head, PyTorch cast/reduction and counter copy.
//! No GPU implementation or launch, no authored BF16 argmax replacement.
use crate::models::qwen3::native::{copy::CounterCopy,tensor::{TensorKernel,CAST_LOGITS,ARGMAX},
    paged_layers::Forward,linear::{Dimensions,Linear,Stage},paged_attention_stage::Call,Error,Result};
pub const CAST_ORIGIN:&str="compose-20261103/module-203-31.cubin";
pub const CAST_ENTRY:&str="_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE5_clEvEUlfE_St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_";
pub const ARGMAX_ORIGIN:&str="compose-20261103/module-203-32.cubin";
pub const ARGMAX_ENTRY:&str="_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_9ArgMaxOpsIfEEjlLi4ELi4EEEEEvT1_";
pub const RESET_ORIGIN:&str="compose-20261103/module-203-45.cubin";
pub const RESET_ENTRY:&str="_small_copy_kernel";

/// Contiguous selection in owner row order: one last prefill row, or the
/// packed decode rows. No guessed GPU gather or captured row addresses.
#[derive(Clone,Copy)]
pub struct Selection {pub hidden:u64,pub hidden_rows:u32,pub first_row:u32,pub outputs:u32}
impl Selection {
    pub fn view(&self,hidden:u32)->Result<u64> {
        if hidden==0{return Err(Error::Invalid);}
        if !matches!(self.outputs,1|16) || self.hidden_rows==0
            || self.first_row.checked_add(self.outputs).ok_or(Error::Bounds)?>self.hidden_rows {
            return Err(Error::Invalid);
        }
        span(self.hidden,u64::from(self.hidden_rows)*u64::from(hidden)*2,16)?;
        self.hidden.checked_add(u64::from(self.first_row)*u64::from(hidden)*2).ok_or(Error::Bounds)
    }
}
pub struct Greedy {
    pub dimensions:Dimensions,pub device_sms:u32,
    pub selection:Selection,pub head_weight:u64,pub logits_bf16:u64,pub logits_f32:u64,
    pub tokens_i64:u64,pub reduction_workspace:u64,pub counters:u64,pub counter_zero:u64,
}
fn span(pointer:u64,bytes:u64,alignment:u64)->Result<(u64,u64)> {
    if pointer==0 || pointer&(alignment-1)!=0{return Err(Error::Invalid);}
    let end=pointer.checked_add(bytes).ok_or(Error::Bounds)?;
    if end>1<<57{return Err(Error::Bounds);}
    Ok((pointer,end))
}
fn overlaps(a:(u64,u64),b:(u64,u64))->bool{a.0<b.1 && b.0<a.1}
impl Greedy {
    /// All complete object leases and immutable zero contents are owner-bound.
    /// Original ArgMax has16B static shared (plus8192B dynamic), no local stack.
    /// The loader retains its real reserved shared prefix and required original
    /// assertion/syscall imports; no stub or synthesized import is permitted.
    /// Cross-CTA scratch/counters cannot be shared with an in-flight Step.
    pub fn build(&self,mut sink:impl FnMut(Call<'_>)->Result<()>)->Result<u64> {
        self.dimensions.validate()?;
        let d=self.dimensions;let row_bytes=u64::from(d.hidden)*2;
        let rows=self.selection.outputs;let selected=self.selection.view(d.hidden)?;
        let head=Linear{dimensions:d,stage:Stage::Head,rows,input:selected,weight:self.head_weight,output:self.logits_bf16}.build()?;
        let tensor=|kind,input,output|TensorKernel{kind,rows,device_cores:self.device_sms,max_threads_per_sm:1536,
            input,output,weight:0,workspace:self.reduction_workspace,semaphores:self.counters,
            hidden_size:d.hidden,vocab_size:d.vocabulary}.build();
        let cast=tensor(CAST_LOGITS,self.logits_bf16,self.logits_f32)?;
        let reduce=tensor(ARGMAX,self.logits_f32,self.tokens_i64)?;
        // CounterCopy is an ORIGINAL int64 tensor copy; its extent is8*rows,
        // larger than the4*rows reduction counter extent. Own every byte.
        let reset=if reduce.semaphore_bytes!=0 {
            Some(CounterCopy{source:self.counter_zero,destination:self.counters,rows,reserved:0}.build()?)
        }else{None};
        let count_bytes=reset.as_ref().map_or(0,|r|r.bytes);
        let reads=[span(selected,u64::from(rows)*row_bytes,16)?,
            span(self.head_weight,u64::from(d.vocabulary)*row_bytes,16)?,span(self.counter_zero,count_bytes,16)?];
        let writes=[span(self.logits_bf16,u64::from(rows)*u64::from(d.vocabulary)*2,16)?,
            span(self.logits_f32,u64::from(rows)*u64::from(d.vocabulary)*4,16)?,span(self.tokens_i64,u64::from(rows)*8,8)?,
            span(self.reduction_workspace,reduce.workspace_bytes,16)?,span(self.counters,count_bytes,16)?];
        for(i,&out)in writes.iter().enumerate(){
            if reads.iter().any(|&r|overlaps(out,r)) || writes[..i].iter().any(|&r|overlaps(out,r)) {
                return Err(Error::Invalid);
            }
        }
        // Constructors, lifetime-separated spans and every late error have
        // been checked before exposing the first call to a private Program.
        let(module_origin,entry)=head.entry.identity();
        sink(Call{module_origin,entry,parameters:head.parameters(),grid:head.grid,block:head.block,dynamic_shared:head.dynamic_shared})?;
        if let Some(r)=&reset {
            sink(Call{module_origin:RESET_ORIGIN,entry:RESET_ENTRY,parameters:&r.data,
                grid:r.grid,block:r.block,dynamic_shared:r.dynamic_shared})?;
        }
        sink(Call{module_origin:CAST_ORIGIN,entry:CAST_ENTRY,parameters:&cast.data[..44],
            grid:cast.grid,block:cast.block,dynamic_shared:cast.dynamic_shared})?;
        sink(Call{module_origin:ARGMAX_ORIGIN,entry:ARGMAX_ENTRY,parameters:&reduce.data,
            grid:reduce.grid,block:reduce.block,dynamic_shared:reduce.dynamic_shared})?;
        Ok(self.tokens_i64)
    }
}
/// Complete CPU hidden-state+greedy plan. This still does not install a model,
/// publish GPU work, read sampled tokens, advance KV or commit Request state.
pub struct Step<'a,'b> {pub forward:&'b Forward<'a>,pub output:&'b Greedy}
impl Step<'_,'_> {
    pub fn build(&self,mut sink:impl FnMut(Call<'_>)->Result<()>)->Result<u64> {
        if self.forward.dimensions!=self.output.dimensions{return Err(Error::Invalid);}
        let normalized=self.forward.build(|_|Ok(()))?;
        if self.output.selection.hidden!=normalized || self.output.selection.hidden_rows!=self.forward.embedding.rows {
            return Err(Error::Invalid);
        }
        self.output.build(|_|Ok(()))?;
        self.forward.build(&mut sink)?;
        self.output.build(sink)
    }
}

/// One shared fresh-prefill forward, then the original tensor-copy kernel
/// gathers each Request's last hidden row before ONE original Head16 Op.
/// The selected16-row object is separate from all forward state and is held
/// through head/cast/reduction completion by the same owner Program.
pub struct PackedStep<'a,'b> {
    pub forward:&'b Forward<'a>,pub output:&'b Greedy,pub tokens_per_sequence:u32,
}
impl PackedStep<'_,'_> {
    fn gather(&self,hidden:u64,mut sink:impl FnMut(Call<'_>)->Result<()>)->Result<()> {
        let rows=self.tokens_per_sequence.checked_mul(16).ok_or(Error::Bounds)?;
        let row_bytes=u64::from(self.forward.dimensions.hidden)*2;
        if row_bytes==0 || row_bytes%8!=0 || row_bytes/8>u32::MAX as u64{return Err(Error::Bounds);}
        if !(1..=128).contains(&self.tokens_per_sequence) || self.forward.embedding.rows!=rows
            || self.output.selection.outputs!=16 || self.output.selection.hidden_rows!=16
            || self.output.selection.first_row!=0{return Err(Error::Invalid);}
        let source=span(hidden,u64::from(rows)*row_bytes,16)?;
        let destination=span(self.output.selection.hidden,16*row_bytes,16)?;
        if overlaps(source,destination){return Err(Error::Invalid);}
        for sequence in 0..16u64 {
            let row=(sequence+1)*u64::from(self.tokens_per_sequence)-1;
            let copy=CounterCopy{source:hidden+row*row_bytes,
                destination:self.output.selection.hidden+sequence*row_bytes,rows:(row_bytes/8) as u32,reserved:0}.build()?;
            sink(Call{module_origin:RESET_ORIGIN,entry:RESET_ENTRY,parameters:&copy.data,
                grid:copy.grid,block:copy.block,dynamic_shared:copy.dynamic_shared})?;
        }
        Ok(())
    }
    pub fn build(&self,mut sink:impl FnMut(Call<'_>)->Result<()>)->Result<u64> {
        if self.forward.layers.iter().any(|l|l.attention.shape!=
            crate::models::qwen3::native::paged_attention::Shape::PackedPrefill{tokens_per_sequence:self.tokens_per_sequence}) {
            return Err(Error::Invalid);
        }
        if self.forward.dimensions!=self.output.dimensions{return Err(Error::Invalid);}
        let hidden=self.forward.build(|_|Ok(()))?;
        self.gather(hidden,|_|Ok(()))?;
        self.output.build(|_|Ok(()))?;
        self.forward.build(&mut sink)?;
        self.gather(hidden,&mut sink)?;
        self.output.build(sink)
    }
}
