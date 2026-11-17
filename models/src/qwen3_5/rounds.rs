// SPDX-License-Identifier: MIT
//! Hybrid live operands for the existing native compiler. No execution owner.
use modelos_core::{gpu::{checkpoint::MappedRange,page_tables::Mapping,Error,Result},Work};
use crate::qwen3::{native::metadata::{Metadata,KvAssignment},program::InputUpload};
use super::{Model,binding::Layer,metadata::Port,layers::Scratch,state,forward::Wave,sampling};
#[derive(Clone,Copy)]
pub struct Rounds<'a> {
    pub(crate) model:&'a Model<'a>,
    pub(crate) workspace:MappedRange<'a>,
    pub(crate) state:MappedRange<'a>,
    pub(crate) metadata:&'a Port<'a>,
    layers:&'a[Layer<'a>],layout:state::Layout,device:sampling::Device,
}
pub(crate) struct Prepared<'a> {pub wave:Wave<'a,'a>,pub upload:Option<InputUpload<'a>>}
impl<'a> Rounds<'a> {
    /// # Safety
    /// All mappings/aliases and original code/data are initialized/fenced.
    /// Layers and metadata live in the one pinned argument frame. Only the
    /// existing idle compiler may write metadata/scratch between drained Steps.
    /// State is the exact Memory pool with exclusive Request row-slot leases.
    pub unsafe fn after_mapping(model:&'a Model<'a>,layers:&'a[Layer<'a>],workspace:MappedRange<'a>,state:MappedRange<'a>,metadata:&'a Port<'a>,kv_slots:u32,device:sampling::Device)->Result<Self> {
        let layout=state::Layout::for_tokens(model.schema(),kv_slots.checked_sub(1).ok_or(Error::Bounds)?)?;
        if layers.len()!=model.facts().layers as usize || state.bytes()<layout.bytes() || state.address()!=state.mapping().virtual_address()
            || !core::ptr::eq(state.mapping(),metadata.pool()) || metadata.tokens()!=layout.kv_tokens() || device.compute_units==0
            || device.max_threads_per_sm==0 {return Err(Error::Invalid);}
        Scratch::bind(model,model.facts().batch,workspace)?;
        Ok(Self{model,layers,workspace,state,metadata,layout,device})
    }
    pub(crate) fn pool(&self)->&'a Mapping {self.state.mapping()}
    pub(crate) fn geometry(&self)->state::Layout {self.layout}
    /// # Safety
    /// Same idle-owner and exact reservation retention contract as Port::prepare.
    /// This creates argument bytes only; no writer, Version or fence is created.
    pub(crate) unsafe fn prepare(&self,work:&[Work],prompt_words:&[u32],assignments:&[KvAssignment<'a>],decode_rows:u32,output:MappedRange<'a>)->Result<Prepared<'a>> {
        let f=self.model.facts();
        let common=Metadata{work,decode_rows,vocabulary:f.vocab,context:f.sequence,kv_slots:self.layout.kv_tokens() as u64+1,prompt_words,prompt_stride:f.sequence,assignments};
        // Direct attention is valid at every admitted context. The original
        // split/parallel-prefill policies can replace this data plan later.
        let prepared=self.metadata.prepare(common,None)?;
        let scratch=Scratch::bind(self.model,prepared.bound.inputs.summary.rows,self.workspace)?.with_auxiliary(prepared.bound.zeros,output)?;
        let upload=prepared.publication.map(|_|InputUpload{source:self.metadata.source(),destination:self.metadata.destination(),bytes:prepared.bytes as u32});
        Ok(Prepared{wave:Wave{model:self.model,layers:self.layers,scratch,state_layout:self.layout,state:self.state,inputs:prepared.bound.inputs,device:self.device,initialize_slots:prepared.bound.initial_slots},upload})
    }
}
