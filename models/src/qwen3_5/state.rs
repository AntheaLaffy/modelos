// SPDX-License-Identifier: MIT
//! Hybrid state geometry over the one Memory KV Object and Request Version.
//! No allocation, row-slot assignment, transfer, publication or runtime loop.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{gpu::{Error,Result},memory::Region};
use crate::qwen3::native::metadata::KvAssignment;
use super::image::{Schema,Layer};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Layout {
    key:u64,kv_tokens:u32,state_slots:u32,gdn_layers:u32,attention_layers:u32,
    conv_cell:u64,recurrent_cell:u64,conv_layer:u64,recurrent_layer:u64,
    recurrent_offset:u64,kv_offset:u64,kv_row:u64,kv_plane:u64,bytes:u64,
}
fn mul(a:u64,b:u64)->Result<u64> {a.checked_mul(b).ok_or(Error::Bounds)}
fn add(a:u64,b:u64)->Result<u64> {a.checked_add(b).ok_or(Error::Bounds)}
fn align(n:u64)->Result<u64> {Ok(add(n,255)?&!255)}
fn slice<'a>(range:MappedRange<'a>,offset:u64,bytes:u64)->Result<MappedRange<'a>> {
    if offset>range.bytes() || bytes>range.bytes()-offset {return Err(Error::Bounds);}
    let base=range.address()-range.mapping().virtual_address();MappedRange::new(range.mapping(),add(base,offset)?,bytes)
}
impl Layout {
    /// Clear just the newly admitted exclusive GDN rows. Adjacent rows share
    /// one clear run; CAB5 copies double an already zeroed prefix, with an
    /// ordered acquire after every producer. No GPU kernel or extra owner.
    /// The caller stages this after publishing immutable zero bytes and before
    /// any state reader in the SAME Program. It publishes no Version/fence.
    pub fn initialize_rows(&self,schema:&Schema<'_>,rows:&[u32],state:MappedRange<'_>,zeros:MappedRange<'_>,mut emit:impl FnMut(super::commands::Command<'_>)->Result<()>)->Result<()> {
        use super::commands::Command;
        if schema.facts().key!=self.key || state.bytes()<self.bytes || zeros.bytes()<4096
            || modelos_core::gpu::program::overlap(state,zeros) || rows.len()>schema.facts().batch as usize {return Err(Error::Bounds);}
        for (i,&row) in rows.iter().enumerate() {if row>=self.state_slots || rows[..i].contains(&row) {return Err(Error::Invalid);}}
        if rows.is_empty() {return Ok(());}
        for layer in 0..schema.layers()? {if schema.layer(layer)?==Layer::GatedDelta {
            let (conv,recurrent)=self.gdn(schema,layer,state)?;
            let mut start=0;while start<self.state_slots {
                if !rows.contains(&start) {start+=1;continue;}
                let mut end=start+1;while end<self.state_slots && rows.contains(&end) {end+=1;}
                for (bank,cell) in [(conv,self.conv_cell),(recurrent,self.recurrent_cell)] {
                    let destination=bank.address()+start as u64*cell;let bytes=(end-start) as u64*cell;
                    let mut cleared=bytes.min(zeros.bytes()).min(u32::MAX as u64);
                    emit(Command::Copy{source:zeros.address(),destination,bytes:cleared as u32})?;
                    while cleared<bytes {
                        let next=cleared.min(bytes-cleared).min(u32::MAX as u64);
                        emit(Command::Copy{source:destination,destination:destination+cleared,bytes:next as u32})?;cleared+=next;
                    }
                }
                start=end;
            }
        }}Ok(())
    }
    /// Charge every admitted row/context from the Image's common capacity.
    pub fn for_image(schema:&Schema<'_>)->Result<Self> {Self::for_tokens(schema,schema.facts().kv_slots.checked_sub(1).ok_or(Error::Bounds)?)}
    /// GDN state is a fixed prefix. Changing KV capacity never changes its
    /// relative addresses; the owner still fences any physical relocation.
    pub fn for_tokens(schema:&Schema<'_>,tokens:u32)->Result<Self> {
        let f=schema.facts();let [heads,values,key_dim,value_dim,conv_width]=schema.linear_geometry()?;let slots=schema.state_slots()?;
        if tokens==0 || tokens>=f.kv_slots || slots<f.batch || conv_width<2 {return Err(Error::Bounds);}
        let mut gdn=0;let mut attention=0;
        for i in 0..schema.layers()? {match schema.layer(i)? {Layer::GatedDelta=>gdn+=1,Layer::Attention=>attention+=1}}
        let channels=add(mul(2,mul(heads as u64,key_dim as u64)?)?,mul(values as u64,value_dim as u64)?)?;
        let conv_cell=mul(mul(channels,conv_width as u64-1)?,2)?;
        let recurrent_cell=mul(mul(mul(values as u64,key_dim as u64)?,value_dim as u64)?,4)?;
        let conv_layer=mul(conv_cell,slots as u64)?;let recurrent_layer=mul(recurrent_cell,slots as u64)?;
        let recurrent_offset=align(mul(conv_layer,gdn as u64)?)?;
        let kv_offset=align(add(recurrent_offset,mul(recurrent_layer,gdn as u64)?)?)?;
        let kv_row=mul(f.kv_heads as u64,f.head_dim as u64)?; // original FP8 K/V
        let kv_plane=align(mul(tokens as u64+1,kv_row)?)?; // reserved sink0
        let bytes=add(kv_offset,mul(mul(kv_plane,2)?,attention as u64)?)?;
        Ok(Self {key:f.key,kv_tokens:tokens,state_slots:slots,gdn_layers:gdn,attention_layers:attention,
            conv_cell,recurrent_cell,conv_layer,recurrent_layer,recurrent_offset,kv_offset,kv_row,kv_plane,bytes})
    }
    pub fn bytes(&self)->u64 {self.bytes}
    pub fn kv_tokens(&self)->u32 {self.kv_tokens}
    pub fn state_slots(&self)->u32 {self.state_slots}
    pub fn layer_counts(&self)->[u32;2] {[self.gdn_layers,self.attention_layers]}
    pub fn cell_bytes(&self)->[u64;2] {[self.conv_cell,self.recurrent_cell]}
    pub fn gdn_prefix_bytes(&self)->u64 {self.kv_offset}
    pub fn kv_row_bytes(&self)->u64 {self.kv_row}
    pub fn kv_plane_bytes(&self)->u64 {self.kv_plane}
    fn rank(&self,schema:&Schema<'_>,layer:u32,kind:Layer)->Result<u32> {
        if schema.facts().key!=self.key || schema.layer(layer)?!=kind {return Err(Error::Invalid);}
        let mut rank=0;for i in 0..layer {if schema.layer(i)?==kind {rank+=1;}} Ok(rank)
    }
    pub fn gdn<'a>(&self,schema:&Schema<'_>,layer:u32,state:MappedRange<'a>)->Result<(MappedRange<'a>,MappedRange<'a>)> {
        let rank=self.rank(schema,layer,Layer::GatedDelta)? as u64;
        if state.bytes()<self.bytes {return Err(Error::Bounds);}
        Ok((slice(state,mul(rank,self.conv_layer)?,self.conv_layer)?,slice(state,add(self.recurrent_offset,mul(rank,self.recurrent_layer)?)?,self.recurrent_layer)?))
    }
    pub fn kv<'a>(&self,schema:&Schema<'_>,layer:u32,state:MappedRange<'a>)->Result<(MappedRange<'a>,MappedRange<'a>)> {
        let rank=self.rank(schema,layer,Layer::Attention)? as u64;
        if state.bytes()<self.bytes {return Err(Error::Bounds);}
        let at=add(self.kv_offset,mul(mul(rank,2)?,self.kv_plane)?)?;
        Ok((slice(state,at,self.kv_plane)?,slice(state,add(at,self.kv_plane)?,self.kv_plane)?))
    }
    /// Project ONE committed Request. The caller retains its existing row-slot
    /// lease and excludes writers through the common CopyPlan completion.
    /// Memory's exact reservation/Version supply all KV indices; a prepared
    /// list is neither a read lease nor a checkpoint/Commit receipt.
    pub fn checkpoint_regions(&self,schema:&Schema<'_>,slot:u32,assignment:&KvAssignment<'_>,out:&mut [Region])->Result<(usize,u64)> {
        let reservation=assignment.reservation();
        if reservation.writer().is_some() {return Err(Error::Busy);}
        let version=reservation.version().checkpoint().map_err(|_|Error::Invalid)?;
        let tokens=usize::try_from(version.position).map_err(|_|Error::Bounds)?;
        let slots=assignment.slots();
        if schema.facts().key!=self.key || assignment.pool().object_offset()!=0 {return Err(Error::Invalid);}
        if slot>=self.state_slots || tokens>slots.len() || assignment.pool().bytes()<self.bytes {return Err(Error::Bounds);}
        let slots=&slots[..tokens];let mut runs=0usize;
        for (i,&page) in slots.iter().enumerate() {
            if page==0 || page>self.kv_tokens {return Err(Error::Bounds);}
            if i==0 || slots[i-1].checked_add(1)!=Some(page) {runs=runs.checked_add(1).ok_or(Error::Bounds)?;}
        }
        let count=(self.gdn_layers as usize).checked_mul(2).and_then(|n|(self.attention_layers as usize).checked_mul(2)?.checked_mul(runs)?.checked_add(n)).ok_or(Error::Bounds)?;
        let payload=add(mul(add(self.conv_cell,self.recurrent_cell)?,self.gdn_layers as u64)?,mul(mul(tokens as u64,self.kv_row)?,self.attention_layers as u64*2)?)?;
        if out.len()<count {return Err(Error::Bounds);}
        let state=MappedRange::new(assignment.pool(),0,self.bytes)?;
        // All shape, range and capacity checks precede writes to the output.
        for layer in 0..schema.layers()? {match schema.layer(layer)? {Layer::GatedDelta=>{self.gdn(schema,layer,state)?;},Layer::Attention=>{self.kv(schema,layer,state)?;}}}
        let mut cursor=0;let mut offset=0;
        let mut emit=|address:u64,bytes:u64,role:u32,layer:u32| {
            out[cursor]=Region {address,bytes,offset,mirror:0,role,layer};cursor+=1;offset+=bytes;
        };
        for layer in 0..schema.layers()? {match schema.layer(layer)? {
            Layer::GatedDelta=>{let (conv,recurrent)=self.gdn(schema,layer,state)?;
                emit(conv.address()+slot as u64*self.conv_cell,self.conv_cell,0,layer);
                emit(recurrent.address()+slot as u64*self.recurrent_cell,self.recurrent_cell,1,layer);},
            Layer::Attention=>{let (key,value)=self.kv(schema,layer,state)?;
                let mut at=0;while at<slots.len() {let start=at;at+=1;while at<slots.len() && slots[at-1].checked_add(1)==Some(slots[at]) {at+=1;}
                    let bytes=(at-start) as u64*self.kv_row;let delta=slots[start] as u64*self.kv_row;
                    emit(key.address()+delta,bytes,2,layer);emit(value.address()+delta,bytes,3,layer);
                }},
        }}
        Ok((cursor,payload))
    }
}
