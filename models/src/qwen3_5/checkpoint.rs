// SPDX-License-Identifier: MIT
//! Current hybrid state over the SAME private reservation and retained pool.
//! No allocation, transport, snapshot owner, Version publication or replay.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{gpu::{page_tables::Mapping},memory::KvReservation, memory::Region, memory::SchemaWorkspace,model::{CheckpointLayout,StateCopy},Error,Result};
use super::{image::{Schema,Layer},state};
const HEADER:usize=80;
const MAGIC:[u8;8]=*b"QWHB\0\0\0\x01";
fn invalid(_:modelos_core::gpu::Error)->Error {Error::Invalid}
/// Exact current GDN row and its committed FP8 KV. The owner retains the row
/// lease, reservation, mapped backing and frozen state through the copy Step.
/// Metadata alone grants neither a read lease nor a transfer/data fence.
pub struct Checkpoint<'a,'image> {
    schema:&'a Schema<'image>,geometry:state::Layout,range:MappedRange<'a>,reservation:&'a KvReservation,
    first:u32,layout:CheckpointLayout,
}
impl<'a,'image> Checkpoint<'a,'image> {
    /// SAVE describes exactly the current GDN state. RESTORE rebinds the full
    /// saved prefix into a fresh target's own row and KV cells, with no Commit.
    /// A prior GDN state cannot be recovered by selecting older KV indices.
    pub fn new(schema:&'a Schema<'image>,geometry:state::Layout,range:MappedRange<'a>,reservation:&'a KvReservation,copy:StateCopy,prompt:&[u32])->Result<Self> {
        if geometry!=state::Layout::for_tokens(schema,geometry.kv_tokens()).map_err(invalid)? {return Err(Error::Invalid);}
        if range.mapping().object()!=reservation.object() || range.mapping().object_offset()!=0
            || range.address()!=range.mapping().virtual_address() || range.bytes()<geometry.bytes()
            || reservation.handle().slot>=geometry.state_slots() || reservation.writer().is_some(){return Err(Error::State);}
        let current=reservation.version();current.checkpoint().map_err(|_|Error::Invalid)?;
        let version=match copy {
            StateCopy::Save=>current,
            StateCopy::SavePrefix(n)=>{if u64::from(n)!=current.position{return Err(Error::State);}current},
            StateCopy::Restore(saved)=>{if current.position!=0{return Err(Error::State);}saved.checkpoint().map_err(|_|Error::Invalid)?;saved},
        };
        let tokens=u32::try_from(version.position).map_err(|_|Error::Capacity)?;let n=tokens as usize;
        if tokens==0 || tokens>reservation.capacity() || tokens>geometry.kv_tokens() || n>prompt.len()
            || version.history[1]!=prompt[n-1] as i32 || version.history[0]!=(if n<2{-1}else{prompt[n-2] as i32}) {return Err(Error::Invalid);}
        let first=reservation.slot(0).map_err(|_|Error::Invalid)?;
        if first==0 || first.checked_add(tokens-1).is_none_or(|n|n>geometry.kv_tokens()){return Err(Error::Invalid);}
        let layers=schema.layers().map_err(invalid)?;
        let regions=layers.checked_mul(2).ok_or(Error::Capacity)?;
        if regions==0{return Err(Error::Invalid);}
        let schema_bytes=HEADER.checked_add((layers as usize).checked_mul(4).ok_or(Error::Capacity)?).and_then(|n|n.checked_add(7)).map(|n|n&!7).ok_or(Error::Capacity)?;
        let [conv,recurrent]=geometry.cell_bytes();let [gdn,attention]=geometry.layer_counts();
        let payload=(conv.checked_add(recurrent).and_then(|n|n.checked_mul(gdn as u64))).and_then(|n|geometry.kv_row_bytes().checked_mul(tokens as u64)?.checked_mul(attention as u64*2)?.checked_add(n)).ok_or(Error::Capacity)?;
        let space=SchemaWorkspace{records:schema_bytes as u64,regions:schema_bytes as u64,
            bytes:(schema_bytes as u64).checked_add((regions as u64).checked_mul(core::mem::size_of::<Region>() as u64).ok_or(Error::Capacity)?).ok_or(Error::Capacity)?,
            region_capacity:regions,map_capacity:0,map_bytes:0,payload_bytes:payload};
        let view=Self{schema,geometry,range,reservation,first,layout:CheckpointLayout{version,frozen:current,schema_bytes,space}};
        // Deterministic model planes/cells are disjoint. Validate the complete
        // projected selection before writing any caller-supplied byte/Region.
        schema.linear_geometry().map_err(invalid)?;
        for i in 0..regions as usize {view.region(i)?;}
        Ok(view)
    }
    pub fn layout(&self)->CheckpointLayout {self.layout}
    fn pair_bytes(&self,kind:Layer)->Result<[u64;2]> {
        match kind {Layer::GatedDelta=>Ok(self.geometry.cell_bytes()),Layer::Attention=>{let bytes=self.layout.version.position.checked_mul(self.geometry.kv_row_bytes()).ok_or(Error::Capacity)?;Ok([bytes;2])}}
    }
    fn region(&self,index:usize)->Result<Region> {
        if index>=self.layout.space.region_capacity as usize{return Err(Error::Invalid);}
        let layer=(index/2) as u32;let part=index%2;let kind=self.schema.layer(layer).map_err(invalid)?;
        let mut offset=0u64;
        for i in 0..layer {let pair=self.pair_bytes(self.schema.layer(i).map_err(invalid)?)?;offset=offset.checked_add(pair[0]).and_then(|n|n.checked_add(pair[1])).ok_or(Error::Capacity)?;}
        let pair=self.pair_bytes(kind)?;if part==1 {offset=offset.checked_add(pair[0]).ok_or(Error::Capacity)?;}
        let (banks,skip,role)=match kind {
            Layer::GatedDelta=>{let(a,b)=self.geometry.gdn(self.schema,layer,self.range).map_err(invalid)?;([a,b],(self.reservation.handle().slot as u64).checked_mul(pair[part]).ok_or(Error::Capacity)?,part as u32)},
            Layer::Attention=>{let(a,b)=self.geometry.kv(self.schema,layer,self.range).map_err(invalid)?;([a,b],(self.first as u64).checked_mul(self.geometry.kv_row_bytes()).ok_or(Error::Capacity)?,part as u32+2)},
        };
        if skip>banks[part].bytes() || pair[part]>banks[part].bytes()-skip{return Err(Error::Invalid);}
        Ok(Region{address:banks[part].address().checked_add(skip).ok_or(Error::Capacity)?,bytes:pair[part],offset,mirror:0,role,layer})
    }
    /// Opaque address/row/capacity-independent model schema and full selection.
    /// Short or stale inputs change neither schema nor any output Region.
    pub fn encode(&self,schema:&mut[u8],regions:&mut[Region])->Result<CheckpointLayout> {
        let count=self.layout.space.region_capacity as usize;
        if schema.len()<self.layout.schema_bytes || regions.len()<count{return Err(Error::Capacity);}
        if self.reservation.writer().is_some(){return Err(Error::State);}
        if self.reservation.version()!=self.layout.frozen{return Err(Error::Stale);}
        let f=self.schema.facts();let [kh,vh,kd,vd,width]=self.schema.linear_geometry().map_err(invalid)?;let [conv,recurrent]=self.geometry.cell_bytes();
        let mut header=[0u8;HEADER];header[..8].copy_from_slice(&MAGIC);
        for(at,n)in [(8,f.key),(32,conv),(40,recurrent),(48,self.layout.version.position),(56,self.layout.space.payload_bytes)] {header[at..at+8].copy_from_slice(&n.to_le_bytes());}
        for(at,n)in [(16,f.layers),(20,f.kv_heads),(24,f.head_dim),(28,width),(64,kh),(68,vh),(72,kd),(76,vd)] {header[at..at+4].copy_from_slice(&n.to_le_bytes());}
        // The constructor prevalidated every immutable address and kind.
        for (i,r) in regions[..count].iter_mut().enumerate(){*r=self.region(i)?;}
        schema[..self.layout.schema_bytes].fill(0);schema[..HEADER].copy_from_slice(&header);
        for i in 0..f.layers {let at=HEADER+i as usize*4;let kind=match self.schema.layer(i).map_err(invalid)?{Layer::GatedDelta=>0u32,Layer::Attention=>1u32};schema[at..at+4].copy_from_slice(&kind.to_le_bytes());}
        Ok(self.layout)
    }
}
impl<'a> super::rounds::Rounds<'a> {
    pub(crate) fn checkpoint<'r>(&'r self,reservation:&'r KvReservation,live:&'r[&'r Mapping],copy:StateCopy,prompt:&[u32])->Result<Option<Checkpoint<'r,'a>>> {
        let range=crate::qwen3::checkpoint::mapping(live,reservation)?;
        if !core::ptr::eq(range.mapping(),self.state.mapping()){return Err(Error::Invalid);}
        if let StateCopy::SavePrefix(n)=copy {
            let current=reservation.version();
            if n!=0 && u64::from(n)<current.position {return Ok(None);}
        }
        Checkpoint::new(self.model.schema(),self.geometry(),range,reservation,copy,prompt).map(Some)
    }
}
