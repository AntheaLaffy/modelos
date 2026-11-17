// SPDX-License-Identifier: MIT
//! Geometry of one owner-charged decode-wave scratch Mapping. No allocator.
use modelos_core::gpu::{checkpoint::MappedRange,Error,Result};
use super::image::{Schema,Template};
#[derive(Clone,Copy,Debug)]
#[repr(usize)]
pub enum Buffer {
    Residual,Hidden,Packed,QuantFp8,GateBa,Qkv,Z,A,B,Value,Normalized,Rstd,
    Query,Key,Gate,KeyDiv,ValueDiv,KeyFp8,ValueFp8,Attention,
    GateUp,Activation,QuantFp4,ScaleFp4,Fp8Workspace,GateWorkspace,
    AttentionPartial,AttentionLse,Logits,LogitsFloat,SamplePartial,Semaphores,Tokens,Zeros,
}
const COUNT:usize=Buffer::Zeros as usize+1;
/// Original available matrix shapes. Padded rows own no Request/state slot;
/// metadata supplies the source kernels' negative GDN index and KV sink0.
pub fn padded_rows(live:u32)->Result<u32> {match live {1=>Ok(1),2..=16=>Ok(16),_=>Err(Error::Bounds)}}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
struct Span {offset:u64,bytes:u64}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Layout {key:u64,rows:u32,bytes:u64,spans:[Span;COUNT]}
fn mul(a:u64,b:u64)->Result<u64> {a.checked_mul(b).ok_or(Error::Bounds)}
fn align(a:u64)->Result<u64> {a.checked_add(255).map(|v|v&!255).ok_or(Error::Bounds)}
impl Layout {
    /// These are the original available matrix shapes, not Request admission
    /// or padding policy. Prefill may compose waves; parallel prefill needs
    /// its own original specializations before selecting larger row counts.
    pub fn for_rows(schema:&Schema<'_>,rows:u32)->Result<Self> {
        let f=schema.facts();if ![1,16].contains(&rows) || rows>f.batch || f.attention_maximum==0 {return Err(Error::Unsupported);}
        let r=rows as u64;let h=f.hidden as u64;let i=f.intermediate as u64;
        let q=mul(f.query_heads as u64,f.head_dim as u64)?;let k=mul(f.kv_heads as u64,f.head_dim as u64)?;
        let [kh,vh,kd,vd,_]=schema.linear_geometry()?.map(u64::from);let v=mul(vh,vd)?;let channels=2*mul(kh,kd)?+v;
        let packed=(channels+v).max(2*q+2*k);let max_inner=h.max(q).max(v);
        let mut workspace=0;for n in 0..schema.templates()? {if let (_,Template::Fp8(t))=schema.template(n)? {workspace=workspace.max(t.workspace_bytes());}}
        if workspace==0 {return Err(Error::Missing);}
        // Original PyTorch setReduceConfig's maximum vector4 CTA split count.
        // Actual SM/thread geometry still selects the live call's split count.
        let max_sample_splits=(f.vocab as u64).div_ceil(512).div_ceil(16);
        let sf_rows=r.div_ceil(128)*128;let sf_columns=h.max(i).div_ceil(64)*4;
        let mut result=Self{key:f.key,rows,bytes:0,spans:[Span::default();COUNT]};
        let mut take=|b:Buffer,elements:u64,width:u64|->Result<()> {
            let start=align(result.bytes)?;let bytes=mul(elements,width)?;
            if bytes==0 {return Err(Error::Bounds);}
            result.spans[b as usize]=Span{offset:start,bytes};result.bytes=start.checked_add(bytes).ok_or(Error::Bounds)?;Ok(())
        };
        for (b,columns,width) in [
            (Buffer::Residual,h,2),(Buffer::Hidden,h,2),(Buffer::Packed,packed,2),(Buffer::QuantFp8,max_inner,1),
            (Buffer::GateBa,2*vh,2),(Buffer::Qkv,channels,2),(Buffer::Z,v,2),(Buffer::A,vh,2),(Buffer::B,vh,2),
            (Buffer::Value,v,2),(Buffer::Normalized,v.max(q),2),(Buffer::Rstd,vh,4),
            (Buffer::Query,q,2),(Buffer::Key,k,2),(Buffer::Gate,q,2),(Buffer::KeyDiv,k,2),(Buffer::ValueDiv,k,2),
            (Buffer::KeyFp8,k,1),(Buffer::ValueFp8,k,1),(Buffer::Attention,q,2),
            (Buffer::GateUp,2*i,2),(Buffer::Activation,i,2),(Buffer::QuantFp4,h.max(i),1),
            (Buffer::Logits,f.vocab as u64,2),(Buffer::LogitsFloat,f.vocab as u64,4),
        ] {take(b,mul(r,columns)?,width)?;}
        take(Buffer::ScaleFp4,mul(sf_rows,sf_columns)?,1)?;
        take(Buffer::Fp8Workspace,workspace,1)?;take(Buffer::GateWorkspace,mul(mul(r,2*vh)?,16)?,2)?;
        let partial_rows=mul(r,f.attention_maximum as u64)?;
        take(Buffer::AttentionPartial,mul(partial_rows,q)?,2)?;take(Buffer::AttentionLse,mul(partial_rows,f.query_heads as u64)?,4)?;
        take(Buffer::SamplePartial,mul(r,max_sample_splits)?,16)?;take(Buffer::Semaphores,r,4)?;take(Buffer::Tokens,r,8)?;
        // The owner initializes this separate immutable source once, before
        // any accepted Step: original XMMA resets and sampler semaphores.
        take(Buffer::Zeros,4096,1)?;result.bytes=align(result.bytes)?;Ok(result)
    }
    pub fn rows(&self)->u32 {self.rows}
    pub(super) fn key(&self)->u64 {self.key}
    pub fn bytes(&self)->u64 {self.bytes}
    pub fn view<'a>(&self,range:MappedRange<'a>,buffer:Buffer)->Result<MappedRange<'a>> {
        if range.bytes()<self.bytes || range.address()%256!=0 {return Err(Error::Bounds);}
        let s=self.spans[buffer as usize];let base=range.address()-range.mapping().virtual_address();
        MappedRange::new(range.mapping(),base.checked_add(s.offset).ok_or(Error::Bounds)?,s.bytes)
    }
}
