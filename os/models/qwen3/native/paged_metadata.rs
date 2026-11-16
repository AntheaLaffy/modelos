// SPDX-License-Identifier: MIT
//! Owner-generated paged FA2 metadata, never captured buffers or GPU code.
//! vLLM flash_attn_interface.py uses seqused_k for paged KV; cu_seqlens_k is
//! a dummy shape operand. Zero that owned array instead of copying stack data.
use crate::models::qwen3::native::{paged_attention::Shape,Error,Result};
pub const PAGE_TOKENS:u32=16;
/// Block-table stride of the registered FA2 Program family, not an Image
/// context default. Longer contexts need a compatible selected Program.
pub const PAGES_PER_SEQUENCE:u32=512;
pub struct Sequence<'a> {
    /// Decode input token. Fresh prefill tokens come from prefill_tokens.
    pub token_id:u32,
    /// Includes the token(s) computed by THIS Step, not merely committed KV.
    pub length:u32,
    pub pages:&'a[u32],
}
pub struct Metadata<'a,'b> {
    /// Facts of the selected Image; never inferred from the backend's name.
    pub vocabulary:u32,pub context:u32,
    pub shape:Shape,pub cache_blocks:u32,pub sequences:&'a[Sequence<'b>],
    pub prefill_tokens:&'a[u32],
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Layout {
    pub bytes:u32,pub rows:u32,pub sequences:u32,
    pub ids:u32,pub positions:u32,pub slots:u32,pub query_cu:u32,
    pub key_cu:u32,pub used_key:u32,pub block_table:u32,
}
fn place(cursor:&mut u32,bytes:u32)->u32{let at=*cursor;*cursor=(at+bytes+15)&!15;at}
impl Layout {
    pub fn for_shape(shape:Shape)->Result<Self>{
        let(rows,sequences)=match shape{Shape::Decode{sequences:1|16}=>{
            let Shape::Decode{sequences}=shape else{unreachable!()};(sequences,sequences)},
            Shape::Prefill{tokens:1..=2048}|Shape::ChunkedPrefill{tokens:1..=2048}=>{
                let(Shape::Prefill{tokens}|Shape::ChunkedPrefill{tokens})=shape else{unreachable!()};(tokens,1)},
            Shape::PackedPrefill{tokens_per_sequence:1..=128}=>{
                let Shape::PackedPrefill{tokens_per_sequence}=shape else{unreachable!()};(tokens_per_sequence*16,16)},
            _=>return Err(Error::Unsupported)};
        Self::capacity(rows,sequences)
    }
    /// Storage bound for an admitted Image, not metadata for a particular round.
    /// Actual serialization always chooses for_shape and its original policy.
    pub fn capacity(rows:u32,sequences:u32)->Result<Self>{
        if rows==0 || rows>2048 || sequences==0 || sequences>16 {return Err(Error::Unsupported);}
        let mut cursor=0;
        let ids=place(&mut cursor,rows*4);let positions=place(&mut cursor,rows*8);
        let slots=place(&mut cursor,rows*8);let query_cu=place(&mut cursor,(sequences+1)*4);
        let key_cu=place(&mut cursor,(sequences+1)*4);let used_key=place(&mut cursor,sequences*4);
        let block_table=place(&mut cursor,sequences*PAGES_PER_SEQUENCE*4);
        Ok(Self{bytes:cursor,rows,sequences,ids,positions,slots,query_cu,key_cu,used_key,block_table})
    }
}
fn word(out:&mut[u8],at:u32,value:u32){out[at as usize..at as usize+4].copy_from_slice(&value.to_le_bytes());}
fn wide(out:&mut[u8],at:u32,value:u64){out[at as usize..at as usize+8].copy_from_slice(&value.to_le_bytes());}
fn slot(sequence:&Sequence<'_>,position:u32)->u64 {
    u64::from(sequence.pages[(position/PAGE_TOKENS)as usize])*u64::from(PAGE_TOKENS)+u64::from(position%PAGE_TOKENS)
}
impl Metadata<'_,'_> {
    /// Writes only AFTER all validation, leaving the complete output unchanged
    /// on failure. Output is private owner staging, not a live GPU table.
    /// Owner retains page leases, makes writable pages private/COW as needed,
    /// orders transfer before compute, and commits KV only after its fence.
    pub fn write(&self,out:&mut[u8])->Result<Layout>{
        if self.vocabulary==0||self.context==0{return Err(Error::Invalid);}
        if self.context>PAGES_PER_SEQUENCE*PAGE_TOKENS{return Err(Error::Unsupported);}
        let l=Layout::for_shape(self.shape)?;
        if out.len()<l.bytes as usize{return Err(Error::Bounds);}
        if self.cache_blocks==0 || self.cache_blocks>i32::MAX as u32
            || self.sequences.len()!=l.sequences as usize{return Err(Error::Invalid);}
        let prefill=!matches!(self.shape,Shape::Decode{..});
        let chunked=matches!(self.shape,Shape::ChunkedPrefill{..});
        let per_sequence=if prefill{l.rows/l.sequences}else{0};
        if prefill {
            if self.prefill_tokens.len()!=l.rows as usize || self.sequences.iter().any(|s|
                if chunked{s.length<per_sequence}else{s.length!=per_sequence})
                || self.prefill_tokens.iter().any(|&t|t>=self.vocabulary){return Err(Error::Invalid);}
        }else if !self.prefill_tokens.is_empty(){return Err(Error::Invalid);}
        for (i,sequence) in self.sequences.iter().enumerate() {
            if sequence.length==0 || sequence.length>self.context || sequence.pages.len()>PAGES_PER_SEQUENCE as usize
                || (!prefill && sequence.token_id>=self.vocabulary){return Err(Error::Invalid);}
            let used=sequence.length.div_ceil(PAGE_TOKENS)as usize;
            if sequence.pages.len()<used{return Err(Error::Bounds);}
            if sequence.pages[..used].iter().any(|&p|p>=self.cache_blocks){return Err(Error::Bounds);}
            if prefill {
                // Sequential positions write every offset of each used page;
                // a repeated page would alias two different new token rows.
                for(i,&p)in sequence.pages[..used].iter().enumerate(){
                    if sequence.pages[..i].contains(&p){return Err(Error::Invalid);}
                }
                // Every fresh prefill row writes its KV. Sharing ANY page
                // across these sequences would overwrite another Request.
                for previous in &self.sequences[..i] {
                    let n=previous.length.div_ceil(PAGE_TOKENS)as usize;
                    if sequence.pages[..used].iter().any(|p|previous.pages[..n].contains(p)) {
                        return Err(Error::Invalid);
                    }
                }
            }
        }
        if !prefill {
            for(i,s)in self.sequences.iter().enumerate(){
                let current=slot(s,s.length-1);
                if self.sequences[..i].iter().any(|p|slot(p,p.length-1)==current){return Err(Error::Invalid);}
            }
        }
        let out=&mut out[..l.bytes as usize];out.fill(0);
        // Query-cu is NULL in GQA-swapped decode. Its unused owned backing and
        // dummy key-cu remain canonical zero; used_key carries real lengths.
        if prefill{for i in 1..=l.sequences{word(out,l.query_cu+i*4,i*per_sequence);}}
        for(i,sequence)in self.sequences.iter().enumerate(){
            word(out,l.used_key+i as u32*4,sequence.length);
            for(j,&page)in sequence.pages[..sequence.length.div_ceil(PAGE_TOKENS)as usize].iter().enumerate(){
                word(out,l.block_table+(i as u32*PAGES_PER_SEQUENCE+j as u32)*4,page);
            }
        }
        for row in 0..l.rows {
            let(sequence,position,token)=if prefill{
                let s=&self.sequences[(row/per_sequence)as usize];
                (s,if chunked{s.length-per_sequence+row}else{row%per_sequence},self.prefill_tokens[row as usize])}
                else{let s=&self.sequences[row as usize];(s,s.length-1,s.token_id)};
            word(out,l.ids+row*4,token);wide(out,l.positions+row*8,u64::from(position));
            wide(out,l.slots+row*8,slot(sequence,position));
        }
        Ok(l)
    }
}
