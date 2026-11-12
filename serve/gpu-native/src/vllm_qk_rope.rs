// SPDX-License-Identifier: MIT
//! CPU operands for ONE unchanged original vLLM Qwen3-8B QK/RoPE binary.
//! r8 module61, source cache KKC5...; no authored fusion, device code or dispatch.
use crate::{Error, Result};
pub const ENTRY: &str = "triton_red_fused_1";
pub const CUBIN_SHA256: &str =
    "4563152f241491a3d8ba0cb6bac9c57dd5a81fd50039ebf4a6db2fa4fd8efb93";
pub const RANGES: [[u32;2];11] = [
    [0,8],[8,8],[16,8],[24,8],[32,8],[40,8],[48,8],[56,4],[60,4],[64,8],[72,8],
];
/// Original BF16 packed QKV [rows,6144], Q/K norm weights [128], i64 positions,
/// BF16 cos/sin table [40960,128], separate BF16 Q [rows,32,128]/K [rows,8,128].
/// Owner guarantees positions in [0,40960), object extents, producer ordering,
/// and leases until all consumers finish. All original math remains opaque.
#[derive(Clone,Copy)]
pub struct QkRope {
    pub rows:u32,
    pub qkv:u64,
    pub q_weight:u64,
    pub positions_i64:u64,
    pub cos_sin:u64,
    pub k_weight:u64,
    pub query:u64,
    pub key:u64,
}
pub struct QkRopeLaunch {
    pub parameters:[u8;80],
    pub grid:[u32;3],
    pub block:[u32;3],
    pub dynamic_shared:u32,
    /// V is NOT rewritten by this original binary. Cache writer consumes this
    /// view with 6144-element row stride, rather than pretending it is packed.
    pub value:u64,
    pub value_stride:u64,
}
impl QkRopeLaunch {
    pub fn argument(&self,index:usize)->Result<&[u8]> {
        let &[at,n]=RANGES.get(index).ok_or(Error::Arguments)?;
        Ok(&self.parameters[at as usize..(at+n)as usize])
    }
}
fn span(pointer:u64,bytes:u64)->Result<(u64,u64)> {
    if pointer==0 || pointer&15!=0 {return Err(Error::Invalid);}
    let end=pointer.checked_add(bytes).ok_or(Error::Bounds)?;
    if end>1<<57 {return Err(Error::Bounds);}
    Ok((pointer,end))
}
fn overlaps(a:(u64,u64),b:(u64,u64))->bool {a.0<b.1 && b.0<a.1}
impl QkRope {
    /// Serializes arguments only. Match both ENTRY and CUBIN_SHA256 to the
    /// admitted production resource; a similarly named cache binary differs.
    pub fn build(&self)->Result<QkRopeLaunch> {
        let rows=u64::from(self.rows);
        // The original binary uses signed i32 packed activation indexing.
        if rows==0 || rows*6144>i32::MAX as u64 {return Err(Error::Invalid);}
        let reads=[span(self.qkv,rows*6144*2)?,span(self.q_weight,256)?,
            span(self.positions_i64,rows*8)?,span(self.cos_sin,40960*128*2)?,
            span(self.k_weight,256)?];
        let q=span(self.query,rows*4096*2)?;let k=span(self.key,rows*1024*2)?;
        if overlaps(q,k) || reads.iter().any(|&r|overlaps(q,r)||overlaps(k,r)) {
            return Err(Error::Invalid);
        }
        let mut p=[0u8;80];
        for(i,pointer)in[self.qkv,self.q_weight,self.positions_i64,self.cos_sin,
            self.k_weight,self.query,self.key].into_iter().enumerate(){
            p[i*8..i*8+8].copy_from_slice(&pointer.to_le_bytes());
        }
        let qheads=self.rows*32;let kheads=self.rows*8;
        p[56..60].copy_from_slice(&qheads.to_le_bytes());
        p[60..64].copy_from_slice(&kheads.to_le_bytes());
        // SequentialComboKernelGrid: each branch has its own partial tile.
        // Combining before ceiling would omit the K branch for a one-row Step.
        Ok(QkRopeLaunch {parameters:p,grid:[qheads.div_ceil(64)+kheads.div_ceil(64),1,1],
            block:[128,1,1],dynamic_shared:0,value:self.qkv+5120*2,value_stride:6144})
    }
}
