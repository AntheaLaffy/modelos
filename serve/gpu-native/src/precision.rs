// SPDX-License-Identifier: MIT
//! Fresh arguments for source-compiled BF16 dot -> FP32 partial -> BF16 sum.
//! PARTS16/BN64/BK64 and the driver ABI are witnessed by the CUDA component.
use crate::{Error, Result};
pub const PARTS: u32 = 16;
pub const SHARED: u32 = 10240;
pub struct Matrix {
    pub rows: u32, pub columns: u32, pub inner: u32,
    pub input: u64, pub weight: u64, pub output: u64, pub partial: u64,
}
pub struct Launch {
    pub partial: [u8;56], pub reduction: [u8;40],
    pub grid: [u32;3], pub reduction_grid: [u32;3], pub workspace_bytes: u64,
}
impl Matrix {
    pub fn build(&self) -> Result<Launch> {
        let (m,n,k)=(self.rows,self.columns,self.inner);
        if m==0 || m>16 || n==0 || k==0 || n>i32::MAX as u32 || k>i32::MAX as u32 {
            return Err(Error::Bounds);
        }
        let elements=u64::from(m)*u64::from(n);
        if elements*u64::from(PARTS)>i32::MAX as u64 {return Err(Error::Bounds);}
        let workspace=elements*u64::from(PARTS)*4;
        let spans=[(self.input,u64::from(m)*u64::from(k)*2),
            (self.weight,u64::from(n)*u64::from(k)*2),
            (self.output,elements*2),(self.partial,workspace)];
        for (i,&(p,bytes)) in spans.iter().enumerate() {
            let end=p.checked_add(bytes).ok_or(Error::Bounds)?;
            if p==0 || p&15!=0 || end>1u64<<57 {return Err(Error::Invalid);}
            if spans[..i].iter().any(|&(q,len)|p<q+len && q<end) {return Err(Error::Invalid);}
        }
        let mut partial=[0u8;56];
        for (offset,value) in [(0,self.input),(8,self.weight),(16,self.partial)] {
            partial[offset..offset+8].copy_from_slice(&value.to_le_bytes());
        }
        for (offset,value) in [(24,m),(28,n),(32,k)] {
            partial[offset..offset+4].copy_from_slice(&value.to_le_bytes());
        }
        // Driver parameters40/48 are unused global/profile scratch pointers.
        // These kernels require zero bytes there; padding and pointers stay0.
        let mut reduction=[0u8;40];
        reduction[..8].copy_from_slice(&self.partial.to_le_bytes());
        reduction[8..16].copy_from_slice(&self.output.to_le_bytes());
        reduction[16..20].copy_from_slice(&(elements as u32).to_le_bytes());
        Ok(Launch{partial,reduction,grid:[n.div_ceil(64),PARTS,1],
            reduction_grid:[(elements as u32).div_ceil(256),1,1],workspace_bytes:workspace})
    }
}
