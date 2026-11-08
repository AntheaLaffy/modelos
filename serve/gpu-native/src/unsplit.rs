// SPDX-License-Identifier: MIT
//! Fresh arguments for the measured static-N/K, BN16/BK128/stages3 kernels.
use crate::{Error, Result};
pub const SHARED: u32 = 16384;
pub struct Matrix {
    pub rows: u32, pub inner: u32,
    pub input: u64, pub weight: u64, pub output: u64,
}
pub struct Launch {pub parameters: [u8;48],pub grid: [u32;3]}
impl Matrix {
    pub fn build(&self) -> Result<Launch> {
        let (m,k)=(self.rows,self.inner);
        if !matches!(m,4|16) || !matches!(k,2048|3072) || (m==4 && k==3072) {
            return Err(Error::Bounds);
        }
        let spans=[(self.input,u64::from(m)*u64::from(k)*2),
            (self.weight,1024*u64::from(k)*2),(self.output,u64::from(m)*1024*2)];
        for (i,&(p,bytes)) in spans.iter().enumerate() {
            let end=p.checked_add(bytes).ok_or(Error::Bounds)?;
            if p==0 || p&15!=0 || end>1u64<<57 {return Err(Error::Invalid);}
            if spans[..i].iter().any(|&(q,len)|p<q+len && q<end) {return Err(Error::Invalid);}
        }
        let mut parameters=[0u8;48];
        for (offset,value) in [(0,self.input),(8,self.weight),(16,self.output)] {
            parameters[offset..offset+8].copy_from_slice(&value.to_le_bytes());
        }
        parameters[24..28].copy_from_slice(&m.to_le_bytes());
        // Driver parameters32/40 are unused global/profile scratch pointers.
        // Zero them and padding; N/K are compiled into the selected program.
        Ok(Launch{parameters,grid:[64,1,1]})
    }
}
