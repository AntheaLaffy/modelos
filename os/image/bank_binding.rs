// SPDX-License-Identifier: MIT
//! The selected bank is tied to retained Object leases and actual mappings.
//! Nominal bank0 addresses are inputs, never evidence of current ownership.
use crate::{gpu::page_tables::Mapping,memory::{Lease,ObjectId,state::{Bank,Region}}};
pub struct BankObject<'a>{pub range:u32,pub owner:&'a Lease,pub mapping:&'a Mapping}
pub struct BankBinding<'a>{bank:Bank<'a>,objects:&'a[BankObject<'a>]}
/// Both the owner assignment and actual mapping remain borrowed. This range
/// does not initialize data or publish a Commit/Step completion.
pub struct BoundRange<'a>{owner:&'a Lease,mapping:&'a Mapping,offset:u64,bytes:u64}
impl<'a> BoundRange<'a>{
    pub fn object(&self)->ObjectId{self.owner.object()}
    pub fn mapping(&self)->&'a Mapping{self.mapping}
    pub fn offset(&self)->u64{self.offset}
    pub fn bytes(&self)->u64{self.bytes}
    pub fn address(&self)->u64{self.mapping.virtual_address()+self.offset}
}
impl<'a> BankBinding<'a>{
    /// `owner` is the Engine's retained assignment for this selected bank, not
    /// an identity inferred from the rebound canonical alias. Initializing its
    /// bytes and excluding writers remain the same Engine Step's obligations.
    pub fn new(bank:Bank<'a>,objects:&'a[BankObject<'a>])->Result<Self,i32>{
        if objects.len()!=bank.ranges() as usize{return Err(-22);}
        for(i,o)in objects.iter().enumerate(){let r=bank.range(o.range)?;
            if o.owner.object()!=o.mapping.object()||o.mapping.virtual_address()!=r.selected
                ||o.mapping.bytes()!=r.bytes{return Err(-116);}
            for old in &objects[..i]{
                if old.range==o.range||old.owner.object()==o.owner.object(){return Err(-22);}
            }
        }Ok(Self{bank,objects})
    }
    pub fn selected(&self)->u32{self.bank.selected()}
    pub fn range(&self,address:u64,bytes:u64)->Result<BoundRange<'a>,i32>{
        let(i,offset)=self.bank.locate(address,bytes)?;
        let o=self.objects.iter().find(|o|o.range==i).ok_or(-2)?;
        Ok(BoundRange{owner:o.owner,mapping:o.mapping,offset,bytes})
    }
    /// Covers page-map readback, running state and all draft mirrors with the
    /// same retained bank identity. Late errors leave every Region unchanged.
    pub fn project(&self,regions:&mut[Region])->Result<(),i32>{
        for r in regions.iter(){self.range(r.address,r.bytes)?;if r.mirror!=0{self.range(r.mirror,r.bytes)?;}}
        for r in regions{r.address=self.range(r.address,r.bytes)?.address();if r.mirror!=0{r.mirror=self.range(r.mirror,r.bytes)?.address();}}
        Ok(())
    }
}
