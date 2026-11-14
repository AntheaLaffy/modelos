// SPDX-License-Identifier: MIT
//! Checked bank views over the Image's original immutable address rows.
//! The existing ImageCopy binds projected ranges to real Object generations.
use super::{extent,mul,overlap,storage,Region};
use core::{mem::size_of,ptr};
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Bank {
    pub rows:*const u64, pub bytes:u64,
    pub slots:u32, pub ranges:u32, pub selected:u32, pub reserved:u32,
}
impl Bank {
    pub const IDENTITY:Self=Self{rows:ptr::null(),bytes:0,slots:0,ranges:0,selected:0,reserved:0};
    unsafe fn validate(&self)->Result<(),i32> {
        if self.reserved!=0{return Err(-22);}
        if self.ranges==0 {
            if !self.rows.is_null()||self.bytes!=0||self.selected!=0||self.slots>1{return Err(-22);}
            return Ok(());
        }
        if self.slots==0||self.selected>=self.slots{return Err(-22);}
        let stride=u64::from(self.slots)+1;
        let words=mul(stride,u64::from(self.ranges))?;
        if mul(words,8)?!=self.bytes{return Err(-22);}storage(self.rows,words)?;
        for r in 0..u64::from(self.ranges) {
            let row=self.rows.add((r*stride) as usize);let bytes=*row;
            for s in 0..u64::from(self.slots) {
                let address=*row.add(s as usize+1);extent(address,bytes,1<<57)?;
                for pr in 0..=r {
                    let previous=self.rows.add((pr*stride) as usize);
                    for ps in 0..u64::from(self.slots) {
                        if pr==r&&ps>=s{break;}
                        if overlap(address,bytes,*previous.add(ps as usize+1),*previous){return Err(-22);}
                    }
                }
            }
        }
        Ok(())
    }
    unsafe fn address(&self,address:u64,bytes:u64)->Result<u64,i32> {
        if self.ranges==0{return Ok(address);}
        extent(address,bytes,1<<57)?;
        let stride=u64::from(self.slots)+1;
        for r in 0..u64::from(self.ranges) {
            let row=self.rows.add((r*stride) as usize);let base=*row.add(1);let n=*row;
            if address>=base&&address-base<n&&bytes<=n-(address-base) {
                return Ok(*row.add(self.selected as usize+1)+address-base);
            }
        }
        Err(-2)
    }
}
/// # Safety
/// Immutable admitted table held by its Image/bank owner; out-of-band source
/// writers and mapping changes are excluded through the whole transaction.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_bank_validate(bank:*const Bank)->i32 {
    if storage(bank,1).is_err(){return -22;}
    (*bank).validate().map_or_else(|e|e,|_|0)
}
/// Project BOTH actual page-table readback and payload plans, including every
/// mirror, through the same complete bank view. A span must fit one declared
/// range; no guessed delta, partial output or unprojected-address fallback.
/// # Safety
/// The table and every actual Image/Object generation stay held through both
/// copy fences. The caller provides exclusive disjoint Region staging. This
/// changes addresses only; it creates no transport, Commit or cache receipt.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_bank_project(bank:*const Bank,regions:*mut Region,count:u32)->i32 {
    let result=(|| {
        storage(bank,1)?;storage(regions,u64::from(count))?;
        let b=ptr::read(bank);b.validate()?;
        let n=mul(u64::from(count),size_of::<Region>() as u64)?;
        if overlap(regions as usize as u64,n,bank as usize as u64,size_of::<Bank>() as u64)
            || overlap(regions as usize as u64,n,b.rows as usize as u64,b.bytes){return Err(-22);}
        // Validate the ENTIRE batch before changing any operand.
        for i in 0..count as usize {
            let r=ptr::read(regions.add(i));b.address(r.address,r.bytes)?;
            if r.mirror!=0 {b.address(r.mirror,r.bytes)?;}
        }
        for i in 0..count as usize {
            let r=&mut *regions.add(i);r.address=b.address(r.address,r.bytes)?;
            if r.mirror!=0 {r.mirror=b.address(r.mirror,r.bytes)?;}
        }
        Ok(())
    })();result.map_or_else(|e|e,|_|0)
}
#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn independent_range_deltas_and_complete_mirrors_preserve_other_fields(){unsafe{
  let rows=[0x10000,0x10000,0x50000,0xb0000,0x20000,0x20000,0x80000,0x100000];
  let mut bank=Bank{rows:rows.as_ptr(),bytes:64,slots:3,ranges:2,selected:1,reserved:0};
  let original=[Region{address:0x11234,bytes:16,offset:0,mirror:0x22100,role:3,layer:7},
   Region{address:0x2fffc,bytes:4,offset:16,mirror:0,role:6,layer:8}];
  let mut regions=original;assert_eq!(mos_checkpoint_bank_project(&bank,regions.as_mut_ptr(),2),0);
  assert_eq!((regions[0].address,regions[0].mirror,regions[1].address),(0x51234,0x82100,0x8fffc));
  assert_eq!((regions[0].offset,regions[0].role,regions[0].layer),(0,3,7));
  bank.selected=2;regions=original;assert_eq!(mos_checkpoint_bank_project(&bank,regions.as_mut_ptr(),2),0);
  assert_eq!((regions[0].address,regions[0].mirror,regions[1].address),(0xb1234,0x102100,0x10fffc));
  bank.selected=0;regions=original;assert_eq!(mos_checkpoint_bank_project(&bank,regions.as_mut_ptr(),2),0);assert_eq!(regions,original);
  assert_eq!(mos_checkpoint_bank_project(&Bank::IDENTITY,regions.as_mut_ptr(),2),0);assert_eq!(regions,original);
 }}
 #[test] fn late_missing_range_overflow_alias_and_invalid_bank_publish_nothing(){unsafe{
  let mut rows=[0x10000,0x10000,0x50000,0xb0000,0x20000,0x20000,0x80000,0x100000];
  let mut bank=Bank{rows:rows.as_ptr(),bytes:64,slots:3,ranges:2,selected:2,reserved:0};
  let mut regions=[Region{address:0x10004,bytes:4,..Region::default()},Region{address:0x3fffc,bytes:8,..Region::default()}];
  let saved=regions;assert_eq!(mos_checkpoint_bank_project(&bank,regions.as_mut_ptr(),2),-2);assert_eq!(regions,saved);
  regions[1].bytes=4;let saved=regions;bank.selected=3;
  assert_eq!(mos_checkpoint_bank_project(&bank,regions.as_mut_ptr(),2),-22);assert_eq!(regions,saved);
  bank.selected=2;rows[7]=0x50000;assert_eq!(mos_checkpoint_bank_project(&bank,regions.as_mut_ptr(),2),-22);assert_eq!(regions,saved);
  rows[7]=u64::MAX-3;assert_eq!(mos_checkpoint_bank_validate(&bank),-22);
  rows[7]=0x100000;bank.bytes=63;assert_eq!(mos_checkpoint_bank_validate(&bank),-22);
  bank.bytes=64;assert_eq!(mos_checkpoint_bank_project(&bank,rows.as_mut_ptr().cast(),1),-22);
 }}
}
