// SPDX-License-Identifier: MIT
//! Slot views and charged host scratch derived from one immutable Image.
use core::mem::size_of;
use super::{live::Live, record};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slots {
    pub count:u32, pub ranges:u32, pub port_va:u64, pub port_bytes:u64,
    pub rows:u32, reserved:u32,
}
pub(super) fn validate(data:&[u8],l:&Live)->Result<(),i32> {
    let s=l.slots;let count=u64::from(s.count);let ranges=u64::from(s.ranges);
    let words=count.checked_add(1).ok_or(-22)?;
    let bytes=ranges.checked_mul(words).and_then(|n|n.checked_mul(8)).ok_or(-22)?;
    if count==0 || s.reserved!=0 || s.rows as usize!=size_of::<Live>()
        || (s.rows as u64).checked_add(bytes)!=Some(data.len() as u64)
        || (ranges==0 && (count!=1 || s.port_bytes!=0))
        || (s.port_bytes==0 && s.port_va!=0)
        || (s.port_bytes!=0 && s.port_bytes<count.checked_mul(8).ok_or(-22)?)
    {return Err(-22);}
    if s.port_bytes!=0 && (s.port_va==0 || s.port_va&3!=0 || s.port_va>=1<<47 || s.port_bytes>(1<<47)-s.port_va) {return Err(-22);}
    let word=|r:u64,k:u64|record::<u64>(data,u64::from(s.rows)+(r*words+k)*8);
    for r in 0..ranges {
        let n=word(r,0)?;
        if n==0 || n&4095!=0 {return Err(-22);}
        for k in 0..count {
            let at=word(r,k+1)?;
            if at==0 || at&4095!=0 || at>=1<<47 || n>(1<<47)-at {return Err(-22);}
            for pr in 0..=r {
                let pn=word(pr,0)?;
                for pk in 0..count {
                    if pr==r && pk>=k {break;}
                    let p=word(pr,pk+1)?;
                    if at<p+pn && p<at+n {return Err(-22);}
                }
            }
        }
    }
    Ok(())
}
/// Translate only the Image-declared slot schema. The Instance must separately
/// borrow its actual Object-generation mapping before using the returned VA.
pub fn address(data:&[u8],l:&Live,slot:u32,address:u64)->Result<u64,i32> {
    if address==0 || slot>=l.slots.count {return Err(-22);}
    if slot==0 {return Ok(address);}
    let words=u64::from(l.slots.count)+1;
    for r in 0..u64::from(l.slots.ranges) {
        let row=u64::from(l.slots.rows)+r*words*8;
        let n:u64=record(data,row)?;let base:u64=record(data,row+8)?;
        if address>=base && address-base<n {
            let target:u64=record(data,row+(u64::from(slot)+1)*8)?;
            return target.checked_add(address-base).ok_or(-22);
        }
    }
    Err(-2)
}
