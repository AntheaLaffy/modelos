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
    let bank=bank(data,l,0)?;
    for r in 0..bank.ranges(){let range=bank.range(r)?;
        if range.bytes&4095!=0||range.canonical&4095!=0{return Err(-22);}
        // Every slot uses the same canonical decoder and page alignment.
        for slot in 1..s.count{if bank_for(data,l,slot)?.range(r)?.selected&4095!=0{return Err(-22);}}
    }
    Ok(())
}
pub(super) fn bank<'a>(data:&'a[u8],l:&Live,slot:u32)->Result<crate::memory::state::Bank<'a>,i32> {
    bank_for(data,l,slot)
}
fn bank_for<'a>(data:&'a[u8],l:&Live,slot:u32)->Result<crate::memory::state::Bank<'a>,i32>{
    crate::memory::state::Bank::new(data.get(l.slots.rows as usize..).ok_or(-22)?,l.slots.count,slot)
}
