// SPDX-License-Identifier: MIT
//! Slot views and charged host scratch derived from one immutable Image.
use core::{ffi::c_void, mem::size_of, slice};
use super::{live::Live, record};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slots {
    pub count:u32, pub ranges:u32, pub port_va:u64, pub port_bytes:u64,
    pub rows:u32, reserved:u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Abi {version:u32, commit:u32, sequence:u32, copy:u32}
#[repr(C)]
pub struct Workspace {
    bytes:u64,banks:u64,versions:u64,commits:u64,copies:u64,counts:u64,
    histories:u64,sequences:u64,ple_counts:u64,ple_histories:u64,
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
fn layout(l:&Live,base:u64,abi:Abi)->Result<Workspace,i32> {
    for n in [abi.version,abi.commit,abi.sequence,abi.copy] {
        if n==0 || n&3!=0 {return Err(-22);}
    }
    let count=u64::from(l.slots.count);let ranges=u64::from(l.slots.ranges);
    let mut end=base;
    let mut take=|n:u64,stride:u64|->Result<u64,i32>{
        let at=end.checked_add(7).ok_or(-22)? & !7;
        end=at.checked_add(n.checked_mul(stride).ok_or(-22)?).ok_or(-22)?;Ok(at)
    };
    let banks=take(ranges.checked_mul(count).ok_or(-22)?,4)?;
    let versions=take(count,u64::from(abi.version))?;
    let commits=take(count,u64::from(abi.commit))?;
    let copies=take(ranges.checked_mul(count-1).ok_or(-22)?,u64::from(abi.copy))?;
    let counts=take(count,4)?;let histories=take(count,8)?;
    let sequences=take(count,u64::from(abi.sequence))?;
    let ple_counts=take(count,4)?;let ple_histories=take(count,8)?;
    Ok(Workspace{bytes:end,banks,versions,commits,copies,counts,histories,sequences,ple_counts,ple_histories})
}
/// # Safety
/// raw is immutable through owner retirement; abi/out are disjoint ABI slots.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_slots_layout(raw:*const c_void,bytes:u64,base:u64,abi:*const Abi,out:*mut Workspace)->i32 {
    if raw.is_null() || abi.is_null() || out.is_null() || bytes>isize::MAX as u64 {return -22;}
    let data=slice::from_raw_parts(raw.cast(),bytes as usize);
    if data.len()<size_of::<Live>() || raw as usize&7!=0 {return -22;}
    let live=match record::<Live>(data,0) {Ok(l)=>l,Err(e)=>return e};
    if let Err(e)=super::live::layout(data,0) {return e;}
    match layout(&live,base,abi.read()) {Ok(w)=>{out.write(w);0},Err(e)=>e}
}

/// # Safety
/// source is the admitted immutable Live view retained by the same owner.
/// out names a disjoint writable u64. A missing slot view publishes nothing.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_slot_address(source:*const Live,bank:u32,address:u64,out:*mut u64)->i32 {
    if source.is_null() || out.is_null() || address==0 {return -22;}
    let l=&*source;if bank>=l.slots.count {return -22;}
    if bank==0 {out.write(address);return 0;}
    let words=u64::from(l.slots.count)+1;
    let rows=source.cast::<u8>().add(l.slots.rows as usize).cast::<u64>();
    for r in 0..u64::from(l.slots.ranges) {
        let row=rows.add((r*words) as usize);let n=*row;let base=*row.add(1);
        if address>=base && address-base<n {out.write(*row.add(bank as usize+1)+address-base);return 0;}
    }
    -2
}
