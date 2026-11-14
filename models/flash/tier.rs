// SPDX-License-Identifier: MIT
//! Immutable Expert catalogue borrowed from the activated Image.
use core::{ffi::c_void,mem::size_of,slice};
use super::record;
#[repr(C)]
#[derive(Clone,Copy)]
struct Header {magic:[u8;8],version:u32,header:u32,bytes:u64,layers:u32,experts:u32,
    formats:u32,pcie:u32,initial:u32,keys:u32,ple:[u8;16]}
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Format {n:u32,ff:u32,gu_type:u32,down_type:u32,gu_row:u64,down_row:u64,
    up:u64,down:u64,tail:u64,bytes:u64,act:u64,hidden:u64,hadamard:u32,reserved:u32}
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Initial {flags:u32,ram_allocation:u32,gpu_allocation:u32,slot:i32,
    ram_offset:u64,gpu_offset:u64,gpu_va:u64,ram_gpu_va:u64,last_used:u64,bytes:u64,cpu:u64,epoch:u64,
    readers:u32,moving:u32,preferred:u32,observed:u32}
#[repr(C)]
pub struct Image {layers:u32,experts:u32,formats:*const Format,pcie:*const u32,initial:*const Initial}
#[repr(C)]
pub struct Source {image:Image,keys:*const [[u8;16];3],ple:*const u8}
fn parse(data:&[u8])->Result<Source,i32> {
    if data.as_ptr() as usize&7!=0 {return Err(-22);}
    let h:Header=record(data,0)?;
    let layers=u64::from(h.layers);let count=layers.checked_mul(u64::from(h.experts)).ok_or(-22)?;
    let pcie=u64::from(h.formats).checked_add(layers.checked_mul(size_of::<Format>() as u64).ok_or(-22)?).ok_or(-22)?;
    let initial=pcie.checked_add(layers*4).and_then(|n|n.checked_add(7)).ok_or(-22)? & !7;
    let keys=initial.checked_add(count.checked_mul(size_of::<Initial>() as u64).ok_or(-22)?).ok_or(-22)?;
    if h.magic!=*b"MOSEXPR1" || h.version!=1 || h.header as usize!=size_of::<Header>()
        || h.bytes!=data.len() as u64 || count==0 || count>u32::MAX as u64
        || h.formats!=h.header || u64::from(h.pcie)!=pcie || u64::from(h.initial)!=initial
        || u64::from(h.keys)!=keys || keys.checked_add(layers*48)!=Some(h.bytes)
        || h.ple==[0;16] {return Err(-22);}
    for l in 0..layers {
        let f:Format=record(data,u64::from(h.formats)+l*size_of::<Format>() as u64)?;
        if f.n==0 || f.ff==0 || f.gu_row==0 || f.down_row==0 || f.bytes==0 || f.act==0 || f.hidden==0
            || f.reserved!=0 || f.gu_row.checked_mul(u64::from(f.ff))!=Some(f.up)
            || f.up.checked_mul(2)!=Some(f.down)
            || f.down_row.checked_mul(u64::from(f.n)).and_then(|n|n.checked_add(f.down))!=Some(f.bytes)
        {return Err(-22);}
        for e in 0..u64::from(h.experts) {
            let i:Initial=record(data,initial+(l*u64::from(h.experts)+e)*size_of::<Initial>() as u64)?;
            if i.flags==0 || i.flags&!3!=0 || (i.flags&2!=0)!=(i.slot>=0)
                || (i.flags&2!=0 && i.gpu_va==0) || (i.flags&1!=0 && i.ram_gpu_va==0)
                || i.bytes!=f.bytes || i.cpu!=0 || i.epoch!=0 || i.readers!=0 || i.moving!=0
            {return Err(-22);}
        }
        for k in 0..3 {
            if record::<[u8;16]>(data,keys+l*48+k*16)?==[0;16] {return Err(-22);}
        }
    }
    Ok(Source{image:Image{layers:h.layers,experts:h.experts,
        formats:unsafe{data.as_ptr().add(h.formats as usize).cast()},
        pcie:unsafe{data.as_ptr().add(h.pcie as usize).cast()},
        initial:unsafe{data.as_ptr().add(h.initial as usize).cast()}},
        keys:unsafe{data.as_ptr().add(h.keys as usize).cast()},ple:unsafe{data.as_ptr().add(48)}})
}
/// # Safety
/// This immutable extent lives through all borrowers; out is disjoint writable storage.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_expert_source(raw:*const c_void,bytes:u64,out:*mut Source)->i32 {
    if raw.is_null() || out.is_null() || bytes>isize::MAX as u64 {return -22;}
    match parse(slice::from_raw_parts(raw.cast(),bytes as usize)) {Ok(s)=>{out.write(s);0},Err(e)=>e}
}

/// Bind host workspace to the CPU implementation that will execute the Op.
/// The capture's quantized hidden-row size is not the CPU's private ActQ ABI.
/// Model/blob geometry is retained; only per-task host scratch is rebound.
/// # Safety
/// source is admitted and exclusively owned. formats is disjoint owner storage
/// retained through all CPU borrowers; hidden_bytes is a pure workspace query.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_expert_cpu_bind(
    source:*mut Source,formats:*mut Format,bytes:u64,
    hidden_bytes:Option<unsafe extern "C" fn(u32,u32)->u64>,
)->i32 {
    if source.is_null() || formats.is_null() || formats as usize&7!=0 {return -22;}
    let Some(hidden_bytes)=hidden_bytes else {return -22;};
    let s=&mut *source;
    let count=s.image.layers as usize;
    let required=match count.checked_mul(size_of::<Format>()) {Some(n)=>n,None=>return -22};
    if count==0 || s.image.formats.is_null() || bytes<required as u64 {return -22;}
    let a=s.image.formats as usize;let b=formats as usize;
    let Some(aend)=a.checked_add(required) else {return -22;};
    let Some(bend)=b.checked_add(required) else {return -22;};
    let own=source as usize;let Some(own_end)=own.checked_add(size_of::<Source>()) else {return -22;};
    if (a<bend&&b<aend)||(own<bend&&b<own_end) {return -22;}
    // Reject unsupported CPU formats before writing any owner storage.
    for n in 0..count {
        let f=&*s.image.formats.add(n);
        if hidden_bytes(f.down_type,f.ff)==0 {return -22;}
    }
    for n in 0..count {
        let mut f=*s.image.formats.add(n);
        f.hidden=hidden_bytes(f.down_type,f.ff);
        formats.add(n).write(f);
    }
    s.image.formats=formats;
    0
}
