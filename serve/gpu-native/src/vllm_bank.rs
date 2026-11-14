// SPDX-License-Identifier: MIT
//! CPU resolution of semantic calls to owner-loaded ORIGINAL program entries.
//! Never maps a vLLM call through legacy role numbers or binds by symbol alone.
use core::mem::{align_of,size_of};
use crate::gpu::{ffi::Prepared,vllm_ffi::{CallV2,range,overlap}};

#[repr(C)]
#[derive(Clone,Copy)]
pub struct LoadedV2 {
    pub version:u32,pub structure_bytes:u32,pub generation:u64,
    pub handle:u32,pub max_dynamic_shared:u32,
    pub origin:*const u8,pub origin_bytes:u32,pub entry_bytes:u32,
    pub entry:*const u8,pub prepared:*const Prepared,
}
#[repr(C)]
#[derive(Clone,Copy)]
pub struct BindingV2 {
    pub version:u32,pub structure_bytes:u32,pub handle:u32,
    /// Exact ELF section extent + requested dynamic bytes. The QMD builder
    /// applies its hardware minimum/alignment; no invented reserved prefix.
    pub shared_bytes:u32,pub local_bytes:u32,pub reserved:u32,
    pub generation:u64,pub prepared:*const Prepared,
}
unsafe fn read<'a,T>(p:*const T,out:(usize,usize))->Option<&'a T> {
    let r=range(p as usize,size_of::<T>(),align_of::<T>())?;
    if overlap(r,out){return None;}Some(unsafe{&*p})
}
unsafe fn bytes<'a>(p:*const u8,n:usize,max:usize,out:(usize,usize))->Option<&'a[u8]> {
    if n==0 || n>max{return None;}
    let r=range(p as usize,n,1)?;if overlap(r,out){return None;}
    Some(unsafe{core::slice::from_raw_parts(p,n)})
}
fn original_name(b:&[u8])->bool {
    !b.is_empty() && b.len()<=512 && b.iter().all(|v|v.is_ascii_alphanumeric() || b"._-/:".contains(v))
}

/// # Safety
/// Every CPU input is initialized, readable and stable until return; output
/// is exclusive. The owner supplies ONLY successfully loaded/linked programs,
/// their actual Prepared entry templates, admitted module origins and a live
/// load generation. Import resolution (__assertfail/syscalls), code/constants/
/// local backing and mapping leases are NOT established by this lookup. A
/// generation is an owner contract, not proof that GPU memory is populated.
/// Result aliases no input and remains unchanged on ALL failures. No Program
/// publication/rebinding/kernel/GPU work occurs. Caller copies borrowed call
/// arguments privately and discards the whole Step after any lookup failure.
#[no_mangle]
pub unsafe extern "C" fn mos_native_vllm8b_resolve_call_v2(call:*const CallV2,
    bank:*const LoadedV2,count:usize,generation:u64,out:*mut BindingV2)->i32 {
    let Some(out_range)=range(out as usize,size_of::<BindingV2>(),align_of::<BindingV2>())else{return -22;};
    let Some(c)=(unsafe{read(call,out_range)})else{return -22;};
    if c.version!=2 || c.structure_bytes as usize!=size_of::<CallV2>() || c.origin_bytes==0 || c.origin_bytes>512
        || count==0 || count>64 || generation==0{return -22;}
    let Some(origin)=(unsafe{bytes(c.origin,c.origin_bytes as usize,512,out_range)})else{return -22;};
    let Some(entry)=(unsafe{bytes(c.entry,c.entry_bytes as usize,4096,out_range)})else{return -22;};
    if !original_name(origin) || entry.contains(&0) || unsafe{bytes(c.parameters,c.parameter_bytes as usize,2048,out_range)}.is_none(){return -22;}
    let Some(table_range)=range(bank as usize,count*size_of::<LoadedV2>(),align_of::<LoadedV2>())else{return -22;};
    if overlap(table_range,out_range){return -22;}
    let table=unsafe{core::slice::from_raw_parts(bank,count)};
    let mut found=None;
    // Bound and validate the WHOLE table, including non-selected/stale/duplicate
    // records, before returning any handle. No allocation or large stack table.
    for(i,row)in table.iter().enumerate(){
        if row.version!=2 || row.structure_bytes as usize!=size_of::<LoadedV2>()
            || row.generation!=generation || row.origin_bytes==0 || row.origin_bytes>512 || row.max_dynamic_shared>100*1024{return -22;}
        let Some(s)=(unsafe{bytes(row.origin,row.origin_bytes as usize,512,out_range)})else{return -22;};
        let Some(e)=(unsafe{bytes(row.entry,row.entry_bytes as usize,4096,out_range)})else{return -22;};
        let Some(p)=(unsafe{read(row.prepared,out_range)})else{return -22;};
        if !original_name(s) || e.contains(&0) || p.program==0 || p.program&127!=0 || p.program>=1<<57
            || p.code_bytes==0 || p.registers==0 || p.registers>255 || p.local_bytes>0xffff0
            || p.parameter_bytes==0 || p.parameter_bytes>2048 || p.constant0_bytes>2048
            || (p.parameter_base as usize).checked_add(p.parameter_bytes as usize).is_none_or(|n|n>p.constant0_bytes)
            || p.shared_section_bytes>100*1024{return -22;}
        for old in &table[..i]{
            // Earlier entries and their nested regions have already passed.
            let os=unsafe{core::slice::from_raw_parts(old.origin,old.origin_bytes as usize)};
            let oe=unsafe{core::slice::from_raw_parts(old.entry,old.entry_bytes as usize)};
            if row.handle==old.handle || (s==os && e==oe){return -22;}
        }
        if origin==s && entry==e{
            if c.parameter_bytes!=p.parameter_bytes || c.dynamic_shared>row.max_dynamic_shared{return -22;}
            let Some(shared)=p.shared_section_bytes.checked_add(c.dynamic_shared)else{return -22;};
            if shared.max(1024).checked_add(127).is_none_or(|n|(n&!127)>100*1024){return -95;}
            let Some(threads)=c.block.iter().try_fold(1u32,|a,&v|a.checked_mul(v))else{return -22;};
            let warp_regs=(p.registers*32+255)&!255;
            let max_threads=(65536/warp_regs/4)*4*32;
            if c.grid.contains(&0) || c.grid[0]>0x7fffffff || c.grid[1]>65535 || c.grid[2]>65535
                || c.block.contains(&0) || c.block[0]>1024 || c.block[1]>1024 || c.block[2]>64
                || threads>1024 || threads>max_threads{return -22;}
            found=Some(BindingV2{version:2,structure_bytes:size_of::<BindingV2>()as u32,
                handle:row.handle,shared_bytes:shared,local_bytes:p.local_bytes,reserved:0,
                generation,prepared:row.prepared});
        }
    }
    let Some(binding)=found else{return -2;};
    unsafe{out.write(binding);}0
}
