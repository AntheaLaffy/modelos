// SPDX-License-Identifier: MIT
//! Step input epochs, retained through compute and transfer retirement.
//! Memory owns pins and placement; this module only owns the borrowed list.
use crate::memory::placement::{Group, Residency, mos_group_pin, mos_group_release};
use core::{mem::{align_of,size_of},ptr};
/// One pinned Memory Group key and the epoch its pin returned.
#[repr(C)]
#[derive(Clone,Copy,Default)]
pub struct Lease {pub key:u64,pub epoch:u64}
/// The Group pins one Step reads: keys, capacity and the borrowed records.
#[repr(C)]
pub struct Inputs {pub group:*mut Group,pub leases:*mut Lease,pub count:u32,pub capacity:u32}
impl Default for Inputs {
 fn default()->Self {Self {group:ptr::null_mut(),leases:ptr::null_mut(),count:0,capacity:0}}
}
fn span<T>(p:*const T,n:usize)->Option<(usize,usize)> {
 let bytes=n.checked_mul(size_of::<T>())?;
 if bytes>isize::MAX as usize || (n!=0&&(p.is_null()||p as usize%align_of::<T>()!=0)){return None;}
 Some((p as usize,(p as usize).checked_add(bytes)?))
}
fn overlaps(a:(usize,usize),b:(usize,usize))->bool {a.0<a.1&&b.0<b.1&&a.0<b.1&&b.0<a.1}
/// # Safety
/// Serialized stable Memory Group and keys; charged records and state are
/// exclusive/disjoint. No device may use these new inputs until success.
pub unsafe extern "C" fn mos_inputs_begin(s:*mut Inputs,g:*mut Group,keys:*const u32,
 count:u32,base:u64,records:*mut Lease,capacity:u32)->i32 {
 let Some(state)=span(s,1) else{return -22};
 if (*s).count!=0||!(*s).group.is_null(){return -16;}
 let Some(group)=span(g,1) else{return -22};
 let Some(keys_range)=span(keys,count as usize) else{return -22};
 let Some(records_range)=span(records,capacity as usize) else{return -22};
 let Ok(members)=usize::try_from((*g).count) else{return -22};
 let Some(table)=span::<Residency>((*g).table,members) else{return -22};
 if count>capacity || overlaps(state,records_range)
  || [group,keys_range,table].iter().any(|r|overlaps(*r,state)||overlaps(*r,records_range)) {return -22;}
 for i in 0..count as usize {
  if base.checked_add(*keys.add(i) as u64).is_none_or(|key|key>=(*g).count){return -22;}
 }
 if count==0{return 0;}
 ptr::write(s,Inputs {group:g,leases:records,count:0,capacity});
 for i in 0..count as usize {
  let key=base+*keys.add(i) as u64;let mut epoch=0;
  let rc=mos_group_pin(g,key,&mut epoch);
  if rc!=0 {
   // Admission has not published device work; rolling back these pins is fenced.
   return if mos_inputs_end(s,1)==0 {rc}else{-117};
  }
  ptr::write(records.add(i),Lease {key,epoch});(*s).count+=1;
 }
 0
}
/// # Safety
/// The same serialized state/records and Memory Group stay live. `fenced=1`
/// asserts that ALL CPU, compute and transfer users have retired or were never
/// published. A timeout, partial disk flush or queue-tail observation is not it.
pub unsafe extern "C" fn mos_inputs_end(s:*mut Inputs,fenced:u32)->i32 {
 if span(s,1).is_none()||fenced>1{return -22;}
 if (*s).group.is_null(){return if (*s).count==0 {0}else{-22};}
 if (*s).count>(*s).capacity||span((*s).leases,(*s).capacity as usize).is_none(){return -22;}
 if fenced==0{return -16;}
 while (*s).count!=0 {
  let lease=ptr::read((*s).leases.add((*s).count as usize-1));
  let rc=mos_group_release((*s).group,lease.key,lease.epoch);
  if rc!=0{return rc;} // Keep this exact uncertain lease and every earlier one.
  (*s).count-=1;
 }
 ptr::write(s,Inputs::default());0
}
#[cfg(test)]
#[path="inputs_tests.rs"]
mod tests;
