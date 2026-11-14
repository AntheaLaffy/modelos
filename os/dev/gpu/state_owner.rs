// SPDX-License-Identifier: MIT
//! The single checkpoint owner's channel/copy/publication state machine.
//! Model adapters supply borrowed operands and bookkeeping, never a loop.
use core::{ffi::c_void,mem::size_of,ptr};
use crate::gpu::{checkpoint_copy::{StateCopy,StateInput,mos_checkpoint_state_copy_start,mos_checkpoint_state_copy_poll},
 state::{Version,mos_commit_clone,mos_commit_initialize,storage,overlap}};
#[repr(C)]#[derive(Clone,Copy)]
pub struct Publication {pub target:*mut Version,pub kind:u32}
type Channel=unsafe extern "C" fn(*mut c_void)->i32;
type Prepare=unsafe extern "C" fn(*mut c_void,*mut StateInput,*mut Publication)->i32;
type Notify=unsafe extern "C" fn(*mut c_void,u32,*const Version,u64)->i32;
#[repr(C)]#[derive(Clone,Copy)]
pub struct Ports {pub acquire:Option<Channel>,pub release:Option<Channel>,pub prepare:Option<Prepare>,pub notify:Option<Notify>}
/// # Safety
/// Stable, disjoint owner metadata and immutable ports. The adapter excludes
/// every writer/placement/teardown from admission through terminal completion;
/// prepare borrows its admitted Image, bank/version, channel and private frame.
/// Phase0 is idle; admission sets phase1/error0. An uncertain copy or callback
/// retains all ownership and error: never turn it into a miss/free/retry.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_state_owner_poll(copy:*mut StateCopy,publication:*mut Publication,
 phase:*mut u32,error:*mut i32,context:*mut c_void,ports:*const Ports,complete:u32)->i32 {
 let inputs=[(copy as usize as u64,size_of::<StateCopy>() as u64),(publication as usize as u64,size_of::<Publication>() as u64),
  (phase as usize as u64,4),(error as usize as u64,4)];
 if context.is_null()||storage(copy,1).is_err()||storage(publication,1).is_err()
  ||storage(phase,1).is_err()||storage(error,1).is_err()||storage(ports,1).is_err(){return -22;}
 for i in 0..inputs.len(){for j in 0..i{if overlap(inputs[i].0,inputs[i].1,inputs[j].0,inputs[j].1){return -22;}}}
 let p=ptr::read(ports);
 if p.acquire.is_none()||p.release.is_none()||p.prepare.is_none()||p.notify.is_none(){return -22;}
 if *error!=0{return *error;}
 if *phase==0{return if complete!=0{1}else{-22};}
 let result=(|| {
  if *phase==1 {
   let rc=p.acquire.unwrap()(context);if rc==-16||rc==-11{return 0;}if rc!=0{return rc;}
   *phase=2;return 0;
  }
  if *phase==2 {
   let mut input=core::mem::zeroed();let mut target=Publication{target:ptr::null_mut(),kind:0};
   let rc=p.prepare.unwrap()(context,&mut input,&mut target);if rc!=0{return rc;}
   if target.kind>2||storage(target.target,1).is_err()||storage(input.version,1).is_err(){return -22;}
   if (target.kind==0&&input.direction!=0)||(target.kind!=0&&input.direction!=1)
    ||(target.kind==2&&(*input.version).position!=0){return -22;}
   // A restore must never rewrite its immutable saved source version.
   if target.kind==1&&target.target==input.version.cast_mut(){return -22;}
   let rc=mos_checkpoint_state_copy_start(copy,&input);if rc!=0{return rc;}
   ptr::write(publication,target);*phase=3;return 0;
  }
  if *phase!=3{return -22;}
  let rc=mos_checkpoint_state_copy_poll(copy);if rc!=1{return rc;}
  let rc=p.release.unwrap()(context);if rc!=0{return rc;}
  let target=ptr::read(publication);let version=(*copy).version;
  let rc=match target.kind {
   0=>{ptr::write(target.target,version);0},
   1=>mos_commit_clone(target.target,&version),
   2=>mos_commit_initialize(target.target),_=>-22,
  };if rc!=0{return rc;}
  let rc=p.notify.unwrap()(context,target.kind,&version,(*copy).payload_bytes);if rc!=0{return rc;}
  *phase=0;1
 })();
 if result<0{*error=result;}result
}
