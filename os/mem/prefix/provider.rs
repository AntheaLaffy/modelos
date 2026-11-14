// SPDX-License-Identifier: MIT
//! The one full-state snapshot provider. Model callbacks only borrow admitted
//! operands; Memory owns mapping, immutable schema and all tier/copy phases.
use core::{ffi::c_void, mem::{align_of,size_of},ptr};
use super::super::{mapped::{self,Mapped,Ports as RamPorts,MovePorts},state_abi::{Version,SchemaWorkspace,FrameLayout}};
use super::snapshot::SnapshotInfo;
type Schema=unsafe extern "C" fn(*mut c_void,*mut *const u8,*mut u64)->i32;
type Describe=unsafe extern "C" fn(*mut c_void,*mut Version,*mut SchemaWorkspace)->i32;
type Current=unsafe extern "C" fn(*mut c_void,*mut Version)->i32;
type Prepare=unsafe extern "C" fn(*mut c_void,*mut c_void,*const FrameLayout,*mut c_void,u64,u64,*const Version,u32)->i32;
type Poll=unsafe extern "C" fn(*mut c_void)->i32;
type ResultVersion=unsafe extern "C" fn(*mut c_void,*mut Version)->i32;
type Guard=unsafe extern "C" fn(*mut c_void,*mut c_void,u32)->i32;
type Observe=unsafe extern "C" fn(*mut c_void,u32,u64);
#[repr(C)]#[derive(Clone,Copy)]
pub struct Ports {
 pub ram:RamPorts,pub movement:MovePorts,
 pub describe:Option<Describe>,pub schema:Option<Schema>,pub read_version:Option<Current>,
 pub prepare:Option<Prepare>,pub poll:Option<Poll>,pub result:Option<ResultVersion>,
 pub guard:Option<Guard>,pub observe:Option<Observe>,pub checkpoint_bytes:u64,
}
#[repr(C)]
struct Provider {frame:FrameLayout,backing:Mapped,version:Version,ports:Ports,schema_bytes:u64,phase:u32,error:i32}
const EMPTY:u32=0;const MAPPING:u32=1;const SAVING:u32=2;const READY:u32=3;
const RESTORING:u32=4;const RETIRING:u32=5;const RETIRED:u32=6;const SUSPENDING:u32=7;
const RAM:u32=8;const RESUMING:u32=9;const TO_DISK:u32=10;const DISK:u32=11;const TO_RAM:u32=12;
extern "C" {
 fn mos_checkpoint_schema_workspace(raw:*const u8,bytes:u64,prefix:u64,position:u64,out:*mut SchemaWorkspace)->i32;
 fn mos_checkpoint_frame_layout(space:*const SchemaWorkspace,out:*mut FrameLayout)->i32;
}
fn offset()->u64 {(size_of::<Provider>() as u64+7)&!7}
unsafe fn get<'a>(raw:*mut c_void)->Result<&'a mut Provider,i32> {
 if raw.is_null()||(raw as usize)%align_of::<Provider>()!=0{return Err(-22);}Ok(&mut *raw.cast())
}
unsafe fn checkpoint(s:&mut Provider)->*mut c_void {(s as *mut Provider).cast::<u8>().add(offset() as usize).cast()}
fn failed(s:&mut Provider,rc:i32)->i32 {if rc<0{s.error=rc;}rc}
unsafe fn schema(s:&Provider,model:*mut c_void)->Result<(*const u8,u64),i32> {
 let mut p=ptr::null();let mut n=0;let rc=s.ports.schema.unwrap()(model,&mut p,&mut n);if rc!=0{return Err(rc);}
 if p.is_null()||n==0||n>isize::MAX as u64||(p as usize).checked_add(n as usize).is_none(){return Err(-22);}Ok((p,n))
}
unsafe fn prepare(s:&mut Provider,model:*mut c_void,direction:u32)->i32 {
 s.ports.prepare.unwrap()(model,checkpoint(s),&s.frame,s.backing.cpu,s.backing.va,s.backing.bytes,&s.version,direction)
}
#[no_mangle]
pub extern "C" fn mos_snapshot_provider_bytes(checkpoint_bytes:u64)->u64 {
 if checkpoint_bytes==0{return 0;}match offset().checked_add(checkpoint_bytes){Some(n) if n<=isize::MAX as u64=>n,_=>0}
}
/// Stable zeroed descriptor of provider_bytes, owned by the original radix.
/// Ports and model views remain valid through every accepted operation.
#[no_mangle]
pub unsafe extern "C" fn mos_snapshot_provider_post(model:*mut c_void,raw:*mut c_void,ports:*const Ports)->i32 {
 let s=match get(raw){Ok(s)=>s,Err(rc)=>return rc};
 if model.is_null()||s.phase!=EMPTY||ports.is_null(){return -22;}
 let p=ptr::read(ports);
 if p.describe.is_none()||p.schema.is_none()||p.read_version.is_none()||p.prepare.is_none()
 ||p.poll.is_none()||p.result.is_none()||p.guard.is_none()||mos_snapshot_provider_bytes(p.checkpoint_bytes)==0{return -22;}
 s.ports=p;
 let rc=p.describe.unwrap()(model,&mut s.version,&mut s.frame.space);if rc!=0{return rc;}
 let (source,n)=match schema(s,model){Ok(v)=>v,Err(rc)=>return rc};
 let mut space=core::mem::zeroed();let rc=mos_checkpoint_schema_workspace(source,n,n,s.version.position,&mut space);if rc!=0{return rc;}
 let rc=mos_checkpoint_frame_layout(&space,&mut s.frame);if rc!=0{return rc;}
 s.schema_bytes=n;s.phase=MAPPING;s.error=0;
 let rc=mapped::mos_mapped_ram_post(&mut s.backing,&p.ram,s.frame.bytes);failed(s,rc)
}
#[no_mangle]
pub unsafe extern "C" fn mos_snapshot_provider_poll(model:*mut c_void,raw:*mut c_void)->i32 {
 let s=match get(raw){Ok(s)=>s,Err(rc)=>return rc};if model.is_null(){return -22;}
 if s.error!=0{return s.error;}if s.phase==READY{return 1;}
 if s.phase==MAPPING {
  let rc=mapped::mos_mapped_ram_poll(&mut s.backing);if rc!=1{return failed(s,rc);}
  let mut current=Version::default();let rc=s.ports.read_version.unwrap()(model,&mut current);if rc!=0{return failed(s,rc);}
  if current!=s.version{return failed(s,-116);}
  let (source,n)=match schema(s,model){Ok(v)=>v,Err(rc)=>return failed(s,rc)};
  if n!=s.schema_bytes||n>s.frame.space.q8{return failed(s,-116);}
  ptr::copy_nonoverlapping(source,s.backing.cpu.cast(),n as usize);
  let rc=prepare(s,model,0);if rc==-16||rc==-11{return 0;}if rc!=0{return failed(s,rc);}
  s.phase=SAVING;return 0;
 }
 if s.phase!=SAVING&&s.phase!=RESTORING{return -22;}
 let rc=s.ports.poll.unwrap()(model);
 if rc==1 {
  let mut saved=Version::default();let result=s.ports.result.unwrap()(checkpoint(s),&mut saved);if result!=0{return failed(s,result);}
  if saved!=s.version{return failed(s,-116);}s.phase=READY;
 }else if rc<0{s.error=rc;}rc
}
#[no_mangle]
pub unsafe extern "C" fn mos_snapshot_provider_restore(model:*mut c_void,raw:*mut c_void)->i32 {
 let s=match get(raw){Ok(s)=>s,Err(rc)=>return rc};
 if model.is_null()||s.phase!=READY||s.error!=0{return -22;}
 let rc=prepare(s,model,1);if rc!=0{return rc;}s.phase=RESTORING;0
}
#[no_mangle]
pub unsafe extern "C" fn mos_snapshot_provider_retire(model:*mut c_void,raw:*mut c_void)->i32 {
 let s=match get(raw){Ok(s)=>s,Err(rc)=>return rc};
 if model.is_null()&&!matches!(s.phase,EMPTY|RETIRED|RAM|DISK){return -22;}
 if !model.is_null()&&s.phase!=EMPTY {let rc=s.ports.guard.unwrap()(model,checkpoint(s),0);if rc!=0{return rc;}}
 if matches!(s.phase,SAVING|RESTORING|TO_DISK|TO_RAM){return -16;}
 if matches!(s.phase,EMPTY|RETIRED){return 1;}
 s.phase=RETIRING;let rc=mapped::mos_mapped_ram_retire(&mut s.backing);if rc==1{s.phase=RETIRED;}rc
}
#[no_mangle]
pub unsafe extern "C" fn mos_snapshot_provider_suspend(model:*mut c_void,raw:*mut c_void,tier:u32)->i32 {
 let s=match get(raw){Ok(s)=>s,Err(rc)=>return rc};if tier!=0&&tier!=2{return -22;}
 if matches!(s.phase,EMPTY|DISK)||(s.phase==RAM&&tier==0){return 1;}
 if s.error!=0{return s.error;}if model.is_null(){return -22;}
 let rc=s.ports.guard.unwrap()(model,checkpoint(s),1);if rc!=0{return rc;}
 if matches!(s.phase,READY|SUSPENDING) {
  s.phase=SUSPENDING;let rc=mapped::mos_mapped_ram_suspend(&mut s.backing);if rc!=1{return rc;}
  s.phase=RAM;if tier==0{return 1;}
 }
 if s.phase==RAM {
  let rc=mapped::mos_mapped_ram_move_post(&mut s.backing,&s.ports.movement,2);
  if rc==-16||rc==-11{return 0;}if rc!=0{return failed(s,rc);}s.phase=TO_DISK;return 0;
 }
 if s.phase!=TO_DISK{return -16;}
 let rc=mapped::mos_mapped_ram_move_poll(&mut s.backing,&s.ports.movement);
 if rc==1 {s.phase=DISK;if let Some(observe)=s.ports.observe{observe(model,2,s.backing.bytes);}}
 else if rc<0{s.error=rc;}rc
}
#[no_mangle]
pub unsafe extern "C" fn mos_snapshot_provider_resume(model:*mut c_void,raw:*mut c_void)->i32 {
 let s=match get(raw){Ok(s)=>s,Err(rc)=>return rc};if model.is_null(){return -22;}
 if matches!(s.phase,EMPTY|READY){return 1;}if s.error!=0{return s.error;}
 if s.phase==DISK {
  let rc=mapped::mos_mapped_ram_move_post(&mut s.backing,&s.ports.movement,0);
  if rc==-16||rc==-11{return 0;}if rc!=0{return failed(s,rc);}s.phase=TO_RAM;return 0;
 }
 if s.phase==TO_RAM {
  let rc=mapped::mos_mapped_ram_move_poll(&mut s.backing,&s.ports.movement);if rc!=1{return failed(s,rc);}
  s.phase=RAM;if let Some(observe)=s.ports.observe{observe(model,0,s.backing.bytes);}
 }
 if !matches!(s.phase,RAM|RESUMING){return -16;}
 if s.phase==RAM {
  let (source,n)=match schema(s,model){Ok(v)=>v,Err(rc)=>return rc};
  if n!=s.schema_bytes||n>s.frame.space.q8||core::slice::from_raw_parts(source,n as usize)
    !=core::slice::from_raw_parts(s.backing.cpu.cast(),n as usize){return -116;}
 }
 s.phase=RESUMING;let rc=mapped::mos_mapped_ram_resume(&mut s.backing);if rc!=1{return rc;}
 // Native frame operands are rebound by prepare before its next actual post.
 // No stale old-Image pointer is dereferenced while this provider is parked.
 s.phase=READY;1
}
#[no_mangle]
pub unsafe extern "C" fn mos_snapshot_provider_info(raw:*mut c_void,out:*mut SnapshotInfo)->i32 {
 let s=match get(raw){Ok(s)=>s,Err(rc)=>return rc};if out.is_null()||s.phase!=READY||s.error!=0{return -22;}
 ptr::write(out,SnapshotInfo{consumed:s.version.position,payload_bytes:s.frame.space.payload_bytes,backing_bytes:s.backing.bytes});0
}
