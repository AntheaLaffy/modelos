// SPDX-License-Identifier: MIT
//! Actual ObjectMemory and VA reservations, with explicit polled MMU replies.
extern crate std;
use super::*;
use super::super::{ObjectMemory, Range, Tier, Kind, AddressReservations};
use crate::{disk::{BlockQueue,CacheQueue,ObjectMove,MoveStatus},step::Posted,Error as CoreError,Result as CoreResult};
use core::pin::Pin;
use std::boxed::Box;
use std::{alloc::{alloc_zeroed, dealloc, Layout}, sync::Mutex};
struct Harness {
    memory: ObjectMemory<16,16>, addresses: AddressReservations<16>,
    map_reply: i32, map_error: i32, unmap_error: i32, map_ticket: u64,
    maps: usize, unmaps: usize, releases: usize, frees: usize,
}
static H: Mutex<Option<Harness>> = Mutex::new(None);
unsafe extern "C" fn allocate(_:u32,n:u64,a:u64,out:*mut ObjectId)->i32 {
    let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();
    match h.memory.allocate(Kind::Program,Tier::Ram,n,a) {Ok(id)=>{*out=id;0},Err(_)=>-28}
}
unsafe extern "C" fn address(id:ObjectId,n:u64)->*mut c_void {
    let g=H.lock().unwrap();let h=g.as_ref().unwrap();
    let o=h.memory.objects().find(|o|o.id==id).unwrap();assert!(o.bytes>=n&&o.location.tier==Tier::Ram);
    o.location.address as usize as *mut c_void
}
unsafe extern "C" fn location(id:ObjectId,p:*mut u64,n:*mut u64,t:*mut u32)->i32 {
    let g=H.lock().unwrap();let h=g.as_ref().unwrap();
    let o=h.memory.objects().find(|o|o.id==id).unwrap();*p=o.location.address;*n=o.bytes;*t=o.location.tier as u32;0
}
unsafe extern "C" fn free(id:ObjectId)->i32 {
    let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();
    h.memory.free(id).unwrap();h.frees+=1;0
}
unsafe extern "C" fn acquire(n:u64,a:u64,t:*mut u64,v:*mut u64)->i32 {
    let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();
    let l=h.addresses.reserve(n,a).unwrap();*t=l.ticket;*v=l.range.address;0
}
unsafe extern "C" fn release(t:u64)->i32 {
    let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();
    h.addresses.release(t).unwrap();h.releases+=1;0
}
unsafe extern "C" fn map(_:ObjectId,_:u64,t:*mut u64)->i32 {
    let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();h.maps+=1;*t=h.map_ticket;h.map_error
}
unsafe extern "C" fn unmap(t:u64)->i32 {
    let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();assert_eq!(t,91);
    h.unmaps+=1;h.map_reply=0;h.unmap_error
}
unsafe extern "C" fn poll(t:u64)->i32 {
    let g=H.lock().unwrap();let h=g.as_ref().unwrap();assert_eq!(t,91);h.map_reply
}
struct DiskIo {bytes:[u8;4096],pending:bool,ready:bool,flushes:u32}
static IO:Mutex<DiskIo>=Mutex::new(DiskIo{bytes:[0;4096],pending:false,ready:false,flushes:0});
struct Queue;
impl BlockQueue for Queue {
 fn validate_write(&self,d:u64,n:u64)->CoreResult<()> {
  if (d|n)&511!=0||n==0||d.checked_add(n).is_none_or(|e|e>4096){Err(CoreError::Invalid)}else{Ok(())}
 }
 fn post(&mut self,s:u64,d:u64,n:u32)->CoreResult<Posted>{
  let mut io=IO.lock().unwrap();assert!(!io.pending);
  unsafe{core::ptr::copy_nonoverlapping(io.bytes.as_ptr().add(s as usize),d as *mut u8,n as usize)}
  io.pending=true;io.ready=false;Ok(Posted::Accepted)
 }
 fn post_write(&mut self,s:u64,d:u64,n:u32)->CoreResult<Posted>{
  let mut io=IO.lock().unwrap();assert!(!io.pending);
  unsafe{core::ptr::copy_nonoverlapping(s as *const u8,io.bytes.as_mut_ptr().add(d as usize),n as usize)}
  io.pending=true;io.ready=false;Ok(Posted::Accepted)
 }
 fn max_write_bytes(&self,_:u64,_:u64,_:u32)->u32{4096}
 fn post_flush(&mut self)->CoreResult<Posted>{let mut io=IO.lock().unwrap();assert!(!io.pending);
  io.pending=true;io.ready=false;io.flushes+=1;Ok(Posted::Accepted)}
 fn poll(&mut self)->CoreResult<Option<CoreResult<()>>>{let mut io=IO.lock().unwrap();assert!(io.pending);
  if !core::mem::take(&mut io.ready){return Ok(None)}io.pending=false;Ok(Some(Ok(())))}
}
static MOVE:Mutex<Option<Pin<Box<ObjectMove<CacheQueue<Queue>>>>>>=Mutex::new(None);
unsafe extern "C" fn transfer_post(id:ObjectId,tier:u32,t:*mut u64)->i32 {
 let tier=if tier==0{Tier::Ram}else{Tier::Disk};let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();
 let q=CacheQueue::new(Queue,2<<48,4096).unwrap();let mut j=Box::pin(ObjectMove::new(q,4096).unwrap());
 j.as_mut().begin(&mut h.memory,id,tier,4096,73).unwrap();*MOVE.lock().unwrap()=Some(j);*t=73;0
}
unsafe extern "C" fn transfer_poll(t:u64,result:*mut i32)->i32 {
 assert_eq!(t,73);let mut jobs=MOVE.lock().unwrap();let mut g=H.lock().unwrap();let h=g.as_mut().unwrap();
 match jobs.as_mut().unwrap().as_mut().poll(&mut h.memory).unwrap(){
  MoveStatus::Pending=>0,MoveStatus::Committed=>{*jobs=None;*result=0;1},_=>panic!("unexpected move outcome")
 }
}
unsafe fn finish_transfer(job:&mut Mapped,ports:&MovePorts){for _ in 0..12 {
 IO.lock().unwrap().ready=true;let rc=mos_mapped_ram_move_poll(job,ports);if rc==1{return;}assert_eq!(rc,0);
}panic!("transfer did not drain")}
fn change(f:impl FnOnce(&mut Harness)) {f(H.lock().unwrap().as_mut().unwrap())}
fn counts()->(usize,usize,usize,u64) {
    let g=H.lock().unwrap();let h=g.as_ref().unwrap();
    (h.unmaps,h.releases,h.frees,h.memory.objects().map(|o|o.bytes).sum())
}
#[test]
fn mapped_object_exact_fences_and_uncertain_ownership() { unsafe {
    let layout=Layout::from_size_align(16384,4096).unwrap();let backing=alloc_zeroed(layout);
    assert!(!backing.is_null());
    let mut memory=ObjectMemory::<16,16>::new(55);
    memory.add_range(Tier::Ram,Range {address:backing as usize as u64,bytes:16384}).unwrap();
    memory.add_range(Tier::Disk,Range{address:2<<48,bytes:4096}).unwrap();
    *H.lock().unwrap()=Some(Harness {memory,addresses:AddressReservations::new(Range {address:0x80000000,bytes:16384}).unwrap(),
        map_reply:0,map_error:0,unmap_error:0,map_ticket:91,maps:0,unmaps:0,releases:0,frees:0});
    let ports=Ports {allocate:Some(allocate),address:Some(address),location:Some(location),free:Some(free),
        acquire:Some(acquire),release:Some(release),map:Some(map),unmap:Some(unmap),poll:Some(poll)};
    assert_eq!(size_of::<Mapped>(),136);
    let mut job:Mapped=core::mem::zeroed();
    assert_eq!(mos_mapped_ram_post(&mut job,&ports,4095),-22);
    assert_eq!(counts(),(0,0,0,0));
    assert_eq!(mos_mapped_ram_post(&mut job,&ports,8192),0);
    assert_eq!(mos_mapped_ram_poll(&mut job),0);
    assert_eq!(mos_mapped_ram_post(&mut job,&ports,8192),-16);
    assert_eq!(mos_mapped_ram_retire(&mut job),0); // cancel still drains map
    assert_eq!(counts(),(0,0,0,8192));
    change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_poll(&mut job),1);
    assert_eq!(mos_mapped_ram_retire(&mut job),0); // posts unmap
    assert_eq!(counts(),(1,0,0,8192));
    assert_eq!(mos_mapped_ram_retire(&mut job),0); // actual unmap pending
    change(|h|h.map_reply=-5);
    assert_eq!(mos_mapped_ram_retire(&mut job),-5);
    assert_eq!(counts(),(1,0,0,8192));
    change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_retire(&mut job),0);
    assert_eq!(counts(),(1,0,0,8192));
    assert_eq!(mos_mapped_ram_retire(&mut job),0); // release VA AFTER fence
    assert_eq!(counts(),(1,1,0,8192));
    assert_eq!(mos_mapped_ram_retire(&mut job),1);
    assert_eq!(counts(),(1,1,1,0));
    assert_eq!(mos_mapped_ram_retire(&mut job),1);
    // Parking releases only the fenced GPU mapping. The exact RAM Object
    // generation/payload survive a different VA on resume, without a copy.
    change(|h|{h.map_error=0;h.map_reply=1});
    assert_eq!(mos_mapped_ram_post(&mut job,&ports,4096),0);
    assert_eq!(mos_mapped_ram_poll(&mut job),1);
    let object=job.object;let cpu=job.cpu;let old_va=job.va;
    *(job.cpu.cast::<u64>())=0x123456789abcdef0;
    assert_eq!(mos_mapped_ram_suspend(&mut job),0);
    assert_eq!(counts(),(2,1,1,4096));
    assert_eq!(mos_mapped_ram_suspend(&mut job),0);
    assert_eq!(mos_mapped_ram_retire(&mut job),-16);
    change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_suspend(&mut job),0);
    assert_eq!(mos_mapped_ram_suspend(&mut job),1);
    assert_eq!(job.object,object);assert_eq!(job.cpu,cpu);assert_eq!(job.va,0);
    assert_eq!(*(job.cpu.cast::<u64>()),0x123456789abcdef0);
    // Occupy the old VA so a same-address remap cannot hide stale operands.
    let blocker=H.lock().unwrap().as_mut().unwrap().addresses.reserve_at(Range {address:old_va,bytes:4096},4096).unwrap();
    change(|h|h.map_reply=0);
    assert_eq!(mos_mapped_ram_resume(&mut job),0);
    assert_ne!(job.va,old_va);assert_eq!(job.object,object);
    assert_eq!(mos_mapped_ram_resume(&mut job),0);
    change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_resume(&mut job),1);
    assert_eq!(*(job.cpu.cast::<u64>()),0x123456789abcdef0);
    assert_eq!(mos_mapped_ram_suspend(&mut job),0);
    change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_suspend(&mut job),0);
    assert_eq!(mos_mapped_ram_suspend(&mut job),1);
    // The suspended snapshot can leave RAM. The same original Move Step
    // retains RAM through its flush, then restores at a DIFFERENT physical
    // address. Both CPU and GPU operands are rebound after their own fences.
    let transfer=MovePorts{post:Some(transfer_post),poll:Some(transfer_poll)};
    let old_cpu=job.cpu;assert_eq!(mos_mapped_ram_move_post(&mut job,&transfer,2),0);
    assert!(job.cpu.is_null());assert_eq!(mos_mapped_ram_retire(&mut job),-16);
    assert_eq!(mos_mapped_ram_resume(&mut job),-16);assert_eq!(job.object,object);
    finish_transfer(&mut job,&transfer);assert!(job.cpu.is_null());assert_eq!(IO.lock().unwrap().flushes,1);
    assert_eq!(H.lock().unwrap().as_ref().unwrap().memory.get(object).unwrap().location.tier,Tier::Disk);
    let block=H.lock().unwrap().as_mut().unwrap().memory.allocate(Kind::Tensor,Tier::Ram,4096,4096).unwrap();
    core::ptr::write_bytes(old_cpu.cast::<u8>(),0xcc,4096);
    assert_eq!(mos_mapped_ram_move_post(&mut job,&transfer,0),0);assert!(job.cpu.is_null());
    finish_transfer(&mut job,&transfer);assert_ne!(job.cpu,old_cpu);assert_eq!(job.object,object);
    assert_eq!(*(job.cpu.cast::<u64>()),0x123456789abcdef0);
    change(|h|h.map_reply=0);assert_eq!(mos_mapped_ram_resume(&mut job),0);
    assert_eq!(mos_mapped_ram_resume(&mut job),0);change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_resume(&mut job),1);
    assert_eq!(mos_mapped_ram_move_post(&mut job,&transfer,2),-16); // still mapped
    assert_eq!(mos_mapped_ram_suspend(&mut job),0);change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_suspend(&mut job),0);assert_eq!(mos_mapped_ram_suspend(&mut job),1);
    H.lock().unwrap().as_mut().unwrap().memory.free(block).unwrap();
    assert_eq!(mos_mapped_ram_retire(&mut job),1);
    H.lock().unwrap().as_mut().unwrap().addresses.release(blocker.ticket).unwrap();
    assert_eq!(counts(),(4,4,2,0));
    // An error accompanying an actual map ticket still drains and retires.
    change(|h|{h.map_error=-5;h.map_reply=0});
    assert_eq!(mos_mapped_ram_post(&mut job,&ports,4096),-5);
    assert_eq!(mos_mapped_ram_retire(&mut job),0);
    change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_retire(&mut job),0);
    change(|h|h.map_reply=1);
    assert_eq!(mos_mapped_ram_retire(&mut job),0);
    assert_eq!(mos_mapped_ram_retire(&mut job),0);
    assert_eq!(mos_mapped_ram_retire(&mut job),1);
    assert_eq!(counts(),(5,5,3,0));
    // No actual map ticket: retain Object and VA for ownership recovery.
    change(|h|{h.map_error=0;h.map_ticket=0});
    assert_eq!(mos_mapped_ram_post(&mut job,&ports,4096),-5);
    assert_eq!(mos_mapped_ram_retire(&mut job),-5);
    assert_eq!(counts(),(5,5,3,4096));
    *H.lock().unwrap()=None;
    dealloc(backing,layout); // fixture teardown, not a runtime recovery claim
}}
