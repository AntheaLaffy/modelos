// SPDX-License-Identifier: MIT
//! Actual ObjectMemory and VA reservations, with explicit polled MMU replies.
extern crate std;
use super::*;
use super::super::{ObjectMemory, Range, Tier, Kind, AddressReservations};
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
    let o=h.memory.objects().find(|o|o.id==id).unwrap();assert!(o.bytes>=n);
    o.location.address as usize as *mut c_void
}
unsafe extern "C" fn location(id:ObjectId,p:*mut u64,n:*mut u64,t:*mut u32)->i32 {
    let g=H.lock().unwrap();let h=g.as_ref().unwrap();
    let o=h.memory.objects().find(|o|o.id==id).unwrap();*p=o.location.address;*n=o.bytes;*t=0;0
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
    assert_eq!(mos_mapped_ram_retire(&mut job),1);
    H.lock().unwrap().as_mut().unwrap().addresses.release(blocker.ticket).unwrap();
    assert_eq!(counts(),(3,3,2,0));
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
    assert_eq!(counts(),(4,4,3,0));
    // No actual map ticket: retain Object and VA for ownership recovery.
    change(|h|{h.map_error=0;h.map_ticket=0});
    assert_eq!(mos_mapped_ram_post(&mut job,&ports,4096),-5);
    assert_eq!(mos_mapped_ram_retire(&mut job),-5);
    assert_eq!(counts(),(4,4,3,4096));
    *H.lock().unwrap()=None;
    dealloc(backing,layout); // fixture teardown, not a runtime recovery claim
}}
