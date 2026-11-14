// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use super::super::super::{ObjectMemory,Range,Kind,Tier};
use std::{alloc::{alloc_zeroed,dealloc,Layout},sync::Mutex,vec::Vec};
struct Allocator {memory:ObjectMemory<16,16>}
static A:Mutex<Option<Allocator>>=Mutex::new(None);
unsafe extern "C" fn allocate(_:u32,n:u64,a:u64,id:*mut ObjectId)->i32 {
    let mut g=A.lock().unwrap();match g.as_mut().unwrap().memory.allocate(Kind::Program,Tier::Ram,n,a) {
        Ok(o)=>{*id=o;0},Err(_)=>SPACE
    }
}
unsafe extern "C" fn address(id:ObjectId,n:u64)->*mut c_void {
    let g=A.lock().unwrap();let m=&g.as_ref().unwrap().memory;
    let o=m.objects().find(|o|o.id==id).unwrap();assert!(o.bytes>=n);o.location.address as usize as *mut c_void
}
unsafe extern "C" fn free(id:ObjectId)->i32 {A.lock().unwrap().as_mut().unwrap().memory.free(id).unwrap();0}
#[repr(C)]
struct Snapshot {consumed:u64,phase:u64,value:u64}
struct Model {consumed:u64,value:u64,save_ready:bool,restore_ready:bool,retire_ready:bool,error:i32,restored:u64}
unsafe extern "C" fn post(m:*mut c_void,s:*mut c_void)->i32 {
    let m=&mut *m.cast::<Model>();let s=&mut *s.cast::<Snapshot>();
    assert_eq!(s.phase,0);*s=Snapshot {consumed:m.consumed,phase:1,value:m.value};0
}
unsafe extern "C" fn poll(m:*mut c_void,s:*mut c_void)->i32 {
    let m=&mut *m.cast::<Model>();let s=&mut *s.cast::<Snapshot>();
    if m.error!=0{return m.error;}
    match s.phase {
        1 if m.save_ready=>{s.phase=3;1},
        4 if m.restore_ready=>{m.restored=s.value;s.phase=3;1},
        3=>1,_=>0,
    }
}
unsafe extern "C" fn restore(_: *mut c_void,s:*mut c_void)->i32 {
    let s=&mut *s.cast::<Snapshot>();assert_eq!(s.phase,3);s.phase=4;0
}
unsafe extern "C" fn retire(m:*mut c_void,s:*mut c_void)->i32 {
    let s=&mut *s.cast::<Snapshot>();
    if m.is_null(){assert!(s.phase==8||s.phase==0);s.phase=0;return 1;}
    let m=&mut *m.cast::<Model>();
    if !m.retire_ready{return 0;}assert!(s.phase==0||s.phase==3);s.phase=0;1
}
unsafe extern "C" fn suspend(m:*mut c_void,s:*mut c_void,tier:u32)->i32 {
    let m=&mut *m.cast::<Model>();let s=&mut *s.cast::<Snapshot>();
    assert!(tier==0||tier==2);if !m.retire_ready{return 0;}assert!(s.phase==0||s.phase==3);s.phase=8;1
}
unsafe extern "C" fn resume(m:*mut c_void,s:*mut c_void)->i32 {
    let m=&mut *m.cast::<Model>();let s=&mut *s.cast::<Snapshot>();
    if !m.restore_ready{return 0;}assert_eq!(s.phase,8);s.phase=3;1
}
unsafe extern "C" fn info(s:*mut c_void,out:*mut SnapshotInfo)->i32 {
    let s=&mut *s.cast::<Snapshot>();assert_eq!(s.phase,3);
    *out=SnapshotInfo {consumed:s.consumed,payload_bytes:8,backing_bytes:4096};0
}
unsafe fn save(owner:*mut c_void,key:&[u32],scope:u64) {
    assert_eq!(mos_prefix_snapshot_save(owner,key.as_ptr(),key.len() as u64,scope),0);
    assert_eq!(mos_prefix_snapshot_save_poll(owner),0); // evict and key copy
    assert_eq!(mos_prefix_snapshot_save_poll(owner),0); // post actual provider
}
#[test]
fn snapshot_radix_async_lifetimes_and_dependency_keys() {unsafe {
    let layout=Layout::from_size_align(4<<20,4096).unwrap();let backing=alloc_zeroed(layout);assert!(!backing.is_null());
    let mut memory=ObjectMemory::<16,16>::new(65);
    memory.add_range(Tier::Ram,Range {address:backing as usize as u64,bytes:4<<20}).unwrap();
    *A.lock().unwrap()=Some(Allocator {memory});
    let mut model=Model {consumed:9,value:77,save_ready:false,restore_ready:false,retire_ready:true,error:0,restored:0};
    let ports=Ports {allocate:Some(allocate),address:Some(address),free:Some(free),post:Some(post),poll:Some(poll),
        restore:Some(restore),retire:Some(retire),info:Some(info),suspend:Some(suspend),resume:Some(resume),descriptor_bytes:size_of::<Snapshot>() as u64,disk_bytes:0};
    let id=Identity {image:1,model_generation:2,storage_owner:3,storage_generation:4,layout:5,tokenizer:6,adapter:0,scope:7};
    let mut owner=ptr::null_mut();
    assert_eq!(mos_prefix_snapshot_create((&mut model as *mut Model).cast(),&ports,&id,4<<20,&mut owner),0);
    let mut key:Vec<u32>=(0..10).collect();
    save(owner,&key,7);
    let mut receipt=Receipt {ticket:99,consumed:55,tier:11};
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),2); // no publication before save fence
    assert_eq!(receipt.ticket,99);
    assert_eq!(mos_prefix_snapshot_save_poll(owner),0);
    assert_eq!((*owner.cast::<Owner>()).entry.phase,EMPTY);
    model.save_ready=true;assert_eq!(mos_prefix_snapshot_save_poll(owner),1);
    assert_eq!(mos_prefix_snapshot_publications(owner),1);
    key[9]=99;
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),2); // changed lookahead
    key[9]=9;
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,8,&mut receipt),2); // different scope
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),0);
    let ticket=receipt.ticket;assert!(ticket>0);assert_eq!((*owner.cast::<Owner>()).entry.readers,1);
    assert_eq!(mos_prefix_snapshot_retire(owner),BUSY);
    assert_eq!(mos_prefix_snapshot_save(owner,key.as_ptr(),10,7),BUSY);
    assert_eq!(mos_prefix_snapshot_restore_poll(owner,ticket+1,&mut receipt),STALE);
    assert_eq!((*owner.cast::<Owner>()).entry.readers,1);
    assert_eq!(mos_prefix_snapshot_restore_poll(owner,ticket,&mut receipt),0);
    model.restore_ready=true;assert_eq!(mos_prefix_snapshot_restore_poll(owner,ticket,&mut receipt),1);
    assert_eq!((receipt.consumed,receipt.tier,model.restored),(9,RAM as u32,77));
    assert_eq!((*owner.cast::<Owner>()).entry.readers,0);
    // Drain the old backend's unmap and retain the same published entry/key.
    model.retire_ready=false;
    assert_eq!(mos_prefix_snapshot_park(owner),0);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),2);
    assert_eq!(A.lock().unwrap().as_ref().unwrap().memory.objects().count(),2);
    model.retire_ready=true;assert_eq!(mos_prefix_snapshot_park(owner),1);
    assert!((*owner.cast::<Owner>()).model.is_null());
    // The old model may disappear entirely. A fresh backend must match the
    // logical Instance/Image identity and its actual remapping fence.
    let mut replacement=Model {consumed:0,value:99,save_ready:true,restore_ready:false,retire_ready:true,error:0,restored:0};
    let mut bad=id;bad.model_generation+=1;
    assert_eq!(mos_prefix_snapshot_rebind(owner,(&mut replacement as *mut Model).cast(),&bad),STALE);
    assert!((*owner.cast::<Owner>()).model.is_null());
    assert_eq!(mos_prefix_snapshot_rebind(owner,(&mut replacement as *mut Model).cast(),&id),0);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),2);
    replacement.restore_ready=true;
    assert_eq!(mos_prefix_snapshot_rebind(owner,(&mut replacement as *mut Model).cast(),&id),1);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),0);
    assert_eq!(mos_prefix_snapshot_restore_poll(owner,receipt.ticket,&mut receipt),1);
    assert_eq!((receipt.consumed,replacement.restored),(9,77));
    assert_eq!(mos_prefix_snapshot_publications(owner),1);
    // Restore the fixture's original backend through the same park/rebind.
    assert_eq!(mos_prefix_snapshot_park(owner),1);
    assert_eq!(mos_prefix_snapshot_rebind(owner,(&mut model as *mut Model).cast(),&id),1);
    // Explicit Disk budget: target stays hidden and both tier allocations
    // remain charged while the provider's actual fence is pending.
    let cache=&mut *owner.cast::<Owner>();cache.ports.disk_bytes=8192;cache.cache.capacity[2]=8192;
    let ram_used=cache.cache.used[0];model.retire_ready=false;
    assert_eq!(mos_prefix_snapshot_park(owner),0);
    let cache=&mut *owner.cast::<Owner>();assert_eq!(cache.entry.phase,MOVING);
    assert_eq!(cache.cache.used[0],ram_used);assert_eq!(cache.cache.used[2],4096);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),2);
    model.retire_ready=true;assert_eq!(mos_prefix_snapshot_park(owner),1);
    let cache=&mut *owner.cast::<Owner>();assert_eq!(cache.entry.backing.tier,2);
    assert_eq!(cache.cache.used[0],ram_used-4096);assert_eq!(cache.cache.used[2],4096);
    replacement.restore_ready=false;
    assert_eq!(mos_prefix_snapshot_rebind(owner,(&mut replacement as *mut Model).cast(),&id),0);
    let cache=&mut *owner.cast::<Owner>();assert_eq!(cache.cache.used[0],ram_used);assert_eq!(cache.cache.used[2],4096);
    replacement.restore_ready=true;
    assert_eq!(mos_prefix_snapshot_rebind(owner,(&mut replacement as *mut Model).cast(),&id),1);
    assert_eq!((*owner.cast::<Owner>()).cache.used[2],0);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),0);assert_eq!(receipt.tier,2);
    assert_eq!(mos_prefix_snapshot_restore_poll(owner,receipt.ticket,&mut receipt),1);assert_eq!(receipt.tier,2);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),0);
    assert_eq!(mos_prefix_snapshot_restore_poll(owner,receipt.ticket,&mut receipt),1);assert_eq!(receipt.tier,0);
    assert_eq!(mos_prefix_snapshot_publications(owner),1);
    // Return to RAM-only policy for the remaining immutable-key cases.
    (*owner.cast::<Owner>()).ports.disk_bytes=0;
    assert_eq!(mos_prefix_snapshot_park(owner),1);
    assert_eq!(mos_prefix_snapshot_rebind(owner,(&mut model as *mut Model).cast(),&id),1);
    // Exact immutable key supports a complete 256K dependency sequence.
    let long:Vec<u32>=(0..262144).collect();model.consumed=262143;model.value=88;
    model.retire_ready=false;
    assert_eq!(mos_prefix_snapshot_save(owner,long.as_ptr(),long.len() as u64,8),0);
    assert_eq!(mos_prefix_snapshot_save_poll(owner),0);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),2);
    assert!((*owner.cast::<Owner>()).key_held); // unmap pending keeps key and descriptor
    model.retire_ready=true;
    assert_eq!(mos_prefix_snapshot_save_poll(owner),0);
    assert_eq!(mos_prefix_snapshot_save_poll(owner),0);
    assert_eq!(mos_prefix_snapshot_save_poll(owner),1);
    assert_eq!(mos_prefix_snapshot_restore(owner,long.as_ptr(),long.len() as u64,8,&mut receipt),0);
    let ticket=receipt.ticket;
    assert_eq!(mos_prefix_snapshot_restore_poll(owner,ticket,&mut receipt),1);
    assert_eq!((receipt.consumed,model.restored),(262143,88));
    // Retirement does not free metadata or keys before the provider's unmap.
    model.retire_ready=false;assert_eq!(mos_prefix_snapshot_retire(owner),0);
    assert_eq!(A.lock().unwrap().as_ref().unwrap().memory.objects().count(),2);
    model.retire_ready=true;assert_eq!(mos_prefix_snapshot_retire(owner),1);
    assert_eq!(A.lock().unwrap().as_ref().unwrap().memory.objects().count(),0);
    // A failed accepted restore keeps its real reader lease and all owners.
    owner=ptr::null_mut();model.consumed=9;model.error=0;
    assert_eq!(mos_prefix_snapshot_create((&mut model as *mut Model).cast(),&ports,&id,8192,&mut owner),0);
    save(owner,&key,7);assert_eq!(mos_prefix_snapshot_save_poll(owner),1);
    assert_eq!(mos_prefix_snapshot_restore(owner,key.as_ptr(),10,7,&mut receipt),0);
    model.error=-5;
    assert_eq!(mos_prefix_snapshot_restore_poll(owner,receipt.ticket,&mut receipt),-5);
    assert_eq!((*owner.cast::<Owner>()).entry.readers,1);
    assert!(mos_prefix_snapshot_retire(owner)<0);
    assert_eq!(A.lock().unwrap().as_ref().unwrap().memory.objects().count(),2);
    *A.lock().unwrap()=None;dealloc(backing,layout); // fixture teardown only
}}
