// SPDX-License-Identifier: MIT
//! One retained full-state checkpoint in Memory's existing exact-token radix.
//! The provider owns byte transport; this owner holds its descriptor, immutable
//! token Object and reader lease across every asynchronous data/mapping fence.
use super::*;
use super::super::ObjectId;
use core::ffi::c_void;
type Allocate = unsafe extern "C" fn(u32,u64,u64,*mut ObjectId)->i32;
type Address = unsafe extern "C" fn(ObjectId,u64)->*mut c_void;
type Free = unsafe extern "C" fn(ObjectId)->i32;
type Post = unsafe extern "C" fn(*mut c_void,*mut c_void)->i32;
type Info = unsafe extern "C" fn(*mut c_void,*mut SnapshotInfo)->i32;
type Suspend = unsafe extern "C" fn(*mut c_void,*mut c_void,u32)->i32;
#[repr(C)]
#[derive(Clone,Copy)]
pub struct SnapshotInfo { pub consumed:u64, pub payload_bytes:u64, pub backing_bytes:u64 }
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Ports {
    allocate:Option<Allocate>, address:Option<Address>, free:Option<Free>,
    post:Option<Post>, poll:Option<Post>, restore:Option<Post>, retire:Option<Post>, info:Option<Info>, suspend:Option<Suspend>, resume:Option<Post>,
    descriptor_bytes:u64, disk_bytes:u64,
}
#[repr(C)]
#[derive(Clone,Copy,Default)]
pub struct Receipt { pub ticket:u64, pub consumed:u32, pub tier:u32 }
struct Owner {
    owner:ObjectId, key_owner:ObjectId, key_held:bool,
    model:*mut c_void, ports:Ports, descriptor:*mut c_void,
    cache:Cache, entry:Entry, nodes:[Node;2], lease:Lease,
    pending:*const u32, length:u64, scope:u64, ticket:u64,
    key:*mut u32, key_bytes:u64, extra_bytes:u64,
    phase:u32, error:i32, published:u64,
    movement:MoveOp, item:MoveItem, source:u32,
}
const IDLE:u32=0;
const EVICT:u32=1;
const POST:u32=2;
const SAVE:u32=3;
const RESTORE:u32=4;
const DISCARD:u32=5;
const RETIRE:u32=6;
const SUSPEND:u32=7;
const PARKED:u32=8;
const RESUME:u32=9;
fn align(n:u64)->Result<u64,i32> {n.checked_add(7).map(|n|n&!7).ok_or(OVERFLOW)}
unsafe fn ptr_ok(p:*mut c_void)->bool {storage(p.cast::<Owner>(),1)}
unsafe fn key_free(s:&mut Owner)->i32 {
    if s.key_held {
        let rc=s.ports.free.unwrap()(s.key_owner);if rc!=0{return rc;}
        s.key_held=false;s.key=ptr::null_mut();s.key_bytes=0;
    }
    0
}
unsafe fn evict(s:&mut Owner)->i32 {
    if !s.entry.cache.is_null() {
        let rc=mos_prefix_remove(&mut s.entry);if rc!=0{return rc;}
    }
    let rc=s.ports.retire.unwrap()(s.model,s.descriptor);if rc!=1{return rc;}
    let rc=key_free(s);if rc!=0{return rc;}
    ptr::write_bytes(s.descriptor.cast::<u8>(),0,s.ports.descriptor_bytes as usize);
    1
}
/// The same footprint used by create; reserves maximum admitted key/frame
/// storage in the Instance envelope before any Request is admitted.
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_budget(descriptor:u64,tokens:u64,backing:u64,out:*mut u64)->i32 {
    if !storage(out,1) || descriptor==0 || tokens<2 || backing==0{return INVALID;}
    let result=align(size_of::<Owner>() as u64).and_then(|n|n.checked_add(descriptor).ok_or(OVERFLOW))
        .and_then(|n|tokens.checked_mul(4).and_then(|k|n.checked_add(k)).ok_or(OVERFLOW))
        .and_then(|n|n.checked_add(backing).ok_or(OVERFLOW));
    match result {Ok(n)=>{*out=n;0},Err(rc)=>rc}
}
/// Construct one provider owner using the actual metadata allocator. budget is
/// the Instance's reserved RAM envelope, including descriptor/key/frame bytes.
/// The two radix nodes are metadata for one retained complete checkpoint;
/// token-key length is determined by the request and has no fixed ceiling.
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_create(model:*mut c_void,ports:*const Ports,
    identity:*const Identity,budget:u64,out:*mut *mut c_void)->i32 {
    if model.is_null() || !storage(ports,1) || !storage(identity,1) || !storage(out,1)
        || !(*out).is_null() {return INVALID;}
    let p=ptr::read(ports);
    if p.allocate.is_none() || p.address.is_none() || p.free.is_none() || p.post.is_none()
        || p.poll.is_none() || p.restore.is_none() || p.retire.is_none() || p.info.is_none()
        || p.suspend.is_none() || p.resume.is_none() || p.descriptor_bytes==0 {return INVALID;}
    let offset=match align(size_of::<Owner>() as u64) {Ok(n)=>n,Err(rc)=>return rc};
    let bytes=match offset.checked_add(p.descriptor_bytes) {Some(n) if n<=isize::MAX as u64=>n,_=>return OVERFLOW};
    if bytes>budget{return SPACE;}
    let mut id:ObjectId=core::mem::zeroed();
    let rc=p.allocate.unwrap()(4,bytes,8,&mut id);if rc!=0{return rc;}
    let raw=p.address.unwrap()(id,bytes).cast::<Owner>();
    if raw.is_null() {let rc=p.free.unwrap()(id);return if rc!=0{rc}else{INVALID};}
    ptr::write_bytes(raw.cast::<u8>(),0,bytes as usize);
    let s=&mut *raw;s.owner=id;s.model=model;s.ports=p;
    s.descriptor=raw.cast::<u8>().add(offset as usize).cast();
    s.extra_bytes=bytes-(size_of::<Cache>()+size_of::<Entry>()+2*size_of::<Node>()) as u64;
    let capacity=[budget,0,p.disk_bytes];
    let rc=mos_prefix_cache_init(&mut s.cache,s.nodes.as_mut_ptr(),2,identity,capacity.as_ptr());
    if rc!=0 {let free=p.free.unwrap()(id);return if free!=0{free}else{rc};}
    *out=raw.cast();0
}
/// Request's immutable token slice stays held until save_poll is terminal.
/// Eviction itself is polled: no source-bank writer can advance meanwhile.
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_save(owner:*mut c_void,tokens:*const u32,length:u64,scope:u64)->i32 {
    if !ptr_ok(owner) || length<2 || !storage(tokens,length) || scope==0 {return INVALID;}
    let s=&mut *owner.cast::<Owner>();if s.error!=0{return s.error;}
    if s.phase!=IDLE{return BUSY;}
    s.pending=tokens;s.length=length;s.scope=scope;s.phase=EVICT;0
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_save_poll(owner:*mut c_void)->i32 {
    if !ptr_ok(owner){return INVALID;}
    let s=&mut *owner.cast::<Owner>();if s.error!=0{return s.error;}
    let result=(|| {
        if s.phase==EVICT {
            let rc=evict(s);if rc!=1{return Ok(rc);}
            let bytes=s.length.checked_mul(4).ok_or(OVERFLOW)?;
            let rc=s.ports.allocate.unwrap()(4,bytes,8,&mut s.key_owner);
            if rc==SPACE || rc==-12 {s.phase=IDLE;return Ok(2);}
            if rc!=0{return Err(rc);}
            s.key_held=true;s.key_bytes=bytes;
            s.key=s.ports.address.unwrap()(s.key_owner,bytes).cast();
            if s.key.is_null(){return Err(INVALID);}
            ptr::copy_nonoverlapping(s.pending,s.key,s.length as usize);
            s.cache.identity.scope=s.scope;s.phase=POST;return Ok(0);
        }
        if s.phase==POST {
            let rc=s.ports.post.unwrap()(s.model,s.descriptor);
            if rc==BUSY || rc==-11{return Ok(0);}
            if rc==SPACE || rc==-12 || rc==-95 || rc==-61 {s.phase=DISCARD;return Ok(0);}
            if rc!=0{return Err(rc);}
            s.phase=SAVE;return Ok(0);
        }
        if s.phase==DISCARD {
            let rc=evict(s);if rc!=1{return Ok(rc);}
            s.phase=IDLE;return Ok(2);
        }
        if s.phase!=SAVE{return Err(INVALID);}
        let rc=s.ports.poll.unwrap()(s.model,s.descriptor);if rc!=1{return Ok(rc);}
        let mut info=SnapshotInfo {consumed:0,payload_bytes:0,backing_bytes:0};
        let rc=s.ports.info.unwrap()(s.descriptor,&mut info);if rc!=0{return Err(rc);}
        // The prefill fence's draft state depends on exactly one lookahead.
        // A later main window cannot be indexed with only the old prompt.
        if info.consumed.checked_add(1)!=Some(s.length){return Err(STALE);}
        let key_bytes=s.key_bytes.checked_add(s.extra_bytes).ok_or(OVERFLOW)?;
        let identity=s.cache.identity;
        let rc=mos_prefix_save_begin(&mut s.cache,&mut s.entry,&identity,s.key,s.length,
            key_bytes,info.consumed,info.payload_bytes,
            Backing {handle:s.descriptor as usize as u64,bytes:info.backing_bytes,tier:RAM as u32});
        if rc==SPACE {s.phase=DISCARD;return Ok(0);}
        if rc!=0{return Err(rc);}
        let rc=mos_prefix_save_finish(&mut s.entry,0);if rc!=0{return Err(rc);}
        s.published=s.published.saturating_add(1);
        s.pending=ptr::null();s.phase=IDLE;Ok(1)
    })();
    match result {Ok(rc)=>{if rc<0{s.error=rc;}rc},Err(rc)=>{s.error=rc;rc}}
}
/// 2 miss,0 pending,1 restored. Candidates are leased until all restore fences.
/// Receipt changes only for an actual posted restore or complete hit.
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_restore(owner:*mut c_void,tokens:*const u32,
    length:u64,scope:u64,out:*mut Receipt)->i32 {
    if !ptr_ok(owner) || !storage(tokens,length) || !storage(out,1) || scope==0{return INVALID;}
    let s=&mut *owner.cast::<Owner>();if s.error!=0{return s.error;}
    if s.phase!=IDLE || s.cache.identity.scope!=scope{return 2;}
    let Some(ticket)=s.ticket.checked_add(1) else{return OVERFLOW;};
    let identity=s.cache.identity;
    let rc=mos_prefix_acquire(&mut s.cache,&identity,tokens,length,&mut s.lease);
    if rc==0{return 2;}if rc!=1{return rc;}
    let rc=s.ports.restore.unwrap()(s.model,s.descriptor);
    if rc!=0 {
        if rc==BUSY || rc==-11 || rc==-95 {
            let release=mos_prefix_release(&mut s.lease);return if release!=0{release}else{2};
        }
        s.error=rc;return rc;
    }
    s.ticket=ticket;s.phase=RESTORE;
    *out=Receipt {ticket,consumed:0,tier:s.source};0
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_restore_poll(owner:*mut c_void,ticket:u64,out:*mut Receipt)->i32 {
    if !ptr_ok(owner) || !storage(out,1){return INVALID;}
    let s=&mut *owner.cast::<Owner>();if s.error!=0{return s.error;}
    if s.phase!=RESTORE || ticket==0 || ticket!=s.ticket{return STALE;}
    let rc=s.ports.poll.unwrap()(s.model,s.descriptor);
    if rc<0{s.error=rc;return rc;}if rc!=1{return 0;}
    let consumed=match u32::try_from(s.entry.consumed) {Ok(n)=>n,Err(_)=>return OVERFLOW};
    let rc=mos_prefix_release(&mut s.lease);if rc!=0{s.error=rc;return rc;}
    s.phase=IDLE;*out=Receipt {ticket,consumed,tier:s.source};s.source=RAM as u32;1
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_publications(owner:*mut c_void)->u64 {
    if !ptr_ok(owner){return 0;}(*owner.cast::<Owner>()).published
}
/// Hide the one radix candidate while the provider unmaps and optionally
/// moves its full frame to the admitted Disk tier. Both budgets remain
/// charged through the real data/flush fence; publication count is unchanged.
unsafe fn tier_begin(s:&mut Owner,tier:u32)->i32 {
    if s.entry.cache.is_null() || s.entry.backing.tier==tier {return 0;}
    let handle=s.descriptor as usize as u64 | if tier==Tier::Disk as u32{1}else{0};
    s.item=MoveItem {entry:&mut s.entry,target:Backing {handle,bytes:s.entry.backing.bytes,tier}};
    mos_prefix_move_begin(&mut s.movement,&s.item,1)
}
unsafe fn tier_finish(s:&mut Owner)->i32 {
    if s.movement.active==0 {0}else{mos_prefix_move_finish(&mut s.movement,0)}
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_park(owner:*mut c_void)->i32 {
    if !ptr_ok(owner){return INVALID;}
    let s=&mut *owner.cast::<Owner>();if s.error!=0{return s.error;}
    if s.phase==PARKED{return 1;}
    if s.phase!=IDLE && s.phase!=SUSPEND{return BUSY;}
    let tier=if s.ports.disk_bytes!=0 {Tier::Disk as u32}else{RAM as u32};
    if s.phase==IDLE {
        let rc=tier_begin(s,tier);if rc!=0{return rc;}s.phase=SUSPEND;
    }
    let rc=s.ports.suspend.unwrap()(s.model,s.descriptor,tier);
    if rc<0{s.error=rc;return rc;}
    if rc==1 {
        let rc=tier_finish(s);if rc!=0{s.error=rc;return rc;}
        s.model=ptr::null_mut();s.phase=PARKED;
    }
    rc
}
/// The logical Instance/Image identity survives physical backend retirement.
/// Rebinding requires exactly that identity (scope remains the entry's), and
/// the provider separately compares its retained immutable state schema before
/// any remap. Neither a new pointer nor a completed map is a restore receipt.
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_rebind(owner:*mut c_void,model:*mut c_void,id:*const Identity)->i32 {
    if !ptr_ok(owner)||model.is_null()||!storage(id,1){return INVALID;}
    let s=&mut *owner.cast::<Owner>();if s.error!=0{return s.error;}
    let mut identity=ptr::read(id);identity.scope=s.cache.identity.scope;
    if identity!=s.cache.identity{return STALE;}
    if s.phase==IDLE && s.model==model{return 1;}
    if s.phase!=PARKED && (s.phase!=RESUME || s.model!=model){return BUSY;}
    if s.phase==PARKED {
        s.source=if s.entry.cache.is_null(){RAM as u32}else{s.entry.backing.tier};
        let rc=tier_begin(s,RAM as u32);if rc!=0{return rc;}
    }
    s.model=model;s.phase=RESUME;
    let rc=s.ports.resume.unwrap()(model,s.descriptor);
    if rc<0{s.error=rc;return rc;}
    if rc==1 {
        let rc=tier_finish(s);if rc!=0{s.error=rc;return rc;}
        s.phase=IDLE;
    }
    rc
}
/// Called only after all Requests/Flights are drained. Hide the candidate,
/// retire its mapping/payload, free the immutable key, then its metadata owner.
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_snapshot_retire(owner:*mut c_void)->i32 {
    if !ptr_ok(owner){return INVALID;}
    let s=&mut *owner.cast::<Owner>();
    if s.phase!=IDLE && s.phase!=PARKED && s.phase!=RETIRE{return BUSY;}
    if s.error!=0{return s.error;}
    s.phase=RETIRE;
    let rc=evict(s);if rc!=1{return rc;}
    let rc=s.ports.free.unwrap()(s.owner);if rc==0{1}else{rc}
}

#[cfg(test)]
#[path="snapshot_tests.rs"]
mod tests;
