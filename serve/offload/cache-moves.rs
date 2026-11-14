// SPDX-License-Identifier: MIT
//! Writable cache admission and serialized ObjectMemory/Step disk Moves.
//! Metadata is charged RAM, independent of the Object being relocated.
use core::{ffi::{c_char,c_void},mem::{align_of,size_of},pin::Pin,ptr};
use modelos_core::{disk::{CacheQueue,RoleBlockQueue,ObjectMove,MoveStatus},
    memory::{Error as MemError,Kind,ObjectId,Range,Tier},Error};
const DOMAIN:u64=2<<48; // Existing immutable Image namespaces occupy 0 and 1.
struct Job {owner:ObjectId,movement:ObjectMove<CacheQueue<RoleBlockQueue>>}
static mut DISK:*mut c_void=ptr::null_mut();
static mut BYTES:u64=0;
static mut ACTIVE:*mut Job=ptr::null_mut();
static mut NEXT:u64=0;
static mut DONE:(u64,i32)=(0,0);
extern "C" {
    fn mos_strata_disk_open(name:*const c_char,out:*mut *mut c_void)->i32;
    fn mos_strata_disk_close(disk:*mut c_void);
    fn mos_strata_disk_bytes(disk:*mut c_void)->u64;
    fn mos_strata_disk_read_limit(disk:*mut c_void)->u32;
    fn mos_owner_ram_address(id:ObjectId,bytes:u64)->*mut c_void;
}
fn mem_code(e:MemError)->i32 {match e {MemError::Invalid=>-22,MemError::Stale=>-116,
    MemError::Capacity|MemError::NoSpace=>-28,MemError::Busy=>-16,MemError::Uncertain=>-5}}
fn code(e:Error)->i32 {match e {Error::Invalid=>-22,Error::Stale=>-116,Error::Capacity=>-28,
    Error::State=>-16,Error::Engine|Error::Quarantined=>-5}}
/// Explicit cache-vdX authority is required. No boot/model source promotion.
/// The serialized owner holds this device for the lifetime of every cache
/// Object. There is one admitted cache device; no rebinding or implicit close.
#[no_mangle]
pub unsafe extern "C" fn mos_role_cache_open(name:*const c_char)->i32 {
    if name.is_null(){return -22;}
    if !DISK.is_null(){return -16;}
    for (n,byte) in b"cache-vd".iter().enumerate(){if *name.add(n) as u8!=*byte{return -22;}}
    if !matches!(*name.add(8) as u8,b'a'..=b'h') || *name.add(9)!=0{return -22;}
    let mut disk=ptr::null_mut();let rc=mos_strata_disk_open(name,&mut disk);if rc!=0{return rc;}
    let bytes=mos_strata_disk_bytes(disk);
    let queue=RoleBlockQueue::from_raw(disk).and_then(|q|CacheQueue::new(q,DOMAIN,bytes));
    if bytes==0 || bytes>1<<48 || bytes&4095!=0 || queue.is_err() {
        mos_strata_disk_close(disk);return -22;
    }
    if let Err(e)=super::memory().add_range(Tier::Disk,Range{address:DOMAIN,bytes}) {
        mos_strata_disk_close(disk);return mem_code(e);
    }
    DISK=disk;BYTES=bytes;0
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_cache_bytes()->u64 {BYTES}
/// The source must have no GPU/CPU leases or pending operation. Output stays
/// unchanged on admission failure; a nonzero ticket retains the charged job.
#[no_mangle]
pub unsafe extern "C" fn mos_role_cache_move_post(id:ObjectId,tier:u32,out:*mut u64)->i32 {
    if out.is_null() || (out as usize)&7!=0{return -22;}
    if DISK.is_null(){return -19;}
    if !ACTIVE.is_null(){return -16;}
    let tier=match tier {0=>Tier::Ram,2=>Tier::Disk,_=>return -22};
    let ticket=match NEXT.checked_add(1){Some(n)=>n,None=>return -28};
    let queue=match RoleBlockQueue::from_raw(DISK).and_then(|q|CacheQueue::new(q,DOMAIN,BYTES)) {
        Ok(q)=>q,Err(e)=>return code(e),
    };
    // Use the admitted transport segment size before converting a complete
    // object's remaining length to u32. u32::MAX is not a sector-aligned
    // write request for Objects larger than 4 GiB.
    let limit=mos_strata_disk_read_limit(DISK);
    if limit==0 || limit&511!=0 {return -22;}
    let movement=match ObjectMove::new(queue,limit){Ok(j)=>j,Err(e)=>return code(e)};
    let owner=match super::memory().allocate(Kind::Program,Tier::Ram,size_of::<Job>() as u64,align_of::<Job>() as u64) {
        Ok(id)=>id,Err(e)=>return mem_code(e),
    };
    let job=mos_owner_ram_address(owner,size_of::<Job>() as u64).cast::<Job>();
    if job.is_null(){let _=super::memory().free(owner);return -22;}
    ptr::write(job,Job{owner,movement});
    if let Err(e)=Pin::new_unchecked(&mut (*job).movement).begin_within(super::memory(),id,tier,4096,
        if tier==Tier::Disk{Some(Range{address:DOMAIN,bytes:BYTES})}else{None},ticket) {
        if (*job).movement.status()==MoveStatus::Quarantined {
            ACTIVE=job;NEXT=ticket;out.write(ticket);return code(e);
        }
        ptr::drop_in_place(job);let _=super::memory().free(owner);return code(e);
    }
    ACTIVE=job;NEXT=ticket;out.write(ticket);0
}
/// 0 pending,1 terminal fenced (result is 0 success/negative failed or
/// cancelled), negative means ownership uncertain: never free either backing.
/// Late tickets cannot advance another job. Last terminal receipt is stable.
#[no_mangle]
pub unsafe extern "C" fn mos_role_cache_move_poll(ticket:u64,result:*mut i32)->i32 {
    if result.is_null() || (result as usize)&3!=0 || ticket==0{return -22;}
    if DONE.0==ticket {result.write(DONE.1);return 1;}
    if ACTIVE.is_null() || ticket!=NEXT{return -116;}
    let j=&mut *ACTIVE;
    let status=match Pin::new_unchecked(&mut j.movement).poll(super::memory()) {
        Ok(status)=>status,Err(e)=>return code(e),
    };
    let outcome=match status {MoveStatus::Pending=>return 0,MoveStatus::Quarantined=>return -5,
        MoveStatus::Committed=>0,MoveStatus::Cancelled=>-125,MoveStatus::Failed(e)=>code(e)};
    if !j.movement.is_drained(){return -5;}
    let owner=j.owner;ptr::drop_in_place(ACTIVE);ACTIVE=ptr::null_mut();
    if let Err(e)=super::memory().free(owner){return mem_code(e);}
    DONE=(ticket,outcome);result.write(outcome);1
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_cache_move_cancel(ticket:u64)->i32 {
    if ACTIVE.is_null() || ticket!=NEXT{return -116;}
    Pin::new_unchecked(&mut (*ACTIVE).movement).cancel().map_or_else(code,|_|0)
}
