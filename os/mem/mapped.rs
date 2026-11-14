// SPDX-License-Identifier: MIT
//! One charged RAM Object and its GPU mapping, advanced by the owner.
//! No blocking map wait or implicit rollback after a submitted MMU operation.
use super::ObjectId;
use core::{ffi::c_void, mem::{align_of, size_of}, ptr};
type Alloc = unsafe extern "C" fn(u32, u64, u64, *mut ObjectId) -> i32;
type Address = unsafe extern "C" fn(ObjectId, u64) -> *mut c_void;
type Location = unsafe extern "C" fn(ObjectId, *mut u64, *mut u64, *mut u32) -> i32;
type Free = unsafe extern "C" fn(ObjectId) -> i32;
type Acquire = unsafe extern "C" fn(u64, u64, *mut u64, *mut u64) -> i32;
type Ticket = unsafe extern "C" fn(u64) -> i32;
type Map = unsafe extern "C" fn(ObjectId, u64, *mut u64) -> i32;
#[repr(C)]
#[derive(Clone,Copy)]
pub struct MovePorts {
    post: Option<unsafe extern "C" fn(ObjectId,u32,*mut u64)->i32>,
    poll: Option<unsafe extern "C" fn(u64,*mut i32)->i32>,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ports {
    allocate: Option<Alloc>, address: Option<Address>, location: Option<Location>,
    free: Option<Free>, acquire: Option<Acquire>, release: Option<Ticket>,
    map: Option<Map>, unmap: Option<Ticket>, poll: Option<Ticket>,
}
#[repr(C)]
pub struct Mapped {
    ports: Ports, pub object: ObjectId, pub cpu: *mut c_void,
    pub bytes: u64, pub va: u64, lease: u64, ticket: u64,
    phase: u32, error: i32,
}
const EMPTY: u32 = 0;
const ALLOCATED: u32 = 1;
const LEASED: u32 = 2;
const MAPPING: u32 = 3;
const READY: u32 = 4;
const UNMAPPING: u32 = 5;
const RELEASE: u32 = 6;
const FREE: u32 = 7;
const DONE: u32 = 8;
const UNKNOWN: u32 = 9;
const SUSPENDING: u32 = 10;
const SUSPEND_RELEASE: u32 = 11;
const SUSPENDED: u32 = 12;
const MOVING: u32 = 13;
const DISK: u32 = 14;
fn valid<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) % align_of::<T>() == 0
        && (p as usize).checked_add(size_of::<T>()).is_some()
}
fn disjoint<A, B>(a: *const A, b: *const B) -> bool {
    (a as usize as u128) + size_of::<A>() as u128 <= b as usize as u128
        || (b as usize as u128) + size_of::<B>() as u128 <= a as usize as u128
}
/// Zero-initialized stable job. Ports are copied; actual Object and mapping
/// generations remain held through retire==1. An error retains every accepted
/// resource; UNKNOWN cannot be retired without external ownership recovery.
#[no_mangle]
pub unsafe extern "C" fn mos_mapped_ram_post(job: *mut Mapped, ports: *const Ports, bytes: u64) -> i32 {
    if !valid(job) || !valid(ports) || !disjoint(job, ports)
        || bytes == 0 || bytes & 4095 != 0 || bytes > isize::MAX as u64 { return -22; }
    let j = &mut *job;
    if j.phase != EMPTY && j.phase != DONE { return -16; }
    let p = ptr::read(ports);
    if p.allocate.is_none() || p.address.is_none() || p.location.is_none() || p.free.is_none()
        || p.acquire.is_none() || p.release.is_none() || p.map.is_none()
        || p.unmap.is_none() || p.poll.is_none() { return -22; }
    ptr::write(job, Mapped { ports: p, object: ObjectId { namespace: 0, slot: 0, generation: 0 },
        cpu: ptr::null_mut(), bytes: 0, va: 0, lease: 0, ticket: 0, phase: EMPTY, error: 0 });
    let j = &mut *job;
    let rc = p.allocate.unwrap()(4, bytes, 4096, &mut j.object);
    if rc != 0 {
        if j.object.generation != 0 { j.phase = UNKNOWN; j.error = rc; }
        return rc;
    }
    j.phase = ALLOCATED;
    let mut physical = 0;
    let mut tier = 0;
    let rc = p.location.unwrap()(j.object, &mut physical, &mut j.bytes, &mut tier);
    if rc != 0 { j.error = rc; return rc; }
    if tier != 0 || j.bytes < bytes || j.bytes & 4095 != 0 || j.bytes > isize::MAX as u64 {
        j.error = -22; return j.error;
    }
    j.cpu = p.address.unwrap()(j.object, j.bytes);
    if j.cpu.is_null() || j.cpu as usize & 4095 != 0
        || (j.cpu as usize).checked_add(j.bytes as usize).is_none() {
        j.error = -22; return j.error;
    }
    map_existing(j)
}
unsafe fn map_existing(j: &mut Mapped) -> i32 {
    let p = j.ports;
    let rc = p.acquire.unwrap()(j.bytes, 4096, &mut j.lease, &mut j.va);
    if rc != 0 {
        if j.lease != 0 { j.phase = UNKNOWN; }
        j.error = rc; return rc;
    }
    j.phase = LEASED;
    if j.lease == 0 || j.va == 0 || j.va & 4095 != 0 || j.va.checked_add(j.bytes).is_none() {
        j.phase = UNKNOWN; j.error = -5; return j.error;
    }
    let rc = p.map.unwrap()(j.object, j.va, &mut j.ticket);
    // map/unmap errors may follow partial PTE writes. Even a missing ticket
    // cannot permit freeing the physical Object or reusing its VA.
    j.phase = if j.ticket != 0 { MAPPING } else { UNKNOWN };
    j.error = if rc != 0 { rc } else if j.ticket == 0 { -5 } else { 0 };
    j.error
}

#[no_mangle]
pub unsafe extern "C" fn mos_mapped_ram_poll(job: *mut Mapped) -> i32 {
    if !valid(job) { return -22; }
    let j = &mut *job;
    if j.phase == READY { return if j.error == 0 { 1 } else { j.error }; }
    if j.phase != MAPPING { return if j.error != 0 { j.error } else { -22 }; }
    let rc = j.ports.poll.unwrap()(j.ticket);
    if rc == 1 { j.phase = READY; }
    if rc < 0 { j.error = rc; }
    if j.error != 0 { j.error } else { rc }
}
/// Park in RAM after all data users have fenced. Only the actual unmap/MMU
/// fence permits release of the VA. The Object, CPU bytes and generation stay
/// owned, including its immutable payload; this is not retirement.
#[no_mangle]
pub unsafe extern "C" fn mos_mapped_ram_suspend(job: *mut Mapped) -> i32 {
    if !valid(job) { return -22; }
    let j = &mut *job;
    if j.error != 0 { return j.error; }
    match j.phase {
        SUSPENDED => 1,
        READY => {
            let rc = j.ports.unmap.unwrap()(j.ticket);
            if rc != 0 { return rc; }
            j.phase = SUSPENDING; 0
        }
        SUSPENDING => {
            let rc = j.ports.poll.unwrap()(j.ticket);
            if rc != 1 { return rc; }
            j.ticket = 0; j.phase = SUSPEND_RELEASE; 0
        }
        SUSPEND_RELEASE => {
            let rc = j.ports.release.unwrap()(j.lease);
            if rc != 0 { return rc; }
            j.lease = 0; j.va = 0; j.phase = SUSPENDED; 1
        }
        _ => -16,
    }
}
/// Remap that same generation-bearing Object into a fresh VA lease. No
/// allocation, copy or initialized-state reset is performed. 1 follows its
/// real mapping fence; callers then rebind command/payload addresses.
#[no_mangle]
pub unsafe extern "C" fn mos_mapped_ram_resume(job: *mut Mapped) -> i32 {
    if !valid(job) { return -22; }
    let j = &mut *job;
    if j.error != 0 { return j.error; }
    match j.phase {
        READY => 1,
        MAPPING => mos_mapped_ram_poll(job),
        SUSPENDED => map_existing(j),
        _ => -16,
    }
}
/// Relocate only an already suspended Object, using the SAME ObjectMemory
/// Move/Step owner. No mappings or data users may remain. During the transfer
/// CPU/VA pointers are unavailable; both allocations belong to that Move.
/// The identical immutable ports must be supplied through terminal polling.
#[no_mangle]
pub unsafe extern "C" fn mos_mapped_ram_move_post(job:*mut Mapped,ports:*const MovePorts,tier:u32)->i32 {
    if !valid(job)||!valid(ports)||!disjoint(job,ports){return -22;}
    let j=&mut *job;let p=ptr::read(ports);
    if p.post.is_none()||p.poll.is_none(){return -22;}
    if j.error!=0{return j.error;}
    if !matches!((j.phase,tier),(SUSPENDED,2)|(DISK,0)) || j.lease!=0 || j.ticket!=0 {return -16;}
    let mut ticket=0;let rc=p.post.unwrap()(j.object,tier,&mut ticket);
    if ticket!=0 {
        j.ticket=ticket;j.cpu=ptr::null_mut();j.phase=MOVING;j.error=rc;
    }else if rc==0 {j.phase=UNKNOWN;j.error=-5;return -5;}
    rc
}
/// 0 pending,1 relocated; a negative fenced outcome leaves the original
/// location reusable. An unfenced transport error retains MOVING/error and
/// cannot retire or resume. Only terminal Memory publication allows fresh
/// address resolution; never reuse the freed RAM pointer after Disk staging.
#[no_mangle]
pub unsafe extern "C" fn mos_mapped_ram_move_poll(job:*mut Mapped,ports:*const MovePorts)->i32 {
    if !valid(job)||!valid(ports)||!disjoint(job,ports){return -22;}
    let j=&mut *job;let p=ptr::read(ports);
    if p.post.is_none()||p.poll.is_none(){return -22;}
    if j.error!=0{return j.error;}if j.phase!=MOVING{return -16;}
    let mut result=0;let rc=p.poll.unwrap()(j.ticket,&mut result);
    if rc<0 {j.error=rc;return rc;}if rc==0{return 0;}
    if rc!=1 || result>0 {j.phase=UNKNOWN;j.error=-5;return -5;}
    let (mut address,mut bytes,mut tier)=(0,0,0);
    let rc=j.ports.location.unwrap()(j.object,&mut address,&mut bytes,&mut tier);
    if rc!=0 || bytes!=j.bytes || (tier!=0&&tier!=2) {
        j.phase=UNKNOWN;j.error=if rc!=0{rc}else{-5};return j.error;
    }
    if tier==0 {
        let cpu=j.ports.address.unwrap()(j.object,bytes);
        if cpu.is_null() || cpu as usize&4095!=0 || (cpu as usize).checked_add(bytes as usize).is_none() {
            j.phase=UNKNOWN;j.error=-5;return j.error;
        }
        j.cpu=cpu;j.phase=SUSPENDED;
    }else {j.cpu=ptr::null_mut();j.phase=DISK;}
    j.ticket=0;if result!=0{result}else{1}
}
/// Caller has joined every compute/CE user before retiring. Each call posts
/// or polls at most one MMU operation; backing is freed only after unmap==1.
#[no_mangle]
pub unsafe extern "C" fn mos_mapped_ram_retire(job: *mut Mapped) -> i32 {
    if !valid(job) { return -22; }
    let j = &mut *job;
    match j.phase {
        EMPTY | DONE => return 1,
        UNKNOWN => return if j.error != 0 { j.error } else { -5 },
        MAPPING => {
            let rc = j.ports.poll.unwrap()(j.ticket);
            if rc != 1 { return rc; }
            j.phase = READY;
        }
        SUSPENDED | DISK => { j.phase = FREE; }
        MOVING => return if j.error!=0{j.error}else{-16},
        SUSPENDING | SUSPEND_RELEASE => return -16,
        UNMAPPING => {
            let rc = j.ports.poll.unwrap()(j.ticket);
            if rc != 1 { return rc; }
            j.ticket = 0;
            j.phase = RELEASE;
            return 0;
        }
        _ => {}
    }
    if j.phase == READY {
        let rc = j.ports.unmap.unwrap()(j.ticket);
        if rc != 0 { return rc; }
        j.phase = UNMAPPING;
        return 0;
    }
    if j.phase == LEASED || j.phase == RELEASE {
        let rc = j.ports.release.unwrap()(j.lease);
        if rc != 0 { return rc; }
        j.lease = 0; j.va = 0; j.phase = FREE;
        return 0;
    }
    if j.phase == ALLOCATED || j.phase == FREE {
        let rc = j.ports.free.unwrap()(j.object);
        if rc != 0 { return rc; }
        j.cpu = ptr::null_mut(); j.bytes = 0; j.phase = DONE;
        return 1;
    }
    -22
}

#[cfg(test)]
#[path="tests/mapped.rs"]
mod tests;
