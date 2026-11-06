// SPDX-License-Identifier: MIT
//! Image and cold-object reads are Move Steps in the original M4 table.
//! Only the boot/Instance owner calls this bridge, with exclusive disk access.
use core::{ffi::c_void, ptr::addr_of_mut};
use modelos_core::{
    disk::{DiskDevice, RoleBlockQueue},
    memory::{Kind, Location, Move, ObjectId, Range, Tier},
    step::{Device, Node, Op, Status, Step},
};
const OBJECTS: usize = 8;
static mut PLANS: [Option<Move>; OBJECTS] = [const { None }; OBJECTS];
static mut RESIDENT: [Option<ObjectId>; OBJECTS] = [None; OBJECTS];
static mut DISK: *mut c_void = core::ptr::null_mut();
static mut LIMIT: u32 = 0;
static mut CAPACITY: u64 = 0;
static mut LAST: u64 = 0;
static mut POISONED: bool = false;
extern "C" {
    fn mos_strata_disk_bytes(disk: *mut c_void) -> u64;
    fn mos_strata_disk_read_limit(disk: *mut c_void) -> u32;
    fn role_runtime_fault() -> !;
}

/// Call after the header's boot-only read has fenced, before reserving payload
/// objects. The disk may close only after no Move Step is active. No parallel
/// blocking reader or queue owner may borrow this handle.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_bind(disk: *mut c_void) -> i32 {
    if disk.is_null() || !DISK.is_null() || POISONED {
        return -16;
    }
    let bytes = mos_strata_disk_bytes(disk);
    let limit = mos_strata_disk_read_limit(disk);
    if bytes == 0 || limit < 512 || limit & 511 != 0 {
        return -22;
    }
    if CAPACITY == 0 {
        if super::memory()
            .add_range(Tier::Disk, Range { address: 0, bytes })
            .is_err()
        {
            return -22;
        }
        CAPACITY = bytes;
    } else if CAPACITY != bytes {
        return -22;
    }
    DISK = disk;
    LIMIT = limit;
    0
}

/// A nonzero destination is an explicit admitted physical interval, initially
/// free in the same M4 table. Zero asks that table to place a cold object in
/// RAM. Neither path creates a delegated allocator or imports a second owner.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_reserve(
    slot: u32,
    source: u64,
    destination: u64,
    bytes: u64,
) -> i32 {
    if DISK.is_null() || POISONED || slot as usize >= OBJECTS || bytes == 0 {
        return -22;
    }
    let i = slot as usize;
    let plans = &mut *addr_of_mut!(PLANS);
    let resident = &mut *addr_of_mut!(RESIDENT);
    if plans[i].is_some() || resident[i].is_some() {
        return -16;
    }
    let memory = super::memory();
    let id = match memory.import(
        Kind::Program,
        Tier::Disk,
        Range {
            address: source,
            bytes,
        },
    ) {
        Ok(id) => id,
        Err(_) => return -22,
    };
    let plan = if destination == 0 {
        memory.begin_move(id, Tier::Ram, 64)
    } else {
        memory.begin_move_at(
            id,
            Location {
                tier: Tier::Ram,
                address: destination,
            },
        )
    };
    match plan {
        Ok(plan) => {
            plans[i] = Some(plan);
            0
        }
        Err(_) => {
            if memory.free(id).is_err() {
                role_runtime_fault();
            }
            -22
        }
    }
}

/// Boot is allowed to drive this Step synchronously, before serving begins.
/// Its transport is still post/poll: data and ownership commit at the same
/// fence as later runtime Move Ops. Uncertain DMA halts with both ranges held.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_load(slot: u32) -> i32 {
    if DISK.is_null() || POISONED || slot as usize >= OBJECTS {
        return -22;
    }
    let i = slot as usize;
    let plans = &mut *addr_of_mut!(PLANS);
    let Some(plan) = plans[i].as_ref() else {
        return -16;
    };
    let Some(id) = LAST.checked_add(1) else {
        return -28;
    };
    LAST = id;
    // Aligned Image payloads keep the negotiated bulk descriptor size.
    // Unaligned cold rows retain the backend's bounded private bounce path.
    let aligned =
        (plan.object().location.address | plan.destination().address | plan.object().bytes) & 511
            == 0;
    let limit = if aligned {
        LIMIT
    } else {
        LIMIT.saturating_sub(511).min(65024)
    };
    let result = {
        let queue = match RoleBlockQueue::from_raw(DISK) {
            Ok(q) => q,
            Err(_) => return -22,
        };
        let mut disk = match DiskDevice::new(queue, limit) {
            Ok(d) => d,
            Err(_) => return -22,
        };
        let node = Node {
            device: 0,
            op: Op::Move { plan },
            after: &[],
        };
        let mut step = match Step::<1>::new(id, &[node], &[]) {
            Ok(s) => s,
            Err(_) => return -22,
        };
        loop {
            match disk.poll() {
                Ok(Some(completion)) => {
                    if step.complete(0, completion).is_err() {
                        POISONED = true;
                        let _ = super::memory().quarantine(plan);
                        role_runtime_fault();
                    }
                }
                Ok(None) => {}
                Err(_) => {
                    POISONED = true;
                    let _ = super::memory().quarantine(plan);
                    role_runtime_fault();
                }
            }
            if step.post_ready(&mut [&mut disk]).is_err() {
                POISONED = true;
                let _ = super::memory().quarantine(plan);
                role_runtime_fault();
            }
            match step.status() {
                Status::Complete => break true,
                Status::Failed(_) => break false,
                _ => core::hint::spin_loop(),
            }
        }
    };
    // Every graph/transport borrow ends before consuming the Move reservation.
    let plan = plans[i].take().unwrap();
    let object = plan.object().id;
    let memory = super::memory();
    let finished = if result {
        memory.commit_move(plan)
    } else {
        memory.abort_move(plan)
    };
    if let Err((_, plan)) = finished {
        plans[i] = Some(plan);
        POISONED = true;
        role_runtime_fault();
    }
    if result {
        (*addr_of_mut!(RESIDENT))[i] = Some(object);
        0
    } else {
        if memory.free(object).is_err() {
            role_runtime_fault();
        }
        -5
    }
}

#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_location(
    slot: u32,
    address: *mut u64,
    bytes: *mut u64,
) -> i32 {
    if POISONED || slot as usize >= OBJECTS || address.is_null() || bytes.is_null() {
        return -22;
    }
    let Some(id) = (*addr_of_mut!(RESIDENT))[slot as usize] else {
        return -16;
    };
    match super::memory().get(id) {
        Ok(object) if object.location.tier == Tier::Ram => {
            address.write(object.location.address);
            bytes.write(object.bytes);
            0
        }
        _ => -16,
    }
}

/// Release only a resident, fenced object. Image payloads stay resident; a
/// consumed cold scratch object can return its RAM without touching the pack.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_release(slot: u32) -> i32 {
    if POISONED || slot as usize >= OBJECTS {
        return -22;
    }
    let resident = &mut *addr_of_mut!(RESIDENT);
    let Some(id) = resident[slot as usize] else {
        return -16;
    };
    if super::memory().free(id).is_err() {
        return -16;
    }
    resident[slot as usize] = None;
    0
}

#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_unbind() -> i32 {
    if POISONED || DISK.is_null() {
        return -16;
    }
    // CPU absent-device boots deliberately leave GPU objects parked on disk
    // with their RAM destinations reserved. No DMA is posted for those plans.
    DISK = core::ptr::null_mut();
    0
}
