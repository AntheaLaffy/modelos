// SPDX-License-Identifier: MIT
#![cfg(feature = "role-block")]
use core::{ffi::c_void, ptr::addr_of_mut};
use modelos_core::memory::{ObjectMemory, Range, Tier};
static mut MEMORY: ObjectMemory<128, 512> = ObjectMemory::new(123);
unsafe fn memory() -> &'static mut ObjectMemory<128, 512> {
    &mut *addr_of_mut!(MEMORY)
}
mod offload {
    use super::*;
    use modelos_core::{mailbox::Roles, Result};
    pub(super) type Task = unsafe extern "C" fn(*mut c_void, u32) -> i32;
    pub(super) struct Native;
    unsafe impl Roles for Native {
        fn reconfigure(&mut self, _: u32, _: bool, _: u64) -> Result<()> {
            Ok(())
        }
        unsafe fn post(
            &mut self,
            _: u32,
            run: unsafe extern "C" fn(*mut c_void),
            arg: *mut c_void,
            _: u64,
        ) -> Result<()> {
            run(arg);
            Ok(())
        }
        fn done(&mut self, _: u32) -> Result<bool> {
            Ok(unsafe { super::CPU_DONE })
        }
    }
    pub(super) unsafe extern "C" fn kernel(program: u64, args: u64, first: u32, count: u32) -> i32 {
        assert_eq!(count, 1);
        let task: Task = core::mem::transmute(program as usize);
        task(args as *mut c_void, first)
    }
}
#[path = "../../serve/offload/image-moves.rs"]
mod image_moves;
#[repr(C)]
pub struct Used {
    cookie: u64,
    result: i32,
}
static mut CPU_DONE: bool = true;
#[no_mangle]
#[allow(non_upper_case_globals)]
pub static role_cpus: u32 = 20;
unsafe extern "C" fn coordinator_count(arg: *mut c_void, first: u32) -> i32 {
    assert_eq!(first,0); *arg.cast::<u64>() += 1; 0
}
unsafe extern "C" fn coordinator_uncertain(arg: *mut c_void, first: u32) -> i32 {
    assert_eq!(first,0); *arg.cast::<u64>() += 1; -117
}
static mut FLIGHT: Option<(u64, u32)> = None;
static mut READY: bool = false;
static mut FAIL: bool = false;
static mut COPIED: u64 = 0;
static mut LAST_DESTINATION: u64 = 0;
static mut READS: [(u64, u32); 32] = [(0, 0); 32];
static mut READ_COUNT: usize = 0;
#[no_mangle]
pub extern "C" fn mos_strata_disk_bytes(_: *mut c_void) -> u64 {
    16384
}
#[no_mangle]
pub extern "C" fn mos_strata_disk_read_limit(_: *mut c_void) -> u32 {
    512
}
#[no_mangle]
pub extern "C" fn mos_strata_object_read_limit(_: *mut c_void, _: u64, _: u64, _: u32) -> u32 {
    512
}
#[no_mangle]
/// # Safety
/// Only the serialized test owner may access the mock completion state.
pub unsafe extern "C" fn mos_strata_object_read_post(
    _: *mut c_void,
    cookie: u64,
    source: u64,
    destination: u64,
    bytes: u32,
) -> i32 {
    if (*addr_of_mut!(FLIGHT)).is_some() { return -16; }
    LAST_DESTINATION=destination;
    (*addr_of_mut!(READS))[READ_COUNT] = (source, bytes);
    READ_COUNT += 1;
    *addr_of_mut!(FLIGHT) = Some((cookie, bytes));
    0
}
#[no_mangle]
/// # Safety
/// Serialize the mock state and supply a writable Used output record.
pub unsafe extern "C" fn mos_strata_object_read_poll(_: *mut c_void, out: *mut Used) -> i32 {
    if !READY {
        return 0;
    }
    let Some((cookie, bytes)) = (*addr_of_mut!(FLIGHT)).take() else {
        return 0;
    };
    let result = if FAIL {
        FAIL = false;
        -5
    } else {
        COPIED += bytes as u64;
        0
    };
    out.write(Used { cookie, result });
    1
}
#[no_mangle]
pub extern "C" fn role_next_boundary() -> u64 {
    1
}
#[no_mangle]
pub extern "C" fn role_now_ns() -> u64 {
    1000
}
#[no_mangle]
pub extern "C" fn role_runtime_fault() -> ! {
    panic!("Unexpected uncertain DMA")
}
unsafe extern "C" fn dependent(arg: *mut c_void, first: u32) -> i32 {
    assert_eq!(first, 0);
    assert!(COPIED >= 2048);
    *arg.cast::<u64>() += 7;
    0
}
unsafe extern "C" fn reject_crc(arg: *mut c_void, first: u32) -> i32 {
    assert_eq!(first, 0);
    *arg.cast::<u64>() += 1;
    -74
}
#[test]
fn real_image_bridge_keeps_pending_ownership_and_commits_only_fenced_moves() {
    use image_moves::*;
    unsafe {
        memory()
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x2000,
                    bytes: 0x4000,
                },
            )
            .unwrap();
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()), 0);
        assert_eq!(mos_offload_image_reserve(0, 0x1000, 0x2000, 1536), 0);
        let mut object = modelos_core::memory::ObjectId {
            namespace: 99,
            slot: 99,
            generation: 99,
        };
        let sentinel = object;
        assert_eq!(mos_offload_image_acquire(0, &mut object), -16);
        assert_eq!(object, sentinel);
        let (mut address, mut bytes) = (0, 0);
        assert_eq!(mos_offload_image_location(0, &mut address, &mut bytes), -16);
        assert_eq!(mos_offload_image_post(0), 0);
        assert_eq!(mos_offload_image_unbind(), -16);
        assert_eq!(mos_offload_image_post(0), -16);
        assert_eq!(mos_offload_image_reserve(1, 0x3000, 0x3000, 512), -16);
        assert_eq!(mos_offload_image_poll(), 0);
        assert_eq!(mos_offload_image_poll(), 0);
        assert!((*addr_of_mut!(FLIGHT)).is_some());
        assert_eq!(mos_offload_image_poll(), 0);
        assert_eq!(mos_offload_image_release(0), 0); // Nothing resident to release yet.
        assert_eq!(mos_offload_image_location(0, &mut address, &mut bytes), -16);
        READY = true;
        assert_eq!(mos_offload_image_poll(), 0);
        assert_eq!(mos_offload_image_poll(), 0);
        assert_eq!(mos_offload_image_poll(), 1);
        assert_eq!(mos_offload_image_location(0, &mut address, &mut bytes), 0);
        assert_eq!((address, bytes), (0x2000, 1536));
        assert_eq!(mos_offload_image_acquire(0, &mut object), 0);
        assert_eq!(memory().get(object).unwrap().location.address, address);
        assert_eq!(mos_offload_image_acquire(0, &mut object), -16);
        assert_eq!(mos_offload_image_release(0), -16);
        assert!(matches!(
            memory().begin_move(object, Tier::Ram, 64),
            Err(modelos_core::memory::Error::Busy)
        ));
        assert_eq!(mos_offload_image_unbind(), 0);
        assert_eq!(mos_offload_image_put(0), 0);
        assert_eq!(mos_offload_image_put(0), -116);
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()), 0);
        let copied = COPIED;
        assert_eq!(copied, 1536);
        assert_eq!(mos_offload_image_release(0), 0);
        assert_eq!(memory().stats(Tier::Ram).free_bytes, 0x4000);
        assert_eq!(mos_offload_image_reserve(1, 0x3000, 0x3000, 512), 0);
        let (mut value, mut fence) = (0u64, 0u64);
        READY = false;
        assert_eq!(
            mos_offload_image_post_cpu(1, None, addr_of_mut!(value).cast()),
            -22
        );
        assert_eq!(
            mos_offload_image_post_cpu(1, Some(dependent), core::ptr::null_mut()),
            -22
        );
        assert_eq!(
            mos_offload_image_post_cpu(1, Some(dependent), addr_of_mut!(value).cast()),
            0
        );
        assert_eq!(mos_offload_image_poll(), 0);
        assert_eq!(value, 0); // CPU CRC/continuation cannot precede the disk fence.
        assert_eq!(mos_offload_image_acquire(1, &mut object), -16);
        READY = true;
        while mos_offload_image_poll() == 0 {}
        assert_eq!(value, 7);
        // Keep the original synchronous entry covered as well.
        assert_eq!(mos_offload_image_release(1), 0);
        assert_eq!(mos_offload_image_reserve(1, 0x3000, 0x3000, 512), 0);
        assert_eq!(
            mos_offload_image_load_cpu(1, Some(dependent), addr_of_mut!(value).cast(), &mut fence),
            0
        );
        assert_eq!((value, fence), (14, 1000));
        assert_eq!(mos_offload_image_release(1), 0);
        assert_eq!(mos_offload_image_reserve(2, 0x3000, 0x3000, 512), 0);
        FAIL = true;
        assert_eq!(mos_offload_image_load(2), -5);
        assert_eq!(mos_offload_image_location(2, &mut address, &mut bytes), -16);
        assert_eq!(memory().stats(Tier::Ram).free_bytes, 0x4000);
        assert_eq!(memory().stats(Tier::Disk).free_bytes, 16384);
        assert_eq!(mos_offload_image_reserve(3, 0x3000, 0, 512), 0);
        assert_eq!(mos_offload_image_target(3, &mut address, &mut bytes), 0);
        assert_eq!(address & 4095, 0); // Reloadable Program backing can be GPU-mapped.
        assert_eq!(
            mos_offload_image_post_cpu(3, Some(reject_crc), addr_of_mut!(value).cast()),
            0
        );
        let error = loop {
            let rc = mos_offload_image_poll();
            if rc != 0 {
                break rc;
            }
        };
        assert_eq!(error, -5);
        assert_eq!(value, 15);
        assert_eq!(mos_offload_image_location(3, &mut address, &mut bytes), -16);
        assert_eq!(memory().stats(Tier::Ram).free_bytes, 0x4000);
        assert_eq!(memory().stats(Tier::Disk).free_bytes, 16384);
        assert_eq!(mos_offload_image_unbind(), 0);
        // A parked bootstrap Move survives selecting a separate timing view.
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()), 0);
        assert_eq!(mos_offload_image_reserve(5, 0x1000, 0x5000, 512), 0);
        assert_eq!(mos_offload_image_unbind(), 0);
        let extents = [
            modelos_core::disk::Extent {
                logical: 0,
                physical: 8192,
                bytes: 512,
            },
            modelos_core::disk::Extent {
                logical: 512,
                physical: 2048,
                bytes: 1024,
            },
        ];
        let mut timing_device = 0u8;
        let disk = core::ptr::addr_of_mut!(timing_device).cast();
        assert_eq!(mos_offload_image_bind_view(disk, 1, extents.as_ptr(), 2), 0);
        assert_eq!(mos_offload_image_post(5), -16); // Its source is unbound, no DMA.
        let pack = 1u64 << 48; // Disk-tier addresses name their source.
        // A Move parks in an admitted but unbound source; it posts once bound.
        assert_eq!(mos_offload_image_reserve(7, 0x1400, 0x5200, 512), 0);
        assert_eq!(mos_offload_image_post(7), -16);
        assert_eq!(mos_offload_image_reserve(3, 2 * pack, 0x2000, 512), -22);
        assert_eq!(mos_offload_image_reserve(3, pack + 1536, 0x2000, 1), -22);
        assert_eq!(mos_offload_image_reserve_typed(3, pack, 0x2000, 1536, 99), -22);
        assert_eq!(mos_offload_image_reserve_typed(3, pack, 0x2000, 1536, 0), 0);
        let first = READ_COUNT;
        assert_eq!(mos_offload_image_load(3), 0);
        assert_eq!(mos_offload_image_acquire(3, &mut object), 0);
        assert_eq!(
            memory().get(object).unwrap().kind,
            modelos_core::memory::Kind::Tensor
        );
        assert_eq!(mos_offload_image_put(3), 0);
        let count = READ_COUNT;
        assert_eq!(count, first + 3);
        let reads = *addr_of_mut!(READS);
        assert_eq!(
            &reads[first..first + 3],
            &[(8192, 512), (2048, 512), (2560, 512)]
        );
        assert_eq!(mos_offload_image_release(3), 0);
        assert_eq!(mos_offload_image_unbind(), -16); // Source0 is not bound.
        assert_eq!(mos_offload_image_bind_view(&mut disk as *mut _ as *mut c_void,2,extents.as_ptr(),extents.len() as u32), -22);
        assert_eq!(mos_offload_image_unbind_view(2), -16); // Cache namespace has no readonly binding.
        assert_eq!(mos_offload_image_unbind_view(1), 0);
        let other = [
            extents[0],
            modelos_core::disk::Extent {
                physical: 4096,
                ..extents[1]
            },
        ];
        assert_eq!(mos_offload_image_bind_view(disk, 1, other.as_ptr(), 2), -22);
        assert_eq!(
            mos_offload_image_bind_view(disk, 2, extents.as_ptr(), 2),
            -22
        );
        assert_eq!(mos_offload_image_bind_view(disk, 1, extents.as_ptr(), 2), 0);
        // A resident model keeps the pack bound while another model's Image
        // binds the bootstrap source; both read through the same queue.
        assert_eq!(mos_offload_image_bind_view(disk, 1, extents.as_ptr(), 2), -16);
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()), 0);
        assert_eq!(mos_offload_image_post(5), 0);
        assert_eq!(mos_offload_image_unbind(), -16); // Its Move reads source0.
        loop {let rc=mos_offload_image_poll();if rc!=0 {assert_eq!(rc,1);break;}}
        assert_eq!(mos_offload_image_release(5), 0);
        assert_eq!(mos_offload_image_load(7), 0);
        assert_eq!(mos_offload_image_release(7), 0);
        let first = READ_COUNT;
        assert_eq!(mos_offload_image_reserve_typed(3, pack + 512, 0x2000, 512, 0), 0);
        assert_eq!(mos_offload_image_post(3), 0);
        assert_eq!(mos_offload_image_unbind_view(1), -16); // Its Move reads the pack.
        assert_eq!(mos_offload_image_unbind(), 0); // Source0 is free to go.
        loop {let rc=mos_offload_image_poll();if rc!=0 {assert_eq!(rc,1);break;}}
        assert_eq!((*addr_of_mut!(READS))[first], (2048, 512));
        assert_eq!(mos_offload_image_release(3), 0);
        assert_eq!(mos_offload_image_unbind_view(1), 0);
        assert_eq!(memory().stats(Tier::Ram).free_bytes, 0x4000);
        assert_eq!(memory().stats(Tier::Disk).free_bytes, 16384 + 1536);
        // All eight canonical source descriptors may remain parked. PLE,
        // Expert and Tensor scratch must use a ninth slot without replacing
        // the newest source or changing any parked destination.
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()),0);
        for slot in 0..8 {
            assert_eq!(mos_offload_image_reserve(slot,u64::from(slot)*512,
                0x2000+u64::from(slot)*512,512),0);
        }
        assert_eq!(mos_offload_image_reserve(7,0x3000,0,90),-16);
        assert_eq!(mos_offload_image_reserve(8,0x1000,0x3000,512),0);
        assert_eq!(mos_offload_image_reserve(9,0x1200,0x3200,512),-22);
        assert_eq!(mos_offload_image_load(8),0);
        assert_eq!(mos_offload_image_release(8),0);
        for slot in 0..8 {
            assert_eq!(mos_offload_image_target(slot,&mut address,&mut bytes),0);
            assert_eq!((address,bytes),(0x2000+u64::from(slot)*512,512));
            assert_eq!(mos_offload_image_release(slot),0); // Nothing resident; the parked Move keeps both ranges.
            assert_eq!(mos_offload_image_load(slot),0);
            assert_eq!(mos_offload_image_release(slot),0);
        }
        assert_eq!(mos_offload_image_unbind(),0);
        assert_eq!(memory().stats(Tier::Ram).free_bytes,0x4000);
        assert_eq!(memory().stats(Tier::Disk).free_bytes,16384+1536);
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()),0);
        // Direct Model Object initialization uses the same real Move Step,
        // no extra RAM allocation and no transient placement publication.
        let target=memory().allocate(modelos_core::memory::Kind::Expert,Tier::Ram,1536,64).unwrap();
        let target_location=memory().get(target).unwrap().location;
        let free=memory().stats(Tier::Ram).free_bytes;
        assert_eq!(mos_offload_image_reserve_into(8,0x1011,target_location.address+128,73),0);
        assert_eq!(memory().stats(Tier::Ram).free_bytes,free);
        assert_eq!(memory().free(target),Err(modelos_core::memory::Error::Busy));
        assert_eq!(mos_offload_image_post(8),0);READY=false;
        assert_eq!(mos_offload_image_poll(),0);
        assert_eq!(mos_offload_image_poll(),0);
        assert_eq!(LAST_DESTINATION,target_location.address+128);
        assert_eq!(mos_offload_image_reserve_into(8,0,0x100000,16),-22);
        READY=true;loop {let rc=mos_offload_image_poll();if rc!=0 {assert_eq!(rc,1);break;}}
        assert_eq!(memory().get(target).unwrap().location,target_location);
        assert_eq!(memory().stats(Tier::Ram).free_bytes,free);
        assert_eq!(mos_offload_image_location(8,&mut address,&mut bytes),-16);
        assert_eq!(mos_offload_image_reserve_into(8,0x1011,target_location.address+128,73),0);
        FAIL=true;assert_eq!(mos_offload_image_load(8),-5);
        assert_eq!(memory().get(target).unwrap().location,target_location);
        memory().free(target).unwrap();
        assert_eq!(memory().stats(Tier::Ram).free_bytes,0x4000);
        assert_eq!(memory().stats(Tier::Disk).free_bytes,16384+1536);
        assert_eq!(mos_offload_image_unbind(),0);
        // Standalone CPU Ops share the SAME coordinator/ACTIVE ownership as
        // Move->CPU, with an explicit ticket rather than a global completion.
        let mut cpu_value=0u64;
        let context=addr_of_mut!(cpu_value).cast();
        let mut ticket=99;
        assert_eq!(mos_offload_coordinator_post(None,context,&mut ticket),-22);
        assert_eq!(ticket,0);
        assert_eq!(mos_offload_coordinator_post(Some(coordinator_count),core::ptr::null_mut(),&mut ticket),-22);
        CPU_DONE=false;
        assert_eq!(mos_offload_coordinator_post(Some(coordinator_count),context,&mut ticket),0);
        assert!(ticket>0);
        let held=ticket;
        assert_eq!(mos_offload_coordinator_poll(held+1),-116);
        assert_eq!(mos_offload_image_poll(),-16); // Wrong port cannot consume it.
        // A coordinator Op reads no source: binding one beside it is allowed.
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()),0);
        assert_eq!(mos_offload_image_unbind(),0);
        assert_eq!(mos_offload_coordinator_post(Some(coordinator_count),context,&mut ticket),-16);
        assert_eq!(ticket,0);
        assert_eq!(mos_offload_coordinator_poll(held),0);
        CPU_DONE=true;
        assert_eq!(mos_offload_coordinator_poll(held),1);
        assert_eq!(cpu_value,1);
        assert_eq!(mos_offload_coordinator_poll(held),-116);
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()),0);
        assert_eq!(mos_offload_image_reserve(6,0x1000,0x2000,512),0);
        assert_eq!(mos_offload_image_post(6),0);
        assert_eq!(mos_offload_coordinator_post(Some(coordinator_count),context,&mut ticket),-16);
        assert_eq!(mos_offload_coordinator_poll(held),-116);
        loop {let rc=mos_offload_image_poll();if rc!=0 {assert_eq!(rc,1);break;}}
        assert_eq!(mos_offload_image_release(6),0);
        assert_eq!(mos_offload_image_unbind(),0);
        assert_eq!(mos_offload_coordinator_post(Some(reject_crc),context,&mut ticket),0);
        assert!(ticket>held);
        assert_eq!(mos_offload_coordinator_poll(ticket),-5); // Callback failed, roles fenced.
        assert_eq!(cpu_value,2);
        assert_eq!(mos_offload_coordinator_post(Some(coordinator_count),context,&mut ticket),0);
        assert_eq!(mos_offload_coordinator_poll(ticket),1);
        assert_eq!(cpu_value,3);
        // A finished parent can report uncertain child ownership. Keep its
        // context/roles, not an ordinary fenced callback error (-5).
        assert_eq!(mos_offload_coordinator_post(Some(coordinator_uncertain),context,&mut ticket),0);
        assert!(ticket>0);
        assert_eq!(mos_offload_coordinator_poll(ticket),-117);
        assert_eq!(cpu_value,4);
        assert_eq!(mos_offload_coordinator_poll(ticket),-117);
        assert_eq!(mos_offload_image_bind(core::ptr::dangling_mut()),-16);
    }
}
