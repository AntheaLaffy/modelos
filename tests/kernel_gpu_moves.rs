// SPDX-License-Identifier: MIT
//! Actual kernel C ABI, allocator and PTE writer against a mock MMU. This is
//! ownership/fence validation, not a GPU data-copy or serving qualification.
extern crate modelos_gpu_memory as runtime;
extern crate self as modelos_gpu_memory;
use modelos_core::memory::{Error, Location, Tier};
pub use runtime::*;
#[path = "../kernel/role/capacity.rs"]
mod capacity;
#[path = "../kernel/role/gpu.rs"]
mod gpu;
// Hardware is supplied by the real Rust MMU backend in the OS crate.

use modelos_core::memory::{Kind, ObjectMemory, Range};
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};
type Memory = ObjectMemory<{ capacity::OBJECTS }, { capacity::RANGES }>;
static mut MEMORY: Memory = Memory::new(87);
unsafe fn memory() -> &'static mut Memory {
    &mut *core::ptr::addr_of_mut!(MEMORY)
}
static WORDS: Mutex<BTreeMap<(u32, u64), u64>> = Mutex::new(BTreeMap::new());
static READY: AtomicBool = AtomicBool::new(false);
#[no_mangle]
unsafe extern "C" fn m3_gpu_read_u64(address: u64, tier: u32, out: *mut u64) -> i32 {
    out.write(*WORDS.lock().unwrap().get(&(tier, address)).unwrap_or(&0));
    0
}
#[no_mangle]
extern "C" fn m3_gpu_write_u64(address: u64, tier: u32, value: u64) -> i32 {
    WORDS.lock().unwrap().insert((tier, address), value);
    0
}
#[no_mangle]
unsafe extern "C" fn m3_gpu_read_words(address: u64, tier: u32, out: *mut u64, count: u32) -> i32 {
    for i in 0..count as usize {
        m3_gpu_read_u64(address + i as u64 * 8, tier, out.add(i));
    }
    0
}
#[no_mangle]
unsafe extern "C" fn m3_gpu_write_words(
    address: u64,
    tier: u32,
    values: *const u64,
    count: u32,
) -> i32 {
    for i in 0..count as usize {
        m3_gpu_write_u64(address + i as u64 * 8, tier, values.add(i).read());
    }
    0
}
#[no_mangle]
extern "C" fn m3_gpu_flush() -> i32 {
    0
}
#[no_mangle]
unsafe extern "C" fn m3_gpu_invalidate_post(_: u64, _: u32, fence: *mut u64) -> i32 {
    fence.write(1);
    0
}
#[no_mangle]
extern "C" fn m3_gpu_invalidate_poll(_: u64) -> i32 {
    i32::from(READY.load(Ordering::SeqCst))
}

#[test]
fn actual_kernel_move_abi_retains_both_ranges_and_rejects_old_tickets() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            memory()
                .add_range(
                    Tier::Ram,
                    Range {
                        address: 8 << 30,
                        bytes: 4 << 20,
                    },
                )
                .unwrap();
            assert_eq!(gpu::mos_role_memory_add_vram(0x600000, 16 << 20), 0);
            let va = 0x4200000000;
            // Production is optimized and boots on1MiB. Unoptimized Rust
            // retains constructor temporaries, so debug uses the mock's stack.
            let init_stack = if cfg!(debug_assertions) {16 << 20} else {1 << 20};
            let initialized = std::thread::Builder::new().stack_size(init_stack)
                .spawn(move || gpu::mos_role_gpu_init(0x100000, 1, va, 4 << 30))
                .unwrap().join().unwrap();
            assert_eq!(initialized, 0);
            // The actual role ABI adopts an explicitly proved private domain,
            // preserving the old arena, then maps a leased source Image VA.
            let high=0x7fa527600000;
            let mut exact=0;
            assert_eq!(gpu::mos_role_gpu_va_acquire_at(high,4096,&mut exact),-19);
            assert_eq!(gpu::mos_role_gpu_image_domain(0x101000,1,4096,(1<<47)-4096,
                4<<30,512<<20,va-(8<<30),12<<30),-22);
            // The real failure had a live64KiB leaf immediately after the
            // protected server directory. Keep its directory owned even if
            // some PTEs in that same2MiB interval are empty.
            let inherited=0x120000000u64;
            {
                let mut w=WORDS.lock().unwrap();
                w.insert((1,0x100000),0x101000|0x12);
                w.insert((1,0x101000),0x102000|0x12);
                w.insert((1,0x102000),0x103000|0x12);
                w.insert((1,0x103000+((inherited>>29)&511)*8),0x104000|0x12);
                w.insert((1,0x104000+((inherited>>21)&255)*16),0x105000|0x12);
                w.insert((1,0x105000),0x40594009d);
            }
            let inherited_before=WORDS.lock().unwrap().clone();
            assert_eq!(gpu::mos_role_gpu_image_domain(0x100000,1,4096,(1<<47)-4096,
                4<<30,512<<20,va-(8<<30),12<<30),0);
            assert_eq!(*WORDS.lock().unwrap(),inherited_before);
            assert_eq!(gpu::mos_role_gpu_va_acquire_at(inherited,4096,&mut exact),-22);
            assert_eq!(gpu::mos_role_gpu_va_acquire_at(4<<30,4096,&mut exact),-22);
            assert_eq!(gpu::mos_role_gpu_va_acquire_at(va-(8<<30),4096,&mut exact),-22);
            // The private domain, rather than the old 4GiB arena, admits
            // dynamic VA independently of the physical memory reservation.
            let mut large=0;let mut address=0;
            assert_eq!(gpu::mos_role_gpu_va_acquire(8<<30,2<<20,&mut large,&mut address),0);
            assert_ne!(large & (1<<63),0);
            assert_eq!(address & ((2<<20)-1),0);
            assert!(address+(8<<30)<=inherited || address>=inherited+(2<<20));
            assert!(address+(8<<30)<=4<<30 || address>=(4<<30)+(512<<20));
            assert!(address+(8<<30)<=va-(8<<30) || address>=va+(4<<30));
            assert_eq!(gpu::mos_role_gpu_va_release(large),0);
            let program=memory().allocate(Kind::Program,Tier::Vram,4096,4096).unwrap();
            let mut mapped=0;
            assert_eq!(gpu::mos_role_gpu_map(program,high,&mut mapped),-22);
            assert_eq!(gpu::mos_role_gpu_va_acquire_at(high,4096,&mut exact),0);
            assert_ne!(exact & (1<<63),0);
            assert_eq!(gpu::mos_role_gpu_map(program,high,&mut mapped),0);
            assert_eq!(gpu::mos_role_gpu_va_release(exact),-11);
            READY.store(true,Ordering::SeqCst);
            assert_eq!(gpu::mos_role_gpu_poll(mapped),1);
            let other=memory().allocate(Kind::Program,Tier::Vram,4096,4096).unwrap();
            let before=WORDS.lock().unwrap().clone();
            let mut rejected=0;
            assert_eq!(gpu::mos_role_gpu_map(other,high,&mut rejected),-11);
            assert_eq!(*WORDS.lock().unwrap(),before); // never overwrite old PTEs
            assert_eq!(gpu::mos_role_object_free(other),0);
            assert_eq!(gpu::mos_role_gpu_unmap(mapped),0);
            assert_eq!(gpu::mos_role_gpu_va_release(exact),-11);
            assert_eq!(gpu::mos_role_gpu_poll(mapped),1);
            assert_eq!(gpu::mos_role_gpu_va_release(exact),0);
            assert_eq!(gpu::mos_role_gpu_va_release(exact),-116);
            assert_eq!(gpu::mos_role_object_free(program),0);
            READY.store(false,Ordering::SeqCst);
            let id = memory()
                .allocate(Kind::KvBlock, Tier::Vram, 16384, 4096)
                .unwrap();
            let original = memory().get(id).unwrap();
            let mut ticket = 0;
            assert_eq!(gpu::mos_role_gpu_map(id, va, &mut ticket), 0);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 0);
            assert_eq!(gpu::mos_role_gpu_mapping_granule(ticket), -11);
            let mut view=modelos_core::gpu::device::mapping::MappingView{object:id,va:123,bytes:456,granule:789,ticket:0};
            let unchanged=view;
            assert_eq!(gpu::mos_role_gpu_mapping_view(ticket,&mut view),-11);assert_eq!(view,unchanged);
            READY.store(true, Ordering::SeqCst);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 1);
            assert_eq!(gpu::mos_role_gpu_mapping_granule(ticket), 4096);
            assert_eq!(gpu::mos_role_gpu_mapping_view(ticket,&mut view),0);
            assert_eq!(view,modelos_core::gpu::device::mapping::MappingView{object:id,va,bytes:original.bytes,granule:4096,ticket});
            let old_ticket = ticket;
            // Aliases or other users prevent exchanging the mapping lease.
            let user = memory().pin(id).unwrap();
            let mut next = 0;
            assert_eq!(
                gpu::mos_role_gpu_move_post(ticket, 0, va + (2 << 30), &mut next),
                -11
            );
            assert_eq!(next, 0);
            memory().unpin(user).unwrap();
            READY.store(false, Ordering::SeqCst);
            assert_eq!(
                gpu::mos_role_gpu_move_post(ticket, 0, va + (2 << 30), &mut next),
                0
            );
            ticket = next;
            assert_ne!(ticket, old_ticket);
            assert_eq!(gpu::mos_role_gpu_poll(old_ticket), -116);
            assert_eq!(gpu::mos_role_gpu_mapping_granule(old_ticket), -116);
            let prior=view;assert_eq!(gpu::mos_role_gpu_mapping_view(old_ticket,&mut view),-116);assert_eq!(view,prior);
            assert_eq!(gpu::mos_role_gpu_mapping_view(ticket,&mut view),-11);assert_eq!(view,prior);
            assert_eq!(gpu::mos_role_object_free(id), -11);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 0);
            let (mut source, mut destination, mut bytes) = (0, 0, 0);
            assert_eq!(
                gpu::mos_role_gpu_move_copy(ticket, &mut source, &mut destination, &mut bytes),
                -11
            );
            assert_eq!(gpu::mos_role_gpu_move_commit(ticket), -11);
            READY.store(true, Ordering::SeqCst);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 1);
            assert_eq!(
                gpu::mos_role_gpu_move_copy(ticket, &mut source, &mut destination, &mut bytes),
                0
            );
            assert_eq!((source, destination, bytes), (va, va + (2 << 30), 16384));
            // Simulated data completion. This test checks ownership, not copy bytes.
            READY.store(false, Ordering::SeqCst);
            assert_eq!(gpu::mos_role_gpu_move_commit(ticket), 0);
            assert_eq!(gpu::mos_role_gpu_move_commit(ticket), -11);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 0);
            assert_eq!(memory().get(id).unwrap().location, original.location);
            assert_eq!(gpu::mos_role_object_free(id), -11);
            READY.store(true, Ordering::SeqCst);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 1);
            let moved = memory().get(id).unwrap();
            assert_eq!(moved.location.tier, Tier::Ram);
            assert_eq!(moved.version, original.version + 1);
            assert_eq!(moved.id, id);
            let first_move = ticket;
            assert_eq!(
                gpu::mos_role_gpu_move_post(ticket, 1, va + (2 << 30), &mut next),
                0
            );
            ticket = next;
            assert_ne!(ticket, first_move);
            assert_eq!(gpu::mos_role_gpu_move_commit(first_move), -116);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 1);
            assert_eq!(gpu::mos_role_gpu_move_commit(ticket), 0);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 1);
            assert_eq!(memory().get(id).unwrap().location.tier, Tier::Vram);
            assert_eq!(memory().get(id).unwrap().version, original.version + 2);
            assert_eq!(gpu::mos_role_gpu_unmap(ticket), 0);
            assert_eq!(gpu::mos_role_gpu_poll(ticket), 1);
            assert_eq!(gpu::mos_role_object_free(id), 0);
        })
        .unwrap()
        .join()
        .unwrap();
}
