// SPDX-License-Identifier: MIT
//! Freestanding profile adapter; the object memory implementation stays in core.
#![no_std]
use core::ptr::addr_of_mut;
use modelos_core::memory::{Kind, Move, ObjectId, ObjectMemory, Range, Tier};
extern "C" {
    fn role_runtime_fault() -> !;
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { role_runtime_fault() }
}
static mut MEMORY: ObjectMemory<128, 512> = ObjectMemory::new(0x4d4f53);
static mut DEMO: Option<Move> = None;
unsafe fn memory() -> &'static mut ObjectMemory<128, 512> {
    &mut *addr_of_mut!(MEMORY)
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_enable_fpu() -> i32 {
    if modelos_core::worker::enable_role_fpu().is_ok() {
        0
    } else {
        -1
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_add_ram(address: u64, bytes: u64) -> i32 {
    if memory()
        .add_range(Tier::Ram, Range { address, bytes })
        .is_ok()
    {
        0
    } else {
        -1
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_import(address: u64, bytes: u64, kind: u32) -> i32 {
    let kind = match kind {
        0 => Kind::Tensor,
        1 => Kind::KvBlock,
        2 => Kind::Expert,
        3 => Kind::Gradient,
        4 => Kind::Program,
        _ => return -1,
    };
    if memory()
        .import(kind, Tier::Ram, Range { address, bytes })
        .is_ok()
    {
        0
    } else {
        -1
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_free_bytes() -> u64 {
    memory().stats(Tier::Ram).free_bytes
}
/// Produce a real same-tier model-object move for a CPU copy Op.
#[no_mangle]
pub unsafe extern "C" fn mos_role_move_begin(out: *mut u64) -> i32 {
    let m = memory();
    let id = match m.allocate(Kind::Tensor, Tier::Ram, 137, 64) {
        Ok(id) => id,
        Err(_) => return -1,
    };
    let object = m.get(id).unwrap();
    for i in 0..137 {
        core::ptr::write(
            (0xffff888000000000 + object.location.address + i) as *mut u8,
            (i as u8) ^ 0x5a,
        );
    }
    let plan = match m.begin_move(id, Tier::Ram, 64) {
        Ok(p) => p,
        Err(_) => {
            let _ = m.free(id);
            return -1;
        }
    };
    out.write(plan.object().location.address);
    out.add(1).write(plan.destination().address);
    out.add(2).write(plan.object().bytes);
    addr_of_mut!(DEMO).write(Some(plan));
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_move_finish() -> i32 {
    let Some(plan) = (*addr_of_mut!(DEMO)).take() else {
        return -1;
    };
    let id: ObjectId = plan.object().id;
    for i in 0..137 {
        if core::ptr::read((0xffff888000000000 + plan.destination().address + i) as *const u8)
            != (i as u8) ^ 0x5a
        {
            return -1;
        }
    }
    let m = memory();
    if m.commit_move(plan).is_err() {
        return -1;
    }
    if m.free(id).is_err() {
        return -1;
    }
    0
}
