// SPDX-License-Identifier: MIT
//! Freestanding profile adapter; the object memory implementation stays in core.
#![no_std]
extern crate modelos_gpu_native;
mod capacity;
mod training;
mod gpu;
#[path = "../../serve/offload/native.rs"]
mod offload;
#[path = "../../serve/offload/image-moves.rs"]
mod image_moves;
#[path = "../../serve/offload/cache-moves.rs"]
mod cache_moves;
use core::ptr::addr_of_mut;
use modelos_core::memory::{Kind, Move, ObjectId, ObjectMemory, Range, Tier};
extern "C" {
    fn role_runtime_fault() -> !;
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { role_runtime_fault() }
}
type ModelMemory = ObjectMemory<{ capacity::OBJECTS }, { capacity::RANGES }>;
static mut MEMORY: ModelMemory = ObjectMemory::new(0x4d4f53);
static mut DEMO: Option<Move> = None;
unsafe fn memory() -> &'static mut ModelMemory {
    &mut *addr_of_mut!(MEMORY)
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_enable_fpu() -> i32 {
    if modelos_core::engine::enable_role_fpu().is_ok() {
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
/// Unallocated bytes in the explicitly reserved device allocator pool.
/// # Safety
/// The serialized owner reads this with all allocator mutations serialized.
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_free_vram_bytes() -> u64 {
    memory().stats(Tier::Vram).free_bytes
}
/// Sort owner metadata without allocation or a dependency on Linux services.
/// # Safety
/// `items` owns `count` aligned words exclusively. The callback and context
/// remain valid and must not mutate these words while comparison runs.
#[no_mangle]
pub unsafe extern "C" fn mos_role_sort_u32(items:*mut u32,count:u32,
    compare:unsafe extern "C" fn(u32,u32,*const core::ffi::c_void)->i32,
    context:*const core::ffi::c_void)->i32 {
    if count==0 {return 0;}
    if items.is_null()||(items as usize)&3!=0 {return -22;}
    let values=core::slice::from_raw_parts_mut(items,count as usize);
    values.sort_unstable_by(|a,b| compare(*a,*b,context).cmp(&0));0
}
/// Largest admitted physical extent available to an object. Serialized owner.
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_aligned_ram_bytes(alignment: u64) -> u64 {
    memory().free_aligned_bytes(Tier::Ram,alignment).unwrap_or(0)
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_largest_ram_bytes(alignment: u64) -> u64 {
    memory().largest_free_aligned(Tier::Ram,alignment).unwrap_or(0)
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_largest_vram_bytes(alignment: u64) -> u64 {
    memory().largest_free_aligned(Tier::Vram,alignment).unwrap_or(0)
}
/// Validate a SYS-memory hardware access against live model objects, rather
/// than restricting it to the addresses used by the bring-up recording.
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_contains(address: u64, bytes: u64) -> i32 {
    let Some(end) = address.checked_add(bytes) else {
        return 0;
    };
    if bytes == 0 {
        return 0;
    }
    i32::from(memory().objects().any(|o| {
        o.location.tier == Tier::Ram
            && address >= o.location.address
            && end <= o.location.address + o.bytes
    }))
}

#[no_mangle]
pub unsafe extern "C" fn mos_role_object_location(
    id: ObjectId,
    address: *mut u64,
    bytes: *mut u64,
    tier: *mut u32,
) -> i32 {
    if address.is_null() || bytes.is_null() || tier.is_null() {
        return -22;
    }
    match memory().get(id) {
        Ok(o) => {
            address.write(o.location.address);
            bytes.write(o.bytes);
            tier.write(o.location.tier as u32);
            0
        }
        Err(modelos_core::memory::Error::Stale) => -116,
        Err(_) => -22,
    }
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

#[no_mangle]
pub unsafe extern "C" fn mos_role_dma_alloc(bytes: u64, alignment: u64) -> u64 {
    let m = memory();
    match m.allocate(Kind::Program, Tier::Ram, bytes, alignment) {
        Ok(id) => m.get(id).unwrap().location.address,
        Err(_) => 0,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_role_dma_free(address: u64) -> i32 {
    let m = memory();
    let id = m
        .objects()
        .find(|o| o.location.tier == Tier::Ram && o.location.address == address)
        .map(|o| o.id);
    match id {
        Some(id) => {
            if m.free(id).is_ok() {
                0
            } else {
                -1
            }
        }
        None => -1,
    }
}

/// CPU-only qualification of E820 RAM above 4 GiB through the same object API.
#[no_mangle]
pub unsafe extern "C" fn mos_role_high_ram_probe(address: u64) -> i32 {
    if offload::probe().is_err() {
        role_runtime_fault();
    }
    let m = memory();
    let id = match m.import(
        Kind::Tensor,
        Tier::Ram,
        Range {
            address,
            bytes: 137,
        },
    ) {
        Ok(id) => id,
        Err(_) => return -1,
    };
    for i in 0..137 {
        core::ptr::write(
            (0xffff888000000000 + address + i) as *mut u8,
            (i as u8) ^ 0xa5,
        );
    }
    for i in 0..137 {
        if core::ptr::read((0xffff888000000000 + address + i) as *const u8) != (i as u8) ^ 0xa5 {
            return -1;
        }
    }
    if m.free(id).is_ok() {
        0
    } else {
        -1
    }
}

/// Read the shared object table only on the serialized owner. Tier-major,
/// five object kinds per tier; count includes all live Image/system objects.
#[no_mangle]
pub unsafe extern "C" fn mos_role_object_stats(bytes: *mut u64) -> u64 {
    for i in 0..15 { bytes.add(i).write(0); }
    let mut count = 0;
    for object in memory().objects() {
        let p = bytes.add(object.location.tier as usize * 5 + object.kind as usize);
        p.write(p.read() + object.bytes);
        count += 1;
    }
    count
}

mod wait;
