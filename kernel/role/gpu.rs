// SPDX-License-Identifier: MIT
//! Single-owner C binding to the canonical VRAM allocator and PTE writer.
//! All object storage is the same ObjectMemory used by CPU and move Ops.
use super::{capacity, memory};
use core::ptr::addr_of_mut;
use modelos_core::memory::{Error, Kind, Location, ObjectId, Range, Tier};
use modelos_gpu_memory::{
    kernel::KernelHardware, Mapping, PageTables, PendingMap, PendingUnmap, Quiescent,
};

enum State {
    Empty,
    Mapping(PendingMap<u64>),
    Live(Mapping),
    Unmapping(PendingUnmap<u64>),
}
struct Slot {
    ticket: u64,
    state: State,
}
struct Owner {
    tables: PageTables<{ capacity::TABLES }>,
    hw: KernelHardware,
    next: u64,
    slots: [Slot; capacity::MAPPINGS],
}
static mut OWNER: Option<Owner> = None;

fn code(error: Error) -> i32 {
    match error {
        Error::Invalid => -22,
        Error::Capacity | Error::NoSpace => -28,
        Error::Stale => -116,
        Error::Busy => -11,
        Error::Uncertain => -5,
    }
}
unsafe fn owner() -> Result<&'static mut Owner, i32> {
    (&mut *addr_of_mut!(OWNER)).as_mut().ok_or(-19)
}

/// Register only a producer-reserved VRAM arena, never unused-looking BAR space.
/// The owner guarantees no firmware/channel/model allocation overlaps it.
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_add_vram(address: u64, bytes: u64) -> i32 {
    match memory().add_range(Tier::Vram, Range { address, bytes }) {
        Ok(()) => 0,
        Err(e) => code(e),
    }
}

/// Called after bring-up, with a VA interval reserved by the Image for runtime
/// objects. The root is inherited; its existing mappings are never replaced.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_init(root: u64, tier: u32, va: u64, bytes: u64) -> i32 {
    if (*addr_of_mut!(OWNER)).is_some() {
        return -16;
    }
    let tier = match tier {
        0 => Tier::Ram,
        1 => Tier::Vram,
        _ => return -22,
    };
    let tables = match PageTables::new(
        Location {
            tier,
            address: root,
        },
        Range { address: va, bytes },
    ) {
        Ok(t) => t,
        Err(e) => return code(e),
    };
    addr_of_mut!(OWNER).write(Some(Owner {
        tables,
        hw: KernelHardware::new(),
        next: 0,
        slots: [const {
            Slot {
                ticket: 0,
                state: State::Empty,
            }
        }; capacity::MAPPINGS],
    }));
    0
}

#[no_mangle]
pub unsafe extern "C" fn mos_role_vram_alloc(
    kind: u32,
    bytes: u64,
    alignment: u64,
    out: *mut ObjectId,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let kind = match kind {
        0 => Kind::Tensor,
        1 => Kind::KvBlock,
        2 => Kind::Expert,
        3 => Kind::Gradient,
        4 => Kind::Program,
        _ => return -22,
    };
    match o.tables.allocate(memory(), kind, bytes, alignment) {
        Ok(id) => {
            out.write(id);
            0
        }
        Err(e) => code(e),
    }
}

/// Allocate an owner-held host object, including coherent native GPU outputs.
/// # Safety
/// Serialize all accesses with the Instance owner. `out` must be writable;
/// retain the object and any GPU mapping until every using Op is fenced.
#[no_mangle]
pub unsafe extern "C" fn mos_role_ram_alloc(
    kind: u32,
    bytes: u64,
    alignment: u64,
    out: *mut ObjectId,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    let kind = match kind {
        0 => Kind::Tensor,
        1 => Kind::KvBlock,
        2 => Kind::Expert,
        3 => Kind::Gradient,
        4 => Kind::Program,
        _ => return -22,
    };
    match memory().allocate(kind, Tier::Ram, bytes, alignment) {
        Ok(id) => {
            out.write(id);
            0
        }
        Err(e) => code(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mos_role_object_free(id: ObjectId) -> i32 {
    match memory().free(id) {
        Ok(()) => 0,
        Err(e) => code(e),
    }
}

/// The caller must fence every Op using this VA before post, and must not
/// reuse it until poll returns 1. A successful post returns an opaque ticket.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_map(id: ObjectId, va: u64, ticket: *mut u64) -> i32 {
    if ticket.is_null() {
        return -22;
    }
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(index) = o.slots.iter().position(|s| matches!(s.state, State::Empty)) else {
        return -28;
    };
    let Some(next) = o.next.checked_add(1) else {
        return -28;
    };
    match o
        .tables
        .map(memory(), &mut o.hw, id, va, &Quiescent::after_work_fence())
    {
        Ok(pending) => {
            o.next = next;
            o.slots[index] = Slot {
                ticket: next,
                state: State::Mapping(pending),
            };
            ticket.write(next);
            0
        }
        Err(e) => code(e),
    }
}

/// Exactly as map: the owner proves the virtual interval is quiescent.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_unmap(ticket: u64) -> i32 {
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(s) = o
        .slots
        .iter_mut()
        .find(|s| s.ticket == ticket && !matches!(s.state, State::Empty))
    else {
        return -116;
    };
    let mapping = match core::mem::replace(&mut s.state, State::Empty) {
        State::Live(mapping) => mapping,
        state => {
            s.state = state;
            return -11;
        }
    };
    match o
        .tables
        .unmap(memory(), &mut o.hw, mapping, &Quiescent::after_work_fence())
    {
        Ok(pending) => {
            s.state = State::Unmapping(pending);
            0
        }
        Err((e, mapping)) => {
            s.state = State::Live(mapping);
            code(e)
        }
    }
}

/// 0 pending, 1 complete, negative errno. Errors retain fences and leases;
/// freeing a still-mapped object fails through the core ownership contract.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_poll(ticket: u64) -> i32 {
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(s) = o
        .slots
        .iter_mut()
        .find(|s| s.ticket == ticket && !matches!(s.state, State::Empty))
    else {
        return -116;
    };
    let result = match core::mem::replace(&mut s.state, State::Empty) {
        State::Mapping(p) => match p.finish(&mut o.tables, &mut o.hw) {
            Ok(mapping) => {
                s.state = State::Live(mapping);
                return 1;
            }
            Err((e, p)) => {
                s.state = State::Mapping(p);
                e
            }
        },
        State::Unmapping(p) => match p.finish(memory(), &mut o.tables, &mut o.hw) {
            Ok(()) => return 1,
            Err((e, p)) => {
                s.state = State::Unmapping(p);
                e
            }
        },
        state => {
            s.state = state;
            return 1;
        }
    };
    if result == Error::Busy {
        0
    } else {
        code(result)
    }
}
