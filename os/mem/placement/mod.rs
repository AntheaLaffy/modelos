// SPDX-License-Identifier: MIT
//! Owner-serialized residency and fenced batched placement. Physical storage is
//! reserved by ObjectMemory; this module neither allocates nor submits I/O.
mod access;
pub use access::{AccessCounts,KvUsage};
use core::{
    ffi::c_char,
    mem::{align_of, size_of},
    ptr,
    sync::atomic::{fence, Ordering},
};
const INVALID: i32 = -22;
const BUSY: i32 = -16;
const CAPACITY: i32 = -28;
const STALE: i32 = -116;
const OVERFLOW: i32 = -75;
const RAM: u32 = 1;
const GPU: u32 = 2;
const DISK: u32 = 4;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Extent {
    pub member: u64,
    pub offset: u64,
    pub source: u64,
    pub bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Image {
    pub name: *const c_char,
    pub rows: u64,
    pub members: u64,
    pub stride: u64,
    pub extents: *const Extent,
    pub extent_count: u32,
    pub variants: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Residency {
    pub flags: u32,
    pub ram_allocation: u32,
    pub gpu_allocation: u32,
    pub slot: i32,
    pub ram_offset: u64,
    pub gpu_offset: u64,
    pub gpu_va: u64,
    pub ram_gpu_va: u64,
    pub last_used: u64,
    pub bytes: u64,
    pub cpu: u64,
    pub epoch: u64,
    pub readers: u32,
    pub moving: u32,
    pub preferred: u32,
    pub observed: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Group {
    pub image: *const Image,
    pub table: *mut Residency,
    pub count: u64,
    pub table_va: u64,
}
#[repr(u32)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Variant {
    #[default]
    Wait = 0,
    Gpu = 1,
    Pcie = 2,
    Cpu = 3,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Selection {
    pub key: u64,
    pub cpu: u64,
    pub gpu: u64,
    pub bytes: u64,
    pub epoch: u64,
    pub slot: i32,
    pub variant: Variant,
}
fn valid<T>(p: *const T, n: u64) -> bool {
    let Some(bytes) = n.checked_mul(size_of::<T>() as u64) else {
        return false;
    };
    n == 0
        || (!p.is_null()
            && (p as usize) % align_of::<T>() == 0
            && bytes <= isize::MAX as u64
            && (p as usize as u64).checked_add(bytes).is_some())
}
fn overlaps(a: u64, n: u64, b: u64, m: u64) -> bool {
    n != 0 && m != 0 && (a as u128) < b as u128 + m as u128 && (b as u128) < a as u128 + n as u128
}
unsafe fn table(g: *const Group) -> Result<Group, i32> {
    if !valid(g, 1) {
        return Err(INVALID);
    }
    let value = ptr::read(g);
    if !valid(value.table, value.count) {
        return Err(INVALID);
    }
    Ok(value)
}
unsafe fn group(g: *const Group) -> Result<Group, i32> {
    let value = table(g)?;
    if !valid(value.image, 1) {
        return Err(INVALID);
    }
    Ok(value)
}

/// # Safety
/// Stable disjoint caller-owned group/Image/table storage; one serialized owner.
pub unsafe extern "C" fn mos_group_bind(
    g: *mut Group,
    image: *const Image,
    table: *mut Residency,
    capacity: u64,
    table_va: u64,
) -> i32 {
    if !valid(g, 1) || !valid(image, 1) || table.is_null() {
        return INVALID;
    }
    let image_value = ptr::read(image);
    if image_value.rows == 0 || image_value.members == 0 {
        return INVALID;
    }
    let Some(count) = image_value.rows.checked_mul(image_value.members) else {
        return INVALID;
    };
    if count > capacity / size_of::<Residency>() as u64 {
        return CAPACITY;
    }
    if !valid(table, count) {
        return INVALID;
    }
    if overlaps(
        g as usize as u64,
        size_of::<Group>() as u64,
        image as usize as u64,
        size_of::<Image>() as u64,
    ) || overlaps(
        g as usize as u64,
        size_of::<Group>() as u64,
        table as usize as u64,
        count * size_of::<Residency>() as u64,
    ) {
        return INVALID;
    }
    ptr::write(
        g,
        Group {
            image,
            table,
            count,
            table_va,
        },
    );
    0
}
unsafe fn select(g: *const Group, key: u64, variants: u32) -> Result<Selection, i32> {
    let g = group(g)?;
    if key >= g.count {
        return Err(INVALID);
    }
    let image = ptr::read(g.image);
    let r = ptr::read(g.table.add(key as usize));
    let mut s = Selection {
        key,
        bytes: if r.bytes != 0 { r.bytes } else { image.stride },
        epoch: r.epoch,
        slot: r.slot,
        ..Selection::default()
    };
    if r.moving != 0 {
        return Ok(s);
    }
    let mut available = 0;
    if r.flags & GPU != 0 && r.gpu_va != 0 {
        available |= 1 << Variant::Gpu as u32
    }
    if r.flags & RAM != 0 {
        available |= 1 << Variant::Cpu as u32;
        if r.ram_gpu_va != 0 {
            available |= 1 << Variant::Pcie as u32
        }
    }
    available &= variants & image.variants;
    s.variant = if r.preferred > 0
        && r.preferred <= Variant::Cpu as u32
        && available & (1 << r.preferred) != 0
    {
        match r.preferred {
            1 => Variant::Gpu,
            2 => Variant::Pcie,
            _ => Variant::Cpu,
        }
    } else if available & (1 << Variant::Gpu as u32) != 0 {
        Variant::Gpu
    } else if available & (1 << Variant::Pcie as u32) != 0 {
        Variant::Pcie
    } else if available & (1 << Variant::Cpu as u32) != 0 {
        Variant::Cpu
    } else {
        Variant::Wait
    };
    s.cpu = r.cpu;
    s.gpu = if s.variant == Variant::Gpu {
        r.gpu_va
    } else {
        r.ram_gpu_va
    };
    Ok(s)
}
/// # Safety
/// Group and its immutable Image/live table are valid; output is disjoint.
pub unsafe extern "C" fn mos_group_select(
    g: *const Group,
    key: u64,
    variants: u32,
    out: *mut Selection,
) -> i32 {
    if !valid(out, 1) {
        return INVALID;
    }
    match select(g, key, variants) {
        Ok(s) => {
            ptr::write(out, s);
            0
        }
        Err(e) => e,
    }
}
/// # Safety
/// Stable serialized table/output; retain the returned epoch through all users.
pub unsafe extern "C" fn mos_group_acquire(g: *mut Group, key: u64, out: *mut Selection) -> i32 {
    if !valid(out, 1) {
        return INVALID;
    }
    let s = match select(g, key, u32::MAX) {
        Ok(s) => s,
        Err(e) => return e,
    };
    if s.variant == Variant::Wait {
        return -11;
    }
    let mut epoch = 0;
    let rc = mos_group_pin(g, key, &mut epoch);
    if rc != 0 { return rc; }
    let r = (*g).table.add(key as usize);
    (*r).observed = (*r).observed.saturating_add(1);
    ptr::write(out, s);
    0
}
/// Pin published placement without choosing an execution variant. Disk-only
/// and not-yet-materialized records still carry source identity/placement.
/// Metadata borrowing alone is not a usage observation.
/// # Safety
/// Serialized stable group/table; disjoint writable epoch; retain it until
/// every CPU/GPU/copy user fences. This does not make a backing readable.
pub unsafe extern "C" fn mos_group_pin(g: *mut Group, key: u64, epoch: *mut u64) -> i32 {
    if !valid(epoch, 1) { return INVALID; }
    let value = match table(g) { Ok(v) => v, Err(e) => return e };
    if key >= value.count
        || overlaps(epoch as u64, 8, g as u64, size_of::<Group>() as u64)
        || overlaps(epoch as u64, 8, value.table as u64, value.count * size_of::<Residency>() as u64) {
        return INVALID;
    }
    let r = value.table.add(key as usize);
    if (*r).moving != 0 { return -11; }
    if (*r).readers == u32::MAX { return CAPACITY; }
    (*r).readers += 1;
    ptr::write(epoch, (*r).epoch);
    0
}
/// # Safety
/// Exact live reader epoch, released only after its CPU/GPU operands fence.
pub unsafe extern "C" fn mos_group_release(g: *mut Group, key: u64, epoch: u64) -> i32 {
    let g = match table(g) {
        Ok(g) => g,
        Err(e) => return e,
    };
    if key >= g.count {
        return INVALID;
    }
    let r = g.table.add(key as usize);
    if (*r).epoch != epoch || (*r).readers == 0 {
        return STALE;
    }
    (*r).readers -= 1;
    0
}
/// # Safety
/// Stable owner table; writable slots are disjoint from all group inputs.
pub unsafe extern "C" fn mos_group_slots(g: *const Group, slots: *mut i32, capacity: u64) -> i32 {
    let value = match group(g) {
        Ok(g) => g,
        Err(e) => return e,
    };
    if slots.is_null() || (slots as usize) % align_of::<i32>() != 0 {
        return INVALID;
    }
    if value.count > capacity / size_of::<i32>() as u64 {
        return CAPACITY;
    }
    if !valid(slots, value.count) {
        return INVALID;
    }
    let start = slots as usize as u64;
    let bytes = value.count * size_of::<i32>() as u64;
    for (input, size) in [
        (g as usize as u64, size_of::<Group>() as u64),
        (value.image as usize as u64, size_of::<Image>() as u64),
        (
            value.table as usize as u64,
            value.count * size_of::<Residency>() as u64,
        ),
    ] {
        if overlaps(start, bytes, input, size) {
            return INVALID;
        }
    }
    for n in 0..value.count {
        let r = ptr::read(value.table.add(n as usize));
        if r.flags == 0 || r.flags & !(RAM | GPU | DISK) != 0 {
            return -61;
        }
        if r.flags & GPU != 0 {
            if r.gpu_va == 0 || r.slot < 0 {
                return INVALID;
            }
        } else if r.slot >= 0 {
            return INVALID;
        }
    }
    for n in 0..value.count {
        let r = ptr::read(value.table.add(n as usize));
        ptr::write(
            slots.add(n as usize),
            if r.flags & GPU != 0 { r.slot } else { -1 },
        );
    }
    0
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoveItem {
    pub group: *mut Group,
    pub key: u64,
    pub target: Residency,
}
#[repr(C)]
pub struct MoveOp {
    pub items: *mut MoveItem,
    pub count: u64,
    pub active: i32,
    pub result: i32,
}
unsafe fn entry(item: MoveItem) -> Result<*mut Residency, i32> {
    let g = table(item.group)?;
    if item.key >= g.count {
        return Err(INVALID);
    }
    Ok(g.table.add(item.key as usize))
}
/// # Safety
/// Stable immutable items and exclusive groups throughout the real data and
/// mapping fences. Both physical extents were reserved by ObjectMemory.
pub unsafe extern "C" fn mos_move_begin(op: *mut MoveOp, items: *mut MoveItem, count: u64) -> i32 {
    if !valid(op, 1) || !valid(items, count) {
        return INVALID;
    }
    if (*op).active != 0 {
        return BUSY;
    }
    for n in 0..count {
        let r = match entry(ptr::read(items.add(n as usize))) {
            Ok(r) => r,
            Err(e) => return e,
        };
        if (*r).readers != 0 || (*r).moving != 0 {
            return BUSY;
        }
        if (*r).epoch == u64::MAX {
            return OVERFLOW;
        }
        // Group aliases can name the same cell. Detect the actual table address,
        // not just duplicate group/key pairs, before changing any member.
        for k in 0..n {
            let other = match entry(ptr::read(items.add(k as usize))) {
                Ok(r) => r,
                Err(e) => return e,
            };
            if r == other {
                return BUSY;
            }
        }
    }
    for n in 0..count {
        let r = entry(ptr::read(items.add(n as usize))).unwrap_unchecked();
        (*r).moving = 1;
    }
    ptr::write(
        op,
        MoveOp {
            items,
            count,
            active: 1,
            result: 0,
        },
    );
    0
}
/// # Safety
/// result is one terminal fence for the complete batch, including all mappings.
/// Unknown completion retains this active Op and both backings; never finish it.
pub unsafe extern "C" fn mos_move_finish(op: *mut MoveOp, result: i32) -> i32 {
    if !valid(op, 1) || (*op).active == 0 || result > 0 || !valid((*op).items, (*op).count) {
        return INVALID;
    }
    // Validate every member before publication. A malformed/stale batch remains
    // active, rather than releasing the first members while others are unknown.
    for n in 0..(*op).count {
        let r = match entry(ptr::read((*op).items.add(n as usize))) {
            Ok(r) => r,
            Err(e) => return e,
        };
        if (*r).moving == 0 || (*r).readers != 0 {
            return STALE;
        }
        if result == 0 && (*r).epoch == u64::MAX {
            return OVERFLOW;
        }
    }
    for n in 0..(*op).count {
        let item = ptr::read((*op).items.add(n as usize));
        let r = entry(item).unwrap_unchecked();
        if result == 0 {
            let old = ptr::read(r);
            let mut target = item.target;
            target.last_used = old.last_used;
            target.epoch = old.epoch + 1;
            target.preferred = old.preferred;
            target.readers = 0;
            target.moving = 0;
            ptr::write(r, target);
        } else {
            (*r).moving = 0
        }
    }
    fence(Ordering::Release);
    (*op).active = 0;
    (*op).result = result;
    result
}

/// Aligned physical bank capacity for a logical amount of unplaced data.
/// The packer consumes only complete members and reports their actual bytes;
/// rounding padding is reserved physical capacity, never logical consumption.
pub extern "C" fn mos_mem_bank_bytes(remaining:u64,largest:u64,granule:u64)->u64 {
    if remaining==0 || !granule.is_power_of_two(){return 0;}
    let available=largest & !(granule-1);
    let need=remaining.checked_add(granule-1).map(|n|n&!(granule-1)).unwrap_or(available);
    need.min(available)
}

#[cfg(all(test, not(target_os = "none")))]
mod pin_tests {
    //! What a Step's input pins must guarantee, on the one `Group` that
    //! implements them: a pin of every listed key, exactly as many readers as
    //! pins issued, and a release that refuses a stale epoch rather than
    //! decrementing some other lease.
    extern crate std;
    use super::*;
    use std::vec;

    fn group(rows: &mut [Residency]) -> Group {
        Group { image: ptr::null(), table: rows.as_mut_ptr(), count: rows.len() as u64, table_va: 0 }
    }

    #[test]
    fn every_listed_key_is_pinned_and_a_moving_row_refuses() {
        unsafe {
            let mut rows = [Residency { flags: 2, gpu_va: 0x40000, slot: 0, bytes: 4096, epoch: 7, ..Default::default() },
                            Residency { flags: 1, cpu: 0x50000, epoch: 8, ..Default::default() },
                            Residency { flags: 4, epoch: 9, ..Default::default() }];
            let mut g = group(&mut rows);
            for key in 0..3u64 {
                let mut epoch = 0u64;
                assert_eq!(mos_group_pin(&mut g, key, &mut epoch), 0);
                assert_eq!(epoch, rows[key as usize].epoch);
            }
            assert_eq!(rows.map(|r| r.readers), [1, 1, 1]);
            rows[1].moving = 1;
            let mut epoch = 0u64;
            assert_eq!(mos_group_pin(&mut g, 1, &mut epoch), -11);
            assert_eq!(rows[1].readers, 1);
        }
    }

    #[test]
    fn a_pin_past_the_table_and_a_stale_release_are_refused() {
        unsafe {
            let mut rows = [Residency { epoch: 14, ..Default::default() }; 1];
            let mut g = group(&mut rows);
            let mut epoch = 0u64;
            assert_eq!(mos_group_pin(&mut g, 0, &mut epoch), 0);
            assert_eq!(mos_group_pin(&mut g, 1, &mut epoch), -22);
            // A duplicate pin is a second reader, and each release takes one.
            assert_eq!(mos_group_pin(&mut g, 0, &mut epoch), 0);
            assert_eq!(rows[0].readers, 2);
            // An epoch the row has left behind cannot release this lease, so
            // the reader count does not fall for somebody else's pin.
            assert_eq!(mos_group_release(&mut g, 0, 15), -116);
            assert_eq!(rows[0].readers, 2);
            assert_eq!(mos_group_release(&mut g, 0, 14), 0);
            assert_eq!(mos_group_release(&mut g, 0, 14), 0);
            assert_eq!(rows[0].readers, 0);
            assert_eq!(mos_group_release(&mut g, 0, 14), -116);
        }
    }
}
