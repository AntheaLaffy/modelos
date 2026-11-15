// SPDX-License-Identifier: MIT
//! The three allocator ports the registry calls, over one object table.
//!
//! `os/mem` already owns the table: `ObjectMemory` holds every object's id,
//! kind, bytes and address, and the range allocator behind it. The C envelope
//! used to keep a second one; these are the same table reached through the
//! three names the registry declares, so an object has exactly one owner.
//!
//! RAM addresses are physical, as `os/mem` documents. The registry keeps the
//! returned address as-is and maps it with the direct map itself, so no
//! virtual translation happens here.

use crate::memory::{Kind, ObjectId, ObjectMemory, Tier};
use crate::resources::Range;

/// Entries and live ranges. Both are admission bounds, not a fixed layout:
/// one Entry and one workspace per published Instance, and each tier's live
/// extents. 64 objects covers the registry plus the model's own allocations
/// while a boot runs.
pub const OBJECTS: usize = 64;
pub const RANGES: usize = 128;
/// Every object this port hands out comes from one namespace, so an id from
/// another table can never name one of these.
pub const NAMESPACE: u64 = 1;

/// The boot's RAM pool. `os/mem`'s allocator is single-owner, and the owner
/// loop is one core, so a `static mut` reached only from that core is the
/// whole of its synchronization; the accessors state that.
static mut MEMORY: ObjectMemory<OBJECTS, RANGES> = ObjectMemory::new(NAMESPACE);
/// The next id. `namespace/slot/generation` identifies an object, and the
/// registry never reuses an Instance id, so a plain counter is enough.
static mut NEXT_SLOT: u32 = 0;

/// Borrow the SAME canonical table for a bounded resource-factory operation.
/// No second table, allocation namespace or copied allocator state is created.
/// The closure's result cannot borrow the temporary table reference. Original
/// Object IDs/pins may be retained and used by subsequent owner operations.
/// # Safety
/// Only the one owner core. No concurrent/reentrant allocator, registry,
/// device callback or raw table access may run during the closure. The caller
/// retains every actual DMA/mapping owner through its fences or reset; this
/// borrow is neither hardware initialization nor a permission to free early.
pub unsafe fn with_memory<T>(run:impl FnOnce(&mut ObjectMemory<OBJECTS,RANGES>)->T)->T {
    run(&mut *core::ptr::addr_of_mut!(MEMORY))
}

/// Add one usable RAM range, the kernel's own image excluded by the caller.
/// Called by the boot's memory stage before any object exists.
///
/// # Safety
/// One owner core, and only while no object is live in that region.
pub unsafe fn add_ram(range: Range) -> crate::resources::Result<()> {
    with_memory(|memory|memory.add_range(Tier::Ram,range))
}

/// Bytes still free in the RAM pool, for the boot log.
///
/// # Safety
/// Same single-owner rule as the ports.
pub unsafe fn free_bytes() -> u64 {
    with_memory(|memory|memory.stats(Tier::Ram).free_bytes)
}

/// A RAM object of `bytes` at `alignment`.
///
/// `kind` is the caller's classification (0 tensor, 1 KV, 2 expert, 3
/// gradient, 4 program); it is recorded on the object and never consulted
/// here. A kind outside that set is a caller error, not a silent tensor.
///
/// `kind` is the caller's classification (0 tensor, 1 KV, 2 expert, 3
/// gradient, 4 program); it is recorded on the object and never consulted
/// here. A kind outside that set is a caller error, not a silent tensor.
///
/// # Safety
/// One owner core.
pub unsafe fn ram_alloc(
    kind: u32,
    bytes: u64,
    alignment: u64,
) -> crate::resources::Result<ObjectId> {
    let kind = match kind {
        0 => Kind::Tensor,
        1 => Kind::KvBlock,
        2 => Kind::Expert,
        3 => Kind::Gradient,
        4 => Kind::Program,
        _ => return Err(crate::resources::Error::Invalid),
    };
    if !alignment.is_power_of_two() {
        return Err(crate::resources::Error::Invalid);
    }
    let object=with_memory(|memory|memory.allocate(kind,Tier::Ram,bytes,alignment))?;
    NEXT_SLOT = NEXT_SLOT.wrapping_add(1);
    Ok(object)
}

/// The object's RAM address, when it is in RAM and at least `need` bytes
/// long. VRAM and disk objects answer null, because a CPU dereference of
/// either is a different mapping.
///
/// # Safety
/// Same single-owner rule; the address is valid until `free`.
pub unsafe fn ram_address(id: ObjectId, need: u64) -> *mut u8 {
    if need == 0 {
        return core::ptr::null_mut();
    }
    match with_memory(|memory|memory.get(id)) {
        Ok(object) if object.location.tier == Tier::Ram && object.bytes >= need => {
            object.location.address as *mut u8
        }
        _ => core::ptr::null_mut(),
    }
}

/// Release one object's extent.
///
/// # Safety
/// Same single-owner rule; nothing may still map or reference the object.
pub unsafe fn object_free(id: ObjectId) -> crate::resources::Result<()> {
    with_memory(|memory|memory.free(id))
}

/// The three names the registry declares. The lib build's tests supply their
/// own ports, so these are the kernel's.
#[cfg(feature = "kernel")]
mod ports {
    use super::*;
    /// `mos_role_ram_alloc`.
    ///
    /// # Safety
    /// One owner core. `id` must be writable for one `ObjectId`.
    #[no_mangle]
    pub unsafe extern "C" fn mos_role_ram_alloc(
        kind: u32,
        bytes: u64,
        alignment: u64,
        id: *mut ObjectId,
    ) -> i32 {
        if id.is_null() {
            return -22;
        }
        match super::ram_alloc(kind, bytes, alignment) {
            Ok(object) => {
                id.write(object);
                0
            }
            // -ENOMEM: the pool had no free extent of that size. Capacity,
            // not a broken caller.
            Err(crate::resources::Error::Invalid) => -22,
            Err(_) => -12,
        }
    }

    /// `mos_owner_ram_address`.
    ///
    /// # Safety
    /// One owner core; the address is valid until the object is freed.
    #[no_mangle]
    pub unsafe extern "C" fn mos_owner_ram_address(
        id: ObjectId,
        need: u64,
    ) -> *mut core::ffi::c_void {
        super::ram_address(id, need).cast()
    }

    /// `mos_role_object_free`.
    ///
    /// # Safety
    /// One owner core; nothing may still map or reference the object.
    #[no_mangle]
    pub unsafe extern "C" fn mos_role_object_free(id: ObjectId) -> i32 {
        match super::object_free(id) {
            Ok(()) => 0,
            // A pinned object or a pending move is busy; a stale id is gone.
            Err(crate::resources::Error::Busy) => -16,
            Err(_) => -22,
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::resources::Error;

    /// One pool, one process: a test that allocates while another is mid-way
    /// sees the other's objects, so only one runs at a time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The ports are one table, so each test names its own range: two tests
    /// adding the same RAM would see it as an overlap, which is correct but
    /// not what either test is about.
    #[test]
    fn an_object_is_its_own_address_until_freed() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            // The one boot pool; a test adds its own non-overlapping range.
            add_ram(Range { address: 0x4000_0000, bytes: 0x10_0000 }).unwrap();
            let first = ram_alloc(4, 4096, 4096).expect("a program object fits");
            let second = ram_alloc(0, 256, 64).expect("a tensor fits");
            let at = ram_address(first, 4096);
            assert!(!at.is_null());
            // An object of 256 bytes is not a 4096-byte one: the address
            // port answers only for what the object actually owns.
            assert!(ram_address(second, 4096).is_null());
            assert!(ram_address(first, 0).is_null(), "no need is no claim");
            object_free(first).unwrap();
            assert!(ram_address(first, 4096).is_null(), "a freed id is gone");
            object_free(second).unwrap();
            // Freeing twice is stale, not a second release of the extent.
            assert_eq!(object_free(second), Err(Error::Stale));
        }
    }

    #[test]
    fn an_unknown_kind_and_a_bad_alignment_are_the_callers_error() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            assert_eq!(ram_alloc(9, 64, 64), Err(Error::Invalid));
            assert_eq!(ram_alloc(0, 64, 48), Err(Error::Invalid));
        }
    }

    #[test]
    fn a_freed_extent_is_reused_by_the_next_object() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            add_ram(Range { address: 0x8000_0000, bytes: 0x2000 }).unwrap();
            // Other tests share this pool, so the figure is the pool's, not
            // this range's: what matters is that the extent comes back.
            let before = free_bytes();
            let first = ram_alloc(4, 4096, 4096).expect("fits");
            assert_eq!(free_bytes(), before - 4096);
            object_free(first).unwrap();
            assert_eq!(free_bytes(), before, "the extent came back to the pool");
            let second = ram_alloc(4, 4096, 4096).expect("fits again");
            assert_ne!(second, first, "the id is never reused");
            object_free(second).unwrap();
        }
    }
}
