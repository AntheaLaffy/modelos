// SPDX-License-Identifier: MIT
//! The platform owner's canonical ObjectMemory table and RAM CPU alias.
//!
//! Every caller borrows the same single-owner allocator through `with_memory`.
//! RAM metadata keeps physical addresses; CPU access adds the direct-map base.

use crate::memory::{ObjectId, ObjectMemory, Tier};
use crate::resources::Range;

/// Sixteen physical pages of boot Object records. The kernel's static image
/// charges this storage before usable RAM is admitted. Full Entry size (pins,
/// Move state included) determines capacity, not a guess about
/// the number of model allocations. Range records cover each Object's current
/// and pending destination. Exhaustion is explicit admission failure.
///
/// Eight pages (341 Objects) ran out at Flash's code start once its Expert
/// cache's 23 chunks and their page-table pages joined the 422 bank mappings
/// (`graph-native-route-r31`: a small RAM allocation refused beside 4.5 GB
/// free and 104 RAM Objects; page-table pages are Objects of this table too).
/// Sixteen pages (682 Objects) ran out at RQ1 count-12: eleven Images left 25
/// records for the twelfth's 30-module code (records=0x19), and once all
/// twelve served, 736 receipts showed none free while KV growths waited 148
/// times (bench-rq1-count-12-modelos-1795874737219704220), about 60 Objects
/// an Image.
const OBJECT_RECORD_BYTES: usize = 32 * 4096;
/// How many Objects that storage holds, from the Entry's full size.
pub const OBJECTS: usize = crate::memory::object_capacity_for_metadata(OBJECT_RECORD_BYTES);
/// Placement ranges: two per object of the sixteen-page table, a source and a
/// destination. The records grew to thirty-two pages and the ranges stay:
/// `room_query` copies each tier's range table onto the owner's stack (131 KB
/// for three tiers), and doubling both overflowed a host test's stack.
pub const RANGES: usize = 2 * crate::memory::object_capacity_for_metadata(16 * 4096);
/// Every object this port hands out comes from one namespace, so an id from
/// another table can never name one of these.
pub const NAMESPACE: u64 = 1;

/// The boot's RAM pool. `os/memory`'s allocator is single-owner, and the owner
/// loop is one core, so a `static mut` reached only from that core is the
/// whole of its synchronization; the accessors state that.
static mut MEMORY: ObjectMemory<OBJECTS, RANGES> = ObjectMemory::new(NAMESPACE);

/// Borrow the SAME canonical table for a bounded resource-factory operation.
/// No second table, allocation namespace or copied allocator state is created.
/// The closure's result cannot borrow the temporary table reference. Original
/// Object IDs/pins may be retained and used by subsequent owner operations.
/// # Safety
/// Only the one owner core. No concurrent/reentrant allocator, registry,
/// device callback or raw table access may run during the closure. The caller
/// retains every actual DMA/mapping owner through its fences or reset; this
/// borrow is neither hardware initialization nor a permission to free early.
pub unsafe fn with_memory<T>(run: impl FnOnce(&mut ObjectMemory<OBJECTS, RANGES>) -> T) -> T {
    run(&mut *core::ptr::addr_of_mut!(MEMORY))
}

/// The current RAM Object's direct-map alias, valid until the Object moves or is freed.
/// # Safety
/// One owner core after direct-map setup, with exclusive CPU access to the Object.
pub unsafe fn ram_cpu_address(id: ObjectId, need: u64) -> *mut u8 {
    match with_memory(|memory| memory.get(id)) {
        Ok(object) if need != 0 && object.location.address != 0 && object.location.tier == Tier::Ram && object.bytes >= need => {
            map_base().checked_add(object.location.address)
                .map_or(core::ptr::null_mut(), |address| address as *mut u8)
        }
        _ => core::ptr::null_mut(),
    }
}

/// The base the CPU alias adds to a physical address. In the guest it is the
/// one direct map; a host test's ranges are its own host allocations, so
/// there the physical address IS the CPU address and the base is zero.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
pub(crate) const fn map_base() -> u64 {
    crate::platform::entry::zero_page::DIRECT
}
#[cfg(any(not(feature = "kernel"), not(target_os = "none"), test))]
pub(crate) const fn map_base() -> u64 {
    0
}

#[cfg(any(test, not(target_os = "none")))]
#[path = "objects_pool.rs"]
mod pool;
#[cfg(any(test, not(target_os = "none")))]
pub use pool::{HostPool, SERIAL};
#[cfg(test)]
#[path = "objects_tests.rs"]
mod tests;
