// SPDX-License-Identifier: MIT
//! The platform owner's canonical ObjectMemory table and RAM CPU alias.
//!
//! Every caller borrows the same single-owner allocator through `with_memory`.
//! RAM metadata keeps physical addresses; CPU access adds the direct-map base.

use crate::memory::{ObjectId, ObjectMemory, Tier};
use crate::resources::Range;

/// 128 physical pages of boot Object records. The kernel's static image
/// charges this storage before usable RAM is admitted. Full Entry size (pins,
/// Move state included) determines capacity, not a guess about the number of
/// model allocations. Exhaustion is explicit admission failure.
///
/// Every faulted KV tail block is an Object of this table, besides each
/// Image's code, weights and page-table slabs. Thirty-two pages (1,365
/// records) ran out in the four-model RQ1 replay of 388e5a77e on lab: 639
/// tail blocks of two Instances and the Images' Objects took every record,
/// faults were refused Capacity 468 times and every activation after them
/// stalled (`goal1b-lab-rq1-count-4-modelos-1796693666`). A tail takes at
/// most an eighth of this table (`TAIL_EXTENTS`), the same block count as
/// before, so eight tails at their whole envelope fit beside the Images.
const OBJECT_RECORD_BYTES: usize = 128 * 4096;
/// How many Objects that storage holds, from the Entry's full size.
pub const OBJECTS: usize = crate::memory::object_capacity_for_metadata(OBJECT_RECORD_BYTES);
/// Live ranges in each tier, a pending move's destination included: half
/// the records, as the Objects spread over VRAM and RAM. `room_query`
/// copies one tier's range table onto the owner's stack, which stays below
/// the three copies of the former table it once held at once. Page-table
/// slabs are each one live range, so a table set is bounded by this too.
pub const RANGES: usize = 2 * crate::memory::object_capacity_for_metadata(32 * 4096);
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

/// Free `(vram_bytes, ram_bytes)` of the canonical table, for logs and metrics.
/// # Safety
/// As [`with_memory`].
pub unsafe fn free_bytes() -> (u64, u64) {
    with_memory(|m| (m.stats(crate::memory::Tier::Vram).free_bytes as u64, m.stats(crate::memory::Tier::Ram).free_bytes as u64))
}

/// The current RAM Object's direct-map alias, valid until the Object moves or is freed.
/// # Safety
/// One owner core after direct-map setup, with exclusive CPU access to a live RAM Object.
pub unsafe fn ram_cpu_address(id: ObjectId) -> *mut u8 {
    let object = with_memory(|memory| memory.get(id)).unwrap();
    (map_base() + object.location.address) as *mut u8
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
