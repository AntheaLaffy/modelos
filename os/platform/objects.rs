// SPDX-License-Identifier: MIT
//! The three allocator ports the registry calls, over one object table.
//!
//! `os/memory` already owns the table: `ObjectMemory` holds every object's id,
//! kind, bytes and address, and the range allocator behind it. The C envelope
//! used to keep a second one; these are the same table reached through the
//! three names the registry declares, so an object has exactly one owner.
//!
//! RAM addresses are physical, as `os/memory` documents. The registry keeps the
//! returned address as-is and maps it with the direct map itself, so no
//! virtual translation happens here.

use crate::memory::{Kind, ObjectId, ObjectMemory, Tier};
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
/// The next id. The registry never reuses an Instance id, so a plain counter
/// is enough.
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
pub unsafe fn with_memory<T>(run: impl FnOnce(&mut ObjectMemory<OBJECTS, RANGES>) -> T) -> T {
    run(&mut *core::ptr::addr_of_mut!(MEMORY))
}

/// Act for Instance `owner`: Objects allocated from here on belong to it
/// in the ledger (`ObjectMemory::act_for`). Returns the Instance acted for
/// before, for the caller to restore. The kernel's owner loop calls it as it
/// serves each Instance; host tests act on their own tables, so a host
/// build leaves the shared table alone.
pub fn act_for(owner: u64) -> u64 {
    #[cfg(all(feature = "kernel", not(test)))]
    {
        // SAFETY: the one owner core between its other table borrows.
        unsafe { with_memory(|memory| memory.act_for(owner)) }
    }
    #[cfg(not(all(feature = "kernel", not(test))))]
    {
        let _ = owner;
        0
    }
}

/// Add one usable RAM range, the kernel's own image excluded by the caller.
/// Called by the boot's memory stage before any object exists.
///
/// # Safety
/// One owner core, and only while no object is live in that region.
pub unsafe fn add_ram(range: Range) -> crate::resources::Result<()> {
    with_memory(|memory| memory.add_range(Tier::Ram, range))
}

/// Bytes still free in the RAM pool, for the boot log.
///
/// # Safety
/// Same single-owner rule as the ports.
pub unsafe fn free_bytes() -> u64 {
    with_memory(|memory| memory.stats(Tier::Ram).free_bytes)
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
    let object = with_memory(|memory| memory.allocate(kind, Tier::Ram, bytes, alignment))?;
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
    match with_memory(|memory| memory.get(id)) {
        Ok(object) if object.location.tier == Tier::Ram && object.bytes >= need => {
            object.location.address as *mut u8
        }
        _ => core::ptr::null_mut(),
    }
}

/// Current RAM Object's actual CPU direct-map alias, after the same identity,
/// tier and extent validation as ram_address. The physical getter remains
/// physical for DMA/debugger callers; the two address domains are distinct.
/// # Safety
/// One owner core after the real kernel direct map is installed. The Object
/// must remain allocated and its CPU access exclusive through every reader.
pub unsafe fn ram_cpu_address(id: ObjectId, need: u64) -> *mut u8 {
    let physical = ram_address(id, need) as u64;
    if physical == 0 {
        return core::ptr::null_mut();
    }
    map_base()
        .checked_add(physical)
        .map_or(core::ptr::null_mut(), |address| address as *mut u8)
}

/// The base the CPU alias adds to a physical address. In the guest it is the
/// one direct map; a host test's ranges are its own host allocations, so
/// there the physical address IS the CPU address and the base is zero.
#[cfg(all(feature = "kernel", not(test)))]
pub(crate) const fn map_base() -> u64 {
    crate::platform::entry::zero_page::DIRECT
}
#[cfg(any(not(feature = "kernel"), test))]
pub(crate) const fn map_base() -> u64 {
    0
}

pub(crate) fn ram_extent_valid(address: u64, bytes: u64) -> bool {
    #[cfg(all(feature = "kernel", not(test)))]
    {
        address < 64 << 40 && bytes <= (64 << 40) - address
    }
    #[cfg(any(not(feature = "kernel"), test))]
    {
        address.checked_add(bytes).is_some()
    }
}

/// Release one object's extent.
///
/// # Safety
/// Same single-owner rule; nothing may still map or reference the object.
pub unsafe fn object_free(id: ObjectId) -> crate::resources::Result<()> {
    with_memory(|memory| memory.free(id))
}

#[cfg(test)]
#[path = "objects_pool.rs"]
mod pool;
#[cfg(test)]
pub(crate) use pool::{HostPool, SERIAL};
#[cfg(test)]
#[path = "objects_tests.rs"]
mod tests;
