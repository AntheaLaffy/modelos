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

/// Eight physical pages of boot Object records. The kernel's static image
/// charges this storage before usable RAM is admitted. Full Entry size (pins,
/// Move state and generations included) determines capacity, not a guess about
/// the number of model allocations. Range records cover each Object's current
/// and pending destination. Exhaustion is explicit admission failure.
const OBJECT_RECORD_BYTES: usize = 8 * 4096;
/// How many Objects that storage holds, from the Entry's full size.
pub const OBJECTS: usize = crate::memory::object_capacity_for_metadata(OBJECT_RECORD_BYTES);
/// Placement ranges: two per object, a source and a destination.
pub const RANGES: usize = 2 * OBJECTS;
/// Every object this port hands out comes from one namespace, so an id from
/// another table can never name one of these.
pub const NAMESPACE: u64 = 1;

/// The boot's RAM pool. `os/memory`'s allocator is single-owner, and the owner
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
pub unsafe fn with_memory<T>(run: impl FnOnce(&mut ObjectMemory<OBJECTS, RANGES>) -> T) -> T {
    run(&mut *core::ptr::addr_of_mut!(MEMORY))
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
    crate::platform::entry::zero_page::DIRECT
        .checked_add(physical)
        .map_or(core::ptr::null_mut(), |address| address as *mut u8)
}

/// Release one object's extent.
///
/// # Safety
/// Same single-owner rule; nothing may still map or reference the object.
pub unsafe fn object_free(id: ObjectId) -> crate::resources::Result<()> {
    with_memory(|memory| memory.free(id))
}

/// A retained original RAM Object pin and its actual direct-map CPU alias.
/// No automatic Drop frees a possibly active DMA buffer. Physical addresses
/// and CPU pointers are separate values; neither is a peer bus address.
#[must_use = "Retain RAM through actual DMA drainage/reset and explicitly retire"]
pub struct RamBuffer {
    id: ObjectId,
    lease: Option<crate::memory::Lease>,
    range: Range,
    cpu: *mut u8,
}
impl RamBuffer {
    /// Allocate in the SAME canonical table and pin its current generation.
    /// # Safety
    /// Owner core only, after actual RAM/direct-map setup. Keep exclusive CPU/
    /// device accesses and initialize bytes before readers. This is not a DMA
    /// completion, cache publication, CPU/GPU alias equivalence or peer grant.
    pub unsafe fn allocate(
        kind: u32,
        bytes: u64,
        alignment: u64,
    ) -> crate::resources::Result<Self> {
        let id = ram_alloc(kind, bytes, alignment)?;
        match Self::from_object(id, bytes) {
            Ok(buffer) => Ok(buffer),
            Err(e) => {
                object_free(id)?;
                Err(e)
            }
        }
    }
    /// Pin an existing actual RAM Object with a CPU-visible direct-map extent.
    /// # Safety
    /// Same mapping/owner/access contract as allocate. This creates only an
    /// original-table pin, never a copied allocation or mutable Rust slice.
    pub unsafe fn from_object(id: ObjectId, need: u64) -> crate::resources::Result<Self> {
        with_memory(|m| {
            let o = m.get(id)?;
            if need == 0
                || o.location.tier != Tier::Ram
                || need > o.bytes
                || o.location.address >= 64 << 40
                || o.bytes > (64 << 40) - o.location.address
            {
                return Err(crate::resources::Error::Invalid);
            }
            let lease = m.pin(id)?;
            Ok(Self {
                id,
                lease: Some(lease),
                range: Range {
                    address: o.location.address,
                    bytes: o.bytes,
                },
                cpu: (crate::platform::entry::zero_page::DIRECT + o.location.address) as *mut u8,
            })
        })
    }
    /// Original current Object identity; copying it does not copy this pin.
    pub fn object(&self) -> ObjectId {
        self.id
    }
    /// Borrow the original current-generation pin; never create another
    /// allocation or reconstruct a pin from an address. A stable backing owner
    /// must outlive every resource that borrows it.
    pub(crate) fn lease(&self) -> crate::resources::Result<&crate::memory::Lease> {
        self.lease.as_ref().ok_or(crate::resources::Error::Stale)
    }
    /// Physical RAM extent for the original DMA address resolver.
    pub fn physical(&self) -> Range {
        self.range
    }
    /// Actual direct-map pointer. Dereference only under the unsafe constructor
    /// contract, and never reuse a buffer whose retirement failed.
    pub fn pointer(&self) -> *mut u8 {
        if self.lease.is_some() {
            self.cpu
        } else {
            core::ptr::null_mut()
        }
    }
    /// Retire only after actual DMA/mapping/user drainage, never a timeout.
    /// # Safety
    /// All this buffer's CPU/device users have ACTUALLY fenced or reset. Failure
    /// returns the same remaining owner; another pin can still prevent free.
    pub unsafe fn retire(mut self) -> core::result::Result<(), (crate::resources::Error, Self)> {
        if let Some(lease) = self.lease.take() {
            if let Err((e, lease)) = with_memory(|m| m.try_unpin(lease)) {
                self.lease = Some(lease);
                return Err((e, self));
            }
        }
        if let Err(e) = object_free(self.id) {
            return Err((e, self));
        }
        Ok(())
    }
}

/// The three names the registry declares. The lib build's tests supply their
/// own ports, so these are the kernel's: a `--features kernel` test build
/// would otherwise define each twice.
#[cfg(all(feature = "kernel", not(test)))]
pub(crate) mod ports {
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

    #[test]
    fn dma_buffer_keeps_original_pin_and_separates_physical_from_direct_alias() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            add_ram(Range {
                address: 0x90000000,
                bytes: 0x100000,
            })
            .unwrap();
            let buffer = RamBuffer::allocate(4, 4096, 4096).unwrap();
            let id = buffer.object();
            assert_eq!(
                buffer.pointer() as u64,
                0xffff_8880_0000_0000 + buffer.physical().address
            );
            assert_eq!(object_free(id), Err(Error::Busy));
            assert!(with_memory(|m| m.begin_move(id, Tier::Ram, 4096)).is_err());
            let extra = with_memory(|m| m.pin(id)).unwrap();
            let (e, buffer) = buffer.retire().err().unwrap();
            assert_eq!(e, Error::Busy);
            assert!(buffer.pointer().is_null());
            assert_eq!(object_free(id), Err(Error::Busy));
            with_memory(|m| m.unpin(extra)).unwrap();
            buffer.retire().ok().unwrap();
            assert!(ram_address(id, 1).is_null());
            assert!(RamBuffer::from_object(id, 4096).is_err());
        }
    }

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
            add_ram(Range {
                address: 0x4000_0000,
                bytes: 0x10_0000,
            })
            .unwrap();
            let first = ram_alloc(4, 4096, 4096).expect("a program object fits");
            let second = ram_alloc(0, 256, 64).expect("a tensor fits");
            let at = ram_address(first, 4096);
            assert!(!at.is_null());
            assert_eq!(
                ram_cpu_address(first, 4096) as u64,
                crate::platform::entry::zero_page::DIRECT + at as u64
            );
            assert!(ram_cpu_address(second, 4096).is_null());
            // An object of 256 bytes is not a 4096-byte one: the address
            // port answers only for what the object actually owns.
            assert!(ram_address(second, 4096).is_null());
            assert!(ram_address(first, 0).is_null(), "no need is no claim");
            object_free(first).unwrap();
            assert!(ram_address(first, 4096).is_null(), "a freed id is gone");
            assert!(ram_cpu_address(first, 4096).is_null());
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
            add_ram(Range {
                address: 0x8000_0000,
                bytes: 0x2000,
            })
            .unwrap();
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
