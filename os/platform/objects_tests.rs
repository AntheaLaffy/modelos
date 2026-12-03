extern crate std;
use super::*;
use crate::memory::MemoryRegion;
use crate::resources::Error;

#[test]
fn dma_buffer_keeps_original_pin_and_separates_physical_from_direct_alias() {
    let _pool = HostPool::new(0);
    unsafe {
        with_memory(|memory| memory.add_range(crate::memory::Tier::Ram, Range {
            address: 0x90000000,
            bytes: 0x100000,
        }))
        .unwrap();
        let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let id = buffer.object();
        assert_eq!(
            buffer.pointer() as u64,
            map_base() + buffer.physical().address
        );
        assert_eq!(with_memory(|memory| memory.free(id)), Err(Error::Busy));
        assert!(with_memory(|m| m.begin_move(id, Tier::Ram, 4096)).is_err());
        let extra = with_memory(|m| m.pin(id)).unwrap();
        let (e, buffer) = buffer.retire().err().unwrap();
        assert_eq!(e, Error::Busy);
        assert!(buffer.pointer().is_null());
        assert_eq!(with_memory(|memory| memory.free(id)), Err(Error::Busy));
        with_memory(|m| m.unpin(extra)).unwrap();
        buffer.retire().ok().unwrap();
        assert!(ram_cpu_address(id, 1).is_null());
        assert!(MemoryRegion::from_object(id).is_err());
    }
}

#[test]
fn ram_owner_hands_off_its_exact_pin_without_freeing_and_recovers_without_repinning() {
    let _pool = HostPool::new(0);
    unsafe {
        with_memory(|memory| memory.add_range(crate::memory::Tier::Ram, Range {
            address: 0xa0000000,
            bytes: 0x100000,
        }))
        .unwrap();
        let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let id = buffer.object();
        let physical = buffer.physical();
        let pointer = buffer.pointer();
        let before = with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes);
        let lease = buffer.into_lease();
        assert_eq!(lease.object(), id);
        assert_eq!(with_memory(|memory| memory.free(id)), Err(Error::Busy));
        assert!(with_memory(|m| m.begin_move(id, Tier::Ram, 4096)).is_err());
        let buffer = MemoryRegion::from_lease(lease);
        assert_eq!(buffer.object(), id);
        assert_eq!(buffer.physical(), physical);
        assert_eq!(buffer.pointer(), pointer);
        assert_eq!(with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes), before);
        buffer.retire().ok().unwrap();
        assert_eq!(
            with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes),
            before + 4096,
            "recovery did not duplicate or leak the original pin"
        );
    }
}

/// Port calls within this test share its isolated physical-range table.
#[test]
fn an_object_is_its_own_address_until_freed() {
    let _pool = HostPool::new(0);
    unsafe {
        // The one boot pool; a test adds its own non-overlapping range.
        with_memory(|memory| memory.add_range(crate::memory::Tier::Ram, Range {
            address: 0x4000_0000,
            bytes: 0x10_0000,
        }))
        .unwrap();
        let first = with_memory(|memory| memory.allocate(crate::memory::Kind::Program, crate::memory::Tier::Ram, 4096, 4096)).expect("a program object fits");
        let second = with_memory(|memory| memory.allocate(crate::memory::Kind::Tensor, crate::memory::Tier::Ram, 256, 64)).expect("a tensor fits");
        let at = with_memory(|m| m.get(first)).unwrap().location.address;
        assert_ne!(at, 0);
        // The alias is the physical address plus this build's map base:
        // the guest's direct map, or zero in a host test.
        assert_eq!(ram_cpu_address(first, 4096) as u64, map_base() + at);
        // An object of 256 bytes is not a 4096-byte one: the address
        // port answers only for what the object actually owns.
        assert!(ram_cpu_address(second, 4096).is_null());
        assert!(ram_cpu_address(first, 0).is_null(), "no need is no claim");
        with_memory(|memory| memory.free(first)).unwrap();
        assert!(ram_cpu_address(first, 4096).is_null(), "a freed id is gone");
        with_memory(|memory| memory.free(second)).unwrap();
        // Freeing twice is stale, not a second release of the extent.
        assert_eq!(with_memory(|memory| memory.free(second)), Err(Error::Missing));
    }
}

#[test]
fn a_freed_extent_is_reused_by_the_next_object() {
    let _pool = HostPool::new(0);
    unsafe {
        with_memory(|memory| memory.add_range(crate::memory::Tier::Ram, Range {
            address: 0x8000_0000,
            bytes: 0x2000,
        }))
        .unwrap();
        // Other tests share this pool, so the figure is the pool's, not
        // this range's: what matters is that the extent comes back.
        // The pool may have to skip to a 4 KiB boundary, so the charge
        // is the object plus its padding; what the test is about is that
        // it comes back whole.
        let before = with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes);
        let first = with_memory(|memory| memory.allocate(crate::memory::Kind::Program, crate::memory::Tier::Ram, 4096, 4096)).expect("fits");
        let charged = before - with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes);
        assert!(
            charged >= 4096 && charged <= 4096 + 4095,
            "charged {charged}"
        );
        with_memory(|memory| memory.free(first)).unwrap();
        assert_eq!(with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes), before, "the extent came back to the pool");
        let second = with_memory(|memory| memory.allocate(crate::memory::Kind::Program, crate::memory::Tier::Ram, 4096, 4096)).expect("fits again");
        assert_eq!(second, first, "the freed slot is reused");
        with_memory(|memory| memory.free(second)).unwrap();
    }
}
