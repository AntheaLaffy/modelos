// SPDX-License-Identifier: MIT
//! Actual root/table adapter. Each PMD and its intrusive owner record occupy
//! ONE charged Object. Permanent table pins last for this kernel's lifetime.
use super::{Backend, Cache, Mapping};
use crate::{
    memory::{Kind, Lease, ObjectId, Tier},
    platform::{envelope, objects, processor},
    resources::{Error, Range, Result},
};
use core::{
    ptr,
    sync::atomic::{fence, Ordering},
};
const DIRECT: u64 = 0xffff_8880_0000_0000;
const ADDRESS: u64 = 0x000f_ffff_ffff_f000;
#[cfg(not(all(feature = "kernel", test)))]
extern "C" {
    static mut role_puds: [u64; 65536];
}
#[cfg(all(feature = "kernel", test))]
use crate::platform::host_stubs::ROLE_PUDS as role_puds;
#[repr(C)]
struct Page {
    next: *mut Page,
    id: ObjectId,
    lease: Option<Lease>,
    physical: u64,
    gigabyte: u64,
    previous: u64,
}
// Intrusive records reside in the SAME table Objects, not a fixed PMD pool or
// second heap. Only the owner core changes these permanent ownership lists.
static mut LIVE: *mut Page = ptr::null_mut();
static mut PREPARED: *mut Page = ptr::null_mut();
static mut UNCERTAIN: bool = false;
struct Root;
unsafe fn find(mut at: *mut Page, gb: u64, physical: Option<u64>) -> Option<*mut Page> {
    while !at.is_null() {
        let p = &*at;
        if p.gigabyte == gb && physical.is_none_or(|pa| pa == p.physical) {
            return Some(at);
        }
        at = p.next;
    }
    None
}
unsafe fn table(gb: u64) -> Result<*mut u64> {
    let entry = ptr::read_volatile(ptr::addr_of!(role_puds).cast::<u64>().add(gb as usize));
    let page = if entry & 0x80 != 0 {
        find(PREPARED, gb, None)
    } else {
        find(LIVE, gb, Some(entry & ADDRESS))
    }
    .ok_or(Error::Missing)?;
    let record = &*page;
    let valid = objects::with_memory(|memory| {
        memory.get(record.id).is_ok_and(|o| {
            o.kind == Kind::Program
                && o.location.tier == Tier::Ram
                && o.location.address == record.physical
                && o.bytes == 4096 + core::mem::size_of::<Page>() as u64
        })
    });
    if !valid || record.lease.is_none() {
        return Err(Error::Missing);
    }
    Ok((DIRECT + record.physical) as *mut u64)
}
unsafe impl Backend for Root {
    fn ready(&self) -> Result<()> {
        unsafe {
            if UNCERTAIN || !PREPARED.is_null() {
                return Err(Error::Uncertain);
            }
            if !processor::cache_tlb_ready() {
                return Err(Error::Busy);
            }
            Ok(())
        }
    }
    fn pud(&self, gb: u64) -> Result<u64> {
        if gb >= 65536 {
            return Err(Error::Invalid);
        }
        Ok(unsafe { ptr::read_volatile(ptr::addr_of!(role_puds).cast::<u64>().add(gb as usize)) })
    }
    fn leaf(&self, gb: u64, index: usize) -> Result<u64> {
        if index >= 512 {
            return Err(Error::Invalid);
        }
        unsafe { Ok(ptr::read_volatile(table(gb)?.add(index))) }
    }
    fn ram_overlaps(&self, r: Range) -> bool {
        unsafe { envelope::ram_overlaps(r) }
    }
    fn reserve(&mut self, gb: u64, previous: u64) -> Result<()> {
        unsafe {
            if find(PREPARED, gb, None).is_some() {
                return Err(Error::Busy);
            }
            let bytes = 4096 + core::mem::size_of::<Page>() as u64;
            let (id, pa, lease) = objects::with_memory(|m| {
                let id = m.allocate(Kind::Program, Tier::Ram, bytes, 4096)?;
                let o = m.get(id)?;
                if o.location.address >= 64 << 40 || bytes > (64 << 40) - o.location.address {
                    m.free(id)?;
                    return Err(Error::Invalid);
                }
                match m.pin(id) {
                    Ok(lease) => Ok((id, o.location.address, lease)),
                    Err(e) => {
                        m.free(id)?;
                        Err(e)
                    }
                }
            })?;
            let pmd = (DIRECT + pa) as *mut u64;
            let flags = previous & !0x000f_ffff_c000_0000;
            for i in 0..512 {
                ptr::write(pmd.add(i), gb * (1 << 30) + i as u64 * (2 << 20) | flags);
            }
            let page = (DIRECT + pa + 4096) as *mut Page;
            ptr::write(
                page,
                Page {
                    next: PREPARED,
                    id,
                    lease: Some(lease),
                    physical: pa,
                    gigabyte: gb,
                    previous,
                },
            );
            PREPARED = page;
            Ok(())
        }
    }
    fn discard(&mut self) -> Result<()> {
        unsafe {
            while !PREPARED.is_null() {
                let page = PREPARED;
                let next = (*page).next;
                if let Some(lease) = (*page).lease.take() {
                    if let Err((e, lease)) = objects::with_memory(|m| m.try_unpin(lease)) {
                        (*page).lease = Some(lease);
                        UNCERTAIN = true;
                        return Err(e);
                    }
                }
                if let Err(e) = objects::object_free((*page).id) {
                    UNCERTAIN = true;
                    return Err(e);
                }
                PREPARED = next;
            }
            Ok(())
        }
    }
    fn write_leaf(&mut self, gb: u64, index: usize, value: u64) -> Result<()> {
        if index >= 512 {
            return Err(Error::Invalid);
        }
        unsafe {
            ptr::write_volatile(table(gb)?.add(index), value);
        }
        Ok(())
    }
    fn publish(&mut self) -> Result<()> {
        unsafe {
            fence(Ordering::SeqCst);
            let mut at = PREPARED;
            while !at.is_null() {
                let page = &*at;
                let target = ptr::addr_of_mut!(role_puds)
                    .cast::<u64>()
                    .add(page.gigabyte as usize);
                // Hardware may set Accessed/Dirty while preparing the split.
                if ptr::read_volatile(target) & !0x60 != page.previous & !0x60 {
                    return Err(Error::Missing);
                }
                ptr::write_volatile(target, page.physical | 3);
                at = page.next;
            }
            fence(Ordering::SeqCst);
            Ok(())
        }
    }
    fn retain(&mut self) {
        unsafe {
            while !PREPARED.is_null() {
                let page = PREPARED;
                PREPARED = (*page).next;
                (*page).next = LIVE;
                LIVE = page;
            }
        }
    }
    fn quarantine(&mut self) {
        unsafe {
            UNCERTAIN = true;
        }
    }
    fn flush(&mut self) -> Result<()> {
        let result = unsafe { processor::cache_tlb_fence() };
        if result.is_err() {
            unsafe {
                UNCERTAIN = true;
            }
        }
        result
    }
}
/// Map an ACTUAL quiescent claimed resource, using the one CPU root/table owner.
/// # Safety
/// Same as map(): BSP/owner only, no concurrent/reentrant mapping, actual PCI
/// ownership retained and every affected old CPU alias quiesced. Published CPU
/// tables and their original pins intentionally stay until reboot. A timeout
/// retains them and refuses further mappings; never turn it into a raw alias.
pub unsafe fn map_resource(start: u64, bytes: u64, cache: Cache) -> Result<Mapping> {
    super::map(&mut Root, start, bytes, cache)
}
