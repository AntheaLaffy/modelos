// SPDX-License-Identifier: MIT
//! The one CPU direct-map MMIO mechanism. Demote only the affected 1 GiB PUD
//! entries to 2 MiB leaves; use canonical charged/pinned table Objects. Range
//! admission precedes writes, and a Mapping needs actual all-core cache/TLB
//! completion. There is no device owner loop or independent physical allocator.
use crate::resources::{Error, Range, Result};
use core::{marker::PhantomData, ptr};
const GIGA: u64 = 1 << 30;
const LARGE: u64 = 2 << 20;
const CACHE: u64 = 0x1018;
const HUGE_ADDRESS: u64 = 0x000f_ffff_c000_0000;
const LARGE_ADDRESS: u64 = 0x000f_ffff_ffe0_0000;
/// Cache attributes from the actual PAT configuration installed on every core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    Uncached,
    WriteCombining,
}
impl Cache {
    fn bits(self) -> u64 {
        match self {
            Self::Uncached => 0x18,
            Self::WriteCombining => 0x1000,
        }
    }
}
/// Checked 32-bit BAR register access: the one hardware seam NVMe, the GSP
/// queue, the MMU and both notification rings go through. A failed write may
/// have reached hardware, so a caller keeps its owners instead of assuming
/// rejection.
pub trait Registers {
    fn read32(&mut self, offset: u64) -> Result<u32>;
    fn write32(&mut self, offset: u64, value: u32) -> Result<()>;
}
/// Actual mapped PCI BAR, borrowed from the platform's resource owner.
pub struct Mmio<'a> {
    base: *mut u8,
    bytes: usize,
    _lease: PhantomData<&'a mut [u8]>,
}
impl<'a> Mmio<'a> {
    /// # Safety
    /// Live device BAR mapping, exclusively serialized and retained through all
    /// register accesses, outstanding DMA and reset/recovery.
    pub unsafe fn bind(base: *mut u8, bytes: usize) -> Result<Self> {
        if base.is_null() || base as usize & 3 != 0 || (base as usize).checked_add(bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            base,
            bytes,
            _lease: PhantomData,
        })
    }
    fn address(&self, offset: u64) -> Result<*mut u32> {
        let offset = usize::try_from(offset).map_err(|_| Error::Invalid)?;
        if offset & 3 != 0 || offset.checked_add(4).is_none_or(|end| end > self.bytes) {
            return Err(Error::Invalid);
        }
        Ok(unsafe { self.base.add(offset).cast() })
    }
}
impl Registers for Mmio<'_> {
    fn read32(&mut self, offset: u64) -> Result<u32> {
        Ok(unsafe { ptr::read_volatile(self.address(offset)?) })
    }
    fn write32(&mut self, offset: u64, value: u32) -> Result<()> {
        unsafe { ptr::write_volatile(self.address(offset)?, value) };
        Ok(())
    }
}
/// Permanent direct-map observation after the actual cache/TLB fence. CPU
/// page-table backing stays pinned until reboot; this is NOT a PCI claim.
pub struct Mapping {
    physical: Range,
    cpu: u64,
    cache: Cache,
}
impl Mapping {
    /// Actual requested resource interval, not the expanded CPU leaf extent.
    pub fn physical(&self) -> Range {
        self.physical
    }
    /// The direct-map CPU address. Dereferencing still requires actual device
    /// ownership, MMIO access width/order and retention through DMA/reset.
    pub fn pointer(&self) -> *mut u8 {
        self.cpu as *mut u8
    }
    /// Actual installed PAT mode, never inferred from physical BAR numbers.
    pub fn cache(&self) -> Cache {
        self.cache
    }
}
/// Existing CPU root/table storage and actual cache/TLB rendezvous.
/// # Safety
/// One exclusive owner serializes this root. Accessors read/write ACTUAL CPU
/// tables. reserve uses SAME ObjectMemory pinned, 4096-aligned RAM and fills a
/// complete identity PMD retaining the original huge-leaf flags. No callback
/// may fake publication or a fence. discard releases only UNPUBLISHED tables;
/// retain keeps every possibly visible table pinned, even after error. flush
/// waits actual acknowledgements from ALL online cores, including writeback
/// and invalidation of caches and translations; timeout is not completion.
pub unsafe trait Backend {
    /// Refuse a prior uncertain operation; no side effects on admission.
    fn ready(&self) -> Result<()>;
    /// Read the actual direct-map PUD entry for this gigabyte.
    fn pud(&self, gigabyte: u64) -> Result<u64>;
    /// Read the actual/staged PMD leaf for that exact identity interval.
    fn leaf(&self, gigabyte: u64, index: usize) -> Result<u64>;
    /// True if ANY part overlaps usable RAM, not only complete containment.
    fn ram_overlaps(&self, range: Range) -> bool;
    /// Stage a charged/pinned complete PMD; publish no parent pointer yet.
    fn reserve(&mut self, gigabyte: u64, previous: u64) -> Result<()>;
    /// Release all staged UNPUBLISHED pages; failure retains the original owners.
    fn discard(&mut self) -> Result<()>;
    /// Modify only admitted leaves, after every allocation succeeded.
    fn write_leaf(&mut self, gigabyte: u64, index: usize, value: u64) -> Result<()>;
    /// Publish actual parent pointers, with required CPU memory ordering.
    fn publish(&mut self) -> Result<()>;
    /// Retain all possibly visible pages after publication/failure.
    fn retain(&mut self);
    /// The actual all-core cache and translation fence.
    fn flush(&mut self) -> Result<()>;
}
fn bounds(start: u64, bytes: u64) -> Result<(u64, u64)> {
    if bytes == 0 || start >= 64 << 40 || bytes > (64 << 40) - start {
        return Err(Error::Invalid);
    }
    Ok((start, start + bytes - 1))
}
fn indices(gb: u64, first: u64, last: u64) -> (usize, usize) {
    (
        if gb == first / GIGA {
            ((first / LARGE) & 511) as usize
        } else {
            0
        },
        if gb == last / GIGA {
            ((last / LARGE) & 511) as usize
        } else {
            511
        },
    )
}
fn leaf_valid(leaf: u64, physical: u64) -> bool {
    leaf & 0x81 == 0x81 && leaf & LARGE_ADDRESS == physical && leaf & 0x001f_e000 == 0
}
/// Map a quiescent actual device interval through the existing CPU direct map.
/// Full range/cache/RAM admission and all table allocations precede mutation.
/// # Safety
/// The caller owns this ACTUAL PCI/MMIO interval and quiesced every reader/
/// writer of the affected 2 MiB aliases. No device or CPU may access old WB
/// aliases while their memory type changes. Retain the PCI claim separately;
/// this operation never grants a claim, peer route, GPU fence or model Ready.
pub unsafe fn map<B: Backend>(
    backend: &mut B,
    start: u64,
    bytes: u64,
    cache: Cache,
) -> Result<Mapping> {
    let (first, last) = bounds(start, bytes)?;
    backend.ready()?;
    let attributes = cache.bits();
    for gb in first / GIGA..=last / GIGA {
        let entry = backend.pud(gb)?;
        if entry & 1 == 0 {
            return Err(Error::Invalid);
        }
        let (a, z) = indices(gb, first, last);
        if entry & 0x80 != 0 && (entry & HUGE_ADDRESS != gb * GIGA || entry & 0x3fff_e000 != 0) {
            return Err(Error::Invalid);
        }
        for index in a..=z {
            let pa = gb * GIGA + index as u64 * LARGE;
            if backend.ram_overlaps(Range {
                address: pa,
                bytes: LARGE,
            }) {
                return Err(Error::Invalid);
            }
            let old = if entry & 0x80 != 0 {
                entry & CACHE
            } else {
                let leaf = backend.leaf(gb, index)?;
                if !leaf_valid(leaf, pa) {
                    return Err(Error::Invalid);
                }
                leaf & CACHE
            };
            if old != 0 && old != attributes {
                return Err(Error::Busy);
            }
        }
    }
    let prepare: Result<()> = (|| {
        for gb in first / GIGA..=last / GIGA {
            let previous = backend.pud(gb)?;
            if previous & 0x80 != 0 {
                backend.reserve(gb, previous)?;
            }
        }
        Ok(())
    })();
    if let Err(error) = prepare {
        if backend.discard().is_err() {
            return Err(Error::Uncertain);
        }
        return Err(error);
    }
    let change: Result<()> = (|| {
        for gb in first / GIGA..=last / GIGA {
            let (a, z) = indices(gb, first, last);
            for index in a..=z {
                let leaf = backend.leaf(gb, index)?;
                backend.write_leaf(gb, index, (leaf & !CACHE) | attributes)?;
            }
        }
        backend.publish()?;
        Ok(())
    })();
    if change.is_err() {
        backend.retain();
        let _ = backend.flush();
        return Err(Error::Uncertain);
    }
    backend.retain();
    if backend.flush().is_err() {
        return Err(Error::Uncertain);
    }
    Ok(Mapping {
        physical: Range {
            address: start,
            bytes,
        },
        cpu: 0xffff_8880_0000_0000 + start,
        cache,
    })
}
#[cfg(feature = "kernel")]
mod kernel;
/// Kernel resource adapter over the sole actual CPU root/Memory owner.
#[cfg(feature = "kernel")]
pub use kernel::map_resource;

// The one request/acknowledgement bookkeeping a cache/TLB fence uses.
pub(crate) mod fence;
