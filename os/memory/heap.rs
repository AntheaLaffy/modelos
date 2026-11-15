// SPDX-License-Identifier: MIT
//! One coalescing heap over externally retained RAM regions. This mechanism
//! obtains no memory itself: ObjectMemory remains the backing authority.
//! Region identity prevents coalescing across distinct Object allocations.
use super::{Error, Result};
use core::{alloc::Layout, mem::size_of, ptr};
#[repr(C, align(16))]
struct Node {
    bytes: usize,
    next: usize,
    region: usize,
    reserved: usize,
}
const HEADER: usize = size_of::<Node>();
const ALIGN: usize = 16;
const LIVE: usize = usize::MAX;
fn aligned(n: usize, a: usize) -> Option<usize> {
    n.checked_add(a - 1).map(|n| n & !(a - 1))
}
/// The sole byte allocator for its externally owned, disjoint regions.
/// Access is serialized; moving this bookkeeping never moves backing bytes.
pub struct Heap {
    first: usize,
    total: usize,
}
impl Heap {
    pub const fn new() -> Self {
        Self { first: 0, total: 0 }
    }
    /// Minimum region extent that can serve this layout, including alignment
    /// and headers. A region provider may add more capacity for later reuse.
    pub fn region_bytes(layout: Layout) -> Option<usize> {
        aligned(layout.size().max(1), ALIGN)?
            .checked_add(layout.align().max(ALIGN))?
            .checked_add(2 * HEADER + ALIGN)
    }
    /// Add exclusively owned RAM. The caller keeps the region pinned until
    /// every returned allocation is released and this heap is retired.
    /// # Safety
    /// All regions are disjoint allocations, writable and stable for all heap
    /// users. No aliases may write their headers or live/free payloads.
    pub unsafe fn add_region(&mut self, region: &mut [u8]) -> Result<()> {
        let start = region.as_mut_ptr() as usize;
        let bytes = region.len() & !(ALIGN - 1);
        if start == 0
            || start % ALIGN != 0
            || bytes < HEADER + ALIGN
            || start.checked_add(bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        let total = self.total.checked_add(bytes).ok_or(Error::Invalid)?;
        (start as *mut Node).write(Node {
            bytes: bytes - HEADER,
            next: LIVE,
            region: start,
            reserved: 0,
        });
        self.total = total;
        self.release((start + HEADER) as *mut u8);
        Ok(())
    }
    /// Allocate within already admitted regions, or return null. Failure
    /// changes no metadata and never allocates another backing region.
    pub fn allocate(&mut self, layout: Layout) -> *mut u8 {
        let Some(need) = aligned(layout.size().max(1), ALIGN) else {
            return ptr::null_mut();
        };
        let alignment = layout.align().max(ALIGN);
        let mut previous = 0usize;
        let mut at = self.first;
        while at != 0 {
            // Safety: the free list contains only our retained Node headers.
            let current = unsafe { &*(at as *const Node) };
            let end = at + HEADER + current.bytes;
            let next = current.next;
            let region = current.region;
            let Some(mut payload) = aligned(at + HEADER, alignment) else {
                return ptr::null_mut();
            };
            if payload - HEADER != at && payload - HEADER - at < HEADER + ALIGN {
                let Some(value) = at
                    .checked_add(2 * HEADER + ALIGN)
                    .and_then(|n| aligned(n, alignment))
                else {
                    return ptr::null_mut();
                };
                payload = value;
            }
            let Some(wanted_end) = payload.checked_add(need) else {
                return ptr::null_mut();
            };
            if wanted_end > end {
                previous = at;
                at = next;
                continue;
            }
            let header = payload - HEADER;
            let prefix = header - at;
            let tail = if end - wanted_end >= HEADER + ALIGN {
                wanted_end
            } else {
                0
            };
            let replacement = if tail != 0 { tail } else { next };
            unsafe {
                if tail != 0 {
                    (tail as *mut Node).write(Node {
                        bytes: end - tail - HEADER,
                        next,
                        region,
                        reserved: 0,
                    });
                }
                if prefix != 0 {
                    (at as *mut Node).write(Node {
                        bytes: prefix - HEADER,
                        next: replacement,
                        region,
                        reserved: 0,
                    });
                } else if previous == 0 {
                    self.first = replacement;
                } else {
                    (*(previous as *mut Node)).next = replacement;
                }
                (header as *mut Node).write(Node {
                    bytes: if tail == 0 { end - payload } else { need },
                    next: LIVE,
                    region,
                    reserved: 0,
                });
            }
            return payload as *mut u8;
        }
        ptr::null_mut()
    }
    /// Actual payload capacity, for the original realloc adapter.
    /// # Safety
    /// `pointer` is one live allocation from this heap.
    pub unsafe fn usable_size(pointer: *mut u8) -> usize {
        let node = &*pointer.sub(HEADER).cast::<Node>();
        debug_assert_eq!(node.next, LIVE);
        node.bytes
    }
    /// Release exactly one live allocation; neighboring free spans coalesce
    /// only inside the SAME original region, without touching any live byte.
    /// # Safety
    /// `pointer` is null or a live allocation from this heap, released once.
    pub unsafe fn release(&mut self, pointer: *mut u8) {
        if pointer.is_null() {
            return;
        }
        let at = pointer as usize - HEADER;
        let node = &*(at as *const Node);
        debug_assert_eq!(node.next, LIVE);
        let mut bytes = node.bytes;
        let region = node.region;
        let mut previous = 0usize;
        let mut next = self.first;
        while next != 0 && next < at {
            previous = next;
            next = (*(next as *const Node)).next;
        }
        if next != 0 && at + HEADER + bytes == next && (*(next as *const Node)).region == region {
            bytes += HEADER + (*(next as *const Node)).bytes;
            next = (*(next as *const Node)).next;
        }
        if previous != 0
            && previous + HEADER + (*(previous as *const Node)).bytes == at
            && (*(previous as *const Node)).region == region
        {
            (*(previous as *mut Node)).bytes += HEADER + bytes;
            (*(previous as *mut Node)).next = next;
        } else {
            (at as *mut Node).write(Node {
                bytes,
                next,
                region,
                reserved: 0,
            });
            if previous == 0 {
                self.first = at;
            } else {
                (*(previous as *mut Node)).next = at;
            }
        }
    }
    /// Retained backing bytes and currently reusable payload bytes.
    pub fn stats(&self) -> (usize, usize) {
        let mut free = 0;
        let mut at = self.first;
        while at != 0 {
            let node = unsafe { &*(at as *const Node) };
            free += node.bytes;
            at = node.next;
        }
        (self.total, free)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    #[repr(align(256))]
    struct Region([u8; 4096]);
    #[test]
    fn retained_regions_expand_reuse_and_preserve_live_aligned_payloads() {
        let mut first = Region([0; 4096]);
        let mut second = Region([0; 4096]);
        let mut heap = Heap::new();
        unsafe {
            heap.add_region(&mut first.0).unwrap();
        }
        let mut held = std::vec::Vec::new();
        let layout = Layout::from_size_align(193, 256).unwrap();
        loop {
            let p = heap.allocate(layout);
            if p.is_null() {
                break;
            }
            unsafe {
                p.write_bytes(0x63, 193);
            }
            held.push(p);
        }
        assert!(!held.is_empty());
        let old = held.len();
        unsafe {
            heap.add_region(&mut second.0).unwrap();
        }
        loop {
            let p = heap.allocate(layout);
            if p.is_null() {
                break;
            }
            unsafe {
                p.write_bytes(0x41, 193);
            }
            held.push(p);
        }
        assert!(held.len() > old);
        for (i, &p) in held.iter().enumerate() {
            assert_eq!(p as usize % 256, 0);
            assert_eq!(unsafe { *p.add(192) }, if i < old { 0x63 } else { 0x41 });
        }
        for p in held.into_iter().rev() {
            unsafe {
                heap.release(p);
            }
        }
        assert_eq!(heap.stats(), (8192, 8192 - 2 * HEADER));
        let whole = heap.allocate(Layout::from_size_align(4096 - HEADER, 16).unwrap());
        assert!(!whole.is_null());
        unsafe {
            heap.release(whole);
        }
        assert_eq!(heap.stats().1, 8192 - 2 * HEADER);
    }
    #[test]
    fn adjacent_distinct_regions_do_not_coalesce_or_allow_cross_region_allocations() {
        let mut backing = Region([0; 4096]);
        let mut heap = Heap::new();
        let (a, b) = backing.0.split_at_mut(2048);
        unsafe {
            heap.add_region(a).unwrap();
            heap.add_region(b).unwrap();
        }
        assert!(heap
            .allocate(Layout::from_size_align(3000, 16).unwrap())
            .is_null());
        assert_eq!(heap.stats(), (4096, 4096 - 2 * HEADER));
        let p = heap.allocate(Layout::from_size_align(17, 64).unwrap());
        assert!(!p.is_null());
        assert_eq!(p as usize % 64, 0);
        unsafe {
            heap.release(p);
        }
        assert_eq!(heap.stats(), (4096, 4096 - 2 * HEADER));
    }
}
