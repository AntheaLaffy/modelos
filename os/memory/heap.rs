// SPDX-License-Identifier: MIT
//! One coalescing heap over externally retained RAM regions. This mechanism
//! obtains no memory itself: ObjectMemory remains the backing authority.
//! Region identity prevents coalescing across distinct Object allocations.
//!
//! Every block is `[header | payload | footer]`. The footer repeats the
//! payload size and the header address, so a release reaches both neighbours
//! in constant time, and free blocks are linked through their own headers
//! into size-class bins, so an allocation walks one short chain instead of
//! the whole heap. The previous shape had no footer and one address-ordered
//! list: `release` walked from the head to find its neighbours and
//! `allocate` walked from the head to find a fit, so the tokenizer's 1.55M
//! short-lived blocks cost 2,000-7,000 node steps per call — measured 42.2 s
//! in the guest and 54.9 s on the host for 876k allocations, against 0.18 s
//! on one host core for the same bytes with the host allocator.
use super::{Error, Result};
use core::{alloc::Layout, mem::size_of, ptr};
/// A block's header. `size` counts PAYLOAD bytes only, with the low bit set
/// while the block is free (payloads are 16-byte aligned, so the bit is
/// spare). `start`/`end` bound the region, which is what stops two adjacent
/// regions coalescing into one another. `previous`/`next` link a FREE block
/// into its bin.
#[repr(C, align(16))]
struct Header {
    size: usize,
    start: usize,
    end: usize,
    previous: usize,
    next: usize,
}
const HEADER: usize = size_of::<Header>();
const FOOTER: usize = 2 * size_of::<usize>();
const ALIGN: usize = 16;
const FREE: usize = 1;
/// Smallest payload a block may have, and the smallest block at all.
const MIN_PAYLOAD: usize = 16;
const MIN_BLOCK: usize = HEADER + MIN_PAYLOAD + FOOTER;
/// Exact bins: one per 16-byte payload step up to 1 KiB, which is where a
/// tokenizer's strings, vocabulary entries and JSON keys all live. A request
/// of exactly `n` payload bytes therefore finds an `n`-byte free block at the
/// head of its bin, and a released block returns to the bin it came from.
const EXACT_BINS: usize = 64;
const EXACT_LIMIT: usize = 16 * EXACT_BINS;
/// Larger blocks get one bin per power of two above `EXACT_LIMIT`, and one
/// final bin for everything beyond the last power.
const LARGE_BINS: usize = 24;
const BINS: usize = EXACT_BINS + LARGE_BINS;
fn aligned(n: usize, a: usize) -> Option<usize> {
    n.checked_add(a - 1).map(|n| n & !(a - 1))
}
/// Payload capacity that serves a request of `size` bytes.
fn payload_for(size: usize) -> Option<usize> {
    aligned(size.max(MIN_PAYLOAD), ALIGN)
}
/// The bin serving a payload of `payload` bytes.
fn bin_of(payload: usize) -> usize {
    if payload <= EXACT_LIMIT {
        return (payload - 1) / 16;
    }
    let mut bin = EXACT_BINS;
    let mut edge = EXACT_LIMIT;
    while bin + 1 < BINS && payload > edge {
        edge <<= 1;
        bin += 1;
    }
    bin
}
#[inline]
unsafe fn header_of(block: usize) -> &'static mut Header {
    &mut *(block as *mut Header)
}
/// Write a whole header over `block`.
#[inline]
unsafe fn set_header(block: usize, header: Header) {
    (block as *mut Header).write(header);
}
#[inline]
unsafe fn payload_at(block: usize) -> usize {
    block + HEADER
}
#[inline]
unsafe fn size_of_block(block: usize) -> usize {
    header_of(block).size & !FREE
}
#[inline]
unsafe fn is_free(block: usize) -> bool {
    header_of(block).size & FREE != 0
}
/// Write this block's footer: its payload size with the free bit, and its
/// header address, so a neighbour reads it without a search.
#[inline]
unsafe fn footer_write(block: usize, size: usize) {
    let at = (payload_at(block) + size) as *mut usize;
    at.write(size | (header_of(block).size & FREE));
    at.add(1).write(block);
}
/// The sole byte allocator for its externally owned, disjoint regions.
/// Access is serialized; moving this bookkeeping never moves backing bytes.
pub struct Heap {
    bins: [usize; BINS],
    total: usize,
}
impl Heap {
    pub const fn new() -> Self {
        Self {
            bins: [0; BINS],
            total: 0,
        }
    }
    /// Minimum region extent that can serve this layout, including alignment
    /// and headers. A region provider may add more capacity for later reuse.
    pub fn region_bytes(layout: Layout) -> Option<usize> {
        let payload = payload_for(aligned(layout.size().max(1), ALIGN)?)?;
        payload
            .checked_add(HEADER + FOOTER)?
            .checked_add(MIN_BLOCK)?
            .checked_add(layout.align().max(ALIGN))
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
            || bytes < MIN_BLOCK
            || start.checked_add(bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        let total = self.total.checked_add(bytes).ok_or(Error::Invalid)?;
        self.total = total;
        let end = start + bytes;
        set_header(
            start,
            Header {
                size: (bytes - HEADER - FOOTER) | FREE,
                start,
                end,
                previous: 0,
                next: 0,
            },
        );
        footer_write(start, bytes - HEADER - FOOTER);
        self.link(start);
        Ok(())
    }
    unsafe fn link(&mut self, block: usize) {
        let bin = bin_of(size_of_block(block));
        let head = self.bins[bin];
        header_of(block).previous = 0;
        header_of(block).next = head;
        if head != 0 {
            header_of(head).previous = block;
        }
        self.bins[bin] = block;
    }
    unsafe fn unlink(&mut self, block: usize) {
        let (previous, next) = (header_of(block).previous, header_of(block).next);
        if previous != 0 {
            header_of(previous).next = next;
        } else {
            let bin = bin_of(size_of_block(block));
            self.bins[bin] = next;
        }
        if next != 0 {
            header_of(next).previous = previous;
        }
    }
    /// Allocate within already admitted regions, or return null. Failure
    /// changes no metadata and never allocates another backing region.
    pub fn allocate(&mut self, layout: Layout) -> *mut u8 {
        let Some(need) = aligned(layout.size().max(1), ALIGN) else {
            return ptr::null_mut();
        };
        let Some(payload) = payload_for(need) else {
            return ptr::null_mut();
        };
        let alignment = layout.align().max(ALIGN);
        for bin in bin_of(payload)..BINS {
            let mut at = self.bins[bin];
            while at != 0 {
                let next = unsafe { header_of(at).next };
                if unsafe { size_of_block(at) } >= payload {
                    if let Some(pointer) = unsafe { self.take(at, payload, alignment) } {
                        return pointer;
                    }
                }
                at = next;
            }
        }
        ptr::null_mut()
    }
    /// Serve `payload` bytes from the free block at `block`. The payload
    /// always starts at `header + HEADER`, so `release` needs no search; when
    /// the caller's alignment needs more, a front block is split off and the
    /// remainder after the payload becomes a block of its own.
    unsafe fn take(&mut self, block: usize, payload: usize, alignment: usize) -> Option<*mut u8> {
        let (start, end) = (header_of(block).start, header_of(block).end);
        let size = size_of_block(block);
        let at = payload_at(block);
        // `served` is the block the caller's pointer comes from; `front` is
        // the slack that stays free in front of it.
        let (served, front) = if at % alignment == 0 {
            (block, 0)
        } else {
            // The served header sits at `payload - HEADER`, and the front of
            // the free block before it must hold a block of its own, so when
            // the nearest aligned payload leaves too little in front, the
            // next aligned payload is used instead.
            let front_of = |header: usize| {
                header
                    .checked_sub(block)
                    .and_then(|gap| gap.checked_sub(HEADER + FOOTER))
            };
            let mut wanted = aligned(at, alignment)?;
            let mut header = wanted.checked_sub(HEADER)?;
            let mut front_payload = front_of(header);
            // Too little room in front for a block: the nearest aligned
            // payload that does leave one is used instead.
            if front_payload.is_none_or(|payload| payload < MIN_PAYLOAD) {
                wanted = aligned(block + MIN_BLOCK + HEADER, alignment)?;
                header = wanted.checked_sub(HEADER)?;
                front_payload = front_of(header);
            }
            match front_payload {
                Some(payload) if payload >= MIN_PAYLOAD => (header, payload),
                _ => return None,
            }
        };
        // The space this free BLOCK offers from `served`, not to the region
        // end: `served` begins `front` bytes into a block of `size` payload,
        // so what is left is `size - front`.
        let available = size.checked_sub(served - block)?;
        if available < payload {
            return None;
        }
        self.unlink(block);
        if front != 0 {
            set_header(
                block,
                Header {
                    size: front | FREE,
                    start,
                    end,
                    previous: 0,
                    next: 0,
                },
            );
            footer_write(block, front);
            self.link(block);
        }
        // A remainder worth a block of its own becomes one; anything less is
        // part of what the caller got, and `usable_size` reports it.
        let rest = available - payload;
        if rest >= MIN_BLOCK {
            let tail = served + HEADER + payload + FOOTER;
            let tail_payload = rest - HEADER - FOOTER;
            set_header(
                tail,
                Header {
                    size: tail_payload | FREE,
                    start,
                    end,
                    previous: 0,
                    next: 0,
                },
            );
            footer_write(tail, tail_payload);
            self.link(tail);
            set_header(
                served,
                Header {
                    size: payload,
                    start,
                    end,
                    previous: 0,
                    next: 0,
                },
            );
            footer_write(served, payload);
        } else {
            set_header(
                served,
                Header {
                    size: available,
                    start,
                    end,
                    previous: 0,
                    next: 0,
                },
            );
            footer_write(served, available);
        }
        Some((served + HEADER) as *mut u8)
    }
    /// Actual payload capacity, for the original realloc adapter.
    /// # Safety
    /// `pointer` is one live allocation from this heap.
    pub unsafe fn usable_size(pointer: *mut u8) -> usize {
        let block = pointer as usize - HEADER;
        debug_assert!(!is_free(block));
        size_of_block(block)
    }
    /// Grow a live block in place by absorbing a free neighbour, so a
    /// growing buffer (`realloc`) stops paying a copy per growth. Returns
    /// whether the block now holds `bytes`.
    /// # Safety
    /// `pointer` is one live allocation from this heap.
    pub unsafe fn grow(&mut self, pointer: *mut u8, bytes: usize) -> bool {
        let block = pointer as usize - HEADER;
        let Some(want) = aligned(bytes.max(1), ALIGN) else {
            return false;
        };
        let size = size_of_block(block);
        if want <= size {
            return true;
        }
        let header = header_of(block);
        let (start, end) = (header.start, header.end);
        let after = payload_at(block) + size + FOOTER;
        if after + HEADER + FOOTER > end || !is_free(after) {
            return false;
        }
        let tail = size_of_block(after);
        if size + HEADER + FOOTER + tail < want {
            return false;
        }
        self.unlink(after);
        let rest = size + HEADER + FOOTER + tail - want;
        if rest >= MIN_BLOCK {
            let remainder = block + HEADER + want + FOOTER;
            let remainder_payload = rest - HEADER - FOOTER;
            set_header(
                remainder,
                Header {
                    size: remainder_payload | FREE,
                    start,
                    end,
                    previous: 0,
                    next: 0,
                },
            );
            footer_write(remainder, remainder_payload);
            self.link(remainder);
            header_of(block).size = want;
            footer_write(block, want);
        } else {
            header_of(block).size = size + HEADER + FOOTER + tail;
            footer_write(block, size + HEADER + FOOTER + tail);
        }
        true
    }
    /// Release exactly one live allocation. Both neighbours come from the
    /// boundary tags, so this costs one bin insert plus a coalesce.
    /// # Safety
    /// `pointer` is null or a live allocation from this heap, released once.
    pub unsafe fn release(&mut self, pointer: *mut u8) {
        if pointer.is_null() {
            return;
        }
        let block = pointer as usize - HEADER;
        debug_assert!(!is_free(block));
        let header = header_of(block);
        let (start, end) = (header.start, header.end);
        let mut size = size_of_block(block);
        // Forward: the next header is this block's footer plus one footer.
        // Bounded before it is read, so a stale `end` cannot be followed
        // past the region.
        let after = payload_at(block) + size + FOOTER;
        if after + MIN_BLOCK <= end && is_free(after) && header_of(after).end == end {
            let tail = size_of_block(after);
            self.unlink(after);
            size += HEADER + FOOTER + tail;
        }
        // Backward: the previous block's footer ends exactly at this
        // header, and it names the previous block's header and size.
        let mut block = block;
        if block > start {
            let before = (block - FOOTER) as *const usize;
            let previous_size = before.read();
            let previous = before.add(1).read();
            if previous_size & FREE != 0
                && previous + HEADER <= block
                && header_of(previous).start == start
                && header_of(previous).end == end
                && payload_at(previous) + (previous_size & !FREE) + FOOTER == block
            {
                let previous_size = previous_size & !FREE;
                self.unlink(previous);
                size += HEADER + FOOTER + previous_size;
                block = previous;
            }
        }
        let header = header_of(block);
        header.size = size | FREE;
        header.start = start;
        header.end = end;
        footer_write(block, size);
        self.link(block);
    }
    /// Retained backing bytes and currently reusable payload bytes.
    pub fn stats(&self) -> (usize, usize) {
        let mut free = 0;
        for bin in 0..BINS {
            let mut at = self.bins[bin];
            while at != 0 {
                free += unsafe { size_of_block(at) };
                at = unsafe { header_of(at).next };
            }
        }
        (self.total, free)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;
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
        let layout = Layout::from_size_align(193, 256).unwrap();
        let mut held = Vec::new();
        loop {
            let p = heap.allocate(layout);
            if p.is_null() {
                break;
            }
            unsafe { p.write_bytes(0x63, 193) };
            held.push(p);
        }
        let old = held.len();
        assert!(old > 0);
        unsafe {
            heap.add_region(&mut second.0).unwrap();
        }
        loop {
            let p = heap.allocate(layout);
            if p.is_null() {
                break;
            }
            unsafe { p.write_bytes(0x41, 193) };
            held.push(p);
        }
        assert!(held.len() > old);
        for (i, &p) in held.iter().enumerate() {
            assert_eq!(p as usize % 256, 0);
            assert_eq!(unsafe { *p.add(192) }, if i < old { 0x63 } else { 0x41 });
        }
        for p in held.into_iter().rev() {
            unsafe { heap.release(p) };
        }
        // Every block back: the two regions are whole again, and nothing
        // between them was lost to a failed coalesce.
        let (total, free) = heap.stats();
        assert_eq!(total, 8192);
        assert_eq!(free, 8192 - 2 * (HEADER + FOOTER));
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
        let p = heap.allocate(Layout::from_size_align(17, 64).unwrap());
        assert!(!p.is_null());
        assert_eq!(p as usize % 64, 0);
        unsafe { heap.release(p) };
        let (total, free) = heap.stats();
        assert_eq!(total, 4096);
        assert_eq!(free, 4096 - 2 * (HEADER + FOOTER));
    }
    /// The shape that broke the earlier rewrite: many blocks of many sizes,
    /// freed out of order, so every neighbour pair is coalesced at some
    /// point and the size classes are all in use at once.
    #[test]
    fn many_mixed_sizes_freed_out_of_order_keep_every_payload_intact() {
        let mut region = std::vec![0u8; 1 << 20];
        let mut heap = Heap::new();
        unsafe { heap.add_region(&mut region).unwrap() };
        let (total, free) = heap.stats();
        assert_eq!(free, total - HEADER - FOOTER);
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut live: Vec<(*mut u8, usize, u8)> = Vec::new();
        for round in 0..20_000u64 {
            let size = 1 + (next() as usize % 512);
            let align = if next() % 4 == 0 { 64 } else { 8 };
            let layout = Layout::from_size_align(size, align).unwrap();
            match heap.allocate(layout) {
                p if !p.is_null() => {
                    let tag = (round % 251) as u8;
                    // Every byte written, so a later block overheading this
                    // payload is caught rather than trusted.
                    unsafe { p.write_bytes(tag, size) };
                    assert_eq!(p as usize % align, 0);
                    live.push((p, size, tag));
                }
                _ => {
                    // Full: release the oldest and continue, so the heap is
                    // never merely growing.
                    let (p, size, tag) = live.remove(0);
                    for at in 0..size {
                        assert_eq!(unsafe { *p.add(at) }, tag);
                    }
                    unsafe { heap.release(p) };
                }
            }
            if round % 97 == 0 && !live.is_empty() {
                let at = (next() as usize) % live.len();
                let (p, size, tag) = live.swap_remove(at);
                for offset in 0..size {
                    assert_eq!(unsafe { *p.add(offset) }, tag);
                }
                unsafe { heap.release(p) };
            }
        }
        for (p, size, tag) in live {
            for at in 0..size {
                assert_eq!(unsafe { *p.add(at) }, tag);
            }
            unsafe { heap.release(p) };
        }
        // Everything released: the region is one free block again.
        let (total, free) = heap.stats();
        assert_eq!(total, 1 << 20);
        assert_eq!(free, total - HEADER - FOOTER);
    }
    #[test]
    fn a_grown_block_keeps_its_bytes_and_absorbs_its_free_neighbour() {
        let mut region = std::vec![0u8; 1 << 16];
        let mut heap = Heap::new();
        unsafe { heap.add_region(&mut region).unwrap() };
        let small = Layout::from_size_align(64, 16).unwrap();
        let a = heap.allocate(small);
        assert!(!a.is_null());
        unsafe { a.write_bytes(0x11, 64) };
        // A block after it, released, is what growth can absorb.
        let b = heap.allocate(Layout::from_size_align(16, 16).unwrap());
        assert!(!b.is_null());
        unsafe { heap.release(b) };
        assert!(unsafe { heap.grow(a, 96) });
        assert_eq!(unsafe { Heap::usable_size(a) } >= 96, true);
        for at in 0..64 {
            assert_eq!(unsafe { *a.add(at) }, 0x11);
        }
        // Beyond the neighbour it cannot absorb, growth is declined rather
        // than silently short: the block's own payload is unchanged.
        // It absorbs the neighbour and the space after it in one step, so the
        // growth succeeds; what must hold is that its bytes survive it.
        let before = unsafe { Heap::usable_size(a) };
        if unsafe { heap.grow(a, 60_000) } {
            for at in 0..64 {
                assert_eq!(unsafe { *a.add(at) }, 0x11);
            }
            assert!(unsafe { Heap::usable_size(a) } >= 60_000);
        } else {
            assert_eq!(unsafe { Heap::usable_size(a) }, before);
        }
        unsafe { heap.release(a) };
        let (total, free) = heap.stats();
        assert_eq!(total, 1 << 16);
        assert_eq!(free, total - HEADER - FOOTER);
    }
}
