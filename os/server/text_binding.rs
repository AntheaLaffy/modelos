// SPDX-License-Identifier: MIT
//! The text component, as the serving stage's token producer: the binding.
//!
//! `server/text` is the crate that carries the tokenizer and the SSE encoders,
//! built over `std` as a staticlib and merged into the role's runtime object.
//! Its entries are `mos_text_*`, so this module is the whole of the binding -
//! one call per method, and a result code turned into the crate's `Error`.
//!
//! It is the server's own: `stage::drain` is the only code that frames from
//! it, and the boot reserves its heap and binds the Image's tokenizer before
//! the first pass.
//!
//! `http_event` is the stage `serve::drain` frames from: it takes a token and
//! hands back the frame the peer receives, already `data: {...}\n\n`.

use crate::{Error, Result};

unsafe extern "C" {
    /// Bind one Image's tokenizer part to `binding`, with `slots` decoder slots.
    fn mos_text_init(
        json: *const u8,
        bytes: usize,
        slots: usize,
        binding: usize,
    ) -> i32;
    /// The encoder's wire for a whole body, written into `output`.
    fn mos_text_http_prepare(
        body: *const u8,
        bytes: usize,
        output: *mut u8,
        capacity: usize,
        binding: usize,
    ) -> i32;
    /// Adopt a prepared wire, giving each row its decoder slot; the slot is
    /// written back into the row's first word, one based.
    fn mos_text_http_adopt(wire: *mut u8, bytes: usize, binding: usize) -> i32;
    /// One decoder slot's next frame: `op` 16 is a token, 17 the terminator
    /// with `value` 0 for length and 1 for an abort.
    fn mos_text_http_event(
        id: u32,
        op: u32,
        sequence: u32,
        value: u32,
        output: *mut u8,
        capacity: usize,
    ) -> i32;
    /// Grow decoder credit with the same serving table, preserving live IDs.
    fn mos_text_http_reserve(slots: usize) -> i32;
    /// Slots a request can still be given.
    #[link_name = "mos_text_http_available"]
    pub safe fn available() -> usize;
    /// Release the decoder `id` names, so the slot serves a later request.
    #[link_name = "mos_text_http_drop"]
    pub safe fn drop(id: u32);
}

/// The frame a token is written as, into `out`.
pub fn event(id: u32, op: u32, sequence: u32, value: u32, out: &mut [u8]) -> Result<Option<usize>> {
    // Safety: `out` is the caller's writable slice and `capacity` is its
    // length, which is the contract the entry states.
    let bytes =
        unsafe { mos_text_http_event(id, op, sequence, value, out.as_mut_ptr(), out.len()) };
    if bytes >= 0 {
        return Ok(Some(bytes as usize));
    }
    match bytes {
        // No slot for this id: the request already finished.
        -7 => Ok(None),
        other => Err(status_of(other)),
    }
}

/// Bind one Image's tokenizer part.
/// Called once, at `text_owner`.
pub fn init(part: &[u8], slots: usize, binding: usize) -> Result<()> {
    // The component retains its own copy of the Image tokenizer bytes.
    #[cfg(all(target_os = "none", not(test)))]
    unsafe {
        crate::platform::tls::initialize()?;
    }
    let started = unsafe { crate::platform::envelope::role_now_ns() };
    let before = heap::counts();
    let status = unsafe { mos_text_init(part.as_ptr(), part.len(), slots, binding) };
    let (allocations, releases) = heap::counts();
    let (retained, free) = heap::stats();
    let elapsed = unsafe { crate::platform::envelope::role_now_ns() }.saturating_sub(started);
    crate::log::print_fields(b"ROLE_TEXT_INIT", &[
        (b" elapsed_ns=", elapsed), (b" bytes=", part.len() as u64),
        (b" allocations=", allocations.wrapping_sub(before.0)),
        (b" releases=", releases.wrapping_sub(before.1)),
        (b" heap_retained=", retained as u64), (b" heap_free=", free as u64),
    ]);
    if status == 0 {
        Ok(())
    } else {
        Err(status_of(status))
    }
}

/// A body's wire, prepared for this tokenizer and adopted with a decoder slot per row.
pub fn open(body: &[u8], wire: &mut [u32], binding: usize) -> Result<u32> {
    // Detailed input/serial attribution belongs to the existing opt-in trace.
    // Ordinary serving keeps its original completion and failure records.
    #[cfg(all(feature = "kernel", target_os = "none", feature = "trace"))]
    let started = crate::platform::envelope::now_ns();
    let mut bytes = wire.len() * 4;
    // Safety: `body` is readable for its length and `wire` is writable for
    // `bytes`, which is what both entries state.
    let prepared = unsafe {
        mos_text_http_prepare(
            body.as_ptr(),
            body.len(),
            wire.as_mut_ptr().cast(),
            bytes,
            binding,
        )
    };
    #[cfg(all(feature = "kernel", target_os = "none", feature = "trace"))]
    let prepared_at = crate::platform::envelope::now_ns();
    if prepared < 0 {
        return Err(status_of(prepared));
    }
    bytes = prepared as usize;
    // Safety: as above; the prepared length is what the component wrote.
    let adopted = unsafe { mos_text_http_adopt(wire.as_mut_ptr().cast(), bytes, binding) };
    if adopted < 0 {
        return Err(status_of(adopted));
    }
    // Adoption places the first decoder ID after the four-word header.
    #[cfg(all(feature = "kernel", target_os = "none", feature = "trace"))]
    {
        let ready = crate::platform::envelope::now_ns();
        use crate::log::{fields, ring, NOTE_LINE};
        let (serial_flushes, serial_ns) = ring::flush_cost();
        let (serial_polls, serial_poll_ns) = ring::poll_cost();
        let mut line = [0u8; NOTE_LINE];
        let at = fields(&mut line, b"ROLE_TEXT_INPUT prepared", &[
            (b" binding=" as &[u8], binding as u64),
            (b" body_bytes=", body.len() as u64),
            (b" wire_bytes=", bytes as u64),
            (b" prepare_ns=", prepared_at.saturating_sub(started)),
            (b" adopt_ns=", ready.saturating_sub(prepared_at)),
            (b" ready_ns=", ready),
            (b" serial_ns=", serial_ns),
            (b" serial_flushes=", serial_flushes),
            (
                b" serial_batch=",
                crate::log::serial_batch_capacity() as u64,
            ),
            (b" serial_polls=", serial_polls),
            (b" serial_poll_ns=", serial_poll_ns),
        ]);
        // One input record waits with the native round records for the normal
        // transport retirement flush; no serial I/O is added to preparation.
        ring::record(&line[..at]);
    }
    Ok(wire[4])
}

/// Reserve the serving owner's decoder slots in its existing charged heap.
/// This does not parse a tokenizer, adopt a wire, or change a live stream.
pub fn reserve(slots: usize) -> Result<()> {
    let status = unsafe { mos_text_http_reserve(slots) };
    if status == 0 {
        Ok(())
    } else {
        Err(status_of(status))
    }
}

/// A component result code, as the crate's failure class.
fn status_of(code: i32) -> Error {
    match -code {
        5 | 11 => Error::Capacity,
        6 => Error::State,
        _ => Error::Invalid,
    }
}
/// The heap the `std` crate allocates from.
mod heap {
    use crate::{memory::{heap::Heap as Arena, CoherentRam, MemoryRegion}};
    use core::{
        alloc::{GlobalAlloc, Layout},
        mem::{align_of, size_of},
    };
    struct Chunk {
        next: *mut Chunk,
        _owner: MemoryRegion<CoherentRam>,
    }
    static mut ARENA: Arena = Arena::new();
    static mut CHUNKS: *mut Chunk = core::ptr::null_mut();
    static mut NEXT_BYTES: usize = 0;
    /// Allocations and release calls since entry.
    static mut ALLOCATIONS: u64 = 0;
    static mut RELEASES: u64 = 0;
    /// The last refused (size, alignment) and how many times in a row.
    static mut REFUSED: (usize, usize) = (0, 0);
    static mut REFUSALS: u64 = 0;
    fn header() -> usize {
        (size_of::<Chunk>() + 15) & !15
    }
    // Serialized serving owner only. No allocator or registry borrow survives
    // this call into the original allocation table; no std allocation occurs.
    unsafe fn grow(layout: Layout) -> crate::Result<()> {
        let minimum = Arena::region_bytes(layout)
            .and_then(|n| n.checked_add(header()))
            .ok_or(crate::Error::Capacity)?;
        let preferred = NEXT_BYTES.max(minimum).max(4096);
        let alignment = layout.align().max(4096).max(align_of::<Chunk>());
        let held = match MemoryRegion::allocate(0, preferred as u64, alignment as u64) {
            Ok(held) => held,
            Err(_) if preferred > minimum => {
                MemoryRegion::allocate(0, minimum as u64, alignment as u64)
                    .map_err(|_| crate::Error::Capacity)?
            }
            Err(_) => return Err(crate::Error::Capacity),
        };
        let base = held.pointer();
        let bytes = held.physical().bytes as usize;
        let chunk = base.cast::<Chunk>();
        chunk.write(Chunk {
            next: CHUNKS,
            _owner: held,
        });
        CHUNKS = chunk;
        // Chunk metadata lives outside the reusable payload. Distinct Objects
        // retain distinct region IDs even when their CPU aliases are adjacent.
        (&mut *core::ptr::addr_of_mut!(ARENA))
            .add_region(core::slice::from_raw_parts_mut(
                base.add(header()),
                bytes - header(),
            ))
            .map_err(|_| crate::Error::Invalid)?;
        NEXT_BYTES = bytes
            .checked_mul(2)
            .filter(|n| *n <= isize::MAX as usize)
            .unwrap_or(bytes);
        Ok(())
    }
    pub(super) fn reserve(input_bytes: usize) -> crate::Result<()> {
        unsafe {
            if CHUNKS.is_null() {
                NEXT_BYTES = input_bytes;
                grow(Layout::from_size_align(1, 16).unwrap())?;
            }
        }
        Ok(())
    }
    pub(super) fn counts() -> (u64, u64) {
        unsafe { (ALLOCATIONS, RELEASES) }
    }
    pub(super) fn allocate(layout: Layout) -> *mut u8 {
        unsafe {
            ALLOCATIONS += 1;
            let first = (&mut *core::ptr::addr_of_mut!(ARENA)).allocate(layout);
            if !first.is_null() {
                return first;
            }
            if grow(layout).is_err() {
                // The same refusal repeats while nothing frees: its first line prints, then one
                // each time its count reaches a power of two.
                let key = (layout.size(), layout.align());
                let last = REFUSED;
                if last != key {
                    REFUSED = key;
                    REFUSALS = 0;
                }
                REFUSALS += 1;
                let refusals = REFUSALS;
                if !refusals.is_power_of_two() {
                    return core::ptr::null_mut();
                }
                let (retained, free) = stats();
                crate::log::print_fields(b"ROLE_TEXT_MEMORY_REFUSED", &[
                    (b" bytes=", layout.size() as u64), (b" alignment=", layout.align() as u64),
                    (b" retained_object_bytes=", retained as u64), (b" free_payload_bytes=", free as u64),
                    (b" original_ram_free=", crate::platform::objects::free_bytes()), (b" refusals=", refusals),
                ]);
                return core::ptr::null_mut();
            }
            (&mut *core::ptr::addr_of_mut!(ARENA)).allocate(layout)
        }
    }
    pub(super) fn stats() -> (usize, usize) {
        unsafe {
            let mut bytes = 0;
            let mut at = CHUNKS;
            while !at.is_null() {
                bytes += (*at)._owner.physical().bytes as usize;
                at = (*at).next;
            }
            (bytes, (&*core::ptr::addr_of!(ARENA)).stats().1)
        }
    }
    pub(super) fn release(pointer: *mut u8) {
        unsafe {
            RELEASES += 1;
            (&mut *core::ptr::addr_of_mut!(ARENA)).release(pointer);
        }
    }
    pub(super) unsafe fn usable_size(pointer: *mut u8) -> usize {
        Arena::usable_size(pointer)
    }
    pub(super) unsafe fn grow_in_place(pointer: *mut u8, bytes: usize) -> bool {
        (&mut *core::ptr::addr_of_mut!(ARENA)).grow(pointer, bytes)
    }
    pub(super) struct Heap;
    // Safety: the same serialized owner and retained Object/pin lifetime as
    // the original allocator. AP numerical kernels do not call this std heap.
    unsafe impl GlobalAlloc for Heap {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            allocate(layout)
        }
        unsafe fn dealloc(&self, pointer: *mut u8, _layout: Layout) {
            release(pointer)
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let p = allocate(layout);
            if !p.is_null() {
                p.write_bytes(0, layout.size());
            }
            p
        }
    }
}

// Safety: the heap is the role's only allocator, and `reserve` gives it its backing before
// anything allocates.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
#[global_allocator]
static HEAP: heap::Heap = heap::Heap;
/// A kernel-feature test build is a `no_std` crate in a host test harness, so it needs one of
/// the two;
#[cfg(test)]
extern crate std;
#[cfg(test)]
#[global_allocator]
static HOST: std::alloc::System = std::alloc::System;

#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
mod libc {
    use super::heap;
    /// `malloc`: bytes aligned for any type.
    ///
    /// # Safety
    /// Standard `malloc`: the result is freed with `free`, and a null result is
    /// out of memory.
    #[no_mangle]
    pub unsafe extern "C" fn malloc(bytes: usize) -> *mut u8 {
        match core::alloc::Layout::from_size_align(bytes.max(1), 16) {
            Ok(layout) => heap::allocate(layout),
            Err(_) => core::ptr::null_mut(),
        }
    }

    /// `calloc`: `count` objects of `bytes`, zeroed.
    ///
    /// # Safety
    /// Standard `calloc`.
    #[no_mangle]
    pub unsafe extern "C" fn calloc(count: usize, bytes: usize) -> *mut u8 {
        let Some(total) = count.checked_mul(bytes) else {
            return core::ptr::null_mut();
        };
        let Ok(layout) = core::alloc::Layout::from_size_align(total.max(1), 16) else {
            return core::ptr::null_mut();
        };
        let pointer = heap::allocate(layout);
        if !pointer.is_null() {
            core::ptr::write_bytes(pointer, 0, total);
        }
        pointer
    }

    /// `realloc`: a new block holding the old bytes.
    ///
    /// # Safety
    /// Standard `realloc`: `pointer` is null or a live allocation. A refused new
    /// allocation leaves the old allocation and its bytes owned by the caller.
    #[no_mangle]
    pub unsafe extern "C" fn realloc(pointer: *mut u8, bytes: usize) -> *mut u8 {
        if pointer.is_null() {
            return malloc(bytes);
        }
        if bytes == 0 {
            free(pointer);
            return core::ptr::null_mut();
        }
        // Growing in place avoids the copy a growing buffer would otherwise pay
        // on every growth step, which is what a JSON parser's accumulation does.
        if heap::grow_in_place(pointer, bytes) {
            return pointer;
        }
        // The old length is in the block's header, which is what makes a copy
        // here exact rather than a guess.
        let held = heap::usable_size(pointer);
        let fresh = malloc(bytes);
        if fresh.is_null() {
            return core::ptr::null_mut();
        }
        core::ptr::copy_nonoverlapping(pointer, fresh, held.min(bytes));
        free(pointer);
        fresh
    }

    /// `free`.
    ///
    /// # Safety
    /// `pointer` is null or a live block from `malloc`/`calloc`/`realloc`.
    #[no_mangle]
    pub unsafe extern "C" fn free(pointer: *mut u8) {
        heap::release(pointer)
    }

    /// `posix_memalign`: `bytes` at `alignment`.
    ///
    /// # Safety
    /// Standard `posix_memalign`: `out` is writable, and the result is freed with
    /// `free`.
    #[no_mangle]
    pub unsafe extern "C" fn posix_memalign(out: *mut *mut u8, alignment: usize, bytes: usize) -> i32 {
        if !alignment.is_power_of_two() || alignment % core::mem::size_of::<*mut u8>() != 0 {
            return 22;
        }
        let Ok(layout) = core::alloc::Layout::from_size_align(bytes.max(1), alignment) else {
            return 12;
        };
        let pointer = heap::allocate(layout);
        if pointer.is_null() {
            return 12;
        }
        *out = pointer;
        0
    }

}

/// What one tokenizer load needs of the heap before any request arrives.
const TOKENIZER_PEAK_BYTES: usize = 160 << 20;

/// Admit the first original RAM extent from the selected tokenizer's logical input bytes.
pub fn reserve_heap(input_bytes: usize) -> crate::Result<()> {
    heap::reserve(input_bytes.max(TOKENIZER_PEAK_BYTES))
}

/// Actual retained original RAM Object bytes and currently reusable heap
/// payload, for the normal activation receipt. This grants no release/fence.
pub fn memory_stats() -> (usize, usize) {
    heap::stats()
}

#[cfg(test)]
mod tests {
    #[test]
    fn decoder_credit_refusal_remains_retryable_capacity() {
        assert_eq!(super::status_of(-11), crate::Error::Capacity);
        assert_eq!(super::status_of(-5), crate::Error::Capacity);
        assert_eq!(super::status_of(-6), crate::Error::State);
        assert_eq!(super::status_of(-7), crate::Error::Invalid);
    }
}
