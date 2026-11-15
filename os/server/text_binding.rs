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

extern "C" {
    /// Bind one Image's tokenizer part to `binding`, with `slots` decoder
    /// slots.
    fn mos_text_init(
        json: *const u8,
        bytes: usize,
        slots: usize,
        binding: usize,
        name: *const u8,
        name_bytes: usize,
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
    fn mos_text_http_event(id: u32, op: u32, value: u32, output: *mut u8, capacity: usize) -> i32;
    /// Slots a request can still be given.
    fn mos_text_http_available() -> usize;
    /// Release the decoder `id` names, so the slot serves a later request.
    fn mos_text_http_drop(id: u32);
}

/// The frame a token is written as, into `out`.
///
/// `Ok(None)` when the component has nothing to say about the token, which
/// happens only if the slot was released under the event.
pub fn event(id: u32, op: u32, value: u32, out: &mut [u8]) -> Result<Option<usize>> {
    // Safety: `out` is the caller's writable slice and `capacity` is its
    // length, which is the contract the entry states.
    let bytes = unsafe { mos_text_http_event(id, op, value, out.as_mut_ptr(), out.len()) };
    if bytes >= 0 {
        return Ok(Some(bytes as usize));
    }
    match bytes {
        // No slot for this id: the request already finished.
        -7 => Ok(None),
        other => Err(status_of(other)),
    }
}

/// Bind one Image's tokenizer part, and the name a request may ask for.
/// Called once, at `text_owner`.
pub fn init(part: &[u8], slots: usize, binding: usize, name: &[u8]) -> Result<()> {
    // Safety: `part` and `name` are the Image's live mapped bytes, which
    // outlive the call because the component copies what it needs.
    // The Linux-target std component needs a Variant II TCB, not the linker
    // template as FS. Memory is already initialized by this admission point.
    #[cfg(all(target_os="none",not(test)))]
    unsafe {crate::platform::tls::initialize()?;}
    let status = unsafe {
        mos_text_init(part.as_ptr(), part.len(), slots, binding, name.as_ptr(), name.len())
    };
    if status == 0 {
        Ok(())
    } else {
        Err(status_of(status))
    }
}

/// A body's wire, prepared for this tokenizer and adopted with a decoder slot
/// per row. Returns the first row's slot, one based.
///
/// The wire is the component's own `#[repr(C)]` word stream: a prepared row
/// carries the prompt's tokens and budget, and adoption writes the decoder
/// slot into its first word. `wire` must be word-aligned, which is why it is
/// a `&mut [u32]`.
pub fn open(body: &[u8], wire: &mut [u32], binding: usize) -> Result<u32> {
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
    if prepared < 0 {
        return Err(status_of(prepared));
    }
    bytes = prepared as usize;
    // Safety: as above; the prepared length is what the component wrote.
    let adopted = unsafe { mos_text_http_adopt(wire.as_mut_ptr().cast(), bytes, binding) };
    if adopted < 0 {
        return Err(status_of(adopted));
    }
    // The first row's slot is at word 4: the header is four words, and each
    // row begins with the slot adoption wrote.
    if bytes < 20 {
        return Err(Error::Invalid);
    }
    Ok(wire[4])
}

/// Slots still available for a new request.
pub fn available() -> usize {
    // Safety: no arguments; the component only reads its own table.
    unsafe { mos_text_http_available() }
}

/// Release a request's decoder slot.
pub fn drop(id: u32) {
    // Safety: as above.
    unsafe { mos_text_http_drop(id) }
}

/// A component result code, as the crate's failure class.
///
/// The component numbers its own failures: -5 is a frame that did not fit,
/// -6 a state it refuses and -7 an id with no slot (which `event` reports as
/// `Ok(None)`). The numbers are the component's, checked here rather than
/// passed through, so the serving stage reads one error type.
fn status_of(code: i32) -> Error {
    match -code {
        5 => Error::Capacity,
        6 => Error::State,
        _ => Error::Invalid,
    }
}
/// The heap the `std` crate allocates from.
///
/// `os/server/text` is built over `std`, so it calls `malloc`, `free` and
/// `posix_memalign`; the role is freestanding and the old C runtime owned its
/// memory itself, so these three names had no definition at all and the link
/// failed. The pool behind them is one object from the same `ObjectMemory`
/// every other role allocation comes from, taken once at `text_owner` and
/// carved by a first-fit list with coalescing on free.
///
/// Single owner core, like every other static here: the owner loop and the
/// text component are called from it and from nowhere else, so the list needs
/// no lock. That is the rule `os/platform/objects.rs` states for its table.
mod heap {
    use core::alloc::{GlobalAlloc, Layout};
    use core::sync::atomic::{AtomicUsize, Ordering};

    /// A free block's header: its size, and the next free block.
    /// Every block, free or not, starts with its own size, so a free can walk
    /// back from the block it was given.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct Head {
        pub(super) bytes: usize,
        /// `0` when the block is live, otherwise the next free block's offset.
        next_free: usize,
    }

    const HEAD: usize = core::mem::size_of::<Head>();
    const ALIGN: usize = 16;
    /// The heap's base and its length; 0 until the first allocation sizes it.
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static BYTES: AtomicUsize = AtomicUsize::new(0);
    /// Offset of the first free block, or 0 when the heap is empty.
    static FIRST: AtomicUsize = AtomicUsize::new(0);
    /// Original backing and pin, retained while any heap allocation exists.
    static mut STORAGE: Option<crate::platform::objects::RamBuffer> = None;

    /// Take the heap's backing from the role's pool, once.
    ///
    /// `bytes` is asked for at the granularity the pool rounds to, and what it
    /// gives is what the heap uses: the pool is the authority on both, so the
    /// heap never assumes an address or a length.
    pub(super) fn reserve(bytes: u64) -> crate::Result<()> {
        if BYTES.load(Ordering::Acquire) != 0 {
            return Ok(());
        }
        let length = usize::try_from(bytes).map_err(|_| crate::Error::Capacity)?;
        if length <= HEAD || length > isize::MAX as usize {
            return Err(crate::Error::Capacity);
        }
        // One owner, before allocation. CPU accesses use this original pin's
        // direct-map pointer; a physical DMA address is never a CPU pointer.
        let held = unsafe { crate::platform::objects::RamBuffer::allocate(0, bytes, 4096) }
            .map_err(|_| crate::Error::Capacity)?;
        let base = held.pointer();
        unsafe {
            *core::ptr::addr_of_mut!(STORAGE) = Some(held);
        }
        // Offset zero is the list's empty sentinel, so its first header must
        // live at HEAD as well. Reserving a sentinel header keeps every live
        // and free block representable by the same offsets.
        unsafe { initialize(base, length) }
    }

    /// Install the retained backing before any allocation or free can run.
    /// The caller keeps this exclusive, aligned region alive through all uses.
    unsafe fn initialize(base: *mut u8, length: usize) -> crate::Result<()> {
        if base.is_null() || (base as usize) % ALIGN != 0 || length < 2 * HEAD + ALIGN {
            return Err(crate::Error::Invalid);
        }
        base.add(HEAD).cast::<Head>().write(Head {
            bytes: length - 2 * HEAD,
            next_free: 0,
        });
        BASE.store(base as usize, Ordering::Release);
        BYTES.store(length, Ordering::Release);
        FIRST.store(HEAD, Ordering::Release);
        Ok(())
    }

    /// Round a request up so every block is aligned and large enough for the
    /// header of the block a later free would make of its tail.
    fn rounded(layout: Layout) -> Option<usize> {
        let align = layout.align().max(ALIGN);
        let bytes = layout.size().max(1);
        let head = bytes.checked_add(HEAD)?.checked_add(align - 1)?;
        Some(head / align * align)
    }

    /// Allocate `want` bytes aligned to `align`, or null.
    ///
    /// First fit, splitting the block and keeping the tail free. A block whose
    /// tail is too small to hold a header is handed over whole, so the list
    /// never holds a block nothing can use.
    pub(super) fn allocate(layout: Layout) -> *mut u8 {
        let base = BASE.load(Ordering::Acquire);
        if base == 0 {
            return core::ptr::null_mut();
        }
        let Some(want) = rounded(layout) else {
            return core::ptr::null_mut();
        };
        let head = core::mem::size_of::<Head>();
        let mut previous = 0usize;
        let mut at = FIRST.load(Ordering::Acquire);
        while at != 0 {
            // Safety: `at` is a free block the list names.
            let free = unsafe { &mut *((base + at) as *mut Head) };
            let usable = free.bytes;
            let needed = want - head;
            if usable >= needed {
                let rest = usable - needed;
                // A tail that cannot hold a header and one aligned byte stays
                // part of this block.
                let split = rest >= head + ALIGN;
                let next_free = free.next_free;
                if split {
                    let tail = at + want;
                    // Safety: the tail lies inside this free block.
                    unsafe {
                        ((base + tail) as *mut Head).write(Head {
                            bytes: rest - head,
                            next_free,
                        });
                    }
                    free.bytes = needed;
                    free.next_free = 0;
                    if previous == 0 {
                        FIRST.store(tail, Ordering::Release);
                    } else {
                        // Safety: `previous` is a free block the list names.
                        unsafe { (*((base + previous) as *mut Head)).next_free = tail };
                    }
                } else if previous == 0 {
                    FIRST.store(next_free, Ordering::Release);
                } else {
                    // Safety: as above.
                    unsafe { (*((base + previous) as *mut Head)).next_free = next_free };
                }
                return (base + at + head) as *mut u8;
            }
            previous = at;
            at = free.next_free;
        }
        core::ptr::null_mut()
    }

    /// Return a block, coalescing it with the free neighbours on both sides.
    ///
    /// The list is kept in address order, so coalescing is one pass over it:
    /// a block joins the free block before it and absorbs the one after.
    pub(super) fn release(pointer: *mut u8) {
        let base = BASE.load(Ordering::Acquire);
        if base == 0 || pointer.is_null() {
            return;
        }
        let head = core::mem::size_of::<Head>();
        let at = pointer as usize - base - head;
        let length = BYTES.load(Ordering::Acquire);
        if at >= length {
            return;
        }
        // Safety: `at` is the block this call's caller was given.
        let block = unsafe { &mut *((base + at) as *mut Head) };
        if block.next_free != 0 {
            // Already free: a double free is ignored rather than corrupting.
            return;
        }
        let freed = block.bytes;
        let mut previous = 0usize;
        let mut next = FIRST.load(Ordering::Acquire);
        while next != 0 && next < at {
            previous = next;
            // Safety: `next` is a free block the list names.
            next = unsafe { (*((base + next) as *mut Head)).next_free };
        }
        let mut start = at;
        let mut size = freed;
        // Join the block after, when it starts where this one ends.
        if next == at + head + freed {
            // Safety: as above.
            let after = unsafe { &mut *((base + next) as *mut Head) };
            size += head + after.bytes;
            next = after.next_free;
        }
        // Join the block before, when it ends where this one starts.
        let mut before_free = 0;
        if previous != 0 {
            // Safety: as above.
            let before = unsafe { &mut *((base + previous) as *mut Head) };
            if previous + head + before.bytes == at {
                before.bytes += head + size;
                before.next_free = next;
                start = previous;
                size = before.bytes;
                before_free = previous;
            }
        }
        if before_free == 0 {
            // Safety: `start` is inside the heap and holds this block.
            unsafe {
                ((base + start) as *mut Head).write(Head {
                    bytes: size,
                    next_free: next,
                });
            }
            if previous == 0 {
                FIRST.store(start, Ordering::Release);
            } else {
                // Safety: `previous` is a free block the list names.
                unsafe { (*((base + previous) as *mut Head)).next_free = start };
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn first_allocation_split_and_coalesced_reuse_stay_in_retained_backing() {
            #[repr(align(16))]
            struct Backing([u8; 4096]);
            let mut backing = Backing([0; 4096]);
            unsafe { initialize(backing.0.as_mut_ptr(), backing.0.len()).unwrap(); }
            let before = stats();
            let first = allocate(Layout::from_size_align(80,16).unwrap());
            let second = allocate(Layout::from_size_align(144,16).unwrap());
            assert!(!first.is_null()); assert!(!second.is_null());
            assert!(first as usize >= backing.0.as_ptr() as usize);
            assert!((second as usize)+144 <= backing.0.as_ptr() as usize+4096);
            unsafe { first.write_bytes(0x31,80);second.write_bytes(0x72,144); }
            assert_eq!(unsafe { *first.add(79) },0x31);
            release(first);release(second);
            assert_eq!(stats(),before);
            let all = allocate(Layout::from_size_align(before.1,16).unwrap());
            assert!(!all.is_null());assert_eq!(stats().1,0);
            release(all);assert_eq!(stats(),before);
            // No test-owned backing can remain installed after its lifetime.
            BASE.store(0,Ordering::Release);BYTES.store(0,Ordering::Release);
            FIRST.store(0,Ordering::Release);
        }
    }

    /// The role's allocator: every `std` allocation goes through here.
    ///
    /// A null answer is the out-of-memory case the `std` crate handles.
    pub(super) struct Heap;
    // Safety: one owner core and a list only these three functions touch, as
    // `os/platform/objects.rs` states for the table they draw on.
    unsafe impl GlobalAlloc for Heap {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            allocate(layout)
        }
        unsafe fn dealloc(&self, pointer: *mut u8, _layout: Layout) {
            release(pointer)
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let pointer = allocate(layout);
            if !pointer.is_null() {
                core::ptr::write_bytes(pointer, 0, layout.size());
            }
            pointer
        }
    }

    /// The heap's own view: how many bytes it took and how many are free.
    pub(super) fn stats() -> (usize, usize) {
        let base = BASE.load(Ordering::Acquire);
        let mut free = 0;
        let mut at = FIRST.load(Ordering::Acquire);
        while at != 0 {
            // Safety: `at` is a free block the list names.
            let block = unsafe { &*((base + at) as *const Head) };
            free += block.bytes;
            at = block.next_free;
        }
        (BYTES.load(Ordering::Acquire), free)
    }
}

// Safety: the heap is the role's only allocator, and `reserve` gives it its
// backing before anything allocates. A host test build has the host's, which
// is already backed when the first test runs.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
#[global_allocator]
static HEAP: heap::Heap = heap::Heap;
/// A kernel-feature test build is a `no_std` crate in a host test harness, so
/// it needs one of the two; the host's is already backed, unlike the role's
/// heap, which `reserve` fills.
#[cfg(test)]
extern crate std;
#[cfg(test)]
#[global_allocator]
static HOST: std::alloc::System = std::alloc::System;

/// `malloc`: bytes aligned for any type.
///
/// # Safety
/// Standard `malloc`: the result is freed with `free`, and a null result is
/// out of memory.
/// The image's C library names: the whole test binary links libc, so under
/// `test` these would replace its `malloc` and abort before a test runs.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
#[no_mangle]
pub unsafe extern "C" fn malloc(bytes: usize) -> *mut u8 {
    heap::allocate(core::alloc::Layout::from_size_align_unchecked(
        bytes.max(1),
        16,
    ))
}

/// `calloc`: `count` objects of `bytes`, zeroed.
///
/// # Safety
/// Standard `calloc`.
/// The image's C library names: the whole test binary links libc, so under
/// `test` these would replace its `malloc` and abort before a test runs.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
#[no_mangle]
pub unsafe extern "C" fn calloc(count: usize, bytes: usize) -> *mut u8 {
    let Some(total) = count.checked_mul(bytes) else {
        return core::ptr::null_mut();
    };
    let layout = core::alloc::Layout::from_size_align_unchecked(total.max(1), 16);
    let pointer = heap::allocate(layout);
    if !pointer.is_null() {
        core::ptr::write_bytes(pointer, 0, total);
    }
    pointer
}

/// `realloc`: a new block holding the old bytes.
///
/// # Safety
/// Standard `realloc`; `old` is the old length, which the freed block's own
/// header would not give.
/// The image's C library names: the whole test binary links libc, so under
/// `test` these would replace its `malloc` and abort before a test runs.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
#[no_mangle]
pub unsafe extern "C" fn realloc(pointer: *mut u8, bytes: usize) -> *mut u8 {
    if pointer.is_null() {
        return malloc(bytes);
    }
    if bytes == 0 {
        free(pointer);
        return core::ptr::null_mut();
    }
    // The old length is in the block's header, which is what makes a copy
    // here exact rather than a guess.
    let head = core::mem::size_of::<heap::Head>();
    let held = (*(pointer.cast::<u8>().sub(head).cast::<heap::Head>())).bytes;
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
/// The image's C library names: the whole test binary links libc, so under
/// `test` these would replace its `malloc` and abort before a test runs.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
#[no_mangle]
pub unsafe extern "C" fn free(pointer: *mut u8) {
    heap::release(pointer)
}

/// `posix_memalign`: `bytes` at `alignment`.
///
/// # Safety
/// Standard `posix_memalign`: `out` is writable, and the result is freed with
/// `free`.
/// The image's C library names: the whole test binary links libc, so under
/// `test` these would replace its `malloc` and abort before a test runs.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
#[no_mangle]
pub unsafe extern "C" fn posix_memalign(out: *mut *mut u8, alignment: usize, bytes: usize) -> i32 {
    if !alignment.is_power_of_two() || alignment % core::mem::size_of::<*mut u8>() != 0 {
        return 22;
    }
    let layout = core::alloc::Layout::from_size_align_unchecked(bytes.max(1), alignment);
    let pointer = heap::allocate(layout);
    if pointer.is_null() {
        return 12;
    }
    *out = pointer;
    0
}

/// Size the heap, once, before the component's first allocation.
///
/// The pool it takes from holds the model's RAM, so the heap is one bounded
/// share of it rather than all of it: a tokenizer over a 0.6B vocabulary is a
/// few megabytes of tables, and the rest is the model's.
pub fn reserve_heap() -> crate::Result<()> {
    heap::reserve(HEAP_BYTES)
}

/// The heap's share of RAM.
pub const HEAP_BYTES: u64 = 64 << 20;
