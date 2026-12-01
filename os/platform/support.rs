// SPDX-License-Identifier: MIT
//! The libc surface a `std` staticlib assumes, for a freestanding image.
//!
//! `os/server/text` is built over `std` because the tokenizer and the SSE
//! encoders need `Vec`, `String`, `serde_json` and a `Mutex`. Rust's `std`
//! for a Linux target therefore names the C library it expects to run on:
//! threads, the unwinder, `dl*`, file descriptors, `errno`. None of those
//! exist in the role, and the link says so by name.
//!
//! Every entry here does the one thing a single-core, device-less role can do
//! for it. The rule for each is the same: the component's real work never
//! depends on it, so a call either reports the truth for this machine or
//! answers the failure the caller already handles. Allocation is the one
//! exception, and that lives in `text.rs` where the heap is.
//!
//! Threads are the interesting case. The component switches tokenizers'
//! parallelism off at `mos_text_init`, so nothing is expected to spawn; a
//! spawn that does happen runs inline on the owner core and reports success,
//! which is what one core can honour. The role has no scheduler, so a thread
//! that would have waited runs before the spawn returns.

use core::ffi::{c_char, c_int, c_long, c_ulong, c_void};
use core::ptr;


// The role has no file descriptors, filesystem, or separate mappings.
#[no_mangle] pub unsafe extern "C" fn read(_: c_int, _: *mut c_void, _: c_ulong) -> c_long { 0 }
#[no_mangle] pub unsafe extern "C" fn open(_: *const c_char, _: c_int) -> c_int { -1 }
#[no_mangle] pub unsafe extern "C" fn close(_: c_int) -> c_int { -1 }
#[no_mangle] pub unsafe extern "C" fn poll(_: *mut c_void, _: c_ulong, _: c_int) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn munmap(_: *mut c_void, _: usize) -> c_int { -1 }
#[no_mangle] pub unsafe extern "C" fn open64(_: *const c_char, _: c_int) -> c_int { -1 }
#[no_mangle] pub unsafe extern "C" fn lseek64(_: c_int, _: i64, _: c_int) -> i64 { -1 }
#[no_mangle] pub unsafe extern "C" fn fstat64(_: c_int, _: *mut c_void) -> c_int { -1 }
#[no_mangle] pub unsafe extern "C" fn stat64(_: *const c_char, _: *mut c_void) -> c_int { -1 }
#[no_mangle] pub unsafe extern "C" fn readlink(_: *const c_char, _: *mut c_char, _: usize) -> isize { -1 }

// The owner runs one thread; these operations have no work to perform.
#[no_mangle] pub unsafe extern "C" fn sched_yield() -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn pthread_attr_init(_: *mut c_void) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn pthread_attr_destroy(_: *mut c_void) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn pthread_attr_setstacksize(_: *mut c_void, _: usize) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn pthread_detach(_: c_ulong) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn pthread_key_delete(_: u32) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn pthread_setname_np(_: c_ulong, _: *const c_char) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn __cxa_thread_atexit_impl(_: *mut c_void, _: *mut c_void, _: *mut c_void) -> c_int { 0 }

// The statically linked role has no loader or unwinder.
#[no_mangle] pub unsafe extern "C" fn dlsym(_: *mut c_void, _: *const c_char) -> *mut c_void { ptr::null_mut() }
#[no_mangle] pub unsafe extern "C" fn dl_iterate_phdr(_: *mut c_void, _: *mut c_void) -> c_int { 0 }
#[no_mangle] pub unsafe extern "C" fn _Unwind_Backtrace(_: *mut c_void, _: *mut c_void) -> c_int { 5 }
#[no_mangle] pub unsafe extern "C" fn _Unwind_GetIP(_: *mut c_void) -> usize { 0 }
#[no_mangle] pub unsafe extern "C" fn _Unwind_GetLanguageSpecificData(_: *mut c_void) -> *mut c_void { ptr::null_mut() }
#[no_mangle] pub unsafe extern "C" fn _Unwind_SetIP(_: *mut c_void, _: usize) {}
#[no_mangle] pub unsafe extern "C" fn _Unwind_SetGR(_: *mut c_void, _: c_int, _: usize) {}
#[no_mangle] pub unsafe extern "C" fn _Unwind_GetGR(_: *mut c_void, _: c_int) -> usize { 0 }
#[no_mangle] pub unsafe extern "C" fn _Unwind_RaiseException(_: *mut c_void) -> c_int { 5 }
#[no_mangle] pub unsafe extern "C" fn rust_eh_personality() {}
#[no_mangle] pub unsafe extern "C" fn _Unwind_GetRegionStart(_: *mut c_void) -> usize { 0 }
#[no_mangle] pub unsafe extern "C" fn _Unwind_FindEnclosingFunction(_: *mut c_void) -> *mut c_void { ptr::null_mut() }
#[no_mangle] pub unsafe extern "C" fn _Unwind_GetDataRelBase(_: *mut c_void) -> usize { 0 }
#[no_mangle] pub unsafe extern "C" fn _Unwind_GetTextRelBase(_: *mut c_void) -> usize { 0 }
#[no_mangle] pub unsafe extern "C" fn getenv(_: *const c_char) -> *mut c_char { ptr::null_mut() }

/// `errno`: one word, because one core runs one call at a time.
static mut ERRNO: c_int = 0;

/// # Safety
/// The address is the role's single `errno` word; it stays valid forever.
#[no_mangle]
pub unsafe extern "C" fn __errno_location() -> *mut c_int {
    core::ptr::addr_of_mut!(ERRNO)
}

/// `write`: the serial line for the standard streams, nothing for the rest.
///
/// # Safety
/// `buffer` is readable for `bytes` bytes, as the caller states.
#[no_mangle]
pub unsafe extern "C" fn write(fd: c_int, buffer: *const c_void, bytes: c_ulong) -> c_long {
    // 1 and 2 are stdout and stderr, which for this image is the boot log.
    if (fd == 1 || fd == 2) && !buffer.is_null() {
        let text = buffer.cast::<u8>();
        for at in 0..bytes as usize {
            crate::platform::envelope::write_byte(*text.add(at));
        }
        return bytes as c_long;
    }
    -1
}

/// `getcwd`: the root, which is the only directory there is.
///
/// # Safety
/// `buffer` is writable for `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn getcwd(buffer: *mut c_char, bytes: usize) -> *mut c_char {
    if buffer.is_null() || bytes < 2 {
        return ptr::null_mut();
    }
    // Safety: checked above.
    unsafe {
        buffer.write(b'/' as c_char);
        buffer.add(1).write(0);
    }
    buffer
}

/// `sysconf`: one core, and the page size the boot's ranges are in.
///
/// # Safety
/// No obligation: the call reads only its argument.
#[no_mangle]
pub unsafe extern "C" fn sysconf(name: c_int) -> c_long {
    // 30 is _SC_PAGESIZE on Linux, 84 and 39 are the page-size spellings the
    // newer headers use. Every other query is answered as one, because the
    // size it feeds is a hint the caller rounds up from.
    match name {
        30 | 39 | 84 => 4096,
        _ => 1,
    }
}

/// `syscall`: no kernel entry from the role, which is the kernel.
///
/// Returns -1 with `errno` set to `ENOSYS`, the libc contract for an
/// unimplemented entry. Both halves matter: `std`'s Linux `getrandom` reads
/// `errno` after its call and, on a zero, reports "errno: did not return a
/// positive value" instead of the real reason - a panic inside `ahash`'s seed
/// choice that names nothing.
///
/// # Safety
/// The variadic arguments are the caller's.
#[no_mangle]
pub unsafe extern "C" fn syscall(_number: c_long) -> c_long {
    const ENOSYS: c_int = 38;
    *__errno_location() = ENOSYS;
    -1
}

/// `pthread_create`: run the body on the owner core, before returning.
///
/// One core has no second context to switch to, so a spawn is the call, and
/// success means the body has already run. A caller that joins finds it
/// finished.
///
/// # Safety
/// `start` is a function `std` owns, and `argument` is what it expects.
#[no_mangle]
pub unsafe extern "C" fn pthread_create(
    _thread: *mut c_ulong,
    _attr: *const c_void,
    start: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    argument: *mut c_void,
) -> c_int {
    start(argument);
    0
}

/// `abort`: the role's fatal path, which prints and halts.
///
/// # Safety
/// Never returns.
#[no_mangle]
pub unsafe extern "C" fn abort() -> ! {
    crate::platform::envelope::write_str(c"ROLE_ABORT\n".as_ptr().cast());
    crate::platform::processor::halt()
}

/// `writev`: the serial line, as `write` for each entry.
///
/// # Safety
/// `iov` is readable for `count` entries, each pointing at its own bytes.
#[no_mangle]
pub unsafe extern "C" fn writev(fd: c_int, iov: *const c_void, count: c_int) -> c_long {
    #[repr(C)]
    struct IoVec {
        base: *const c_void,
        bytes: usize,
    }
    if fd != 1 && fd != 2 {
        return -1;
    }
    let mut total = 0i64;
    for at in 0..count as usize {
        // Safety: `iov` names `count` entries of this shape, as the caller
        // states.
        let entry = unsafe { &*iov.cast::<IoVec>().add(at) };
        if entry.base.is_null() {
            continue;
        }
        total += write(fd, entry.base, entry.bytes as c_ulong);
    }
    total as c_long
}

/// `pause`: one core has nothing to be interrupted by, so the call is a
/// halt until the next timer, which is what `pause` means here.
///
/// # Safety
/// Interrupts off, then halt: a device wake is the only way out.
#[no_mangle]
pub unsafe extern "C" fn pause() -> c_int {
    core::arch::asm!("sti", "hlt", options(nomem, nostack));
    0
}

/// `mmap64`: `std` maps its own bookkeeping; the role has one direct map, so
/// the call reports failure and the caller falls back as it already can.
///
/// # Safety
/// No obligation: the call reads only its arguments.
#[no_mangle]
pub unsafe extern "C" fn mmap64(
    _address: *mut c_void,
    _bytes: usize,
    _protection: c_int,
    _flags: c_int,
    _fd: c_int,
    _offset: i64,
) -> *mut c_void {
    // -1 as a pointer: the failure `mmap` reports.
    usize::MAX as *mut c_void
}

/// `realpath`: the path as given is already the one real path.
///
/// # Safety
/// `resolved` is writable for at least `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn realpath(_path: *const c_char, resolved: *mut c_char) -> *mut c_char {
    resolved
}

/// `__xpg_strerror_r`: the message for a code is the code.
///
/// # Safety
/// `buffer` is writable for `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn __xpg_strerror_r(
    _code: c_int,
    buffer: *mut c_char,
    bytes: usize,
) -> c_int {
    if buffer.is_null() || bytes == 0 {
        return 22;
    }
    // Safety: checked above.
    unsafe { buffer.write(0) };
    0
}

/// `pthread_key_create`: key 1, the only key there is.
///
/// # Safety
/// `key` is writable.
#[no_mangle]
pub unsafe extern "C" fn pthread_key_create(key: *mut u32, _destructor: *mut c_void) -> c_int {
    if !key.is_null() {
        // Safety: checked above.
        unsafe { key.write(1) };
    }
    0
}

/// `pthread_self`: the one thread.
///
/// # Safety
/// No obligation.
#[no_mangle]
pub unsafe extern "C" fn pthread_self() -> c_ulong {
    1
}

/// `pthread_setspecific`: one thread's value per key.
///
/// The role runs one thread, so a single slot is the whole table.
///
/// # Safety
/// `value` is the caller's; it outlives the call as `std` states.
#[no_mangle]
pub unsafe extern "C" fn pthread_setspecific(key: u32, value: *const c_void) -> c_int {
    if key == 1 {
        SPECIFIC = value as usize;
    }
    0
}

/// The one thread's thread-specific value.
static mut SPECIFIC: usize = 0;

/// `pthread_getspecific`: the value the one thread stored.
///
/// # Safety
/// No obligation: the call reads the role's own word.
#[no_mangle]
pub unsafe extern "C" fn pthread_getspecific(key: u32) -> *mut c_void {
    if key == 1 {
        SPECIFIC as *mut c_void
    } else {
        ptr::null_mut()
    }
}

/// `sched_getaffinity`: one core, and its number is the running one.
///
/// # Safety
/// `mask` is writable for `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn sched_getaffinity(_pid: c_int, bytes: usize, mask: *mut c_void) -> c_int {
    if mask.is_null() || bytes == 0 {
        return -1;
    }
    // Safety: checked above; one core writes one bit.
    unsafe { core::ptr::write_bytes(mask.cast::<u8>(), 0, bytes) };
    // Safety: as above.
    unsafe { *mask.cast::<u8>() = 1 };
    0
}

/// # Safety
/// `context` and `before` are unread.
#[no_mangle]
pub unsafe extern "C" fn _Unwind_GetIPInfo(_context: *mut c_void, before: *mut c_int) -> usize {
    if !before.is_null() {
        // Safety: checked above.
        unsafe { before.write(0) };
    }
    0
}

/// # Safety
/// `context` is unread.
#[no_mangle]
pub unsafe extern "C" fn _Unwind_Resume(_exception: *mut c_void) -> ! {
    abort()
}

/// One entry of the dynamic TLS index `__tls_get_addr` takes.
#[repr(C)]
pub struct TlsIndex {
    /// The module the slot belongs to; the Image has one, numbered one.
    pub module: usize,
    /// The offset of the slot inside that module's block.
    pub offset: usize,
}

/// Resolve a dynamic TLS offset through the serving owner's SAME initialized
/// block. Local-exec accesses use its TCB/FS; neither touches the immutable
/// linker template. The sole statically linked module has index one.
///
/// # Safety
/// `index` is readable for this serialized std call, after TLS installation.
#[no_mangle]
pub unsafe extern "C" fn __tls_get_addr(index: *mut TlsIndex) -> *mut u8 {
    if (*index).module != 1 {
        return core::ptr::null_mut();
    }
    crate::platform::tls::address((*index).offset)
}

/// `gettid`: the role has one thread, so the identity is a constant.
///
/// `std`'s Linux thread name and TLS paths ask for this. It was weak and
/// undefined in the link, so a call would have jumped to address zero.
#[no_mangle]
pub extern "C" fn gettid() -> c_int {
    1
}

/// `statx`: nothing in the role has a filesystem, so this reports ENOENT.
///
/// # Safety
/// `path` is terminated and `buffer` is writable for the size the caller's
/// header states.
#[no_mangle]
pub unsafe extern "C" fn statx(
    _fd: c_int,
    _path: *const c_char,
    _flags: c_int,
    _mask: u32,
    _buffer: *mut c_void,
) -> c_int {
    const ENOENT: c_int = 2;
    *__errno_location() = ENOENT;
    -1
}

/// `__dso_handle`: the one statically linked module has no finalizer.
#[no_mangle]
pub static __dso_handle: c_void = unsafe { core::mem::zeroed() };
