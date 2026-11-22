// SPDX-License-Identifier: MIT
//! Freestanding C++ local-static synchronization and environment conversion.
use core::{
    ffi::{c_char, c_int, c_long},
    sync::atomic::{AtomicU64, Ordering},
};

#[no_mangle]
unsafe extern "C" fn mos_cpu_cxa_guard_acquire(guard: *mut u64) -> c_int {
    let guard = &*guard.cast::<AtomicU64>();
    loop {
        if guard.load(Ordering::Acquire) & 1 != 0 {
            return 0;
        }
        if guard
            .compare_exchange(0, 256, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return 1;
        }
        core::hint::spin_loop();
    }
}
#[no_mangle]
unsafe extern "C" fn mos_cpu_cxa_guard_release(guard: *mut u64) {
    (&*guard.cast::<AtomicU64>()).store(1, Ordering::Release);
}

// The role has no process environment. The vendor's atoi imports strtol even
// though its getenv returns null; preserve a complete conversion ABI here.
#[no_mangle]
unsafe extern "C" fn mos_cpu_strtol(
    text: *const c_char,
    end: *mut *const c_char,
    mut base: c_int,
) -> c_long {
    let mut p = text.cast::<u8>();
    if base != 0 && !(2..=36).contains(&base) {
        if !end.is_null() {
            *end = text;
        }
        return 0;
    }
    while matches!(*p, b' ' | b'\t' | b'\n' | b'\r' | b'\x0b' | b'\x0c') {
        p = p.add(1);
    }
    let negative = *p == b'-';
    if negative || *p == b'+' {
        p = p.add(1);
    }
    fn digit(byte: u8) -> u32 {
        match byte {
            b'0'..=b'9' => (byte - b'0') as u32,
            b'a'..=b'z' => (byte - b'a' + 10) as u32,
            b'A'..=b'Z' => (byte - b'A' + 10) as u32,
            _ => 36,
        }
    }
    if *p == b'0'
        && (base == 0 || base == 16)
        && matches!(*p.add(1), b'x' | b'X')
        && digit(*p.add(2)) < 16
    {
        base = 16;
        p = p.add(2);
    }
    if base == 0 {
        base = if *p == b'0' { 8 } else { 10 };
    }
    let start = p;
    let limit = c_long::MAX as u64 + u64::from(negative);
    let mut value = 0u64;
    while digit(*p) < base as u32 {
        value = value
            .saturating_mul(base as u64)
            .saturating_add(digit(*p) as u64)
            .min(limit);
        p = p.add(1);
    }
    if !end.is_null() {
        *end = if p == start { text } else { p.cast() };
    }
    if negative {
        (value as c_long).wrapping_neg()
    } else {
        value as c_long
    }
}
