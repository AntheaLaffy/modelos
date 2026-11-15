// SPDX-License-Identifier: MIT
//! Bounded address waits; only the owning Op's exact completion is accepted.
use core::sync::atomic::{AtomicU32, Ordering};

#[cfg(not(test))]
mod arch {
    use core::sync::atomic::{AtomicU8, Ordering};
    static WAITPKG: AtomicU8 = AtomicU8::new(0);
    pub fn supported() -> bool {
        let cached = WAITPKG.load(Ordering::Relaxed);
        if cached != 0 { return cached == 2; }
        let available = {
            core::arch::x86_64::__cpuid(0).eax >= 7
                && core::arch::x86_64::__cpuid_count(7, 0).ecx & (1 << 5) != 0
        };
        WAITPKG.store(if available { 2 } else { 1 }, Ordering::Relaxed);
        available
    }
    pub unsafe fn ticks() -> u64 { core::arch::x86_64::_rdtsc() }
    pub unsafe fn monitor(word: *const u32) {
        core::arch::asm!("umonitor {word}", word = in(reg) word,
                         options(nostack, preserves_flags));
    }
    pub unsafe fn sleep(deadline: u64) {
        core::arch::asm!("umwait ecx", in("ecx") 0u32,
                         in("eax") deadline as u32, in("edx") (deadline >> 32) as u32,
                         options(nostack));
    }
    pub unsafe fn pause() {
        core::arch::asm!("pause", options(nostack, preserves_flags));
    }
}

/// Wait once on a coherent, live 32-bit release word. `cycles` bounds this
/// invocation in TSC ticks, so the owner can service other dependencies on every
/// wake. It is not a duration in poll rounds. Returns 1 only for exact equality,
/// 0 after a bounded/spurious wake, or -22 for an invalid address.
///
/// The word stays live throughout the call; CPU publishers use atomic stores.
/// The authoritative channel poll still retires the ticket. In particular,
/// !expected is the channel's initial poison and must never count as completion.
#[no_mangle]
pub unsafe extern "C" fn mos_role_wait_word(word: *const u32, expected: u32, cycles: u32) -> i32 {
    if word.is_null() || word as usize & 3 != 0 { return -22; }
    let release = &*word.cast::<AtomicU32>();
    if release.load(Ordering::Acquire) == expected { return 1; }
    if cycles == 0 { return 0; }
    if arch::supported() {
        let deadline = arch::ticks().wrapping_add(cycles as u64);
        arch::monitor(word);
        // A release between the first load and UMONITOR may not wake us. The
        // recheck after arming closes that race before entering the wait state.
        if release.load(Ordering::Acquire) != expected { arch::sleep(deadline); }
    } else {
        arch::pause();
    }
    (release.load(Ordering::Acquire) == expected) as i32
}
#[cfg(test)]
#[path = "wait_tests.rs"]
mod tests;
#[cfg(test)]
use tests::arch;
