// SPDX-License-Identifier: MIT
//! Bounded address waits; only the owning Op's exact completion is accepted.
use core::sync::atomic::{AtomicU32, Ordering};

#[cfg(not(test))]
mod arch {
    use core::sync::atomic::{AtomicU8, Ordering};
    static WAITPKG: AtomicU8 = AtomicU8::new(0);
    /// Whether this CPU has `UMONITOR`/`UMWAIT`, cached after the first probe.
    pub fn supported() -> bool {
        let cached = WAITPKG.load(Ordering::Relaxed);
        if cached != 0 {
            return cached == 2;
        }
        let available = {
            core::arch::x86_64::__cpuid(0).eax >= 7
                && core::arch::x86_64::__cpuid_count(7, 0).ecx & (1 << 5) != 0
        };
        WAITPKG.store(if available { 2 } else { 1 }, Ordering::Relaxed);
        available
    }
    /// The TSC, as the wait deadline's unit.
    pub unsafe fn ticks() -> u64 {
        core::arch::x86_64::_rdtsc()
    }
    /// Arm the monitor on `word`, so a store to it ends the next sleep.
    pub unsafe fn monitor(word: *const u32) {
        core::arch::asm!("umonitor {word}", word = in(reg) word,
                         options(nostack, preserves_flags));
    }
    /// Sleep until the TSC reaches `deadline`.
    pub unsafe fn sleep(deadline: u64) {
        core::arch::asm!("umwait ecx", in("ecx") 0u32,
                         in("eax") deadline as u32, in("edx") (deadline >> 32) as u32,
                         options(nostack));
    }
    /// One pause hint, for a CPU without the wait instructions.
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
pub unsafe extern "C" fn mos_role_wait_word(word: *const u32, expected: u32, cycles: u32) -> i32 {
    if word.is_null() || word as usize & 3 != 0 {
        return -22;
    }
    let release = &*word.cast::<AtomicU32>();
    if release.load(Ordering::Acquire) == expected {
        return 1;
    }
    if cycles == 0 {
        return 0;
    }
    if arch::supported() {
        let deadline = arch::ticks().wrapping_add(cycles as u64);
        arch::monitor(word);
        // A release between the first load and UMONITOR may not wake us. The
        // recheck after arming closes that race before entering the wait state.
        if release.load(Ordering::Acquire) != expected {
            arch::sleep(deadline);
        }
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
