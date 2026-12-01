// SPDX-License-Identifier: MIT
//! The boot envelope: the TSC clock, the zero page, and the
//! RAM pool the object ports allocate from. Serial names re-export os/log.
//!
//! These were C in the kernel source tree and are called from
//! `platform::entry`. The C is out of the tree (quotes 292/293: the envelope
//! is gone and is never restored), so each one is written here against the
//! same facts: an 8250 at `0x3f8`, the TSC calibrated against the PIT once at
//! boot, the zero page at the offsets Linux fixes, and RAM from the E820 map.
//!
//! The parts that install processor state - the GDT, IDT, APIC and the AP
//! startup sequence - are `envelope::processor`; everything here is callable
//! from the booting core once those have run.

use core::sync::atomic::{AtomicU64, Ordering};

// The boot-facing names refer to the one shared log implementation.
pub use crate::log::{put, put_hex, ring, role_hex, role_puts, write_byte, write_str, COM1};

/// TSC ticks per second, calibrated once at boot. Zero until then.
#[cfg(not(test))]
static TSC_HZ: AtomicU64 = AtomicU64::new(0);
// Host tests simulate separate boots. A worker timing test must not clear
// the calibration while a disk timing test holds its original transfer.
#[cfg(test)]
extern crate std;
#[cfg(test)]
std::thread_local! { static TSC_HZ: core::cell::Cell<u64> = const { core::cell::Cell::new(0) }; }

/// Record the calibration. Split out because the PIT sequence that measures
/// it lives with the rest of the processor state (`platform::processor`).
pub fn set_ticks_per_second(hz: u64) {
    #[cfg(not(test))]
    TSC_HZ.store(hz, Ordering::Release);
    #[cfg(test)]
    TSC_HZ.with(|clock| clock.set(hz));
}

/// The calibrated frequency, or zero before calibration.
pub fn ticks_per_second() -> u64 {
    #[cfg(not(test))]
    {
        TSC_HZ.load(Ordering::Acquire)
    }
    #[cfg(test)]
    {
        TSC_HZ.with(core::cell::Cell::get)
    }
}

/// The TSC, for the elapsed figures a boot reports.
#[inline]
pub fn tsc() -> u64 {
    // Safety: `rdtsc` reads a counter and has no memory effect.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// The clock in nanoseconds since boot, for the figures a log line carries;
/// zero off the guest, where no boot calibrated the TSC.
pub fn now_ns() -> u64 {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        // Safety: the boot calibrated the TSC before any caller runs.
        unsafe { role_now_ns() }
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    {
        0
    }
}

/// The clock, in nanoseconds since boot, from the calibrated TSC.
///
/// `role_now_ns` in the C computed `t/hz*1e9 + (t%hz)*1e9/hz`, which is the
/// same figure without overflowing on the multiply; both quotients are taken
/// before any addition here too.
///
/// # Safety
/// Called on the owner core. Divides by `TSC_HZ`, so the core clock must be
/// calibrated first (`calibrate_tsc`).
pub unsafe fn role_now_ns() -> u64 {
    let hz = ticks_per_second();
    if hz == 0 {
        return 0;
    }
    let ticks = tsc();
    ticks / hz * 1_000_000_000 + (ticks % hz) * 1_000_000_000 / hz
}

use super::entry::{read_e820, zero_page};
use crate::resources::Range;

/// The zero page, kept for the reads that need more than the E820 ranges -
/// the ACPI pointer, which `processor` walks to find the MADT.
static PAGE: AtomicU64 = AtomicU64::new(0);

/// The zero page's address, or null before the loader's copy is taken.
pub fn boot_params() -> *const u8 {
    PAGE.load(Ordering::Acquire) as *const u8
}

static mut BOOT_ENTRIES: usize = 0;
static mut BOOT_RANGES: [Range; zero_page::E820_MAX] = [Range {
    address: 0,
    bytes: 0,
}; zero_page::E820_MAX];

/// Copy the zero page's usable ranges into the boot's own storage.
///
/// # Safety
/// One booting core, before any other reader; `physical` must point at a
/// readable `boot_params` mapped through the direct map.
pub(super) unsafe fn role_boot_params_store(page: *const u8) {
    BOOT_ENTRIES = read_e820(page, &mut *core::ptr::addr_of_mut!(BOOT_RANGES));
    PAGE.store(page as u64, Ordering::Release);
}

/// Usable E820 ranges retained once before the APs start.
pub(super) unsafe fn ram_ranges() -> &'static [Range] {
    let ranges = &*core::ptr::addr_of!(BOOT_RANGES);
    &ranges[..BOOT_ENTRIES]
}

/// Whether `[start, start + bytes)` lies inside one usable E820 entry.
///
/// # Safety
/// After `role_boot_params_store`.
pub unsafe fn ram_contains(start: u64, bytes: u64) -> bool {
    if bytes == 0 || start.checked_add(bytes).is_none() {
        return false;
    }
    ram_ranges()
        .iter()
        .any(|range| range.address <= start && start + bytes <= range.address + range.bytes)
}

/// Whether ANY usable E820 RAM overlaps a proposed whole MMIO leaf.
/// # Safety
/// Only after the boot's E820 snapshot, from the serialized owner core.
pub unsafe fn ram_overlaps(range: crate::resources::Range) -> bool {
    range.bytes != 0
        && range.address.checked_add(range.bytes).is_none_or(|end| {
            ram_ranges()
                .iter()
                .any(|r| range.address < r.address.saturating_add(r.bytes) && r.address < end)
        })
}

/// The RAM the object pool owns: every usable E820 range below the direct
/// map's limit, less the kernel's own image.
///
/// The kernel is excluded because its text, data and bss are live; handing
/// them to an object would let a tensor overwrite the code running it. The
/// image is `[_text, _end)`, which the linker script defines; their physical
/// addresses come from `role_pa`, which subtracts the load address and adds
/// the relocation delta.
///
/// # Safety
/// After `role_boot_params_store`, and once: the pool refuses overlapping
/// ranges, so a second call adds nothing that a first did not.
pub unsafe fn role_memory_init() {
    extern "C" {
        static _text: u8;
        static _end: u8;
    }
    let kernel_begin = physical(&_text as *const u8);
    let kernel_end = physical(&_end as *const u8);
    for range in ram_ranges().iter() {
        // Start at 1 MiB: below it are real-mode structures and the AP
        // trampoline the SIPI sequence copies to 0x8000.
        let begin = range.address.max(0x10_0000);
        let end = range.address + range.bytes;
        if begin >= end {
            continue;
        }
        // The two pieces either side of the kernel image, when it overlaps.
        if begin < kernel_begin && end > begin {
            let piece = crate::resources::Range {
                address: begin,
                bytes: kernel_begin.min(end) - begin,
            };
            let _ = crate::platform::objects::add_ram(piece);
        }
        if end > kernel_end {
            let at = begin.max(kernel_end);
            if at < end {
                let _ = crate::platform::objects::add_ram(crate::resources::Range {
                    address: at,
                    bytes: end - at,
                });
            }
        }
    }
}

/// The physical address of a kernel virtual one: the load address is
/// `0xffff_ffff_8000_0000` plus whatever EFI chose, and the direct map
/// covers the rest.
///
/// # Safety
/// `at` must be a kernel virtual address.
pub(crate) unsafe fn physical(at: *const u8) -> u64 {
    #[cfg(all(feature = "kernel", test))]
    use super::host_stubs::ROLE_PHYS_DELTA as role_phys_delta;
    #[cfg(not(all(feature = "kernel", test)))]
    extern "C" {
        static role_phys_delta: u64;
    }
    let address = at as u64;
    if address >= 0xffff_ffff_8000_0000 {
        address - 0xffff_ffff_8000_0000 + role_phys_delta
    } else {
        address - zero_page::DIRECT
    }
}

/// The NIC's own halt: one line, then stop. The NIC crate calls this on a
/// fault it cannot recover from; it is the envelope's, so the NIC has no
/// serial code of its own.
pub unsafe fn mos_net_panic() -> ! {
    write_str(c"ROLE_NET_ERROR\n".as_ptr().cast());
    crate::platform::processor::halt()
}

#[cfg(test)]
mod clock_tests {
    extern crate std;
    #[test]
    fn one_test_calibration_cannot_reset_another_tests_clock() {
        super::set_ticks_per_second(2_500_000_000);
        std::thread::spawn(|| {
            super::set_ticks_per_second(0);
            assert_eq!(super::ticks_per_second(), 0);
        })
        .join()
        .unwrap();
        assert_eq!(super::ticks_per_second(), 2_500_000_000);
        super::set_ticks_per_second(0);
    }
}
