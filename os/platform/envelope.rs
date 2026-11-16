// SPDX-License-Identifier: MIT
//! The boot envelope, in Rust: serial, the TSC clock, the zero page, and the
//! RAM pool the object ports allocate from.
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

/// The serial line, polled, as the C wrote it: wait for the transmit holding
/// register to empty, then write the byte. No interrupt, no buffer.
pub const COM1: u16 = 0x3f8;
/// Line status, bit 5: transmit holding register empty.
const LINE_STATUS: u16 = COM1 + 5;
const TRANSMIT_EMPTY: u8 = 1 << 5;

#[inline]
unsafe fn outb(port: u16, value: u8) {
    core::arch::asm!("out dx, al", in("dx") port, in("al") value,
        options(nomem, nostack, preserves_flags));
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let value: u8;
    core::arch::asm!("in al, dx", out("al") value, in("dx") port,
        options(nomem, nostack, preserves_flags));
    value
}

/// TSC ticks per second, calibrated once at boot. Zero until then.
static TSC_HZ: AtomicU64 = AtomicU64::new(0);

/// Record the calibration. Split out because the PIT sequence that measures
/// it lives with the rest of the processor state (`platform::processor`).
pub fn set_ticks_per_second(hz: u64) {
    TSC_HZ.store(hz, Ordering::Release);
}

/// The calibrated frequency, or zero before calibration.
pub fn ticks_per_second() -> u64 {
    TSC_HZ.load(Ordering::Acquire)
}

/// The TSC, for the elapsed figures a boot reports.
#[inline]
pub fn tsc() -> u64 {
    // Safety: `rdtsc` reads a counter and has no memory effect.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Write one byte to the serial line, waiting for the transmitter.
///
/// The same line and the same wait `write_str` uses, for a caller that has
/// bytes rather than a terminated string.
///
/// # Safety
/// The serial port is the boot's own; one core writes it.
pub unsafe fn write_byte(byte: u8) {
    while inb(LINE_STATUS) & TRANSMIT_EMPTY == 0 {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
    outb(COM1, byte);
}

/// Write one NUL-terminated string to the serial line.
///
/// # Safety
/// `text` must be NUL-terminated and readable.
pub unsafe fn write_str(text: *const u8) {
    let mut at = text;
    while *at != 0 {
        while inb(LINE_STATUS) & TRANSMIT_EMPTY == 0 {
            core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
        }
        outb(COM1, *at);
        at = at.add(1);
    }
}

/// A memory ring for lines the production path would otherwise print.
///
/// A decode round's serial line costs about 225 bytes on COM1, two port exits
/// each, and a round happens per token, so printing every one puts the port
/// in the token's path. `record` keeps the bytes in RAM instead; `flush`
/// writes them to the serial line once, when a request ends or fails, so the
/// evidence survives without the port being in the hot loop.
///
/// One writer (the owner core) and no reader until the flush, so the ring
/// needs no lock: `HEAD` is the writer's own index.
pub mod ring {
    use core::sync::atomic::{AtomicU64, Ordering};

    /// Room for the longest run of rounds a request keeps before a flush:
    /// 8 KiB holds roughly 36 lines of 225 bytes, and a decode round that
    /// reaches 36 tokens is already an unusual one.
    pub const BYTES: usize = 8192;

    static mut DATA: [u8; BYTES] = [0; BYTES];
    static HEAD: AtomicU64 = AtomicU64::new(0);
    /// Lines dropped because the ring was full between flushes.
    static DROPPED: AtomicU64 = AtomicU64::new(0);

    /// Append bytes; a line that does not fit is dropped whole.
    pub fn record(bytes: &[u8]) {
        let used = HEAD.load(Ordering::Relaxed) as usize;
        if used + bytes.len() > BYTES {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // Safety: one writer, and the range was bounds-checked against BYTES.
        unsafe {
            let data = &mut *core::ptr::addr_of_mut!(DATA);
            data[used..used + bytes.len()].copy_from_slice(bytes);
        }
        HEAD.store((used + bytes.len()) as u64, Ordering::Release);
    }

    /// The bytes recorded since the last flush, for a host test.
    #[cfg(test)]
    pub fn recorded() -> &'static [u8] {
        let used = HEAD.load(Ordering::Acquire) as usize;
        // Safety: one writer, and the tests are its only writer here.
        unsafe { core::slice::from_raw_parts(core::ptr::addr_of!(DATA).cast::<u8>(), used) }
    }

    /// Lines dropped since the last flush, for a host test.
    #[cfg(test)]
    pub fn dropped() -> u64 {
        DROPPED.load(Ordering::Acquire)
    }

    /// Empty the ring without writing the port. A host test has no 8250 at
    /// `0x3f8` to poll, so the flush below is split at the port write.
    ///
    /// # Safety
    /// One writer, as `record` requires.
    #[cfg(test)]
    pub unsafe fn flush_port_free() {
        HEAD.store(0, Ordering::Release);
        DROPPED.store(0, Ordering::Release);
    }

    /// Write what was recorded to the serial line, then empty the ring.
    ///
    /// # Safety
    /// Called on the owner core, as `write_str` is.
    pub unsafe fn flush() {
        let used = HEAD.load(Ordering::Acquire) as usize;
        let dropped = DROPPED.swap(0, Ordering::Relaxed);
        // Safety: one writer, so the recorded range is stable across the read.
        let data = core::slice::from_raw_parts(core::ptr::addr_of!(DATA).cast::<u8>(), used);
        for byte in data {
            super::write_byte(*byte);
        }
        HEAD.store(0, Ordering::Release);
        if dropped > 0 {
            super::write_str(c"ROLE_NATIVE_RING dropped=".as_ptr().cast());
            super::role_hex(dropped);
            super::write_str(c";\n".as_ptr().cast());
        }
    }
}

/// Append `bytes` at `at`; returns the new end. Truncates at the buffer.
pub fn put(line: &mut [u8], at: usize, bytes: &[u8]) -> usize {
    let room = line.len().saturating_sub(at).min(bytes.len());
    line[at..at + room].copy_from_slice(&bytes[..room]);
    at + room
}

/// Append `value` as sixteen lowercase digits, as `role_hex` writes it.
pub fn put_hex(line: &mut [u8], at: usize, value: u64) -> usize {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = [0u8; 16];
    for (slot, index) in text.iter_mut().zip(0..16) {
        *slot = DIGITS[((value >> (60 - index * 4)) & 0xf) as usize];
    }
    put(line, at, &text)
}

/// The boot log's one entry point: `role_puts`.
///
/// # Safety
/// NUL-terminated, readable, and called on the owner core.
pub unsafe fn role_puts(text: *const core::ffi::c_char) {
    write_str(text.cast());
}

/// `role_hex`: sixteen lowercase digits, no prefix.
///
/// # Safety
/// Called on the owner core.
pub unsafe fn role_hex(value: u64) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = [0u8; 17];
    for (at, slot) in text[..16].iter_mut().enumerate() {
        *slot = DIGITS[((value >> (60 - at * 4)) & 0xf) as usize];
    }
    write_str(text.as_ptr());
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
    let hz = TSC_HZ.load(Ordering::Acquire);
    if hz == 0 {
        return 0;
    }
    let ticks = tsc();
    ticks / hz * 1_000_000_000 + (ticks % hz) * 1_000_000_000 / hz
}

/// The zero page the loader handed over, as the kernel's own copy. The
/// direct-map address is not retained: the map may be read from a physical
/// address that is only valid until the decompressor's page tables go.
pub mod zero_page {
    /// Usable entries in the E820 map, `u8`.
    pub const E820_ENTRIES: usize = 0x1e8;
    /// The E820 table: `[u64 addr, u64 size, u32 type; 20]`.
    pub const E820_TABLE: usize = 0x2d0;
    /// One entry is 20 bytes.
    pub const E820_STRIDE: usize = 20;
    /// The most entries the map can hold.
    pub const E820_MAX: usize = 128;
}

/// The boot's E820 map, kept from the zero page once.
///
/// Only the usable entries are retained; the pool is fed by `memory_init`,
/// which subtracts the kernel image. A `static` pair rather than a lock: one
/// core stores it once before any reader, and every read happens after.
/// The zero page, kept for the reads that need more than the E820 ranges -
/// the ACPI pointer, which `processor` walks to find the MADT.
static PAGE: AtomicU64 = AtomicU64::new(0);

/// The zero page's address, or null before the loader's copy is taken.
pub fn boot_params() -> *const u8 {
    PAGE.load(Ordering::Acquire) as *const u8
}

static mut BOOT_ENTRIES: usize = 0;
static mut BOOT_RANGES: [crate::resources::Range; zero_page::E820_MAX] =
    [crate::resources::Range { address: 0, bytes: 0 }; zero_page::E820_MAX];

/// Copy the zero page's usable ranges into the boot's own storage.
///
/// # Safety
/// One booting core, before any other reader; `physical` must point at a
/// readable `boot_params` mapped through the direct map.
pub unsafe fn role_boot_params_store(physical: *mut core::ffi::c_void) {
    let page = physical.cast::<u8>();
    PAGE.store(page as u64, Ordering::Release);
    let count = core::ptr::read_volatile(page.add(zero_page::E820_ENTRIES)) as usize;
    let count = count.min(zero_page::E820_MAX);
    let mut kept = 0usize;
    for index in 0..count {
        let entry = page.add(zero_page::E820_TABLE + index * zero_page::E820_STRIDE);
        let start = core::ptr::read_unaligned(entry as *const u64);
        let bytes = core::ptr::read_unaligned(entry.add(8) as *const u64);
        let kind = core::ptr::read_unaligned(entry.add(16) as *const u32);
        if kind == 1 && bytes != 0 {
            BOOT_RANGES[kept] = crate::resources::Range { address: start, bytes };
            kept += 1;
        }
    }
    BOOT_ENTRIES = kept;
}

/// Whether `[start, start + bytes)` lies inside one usable E820 entry.
///
/// # Safety
/// After `role_boot_params_store`.
pub unsafe fn ram_contains(start: u64, bytes: u64) -> bool {
    if bytes == 0 || start.checked_add(bytes).is_none() {
        return false;
    }
    BOOT_RANGES[..BOOT_ENTRIES].iter().any(|range| {
        range.address <= start && start + bytes <= range.address + range.bytes
    })
}

/// Whether ANY usable E820 RAM overlaps a proposed whole MMIO leaf.
/// # Safety
/// Only after the boot's E820 snapshot, from the serialized owner core.
pub unsafe fn ram_overlaps(range: crate::resources::Range) -> bool {
    range.bytes != 0
        && range.address.checked_add(range.bytes).is_none_or(|end| {
            BOOT_RANGES[..BOOT_ENTRIES]
                .iter()
                .any(|r| range.address < r.address.saturating_add(r.bytes) && r.address < end)
        })
}

/// `role_ram_contains`, for the C that still asks.
///
/// # Safety
/// After `role_boot_params_store`.
pub unsafe fn role_ram_contains(start: u64, bytes: u64) -> i32 {
    ram_contains(start, bytes) as i32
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
        static role_phys_delta: u64;
    }
    let kernel_begin = physical(&_text as *const u8);
    let kernel_end = physical(&_end as *const u8);
    let _ = role_phys_delta;
    for range in BOOT_RANGES[..BOOT_ENTRIES].iter() {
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
    extern "C" {
        static role_phys_delta: u64;
    }
    let address = at as u64;
    if address >= 0xffff_ffff_8000_0000 {
        address - 0xffff_ffff_8000_0000 + role_phys_delta
    } else {
        address - 0xffff_8880_0000_0000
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
mod tests {
    use super::*;

    /// Empty the ring between host tests without writing COM1: the tests read
    /// `recorded()`, and a real flush would poll the port with asm.
    fn empty() {
        unsafe { ring::flush_port_free() };
    }

    #[test]
    fn the_ring_keeps_a_lines_bytes_and_empties_on_flush() {
        empty();
        ring::record(b"first\n");
        ring::record(b"second\n");
        assert_eq!(ring::recorded(), b"first\nsecond\n");
    }

    #[test]
    fn a_line_that_does_not_fit_is_dropped_whole_and_counted() {
        empty();
        let full = [b'x'; ring::BYTES];
        ring::record(&full);
        ring::record(b"no room\n");
        assert_eq!(ring::recorded(), &full[..]);
        assert_eq!(ring::dropped(), 1);
    }

    #[test]
    fn a_hex_field_is_sixteen_digits_as_role_hex_writes_them() {
        let mut line = [0u8; 32];
        let at = put_hex(&mut line, 0, 0x1f2e3d4c5b6a7988);
        assert_eq!(&line[..at], b"1f2e3d4c5b6a7988");
        let at = put(&mut line, at, b" x");
        assert_eq!(&line[..at], b"1f2e3d4c5b6a7988 x");
    }

    #[test]
    fn a_put_stops_at_the_end_of_the_buffer() {
        let mut line = [0u8; 4];
        let at = put(&mut line, 0, b"abcdef");
        assert_eq!(at, 4);
        assert_eq!(&line, b"abcd");
    }
}
