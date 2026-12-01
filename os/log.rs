// SPDX-License-Identifier: MIT
//! One owner-core diagnostic interface: polled serial, bounded formatting and
//! the existing deferred RAM ring. It owns no clock, allocator or model state.

/// The serial line, polled, as the C wrote it: wait for the transmit holding
/// register to empty, then write the byte. No interrupt, no buffer.
use core::sync::atomic::{AtomicU8, Ordering};

pub const COM1: u16 = 0x3f8;
/// Line status, bit 5: transmit holding register empty.
const LINE_STATUS: u16 = COM1 + 5;
const TRANSMIT_EMPTY: u8 = 1 << 5;
const FIFO_STATUS: u16 = COM1 + 2;
static FIFO_BYTES: AtomicU8 = AtomicU8::new(0);

// The existing 8250 ABI: IIR 0xc0 identifies an enabled, usable 16550A
// FIFO; 0x80 is the original broken 16550 FIFO. Even a larger FIFO uses
// only the conservative 16-byte credit. Never enable/reset the UART here.
fn fifo_capacity(iir: u8) -> usize {
    if iir & 0xc0 == 0xc0 {
        16
    } else {
        1
    }
}

/// Observed hardware batch capacity, zero before the first bulk write.
pub fn serial_batch_capacity() -> usize {
    FIFO_BYTES.load(Ordering::Relaxed) as usize
}

fn serial_batches(
    bytes: &[u8],
    capacity: usize,
    mut ready: impl FnMut() -> bool,
    mut write: impl FnMut(&[u8]),
) {
    for chunk in bytes.chunks(capacity) {
        while !ready() {
            core::hint::spin_loop();
        }
        write(chunk);
    }
}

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

/// Write one byte to the serial line, waiting for the transmitter.
///
/// The same line and the same wait `write_str` uses, for a caller that has
/// bytes rather than a terminated string.
///
/// # Safety
/// The serial port is the boot's own; one core writes it.
pub unsafe fn write_bytes(bytes: &[u8]) {
    ring::finish_partial();
    write_serial_raw(bytes);
}

unsafe fn uart_capacity() -> usize {
    match serial_batch_capacity() {
        0 => {
            let capacity = fifo_capacity(inb(FIFO_STATUS));
            FIFO_BYTES.store(capacity as u8, Ordering::Relaxed);
            capacity
        }
        capacity => capacity,
    }
}

unsafe fn write_serial_chunk(chunk: &[u8]) {
    core::arch::asm!(
        "rep outsb",
        inout("rsi") chunk.as_ptr() => _,
        inout("rcx") chunk.len() => _,
        in("dx") COM1,
        options(nostack, preserves_flags),
    );
}

// One ready indication, no waiting. Original FIFO credit bounds the slice.
unsafe fn try_write_serial_raw(bytes: &[u8]) -> usize {
    if bytes.is_empty() || inb(LINE_STATUS) & TRANSMIT_EMPTY == 0 {
        return 0;
    }
    let bytes = &bytes[..bytes.len().min(uart_capacity())];
    write_serial_chunk(bytes);
    AT_LINE_START.store(u8::from(bytes.last() == Some(&b'\n')), Ordering::Relaxed);
    bytes.len()
}

unsafe fn write_serial_raw(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let capacity = uart_capacity();
    // THRE means this existing FIFO is empty. Write no more than its
    // observed credit before checking again. REP OUTSB retains byte-width,
    // same-port ordered I/O while allowing one exit for the bounded batch.
    serial_batches(
        bytes,
        capacity,
        || inb(LINE_STATUS) & TRANSMIT_EMPTY != 0,
        |chunk| write_serial_chunk(chunk),
    );
    AT_LINE_START.store(u8::from(bytes.last() == Some(&b'\n')), Ordering::Relaxed);
}

pub unsafe fn write_byte(byte: u8) {
    ring::finish_partial();
    while inb(LINE_STATUS) & TRANSMIT_EMPTY == 0 {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
    outb(COM1, byte);
    AT_LINE_START.store(u8::from(byte == b'\n'), Ordering::Relaxed);
}

/// Whether the next byte begins a line. A boot line is written as fragments
/// (`puts(" code="); role_hex(x)`), so the only place a line begins is the
/// first byte after a newline, and that is what a timestamp prefixes.
static AT_LINE_START: AtomicU8 = AtomicU8::new(1);

/// Write one NUL-terminated string to the serial line.
///
/// # Safety
/// `text` must be NUL-terminated and readable.
pub unsafe fn write_str(text: *const u8) {
    ring::finish_partial();
    let bytes = core::ffi::CStr::from_ptr(text.cast()).to_bytes();
    for line in bytes.split_inclusive(|byte| *byte == b'\n') {
        if AT_LINE_START.load(Ordering::Relaxed) != 0 {
            stamp();
        }
        write_bytes(line);
    }
}

/// The nanoseconds since entry, as the prefix of a boot line: `t=0012ab34 `.
///
/// One job's serial record then says which part of the 47 s is UEFI, which is
/// GPU bring-up, which is Image reading and which is the tokenizer's cold
/// parse. It is a record, nothing is gated on it, and a boot that calibrated
/// no TSC prints zeros, which is also a fact worth having.
unsafe fn stamp() {
    // Not `write_str`: that would stamp this prefix's own first byte.
    AT_LINE_START.store(0, Ordering::Relaxed);
    write_bytes(b"t=");
    let now = crate::platform::envelope::role_now_ns();
    let mut text = [0u8; 16];
    if hex::encode_to_slice(now.to_be_bytes(), &mut text).is_ok() {
        write_bytes(&text);
    }
    write_byte(b' ');
}

/// A memory ring for lines the production path would otherwise print.
///
/// A decode round's serial line costs about 225 bytes on COM1, two port exits
/// each, and a round happens per token, so printing every one puts the port
/// in the token's path. `record` keeps the bytes in RAM instead; `flush`
/// writes them at retirement or failure. The same owner can also transmit
/// one ready FIFO batch while a compute/copy fence is pending.
///
/// The same serialized owner appends and transmits, so the ring needs no
/// lock: HEAD/TAIL retain exactly the bytes not yet sent.
pub mod ring {
    use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Room for the longest run of rounds a request keeps before a flush:
    /// 8 KiB holds roughly 36 lines of 225 bytes, and a decode round that
    /// reaches 36 tokens is already an unusual one.
    pub const BYTES: usize = 8192;

    static mut DATA: [u8; BYTES] = [0; BYTES];
    static HEAD: AtomicU64 = AtomicU64::new(0);
    static TAIL: AtomicU64 = AtomicU64::new(0);
    static PARTIAL: AtomicBool = AtomicBool::new(false);
    /// Lines dropped because the ring was full between flushes.
    static DROPPED: AtomicU64 = AtomicU64::new(0);
    static FLUSHES: AtomicU64 = AtomicU64::new(0);
    static FLUSH_CPU_NS: AtomicU64 = AtomicU64::new(0);
    static POLLS: AtomicU64 = AtomicU64::new(0);
    static POLL_CPU_NS: AtomicU64 = AtomicU64::new(0);

    /// Bounded serial service while the same owner waits on a device fence.
    pub fn poll_cost() -> (u64, u64) {
        (
            POLLS.load(Ordering::Relaxed),
            POLL_CPU_NS.load(Ordering::Relaxed),
        )
    }

    pub(super) fn drain_chunk(limit: usize, mut write: impl FnMut(&[u8]) -> usize) -> usize {
        let tail = TAIL.load(Ordering::Relaxed) as usize;
        let head = HEAD.load(Ordering::Acquire) as usize;
        let bytes = (head - tail).min(limit);
        if bytes == 0 {
            return 0;
        }
        // The original single owner holds this storage through the write.
        let data = unsafe {
            core::slice::from_raw_parts(core::ptr::addr_of!(DATA).cast::<u8>().add(tail), bytes)
        };
        let sent = write(data).min(bytes);
        if sent != 0 {
            PARTIAL.store(data[sent - 1] != b'\n', Ordering::Relaxed);
            if tail + sent == head {
                HEAD.store(0, Ordering::Release);
                TAIL.store(0, Ordering::Release);
            } else {
                TAIL.store((tail + sent) as u64, Ordering::Release);
            }
        }
        sent
    }

    pub(super) fn finish_partial_with(mut flush: impl FnMut()) {
        if PARTIAL.load(Ordering::Relaxed)
            && TAIL.load(Ordering::Relaxed) < HEAD.load(Ordering::Acquire)
        {
            flush();
        }
    }

    pub(super) unsafe fn finish_partial() {
        finish_partial_with(|| flush());
    }

    /// At most one FIFO batch, without spinning, while compute/copy is pending.
    /// # Safety
    /// The existing serialized owner retains the UART and ring storage.
    pub unsafe fn poll_serial() {
        if TAIL.load(Ordering::Relaxed) == HEAD.load(Ordering::Acquire) {
            return;
        }
        let started = crate::platform::envelope::now_ns();
        drain_chunk(16, |bytes| super::try_write_serial_raw(bytes));
        POLLS.fetch_add(1, Ordering::Relaxed);
        POLL_CPU_NS.fetch_add(
            crate::platform::envelope::now_ns().saturating_sub(started),
            Ordering::Relaxed,
        );
    }

    /// Cumulative nonempty serial flushes and their owner CPU wall time.
    /// Reading these counters neither writes the port nor empties evidence.
    pub fn flush_cost() -> (u64, u64) {
        (
            FLUSHES.load(Ordering::Relaxed),
            FLUSH_CPU_NS.load(Ordering::Relaxed),
        )
    }

    /// Append bytes; a line that does not fit is dropped whole.
    pub fn record(bytes: &[u8]) {
        let _ = try_record(bytes);
    }

    /// True only when this entire line is retained by the original ring.
    /// A rejected diagnostic can retry after the owner drains storage.
    pub fn try_record(bytes: &[u8]) -> bool {
        let mut used = HEAD.load(Ordering::Relaxed) as usize;
        let tail = TAIL.load(Ordering::Relaxed) as usize;
        if used + bytes.len() > BYTES && tail != 0 {
            // Reuse only already-transmitted storage, preserving pending bytes.
            unsafe {
                let data = core::ptr::addr_of_mut!(DATA).cast::<u8>();
                core::ptr::copy(data.add(tail), data, used - tail);
            }
            used -= tail;
            TAIL.store(0, Ordering::Release);
            HEAD.store(used as u64, Ordering::Release);
        }
        if used + bytes.len() > BYTES {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // Safety: one writer, and the range was bounds-checked against BYTES.
        unsafe {
            let data = &mut *core::ptr::addr_of_mut!(DATA);
            data[used..used + bytes.len()].copy_from_slice(bytes);
        }
        HEAD.store((used + bytes.len()) as u64, Ordering::Release);
        true
    }

    // The same serialized owner may compact already-sent bytes on append.
    pub(super) fn remaining() -> usize {
        BYTES - (HEAD.load(Ordering::Relaxed) - TAIL.load(Ordering::Relaxed)) as usize
    }

    /// The bytes recorded since the last flush, for a host test.
    #[cfg(test)]
    pub fn recorded() -> &'static [u8] {
        let used = HEAD.load(Ordering::Acquire) as usize;
        // Safety: one writer, and the tests are its only writer here.
        let tail = TAIL.load(Ordering::Relaxed) as usize;
        unsafe {
            core::slice::from_raw_parts(
                core::ptr::addr_of!(DATA).cast::<u8>().add(tail),
                used - tail,
            )
        }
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
        TAIL.store(0, Ordering::Release);
        PARTIAL.store(false, Ordering::Release);
        HEAD.store(0, Ordering::Release);
        DROPPED.store(0, Ordering::Release);
    }

    /// Write what was recorded to the serial line, then empty the ring.
    ///
    /// # Safety
    /// Called on the owner core, as `write_str` is.
    pub unsafe fn flush() {
        let used = HEAD.load(Ordering::Acquire) as usize;
        let tail = TAIL.load(Ordering::Relaxed) as usize;
        let dropped = DROPPED.swap(0, Ordering::Relaxed);
        if used == tail && dropped == 0 {
            return;
        }
        let started = crate::platform::envelope::now_ns();
        // Safety: one writer, so the recorded range is stable across the read.
        let data = core::slice::from_raw_parts(
            core::ptr::addr_of!(DATA).cast::<u8>().add(tail),
            used - tail,
        );
        super::write_serial_raw(data);
        HEAD.store(0, Ordering::Release);
        TAIL.store(0, Ordering::Release);
        PARTIAL.store(false, Ordering::Release);
        if dropped > 0 {
            super::write_str(c"ROLE_NATIVE_RING dropped=".as_ptr().cast());
            super::role_hex(dropped);
            super::write_str(c";\n".as_ptr().cast());
        }
        FLUSHES.fetch_add(1, Ordering::Relaxed);
        FLUSH_CPU_NS.fetch_add(
            crate::platform::envelope::now_ns().saturating_sub(started),
            Ordering::Relaxed,
        );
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
    let mut text = [0u8; 16];
    match hex::encode_to_slice(value.to_be_bytes(), &mut text) {
        Ok(()) => put(line, at, &text),
        // `text` is exactly twice the input, so this arm is unreachable.
        Err(_) => at,
    }
}

/// Room for the widest `note` line and its newline: `ROLE_GRAPH_ROUND
/// checks` needs 328 bytes, 8 more than the 320 this buffer held before
/// `swapped=` was its twelfth field.
pub const NOTE_LINE: usize = 352;

/// One `label name=value ...` line into `line`, each value as sixteen hex
/// digits, ending it with a newline, and the length used. A line wider than
/// `line` is cut short but still ends: without room for the newline, two
/// lines would become one.
pub fn fields(line: &mut [u8], label: &[u8], values: &[(&[u8], u64)]) -> usize {
    let mut at = put(line, 0, label);
    for (name, value) in values {
        at = put(line, at, name);
        at = put_hex(line, at, *value);
    }
    if at == line.len() {
        at -= 1;
    }
    line[at] = b'\n';
    at + 1
}

#[cfg(any(test, all(feature = "kernel", target_os = "none")))]
fn record_note(line: &[u8], mut flush: impl FnMut()) {
    flush();
    ring::record(line);
    flush();
}

#[cfg(any(test, all(feature = "kernel", target_os = "none")))]
fn record_deferred_note(line: &[u8], mut flush: impl FnMut()) {
    // These bounded notes fit in an empty ring. Drain preceding records only
    // when their unsent bytes leave insufficient room; do not count a drop
    // for a line that this same owner can retain after that drain.
    if ring::remaining() < line.len() {
        flush();
    }
    ring::record(line);
}

/// Keep an ordinary admission in the same RAM ring as its model rounds.
/// Retirement/failure retains the existing flush; a full ring first drains
/// preceding evidence. No allocation, separate writer or missing event.
pub fn defer_note(label: &[u8], values: &[(&[u8], u64)]) {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        let mut line = [0u8; NOTE_LINE];
        let at = fields(&mut line, label, values);
        record_deferred_note(&line[..at], || unsafe { ring::flush() });
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    let _ = (label, values);
}

/// Print numeric fields immediately when the current owner cannot later drain the ring.
pub(crate) fn print_fields(label: &[u8], values: &[(&[u8], u64)]) {
    let mut line = [0u8; NOTE_LINE + 1];
    fields(&mut line[..NOTE_LINE], label, values);
    unsafe { write_str(line.as_ptr()) };
}

/// One rare-event line (a round's preparation, its refusal and its fence, an
/// activation's placement): kept in the deferred ring and flushed with it to
/// the serial line at once. Nothing on a host.
pub fn note(label: &[u8], values: &[(&[u8], u64)]) {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        // The widest call is `ROLE_GRAPH_ROUND checks`, whose label and names
        // take 96 bytes and whose twelve values take 192: 327 before the
        // newline. At the 320 this buffer used to be, `swapped=` kept nine
        // of its sixteen digits *and* lost the newline, so the next line's
        // text was glued onto this one and no line-wise reader could split
        // them. `note_lines_fit_the_buffer_they_are_written_into` (models)
        // holds every call to this size.
        let mut line = [0u8; NOTE_LINE];
        let at = fields(&mut line, label, values);
        // A rare event must not be dropped because earlier deferred round
        // lines filled the ring. Keep their order and the same fixed storage.
        record_note(&line[..at], || unsafe { ring::flush() });
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    let _ = (label, values);
}

pub mod trace;

/// The boot log's one entry point: `role_puts`.
///
/// # Safety
/// NUL-terminated, readable, and called on the owner core.
pub unsafe fn role_puts(text: *const core::ffi::c_char) {
    write_str(text.cast());
}

/// Print one NUL-terminated static to the serial line.
pub fn puts(text: &core::ffi::CStr) {
    // Safety: `text` is a static, terminated string.
    unsafe { write_str(text.as_ptr().cast()) }
}

/// `role_hex`: sixteen lowercase digits, no prefix.
///
/// # Safety
/// Called on the owner core.
pub unsafe fn role_hex(value: u64) {
    let mut text = [0u8; 17];
    put_hex(&mut text, 0, value);
    write_str(text.as_ptr());
}

#[cfg(test)]
mod tests;
