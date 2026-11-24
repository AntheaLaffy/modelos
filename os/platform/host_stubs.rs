// SPDX-License-Identifier: MIT
//! The kernel build's assembly and text symbols, for a host test build.
//!
//! `cargo test --features kernel` compiles the kernel's own code but links it
//! in a host process, where three things the freestanding image supplies are
//! absent: `head.S`'s page-table symbols and two assembly handlers, the CPU
//! mode gates in `mmio`, and the `os/server/text` staticlib. These define
//! them so the kernel-feature tests link and run. Nothing here is the image's
//! behaviour: a test that needs a real one boots a guest.

/// One page table page, at the alignment the hardware reads it with.
#[repr(align(4096))]
pub struct PageTable(pub [u64; 512]);

/// The boot page table the envelope's symbol names.
pub static mut ROLE_PAGE_TABLE: PageTable = PageTable([0; 512]);
/// Physical-to-virtual offset the envelope publishes.
pub static mut ROLE_PHYS_DELTA: u64 = 0;
/// First AP core id the boot hands the sequence.
pub static mut ROLE_AP_BEGIN: u8 = 0;
/// One past the last AP core id.
pub static mut ROLE_AP_END: u8 = 0;

/// The mode gates `mmio/kernel.rs` writes through, one per GB.
pub static mut ROLE_PUDS: [u64; 65536] = [0; 65536];

#[no_mangle]
pub extern "C" fn role_wake_isr() {}
#[no_mangle]
pub extern "C" fn role_spurious_isr() {}
#[no_mangle]
pub extern "C" fn role_fault_stubs() {}

/// The text component's entries, as refusals: a host test that needs a real
/// tokenizer binds the library itself.
#[no_mangle]
pub extern "C" fn mos_text_init(
    _json: *const u8,
    _bytes: usize,
    _slots: usize,
    _binding: usize,
    _name: *const u8,
    _name_bytes: usize,
) -> i32 {
    -1
}
#[no_mangle]
pub extern "C" fn mos_text_http_prepare(
    _body: *const u8,
    _bytes: usize,
    _output: *mut u8,
    _capacity: usize,
    _binding: usize,
) -> i32 {
    -1
}
#[no_mangle]
pub extern "C" fn mos_text_http_adopt(_wire: *mut u8, _bytes: usize, _binding: usize) -> i32 {
    -1
}
#[no_mangle]
pub extern "C" fn mos_text_http_event(
    _id: u32,
    _op: u32,
    _sequence: u32,
    _value: u32,
    _output: *mut u8,
    _capacity: usize,
) -> i32 {
    -1
}
#[no_mangle]
pub extern "C" fn mos_text_live() -> u32 {
    0
}
#[no_mangle]
pub extern "C" fn mos_text_http_reserve(_slots: usize) -> i32 {
    0
}
#[no_mangle]
pub extern "C" fn mos_text_http_available() -> usize {
    0
}
#[no_mangle]
pub extern "C" fn mos_text_http_drop(_id: u32) {}
