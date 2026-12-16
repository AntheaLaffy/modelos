// SPDX-License-Identifier: MIT
//! The kernel build's assembly and text symbols, for a host test build.
//!
//! `cargo test --features kernel` compiles the kernel's own code but links it
//! in a host process, where three things the freestanding image supplies are
//! absent: `head.S`'s page-table symbols and two assembly handlers, the CPU
//! mode gates in `mmio`, and the `os/server/text` staticlib. These define
//! them so the kernel-feature tests link and run. Nothing here is the image's
//! behaviour: a test that needs a real one boots a guest.

/// The symbols `head.S` defines, under the names the kernel's `extern`
/// blocks declare: the boot page table (`role_pml4`, 512 entries), the
/// physical-to-virtual offset, the AP trampoline's bounds, and the mode
/// gates `mmio/kernel.rs` writes through, one per GB.
#[no_mangle]
#[allow(non_upper_case_globals)]
pub static mut role_pml4: [u64; 512] = [0; 512];
#[no_mangle]
#[allow(non_upper_case_globals)]
pub static mut role_phys_delta: u64 = 0;
#[no_mangle]
#[allow(non_upper_case_globals)]
pub static mut role_ap_begin: u8 = 0;
#[no_mangle]
#[allow(non_upper_case_globals)]
pub static mut role_ap_end: u8 = 0;
#[no_mangle]
#[allow(non_upper_case_globals)]
pub static mut role_puds: [u64; 65536] = [0; 65536];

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
pub extern "C" fn mos_text_http_reserve(_slots: usize) -> i32 {
    0
}
#[no_mangle]
pub extern "C" fn mos_text_http_available() -> usize {
    0
}
#[no_mangle]
pub extern "C" fn mos_text_http_drop(_id: u32) {}

/// The vendor CPU kernels `engine/cpu/ffi.rs` declares, which a lib test does
/// not link. A call panics: a host test must not believe it ran production
/// arithmetic it never linked. Only the symbol names matter to the linker.
#[cfg(test)]
mod vendor_absent {
    #[export_name = "_ZN6strata7kernels3cpu14nvfp4_256_fitsEi"]
    extern "C" fn absent_1() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "mos_cpu_quantize_row_q8_0"]
    extern "C" fn absent_2() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu14q8k_quant_avx2EPKfPvl"]
    extern "C" fn absent_3() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu17nvfp4_256_gu_rowsEPKhmmiPKPKviPKPfiiff"]
    extern "C" fn absent_4() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu14nvfp4_256_rowsEPKhmiPKPKviPKPfiif"]
    extern "C" fn absent_5() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu23iq256_gu_rows_exact_oneEiPKhmmiPKvPfii"]
    extern "C" fn absent_6() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu15iq256_gu_rows_vEiiPKhmmiPKPKviPKPfii"]
    extern "C" fn absent_7() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu20iq4nl256_down_rows_vEiPKhmiPKPKviPKPfii"]
    extern "C" fn absent_8() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "mos_cpu_ggml_vec_dot_iq4_nl_q8_0"]
    extern "C" fn absent_9() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "mos_cpu_ggml_vec_dot_q4_K_q8_K"]
    extern "C" fn absent_12() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu19act_quant_q8_1_avx2EPKfiRNS1_4ActQE"]
    extern "C" fn absent_10() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
    #[export_name = "_ZN6strata7kernels3cpu27q2_0_gguf_rows_multi_avx2_vEbPKhmiPKPKNS1_4ActQEiPKPfii"]
    extern "C" fn absent_11() {
        panic!("vendor CPU entry is not linked in a lib test")
    }
}
