// SPDX-License-Identifier: MIT
//! C++ Itanium ABI from the unchanged production headers built by build_math.py.
use core::ffi::c_void;
// The vendor object is linked into the role runtime and the host example; a
// lib test gets panicking definitions of these names from `platform::host_stubs`.
extern "C" {
    #[link_name = "_ZN6strata7kernels3cpu14nvfp4_256_fitsEi"]
    pub fn nvfp4_fits(n: i32) -> bool;
    #[link_name = "mos_cpu_quantize_row_q8_0"]
    pub fn quantize_q8_0(input: *const f32, output: *mut c_void, n: i64);
    #[link_name = "_ZN6strata7kernels3cpu14q8k_quant_avx2EPKfPvl"]
    pub fn quantize_q8_k(input: *const f32, output: *mut c_void, n: i64);
    #[link_name = "_ZN6strata7kernels3cpu17nvfp4_256_gu_rowsEPKhmmiPKPKviPKPfiiff"]
    pub fn nvfp4_gate(
        blob: *const u8,
        row: usize,
        up: usize,
        n: i32,
        input: *const *const c_void,
        nt: i32,
        hidden: *const *mut f32,
        first: i32,
        end: i32,
        gate_scale: f32,
        up_scale: f32,
    );
    #[link_name = "_ZN6strata7kernels3cpu14nvfp4_256_rowsEPKhmiPKPKviPKPfiif"]
    pub fn nvfp4_down(
        blob: *const u8,
        row: usize,
        n: i32,
        input: *const *const c_void,
        nt: i32,
        output: *const *mut f32,
        first: i32,
        end: i32,
        scale: f32,
    );
    #[link_name = "_ZN6strata7kernels3cpu23iq256_gu_rows_exact_oneEiPKhmmiPKvPfii"]
    pub fn iq_gate_one(
        kind: i32,
        blob: *const u8,
        row: usize,
        up: usize,
        n: i32,
        input: *const c_void,
        hidden: *mut f32,
        first: i32,
        end: i32,
    );
    #[link_name = "_ZN6strata7kernels3cpu15iq256_gu_rows_vEiiPKhmmiPKPKviPKPfii"]
    pub fn iq_gate(
        variant: i32,
        kind: i32,
        blob: *const u8,
        row: usize,
        up: usize,
        n: i32,
        input: *const *const c_void,
        nt: i32,
        hidden: *const *mut f32,
        first: i32,
        end: i32,
    );
    #[link_name = "_ZN6strata7kernels3cpu20iq4nl256_down_rows_vEiPKhmiPKPKviPKPfii"]
    pub fn iq_down(
        variant: i32,
        blob: *const u8,
        row: usize,
        n: i32,
        input: *const *const c_void,
        nt: i32,
        output: *const *mut f32,
        first: i32,
        end: i32,
    );
    #[link_name = "mos_cpu_ggml_vec_dot_iq4_nl_q8_0"]
    pub fn iq_down_one(
        n: i32,
        output: *mut f32,
        output_stride: usize,
        weights: *const c_void,
        weight_stride: usize,
        input: *const c_void,
        input_stride: usize,
        rows: i32,
    );
    #[link_name = "mos_cpu_ggml_vec_dot_q4_K_q8_K"]
    pub fn q4_k_down_one(
        n: i32,
        output: *mut f32,
        output_stride: usize,
        weights: *const c_void,
        weight_stride: usize,
        input: *const c_void,
        input_stride: usize,
        rows: i32,
    );
    #[link_name = "_ZN6strata7kernels3cpu19act_quant_q8_1_avx2EPKfiRNS1_4ActQE"]
    pub fn quantize_q2(input: *const f32, n: i32, output: *mut c_void);
    #[link_name = "_ZN6strata7kernels3cpu27q2_0_gguf_rows_multi_avx2_vEbPKhmiPKPKNS1_4ActQEiPKPfii"]
    pub fn q2_down(
        vnni: bool,
        blob: *const u8,
        row: usize,
        blocks: i32,
        input: *const *const c_void,
        nt: i32,
        output: *const *mut f32,
        first: i32,
        end: i32,
    );
}
