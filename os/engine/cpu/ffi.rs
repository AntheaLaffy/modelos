// SPDX-License-Identifier: MIT
//! C++ Itanium ABI from the unchanged production headers built by build_math.py.
#[cfg(not(test))]
use core::ffi::c_void;
// The vendor object is linked into the role runtime and the host example,
// never into a lib test, so a test that monomorphises `ProductionKernels::run`
// would fail to link. `#[cfg(test)]` supplies the same names; none of them
// runs, because a test's ring is empty unless it posts a kernel Op, and a
// test that does post one links with the example instead.
#[cfg(not(test))]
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

#[cfg(test)]
pub use stubs::*;

/// Test-only definitions of the vendor entries above. A call panics: a host
/// test must not believe it ran production arithmetic it never linked.
#[cfg(test)]
mod stubs {
    use core::ffi::c_void;
    fn absent(name: &str) -> ! {
        panic!("vendor CPU entry {name} is not linked in a lib test")
    }
    pub fn nvfp4_fits(_n: i32) -> bool {
        absent("nvfp4_fits")
    }
    pub fn quantize_q8_0(_i: *const f32, _o: *mut c_void, _n: i64) {
        absent("quantize_q8_0")
    }
    pub fn quantize_q8_k(_i: *const f32, _o: *mut c_void, _n: i64) {
        absent("quantize_q8_k")
    }
    pub fn nvfp4_gate(
        _b: *const u8,
        _r: usize,
        _u: usize,
        _n: i32,
        _i: *const *const c_void,
        _nt: i32,
        _h: *const *mut f32,
        _f: i32,
        _e: i32,
        _g: f32,
        _us: f32,
    ) {
        absent("nvfp4_gate")
    }
    pub fn nvfp4_down(
        _b: *const u8,
        _r: usize,
        _n: i32,
        _i: *const *const c_void,
        _nt: i32,
        _o: *const *mut f32,
        _f: i32,
        _e: i32,
        _s: f32,
    ) {
        absent("nvfp4_down")
    }
    pub fn iq_gate_one(
        _k: i32,
        _b: *const u8,
        _r: usize,
        _u: usize,
        _n: i32,
        _i: *const c_void,
        _h: *mut f32,
        _f: i32,
        _e: i32,
    ) {
        absent("iq_gate_one")
    }
    pub fn iq_gate(
        _v: i32,
        _k: i32,
        _b: *const u8,
        _r: usize,
        _u: usize,
        _n: i32,
        _i: *const *const c_void,
        _nt: i32,
        _h: *const *mut f32,
        _f: i32,
        _e: i32,
    ) {
        absent("iq_gate")
    }
    pub fn iq_down(
        _v: i32,
        _b: *const u8,
        _r: usize,
        _n: i32,
        _i: *const *const c_void,
        _nt: i32,
        _o: *const *mut f32,
        _f: i32,
        _e: i32,
    ) {
        absent("iq_down")
    }
    pub fn iq_down_one(
        _n: i32,
        _o: *mut f32,
        _os: usize,
        _w: *const c_void,
        _ws: usize,
        _i: *const c_void,
        _is: usize,
        _r: i32,
    ) {
        absent("iq_down_one")
    }
    pub fn quantize_q2(_i: *const f32, _n: i32, _o: *mut c_void) {
        absent("quantize_q2")
    }
    pub fn q2_down(
        _v: bool,
        _b: *const u8,
        _r: usize,
        _bl: i32,
        _i: *const *const c_void,
        _nt: i32,
        _o: *const *mut f32,
        _f: i32,
        _e: i32,
    ) {
        absent("q2_down")
    }
}
