// SPDX-License-Identifier: MIT
//! Capture only original ggml initialized data; no conversion code lives here.
extern "C" {
    fn ggml_cpu_init();
    static ggml_table_f32_f16: [f32; 1 << 16];
}
fn main() {
    let output = std::env::args_os().nth(1).expect("output table path");
    unsafe {
        ggml_cpu_init();
        let data = std::slice::from_raw_parts(
            core::ptr::addr_of!(ggml_table_f32_f16).cast::<u8>(),
            core::mem::size_of_val(&ggml_table_f32_f16));
        std::fs::write(output, data).unwrap();
    }
}
