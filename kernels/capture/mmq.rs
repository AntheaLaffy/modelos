// SPDX-License-Identifier: MIT
//! Read the unchanged ggml host configuration; no CUDA arithmetic or context.
include!(env!("MODELOS_MMQ_ABI"));

#[no_mangle]
extern "C" fn ggml_abort(file: *const core::ffi::c_char, line: i32,
                         message: *const core::ffi::c_char) -> ! {
    unsafe {
        eprintln!("{}:{}: {}", std::ffi::CStr::from_ptr(file).to_string_lossy(),
            line, std::ffi::CStr::from_ptr(message).to_string_lossy());
    }
    std::process::abort()
}

#[cfg(not(modelos_native_mmvq))]
fn main() {
    let mut arguments = std::env::args().skip(1);
    let cc: i32 = arguments.next().expect("compute capability").parse().unwrap();
    for argument in arguments {
        let kind: i32 = argument.parse().unwrap();
        // Preserve the original table enumerator's two fallback choices and
        // column tile vocabulary. ggml selects every actual configuration.
        for fallback in [false, true] {
            for j in (8..=128).step_by(8) {
                let config = unsafe { get_config(kind, j, fallback, cc) };
                if config.r#type != kind { continue; }
                let shared = unsafe { shared_bytes(&config, cc) };
                let layout = unsafe { q8_layout(kind) };
                println!("{} {} {} {} {} {} {} {} {}",kind,u8::from(fallback),j,
                    config.I,config.nthreads,config.occupancy,
                    u8::from(config.stream_k),shared,layout);
            }
        }
    }
}


#[cfg(modelos_native_mmvq)]
fn main() {
    let mut arguments = std::env::args().skip(1);
    let cc: i32 = arguments.next().expect("device class").parse().unwrap();
    while let Some(kind) = arguments.next() {
        let kind: i32 = kind.parse().unwrap();
        let inputs: i32 = arguments.next().expect("matrix depth").parse().unwrap();
        let columns: i32 = arguments.next().expect("columns").parse().unwrap();
        let rows: i32 = arguments.next().expect("matrix rows").parse().unwrap();
        let selected = unsafe { get_native_rows(cc, kind, columns, rows) };
        println!("{} {} {} {} {}", kind, inputs, columns, rows, selected);
    }
}
