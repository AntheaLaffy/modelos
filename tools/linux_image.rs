// SPDX-License-Identifier: MIT
//! C ABI for the stock guest's CUDA callbacks; all inference is in the library.
use modelos_models::linux::{Driver, Request};

/// # Safety
/// Arguments and callbacks satisfy `modelos_models::linux::run` for this call.
#[no_mangle]
pub unsafe extern "C" fn modelos_linux_image_run(
    path: *const u8,
    path_bytes: usize,
    image_bytes: u64,
    requests: *const Request,
    count: usize,
    driver: *const Driver,
) -> i32 {
    let run = || {
        let path = core::str::from_utf8(core::slice::from_raw_parts(path, path_bytes))
            .map_err(|_| modelos_core::Error::Invalid)?;
        modelos_models::linux::run(
            path,
            image_bytes,
            core::slice::from_raw_parts(requests, count),
            &*driver,
        )
    };
    match std::panic::catch_unwind(run) {
        Ok(Ok(())) => 0,
        Ok(Err(error)) => error as i32 + 1,
        Err(_) => 255,
    }
}
