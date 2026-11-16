// SPDX-License-Identifier: MIT
//! Executable composition root: the sole OS owner receives the model factory.
//! No execution loop, device implementation or object registry lives here.
#![no_std]
/// The one entry called by the original boot assembly.
/// # Safety
/// Called once on the boot core with the original physical boot parameters.
#[no_mangle]
pub unsafe extern "C" fn start_kernel(params: u64) -> ! {
    modelos_core::platform::entry::start_kernel(params, &modelos_core::models::activation::FACTORY)
}
