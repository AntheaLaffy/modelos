// SPDX-License-Identifier: MIT
//! Host-only linkage for native command tests. The production Image port is
//! outside these fixtures; reaching it is a fixture error, never a fake pass.
extern crate modelos_gpu_native;
use std::ffi::c_void;

#[no_mangle]
pub fn retain_native_command_abi() -> [usize;7] {
    use modelos_gpu_native::ffi::*;
    [mos_native_acquire_external_pushbuffer as *const () as usize,
     mos_native_timestamp_pushbuffer as *const () as usize,
     mos_native_secondary_release as *const () as usize,
     mos_native_wait_chain_ranked as *const () as usize,
     mos_native_program_append as *const () as usize,
     mos_native_program_root as *const () as usize,
     mos_native_local_requirements as *const () as usize]
}
#[no_mangle]
pub extern "C" fn mos_data_image_pin(_: *mut c_void, _: *mut c_void) -> i32 {
    panic!("Image pin is outside the native command fixture")
}
#[no_mangle]
pub extern "C" fn mos_data_image_unpin(_: *mut c_void) -> i32 {
    panic!("Image unpin is outside the native command fixture")
}
#[no_mangle]
pub extern "C" fn mos_data_image_region(_: *const c_void, _: u64, _: u64, _: *mut c_void) -> i32 {
    panic!("Image lookup is outside the native command fixture")
}
#[no_mangle]
pub extern "C" fn m3_native_copy_channel() -> u32 {
    panic!("CE lease selection is outside the native command fixture")
}
#[no_mangle]
pub extern "C" fn m3_native_channel_acquire_on(_: u32,
    _: *mut modelos_gpu_native::channel::Aliases, _: *mut u64) -> i32 {
    panic!("CE lease acquisition is outside the native command fixture")
}
#[no_mangle]
pub extern "C" fn m3_native_channel_release(_: u64, _: u32) -> i32 {
    panic!("CE lease return is outside the native command fixture")
}
