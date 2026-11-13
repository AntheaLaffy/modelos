// SPDX-License-Identifier: MIT
//! Host C ABI fixture; calls the actual versioned production composer.
use core::ffi::c_void;
use modelos_gpu_native::vllm_ffi::{self,StepV1,EmitV1};
#[no_mangle]
pub extern "C" fn fixture_vllm_arena_bytes()->usize{vllm_ffi::mos_native_vllm8b_arena_bytes_v1()}
#[no_mangle]
pub extern "C" fn fixture_vllm_arena_align()->usize{vllm_ffi::mos_native_vllm8b_arena_align_v1()}
/// # Safety
/// Same caller-owned/private-staging contract as the production function.
#[no_mangle]
pub unsafe extern "C" fn fixture_vllm_step(input:*const StepV1,out:*mut u64,context:*mut c_void,emit:Option<EmitV1>)->i32 {
    unsafe{vllm_ffi::mos_native_vllm8b_compose_step_v1(input,out,context,emit)}
}
