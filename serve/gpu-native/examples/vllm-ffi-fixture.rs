// SPDX-License-Identifier: MIT
//! Host C ABI fixture; calls the actual versioned production composer.
use core::ffi::c_void;
use modelos_gpu_native::vllm_ffi::{self,StepV1,EmitV2};
use modelos_gpu_native::vllm_metadata_ffi::{self,MetadataV1,MetadataViewsV1};
use modelos_gpu_native::{vllm_bank::{self,LoadedV2,BindingV2},ffi::{self,Prepared}};
#[no_mangle]
pub extern "C" fn fixture_vllm_arena_bytes()->usize{vllm_ffi::mos_native_vllm8b_arena_bytes_v1()}
#[no_mangle]
pub extern "C" fn fixture_vllm_arena_align()->usize{vllm_ffi::mos_native_vllm8b_arena_align_v1()}
/// # Safety
/// Same caller-owned/private-staging contract as the production function.
#[no_mangle]
pub unsafe extern "C" fn fixture_vllm_step(input:*const StepV1,out:*mut u64,context:*mut c_void,emit:Option<EmitV2>)->i32 {
    unsafe{vllm_ffi::mos_native_vllm8b_compose_step_v2(input,out,context,emit)}
}
/// # Safety
/// Same private owner input/output contract as the production function.
#[no_mangle]
pub unsafe extern "C" fn fixture_vllm_prepare_metadata(input:*const MetadataV1,out:*mut MetadataViewsV1)->i32 {
    unsafe{vllm_metadata_ffi::mos_native_vllm8b_prepare_metadata_v1(input,out)}
}
/// # Safety
/// Same separate stable view/Step contract as the production function.
#[no_mangle]
pub unsafe extern "C" fn fixture_vllm_bind_metadata(step:*mut StepV1,metadata:*const MetadataViewsV1,generation:u64)->i32 {
    unsafe{vllm_metadata_ffi::mos_native_vllm8b_bind_metadata_v1(step,metadata,generation)}
}
/// # Safety
/// Same stable CPU input/disjoint output contract as production lookup.
#[no_mangle]
pub unsafe extern "C" fn fixture_vllm_resolve_call(call:*const vllm_ffi::CallV2,bank:*const LoadedV2,count:usize,generation:u64,out:*mut BindingV2)->i32 {
    unsafe{vllm_bank::mos_native_vllm8b_resolve_call_v2(call,bank,count,generation,out)}
}
/// # Safety
/// Same original ELF requirement query as the live loader; no device work.
#[no_mangle]
pub unsafe extern "C" fn fixture_vllm_requirements(elf:*const u8,bytes:usize,name:*const u8,n:usize,out:*mut Prepared)->i32 {
    unsafe{ffi::mos_native_requirements(elf,bytes,name,n,out)}
}
